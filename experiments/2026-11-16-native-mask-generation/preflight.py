"""Prove, on the real checkpoint, that the generation read cut is the cut E1 measured.

Scoring a cut is easy to check: the committed rows are on disk. Generation is not, and
it is the half that can silently half-work -- a cut armed on the prefill alone leaves
every decoded token reading the image out of the KV cache, and the captions still look
plausible. These checks are built so that a cut that misses the decode steps fails them:

  committed     the uncut run reproduces the committed captions of this checkpoint,
                image for image, so the flag's off path is the path the repo measured
  bites         prefix(14) changes the captions (a cut nothing can see is not armed)
  forced        **the gate for the decode half.** These checkpoints caption from the
                plain template with plain_caption_read_token false, so the prompt is
                the image rows and nothing else and the first generated token is
                predicted by the last image row, which this cut deliberately never
                touches. Turning that flag on for the check appends the trained read
                token, one text row, to the prompt. Now EVERY generated token is
                produced by a text query, so under the full cut no token can depend on
                the image and all images must give the BYTE-IDENTICAL caption -- with
                the same prompt intact as the control that they otherwise differ. A cut
                that reached the prefill but not the cached decode steps fails this
                outright
  blind         the same full cut on the committed image-only prompt, at one shape, where
                one token of image dependence is expected and allowed: images give the
                its first token. These are plain-template caption checkpoints
                (plain_caption_read_token false), so the prompt is the image rows and
                nothing else: the first generated token is predicted by the last image
                row, which this cut deliberately never touches, exactly the residual
                E1 records for its own full cut. Every later token is a text query that
                can reach no image key, so it is a function of the tokens before it
                alone. The check is therefore that some pair of images gives byte-
                identical captions and that two different captions diverge at their
                first token (a short shared prefix). A cut that missed the decode steps
                could not produce two identical several-hundred-word captions from
                different images
  delayed       (single pass) the cut generates the same tokens as the checkpoint's own
                schedule for the same edge set, at both boundaries:
                cross_modal_text_fusion_start_layer = d+1 for prefix(d), and
                cross_modal_text_image_gate = 0 -- the condition the repo calls
                text_blocked -- for the full cut. Both give the delayed layers
                build_image_encoder_mask(text_reads_image=False), the fused mask minus
                every text-query -> image-key edge, the sink included, and carry it
                across the cached decode steps with _xmodal_blocked_image_keys. This is
                the airtight check: an independent implementation, by model code, of
                both halves
  reading       (two pass) the cut is on the reading pass, and a single-pass forward
                after a cut generation is bit for bit the committed one, so the encoding
                pass that builds the rows being read was never touched

Usage (one MIG slice):
  REPO=$PWD OUT=<dir> devtools/submit.sh eval --time=01:30:00 \
    experiments/2026-11-16-native-mask-generation/preflight.sh <arm>
"""

from __future__ import annotations

import argparse
import gzip
import json
from pathlib import Path
from typing import Any

import torch
from PIL import Image
from read_cut import ReadCut

from vlm.inference.eval import generate_response, load_model, set_self_distill_eval_path

MAX_NEW_TOKENS = 2048
# The committed intact captions of this checkpoint, at this protocol (2048 tokens, MATH
# SDPA, greedy). The two-pass arm has none, so its off path is checked by `bites` alone.
REFERENCE = {
    "n-dist": "experiments/2026-11-06-twopass-benchmarks/results/n-dist-s42/capeval-captions.json.gz"
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("arm", choices=("n-dist", "p"))
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--images-dir", type=Path, required=True)
    parser.add_argument("--checklist-jsonl", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--repo", type=Path, required=True)
    parser.add_argument("--depth", type=int, default=28)
    parser.add_argument("--boundary", type=int, default=14)
    parser.add_argument("--images", type=int, default=4)
    parser.add_argument(
        "--probe-size",
        type=int,
        default=448,
        help="square side the cross-image checks resize to, so every image gives the same "
        "number of patch rows and the prompt's text rows sit at the same positions",
    )
    parser.add_argument(
        "--shared-prefix",
        type=int,
        default=40,
        help="characters two different full-cut captions may share before the divergence "
        "is too late to be a first-token difference",
    )
    return parser.parse_args()


def filenames(checklist: Path, count: int) -> list[str]:
    names = []
    with checklist.open(encoding="utf-8") as source:
        for line in source:
            if line.strip():
                names.append(str(json.loads(line)["img_path"]).strip())
            if len(names) == count:
                break
    return names


def blind_verdict(captions: list[str], shared_prefix: int) -> dict[str, Any]:
    """Full-cut captions must differ only through their first token.

    One pair must be byte-identical (the first token coincided) and any two different
    captions must diverge inside the first ``shared_prefix`` characters. A decode step
    that still read the image would instead give captions that agree for hundreds of
    characters and then drift apart.
    """
    distinct = sorted(set(captions))
    worst = 0
    for index, left in enumerate(distinct):
        for right in distinct[index + 1 :]:
            common = 0
            for a, b in zip(left, right, strict=False):
                if a != b:
                    break
                common += 1
            worst = max(worst, common)
    return {
        "captions": len(captions),
        "distinct": len(distinct),
        "has_identical_pair": len(distinct) < len(captions),
        "longest_shared_prefix": worst,
        "shared_prefix_limit": shared_prefix,
        "diverge_at_the_first_token": worst <= shared_prefix,
        "previews": [text[:120] for text in distinct],
    }


def caption(model: Any, processor: Any, path: Path, spec: str | None, size: int = 0) -> str:
    """One greedy caption, with the cut armed on generate or not.

    ``size`` resizes the image to a square of that side first. The checks that compare
    captions ACROSS images need it: these checkpoints turn an image into a number of
    patch rows that depends on its shape, so two differently shaped images put the
    prompt's text rows at different RoPE positions. The cut removes attention edges, not
    positions, so without this the captions could differ with no image content reaching
    them at all -- and they do (CAPEval's first four images are 1894x984, 496x323,
    1131x800 and 800x1113). Equal shapes make image content the only thing left that
    could differ.
    """
    with Image.open(path) as source:
        image = source.convert("RGB")
        if size:
            image = image.resize((size, size), Image.Resampling.BICUBIC)
    call = dict(
        images=image,
        conv_mode=None,
        temperature=0.0,
        do_sample=False,
        max_new_tokens=MAX_NEW_TOKENS,
    )
    if spec is None:
        with torch.nn.attention.sdpa_kernel(torch.nn.attention.SDPBackend.MATH):
            return generate_response(model, processor, "", **call).strip()
    cut = ReadCut(model, spec).install()
    try:
        with (
            cut.model_forward(),
            torch.nn.attention.sdpa_kernel(torch.nn.attention.SDPBackend.MATH),
        ):
            return generate_response(model, processor, "", **call).strip()
    finally:
        cut.remove()


def main() -> None:
    args = parse_args()
    two_pass = args.arm == "p"
    model, processor, _ = load_model(str(args.checkpoint), bf16=True)
    model.eval()
    set_self_distill_eval_path(model, "two_pass" if two_pass else "single")
    names = filenames(args.checklist_jsonl, args.images)
    paths = [args.images_dir / name for name in names]
    checks: dict[str, Any] = {
        "arm": args.arm,
        "checkpoint": str(args.checkpoint),
        "images": names,
        "cut": ReadCut(model, f"prefix:{args.boundary}").describe(),
    }

    intact = [caption(model, processor, path, None) for path in paths]
    cut = [caption(model, processor, path, f"prefix:{args.boundary}") for path in paths]
    blind = [
        caption(model, processor, path, f"prefix:{args.depth}", args.probe_size) for path in paths
    ]

    reference = REFERENCE.get(args.arm)
    if reference is None:
        checks["committed"] = None
    else:
        with gzip.open(args.repo / reference, "rt", encoding="utf-8") as handle:
            committed = json.load(handle)
        checks["committed"] = {
            "file": reference,
            "agrees": [committed[name] == text for name, text in zip(names, intact, strict=True)],
        }

    checks["bites"] = [a != b for a, b in zip(intact, cut, strict=True)]
    checks["blind"] = blind_verdict(blind, args.shared_prefix)

    # The decode half's gate. With the trained read token appended, the prompt ends in
    # text, so under the full cut not one generated token can reach an image key.
    saved_read_token = bool(getattr(model.config, "plain_caption_read_token", False))
    model.config.plain_caption_read_token = True
    try:
        forced_cut = [
            caption(model, processor, path, f"prefix:{args.depth}", args.probe_size)
            for path in paths
        ]
        forced_intact = [caption(model, processor, path, None, args.probe_size) for path in paths]
    finally:
        model.config.plain_caption_read_token = saved_read_token
    checks["forced"] = {
        "prompt": "the image rows plus the trained read token, so the prompt ends in text",
        "note": "the read token is not how these checkpoints were trained to caption, so the "
        "text itself may be degenerate; this check is about whether it depends on the image",
        "probe_size": args.probe_size,
        "cut_captions_identical": len(set(forced_cut)) == 1,
        "distinct_under_the_cut": len(set(forced_cut)),
        "distinct_intact": len(set(forced_intact)),
        "preview": forced_cut[0][:160],
    }

    if not two_pass:
        saved_start = int(getattr(model.config, "cross_modal_text_fusion_start_layer", 1) or 1)
        model.config.cross_modal_text_fusion_start_layer = args.boundary + 1
        try:
            delayed = [caption(model, processor, path, None) for path in paths]
        finally:
            model.config.cross_modal_text_fusion_start_layer = saved_start
        saved_gate = float(getattr(model.config, "cross_modal_text_image_gate", 1.0) or 1.0)
        model.config.cross_modal_text_image_gate = 0.0
        try:
            # Against `blind`, so it must caption the same inputs: at the probe shape.
            blocked = [caption(model, processor, path, None, args.probe_size) for path in paths]
        finally:
            model.config.cross_modal_text_image_gate = saved_gate
        checks["delayed"] = {
            "fusion_start_layer": args.boundary + 1,
            "agrees": [a == b for a, b in zip(cut, delayed, strict=True)],
            "gate_zero_agrees": [a == b for a, b in zip(blind, blocked, strict=True)],
        }
    else:
        set_self_distill_eval_path(model, "single")
        single_before = caption(model, processor, paths[0], None)
        set_self_distill_eval_path(model, "two_pass")
        caption(model, processor, paths[0], f"prefix:{args.boundary}")
        set_self_distill_eval_path(model, "single")
        single_after = caption(model, processor, paths[0], None)
        set_self_distill_eval_path(model, "two_pass")
        checks["reading"] = {
            "pass": checks["cut"]["pass"],
            "encoding_pass_unchanged": single_before == single_after,
        }

    checks["caption_words"] = {
        "intact": [len(t.split()) for t in intact],
        "cut": [len(t.split()) for t in cut],
        "blind": [len(t.split()) for t in blind],
        "forced_cut": [len(t.split()) for t in forced_cut],
    }
    failures = []
    if checks["committed"] is not None and not all(checks["committed"]["agrees"]):
        failures.append("the uncut run does not reproduce the committed captions")
    if not all(checks["bites"]):
        failures.append("prefix cut did not change a caption")
    if not checks["forced"]["cut_captions_identical"]:
        failures.append(
            "with a prompt that ends in text, the full cut still let the image change "
            "the caption, so the cut is not reaching the cached decode steps"
        )
    if checks["forced"]["distinct_intact"] < 2:
        failures.append(
            "the control is vacuous: intact, that prompt gives every image the same caption"
        )
    if not checks["blind"]["diverge_at_the_first_token"]:
        failures.append(
            "full-cut captions share a long prefix and then diverge, so a decode step "
            "is still reading the image"
        )
    if not two_pass and not all(checks["delayed"]["agrees"]):
        failures.append("the cut disagrees with the checkpoint's own delayed fusion")
    if not two_pass and not all(checks["delayed"]["gate_zero_agrees"]):
        failures.append("the full cut disagrees with the checkpoint's own text_blocked")
    if two_pass and not (
        checks["reading"]["pass"] == "reading" and checks["reading"]["encoding_pass_unchanged"]
    ):
        failures.append("the two-pass cut did not stay in the reading pass")
    checks["failures"] = failures
    checks["ok"] = not failures

    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(checks, indent=2, ensure_ascii=False) + "\n")
    print(json.dumps({k: v for k, v in checks.items() if k != "images"}, indent=2))
    if failures:
        raise SystemExit("preflight failed: " + "; ".join(failures))


if __name__ == "__main__":
    main()
