"""Prove, on the real checkpoint, that the generation read cut is the cut E1 measured.

Scoring a cut is easy to check: the committed rows are on disk. Generation is not, and
it is the half that can silently half-work -- a cut armed on the prefill alone leaves
every decoded token reading the image out of the KV cache, and the captions still look
plausible. These checks are built so that a cut that misses the decode steps fails them:

  committed     the uncut run reproduces the committed captions of this checkpoint,
                image for image, so the flag's off path is the path the repo measured
  bites         prefix(14) changes the captions (a cut nothing can see is not armed)
  blind         under the full cut every image gets the SAME caption. Nothing in a
                generated caption is predicted by an image row -- the prompt ends in
                text -- so any surviving image dependence is a decode step reading the
                cache, and this is the check that catches it
  delayed       (single pass) prefix(d) generates the same tokens as the checkpoint's
                own delayed-fusion schedule, cross_modal_text_fusion_start_layer = d+1,
                whose mask is build_image_encoder_mask(text_reads_image=False): the
                fused mask minus every text-query -> image-key edge, the sink included.
                An independent implementation of the same edge set, by model code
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
    parser.add_argument("--images", type=int, default=3)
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


def caption(model: Any, processor: Any, path: Path, spec: str | None) -> str:
    """One greedy caption, with the cut armed on generate or not."""
    with Image.open(path) as source:
        image = source.convert("RGB")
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
        with cut.model_forward(), torch.nn.attention.sdpa_kernel(
            torch.nn.attention.SDPBackend.MATH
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
    blind = [caption(model, processor, path, f"prefix:{args.depth}") for path in paths]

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
    # Every image's full-cut caption must be the first one's: with no text -> image edge
    # anywhere, the image cannot reach a single generated token.
    checks["blind"] = {"captions_equal": len(set(blind)) == 1, "distinct": len(set(blind))}

    if not two_pass:
        saved = int(getattr(model.config, "cross_modal_text_fusion_start_layer", 1) or 1)
        model.config.cross_modal_text_fusion_start_layer = args.boundary + 1
        try:
            delayed = [caption(model, processor, path, None) for path in paths]
        finally:
            model.config.cross_modal_text_fusion_start_layer = saved
        checks["delayed"] = {
            "fusion_start_layer": args.boundary + 1,
            "agrees": [a == b for a, b in zip(cut, delayed, strict=True)],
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
    }
    failures = []
    if checks["committed"] is not None and not all(checks["committed"]["agrees"]):
        failures.append("the uncut run does not reproduce the committed captions")
    if not all(checks["bites"]):
        failures.append("prefix cut did not change a caption")
    if not checks["blind"]["captions_equal"]:
        failures.append("the full cut left generation dependent on the image")
    if not two_pass and not all(checks["delayed"]["agrees"]):
        failures.append("the cut disagrees with the checkpoint's own delayed fusion")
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
