"""Caption-token NLL with text-to-image attention cut at chosen layers, on an image set.

E6 (devtools/e6_caption_cuts.py) on any manifest of image + reference pairs (COCO-1000,
ReCap-256) instead of its fixed 12, with the same interventions and runtime checks: a
cut removes only text-query -> image-key edges at the listed layers, on top of the
checkpoint's own masks, so image rows, their construction and text-to-text attention are
unchanged, and a conditional reader loses its additive message with its mixed one.

Cuts, as zero-based layer sets of a depth-D model:
  prefix:d1,d2,...   layers [0, d)          (prefix:D is the full cut)
  suffix:d1,...      layers [d, D)
  window:w[/s]       every [l, l + w) for l = 0, s, 2s, ... with l + w <= D (s = 1)
  layer:l1,...       one layer each
`none` (no cut) is always scored. Each image is scored with its own caption under the
correct image and a shuffled one (the manifest's donor_index when it has one, else the
next sample's image, as read_shock_score.py does), with the target ids unchanged.

Each row records, per condition and cut, the NLL summed over the caption tokens text rows
predict (every caption token after the first, which the last image row predicts and no
cut touches; the caption-token metric of the design report's decision 3) with the EOS
target's and the first target's NLL apart, so the full cut leaves no image dependence. The
first --validate-first samples also check that the no-cut score equals the model's
ordinary forward, that a repeat is identical, and that the full cut makes every text-row
loss invariant to the image embeddings. Output is JSONL with a header line; a rerun
resumes after the rows already written.

  python devtools/caption_attention_cuts.py --checkpoint <ckpt> --eval-set-dir <dir> \\
      --output cuts.jsonl --cuts prefix:7,14,21,28 --cuts suffix:14 [--limit N]
"""

from __future__ import annotations

import argparse
import hashlib
import json
import time
from pathlib import Path
from typing import Any

import torch
from attention_bridge_common import prepare_backbone_batch
from caption_gradient_geometry import reference_inputs
from e6_caption_cuts import (
    score_normal_forward,
    token_losses_with_cut,
    validate_full_cut_image_invariance,
)
from PIL import Image

from vlm.inference.eval import load_model, prepare_media_inputs, resolve_conv_mode
from vlm.utils import conversation as conversation_lib


def parse_cuts(specs: list[str], depth: int) -> dict[str, tuple[int, ...]]:
    """Named zero-based layer sets; `none` first."""
    cuts: dict[str, tuple[int, ...]] = {"none": ()}
    for spec in specs:
        kind, _, values = spec.partition(":")
        if kind == "window":
            width, _, stride = values.partition("/")
            w, s = int(width), int(stride or 1)
            if not 0 < w <= depth or s < 1:
                raise ValueError(f"bad window {spec!r}")
            for start in range(0, depth - w + 1, s):
                cuts[f"window_{start}_{start + w}"] = tuple(range(start, start + w))
            continue
        for value in values.split(","):
            d = int(value)
            if kind == "prefix" and 0 < d <= depth:
                cuts[f"prefix_{d}"] = tuple(range(d))
            elif kind == "suffix" and 0 <= d < depth:
                cuts[f"suffix_{d}"] = tuple(range(d, depth))
            elif kind == "layer" and 0 <= d < depth:
                cuts[f"layer_{d}"] = (d,)
            else:
                raise ValueError(f"bad cut {kind}:{d} for depth {depth}")
    return cuts


def donor_indices(samples: list[dict[str, Any]]) -> list[int]:
    if all("donor_index" in s for s in samples):
        donors = [int(s["donor_index"]) for s in samples]
        if any(d == i or not 0 <= d < len(samples) for i, d in enumerate(donors)):
            raise ValueError("manifest donor_index must name another sample")
        return donors
    return [(index + 1) % len(samples) for index in range(len(samples))]


def caption_and_eos(losses: torch.Tensor, ends_with_eos: bool) -> tuple[float, float, float]:
    """(sum over the caption targets after the first, EOS target, first target) of one
    caption. The first caption token is predicted by the last image row, which no cut
    touches, so the text-row sum leaves it out; a newline-terminal checkpoint's last
    target is caption text, so its EOS term is 0."""
    end = len(losses) - int(ends_with_eos)
    eos = float(losses[-1]) if ends_with_eos else 0.0
    return float(losses[1:end].sum()), eos, float(losses[0])


def last_target_is_eos(model: Any, batch: Any, eos_id: int) -> bool:
    targets = batch.labels[:, 1:]
    valid = targets.ne(int(getattr(model.config, "ignore_index", -100)))
    return int(targets[valid][-1]) == eos_id


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--eval-set-dir", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument(
        "--cuts", action="append", default=[], help="prefix:/suffix:/window:/layer:"
    )
    parser.add_argument("--conditions", default="correct,shuffled")
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--validate-first", type=int, default=4)
    parser.add_argument(
        "--cut-mask",
        choices=("legacy", "edges"),
        default="legacy",
        help="legacy: the causal mask minus text -> image edges, which also makes an "
        "image_encoder checkpoint's image rows causal in the cut layers; edges: remove "
        "only the text-query -> image-key edges (image rows unchanged, checked on the "
        "--validate-first samples)",
    )
    args = parser.parse_args()
    edges_only = args.cut_mask == "edges"
    torch.backends.cuda.enable_flash_sdp(False)
    torch.backends.cuda.enable_mem_efficient_sdp(False)
    torch.backends.cuda.enable_cudnn_sdp(False)
    torch.backends.cuda.enable_math_sdp(True)
    manifest_path = args.eval_set_dir / "manifest.json"
    samples = json.loads(manifest_path.read_text())["samples"]
    donors = donor_indices(samples)
    count = min(len(samples), args.limit or len(samples))
    conditions = [c for c in args.conditions.split(",") if c]
    if set(conditions) - {"correct", "shuffled"}:
        raise ValueError(f"unknown conditions {conditions}")
    # E6's precision and attention path: bf16 weights, math SDPA with the explicit masks.
    model, processor, model_info = load_model(
        str(args.checkpoint),
        bf16=True,
        attn_implementation="sdpa_xmodal",
        device=torch.device("cuda"),
    )
    model.eval()
    if resolve_conv_mode(model.config, pretrained=str(args.checkpoint)) != "plain":
        raise ValueError("cuts score the EOS-trained plain caption contract")
    conversation_lib.default_conversation = conversation_lib.conv_templates["plain"]
    depth = len(model.model.layers)
    cuts = parse_cuts(args.cuts, depth)

    done: set[str] = set()
    if args.output.exists():
        lines = [json.loads(line) for line in args.output.read_text().splitlines() if line]
        header = lines[0] if lines and "header" in lines[0] else None
        if header is None or header["header"]["cuts"] != {k: list(v) for k, v in cuts.items()}:
            raise ValueError(f"{args.output} was written with other cuts; use a new file")
        if ("cut_mask" in header["header"]) != edges_only:
            raise ValueError(f"{args.output} was written with another --cut-mask; use a new file")
        done = {row["key"] for row in lines[1:]}
    else:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        header = {
            "header": {
                "assay": "text-query -> image-key attention cuts (E6 on an image set)",
                "checkpoint": str(args.checkpoint.resolve()),
                "model_info": model_info,
                "depth": depth,
                "cuts": {k: list(v) for k, v in cuts.items()},
                "conditions": conditions,
                "precision": "bf16 weights, math SDPA",
                "metric": "per row and cut: [NLL sum over caption targets after the first, EOS NLL, first-target NLL]",
                "manifest": str(manifest_path.resolve()),
                "manifest_sha256": hashlib.sha256(manifest_path.read_bytes()).hexdigest(),
                "validated_first": args.validate_first,
            }
        }
        # Legacy files keep their header byte for byte; the edges cut names itself.
        if edges_only:
            header["header"]["cut_mask"] = "edges: text-query -> image-key edges only"
        args.output.write_text(json.dumps(header) + "\n")
    start = time.time()
    with args.output.open("a") as sink:
        for index in range(count):
            sample = samples[index]
            if str(sample["key"]) in done:
                continue
            input_ids, labels, data_args = reference_inputs(model, processor, sample["reference"])
            row: dict[str, Any] = {"key": str(sample["key"]), "donor_key": None}
            for condition in conditions:
                source = samples[index if condition == "correct" else donors[index]]
                if condition == "shuffled":
                    row["donor_key"] = str(source["key"])
                with Image.open(args.eval_set_dir / source["image"]) as handle:
                    image = handle.convert("RGB")
                media = prepare_media_inputs(model, processor, [image], [], data_args)
                batch = prepare_backbone_batch(
                    model, input_ids, torch.ones_like(input_ids), labels, media
                )
                assert batch.labels is not None
                scores = {}
                eos = last_target_is_eos(model, batch, int(processor.tokenizer.eos_token_id))
                rows: list[torch.Tensor] | None = [] if index < args.validate_first else None
                for name, layers in cuts.items():
                    losses = token_losses_with_cut(
                        model, batch, set(layers), edges_only, rows if edges_only else None
                    )
                    scores[name] = caption_and_eos(losses, eos)
                    row["caption_tokens"] = int(losses.numel()) - int(eos) - 1
                    row["targets"] = int(losses.numel())
                if index < args.validate_first:
                    normal, normal_count = score_normal_forward(
                        model, input_ids, torch.ones_like(input_ids), labels, media, batch.labels
                    )
                    repeat = token_losses_with_cut(model, batch, set(), edges_only)
                    no_cut = sum(scores["none"]) / row["targets"]
                    if normal_count != row["targets"] or abs(no_cut - normal) > 2e-5:
                        raise RuntimeError(f"no-cut {no_cut} differs from the forward {normal}")
                    if abs(float(repeat.sum()) - sum(scores["none"])) > 1e-4:
                        raise RuntimeError("repeated no-cut score differs")
                    validate_full_cut_image_invariance(model, batch, edges_only)
                    if edges_only and rows:
                        drift = max(float((r - rows[0]).abs().max()) for r in rows)
                        if drift != 0.0:
                            raise RuntimeError(f"a cut changed the image rows (max {drift})")
                row[condition] = {name: list(value) for name, value in scores.items()}
            sink.write(json.dumps(row) + "\n")
            sink.flush()
            if (index + 1) % 25 == 0 or index + 1 == count:
                print(f"[cuts] {index + 1}/{count} ({time.time() - start:.0f}s)", flush=True)


if __name__ == "__main__":
    main()
