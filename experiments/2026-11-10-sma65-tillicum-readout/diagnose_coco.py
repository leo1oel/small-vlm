"""Why is P+R's COCO-1000 NLL worse than N-dist's while its ReCap-256 NLL is the best?

Scores the first --limit COCO-1000 references on the two-pass path through the COCO scorer's
own functions (paper_heldout_score: reference_inputs, score_condition), once per variant:

  bf16                  the committed scorer's precision (load_model(bf16=True))
  fp32                  the same in fp32, the precision ReCap-256 is scored in
  fp32-zero-reader      fp32 with every second-pass reader W_O (`reader_o`) set to zero,
                        which is exactly P+R without its image message (README, SMA-65)

and writes, per variant and image condition (correct, blank), the caption-token and
content-token NLL and the mean NLL at each target position (position 0 is the first
caption token; the last two targets are the last word and EOS).

  PYTHONPATH=$PWD/src:$PWD/devtools python experiments/2026-11-10-sma65-tillicum-readout/diagnose_coco.py \
      <checkpoint> <coco-1000 dir> <output.json> [--limit 200] [--variants bf16,fp32,fp32-zero-reader]
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import numpy as np
import torch
from caption_gradient_geometry import reference_inputs
from caption_visual_credit_map import score_condition
from PIL import Image

from vlm.inference.eval import load_model, resolve_conv_mode, set_self_distill_eval_path
from vlm.utils import conversation as conversation_lib

POSITIONS = 24


def build(checkpoint: Path, variant: str) -> tuple[Any, Any, int]:
    model, processor, _ = load_model(str(checkpoint), bf16=variant == "bf16")
    mode = resolve_conv_mode(model.config, pretrained=str(checkpoint))
    if mode != "plain":
        raise ValueError(f"expected the plain caption layout, got {mode}")
    conversation_lib.default_conversation = conversation_lib.conv_templates[mode]
    model.eval()
    set_self_distill_eval_path(model, "two_pass")
    zeroed = 0
    if variant.endswith("zero-reader"):
        with torch.no_grad():
            for name, module in model.named_modules():
                if name.split(".")[-2:-1] == ["reader_o"] and isinstance(module, torch.nn.Linear):
                    module.weight.zero_()
                    zeroed += 1
        if zeroed == 0:
            raise ValueError("no reader_o layers to zero")
    return model, processor, zeroed


def summarize(per_sample: list[np.ndarray]) -> dict[str, Any]:
    caption = [x[:-1] for x in per_sample]
    content = [x[:-2] for x in per_sample]
    by_position = []
    for p in range(POSITIONS):
        vals = [x[p] for x in content if len(x) > p]
        by_position.append({"position": p, "n": len(vals), "mean_nll": float(np.mean(vals))})
    return {
        "caption_token_nll": float(np.concatenate(caption).sum() / sum(len(x) for x in caption)),
        "content_token_nll": float(np.concatenate(content).sum() / sum(len(x) for x in content)),
        "last_word_nll": float(np.mean([x[-2] for x in per_sample])),
        "eos_nll": float(np.mean([x[-1] for x in per_sample])),
        "content_by_position": by_position,
    }


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("eval_dir", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--limit", type=int, default=200)
    parser.add_argument("--variants", default="bf16,fp32,fp32-zero-reader")
    args = parser.parse_args()
    samples = json.loads((args.eval_dir / "manifest.json").read_text())["samples"][: args.limit]
    out: dict[str, Any] = {
        "checkpoint": str(args.checkpoint),
        "n_images": len(samples),
        "variants": {},
    }
    for variant in args.variants.split(","):
        model, processor, zeroed = build(args.checkpoint, variant)
        rows: dict[str, list[np.ndarray]] = {"correct": [], "blank": []}
        keys = []
        for sample in samples:
            with Image.open(args.eval_dir / sample["image"]) as handle:
                image = handle.convert("RGB")
            blank = Image.new("RGB", image.size, (128, 128, 128))
            input_ids, labels, data_args = reference_inputs(model, processor, sample["reference"])
            with torch.nn.attention.sdpa_kernel(torch.nn.attention.SDPBackend.MATH):
                for condition, x in (("correct", image), ("blank", blank)):
                    _, nll = score_condition(model, processor, x, input_ids, labels, data_args, 128)
                    rows[condition].append(nll.astype(np.float64))
            keys.append(sample["key"])
        out["variants"][variant] = {
            "reader_o_layers_zeroed": zeroed,
            "dtype": str(next(model.parameters()).dtype),
            **{c: summarize(v) for c, v in rows.items()},
            "per_image_correct_nll_sum": dict(
                zip(keys, (float(x.sum()) for x in rows["correct"]), strict=True)
            ),
        }
        print(
            f"[diagnose] {variant}: "
            + json.dumps({c: out["variants"][variant][c]["content_token_nll"] for c in rows}),
            flush=True,
        )
        del model
        torch.cuda.empty_cache()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(out, indent=1) + "\n")


if __name__ == "__main__":
    main()
