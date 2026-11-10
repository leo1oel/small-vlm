"""What the two-pass model predicts at the first caption positions of COCO-1000.

For the first --limit references, on the two-pass path in fp32 and through the COCO scorer's
input construction (reference_inputs, prepare_backbone_batch, run_backbone), records at
target positions 0..--positions-1 the target token, its NLL, and the model's top-5 tokens
with their probabilities, plus a summary of the most frequent top-1 token per position.

  PYTHONPATH=$PWD/src:$PWD/devtools python experiments/2026-11-10-sma65-tillicum-readout/diagnose_positions.py \
      <checkpoint> <coco-1000 dir> <output.json> [--limit 100] [--positions 4]
"""

from __future__ import annotations

import argparse
import collections
import json
from pathlib import Path
from typing import Any

import torch
import torch.nn.functional as torch_functional
from attention_bridge_common import prepare_backbone_batch
from caption_gradient_geometry import reference_inputs, run_backbone
from PIL import Image

from vlm.inference.eval import (
    load_model,
    prepare_media_inputs,
    resolve_conv_mode,
    set_self_distill_eval_path,
)
from vlm.utils import conversation as conversation_lib


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("eval_dir", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--limit", type=int, default=100)
    parser.add_argument("--positions", type=int, default=4)
    args = parser.parse_args()
    model, processor, _ = load_model(str(args.checkpoint), bf16=False)
    mode = resolve_conv_mode(model.config, pretrained=str(args.checkpoint))
    conversation_lib.default_conversation = conversation_lib.conv_templates[mode]
    model.eval()
    set_self_distill_eval_path(model, "two_pass")
    tokenizer = processor.tokenizer
    ignore_index = int(getattr(model.config, "ignore_index", -100))
    samples = json.loads((args.eval_dir / "manifest.json").read_text())["samples"][: args.limit]
    rows: list[dict[str, Any]] = []
    top1: list[collections.Counter[str]] = [collections.Counter() for _ in range(args.positions)]
    for sample in samples:
        with Image.open(args.eval_dir / sample["image"]) as handle:
            image = handle.convert("RGB")
        input_ids, labels, data_args = reference_inputs(model, processor, sample["reference"])
        media = prepare_media_inputs(model, processor, [image], [], data_args)
        batch = prepare_backbone_batch(model, input_ids, torch.ones_like(input_ids), labels, media)
        assert batch.labels is not None
        shifted = torch_functional.pad(batch.labels, (0, 1), value=ignore_index)[..., 1:]
        valid = shifted[0].ne(ignore_index) & batch.valid_mask[0]
        positions = valid.nonzero(as_tuple=True)[0][: args.positions]
        targets = shifted[0, positions]
        with (
            torch.inference_mode(),
            torch.nn.attention.sdpa_kernel(torch.nn.attention.SDPBackend.MATH),
        ):
            hidden = run_backbone(model, batch)[0, positions]
            logp = torch.log_softmax(model.lm_head(hidden).float(), dim=-1)
        entry: dict[str, Any] = {
            "key": sample["key"],
            "reference": sample["reference"],
            "positions": [],
        }
        for p in range(len(positions)):
            values, ids = logp[p].topk(5)
            words = [tokenizer.decode([int(i)]) for i in ids]
            top1[p][words[0]] += 1
            entry["positions"].append(
                {
                    "target": tokenizer.decode([int(targets[p])]),
                    "nll": float(-logp[p, targets[p]]),
                    "top5": [
                        [w, round(float(v.exp()), 4)] for w, v in zip(words, values, strict=True)
                    ],
                }
            )
        rows.append(entry)
    summary = [
        {
            "position": p,
            "mean_nll": sum(r["positions"][p]["nll"] for r in rows) / len(rows),
            "top1_most_common": top1[p].most_common(8),
        }
        for p in range(args.positions)
    ]
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps({"checkpoint": str(args.checkpoint), "summary": summary, "rows": rows}, indent=1)
        + "\n"
    )
    print(json.dumps(summary, indent=1), flush=True)


if __name__ == "__main__":
    main()
