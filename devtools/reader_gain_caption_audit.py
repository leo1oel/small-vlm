"""Frozen image-write gain scan with disjoint selection/confirmation captions."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from attention_bridge_common import prepare_backbone_batch, run_prepared_backbone
from caption_gradient_geometry import reference_inputs, run_backbone
from PIL import Image
from reader_handoff_audit import ReaderCapture, bootstrap_mean, sha256

from vlm.inference.eval import load_model, prepare_media_inputs, resolve_conv_mode
from vlm.utils import conversation as conversation_lib


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument(
        "--eval-set",
        type=Path,
        default=Path(
            "/gpfs/scrubbed/jiawei/vision-distill-stage1/caption-visual-credit-map-20260826/eval-set-5000"
        ),
    )
    args = parser.parse_args()
    manifest = args.eval_set / "manifest.json"
    all_samples = json.loads(manifest.read_text())["samples"]
    indexes = np.linspace(0, len(all_samples) - 1, 128).round().astype(int)
    samples = [all_samples[i] for i in indexes]
    model, processor, _ = load_model(str(args.checkpoint), bf16=True)
    model.eval().requires_grad_(False)
    assert resolve_conv_mode(model.config, pretrained=str(args.checkpoint)) == "plain"
    conversation_lib.default_conversation = conversation_lib.conv_templates["plain"]
    result = {
        "checkpoint": str(args.checkpoint),
        "manifest": str(manifest),
        "manifest_sha256": sha256(manifest),
        "protocol": "128 evenly spaced existing reference captions from the training-source corpus (not certified train-disjoint); even selected indexes=64 selection, odd=64 confirmation; first128 supervised tokens; gains apply total image message only at text queries, not image rows; frozen weights; no generation correctness claim",
        "rows": [],
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    gains = (0, 0.25, 0.5, 1, 2, 4)
    capture = None
    for sample_index, sample in enumerate(samples):
        ids, labels, data_args = reference_inputs(model, processor, sample["reference"])
        supervised = labels[0].ne(data_args.ignore_index).nonzero(as_tuple=True)[0]
        stop = int(supervised[min(128, len(supervised)) - 1]) + 1
        ids, labels = ids[:, :stop], labels[:, :stop]
        with Image.open(args.eval_set / sample["image"]) as im:
            media = prepare_media_inputs(model, processor, [im.convert("RGB")], [], data_args)
        batch = prepare_backbone_batch(model, ids, torch.ones_like(ids), labels, media)
        targets = batch.labels[:, 1:]
        positions = targets[0].ne(data_args.ignore_index).nonzero(as_tuple=True)[0]
        gold = targets[0, positions]

        def nll(hidden):
            logits = model.lm_head(hidden[0, positions]).float()
            return float(torch.nn.functional.cross_entropy(logits, gold))

        if capture is None:
            uninstrumented = nll(run_backbone(model, batch))
            capture = ReaderCapture(model, query_mode="caption")
        row = {
            "key": sample["key"],
            "source_index": int(indexes[sample_index]),
            "split": "selection" if sample_index % 2 == 0 else "confirmation",
            "tokens": len(gold),
            "nll": {},
        }
        for scope, layers in [("l28", {28}), ("all", set(range(1, 29)))]:
            capture.gain_layers = layers
            for gain in gains:
                capture.gain = gain
                hidden = run_prepared_backbone(model, batch, capture).last_hidden_state
                value = nll(hidden)
                row["nll"][f"{scope}:{gain:g}"] = value
                if sample_index == 0 and gain == 1:
                    assert abs(value - uninstrumented) < 1e-5, "gain1 instrumentation changes model"
        assert abs(row["nll"]["l28:1"] - row["nll"]["all:1"]) < 1e-5
        result["rows"].append(row)
        if (sample_index + 1) % 8 == 0:
            args.output.write_text(json.dumps(result, indent=2) + "\n")
            print(f"samples {sample_index + 1}/128", flush=True)
    capture.close()
    selection = [r for r in result["rows"] if r["split"] == "selection"]
    confirmation = [r for r in result["rows"] if r["split"] == "confirmation"]
    result["summary"] = {}
    for scope in ("l28", "all"):
        best = min(gains, key=lambda g: np.mean([r["nll"][f"{scope}:{g:g}"] for r in selection]))
        gains_summary = {}
        for gain in gains:
            difference = np.array(
                [r["nll"][f"{scope}:{gain:g}"] - r["nll"][f"{scope}:1"] for r in confirmation]
            )
            gains_summary[str(gain)] = bootstrap_mean(difference, seed=20260906, resamples=10000)
        result["summary"][scope] = {
            "selected_gain": best,
            "confirmation_delta_nll_vs_gain1": gains_summary,
            "selection_rule": "lowest image-mean NLL on selection64 only; confirmation negative means better",
        }
    args.output.write_text(json.dumps(result, indent=2) + "\n")


if __name__ == "__main__":
    main()
