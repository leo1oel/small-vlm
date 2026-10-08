"""Score fixed caption-prefix fact alternatives; diagnostic only, never training."""

import argparse
import gc
import json
from pathlib import Path

import torch
from attention_bridge_common import prepare_backbone_batch
from caption_gradient_geometry import reference_inputs, run_backbone
from PIL import Image

from vlm.inference.eval import load_model, prepare_media_inputs, resolve_conv_mode
from vlm.utils import conversation as conversation_lib


@torch.inference_mode()
def score(model, processor, image, prefix, candidate, verify=False):
    text = prefix + candidate
    prefix_ids = processor.tokenizer(prefix, add_special_tokens=False)["input_ids"]
    text_ids = processor.tokenizer(text, add_special_tokens=False)["input_ids"]
    if text_ids[: len(prefix_ids)] != prefix_ids or len(text_ids) <= len(prefix_ids):
        raise ValueError("candidate changes prefix tokenization or is empty")
    ids, labels, data_args = reference_inputs(model, processor, text)
    media = prepare_media_inputs(model, processor, [image], [], data_args)
    batch = prepare_backbone_batch(model, ids, torch.ones_like(ids), labels, media)
    shifted = batch.labels[0, 1:]
    positions = shifted.ne(data_args.ignore_index).nonzero(as_tuple=True)[0]
    gold = shifted[positions]
    if gold[: len(text_ids)].tolist() != text_ids:
        raise ValueError("reference targets do not match exact caption token IDs")
    selected = positions[len(prefix_ids) : len(text_ids)]
    targets = gold[len(prefix_ids) : len(text_ids)]
    hidden = run_backbone(model, batch)
    logits = model.lm_head(hidden[0, selected]).float()
    error = None
    if verify:
        # Check helper routing against the actual top-level inference forward.
        ordinary = model(
            input_ids=ids, attention_mask=torch.ones_like(ids), use_cache=False, **media
        )
        reference_logits = ordinary.logits[0, selected].float()
        error = float((logits - reference_logits).abs().max())
        torch.testing.assert_close(logits, reference_logits, atol=1e-3, rtol=1e-3)
    logp = logits.log_softmax(-1).gather(-1, targets[:, None]).squeeze(-1).tolist()
    return {
        "token_ids": targets.tolist(),
        "token_logp": logp,
        "first_token_rank": int((logits[0] > logits[0, targets[0]]).sum()) + 1,
        "first_token_argmax_id": int(logits[0].argmax()),
        "first_token_top5": processor.tokenizer.convert_ids_to_tokens(
            logits[0].topk(5).indices.tolist()
        ),
        "sum_logp": sum(logp),
        "mean_logp": sum(logp) / len(logp),
        "prefix_token_ids": prefix_ids,
        "forward_max_abs_error": error,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--model", action="append", required=True, help="LABEL=CHECKPOINT")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    manifest = json.loads(args.manifest.read_text())
    samples = manifest["samples"]
    images = []
    for sample in samples:
        with Image.open(sample["image"]) as image:
            images.append(image.convert("RGB"))
    payload = {
        "manifest": manifest,
        "protocol": {
            "selection": "visually checked external-win cases; exploratory, not representative",
            "score": "candidate continuation log probability, excludes prefix and terminal",
            "controls": "cyclic donor resized to original dimensions; uniform gray image",
            "limitations": "forced choices and informative prefixes are easier than free generation; multi-token summed scores have length bias; mean scores also reported",
        },
        "models": [],
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    for spec in args.model:
        label, checkpoint = spec.split("=", 1)
        model, processor, _ = load_model(checkpoint, bf16=True)
        if resolve_conv_mode(model.config, pretrained=checkpoint) != "plain":
            raise ValueError("only plain caption checkpoints supported")
        conversation_lib.default_conversation = conversation_lib.conv_templates["plain"]
        model.eval()
        result = {"label": label, "checkpoint": checkpoint, "rows": []}
        payload["models"].append(result)
        for index, sample in enumerate(samples):
            original = images[index]
            conditions = {
                "correct": original,
                "shuffled": images[(index + 1) % len(images)].resize(
                    original.size, Image.Resampling.BICUBIC
                ),
                "blank": Image.new("RGB", original.size, (128, 128, 128)),
            }
            for fact in sample["facts"]:
                row = {"image_id": sample["image_id"], **fact, "conditions": {}}
                for condition, image in conditions.items():
                    scores = {
                        name: score(
                            model,
                            processor,
                            image,
                            fact["prefix"],
                            fact[name],
                            verify=not result["rows"]
                            and condition == "correct"
                            and name == "correct",
                        )
                        for name in ("correct", "wrong")
                    }
                    scores["margin"] = scores["correct"]["sum_logp"] - scores["wrong"]["sum_logp"]
                    scores["mean_margin"] = (
                        scores["correct"]["mean_logp"] - scores["wrong"]["mean_logp"]
                    )
                    row["conditions"][condition] = scores
                result["rows"].append(row)
                print(
                    label,
                    sample["image_id"],
                    fact["kind"],
                    {k: round(v["margin"], 3) for k, v in row["conditions"].items()},
                    flush=True,
                )
                args.output.write_text(json.dumps(payload, indent=2) + "\n")
        del model, processor
        gc.collect()
        torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
