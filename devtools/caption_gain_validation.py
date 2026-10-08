"""Fixed-band gain transfer on the pre-existing image-disjoint validation split."""

import argparse
import hashlib
import json
from pathlib import Path

from caption_reader_message_patch import logits, reader_hooks
from caption_same_fact_diagnostic import continuation
from PIL import Image

from vlm.inference.eval import load_model
from vlm.utils import conversation as conversation_lib


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--shard", type=int, choices=[0, 1], required=True)
    args = parser.parse_args()
    samples = json.loads(args.manifest.read_text())["samples"]
    model, processor, _ = load_model(args.checkpoint, bf16=True)
    model.eval()
    if model.config.conversation_version != "plain":
        raise ValueError("requires plain checkpoint")
    conversation_lib.default_conversation = conversation_lib.conv_templates["plain"]
    result = {
        "checkpoint": args.checkpoint,
        "manifest_sha256": hashlib.sha256(args.manifest.read_bytes()).hexdigest(),
        "protocol": "validation split only; caption prefix; prefill final-row gain only; 64 greedy tokens",
        "shard": args.shard,
        "complete": False,
        "rows": [],
    }
    selected = [(i, s) for i, s in enumerate(samples) if s["split"] == "validation"]
    for index, sample in selected[args.shard :: 2]:
        if sample["image_id"] == "DK030.jpg":
            raise ValueError("discovery image in validation split")
        donor = samples[(index + 1) % len(samples)]
        with Image.open(sample["image"]) as raw:
            image = raw.convert("RGB")
        with Image.open(donor["image"]) as raw:
            wrong = raw.convert("RGB").resize(image.size, Image.Resampling.BICUBIC)
        for fact in sample["facts"]:
            row = {
                "image_id": sample["image_id"],
                "fact": fact,
                "donor": donor["image_id"],
                "arms": {},
            }
            prefix = fact["caption_prefix"]
            for arm, band in [
                ("baseline", ()),
                ("gain15_21", range(15, 22)),
                ("gain22_28", range(22, 29)),
            ]:
                conditions = {}
                for condition, recipient in [
                    ("correct", image),
                    ("shuffled", wrong),
                    ("gray", Image.new("RGB", image.size, (128, 128, 128))),
                ]:
                    patch = dict(mode="gain2" if band else None, band=band)
                    with reader_hooks(model, **patch):
                        scores = logits(model, processor, recipient, prefix)
                    with reader_hooks(model, **patch):
                        generated = continuation(
                            model, processor, recipient, prefix, int(scores.argmax()), 64
                        )
                    conditions[condition] = generated
                row["arms"][arm] = conditions
            result["rows"].append(row)
            args.output.write_text(json.dumps(result, indent=2, ensure_ascii=False) + "\n")
            print(
                sample["image_id"],
                fact["item_index"],
                {a: c["correct"]["text"][:90] for a, c in row["arms"].items()},
                flush=True,
            )
    result["complete"] = True
    args.output.write_text(json.dumps(result, indent=2, ensure_ascii=False) + "\n")


if __name__ == "__main__":
    main()
