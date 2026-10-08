"""Bidirectional natural-image color message swap, with fixed math SDPA controls."""

import argparse
import hashlib
import json
from pathlib import Path

import torch
from caption_direction_validation import verify_generation_control
from caption_reader_message_patch import logits, reader_hooks
from caption_same_fact_diagnostic import continuation
from PIL import Image
from torch.nn.attention import SDPBackend, sdpa_kernel

from vlm.inference.eval import load_model
from vlm.utils import conversation as conversation_lib


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError(args.output)
    manifest = json.loads(args.manifest.read_text())
    model, processor, _ = load_model(args.checkpoint, bf16=True)
    model.eval()
    conversation_lib.default_conversation = conversation_lib.conv_templates["plain"]
    colors = {s["color"] for p in manifest["pairs"] for s in (p["a"], p["b"])}
    ids = {c: processor.tokenizer(" " + c, add_special_tokens=False)["input_ids"] for c in colors}
    if any(len(v) != 1 for v in ids.values()):
        raise ValueError("color log probability contrast requires single-token alternatives")
    result = {
        "checkpoint": args.checkpoint,
        "manifest": manifest,
        "manifest_sha256": hashlib.sha256(args.manifest.read_bytes()).hexdigest(),
        "backend": "math",
        "complete": False,
        "rows": [],
    }
    for pair in manifest["pairs"]:
        prefix = pair.get("prefix", manifest.get("prefix"))
        if not prefix:
            raise ValueError("each pair requires one common prefix")
        images, banks, base_logits = {}, {}, {}
        for side in ("a", "b"):
            with Image.open(Path(manifest["image_root"]) / pair[side]["image"]) as raw:
                images[side] = raw.convert("RGB")
            banks[side] = {}
            with reader_hooks(model, capture=banks[side]):
                base_logits[side] = logits(model, processor, images[side], prefix)
        for side, other in (("a", "b"), ("b", "a")):
            image = images[side]
            gray_bank = {}
            with reader_hooks(model, capture=gray_bank):
                logits(model, processor, Image.new("RGB", image.size, (128, 128, 128)), prefix)
            own_id, donor_id = ids[pair[side]["color"]][0], ids[pair[other]["color"]][0]
            row = {
                "pair": pair["id"],
                "split": pair["split"],
                "recipient": pair[side],
                "donor": pair[other],
                "prefix": prefix,
                "same_color_control": own_id == donor_id,
                "donor_calibrated": bool(base_logits[other][donor_id] > base_logits[other][own_id]),
                "recipient_calibrated": bool(
                    base_logits[side][own_id] > base_logits[side][donor_id]
                ),
                "arms": {},
            }
            arms = [("baseline", None, (), None)]
            for band in ((15, 21), (22, 28), (28, 28)):
                for mode in ("self", "zero", "gain2", "swap", "gray"):
                    bank = {"self": banks[side], "swap": banks[other], "gray": gray_bank}.get(mode)
                    arms.append(
                        (f"{mode}_{band[0]}_{band[1]}", mode, range(band[0], band[1] + 1), bank)
                    )
            for name, mode, band, bank in arms:
                patch = dict(mode=mode, band=band, bank=bank)
                with reader_hooks(model, **patch):
                    scores = logits(model, processor, image, prefix)
                with reader_hooks(model, **patch):
                    generation = continuation(
                        model,
                        processor,
                        image,
                        prefix,
                        int(scores.argmax()),
                        manifest.get("max_new_tokens", 64),
                    )
                if mode is None:
                    with reader_hooks(model):
                        repeated = continuation(
                            model,
                            processor,
                            image,
                            prefix,
                            int(scores.argmax()),
                            manifest.get("max_new_tokens", 64),
                        )
                    verify_generation_control(generation, repeated)
                elif mode == "self":
                    torch.testing.assert_close(scores, base_logits[side], atol=0, rtol=0)
                    verify_generation_control(row["arms"]["baseline"]["generation"], generation)
                logp = scores.log_softmax(-1)
                row["arms"][name] = {
                    "own_logp": float(logp[own_id]),
                    "donor_logp": float(logp[donor_id]),
                    "donor_minus_own": float(logp[donor_id] - logp[own_id]),
                    "color_logp": {c: float(logp[token[0]]) for c, token in ids.items()},
                    "generation": generation,
                }
            result["rows"].append(row)
            args.output.write_text(json.dumps(result, indent=2) + "\n")
            print(pair["id"], side, "complete", flush=True)
    result["complete"] = True
    args.output.write_text(json.dumps(result, indent=2) + "\n")


if __name__ == "__main__":
    with sdpa_kernel(SDPBackend.MATH):
        main()
