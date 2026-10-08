"""Separate repeated-decode nondeterminism from cross-path self-message substitution."""

import argparse
import json
from contextlib import nullcontext
from pathlib import Path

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
    sample = next(
        s for s in json.loads(args.manifest.read_text())["samples"] if s["image_id"] == "PA057.jpeg"
    )
    image = Image.open(sample["image"]).convert("RGB")
    model, processor, _ = load_model(args.checkpoint, bf16=True)
    model.eval()
    conversation_lib.default_conversation = conversation_lib.conv_templates["plain"]
    result = {
        "checkpoint": args.checkpoint,
        "image": sample["image"],
        "complete": False,
        "rows": [],
    }
    for backend in ("default", "math"):
        context = nullcontext() if backend == "default" else sdpa_kernel(SDPBackend.MATH)
        with context:
            for prefix, budget in ((sample["facts"][0]["caption_prefix"], 64), ("", 1024)):
                uncached = {}
                with reader_hooks(model, capture=uncached):
                    scores = logits(model, processor, image, prefix)
                cached = {}
                with reader_hooks(model, capture=cached):
                    baseline = continuation(
                        model, processor, image, prefix, int(scores.argmax()), budget
                    )
                row = {
                    "backend": backend,
                    "prefix": prefix,
                    "baseline": baseline,
                    "message_max_abs_diff": {
                        str(k): float((uncached[k].float() - cached[k].float()).abs().max())
                        for k in cached
                    },
                    "runs": {},
                }
                for name, bank, mode in (
                    ("repeat", None, None),
                    ("clone_noop", None, "self"),
                    ("uncached_self", uncached, "self"),
                    ("cached_self", cached, "self"),
                ):
                    with reader_hooks(model, bank=bank, mode=mode, band=range(15, 29)):
                        gen = continuation(
                            model, processor, image, prefix, int(scores.argmax()), budget
                        )
                    a, b = baseline["token_ids"], gen["token_ids"]
                    mismatch = next((i for i, (x, y) in enumerate(zip(a, b)) if x != y), None)
                    if mismatch is None and len(a) != len(b):
                        mismatch = min(len(a), len(b))
                    row["runs"][name] = {"first_divergence": mismatch, "generation": gen}
                result["rows"].append(row)
                args.output.write_text(json.dumps(result, indent=2) + "\n")
                print(
                    backend,
                    repr(prefix),
                    "message delta",
                    max(row["message_max_abs_diff"].values()),
                    {k: v["first_divergence"] for k, v in row["runs"].items()},
                    flush=True,
                )
    result["complete"] = True
    args.output.write_text(json.dumps(result, indent=2) + "\n")


if __name__ == "__main__":
    main()
