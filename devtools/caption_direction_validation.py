"""Fixed-band, equal-norm reader direction transfer; no training or answer donors."""

import argparse
import hashlib
import json
from pathlib import Path

import torch
from caption_reader_message_patch import logits, reader_hooks
from caption_same_fact_diagnostic import continuation
from PIL import Image
from torch.nn.attention import SDPBackend, sdpa_kernel

from vlm.inference.eval import load_model
from vlm.utils import conversation as conversation_lib


def experiments():
    yield "baseline", None, (), None
    for start, end in ((15, 21), (22, 28)):
        for mode in ("self", "zero", "gain2", "correct", "gray", "wrong"):
            yield f"{mode}_{start}_{end}", mode, tuple(range(start, end + 1)), mode


def donor_prefix(fact):
    # Change the context, not the requested fact; never concatenate gold/foil answers.
    prefix = fact["caption_prefix"]
    return "In this image, " + prefix[0].lower() + prefix[1:]


def verify_generation_control(baseline, generated):
    if baseline["token_ids"] != generated["token_ids"]:
        raise RuntimeError(
            "generation control diverged beyond first token; reject causal comparison"
        )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--shard", type=int, choices=(0, 1), required=True)
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError(args.output)
    samples = json.loads(args.manifest.read_text())["samples"]
    selected = [(i, s) for i, s in enumerate(samples) if s["split"] == "validation"]
    if any(s["image_id"] == "DK030.jpg" for _, s in selected):
        raise ValueError("discovery image in validation")
    model, processor, _ = load_model(args.checkpoint, bf16=True)
    model.eval()
    if model.config.conversation_version != "plain":
        raise ValueError("requires plain caption model")
    if not model.config.plain_caption_read_token:
        raise ValueError("empty-prefix intervention requires a text read token after image rows")
    conversation_lib.default_conversation = conversation_lib.conv_templates["plain"]
    result = {
        "checkpoint": args.checkpoint,
        "manifest": str(args.manifest),
        "manifest_sha256": hashlib.sha256(args.manifest.read_bytes()).hexdigest(),
        "script_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        "sdpa_backend": "math only; all capture, forward and generation calls",
        "generation_controls": "repeated baseline and self substitutions must match entire token sequence",
        "protocol": "post-O last-prefill-row only; fixed bands; 64 greedy tokens at fact prefix, 1024 at empty caption prefix",
        "limitations": "previously inspected validation set; donor specifies target but no answer; not a deployable caption method or O-weight isolation",
        "shard": args.shard,
        "complete": False,
        "rows": [],
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    for index, sample in selected[args.shard :: 2]:
        donor = samples[(index + 1) % len(samples)]
        with Image.open(sample["image"]) as raw:
            image = raw.convert("RGB")
        with Image.open(donor["image"]) as raw:
            wrong = raw.convert("RGB").resize(image.size, Image.Resampling.BICUBIC)
        gray = Image.new("RGB", image.size, (128, 128, 128))
        for fact in sample["facts"]:
            reset = donor_prefix(fact)
            banks = {}
            for name, source in (("correct", image), ("gray", gray), ("wrong", wrong)):
                banks[name] = {}
                with reader_hooks(model, capture=banks[name]):
                    logits(model, processor, source, reset)
            for context, prefix, budget in (
                ("fact", fact["caption_prefix"], 64),
                ("caption", "", 1024),
            ):
                banks["self"] = {}
                with reader_hooks(model, capture=banks["self"]):
                    baseline = logits(model, processor, image, prefix)
                row = {
                    "image_id": sample["image_id"],
                    "fact": fact,
                    "wrong_image_id": donor["image_id"],
                    "donor_prefix": reset,
                    "context": context,
                    "prefix": prefix,
                    "arms": {},
                }
                for name, mode, band, bank_name in experiments():
                    patch = dict(mode=mode, band=band, bank=banks.get(bank_name))
                    with reader_hooks(model, **patch):
                        scores = logits(model, processor, image, prefix)
                    if mode in (None, "self"):
                        torch.testing.assert_close(scores, baseline, atol=0, rtol=0)
                    with reader_hooks(model, **patch):
                        generated = continuation(
                            model, processor, image, prefix, int(scores.argmax()), budget
                        )
                    if mode is None:
                        with reader_hooks(model):
                            repeated = continuation(
                                model, processor, image, prefix, int(scores.argmax()), budget
                            )
                        verify_generation_control(generated, repeated)
                        row["repeated_baseline_exact"] = True
                    elif mode == "self":
                        verify_generation_control(row["arms"]["baseline"], generated)
                        generated["self_sequence_exact"] = True
                    row["arms"][name] = generated
                result["rows"].append(row)
                args.output.write_text(json.dumps(result, indent=2, ensure_ascii=False) + "\n")
                print(sample["image_id"], fact["item_index"], context, "complete", flush=True)
    result["complete"] = True
    result["max_cuda_memory_gib"] = torch.cuda.max_memory_allocated() / 2**30
    args.output.write_text(json.dumps(result, indent=2, ensure_ascii=False) + "\n")


if __name__ == "__main__":
    with sdpa_kernel(SDPBackend.MATH):
        main()
