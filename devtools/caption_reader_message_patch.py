"""Prefill-only reader-message intervention at a fixed caption continuation site."""

import argparse
import hashlib
import json
from contextlib import contextmanager
from pathlib import Path

import torch
from caption_same_fact_diagnostic import continuation, explicit_prefix_ids
from PIL import Image

from vlm.inference.eval import load_model, prepare_media_inputs
from vlm.utils import conversation as conversation_lib


def replace_message(recipient, donor, mode):
    if mode == "gain2":
        return recipient * 2
    if mode == "zero":
        return torch.zeros_like(recipient)
    if mode == "self":
        return donor.to(recipient)
    donor = donor.float()
    if donor.norm() == 0:
        raise ValueError("zero donor cannot define a direction")
    return (donor * (recipient.float().norm() / donor.norm())).to(recipient)


@contextmanager
def reader_hooks(model, *, bank=None, mode=None, band=(), capture=None):
    handles = []
    calls = {}

    def hook_for(index):
        def hook(module, inputs, output):
            # Each generate call invokes this once at prefill and then at cached decode.
            calls[index] = calls.get(index, 0) + 1
            if calls[index] != 1:
                return output
            if output.ndim != 3 or output.shape[0] != 1 or output.shape[1] <= 1:
                raise ValueError("expected full single-example prefill")
            if capture is not None:
                capture[index] = output[0, -1].detach().clone()
            if mode is not None and index in band:
                changed = output.clone()
                donor = bank[index] if bank is not None else output[0, -1]
                changed[0, -1] = replace_message(output[0, -1], donor, mode)
                return changed
            return output

        return hook

    try:
        for index, layer in enumerate(model.model.layers, start=1):
            attn = layer.self_attn
            if not attn._source_conditional_separate_sources:
                raise ValueError("requires source-separated reader")
            if attn._source_conditional_reuse_visual_o or attn._source_shared_reader_o is not None:
                raise ValueError("audit expects per-layer independent reader O")
            if hasattr(attn, "conditional_image_output_scale"):
                raise ValueError("audit expects no post-projection scaling")
            handles.append(attn.conditional_image_o_proj.register_forward_hook(hook_for(index)))
        yield
        if set(calls) != set(range(1, len(model.model.layers) + 1)):
            raise RuntimeError("reader hooks did not execute in every layer")
    finally:
        for handle in handles:
            handle.remove()


@torch.inference_mode()
def logits(model, processor, image, prefix):
    ids, args = explicit_prefix_ids(model, processor, prefix)
    media = prepare_media_inputs(model, processor, [image], [], args)
    return (
        model(input_ids=ids, attention_mask=torch.ones_like(ids), use_cache=False, **media)
        .logits[0, -1]
        .float()
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--gray-recipient", action="store_true")
    parser.add_argument("--intro-control", action="store_true")
    args = parser.parse_args()
    manifest = json.loads(args.manifest.read_text())
    sample = next(s for s in manifest["samples"] if s["image_id"] == "DK030.jpg")
    fact = sample["facts"][0]
    with Image.open(sample["image"]) as raw:
        image = raw.convert("RGB")
    with Image.open(
        next(s["image"] for s in manifest["samples"] if s["image_id"] == "TI016.png")
    ) as raw:
        wrong = raw.convert("RGB").resize(image.size, Image.Resampling.BICUBIC)
    model, processor, _ = load_model(args.checkpoint, bf16=True)
    model.eval()
    if model.config.conversation_version != "plain":
        raise ValueError("requires plain caption model")
    conversation_lib.default_conversation = conversation_lib.conv_templates["plain"]
    prefix = fact["prefixes"]["original"]
    if args.intro_control:
        if not prefix.startswith("This is a "):
            raise ValueError("intro control must be an exact original prefix")
        prefix = "This is a"
    reset = fact["prefixes"]["sentence_reset"]
    recipient = Image.new("RGB", image.size, (128, 128, 128)) if args.gray_recipient else image
    banks = {}
    for name, source_image, source_prefix in [
        ("self", recipient, prefix),
        ("reset", image, reset),
        ("gray", Image.new("RGB", image.size, (128, 128, 128)), reset),
        ("wrong", wrong, reset),
    ]:
        banks[name] = {}
        with reader_hooks(model, capture=banks[name]):
            logits(model, processor, source_image, source_prefix)
    result = {
        "checkpoint": args.checkpoint,
        "manifest_sha256": hashlib.sha256(args.manifest.read_bytes()).hexdigest(),
        "image_id": sample["image_id"],
        "gray_recipient": args.gray_recipient,
        "intro_control": args.intro_control,
        "prefix": prefix,
        "intervention": "post-reader-O, last prefix row, first prefill only; no decode patch",
        "complete": False,
        "rows": [],
    }
    bands = [(1, 7), (8, 14), (15, 21), (22, 28), (1, 28)]
    experiments = [("baseline", None)] + [
        (mode, band)
        for band in bands
        for mode in ["self", "zero", "gain2", "reset", "gray", "wrong"]
    ]
    color_ids = {
        c: processor.tokenizer(" " + c, add_special_tokens=False)["input_ids"]
        for c in ["white", "black"]
    }
    if any(len(ids) != 1 for ids in color_ids.values()):
        raise ValueError("color log-odds assumes one-token alternatives")
    baseline = None
    for mode, bounds in experiments:
        band = range(bounds[0], bounds[1] + 1) if bounds else ()
        patch = dict(mode=None if mode == "baseline" else mode, band=band, bank=banks.get(mode))
        with reader_hooks(model, **patch):
            scores = logits(model, processor, recipient, prefix)
        if mode == "baseline":
            baseline = scores
        if mode == "self":
            torch.testing.assert_close(scores, baseline, atol=0, rtol=0)
        with reader_hooks(model, **patch):
            generated = continuation(model, processor, recipient, prefix, int(scores.argmax()), 64)
        row = {
            "mode": mode,
            "band": bounds,
            "white_minus_black_logit": float(
                scores[color_ids["white"][0]] - scores[color_ids["black"][0]]
            ),
            "top5": processor.tokenizer.convert_ids_to_tokens(scores.topk(5).indices.tolist()),
            "generation": generated,
        }
        result["rows"].append(row)
        args.output.write_text(json.dumps(result, indent=2, ensure_ascii=False) + "\n")
        print(mode, bounds, row["white_minus_black_logit"], generated["text"][:100], flush=True)
    result["complete"] = True
    args.output.write_text(json.dumps(result, indent=2, ensure_ascii=False) + "\n")


if __name__ == "__main__":
    main()
