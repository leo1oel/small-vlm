"""Explicit-prefix fact querying; plain caption templates must not drop the QA text."""

import argparse
import hashlib
import json
from pathlib import Path

import torch
from caption_fact_choice import score
from caption_gradient_geometry import reference_inputs
from PIL import Image

from vlm.inference.eval import load_model, prepare_media_inputs, resolve_conv_mode
from vlm.utils import conversation as conversation_lib


def explicit_prefix_ids(model, processor, prefix):
    ids, labels, data_args = reference_inputs(model, processor, prefix)
    eos = processor.tokenizer.eos_token_id
    if data_args.plain_caption_terminal != "eos" or int(ids[0, -1]) != eos:
        raise ValueError("explicit-prefix generation requires one appended EOS")
    text_ids = processor.tokenizer(prefix, add_special_tokens=False)["input_ids"]
    supervised = labels[labels.ne(data_args.ignore_index)].tolist()
    if supervised != text_ids + [eos]:
        raise ValueError("caption preprocessing changed explicit prefix or supervision")
    return ids[:, :-1], data_args


@torch.inference_mode()
def continuation(model, processor, image, prefix, expected_first, max_new_tokens=16):
    ids, data_args = explicit_prefix_ids(model, processor, prefix)
    media = prepare_media_inputs(model, processor, [image], [], data_args)
    output = model.generate(
        ids,
        attention_mask=torch.ones_like(ids),
        do_sample=False,
        num_beams=1,
        max_new_tokens=max_new_tokens,
        use_cache=True,
        pad_token_id=processor.tokenizer.pad_token_id,
        eos_token_id=processor.tokenizer.eos_token_id,
        **media,
    )
    tokens = output[0].tolist()
    if not tokens or tokens[0] != expected_first:
        raise RuntimeError(
            f"cached generation / teacher-forced first token mismatch: {tokens[:1]} != {expected_first}"
        )
    return {
        "text": processor.tokenizer.decode(tokens, skip_special_tokens=True),
        "token_ids": tokens,
        "first_token_verified": True,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--label", required=True)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--num-shards", type=int, default=1)
    parser.add_argument("--shard-index", type=int, default=0)
    args = parser.parse_args()
    if not 0 <= args.shard_index < args.num_shards:
        raise ValueError("invalid shard index")
    manifest = json.loads(args.manifest.read_text())
    samples = manifest["samples"]
    max_new_tokens = manifest.get("max_new_tokens", 16)
    model, processor, _ = load_model(args.checkpoint, bf16=True)
    assert resolve_conv_mode(model.config, pretrained=args.checkpoint) == "plain"
    conversation_lib.default_conversation = conversation_lib.conv_templates["plain"]
    model.eval()
    result = {
        "checkpoint": args.checkpoint,
        "label": args.label,
        "manifest_sha256": hashlib.sha256(args.manifest.read_bytes()).hexdigest(),
        "manifest": str(args.manifest),
        "shard_index": args.shard_index,
        "num_shards": args.num_shards,
        "max_new_tokens": max_new_tokens,
        "complete": False,
        "rows": [],
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    for index in range(args.shard_index, len(samples), args.num_shards):
        sample = samples[index]
        donor = samples[(index + 1) % len(samples)]
        with Image.open(sample["image"]) as im:
            correct = im.convert("RGB")
        with Image.open(donor["image"]) as im:
            shuffled = im.convert("RGB").resize(correct.size, Image.Resampling.BICUBIC)
        images = {
            "correct": correct,
            "shuffled": shuffled,
            "blank": Image.new("RGB", correct.size, (128, 128, 128)),
        }
        for fact in sample["facts"]:
            if "prefixes" in fact:
                prefixes = fact["prefixes"]
            else:
                prefixes = {
                    "caption": fact["caption_prefix"],
                    "question": f"Question: {fact['question']}\nAnswer:",
                }
            row = {
                "image_id": sample["image_id"],
                "split": sample["split"],
                "donor_image_id": donor["image_id"],
                "fact": fact,
                "formats": {},
            }
            for form, prefix in prefixes.items():
                conditions = {}
                for name, image in images.items():
                    candidates = {
                        c: score(
                            model,
                            processor,
                            image,
                            prefix,
                            " " + fact[c],
                            verify=not result["rows"] and name == "correct" and c == "correct",
                        )
                        for c in ("correct", "wrong")
                    }
                    candidates["margin"] = (
                        candidates["correct"]["sum_logp"] - candidates["wrong"]["sum_logp"]
                    )
                    candidates["mean_margin"] = (
                        candidates["correct"]["mean_logp"] - candidates["wrong"]["mean_logp"]
                    )
                    candidates["generation"] = continuation(
                        model,
                        processor,
                        image,
                        prefix,
                        candidates["correct"]["first_token_argmax_id"],
                        max_new_tokens=max_new_tokens,
                    )
                    conditions[name] = candidates
                row["formats"][form] = conditions
            result["rows"].append(row)
            args.output.write_text(json.dumps(result, indent=2, ensure_ascii=False) + "\n")
            print(
                args.label,
                sample["image_id"],
                fact["item_index"],
                {f: round(c["correct"]["margin"], 3) for f, c in row["formats"].items()},
                flush=True,
            )
    result["complete"] = True
    result["max_cuda_memory_gib"] = torch.cuda.max_memory_allocated() / 2**30
    args.output.write_text(json.dumps(result, indent=2, ensure_ascii=False) + "\n")


if __name__ == "__main__":
    main()
