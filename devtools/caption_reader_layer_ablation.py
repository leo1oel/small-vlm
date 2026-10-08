"""Frozen caption-choice audit: remove reader messages, never visual construction."""

import argparse
import hashlib
import json
import time
from contextlib import contextmanager
from pathlib import Path

import torch
from caption_conditional_reader_causal_audit import reader_modules
from caption_fact_choice import score
from PIL import Image

from vlm.inference.eval import load_model, resolve_conv_mode
from vlm.utils import conversation as conversation_lib


def layer_conditions(depth):
    if depth != 28:
        raise ValueError("This preregistered audit requires 28 layers")
    all_layers = tuple(range(1, depth + 1))
    conditions = {"intact": (), "drop_all": all_layers}
    for start in (1, 8, 15, 22):
        group = tuple(range(start, start + 7))
        conditions[f"drop_{start}_{start + 6}"] = group
        conditions[f"keep_{start}_{start + 6}"] = tuple(
            layer for layer in all_layers if layer not in group
        )
    return conditions


@contextmanager
def suppress_readers(modules, layers):
    """Independent O is reader-only; zeroing it does not modify visual O."""
    if any(layer < 1 or layer > len(modules) for layer in layers):
        raise ValueError("invalid reader layer")
    handles = []
    try:
        for layer in layers:
            handles.append(
                modules[layer - 1].register_forward_hook(
                    lambda _module, _args, output: torch.zeros_like(output)
                )
            )
        yield
    finally:
        for handle in handles:
            handle.remove()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--native", action="store_true")
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--validated-smoke", type=Path)
    parser.add_argument("--single-layers", action="store_true")
    args = parser.parse_args()
    if args.validated_smoke:
        smoke = json.loads(args.validated_smoke.read_text())
        assert smoke["complete"] and len(smoke["rows"]) == 2
        assert smoke["checkpoint"] == args.checkpoint
        assert smoke["peak_cuda_gib"] < 15, "insufficient MIG memory headroom"
        assert smoke["elapsed_seconds"] * 64 < 12_000, "MIG full audit exceeds time budget"
    manifest = json.loads(args.manifest.read_text())
    samples = manifest["samples"]
    if args.limit:
        samples = samples[: args.limit]
    model, processor, _ = load_model(args.checkpoint, bf16=True)
    assert resolve_conv_mode(model.config, pretrained=args.checkpoint) == "plain"
    conversation_lib.default_conversation = conversation_lib.conv_templates["plain"]
    model.eval()
    modules = []
    conditions = {"intact": ()}
    if args.native:
        assert getattr(model.config, "source_conditional_separate_sources", False)
        assert not getattr(model.config, "source_conditional_reuse_visual_o", False)
        modules = reader_modules(model)
        conditions = layer_conditions(len(modules))
        if args.single_layers:
            conditions.update({f"drop_{layer}": (layer,) for layer in range(1, len(modules) + 1)})
            conditions["drop_1_14"] = tuple(range(1, 15))
    conditions.update({"blank": (), "shuffled": ()})
    payload = {
        "checkpoint": args.checkpoint,
        "config_sha256": hashlib.sha256(
            (Path(args.checkpoint) / "config.json").read_bytes()
        ).hexdigest(),
        "manifest_sha256": hashlib.sha256(args.manifest.read_bytes()).hexdigest(),
        "selection": manifest["selection"],
        "protocol": {
            "conditions_removed_layers": conditions,
            "intervention": "zero independent reader O output at all queries; no weights changed",
            "score": "candidate-only sum and mean logp; no target attribute in prefix",
            "limitations": "OOD ablation, informative prefixes, not free caption quality or retrained pruning performance",
            "partition": "first 64 manifest rows exploratory; final 64 confirmation; no output-based selection",
            "shuffle": "cyclic next image in full manifest, resized to original geometry",
        },
        "rows": [],
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    started = time.monotonic()
    for index, sample in enumerate(samples):
        with Image.open(sample["image"]) as source:
            original = source.convert("RGB")
        donor = manifest["samples"][(index + 1) % len(manifest["samples"])]
        with Image.open(donor["image"]) as source:
            shuffled = source.convert("RGB").resize(original.size, Image.Resampling.BICUBIC)
        images = {
            "blank": Image.new("RGB", original.size, (128, 128, 128)),
            "shuffled": shuffled,
        }
        for fact in sample["facts"]:
            row = {"image_id": sample["image_id"], **fact, "conditions": {}}
            for name, layers in conditions.items():
                with suppress_readers(modules, layers):
                    scores = {
                        choice: score(
                            model,
                            processor,
                            images.get(name, original),
                            fact["prefix"],
                            fact[choice],
                            verify=index == 0,
                        )
                        for choice in ("correct", "wrong")
                    }
                scores["margin"] = scores["correct"]["sum_logp"] - scores["wrong"]["sum_logp"]
                scores["mean_margin"] = (
                    scores["correct"]["mean_logp"] - scores["wrong"]["mean_logp"]
                )
                row["conditions"][name] = scores
            # Hooks must be removed, and intact scoring must remain unchanged.
            restored = score(model, processor, original, fact["prefix"], fact["correct"])
            assert (
                abs(restored["sum_logp"] - row["conditions"]["intact"]["correct"]["sum_logp"])
                < 1e-4
            )
            if args.native and index == 0:
                with suppress_readers(modules, conditions["drop_all"]):
                    blind = score(
                        model, processor, images["blank"], fact["prefix"], fact["correct"]
                    )
                assert (
                    abs(blind["sum_logp"] - row["conditions"]["drop_all"]["correct"]["sum_logp"])
                    < 1e-4
                ), "reader removal left an image-dependent text path"
            payload["rows"].append(row)
        payload["elapsed_seconds"] = time.monotonic() - started
        payload["peak_cuda_gib"] = torch.cuda.max_memory_allocated() / 2**30
        payload["complete"] = index + 1 == len(samples)
        args.output.write_text(json.dumps(payload, indent=2) + "\n")
        print(f"{index + 1}/{len(samples)} peak={payload['peak_cuda_gib']:.2f}GiB", flush=True)


if __name__ == "__main__":
    main()
