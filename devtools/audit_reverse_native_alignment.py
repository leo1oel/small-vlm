"""Audit a reverse-native smoke checkpoint and its ordinary inference route."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from PIL import Image
from safetensors import safe_open

from vlm.inference.eval import generate_response, load_model, resolve_conv_mode


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("--image", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--expected-step", type=int, required=True)
    return parser.parse_args()


def checkpoint_keys(checkpoint: Path) -> set[str]:
    keys: set[str] = set()
    for shard in sorted(checkpoint.glob("*.safetensors")):
        with safe_open(shard, framework="pt", device="cpu") as handle:
            overlap = keys.intersection(handle.keys())
            if overlap:
                raise RuntimeError(f"duplicate checkpoint tensors: {sorted(overlap)[:4]}")
            keys.update(handle.keys())
    if not keys:
        raise FileNotFoundError(f"no safetensors weights in {checkpoint}")
    return keys


def main() -> None:
    args = parse_args()
    trainer_state = json.loads((args.checkpoint / "trainer_state.json").read_text())
    if int(trainer_state["global_step"]) != args.expected_step:
        raise AssertionError(
            f"expected checkpoint step {args.expected_step}, got {trainer_state['global_step']}"
        )
    keys = checkpoint_keys(args.checkpoint)
    forbidden = sorted(
        key
        for key in keys
        if "reverse_native" in key or "native_alignment" in key or "predictor" in key
    )
    if forbidden:
        raise AssertionError(
            f"training-only reverse modules leaked into checkpoint: {forbidden[:8]}"
        )

    model, processor, model_info = load_model(str(args.checkpoint), bf16=True)
    if hasattr(model, "_reverse_native_teacher"):
        raise AssertionError("frozen Stage-1 teacher leaked into the inference model")
    if not bool(getattr(model.config, "reverse_native_alignment", False)):
        raise AssertionError("checkpoint lost the reverse-native training provenance flag")
    if getattr(model.model, "vision_model", None) is not None:
        raise AssertionError("strict-native checkpoint unexpectedly has an external vision tower")
    if int(getattr(model.config, "vision_distill_transplant_num_layers", 0)) != 28:
        raise AssertionError("strict-native checkpoint must retain all 28 integrated layers")
    if str(getattr(model.config, "plain_caption_terminal", "")) != "eos":
        raise AssertionError("strict-native checkpoint must use true EOS caption supervision")

    with Image.open(args.image) as source:
        image = source.convert("RGB")
    caption = generate_response(
        model,
        processor,
        query="<image>",
        images=image,
        conv_mode=resolve_conv_mode(model.config, pretrained=str(args.checkpoint)),
        temperature=0.0,
        max_new_tokens=32,
    )
    payload = {
        "checkpoint": str(args.checkpoint.resolve()),
        "global_step": int(trainer_state["global_step"]),
        "alternating_ce_updates": (args.expected_step + 1) // 2,
        "alternating_reverse_updates": args.expected_step // 2,
        "inference_has_teacher": False,
        "inference_parameter_keys": len(keys),
        "model_info": model_info,
        "generation": caption,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(payload, indent=2) + "\n")
    print(json.dumps(payload, indent=2))


if __name__ == "__main__":
    main()
