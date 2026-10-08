"""Audit a visual-effect smoke checkpoint and its ordinary inference route."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from PIL import Image
from safetensors import safe_open

from vlm.inference.eval import generate_response, load_model, resolve_conv_mode

APPROVED_STAGE1 = Path(
    "/gpfs/scrubbed/jiawei/vision-distill-stage1/"
    "campaign-siglip2-naflex-imagenet-10ep-arm-c-copy-layerwise-w02-fixed/"
    "checkpoint-12520"
)
APPROVED_TEACHER = Path(
    "/gpfs/scrubbed/jiawei/vision-distill-stage1/"
    "caption-qwen3-0.6b-siglip2-so400m-naflex-1m/checkpoint-22667"
)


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
        key for key in keys if "visual_effect" in key or "teacher" in key or "predictor" in key
    )
    if forbidden:
        raise AssertionError(f"training-only visual-effect state leaked: {forbidden[:8]}")

    model, processor, model_info = load_model(str(args.checkpoint), bf16=True)
    if hasattr(model, "_visual_effect_teacher"):
        raise AssertionError("external teacher leaked into the inference model")
    if not bool(getattr(model.config, "visual_effect_distill", False)):
        raise AssertionError("checkpoint lost visual-effect training provenance")
    if Path(str(model.config.visual_effect_teacher_checkpoint)).resolve() != APPROVED_TEACHER:
        raise AssertionError("checkpoint names the wrong visual-effect teacher")
    if Path(str(model.config.vision_distill_transplant_checkpoint)).resolve() != APPROVED_STAGE1:
        raise AssertionError("checkpoint names the wrong Stage-1 transplant")
    if getattr(model.model, "vision_model", None) is not None:
        raise AssertionError("strict-native checkpoint unexpectedly has an external vision tower")
    if int(getattr(model.config, "vision_distill_transplant_num_layers", 0)) != 28:
        raise AssertionError("strict-native checkpoint must retain all 28 integrated layers")
    if str(getattr(model.config, "plain_caption_terminal", "")) != "eos":
        raise AssertionError("strict-native checkpoint must use true EOS caption supervision")
    if getattr(model, "visual_aux_head", None) is not None:
        raise AssertionError("visual-effect arm must not add a private prediction head")
    if getattr(model, "continued_distill_projection", None) is not None:
        raise AssertionError("visual-effect arm must not retain a distillation readout")
    if any(hasattr(layer, "pre_attention_visual_ffn") for layer in model.model.layers):
        raise AssertionError("visual-effect arm unexpectedly contains dual Visual FFNs")
    visual_ffn_layers = sum(int(hasattr(layer.mlp, "mlp_visual")) for layer in model.model.layers)
    if visual_ffn_layers != 28:
        raise AssertionError(
            f"expected one post-attention Visual FFN in all 28 layers, got {visual_ffn_layers}"
        )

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
        "losses": ["caption_ce", "visual_effect"],
        "inference_has_teacher": False,
        "inference_has_private_head": False,
        "inference_parameter_keys": len(keys),
        "strict_native_layers": 28,
        "single_visual_ffn_layers": visual_ffn_layers,
        "model_info": model_info,
        "generation": caption,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(payload, indent=2) + "\n")
    print(json.dumps(payload, indent=2))


if __name__ == "__main__":
    main()
