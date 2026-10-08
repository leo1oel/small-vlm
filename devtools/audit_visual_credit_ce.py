"""Audit a visual-credit smoke checkpoint and its ordinary inference route."""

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
    "caption-qwen3-0.6b-arm-c-encoder-1m/checkpoint-22667"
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
        key for key in keys if "visual_credit" in key or "teacher" in key or "visual_effect" in key
    )
    if forbidden:
        raise AssertionError(f"training-only visual-credit state leaked: {forbidden[:8]}")

    model, processor, model_info = load_model(str(args.checkpoint), bf16=True)
    if hasattr(model, "_visual_credit_teacher"):
        raise AssertionError("external visual-credit teacher leaked into inference")
    if not bool(getattr(model.config, "visual_credit_ce", False)):
        raise AssertionError("checkpoint lost visual-credit training provenance")
    if Path(str(model.config.visual_credit_teacher_checkpoint)).resolve() != APPROVED_TEACHER:
        raise AssertionError("checkpoint names the wrong visual-credit teacher")
    if Path(str(model.config.vision_distill_transplant_checkpoint)).resolve() != APPROVED_STAGE1:
        raise AssertionError("checkpoint names the wrong Stage-1 transplant")
    if getattr(model.model, "vision_model", None) is not None:
        raise AssertionError("strict-native checkpoint unexpectedly has a vision tower")
    if int(getattr(model.config, "vision_distill_transplant_num_layers", 0)) != 28:
        raise AssertionError("strict-native checkpoint must retain all 28 integrated layers")
    if str(getattr(model.config, "plain_caption_terminal", "")) != "eos":
        raise AssertionError("strict-native checkpoint must use true EOS caption supervision")
    if getattr(model, "visual_aux_head", None) is not None:
        raise AssertionError("visual-credit CE must not add a private prediction head")
    if not bool(getattr(model.config, "vision_distill_continue", False)):
        raise AssertionError("visual-credit checkpoint lost final-layer retention provenance")
    if bool(getattr(model.config, "vision_distill_continue_all_layers", False)):
        raise AssertionError("visual-credit recipe unexpectedly changed to all-layer retention")
    if any(hasattr(layer, "pre_attention_visual_ffn") for layer in model.model.layers):
        raise AssertionError("visual-credit arm unexpectedly contains dual Visual FFNs")
    visual_ffn_layers = sum(int(hasattr(layer.mlp, "mlp_visual")) for layer in model.model.layers)
    if visual_ffn_layers != 28:
        raise AssertionError(
            f"expected one post-attention Visual FFN in all 28 layers, got {visual_ffn_layers}"
        )

    readout_calls = 0
    readout = getattr(model, "continued_distill_projection", None)
    if readout is None:
        raise AssertionError("checkpoint lost the declared training-only retention readout")

    def count_readout(_module, _inputs, _output):
        nonlocal readout_calls
        readout_calls += 1

    handle = readout.register_forward_hook(count_readout)
    try:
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
    finally:
        handle.remove()
    if readout_calls != 0:
        raise AssertionError(
            f"training-only retention readout ran {readout_calls} times at inference"
        )

    log_history = trainer_state.get("log_history", [])
    metric_rows = [row for row in log_history if "visual_credit_weighted_ce" in row]
    if not metric_rows or any(row.get("visual_credit_finite") != 1.0 for row in metric_rows):
        raise AssertionError("visual-credit smoke lacks finite weighted-CE diagnostics")
    payload = {
        "checkpoint": str(args.checkpoint.resolve()),
        "global_step": int(trainer_state["global_step"]),
        "objectives": ["visual_credit_weighted_caption_ce", "final_stage1_retention"],
        "inference_has_teacher": False,
        "inference_has_private_head": False,
        "inference_retention_readout_calls": readout_calls,
        "inference_parameter_keys": len(keys),
        "strict_native_layers": 28,
        "single_visual_ffn_layers": visual_ffn_layers,
        "model_info": model_info,
        "generation": caption,
        "last_visual_credit_metrics": metric_rows[-1],
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(payload, indent=2) + "\n")
    print(json.dumps(payload, indent=2))


if __name__ == "__main__":
    main()
