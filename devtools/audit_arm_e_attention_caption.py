"""Audit the Stage-1 Arm-E transplant and its ordinary caption inference route."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch
from PIL import Image
from safetensors import safe_open

from vlm.inference.eval import generate_response, load_model, resolve_conv_mode

SOURCE = Path(
    "/gpfs/scrubbed/jiawei/vision-distill-stage1/"
    "campaign-siglip2-naflex-imagenet-10ep-arm-e-attn-copy/checkpoint-12520"
)
ATTENTION_PROJECTIONS = ("q_proj", "k_proj", "v_proj", "o_proj")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("--stage1-source", type=Path, default=SOURCE)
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
                raise AssertionError(f"duplicate checkpoint tensors: {sorted(overlap)[:4]}")
            keys.update(handle.keys())
    if not keys:
        raise FileNotFoundError(f"no safetensors weights in {checkpoint}")
    return keys


def main() -> None:
    args = parse_args()
    stage1_source = args.stage1_source.expanduser().resolve()
    trainer_state = json.loads((args.checkpoint / "trainer_state.json").read_text())
    global_step = int(trainer_state["global_step"])
    if global_step != args.expected_step:
        raise AssertionError(f"expected step {args.expected_step}, got {global_step}")

    source_manifest = json.loads((stage1_source / "vision_distill_config.json").read_text())
    if source_manifest.get("arm") != "E":
        raise AssertionError("source must be the completed Stage-1 Arm-E checkpoint")
    shared_text_k = bool(source_manifest.get("visual_attention_shared_text_k", False))
    shared_text_o = bool(source_manifest.get("visual_attention_shared_text_o", False))
    if shared_text_k and shared_text_o:
        raise AssertionError("source cannot share both text K and text O")
    visual_projection_names = tuple(
        name
        for name in ATTENTION_PROJECTIONS
        if not (shared_text_k and name == "k_proj")
        and not (shared_text_o and name == "o_proj")
    )
    keys = checkpoint_keys(args.checkpoint)
    visual_attention_keys = sorted(key for key in keys if ".proj_visual." in key)
    visual_ffn_keys = sorted(key for key in keys if ".mlp_visual." in key)
    visual_norm_keys = sorted(key for key in keys if ".norm_visual." in key)
    expected_visual_attention_keys = 28 * len(visual_projection_names)
    if len(visual_attention_keys) != expected_visual_attention_keys:
        raise AssertionError(
            f"expected 28 x {len(visual_projection_names)} visual attention tensors, "
            f"got {len(visual_attention_keys)}"
        )
    if visual_ffn_keys or visual_norm_keys:
        raise AssertionError("Arm-E caption route must not contain visual FFN/norm tensors")

    model, processor, model_info = load_model(str(args.checkpoint), bf16=True)
    config = model.config
    if Path(str(config.vision_distill_transplant_checkpoint)).resolve() != stage1_source:
        raise AssertionError("checkpoint provenance names the wrong Stage-1 source")
    if str(getattr(config, "vision_distill_transplant_arm", "")) != "E":
        raise AssertionError("checkpoint does not record an Arm-E transplant")
    if int(getattr(config, "vision_distill_transplant_num_layers", 0)) != 28:
        raise AssertionError("checkpoint must retain all 28 native layers")
    if getattr(model.model, "vision_model", None) is not None:
        raise AssertionError("strict-native route unexpectedly contains a vision tower")
    if not bool(getattr(config, "visual_expert_attention", False)):
        raise AssertionError("visual attention experts are disabled")
    if bool(getattr(config, "visual_expert_attention_shared_text_k", False)) != shared_text_k:
        raise AssertionError("caption route does not preserve the Stage-1 shared-text-K contract")
    if bool(getattr(config, "visual_expert_attention_shared_text_o", False)) != shared_text_o:
        raise AssertionError("caption route does not preserve the Stage-1 shared-text-O contract")
    if bool(getattr(config, "visual_expert_ffn", False)):
        raise AssertionError("Arm-E route unexpectedly enables visual FFNs")
    if bool(getattr(config, "visual_expert_norm", False)):
        raise AssertionError("Arm-E route unexpectedly enables visual norms")
    if bool(getattr(config, "visual_expert_role_separated_attention", False)):
        raise AssertionError("experiment silently changed to role-separated attention")
    if str(getattr(config, "plain_caption_terminal", "")) != "eos":
        raise AssertionError("caption supervision must terminate with a real EOS")
    if not bool(getattr(config, "vision_distill_continue", False)):
        raise AssertionError("final-layer Stage-1 retention is not configured")
    if bool(getattr(config, "vision_distill_continue_all_layers", False)):
        raise AssertionError("experiment unexpectedly uses all-layer retention")

    missing_modules: list[str] = []
    for index, layer in enumerate(model.model.layers):
        for projection_name in visual_projection_names:
            projection = getattr(layer.self_attn, projection_name)
            if not hasattr(projection, "proj_visual"):
                missing_modules.append(f"layer {index + 1} {projection_name}")
        if shared_text_k and hasattr(layer.self_attn.k_proj, "proj_visual"):
            raise AssertionError(f"layer {index + 1} unexpectedly has an independent visual K")
        if shared_text_o and hasattr(layer.self_attn.o_proj, "proj_visual"):
            raise AssertionError(f"layer {index + 1} unexpectedly has an independent visual O")
        if hasattr(layer.mlp, "mlp_visual"):
            raise AssertionError(f"layer {index + 1} has a visual FFN")
    if missing_modules:
        raise AssertionError(f"missing visual attention modules: {missing_modules[:8]}")

    readout = getattr(model, "continued_distill_projection", None)
    if readout is None:
        raise AssertionError("training-only retention readout is missing")
    readout_calls = 0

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
            conv_mode=resolve_conv_mode(config, pretrained=str(args.checkpoint)),
            temperature=0.0,
            max_new_tokens=32,
        )
    finally:
        handle.remove()
    if readout_calls:
        raise AssertionError(
            f"training-only retention readout ran {readout_calls} times during generation"
        )

    log_rows = [row for row in trainer_state.get("log_history", []) if "loss" in row]
    if not log_rows:
        raise AssertionError("smoke checkpoint has no logged finite training loss")
    if not all(torch.isfinite(torch.tensor(float(row["loss"]))) for row in log_rows):
        raise AssertionError("smoke checkpoint contains non-finite losses")

    payload = {
        "checkpoint": str(args.checkpoint.resolve()),
        "global_step": global_step,
        "stage1_source": str(stage1_source),
        "stage1_arm": source_manifest["arm"],
        "shared_text_k": shared_text_k,
        "objectives": ["caption_ce", "final_stage1_retention"],
        "strict_native_layers": 28,
        "visual_attention_tensors": len(visual_attention_keys),
        "visual_ffn_tensors": len(visual_ffn_keys),
        "visual_norm_tensors": len(visual_norm_keys),
        "role_separated_attention": False,
        "inference_has_vision_tower": False,
        "inference_retention_readout_calls": readout_calls,
        "model_info": model_info,
        "generation": caption,
        "last_training_log": log_rows[-1],
        "max_cuda_memory_gb": torch.cuda.max_memory_allocated() / 2**30,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n")
    print(json.dumps(payload, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
