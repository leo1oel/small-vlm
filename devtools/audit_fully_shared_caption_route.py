"""Audit the primary fully-shared caption checkpoint and its inference route."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import torch
from PIL import Image
from safetensors import safe_open

from vlm.inference.eval import generate_response, load_model, resolve_conv_mode

FORBIDDEN_KEY_PARTS = (
    ".mlp_visual.",
    ".norm_visual.",
    ".proj_visual.",
    ".lora_A.",
    ".lora_B.",
    "visual_residual_bridge",
    "visual_prefix",
    ".edge_read_A.",
    ".edge_read_B.",
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("--stage1-checkpoint", type=Path, required=True)
    parser.add_argument("--image", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--max-new-tokens", type=int, default=32)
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


def assert_config(config: Any, manifest: dict[str, Any]) -> None:
    required_true = (
        "vision_distill_transplant_applied",
        "vision_distill_continue",
        "vision_distill_continue_all_layers",
        "vision_distill_continue_exact_readout",
    )
    for name in required_true:
        if not bool(getattr(config, name, False)):
            raise AssertionError(f"checkpoint config requires {name}=true")
    required_false = (
        "visual_expert",
        "visual_expert_ffn",
        "visual_expert_norm",
        "visual_expert_attention",
        "visual_expert_lora",
        "visual_expert_gate",
    )
    for name in required_false:
        if bool(getattr(config, name, False)):
            raise AssertionError(f"checkpoint config requires {name}=false")
    if getattr(config, "vision_distill_transplant_arm", None) != "A":
        raise AssertionError("primary source must be Stage-1 ARM A")
    if int(getattr(config, "vision_distill_transplant_num_layers", 0)) != 28:
        raise AssertionError("primary must transplant all 28 Qwen layers")
    if str(getattr(config, "cross_modal_mask_mode", "")) != "image_encoder":
        raise AssertionError("caption route must use image_encoder masking")
    if str(getattr(config, "plain_caption_terminal", "")) != "eos":
        raise AssertionError("caption checkpoint must train a real EOS terminal")
    if manifest.get("arm") != "A" or int(manifest.get("num_source_layers", 0)) != 28:
        raise AssertionError("Stage-1 manifest is not the 28-layer ARM A primary")
    if not manifest.get("shared_readout_deep_supervision"):
        raise AssertionError("Stage-1 manifest lacks all-layer shared-readout supervision")


def main() -> None:
    args = parse_args()
    manifest_path = args.stage1_checkpoint / "vision_distill_config.json"
    manifest = json.loads(manifest_path.read_text())
    keys = checkpoint_keys(args.checkpoint)
    forbidden = sorted(key for key in keys if any(part in key for part in FORBIDDEN_KEY_PARTS))
    if forbidden:
        raise AssertionError(f"inference checkpoint contains visual experts: {forbidden[:8]}")

    model, processor, model_info = load_model(str(args.checkpoint), bf16=True)
    assert_config(model.config, manifest)
    if model.model.vision_model is not None:
        raise AssertionError("primary must be encoder-free after the raw-patch stem")
    if len(model.model.layers) != 28:
        raise AssertionError(f"expected 28 shared decoder layers, got {len(model.model.layers)}")
    for index, layer in enumerate(model.model.layers, 1):
        if hasattr(layer.mlp, "mlp_visual"):
            raise AssertionError(f"layer {index} has a visual FFN")
        if hasattr(layer.input_layernorm, "norm_visual") or hasattr(
            layer.post_attention_layernorm, "norm_visual"
        ):
            raise AssertionError(f"layer {index} has a visual norm")
        if any("proj_visual" in name for name, _ in layer.self_attn.named_modules()):
            raise AssertionError(f"layer {index} has visual attention projections")

    readout_projection = getattr(model, "continued_distill_projection", None)
    readout_norm = getattr(model, "continued_distill_norm", None)
    if readout_projection is None or readout_norm is None:
        raise AssertionError("exact training-only readout modules are missing")
    with safe_open(
        args.stage1_checkpoint / "model.safetensors", framework="pt", device="cpu"
    ) as source:
        source_projection = source.get_tensor("distill_projection.weight")
        source_projection_bias = source.get_tensor("distill_projection.bias")
        source_norm = source.get_tensor("model.norm.weight")
    projection_weight = readout_projection.weight.detach().cpu()
    projection_bias = readout_projection.bias.detach().cpu()
    norm_weight = readout_norm.weight.detach().cpu()
    if not torch.equal(
        projection_weight,
        source_projection.to(dtype=projection_weight.dtype),
    ):
        raise AssertionError("caption readout projection differs from Stage 1")
    if not torch.equal(
        projection_bias,
        source_projection_bias.to(dtype=projection_bias.dtype),
    ):
        raise AssertionError("caption readout projection bias differs from Stage 1")
    if not torch.equal(norm_weight, source_norm.to(dtype=norm_weight.dtype)):
        raise AssertionError("caption readout norm differs from Stage 1")

    calls = {"projection": 0, "norm": 0}

    def count_projection(_module: Any, _inputs: Any, _output: Any) -> None:
        calls["projection"] += 1

    def count_norm(_module: Any, _inputs: Any, _output: Any) -> None:
        calls["norm"] += 1

    handles = [
        readout_projection.register_forward_hook(count_projection),
        readout_norm.register_forward_hook(count_norm),
    ]
    conv_mode = resolve_conv_mode(model.config, pretrained=str(args.checkpoint))
    with Image.open(args.image) as source:
        image = source.convert("RGB")
    caption_with_readout = generate_response(
        model,
        processor,
        query="<image>",
        images=image,
        conv_mode=conv_mode,
        temperature=0.0,
        max_new_tokens=args.max_new_tokens,
    )
    for handle in handles:
        handle.remove()
    if calls != {"projection": 0, "norm": 0}:
        raise AssertionError(f"training-only readout was called during generation: {calls}")

    model.continued_distill_projection = None
    model.continued_distill_norm = None
    caption_without_readout = generate_response(
        model,
        processor,
        query="<image>",
        images=image,
        conv_mode=conv_mode,
        temperature=0.0,
        max_new_tokens=args.max_new_tokens,
    )
    if caption_with_readout != caption_without_readout:
        raise AssertionError("dropping the training-only readout changed greedy generation")

    result = {
        "checkpoint": str(args.checkpoint.resolve()),
        "stage1_checkpoint": str(args.stage1_checkpoint.resolve()),
        "model_info": model_info,
        "checkpoint_tensor_count": len(keys),
        "forbidden_visual_expert_tensors": forbidden,
        "shared_decoder_layers": 28,
        "training_only_readout_generation_calls": calls,
        "readout_drop_generation_exact_match": True,
        "generated_caption": caption_with_readout,
        "max_cuda_memory_gb": torch.cuda.max_memory_allocated() / 2**30,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2, ensure_ascii=False) + "\n")
    print(json.dumps(result, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
