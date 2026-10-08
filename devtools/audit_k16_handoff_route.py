"""Audit the single-FFN K16 one-time handoff checkpoint and generation route."""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

import torch
from PIL import Image
from safetensors import safe_open

from vlm.inference.eval import generate_response, load_model, resolve_conv_mode

SOURCE = Path(
    "/gpfs/scrubbed/jiawei/vision-distill-stage1/"
    "campaign-siglip2-naflex-imagenet-10ep-arm-c-copy-layerwise-w02-fixed/"
    "checkpoint-12520"
)
EXPERT_PARTS = (
    ".mlp_visual.",
    ".norm_visual.",
    ".pre_attention_visual_ffn.",
    ".pre_attention_visual_ffn_layernorm.",
    ".proj_visual.",
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("--image", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    return parser.parse_args()


def checkpoint_keys(checkpoint: Path) -> set[str]:
    keys: set[str] = set()
    for shard in sorted(checkpoint.glob("*.safetensors")):
        with safe_open(shard, framework="pt", device="cpu") as handle:
            keys.update(handle.keys())
    if not keys:
        raise FileNotFoundError(f"no safetensors weights in {checkpoint}")
    return keys


def expert_layer(key: str) -> int | None:
    if not any(part in key for part in EXPERT_PARTS):
        return None
    match = re.search(r"(?:^|\.)layers\.(\d+)\.", key)
    return int(match.group(1)) if match is not None else None


def main() -> None:
    args = parse_args()
    keys = checkpoint_keys(args.checkpoint)
    source_manifest = json.loads((SOURCE / "vision_distill_config.json").read_text())
    if source_manifest.get("arm") != "C_COPY" or source_manifest.get("dual_visual_ffn"):
        raise AssertionError("K16 source must be the single-FFN ARM C_COPY checkpoint")

    model, processor, model_info = load_model(str(args.checkpoint), bf16=True)
    expected_layers = list(range(15))
    if list(getattr(model.config, "visual_expert_layers", [])) != expected_layers:
        raise AssertionError("checkpoint does not retain visual experts exactly on layers 0..14")
    if int(getattr(model.config, "cross_modal_text_fusion_start_layer", 0)) != 16:
        raise AssertionError("K16 reader entry must start at layer 16")
    if int(getattr(model.config, "visual_residual_bridge_layer", 0)) != 15:
        raise AssertionError("the handoff map must run after layer 15")
    if Path(getattr(model.config, "vision_distill_transplant_checkpoint", "")) != SOURCE:
        raise AssertionError("checkpoint provenance does not name the corrected single-FFN source")

    for index, layer in enumerate(model.model.layers):
        has_ffn = hasattr(layer.mlp, "mlp_visual")
        has_norm = hasattr(layer.input_layernorm, "norm_visual") and hasattr(
            layer.post_attention_layernorm, "norm_visual"
        )
        if index < 15 and not (has_ffn and has_norm):
            raise AssertionError(f"builder layer {index + 1} lacks its single Visual FFN route")
        if index >= 15 and (has_ffn or has_norm):
            raise AssertionError(f"reader layer {index + 1} still contains a visual expert")
        if hasattr(layer, "pre_attention_visual_ffn"):
            raise AssertionError(f"layer {index + 1} unexpectedly contains a dual Visual FFN")

    bridge = getattr(model, "visual_residual_bridge", None)
    if bridge is None or tuple(bridge.weight.shape) != (model.config.hidden_size,) * 2:
        raise AssertionError("K16 residual handoff map is missing or malformed")
    upper_expert_keys = sorted(
        key for key in keys if (layer := expert_layer(key)) is not None and layer >= 15
    )
    if upper_expert_keys:
        raise AssertionError(
            f"reader checkpoint contains upper visual experts: {upper_expert_keys[:8]}"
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
    result = {
        "checkpoint": str(args.checkpoint.resolve()),
        "source": str(SOURCE),
        "source_native_hidden_probe_top1": 0.74686,
        "builder_layers_1_based": list(range(1, 16)),
        "reader_entry_layer_1_based": 16,
        "bridge_after_layer_1_based": 15,
        "upper_visual_expert_tensors": upper_expert_keys,
        "checkpoint_tensor_count": len(keys),
        "model_info": model_info,
        "generated_caption": caption,
        "max_cuda_memory_gb": torch.cuda.max_memory_allocated() / 2**30,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2, ensure_ascii=False) + "\n")
    print(json.dumps(result, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
