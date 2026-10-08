"""Locate the first non-finite layer in caption checkpoint inference."""

from __future__ import annotations

import argparse
import contextlib
import json
from pathlib import Path
from typing import Any

import torch
from PIL import Image
from torch.nn.attention import SDPBackend, sdpa_kernel

from vlm.data.dataset import tokenizer_multimodal_token
from vlm.inference.eval import _data_args_from_config, load_model, prepare_media_inputs


def stats(value: torch.Tensor) -> dict[str, Any]:
    finite = torch.isfinite(value)
    return {
        "shape": list(value.shape),
        "dtype": str(value.dtype),
        "finite_fraction": float(finite.float().mean()),
        "max_abs_finite": float(value[finite].abs().max()) if bool(finite.any()) else None,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("--image", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--text", default="This is a photograph of the image.")
    args = parser.parse_args()

    with Image.open(args.image) as source:
        image = source.convert("RGB")
    model, processor, _ = load_model(
        str(args.checkpoint), bf16=True, attn_implementation="sdpa_xmodal"
    )
    data_args = _data_args_from_config(model.config)
    media = prepare_media_inputs(model, processor, [image], [], data_args)
    ids = tokenizer_multimodal_token(
        data_args.image_token + args.text,
        processor.tokenizer,
        data_args=data_args,
        return_tensors="pt",
    ).unsqueeze(0).to(model.device)

    result: dict[str, Any] = {"checkpoint": str(args.checkpoint)}
    for key, use_autocast, force_math in (
        ("plain_bf16", False, False),
        ("autocast", True, False),
        ("math_sdpa", False, True),
    ):
        captured: dict[str, Any] = {}
        handles = []

        def capture(name: str):
            def hook(_module: Any, _inputs: Any, output: Any) -> None:
                value = output[0] if isinstance(output, tuple) else output
                captured[name] = stats(value)

            return hook

        for index, layer in enumerate(model.model.layers):
            if index == 0:
                handles.append(layer.self_attn.q_proj.register_forward_hook(capture("layer_0_q_proj")))
                handles.append(layer.self_attn.k_proj.register_forward_hook(capture("layer_0_k_proj")))
                handles.append(layer.self_attn.v_proj.register_forward_hook(capture("layer_0_v_proj")))
                handles.append(layer.self_attn.q_norm.register_forward_hook(capture("layer_0_q_norm")))
                handles.append(layer.self_attn.k_norm.register_forward_hook(capture("layer_0_k_norm")))
            handles.append(
                layer.input_layernorm.register_forward_hook(
                    capture(f"layer_{index}_input_norm")
                )
            )
            handles.append(
                layer.self_attn.register_forward_hook(capture(f"layer_{index}_attention"))
            )
            handles.append(
                layer.post_attention_layernorm.register_forward_hook(
                    capture(f"layer_{index}_post_attention_norm")
                )
            )
            handles.append(layer.mlp.register_forward_hook(capture(f"layer_{index}_mlp")))
            handles.append(layer.register_forward_hook(capture(f"layer_{index}")))
        handles.append(model.model.norm.register_forward_hook(capture("final_norm")))
        handles.append(model.model.rotary_emb.register_forward_hook(capture("rotary_cos")))
        autocast = (
            torch.autocast("cuda", dtype=torch.bfloat16)
            if use_autocast
            else contextlib.nullcontext()
        )
        attention_backend = (
            sdpa_kernel(SDPBackend.MATH) if force_math else contextlib.nullcontext()
        )
        try:
            with torch.inference_mode(), autocast, attention_backend:
                features = model.encode_raw_patches(
                    media["images"], media["image_position_ids"]
                )
                captured["connector"] = stats(features[0])
                output = model(
                    input_ids=ids,
                    attention_mask=torch.ones_like(ids),
                    use_cache=False,
                    **media,
                )
                captured["logits"] = stats(output.logits)
        finally:
            for handle in handles:
                handle.remove()
            model._set_visual_mask(None)
            model._set_mrope_positions(None)
        result[key] = captured

    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2), flush=True)


if __name__ == "__main__":
    main()
