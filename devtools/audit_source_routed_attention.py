"""Audit a smoke checkpoint for single-pass Arm-E source routing."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch
from PIL import Image
from safetensors import safe_open

import vlm.models.modeling_vlm as modeling_vlm
import vlm.models.xmodal_mask as xmodal_mask
from vlm.inference.eval import generate_response, load_model, resolve_conv_mode

SOURCE = Path(
    "/gpfs/scrubbed/jiawei/vision-distill-stage1/"
    "campaign-siglip2-naflex-imagenet-10ep-arm-e-attn-copy/checkpoint-12520"
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument(
        "--mode",
        choices=(
            "balanced",
            "query_router",
            "multimodal_text_o",
            "conditional_image_reader",
        ),
        required=True,
    )
    parser.add_argument("--image", type=Path, required=True)
    parser.add_argument("--expected-step", type=int, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument(
        "--expect-conditional-query-gate",
        action="store_true",
        help="Require the dense identity-initialized conditional reader gate.",
    )
    parser.add_argument(
        "--expect-preserve-image-mass",
        action="store_true",
        help="Require the conditional reader to retain native mixed-softmax image mass.",
    )
    parser.add_argument(
        "--expect-all-layer-retention",
        action="store_true",
        help="Require the training checkpoint to use all-layer Stage-1 retention.",
    )
    return parser.parse_args()


def source_tensors(checkpoint: Path) -> dict[str, torch.Tensor]:
    tensors: dict[str, torch.Tensor] = {}
    for shard in sorted(checkpoint.glob("*.safetensors")):
        with safe_open(shard, framework="pt", device="cpu") as handle:
            for key in handle.keys():
                if any(
                    marker in key
                    for marker in (
                        "source_balance",
                        ".source_router.",
                        ".multimodal_text_o_proj.",
                        ".conditional_image_o_proj.",
                        ".conditional_image_gate.",
                    )
                ):
                    if key in tensors:
                        raise AssertionError(f"duplicate source-routing tensor {key}")
                    tensors[key] = handle.get_tensor(key)
    return tensors


def main() -> None:
    args = parse_args()
    trainer_state = json.loads((args.checkpoint / "trainer_state.json").read_text())
    step = int(trainer_state["global_step"])
    if step != args.expected_step:
        raise AssertionError(f"expected step {args.expected_step}, got {step}")
    log_rows = [row for row in trainer_state.get("log_history", []) if "loss" in row]
    if not log_rows or not all(
        torch.isfinite(torch.tensor(float(row["loss"]))) for row in log_rows
    ):
        raise AssertionError("smoke checkpoint lacks a complete finite loss trajectory")

    checkpoint_config = json.loads((args.checkpoint / "config.json").read_text())
    num_layers = int(checkpoint_config["num_hidden_layers"])
    hidden_size = int(checkpoint_config["hidden_size"])
    num_heads = int(checkpoint_config["num_attention_heads"])
    head_dim = int(checkpoint_config["head_dim"])
    if args.expect_all_layer_retention and not bool(
        checkpoint_config.get("vision_distill_continue_all_layers", False)
    ):
        raise AssertionError("checkpoint did not preserve the requested all-layer retention")
    tensors = source_tensors(args.checkpoint)
    if args.mode == "balanced":
        expected_tensors = num_layers
        expected_parameters = num_layers * num_heads
    elif args.mode == "query_router":
        expected_tensors = 2 * num_layers
        expected_parameters = num_layers * (hidden_size * num_heads + num_heads)
    elif args.mode == "conditional_image_reader":
        expected_tensors = num_layers
        expected_parameters = num_layers * hidden_size * num_heads * head_dim
        if args.expect_conditional_query_gate:
            expected_tensors += 2 * num_layers
            expected_parameters += num_layers * (hidden_size * num_heads + num_heads)
    else:
        expected_tensors = num_layers
        expected_parameters = num_layers * hidden_size * num_heads * head_dim
    if len(tensors) != expected_tensors:
        raise AssertionError(
            f"expected {expected_tensors} source-routing tensors, found {len(tensors)}"
        )
    if sum(tensor.numel() for tensor in tensors.values()) != expected_parameters:
        raise AssertionError(
            "source-routing parameter count differs from the declared architecture"
        )
    if not all(torch.isfinite(tensor).all() for tensor in tensors.values()):
        raise AssertionError("source-routing checkpoint contains non-finite parameters")
    if args.mode == "balanced":
        gradient_witness = [
            tensor for key, tensor in tensors.items() if key.endswith("source_balance")
        ]
        updated = any(torch.count_nonzero(tensor) > 0 for tensor in gradient_witness)
    elif args.mode == "query_router":
        gradient_witness = [
            tensor for key, tensor in tensors.items() if key.endswith("source_router.bias")
        ]
        updated = any(torch.count_nonzero(tensor) > 0 for tensor in gradient_witness)
    elif args.mode == "conditional_image_reader":
        reader_tensors = [
            tensor for key, tensor in tensors.items() if ".conditional_image_o_proj." in key
        ]
        updated = any(torch.count_nonzero(tensor) > 0 for tensor in reader_tensors)
        if args.expect_conditional_query_gate:
            gate_tensors = [
                tensor for key, tensor in tensors.items() if ".conditional_image_gate." in key
            ]
            if not gate_tensors or not any(
                torch.count_nonzero(tensor) > 0 for tensor in gate_tensors
            ):
                raise AssertionError("conditional query gate shows no post-initialization update")
    else:
        base_tensors: dict[str, torch.Tensor] = {}
        for shard in sorted(args.checkpoint.glob("*.safetensors")):
            with safe_open(shard, framework="pt", device="cpu") as handle:
                for key in handle.keys():
                    if key.endswith("self_attn.o_proj.weight"):
                        base_tensors[key] = handle.get_tensor(key)
        deltas = []
        for key, tensor in tensors.items():
            base_key = key.replace("multimodal_text_o_proj", "o_proj")
            if base_key not in base_tensors:
                raise AssertionError(f"missing text-O peer for {key}")
            deltas.append((tensor.float() - base_tensors[base_key].float()).abs().amax())
        updated = any(float(delta) > 0.0 for delta in deltas)
    if not updated:
        raise AssertionError("source-routing parameters show no post-initialization update")

    model, processor, model_info = load_model(str(args.checkpoint), bf16=True)
    config = model.config
    if str(getattr(config, "source_routed_attention_mode", "none")) != args.mode:
        raise AssertionError("reloaded checkpoint changed its source-routing mode")
    actual_query_gate = bool(getattr(config, "source_conditional_query_gate", False))
    if actual_query_gate != args.expect_conditional_query_gate:
        raise AssertionError(
            "conditional query gate mismatch: "
            f"expected={args.expect_conditional_query_gate}, actual={actual_query_gate}"
        )
    actual_preserve_mass = bool(getattr(config, "source_conditional_preserve_image_mass", False))
    if actual_preserve_mass != args.expect_preserve_image_mass:
        raise AssertionError(
            "conditional preserve-image-mass mismatch: "
            f"expected={args.expect_preserve_image_mass}, actual={actual_preserve_mass}"
        )
    if Path(str(config.vision_distill_transplant_checkpoint)).resolve() != SOURCE:
        raise AssertionError("checkpoint provenance names the wrong Stage-1 source")
    if getattr(model.model, "vision_model", None) is not None:
        raise AssertionError("strict-native checkpoint unexpectedly contains a vision tower")
    if not bool(getattr(config, "visual_expert_attention", False)):
        raise AssertionError("Arm-E visual attention experts are disabled")
    if bool(getattr(config, "visual_expert_ffn", False)) or bool(
        getattr(config, "visual_expert_norm", False)
    ):
        raise AssertionError("experiment silently changed from Arm-E to Visual FFN/norm")
    modules = list(getattr(model.model, "_source_routed_attention_modules", []))
    if len(modules) != 28:
        raise AssertionError(f"expected source routing in all 28 layers, found {len(modules)}")
    if any(
        getattr(model.model, name, None)
        for name in (
            "_separate_image_reader_modules",
            "_edge_read_adapter_modules",
            "_role_separated_attention_modules",
        )
    ):
        raise AssertionError("source-routing checkpoint contains a second native reader route")

    retention = getattr(model, "continued_distill_projection", None)
    if retention is None:
        raise AssertionError("training-time final Stage-1 retention readout is missing")
    retention_calls = 0
    model_calls = 0
    sdpa_calls = 0

    def count_retention(_module, _inputs, _output):
        nonlocal retention_calls
        retention_calls += 1

    def count_model(_module, _inputs, _kwargs):
        nonlocal model_calls
        model_calls += 1

    original_sdpa = modeling_vlm.sdpa_attention_forward
    original_xmodal_sdpa = xmodal_mask.sdpa_attention_forward

    def counted_sdpa(*positional, **keyword):
        nonlocal sdpa_calls
        sdpa_calls += 1
        return original_sdpa(*positional, **keyword)

    retention_handle = retention.register_forward_hook(count_retention)
    model_handle = model.register_forward_pre_hook(count_model, with_kwargs=True)
    modeling_vlm.sdpa_attention_forward = counted_sdpa
    xmodal_mask.sdpa_attention_forward = counted_sdpa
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
            do_sample=False,
            max_new_tokens=16,
            stop_strings=[],
        )
    finally:
        modeling_vlm.sdpa_attention_forward = original_sdpa
        xmodal_mask.sdpa_attention_forward = original_xmodal_sdpa
        model_handle.remove()
        retention_handle.remove()
    if retention_calls:
        raise AssertionError("training-only retention readout leaked into generation")
    if sdpa_calls != model_calls * 28:
        raise AssertionError(
            "source routing did not execute exactly one attention per layer/call: "
            f"sdpa={sdpa_calls}, model={model_calls}, layers=28"
        )

    routing_diagnostics: dict[str, object]
    if args.mode == "balanced":
        coefficients = torch.stack([module._source_balance_last_coefficients for module in modules])
        routing_diagnostics = {
            "coefficient_mean": float(coefficients.float().mean()),
            "coefficient_abs_max": float(coefficients.float().abs().max()),
        }
    elif args.mode == "query_router":
        usages = torch.stack([module._source_router_last_usage for module in modules])
        entropies = torch.stack([module._source_router_last_entropy for module in modules])
        torch.testing.assert_close(
            usages.sum(-1),
            torch.full((28,), float(config.source_router_top_k), device=usages.device),
            rtol=0,
            atol=1e-5,
        )
        if not torch.isfinite(entropies).all():
            raise AssertionError("router entropy diagnostic is non-finite")
        routing_diagnostics = {
            "top_k": int(config.source_router_top_k),
            "mean_entropy": float(entropies.float().mean()),
            "mean_head_usage": usages.float().mean(0).tolist(),
        }
    elif args.mode == "multimodal_text_o":
        deltas = torch.stack(
            [
                (module.multimodal_text_o_proj.weight.float() - module.o_proj.weight.float()).norm()
                for module in modules
            ]
        )
        routing_diagnostics = {
            "multimodal_text_o_delta_norm_mean": float(deltas.mean()),
            "multimodal_text_o_delta_norm_min": float(deltas.min()),
        }
    else:
        routing_diagnostics = {
            "preserve_image_mass": actual_preserve_mass,
            "conditional_image_o_norm_mean": float(
                torch.stack(
                    [module.conditional_image_o_proj.weight.float().norm() for module in modules]
                ).mean()
            ),
        }
        if actual_preserve_mass:
            if any(module._conditional_image_last_min_mass is not None for module in modules):
                raise AssertionError("mass-preserving reader unexpectedly materialized image mass")
        else:
            masses = torch.stack([module._conditional_image_last_min_mass for module in modules])
            if not torch.isfinite(masses).all() or bool((masses < 0).any()):
                raise AssertionError("conditional image attention mass is invalid")
            routing_diagnostics["conditional_image_mass_min"] = float(masses.min())
        if args.expect_conditional_query_gate:
            gate_means = torch.stack(
                [module._conditional_image_gate_last_mean for module in modules]
            )
            gate_mins = torch.stack([module._conditional_image_gate_last_min for module in modules])
            gate_maxs = torch.stack([module._conditional_image_gate_last_max for module in modules])
            if not all(
                torch.isfinite(values).all() for values in (gate_means, gate_mins, gate_maxs)
            ):
                raise AssertionError("conditional query gate diagnostic is non-finite")
            routing_diagnostics.update(
                {
                    "conditional_query_gate_mean": float(gate_means.mean()),
                    "conditional_query_gate_min": float(gate_mins.min()),
                    "conditional_query_gate_max": float(gate_maxs.max()),
                }
            )

    payload = {
        "checkpoint": str(args.checkpoint.resolve()),
        "global_step": step,
        "stage1_source": str(SOURCE),
        "stage1_arm": "E",
        "mode": args.mode,
        "conditional_query_gate": args.expect_conditional_query_gate,
        "conditional_preserve_image_mass": args.expect_preserve_image_mass,
        "objectives": ["caption_ce", "final_stage1_retention"],
        "source_routing_parameters": expected_parameters,
        "inference_has_vision_tower": False,
        "inference_retention_readout_calls": retention_calls,
        "generation_model_calls": model_calls,
        "generation_sdpa_calls": sdpa_calls,
        "attention_calls_per_layer_per_forward": sdpa_calls / (model_calls * 28),
        "routing": routing_diagnostics,
        "generation": caption,
        "last_training_log": log_rows[-1],
        "model_info": model_info,
        "max_cuda_memory_gb": torch.cuda.max_memory_allocated() / 2**30,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n")
    print(json.dumps(payload, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
