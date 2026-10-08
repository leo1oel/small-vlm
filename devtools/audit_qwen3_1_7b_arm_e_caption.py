"""Audit Qwen3-1.7B external/native Arm-E caption smoke checkpoints."""

from __future__ import annotations

import argparse
import json
from contextlib import ExitStack
from pathlib import Path
from typing import Any

import torch
from PIL import Image
from safetensors import safe_open

from vlm.inference.eval import generate_response, load_model, resolve_conv_mode

SOURCE = Path(
    "/gpfs/scrubbed/jiawei/vision-distill-stage1/"
    "campaign-siglip2-naflex-imagenet-10ep-visual-attention-copy-layerwise-"
    "qwen3-1.7b/checkpoint-12520"
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--arm",
        choices=("external", "native-ce", "native-retention", "conditional"),
        required=True,
    )
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--reference-checkpoint", type=Path)
    parser.add_argument("--stage1-source", type=Path, default=SOURCE)
    parser.add_argument("--image", type=Path, required=True)
    parser.add_argument("--expected-step", type=int, default=3)
    parser.add_argument("--output", type=Path, required=True)
    return parser.parse_args()


def checkpoint_index(checkpoint: Path) -> dict[str, Path]:
    result: dict[str, Path] = {}
    for shard in sorted(checkpoint.glob("*.safetensors")):
        with safe_open(shard, framework="pt", device="cpu") as handle:
            for key in handle.keys():
                if key in result:
                    raise AssertionError(f"duplicate tensor key: {key}")
                result[key] = shard
    if not result:
        raise FileNotFoundError(f"no safetensors in {checkpoint}")
    return result


def checkpoint_comparison(
    left: Path, right: Path, *, max_abs_tolerance: float = 0.0
) -> dict[str, int | float | bool]:
    left_index = checkpoint_index(left)
    right_index = checkpoint_index(right)
    if left_index.keys() != right_index.keys():
        missing = sorted(left_index.keys() - right_index.keys())
        extra = sorted(right_index.keys() - left_index.keys())
        raise AssertionError(f"resume tensor keys differ: missing={missing[:4]} extra={extra[:4]}")
    with ExitStack() as stack:
        files: dict[Path, Any] = {}
        for path in set(left_index.values()) | set(right_index.values()):
            files[path] = stack.enter_context(safe_open(path, framework="pt", device="cpu"))
        parameters = 0
        differing_tensors = 0
        max_abs_difference = 0.0
        for key in left_index:
            left_tensor = files[left_index[key]].get_tensor(key)
            right_tensor = files[right_index[key]].get_tensor(key)
            parameters += left_tensor.numel()
            if not torch.equal(left_tensor, right_tensor):
                differing_tensors += 1
                difference = (left_tensor.float() - right_tensor.float()).abs().max().item()
                max_abs_difference = max(max_abs_difference, difference)
                if difference > max_abs_tolerance:
                    raise AssertionError(f"resume changed {key}: max_abs_diff={difference}")
    return {
        "exact": differing_tensors == 0,
        "tensors": len(left_index),
        "parameters": parameters,
        "differing_tensors": differing_tensors,
        "max_abs_difference": max_abs_difference,
        "max_abs_tolerance": max_abs_tolerance,
    }


def main() -> None:
    args = parse_args()
    checkpoint = args.checkpoint.resolve()
    source = args.stage1_source.resolve()
    trainer_state = json.loads((checkpoint / "trainer_state.json").read_text())
    if int(trainer_state["global_step"]) != args.expected_step:
        raise AssertionError(
            f"expected step {args.expected_step}, got {trainer_state['global_step']}"
        )
    loss_rows = [row for row in trainer_state.get("log_history", []) if "loss" in row]
    if not loss_rows or not all(
        torch.isfinite(torch.tensor(float(row["loss"]))) for row in loss_rows
    ):
        raise AssertionError("checkpoint lacks a finite loss trajectory")
    if not all(float(row["loss"]) > 0.0 for row in loss_rows):
        raise AssertionError("caption smoke contains a zero-loss optimizer step")
    if not all(
        int(row.get("num_input_tokens_seen", 0)) > 2 * int(row.get("samples_seen", 0))
        for row in loss_rows
    ):
        raise AssertionError("caption smoke did not tokenize nontrivial supervised captions")

    source_manifest = json.loads((source / "vision_distill_config.json").read_text())
    if source_manifest.get("source") != "Qwen/Qwen3-1.7B" or source_manifest.get("arm") != "E":
        raise AssertionError("Stage-1 source is not Qwen3-1.7B ARM-E")
    if int(source_manifest.get("num_source_layers", 0)) != 28:
        raise AssertionError("Stage-1 source does not contain 28 layers")

    index = checkpoint_index(checkpoint)
    forbidden_teacher_keys = [
        key for key in index if "continued_distill_teacher" in key or "siglip2_teacher" in key
    ]
    if forbidden_teacher_keys:
        raise AssertionError(
            f"training-only teacher leaked into state_dict: {forbidden_teacher_keys[:4]}"
        )

    config = json.loads((checkpoint / "config.json").read_text())
    if int(config["hidden_size"]) != 2048 or int(config["num_hidden_layers"]) != 28:
        raise AssertionError("checkpoint is not the expected 28-layer Qwen3-1.7B")
    if str(config.get("plain_caption_terminal")) != "eos":
        raise AssertionError("caption terminal is not EOS")

    visual_attention_keys = sorted(key for key in index if ".proj_visual." in key)
    conditional_keys = sorted(key for key in index if ".conditional_image_o_proj." in key)
    retention_keys = sorted(key for key in index if "continued_distill_projection" in key)
    expected_retention = args.arm in {"native-retention", "conditional"}
    expected_conditional = args.arm == "conditional"

    if args.arm == "external":
        if config.get("vision_distill_transplant_applied", False):
            raise AssertionError("external control unexpectedly applied a native transplant")
        vision_config = config.get("vision_config") or {}
        if Path(str(vision_config.get("armc_checkpoint"))).resolve() != source:
            raise AssertionError("external tower names the wrong Stage-1 source")
        if config.get("source_routed_attention_mode", "none") != "none":
            raise AssertionError("external control contains a native reader")
        objectives = ["caption_ce"]
    else:
        if Path(str(config.get("vision_distill_transplant_checkpoint"))).resolve() != source:
            raise AssertionError("native checkpoint names the wrong Stage-1 source")
        if str(config.get("vision_distill_transplant_arm")) != "E":
            raise AssertionError("native checkpoint does not record ARM-E")
        if len(visual_attention_keys) != 28 * 4:
            raise AssertionError(
                f"native checkpoint requires 112 Visual Q/K/V/O tensors, got {len(visual_attention_keys)}"
            )
        if any(".mlp_visual." in key or ".norm_visual." in key for key in index):
            raise AssertionError("native ARM-E checkpoint contains Visual FFN/norm tensors")
        actual_retention = bool(config.get("vision_distill_continue", False))
        if actual_retention != expected_retention:
            raise AssertionError(
                f"retention mismatch: expected={expected_retention}, actual={actual_retention}"
            )
        if bool(retention_keys) != expected_retention:
            raise AssertionError("retention readout state does not match the objective")
        actual_mode = str(config.get("source_routed_attention_mode", "none"))
        expected_mode = "conditional_image_reader" if expected_conditional else "none"
        if actual_mode != expected_mode:
            raise AssertionError(f"source routing mismatch: {actual_mode} != {expected_mode}")
        if bool(config.get("source_conditional_query_gate", False)):
            raise AssertionError("experiment silently enabled the conditional query gate")
        objectives = ["caption_ce"] + (["final_stage1_retention"] if expected_retention else [])

    conditional_parameters = 0
    if expected_conditional:
        if len(conditional_keys) != 28:
            raise AssertionError(f"expected 28 conditional O tensors, got {len(conditional_keys)}")
        with ExitStack() as stack:
            handles: dict[Path, Any] = {}
            for path in {index[key] for key in conditional_keys}:
                handles[path] = stack.enter_context(safe_open(path, framework="pt", device="cpu"))
            conditional_parameters = sum(
                handles[index[key]].get_tensor(key).numel() for key in conditional_keys
            )
        if conditional_parameters != 117_440_512:
            raise AssertionError(
                f"conditional reader parameter count is {conditional_parameters}, expected 117440512"
            )
    elif conditional_keys:
        raise AssertionError("non-conditional arm contains conditional reader tensors")

    model, processor, model_info = load_model(str(checkpoint), bf16=True)
    if len(processor.tokenizer) != 151_669 or processor.tokenizer.eos_token_id != 151_645:
        raise AssertionError(
            "checkpoint does not carry the complete Qwen3 tokenizer: "
            f"size={len(processor.tokenizer)}, eos={processor.tokenizer.eos_token_id}"
        )
    has_tower = getattr(model.model, "vision_model", None) is not None
    if has_tower != (args.arm == "external"):
        raise AssertionError(f"vision tower mismatch for {args.arm}: {has_tower}")
    retention = getattr(model, "continued_distill_projection", None)
    if (retention is not None) != expected_retention:
        raise AssertionError("loaded retention module does not match the objective")

    retention_calls = 0
    handle = None
    if retention is not None:

        def count_retention(_module, _inputs, _output):
            nonlocal retention_calls
            retention_calls += 1

        handle = retention.register_forward_hook(count_retention)
    try:
        with Image.open(args.image) as image_file:
            image = image_file.convert("RGB")
        caption = generate_response(
            model,
            processor,
            query="<image>",
            images=image,
            conv_mode=resolve_conv_mode(model.config, pretrained=str(checkpoint)),
            temperature=0.0,
            max_new_tokens=16,
        )
    finally:
        if handle is not None:
            handle.remove()
    if retention_calls:
        raise AssertionError("training-only retention readout executed during generation")

    resume_match = None
    if args.reference_checkpoint is not None:
        reference_checkpoint = args.reference_checkpoint.resolve()
        reference_state = json.loads((reference_checkpoint / "trainer_state.json").read_text())
        reference_rows = [row for row in reference_state.get("log_history", []) if "loss" in row]
        for key in ("global_step",):
            if reference_state.get(key) != trainer_state.get(key):
                raise AssertionError(f"resume trainer state differs at {key}")
        for key in ("step", "num_input_tokens_seen", "samples_seen"):
            if not reference_rows or reference_rows[-1].get(key) != loss_rows[-1].get(key):
                raise AssertionError(f"resume data/progress ledger differs at {key}")
        # Conditional reader expands V to [V, I_image*V, I_image], so Flash
        # SDPA cannot serve it; memory-efficient SDPA's backward reduction is
        # numerically stable but not bitwise deterministic. Every standard-QKV
        # arm remains exact. Bound and report that sole backend-level exception.
        tolerance = 1e-4 if args.arm == "conditional" else 0.0
        resume_match = checkpoint_comparison(
            reference_checkpoint,
            checkpoint,
            max_abs_tolerance=tolerance,
        )

    payload = {
        "arm": args.arm,
        "checkpoint": str(checkpoint),
        "stage1_source": str(source),
        "global_step": int(trainer_state["global_step"]),
        "objectives": objectives,
        "hidden_size": int(config["hidden_size"]),
        "layers": int(config["num_hidden_layers"]),
        "external_vision_tower": has_tower,
        "visual_attention_tensors": len(visual_attention_keys),
        "retention_state_tensors": len(retention_keys),
        "conditional_o_tensors": len(conditional_keys),
        "conditional_o_parameters": conditional_parameters,
        "inference_retention_calls": retention_calls,
        "resume_match": resume_match,
        "model_info": model_info,
        "generation": caption,
        "last_training_log": loss_rows[-1],
        "max_cuda_memory_gb": torch.cuda.max_memory_allocated() / 2**30,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n")
    print(json.dumps(payload, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
