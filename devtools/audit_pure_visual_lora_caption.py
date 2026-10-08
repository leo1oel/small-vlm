"""Audit a pure image-routed rsLoRA-only caption checkpoint and generation route."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch
from PIL import Image
from safetensors import safe_open

from vlm.inference.eval import generate_response, load_model, resolve_conv_mode

TARGETS = ("q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj")
EXPECTED_ADAPTERS = 28 * len(TARGETS)
EXPECTED_LORA_PARAMETERS = 322_961_408


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("--stage1-source", type=Path, required=True)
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
    checkpoint = args.checkpoint.expanduser().resolve()
    source = args.stage1_source.expanduser().resolve()
    trainer_state = json.loads((checkpoint / "trainer_state.json").read_text())
    global_step = int(trainer_state["global_step"])
    if global_step != args.expected_step:
        raise AssertionError(f"expected step {args.expected_step}, got {global_step}")

    manifest = json.loads((source / "vision_distill_config.json").read_text())
    expected_contract = {
        "rank": 512,
        "alpha": 8,
        "use_rslora": True,
        "targets": list(TARGETS),
    }
    actual_contract = {
        key: (manifest.get("visual_lora") or {}).get(key) for key in expected_contract
    }
    if manifest.get("arm") != "LORA" or actual_contract != expected_contract:
        raise AssertionError(
            f"unexpected Stage-1 source: arm={manifest.get('arm')}, LoRA={actual_contract}"
        )

    keys = checkpoint_keys(checkpoint)
    lora_a_keys = sorted(key for key in keys if ".lora_A.weight" in key)
    lora_b_keys = sorted(key for key in keys if ".lora_B.weight" in key)
    forbidden_keys = sorted(
        key
        for key in keys
        if any(
            marker in key
            for marker in (
                ".mlp_visual.",
                ".norm_visual.",
                ".proj_visual.",
                ".text_lora_A.",
                ".text_lora_B.",
                ".image_reader_",
            )
        )
    )
    if len(lora_a_keys) != EXPECTED_ADAPTERS or len(lora_b_keys) != EXPECTED_ADAPTERS:
        raise AssertionError(
            f"expected {EXPECTED_ADAPTERS} LoRA A/B pairs, got "
            f"A={len(lora_a_keys)} B={len(lora_b_keys)}"
        )
    if forbidden_keys:
        raise AssertionError(
            f"checkpoint contains forbidden expert/reader keys: {forbidden_keys[:8]}"
        )

    model, processor, model_info = load_model(str(checkpoint), bf16=True)
    config = model.config
    if Path(str(config.vision_distill_transplant_checkpoint)).resolve() != source:
        raise AssertionError("checkpoint provenance names the wrong Stage-1 source")
    if str(getattr(config, "vision_distill_transplant_arm", "")) != "LORA":
        raise AssertionError("checkpoint does not record the pure LoRA transplant")
    if getattr(model.model, "vision_model", None) is not None:
        raise AssertionError("strict-native route unexpectedly contains a vision tower")
    if not bool(getattr(config, "visual_expert_lora", False)):
        raise AssertionError("image-routed LoRA is disabled")
    if int(getattr(config, "visual_lora_rank", 0)) != 512:
        raise AssertionError("checkpoint is not rank-512")
    if not bool(getattr(config, "visual_lora_use_rslora", False)):
        raise AssertionError("checkpoint lost rank-stabilized LoRA scaling")
    if bool(getattr(config, "visual_expert", False)):
        raise AssertionError("pure LoRA route unexpectedly contains full visual experts")
    if bool(getattr(config, "global_lora", False)) or bool(
        getattr(config, "text_query_lora", False)
    ):
        raise AssertionError("checkpoint contains a text/global LoRA route")
    if str(getattr(config, "plain_caption_terminal", "")) != "eos":
        raise AssertionError("caption supervision must terminate with a real EOS")
    if not bool(getattr(config, "vision_distill_continue", False)):
        raise AssertionError("final-layer Stage-1 retention is not configured")
    if bool(getattr(config, "vision_distill_continue_all_layers", False)):
        raise AssertionError("experiment unexpectedly uses all-layer retention")

    adapters = [
        module
        for module in model.model.modules()
        if bool(getattr(module, "_visual_lora_installed", False))
    ]
    if len(adapters) != EXPECTED_ADAPTERS:
        raise AssertionError(f"expected {EXPECTED_ADAPTERS} live adapters, got {len(adapters)}")
    lora_parameters = sum(
        module.lora_A.weight.numel() + module.lora_B.weight.numel() for module in adapters
    )
    if lora_parameters != EXPECTED_LORA_PARAMETERS:
        raise AssertionError(
            f"expected {EXPECTED_LORA_PARAMETERS} LoRA parameters, got {lora_parameters}"
        )

    readout = getattr(model, "continued_distill_projection", None)
    if readout is None:
        raise AssertionError("training-only retention readout is missing")
    readout_calls = 0
    adapter_calls = [0 for _ in adapters]

    def count_readout(_module, _inputs, _output):
        nonlocal readout_calls
        readout_calls += 1

    readout_handle = readout.register_forward_hook(count_readout)
    adapter_handles = []
    for index, adapter in enumerate(adapters):

        def count_adapter(_module, _inputs, _output, *, adapter_index=index):
            adapter_calls[adapter_index] += 1

        adapter_handles.append(adapter.lora_B.register_forward_hook(count_adapter))
    try:
        with Image.open(args.image) as image_file:
            image = image_file.convert("RGB")
        caption = generate_response(
            model,
            processor,
            query="<image>",
            images=image,
            conv_mode=resolve_conv_mode(config, pretrained=str(checkpoint)),
            temperature=0.0,
            max_new_tokens=32,
        )
    finally:
        readout_handle.remove()
        for handle in adapter_handles:
            handle.remove()
    if readout_calls:
        raise AssertionError(
            f"training-only retention readout ran {readout_calls} times during generation"
        )
    if not all(count > 0 for count in adapter_calls):
        missing = [index for index, count in enumerate(adapter_calls) if count == 0]
        raise AssertionError(f"generation bypassed routed LoRA adapters: {missing[:8]}")

    log_rows = [row for row in trainer_state.get("log_history", []) if "loss" in row]
    if not log_rows:
        raise AssertionError("smoke checkpoint has no logged finite training loss")
    if not all(torch.isfinite(torch.tensor(float(row["loss"]))) for row in log_rows):
        raise AssertionError("smoke checkpoint contains non-finite losses")

    payload = {
        "checkpoint": str(checkpoint),
        "global_step": global_step,
        "stage1_source": str(source),
        "stage1_arm": manifest["arm"],
        "stage1_native_top1": 68.61,
        "objectives": ["caption_ce", "final_stage1_retention"],
        "strict_native_layers": 28,
        "adapter_count": len(adapters),
        "adapter_rank": 512,
        "adapter_targets": list(TARGETS),
        "lora_parameters": lora_parameters,
        "inference_has_vision_tower": False,
        "inference_retention_readout_calls": readout_calls,
        "inference_adapters_called": sum(count > 0 for count in adapter_calls),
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
