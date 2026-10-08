"""Replay the first distributed caption batch after a saved Energon checkpoint.

Run with the same world size and worker count as training. Each rank restores its
rank-local loader state, evaluates the next batch, and rank 0 reports the equal
rank-mean loss used by Hugging Face Trainer logging.
"""

from __future__ import annotations

import argparse
import contextlib
import json
import math
import os
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import torch
from omegaconf import OmegaConf

from vlm.data.energon_dataset import build_energon_train_loader
from vlm.inference.eval import _data_args_from_config, load_model, resolve_conv_mode
from vlm.train.vlm_trainer import restore_energon_state
from vlm.utils import conversation as conversation_lib


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("model_checkpoint", type=Path)
    parser.add_argument("--loader-checkpoint", type=Path, required=True)
    parser.add_argument("--run-config", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--fp32", action="store_true")
    parser.add_argument("--ablations", action="store_true")
    return parser.parse_args()


def to_device(value: Any, device: torch.device) -> Any:
    if isinstance(value, torch.Tensor):
        return value.to(device)
    if isinstance(value, list):
        return [to_device(item, device) for item in value]
    if isinstance(value, tuple):
        return tuple(to_device(item, device) for item in value)
    if isinstance(value, dict):
        return {key: to_device(item, device) for key, item in value.items()}
    return value


def main() -> None:
    args = parse_args()
    torch.distributed.init_process_group("nccl")
    rank = torch.distributed.get_rank()
    world_size = torch.distributed.get_world_size()
    local_rank = int(os.environ["LOCAL_RANK"])
    torch.cuda.set_device(local_rank)
    device = torch.device("cuda", local_rank)

    cfg = OmegaConf.load(args.run_config)
    expected_workers = int(cfg.dataset.num_workers)
    model, processor, _ = load_model(
        str(args.model_checkpoint),
        bf16=not args.fp32,
        attn_implementation="sdpa_xmodal",
        device=device,
    )
    conv_mode = resolve_conv_mode(model.config, pretrained=str(args.model_checkpoint))
    if conv_mode != "plain":
        raise ValueError(f"expected conversation_version='plain', got {conv_mode!r}")
    conversation_lib.default_conversation = conversation_lib.conv_templates[conv_mode]
    data_args = _data_args_from_config(model.config)
    loader = build_energon_train_loader(
        cfg.dataset,
        processor,
        data_args,
        batch_size=int(cfg.trainer.per_device_train_batch_size),
    )
    restore_args = SimpleNamespace(process_index=rank, world_size=world_size)
    cumulative_samples = restore_energon_state(
        loader, str(args.loader_checkpoint), restore_args, expected_workers
    )
    batch = next(iter(loader))
    batch = to_device(batch, device)

    model.train()
    torch.backends.cuda.matmul.allow_tf32 = not args.fp32
    original = {
        "cross_modal_mask_mode": model.config.cross_modal_mask_mode,
        "vision_distill_transplant": model.config.vision_distill_transplant,
        "visual_expert": model.config.visual_expert,
    }
    variants = {"normal": {}}
    if args.ablations:
        variants.update(
            {
                "no_mrope": {"vision_distill_transplant": False},
                "no_xmodal": {"cross_modal_mask_mode": "none"},
                "no_mrope_no_xmodal": {
                    "vision_distill_transplant": False,
                    "cross_modal_mask_mode": "none",
                },
                "no_visual_expert": {"visual_expert": False},
                "plain_text_path": {
                    "vision_distill_transplant": False,
                    "cross_modal_mask_mode": "none",
                    "visual_expert": False,
                },
            }
        )
    losses: dict[str, float] = {}
    for name, overrides in variants.items():
        for key, value in original.items():
            setattr(model.config, key, overrides.get(key, value))
        for layer in model.model.layers:
            layer.self_attn._xmodal_mask = None
        model._set_visual_mask(None)
        autocast_context = (
            torch.autocast("cuda", dtype=torch.bfloat16)
            if not args.fp32
            else contextlib.nullcontext()
        )
        with autocast_context:
            outputs = model(**batch, use_cache=False)
        losses[name] = float(outputs.loss)
    labels = batch["labels"]
    shifted = torch.nn.functional.pad(labels, (0, 1), value=data_args.ignore_index)[..., 1:]
    local = {
        "rank": rank,
        "loss": losses["normal"],
        "finite": math.isfinite(losses["normal"]),
        "losses": losses,
        "batch_samples": int(batch["input_ids"].shape[0]),
        "valid_caption_tokens": int(shifted.ne(data_args.ignore_index).sum()),
        "padded_input_tokens": int(batch["input_ids"].numel()),
        "images": len(batch.get("images", [])),
        "cumulative_local_samples_at_restore": cumulative_samples,
    }
    gathered: list[dict[str, Any] | None] = [None] * world_size
    torch.distributed.all_gather_object(gathered, local)
    if rank == 0:
        rows = [row for row in gathered if row is not None]
        result = {
            "model_checkpoint": str(args.model_checkpoint),
            "loader_checkpoint": str(args.loader_checkpoint),
            "precision": "fp32" if args.fp32 else "bf16",
            "grad_enabled_forward": True,
            "world_size": world_size,
            "next_step": int(args.loader_checkpoint.name.removeprefix("checkpoint-")) + 1,
            "trainer_equal_rank_mean_loss": sum(float(row["loss"]) for row in rows) / world_size,
            "equal_rank_mean_losses": {
                name: sum(float(row["losses"][name]) for row in rows) / world_size
                for name in variants
            },
            "all_ranks_finite": all(bool(row["finite"]) for row in rows),
            "global_samples": sum(int(row["batch_samples"]) for row in rows),
            "global_valid_caption_tokens": sum(int(row["valid_caption_tokens"]) for row in rows),
            "ranks": rows,
        }
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(result, indent=2) + "\n")
        print(json.dumps(result, indent=2), flush=True)
    torch.distributed.destroy_process_group()


if __name__ == "__main__":
    main()
