"""Audit real two-rank caption-CE gradients with unequal supervised-token counts.

The checkpoint is not updated. Each rank receives one real image/caption row
with a deliberately different number of teacher-forced targets. For both the
ordinary full-logit and production chunked-CE paths, this compares:

1. the current DDP gradient from a rank-local token mean; and
2. the concatenated-global-token reference, implemented by scaling each local
   sum by ``world_size / global_valid_tokens`` before DDP averages gradients.

The second expression is algebraically identical to concatenating all valid
tokens on one process. It avoids needing a second 0.6B model copy per GPU.
"""

from __future__ import annotations

import argparse
import json
import os
from contextlib import contextmanager
from pathlib import Path
from typing import Any

import torch
import torch.distributed as dist
import torch.nn.functional as F
from caption_gradient_geometry import reference_inputs
from PIL import Image
from torch import Tensor
from torch.nn.parallel import DistributedDataParallel as DDP

from vlm.inference.eval import load_model, prepare_media_inputs
from vlm.utils import conversation as conversation_lib


def truncate_targets(
    input_ids: Tensor, labels: Tensor, count: int, ignore: int
) -> tuple[Tensor, Tensor]:
    supervised = labels[0].ne(ignore).nonzero(as_tuple=True)[0]
    if supervised.numel() < count:
        raise ValueError(f"caption has {supervised.numel()} targets, requested {count}")
    stop = int(supervised[count - 1]) + 1
    result_ids = input_ids[:, :stop]
    result_labels = labels[:, :stop]
    shifted_count = int(result_labels[:, 1:].ne(ignore).sum())
    if shifted_count != count:
        raise RuntimeError(f"truncation produced {shifted_count} shifted targets, expected {count}")
    return result_ids, result_labels


def gradient_metrics(current: Tensor, global_reference: Tensor) -> dict[str, float]:
    current = current.detach().float()
    global_reference = global_reference.detach().float()
    difference = current - global_reference
    denominator = torch.linalg.vector_norm(global_reference).clamp_min(1.0e-30)
    return {
        "current_l2": float(torch.linalg.vector_norm(current)),
        "global_reference_l2": float(torch.linalg.vector_norm(global_reference)),
        "difference_l2": float(torch.linalg.vector_norm(difference)),
        "relative_l2_error": float(torch.linalg.vector_norm(difference) / denominator),
        "max_abs_error": float(difference.abs().max()),
        "cosine": float(F.cosine_similarity(current.flatten(), global_reference.flatten(), dim=0)),
    }


def selected_parameters(model: Any) -> dict[str, Tensor]:
    return {
        "final_norm_weight": model.model.norm.weight,
        "last_layer_q_proj_weight": model.model.layers[-1].self_attn.q_proj.weight,
    }


@contextmanager
def reduction_mode(ddp: DDP, mode: str, global_count: float):
    """Override only the audited caption-count reduction for an independent reference."""
    namespace = ddp.module.forward.__globals__
    if ddp.module.chunked_ce_forward.__globals__ is not namespace:
        raise RuntimeError("forward and chunked CE do not share a reduction namespace")
    original = namespace["distributed_counted_mean"]
    if mode == "current":
        yield
        return

    def replacement(local_sum: Tensor, local_count: int) -> tuple[Tensor, Tensor]:
        count = torch.tensor(float(local_count), dtype=torch.float64, device=local_sum.device)
        if mode == "historical_rank_local":
            if local_count == 0:
                return local_sum * 0.0, count
            return local_sum / local_count, count
        if mode == "explicit_global_reference":
            return local_sum * (dist.get_world_size() / global_count), count.new_tensor(
                global_count
            )
        raise ValueError(f"unknown reduction mode: {mode}")

    namespace["distributed_counted_mean"] = replacement
    try:
        yield
    finally:
        namespace["distributed_counted_mean"] = original


def run_backward(
    ddp: DDP,
    inputs: dict[str, Any],
    global_count: float,
    *,
    mode: str,
) -> tuple[float, dict[str, Tensor]]:
    ddp.zero_grad(set_to_none=True)
    with reduction_mode(ddp, mode, global_count):
        outputs = ddp(**inputs)
        if outputs.loss is None:
            raise RuntimeError("caption forward returned no loss")
        outputs.loss.backward()
    gradients = {}
    for name, parameter in selected_parameters(ddp.module).items():
        if parameter.grad is None:
            raise RuntimeError(f"selected parameter has no gradient: {name}")
        gradients[name] = parameter.grad.detach().clone()
    return float(outputs.loss.detach()), gradients


def audit_path(
    ddp: DDP,
    inputs: dict[str, Any],
    local_count: int,
    global_count: float,
    chunk_size: int,
) -> dict[str, Any]:
    ddp.module.config.loss_chunk_size = chunk_size
    current_loss, current = run_backward(
        ddp,
        inputs,
        global_count,
        mode="current",
    )
    reference_loss, global_reference = run_backward(
        ddp,
        inputs,
        global_count,
        mode="explicit_global_reference",
    )
    historical_loss, historical = run_backward(
        ddp,
        inputs,
        global_count,
        mode="historical_rank_local",
    )

    def gather(value: float) -> list[float]:
        gathered = [torch.zeros((), device=ddp.module.device) for _ in range(dist.get_world_size())]
        dist.all_gather(gathered, torch.tensor(value, device=ddp.module.device))
        return [float(item) for item in gathered]

    current_losses = gather(current_loss)
    reference_losses = gather(reference_loss)
    historical_losses = gather(historical_loss)
    counts = [torch.zeros((), device=ddp.module.device) for _ in range(dist.get_world_size())]
    dist.all_gather(counts, torch.tensor(float(local_count), device=ddp.module.device))
    count_values = [float(value) for value in counts]
    current_objective = sum(current_losses) / len(current_losses)
    reference_objective = sum(reference_losses) / len(reference_losses)
    historical_objective = sum(historical_losses) / len(historical_losses)
    global_token_loss = sum(
        loss * count for loss, count in zip(historical_losses, count_values, strict=True)
    ) / sum(count_values)
    return {
        "path": "full_logits" if chunk_size == 0 else "chunked_ce",
        "loss_chunk_size": chunk_size,
        "rank_local_valid_tokens": count_values,
        "historical_rank_local_mean_losses": historical_losses,
        "historical_rank_mean_objective": historical_objective,
        "current_rank_scaled_losses": current_losses,
        "current_objective": current_objective,
        "explicit_reference_rank_scaled_losses": reference_losses,
        "explicit_reference_objective": reference_objective,
        "concatenated_global_token_objective": global_token_loss,
        "current_vs_concatenated_objective_absolute_difference": abs(
            current_objective - global_token_loss
        ),
        "current_vs_explicit_global_reference_gradients": {
            name: gradient_metrics(current[name], global_reference[name]) for name in current
        },
        "historical_rank_local_vs_global_reference_gradients": {
            name: gradient_metrics(historical[name], global_reference[name]) for name in historical
        },
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--eval-set-dir", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--rank0-targets", type=int, default=8)
    parser.add_argument("--rank1-targets", type=int, default=32)
    parser.add_argument("--chunk-size", type=int, default=64)
    args = parser.parse_args()

    dist.init_process_group("nccl")
    rank = dist.get_rank()
    local_rank = int(os.environ["LOCAL_RANK"])
    torch.cuda.set_device(local_rank)
    try:
        model, processor, info = load_model(
            str(args.checkpoint), bf16=True, device=f"cuda:{local_rank}"
        )
        conversation_lib.default_conversation = conversation_lib.conv_templates["plain"]
        # Isolate plain caption CE. Inference loading intentionally has no
        # frozen continued-distillation teacher, and this audit must not attach
        # or evaluate any auxiliary objective.
        model.config.vision_distill_continue_weight = 0.0
        model.config.visual_aux_weight = 0.0
        model.config.aux_exit_layers = []
        model.config.spectral_decoupling_weight = 0.0
        model.config.counterfactual_gradient_weight = 0.0
        for parameter in model.parameters():
            parameter.requires_grad_(False)
        for parameter in selected_parameters(model).values():
            parameter.requires_grad_(True)
        model.train()

        manifest = json.loads((args.eval_set_dir / "manifest.json").read_text())
        sample = manifest["samples"][rank]
        with Image.open(args.eval_set_dir / sample["image"]) as source:
            image = source.convert("RGB")
        input_ids, labels, data_args = reference_inputs(model, processor, sample["reference"])
        ignore = int(getattr(model.config, "ignore_index", -100))
        requested = args.rank0_targets if rank == 0 else args.rank1_targets
        input_ids, labels = truncate_targets(input_ids, labels, requested, ignore)
        media = prepare_media_inputs(model, processor, [image], [], data_args)
        inputs: dict[str, Any] = {
            "input_ids": input_ids,
            "attention_mask": torch.ones_like(input_ids),
            "labels": labels,
            "use_cache": False,
            "return_dict": True,
            **media,
        }
        local_count = int(labels[:, 1:].ne(ignore).sum())
        global_count_tensor = torch.tensor(float(local_count), device=model.device)
        dist.all_reduce(global_count_tensor)
        global_count = float(global_count_tensor)

        ddp = DDP(model, device_ids=[local_rank], broadcast_buffers=False)
        paths = [
            audit_path(ddp, inputs, local_count, global_count, args.chunk_size),
            audit_path(ddp, inputs, local_count, global_count, 0),
        ]
        if rank == 0:
            payload = {
                "schema_version": 1,
                "audit": "C: real two-rank unequal-caption-token DDP gradient parity",
                "read_only": True,
                "checkpoint": str(args.checkpoint.resolve()),
                "model_info": info,
                "samples": [manifest["samples"][0]["key"], manifest["samples"][1]["key"]],
                "formula": {
                    "historical": "(1/W) * sum_r (S_r / N_r)",
                    "current": "DDP average of local S_r * W / global_count",
                    "global_reference": "sum_r S_r / sum_r N_r",
                    "explicit_reference_override": "local_sum_r * W / global_count",
                },
                "pass_criterion": "relative_l2_error <= 1e-5 for every selected gradient",
                "paths": paths,
            }
            for path in paths:
                path["matches_global_token_reference"] = all(
                    row["relative_l2_error"] <= 1.0e-5
                    for row in path["current_vs_explicit_global_reference_gradients"].values()
                )
            args.output.parent.mkdir(parents=True, exist_ok=True)
            args.output.write_text(json.dumps(payload, indent=2) + "\n")
    finally:
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
