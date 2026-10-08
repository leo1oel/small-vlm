"""Measure caption/retention gradient geometry without updating the model.

The diagnostic uses the checkpoint's exact multimodal splice, complete GPT
caption, routed visual experts, cross-modal mask, and mixed M-RoPE.  It splits
caption CE by target position and compares gradients on the actual model
parameter groups.  No input, label, parameter, or optimizer state is changed on
disk.
"""

from __future__ import annotations

import argparse
import gc
import json
import math
import re
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F
from attention_bridge_common import PreparedBackboneBatch, prepare_backbone_batch
from PIL import Image
from torch import Tensor

from vlm.data.dataset import preprocess
from vlm.inference.eval import _data_args_from_config, load_model, prepare_media_inputs
from vlm.models.gen_rope import build_mixed_mrope_position_ids
from vlm.models.modeling_vlm import install_visual_write_before_read
from vlm.utils import conversation as conversation_lib
from vlm.vlm import attach_continued_distill_teacher

OBJECTIVES = (
    "first1",
    "first8",
    "late",
    "first8_contribution",
    "late_contribution",
    "full",
    "retention",
)
PAIRS = (
    ("first1", "late"),
    ("first8", "late"),
    ("first1", "full"),
    ("first8", "full"),
    ("full", "late"),
    ("full", "retention"),
    ("first8", "retention"),
    ("late", "retention"),
)
LAYER_PATTERN = re.compile(r"(?:^|\.)layers\.(\d+)\.")


def parse_model(value: str) -> tuple[str, Path]:
    try:
        label, raw_path = value.split("=", 1)
    except ValueError as error:
        raise argparse.ArgumentTypeError("model must be LABEL=/path/to/checkpoint") from error
    checkpoint = Path(raw_path).expanduser().resolve()
    if not label or not checkpoint.is_dir():
        raise argparse.ArgumentTypeError(f"invalid model specification: {value}")
    return label, checkpoint


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=parse_model, action="append", required=True)
    parser.add_argument("--eval-set-dir", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--max-samples", type=int)
    parser.add_argument("--bootstrap-resamples", type=int, default=20_000)
    parser.add_argument("--bootstrap-seed", type=int, default=20260818)
    parser.add_argument(
        "--override-write-before-read",
        action="store_true",
        help=(
            "apply the parameter-free write-before-read schedule in memory to every "
            "loaded checkpoint; weights and checkpoint files remain unchanged"
        ),
    )
    return parser.parse_args()


def parameter_group(name: str) -> tuple[str, int | None]:
    """Return the optimization pathway and one-based decoder layer."""
    match = LAYER_PATTERN.search(name)
    layer = int(match.group(1)) + 1 if match else None
    if "continued_distill_projection" in name:
        return "retention_readout", layer
    if "connector" in name:
        return "connector", layer
    if "embed_tokens" in name or name.startswith("lm_head"):
        return "token_embedding_and_head", layer
    if ".self_attn." in name:
        if any(
            marker in name
            for marker in (
                "cross_modal_",
                "edge_read_",
                "text_lora_",
                "lora_",
                "proj_visual",
            )
        ):
            return "read_adapter", layer
        return "shared_attention", layer
    if ".mlp_visual." in name:
        return "visual_ffn", layer
    if ".norm_visual." in name:
        return "visual_norm", layer
    if ".mlp." in name:
        return "text_ffn", layer
    if "layernorm" in name or name.startswith("model.norm"):
        return "text_norm", layer
    if "visual_residual_bridge" in name or "visual_prefix" in name:
        return "read_adapter", layer
    return "other", layer


def reference_inputs(model: Any, processor: Any, reference: str) -> tuple[Tensor, Tensor, Any]:
    data_args = _data_args_from_config(model.config)
    sources = [
        [
            {"from": "human", "value": data_args.image_token},
            {"from": "gpt", "value": reference},
        ]
    ]
    encoded = preprocess(sources, processor.tokenizer, data_args, has_image=True)
    return (
        encoded["input_ids"][0].unsqueeze(0).to(model.device),
        encoded["labels"][0].unsqueeze(0).to(model.device),
        data_args,
    )


def run_backbone(model: Any, batch: PreparedBackboneBatch) -> Tensor:
    """Run the already-spliced batch with the checkpoint's training geometry."""
    xmodal_mode = str(getattr(model.config, "cross_modal_mask_mode", "none") or "none")
    attention_mask = batch.attention_mask
    if xmodal_mode != "none":
        attention_mask = model.install_xmodal_masks(
            batch.attention_mask, batch.image_block_ids, batch.labels, None
        )

    mrope_positions = None
    if bool(getattr(model.config, "vision_distill_transplant", False)):
        if batch.image_position_ids is None:
            raise ValueError("ARM-C gradient audit requires image_position_ids")
        scalar_positions = batch.attention_mask.long().cumsum(-1).sub(1).clamp_min(0)
        mrope_positions = build_mixed_mrope_position_ids(
            scalar_positions, batch.image_block_ids, batch.image_position_ids
        )

    image_mask = batch.image_mask.unsqueeze(-1).to(batch.inputs_embeds.dtype)
    model._set_visual_mask(image_mask)
    has_reader = bool(
        getattr(model.config, "cross_modal_value_adapter", False)
        or getattr(model.config, "edge_read_adapter", False)
        or getattr(model.config, "separate_image_reader", False)
        or getattr(model.config, "visual_expert_role_separated_attention", False)
        or str(getattr(model.config, "source_routed_attention_mode", "none") or "none") != "none"
    )
    if has_reader:
        model._set_cross_modal_value_image_mask(image_mask, clear_cache=True)
    try:
        outputs = model.model_forward_with_mrope(
            mrope_positions,
            inputs_embeds=batch.inputs_embeds,
            attention_mask=attention_mask,
            use_cache=False,
            return_dict=True,
        )
        return outputs.last_hidden_state
    finally:
        model._set_visual_mask(None)
        if has_reader:
            model._set_cross_modal_value_image_mask(None, clear_cache=True)


def caption_losses(model: Any, hidden: Tensor, labels: Tensor) -> tuple[dict[str, Tensor], int]:
    """Split exact shifted CE while retaining each split's per-token mean."""
    ignore_index = int(getattr(model.config, "ignore_index", -100))
    targets = labels[:, 1:]
    predictors = hidden[:, :-1]
    valid = targets.ne(ignore_index)
    positions = valid.nonzero(as_tuple=False)
    if positions.shape[0] <= 8:
        raise ValueError("gradient audit needs more than eight supervised caption targets")
    selected_hidden = predictors[positions[:, 0], positions[:, 1]]
    selected_targets = targets[positions[:, 0], positions[:, 1]]
    logits = model.lm_head(selected_hidden).float()
    token_losses = F.cross_entropy(logits, selected_targets, reduction="none")
    first8_count = min(8, token_losses.numel())
    losses = {
        "first1": token_losses[:1].mean(),
        "first8": token_losses[:first8_count].mean(),
        "late": token_losses[first8_count:].mean(),
        "full": token_losses.mean(),
    }
    first8_weight = first8_count / token_losses.numel()
    losses["first8_contribution"] = losses["first8"] * first8_weight
    losses["late_contribution"] = losses["late"] * (1.0 - first8_weight)
    reconstructed = losses["first8_contribution"] + losses["late_contribution"]
    if not torch.allclose(losses["full"], reconstructed, atol=2e-6, rtol=2e-6):
        raise RuntimeError("first8/late CE partition does not reconstruct full CE")
    return losses, int(token_losses.numel())


def retention_loss(model: Any, hidden: Tensor, batch: PreparedBackboneBatch, media: dict) -> Tensor:
    if getattr(model, "continued_distill_projection", None) is None:
        raise ValueError("checkpoint has no continued-distillation readout")
    loss, _ = model.compute_continued_distill_loss(
        final_hidden=hidden,
        image_block_ids=batch.image_block_ids,
        distill_images=media.get("images"),
        distill_positions=media.get("image_position_ids"),
    )
    return loss


def _add(target: dict[str, Any], source: dict[str, Any]) -> None:
    target["numel"] += source["numel"]
    target["parameter_tensors"] += 1
    for objective in OBJECTIVES:
        target["sq"][objective] += source["sq"][objective]
        target["active_numel"][objective] += source["active_numel"][objective]
    for pair in PAIRS:
        target["dot"][pair] += source["dot"][pair]


def gradient_geometry(
    parameters: list[tuple[str, Tensor]],
    gradients: dict[str, tuple[Tensor | None, ...]],
    first8_weight: float,
) -> list[dict[str, Any]]:
    """Reduce exact parameter gradients to group/layer norms and cosines."""

    def accumulator() -> dict[str, Any]:
        return {
            "numel": 0,
            "parameter_tensors": 0,
            "sq": defaultdict(float),
            "active_numel": defaultdict(int),
            "dot": defaultdict(float),
        }

    totals: dict[tuple[str, int | None], dict[str, Any]] = defaultdict(accumulator)
    for parameter_index, (name, parameter) in enumerate(parameters):
        group, layer = parameter_group(name)
        objective_gradients: dict[str, Tensor | None] = {
            key: gradients[key][parameter_index]
            for key in ("first1", "first8", "late", "retention")
        }
        early = objective_gradients["first8"]
        late = objective_gradients["late"]
        objective_gradients["first8_contribution"] = (
            early * first8_weight if early is not None else None
        )
        objective_gradients["late_contribution"] = (
            late * (1.0 - first8_weight) if late is not None else None
        )
        if early is None and late is None:
            objective_gradients["full"] = None
        elif early is None:
            objective_gradients["full"] = late * (1.0 - first8_weight)
        elif late is None:
            objective_gradients["full"] = early * first8_weight
        else:
            objective_gradients["full"] = early * first8_weight + late * (1.0 - first8_weight)

        local = accumulator()
        local["numel"] = int(parameter.numel())
        float_gradients: dict[str, Tensor | None] = {}
        for objective in OBJECTIVES:
            gradient = objective_gradients[objective]
            if gradient is None:
                float_gradients[objective] = None
                continue
            value = gradient.detach().float()
            float_gradients[objective] = value
            local["sq"][objective] = float(torch.sum(value * value))
            local["active_numel"][objective] = int(parameter.numel())
        for left, right in PAIRS:
            left_gradient = float_gradients[left]
            right_gradient = float_gradients[right]
            if left_gradient is not None and right_gradient is not None:
                local["dot"][(left, right)] = float(torch.sum(left_gradient * right_gradient))

        keys = {("all", None), (group, None)}
        if layer is not None:
            keys.add((group, layer))
        for key in keys:
            _add(totals[key], local)

    rows = []
    for (group, layer), values in sorted(
        totals.items(), key=lambda item: (item[0][0], item[0][1] or 0)
    ):
        objective_metrics = {}
        for objective in OBJECTIVES:
            sq = values["sq"][objective]
            objective_metrics[objective] = {
                "l2": math.sqrt(max(0.0, sq)),
                "rms": math.sqrt(max(0.0, sq) / values["numel"]),
                "gradient_coverage": values["active_numel"][objective] / values["numel"],
            }
        pair_metrics = {}
        for pair in PAIRS:
            left, right = pair
            denominator = math.sqrt(max(0.0, values["sq"][left]) * max(0.0, values["sq"][right]))
            pair_metrics[f"{left}_vs_{right}"] = {
                "dot": values["dot"][pair],
                "cosine": values["dot"][pair] / denominator if denominator > 0 else None,
                "pcgrad_conflict": bool(values["dot"][pair] < 0) if denominator > 0 else None,
            }
        rows.append(
            {
                "group": group,
                "layer": layer,
                "numel": values["numel"],
                "parameter_tensors": values["parameter_tensors"],
                "objectives": objective_metrics,
                "pairs": pair_metrics,
            }
        )
    return rows


def bootstrap_summary(values: list[float], indices: np.ndarray) -> dict[str, float | int | None]:
    if not values:
        return {"n": 0, "mean": None, "ci_low": None, "ci_high": None}
    array = np.asarray(values, dtype=np.float64)
    selected_indices = indices[:, : array.shape[0]]
    # Each metric has one value per sample in the same fixed-set order.  Build
    # fresh indices if a metric is undefined for some samples.
    if selected_indices.max(initial=0) >= array.shape[0]:
        rng = np.random.default_rng(20260818 + array.shape[0])
        selected_indices = rng.integers(0, array.shape[0], size=indices.shape)
    distribution = array[selected_indices].mean(axis=1)
    return {
        "n": int(array.shape[0]),
        "mean": float(array.mean()),
        "ci_low": float(np.quantile(distribution, 0.025)),
        "ci_high": float(np.quantile(distribution, 0.975)),
    }


def aggregate_samples(
    rows: list[dict[str, Any]], bootstrap_resamples: int, seed: int
) -> list[dict[str, Any]]:
    if not rows:
        return []
    rng = np.random.default_rng(seed)
    indices = rng.integers(0, len(rows), size=(bootstrap_resamples, len(rows)))
    by_key: dict[tuple[str, int | None], list[dict[str, Any]]] = defaultdict(list)
    for sample in rows:
        for gradient_row in sample["gradients"]:
            by_key[(gradient_row["group"], gradient_row["layer"])].append(gradient_row)
    result = []
    for (group, layer), gradient_rows in sorted(
        by_key.items(), key=lambda item: (item[0][0], item[0][1] or 0)
    ):
        objectives = {}
        for objective in OBJECTIVES:
            objectives[objective] = {
                metric: bootstrap_summary(
                    [float(row["objectives"][objective][metric]) for row in gradient_rows],
                    indices,
                )
                for metric in ("l2", "rms", "gradient_coverage")
            }
        pairs = {}
        for left, right in PAIRS:
            key = f"{left}_vs_{right}"
            cosine_values = [
                float(row["pairs"][key]["cosine"])
                for row in gradient_rows
                if row["pairs"][key]["cosine"] is not None
            ]
            conflict_values = [
                float(row["pairs"][key]["pcgrad_conflict"])
                for row in gradient_rows
                if row["pairs"][key]["pcgrad_conflict"] is not None
            ]
            pairs[key] = {
                "cosine": bootstrap_summary(cosine_values, indices),
                "pcgrad_conflict_fraction": bootstrap_summary(conflict_values, indices),
            }
        result.append(
            {
                "group": group,
                "layer": layer,
                "numel": gradient_rows[0]["numel"],
                "objectives": objectives,
                "pairs": pairs,
            }
        )
    return result


def evaluate_model(
    label: str,
    checkpoint: Path,
    eval_set_dir: Path,
    samples: list[dict[str, Any]],
    bootstrap_resamples: int,
    bootstrap_seed: int,
    override_write_before_read: bool,
) -> dict[str, Any]:
    torch.cuda.reset_peak_memory_stats()
    model, processor, model_info = load_model(str(checkpoint), bf16=True)
    if str(getattr(model.config, "conversation_version", "")) != "plain":
        raise ValueError(f"{checkpoint} is not a plain caption checkpoint")
    if not bool(getattr(model.config, "vision_distill_continue", False)):
        raise ValueError(f"{checkpoint} does not carry the Stage-1 retention contract")
    if override_write_before_read:
        model.config.visual_expert_write_before_read = True
        install_visual_write_before_read(model.model, model.config)
    conversation_lib.default_conversation = conversation_lib.conv_templates["plain"]
    attach_continued_distill_teacher(model)
    model.eval()

    parameters = []
    for name, parameter in model.named_parameters():
        trainable = "continued_distill_projection" not in name
        parameter.requires_grad_(trainable)
        if trainable:
            parameters.append((name, parameter))

    sample_rows = []
    for sample_index, sample in enumerate(samples):
        image_path = eval_set_dir / sample["image"]
        with Image.open(image_path) as source:
            image = source.convert("RGB")
        input_ids, labels, data_args = reference_inputs(model, processor, sample["reference"])
        media = prepare_media_inputs(model, processor, [image], [], data_args)
        prepared = prepare_backbone_batch(
            model,
            input_ids,
            torch.ones_like(input_ids),
            labels,
            media,
        )
        hidden = run_backbone(model, prepared)
        if prepared.labels is None:
            raise RuntimeError("multimodal splice dropped caption labels")
        losses, target_count = caption_losses(model, hidden, prepared.labels)
        losses["retention"] = retention_loss(model, hidden, prepared, media)
        if not all(torch.isfinite(loss) for loss in losses.values()):
            raise ValueError(f"non-finite objective for {sample['key']}: {losses}")

        gradient_objectives = ("first1", "first8", "late", "retention")
        gradients = {}
        for objective_index, objective in enumerate(gradient_objectives):
            gradients[objective] = torch.autograd.grad(
                losses[objective],
                [parameter for _, parameter in parameters],
                retain_graph=objective_index + 1 < len(gradient_objectives),
                allow_unused=True,
            )
        first8_weight = 8 / target_count
        geometry = gradient_geometry(parameters, gradients, first8_weight)
        sample_rows.append(
            {
                "key": sample["key"],
                "image": sample["image"],
                "target_tokens": target_count,
                "first8_full_ce_weight": first8_weight,
                "losses": {key: float(value.detach()) for key, value in losses.items()},
                "gradients": geometry,
            }
        )
        del hidden, losses, gradients, prepared, media, input_ids, labels
        gc.collect()
        torch.cuda.empty_cache()
        print(
            f"[{label}] {sample_index + 1:02d}/{len(samples)} {sample['key']} "
            f"targets={target_count} max_mem={torch.cuda.max_memory_allocated() / 2**30:.1f}GiB",
            flush=True,
        )

    result = {
        "label": label,
        "checkpoint": str(checkpoint),
        "model_info": model_info,
        "parameter_count": sum(parameter.numel() for _, parameter in parameters),
        "runtime_write_before_read": bool(
            getattr(model.config, "visual_expert_write_before_read", False)
        ),
        "samples": sample_rows,
        "aggregate": aggregate_samples(sample_rows, bootstrap_resamples, bootstrap_seed),
        "max_cuda_memory_gb": torch.cuda.max_memory_allocated() / 2**30,
    }
    del model, processor
    gc.collect()
    torch.cuda.empty_cache()
    return result


def main() -> None:
    args = parse_args()
    if args.max_samples is not None and args.max_samples < 1:
        raise ValueError("max-samples must be positive")
    if args.bootstrap_resamples < 1:
        raise ValueError("bootstrap-resamples must be positive")
    labels = [label for label, _ in args.model]
    if len(labels) != len(set(labels)):
        raise ValueError("model labels must be unique")
    manifest = json.loads((args.eval_set_dir / "manifest.json").read_text())
    samples = manifest["samples"]
    if args.max_samples is not None:
        samples = samples[: args.max_samples]

    payload = {
        "schema_version": 1,
        "diagnostic": "sample-conditioned caption/retention parameter-gradient geometry",
        "data_contract": {
            "manifest": str((args.eval_set_dir / "manifest.json").resolve()),
            "dataset": manifest.get("dataset"),
            "selection_kind": manifest.get("selection_kind"),
            "num_samples": len(samples),
            "caption": "complete GPT reference; no truncation or rewriting",
            "forward": "single pass; exact checkpoint splice/routing/mask/M-RoPE",
            "runtime_intervention": (
                "parameter-free visual FFN write before same-layer attention; checkpoint "
                "weights unchanged"
                if args.override_write_before_read
                else "none"
            ),
        },
        "normalization": {
            "first1": "mean CE over first supervised target",
            "first8": "mean CE over first 8 supervised targets",
            "late": "mean CE over supervised targets after first 8",
            "first8_contribution": "first8 mean CE weighted by 8 / target count",
            "late_contribution": "late mean CE weighted by (target count - 8) / target count",
            "full": "mean CE over all supervised targets",
            "first8_full_ce_weight": "8 / number of supervised targets, stored per sample",
            "gradient_rms": "sqrt(sum squared gradient / all parameters in group)",
            "cosine": "exact cosine between same-sample parameter gradients",
            "pcgrad_conflict": "negative groupwise gradient dot product",
        },
        "models": {},
    }
    for label, checkpoint in args.model:
        payload["models"][label] = evaluate_model(
            label,
            checkpoint,
            args.eval_set_dir,
            samples,
            args.bootstrap_resamples,
            args.bootstrap_seed,
            args.override_write_before_read,
        )
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(payload, indent=2) + "\n")
    print(args.output.resolve())


if __name__ == "__main__":
    main()
