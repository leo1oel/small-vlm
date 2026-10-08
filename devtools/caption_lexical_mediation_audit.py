"""Audit whether image-caused text states enter the existing lexical pathway.

This is a read-only, matched-checkpoint diagnostic for the ARM-C caption failure.
For each fixed caption/image pair it compares correct, shuffled, and same-size
blank images at the first seven genuine caption-text queries.  It separates:

* visual residual amplitude: ``h(real) - h(control)``;
* lexical mediation: the residual's projection through the checkpoint's own
  final norm and LM head, including exact gold-token NLL improvement; and
* read-NCE specialization: whether the trained private head retrieves image
  identity from baseline states, blank geometry, or fixed-geometry content.

At the first genuine text query it also compares the exact local gradients of
caption CE and read-NCE with respect to the same final hidden state.  No model
state is updated and no data or captions are changed.
"""

from __future__ import annotations

import argparse
import copy
import gc
import hashlib
import json
import math
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F
from attention_bridge_common import PreparedBackboneBatch, prepare_backbone_batch
from caption_gradient_geometry import reference_inputs, run_backbone
from PIL import Image
from torch import Tensor, nn

from vlm.inference.eval import load_model, prepare_media_inputs
from vlm.utils import conversation as conversation_lib

CONDITIONS = ("correct", "shuffled", "blank", "fixed_square", "fixed_square_blank")
CONTROLS = ("shuffled", "blank")
WINDOWS: dict[str, slice] = {
    "first_genuine_text_query": slice(1, 2),
    "first_7_text_queries": slice(1, 8),
}
LAYER_METRICS = (
    "visual_residual_l2",
    "visual_residual_to_control_l2",
    "raw_visual_residual_l2",
    "raw_tangential_residual_l2",
    "raw_tangential_fraction",
    "raw_state_cosine",
    "raw_correct_to_control_norm_ratio",
    "gold_logit_gain",
    "centered_gold_logit_gain",
    "centered_gold_gain_per_residual_l2",
)
FINAL_METRICS = (
    "visual_residual_l2",
    "visual_residual_to_control_l2",
    "gold_logit_gain",
    "centered_gold_logit_gain",
    "exact_gold_nll_gain",
    "exact_nll_gain_per_residual_l2",
    "control_ce_descent_cosine",
    "control_ce_first_order_nll_gain",
)
SUBLAYER_METRICS = (
    "layer_input_delta_l2",
    "attention_update_delta_l2",
    "post_attention_delta_l2",
    "attention_residual_alignment",
    "post_attention_to_input_l2",
    "mlp_update_delta_l2",
    "layer_output_delta_l2",
    "mlp_residual_alignment",
    "layer_output_to_post_attention_l2",
)


@dataclass
class ConditionSnapshot:
    lens_states: Tensor
    raw_boundary_states: Tensor
    attention_updates: Tensor
    post_attention_states: Tensor
    mlp_updates: Tensor
    targets: Tensor
    image_target: Tensor
    query: Tensor
    image_tokens: int
    grid_width: int | None
    grid_height: int | None
    final_norm_max_abs_error: float
    final_norm_relative_rms_error: float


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
    parser.add_argument("--head-source", required=True, help="Label of the read-NCE checkpoint.")
    parser.add_argument("--eval-set-dir", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--max-samples", type=int, default=12)
    parser.add_argument("--fixed-square-size", type=int, default=224)
    parser.add_argument("--aux-weight", type=float, default=0.1)
    parser.add_argument("--bootstrap-resamples", type=int, default=20_000)
    parser.add_argument("--bootstrap-seed", type=int, default=20260822)
    parser.add_argument("--skip-checkpoint-hash", action="store_true")
    parser.add_argument(
        "--bypass-text-mlp-layer",
        type=int,
        help="1-based layer whose MLP update is zeroed on text rows for --bypass-label.",
    )
    parser.add_argument(
        "--bypass-label",
        help="Model label receiving --bypass-text-mlp-layer; other models remain unchanged.",
    )
    return parser.parse_args()


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(16 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def checkpoint_provenance(checkpoint: Path, *, include_hash: bool) -> dict[str, Any]:
    weights = checkpoint / "model.safetensors"
    config = checkpoint / "config.json"
    trainer_state = checkpoint / "trainer_state.json"
    if not weights.is_file() or not config.is_file():
        raise FileNotFoundError(f"incomplete checkpoint: {checkpoint}")
    config_payload = json.loads(config.read_text())
    state_payload = json.loads(trainer_state.read_text()) if trainer_state.is_file() else {}
    result = {
        "checkpoint": str(checkpoint),
        "global_step": state_payload.get("global_step"),
        "weights_bytes": weights.stat().st_size,
        "config_sha256": sha256(config),
        "weights_sha256": sha256(weights) if include_hash else None,
        "architecture": {
            key: config_payload.get(key)
            for key in (
                "hidden_size",
                "num_hidden_layers",
                "vision_distill_transplant",
                "vision_distill_transplant_arm",
                "vision_distill_continue",
                "vision_distill_continue_all_layers",
                "cross_modal_mask_mode",
                "visual_aux_objective",
                "visual_aux_temperature",
                "visual_aux_head_depth",
                "visual_aux_head_hidden",
                "conversation_version",
            )
        },
    }
    return result


def bootstrap(values: list[float], resamples: int, seed: int) -> dict[str, Any]:
    finite = np.asarray([value for value in values if math.isfinite(value)], dtype=np.float64)
    if finite.size == 0:
        return {"n": 0, "mean": None, "ci95_low": None, "ci95_high": None}
    rng = np.random.default_rng(seed)
    indices = rng.integers(0, finite.size, size=(resamples, finite.size))
    means = finite[indices].mean(axis=1)
    return {
        "n": int(finite.size),
        "mean": float(finite.mean()),
        "ci95_low": float(np.quantile(means, 0.025)),
        "ci95_high": float(np.quantile(means, 0.975)),
    }


def rms_norm_cpu(hidden: Tensor, norm: nn.Module) -> Tensor:
    weight = norm.weight.detach().float().cpu()
    eps = float(getattr(norm, "variance_epsilon", getattr(norm, "eps", 1.0e-6)))
    hidden = hidden.float().cpu()
    return hidden * torch.rsqrt(hidden.square().mean(dim=-1, keepdim=True) + eps) * weight


def target_layout(batch: PreparedBackboneBatch, ignore_index: int) -> tuple[Tensor, Tensor]:
    if batch.labels is None or batch.labels.shape[0] != 1:
        raise ValueError("lexical mediation audit requires one labeled row")
    shifted = F.pad(batch.labels, (0, 1), value=ignore_index)[..., 1:]
    valid = shifted[0].ne(ignore_index) & batch.valid_mask[0]
    positions = valid.nonzero(as_tuple=True)[0]
    if positions.numel() < 8:
        raise ValueError("lexical mediation audit requires at least eight caption targets")
    positions = positions[:8]
    targets = shifted[0, positions]
    image_predictors = batch.image_mask[0, positions]
    if not bool(image_predictors[0]) or bool(image_predictors[1:].any()):
        raise RuntimeError(
            "plain-caption layout changed: expected target 1 on the last image row "
            "and targets 2-8 on genuine text-query rows"
        )
    return positions, targets


def capture_selected_boundaries(
    model: Any,
    batch: PreparedBackboneBatch,
    positions: Tensor,
) -> tuple[Tensor, Tensor, Tensor, Tensor, Tensor, Tensor, Tensor]:
    selected: dict[int, Tensor] = {0: batch.inputs_embeds[0, positions].detach().float().cpu()}
    attention_updates: dict[int, Tensor] = {}
    post_attention_states: dict[int, Tensor] = {}
    mlp_updates: dict[int, Tensor] = {}
    handles = []

    def capture(store: dict[int, Tensor], depth: int) -> Callable[[Any, Any, Any], None]:
        def hook(_module: Any, _args: Any, output: Any) -> None:
            hidden = output[0] if isinstance(output, tuple) else output
            store[depth] = hidden[0, positions].detach().float().cpu()

        return hook

    def capture_input(
        store: dict[int, Tensor], depth: int
    ) -> Callable[[Any, tuple[Any, ...]], None]:
        def hook(_module: Any, args: tuple[Any, ...]) -> None:
            if not args:
                raise RuntimeError("sublayer input hook received no positional input")
            store[depth] = args[0][0, positions].detach().float().cpu()

        return hook

    for depth, layer in enumerate(model.model.layers, start=1):
        handles.append(layer.register_forward_hook(capture(selected, depth)))
        handles.append(layer.self_attn.register_forward_hook(capture(attention_updates, depth)))
        handles.append(
            layer.post_attention_layernorm.register_forward_pre_hook(
                capture_input(post_attention_states, depth)
            )
        )
        handles.append(layer.mlp.register_forward_hook(capture(mlp_updates, depth)))
    try:
        output = run_backbone(model, batch)
    finally:
        for handle in handles:
            handle.remove()
    expected = list(range(len(model.model.layers) + 1))
    if sorted(selected) != expected:
        raise RuntimeError(f"missing decoder boundaries: {sorted(selected)} != {expected}")
    expected_updates = expected[1:]
    if (
        sorted(attention_updates) != expected_updates
        or sorted(post_attention_states) != expected_updates
        or sorted(mlp_updates) != expected_updates
    ):
        raise RuntimeError("missing decoder sublayer updates")
    raw_boundaries = torch.stack([selected[depth] for depth in expected])
    normalized = torch.stack(
        [rms_norm_cpu(selected[depth], model.model.norm) for depth in expected]
    )
    stacked_attention = torch.stack([attention_updates[depth] for depth in expected_updates])
    stacked_post_attention = torch.stack(
        [post_attention_states[depth] for depth in expected_updates]
    )
    stacked_mlp = torch.stack([mlp_updates[depth] for depth in expected_updates])
    final_selected = output[0, positions].detach().float().cpu()
    image_mask = batch.image_mask[0]
    if not bool(image_mask.any()):
        raise RuntimeError("condition has no spliced image rows")
    image_target = output[0, image_mask].detach().float().cpu().mean(dim=0)
    return (
        normalized,
        raw_boundaries,
        stacked_attention,
        stacked_post_attention,
        stacked_mlp,
        final_selected,
        image_target,
    )


def condition_snapshot(
    model: Any,
    processor: Any,
    image: Image.Image,
    input_ids: Tensor,
    labels: Tensor,
    data_args: Any,
) -> ConditionSnapshot:
    media = prepare_media_inputs(model, processor, [image], [], data_args)
    batch = prepare_backbone_batch(
        model,
        input_ids,
        torch.ones_like(input_ids),
        labels,
        media,
    )
    ignore_index = int(getattr(model.config, "ignore_index", -100))
    positions, targets = target_layout(batch, ignore_index)
    with torch.inference_mode():
        (
            lens_states,
            raw_boundary_states,
            attention_updates,
            post_attention_states,
            mlp_updates,
            final_selected,
            image_target,
        ) = capture_selected_boundaries(model, batch, positions)
    difference = lens_states[-1] - final_selected
    max_abs_error = float(difference.abs().max())
    relative_rms_error = float(
        difference.square().mean().sqrt() / final_selected.square().mean().sqrt().clamp_min(1.0e-12)
    )
    if relative_rms_error > 0.02:
        raise RuntimeError(
            "CPU logit-lens RMSNorm materially disagrees with final hidden state: "
            f"relative_rms={relative_rms_error}, max_abs={max_abs_error}"
        )
    # The CPU reconstruction is intentionally fp32 for stable intermediate
    # logit lenses, while the real final norm runs in checkpoint bf16. Use the
    # exact forward output at depth 28 so final lexical metrics reproduce eval.
    lens_states = lens_states.clone()
    lens_states[-1] = final_selected
    image_mask = batch.image_mask[0]

    grid_width = None
    grid_height = None
    if batch.image_position_ids:
        position = batch.image_position_ids[0]
        if position.numel():
            grid_width = int(position[:, 0].max()) + 1
            grid_height = int(position[:, 1].max()) + 1
    return ConditionSnapshot(
        lens_states=lens_states,
        raw_boundary_states=raw_boundary_states,
        attention_updates=attention_updates,
        post_attention_states=post_attention_states,
        mlp_updates=mlp_updates,
        targets=targets.detach().cpu(),
        image_target=image_target,
        query=final_selected[1],
        image_tokens=int(image_mask.sum()),
        grid_width=grid_width,
        grid_height=grid_height,
        final_norm_max_abs_error=max_abs_error,
        final_norm_relative_rms_error=relative_rms_error,
    )


def mean_rows(rows: list[dict[str, float]], metrics: tuple[str, ...]) -> dict[str, float]:
    return {
        metric: float(np.mean([row[metric] for row in rows], dtype=np.float64))
        for metric in metrics
    }


def compare_conditions(
    model: Any,
    weight: Tensor,
    weight_mean: Tensor,
    correct: ConditionSnapshot,
    control: ConditionSnapshot,
    tokenizer: Any,
) -> dict[str, Any]:
    if not torch.equal(correct.targets, control.targets):
        raise ValueError("teacher-forced token targets changed across image conditions")
    device = weight.device
    targets = correct.targets.to(device)
    correct_states = correct.lens_states.to(device)
    control_states = control.lens_states.to(device)
    delta = correct_states - control_states
    raw_correct_states = correct.raw_boundary_states.to(device)
    raw_control_states = control.raw_boundary_states.to(device)
    raw_delta = raw_correct_states - raw_control_states
    raw_delta_l2 = torch.linalg.vector_norm(raw_delta, dim=-1)
    raw_correct_l2 = torch.linalg.vector_norm(raw_correct_states, dim=-1)
    raw_control_l2 = torch.linalg.vector_norm(raw_control_states, dim=-1)
    raw_control_unit = raw_control_states / raw_control_l2.unsqueeze(-1).clamp_min(1.0e-12)
    raw_radial = (raw_delta * raw_control_unit).sum(dim=-1, keepdim=True) * raw_control_unit
    raw_tangential_l2 = torch.linalg.vector_norm(raw_delta - raw_radial, dim=-1)
    raw_state_cosine = F.cosine_similarity(raw_correct_states, raw_control_states, dim=-1)
    target_weight = weight[targets]
    centered_target_weight = target_weight - weight_mean
    delta_l2 = torch.linalg.vector_norm(delta, dim=-1)
    control_l2 = torch.linalg.vector_norm(control_states, dim=-1)
    gold_gain = (delta * target_weight.unsqueeze(0)).sum(dim=-1)
    centered_gold_gain = (delta * centered_target_weight.unsqueeze(0)).sum(dim=-1)
    layer_token_rows: list[list[dict[str, float]]] = []
    for depth in range(delta.shape[0]):
        rows = []
        for token in range(delta.shape[1]):
            norm = float(delta_l2[depth, token])
            rows.append(
                {
                    "visual_residual_l2": norm,
                    "visual_residual_to_control_l2": float(
                        delta_l2[depth, token] / control_l2[depth, token].clamp_min(1.0e-12)
                    ),
                    "raw_visual_residual_l2": float(raw_delta_l2[depth, token]),
                    "raw_tangential_residual_l2": float(raw_tangential_l2[depth, token]),
                    "raw_tangential_fraction": float(
                        raw_tangential_l2[depth, token]
                        / raw_delta_l2[depth, token].clamp_min(1.0e-12)
                    ),
                    "raw_state_cosine": float(raw_state_cosine[depth, token]),
                    "raw_correct_to_control_norm_ratio": float(
                        raw_correct_l2[depth, token]
                        / raw_control_l2[depth, token].clamp_min(1.0e-12)
                    ),
                    "gold_logit_gain": float(gold_gain[depth, token]),
                    "centered_gold_logit_gain": float(centered_gold_gain[depth, token]),
                    "centered_gold_gain_per_residual_l2": (
                        float(centered_gold_gain[depth, token]) / max(norm, 1.0e-12)
                    ),
                }
            )
        layer_token_rows.append(rows)

    correct_final = correct_states[-1]
    control_final = control_states[-1]
    correct_logits = correct_final @ weight.T
    control_logits = control_final @ weight.T
    correct_nll = F.cross_entropy(correct_logits, targets, reduction="none")
    control_nll = F.cross_entropy(control_logits, targets, reduction="none")
    probabilities = torch.softmax(control_logits, dim=-1)
    control_ce_gradient = probabilities @ weight - target_weight
    control_ce_descent = -control_ce_gradient
    final_delta = delta[-1]
    descent_dot = (final_delta * control_ce_descent).sum(dim=-1)
    descent_cosine = F.cosine_similarity(final_delta, control_ce_descent, dim=-1)
    exact_gain = control_nll - correct_nll
    final_rows = []
    for token in range(final_delta.shape[0]):
        norm = float(delta_l2[-1, token])
        final_rows.append(
            {
                **layer_token_rows[-1][token],
                "token_index": token + 1,
                "predictor_kind": "last_image_row" if token == 0 else "caption_text_query",
                "target_id": int(targets[token]),
                "target_text": tokenizer.decode([int(targets[token])]),
                "nll_correct": float(correct_nll[token]),
                "nll_control": float(control_nll[token]),
                "exact_gold_nll_gain": float(exact_gain[token]),
                "exact_nll_gain_per_residual_l2": float(exact_gain[token]) / max(norm, 1.0e-12),
                "control_ce_descent_cosine": float(descent_cosine[token]),
                "control_ce_first_order_nll_gain": float(descent_dot[token]),
            }
        )

    layers = []
    for depth, rows in enumerate(layer_token_rows):
        layers.append(
            {
                "depth": depth,
                "windows": {
                    name: mean_rows(rows[window], LAYER_METRICS) for name, window in WINDOWS.items()
                },
            }
        )
    input_delta = correct.raw_boundary_states[:-1] - control.raw_boundary_states[:-1]
    attention_delta = correct.attention_updates - control.attention_updates
    post_attention_delta = correct.post_attention_states - control.post_attention_states
    mlp_delta = correct.mlp_updates - control.mlp_updates
    output_delta = correct.raw_boundary_states[1:] - control.raw_boundary_states[1:]
    input_l2 = torch.linalg.vector_norm(input_delta, dim=-1)
    attention_l2 = torch.linalg.vector_norm(attention_delta, dim=-1)
    post_attention_l2 = torch.linalg.vector_norm(post_attention_delta, dim=-1)
    mlp_l2 = torch.linalg.vector_norm(mlp_delta, dim=-1)
    output_l2 = torch.linalg.vector_norm(output_delta, dim=-1)
    sublayer_rows = []
    for layer_index in range(input_delta.shape[0]):
        rows = []
        for token in range(input_delta.shape[1]):
            rows.append(
                {
                    "layer_input_delta_l2": float(input_l2[layer_index, token]),
                    "attention_update_delta_l2": float(attention_l2[layer_index, token]),
                    "post_attention_delta_l2": float(post_attention_l2[layer_index, token]),
                    "attention_residual_alignment": float(
                        F.cosine_similarity(
                            input_delta[layer_index, token],
                            attention_delta[layer_index, token],
                            dim=0,
                        )
                    ),
                    "post_attention_to_input_l2": float(
                        post_attention_l2[layer_index, token]
                        / input_l2[layer_index, token].clamp_min(1.0e-12)
                    ),
                    "mlp_update_delta_l2": float(mlp_l2[layer_index, token]),
                    "layer_output_delta_l2": float(output_l2[layer_index, token]),
                    "mlp_residual_alignment": float(
                        F.cosine_similarity(
                            post_attention_delta[layer_index, token],
                            mlp_delta[layer_index, token],
                            dim=0,
                        )
                    ),
                    "layer_output_to_post_attention_l2": float(
                        output_l2[layer_index, token]
                        / post_attention_l2[layer_index, token].clamp_min(1.0e-12)
                    ),
                }
            )
        sublayer_rows.append(rows)
    return {
        "layers": layers,
        "sublayers": [
            {
                "layer": layer_index + 1,
                "windows": {
                    name: mean_rows(rows[window], SUBLAYER_METRICS)
                    for name, window in WINDOWS.items()
                },
            }
            for layer_index, rows in enumerate(sublayer_rows)
        ],
        "final_tokens": final_rows,
        "final_windows": {
            name: mean_rows(final_rows[window], FINAL_METRICS) for name, window in WINDOWS.items()
        },
    }


def aggregate_model(samples: list[dict[str, Any]], resamples: int, seed: int) -> dict[str, Any]:
    result: dict[str, Any] = {}
    for control in CONTROLS:
        final_windows = {}
        for window in WINDOWS:
            final_windows[window] = {
                metric: bootstrap(
                    [
                        sample["comparisons"][control]["final_windows"][window][metric]
                        for sample in samples
                    ],
                    resamples,
                    seed,
                )
                for metric in FINAL_METRICS
            }
        depths = []
        num_depths = len(samples[0]["comparisons"][control]["layers"])
        for depth in range(num_depths):
            depths.append(
                {
                    "depth": depth,
                    "windows": {
                        window: {
                            metric: bootstrap(
                                [
                                    sample["comparisons"][control]["layers"][depth]["windows"][
                                        window
                                    ][metric]
                                    for sample in samples
                                ],
                                resamples,
                                seed,
                            )
                            for metric in LAYER_METRICS
                        }
                        for window in WINDOWS
                    },
                }
            )
        sublayers = []
        num_sublayers = len(samples[0]["comparisons"][control]["sublayers"])
        for layer_index in range(num_sublayers):
            sublayers.append(
                {
                    "layer": layer_index + 1,
                    "windows": {
                        window: {
                            metric: bootstrap(
                                [
                                    sample["comparisons"][control]["sublayers"][layer_index][
                                        "windows"
                                    ][window][metric]
                                    for sample in samples
                                ],
                                resamples,
                                seed,
                            )
                            for metric in SUBLAYER_METRICS
                        }
                        for window in WINDOWS
                    },
                }
            )
        result[control] = {
            "final_windows": final_windows,
            "depths": depths,
            "sublayers": sublayers,
        }
    return result


def paired_model_contrast(
    left: dict[str, Any],
    right: dict[str, Any],
    resamples: int,
    seed: int,
) -> dict[str, Any]:
    """Return paired left-minus-right effects over the identical sample keys."""
    left_samples = left["samples"]
    right_samples = right["samples"]
    if [sample["key"] for sample in left_samples] != [sample["key"] for sample in right_samples]:
        raise ValueError("paired model contrast requires identical ordered sample keys")
    result: dict[str, Any] = {}
    for control in CONTROLS:
        final_windows = {}
        for window in WINDOWS:
            final_windows[window] = {
                metric: bootstrap(
                    [
                        left_sample["comparisons"][control]["final_windows"][window][metric]
                        - right_sample["comparisons"][control]["final_windows"][window][metric]
                        for left_sample, right_sample in zip(
                            left_samples, right_samples, strict=True
                        )
                    ],
                    resamples,
                    seed,
                )
                for metric in FINAL_METRICS
            }
        depths = []
        num_depths = len(left_samples[0]["comparisons"][control]["layers"])
        for depth in range(num_depths):
            depths.append(
                {
                    "depth": depth,
                    "windows": {
                        window: {
                            metric: bootstrap(
                                [
                                    left_sample["comparisons"][control]["layers"][depth]["windows"][
                                        window
                                    ][metric]
                                    - right_sample["comparisons"][control]["layers"][depth][
                                        "windows"
                                    ][window][metric]
                                    for left_sample, right_sample in zip(
                                        left_samples, right_samples, strict=True
                                    )
                                ],
                                resamples,
                                seed,
                            )
                            for metric in LAYER_METRICS
                        }
                        for window in WINDOWS
                    },
                }
            )
        sublayers = []
        num_sublayers = len(left_samples[0]["comparisons"][control]["sublayers"])
        for layer_index in range(num_sublayers):
            sublayers.append(
                {
                    "layer": layer_index + 1,
                    "windows": {
                        window: {
                            metric: bootstrap(
                                [
                                    left_sample["comparisons"][control]["sublayers"][layer_index][
                                        "windows"
                                    ][window][metric]
                                    - right_sample["comparisons"][control]["sublayers"][
                                        layer_index
                                    ]["windows"][window][metric]
                                    for left_sample, right_sample in zip(
                                        left_samples, right_samples, strict=True
                                    )
                                ],
                                resamples,
                                seed,
                            )
                            for metric in SUBLAYER_METRICS
                        }
                        for window in WINDOWS
                    },
                }
            )
        result[control] = {
            "final_windows": final_windows,
            "depths": depths,
            "sublayers": sublayers,
        }
    return result


def retrieval_metrics(left: Tensor, right: Tensor, *, centered: bool) -> dict[str, Any]:
    left = left.float()
    right = right.float()
    if centered:
        left = left - left.mean(dim=0, keepdim=True)
        right = right - right.mean(dim=0, keepdim=True)
    left = F.normalize(left, dim=-1, eps=1.0e-12)
    right = F.normalize(right, dim=-1, eps=1.0e-12)
    similarity = left @ right.T
    count = similarity.shape[0]
    diagonal = similarity.diag()
    off_diagonal = similarity[~torch.eye(count, dtype=torch.bool)]
    ranks = (
        torch.argsort(similarity, dim=1, descending=True)
        .eq(torch.arange(count).unsqueeze(1))
        .nonzero(as_tuple=False)[:, 1]
        + 1
    )
    return {
        "count": count,
        "top1": float(ranks.eq(1).float().mean()),
        "mean_rank": float(ranks.float().mean()),
        "mean_reciprocal_rank": float(ranks.float().reciprocal().mean()),
        "positive_cosine": float(diagonal.mean()),
        "off_diagonal_cosine": float(off_diagonal.mean()),
        "cosine_margin": float(diagonal.mean() - off_diagonal.mean()),
        "left_cross_image_rms": float((left - left.mean(0)).square().mean().sqrt()),
        "right_cross_image_rms": float((right - right.mean(0)).square().mean().sqrt()),
    }


def retrieval_suite(caches: dict[str, dict[str, list[Tensor]]], head: nn.Module) -> dict[str, Any]:
    suite: dict[str, Any] = {}
    for label, conditions in caches.items():
        stacked = {
            condition: {
                kind: torch.stack(conditions[f"{condition}_{kind}"]) for kind in ("query", "target")
            }
            for condition in CONDITIONS
        }
        with torch.inference_mode():
            predicted = {
                condition: head(values["query"].float()).float()
                for condition, values in stacked.items()
            }
        cases = {
            "native_content_identity": (predicted["correct"], stacked["correct"]["target"]),
            "native_blank_geometry_only": (predicted["blank"], stacked["blank"]["target"]),
            "native_query_to_blank_target": (
                predicted["correct"],
                stacked["blank"]["target"],
            ),
            "fixed_geometry_content_identity": (
                predicted["fixed_square"],
                stacked["fixed_square"]["target"],
            ),
            "fixed_geometry_blank": (
                predicted["fixed_square_blank"],
                stacked["fixed_square_blank"]["target"],
            ),
            "fixed_geometry_content_delta": (
                predicted["fixed_square"] - predicted["fixed_square_blank"],
                stacked["fixed_square"]["target"] - stacked["fixed_square_blank"]["target"],
            ),
            "direct_no_head_native_content": (
                stacked["correct"]["query"],
                stacked["correct"]["target"],
            ),
            "direct_no_head_fixed_content": (
                stacked["fixed_square"]["query"],
                stacked["fixed_square"]["target"],
            ),
        }
        suite[label] = {
            name: {
                "uncentered": retrieval_metrics(left, right, centered=False),
                "centered": retrieval_metrics(left, right, centered=True),
            }
            for name, (left, right) in cases.items()
        }
    return suite


def local_objective_geometry(
    model: Any,
    head: nn.Module,
    cache: dict[str, list[Tensor]],
    target_ids: list[int],
    target_texts: list[str],
    *,
    condition: str,
    aux_weight: float,
    resamples: int,
    seed: int,
) -> dict[str, Any]:
    device = model.device
    query = torch.stack(cache[f"{condition}_query"]).to(device).float().requires_grad_(True)
    target = torch.stack(cache[f"{condition}_target"]).to(device).float()
    head = copy.deepcopy(head).to(device).float().eval()
    weight = model.lm_head.weight.detach().float()
    token_ids = torch.tensor(target_ids, device=device)

    prediction = F.normalize(head(query), dim=-1)
    normalized_target = F.normalize(target, dim=-1)
    nce_logits = (
        prediction
        @ normalized_target.T
        / float(getattr(model.config, "visual_aux_temperature", 0.07))
    )
    nce_labels = torch.arange(query.shape[0], device=device)
    nce_loss = F.cross_entropy(nce_logits, nce_labels)
    aux_gradient = torch.autograd.grad(nce_loss, query, retain_graph=True)[0]
    head_gradients = torch.autograd.grad(nce_loss, tuple(head.parameters()), retain_graph=False)

    ce_logits = query @ weight.T
    ce_losses = F.cross_entropy(ce_logits, token_ids, reduction="none")
    ce_loss = ce_losses.mean()
    ce_gradient = torch.autograd.grad(ce_loss, query)[0]
    cosine = F.cosine_similarity(ce_gradient, aux_gradient, dim=-1)
    ce_norm = torch.linalg.vector_norm(ce_gradient, dim=-1)
    aux_norm = torch.linalg.vector_norm(aux_gradient, dim=-1)
    dot = (ce_gradient * aux_gradient).sum(dim=-1)
    weighted_ratio = aux_weight * aux_norm / ce_norm.clamp_min(1.0e-12)
    rows = []
    for index in range(query.shape[0]):
        rows.append(
            {
                "index": index,
                "target_id": target_ids[index],
                "target_text": target_texts[index],
                "ce_nll": float(ce_losses[index].detach()),
                "ce_gradient_l2": float(ce_norm[index].detach()),
                "aux_gradient_l2": float(aux_norm[index].detach()),
                "weighted_aux_to_ce_gradient_l2": float(weighted_ratio[index].detach()),
                "ce_aux_gradient_cosine": float(cosine[index].detach()),
                "aux_step_first_order_ce_change": float((-aux_weight * dot[index]).detach()),
            }
        )
    metric_names = (
        "ce_nll",
        "ce_gradient_l2",
        "aux_gradient_l2",
        "weighted_aux_to_ce_gradient_l2",
        "ce_aux_gradient_cosine",
        "aux_step_first_order_ce_change",
    )
    unique, counts = np.unique(np.asarray(target_ids), return_counts=True)
    return {
        "condition": condition,
        "local_site": "final hidden state at the first genuine caption-text query",
        "nce_loss": float(nce_loss.detach()),
        "nce_top1": float(nce_logits.argmax(-1).eq(nce_labels).float().mean()),
        "aux_weight": aux_weight,
        "head_parameter_gradient_l2": math.sqrt(
            sum(float(gradient.detach().float().square().sum()) for gradient in head_gradients)
        ),
        "target_token_unique": int(unique.size),
        "target_token_majority_fraction": float(counts.max() / counts.sum()),
        "rows": rows,
        "aggregate": {
            metric: bootstrap([row[metric] for row in rows], resamples, seed)
            for metric in metric_names
        },
    }


def write_partial(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n")


def evaluate_model(
    label: str,
    checkpoint: Path,
    samples: list[dict[str, Any]],
    pil_images: list[Image.Image],
    fixed_square_size: int,
    trained_head: nn.Module | None,
    args: argparse.Namespace,
) -> tuple[dict[str, Any], dict[str, list[Tensor]], nn.Module | None]:
    torch.cuda.reset_peak_memory_stats()
    model, processor, model_info = load_model(str(checkpoint), bf16=True)
    if str(getattr(model.config, "conversation_version", "")) != "plain":
        raise ValueError(f"{checkpoint} is not a plain-caption checkpoint")
    conversation_lib.default_conversation = conversation_lib.conv_templates["plain"]
    model.config.loss_chunk_size = 0
    model.eval()
    bypass_handle = None
    if label == args.bypass_label:
        layer_number = int(args.bypass_text_mlp_layer)
        if not 1 <= layer_number <= len(model.model.layers):
            raise ValueError(f"bypass layer {layer_number} is outside 1..{len(model.model.layers)}")
        bypass_mlp = model.model.layers[layer_number - 1].mlp
        if not getattr(bypass_mlp, "_visual_expert_installed", False):
            raise ValueError("text-MLP bypass requires the native routed visual expert")

        def bypass_text_rows(module: nn.Module, _args: Any, output: Tensor) -> Tensor:
            mask = getattr(module, "_visual_mask", None)
            if mask is None:
                raise RuntimeError("text-MLP bypass found no image-row routing mask")
            return output * mask.to(device=output.device, dtype=output.dtype)

        # Register before the boundary-capture hooks so the recorded MLP update
        # and layer output are the actual intervened tensors.
        bypass_handle = bypass_mlp.register_forward_hook(bypass_text_rows)
    if label == args.head_source:
        source_head = getattr(model, "visual_aux_head", None)
        if (
            source_head is None
            or str(getattr(model.config, "visual_aux_objective", "")) != "read_nce"
        ):
            raise ValueError("head source must be a checkpoint with a read-NCE head")
        trained_head = copy.deepcopy(source_head).float().cpu().eval()
    if trained_head is None:
        raise RuntimeError("head-source model must be evaluated before other models")

    weight = model.lm_head.weight.detach().float()
    weight_mean = weight.mean(dim=0)
    cache: dict[str, list[Tensor]] = {
        f"{condition}_{kind}": [] for condition in CONDITIONS for kind in ("query", "target")
    }
    sample_rows = []
    for index, (sample, correct_image) in enumerate(zip(samples, pil_images, strict=True)):
        input_ids, labels, data_args = reference_inputs(model, processor, sample["reference"])
        shuffled = pil_images[(index + 1) % len(pil_images)]
        blank = Image.new("RGB", correct_image.size, color=(127, 127, 127))
        fixed = correct_image.resize(
            (fixed_square_size, fixed_square_size), resample=Image.Resampling.BICUBIC
        )
        fixed_blank = Image.new(
            "RGB", (fixed_square_size, fixed_square_size), color=(127, 127, 127)
        )
        images = {
            "correct": correct_image,
            "shuffled": shuffled,
            "blank": blank,
            "fixed_square": fixed,
            "fixed_square_blank": fixed_blank,
        }
        snapshots = {
            condition: condition_snapshot(model, processor, image, input_ids, labels, data_args)
            for condition, image in images.items()
        }
        targets = snapshots["correct"].targets
        if not all(torch.equal(targets, snapshot.targets) for snapshot in snapshots.values()):
            raise ValueError("caption token targets changed across conditions")
        first_query_target = int(targets[1])
        first_query_text = processor.tokenizer.decode([first_query_target])
        for condition, snapshot in snapshots.items():
            cache[f"{condition}_query"].append(snapshot.query)
            cache[f"{condition}_target"].append(snapshot.image_target)
        sample_rows.append(
            {
                "key": sample["key"],
                "image": sample["image"],
                "shuffled_donor_key": samples[(index + 1) % len(samples)]["key"],
                "first_query_target_id": first_query_target,
                "first_query_target_text": first_query_text,
                "target_ids_first8": [int(token) for token in targets],
                "target_text_first8": [
                    processor.tokenizer.decode([int(token)]) for token in targets
                ],
                "geometry": {
                    condition: {
                        "image_tokens": snapshot.image_tokens,
                        "grid_width": snapshot.grid_width,
                        "grid_height": snapshot.grid_height,
                        "final_norm_max_abs_error": snapshot.final_norm_max_abs_error,
                        "final_norm_relative_rms_error": (snapshot.final_norm_relative_rms_error),
                    }
                    for condition, snapshot in snapshots.items()
                },
                "comparisons": {
                    control: compare_conditions(
                        model,
                        weight,
                        weight_mean,
                        snapshots["correct"],
                        snapshots[control],
                        processor.tokenizer,
                    )
                    for control in CONTROLS
                },
            }
        )
        print(
            f"[{label}] {index + 1:02d}/{len(samples)} {sample['key']} "
            f"tokens={snapshots['correct'].image_tokens} "
            f"blank_gain={sample_rows[-1]['comparisons']['blank']['final_windows']['first_7_text_queries']['exact_gold_nll_gain']:+.4f} "
            f"max_mem={torch.cuda.max_memory_allocated() / 2**30:.1f}GiB",
            flush=True,
        )
        del snapshots
        gc.collect()
        torch.cuda.empty_cache()

    first_query_ids = [int(sample["first_query_target_id"]) for sample in sample_rows]
    first_query_texts = [str(sample["first_query_target_text"]) for sample in sample_rows]
    local_geometry = {
        condition: local_objective_geometry(
            model,
            trained_head,
            cache,
            first_query_ids,
            first_query_texts,
            condition=condition,
            aux_weight=args.aux_weight,
            resamples=args.bootstrap_resamples,
            seed=args.bootstrap_seed,
        )
        for condition in ("correct", "fixed_square")
    }
    result = {
        "label": label,
        "checkpoint": str(checkpoint),
        "intervention": (
            {"kind": "bypass_text_mlp", "layer": args.bypass_text_mlp_layer}
            if label == args.bypass_label
            else None
        ),
        "model_info": model_info,
        "samples": sample_rows,
        "aggregate": aggregate_model(sample_rows, args.bootstrap_resamples, args.bootstrap_seed),
        "local_ce_vs_read_nce": local_geometry,
        "max_cuda_memory_gb": torch.cuda.max_memory_allocated() / 2**30,
    }
    if bypass_handle is not None:
        bypass_handle.remove()
    del weight, weight_mean, model, processor
    gc.collect()
    torch.cuda.empty_cache()
    return result, cache, trained_head


def main() -> None:
    args = parse_args()
    if args.max_samples < 2:
        raise ValueError("read-NCE audit requires at least two samples")
    if args.fixed_square_size < 16 or args.bootstrap_resamples < 1:
        raise ValueError("fixed square size and bootstrap resamples must be positive")
    if not math.isfinite(args.aux_weight) or args.aux_weight <= 0:
        raise ValueError("aux weight must be finite and positive")
    if (args.bypass_text_mlp_layer is None) != (args.bypass_label is None):
        raise ValueError("--bypass-text-mlp-layer and --bypass-label must be set together")
    models = dict(args.model)
    if len(models) != len(args.model):
        raise ValueError("model labels must be unique")
    if args.head_source not in models:
        raise ValueError("--head-source must name one of the --model labels")
    if args.bypass_label is not None and args.bypass_label not in models:
        raise ValueError("--bypass-label must name one of the --model labels")
    ordered_models = [(args.head_source, models.pop(args.head_source)), *models.items()]

    manifest_path = args.eval_set_dir / "manifest.json"
    manifest = json.loads(manifest_path.read_text())
    samples = manifest["samples"][: args.max_samples]
    pil_images = []
    for sample in samples:
        with Image.open(args.eval_set_dir / sample["image"]) as source:
            pil_images.append(source.convert("RGB"))

    payload: dict[str, Any] = {
        "schema_version": 2,
        "diagnostic": "ARM-C final-state lexical mediation and read-NCE shortcut audit",
        "data_contract": {
            "manifest": str(manifest_path.resolve()),
            "dataset": manifest.get("dataset"),
            "selection_kind": manifest.get("selection_kind"),
            "num_samples": len(samples),
            "sample_keys": [sample["key"] for sample in samples],
            "caption": "unchanged complete GPT reference under exact teacher forcing",
            "controls": {
                "shuffled": "next fixed-set image",
                "blank": "RGB(127,127,127) at the source image size",
                "fixed_square": f"bicubic resize to {args.fixed_square_size}x{args.fixed_square_size}",
                "fixed_square_blank": (
                    f"RGB(127,127,127) at {args.fixed_square_size}x{args.fixed_square_size}"
                ),
            },
            "updates": "none",
            "inference_intervention": (
                {
                    "model": args.bypass_label,
                    "kind": "zero existing MLP update on text rows",
                    "layer": args.bypass_text_mlp_layer,
                    "parameters_changed": False,
                }
                if args.bypass_label is not None
                else None
            ),
        },
        "interpretation_contract": {
            "visual_residual": "final-norm h(correct image) - h(control image)",
            "raw_radial_tangential": (
                "the raw correct-minus-control boundary residual is decomposed into the "
                "component parallel to the control state and its orthogonal complement; "
                "a large raw residual with tiny tangential fraction is mainly an amplitude channel"
            ),
            "sublayer_decomposition": (
                "actual BF16 forward tensors recorded at decoder input, self-attention update, "
                "post-attention residual, MLP update, and layer output; differences are not "
                "reconstructed algebraically across BF16 residual additions"
            ),
            "gold_logit_gain": "checkpoint LM-head gold logit under correct minus control",
            "centered_gold_logit_gain": ("gold logit gain minus the mean-vocabulary logit gain"),
            "exact_gold_nll_gain": "NLL(control) - NLL(correct); positive favors the image",
            "local_gradient": (
                "exact loss gradients with respect to the same final hidden state; "
                "not a claim about full-parameter gradient cosine; read-NCE negatives "
                "are the fixed evaluation set rather than the original training batch"
            ),
            "fixed_geometry": (
                "all images share one patch geometry, removing size/aspect/token-count identity; "
                "it does not distinguish semantic content from lower-level pixel identity"
            ),
            "head_transfer": (
                "the trained read-NCE head is applied unchanged across checkpoints; "
                "cross-checkpoint values can also reflect residual-coordinate drift"
            ),
            "uncertainty": "paired image bootstrap 95% interval; not a training-seed interval",
        },
        "head_source": args.head_source,
        "aux_weight": args.aux_weight,
        "checkpoint_provenance": {
            label: checkpoint_provenance(checkpoint, include_hash=not args.skip_checkpoint_hash)
            for label, checkpoint in ordered_models
        },
        "models": {},
    }
    write_partial(args.output, payload)
    caches: dict[str, dict[str, list[Tensor]]] = {}
    trained_head: nn.Module | None = None
    for label, checkpoint in ordered_models:
        result, cache, trained_head = evaluate_model(
            label,
            checkpoint,
            samples,
            pil_images,
            args.fixed_square_size,
            trained_head,
            args,
        )
        payload["models"][label] = result
        caches[label] = cache
        write_partial(args.output, payload)
    if trained_head is None:
        raise RuntimeError("read-NCE head was not loaded")
    payload["paired_model_contrasts"] = {
        f"{left}_minus_{right}": paired_model_contrast(
            payload["models"][left],
            payload["models"][right],
            args.bootstrap_resamples,
            args.bootstrap_seed,
        )
        for left, right in (
            (args.head_source, "integrated"),
            ("external", "integrated"),
        )
        if left in payload["models"] and right in payload["models"]
    }
    payload["read_nce_head_transfer"] = retrieval_suite(caches, trained_head)
    write_partial(args.output, payload)
    print(f"output={args.output.resolve()}", flush=True)


if __name__ == "__main__":
    main()
