"""Test whether ARM-C caption failure is a visual-to-text coordinate mismatch.

The successful external-ARM-C-encoder VLM and the weak integrated visual-FFN
VLM have identical Qwen width/depth and aligned image-token geometry.  This
script uses disjoint fit/eval image sets to test whether the vectors that enter
their attention projections differ by a simple coordinate transform.

It fits five held-out alignment conditions:

* identity (no map);
* one orthogonal map shared by every layer;
* one unconstrained linear map shared by every layer;
* independent orthogonal maps per layer (diagnostic upper bound); and
* independent linear maps per layer (diagnostic upper bound).

The causal test is deliberately stricter than replacing image residuals.  On a
second integrated-model pass it restores every image row to the unmodified
native trajectory at every decoder-layer input, and applies a fitted map only
to the inputs of K/V projections.  Text queries therefore read mapped image
K/V, while the ARM-C visual stream remains exactly unchanged.  This isolates
readability from visual retention without adding a second encoder or a second
visual forward pass to the proposed architecture (the native replay here is an
evaluation control, not a deployment design).
"""

from __future__ import annotations

import argparse
import gc
import html
import json
import math
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import torch
import torch.nn.functional as F
from attention_bridge_common import AttentionBridgeCapture, PreparedBackboneBatch
from caption_cross_model_intervention import (
    nll_metrics,
    prepare_batch,
    validate_geometry,
)
from PIL import Image
from torch import Tensor

from vlm.inference.eval import load_model
from vlm.models.gen_rope import build_mixed_mrope_position_ids
from vlm.utils import conversation as conversation_lib

NUM_LAYERS = 28
METHODS = (
    "identity",
    "shared_orthogonal",
    "shared_linear",
    "per_layer_orthogonal",
    "per_layer_linear",
)


@dataclass
class InterfaceSnapshot:
    raw_inputs: dict[int, Tensor] = field(default_factory=dict)
    attention_inputs: dict[int, Tensor] = field(default_factory=dict)
    final_hidden: Tensor | None = None


class InterfaceCapture:
    """Capture raw layer inputs and the post-input-norm attention inputs."""

    def __init__(self, model: Any) -> None:
        self.snapshot = InterfaceSnapshot()
        self.handles = []
        for index, layer in enumerate(model.model.layers):
            self.handles.append(
                layer.register_forward_pre_hook(self._raw_hook(index), with_kwargs=True)
            )
            self.handles.append(
                layer.self_attn.register_forward_pre_hook(
                    self._attention_hook(index), with_kwargs=True
                )
            )

    def _raw_hook(self, index: int):
        def hook(_module: Any, args: tuple[Any, ...], kwargs: dict[str, Any]) -> None:
            hidden = kwargs.get("hidden_states", args[0] if args else None)
            if not isinstance(hidden, Tensor):
                raise RuntimeError("decoder layer did not receive hidden_states")
            self.snapshot.raw_inputs[index] = hidden.detach().clone()

        return hook

    def _attention_hook(self, index: int):
        def hook(_module: Any, args: tuple[Any, ...], kwargs: dict[str, Any]) -> None:
            hidden = kwargs.get("hidden_states", args[0] if args else None)
            if not isinstance(hidden, Tensor):
                raise RuntimeError("attention did not receive hidden_states")
            self.snapshot.attention_inputs[index] = hidden.detach().clone()

        return hook

    def close(self) -> None:
        for handle in self.handles:
            handle.remove()
        self.handles.clear()


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--encoder-checkpoint", type=Path, required=True)
    parser.add_argument("--integrated-checkpoint", type=Path, required=True)
    parser.add_argument("--fit-set-dir", type=Path, required=True)
    parser.add_argument("--eval-set-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--fit-samples", type=int, default=64)
    parser.add_argument("--eval-samples", type=int, default=12)
    parser.add_argument("--tokens-per-image", type=int, default=64)
    parser.add_argument("--max-target-tokens", type=int, default=64)
    parser.add_argument("--ridge", type=float, default=1.0e-3)
    return parser.parse_args()


def load_samples(directory: Path, limit: int) -> list[dict[str, Any]]:
    manifest_path = directory / "manifest.json"
    if not manifest_path.is_file():
        raise FileNotFoundError(manifest_path)
    samples = json.loads(manifest_path.read_text())["samples"][:limit]
    if len(samples) != limit:
        raise ValueError(f"requested {limit} samples from {directory}, found {len(samples)}")
    for sample in samples:
        if not (directory / sample["image"]).is_file():
            raise FileNotFoundError(directory / sample["image"])
    return samples


def open_image(directory: Path, sample: dict[str, Any]) -> Image.Image:
    with Image.open(directory / sample["image"]) as source:
        return source.convert("RGB")


def _install_backbone_state(
    model: Any, batch: PreparedBackboneBatch
) -> tuple[Tensor, Tensor | None]:
    xmodal_mode = str(getattr(model.config, "cross_modal_mask_mode", "none") or "none")
    backbone_mask: Tensor = batch.attention_mask
    if xmodal_mode != "none":
        backbone_mask = model.install_xmodal_masks(
            batch.attention_mask,
            batch.image_block_ids,
            batch.labels,
            None,
        )
    mrope_positions = None
    if bool(getattr(model.config, "vision_distill_transplant", False)):
        if batch.image_position_ids is None:
            raise ValueError("integrated ARM-C run requires image_position_ids")
        scalar = batch.attention_mask.long().cumsum(-1).sub(1).clamp_min(0)
        mrope_positions = build_mixed_mrope_position_ids(
            scalar,
            batch.image_block_ids,
            batch.image_position_ids,
        )
    return backbone_mask, mrope_positions


def _clear_backbone_state(model: Any) -> None:
    model._set_visual_mask(None)
    if bool(getattr(model.config, "cross_modal_value_adapter", False)) or bool(
        getattr(model.config, "edge_read_adapter", False)
    ):
        model._set_cross_modal_value_image_mask(None, clear_cache=True)
    for layer in model.model.layers:
        layer.self_attn._xmodal_mask = None
        layer.self_attn._xmodal_blocked_image_keys = None


def run_capture(
    model: Any,
    batch: PreparedBackboneBatch,
    *,
    bridge: AttentionBridgeCapture | None = None,
) -> InterfaceSnapshot:
    backbone_mask, mrope_positions = _install_backbone_state(model, batch)
    route = batch.image_mask.unsqueeze(-1).to(batch.inputs_embeds.dtype)
    model._set_visual_mask(route)
    if bool(getattr(model.config, "cross_modal_value_adapter", False)) or bool(
        getattr(model.config, "edge_read_adapter", False)
    ):
        model._set_cross_modal_value_image_mask(route, clear_cache=True)
    capture = InterfaceCapture(model)
    if bridge is not None:
        bridge.begin(batch)
    try:
        with torch.inference_mode():
            output = model.model_forward_with_mrope(
                mrope_positions,
                inputs_embeds=batch.inputs_embeds,
                attention_mask=backbone_mask,
                use_cache=False,
                return_dict=True,
            )
        capture.snapshot.final_hidden = output.last_hidden_state.detach().clone()
        return capture.snapshot
    finally:
        capture.close()
        _clear_backbone_state(model)


def sample_image_rows(
    snapshot: InterfaceSnapshot,
    image_mask: Tensor,
    count: int,
    seed: int,
) -> Tensor:
    rows = int(image_mask.sum())
    if rows <= 0:
        raise ValueError("sample has no image rows")
    generator = torch.Generator(device="cpu").manual_seed(seed)
    indices = torch.randperm(rows, generator=generator)[: min(count, rows)].to(image_mask.device)
    return torch.stack(
        [
            snapshot.attention_inputs[layer][image_mask][indices].float()
            for layer in range(NUM_LAYERS)
        ]
    )


def fit_covariances(
    encoder: Any,
    encoder_processor: Any,
    integrated: Any,
    integrated_processor: Any,
    directory: Path,
    samples: list[dict[str, Any]],
    tokens_per_image: int,
) -> tuple[Tensor, Tensor, int]:
    device = integrated.device
    width = int(integrated.config.hidden_size)
    xx = torch.zeros((NUM_LAYERS, width, width), dtype=torch.float32, device=device)
    xy = torch.zeros_like(xx)
    row_count = 0
    for index, sample in enumerate(samples):
        image = open_image(directory, sample)
        encoder_batch, encoder_ids, encoder_labels = prepare_batch(
            encoder, encoder_processor, image, sample["reference"], 8
        )
        integrated_batch, integrated_ids, integrated_labels = prepare_batch(
            integrated, integrated_processor, image, sample["reference"], 8
        )
        validate_geometry(
            encoder_batch,
            integrated_batch,
            encoder_ids,
            integrated_ids,
            encoder_labels,
            integrated_labels,
        )
        encoder_snapshot = run_capture(encoder, encoder_batch)
        integrated_snapshot = run_capture(integrated, integrated_batch)
        x = sample_image_rows(
            integrated_snapshot,
            integrated_batch.image_mask,
            tokens_per_image,
            1701 + index,
        )
        y = sample_image_rows(
            encoder_snapshot,
            encoder_batch.image_mask,
            tokens_per_image,
            1701 + index,
        )
        if x.shape != y.shape:
            raise ValueError(f"sampled geometry differs: {tuple(x.shape)} vs {tuple(y.shape)}")
        xx.add_(torch.bmm(x.transpose(1, 2), x))
        xy.add_(torch.bmm(x.transpose(1, 2), y))
        row_count += int(x.shape[1])
        print(
            f"fit [{index + 1:02d}/{len(samples)}] key={sample['key']} "
            f"image_rows={int(integrated_batch.image_mask.sum())} sampled={x.shape[1]}",
            flush=True,
        )
        del encoder_snapshot, integrated_snapshot, x, y
    return xx, xy, row_count


def effective_rank(singular_values: Tensor) -> float:
    values = singular_values.double().clamp_min(0)
    probabilities = values / values.sum().clamp_min(1.0e-30)
    entropy = -(probabilities * probabilities.clamp_min(1.0e-30).log()).sum()
    return float(entropy.exp())


def fit_maps(xx: Tensor, xy: Tensor, ridge: float) -> tuple[dict[str, Tensor], dict[str, Any]]:
    width = xx.shape[-1]
    shared_xx = xx.sum(dim=0)
    shared_xy = xy.sum(dim=0)

    print("fit shared orthogonal map", flush=True)
    shared_u, shared_s, shared_vh = torch.linalg.svd(shared_xy, full_matrices=False)
    shared_orthogonal = shared_u @ shared_vh
    shared_scale = shared_xx.diagonal().mean().clamp_min(1.0e-8)
    identity = torch.eye(width, device=xx.device, dtype=xx.dtype)
    print("fit shared linear map", flush=True)
    shared_linear = torch.linalg.solve(
        shared_xx + ridge * shared_scale * identity,
        shared_xy,
    )

    per_orthogonal = []
    per_linear = []
    per_spectra = []
    for layer in range(NUM_LAYERS):
        print(f"fit per-layer maps [{layer + 1:02d}/{NUM_LAYERS}]", flush=True)
        u, singular_values, vh = torch.linalg.svd(xy[layer], full_matrices=False)
        per_orthogonal.append(u @ vh)
        per_spectra.append(singular_values)
        scale = xx[layer].diagonal().mean().clamp_min(1.0e-8)
        per_linear.append(torch.linalg.solve(xx[layer] + ridge * scale * identity, xy[layer]))
    per_orthogonal_t = torch.stack(per_orthogonal)
    per_linear_t = torch.stack(per_linear)
    del per_orthogonal, per_linear

    shared_linear_s = torch.linalg.svdvals(shared_linear)
    per_to_shared = F.cosine_similarity(
        per_orthogonal_t.flatten(1),
        shared_orthogonal.flatten().expand(NUM_LAYERS, -1),
        dim=-1,
    )
    maps = {
        "shared_orthogonal": shared_orthogonal,
        "shared_linear": shared_linear,
        "per_layer_orthogonal": per_orthogonal_t,
        "per_layer_linear": per_linear_t,
    }
    diagnostics = {
        "ridge": ridge,
        "shared_cross_covariance_effective_rank": effective_rank(shared_s),
        "shared_cross_covariance_stable_rank": float(
            shared_s.square().sum() / shared_s.max().square().clamp_min(1.0e-30)
        ),
        "shared_linear_effective_rank": effective_rank(shared_linear_s),
        "shared_linear_condition_number": float(
            shared_linear_s.max() / shared_linear_s.min().clamp_min(1.0e-12)
        ),
        "per_layer_cross_covariance_effective_rank": [
            effective_rank(values) for values in per_spectra
        ],
        "per_layer_orthogonal_cosine_to_shared": per_to_shared.cpu().tolist(),
        "shared_cross_covariance_spectrum": shared_s.cpu().tolist(),
        "shared_linear_spectrum": shared_linear_s.cpu().tolist(),
    }
    return maps, diagnostics


def map_for_layer(method: str, maps: dict[str, Tensor], layer: int) -> Tensor | None:
    if method == "identity":
        return None
    value = maps[method]
    return value[layer] if value.ndim == 3 else value


def row_cosine(left: Tensor, right: Tensor) -> Tensor:
    return F.cosine_similarity(left.float(), right.float(), dim=-1)


def project_kv(model: Any, layer_index: int, hidden: Tensor) -> tuple[Tensor, Tensor]:
    attention = model.model.layers[layer_index].self_attn
    head_dim = int(attention.head_dim)
    key = attention.k_proj(hidden.to(attention.k_proj.weight.dtype))
    key = attention.k_norm(key.view(hidden.shape[0], -1, head_dim)).flatten(1)
    value = attention.v_proj(hidden.to(attention.v_proj.weight.dtype))
    return key.float(), value.float()


@dataclass
class MetricSums:
    cosine_sum: float = 0.0
    squared_error_sum: float = 0.0
    target_power_sum: float = 0.0
    count: int = 0

    def add(self, prediction: Tensor, target: Tensor) -> None:
        self.cosine_sum += float(row_cosine(prediction, target).sum())
        self.squared_error_sum += float((prediction.float() - target.float()).square().sum())
        self.target_power_sum += float(target.float().square().sum())
        self.count += int(prediction.shape[0])

    def result(self) -> dict[str, float]:
        return {
            "mean_row_cosine": self.cosine_sum / self.count,
            "normalized_mse": self.squared_error_sum / max(self.target_power_sum, 1.0e-30),
            "rows": float(self.count),
        }


def geometry_metrics_for_sample(
    encoder: Any,
    integrated: Any,
    encoder_snapshot: InterfaceSnapshot,
    integrated_snapshot: InterfaceSnapshot,
    image_mask: Tensor,
    maps: dict[str, Tensor],
    accumulators: dict[str, list[dict[str, MetricSums]]],
) -> None:
    for layer in range(NUM_LAYERS):
        x = integrated_snapshot.attention_inputs[layer][image_mask].float()
        y = encoder_snapshot.attention_inputs[layer][image_mask].float()
        target_k, target_v = project_kv(encoder, layer, y)
        for method in METHODS:
            mapping = map_for_layer(method, maps, layer)
            prediction = x if mapping is None else x @ mapping
            pred_k, pred_v = project_kv(integrated, layer, prediction)
            accumulators[method][layer]["hidden"].add(prediction, y)
            accumulators[method][layer]["key"].add(pred_k, target_k)
            accumulators[method][layer]["value"].add(pred_v, target_v)


def new_geometry_accumulators() -> dict[str, list[dict[str, MetricSums]]]:
    return {
        method: [
            {"hidden": MetricSums(), "key": MetricSums(), "value": MetricSums()}
            for _ in range(NUM_LAYERS)
        ]
        for method in METHODS
    }


def finish_geometry(
    accumulators: dict[str, list[dict[str, MetricSums]]],
) -> dict[str, list[dict[str, Any]]]:
    result = {}
    for method, layers in accumulators.items():
        result[method] = []
        for layer_index, metrics in enumerate(layers, start=1):
            result[method].append(
                {
                    "layer": layer_index,
                    **{name: value.result() for name, value in metrics.items()},
                }
            )
    return result


def replace_rows(base: Tensor, donor: Tensor, mask: Tensor) -> Tensor:
    output = base.clone()
    output[mask] = donor.to(device=base.device, dtype=base.dtype)[mask]
    return output


class ReadTransformHooks:
    """Expose transformed image K/V only to text while replaying native image states."""

    def __init__(
        self,
        model: Any,
        native: InterfaceSnapshot,
        image_mask: Tensor,
        transform: Callable[[int, Tensor], Tensor],
        route: str,
    ) -> None:
        if route not in {"k", "v", "kv"}:
            raise ValueError(f"unknown read-map route: {route}")
        self.handles = []
        self.max_raw_replay_error = 0.0
        self.max_attention_input_replay_error = 0.0
        self.image_mask = image_mask
        for index, layer in enumerate(model.model.layers):
            self.handles.append(
                layer.register_forward_pre_hook(
                    self._restore_hook(index, native.raw_inputs[index]),
                    with_kwargs=True,
                )
            )
            self.handles.append(
                layer.self_attn.register_forward_pre_hook(
                    self._verify_attention_hook(native.attention_inputs[index]),
                    with_kwargs=True,
                )
            )
            if route in {"k", "kv"}:
                self.handles.append(
                    layer.self_attn.k_proj.register_forward_pre_hook(
                        self._projection_hook(index, transform)
                    )
                )
            if route in {"v", "kv"}:
                self.handles.append(
                    layer.self_attn.v_proj.register_forward_pre_hook(
                        self._projection_hook(index, transform)
                    )
                )

    def _restore_hook(self, _index: int, native: Tensor):
        def hook(
            _module: Any, args: tuple[Any, ...], kwargs: dict[str, Any]
        ) -> tuple[tuple[Any, ...], dict[str, Any]]:
            hidden = kwargs.get("hidden_states", args[0] if args else None)
            if not isinstance(hidden, Tensor):
                raise RuntimeError("decoder layer did not receive hidden states")
            if hidden.shape[:2] != self.image_mask.shape:
                # Cached generation decode emits one text row; image K/V are
                # already in the prefill cache and must not be remapped again.
                return args, kwargs
            restored = replace_rows(hidden, native, self.image_mask)
            error = float(
                (restored[self.image_mask] - native[self.image_mask])
                .detach()
                .abs()
                .max()
            )
            self.max_raw_replay_error = max(self.max_raw_replay_error, error)
            if "hidden_states" in kwargs:
                kwargs = {**kwargs, "hidden_states": restored}
            else:
                args = (restored, *args[1:])
            return args, kwargs

        return hook

    def _verify_attention_hook(self, native: Tensor):
        def hook(_module: Any, args: tuple[Any, ...], kwargs: dict[str, Any]) -> None:
            hidden = kwargs.get("hidden_states", args[0] if args else None)
            if not isinstance(hidden, Tensor):
                raise RuntimeError("attention did not receive hidden states")
            if hidden.shape[:2] != self.image_mask.shape:
                return
            error = float(
                (hidden[self.image_mask] - native[self.image_mask])
                .detach()
                .abs()
                .max()
            )
            self.max_attention_input_replay_error = max(
                self.max_attention_input_replay_error, error
            )

        return hook

    def _projection_hook(
        self,
        layer_index: int,
        transform: Callable[[int, Tensor], Tensor],
    ):
        def hook(_module: Any, args: tuple[Any, ...]) -> tuple[Any, ...]:
            hidden = args[0]
            if hidden.shape[:2] != self.image_mask.shape:
                return args
            mapped = hidden.clone()
            rows = hidden[self.image_mask]
            transformed = transform(layer_index, rows.float())
            if transformed.shape != rows.shape:
                raise ValueError(
                    f"read transform changed image-row shape at layer {layer_index + 1}: "
                    f"{tuple(rows.shape)} -> {tuple(transformed.shape)}"
                )
            mapped[self.image_mask] = transformed.to(hidden.dtype)
            return (mapped, *args[1:])

        return hook

    def close(self) -> None:
        for handle in self.handles:
            handle.remove()
        self.handles.clear()


class ReadMapHooks(ReadTransformHooks):
    """Matrix specialization of :class:`ReadTransformHooks`."""

    def __init__(
        self,
        model: Any,
        native: InterfaceSnapshot,
        image_mask: Tensor,
        maps: dict[str, Tensor],
        method: str,
        route: str,
    ) -> None:
        def transform(layer_index: int, rows: Tensor) -> Tensor:
            mapping = map_for_layer(method, maps, layer_index)
            if mapping is None:
                raise ValueError("read-map intervention cannot use identity")
            return rows @ mapping

        super().__init__(model, native, image_mask, transform, route)


def run_read_map(
    model: Any,
    batch: PreparedBackboneBatch,
    native: InterfaceSnapshot,
    maps: dict[str, Tensor],
    method: str,
    route: str,
    *,
    collect_bridge: bool,
) -> tuple[InterfaceSnapshot, list[dict[str, Any]] | None, dict[str, float]]:
    bridge = AttentionBridgeCapture(model, query_mode="caption") if collect_bridge else None
    hooks = ReadMapHooks(model, native, batch.image_mask, maps, method, route)
    try:
        snapshot = run_capture(model, batch, bridge=bridge)
        records = None if bridge is None else bridge.layer_records
        if records is not None and any(record is None for record in records):
            raise RuntimeError("attention bridge did not capture every layer")
        diagnostics = {
            "max_raw_replay_error": hooks.max_raw_replay_error,
            "max_attention_input_replay_error": hooks.max_attention_input_replay_error,
        }
        return snapshot, records, diagnostics
    finally:
        hooks.close()
        if bridge is not None:
            bridge.close()


def run_read_transform(
    model: Any,
    batch: PreparedBackboneBatch,
    native: InterfaceSnapshot,
    transform: Callable[[int, Tensor], Tensor],
    route: str,
    *,
    collect_bridge: bool,
) -> tuple[InterfaceSnapshot, list[dict[str, Any]] | None, dict[str, float]]:
    bridge = AttentionBridgeCapture(model, query_mode="caption") if collect_bridge else None
    hooks = ReadTransformHooks(model, native, batch.image_mask, transform, route)
    try:
        snapshot = run_capture(model, batch, bridge=bridge)
        records = None if bridge is None else bridge.layer_records
        if records is not None and any(record is None for record in records):
            raise RuntimeError("attention bridge did not capture every layer")
        diagnostics = {
            "max_raw_replay_error": hooks.max_raw_replay_error,
            "max_attention_input_replay_error": hooks.max_attention_input_replay_error,
        }
        return snapshot, records, diagnostics
    finally:
        hooks.close()
        if bridge is not None:
            bridge.close()


def mean(values: list[float]) -> float:
    return sum(values) / len(values)


def summarize_nll(rows: list[dict[str, Any]]) -> dict[str, Any]:
    result = {}
    for variant in dict.fromkeys(row["variant"] for row in rows):
        selected = [row for row in rows if row["variant"] == variant]
        result[variant] = {}
        for metric in ("all", "first_1", "first_8", "text_queries"):
            correct = mean(
                [row["nll"][metric] for row in selected if row["condition"] == "correct"]
            )
            shuffled = mean(
                [row["nll"][metric] for row in selected if row["condition"] == "shuffled"]
            )
            result[variant][metric] = {
                "correct": correct,
                "shuffled": shuffled,
                "shuffled_minus_correct": shuffled - correct,
            }
            blank_values = [
                row["nll"][metric] for row in selected if row["condition"] == "blank"
            ]
            if blank_values:
                blank = mean(blank_values)
                result[variant][metric].update(
                    blank=blank,
                    blank_minus_correct=blank - correct,
                )
    return result


def summarize_bridge(rows: list[dict[str, Any]]) -> dict[str, Any]:
    result = {}
    keys = (
        "attention_image_mass",
        "attention_image_mass_first_text_query",
        "attention_image_mass_first_8_text_queries",
        "image_output_over_residual",
        "image_output_over_residual_first_8_text_queries",
        "attention_modality_margin",
    )
    for variant in dict.fromkeys(row["variant"] for row in rows):
        selected = [row for row in rows if row["variant"] == variant]
        result[variant] = {
            key: mean([layer[key] for row in selected for layer in row["layers"]]) for key in keys
        }
        result[variant]["by_layer"] = [
            {
                "layer": layer + 1,
                **{key: mean([row["layers"][layer][key] for row in selected]) for key in keys},
            }
            for layer in range(NUM_LAYERS)
        ]
    return result


def svg_line_chart(
    series: dict[str, list[float]],
    *,
    title: str,
    y_label: str,
    width: int = 760,
    height: int = 330,
) -> str:
    colors = ["#666", "#1f77b4", "#ff7f0e", "#2ca02c", "#d62728"]
    all_values = [value for values in series.values() for value in values if math.isfinite(value)]
    low = min(all_values)
    high = max(all_values)
    if high <= low:
        high = low + 1.0
    left, right, top, bottom = 62, 18, 42, 48
    plot_w = width - left - right
    plot_h = height - top - bottom

    def x(index: int) -> float:
        return left + index * plot_w / (NUM_LAYERS - 1)

    def y(value: float) -> float:
        return top + (high - value) * plot_h / (high - low)

    parts = [
        f'<svg viewBox="0 0 {width} {height}" role="img" aria-label="{html.escape(title)}">',
        f'<text x="{width / 2}" y="22" text-anchor="middle" font-weight="700">{html.escape(title)}</text>',
        f'<line x1="{left}" y1="{top}" x2="{left}" y2="{height - bottom}" stroke="#999"/>',
        f'<line x1="{left}" y1="{height - bottom}" x2="{width - right}" y2="{height - bottom}" stroke="#999"/>',
    ]
    for tick in range(5):
        value = low + (high - low) * tick / 4
        py = y(value)
        parts.append(
            f'<line x1="{left}" y1="{py:.1f}" x2="{width - right}" y2="{py:.1f}" stroke="#eee"/>'
            f'<text x="{left - 8}" y="{py + 4:.1f}" text-anchor="end" font-size="11">{value:.2f}</text>'
        )
    for layer in (1, 7, 14, 21, 28):
        parts.append(
            f'<text x="{x(layer - 1):.1f}" y="{height - bottom + 19}" text-anchor="middle" font-size="11">{layer}</text>'
        )
    parts.append(
        f'<text x="{width / 2}" y="{height - 7}" text-anchor="middle" font-size="12">decoder layer</text>'
        f'<text x="14" y="{height / 2}" text-anchor="middle" font-size="12" transform="rotate(-90 14 {height / 2})">{html.escape(y_label)}</text>'
    )
    for color, (name, values) in zip(colors, series.items(), strict=True):
        points = " ".join(f"{x(i):.1f},{y(value):.1f}" for i, value in enumerate(values))
        parts.append(f'<polyline points="{points}" fill="none" stroke="{color}" stroke-width="2"/>')
    legend_x = left + 8
    for index, (color, name) in enumerate(zip(colors, series, strict=True)):
        ly = top + 15 + index * 18
        parts.append(
            f'<line x1="{legend_x}" y1="{ly}" x2="{legend_x + 22}" y2="{ly}" stroke="{color}" stroke-width="3"/>'
            f'<text x="{legend_x + 28}" y="{ly + 4}" font-size="11">{html.escape(name)}</text>'
        )
    parts.append("</svg>")
    return "".join(parts)


def write_html(result: dict[str, Any], path: Path) -> None:
    geometry = result["held_out_geometry"]
    hidden_chart = svg_line_chart(
        {
            method: [row["hidden"]["mean_row_cosine"] for row in geometry[method]]
            for method in METHODS
        },
        title="Held-out visual coordinate alignment",
        y_label="mean row cosine",
    )
    key_chart = svg_line_chart(
        {method: [row["key"]["mean_row_cosine"] for row in geometry[method]] for method in METHODS},
        title="K alignment after the integrated reader projection",
        y_label="mean row cosine",
    )
    nll_rows = []
    for variant, metrics in result["causal_nll_summary"].items():
        nll_rows.append(
            "<tr>"
            f"<td>{html.escape(variant)}</td>"
            f"<td>{metrics['all']['correct']:.4f}</td>"
            f"<td>{metrics['all']['shuffled_minus_correct']:+.4f}</td>"
            f"<td>{metrics['first_8']['correct']:.4f}</td>"
            f"<td>{metrics['first_8']['shuffled_minus_correct']:+.4f}</td>"
            "</tr>"
        )
    bridge_rows = []
    for variant, metrics in result["causal_attention_summary"].items():
        bridge_rows.append(
            "<tr>"
            f"<td>{html.escape(variant)}</td>"
            f"<td>{100 * metrics['attention_image_mass']:.2f}%</td>"
            f"<td>{100 * metrics['attention_image_mass_first_8_text_queries']:.2f}%</td>"
            f"<td>{100 * metrics['image_output_over_residual']:.2f}%</td>"
            f"<td>{metrics['attention_modality_margin']:+.3f}</td>"
            "</tr>"
        )
    diagnostics = result["map_diagnostics"]
    conclusion = result["conclusion"]
    path.write_text(
        """<!doctype html><meta charset="utf-8"><title>ARM-C visual coordinate map</title>
<style>
body{font:15px/1.55 system-ui;color:#1f2937;max-width:1180px;margin:auto;padding:28px;background:#fafafa}
h1,h2{color:#111827}.card{background:white;border:1px solid #ddd;border-radius:12px;padding:18px;margin:18px 0}
.verdict{border-left:6px solid #7c3aed}table{border-collapse:collapse;width:100%}th,td{border-bottom:1px solid #ddd;padding:8px;text-align:right}th:first-child,td:first-child{text-align:left}
svg{width:100%;height:auto;background:white}code{background:#eee;padding:2px 5px;border-radius:4px}.small{font-size:13px;color:#555}
</style>
<h1>Can one shared visual rotation make ARM-C readable?</h1>
<div class="card verdict"><b>Evidence-based verdict:</b> """
        + html.escape(conclusion)
        + "</div>"
        + '<div class="card"><h2>1. Held-out geometry</h2>'
        + hidden_chart
        + key_chart
        + "<p class='small'>Maps are fitted on a disjoint 64-image set. Curves above are measured on the fixed 12-image set. Orthogonal maps are exactly invertible; linear maps are full-rank ridge fits.</p></div>"
        + '<div class="card"><h2>2. Causal read-only K/V intervention</h2><table><thead><tr><th>Variant</th><th>Correct NLL</th><th>Shuffle gap</th><th>First-8 NLL</th><th>First-8 gap</th></tr></thead><tbody>'
        + "".join(nll_rows)
        + "</tbody></table><p class='small'>Every layer input replays the exact native image state; only K/V projection inputs see the map. Positive shuffled−correct is visual grounding.</p></div>"
        + '<div class="card"><h2>3. Did attention actually read the mapped view?</h2><table><thead><tr><th>Variant</th><th>Image mass</th><th>First-8 mass</th><th>Image message / residual</th><th>Modality margin</th></tr></thead><tbody>'
        + "".join(bridge_rows)
        + "</tbody></table></div>"
        + '<div class="card"><h2>Map diagnostics</h2>'
        + f"<p>Shared cross-covariance effective rank: <b>{diagnostics['shared_cross_covariance_effective_rank']:.1f}</b> / 1024<br>"
        + f"Shared linear-map effective rank: <b>{diagnostics['shared_linear_effective_rank']:.1f}</b> / 1024<br>"
        + f"Shared linear-map condition number: <b>{diagnostics['shared_linear_condition_number']:.1f}</b></p>"
        + "</div>",
        encoding="utf-8",
    )


def make_conclusion(result: dict[str, Any]) -> str:
    geometry = result["held_out_geometry"]
    shared = mean([row["hidden"]["mean_row_cosine"] for row in geometry["shared_orthogonal"]])
    per_layer = mean([row["hidden"]["mean_row_cosine"] for row in geometry["per_layer_orthogonal"]])
    linear = mean([row["hidden"]["mean_row_cosine"] for row in geometry["shared_linear"]])
    baseline_gap = result["causal_nll_summary"]["integrated_baseline"]["all"][
        "shuffled_minus_correct"
    ]
    best_name = max(
        (
            name
            for name in result["causal_nll_summary"]
            if name not in {"integrated_baseline", "external_encoder_baseline"}
        ),
        key=lambda name: result["causal_nll_summary"][name]["all"]["shuffled_minus_correct"],
    )
    best_gap = result["causal_nll_summary"][best_name]["all"]["shuffled_minus_correct"]
    if shared >= 0.8 and best_gap > baseline_gap + 0.1:
        return (
            f"A global coordinate translator is supported: shared orthogonal held-out cosine "
            f"is {shared:.3f}, and {best_name} raises shuffle gap from {baseline_gap:+.3f} "
            f"to {best_gap:+.3f}."
        )
    if per_layer >= shared + 0.1:
        return (
            f"The mismatch is strongly depth-conditioned, not one global rotation: shared "
            f"orthogonal cosine is {shared:.3f}, versus {per_layer:.3f} for per-layer maps. "
            f"Shared linear cosine is {linear:.3f}; the best causal map changes shuffle gap "
            f"from {baseline_gap:+.3f} to {best_gap:+.3f}."
        )
    if linear >= shared + 0.1:
        return (
            f"The mismatch needs scaling/shear rather than a pure rotation: shared orthogonal "
            f"cosine is {shared:.3f}, shared linear is {linear:.3f}. The best causal map changes "
            f"shuffle gap from {baseline_gap:+.3f} to {best_gap:+.3f}."
        )
    return (
        f"A simple visual coordinate map is not sufficient under this controlled test: shared "
        f"orthogonal/linear held-out cosine is {shared:.3f}/{linear:.3f}, and the best causal "
        f"map changes shuffle gap only from {baseline_gap:+.3f} to {best_gap:+.3f}."
    )


def main() -> None:
    args = parse_args()
    if args.fit_samples < 2 or args.eval_samples < 2 or args.tokens_per_image < 1:
        raise ValueError("fit/eval samples must be >=2 and tokens-per-image must be positive")
    if args.max_target_tokens < 8 or args.ridge <= 0:
        raise ValueError("max-target-tokens must be >=8 and ridge must be positive")
    for checkpoint in (args.encoder_checkpoint, args.integrated_checkpoint):
        if not checkpoint.is_dir():
            raise FileNotFoundError(checkpoint)
    fit_samples = load_samples(args.fit_set_dir, args.fit_samples)
    eval_samples = load_samples(args.eval_set_dir, args.eval_samples)
    overlap = {sample["key"] for sample in fit_samples} & {sample["key"] for sample in eval_samples}
    if overlap:
        raise ValueError(f"fit and held-out eval sets overlap: {sorted(overlap)}")

    conversation_lib.default_conversation = conversation_lib.conv_templates["plain"]
    encoder, encoder_processor, encoder_info = load_model(str(args.encoder_checkpoint), bf16=True)
    integrated, integrated_processor, integrated_info = load_model(
        str(args.integrated_checkpoint), bf16=True
    )
    for label, model in (("encoder", encoder), ("integrated", integrated)):
        if len(model.model.layers) != NUM_LAYERS:
            raise ValueError(f"{label} is not a {NUM_LAYERS}-layer model")
        if str(getattr(model.config, "conversation_version", "")) != "plain":
            raise ValueError(f"{label} checkpoint is not a plain-caption model")
        model.config.loss_chunk_size = 0

    args.output_dir.mkdir(parents=True, exist_ok=True)
    try:
        xx, xy, fit_rows = fit_covariances(
            encoder,
            encoder_processor,
            integrated,
            integrated_processor,
            args.fit_set_dir,
            fit_samples,
            args.tokens_per_image,
        )
        maps, map_diagnostics = fit_maps(xx, xy, args.ridge)
        torch.save(
            {name: value.detach().cpu() for name, value in maps.items()},
            args.output_dir / "maps.pt",
        )

        geometry_accumulators = new_geometry_accumulators()
        nll_rows: list[dict[str, Any]] = []
        bridge_rows: list[dict[str, Any]] = []
        replay_diagnostics: list[dict[str, Any]] = []
        causal_variants = (
            ("shared_orthogonal_kv", "shared_orthogonal", "kv"),
            ("shared_linear_kv", "shared_linear", "kv"),
            ("per_layer_orthogonal_kv", "per_layer_orthogonal", "kv"),
            ("per_layer_linear_kv", "per_layer_linear", "kv"),
            ("shared_linear_k_only", "shared_linear", "k"),
            ("shared_linear_v_only", "shared_linear", "v"),
        )
        images = [open_image(args.eval_set_dir, sample) for sample in eval_samples]
        for sample_index, sample in enumerate(eval_samples):
            for condition, image in (
                ("correct", images[sample_index]),
                ("shuffled", images[(sample_index + 1) % len(images)]),
            ):
                encoder_batch, encoder_ids, encoder_labels = prepare_batch(
                    encoder,
                    encoder_processor,
                    image,
                    sample["reference"],
                    args.max_target_tokens,
                )
                integrated_batch, integrated_ids, integrated_labels = prepare_batch(
                    integrated,
                    integrated_processor,
                    image,
                    sample["reference"],
                    args.max_target_tokens,
                )
                validate_geometry(
                    encoder_batch,
                    integrated_batch,
                    encoder_ids,
                    integrated_ids,
                    encoder_labels,
                    integrated_labels,
                )
                encoder_snapshot = run_capture(encoder, encoder_batch)
                integrated_snapshot = run_capture(integrated, integrated_batch)
                nll_rows.extend(
                    [
                        {
                            "key": sample["key"],
                            "condition": condition,
                            "variant": "external_encoder_baseline",
                            "nll": nll_metrics(encoder, encoder_snapshot, encoder_batch),
                        },
                        {
                            "key": sample["key"],
                            "condition": condition,
                            "variant": "integrated_baseline",
                            "nll": nll_metrics(integrated, integrated_snapshot, integrated_batch),
                        },
                    ]
                )
                if condition == "correct":
                    geometry_metrics_for_sample(
                        encoder,
                        integrated,
                        encoder_snapshot,
                        integrated_snapshot,
                        integrated_batch.image_mask,
                        maps,
                        geometry_accumulators,
                    )
                for variant, method, route in causal_variants:
                    output, records, replay = run_read_map(
                        integrated,
                        integrated_batch,
                        integrated_snapshot,
                        maps,
                        method,
                        route,
                        collect_bridge=condition == "correct",
                    )
                    nll_rows.append(
                        {
                            "key": sample["key"],
                            "condition": condition,
                            "variant": variant,
                            "nll": nll_metrics(integrated, output, integrated_batch),
                        }
                    )
                    replay_diagnostics.append(
                        {
                            "key": sample["key"],
                            "condition": condition,
                            "variant": variant,
                            **replay,
                        }
                    )
                    if records is not None:
                        bridge_rows.append(
                            {"key": sample["key"], "variant": variant, "layers": records}
                        )
                print(
                    f"eval [{sample_index + 1:02d}/{len(eval_samples)}] "
                    f"key={sample['key']} condition={condition}",
                    flush=True,
                )

        result = {
            "encoder_checkpoint": str(args.encoder_checkpoint.resolve()),
            "integrated_checkpoint": str(args.integrated_checkpoint.resolve()),
            "encoder_model_info": encoder_info,
            "integrated_model_info": integrated_info,
            "fit_set": str(args.fit_set_dir.resolve()),
            "eval_set": str(args.eval_set_dir.resolve()),
            "fit_samples": len(fit_samples),
            "eval_samples": len(eval_samples),
            "fit_rows_per_layer": fit_rows,
            "tokens_per_image": args.tokens_per_image,
            "map_diagnostics": map_diagnostics,
            "held_out_geometry": finish_geometry(geometry_accumulators),
            "causal_nll_summary": summarize_nll(nll_rows),
            "causal_attention_summary": summarize_bridge(bridge_rows),
            "replay_diagnostics": replay_diagnostics,
            "nll_rows": nll_rows,
            "max_cuda_memory_gb": torch.cuda.max_memory_allocated() / 2**30,
        }
        result["conclusion"] = make_conclusion(result)
        (args.output_dir / "results.json").write_text(
            json.dumps(result, indent=2, ensure_ascii=False) + "\n"
        )
        write_html(result, args.output_dir / "index.html")
        print(json.dumps(result["causal_nll_summary"], indent=2), flush=True)
        print(result["conclusion"], flush=True)
        print(f"results={args.output_dir / 'results.json'}", flush=True)
        print(f"report={args.output_dir / 'index.html'}", flush=True)
    finally:
        del encoder, integrated, encoder_processor, integrated_processor
        gc.collect()
        torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
