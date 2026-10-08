"""Clamp mature visual memory at the native text-query K/V boundary.

The integrated ARM-C reader consumes an evolving image state at every layer,
whereas the successful external ARM-C VLM starts from one completed visual
memory.  This diagnostic separates memory maturity from cross-model coordinate
drift:

* Pass A captures the integrated model's own input to every decoder layer and
  its completed pre-final-norm visual state.
* Pass B keeps image queries and the complete image-state trajectory native,
  but exposes a chosen mature state to text queries through each *native*
  layer's own K/V projections and the native mixed M-RoPE positions.
* A second donor is the connector output of the successful final external
  ARM-C checkpoint.  It is still projected by the integrated recipient's K/V.
* The norm-preserving variants retain every native image token/head V norm, so
  they change message content without introducing a tuned interpolation scale.

An identity replay of Pass-A layer inputs is required to be numerically exact.
No parameters are trained or changed, and no inference architecture is proposed
unless this causal sufficiency test succeeds.
"""

from __future__ import annotations

import argparse
import gc
import json
from dataclasses import dataclass
from pathlib import Path
from types import MethodType
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F
from caption_cross_model_intervention import (
    nll_metrics,
    prepare_batch,
    run_backbone,
    validate_geometry,
)
from PIL import Image
from torch import Tensor, nn
from transformers.models.qwen3.modeling_qwen3 import (
    ALL_ATTENTION_FUNCTIONS,
    apply_rotary_pos_emb,
    eager_attention_forward,
)

from vlm.inference.eval import load_model
from vlm.utils import conversation as conversation_lib


@dataclass
class CapturedStates:
    attention_inputs: list[Tensor]
    final_pre_norm: Tensor | None = None


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--encoder-checkpoint", type=Path, required=True)
    parser.add_argument("--integrated-checkpoint", type=Path, required=True)
    parser.add_argument("--eval-set-dir", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--max-samples", type=int, default=12)
    parser.add_argument("--max-target-tokens", type=int, default=64)
    parser.add_argument(
        "--single-layer-scan",
        action="store_true",
        help="Replace mature norm-preserved K/V at exactly one layer per variant.",
    )
    return parser.parse_args()


class NativeStateCapture:
    """Capture normalized attention inputs and the final residual before RMSNorm."""

    def __init__(self, model: Any) -> None:
        self.states = CapturedStates(
            attention_inputs=[torch.empty(0) for _ in model.model.layers]
        )
        self.handles = [
            layer.self_attn.register_forward_pre_hook(
                self._attention_hook(index),
                with_kwargs=True,
            )
            for index, layer in enumerate(model.model.layers)
        ]
        self.handles.append(
            model.model.norm.register_forward_pre_hook(
                self._final_hook,
                with_kwargs=True,
            )
        )

    def _attention_hook(self, index: int):
        def hook(
            _module: nn.Module,
            args: tuple[Any, ...],
            kwargs: dict[str, Any],
        ) -> None:
            hidden = kwargs.get("hidden_states", args[0] if args else None)
            if not isinstance(hidden, Tensor):
                raise RuntimeError("mature-memory capture missed attention hidden_states")
            self.states.attention_inputs[index] = hidden.detach().clone()

        return hook

    def _final_hook(
        self,
        _module: nn.Module,
        args: tuple[Any, ...],
        kwargs: dict[str, Any],
    ) -> None:
        hidden = kwargs.get("hidden_states", args[0] if args else None)
        if not isinstance(hidden, Tensor):
            raise RuntimeError("mature-memory capture missed final pre-norm state")
        self.states.final_pre_norm = hidden.detach().clone()

    def close(self) -> None:
        for handle in self.handles:
            handle.remove()
        self.handles.clear()


def capture_native_states(model: Any, batch: Any) -> tuple[Any, CapturedStates]:
    capture = NativeStateCapture(model)
    try:
        snapshot = run_backbone(model, batch)
    finally:
        capture.close()
    if capture.states.final_pre_norm is None or any(
        value.numel() == 0 for value in capture.states.attention_inputs
    ):
        raise RuntimeError("native state capture is incomplete")
    return snapshot, capture.states


def _selected_rows(value: Tensor, image_mask: Tensor) -> Tensor:
    """Flatten image rows from a [batch, heads, sequence, head_dim] tensor."""
    return value.transpose(1, 2)[image_mask].float().flatten(0, -2)


def _cosine(left: Tensor, right: Tensor, image_mask: Tensor) -> float:
    left_rows = _selected_rows(left, image_mask)
    right_rows = _selected_rows(right, image_mask)
    return float(F.cosine_similarity(left_rows, right_rows, dim=-1).mean())


def _rms(value: Tensor, image_mask: Tensor) -> float:
    return float(_selected_rows(value, image_mask).square().mean().sqrt())


def _preserve_row_head_norm(donor: Tensor, native: Tensor, image_mask: Tensor) -> Tensor:
    """Preserve every native image-token/KV-head norm without a tuned scale."""
    donor_norm = torch.linalg.vector_norm(donor.float(), dim=-1, keepdim=True)
    native_norm = torch.linalg.vector_norm(native.float(), dim=-1, keepdim=True)
    matched = donor.float() * (native_norm / donor_norm.clamp_min(1.0e-8))
    matched = torch.where(donor_norm > 1.0e-8, matched, native.float()).to(donor.dtype)
    mask = image_mask[:, None, :, None]
    return torch.where(mask, matched, donor)


class MatureKVClamp:
    """Expose donor K/V only to text queries while image computation stays native."""

    def __init__(
        self,
        model: Any,
        image_mask: Tensor,
        donor_layer_inputs: list[Tensor],
        *,
        active_layers: set[int],
        donors_are_attention_inputs: bool,
        preserve_value_norm: bool,
    ) -> None:
        if len(donor_layer_inputs) != len(model.model.layers):
            raise ValueError("mature K/V donor depth differs from recipient depth")
        self.image_mask = image_mask.bool()
        self.donors = donor_layer_inputs
        self.input_norms = [layer.input_layernorm for layer in model.model.layers]
        self.active_layers = active_layers
        self.donors_are_attention_inputs = donors_are_attention_inputs
        self.preserve_value_norm = preserve_value_norm
        self.original_forwards = []
        self.layer_diagnostics: list[dict[str, float] | None] = [
            None for _ in model.model.layers
        ]
        for index, layer in enumerate(model.model.layers):
            attention = layer.self_attn
            if any(
                bool(getattr(attention, name, False))
                for name in (
                    "_edge_read_adapter_installed",
                    "_role_separated_attention_installed",
                )
            ):
                raise ValueError("mature K/V clamp requires the ordinary native attention")
            self.original_forwards.append(attention.forward)
            if index in self.active_layers:
                attention.forward = MethodType(self._forward(index), attention)

    def _forward(self, index: int):
        def forward(
            attention: Any,
            hidden_states: Tensor,
            position_embeddings: tuple[Tensor, Tensor],
            attention_mask: Tensor | None,
            past_key_values: Any | None = None,
            **kwargs: Any,
        ) -> tuple[Tensor, Tensor | None]:
            if past_key_values is not None:
                raise ValueError("mature K/V causal diagnostic does not support decode cache")
            if hidden_states.shape[:2] != self.image_mask.shape:
                raise ValueError("mature K/V image mask does not match recipient sequence")
            donor_hidden = self.donors[index].to(
                device=hidden_states.device,
                dtype=hidden_states.dtype,
            )
            if donor_hidden.shape != hidden_states.shape:
                raise ValueError(
                    f"mature donor shape {tuple(donor_hidden.shape)} differs from "
                    f"recipient {tuple(hidden_states.shape)}"
                )
            if not self.donors_are_attention_inputs:
                # Qwen attention consumes input-layer-normalized residuals. The
                # visual route is already installed by run_backbone, so this
                # applies the checkpoint's correct visual norm to a fixed mature
                # residual before the native K/V projections read it.
                donor_hidden = self.input_norms[index](donor_hidden)

            # Preserve the checkpoint's native branch by calling its exact
            # original forward. Reimplementing that branch in a diagnostic is
            # unnecessary and would weaken the identity control if a backend
            # detail in Qwen/SDPA changed.
            native_result = self.original_forwards[index](
                hidden_states=hidden_states,
                position_embeddings=position_embeddings,
                attention_mask=attention_mask,
                past_key_values=past_key_values,
                **kwargs,
            )
            native_output, native_weights = native_result

            input_shape = hidden_states.shape[:-1]
            hidden_shape = (*input_shape, -1, attention.head_dim)
            query_states = attention.q_norm(
                attention.q_proj(hidden_states).view(hidden_shape)
            ).transpose(1, 2)
            native_keys = attention.k_norm(
                attention.k_proj(hidden_states).view(hidden_shape)
            ).transpose(1, 2)
            native_values = attention.v_proj(hidden_states).view(hidden_shape).transpose(1, 2)
            donor_keys = attention.k_norm(
                attention.k_proj(donor_hidden).view(hidden_shape)
            ).transpose(1, 2)
            donor_values = attention.v_proj(donor_hidden).view(hidden_shape).transpose(1, 2)
            cos, sin = position_embeddings
            query_states, native_keys = apply_rotary_pos_emb(
                query_states,
                native_keys,
                cos,
                sin,
            )
            _, donor_keys = apply_rotary_pos_emb(query_states, donor_keys, cos, sin)
            if self.preserve_value_norm:
                donor_values = _preserve_row_head_norm(
                    donor_values,
                    native_values,
                    self.image_mask,
                )

            image_rows = self.image_mask[:, None, :, None]
            read_keys = torch.where(image_rows, donor_keys, native_keys)
            read_values = torch.where(image_rows, donor_values, native_values)
            if self.layer_diagnostics[index] is None:
                self.layer_diagnostics[index] = {
                    "layer": float(index + 1),
                    "key_cosine": _cosine(native_keys, donor_keys, self.image_mask),
                    "value_cosine": _cosine(
                        native_values,
                        donor_values,
                        self.image_mask,
                    ),
                    "native_value_rms": _rms(native_values, self.image_mask),
                    "donor_value_rms": _rms(donor_values, self.image_mask),
                }

            attention_interface = ALL_ATTENTION_FUNCTIONS.get_interface(
                attention.config._attn_implementation,
                eager_attention_forward,
            )
            attention_kwargs = {
                "dropout": 0.0 if not attention.training else attention.attention_dropout,
                "scaling": attention.scaling,
                "sliding_window": attention.sliding_window,
                **kwargs,
            }
            read_heads, _ = attention_interface(
                attention,
                query_states,
                read_keys,
                read_values,
                attention_mask,
                **attention_kwargs,
            )
            read_heads = read_heads.reshape(*input_shape, -1).contiguous()
            read_output = attention.o_proj(read_heads)
            text_queries = (~self.image_mask).unsqueeze(-1)
            output = torch.where(text_queries, read_output, native_output)
            return output, native_weights

        return forward

    def close(self, model: Any) -> None:
        for layer, original in zip(
            model.model.layers,
            self.original_forwards,
            strict=True,
        ):
            layer.self_attn.forward = original
        self.original_forwards.clear()


def run_clamped(
    model: Any,
    batch: Any,
    donor_layer_inputs: list[Tensor],
    *,
    active_layers: set[int],
    donors_are_attention_inputs: bool,
    preserve_value_norm: bool,
) -> tuple[Any, list[dict[str, float]]]:
    clamp = MatureKVClamp(
        model,
        batch.image_mask,
        donor_layer_inputs,
        active_layers=active_layers,
        donors_are_attention_inputs=donors_are_attention_inputs,
        preserve_value_norm=preserve_value_norm,
    )
    try:
        snapshot = run_backbone(model, batch)
    finally:
        clamp.close(model)
    if any(clamp.layer_diagnostics[index] is None for index in active_layers):
        raise RuntimeError("mature K/V clamp did not execute every active decoder layer")
    return snapshot, [
        row
        for index, row in enumerate(clamp.layer_diagnostics)
        if index in active_layers and row is not None
    ]


def mean(values: list[float]) -> float:
    return sum(values) / len(values)


def summarize(rows: list[dict[str, Any]]) -> dict[str, Any]:
    result: dict[str, Any] = {}
    for variant in dict.fromkeys(row["variant"] for row in rows):
        selected = [row for row in rows if row["variant"] == variant]
        result[variant] = {}
        for metric in ("all", "first_1", "first_8", "text_queries"):
            conditions = {}
            for condition in ("correct", "shuffled", "blank"):
                condition_rows = [row for row in selected if row["condition"] == condition]
                conditions[condition] = mean([row["nll"][metric] for row in condition_rows])
            result[variant][metric] = {
                **conditions,
                "shuffled_minus_correct": conditions["shuffled"] - conditions["correct"],
                "blank_minus_correct": conditions["blank"] - conditions["correct"],
            }
    return result


def bootstrap_delta(values: list[float], *, seed: int) -> dict[str, float]:
    array = np.asarray(values, dtype=np.float64)
    rng = np.random.default_rng(seed)
    draws = array[rng.integers(0, len(array), size=(20_000, len(array)))].mean(axis=1)
    return {
        "mean": float(array.mean()),
        "ci_low": float(np.quantile(draws, 0.025)),
        "ci_high": float(np.quantile(draws, 0.975)),
        "positive_fraction": float((array > 0).mean()),
    }


def paired_comparisons(rows: list[dict[str, Any]]) -> dict[str, Any]:
    baseline = {
        (row["key"], row["condition"]): row
        for row in rows
        if row["variant"] == "baseline"
    }
    result = {}
    variants = [
        variant
        for variant in dict.fromkeys(row["variant"] for row in rows)
        if variant != "baseline"
    ]
    for variant_index, variant in enumerate(variants):
        selected = {
            (row["key"], row["condition"]): row
            for row in rows
            if row["variant"] == variant
        }
        keys = sorted({key for key, condition in baseline if condition == "correct"})
        result[variant] = {}
        for metric_index, metric in enumerate(("all", "first_8")):
            correct_delta = [
                selected[(key, "correct")]["nll"][metric]
                - baseline[(key, "correct")]["nll"][metric]
                for key in keys
            ]
            shuffle_gap_delta = [
                (
                    selected[(key, "shuffled")]["nll"][metric]
                    - selected[(key, "correct")]["nll"][metric]
                )
                - (
                    baseline[(key, "shuffled")]["nll"][metric]
                    - baseline[(key, "correct")]["nll"][metric]
                )
                for key in keys
            ]
            blank_gap_delta = [
                (
                    selected[(key, "blank")]["nll"][metric]
                    - selected[(key, "correct")]["nll"][metric]
                )
                - (
                    baseline[(key, "blank")]["nll"][metric]
                    - baseline[(key, "correct")]["nll"][metric]
                )
                for key in keys
            ]
            seed = 20260821 + 10 * variant_index + metric_index
            result[variant][metric] = {
                "delta_correct_nll": bootstrap_delta(correct_delta, seed=seed),
                "delta_shuffle_gap": bootstrap_delta(shuffle_gap_delta, seed=seed + 100),
                "delta_blank_gap": bootstrap_delta(blank_gap_delta, seed=seed + 200),
            }
    return result


def main() -> None:
    args = parse_args()
    if args.max_samples < 2 or args.max_target_tokens < 8:
        raise ValueError("mature K/V clamp needs at least two samples and eight tokens")
    conversation_lib.default_conversation = conversation_lib.conv_templates["plain"]
    encoder, encoder_processor, encoder_info = load_model(
        str(args.encoder_checkpoint),
        bf16=True,
    )
    integrated, integrated_processor, integrated_info = load_model(
        str(args.integrated_checkpoint),
        bf16=True,
    )
    if len(encoder.model.layers) != len(integrated.model.layers):
        raise ValueError("external and integrated readers have different depths")
    manifest = json.loads((args.eval_set_dir / "manifest.json").read_text())
    samples = manifest["samples"][: args.max_samples]
    images = []
    for sample in samples:
        with Image.open(args.eval_set_dir / sample["image"]) as source:
            images.append(source.convert("RGB"))

    rows = []
    identity_errors = []
    try:
        for sample_index, sample in enumerate(samples):
            blank = Image.new("RGB", images[sample_index].size, color=(127, 127, 127))
            for condition, image in (
                ("correct", images[sample_index]),
                ("shuffled", images[(sample_index + 1) % len(images)]),
                ("blank", blank),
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
                baseline, states = capture_native_states(integrated, integrated_batch)
                if states.final_pre_norm is None or baseline.final_hidden is None:
                    raise RuntimeError("baseline did not expose final native visual state")
                all_layers = set(range(len(integrated.model.layers)))
                donors = {
                    "identity_current_kv": (
                        states.attention_inputs,
                        all_layers,
                        True,
                        False,
                    ),
                }
                if args.single_layer_scan:
                    donors.update(
                        {
                            f"native_final_kv_norm_layer_{index + 1:02d}": (
                                [states.final_pre_norm for _ in integrated.model.layers],
                                {index},
                                False,
                                True,
                            )
                            for index in range(len(integrated.model.layers))
                        }
                    )
                else:
                    donors.update(
                        {
                            "native_final_kv_direct": (
                                [states.final_pre_norm for _ in integrated.model.layers],
                                all_layers,
                                False,
                                False,
                            ),
                            "native_final_kv_value_norm_preserved": (
                                [states.final_pre_norm for _ in integrated.model.layers],
                                all_layers,
                                False,
                                True,
                            ),
                            "external_final_memory_kv_value_norm_preserved": (
                                [encoder_batch.inputs_embeds for _ in integrated.model.layers],
                                all_layers,
                                False,
                                True,
                            ),
                        }
                    )
                rows.append(
                    {
                        "key": sample["key"],
                        "condition": condition,
                        "variant": "baseline",
                        "nll": nll_metrics(integrated, baseline, integrated_batch),
                    }
                )
                for variant, (
                    donor,
                    active_layers,
                    donor_is_attention_input,
                    preserve_norm,
                ) in donors.items():
                    snapshot, diagnostics = run_clamped(
                        integrated,
                        integrated_batch,
                        donor,
                        active_layers=active_layers,
                        donors_are_attention_inputs=donor_is_attention_input,
                        preserve_value_norm=preserve_norm,
                    )
                    if snapshot.final_hidden is None:
                        raise RuntimeError("clamped run has no final hidden state")
                    max_error = float(
                        (snapshot.final_hidden - baseline.final_hidden).abs().max()
                    )
                    if variant == "identity_current_kv":
                        identity_errors.append(max_error)
                    rows.append(
                        {
                            "key": sample["key"],
                            "condition": condition,
                            "variant": variant,
                            "nll": nll_metrics(integrated, snapshot, integrated_batch),
                            "max_final_hidden_error_vs_baseline": max_error,
                            "layer_diagnostics": diagnostics,
                        }
                    )
            print(f"[{sample_index + 1:02d}/{len(samples):02d}] {sample['key']}", flush=True)

        identity_max_error = max(identity_errors)
        result = {
            "experiment": "native_text_query_mature_kv_clamp",
            "encoder_checkpoint": str(args.encoder_checkpoint.resolve()),
            "integrated_checkpoint": str(args.integrated_checkpoint.resolve()),
            "encoder_model_info": encoder_info,
            "integrated_model_info": integrated_info,
            "num_samples": len(samples),
            "max_target_tokens": args.max_target_tokens,
            "conditions": ["correct", "shuffled", "blank"],
            "single_layer_scan": args.single_layer_scan,
            "identity_max_final_hidden_error": identity_max_error,
            "identity_replay_exact": identity_max_error == 0.0,
            "summary": summarize(rows),
            "paired_comparisons_vs_baseline": paired_comparisons(rows),
            "rows": rows,
            "max_cuda_memory_gb": torch.cuda.max_memory_allocated() / 2**30,
        }
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(result, indent=2) + "\n")
        print(json.dumps(result["summary"], indent=2), flush=True)
        print(json.dumps(result["paired_comparisons_vs_baseline"], indent=2), flush=True)
        print(f"output={args.output}", flush=True)
        if identity_max_error != 0.0:
            raise RuntimeError(
                f"identity K/V replay is not exact: max final-hidden error={identity_max_error}"
            )
    finally:
        del encoder, integrated
        gc.collect()
        torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
