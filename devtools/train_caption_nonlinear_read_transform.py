"""Train nonlinear visual read transforms while replaying a frozen ARM-C VLM.

Each decoder layer receives an identity-initialized bottleneck residual MLP.  It
is applied only to image rows entering K/V projections; the native ARM-C image
residual and normalized attention input are replayed exactly at every layer.
This isolates whether a content-dependent nonlinear coordinate transform is
sufficient for the frozen language reader to recover caption semantics.
"""

from __future__ import annotations

import argparse
import gc
import json
import math
import random
from pathlib import Path
from typing import Any

import torch
import torch.nn.functional as F
from attention_bridge_common import AttentionBridgeCapture
from caption_cross_model_intervention import nll_metrics, prepare_batch
from caption_nonlinear_read_transform import PerLayerResidualMLP, save_residual_mlp
from caption_visual_coordinate_map import (
    InterfaceSnapshot,
    ReadTransformHooks,
    _clear_backbone_state,
    _install_backbone_state,
    load_samples,
    open_image,
    run_capture,
    run_read_transform,
    summarize_bridge,
    summarize_nll,
)
from torch import Tensor

from vlm.inference.eval import load_model
from vlm.utils import conversation as conversation_lib


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--train-set-dir", type=Path, required=True)
    parser.add_argument("--eval-set-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--route", choices=("k", "v", "kv"), default="kv")
    parser.add_argument("--bottleneck-size", type=int, default=64)
    parser.add_argument("--steps", type=int, default=3000)
    parser.add_argument("--learning-rate", type=float, default=3.0e-4)
    parser.add_argument("--train-samples", type=int, default=512)
    parser.add_argument("--eval-samples", type=int, default=12)
    parser.add_argument("--train-target-tokens", type=int, default=32)
    parser.add_argument("--eval-target-tokens", type=int, default=64)
    parser.add_argument("--seed", type=int, default=31)
    return parser.parse_args()


def supervised_loss(model: Any, final_hidden: Tensor, labels: Tensor | None) -> Tensor:
    if labels is None:
        raise ValueError("caption CE requires labels")
    ignore_index = int(getattr(model.config, "ignore_index", -100))
    shifted = F.pad(labels, (0, 1), value=ignore_index)[..., 1:]
    valid = shifted.ne(ignore_index)
    if not bool(valid.any()):
        raise ValueError("caption batch has no supervised targets")
    return F.cross_entropy(model.lm_head(final_hidden[valid]).float(), shifted[valid])


def run_train_forward(
    model: Any,
    batch: Any,
    native: InterfaceSnapshot,
    transform: PerLayerResidualMLP,
    route: str,
) -> tuple[Tensor, dict[str, float]]:
    backbone_mask, mrope_positions = _install_backbone_state(model, batch)
    visual_route = batch.image_mask.unsqueeze(-1).to(batch.inputs_embeds.dtype)
    model._set_visual_mask(visual_route)
    if bool(getattr(model.config, "cross_modal_value_adapter", False)):
        model._set_cross_modal_value_image_mask(visual_route, clear_cache=True)
    hooks = ReadTransformHooks(
        model,
        native,
        batch.image_mask,
        transform.transform,
        route,
    )
    try:
        output = model.model_forward_with_mrope(
            mrope_positions,
            inputs_embeds=batch.inputs_embeds,
            attention_mask=backbone_mask,
            use_cache=False,
            return_dict=True,
        )
        return supervised_loss(model, output.last_hidden_state, batch.labels), {
            "max_raw_replay_error": hooks.max_raw_replay_error,
            "max_attention_input_replay_error": hooks.max_attention_input_replay_error,
        }
    finally:
        hooks.close()
        _clear_backbone_state(model)


def evaluate_transform(
    model: Any,
    processor: Any,
    directory: Path,
    samples: list[dict[str, Any]],
    transform: PerLayerResidualMLP,
    route: str,
    max_target_tokens: int,
    *,
    collect_bridge: bool,
) -> dict[str, Any]:
    images = [open_image(directory, sample) for sample in samples]
    nll_rows: list[dict[str, Any]] = []
    bridge_rows: list[dict[str, Any]] = []
    replay_rows: list[dict[str, Any]] = []
    for sample_index, sample in enumerate(samples):
        for condition, image in (
            ("correct", images[sample_index]),
            ("shuffled", images[(sample_index + 1) % len(images)]),
        ):
            batch, _, _ = prepare_batch(
                model, processor, image, sample["reference"], max_target_tokens
            )
            baseline_bridge = (
                AttentionBridgeCapture(model, query_mode="caption")
                if collect_bridge and condition == "correct"
                else None
            )
            try:
                native = run_capture(model, batch, bridge=baseline_bridge)
                if baseline_bridge is not None:
                    if any(record is None for record in baseline_bridge.layer_records):
                        raise RuntimeError("baseline bridge missed a decoder layer")
                    bridge_rows.append(
                        {
                            "key": sample["key"],
                            "variant": "baseline",
                            "layers": baseline_bridge.layer_records,
                        }
                    )
            finally:
                if baseline_bridge is not None:
                    baseline_bridge.close()
            nll_rows.append(
                {
                    "key": sample["key"],
                    "condition": condition,
                    "variant": "baseline",
                    "nll": nll_metrics(model, native, batch),
                }
            )
            mapped, records, replay = run_read_transform(
                model,
                batch,
                native,
                transform.transform,
                route,
                collect_bridge=collect_bridge and condition == "correct",
            )
            nll_rows.append(
                {
                    "key": sample["key"],
                    "condition": condition,
                    "variant": "trained_transform",
                    "nll": nll_metrics(model, mapped, batch),
                }
            )
            replay_rows.append(
                {"key": sample["key"], "condition": condition, **replay}
            )
            if records is not None:
                bridge_rows.append(
                    {
                        "key": sample["key"],
                        "variant": "trained_transform",
                        "layers": records,
                    }
                )
    return {
        "nll_summary": summarize_nll(nll_rows),
        "attention_summary": summarize_bridge(bridge_rows) if bridge_rows else {},
        "replay_diagnostics": replay_rows,
        "nll_rows": nll_rows,
    }


def activation_diagnostics(
    native: InterfaceSnapshot,
    image_mask: Tensor,
    transform: PerLayerResidualMLP,
) -> dict[str, Any]:
    by_layer = []
    with torch.no_grad():
        for layer in range(transform.num_layers):
            rows = native.attention_inputs[layer][image_mask].float()
            delta = transform.transform(layer, rows) - rows
            by_layer.append(
                {
                    "layer": layer + 1,
                    "delta_rms": float(delta.square().mean().sqrt()),
                    "relative_delta_rms": float(
                        delta.square().mean().sqrt()
                        / rows.square().mean().sqrt().clamp_min(1.0e-12)
                    ),
                }
            )
    return {
        "delta_rms": sum(row["delta_rms"] for row in by_layer) / len(by_layer),
        "relative_delta_rms": sum(row["relative_delta_rms"] for row in by_layer)
        / len(by_layer),
        "by_layer": by_layer,
    }


def main() -> None:
    args = parse_args()
    if args.steps < 1 or args.learning_rate <= 0 or args.bottleneck_size < 1:
        raise ValueError("steps, learning-rate, and bottleneck-size must be positive")
    train_samples = load_samples(args.train_set_dir, args.train_samples)
    eval_samples = load_samples(args.eval_set_dir, args.eval_samples)
    overlap = {sample["key"] for sample in train_samples} & {
        sample["key"] for sample in eval_samples
    }
    if overlap:
        raise ValueError(f"train and held-out eval sets overlap: {sorted(overlap)}")

    torch.manual_seed(args.seed)
    random.seed(args.seed)
    conversation_lib.default_conversation = conversation_lib.conv_templates["plain"]
    model, processor, model_info = load_model(str(args.checkpoint), bf16=True)
    if str(getattr(model.config, "conversation_version", "")) != "plain":
        raise ValueError("checkpoint is not a plain-caption model")
    model.config.loss_chunk_size = 0
    model.eval()
    for parameter in model.parameters():
        parameter.requires_grad_(False)
    transform = PerLayerResidualMLP(
        len(model.model.layers), int(model.config.hidden_size), args.bottleneck_size
    ).to(model.device)
    optimizer = torch.optim.AdamW(
        transform.parameters(), lr=args.learning_rate, weight_decay=0.0
    )
    images = [open_image(args.train_set_dir, sample) for sample in train_samples]
    order = list(range(len(train_samples)))
    history: list[dict[str, float]] = []
    max_raw_replay_error = 0.0
    max_attention_replay_error = 0.0
    args.output_dir.mkdir(parents=True, exist_ok=True)
    save_steps = {
        1,
        10,
        25,
        50,
        100,
        200,
        300,
        500,
        1000,
        2000,
        4000,
        6000,
        8000,
        10000,
        args.steps,
    }
    try:
        for step in range(1, args.steps + 1):
            if (step - 1) % len(order) == 0:
                random.shuffle(order)
            sample_index = order[(step - 1) % len(order)]
            sample = train_samples[sample_index]
            batch, _, _ = prepare_batch(
                model,
                processor,
                images[sample_index],
                sample["reference"],
                args.train_target_tokens,
            )
            native = run_capture(model, batch)
            optimizer.zero_grad(set_to_none=True)
            loss, replay = run_train_forward(
                model, batch, native, transform, args.route
            )
            if not bool(torch.isfinite(loss)):
                raise FloatingPointError(f"non-finite loss at step {step}: {float(loss)}")
            loss.backward()
            layer_gradient_norms = transform.layer_gradient_norms()
            min_layer_gradient = float(layer_gradient_norms.min())
            max_layer_gradient = float(layer_gradient_norms.max())
            gradient_norm = float(torch.linalg.vector_norm(layer_gradient_norms))
            if not math.isfinite(min_layer_gradient) or min_layer_gradient <= 0:
                raise FloatingPointError(
                    f"caption CE did not reach every residual MLP at step {step}: "
                    f"min={min_layer_gradient}"
                )
            torch.nn.utils.clip_grad_norm_(transform.parameters(), 1.0)
            optimizer.step()
            if not all(
                bool(torch.isfinite(parameter).all()) for parameter in transform.parameters()
            ):
                raise FloatingPointError(f"residual MLP became non-finite at step {step}")
            max_raw_replay_error = max(
                max_raw_replay_error, replay["max_raw_replay_error"]
            )
            max_attention_replay_error = max(
                max_attention_replay_error,
                replay["max_attention_input_replay_error"],
            )
            up_weight_norm = float(transform.up_weight.detach().float().norm())
            history.append(
                {
                    "step": float(step),
                    "ce_loss": float(loss.detach()),
                    "gradient_norm": gradient_norm,
                    "min_layer_gradient_norm": min_layer_gradient,
                    "max_layer_gradient_norm": max_layer_gradient,
                    "up_weight_norm": up_weight_norm,
                }
            )
            if step == 1 or step % 10 == 0:
                print(
                    f"step={step:04d} key={sample['key']} "
                    f"loss={float(loss.detach()):.5f} grad={gradient_norm:.4f} "
                    f"layer_grad={min_layer_gradient:.4f}..{max_layer_gradient:.4f} "
                    f"up_norm={up_weight_norm:.4f}",
                    flush=True,
                )
            if step in save_steps:
                save_residual_mlp(
                    args.output_dir / f"transform-step-{step}.pt",
                    transform,
                    step=step,
                    route=args.route,
                )

        train_eval = evaluate_transform(
            model,
            processor,
            args.train_set_dir,
            train_samples[:12],
            transform,
            args.route,
            args.eval_target_tokens,
            collect_bridge=False,
        )
        held_out_eval = evaluate_transform(
            model,
            processor,
            args.eval_set_dir,
            eval_samples,
            transform,
            args.route,
            args.eval_target_tokens,
            collect_bridge=True,
        )
        diagnostic_batch, _, _ = prepare_batch(
            model,
            processor,
            images[0],
            train_samples[0]["reference"],
            args.train_target_tokens,
        )
        diagnostic_native = run_capture(model, diagnostic_batch)
        result = {
            "checkpoint": str(args.checkpoint.resolve()),
            "model_info": model_info,
            "kind": "per_layer_residual_mlp",
            "route": args.route,
            "bottleneck_size": args.bottleneck_size,
            "steps": args.steps,
            "learning_rate": args.learning_rate,
            "trainable_parameters": sum(
                parameter.numel() for parameter in transform.parameters()
            ),
            "train_set": str(args.train_set_dir.resolve()),
            "eval_set": str(args.eval_set_dir.resolve()),
            "history": history,
            "parameter_diagnostics": transform.parameter_diagnostics(),
            "activation_diagnostics": activation_diagnostics(
                diagnostic_native, diagnostic_batch.image_mask, transform
            ),
            "max_raw_replay_error": max_raw_replay_error,
            "max_attention_input_replay_error": max_attention_replay_error,
            "train_subset_eval": train_eval,
            "held_out_eval": held_out_eval,
            "max_cuda_memory_gb": torch.cuda.max_memory_allocated() / 2**30,
        }
        (args.output_dir / "results.json").write_text(
            json.dumps(result, indent=2, ensure_ascii=False) + "\n"
        )
        print(json.dumps(held_out_eval["nll_summary"], indent=2), flush=True)
        print(f"results={args.output_dir / 'results.json'}", flush=True)
    finally:
        del model, processor
        gc.collect()
        torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
