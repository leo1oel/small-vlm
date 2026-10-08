"""Train visual read maps with a frozen integrated ARM-C VLM.

This is the end-to-end counterpart to ``caption_visual_coordinate_map.py``.
The entire VLM, including visual FFNs/norms and the Qwen reader, is frozen.
Either one shared 1024x1024 matrix or one independent matrix per decoder layer
is applied only to image rows entering K/V projections. Every image residual is
replayed from an unmodified native pass, so caption CE cannot alter or bypass
the ARM-C visual trajectory.

Two constraints are supported:

* ``linear``: an unconstrained full-rank map, initialized to identity;
* ``orthogonal``: the same matrix projected back to the orthogonal group by QR
  after every optimizer step (an exactly invertible rotation/reflection).

Train-subset and disjoint fixed-set correct/shuffled NLL are both reported.  A
held-out failure is interpreted only after checking that CE optimized, the map
received gradients, and the training subset itself became image-grounded.
"""

from __future__ import annotations

import argparse
import gc
import html
import json
import math
import random
from pathlib import Path
from typing import Any

import torch
import torch.nn.functional as F
from attention_bridge_common import AttentionBridgeCapture
from caption_cross_model_intervention import nll_metrics, prepare_batch
from caption_visual_coordinate_map import (
    InterfaceSnapshot,
    ReadMapHooks,
    _clear_backbone_state,
    _install_backbone_state,
    load_samples,
    open_image,
    run_capture,
    run_read_map,
    summarize_bridge,
    summarize_nll,
)
from torch import Tensor, nn

from vlm.inference.eval import load_model
from vlm.utils import conversation as conversation_lib


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--train-set-dir", type=Path, required=True)
    parser.add_argument("--eval-set-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--constraint", choices=("linear", "orthogonal"), required=True)
    parser.add_argument("--sharing", choices=("shared", "per-layer"), default="shared")
    parser.add_argument("--route", choices=("k", "v", "kv"), default="kv")
    parser.add_argument("--steps", type=int, default=500)
    parser.add_argument("--learning-rate", type=float, default=1.0e-4)
    parser.add_argument("--train-samples", type=int, default=64)
    parser.add_argument("--eval-samples", type=int, default=12)
    parser.add_argument("--train-target-tokens", type=int, default=32)
    parser.add_argument("--eval-target-tokens", type=int, default=64)
    parser.add_argument("--seed", type=int, default=23)
    return parser.parse_args()


def supervised_loss(model: Any, final_hidden: Tensor, labels: Tensor | None) -> Tensor:
    if labels is None:
        raise ValueError("caption CE requires labels")
    ignore_index = int(getattr(model.config, "ignore_index", -100))
    shifted = F.pad(labels, (0, 1), value=ignore_index)[..., 1:]
    valid = shifted.ne(ignore_index)
    if not bool(valid.any()):
        raise ValueError("caption batch has no supervised targets")
    logits = model.lm_head(final_hidden[valid]).float()
    return F.cross_entropy(logits, shifted[valid])


def run_train_forward(
    model: Any,
    batch: Any,
    native: InterfaceSnapshot,
    read_map: nn.Parameter,
    route: str,
) -> tuple[Tensor, dict[str, float]]:
    backbone_mask, mrope_positions = _install_backbone_state(model, batch)
    visual_route = batch.image_mask.unsqueeze(-1).to(batch.inputs_embeds.dtype)
    model._set_visual_mask(visual_route)
    if bool(getattr(model.config, "cross_modal_value_adapter", False)):
        model._set_cross_modal_value_image_mask(visual_route, clear_cache=True)
    hooks = ReadMapHooks(
        model,
        native,
        batch.image_mask,
        {"trainable": read_map},
        "trainable",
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
        loss = supervised_loss(model, output.last_hidden_state, batch.labels)
        diagnostics = {
            "max_raw_replay_error": hooks.max_raw_replay_error,
            "max_attention_input_replay_error": hooks.max_attention_input_replay_error,
        }
        return loss, diagnostics
    finally:
        hooks.close()
        _clear_backbone_state(model)


def project_orthogonal_(matrix: Tensor) -> None:
    with torch.no_grad():
        q, r = torch.linalg.qr(matrix.float())
        diagonal = torch.diagonal(r, dim1=-2, dim2=-1)
        signs = torch.sign(diagonal).masked_fill(diagonal.eq(0), 1.0)
        matrix.copy_(q * signs.unsqueeze(-2))


def map_diagnostics(matrix: Tensor) -> dict[str, Any]:
    if matrix.ndim not in {2, 3} or matrix.shape[-1] != matrix.shape[-2]:
        raise ValueError(f"read map must be square 2D or batched 3D, got {tuple(matrix.shape)}")
    with torch.no_grad():
        matrices = matrix.float().unsqueeze(0) if matrix.ndim == 2 else matrix.float()
        width = matrices.shape[-1]
        identity = torch.eye(width, device=matrix.device, dtype=torch.float32)
        gram = matrices.transpose(-2, -1) @ matrices
        singular_values = torch.linalg.svdvals(matrices)
        probabilities = singular_values.double() / singular_values.double().sum(
            dim=-1, keepdim=True
        )
        effective_ranks = (
            -(probabilities * probabilities.clamp_min(1.0e-30).log()).sum(dim=-1)
        ).exp()
        delta_rms = (matrices - identity).square().mean(dim=(-2, -1)).sqrt()
        orthogonality_errors = torch.linalg.vector_norm(
            gram - identity, dim=(-2, -1)
        ) / torch.linalg.vector_norm(identity)
        condition_numbers = singular_values[:, 0] / singular_values[:, -1].clamp_min(
            1.0e-12
        )
        by_layer = [
            {
                "layer": index + 1,
                "delta_rms": float(delta_rms[index]),
                "orthogonality_relative_frobenius_error": float(
                    orthogonality_errors[index]
                ),
                "min_singular_value": float(singular_values[index, -1]),
                "max_singular_value": float(singular_values[index, 0]),
                "condition_number": float(condition_numbers[index]),
                "effective_rank": float(effective_ranks[index]),
            }
            for index in range(matrices.shape[0])
        ]
        return {
            "delta_rms": float((matrices - identity).square().mean().sqrt()),
            "orthogonality_relative_frobenius_error": float(
                orthogonality_errors.mean()
            ),
            "min_singular_value": float(singular_values.min()),
            "max_singular_value": float(singular_values.max()),
            "condition_number": float(condition_numbers.max()),
            "effective_rank": float(effective_ranks.mean()),
            "by_layer": by_layer,
            "singular_values": singular_values.cpu().tolist(),
        }


def evaluate_map(
    model: Any,
    processor: Any,
    directory: Path,
    samples: list[dict[str, Any]],
    read_map: Tensor,
    route: str,
    max_target_tokens: int,
    *,
    collect_bridge: bool,
) -> dict[str, Any]:
    images = [open_image(directory, sample) for sample in samples]
    nll_rows: list[dict[str, Any]] = []
    bridge_rows: list[dict[str, Any]] = []
    replay_rows: list[dict[str, Any]] = []
    maps = {"trained": read_map.detach()}
    for sample_index, sample in enumerate(samples):
        for condition, image in (
            ("correct", images[sample_index]),
            ("shuffled", images[(sample_index + 1) % len(images)]),
        ):
            batch, _, _ = prepare_batch(
                model,
                processor,
                image,
                sample["reference"],
                max_target_tokens,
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
            mapped, records, replay = run_read_map(
                model,
                batch,
                native,
                maps,
                "trained",
                route,
                collect_bridge=collect_bridge and condition == "correct",
            )
            nll_rows.append(
                {
                    "key": sample["key"],
                    "condition": condition,
                    "variant": "trained_map",
                    "nll": nll_metrics(model, mapped, batch),
                }
            )
            replay_rows.append(
                {"key": sample["key"], "condition": condition, **replay}
            )
            if records is not None:
                bridge_rows.append(
                    {"key": sample["key"], "variant": "trained_map", "layers": records}
                )
    return {
        "nll_summary": summarize_nll(nll_rows),
        "attention_summary": summarize_bridge(bridge_rows) if bridge_rows else {},
        "replay_diagnostics": replay_rows,
        "nll_rows": nll_rows,
    }


def svg_loss_chart(history: list[dict[str, float]], width: int = 760, height: int = 300) -> str:
    values = [row["ce_loss"] for row in history]
    low, high = min(values), max(values)
    if high <= low:
        high = low + 1.0
    left, right, top, bottom = 58, 18, 35, 42
    plot_w, plot_h = width - left - right, height - top - bottom

    def x(index: int) -> float:
        return left + index * plot_w / max(1, len(values) - 1)

    def y(value: float) -> float:
        return top + (high - value) * plot_h / (high - low)

    points = " ".join(f"{x(i):.1f},{y(value):.1f}" for i, value in enumerate(values))
    return (
        f'<svg viewBox="0 0 {width} {height}"><text x="{width/2}" y="21" text-anchor="middle" font-weight="700">Training caption CE</text>'
        f'<line x1="{left}" y1="{top}" x2="{left}" y2="{height-bottom}" stroke="#999"/>'
        f'<line x1="{left}" y1="{height-bottom}" x2="{width-right}" y2="{height-bottom}" stroke="#999"/>'
        f'<polyline points="{points}" fill="none" stroke="#7c3aed" stroke-width="2"/>'
        f'<text x="{left-5}" y="{top+4}" text-anchor="end" font-size="11">{high:.2f}</text>'
        f'<text x="{left-5}" y="{height-bottom+4}" text-anchor="end" font-size="11">{low:.2f}</text>'
        f'<text x="{left}" y="{height-12}" font-size="11">1</text>'
        f'<text x="{width-right}" y="{height-12}" text-anchor="end" font-size="11">{len(values)}</text></svg>'
    )


def write_html(result: dict[str, Any], path: Path) -> None:
    rows = []
    for split in ("train_subset_eval", "held_out_eval"):
        for variant, metrics in result[split]["nll_summary"].items():
            rows.append(
                "<tr>"
                f"<td>{html.escape(split)}</td><td>{html.escape(variant)}</td>"
                f"<td>{metrics['all']['correct']:.4f}</td>"
                f"<td>{metrics['all']['shuffled_minus_correct']:+.4f}</td>"
                f"<td>{metrics['first_8']['correct']:.4f}</td>"
                f"<td>{metrics['first_8']['shuffled_minus_correct']:+.4f}</td></tr>"
            )
    diagnostics = result["map_diagnostics"]
    title = "Per-layer" if result["sharing"] == "per-layer" else "Shared"
    path.write_text(
        "<!doctype html><meta charset=\"utf-8\"><title>"
        + html.escape(title)
        + """ ARM-C read map training</title>
<style>body{font:15px/1.55 system-ui;max-width:1050px;margin:auto;padding:28px;background:#fafafa;color:#222}.card{background:white;border:1px solid #ddd;border-radius:12px;padding:18px;margin:18px 0}table{border-collapse:collapse;width:100%}th,td{padding:8px;border-bottom:1px solid #ddd;text-align:right}th:first-child,td:first-child{text-align:left}svg{width:100%;height:auto}</style>
<h1>Frozen-VLM """
        + html.escape(title.lower())
        + " visual read map</h1>"
        + f"<div class='card'><p><b>Sharing:</b> {html.escape(result['sharing'])}; <b>constraint:</b> {html.escape(result['constraint'])}; <b>route:</b> {html.escape(result['route'])}; <b>trainable parameters:</b> {result['trainable_parameters']:,}.</p>"
        + svg_loss_chart(result["history"])
        + "</div><div class='card'><h2>Correct vs shuffled NLL</h2><table><thead><tr><th>Split</th><th>Variant</th><th>Correct NLL</th><th>Shuffle gap</th><th>First-8 NLL</th><th>First-8 gap</th></tr></thead><tbody>"
        + "".join(rows)
        + "</tbody></table></div>"
        + f"<div class='card'><h2>Map diagnostics</h2><p>Δ RMS: {diagnostics['delta_rms']:.5f}<br>Orthogonality error: {diagnostics['orthogonality_relative_frobenius_error']:.5f}<br>Singular range: {diagnostics['min_singular_value']:.4f}–{diagnostics['max_singular_value']:.4f}<br>Condition number: {diagnostics['condition_number']:.2f}<br>Effective rank: {diagnostics['effective_rank']:.1f} / 1024</p></div>",
        encoding="utf-8",
    )


def save_map(
    path: Path,
    read_map: Tensor,
    step: int,
    constraint: str,
    sharing: str,
    route: str,
) -> None:
    torch.save(
        {
            "map": read_map.detach().cpu(),
            "step": step,
            "constraint": constraint,
            "sharing": sharing,
            "route": route,
        },
        path,
    )


def main() -> None:
    args = parse_args()
    if args.steps < 1 or args.learning_rate <= 0:
        raise ValueError("steps and learning-rate must be positive")
    if args.train_target_tokens < 8 or args.eval_target_tokens < 8:
        raise ValueError("target-token limits must be at least 8")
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
    width = int(model.config.hidden_size)
    num_layers = len(model.model.layers)
    identity = torch.eye(width, device=model.device, dtype=torch.float32)
    initial_map = (
        identity.clone()
        if args.sharing == "shared"
        else identity.unsqueeze(0).expand(num_layers, -1, -1).clone()
    )
    read_map = nn.Parameter(initial_map)
    optimizer = torch.optim.AdamW([read_map], lr=args.learning_rate, weight_decay=0.0)
    images = [open_image(args.train_set_dir, sample) for sample in train_samples]
    order = list(range(len(train_samples)))
    history: list[dict[str, float]] = []
    max_raw_replay_error = 0.0
    max_attention_replay_error = 0.0
    args.output_dir.mkdir(parents=True, exist_ok=True)
    save_steps = {1, 10, 25, 50, 100, 200, 300, 500, 1000, 2000, args.steps}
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
                model, batch, native, read_map, args.route
            )
            if not bool(torch.isfinite(loss)):
                raise FloatingPointError(f"non-finite loss at step {step}: {float(loss)}")
            loss.backward()
            if read_map.grad is None:
                raise RuntimeError("caption CE did not reach the read map")
            gradient_norm = float(torch.linalg.vector_norm(read_map.grad.float()))
            if not math.isfinite(gradient_norm) or gradient_norm <= 0:
                raise FloatingPointError(
                    f"invalid read-map gradient at step {step}: {gradient_norm}"
                )
            gradient_by_map = read_map.grad.float().reshape(
                1 if args.sharing == "shared" else num_layers, -1
            ).norm(dim=-1)
            min_map_gradient_norm = float(gradient_by_map.min())
            max_map_gradient_norm = float(gradient_by_map.max())
            if not math.isfinite(min_map_gradient_norm) or min_map_gradient_norm <= 0:
                raise FloatingPointError(
                    f"caption CE did not reach every read map at step {step}: "
                    f"min={min_map_gradient_norm}"
                )
            torch.nn.utils.clip_grad_norm_([read_map], 1.0)
            optimizer.step()
            if args.constraint == "orthogonal":
                project_orthogonal_(read_map)
            if not bool(torch.isfinite(read_map).all()):
                raise FloatingPointError(f"read map became non-finite at step {step}")
            max_raw_replay_error = max(
                max_raw_replay_error, replay["max_raw_replay_error"]
            )
            max_attention_replay_error = max(
                max_attention_replay_error,
                replay["max_attention_input_replay_error"],
            )
            delta_rms = float(
                (read_map.detach() - identity).square().mean().sqrt()
            )
            history.append(
                {
                    "step": float(step),
                    "ce_loss": float(loss.detach()),
                    "gradient_norm": gradient_norm,
                    "min_map_gradient_norm": min_map_gradient_norm,
                    "max_map_gradient_norm": max_map_gradient_norm,
                    "delta_rms": delta_rms,
                }
            )
            if step == 1 or step % 10 == 0:
                print(
                    f"step={step:04d} key={sample['key']} "
                    f"loss={float(loss.detach()):.5f} "
                    f"grad={gradient_norm:.4f} layer_grad="
                    f"{min_map_gradient_norm:.4f}..{max_map_gradient_norm:.4f} "
                    f"delta_rms={delta_rms:.6f}",
                    flush=True,
                )
            if step in save_steps:
                save_map(
                    args.output_dir / f"map-step-{step}.pt",
                    read_map,
                    step,
                    args.constraint,
                    args.sharing,
                    args.route,
                )

        diagnostics = map_diagnostics(read_map)
        train_eval = evaluate_map(
            model,
            processor,
            args.train_set_dir,
            train_samples[: min(12, len(train_samples))],
            read_map,
            args.route,
            args.eval_target_tokens,
            collect_bridge=False,
        )
        held_out_eval = evaluate_map(
            model,
            processor,
            args.eval_set_dir,
            eval_samples,
            read_map,
            args.route,
            args.eval_target_tokens,
            collect_bridge=True,
        )
        result = {
            "checkpoint": str(args.checkpoint.resolve()),
            "model_info": model_info,
            "constraint": args.constraint,
            "sharing": args.sharing,
            "route": args.route,
            "steps": args.steps,
            "learning_rate": args.learning_rate,
            "trainable_parameters": int(read_map.numel()),
            "train_set": str(args.train_set_dir.resolve()),
            "eval_set": str(args.eval_set_dir.resolve()),
            "history": history,
            "map_diagnostics": diagnostics,
            "max_raw_replay_error": max_raw_replay_error,
            "max_attention_input_replay_error": max_attention_replay_error,
            "train_subset_eval": train_eval,
            "held_out_eval": held_out_eval,
            "max_cuda_memory_gb": torch.cuda.max_memory_allocated() / 2**30,
        }
        (args.output_dir / "results.json").write_text(
            json.dumps(result, indent=2, ensure_ascii=False) + "\n"
        )
        write_html(result, args.output_dir / "index.html")
        print(json.dumps(held_out_eval["nll_summary"], indent=2), flush=True)
        print(f"results={args.output_dir / 'results.json'}", flush=True)
        print(f"report={args.output_dir / 'index.html'}", flush=True)
    finally:
        del model, processor
        gc.collect()
        torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
