"""Fit oracle linear corrections from ARM-C pre-O messages to teacher messages.

The trainable message-correction branch has the form ``C x``, where ``x`` is
the image-only attention output before ``o_proj`` and ``C`` is shared by all
caption queries in one decoder layer.  This diagnostic captures real-minus-gray
message deltas and solves that exact linear regression offline:

    C (x_real - x_gray) ~= alpha * teacher_delta - student_delta

Images, rather than query rows, are split into fit and held-out sets.  Full-rank
and reduced-rank least-squares solutions distinguish structural reachability
from optimization failure without changing model weights.
"""

from __future__ import annotations

import argparse
import gc
import json
from pathlib import Path
from typing import Any

import torch
import torch.nn.functional as F
from caption_message_content_alignment import ExactMessageCapture
from caption_prefix_trajectory import exact_reference_tokens, prepare_batch, validate_geometry
from PIL import Image
from torch import Tensor, nn
from transformers.models.qwen3.modeling_qwen3 import apply_rotary_pos_emb, repeat_kv

from vlm.inference.eval import load_model
from vlm.models.modeling_vlm import (
    _attention_query_logits,
    attention_routing_margin_and_image_message,
    caption_routing_query_indices,
)
from vlm.utils import conversation as conversation_lib


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--teacher-checkpoint", type=Path, required=True)
    parser.add_argument("--student-checkpoint", type=Path, required=True)
    parser.add_argument("--eval-set-dir", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--max-samples", type=int, default=12)
    parser.add_argument("--fit-samples", type=int, default=8)
    parser.add_argument("--max-prefix-tokens", type=int, default=32)
    parser.add_argument("--target-scale", type=float, default=0.25)
    parser.add_argument("--ranks", type=int, nargs="+", default=[8, 16, 32, 64])
    parser.add_argument(
        "--null-preservation-weight",
        type=float,
        default=0.0,
        help="Relative least-squares weight forcing the correction on gray messages to zero.",
    )
    parser.add_argument(
        "--pinv-relative-tolerance",
        type=float,
        default=1.0e-5,
        help="Discard input singular values below this fraction of the maximum.",
    )
    return parser.parse_args()


def image_message_pre_o(
    capture: dict[str, Any],
    attention: nn.Module,
    query_indices: Tensor,
    image_block_ids: Tensor,
) -> Tensor:
    """Return the exact image-only attention message before ``o_proj``."""
    logits, allowed, image = _attention_query_logits(
        capture, attention, query_indices, image_block_ids
    )
    hidden_states = capture.get("hidden_states")
    if not isinstance(hidden_states, Tensor):
        raise RuntimeError("attention-message hook did not capture hidden states")
    batch_size, length, _ = hidden_states.shape
    values = attention.v_proj(hidden_states).view(batch_size, length, -1, int(attention.head_dim))
    values = repeat_kv(values.transpose(1, 2), int(attention.num_key_value_groups))
    probabilities = torch.softmax(
        logits.masked_fill(~allowed, torch.finfo(logits.dtype).min),
        dim=-1,
        dtype=torch.float32,
    ).to(values.dtype)
    image_head_message = torch.matmul(probabilities * image, values)
    return (
        image_head_message.transpose(1, 2).contiguous().view(batch_size, query_indices.shape[1], -1)
    )


def projected_queries(
    capture: dict[str, Any], attention: nn.Module, query_indices: Tensor
) -> Tensor:
    """Return the exact selected post-RoPE queries, concatenated over heads."""
    hidden_states = capture.get("hidden_states")
    position_embeddings = capture.get("position_embeddings")
    if not isinstance(hidden_states, Tensor) or position_embeddings is None:
        raise RuntimeError("attention-message hook did not capture query inputs")
    batch_size, length, _ = hidden_states.shape
    hidden_shape = (batch_size, length, -1, int(attention.head_dim))
    query = attention.q_norm(attention.q_proj(hidden_states).view(hidden_shape))
    query = query.gather(
        1,
        query_indices[..., None, None].expand(
            batch_size, query_indices.shape[1], query.shape[2], query.shape[3]
        ),
    ).transpose(1, 2)
    cos, sin = position_embeddings

    def gather_positions(value: Tensor) -> Tensor:
        if value.shape[0] == 1 and batch_size > 1:
            value = value.expand(batch_size, *value.shape[1:])
        return value.gather(
            1,
            query_indices[..., None].expand(batch_size, query_indices.shape[1], value.shape[-1]),
        )

    query_cos = gather_positions(cos).to(query.device)
    query_sin = gather_positions(sin).to(query.device)
    query, _ = apply_rotary_pos_emb(query, query, query_cos, query_sin)
    return query.transpose(1, 2).contiguous().view(batch_size, query_indices.shape[1], -1)


def capture_messages_and_inputs(
    model: Any,
    batch: Any,
    capture: ExactMessageCapture,
) -> tuple[Tensor, Tensor, Tensor]:
    if batch.labels is None:
        raise ValueError("linear reachability requires caption labels")
    query_indices, valid = caption_routing_query_indices(
        batch.labels,
        batch.image_block_ids,
        ignore_index=int(getattr(model.config, "ignore_index", -100)),
        max_queries_per_sample=0,
    )
    if query_indices.shape[0] != 1 or not bool(valid.all()):
        raise ValueError("linear reachability expects one unpadded caption row")
    with torch.inference_mode():
        from attention_bridge_common import run_prepared_backbone

        run_prepared_backbone(model, batch, capture)
        messages = []
        inputs = []
        queries = []
        for row, layer in zip(capture.routing.layers, model.model.layers, strict=True):
            messages.append(
                attention_routing_margin_and_image_message(
                    row,
                    layer.self_attn,
                    query_indices,
                    batch.image_block_ids,
                )[1][0]
            )
            inputs.append(
                image_message_pre_o(
                    row,
                    layer.self_attn,
                    query_indices,
                    batch.image_block_ids,
                )[0]
            )
            queries.append(projected_queries(row, layer.self_attn, query_indices)[0])
    return (
        torch.stack(messages).float().cpu(),
        torch.stack(inputs).float().cpu(),
        torch.stack(queries).float().cpu(),
    )


def alignment_metrics(message: Tensor, target: Tensor) -> dict[str, float]:
    """Measure rows against the scaled teacher target."""
    message = message.float()
    target = target.float()
    target_norm = torch.linalg.vector_norm(target, dim=-1).clamp_min(1.0e-8)
    projection = (message * target).sum(dim=-1) / target_norm.square()
    orthogonal = message - projection.unsqueeze(-1) * target
    return {
        "cosine": float(F.cosine_similarity(message, target, dim=-1, eps=1.0e-8).mean()),
        "projection": float(projection.mean()),
        "relative_error": float(
            (torch.linalg.vector_norm(message - target, dim=-1) / target_norm).mean()
        ),
        "orthogonal_error": float(
            (torch.linalg.vector_norm(orthogonal, dim=-1) / target_norm).mean()
        ),
        "norm_ratio": float((torch.linalg.vector_norm(message, dim=-1) / target_norm).mean()),
    }


def null_correction_metrics(correction: Tensor, content_target: Tensor) -> dict[str, float]:
    """Measure common-message drift in units of the desired visual increment."""
    correction_norm = torch.linalg.vector_norm(correction.float(), dim=-1)
    target_norm = torch.linalg.vector_norm(content_target.float(), dim=-1).clamp_min(1.0e-8)
    return {
        "null_correction_relative_norm": float((correction_norm / target_norm).mean()),
    }


def _energy_rank(singular: Tensor, fraction: float) -> int:
    cumulative = singular.square().cumsum(0)
    cutoff = cumulative[-1] * fraction
    return min(int(torch.searchsorted(cumulative, cutoff).item()) + 1, singular.numel())


def subspace_overlap_metrics(common: Tensor, semantic: Tensor) -> dict[str, float]:
    """Measure whether semantic inputs survive after removing the common span.

    A homogeneous correction that preserves every common/gray row must vanish on
    their row span.  Semantic-delta energy inside that span is consequently
    unavailable to such a correction.  The 90/95/99% truncations avoid treating
    tiny numerical singular directions as hard constraints.
    """
    common = common.float()
    semantic = semantic.float()
    _, common_singular, common_vh = torch.linalg.svd(common, full_matrices=False)
    _, semantic_singular, semantic_vh = torch.linalg.svd(semantic, full_matrices=False)
    semantic_energy = semantic.square().sum().clamp_min(1.0e-30)
    common_energy = common.square().sum().clamp_min(1.0e-30)
    result: dict[str, float] = {}
    for fraction in (0.90, 0.95, 0.99):
        common_rank = _energy_rank(common_singular, fraction)
        semantic_rank = _energy_rank(semantic_singular, fraction)
        common_basis = common_vh[:common_rank]
        semantic_basis = semantic_vh[:semantic_rank]
        semantic_in_common = (semantic @ common_basis.T).square().sum() / semantic_energy
        common_in_semantic = (common @ semantic_basis.T).square().sum() / common_energy
        principal_cosines = torch.linalg.svdvals(common_basis @ semantic_basis.T)
        label = str(int(fraction * 100))
        result.update(
            {
                f"common_rank_{label}": float(common_rank),
                f"semantic_rank_{label}": float(semantic_rank),
                f"semantic_energy_in_common_{label}": float(semantic_in_common),
                f"semantic_energy_outside_common_{label}": float(1 - semantic_in_common),
                f"common_energy_in_semantic_{label}": float(common_in_semantic),
                f"principal_cosine_mean_{label}": float(principal_cosines.mean()),
                f"principal_cosine_max_{label}": float(principal_cosines.max()),
                f"principal_cosine_min_{label}": float(principal_cosines.min()),
            }
        )
    return result


def reduced_rank_solutions(
    fit_input: Tensor,
    fit_residual: Tensor,
    test_input: Tensor,
    ranks: list[int],
    relative_tolerance: float,
) -> tuple[dict[str, tuple[Tensor, Tensor]], dict[str, float]]:
    """Return minimum-norm full and reduced-rank least-squares predictions."""
    fit_input = fit_input.double()
    fit_residual = fit_residual.double()
    test_input = test_input.double()
    u, singular, vh = torch.linalg.svd(fit_input, full_matrices=False)
    threshold = float(singular.max()) * relative_tolerance
    keep = singular > threshold
    if not bool(keep.any()):
        raise RuntimeError("all correction-input singular values were truncated")
    u = u[:, keep]
    singular = singular[keep]
    vh = vh[keep]
    fitted = u @ (u.T @ fit_residual)
    left, output_singular, right = torch.linalg.svd(fitted, full_matrices=False)

    solutions: dict[str, tuple[Tensor, Tensor]] = {}
    for requested_rank in [*ranks, int(output_singular.numel())]:
        rank = min(requested_rank, int(output_singular.numel()))
        label = "full" if requested_rank == int(output_singular.numel()) else f"rank_{rank}"
        if label in solutions:
            continue
        fitted_rank = (left[:, :rank] * output_singular[:rank]) @ right[:rank]
        coefficient = vh.T @ ((u.T @ fitted_rank) / singular.unsqueeze(-1))
        solutions[label] = (
            fitted_rank.float(),
            (test_input @ coefficient).float(),
        )
    diagnostics = {
        "input_effective_rank": int(keep.sum()),
        "input_condition_number": float(singular.max() / singular.min()),
        "residual_effective_rank": int(
            (output_singular > float(output_singular.max()) * relative_tolerance).sum()
        ),
        "rank64_residual_energy_fraction": float(
            output_singular[: min(64, output_singular.numel())].square().sum()
            / output_singular.square().sum().clamp_min(1.0e-30)
        ),
    }
    return solutions, diagnostics


def mean_metrics(rows: list[dict[str, float]]) -> dict[str, float]:
    return {key: sum(row[key] for row in rows) / len(rows) for key in rows[0]}


def main() -> None:
    args = parse_args()
    if not 3 <= args.fit_samples < args.max_samples:
        raise ValueError("fit-samples must leave at least one held-out image")
    if args.max_prefix_tokens < 8 or args.target_scale <= 0:
        raise ValueError("need at least eight prefix tokens and a positive target scale")
    if (
        any(rank <= 0 for rank in args.ranks)
        or args.pinv_relative_tolerance <= 0
        or args.null_preservation_weight < 0
    ):
        raise ValueError("ranks and pseudoinverse tolerance must be positive; null weight >= 0")
    for checkpoint in (args.teacher_checkpoint, args.student_checkpoint):
        if not checkpoint.is_dir():
            raise FileNotFoundError(checkpoint)

    conversation_lib.default_conversation = conversation_lib.conv_templates["plain"]
    teacher, teacher_processor, teacher_info = load_model(str(args.teacher_checkpoint), bf16=True)
    student, student_processor, student_info = load_model(str(args.student_checkpoint), bf16=True)
    for name, model in (("teacher", teacher), ("student", student)):
        if str(getattr(model.config, "conversation_version", "")) != "plain":
            raise ValueError(f"{name} checkpoint is not a plain-caption model")
        model.config.plain_caption_read_token = True
        model.config.loss_chunk_size = 0
    if len(teacher.model.layers) != len(student.model.layers):
        raise ValueError("teacher/student decoder depths differ")

    manifest = json.loads((args.eval_set_dir / "manifest.json").read_text())
    samples = manifest["samples"][: args.max_samples]
    teacher_capture = ExactMessageCapture(teacher)
    student_capture = ExactMessageCapture(student)
    teacher_deltas: list[Tensor] = []
    student_deltas: list[Tensor] = []
    input_deltas: list[Tensor] = []
    gray_inputs: list[Tensor] = []
    try:
        for index, sample in enumerate(samples, start=1):
            with Image.open(args.eval_set_dir / sample["image"]) as source:
                image = source.convert("RGB")
            gray = Image.new("RGB", image.size, color=(127, 127, 127))
            teacher_ids, teacher_labels = exact_reference_tokens(
                teacher,
                teacher_processor,
                sample["reference"],
                args.max_prefix_tokens,
            )
            student_ids, student_labels = exact_reference_tokens(
                student,
                student_processor,
                sample["reference"],
                args.max_prefix_tokens,
            )
            if not torch.equal(teacher_ids.cpu(), student_ids.cpu()) or not torch.equal(
                teacher_labels.cpu(), student_labels.cpu()
            ):
                raise ValueError("teacher/student caption token geometry differs")
            teacher_real_batch = prepare_batch(
                teacher, teacher_processor, image, teacher_ids, teacher_labels
            )
            teacher_gray_batch = prepare_batch(
                teacher, teacher_processor, gray, teacher_ids, teacher_labels
            )
            student_real_batch = prepare_batch(
                student, student_processor, image, student_ids, student_labels
            )
            student_gray_batch = prepare_batch(
                student, student_processor, gray, student_ids, student_labels
            )
            validate_geometry(teacher_real_batch, student_real_batch)
            teacher_real, _, _ = capture_messages_and_inputs(
                teacher, teacher_real_batch, teacher_capture
            )
            teacher_gray, _, _ = capture_messages_and_inputs(
                teacher, teacher_gray_batch, teacher_capture
            )
            student_real, input_real, _ = capture_messages_and_inputs(
                student, student_real_batch, student_capture
            )
            student_gray, input_gray, _ = capture_messages_and_inputs(
                student, student_gray_batch, student_capture
            )
            teacher_deltas.append(teacher_real - teacher_gray)
            student_deltas.append(student_real - student_gray)
            input_deltas.append(input_real - input_gray)
            gray_inputs.append(input_gray)
            print(f"[{index:02d}/{len(samples):02d}] {sample['key']}", flush=True)

        teacher_tensor = torch.stack(teacher_deltas)
        student_tensor = torch.stack(student_deltas)
        input_tensor = torch.stack(input_deltas)
        gray_input_tensor = torch.stack(gray_inputs)
        layers = []
        for layer in range(teacher_tensor.shape[1]):
            fit_input = input_tensor[: args.fit_samples, layer].flatten(0, 1)
            test_input = input_tensor[args.fit_samples :, layer].flatten(0, 1)
            fit_gray_input = gray_input_tensor[: args.fit_samples, layer].flatten(0, 1)
            test_gray_input = gray_input_tensor[args.fit_samples :, layer].flatten(0, 1)
            fit_student = student_tensor[: args.fit_samples, layer].flatten(0, 1)
            test_student = student_tensor[args.fit_samples :, layer].flatten(0, 1)
            fit_target = teacher_tensor[: args.fit_samples, layer].flatten(0, 1) * args.target_scale
            test_target = (
                teacher_tensor[args.fit_samples :, layer].flatten(0, 1) * args.target_scale
            )
            fit_rows = fit_input.shape[0]
            test_rows = test_input.shape[0]
            if args.null_preservation_weight > 0:
                null_scale = args.null_preservation_weight**0.5
                regression_fit_input = torch.cat((fit_input, fit_gray_input * null_scale), dim=0)
                regression_fit_residual = torch.cat(
                    (
                        fit_target - fit_student,
                        torch.zeros_like(fit_target) * null_scale,
                    ),
                    dim=0,
                )
                regression_test_input = torch.cat((test_input, test_gray_input), dim=0)
            else:
                regression_fit_input = fit_input
                regression_fit_residual = fit_target - fit_student
                regression_test_input = test_input
            solutions, diagnostics = reduced_rank_solutions(
                regression_fit_input,
                regression_fit_residual,
                regression_test_input,
                sorted(set(args.ranks)),
                args.pinv_relative_tolerance,
            )
            methods: dict[str, Any] = {
                "baseline": {
                    "fit": alignment_metrics(fit_student, fit_target),
                    "held_out": alignment_metrics(test_student, test_target),
                    "fit_intervention": alignment_metrics(fit_student, fit_target),
                    "held_out_intervention": alignment_metrics(test_student, test_target),
                    "fit_null": {"null_correction_relative_norm": 0.0},
                    "held_out_null": {"null_correction_relative_norm": 0.0},
                }
            }
            for name, (fit_all_correction, test_all_correction) in solutions.items():
                fit_correction = fit_all_correction[:fit_rows]
                test_correction = test_all_correction[:test_rows]
                if args.null_preservation_weight > 0:
                    fit_null_correction = fit_all_correction[fit_rows:] / null_scale
                    test_null_correction = test_all_correction[test_rows:]
                else:
                    fit_null_correction = torch.zeros_like(fit_correction)
                    test_null_correction = torch.zeros_like(test_correction)
                methods[name] = {
                    "fit": alignment_metrics(fit_student + fit_correction, fit_target),
                    "held_out": alignment_metrics(test_student + test_correction, test_target),
                    "fit_intervention": alignment_metrics(
                        fit_student + fit_correction + fit_null_correction,
                        fit_target,
                    ),
                    "held_out_intervention": alignment_metrics(
                        test_student + test_correction + test_null_correction,
                        test_target,
                    ),
                    "fit_null": null_correction_metrics(fit_null_correction, fit_target),
                    "held_out_null": null_correction_metrics(test_null_correction, test_target),
                }
            layers.append({"layer": layer + 1, **diagnostics, "methods": methods})
            layers[-1]["fit_subspace_overlap"] = subspace_overlap_metrics(fit_gray_input, fit_input)
            layers[-1]["held_out_subspace_overlap"] = subspace_overlap_metrics(
                test_gray_input, test_input
            )
            print(
                f"layer={layer + 1:02d} "
                f"base_test={methods['baseline']['held_out']['relative_error']:.3f} "
                f"r64_test={methods.get('rank_64', methods['full'])['held_out']['relative_error']:.3f} "
                f"full_test={methods['full']['held_out']['relative_error']:.3f}",
                flush=True,
            )

        method_names = list(layers[0]["methods"])
        summary = {
            name: {
                split: mean_metrics([layer["methods"][name][split] for layer in layers])
                for split in (
                    "fit",
                    "held_out",
                    "fit_intervention",
                    "held_out_intervention",
                    "fit_null",
                    "held_out_null",
                )
            }
            for name in method_names
        }
        summary["diagnostics"] = {
            key: sum(float(layer[key]) for layer in layers) / len(layers)
            for key in (
                "input_effective_rank",
                "input_condition_number",
                "residual_effective_rank",
                "rank64_residual_energy_fraction",
            )
        }
        for split in ("fit", "held_out"):
            overlap_key = f"{split}_subspace_overlap"
            summary[f"{split}_subspace_overlap"] = {
                key: sum(float(layer[overlap_key][key]) for layer in layers) / len(layers)
                for key in layers[0][overlap_key]
            }
        result = {
            "teacher_checkpoint": str(args.teacher_checkpoint.resolve()),
            "student_checkpoint": str(args.student_checkpoint.resolve()),
            "teacher_model_info": teacher_info,
            "student_model_info": student_info,
            "num_samples": len(samples),
            "fit_samples": args.fit_samples,
            "held_out_samples": len(samples) - args.fit_samples,
            "max_prefix_tokens": args.max_prefix_tokens,
            "target_scale": args.target_scale,
            "null_preservation_weight": args.null_preservation_weight,
            "pinv_relative_tolerance": args.pinv_relative_tolerance,
            "summary": summary,
            "layers": layers,
            "max_cuda_memory_gb": torch.cuda.max_memory_allocated() / 2**30,
        }
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(result, indent=2) + "\n")
        print(json.dumps(summary, indent=2), flush=True)
        print(f"output={args.output}", flush=True)
    finally:
        teacher_capture.close()
        student_capture.close()
        del teacher, student
        gc.collect()
        torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
