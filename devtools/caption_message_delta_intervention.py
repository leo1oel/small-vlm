"""Causally replace only the image-dependent part of attention messages.

For a fixed caption prefix, define each model's image-dependent message as the
difference between its real-image and shape-matched-gray image messages.  This
diagnostic keeps the integrated student's own gray/common message and replaces
only that difference with the successful external encoder teacher's difference:

    target = student_gray + (teacher_real - teacher_gray)

The target is installed at every caption-query row and decoder layer while the
student runs on the real image.  Unlike absolute teacher-message replacement,
this preserves the student's prefix/language component.  It tests whether the
teacher's visual message increment is causally useful in the student residual
coordinate before training an adapter to match it.  No weights are changed.
"""

from __future__ import annotations

import argparse
import gc
import json
from pathlib import Path
from typing import Any

import torch
import torch.nn.functional as F
from caption_cross_model_intervention import (
    nll_metrics,
    prepare_batch,
    run_backbone,
    validate_geometry,
)
from caption_message_content_alignment import ExactMessageCapture, capture_messages
from caption_teacher_message_intervention import run_with_teacher_messages
from PIL import Image
from torch import Tensor

from vlm.inference.eval import load_model
from vlm.models.modeling_vlm import caption_routing_query_indices
from vlm.utils import conversation as conversation_lib


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--teacher-checkpoint", type=Path, required=True)
    parser.add_argument("--student-checkpoint", type=Path, required=True)
    parser.add_argument("--eval-set-dir", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--max-samples", type=int, default=12)
    parser.add_argument("--max-target-tokens", type=int, default=64)
    parser.add_argument(
        "--delta-scale",
        type=float,
        default=1.0,
        help="Global interpolation from the student's real message to the content target.",
    )
    direction_group = parser.add_mutually_exclusive_group()
    direction_group.add_argument(
        "--preserve-student-delta-norm",
        action="store_true",
        help=(
            "Replace only the visual-delta direction while preserving each "
            "student layer/query delta norm; disables delta-scale interpolation."
        ),
    )
    direction_group.add_argument(
        "--preserve-student-message-geometry",
        action="store_true",
        help=(
            "Replace the visual-delta direction while preserving its norm and "
            "inner product with the student's gray/common message. This also "
            "preserves the total message norm and requires no interpolation scale."
        ),
    )
    parser.add_argument(
        "--native-prompt",
        action="store_true",
        help="Keep each checkpoint's serialized plain-caption prompt without adding a read token.",
    )
    return parser.parse_args()


def query_indices(batch: Any, model: Any) -> Tensor:
    if batch.labels is None:
        raise ValueError("message-delta intervention requires labels")
    indices, valid = caption_routing_query_indices(
        batch.labels,
        batch.image_block_ids,
        ignore_index=int(getattr(model.config, "ignore_index", -100)),
        max_queries_per_sample=0,
    )
    if indices.shape[0] != 1 or not bool(valid.all()):
        raise ValueError("message-delta intervention expects one unpadded query row")
    return indices


def delta_metrics(teacher_delta: Tensor, student_delta: Tensor) -> dict[str, float]:
    teacher_rows = teacher_delta.flatten(0, 1).float()
    student_rows = student_delta.flatten(0, 1).float()
    teacher_norm = torch.linalg.vector_norm(teacher_rows, dim=-1)
    student_norm = torch.linalg.vector_norm(student_rows, dim=-1)
    return {
        "content_delta_cosine": float(
            F.cosine_similarity(student_rows, teacher_rows, dim=-1, eps=1.0e-8).mean()
        ),
        "content_delta_norm_ratio": float(
            (student_norm / teacher_norm.clamp_min(1.0e-8)).mean()
        ),
        "content_delta_relative_error": float(
            (
                torch.linalg.vector_norm(student_rows - teacher_rows, dim=-1)
                / teacher_norm.clamp_min(1.0e-8)
            ).mean()
        ),
    }


def teacher_direction_at_student_norm(
    teacher_delta: Tensor,
    student_delta: Tensor,
    *,
    eps: float = 1.0e-8,
) -> Tensor:
    """Use the teacher direction without changing student visual-delta norms."""
    if teacher_delta.shape != student_delta.shape:
        raise ValueError("teacher and student visual deltas must have matching shapes")
    teacher_norm = torch.linalg.vector_norm(teacher_delta.float(), dim=-1, keepdim=True)
    student_norm = torch.linalg.vector_norm(student_delta.float(), dim=-1, keepdim=True)
    matched = teacher_delta.float() * (student_norm / teacher_norm.clamp_min(eps))
    return torch.where(teacher_norm > eps, matched, student_delta.float()).to(
        student_delta.dtype
    )


def teacher_direction_preserving_message_geometry(
    student_gray: Tensor,
    teacher_delta: Tensor,
    student_delta: Tensor,
    *,
    eps: float = 1.0e-8,
) -> Tensor:
    """Align toward teacher while preserving student message norm and cancellation.

    For each layer/query row, decompose the student delta into components parallel
    and orthogonal to the student's gray/common message. Keep the parallel
    component fixed, and rotate only the orthogonal component toward the teacher's
    orthogonal direction. This preserves both ``||delta||`` and
    ``<gray, delta>``; consequently ``||gray + delta||`` is preserved exactly.
    """
    if len({tuple(value.shape) for value in (student_gray, teacher_delta, student_delta)}) != 1:
        raise ValueError("message-geometry tensors must have matching shapes")
    gray = student_gray.float()
    teacher = teacher_delta.float()
    delta = student_delta.float()
    gray_norm_sq = gray.square().sum(dim=-1, keepdim=True)
    safe_gray_norm_sq = gray_norm_sq.clamp_min(eps)

    parallel = (gray * delta).sum(dim=-1, keepdim=True) / safe_gray_norm_sq * gray
    student_orthogonal = delta - parallel
    teacher_orthogonal = teacher - (
        (gray * teacher).sum(dim=-1, keepdim=True) / safe_gray_norm_sq * gray
    )
    teacher_orthogonal_norm = torch.linalg.vector_norm(
        teacher_orthogonal, dim=-1, keepdim=True
    )
    student_orthogonal_norm = torch.linalg.vector_norm(
        student_orthogonal, dim=-1, keepdim=True
    )
    rotated_orthogonal = (
        teacher_orthogonal
        * student_orthogonal_norm
        / teacher_orthogonal_norm.clamp_min(eps)
    )
    rotated_orthogonal = torch.where(
        teacher_orthogonal_norm > eps,
        rotated_orthogonal,
        student_orthogonal,
    )
    matched = parallel + rotated_orthogonal
    return torch.where(gray_norm_sq > eps, matched, teacher_direction_at_student_norm(teacher, delta)).to(
        student_delta.dtype
    )


def direction_target_geometry(
    student_real: Tensor,
    student_gray: Tensor,
    student_delta: Tensor,
    teacher_delta: Tensor,
    matched_delta: Tensor,
    *,
    eps: float = 1.0e-8,
) -> dict[str, float]:
    """Measure the common-message cancellation changed by direction replacement."""
    tensors = (student_real, student_gray, student_delta, teacher_delta, matched_delta)
    if len({tuple(value.shape) for value in tensors}) != 1:
        raise ValueError("direction-target geometry tensors must have matching shapes")
    real, gray, delta, teacher, matched = [
        value.flatten(0, 1).float() for value in tensors
    ]
    target = gray + matched

    def rms(value: Tensor) -> float:
        return float(value.square().mean().sqrt())

    def row_norm(value: Tensor) -> Tensor:
        return torch.linalg.vector_norm(value, dim=-1)

    real_norm = row_norm(real)
    gray_norm = row_norm(gray)
    delta_norm = row_norm(delta)
    target_norm = row_norm(target)
    matched_norm = row_norm(matched)
    return {
        "student_real_rms": rms(real),
        "student_gray_rms": rms(gray),
        "student_delta_rms": rms(delta),
        "teacher_delta_rms": rms(teacher),
        "direction_target_rms": rms(target),
        "direction_target_real_norm_ratio": float(
            (target_norm / real_norm.clamp_min(eps)).mean()
        ),
        "matched_student_delta_norm_ratio": float(
            (matched_norm / delta_norm.clamp_min(eps)).mean()
        ),
        "gray_student_delta_cosine": float(
            F.cosine_similarity(gray, delta, dim=-1, eps=eps).mean()
        ),
        "gray_teacher_direction_cosine": float(
            F.cosine_similarity(gray, teacher, dim=-1, eps=eps).mean()
        ),
        "student_cancellation_ratio": float(
            (real_norm / (gray_norm + delta_norm).clamp_min(eps)).mean()
        ),
        "direction_target_cancellation_ratio": float(
            (target_norm / (gray_norm + matched_norm).clamp_min(eps)).mean()
        ),
    }


def mean(values: list[float]) -> float:
    return sum(values) / len(values)


def summarize(rows: list[dict[str, Any]]) -> dict[str, Any]:
    result: dict[str, Any] = {}
    variants = ("baseline", "teacher_content_delta_all_layers")
    for variant in variants:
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
    diagnostics = [
        row["delta_diagnostics"]
        for row in rows
        if row["variant"] == "teacher_content_delta_all_layers"
        and row["condition"] == "correct"
    ]
    result["delta_diagnostics"] = {
        key: mean([row[key] for row in diagnostics]) for key in diagnostics[0]
    }
    return result


def main() -> None:
    args = parse_args()
    if args.max_samples < 2 or args.max_target_tokens < 8:
        raise ValueError("need at least two samples and eight target tokens")
    direction_only = (
        args.preserve_student_delta_norm or args.preserve_student_message_geometry
    )
    if not direction_only and not 0.0 <= args.delta_scale <= 1.0:
        raise ValueError("delta scale must be in [0, 1]")
    for checkpoint in (args.teacher_checkpoint, args.student_checkpoint):
        if not checkpoint.is_dir():
            raise FileNotFoundError(checkpoint)
    conversation_lib.default_conversation = conversation_lib.conv_templates["plain"]
    teacher, teacher_processor, teacher_info = load_model(
        str(args.teacher_checkpoint), bf16=True
    )
    student, student_processor, student_info = load_model(
        str(args.student_checkpoint), bf16=True
    )
    for name, model in (("teacher", teacher), ("student", student)):
        if str(getattr(model.config, "conversation_version", "")) != "plain":
            raise ValueError(f"{name} checkpoint is not a plain-caption model")
        if not args.native_prompt:
            model.config.plain_caption_read_token = True
        model.config.loss_chunk_size = 0
    if len(teacher.model.layers) != len(student.model.layers):
        raise ValueError("teacher/student decoder depths differ")

    manifest = json.loads((args.eval_set_dir / "manifest.json").read_text())
    samples = manifest["samples"][: args.max_samples]
    images = []
    for sample in samples:
        with Image.open(args.eval_set_dir / sample["image"]) as source:
            images.append(source.convert("RGB"))
    teacher_capture = ExactMessageCapture(teacher)
    student_capture = ExactMessageCapture(student)
    rows = []
    try:
        for sample_index, sample in enumerate(samples):
            for condition, image in (
                ("correct", images[sample_index]),
                ("shuffled", images[(sample_index + 1) % len(images)]),
            ):
                gray = Image.new("RGB", image.size, color=(127, 127, 127))
                teacher_real_batch, teacher_ids, teacher_labels = prepare_batch(
                    teacher,
                    teacher_processor,
                    image,
                    sample["reference"],
                    args.max_target_tokens,
                )
                teacher_gray_batch, _, _ = prepare_batch(
                    teacher,
                    teacher_processor,
                    gray,
                    sample["reference"],
                    args.max_target_tokens,
                )
                student_real_batch, student_ids, student_labels = prepare_batch(
                    student,
                    student_processor,
                    image,
                    sample["reference"],
                    args.max_target_tokens,
                )
                student_gray_batch, _, _ = prepare_batch(
                    student,
                    student_processor,
                    gray,
                    sample["reference"],
                    args.max_target_tokens,
                )
                validate_geometry(
                    teacher_real_batch,
                    student_real_batch,
                    teacher_ids,
                    student_ids,
                    teacher_labels,
                    student_labels,
                )
                teacher_real, _ = capture_messages(
                    teacher, teacher_real_batch, teacher_capture
                )
                teacher_gray, _ = capture_messages(
                    teacher, teacher_gray_batch, teacher_capture
                )
                student_real, _ = capture_messages(
                    student, student_real_batch, student_capture
                )
                student_gray, _ = capture_messages(
                    student, student_gray_batch, student_capture
                )
                teacher_delta = teacher_real - teacher_gray
                student_delta = student_real - student_gray
                if args.preserve_student_message_geometry:
                    matched_delta = teacher_direction_preserving_message_geometry(
                        student_gray,
                        teacher_delta,
                        student_delta,
                    )
                    target = student_gray + matched_delta
                    direction_geometry = direction_target_geometry(
                        student_real,
                        student_gray,
                        student_delta,
                        teacher_delta,
                        matched_delta,
                    )
                elif args.preserve_student_delta_norm:
                    matched_delta = teacher_direction_at_student_norm(
                        teacher_delta, student_delta
                    )
                    target = student_gray + matched_delta
                    direction_geometry = direction_target_geometry(
                        student_real,
                        student_gray,
                        student_delta,
                        teacher_delta,
                        matched_delta,
                    )
                else:
                    content_target = student_gray + teacher_delta
                    target = student_real.lerp(content_target, args.delta_scale)
                    direction_geometry = {}
                queries = query_indices(student_real_batch, student)
                target_messages = [
                    message.unsqueeze(0).to(student.device) for message in target
                ]
                baseline = run_backbone(student, student_real_batch)
                intervened, replacement = run_with_teacher_messages(
                    student,
                    student_real_batch,
                    queries,
                    target_messages,
                )
                diagnostics = {
                    **delta_metrics(teacher_delta, student_delta),
                    **direction_geometry,
                    "replacement_actual_target_cosine": replacement[
                        "actual_teacher_cosine"
                    ],
                    "replacement_actual_rms": replacement["actual_rms"],
                    "replacement_target_rms": replacement["teacher_rms"],
                }
                rows.extend(
                    (
                        {
                            "key": sample["key"],
                            "condition": condition,
                            "variant": "baseline",
                            "nll": nll_metrics(student, baseline, student_real_batch),
                        },
                        {
                            "key": sample["key"],
                            "condition": condition,
                            "variant": "teacher_content_delta_all_layers",
                            "nll": nll_metrics(student, intervened, student_real_batch),
                            "delta_diagnostics": diagnostics,
                        },
                    )
                )
            print(f"[{sample_index + 1:02d}/{len(samples):02d}] {sample['key']}", flush=True)

        result = {
            "teacher_checkpoint": str(args.teacher_checkpoint.resolve()),
            "student_checkpoint": str(args.student_checkpoint.resolve()),
            "teacher_model_info": teacher_info,
            "student_model_info": student_info,
            "num_samples": len(samples),
            "max_target_tokens": args.max_target_tokens,
            "plain_caption_read_token": bool(
                getattr(student.config, "plain_caption_read_token", False)
            ),
            "delta_scale": None if direction_only else args.delta_scale,
            "preserve_student_delta_norm": args.preserve_student_delta_norm,
            "preserve_student_message_geometry": args.preserve_student_message_geometry,
            "intervention": (
                "rotate student visual delta toward teacher while preserving "
                "delta norm and gray-delta inner product"
                if args.preserve_student_message_geometry
                else (
                    "student_gray + unit(teacher_real - teacher_gray) * "
                    "norm(student_real - student_gray)"
                    if args.preserve_student_delta_norm
                    else "student_real + delta_scale * "
                    "(student_gray + teacher_real - teacher_gray - student_real)"
                )
            ),
            "summary": summarize(rows),
            "rows": rows,
            "max_cuda_memory_gb": torch.cuda.max_memory_allocated() / 2**30,
        }
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(result, indent=2) + "\n")
        print(json.dumps(result["summary"], indent=2), flush=True)
        print(f"output={args.output}", flush=True)
    finally:
        teacher_capture.close()
        student_capture.close()
        del teacher, student
        gc.collect()
        torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
