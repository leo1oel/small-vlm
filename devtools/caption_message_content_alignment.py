"""Compare image-caused attention messages in two ARM-C caption interfaces.

Absolute image-only attention messages contain a large prefix-dependent common
component.  This diagnostic removes it by running the same caption prefix with
the real image and a shape-matched gray image, then comparing

    image_message(real) - image_message(gray)

between the successful external ARM-C encoder VLM and an integrated Visual-FFN
student.  The subtraction is done at every decoder layer and caption query.
It therefore measures the image-dependent vector actually written into the text
residual stream, not merely attention mass or linear probe quality.

Both ground-truth and student-greedy prefixes are evaluated.  Besides row-wise
direction/scale error, the report measures whether pooled message deltas preserve
the teacher's cross-image geometry (centered retrieval, RSM correlation, and
effective rank).  No parameters are changed.
"""

from __future__ import annotations

import argparse
import gc
import json
from collections import defaultdict
from pathlib import Path
from typing import Any

import torch
import torch.nn.functional as F
from attention_bridge_common import PreparedBackboneBatch, run_prepared_backbone
from caption_prefix_trajectory import (
    exact_reference_tokens,
    generated_prefix_inputs,
    greedy_tokens,
    prepare_batch,
    validate_geometry,
)
from PIL import Image
from torch import Tensor

from vlm.inference.eval import load_model
from vlm.models.modeling_vlm import (
    AttentionRoutingCapture,
    attention_routing_margin_and_image_message,
    caption_routing_query_indices,
)
from vlm.utils import conversation as conversation_lib

WINDOWS = {
    "q0": lambda count: torch.arange(count).eq(0),
    "first_8": lambda count: torch.arange(count).lt(8),
    "after_8": lambda count: torch.arange(count).ge(8),
    "all": lambda count: torch.ones(count, dtype=torch.bool),
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--teacher-checkpoint", type=Path, required=True)
    parser.add_argument("--student-checkpoint", type=Path, required=True)
    parser.add_argument("--eval-set-dir", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--max-samples", type=int, default=12)
    parser.add_argument("--max-prefix-tokens", type=int, default=32)
    return parser.parse_args()


class ExactMessageCapture:
    """Adapter from AttentionRoutingCapture to run_prepared_backbone's protocol."""

    def __init__(self, model: Any) -> None:
        self.model = model
        self.routing = AttentionRoutingCapture(list(model.model.layers))

    def begin(self, _batch: PreparedBackboneBatch) -> None:
        self.routing.layers = [{} for _ in self.model.model.layers]

    def close(self) -> None:
        self.routing.remove()


def capture_messages(
    model: Any,
    batch: PreparedBackboneBatch,
    capture: ExactMessageCapture,
) -> tuple[Tensor, Tensor]:
    if batch.labels is None:
        raise ValueError("message alignment requires labels")
    query_indices, valid = caption_routing_query_indices(
        batch.labels,
        batch.image_block_ids,
        ignore_index=int(getattr(model.config, "ignore_index", -100)),
        max_queries_per_sample=0,
    )
    if query_indices.shape[0] != 1 or not bool(valid.all()):
        raise ValueError("message alignment expects one row with unpadded caption queries")
    with torch.inference_mode():
        run_prepared_backbone(model, batch, capture)
        interfaces = [
            attention_routing_margin_and_image_message(
                row,
                layer.self_attn,
                query_indices,
                batch.image_block_ids,
            )
            for row, layer in zip(
                capture.routing.layers, model.model.layers, strict=True
            )
        ]
    margins = torch.stack([margin[0] for margin, _ in interfaces]).float().cpu()
    messages = torch.stack([message[0] for _, message in interfaces]).float().cpu()
    return messages, margins


def row_metrics(
    teacher_real: Tensor,
    teacher_gray: Tensor,
    student_real: Tensor,
    student_gray: Tensor,
) -> dict[str, Tensor]:
    teacher_delta = teacher_real - teacher_gray
    student_delta = student_real - student_gray
    teacher_norm = torch.linalg.vector_norm(teacher_delta, dim=-1)
    student_norm = torch.linalg.vector_norm(student_delta, dim=-1)
    teacher_real_norm = torch.linalg.vector_norm(teacher_real, dim=-1)
    teacher_gray_norm = torch.linalg.vector_norm(teacher_gray, dim=-1)
    student_real_norm = torch.linalg.vector_norm(student_real, dim=-1)
    student_gray_norm = torch.linalg.vector_norm(student_gray, dim=-1)
    eps = 1.0e-8
    dot = (student_delta * teacher_delta).sum(dim=-1)
    projection = dot / teacher_norm.square().clamp_min(eps)
    orthogonal = student_delta - projection.unsqueeze(-1) * teacher_delta
    return {
        "absolute_message_cosine": F.cosine_similarity(
            student_real, teacher_real, dim=-1, eps=eps
        ),
        "content_delta_cosine": F.cosine_similarity(
            student_delta, teacher_delta, dim=-1, eps=eps
        ),
        "content_delta_norm_ratio": student_norm / teacher_norm.clamp_min(eps),
        "content_delta_projection": projection,
        "content_delta_relative_error": torch.linalg.vector_norm(
            student_delta - teacher_delta, dim=-1
        )
        / teacher_norm.clamp_min(eps),
        "content_delta_orthogonal_error": torch.linalg.vector_norm(orthogonal, dim=-1)
        / teacher_norm.clamp_min(eps),
        "teacher_content_fraction": teacher_norm
        / (0.5 * (teacher_real_norm + teacher_gray_norm)).clamp_min(eps),
        "student_content_fraction": student_norm
        / (0.5 * (student_real_norm + student_gray_norm)).clamp_min(eps),
        "teacher_content_delta_rms": teacher_delta.square().mean(dim=-1).sqrt(),
        "student_content_delta_rms": student_delta.square().mean(dim=-1).sqrt(),
    }


def effective_rank(value: Tensor) -> tuple[float, float]:
    centered = value.float() - value.float().mean(dim=0, keepdim=True)
    singular = torch.linalg.svdvals(centered)
    energy = singular.square()
    total = energy.sum()
    if not bool(total > 0):
        return 0.0, 0.0
    probability = energy / total
    entropy_rank = torch.exp(
        -(probability * probability.clamp_min(1.0e-12).log()).sum()
    )
    stable_rank = total / energy.max()
    return float(entropy_rank), float(stable_rank)


def upper_triangle(value: Tensor) -> Tensor:
    count = value.shape[0]
    indices = torch.triu_indices(count, count, offset=1)
    return value[indices[0], indices[1]]


def pearson(left: Tensor, right: Tensor) -> float:
    left = left.float() - left.float().mean()
    right = right.float() - right.float().mean()
    denominator = torch.linalg.vector_norm(left) * torch.linalg.vector_norm(right)
    if not bool(denominator > 0):
        return float("nan")
    return float((left * right).sum() / denominator)


def geometry_metrics(teacher: Tensor, student: Tensor) -> dict[str, float]:
    if teacher.shape != student.shape or teacher.ndim != 2:
        raise ValueError("geometry comparison requires matching sample-by-hidden tensors")
    teacher_centered = teacher.float() - teacher.float().mean(dim=0, keepdim=True)
    student_centered = student.float() - student.float().mean(dim=0, keepdim=True)
    teacher_unit = F.normalize(teacher_centered, dim=-1, eps=1.0e-8)
    student_unit = F.normalize(student_centered, dim=-1, eps=1.0e-8)
    cross = student_unit @ teacher_unit.T
    diagonal = cross.diag()
    count = cross.shape[0]
    off_diagonal = cross[~torch.eye(count, dtype=torch.bool)]
    teacher_rsm = teacher_unit @ teacher_unit.T
    student_rsm = student_unit @ student_unit.T
    teacher_entropy_rank, teacher_stable_rank = effective_rank(teacher)
    student_entropy_rank, student_stable_rank = effective_rank(student)
    return {
        "num_samples": count,
        "centered_corresponding_cosine": float(diagonal.mean()),
        "centered_retrieval_top1": float(
            cross.argmax(dim=1).eq(torch.arange(count)).float().mean()
        ),
        "centered_retrieval_margin": float(diagonal.mean() - off_diagonal.mean()),
        "rsm_correlation": pearson(
            upper_triangle(teacher_rsm), upper_triangle(student_rsm)
        ),
        "teacher_effective_rank": teacher_entropy_rank,
        "student_effective_rank": student_entropy_rank,
        "teacher_stable_rank": teacher_stable_rank,
        "student_stable_rank": student_stable_rank,
    }


def aggregate(
    metric_values: dict[tuple[str, int, str, str], list[Tensor]],
    pooled_deltas: dict[tuple[str, int, str, str], list[Tensor]],
    depth: int,
) -> dict[str, Any]:
    result: dict[str, Any] = {}
    for regime in ("ground_truth", "student_greedy"):
        regime_result: dict[str, Any] = {}
        for window in WINDOWS:
            layers = []
            for layer in range(depth):
                values = {
                    metric: torch.cat(metric_values[(regime, layer, window, metric)])
                    for metric in (
                        "absolute_message_cosine",
                        "content_delta_cosine",
                        "content_delta_norm_ratio",
                        "content_delta_projection",
                        "content_delta_relative_error",
                        "content_delta_orthogonal_error",
                        "teacher_content_fraction",
                        "student_content_fraction",
                        "teacher_content_delta_rms",
                        "student_content_delta_rms",
                    )
                    if metric_values[(regime, layer, window, metric)]
                }
                if not values:
                    continue
                row: dict[str, Any] = {
                    "layer": layer + 1,
                    "num_queries": int(next(iter(values.values())).numel()),
                    **{name: float(value.mean()) for name, value in values.items()},
                }
                teacher = torch.stack(pooled_deltas[(regime, layer, window, "teacher")])
                student = torch.stack(pooled_deltas[(regime, layer, window, "student")])
                row["cross_image_geometry"] = geometry_metrics(teacher, student)
                layers.append(row)
            if layers:
                regime_result[window] = layers
        result[regime] = regime_result
    return result


def main() -> None:
    args = parse_args()
    if args.max_samples < 3 or args.max_prefix_tokens < 8:
        raise ValueError("need at least three samples and eight prefix tokens")
    for checkpoint in (args.teacher_checkpoint, args.student_checkpoint):
        if not checkpoint.is_dir():
            raise FileNotFoundError(checkpoint)
    manifest = json.loads((args.eval_set_dir / "manifest.json").read_text())
    samples = manifest["samples"][: args.max_samples]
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
        # The integrated checkpoint was trained with this masked text read row.
        # Force identical token geometry on the older external-encoder teacher.
        model.config.plain_caption_read_token = True
        model.config.loss_chunk_size = 0
    if len(teacher.model.layers) != len(student.model.layers):
        raise ValueError("teacher and student decoder depths differ")

    teacher_capture = ExactMessageCapture(teacher)
    student_capture = ExactMessageCapture(student)
    metric_values: dict[tuple[str, int, str, str], list[Tensor]] = defaultdict(list)
    pooled_deltas: dict[tuple[str, int, str, str], list[Tensor]] = defaultdict(list)
    sample_rows = []
    try:
        for sample_index, sample in enumerate(samples, start=1):
            with Image.open(args.eval_set_dir / sample["image"]) as source:
                image = source.convert("RGB")
            gray = Image.new("RGB", image.size, color=(127, 127, 127))
            student_tokens = greedy_tokens(
                student, student_processor, image, args.max_prefix_tokens
            )
            student_caption = student_processor.tokenizer.decode(
                student_tokens[0], skip_special_tokens=True
            ).strip()
            regimes = {
                "ground_truth": (
                    exact_reference_tokens(
                        teacher,
                        teacher_processor,
                        sample["reference"],
                        args.max_prefix_tokens,
                    ),
                    exact_reference_tokens(
                        student,
                        student_processor,
                        sample["reference"],
                        args.max_prefix_tokens,
                    ),
                ),
                "student_greedy": (
                    generated_prefix_inputs(teacher, teacher_processor, student_tokens),
                    generated_prefix_inputs(student, student_processor, student_tokens),
                ),
            }
            sample_rows.append(
                {
                    "key": sample["key"],
                    "reference": sample["reference"],
                    "student_caption": student_caption,
                }
            )
            for regime, (teacher_inputs, student_inputs) in regimes.items():
                teacher_ids, teacher_labels = teacher_inputs
                student_ids, student_labels = student_inputs
                if not torch.equal(teacher_ids.cpu(), student_ids.cpu()) or not torch.equal(
                    teacher_labels.cpu(), student_labels.cpu()
                ):
                    raise ValueError(f"teacher/student token geometry differs for {regime}")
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
                teacher_real, teacher_real_margin = capture_messages(
                    teacher, teacher_real_batch, teacher_capture
                )
                teacher_gray, teacher_gray_margin = capture_messages(
                    teacher, teacher_gray_batch, teacher_capture
                )
                student_real, student_real_margin = capture_messages(
                    student, student_real_batch, student_capture
                )
                student_gray, student_gray_margin = capture_messages(
                    student, student_gray_batch, student_capture
                )
                if teacher_real.shape != student_real.shape:
                    raise ValueError("teacher/student message geometry differs")
                depth, queries, _ = teacher_real.shape
                metrics = row_metrics(
                    teacher_real, teacher_gray, student_real, student_gray
                )
                teacher_delta = teacher_real - teacher_gray
                student_delta = student_real - student_gray
                for window, selector_fn in WINDOWS.items():
                    selector = selector_fn(queries)
                    if not bool(selector.any()):
                        continue
                    for layer in range(depth):
                        for metric, value in metrics.items():
                            metric_values[(regime, layer, window, metric)].append(
                                value[layer, selector]
                            )
                        pooled_deltas[(regime, layer, window, "teacher")].append(
                            teacher_delta[layer, selector].mean(dim=0)
                        )
                        pooled_deltas[(regime, layer, window, "student")].append(
                            student_delta[layer, selector].mean(dim=0)
                        )
                margin_teacher_delta = teacher_real_margin - teacher_gray_margin
                margin_student_delta = student_real_margin - student_gray_margin
                sample_rows[-1][f"{regime}_routing_margin_delta_correlation"] = pearson(
                    margin_teacher_delta.flatten(), margin_student_delta.flatten()
                )
            print(
                f"[{sample_index:02d}/{len(samples):02d}] {sample['key']} "
                f"student={student_caption[:100]!r}",
                flush=True,
            )

        summary = aggregate(
            metric_values,
            pooled_deltas,
            len(teacher.model.layers),
        )
        result = {
            "teacher_checkpoint": str(args.teacher_checkpoint.resolve()),
            "student_checkpoint": str(args.student_checkpoint.resolve()),
            "teacher_model_info": teacher_info,
            "student_model_info": student_info,
            "num_samples": len(samples),
            "max_prefix_tokens": args.max_prefix_tokens,
            "plain_caption_read_token": True,
            "summary": summary,
            "samples": sample_rows,
            "max_cuda_memory_gb": torch.cuda.max_memory_allocated() / 2**30,
        }
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(result, indent=2) + "\n")
        concise = {}
        for regime in summary:
            concise[regime] = {}
            for window in summary[regime]:
                layers = summary[regime][window]
                concise[regime][window] = {
                    "content_delta_cosine": sum(
                        layer["content_delta_cosine"] for layer in layers
                    )
                    / len(layers),
                    "content_delta_norm_ratio": sum(
                        layer["content_delta_norm_ratio"] for layer in layers
                    )
                    / len(layers),
                    "centered_retrieval_top1": sum(
                        layer["cross_image_geometry"]["centered_retrieval_top1"]
                        for layer in layers
                    )
                    / len(layers),
                    "rsm_correlation": sum(
                        layer["cross_image_geometry"]["rsm_correlation"] for layer in layers
                    )
                    / len(layers),
                }
        print(json.dumps(concise, indent=2), flush=True)
        print(f"output={args.output}", flush=True)
    finally:
        teacher_capture.close()
        student_capture.close()
        del teacher, student
        gc.collect()
        torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
