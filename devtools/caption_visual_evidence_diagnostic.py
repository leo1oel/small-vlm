"""Compare teacher and student image-caused vocabulary evidence.

Ordinary teacher-forced vocabulary KL can be dominated by the caption prefix.
This diagnostic subtracts each model's logits for a shape-matched gray image
from its logits for the real image. It then asks whether the integrated model
matches the successful external ARM-C encoder specifically at caption queries
where the teacher's prediction changes most because of the image.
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
    PreparedBackboneBatch,
    prepare_batch,
    run_backbone,
    validate_geometry,
)
from PIL import Image
from torch import Tensor

from vlm.inference.eval import load_model
from vlm.utils import conversation as conversation_lib


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--teacher-checkpoint", type=Path, required=True)
    parser.add_argument("--student-checkpoint", type=Path, required=True)
    parser.add_argument("--eval-set-dir", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--max-samples", type=int, default=12)
    parser.add_argument("--max-target-tokens", type=int, default=64)
    parser.add_argument("--max-sensitive-queries", type=int, default=16)
    return parser.parse_args()


def caption_queries(batch: PreparedBackboneBatch, ignore_index: int) -> tuple[Tensor, Tensor]:
    if batch.labels is None or batch.labels.shape[0] != 1:
        raise ValueError("visual-evidence analysis requires one labeled sample")
    shifted = F.pad(batch.labels, (0, 1), value=ignore_index)[..., 1:]
    valid = shifted[0].ne(ignore_index) & batch.valid_mask[0] & ~batch.image_mask[0]
    positions = valid.nonzero(as_tuple=True)[0]
    if positions.numel() == 0:
        raise ValueError("reference caption produced no supervised text queries")
    return positions, shifted[0, positions]


def query_log_probs(model: Any, batch: PreparedBackboneBatch, positions: Tensor) -> Tensor:
    snapshot = run_backbone(model, batch)
    if snapshot.final_hidden is None:
        raise RuntimeError("backbone produced no final hidden state")
    with torch.inference_mode():
        return model.lm_head(snapshot.final_hidden[0, positions]).float().log_softmax(dim=-1)


def centered_evidence(real_logp: Tensor, null_logp: Tensor, weight: Tensor) -> Tensor:
    evidence = real_logp - null_logp
    return evidence - (weight * evidence).sum(-1, keepdim=True) / weight.sum(
        -1, keepdim=True
    ).clamp_min(1e-12)


def evidence_metrics(
    teacher_real: Tensor,
    teacher_null: Tensor,
    student_real: Tensor,
    student_null: Tensor,
    targets: Tensor,
    max_sensitive_queries: int,
) -> dict[str, Any]:
    teacher_probability = teacher_real.exp()
    null_probability = teacher_null.exp()
    weight = 0.5 * (teacher_probability + null_probability)
    teacher_effect = (teacher_probability * (teacher_real - teacher_null)).sum(-1)
    student_effect = (student_real.exp() * (student_real - student_null)).sum(-1)
    real_teacher_student_kl = (
        teacher_probability * (teacher_real - student_real)
    ).sum(-1)
    null_teacher_student_kl = (
        null_probability * (teacher_null - student_null)
    ).sum(-1)
    intervention_kl = 0.5 * (real_teacher_student_kl + null_teacher_student_kl)
    count = min(max_sensitive_queries, teacher_effect.numel())
    selected = teacher_effect.topk(count).indices.sort().values

    teacher_evidence = centered_evidence(teacher_real, teacher_null, weight)[selected]
    student_evidence = centered_evidence(student_real, student_null, weight)[selected]
    selected_weight = weight[selected]
    dot = (selected_weight * teacher_evidence * student_evidence).sum(-1)
    teacher_norm = (selected_weight * teacher_evidence.square()).sum(-1).sqrt()
    student_norm = (selected_weight * student_evidence.square()).sum(-1).sqrt()
    cosine = dot / (teacher_norm * student_norm).clamp_min(1e-12)
    relative_error = (
        (selected_weight * (student_evidence - teacher_evidence).square()).sum(-1).sqrt()
        / teacher_norm.clamp_min(1e-12)
    )
    target_index = targets.unsqueeze(-1)
    teacher_target = (teacher_real - teacher_null).gather(-1, target_index).squeeze(-1)
    student_target = (student_real - student_null).gather(-1, target_index).squeeze(-1)
    return {
        "num_queries": int(targets.numel()),
        "num_sensitive_queries": int(count),
        "sensitive_query_indices": selected.tolist(),
        "teacher_visual_effect_kl": float(teacher_effect[selected].mean()),
        "student_visual_effect_kl": float(student_effect[selected].mean()),
        "teacher_student_real_kl": float(real_teacher_student_kl[selected].mean()),
        "teacher_student_null_kl": float(null_teacher_student_kl[selected].mean()),
        "teacher_student_intervention_kl": float(intervention_kl[selected].mean()),
        "teacher_sensitivity_weighted_intervention_kl": float(
            (teacher_effect[selected] * intervention_kl[selected]).sum()
            / teacher_effect[selected].sum().clamp_min(1e-12)
        ),
        "visual_evidence_cosine": float(cosine.mean()),
        "visual_evidence_norm_ratio": float(
            (student_norm / teacher_norm.clamp_min(1e-12)).mean()
        ),
        "visual_evidence_relative_error": float(relative_error.mean()),
        "visual_evidence_error_closure": float(1.0 - relative_error.mean()),
        "teacher_target_log_probability_delta": float(teacher_target[selected].mean()),
        "student_target_log_probability_delta": float(student_target[selected].mean()),
        "queries": [
            {
                "query_index": int(index),
                "target_token_id": int(targets[index]),
                "teacher_visual_effect_kl": float(teacher_effect[index]),
                "student_visual_effect_kl": float(student_effect[index]),
                "teacher_student_real_kl": float(real_teacher_student_kl[index]),
                "teacher_student_null_kl": float(null_teacher_student_kl[index]),
                "teacher_student_intervention_kl": float(intervention_kl[index]),
                "visual_evidence_cosine": float(cosine[offset]),
                "visual_evidence_norm_ratio": float(
                    student_norm[offset] / teacher_norm[offset].clamp_min(1e-12)
                ),
                "visual_evidence_relative_error": float(relative_error[offset]),
                "teacher_target_log_probability_delta": float(teacher_target[index]),
                "student_target_log_probability_delta": float(student_target[index]),
            }
            for offset, index in enumerate(selected.tolist())
        ],
    }


def mean_summary(rows: list[dict[str, Any]]) -> dict[str, float]:
    keys = (
        "teacher_visual_effect_kl",
        "student_visual_effect_kl",
        "teacher_student_real_kl",
        "teacher_student_null_kl",
        "teacher_student_intervention_kl",
        "teacher_sensitivity_weighted_intervention_kl",
        "visual_evidence_cosine",
        "visual_evidence_norm_ratio",
        "visual_evidence_relative_error",
        "visual_evidence_error_closure",
        "teacher_target_log_probability_delta",
        "student_target_log_probability_delta",
    )
    return {key: sum(float(row[key]) for row in rows) / len(rows) for key in keys}


def main() -> None:
    args = parse_args()
    if args.max_samples < 1 or args.max_target_tokens < 1 or args.max_sensitive_queries < 1:
        raise ValueError("sample, target-token, and sensitive-query limits must be positive")
    conversation_lib.default_conversation = conversation_lib.conv_templates["plain"]
    teacher, teacher_processor, teacher_info = load_model(
        str(args.teacher_checkpoint), bf16=True
    )
    student, student_processor, student_info = load_model(
        str(args.student_checkpoint), bf16=True
    )
    # The integrated checkpoint was trained with this masked text read row. Use
    # identical text geometry for the external teacher, as training does.
    teacher.config.plain_caption_read_token = True
    student.config.plain_caption_read_token = True
    manifest = json.loads((args.eval_set_dir / "manifest.json").read_text())
    samples = manifest["samples"][: args.max_samples]
    rows: list[dict[str, Any]] = []
    try:
        for sample_index, sample in enumerate(samples):
            with Image.open(args.eval_set_dir / sample["image"]) as source:
                image = source.convert("RGB")
            null_image = Image.new("RGB", image.size, color=(127, 127, 127))
            teacher_real_batch, teacher_ids, teacher_labels = prepare_batch(
                teacher,
                teacher_processor,
                image,
                sample["reference"],
                args.max_target_tokens,
            )
            teacher_null_batch, _, _ = prepare_batch(
                teacher,
                teacher_processor,
                null_image,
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
            student_null_batch, _, _ = prepare_batch(
                student,
                student_processor,
                null_image,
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
            positions, targets = caption_queries(
                student_real_batch,
                int(getattr(student.config, "ignore_index", -100)),
            )
            teacher_real = query_log_probs(teacher, teacher_real_batch, positions)
            teacher_null = query_log_probs(teacher, teacher_null_batch, positions)
            student_real = query_log_probs(student, student_real_batch, positions)
            student_null = query_log_probs(student, student_null_batch, positions)
            metrics = evidence_metrics(
                teacher_real,
                teacher_null,
                student_real,
                student_null,
                targets,
                args.max_sensitive_queries,
            )
            rows.append({"key": sample["key"], **metrics})
            print(
                f"[{sample_index + 1:02d}/{len(samples):02d}] {sample['key']} "
                f"cos={metrics['visual_evidence_cosine']:.4f} "
                f"norm={metrics['visual_evidence_norm_ratio']:.4f} "
                f"closure={metrics['visual_evidence_error_closure']:.4f}",
                flush=True,
            )
        result = {
            "teacher_checkpoint": str(args.teacher_checkpoint.resolve()),
            "student_checkpoint": str(args.student_checkpoint.resolve()),
            "teacher_model_info": teacher_info,
            "student_model_info": student_info,
            "num_samples": len(rows),
            "max_target_tokens": args.max_target_tokens,
            "max_sensitive_queries": args.max_sensitive_queries,
            "summary": mean_summary(rows),
            "rows": rows,
            "max_cuda_memory_gb": torch.cuda.max_memory_allocated() / 2**30,
        }
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(result, indent=2) + "\n")
        print(json.dumps(result["summary"], indent=2), flush=True)
        print(f"output={args.output}", flush=True)
    finally:
        del teacher, student
        gc.collect()
        torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
