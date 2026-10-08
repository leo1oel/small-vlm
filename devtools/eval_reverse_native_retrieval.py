"""Evaluate caption-only EOS states against frozen Stage-1 native image states."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import torch
import torch.nn.functional as F
from PIL import Image

from vlm.data.dataset import preprocess
from vlm.inference.eval import _data_args_from_config, load_model, resolve_conv_mode
from vlm.models.vision_distill_student import ArmCVisionEncoder
from vlm.utils import conversation as conversation_lib


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--teacher-checkpoint", type=Path, required=True)
    parser.add_argument("--images-dir", type=Path, required=True)
    parser.add_argument("--captions-jsonl", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--bootstrap-samples", type=int, default=20_000)
    parser.add_argument("--seed", type=int, default=0)
    return parser.parse_args()


def write_json(path: Path, value: Any) -> None:
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2, ensure_ascii=False) + "\n")
    temporary.replace(path)


def load_rows(path: Path, images_dir: Path, limit: int) -> list[dict[str, str]]:
    rows = []
    with path.open(encoding="utf-8") as source:
        for line in source:
            if not line.strip():
                continue
            record = json.loads(line)
            row = {
                "id": str(record.get("id") or "").strip(),
                "image": str(record.get("img_path") or "").strip(),
                "caption": str(record.get("gt_caption") or "").strip(),
            }
            if not all(row.values()):
                raise ValueError(f"invalid caption record: {record}")
            if not (images_dir / row["image"]).is_file():
                raise FileNotFoundError(images_dir / row["image"])
            rows.append(row)
    if limit:
        rows = rows[:limit]
    if len(rows) < 2 or len({row["id"] for row in rows}) != len(rows):
        raise ValueError("retrieval evaluation requires at least two uniquely identified rows")
    return rows


def caption_labels(model: Any, processor: Any, captions: list[str]) -> torch.Tensor:
    """Rebuild the exact training template, retaining only supervised caption IDs."""
    data_args = _data_args_from_config(model.config)
    rows = []
    for caption in captions:
        sources = [
            [
                {"from": "human", "value": data_args.image_token},
                {"from": "gpt", "value": caption},
            ]
        ]
        encoded = preprocess(sources, processor.tokenizer, data_args, has_image=True)
        labels = encoded["labels"][0]
        supervised = labels[labels.ne(data_args.ignore_index)]
        if supervised.numel() == 0:
            raise ValueError("caption template produced no supervised tokens")
        rows.append(supervised)
    width = max(int(row.numel()) for row in rows)
    padded = rows[0].new_full((len(rows), width), data_args.ignore_index)
    for index, row in enumerate(rows):
        padded[index, : row.numel()] = row
    return padded.to(model.device)


def ranks(similarity: torch.Tensor) -> torch.Tensor:
    identity = torch.arange(len(similarity))
    order = similarity.argsort(dim=1, descending=True, stable=True)
    return order.eq(identity[:, None]).nonzero(as_tuple=False)[:, 1] + 1


def rank_metrics(values: torch.Tensor) -> dict[str, float]:
    values = values.float()
    return {
        "top1": float(values.le(1).float().mean()),
        "top5": float(values.le(5).float().mean()),
        "top10": float(values.le(10).float().mean()),
        "median_rank": float(values.median()),
        "mean_rank": float(values.mean()),
    }


def bootstrap_mean_ci(values: torch.Tensor, samples: int, seed: int) -> list[float]:
    generator = torch.Generator().manual_seed(seed)
    indices = torch.randint(len(values), (samples, len(values)), generator=generator)
    means = values.double()[indices].mean(1)
    quantiles = torch.quantile(means, torch.tensor([0.025, 0.975], dtype=torch.float64))
    return [float(quantiles[0]), float(quantiles[1])]


def effective_rank(features: torch.Tensor) -> float:
    centered = features.double() - features.double().mean(0, keepdim=True)
    singular_values = torch.linalg.svdvals(centered)
    probabilities = singular_values.square()
    probabilities = probabilities / probabilities.sum().clamp_min(torch.finfo(torch.float64).eps)
    entropy = -(
        probabilities * probabilities.clamp_min(torch.finfo(torch.float64).tiny).log()
    ).sum()
    return float(entropy.exp())


def seeded_derangement(size: int, seed: int) -> torch.Tensor:
    generator = torch.Generator().manual_seed(seed)
    identity = torch.arange(size)
    for _ in range(1000):
        permutation = torch.randperm(size, generator=generator)
        if not bool(permutation.eq(identity).any()):
            return permutation
    raise RuntimeError("failed to construct a seeded derangement")


def main() -> None:
    args = parse_args()
    if args.batch_size < 1 or args.limit < 0 or args.bootstrap_samples < 1:
        raise ValueError("batch size/bootstrap samples must be positive and limit non-negative")
    rows = load_rows(args.captions_jsonl, args.images_dir, args.limit)

    model, processor, model_info = load_model(str(args.checkpoint), bf16=True)
    conv_mode = resolve_conv_mode(model.config, pretrained=str(args.checkpoint))
    conversation_lib.default_conversation = conversation_lib.conv_templates[conv_mode]
    if not bool(getattr(model.config, "reverse_native_alignment", False)):
        raise ValueError("checkpoint is not a reverse-native alignment experiment")
    configured_teacher = Path(str(model.config.reverse_native_teacher_checkpoint)).resolve()
    if configured_teacher != args.teacher_checkpoint.resolve():
        raise ValueError(
            f"teacher mismatch: checkpoint records {configured_teacher}, requested "
            f"{args.teacher_checkpoint.resolve()}"
        )
    teacher = ArmCVisionEncoder.from_stage1_checkpoint(args.teacher_checkpoint)
    teacher.to(device=model.device, dtype=next(model.parameters()).dtype).eval().requires_grad_(
        False
    )

    student_batches = []
    target_batches = []
    caption_token_counts = []
    with torch.inference_mode():
        for start in range(0, len(rows), args.batch_size):
            batch = rows[start : start + args.batch_size]
            labels = caption_labels(model, processor, [row["caption"] for row in batch])
            caption_token_counts.extend(
                labels.ne(int(model.config.ignore_index)).sum(1).cpu().tolist()
            )
            student = F.normalize(model.encode_caption_only_eos(labels), dim=-1)
            with Image.open(args.images_dir / batch[0]["image"]) as first:
                images = [first.convert("RGB")]
            for row in batch[1:]:
                with Image.open(args.images_dir / row["image"]) as source:
                    images.append(source.convert("RGB"))
            processed = processor.image_processor.preprocess(images)
            target = teacher.encode_raw_native_pooled(
                [tensor.to(model.device) for tensor in processed["pixel_values"]],
                [tensor.to(model.device) for tensor in processed["image_position_ids"]],
            )
            student_batches.append(student.cpu())
            target_batches.append(target.cpu())
            print(f"[{min(start + len(batch), len(rows))}/{len(rows)}] encoded", flush=True)

    student = torch.cat(student_batches).float()
    target = torch.cat(target_batches).float()
    similarity = student @ target.T
    shuffle = seeded_derangement(len(rows), args.seed)
    shuffled_student = student[shuffle]
    correct_cosine = similarity.diag()
    shuffled_cosine = (shuffled_student * target).sum(1)
    gap = correct_cosine - shuffled_cosine
    shuffled_similarity = shuffled_student @ target.T
    student_ranks = ranks(similarity)
    target_ranks = ranks(similarity.T)

    result = {
        "protocol": {
            "name": "reverse_native_caption_only_eos_to_stage1_native_retrieval",
            "checkpoint": str(args.checkpoint.resolve()),
            "teacher_checkpoint": str(args.teacher_checkpoint.resolve()),
            "dataset": "CAPEval ground-truth captions",
            "captions_jsonl": str(args.captions_jsonl.resolve()),
            "images_dir": str(args.images_dir.resolve()),
            "num_samples": len(rows),
            "conversation_mode": conv_mode,
            "student_input": (
                "exact plain-template supervised caption tokens through final EOS only; "
                "no image/prompt tokens"
            ),
            "student_state": "final post-norm EOS hidden, direct L2 normalization",
            "target_state": (
                "frozen single-Visual-FFN Stage-1 image-only L28 final-norm valid-patch mean, "
                "direct L2 normalization; no SigLIP projection"
            ),
            "shuffle": (
                f"caption/student rows permuted by a fixed-point-free torch.randperm, seed "
                f"{args.seed}, against fixed image targets"
            ),
            "bootstrap": f"{args.bootstrap_samples} paired image resamples, seed {args.seed}",
            "model_info": model_info,
        },
        "metrics": {
            "correct_cosine_mean": float(correct_cosine.mean()),
            "shuffled_cosine_mean": float(shuffled_cosine.mean()),
            "correct_minus_shuffled_cosine_gap": float(gap.mean()),
            "correct_minus_shuffled_cosine_gap_ci95": bootstrap_mean_ci(
                gap, args.bootstrap_samples, args.seed
            ),
            "correct_cosine_greater_fraction": float(gap.gt(0).float().mean()),
            "caption_to_image": rank_metrics(student_ranks),
            "image_to_caption": rank_metrics(target_ranks),
            "shuffled_caption_to_assigned_image": rank_metrics(ranks(shuffled_similarity)),
            "student_effective_rank": effective_rank(student),
            "target_effective_rank": effective_rank(target),
            "caption_tokens_mean": sum(caption_token_counts) / len(caption_token_counts),
            "caption_tokens_min": min(caption_token_counts),
            "caption_tokens_max": max(caption_token_counts),
        },
        "samples": [
            {
                "id": row["id"],
                "image": row["image"],
                "caption_tokens": int(tokens),
                "correct_cosine": float(correct_cosine[index]),
                "shuffled_cosine": float(shuffled_cosine[index]),
                "cosine_gap": float(gap[index]),
                "caption_to_image_rank": int(student_ranks[index]),
                "image_to_caption_rank": int(target_ranks[index]),
            }
            for index, (row, tokens) in enumerate(zip(rows, caption_token_counts, strict=True))
        ],
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    write_json(args.output, result)
    print(json.dumps(result["metrics"], indent=2), flush=True)


if __name__ == "__main__":
    main()
