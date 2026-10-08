"""Diagnose where a Stage-1 student still differs from its SigLIP2 teacher.

The analysis is label-free and uses a deterministic subset of ImageNet val. It
separates image-level means from centered patch residuals, measures how much a
token changes when the surrounding image is replaced, and builds pooled and
centered-residual cross-layer linear-CKA matrices. No probe is trained.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
from pathlib import Path

import torch
import torch.nn.functional as F


def monotone_injection_path(similarity: torch.Tensor) -> tuple[list[int], float]:
    """Select one ordered student layer per teacher layer by dynamic programming.

    Returned layer indices are zero-based. Extra student layers may be skipped,
    while every teacher layer is used exactly once and order is preserved.
    """

    if similarity.ndim != 2:
        raise ValueError("similarity must be a student_layers x teacher_layers matrix")
    student_layers, teacher_layers = similarity.shape
    if student_layers < teacher_layers:
        raise ValueError("monotone injection requires at least as many student layers")
    score = similarity.detach().float().cpu()
    neg_inf = torch.tensor(float("-inf"))
    dp = torch.full((student_layers + 1, teacher_layers + 1), neg_inf)
    dp[:, 0] = 0
    matched = torch.zeros((student_layers + 1, teacher_layers + 1), dtype=torch.bool)
    for student in range(1, student_layers + 1):
        upper = min(student, teacher_layers)
        for teacher in range(1, upper + 1):
            skip_score = dp[student - 1, teacher]
            match_score = dp[student - 1, teacher - 1] + score[student - 1, teacher - 1]
            if match_score > skip_score:
                dp[student, teacher] = match_score
                matched[student, teacher] = True
            else:
                dp[student, teacher] = skip_score

    path = []
    student, teacher = student_layers, teacher_layers
    while teacher:
        if student == 0:
            raise RuntimeError("failed to reconstruct a complete monotone path")
        if matched[student, teacher]:
            path.append(student - 1)
            teacher -= 1
        student -= 1
    path.reverse()
    return path, float(dp[student_layers, teacher_layers] / teacher_layers)


def normalized_linear_gram(features: torch.Tensor) -> torch.Tensor:
    """Return a flattened, unit-Frobenius centered linear Gram matrix."""

    if features.ndim != 2 or features.shape[0] < 2:
        raise ValueError("features must be a matrix with at least two samples")
    centered = features.float() - features.float().mean(0, keepdim=True)
    gram = centered @ centered.T
    norm = torch.linalg.vector_norm(gram)
    if not torch.isfinite(norm) or norm <= 0:
        raise ValueError("features have a degenerate centered Gram matrix")
    return (gram / norm).flatten()


def linear_cka_matrix(
    student_features: list[torch.Tensor],
    teacher_features: list[torch.Tensor],
    device: torch.device,
) -> torch.Tensor:
    """Compute all student/teacher linear-CKA pairs through normalized Grams."""

    sample_counts = {value.shape[0] for value in (*student_features, *teacher_features)}
    if len(sample_counts) != 1:
        raise ValueError("every layer must contain the same samples")
    student_grams = torch.stack(
        [normalized_linear_gram(value.to(device)).to(torch.bfloat16) for value in student_features]
    )
    teacher_grams = torch.stack(
        [normalized_linear_gram(value.to(device)).to(torch.bfloat16) for value in teacher_features]
    )
    return (student_grams @ teacher_grams.T).float().cpu()


class ImageNetValDataset:
    def __init__(self, root: Path, num_images: int):
        from torchvision.transforms import InterpolationMode, v2

        train_root = root / "ILSVRC" / "Data" / "CLS-LOC" / "train"
        val_root = root / "ILSVRC" / "Data" / "CLS-LOC" / "val"
        synsets = sorted(path.name for path in train_root.iterdir() if path.is_dir())
        if len(synsets) != 1000:
            raise ValueError(f"expected 1000 ImageNet classes, found {len(synsets)}")
        paths = []
        with (root / "LOC_val_solution.csv").open(newline="") as handle:
            for row in csv.DictReader(handle):
                path = val_root / f"{row['ImageId'].removesuffix('.JPEG')}.JPEG"
                if not path.is_file():
                    raise FileNotFoundError(path)
                paths.append(path)
        if len(paths) != 50_000:
            raise ValueError(f"expected 50000 ImageNet validation images, found {len(paths)}")
        if not 2 <= num_images <= len(paths):
            raise ValueError("num_images must be in [2, 50000]")
        indices = torch.linspace(0, len(paths) - 1, num_images).round().long().tolist()
        self.paths = [paths[index] for index in indices]
        self.transform = v2.Compose(
            [
                v2.Resize(256, interpolation=InterpolationMode.BICUBIC),
                v2.CenterCrop(224),
                v2.ToImage(),
                v2.ToDtype(torch.float32, scale=True),
            ]
        )

    def __len__(self) -> int:
        return len(self.paths)

    def __getitem__(self, index: int) -> torch.Tensor:
        from PIL import Image

        with Image.open(self.paths[index]) as image:
            return self.transform(image.convert("RGB"))


def masked_mean(tokens: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    weights = mask[..., None].to(tokens.dtype)
    return (tokens * weights).sum(1) / weights.sum(1).clamp_min(1)


def sampled_centered_tokens(
    tokens: torch.Tensor, mask: torch.Tensor, samples_per_image: int
) -> torch.Tensor:
    mean = masked_mean(tokens, mask)
    counts = mask.sum(1)
    fractions = torch.linspace(
        1 / (samples_per_image + 1),
        samples_per_image / (samples_per_image + 1),
        samples_per_image,
        device=tokens.device,
    )
    indices = ((counts[:, None] - 1) * fractions[None]).round().long()
    batch = torch.arange(tokens.shape[0], device=tokens.device)[:, None]
    return (tokens[batch, indices] - mean[:, None]).flatten(0, 1)


def center_indices(mask: torch.Tensor) -> torch.Tensor:
    return (mask.sum(1) - 1).div(2, rounding_mode="floor")


def context_replaced_patches(patches: torch.Tensor, target_indices: torch.Tensor) -> torch.Tensor:
    """Replace each image's context with another image while keeping one patch."""

    if patches.shape[0] > 1:
        replaced = patches.roll(1, 0).clone()
    else:
        replaced = torch.zeros_like(patches)
    batch = torch.arange(patches.shape[0], device=patches.device)
    replaced[batch, target_indices] = patches[batch, target_indices]
    return replaced


def student_layer_states(student, patches, coords, valid) -> list[torch.Tensor]:
    encoded = student._encode(patches, coords, valid, return_intermediates=True)
    if not isinstance(encoded, tuple):
        raise RuntimeError("student did not return intermediate states")
    final, blocks = encoded
    states = [student.model.norm(block) for block in blocks]
    states[-1] = final
    return states


def _new_scalar_stats() -> dict[str, float]:
    return {
        "token_cosine_sum": 0.0,
        "token_count": 0.0,
        "pooled_cosine_sum": 0.0,
        "image_count": 0.0,
        "centered_cosine_sum": 0.0,
        "centered_count": 0.0,
        "student_residual_square_sum": 0.0,
        "teacher_residual_square_sum": 0.0,
        "residual_value_count": 0.0,
        "patch_retrieval_correct": 0.0,
        "patch_retrieval_count": 0.0,
        "student_neighbor_diversity_sum": 0.0,
        "teacher_neighbor_diversity_sum": 0.0,
        "neighbor_count": 0.0,
    }


def accumulate_final_geometry(
    stats: dict[str, float], student: torch.Tensor, teacher: torch.Tensor, mask: torch.Tensor
) -> None:
    student = student.float()
    teacher = teacher.float()
    student_mean = masked_mean(student, mask)
    teacher_mean = masked_mean(teacher, mask)
    student_centered = student - student_mean[:, None]
    teacher_centered = teacher - teacher_mean[:, None]
    valid_student = student[mask]
    valid_teacher = teacher[mask]
    valid_student_centered = student_centered[mask]
    valid_teacher_centered = teacher_centered[mask]

    stats["token_cosine_sum"] += (
        F.cosine_similarity(valid_student, valid_teacher, dim=-1).sum().item()
    )
    stats["token_count"] += valid_student.shape[0]
    stats["pooled_cosine_sum"] += (
        F.cosine_similarity(student_mean, teacher_mean, dim=-1).sum().item()
    )
    stats["image_count"] += student.shape[0]
    stats["centered_cosine_sum"] += (
        F.cosine_similarity(valid_student_centered, valid_teacher_centered, dim=-1).sum().item()
    )
    stats["centered_count"] += valid_student_centered.shape[0]
    stats["student_residual_square_sum"] += valid_student_centered.square().sum().item()
    stats["teacher_residual_square_sum"] += valid_teacher_centered.square().sum().item()
    stats["residual_value_count"] += valid_student_centered.numel()

    for row_student, row_teacher, row_mask in zip(
        student_centered, teacher_centered, mask, strict=True
    ):
        row_student = F.normalize(row_student[row_mask], dim=-1)
        row_teacher = F.normalize(row_teacher[row_mask], dim=-1)
        nearest = (row_student @ row_teacher.T).argmax(1)
        expected = torch.arange(nearest.numel(), device=nearest.device)
        stats["patch_retrieval_correct"] += (nearest == expected).sum().item()
        stats["patch_retrieval_count"] += nearest.numel()

    length = mask.shape[1]
    side = math.isqrt(length)
    if side * side != length or not mask.all():
        return
    for candidate, key in (
        (student, "student_neighbor_diversity_sum"),
        (teacher, "teacher_neighbor_diversity_sum"),
    ):
        grid = candidate.reshape(candidate.shape[0], side, side, candidate.shape[-1])
        horizontal = 1 - F.cosine_similarity(grid[:, :, :-1], grid[:, :, 1:], dim=-1)
        vertical = 1 - F.cosine_similarity(grid[:, :-1], grid[:, 1:], dim=-1)
        stats[key] += horizontal.sum().item() + vertical.sum().item()
    stats["neighbor_count"] += student.shape[0] * 2 * side * (side - 1)


def finalize_scalar_stats(stats: dict[str, float]) -> dict[str, float]:
    student_residual_rms = math.sqrt(
        stats["student_residual_square_sum"] / stats["residual_value_count"]
    )
    teacher_residual_rms = math.sqrt(
        stats["teacher_residual_square_sum"] / stats["residual_value_count"]
    )
    result = {
        "token_cosine": stats["token_cosine_sum"] / stats["token_count"],
        "pooled_cosine": stats["pooled_cosine_sum"] / stats["image_count"],
        "centered_patch_cosine": stats["centered_cosine_sum"] / stats["centered_count"],
        "student_residual_rms": student_residual_rms,
        "teacher_residual_rms": teacher_residual_rms,
        "residual_rms_ratio": student_residual_rms / teacher_residual_rms,
        "centered_patch_retrieval_top1": (
            stats["patch_retrieval_correct"] / stats["patch_retrieval_count"]
        ),
    }
    if stats["neighbor_count"]:
        result.update(
            {
                "student_2d_neighbor_diversity": (
                    stats["student_neighbor_diversity_sum"] / stats["neighbor_count"]
                ),
                "teacher_2d_neighbor_diversity": (
                    stats["teacher_neighbor_diversity_sum"] / stats["neighbor_count"]
                ),
            }
        )
    return result


def load_models(run_dir: Path, step: int, device: torch.device):
    from safetensors.torch import load_file
    from transformers import AutoConfig

    from vlm.models.vision_distill_student import (
        VisionDistillStudent,
        load_vision_distill_checkpoint,
    )
    from vlm.models.visual_distill import VisualDistillTeacher

    checkpoint = run_dir / f"checkpoint-{step}"
    manifest = json.loads((checkpoint / "vision_distill_config.json").read_text())
    config = AutoConfig.from_pretrained(
        manifest["source"], revision=manifest.get("source_revision")
    )
    config._attn_implementation = manifest["attention"]
    layerwise = manifest.get("layerwise_distillation", {})
    standardization = manifest.get("teacher_feature_standardization", {})
    visual_lora = manifest.get("visual_lora") or {}
    student = VisionDistillStudent(
        config,
        teacher_dim=int(manifest["teacher_dim"]),
        num_source_layers=int(manifest["num_source_layers"]),
        arm=manifest.get("arm", "A"),
        shared_down_projection=bool(manifest.get("visual_expert_shared_down_projection", False)),
        write_before_read=bool(manifest.get("visual_expert_write_before_read", False)),
        message_only=bool(manifest.get("visual_expert_message_only", False)),
        layerwise_weight=float(layerwise.get("weight", 0.0)),
        layerwise_alignment=str(layerwise.get("alignment", "fixed")),
        lora_rank=int(visual_lora.get("rank", 64)),
        lora_alpha=int(visual_lora.get("alpha", 8)),
        lora_use_rslora=bool(visual_lora.get("use_rslora", True)),
        lora_targets=visual_lora.get("targets"),
        teacher_stats_mode=standardization.get("mode", "none"),
        teacher_stats_momentum=float(standardization.get("momentum", 0.99)),
        teacher_stats_eps=float(standardization.get("eps", 1e-6)),
    ).to(device)
    load_vision_distill_checkpoint(student, load_file(checkpoint / "model.safetensors"))
    student.eval().requires_grad_(False)
    teacher = VisualDistillTeacher(
        kind=manifest["teacher_kind"],
        name=manifest["teacher_name"],
        revision=manifest.get("teacher_revision"),
    )
    teacher.align_to(device, torch.bfloat16)
    return student, teacher, manifest


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run_dir", type=Path)
    parser.add_argument("--step", type=int, default=12520)
    parser.add_argument("--imagenet-root", type=Path, default=Path("/gpfs/datasets/imagenet"))
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--num-images", type=int, default=512)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--samples-per-image", type=int, default=4)
    args = parser.parse_args()

    if not torch.cuda.is_available():
        raise RuntimeError("geometry analysis requires CUDA")
    if args.samples_per_image <= 0:
        raise ValueError("samples_per_image must be positive")
    device = torch.device("cuda")
    torch.manual_seed(0)

    from torch.utils.data import DataLoader

    from vlm.models.image_processing_raw import prepare_siglip2_naflex_batch

    dataset = ImageNetValDataset(args.imagenet_root, args.num_images)
    loader = DataLoader(
        dataset,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.workers,
        pin_memory=True,
        persistent_workers=args.workers > 0,
    )
    student, teacher, manifest = load_models(args.run_dir, args.step, device)
    if manifest["teacher_kind"] != "siglip2":
        raise ValueError("this analysis currently requires a SigLIP2 teacher")

    student_pooled: list[list[torch.Tensor]] | None = None
    teacher_pooled: list[list[torch.Tensor]] | None = None
    student_residual: list[list[torch.Tensor]] | None = None
    teacher_residual: list[list[torch.Tensor]] | None = None
    student_context_sum: torch.Tensor | None = None
    teacher_context_sum: torch.Tensor | None = None
    context_count = 0
    final_stats = _new_scalar_stats()

    with torch.inference_mode():
        for batch_index, images in enumerate(loader):
            shared = prepare_siglip2_naflex_batch(
                images.mul(255).round().to(torch.uint8), int(manifest["max_num_patches"])
            )
            shared = {key: value.to(device, non_blocking=True) for key, value in shared.items()}
            with torch.autocast("cuda", dtype=torch.bfloat16):
                student_layers = student_layer_states(
                    student,
                    shared["pixel_patches"],
                    shared["mrope_coords"],
                    shared["pixel_attention_mask"],
                )
                teacher_final, teacher_blocks = teacher.encode_naflex_with_blocks(
                    shared["teacher_patches"],
                    shared["pixel_attention_mask"],
                    shared["spatial_shapes"],
                )
                teacher_layers = list(teacher_blocks)
                student_final = student.distill_projection(student_layers[-1])

            mask = shared["pixel_attention_mask"]
            accumulate_final_geometry(final_stats, student_final, teacher_final, mask)
            if student_pooled is None:
                student_pooled = [[] for _ in student_layers]
                teacher_pooled = [[] for _ in teacher_layers]
                student_residual = [[] for _ in student_layers]
                teacher_residual = [[] for _ in teacher_layers]
                student_context_sum = torch.zeros(len(student_layers), dtype=torch.float64)
                teacher_context_sum = torch.zeros(len(teacher_layers) + 1, dtype=torch.float64)

            assert teacher_pooled is not None
            assert student_residual is not None
            assert teacher_residual is not None
            for storage, layers in (
                (student_pooled, student_layers),
                (teacher_pooled, teacher_layers),
            ):
                for layer, tokens in enumerate(layers):
                    storage[layer].append(masked_mean(tokens, mask).float().cpu())
            for storage, layers in (
                (student_residual, student_layers),
                (teacher_residual, teacher_layers),
            ):
                for layer, tokens in enumerate(layers):
                    storage[layer].append(
                        sampled_centered_tokens(tokens, mask, args.samples_per_image).float().cpu()
                    )

            target_indices = center_indices(mask)
            replaced_student_patches = context_replaced_patches(
                shared["pixel_patches"], target_indices
            )
            replaced_teacher_patches = context_replaced_patches(
                shared["teacher_patches"], target_indices
            )
            with torch.autocast("cuda", dtype=torch.bfloat16):
                replaced_student_layers = student_layer_states(
                    student,
                    replaced_student_patches,
                    shared["mrope_coords"],
                    mask,
                )
                replaced_teacher_final, replaced_teacher_blocks = teacher.encode_naflex_with_blocks(
                    replaced_teacher_patches,
                    mask,
                    shared["spatial_shapes"],
                )
            batch = torch.arange(mask.shape[0], device=device)
            assert student_context_sum is not None
            assert teacher_context_sum is not None
            for layer, (base, replaced) in enumerate(
                zip(student_layers, replaced_student_layers, strict=True)
            ):
                sensitivity = 1 - F.cosine_similarity(
                    base[batch, target_indices].float(),
                    replaced[batch, target_indices].float(),
                    dim=-1,
                )
                student_context_sum[layer] += sensitivity.sum().cpu().double()
            teacher_with_final = [*teacher_layers, teacher_final]
            replaced_teacher_with_final = [*replaced_teacher_blocks, replaced_teacher_final]
            for layer, (base, replaced) in enumerate(
                zip(teacher_with_final, replaced_teacher_with_final, strict=True)
            ):
                sensitivity = 1 - F.cosine_similarity(
                    base[batch, target_indices].float(),
                    replaced[batch, target_indices].float(),
                    dim=-1,
                )
                teacher_context_sum[layer] += sensitivity.sum().cpu().double()
            context_count += mask.shape[0]
            print(f"geometry batch {batch_index + 1}/{len(loader)}", flush=True)

    assert student_pooled is not None
    assert teacher_pooled is not None
    assert student_residual is not None
    assert teacher_residual is not None
    assert student_context_sum is not None
    assert teacher_context_sum is not None
    student_pooled_features = [torch.cat(values) for values in student_pooled]
    teacher_pooled_features = [torch.cat(values) for values in teacher_pooled]
    student_residual_features = [torch.cat(values) for values in student_residual]
    teacher_residual_features = [torch.cat(values) for values in teacher_residual]
    pooled_cka = linear_cka_matrix(student_pooled_features, teacher_pooled_features, device)
    residual_cka = linear_cka_matrix(student_residual_features, teacher_residual_features, device)
    pooled_path, pooled_path_score = monotone_injection_path(pooled_cka)
    residual_path, residual_path_score = monotone_injection_path(residual_cka)
    teacher_layers = pooled_cka.shape[1]
    current_path = list(range(teacher_layers))
    current_pooled_score = float(pooled_cka[current_path, torch.arange(teacher_layers)].mean())
    current_residual_score = float(residual_cka[current_path, torch.arange(teacher_layers)].mean())

    result = {
        "protocol": {
            "checkpoint": str((args.run_dir / f"checkpoint-{args.step}").resolve()),
            "images": args.num_images,
            "image_selection": "evenly spaced indices over official ImageNet val order",
            "geometry": "224 center crop then shared SigLIP2 NaFlex processor",
            "samples_per_image_for_residual_cka": args.samples_per_image,
            "context_intervention": (
                "replace all surrounding patch contents with the preceding batch image while "
                "preserving the selected center patch and its position"
            ),
            "cka": "linear CKA through centered unit-Frobenius Gram matrices",
        },
        "manifest": {
            "arm": manifest.get("arm"),
            "teacher": manifest["teacher_name"],
            "teacher_revision": manifest.get("teacher_revision"),
            "student_layers": len(student_pooled_features),
            "teacher_layers": len(teacher_pooled_features),
        },
        "final_geometry": finalize_scalar_stats(final_stats),
        "context_sensitivity": {
            "student_by_layer": (student_context_sum / context_count).tolist(),
            "teacher_blocks_and_final": (teacher_context_sum / context_count).tolist(),
        },
        "pooled_cka": {
            "matrix": pooled_cka.tolist(),
            "best_monotone_student_layers_1based": [layer + 1 for layer in pooled_path],
            "best_monotone_score": pooled_path_score,
            "current_1_to_27_score": current_pooled_score,
        },
        "centered_residual_cka": {
            "matrix": residual_cka.tolist(),
            "best_monotone_student_layers_1based": [layer + 1 for layer in residual_path],
            "best_monotone_score": residual_path_score,
            "current_1_to_27_score": current_residual_score,
        },
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    temporary = args.output.with_suffix(args.output.suffix + ".tmp")
    temporary.write_text(json.dumps(result, indent=2) + "\n")
    temporary.replace(args.output)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
