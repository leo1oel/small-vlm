"""Audit when Stage-1 ARM-C enters one shared SigLIP-readable coordinate system.

The frozen final RMSNorm and distillation projection are applied unchanged to
the raw patch projection (depth 0) and every post-block visual state (depths
1..28).  Each prediction is compared with the same SigLIP2 final patch target.
Unlike independent layerwise probes, this tests a single common read protocol.
No head is fitted and no checkpoint state is changed.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F
from torch import Tensor
from vision_distill_geometry_analysis import ImageNetValDataset
from visual_ffn_manifold_analysis import load_student


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run_dir", type=Path)
    parser.add_argument("--step", type=int, default=12520)
    parser.add_argument("--imagenet-root", type=Path, default=Path("/gpfs/datasets/imagenet"))
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--num-images", type=int, default=512)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--bootstrap-resamples", type=int, default=20_000)
    parser.add_argument("--bootstrap-seed", type=int, default=20260821)
    return parser.parse_args()


def masked_image_mean(value: Tensor, mask: Tensor) -> Tensor:
    weight = mask[..., None].to(value.dtype)
    return (value * weight).sum(1) / weight.sum(1).clamp_min(1)


def per_image_metrics(prediction: Tensor, target: Tensor, mask: Tensor) -> dict[str, Tensor]:
    valid = mask.to(prediction.dtype)
    counts = valid.sum(1).clamp_min(1)
    token_cosine = F.cosine_similarity(prediction.float(), target.float(), dim=-1)
    pooled_prediction = masked_image_mean(prediction.float(), mask)
    pooled_target = masked_image_mean(target.float(), mask)
    centered_prediction = prediction.float() - pooled_prediction[:, None]
    centered_target = target.float() - pooled_target[:, None]
    centered_cosine = F.cosine_similarity(centered_prediction, centered_target, dim=-1)
    error_square = (prediction.float() - target.float()).square().mean(-1)
    target_square = target.float().square().mean(-1)
    return {
        "token_cosine": (token_cosine * valid).sum(1) / counts,
        "pooled_cosine": F.cosine_similarity(pooled_prediction, pooled_target, dim=-1),
        "centered_token_cosine": (centered_cosine * valid).sum(1) / counts,
        "relative_rmse": (
            ((error_square * valid).sum(1) / counts).sqrt()
            / ((target_square * valid).sum(1) / counts).sqrt().clamp_min(1.0e-8)
        ),
    }


def bootstrap(values: list[float], resamples: int, seed: int) -> dict[str, float | int]:
    array = np.asarray(values, dtype=np.float64)
    generator = np.random.default_rng(seed)
    indices = generator.integers(0, len(array), size=(resamples, len(array)))
    distribution = array[indices].mean(1)
    return {
        "n": len(values),
        "mean": float(array.mean()),
        "ci_low": float(np.quantile(distribution, 0.025)),
        "ci_high": float(np.quantile(distribution, 0.975)),
    }


def main() -> None:
    args = parse_args()
    if not torch.cuda.is_available():
        raise RuntimeError("shared-readout trajectory requires CUDA")
    if args.output.exists():
        raise FileExistsError(f"refusing to overwrite existing output: {args.output}")
    if min(args.num_images, args.batch_size, args.bootstrap_resamples) < 1:
        raise ValueError("image, batch, and bootstrap counts must be positive")

    from torch.utils.data import DataLoader
    from transformers import Siglip2VisionModel

    from vlm.models.image_processing_raw import prepare_siglip2_naflex_batch

    device = torch.device("cuda")
    dataset = ImageNetValDataset(args.imagenet_root, args.num_images)
    loader = DataLoader(
        dataset,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.workers,
        pin_memory=True,
        persistent_workers=args.workers > 0,
    )
    student, manifest, checkpoint = load_student(args.run_dir, args.step, device)
    if manifest.get("teacher_kind") != "siglip2":
        raise ValueError("shared-readout trajectory currently requires a SigLIP2 teacher")
    teacher = (
        Siglip2VisionModel.from_pretrained(
            manifest["teacher_name"], revision=manifest.get("teacher_revision")
        )
        .to(device)
        .eval()
        .requires_grad_(False)
    )
    layers = len(student.model.layers)
    metric_names = (
        "token_cosine",
        "pooled_cosine",
        "centered_token_cosine",
        "relative_rmse",
        "prediction_to_final_cosine",
    )
    values: list[dict[str, list[float]]] = [
        {metric: [] for metric in metric_names} for _ in range(layers + 1)
    ]
    replay: dict[str, float | bool] | None = None

    with torch.inference_mode():
        for batch_index, images in enumerate(loader):
            shared = prepare_siglip2_naflex_batch(
                images.mul(255).round().to(torch.uint8), int(manifest["max_num_patches"])
            )
            shared = {key: value.to(device, non_blocking=True) for key, value in shared.items()}
            mask = shared["pixel_attention_mask"]
            with torch.autocast("cuda", dtype=torch.bfloat16):
                teacher_target = teacher(
                    pixel_values=shared["teacher_patches"],
                    pixel_attention_mask=mask,
                    spatial_shapes=shared["spatial_shapes"],
                ).last_hidden_state
                encoded = student._encode(
                    shared["pixel_patches"],
                    shared["mrope_coords"],
                    mask,
                    return_intermediates=True,
                )
                if not isinstance(encoded, tuple):
                    raise RuntimeError("student did not return intermediate states")
                final_hidden, intermediate_states = encoded
                if len(intermediate_states) != layers:
                    raise RuntimeError("student intermediate count does not match its depth")
                patch_hidden = student.patch_projection(shared["pixel_patches"])
                hidden_states = (patch_hidden, *intermediate_states)
                predictions = tuple(
                    student.distill_projection(
                        final_hidden if depth == layers else student.model.norm(hidden)
                    ).masked_fill(~mask[..., None], 0)
                    for depth, hidden in enumerate(hidden_states)
                )
                native_final_prediction = student.distill_projection(final_hidden).masked_fill(
                    ~mask[..., None], 0
                )
            final_prediction = predictions[-1].float()
            if replay is None:
                difference = (final_prediction - native_final_prediction.float()).abs()
                replay = {
                    "allclose": bool(
                        torch.allclose(
                            final_prediction,
                            native_final_prediction.float(),
                            atol=1.0e-5,
                            rtol=1.0e-5,
                        )
                    ),
                    "max_absolute_error": float(difference.max()),
                    "mean_absolute_error": float(difference.mean()),
                }
                if not replay["allclose"]:
                    raise RuntimeError(f"final readout replay failed: {replay}")
            for depth, prediction in enumerate(predictions):
                metrics = per_image_metrics(prediction, teacher_target, mask)
                prediction_to_final = F.cosine_similarity(
                    prediction.float(), final_prediction, dim=-1
                )
                counts = mask.sum(1).clamp_min(1)
                metrics["prediction_to_final_cosine"] = (prediction_to_final * mask).sum(1) / counts
                for metric in metric_names:
                    values[depth][metric].extend(metrics[metric].float().cpu().tolist())
            print(f"batch {batch_index + 1}/{len(loader)}", flush=True)

    trajectory: list[dict[str, Any]] = []
    for depth, depth_values in enumerate(values):
        trajectory.append(
            {
                "depth": depth,
                "state": "patch_projection" if depth == 0 else f"post_block_{depth}",
                "metrics": {
                    metric: bootstrap(metric_values, args.bootstrap_resamples, args.bootstrap_seed)
                    for metric, metric_values in depth_values.items()
                },
            }
        )
    result = {
        "protocol": {
            "checkpoint": str(checkpoint.resolve()),
            "images": args.num_images,
            "image_selection": "evenly spaced indices over official ImageNet val order",
            "geometry": "shared SigLIP2 NaFlex preprocessing and valid-patch mask",
            "student_states": "patch projection and post-block 1..28",
            "readout": (
                "one frozen checkpointed final model.norm + distill_projection at every depth; "
                "no fitted layerwise heads"
            ),
            "target": "same frozen SigLIP2 final last_hidden_state at every depth",
            "uncertainty": "paired image bootstrap 95% interval; not a seed interval",
            "replay_validation": replay,
        },
        "manifest": {
            "arm": manifest.get("arm"),
            "teacher": manifest.get("teacher_name"),
            "teacher_revision": manifest.get("teacher_revision"),
            "student_layers": layers,
            "stage1_layerwise_weight": (manifest.get("layerwise_distillation") or {}).get(
                "weight", 0.0
            ),
        },
        "trajectory": trajectory,
        "max_cuda_memory_gb": torch.cuda.max_memory_allocated() / 2**30,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    temporary = args.output.with_suffix(args.output.suffix + ".tmp")
    temporary.write_text(json.dumps(result, indent=2) + "\n")
    temporary.replace(args.output)
    print(args.output.resolve())


if __name__ == "__main__":
    main()
