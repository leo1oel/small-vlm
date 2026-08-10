"""Backfill fixed-image Stage-1 feature probes from saved checkpoints."""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
import wandb
from PIL import Image
from safetensors.torch import load_file

from vlm.models.vision_distill_student import (
    VisionDistillStudent,
    load_vision_distill_checkpoint,
)
from vlm.models.visual_distill import VisualDistillTeacher
from vlm.train.vision_distill_trainer import render_feature_visualizations


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--probe-glob", required=True)
    parser.add_argument("--wandb-project", default="small-vlm")
    parser.add_argument("--wandb-run-id", required=True)
    parser.add_argument("--min-step", type=int, default=300)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    checkpoints = []
    for path in args.run_dir.glob("checkpoint-*"):
        match = re.fullmatch(r"checkpoint-(\d+)", path.name)
        if match and int(match.group(1)) >= args.min_step:
            checkpoints.append((int(match.group(1)), path))
    checkpoints.sort()
    if not checkpoints:
        raise RuntimeError("no checkpoints to backfill")

    image_paths = sorted(Path().glob(args.probe_glob) if not args.probe_glob.startswith("/") else [])
    if args.probe_glob.startswith("/"):
        import glob

        image_paths = [Path(path) for path in sorted(glob.glob(args.probe_glob))]
    if not image_paths:
        raise RuntimeError("no fixed probe images found")
    images = torch.stack(
        [
            torch.from_numpy(np.asarray(Image.open(path).convert("RGB"), dtype=np.float32).copy())
            .permute(2, 0, 1)
            .div(255.0)
            for path in image_paths
        ]
    )
    if images.shape[1:] != (3, 224, 224):
        raise ValueError(f"probe images must be 224x224, got {tuple(images.shape)}")
    pixels = images.permute(0, 2, 3, 1)
    patches = pixels.reshape(-1, 14, 16, 14, 16, 3).permute(0, 1, 3, 2, 4, 5)
    patches = patches.reshape(-1, 196, 768)
    xy = torch.stack((torch.arange(196) % 14, torch.arange(196) // 14), dim=-1)
    xy = xy.unsqueeze(0).expand(len(images), -1, -1)

    manifest = json.loads((checkpoints[0][1] / "vision_distill_config.json").read_text())
    teacher = VisualDistillTeacher(
        kind=manifest["teacher_kind"],
        name=manifest["teacher_name"],
        out_size=manifest["teacher_out_size"],
        output_layer=manifest["teacher_output_layer"],
    )
    device = torch.device("cuda")
    teacher.align_to(device, torch.bfloat16)
    with torch.inference_mode():
        target = teacher.encode(images.to(device))["grid"].flatten(1, 2).float().cpu()
    flattened = target.flatten(0, 1)
    center = flattened.mean(0)
    _, _, vh = torch.linalg.svd(flattened - center, full_matrices=False)
    basis = vh[:3].T.contiguous()
    scale = ((flattened - center) @ basis).std(0).clamp_min(1.0e-6)

    model = VisionDistillStudent.from_qwen_pretrained(
        manifest["source"],
        teacher_dim=manifest["teacher_dim"],
        num_source_layers=manifest["num_source_layers"],
        amplitude_weight=manifest["amplitude_weight"],
        direction_weight=manifest["direction_weight"],
        smooth_l1_beta=manifest["smooth_l1_beta"],
        attn_implementation=manifest["attention"],
    ).to(device=device, dtype=torch.bfloat16)
    model.eval()

    run = wandb.init(project=args.wandb_project, id=args.wandb_run_id, resume="must")
    wandb.define_metric("feature_probe/trainer_step")
    wandb.define_metric("feature_probe/*", step_metric="feature_probe/trainer_step")
    try:
        for step, checkpoint in checkpoints:
            load_vision_distill_checkpoint(model, load_file(checkpoint / "model.safetensors"))
            with torch.inference_mode():
                student = model(
                    pixel_patches=patches.to(device=device, dtype=torch.bfloat16),
                    image_position_ids=xy.to(device),
                    teacher_targets=target.to(device=device, dtype=torch.bfloat16),
                ).hidden_states.float().cpu()
            rendered = render_feature_visualizations(
                student, target, images, center, basis, scale
            )
            pooled_student = F.normalize(student.mean(1), dim=-1)
            pooled_teacher = F.normalize(target.mean(1), dim=-1)
            retrieval = pooled_student @ pooled_teacher.T
            retrieval_rgb = (
                torch.stack(
                    ((retrieval + 1) / 2, torch.zeros_like(retrieval), (1 - retrieval) / 2),
                    dim=-1,
                )
                .repeat_interleave(32, 0)
                .repeat_interleave(32, 1)
                .mul(255)
                .to(torch.uint8)
            )

            def logged_images(key: str, caption: str) -> list[wandb.Image]:
                return [
                    wandb.Image(array.numpy(), caption=f"probe {i}: {caption}, step {step}")
                    for i, array in enumerate(rendered[key])
                ]

            wandb.log(
                {
                    "feature_probe/trainer_step": step,
                    "feature_probe/input": logged_images("input", "fixed input"),
                    "feature_probe/student_shared_pca": logged_images(
                        "student_rgb", "student, teacher PCA frame"
                    ),
                    "feature_probe/teacher_shared_pca": logged_images(
                        "teacher_rgb", "frozen teacher PCA frame"
                    ),
                    "feature_probe/patch_cosine": logged_images("patch_cosine", "patch cosine"),
                    "feature_probe/norm_log_ratio": logged_images(
                        "norm_log_ratio", "student/teacher norm"
                    ),
                    "feature_probe/relative_error": logged_images(
                        "relative_error", "relative error"
                    ),
                    "feature_probe/retrieval_matrix": wandb.Image(retrieval_rgb.numpy()),
                    "feature_probe/token_cosine_mean": float(rendered["cosine_values"].mean()),
                    "feature_probe/token_cosine_min": float(rendered["cosine_values"].min()),
                    "feature_probe/relative_error_mean": float(
                        rendered["relative_error_values"].mean()
                    ),
                    "feature_probe/pooled_cosine": float(
                        (pooled_student * pooled_teacher).sum(-1).mean()
                    ),
                    "feature_probe/retrieval_top1": float(
                        (retrieval.argmax(-1) == torch.arange(len(retrieval))).float().mean()
                    ),
                    "feature_probe/student_histogram": wandb.Histogram(student.numpy()),
                    "feature_probe/teacher_histogram": wandb.Histogram(target.numpy()),
                }
            )
            print(f"backfilled feature probe at trainer step {step}", flush=True)
    finally:
        run.finish()


if __name__ == "__main__":
    main()
