"""Estimate fixed per-channel CLIP patch-feature statistics on the Stage-1 stream."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import time
from pathlib import Path

import torch


def moments_from_sums(total: torch.Tensor, square_total: torch.Tensor, count: int):
    """Return population mean/std from float64 sufficient statistics."""
    if count <= 0:
        raise ValueError("count must be positive")
    mean = total / count
    variance = (square_total / count - mean.square()).clamp_min(0.0)
    return mean, variance.sqrt()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--wds-path", default="data/yiming/Honey-Data-1M/train-wds/")
    parser.add_argument("--imagenet-root", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--num-images", type=int, default=100_000)
    parser.add_argument("--source-batch-size", type=int, default=128)
    parser.add_argument("--teacher-batch-size", type=int, default=256)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--shuffle-buffer-size", type=int, default=1_000)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--teacher-name", default="openai/clip-vit-base-patch16")
    args = parser.parse_args()
    if args.num_images <= 0 or args.teacher_batch_size <= 0:
        parser.error("num-images and teacher-batch-size must be positive")

    import torch.distributed as dist

    from vlm.config.config_schema import DatasetConfig
    from vlm.data.data_arguments import DataArguments
    from vlm.data.energon_dataset import build_energon_train_loader
    from vlm.data.imagenet_distill import ImageNetVisionDistillDataset
    from vlm.models.visual_distill import VisualDistillTeacher

    world = int(os.environ.get("WORLD_SIZE", "1"))
    if world > 1:
        dist.init_process_group("nccl")
    rank = dist.get_rank() if dist.is_initialized() else 0
    local_rank = int(os.environ.get("LOCAL_RANK", "0"))
    torch.cuda.set_device(local_rank)
    device = torch.device("cuda", local_rank)
    torch.manual_seed(args.seed + rank)

    if args.imagenet_root is None:
        dataset = DatasetConfig(
            name="honey-teacher-stats",
            type="energon",
            folders=None,
            wds_path=args.wds_path,
            conversation_kind="auto",
            task="vision_distill",
            shuffle_buffer_size=args.shuffle_buffer_size,
            max_samples_per_sequence=100,
            num_workers=args.workers,
            length_buckets=None,
            batch_token_budget=None,
        )
        loader = build_energon_train_loader(
            dataset,
            processor=None,
            data_args=DataArguments(),
            batch_size=args.source_batch_size,
        )
    else:
        from torch.utils.data import DataLoader, Subset

        dataset = ImageNetVisionDistillDataset(args.imagenet_root)
        selected = list(range(rank, min(args.num_images, len(dataset)), world))
        loader = DataLoader(
            Subset(dataset, selected),
            batch_size=args.source_batch_size,
            num_workers=args.workers,
            pin_memory=True,
        )
    teacher = VisualDistillTeacher("clip", args.teacher_name, out_size=224, output_layer=-1)
    teacher.align_to(device, torch.bfloat16)

    # Assign an exact global image quota without requiring equal divisibility.
    local_target = args.num_images // world + int(rank < args.num_images % world)
    total = torch.zeros(teacher.feature_dim, dtype=torch.float64, device=device)
    square_total = torch.zeros_like(total)
    images_seen = 0
    started = time.monotonic()
    for batch in loader:
        images = batch["teacher_images"][: local_target - images_seen]
        if images.numel() == 0:
            break
        images = images.to(device, non_blocking=True)
        for chunk in images.split(args.teacher_batch_size):
            features = teacher.encode(chunk)["grid"].flatten(0, 2).double()
            total += features.sum(0)
            square_total += features.square().sum(0)
        images_seen += images.shape[0]
        if images_seen >= local_target:
            break

    token_count = torch.tensor(images_seen * 196, dtype=torch.int64, device=device)
    image_count = torch.tensor(images_seen, dtype=torch.int64, device=device)
    if dist.is_initialized():
        for value in (total, square_total, token_count, image_count):
            dist.all_reduce(value)
    if int(image_count.item()) != args.num_images:
        raise RuntimeError(f"expected {args.num_images} images, got {int(image_count.item())}")

    mean, std = moments_from_sums(total, square_total, int(token_count.item()))
    if rank == 0:
        protocol = {
            "teacher_kind": "clip",
            "teacher_name": args.teacher_name,
            "teacher_output_layer": -1,
            "teacher_out_size": 224,
            "drop_cls": True,
            "patch_grid": [14, 14],
            "preprocessing": "RGB center-square crop; bicubic 224; raw [0,1]; CLIP normalization in teacher",
            "dataset": str(args.imagenet_root) if args.imagenet_root else args.wds_path,
            "seed": args.seed,
            "num_images": int(image_count.item()),
            "token_count": int(token_count.item()),
            "feature_dim": teacher.feature_dim,
        }
        protocol_json = json.dumps(protocol, sort_keys=True, separators=(",", ":"))
        result = {
            "mean": mean.float().cpu(),
            "std": std.float().cpu(),
            "metadata": protocol,
            "protocol_sha256": hashlib.sha256(protocol_json.encode()).hexdigest(),
        }
        args.output.parent.mkdir(parents=True, exist_ok=True)
        temporary = args.output.with_suffix(args.output.suffix + ".tmp")
        torch.save(result, temporary)
        temporary.replace(args.output)
        elapsed = time.monotonic() - started
        print(
            json.dumps(
                {
                    **protocol,
                    "output": str(args.output),
                    "elapsed_seconds": elapsed,
                    "mean_min": float(mean.min()),
                    "mean_max": float(mean.max()),
                    "std_min": float(std.min()),
                    "std_median": float(std.median()),
                    "std_max": float(std.max()),
                },
                indent=2,
            ),
            flush=True,
        )
    if dist.is_initialized():
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
