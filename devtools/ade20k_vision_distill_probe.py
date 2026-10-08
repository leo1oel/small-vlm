"""Frozen Stage-1 ADE20K linear segmentation probe at the trained 224 resolution.

This is a deliberately fixed-224 dense diagnostic, not a reproduction of the
DINOv3 512-pixel protocol.  Run with torchrun for distributed training.
"""

from __future__ import annotations

import argparse
import contextlib
import hashlib
import json
import math
import os
import random
import time
from pathlib import Path

import torch
from PIL import Image, ImageOps
from torch import nn

ADE_CLASSES = 150
IMAGE_SIZE = 224
PATCH_GRID = 14
DEFAULT_ROOT = Path("/gpfs/scrubbed/jiawei/datasets/ADE20K/ADEChallengeData2016")
CLIP_MEAN = (0.48145466, 0.4578275, 0.40821073)
CLIP_STD = (0.26862954, 0.26130258, 0.27577711)


def pixels_to_patches(images: torch.Tensor) -> torch.Tensor:
    """Convert BCHW images to row-major native16 RGB-last patches."""
    if images.ndim != 4 or images.shape[1:] != (3, IMAGE_SIZE, IMAGE_SIZE):
        raise ValueError(f"images must be (B,3,224,224), got {tuple(images.shape)}")
    return (
        images.reshape(-1, 3, PATCH_GRID, 16, PATCH_GRID, 16)
        .permute(0, 2, 4, 3, 5, 1)
        .reshape(-1, PATCH_GRID * PATCH_GRID, 16 * 16 * 3)
    )


def tokens_to_map(
    tokens: torch.Tensor,
    spatial_shapes: torch.Tensor | None = None,
    valid_mask: torch.Tensor | None = None,
) -> torch.Tensor:
    """Restore row-major patch tokens to a dense map, excluding NaFlex padding."""
    if spatial_shapes is None:
        if tokens.ndim != 3 or tokens.shape[1] != PATCH_GRID * PATCH_GRID:
            raise ValueError(f"tokens must be (B,196,D), got {tuple(tokens.shape)}")
        return tokens.transpose(1, 2).reshape(
            tokens.shape[0], tokens.shape[2], PATCH_GRID, PATCH_GRID
        )
    if spatial_shapes.shape != (tokens.shape[0], 2):
        raise ValueError("spatial_shapes must be (B,2)")
    if not torch.equal(spatial_shapes, spatial_shapes[:1].expand_as(spatial_shapes)):
        raise ValueError("segmentation batches require one shared NaFlex grid")
    height, width = (int(value) for value in spatial_shapes[0])
    if valid_mask is None:
        valid_mask = torch.arange(tokens.shape[1], device=tokens.device)[None] < height * width
        valid_mask = valid_mask.expand(tokens.shape[0], -1)
    maps = [
        row[mask].transpose(0, 1).reshape(tokens.shape[2], height, width)
        for row, mask in zip(tokens, valid_mask, strict=True)
    ]
    return torch.stack(maps)


def clip_teacher_features(model: nn.Module, images: torch.Tensor) -> torch.Tensor:
    """Return the exact pre-post-LN CLIP patch targets used for distillation."""
    mean = images.new_tensor(CLIP_MEAN).view(1, 3, 1, 1)
    std = images.new_tensor(CLIP_STD).view(1, 3, 1, 1)
    outputs = model.vision_model(pixel_values=(images - mean) / std, return_dict=True)
    return outputs.last_hidden_state[:, 1:, :]


def convert_ade_labels(mask: torch.Tensor) -> torch.Tensor:
    """Map ADE's background=0 to 255 and semantic IDs 1..150 to 0..149."""
    values = torch.unique(mask)
    if values.numel() and (int(values.min()) < 0 or int(values.max()) > ADE_CLASSES):
        raise ValueError(f"ADE mask values must be in [0,{ADE_CLASSES}], got {values.tolist()}")
    result = mask.to(torch.long) - 1
    result[mask == 0] = 255
    return result


def ade_layout(root: Path, *, validate_counts: bool = True):
    """Read the extracted ADEChallengeData2016 image/annotation pairs."""
    expected = {"training": 20_210, "validation": 2_000}
    result = {}
    for split in expected:
        images = sorted((root / "images" / split).glob("*.jpg"))
        annotations = root / "annotations" / split
        rows = [(path, annotations / f"{path.stem}.png") for path in images]
        missing = [mask for _, mask in rows if not mask.is_file()]
        if missing:
            raise FileNotFoundError(f"missing ADE annotation: {missing[0]}")
        if validate_counts and len(rows) != expected[split]:
            raise ValueError(
                f"expected exactly {expected[split]:,} {split} images, found {len(rows):,}"
            )
        # Also reject orphan masks; matching counts alone can hide mismatched stems.
        masks = list(annotations.glob("*.png"))
        if len(masks) != len(rows):
            raise ValueError(f"{split} has {len(rows)} images but {len(masks)} annotations")
        result[split] = rows
    return result["training"], result["validation"]


def train_geometry(
    image: Image.Image,
    mask: Image.Image,
    rng: random.Random | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Apply synchronized random scale, 224 crop, and horizontal flip."""
    from torchvision.transforms import functional as TF

    rng = rng or random
    scale = rng.uniform(0.5, 2.0)
    size = (max(1, round(image.height * scale)), max(1, round(image.width * scale)))
    image = TF.resize(image, size, interpolation=TF.InterpolationMode.BICUBIC)
    mask = TF.resize(mask, size, interpolation=TF.InterpolationMode.NEAREST)
    pad_w, pad_h = max(0, IMAGE_SIZE - image.width), max(0, IMAGE_SIZE - image.height)
    if pad_w or pad_h:
        image = ImageOps.expand(image, (0, 0, pad_w, pad_h), fill=0)
        mask = ImageOps.expand(mask, (0, 0, pad_w, pad_h), fill=0)
    left = rng.randint(0, image.width - IMAGE_SIZE)
    top = rng.randint(0, image.height - IMAGE_SIZE)
    box = (left, top, left + IMAGE_SIZE, top + IMAGE_SIZE)
    image, mask = image.crop(box), mask.crop(box)
    if rng.random() < 0.5:
        image, mask = ImageOps.mirror(image), ImageOps.mirror(mask)
    return TF.pil_to_tensor(image).float().div_(255), convert_ade_labels(TF.pil_to_tensor(mask)[0])


def validation_geometry(image: Image.Image, mask: Image.Image) -> tuple[torch.Tensor, torch.Tensor]:
    """Aspect-preserving 224 letterbox; padding is ignored during scoring."""
    from torchvision.transforms import functional as TF

    scale = IMAGE_SIZE / max(image.size)
    width, height = max(1, round(image.width * scale)), max(1, round(image.height * scale))
    image = TF.resize(image, (height, width), interpolation=TF.InterpolationMode.BICUBIC)
    mask = TF.resize(mask, (height, width), interpolation=TF.InterpolationMode.NEAREST)
    left, top = (IMAGE_SIZE - width) // 2, (IMAGE_SIZE - height) // 2
    rgb = Image.new("RGB", (IMAGE_SIZE, IMAGE_SIZE))
    labels = Image.new("L", (IMAGE_SIZE, IMAGE_SIZE), 0)
    rgb.paste(image, (left, top))
    labels.paste(mask, (left, top))
    return TF.pil_to_tensor(rgb).float().div_(255), convert_ade_labels(TF.pil_to_tensor(labels)[0])


class ADE20KDataset(torch.utils.data.Dataset):
    def __init__(self, rows, train: bool):
        self.rows, self.train = rows, train

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, index):
        image_path, mask_path = self.rows[index]
        with Image.open(image_path) as source:
            image = source.convert("RGB")
        with Image.open(mask_path) as source:
            mask = source.convert("L")
        if image.size != mask.size:
            raise ValueError(f"image/mask dimensions differ: {image_path}, {mask_path}")
        return train_geometry(image, mask) if self.train else validation_geometry(image, mask)


class LinearSegmentationHead(nn.Module):
    def __init__(self, dimension: int, classes: int = ADE_CLASSES):
        super().__init__()
        self.dropout = nn.Dropout2d(0.1)
        self.norm = nn.SyncBatchNorm(dimension)
        self.classifier = nn.Conv2d(dimension, classes, kernel_size=1)

    def forward(self, features: torch.Tensor, output_size=(IMAGE_SIZE, IMAGE_SIZE)):
        features = self.dropout(features.float())
        logits = self.classifier(self.norm(features))
        return torch.nn.functional.interpolate(
            logits, size=output_size, mode="bilinear", align_corners=False
        )


def confusion_matrix(prediction: torch.Tensor, target: torch.Tensor, classes=ADE_CLASSES):
    valid = target != 255
    if valid.any():
        if target[valid].min() < 0 or target[valid].max() >= classes:
            raise ValueError("target contains an invalid class")
        if prediction[valid].min() < 0 or prediction[valid].max() >= classes:
            raise ValueError("prediction contains an invalid class")
    indices = target[valid].long() * classes + prediction[valid].long()
    return torch.bincount(indices, minlength=classes * classes).reshape(classes, classes)


def segmentation_metrics(matrix: torch.Tensor):
    matrix = matrix.double()
    intersection = matrix.diag()
    union = matrix.sum(0) + matrix.sum(1) - intersection
    present = union > 0
    return {
        "miou": float((intersection[present] / union[present]).mean()) if present.any() else 0.0,
        "pixel_accuracy": float(intersection.sum() / matrix.sum()) if matrix.sum() else 0.0,
        "classes_present": int(present.sum()),
    }


def freeze_backbone(student: nn.Module) -> None:
    student.eval()
    for parameter in student.parameters():
        parameter.requires_grad_(False)


def _atomic_save(path: Path, value, torch_format=False):
    temporary = path.with_suffix(path.suffix + ".tmp")
    if torch_format:
        torch.save(value, temporary)
    else:
        temporary.write_text(json.dumps(value, indent=2) + "\n")
    temporary.replace(path)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run_dir", type=Path)
    parser.add_argument("--step", type=int, default=1000)
    parser.add_argument("--dataset-root", type=Path, default=DEFAULT_ROOT)
    parser.add_argument(
        "--representation",
        choices=("native_hidden", "student_projected", "teacher_dense"),
        default="native_hidden",
    )
    parser.add_argument("--optimizer-steps", type=int, default=20_000)
    parser.add_argument("--batch-size", type=int, default=32, help="per-rank batch")
    parser.add_argument("--gradient-accumulation-steps", type=int, default=1)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--weight-decay", "--wd", type=float, default=0.0)
    parser.add_argument("--warmup-steps", type=int, default=500)
    parser.add_argument("--output-dir", type=Path, default=Path("ade20k_linear_probe"))
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--wandb-project")
    parser.add_argument("--wandb-group")
    parser.add_argument("--wandb-name")
    parser.add_argument("--wandb-job-type")
    parser.add_argument(
        "--benchmark-steps",
        type=int,
        help="time this many real-data train steps and skip validation",
    )
    parser.add_argument(
        "--no-validate-counts",
        action="store_true",
        help="testing only: permit nonstandard split counts",
    )
    args = parser.parse_args()

    import torch.distributed as dist
    from safetensors.torch import load_file
    from torch.nn.parallel import DistributedDataParallel as DDP
    from torch.utils.data import DataLoader, DistributedSampler
    from transformers import AutoConfig

    from vlm.models.image_processing_raw import prepare_siglip2_naflex_batch
    from vlm.models.vision_distill_student import (
        VisionDistillStudent,
        encode_stage1_features,
        load_vision_distill_checkpoint,
        load_vision_distill_vlm_checkpoint,
        stage1_objective_kwargs,
    )

    if not torch.cuda.is_available():
        raise RuntimeError("ADE20K probing requires CUDA")
    world = int(os.environ.get("WORLD_SIZE", "1"))
    if world > 1 and not dist.is_initialized():
        dist.init_process_group("nccl")
    rank = dist.get_rank() if world > 1 else 0
    local_rank = int(os.environ.get("LOCAL_RANK", "0"))
    torch.cuda.set_device(local_rank)
    device = torch.device("cuda", local_rank)
    torch.manual_seed(args.seed + rank)
    random.seed(args.seed + rank)

    checkpoint = args.run_dir / f"checkpoint-{args.step}"
    manifest_path, weights_path = (
        checkpoint / "vision_distill_config.json",
        checkpoint / "model.safetensors",
    )
    integrated_vlm = False
    direct_native_vlm = False
    vlm_config = None
    if not manifest_path.is_file() and (checkpoint / "config.json").is_file():
        vlm_config = json.loads((checkpoint / "config.json").read_text())
        direct_native_vlm = bool(vlm_config.get("visual_distill")) and bool(
            vlm_config.get("native_image_rope")
        )
        if not direct_native_vlm:
            integrated_vlm = True
            transplant_checkpoint = Path(vlm_config["vision_distill_transplant_checkpoint"])
            manifest_path = transplant_checkpoint / "vision_distill_config.json"
    if (not direct_native_vlm and not manifest_path.is_file()) or not weights_path.is_file():
        raise FileNotFoundError(f"incomplete Stage-1 or integrated VLM checkpoint: {checkpoint}")
    manifest = (
        {
            "teacher_kind": vlm_config["visual_distill_teacher_kind"],
            "teacher_name": vlm_config["visual_distill_teacher_name"],
            "teacher_revision": vlm_config.get("visual_distill_teacher_revision"),
            "teacher_dim": int(vlm_config["visual_distill_teacher_dim"]),
            "max_num_patches": 256,
        }
        if direct_native_vlm
        else json.loads(manifest_path.read_text())
    )
    if integrated_vlm:
        assert vlm_config is not None
        expected_manifest_hash = vlm_config.get("vision_distill_transplant_manifest_sha256")
        actual_manifest_hash = hashlib.sha256(manifest_path.read_bytes()).hexdigest()
        if actual_manifest_hash != expected_manifest_hash:
            raise ValueError("integrated VLM provenance does not match its Stage-1 manifest")
    teacher_kind = manifest.get("teacher_kind")
    if teacher_kind not in {"clip", "siglip2"}:
        raise ValueError(f"unsupported segmentation-probe teacher kind: {teacher_kind!r}")
    if direct_native_vlm and args.representation != "native_hidden":
        raise ValueError("a direct native VLM supports only native_hidden")
    if (integrated_vlm or direct_native_vlm) and args.representation == "student_projected":
        raise ValueError("an integrated VLM has no Stage-1 distill_projection; use native_hidden")
    backbone = None
    config = None
    if args.representation == "teacher_dense":
        if teacher_kind == "siglip2":
            from transformers import Siglip2VisionModel

            backbone = Siglip2VisionModel.from_pretrained(
                manifest["teacher_name"], revision=manifest.get("teacher_revision")
            ).to(device)
        else:
            from transformers import CLIPVisionModelWithProjection

            backbone = CLIPVisionModelWithProjection.from_pretrained(
                manifest["teacher_name"], revision=manifest.get("teacher_revision")
            ).to(device)
        dimension = int(backbone.config.hidden_size)
    elif direct_native_vlm:
        from attention_bridge_common import load_direct_native_vlm

        backbone, direct_prompt_ids = load_direct_native_vlm(str(checkpoint), device)
        dimension = int(vlm_config["hidden_size"])
    else:
        config = AutoConfig.from_pretrained(
            manifest["source"], revision=manifest.get("source_revision")
        )
        config._attn_implementation = manifest["attention"]
        standardization = manifest.get("teacher_feature_standardization", {})
        layerwise = manifest.get("layerwise_distillation", {})
        visual_lora = manifest.get("visual_lora") or {}
        backbone = VisionDistillStudent(
            config,
            teacher_dim=manifest["teacher_dim"],
            num_source_layers=manifest["num_source_layers"],
            arm=manifest.get("arm", "A"),
            visual_attention_initialization=manifest.get(
                "visual_attention_initialization", "copy"
            ),
            visual_attention_train_norms=bool(
                manifest.get("visual_attention_train_norms", False)
            ),
            visual_attention_shared_text_q=bool(
                manifest.get("visual_attention_shared_text_q", False)
            ),
            visual_attention_shared_text_k=bool(
                manifest.get("visual_attention_shared_text_k", False)
            ),
            visual_attention_shared_text_o=bool(
                manifest.get("visual_attention_shared_text_o", False)
            ),
            shared_down_projection=bool(
                manifest.get("visual_expert_shared_down_projection", False)
            ),
            write_before_read=bool(manifest.get("visual_expert_write_before_read", False)),
            message_only=bool(manifest.get("visual_expert_message_only", False)),
            # Rebuild the training-only shared projector so strict Stage-1
            # checkpoint loading accepts layerwise runs. VLM transplants omit it.
            layerwise_weight=(0.0 if integrated_vlm else float(layerwise.get("weight", 0.0))),
            layerwise_alignment=(
                "fixed" if integrated_vlm else str(layerwise.get("alignment", "fixed"))
            ),
            lora_rank=int(visual_lora.get("rank", 64)),
            lora_alpha=int(visual_lora.get("alpha", 8)),
            lora_use_rslora=bool(visual_lora.get("use_rslora", True)),
            lora_targets=visual_lora.get("targets"),
            teacher_stats_mode=standardization.get("mode", "none"),
            teacher_stats_momentum=standardization.get("momentum", 0.99),
            teacher_stats_eps=standardization.get("eps", 1e-6),
            **({} if integrated_vlm else stage1_objective_kwargs(manifest)),
        ).to(device)
        if integrated_vlm:
            load_vision_distill_vlm_checkpoint(backbone, checkpoint)
        else:
            load_vision_distill_checkpoint(backbone, load_file(weights_path))
        dimension = (
            int(config.hidden_size)
            if args.representation == "native_hidden"
            else int(manifest["teacher_dim"])
        )
    freeze_backbone(backbone)
    if args.representation in {"student_projected", "teacher_dense"} and dimension != int(
        manifest["teacher_dim"]
    ):
        raise ValueError("probe dimension disagrees with the checkpoint teacher dimension")

    train_rows, val_rows = ade_layout(
        args.dataset_root, validate_counts=not args.no_validate_counts
    )
    train_sampler = DistributedSampler(
        ADE20KDataset(train_rows, True), world, rank, shuffle=True, seed=args.seed
    )
    val_sampler = DistributedSampler(ADE20KDataset(val_rows, False), world, rank, shuffle=False)
    common = dict(num_workers=args.workers, pin_memory=True, persistent_workers=args.workers > 0)
    train_loader = DataLoader(
        train_sampler.dataset, args.batch_size, sampler=train_sampler, drop_last=True, **common
    )
    val_loader = DataLoader(val_sampler.dataset, args.batch_size, sampler=val_sampler, **common)
    if len(val_rows) % world:
        raise ValueError(
            "world size must divide 2,000 validation images (avoids sampler duplicates)"
        )

    raw_head = LinearSegmentationHead(dimension).to(device)
    head = DDP(raw_head, device_ids=[local_rank]) if world > 1 else raw_head
    optimizer = torch.optim.AdamW(raw_head.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    total_steps = args.benchmark_steps or args.optimizer_steps
    if total_steps <= 0 or args.warmup_steps < 0 or args.gradient_accumulation_steps <= 0:
        raise ValueError("steps must be positive and warmup must be nonnegative")
    warmup_steps = min(args.warmup_steps, total_steps - 1)

    def lr_factor(step):
        if step < warmup_steps:
            return (step + 1) / max(1, warmup_steps)
        progress = (step - warmup_steps) / max(1, total_steps - warmup_steps)
        return 0.5 * (1 + math.cos(math.pi * progress))

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_factor)
    weights_sha256 = None
    if args.representation != "teacher_dense" and rank == 0:
        weights_sha256 = hashlib.sha256(weights_path.read_bytes()).hexdigest()
    if world > 1:
        digests = [weights_sha256]
        dist.broadcast_object_list(digests, src=0)
        weights_sha256 = digests[0]
    protocol = {
        "name": "ade20k_frozen_linear_segmentation_manifest_geometry",
        "not_dinov3_512": True,
        "checkpoint": (
            manifest["teacher_name"]
            if args.representation == "teacher_dense"
            else str(checkpoint.resolve())
        ),
        "weights_sha256": weights_sha256,
        "checkpoint_kind": (
            "direct_native_vlm"
            if direct_native_vlm
            else "integrated_caption_vlm"
            if integrated_vlm
            else "stage1_distill"
        ),
        "stage1_manifest": str(manifest_path.resolve()) if not direct_native_vlm else None,
        "representation": args.representation,
        "dimension": dimension,
        "resolution": 224,
        "patch_grid": "manifest geometry (16x16 for square SigLIP2 max256; 14x14 for CLIP)",
        "classes": 150,
        "dataset": str(args.dataset_root.resolve()),
        "split_counts": {"training": len(train_rows), "validation": len(val_rows)},
        "train_geometry": "synchronized random scale [0.5,2.0], pad/crop 224, horizontal flip",
        "validation_geometry": "aspect-preserving letterbox to 224 square; padding ignored; metrics at 224",
        "label_mapping": "ADE 0->ignore 255, 1..150->0..149",
        "head": "Dropout2d(0.1), SyncBatchNorm, 1x1 Conv to 150, bilinear upsample",
        "backbone": "frozen eval, no_grad BF16 autocast",
        "patch_geometry": (
            "SigLIP2ImageProcessor patch16/max256 shared teacher-student grid with padded "
            "rows masked"
            if teacher_kind == "siglip2"
            else "fixed 224 CLIP 14x14"
        ),
        "optimizer": "AdamW head only, linear warmup then cosine",
        "optimizer_steps": total_steps,
        "warmup_steps": warmup_steps,
        "per_rank_batch": args.batch_size,
        "gradient_accumulation_steps": args.gradient_accumulation_steps,
        "global_batch": args.batch_size * world * args.gradient_accumulation_steps,
        "world_size": world,
        "seed": args.seed,
        "lr": args.lr,
        "weight_decay": args.weight_decay,
    }
    args.output_dir.mkdir(parents=True, exist_ok=True)
    state_path = args.output_dir / "probe_state.pt"
    wandb_run = None
    if rank == 0 and args.wandb_project and not args.benchmark_steps:
        import wandb

        wandb_run = wandb.init(
            project=args.wandb_project,
            group=args.wandb_group,
            name=args.wandb_name,
            job_type=args.wandb_job_type or args.representation,
            config=protocol,
        )
        wandb.define_metric("probe/optimizer_step")
        wandb.define_metric("probe/*", step_metric="probe/optimizer_step")
    start_step = 0
    if not args.benchmark_steps and state_path.exists():
        payload = (
            torch.load(state_path, map_location="cpu", weights_only=False) if rank == 0 else None
        )
        if world > 1:
            objects = [payload]
            dist.broadcast_object_list(objects)
            payload = objects[0]
        if payload["protocol"] != protocol:
            raise ValueError("resume state has an incompatible protocol")
        raw_head.load_state_dict(payload["head"])
        optimizer.load_state_dict(payload["optimizer"])
        scheduler.load_state_dict(payload["scheduler"])
        start_step = payload["step"]

    head.train()
    completed_microbatches = start_step * args.gradient_accumulation_steps
    epoch = completed_microbatches // len(train_loader)
    train_sampler.set_epoch(epoch)
    iterator = iter(train_loader)
    for _ in range(completed_microbatches % len(train_loader)):
        next(iterator)
    started = time.monotonic()
    for step in range(start_step, total_steps):
        optimizer.zero_grad(set_to_none=True)
        loss_value = 0.0
        for micro_step in range(args.gradient_accumulation_steps):
            try:
                images, labels = next(iterator)
            except StopIteration:
                epoch += 1
                train_sampler.set_epoch(epoch)
                iterator = iter(train_loader)
                images, labels = next(iterator)
            cpu_images = images
            images, labels = (
                images.to(device, non_blocking=True),
                labels.to(device, non_blocking=True),
            )
            sync_context = (
                head.no_sync()
                if world > 1 and micro_step + 1 < args.gradient_accumulation_steps
                else contextlib.nullcontext()
            )
            with sync_context:
                with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
                    shared = None
                    if teacher_kind == "siglip2":
                        shared = prepare_siglip2_naflex_batch(
                            cpu_images.mul(255).round().to(torch.uint8),
                            int(manifest["max_num_patches"]),
                        )
                        shared = {
                            key: value.to(device, non_blocking=True)
                            for key, value in shared.items()
                        }
                    if args.representation == "teacher_dense" and shared is None:
                        hidden = clip_teacher_features(backbone, images)
                    elif args.representation == "teacher_dense":
                        hidden = backbone(
                            pixel_values=shared["teacher_patches"],
                            pixel_attention_mask=shared["pixel_attention_mask"],
                            spatial_shapes=shared["spatial_shapes"],
                        ).last_hidden_state
                    else:
                        probe_patches = (
                            pixels_to_patches(images) if shared is None else shared["pixel_patches"]
                        )
                        probe_coords = None if shared is None else shared["mrope_coords"]
                        probe_valid = (
                            torch.ones(
                                probe_patches.shape[:2],
                                dtype=torch.bool,
                                device=probe_patches.device,
                            )
                            if shared is None
                            else shared["pixel_attention_mask"]
                        )
                        if direct_native_vlm:
                            from attention_bridge_common import direct_native_vlm_image_rows

                            hidden, probe_valid = direct_native_vlm_image_rows(
                                backbone, direct_prompt_ids, shared
                            )
                        elif args.representation == "student_projected":
                            _, hidden = encode_stage1_features(
                                backbone, probe_patches, probe_coords, probe_valid
                            )
                        else:
                            hidden = backbone._encode(probe_patches, probe_coords, probe_valid)
                feature_map = tokens_to_map(
                    hidden,
                    None if shared is None else shared["spatial_shapes"],
                    None if shared is None else shared["pixel_attention_mask"],
                )
                logits = head(feature_map, labels.shape[-2:])
                loss = torch.nn.functional.cross_entropy(logits, labels, ignore_index=255)
                loss_value += float(loss.detach())
                (loss / args.gradient_accumulation_steps).backward()
        optimizer.step()
        scheduler.step()
        if wandb_run is not None and ((step + 1) % 50 == 0 or step + 1 == total_steps):
            wandb_run.log(
                {
                    "probe/optimizer_step": step + 1,
                    "probe/train_loss_rank0": loss_value / args.gradient_accumulation_steps,
                    "probe/lr": scheduler.get_last_lr()[0],
                }
            )
        if not args.benchmark_steps and rank == 0 and (step + 1) % 500 == 0:
            _atomic_save(
                state_path,
                {
                    "protocol": protocol,
                    "step": step + 1,
                    "head": raw_head.state_dict(),
                    "optimizer": optimizer.state_dict(),
                    "scheduler": scheduler.state_dict(),
                },
                True,
            )
    torch.cuda.synchronize()
    elapsed = time.monotonic() - started
    if args.benchmark_steps:
        samples = args.benchmark_steps * args.batch_size * world * args.gradient_accumulation_steps
        if rank == 0:
            _atomic_save(
                args.output_dir / "benchmark.json",
                {
                    "protocol": protocol,
                    "benchmark": {
                        "steps": args.benchmark_steps,
                        "elapsed_seconds": elapsed,
                        "samples_per_second": samples / elapsed,
                        "final_miou": None,
                    },
                },
            )
        return
    if rank == 0:
        _atomic_save(
            state_path,
            {
                "protocol": protocol,
                "step": total_steps,
                "head": raw_head.state_dict(),
                "optimizer": optimizer.state_dict(),
                "scheduler": scheduler.state_dict(),
            },
            True,
        )
    if world > 1:
        dist.barrier()

    head.eval()
    # NCCL int64 and float64 SUM have both produced corrupted counts on H200s
    # after long DDP probe training. Float32 reduction is stable here; its small
    # rounding error at ADE's pixel counts cannot materially affect the metrics.
    matrix = torch.zeros((ADE_CLASSES, ADE_CLASSES), dtype=torch.float32, device=device)
    with torch.inference_mode():
        for images, labels in val_loader:
            cpu_images = images
            images, labels = (
                images.to(device, non_blocking=True),
                labels.to(device, non_blocking=True),
            )
            with torch.autocast("cuda", dtype=torch.bfloat16):
                shared = None
                if teacher_kind == "siglip2":
                    shared = prepare_siglip2_naflex_batch(
                        cpu_images.mul(255).round().to(torch.uint8),
                        int(manifest["max_num_patches"]),
                    )
                    shared = {
                        key: value.to(device, non_blocking=True) for key, value in shared.items()
                    }
                if args.representation == "teacher_dense" and shared is None:
                    hidden = clip_teacher_features(backbone, images)
                elif args.representation == "teacher_dense":
                    hidden = backbone(
                        pixel_values=shared["teacher_patches"],
                        pixel_attention_mask=shared["pixel_attention_mask"],
                        spatial_shapes=shared["spatial_shapes"],
                    ).last_hidden_state
                else:
                    probe_patches = (
                        pixels_to_patches(images) if shared is None else shared["pixel_patches"]
                    )
                    probe_coords = None if shared is None else shared["mrope_coords"]
                    probe_valid = (
                        torch.ones(
                            probe_patches.shape[:2], dtype=torch.bool, device=probe_patches.device
                        )
                        if shared is None
                        else shared["pixel_attention_mask"]
                    )
                    if direct_native_vlm:
                        from attention_bridge_common import direct_native_vlm_image_rows

                        hidden, probe_valid = direct_native_vlm_image_rows(
                            backbone, direct_prompt_ids, shared
                        )
                    elif args.representation == "student_projected":
                        _, hidden = encode_stage1_features(
                            backbone, probe_patches, probe_coords, probe_valid
                        )
                    else:
                        hidden = backbone._encode(probe_patches, probe_coords, probe_valid)
            feature_map = tokens_to_map(
                hidden,
                None if shared is None else shared["spatial_shapes"],
                None if shared is None else shared["pixel_attention_mask"],
            )
            prediction = raw_head(feature_map, labels.shape[-2:]).argmax(1)
            matrix += confusion_matrix(prediction, labels).to(matrix.dtype)
    if world > 1:
        dist.all_reduce(matrix)
    if not torch.isfinite(matrix).all() or (matrix < 0).any():
        raise RuntimeError("distributed confusion matrix contains invalid counts")
    intersection = matrix.diag()
    union = matrix.sum(0) + matrix.sum(1) - intersection
    if (intersection > union + 1).any() or int((union > 0).sum()) != ADE_CLASSES:
        raise RuntimeError("distributed confusion matrix violates ADE metric invariants")
    if rank == 0:
        results = {"protocol": protocol, "metrics": segmentation_metrics(matrix)}
        _atomic_save(args.output_dir / "results.json", results)
        if wandb_run is not None:
            wandb_run.log(
                {
                    "probe/optimizer_step": total_steps,
                    "probe/miou": results["metrics"]["miou"],
                    "probe/pixel_accuracy": results["metrics"]["pixel_accuracy"],
                    "probe/classes_present": results["metrics"]["classes_present"],
                }
            )
            wandb_run.finish()
        print(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
