"""Quick full-ImageNet one-epoch AIM-style attentive intermediate metric.

This is intentionally a fast representation diagnostic, not a standard published
benchmark or a reproduction of Penguin-VL's evaluation protocol.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import time
from pathlib import Path

import torch

CLIP_MEAN = (0.48145466, 0.4578275, 0.40821073)
CLIP_STD = (0.26862954, 0.26130258, 0.27577711)


def imagenet_layout(
    root: Path,
    train_per_class: int | None = None,
    seed: int = 0,
    *,
    expected_classes: int = 1000,
    expected_train: int | None = 1_281_167,
    expected_val: int = 50_000,
):
    """Read the official CLS-LOC layout (compatibility args must request full data)."""
    if train_per_class not in (None, 0):
        raise ValueError("standard attentive probing requires the full ImageNet train split")
    train_root = root / "ILSVRC" / "Data" / "CLS-LOC" / "train"
    val_root = root / "ILSVRC" / "Data" / "CLS-LOC" / "val"
    synsets = sorted(p.name for p in train_root.iterdir() if p.is_dir())
    if len(synsets) != expected_classes:
        raise ValueError(f"expected exactly {expected_classes} train synsets, found {len(synsets)}")
    label_of = {name: i for i, name in enumerate(synsets)}
    train = [(p, label_of[s]) for s in synsets for p in sorted((train_root / s).glob("*.JPEG"))]
    if expected_train is not None and len(train) != expected_train:
        raise ValueError(f"expected exactly {expected_train} train images, found {len(train)}")
    if {label for _, label in train} != set(range(expected_classes)):
        raise ValueError("every train synset must contain a JPEG")
    val = []
    with (root / "LOC_val_solution.csv").open(newline="") as handle:
        reader = csv.DictReader(handle)
        if not reader.fieldnames or not {"ImageId", "PredictionString"} <= set(reader.fieldnames):
            raise ValueError("validation CSV needs ImageId and PredictionString columns")
        for row in reader:
            synset = row["PredictionString"].split()[0]
            if synset not in label_of:
                raise ValueError(f"unknown validation synset: {synset}")
            path = val_root / f"{row['ImageId'].removesuffix('.JPEG')}.JPEG"
            if not path.is_file():
                raise FileNotFoundError(path)
            val.append((path, label_of[synset]))
    if len(val) != expected_val:
        raise ValueError(f"expected exactly {expected_val} validation rows, found {len(val)}")
    return train, val, synsets


def build_transform(train: bool):
    """DINOv3 ImageNet transforms, producing unnormalized float RGB."""
    from torchvision.transforms import InterpolationMode, v2

    common = [v2.ToImage(), v2.ToDtype(__import__("torch").float32, scale=True)]
    if train:
        return v2.Compose(
            [
                v2.RandomResizedCrop(224, interpolation=InterpolationMode.BICUBIC),
                v2.RandomHorizontalFlip(0.5),
                *common,
            ]
        )
    return v2.Compose(
        [v2.Resize(256, interpolation=InterpolationMode.BICUBIC), v2.CenterCrop(224), *common]
    )


class ImageNetDataset:
    def __init__(self, samples, transform):
        self.samples, self.transform = samples, transform

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, index):
        from PIL import Image

        path, label = self.samples[index]
        with Image.open(path) as image:
            return self.transform(image.convert("RGB")), label


def pixels_to_patches(images):
    """Convert the same augmented image batch to native16's 196 RGB patches."""
    return images.reshape(-1, 3, 14, 16, 14, 16).permute(0, 2, 4, 3, 5, 1).reshape(-1, 196, 768)


def teacher_representations(model, images):
    """Return the exact pre-post-LN patch-token Stage-1 target (196x768)."""

    mean = images.new_tensor(CLIP_MEAN).view(1, 3, 1, 1)
    std = images.new_tensor(CLIP_STD).view(1, 3, 1, 1)
    outputs = model.vision_model(pixel_values=(images - mean) / std, return_dict=True)
    return outputs.last_hidden_state[:, 1:, :]


class AttentionPoolingClassifier(torch.nn.Module):
    """Apple AIMv1 AttentionPoolingClassifier, without extra projections/MLPs."""

    def __init__(self, dimension: int = 768, classes: int = 1000, heads: int = 12):
        super().__init__()
        if dimension % heads:
            raise ValueError("dimension must be divisible by the number of attention heads")
        self.heads = heads
        self.norm = torch.nn.BatchNorm1d(dimension, eps=1e-6, affine=False)
        self.query = torch.nn.Parameter(torch.empty(1, 1, dimension))
        self.k = torch.nn.Linear(dimension, dimension, bias=False)
        self.v = torch.nn.Linear(dimension, dimension, bias=False)
        self.classifier = torch.nn.Linear(dimension, classes, bias=False)
        torch.nn.init.normal_(self.query, std=0.02)

    def forward(self, tokens):
        import torch.nn.functional as F

        tokens = self.norm(tokens.float().transpose(1, 2)).transpose(1, 2)
        batch, length, dimension = tokens.shape
        query = self.query.expand(batch, -1, -1)
        query = query.reshape(batch, 1, self.heads, dimension // self.heads).transpose(1, 2)
        key = (
            self.k(tokens)
            .reshape(batch, length, self.heads, dimension // self.heads)
            .transpose(1, 2)
        )
        value = (
            self.v(tokens)
            .reshape(batch, length, self.heads, dimension // self.heads)
            .transpose(1, 2)
        )
        pooled = F.scaled_dot_product_attention(query, key, value)
        return self.classifier(pooled.transpose(1, 2).reshape(batch, dimension))


class AttentiveProbeHeads(torch.nn.Module):
    """The two paired probes in one DDP forward for bucketed synchronization."""

    def __init__(self, representations: tuple[str, ...], seed: int, classes: int = 1000):
        super().__init__()
        self.probes = torch.nn.ModuleDict()
        for representation in representations:
            # Teacher/student probes start identically while retaining independent
            # parameters and BatchNorm running statistics.
            with torch.random.fork_rng():
                torch.manual_seed(seed)
                self.probes[representation] = AttentionPoolingClassifier(classes=classes)

    def forward(self, representations, labels=None):
        import torch.nn.functional as F

        logits = {
            name: self.probes[name](value.detach()) for name, value in representations.items()
        }
        if labels is None:
            return logits
        return sum(F.cross_entropy(candidate, labels) for candidate in logits.values())


def _atomic_save(path: Path, value, torch_format: bool = False):
    temporary = path.with_suffix(path.suffix + ".tmp")
    if torch_format:
        import torch

        torch.save(value, temporary)
    else:
        temporary.write_text(json.dumps(value, indent=2) + "\n")
    temporary.replace(path)


def _distributed():
    import torch
    import torch.distributed as dist

    world = int(os.environ.get("WORLD_SIZE", "1"))
    if world > 1 and not dist.is_initialized():
        dist.init_process_group("nccl")
    rank = dist.get_rank() if world > 1 else 0
    local_rank = int(os.environ.get("LOCAL_RANK", "0"))
    torch.cuda.set_device(local_rank)
    return rank, world, torch.device("cuda", local_rank)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run_dir", type=Path)
    parser.add_argument("--step", type=int, default=1000)
    parser.add_argument("--imagenet-root", type=Path, default=Path("/gpfs/datasets/imagenet"))
    parser.add_argument("--output-dir", type=Path, default=Path("imagenet_attentive_probe"))
    parser.add_argument("--epochs", type=int, default=1)
    parser.add_argument("--epoch-length", type=int, help="optional per-rank batch limit")
    parser.add_argument("--batch-size", type=int, default=512, help="per-rank train batch")
    parser.add_argument("--val-batch-size", type=int, default=512, help="per-rank val batch")
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--weight-decay", type=float, default=0.01)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--wandb-project")
    args = parser.parse_args()

    import torch.distributed as dist
    from safetensors.torch import load_file
    from torch.nn.parallel import DistributedDataParallel
    from torch.utils.data import DataLoader, DistributedSampler
    from transformers import AutoConfig, CLIPVisionModelWithProjection

    from vlm.models.vision_distill_student import (
        VisionDistillStudent,
        load_vision_distill_checkpoint,
    )

    if not torch.cuda.is_available():
        raise RuntimeError("attentive probing requires CUDA")
    rank, world, device = _distributed()
    torch.manual_seed(args.seed + rank)
    checkpoint = args.run_dir / f"checkpoint-{args.step}"
    manifest_path = checkpoint / "vision_distill_config.json"
    weights_path = checkpoint / "model.safetensors"
    if not manifest_path.is_file() or not weights_path.is_file():
        raise FileNotFoundError(f"incomplete checkpoint: {checkpoint}")
    manifest = json.loads(manifest_path.read_text())
    if manifest.get("teacher_kind") != "clip":
        raise ValueError("this benchmark requires the checkpoint manifest's CLIP teacher")

    train_rows, val_rows, synsets = imagenet_layout(args.imagenet_root)
    train_ds = ImageNetDataset(train_rows, build_transform(True))
    val_ds = ImageNetDataset(val_rows, build_transform(False))
    train_sampler = DistributedSampler(train_ds, world, rank, shuffle=True, seed=args.seed)
    val_sampler = DistributedSampler(val_ds, world, rank, shuffle=False, drop_last=False)
    loader_args = dict(
        num_workers=args.workers, pin_memory=True, persistent_workers=args.workers > 0
    )
    train_loader = DataLoader(
        train_ds, args.batch_size, sampler=train_sampler, drop_last=False, **loader_args
    )
    val_loader = DataLoader(
        val_ds, args.val_batch_size, sampler=val_sampler, drop_last=False, **loader_args
    )

    teacher = (
        CLIPVisionModelWithProjection.from_pretrained(manifest["teacher_name"]).to(device).eval()
    )
    config = AutoConfig.from_pretrained(manifest["source"])
    config._attn_implementation = manifest["attention"]
    student = (
        VisionDistillStudent(
            config,
            teacher_dim=manifest["teacher_dim"],
            num_source_layers=manifest["num_source_layers"],
        )
        .to(device)
        .eval()
    )
    load_vision_distill_checkpoint(student, load_file(weights_path))
    for model in (teacher, student):
        for parameter in model.parameters():
            parameter.requires_grad_(False)

    if int(teacher.config.hidden_size) != 768 or int(manifest["teacher_dim"]) != 768:
        raise ValueError("attentive probe requires exact 768-dimensional distillation targets")
    representations = ("teacher_dense", "student_projected")
    raw_heads = AttentiveProbeHeads(representations, args.seed).to(device)
    if world > 1:
        raw_heads = torch.nn.SyncBatchNorm.convert_sync_batchnorm(raw_heads)
    heads = (
        DistributedDataParallel(raw_heads, device_ids=[device.index]) if world > 1 else raw_heads
    )
    global_batch = args.batch_size * world
    probe_parameters = list(raw_heads.parameters())
    optimizer = torch.optim.AdamW(probe_parameters, lr=args.lr, weight_decay=args.weight_decay)
    epoch_length = len(train_loader) if args.epoch_length is None else args.epoch_length
    if epoch_length <= 0 or epoch_length > len(train_loader):
        raise ValueError(f"epoch_length must be in [1, {len(train_loader)}], got {epoch_length}")
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=args.epochs * epoch_length, eta_min=0
    )
    protocol = {
        "name": "quick_full_imagenet_aim_style_attentive_intermediate_metric",
        "architecture": (
            "Apple AIMv1 AttentionPoolingClassifier: non-affine BatchNorm1d(eps=1e-6), "
            "learned query N(0,.02), bias-free K/V, 12-head SDPA, no output projection/MLP, "
            "bias-free 768-to-1000 classifier"
        ),
        "training_recipe": "quick full-ImageNet AIM-style attentive intermediate metric",
        "provenance": (
            "not a standard published benchmark or Penguin-VL reproduction; intended only "
            "as a fast intermediate representation diagnostic"
        ),
        "representations": {
            "teacher_dense": "CLIP final last_hidden_state[:,1:,:], pre-post-LN, 196x768",
            "student_projected": "final Qwen trunk tokens through distill_projection, 196x768",
        },
        "checkpoint": str(checkpoint.resolve()),
        "weights_sha256": hashlib.sha256(weights_path.read_bytes()).hexdigest(),
        "dataset": str(args.imagenet_root.resolve()),
        "train_samples": len(train_rows),
        "val_samples": len(val_rows),
        "classes": len(synsets),
        "epochs": args.epochs,
        "epoch_length": epoch_length,
        "per_rank_batch": args.batch_size,
        "global_batch": global_batch,
        "seed": args.seed,
        "lr": args.lr,
        "weight_decay": args.weight_decay,
        "optimizer": "AdamW over probe parameters only",
        "schedule": "cosine_to_zero",
        "probe_precision": "FP32",
        "backbone_precision": "frozen BF16 autocast under no_grad",
        "distributed_batch_norm": "SyncBatchNorm" if world > 1 else "BatchNorm1d",
        "paired_initialization": "teacher/student probes identically seeded with independent BN",
        "train_transform": "RandomResizedCrop(224,bicubic), RandomHorizontalFlip(.5), float [0,1]",
        "val_transform": "Resize(shorter=256,bicubic), CenterCrop(224), float [0,1]",
        "selection": "none; one probe per representation, reported on official val",
    }
    args.output_dir.mkdir(parents=True, exist_ok=True)
    state_path = args.output_dir / "attentive_state.pt"
    payload = None
    if rank == 0 and state_path.exists():
        payload = torch.load(state_path, map_location="cpu", weights_only=False)
        if payload["protocol"] != protocol:
            raise ValueError("resume checkpoint protocol is incompatible")
    if world > 1:
        objects = [payload]
        dist.broadcast_object_list(objects, src=0)
        payload = objects[0]
    start_epoch = 0
    if payload is not None:
        raw_heads.load_state_dict(payload["heads"])
        optimizer.load_state_dict(payload["optimizer"])
        scheduler.load_state_dict(payload["scheduler"])
        start_epoch = payload["epoch"]

    for epoch in range(start_epoch, args.epochs):
        epoch_started = time.monotonic()
        train_sampler.set_epoch(epoch)
        heads.train()
        for batch_index, (images, labels) in enumerate(train_loader):
            if batch_index == epoch_length:
                break
            images, labels = (
                images.to(device, non_blocking=True),
                labels.to(device, non_blocking=True),
            )
            with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
                teacher_tokens = teacher_representations(teacher, images)
                hidden = student._encode(pixels_to_patches(images), None)
                reps = {
                    "teacher_dense": teacher_tokens,
                    "student_projected": student.distill_projection(hidden),
                }
                if any(value.shape[1:] != (196, 768) for value in reps.values()):
                    shapes = {name: tuple(value.shape) for name, value in reps.items()}
                    raise ValueError(
                        f"unexpected exact distillation representation shapes: {shapes}"
                    )
            optimizer.zero_grad(set_to_none=True)
            loss = heads(reps, labels)
            loss.backward()
            optimizer.step()
            scheduler.step()
        if rank == 0:
            _atomic_save(
                state_path,
                {
                    "protocol": protocol,
                    "epoch": epoch + 1,
                    "heads": raw_heads.state_dict(),
                    "optimizer": optimizer.state_dict(),
                    "scheduler": scheduler.state_dict(),
                },
                True,
            )
            elapsed = time.monotonic() - epoch_started
            print(
                f"attentive_probe epoch {epoch + 1}/{args.epochs} complete "
                f"({epoch_length} steps, {elapsed:.1f}s)",
                flush=True,
            )
        if world > 1:
            dist.barrier()

    heads.eval()
    counts = {name: torch.zeros(3, device=device, dtype=torch.long) for name in representations}
    with torch.inference_mode():
        for images, labels in val_loader:
            images, labels = (
                images.to(device, non_blocking=True),
                labels.to(device, non_blocking=True),
            )
            with torch.autocast("cuda", dtype=torch.bfloat16):
                teacher_tokens = teacher_representations(teacher, images)
                hidden = student._encode(pixels_to_patches(images), None)
                reps = {
                    "teacher_dense": teacher_tokens,
                    "student_projected": student.distill_projection(hidden),
                }
            logits = raw_heads(reps)
            for name, candidate in logits.items():
                counts[name][0] += (candidate.argmax(1) == labels).sum()
                counts[name][1] += (
                    (candidate.topk(5, dim=1).indices == labels[:, None]).any(1).sum()
                )
                counts[name][2] += labels.numel()
    if world > 1:
        for count in counts.values():
            dist.all_reduce(count)
    # DistributedSampler pads val to a multiple of world. ImageNet-50k is divisible
    # by standard world sizes; reject exotic sizes rather than report duplicated rows.
    if 50_000 % world:
        raise ValueError("world size must divide the 50,000-image validation set")
    results = {
        name: {
            "top1": float(count[0] / count[2]),
            "top5": float(count[1] / count[2]),
        }
        for name, count in counts.items()
    }
    if rank == 0:
        output = {"protocol": protocol, "representations": results}
        _atomic_save(args.output_dir / "results.json", output)
        if args.wandb_project:
            import wandb

            run = wandb.init(project=args.wandb_project, name=f"attentive_probe-step{args.step}")
            run.log(
                {
                    "attentive_probe/trainer_step": args.step,
                    **{
                        f"attentive_probe/{name}/top1": row["top1"] for name, row in results.items()
                    },
                }
            )
            run.finish()
        print(json.dumps(output, indent=2))


if __name__ == "__main__":
    main()
