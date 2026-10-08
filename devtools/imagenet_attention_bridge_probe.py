"""ImageNet probes at three points of the Text->Image attention bridge.

For a fixed plain-caption prefix (``<image>A photo of``), one probe is trained at
selected Qwen layers on each representation:

* ``value_available``: mean Image V, concatenated across heads and passed through
  the checkpoint's W_O.  This asks whether visual class information exists in
  the value channel before the current Text query selects anything.
* ``image_message``: the exact W_O sum of the current Text query's attention over
  Image V, retaining the real softmax denominator and scale.  This asks whether
  the trained Q/K reader transfers class information.
* ``text_hidden``: that Text position after the complete decoder layer.  This asks
  whether transferred information survives residual and Text FFN processing.

The frozen VLM and fixed text are never changed; only non-affine-BN + linear
ImageNet classifiers train.  This is a readout diagnostic, not VLM training.
"""

from __future__ import annotations

import argparse
import contextlib
import hashlib
import json
import math
import os
import time
from pathlib import Path
from typing import Any

import torch
from attention_bridge_common import (
    AttentionBridgeCapture,
    prepare_backbone_batch,
    run_prepared_backbone,
)
from imagenet_vision_distill_probe import (
    AttentionPoolingClassifier,
    ImageNetDataset,
    build_transform,
    imagenet_layout,
)
from torch import Tensor

from vlm.data.dataset import tokenizer_multimodal_token
from vlm.inference.eval import _data_args_from_config, load_model
from vlm.models.image_processing_raw import prepare_siglip2_naflex_batch

FIXED_PREFIX = "A photo of"
PROBE_LAYERS = tuple(range(1, 29))
REPRESENTATION_KINDS = ("value_tokens", "value_available", "image_message", "text_hidden")


class BridgeProbeHeads(torch.nn.Module):
    def __init__(
        self, representations: tuple[str, ...], dimension: int, classes: int, seed: int
    ) -> None:
        super().__init__()
        self.probes = torch.nn.ModuleDict()
        for name in representations:
            with torch.random.fork_rng():
                torch.manual_seed(seed)
                if name.startswith("value_tokens_"):
                    self.probes[name] = AttentionPoolingClassifier(
                        dimension=dimension, classes=classes, heads=dimension // 64
                    )
                else:
                    self.probes[name] = torch.nn.Sequential(
                        torch.nn.BatchNorm1d(dimension, eps=1.0e-6, affine=False),
                        torch.nn.Linear(dimension, classes, bias=False),
                    )

    def forward(
        self,
        representations: dict[str, Tensor],
        labels: Tensor | None = None,
        masks: dict[str, Tensor] | None = None,
    ) -> dict[str, Tensor] | Tensor:
        import torch.nn.functional as F

        masks = masks or {}
        logits = {}
        for name, value in representations.items():
            probe = self.probes[name]
            if name.startswith("value_tokens_"):
                logits[name] = probe(value.detach().float(), masks[name])
            else:
                logits[name] = probe(value.detach().float())
        if labels is None:
            return logits
        return sum(F.cross_entropy(candidate, labels) for candidate in logits.values())


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--imagenet-root", type=Path, default=Path("/gpfs/datasets/imagenet"))
    parser.add_argument("--epochs", type=int, default=1)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--val-batch-size", type=int, default=64)
    parser.add_argument("--gradient-accumulation-steps", type=int, default=8)
    parser.add_argument("--lr", type=float, default=1.0e-3)
    parser.add_argument("--weight-decay", type=float, default=0.01)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--seed", type=int, default=0)
    return parser.parse_args()


def distributed() -> tuple[int, int, torch.device]:
    import torch.distributed as dist

    world = int(os.environ.get("WORLD_SIZE", "1"))
    if world > 1 and not dist.is_initialized():
        dist.init_process_group("nccl")
    rank = dist.get_rank() if world > 1 else 0
    local_rank = int(os.environ.get("LOCAL_RANK", "0"))
    torch.cuda.set_device(local_rank)
    return rank, world, torch.device("cuda", local_rank)


def atomic_save(path: Path, value: Any, *, torch_format: bool = False) -> None:
    temporary = path.with_suffix(path.suffix + ".tmp")
    if torch_format:
        torch.save(value, temporary)
    else:
        temporary.write_text(json.dumps(value, indent=2) + "\n")
    temporary.replace(path)


def checkpoint_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(8 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


class FrozenBridgeBackbone:
    def __init__(self, checkpoint: Path, device: torch.device) -> None:
        self.model, self.processor, self.model_info = load_model(
            str(checkpoint), bf16=True, device=device
        )
        self.data_args = _data_args_from_config(self.model.config)
        prompt = self.data_args.image_token + FIXED_PREFIX
        self.prompt_ids = tokenizer_multimodal_token(
            prompt,
            self.processor.tokenizer,
            self.data_args,
            return_tensors="pt",
        ).to(device)
        self.capture = AttentionBridgeCapture(
            self.model,
            query_mode="last_text",
            collect_features=True,
            feature_layers=set(PROBE_LAYERS),
        )
        for parameter in self.model.parameters():
            parameter.requires_grad_(False)

    def close(self) -> None:
        self.capture.close()

    def __call__(self, images: Tensor) -> tuple[dict[str, Tensor], dict[str, Tensor]]:
        device = self.model.device
        shared = prepare_siglip2_naflex_batch(
            images.mul(255).round().to(torch.uint8), max_num_patches=256
        )
        shared = {name: value.to(device, non_blocking=True) for name, value in shared.items()}
        valid = shared["pixel_attention_mask"]
        if self.model.model.vision_model is None:
            media = {
                "images": [
                    row[mask] for row, mask in zip(shared["pixel_patches"], valid, strict=True)
                ],
                "image_position_ids": [
                    row[mask] for row, mask in zip(shared["image_position_ids"], valid, strict=True)
                ],
            }
        else:
            dtype = next(self.model.parameters()).dtype
            media = {
                "images": shared["teacher_patches"].to(dtype),
                "pixel_attention_mask": valid,
                "spatial_shapes": shared["spatial_shapes"],
            }
        batch_size = images.shape[0]
        input_ids = self.prompt_ids.unsqueeze(0).expand(batch_size, -1)
        prepared = prepare_backbone_batch(
            self.model,
            input_ids,
            torch.ones_like(input_ids),
            None,
            media,
        )
        with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
            run_prepared_backbone(self.model, prepared, self.capture)
        expected = {
            f"{kind}_{layer:02d}" for layer in PROBE_LAYERS for kind in REPRESENTATION_KINDS
        }
        if set(self.capture.features) != expected:
            raise RuntimeError(
                "bridge capture returned unexpected representations: "
                f"missing={sorted(expected - set(self.capture.features))}, "
                f"extra={sorted(set(self.capture.features) - expected)}"
            )
        masks = {f"value_tokens_{layer:02d}": prepared.image_mask for layer in PROBE_LAYERS}
        return self.capture.features, masks


def main() -> None:
    args = parse_args()
    if not torch.cuda.is_available():
        raise RuntimeError("ImageNet attention bridge probing requires CUDA")
    if args.gradient_accumulation_steps <= 0:
        raise ValueError("gradient_accumulation_steps must be positive")
    rank, world, device = distributed()
    torch.manual_seed(args.seed + rank)
    args.checkpoint = args.checkpoint.expanduser().resolve()
    args.output_dir.mkdir(parents=True, exist_ok=True)

    train_rows, val_rows, synsets = imagenet_layout(args.imagenet_root)
    train_dataset = ImageNetDataset(train_rows, build_transform(True))
    val_dataset = ImageNetDataset(val_rows, build_transform(False))
    from torch.nn.parallel import DistributedDataParallel
    from torch.utils.data import DataLoader, DistributedSampler

    train_sampler = DistributedSampler(train_dataset, world, rank, shuffle=True, seed=args.seed)
    val_sampler = DistributedSampler(val_dataset, world, rank, shuffle=False, drop_last=False)
    loader_kwargs = {
        "num_workers": args.workers,
        "pin_memory": True,
        "persistent_workers": args.workers > 0,
    }
    train_loader = DataLoader(
        train_dataset,
        args.batch_size,
        sampler=train_sampler,
        drop_last=False,
        **loader_kwargs,
    )
    val_loader = DataLoader(
        val_dataset,
        args.val_batch_size,
        sampler=val_sampler,
        drop_last=False,
        **loader_kwargs,
    )

    backbone = FrozenBridgeBackbone(args.checkpoint, device)
    representation_names = tuple(
        f"{kind}_{layer:02d}" for layer in PROBE_LAYERS for kind in REPRESENTATION_KINDS
    )
    raw_heads = BridgeProbeHeads(
        representation_names,
        dimension=int(backbone.model.config.hidden_size),
        classes=len(synsets),
        seed=args.seed,
    ).to(device)
    if world > 1:
        raw_heads = torch.nn.SyncBatchNorm.convert_sync_batchnorm(raw_heads)
    heads = (
        DistributedDataParallel(raw_heads, device_ids=[device.index]) if world > 1 else raw_heads
    )
    optimizer = torch.optim.AdamW(
        raw_heads.parameters(), lr=args.lr, weight_decay=args.weight_decay
    )
    updates_per_epoch = math.ceil(len(train_loader) / args.gradient_accumulation_steps)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=args.epochs * updates_per_epoch, eta_min=0.0
    )

    weights_path = args.checkpoint / "model.safetensors"
    digest = checkpoint_sha256(weights_path) if rank == 0 else None
    if world > 1:
        import torch.distributed as dist

        values = [digest]
        dist.broadcast_object_list(values, src=0)
        digest = values[0]
    protocol = {
        "name": "imagenet_text_image_attention_bridge_probe",
        "checkpoint": str(args.checkpoint),
        "weights_sha256": digest,
        "checkpoint_kind": (
            "integrated_native_visual_attention_expert"
            if bool(getattr(backbone.model.config, "visual_expert_attention", False))
            else (
                "integrated_arm_c"
                if bool(getattr(backbone.model.config, "vision_distill_transplant", False))
                else "standalone_arm_c_encoder"
            )
        ),
        "fixed_text_prefix": FIXED_PREFIX,
        "query": "last text token in '<image>A photo of'",
        "probe_layers": list(PROBE_LAYERS),
        "representations": {
            "value_tokens": (
                "all WO(concat_heads(Image V)) tokens; attentive probe upper-bounds "
                "class semantics available in V"
            ),
            "value_available": "WO(concat_heads(mean over Image V)); no Text-Q selection",
            "image_message": "WO(concat_heads(sum_Image actual_softmax_weight * Image V))",
            "text_hidden": "selected Text residual stream after the complete decoder layer",
        },
        "probe": {
            "value_tokens": "AIM attentive probe (non-affine BN, learned Q/K/V, linear)",
            "vectors": "non-affine BatchNorm1d(eps=1e-6) + bias-free Linear(1024,1000)",
        },
        "dataset": str(args.imagenet_root.resolve()),
        "train_samples": len(train_rows),
        "val_samples": len(val_rows),
        "epochs": args.epochs,
        "per_rank_batch": args.batch_size,
        "gradient_accumulation_steps": args.gradient_accumulation_steps,
        "global_batch": args.batch_size * world * args.gradient_accumulation_steps,
        "optimizer": "AdamW over probe parameters only",
        "lr": args.lr,
        "weight_decay": args.weight_decay,
        "schedule": "cosine_to_zero",
        "seed": args.seed,
        "backbone": "frozen BF16, real mask/routing/M-RoPE, SDPA",
        "geometry": "shared SigLIP2 NaFlex patch16 max256 preprocessing",
    }
    state_path = args.output_dir / "probe_state.pt"
    payload = None
    if rank == 0 and state_path.exists():
        payload = torch.load(state_path, map_location="cpu", weights_only=False)
        if payload["protocol"] != protocol:
            raise ValueError("existing bridge-probe state has an incompatible protocol")
    if world > 1:
        import torch.distributed as dist

        values = [payload]
        dist.broadcast_object_list(values, src=0)
        payload = values[0]
    start_epoch = 0
    if payload is not None:
        raw_heads.load_state_dict(payload["heads"])
        optimizer.load_state_dict(payload["optimizer"])
        scheduler.load_state_dict(payload["scheduler"])
        start_epoch = int(payload["epoch"])

    try:
        for epoch in range(start_epoch, args.epochs):
            started = time.monotonic()
            train_sampler.set_epoch(epoch)
            heads.train()
            optimizer.zero_grad(set_to_none=True)
            for batch_index, (images, labels) in enumerate(train_loader):
                labels = labels.to(device, non_blocking=True)
                features, masks = backbone(images)
                window_start = (
                    batch_index // args.gradient_accumulation_steps
                ) * args.gradient_accumulation_steps
                window_size = min(
                    args.gradient_accumulation_steps, len(train_loader) - window_start
                )
                window_end = batch_index + 1 == window_start + window_size
                sync = heads.no_sync() if world > 1 and not window_end else contextlib.nullcontext()
                with sync:
                    loss = heads(features, labels, masks) / window_size
                    loss.backward()
                if window_end:
                    optimizer.step()
                    scheduler.step()
                    optimizer.zero_grad(set_to_none=True)
                if rank == 0 and (batch_index + 1) % 100 == 0:
                    print(
                        f"epoch={epoch + 1}/{args.epochs} batch={batch_index + 1}/"
                        f"{len(train_loader)} loss={float(loss) * window_size:.4f}",
                        flush=True,
                    )
            if rank == 0:
                atomic_save(
                    state_path,
                    {
                        "protocol": protocol,
                        "epoch": epoch + 1,
                        "heads": raw_heads.state_dict(),
                        "optimizer": optimizer.state_dict(),
                        "scheduler": scheduler.state_dict(),
                    },
                    torch_format=True,
                )
                print(
                    f"epoch {epoch + 1} complete in {time.monotonic() - started:.1f}s",
                    flush=True,
                )
            if world > 1:
                import torch.distributed as dist

                dist.barrier()

        heads.eval()
        counts = {
            name: torch.zeros(3, dtype=torch.long, device=device) for name in representation_names
        }
        with torch.inference_mode():
            for batch_index, (images, labels) in enumerate(val_loader):
                labels = labels.to(device, non_blocking=True)
                features, masks = backbone(images)
                logits = raw_heads(features, masks=masks)
                if not isinstance(logits, dict):
                    raise TypeError("probe evaluation did not return a logit dictionary")
                for name, candidate in logits.items():
                    counts[name][0] += (candidate.argmax(dim=1) == labels).sum()
                    counts[name][1] += (
                        (candidate.topk(5, dim=1).indices == labels[:, None]).any(dim=1).sum()
                    )
                    counts[name][2] += labels.numel()
                if rank == 0 and (batch_index + 1) % 100 == 0:
                    print(f"val batch={batch_index + 1}/{len(val_loader)}", flush=True)
        if world > 1:
            import torch.distributed as dist

            for count in counts.values():
                dist.all_reduce(count)
        if 50_000 % world:
            raise ValueError("world size must divide ImageNet's 50,000 validation images")
        results = {
            name: {
                "top1": float(count[0] / count[2]),
                "top5": float(count[1] / count[2]),
            }
            for name, count in counts.items()
        }
        if rank == 0:
            atomic_save(
                args.output_dir / "results.json",
                {"protocol": protocol, "representations": results},
            )
            print(json.dumps(results, indent=2), flush=True)
    finally:
        backbone.close()


if __name__ == "__main__":
    main()
