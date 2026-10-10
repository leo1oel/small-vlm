"""Exact image-balanced Stage-1 mixtures across ImageNet and local WebDatasets."""

from __future__ import annotations

import hashlib
import json
import os
from collections.abc import Iterator, Mapping
from pathlib import Path
from typing import Any

import torch
from torch.utils.data import DataLoader, DistributedSampler

from .dcvlm_distill import (
    build_image_wds_vision_distill_loader,
    dcvlm_dataset_provenance,
    dcvlm_shards,
)
from .imagenet_distill import ImageNetVisionDistillDataset

CC12M_REVISION = "796118f2eabdb9984f23f7f15d1e74d388612fc6"
_SOURCE_ORDER = ("imagenet", "dcvlm", "cc12m")
_WORKER_PRIORITY = ("dcvlm", "cc12m", "imagenet")
_BATCH_FIELDS = (
    "pixel_patches",
    "teacher_patches",
    "pixel_attention_mask",
    "spatial_shapes",
    "mrope_coords",
)


def _distributed_rank_world() -> tuple[int, int]:
    if torch.distributed.is_available() and torch.distributed.is_initialized():
        return torch.distributed.get_rank(), torch.distributed.get_world_size()
    return int(os.environ.get("RANK", "0")), int(os.environ.get("WORLD_SIZE", "1"))


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def cc12m_shards(path: str | Path) -> list[Path]:
    """Resolve and validate the complete pinned pixparse/cc12m-wds train split."""
    root = Path(path).expanduser().resolve()
    info_path = root / "_info.json"
    metadata_path = root / ".cache" / "huggingface" / "download" / "_info.json.metadata"
    required = (root / "README.md", root / "LICENSE", info_path, metadata_path)
    missing = [str(candidate) for candidate in required if not candidate.is_file()]
    if missing:
        raise FileNotFoundError(f"CC12M publication files missing: {missing}")
    revision = metadata_path.read_text().splitlines()[0]
    if revision != CC12M_REVISION:
        raise ValueError(f"CC12M revision changed: {revision}")
    info = json.loads(info_path.read_text())
    train = info.get("splits", {}).get("train", {})
    filenames = train.get("filenames", [])
    shard_lengths = train.get("shard_lengths", [])
    if (
        info.get("name") != "cc12m"
        or train.get("num_samples") != 10_968_539
        or len(filenames) != 2_176
        or len(shard_lengths) != 2_176
        or sum(int(length) for length in shard_lengths) != 10_968_539
    ):
        raise ValueError("CC12M _info.json changed from 2,176 shards / 10,968,539 samples")
    shards = [root / str(filename) for filename in filenames]
    missing_shards = [
        str(shard) for shard in shards if not shard.is_file() or shard.stat().st_size <= 0
    ]
    if missing_shards:
        preview = missing_shards[:5]
        raise FileNotFoundError(
            f"CC12M download is incomplete ({len(missing_shards)} shards missing/empty): {preview}"
        )
    unexpected = sorted(set(root.glob("cc12m-train-*.tar")) - set(shards))
    if unexpected:
        raise ValueError(f"CC12M directory has unexpected train shards: {unexpected[:5]}")
    return shards


def cc12m_dataset_provenance(path: str | Path) -> dict[str, Any]:
    root = Path(path).expanduser().resolve()
    shards = cc12m_shards(root)
    info_path = root / "_info.json"
    readme_path = root / "README.md"
    license_path = root / "LICENSE"
    inventory = "".join(f"{shard.name}\t{shard.stat().st_size}\n" for shard in shards).encode()
    return {
        "kind": "pixparse-cc12m-wds",
        "root": str(root),
        "repository": "pixparse/cc12m-wds",
        "revision": CC12M_REVISION,
        "shard_count": len(shards),
        "sample_count": 10_968_539,
        "total_bytes": sum(shard.stat().st_size for shard in shards),
        "info_sha256": _sha256(info_path),
        "readme_sha256": _sha256(readme_path),
        "license_sha256": _sha256(license_path),
        "shard_inventory_sha256": hashlib.sha256(inventory).hexdigest(),
        "sample_unit": "individual_image; caption and metadata ignored",
    }


class _InfiniteImageNetLoader:
    def __init__(
        self,
        dataset: ImageNetVisionDistillDataset,
        *,
        batch_size: int,
        num_workers: int,
        seed: int,
    ) -> None:
        rank, world_size = _distributed_rank_world()
        self.sampler = DistributedSampler(
            dataset,
            num_replicas=world_size,
            rank=rank,
            shuffle=True,
            seed=int(seed),
            drop_last=False,
        )
        kwargs: dict[str, Any] = {}
        if num_workers > 0:
            kwargs["prefetch_factor"] = 2
        self.loader = DataLoader(
            dataset,
            batch_size=batch_size,
            sampler=self.sampler,
            num_workers=num_workers,
            pin_memory=True,
            persistent_workers=num_workers > 0,
            drop_last=False,
            **kwargs,
        )

    def __iter__(self) -> Iterator[dict[str, torch.Tensor]]:
        epoch = 0
        while True:
            self.sampler.set_epoch(epoch)
            yield from self.loader
            epoch += 1


class _BatchCursor:
    def __init__(self, loader: Any) -> None:
        self.iterator = iter(loader)
        self.batch: dict[str, torch.Tensor] | None = None
        self.offset = 0

    def take(self, count: int) -> dict[str, torch.Tensor]:
        chunks: dict[str, list[torch.Tensor]] = {field: [] for field in _BATCH_FIELDS}
        remaining = count
        while remaining > 0:
            if self.batch is None or self.offset >= int(self.batch["pixel_patches"].shape[0]):
                self.batch = next(self.iterator)
                self.offset = 0
                missing = [field for field in _BATCH_FIELDS if field not in self.batch]
                if missing:
                    raise ValueError(f"vision-distill source batch is missing fields: {missing}")
                sizes = {int(self.batch[field].shape[0]) for field in _BATCH_FIELDS}
                if len(sizes) != 1 or next(iter(sizes)) <= 0:
                    raise ValueError("vision-distill source batch has inconsistent row counts")
            available = int(self.batch["pixel_patches"].shape[0]) - self.offset
            take = min(remaining, available)
            for field in _BATCH_FIELDS:
                chunks[field].append(self.batch[field][self.offset : self.offset + take])
            self.offset += take
            remaining -= take
        return {field: torch.cat(values, dim=0) for field, values in chunks.items()}


def balanced_image_quotas(
    source_names: tuple[str, ...], batch_size: int, batch_index: int
) -> dict[str, int]:
    """Rotate indivisible remainder rows so every source differs by at most one."""
    if not source_names or batch_size < len(source_names) or batch_index < 0:
        raise ValueError("invalid source-balanced batch dimensions")
    base, remainder = divmod(batch_size, len(source_names))
    quotas = {name: base for name in source_names}
    for offset in range(remainder):
        quotas[source_names[(batch_index * remainder + offset) % len(source_names)]] += 1
    return quotas


def balanced_source_totals(
    source_names: tuple[str, ...], batch_size: int, micro_batches: int
) -> dict[str, int]:
    totals = {name: 0 for name in source_names}
    for batch_index in range(micro_batches):
        for name, count in balanced_image_quotas(source_names, batch_size, batch_index).items():
            totals[name] += count
    return totals


class BalancedVisionDistillLoader:
    """Merge full source batches into an infinite exact equal-image stream."""

    def __init__(
        self, loaders: Mapping[str, Any], batch_size: int, start_micro_batch: int = 0
    ) -> None:
        self.source_names = tuple(name for name in _SOURCE_ORDER if name in loaders)
        if set(self.source_names) != set(loaders):
            raise ValueError(
                f"unsupported vision-distill sources: {sorted(set(loaders) - set(_SOURCE_ORDER))}"
            )
        if batch_size < len(self.source_names):
            raise ValueError("mixture batch_size must be at least the number of sources")
        self.loaders = dict(loaders)
        self.batch_size = int(batch_size)
        if start_micro_batch < 0:
            raise ValueError("start_micro_batch must be non-negative")
        self.source_counts = {name: 0 for name in self.source_names}
        # A resumed run continues the rotating remainder where the run left off,
        # so the per-source image totals still match the mixture contract.
        self.micro_batches = int(start_micro_batch)

    def __iter__(self) -> Iterator[dict[str, torch.Tensor]]:
        cursors = {name: _BatchCursor(self.loaders[name]) for name in self.source_names}
        while True:
            quotas = balanced_image_quotas(
                self.source_names,
                self.batch_size,
                self.micro_batches,
            )
            source_batches = {name: cursors[name].take(quotas[name]) for name in self.source_names}
            batch = {
                field: torch.cat(
                    [source_batches[name][field] for name in self.source_names],
                    dim=0,
                )
                for field in _BATCH_FIELDS
            }
            for name, count in quotas.items():
                self.source_counts[name] += count
            self.micro_batches += 1
            yield batch


def _allocate_workers(source_names: tuple[str, ...], total_workers: int) -> dict[str, int]:
    if total_workers < 0:
        raise ValueError("dataset.num_workers must be nonnegative")
    base, remainder = divmod(total_workers, len(source_names))
    workers = {name: base for name in source_names}
    priority = [name for name in _WORKER_PRIORITY if name in workers]
    for name in priority[:remainder]:
        workers[name] += 1
    return workers


def build_balanced_vision_distill_loader(
    sources: Mapping[str, str],
    *,
    batch_size: int,
    num_workers: int,
    shard_shuffle_size: int,
    seed: int,
    total_micro_batches_per_rank: int,
    world_size: int,
    start_micro_batch: int = 0,
) -> tuple[BalancedVisionDistillLoader, dict[str, Any], dict[str, Any]]:
    """Build known Stage-1 sources and return loader, provenance, and mixture contract."""
    source_names = tuple(name for name in _SOURCE_ORDER if name in sources)
    if not source_names or set(source_names) != set(sources):
        raise ValueError(f"vision-distill sources must be chosen from {_SOURCE_ORDER}")
    if any(not str(sources[name]).strip() for name in source_names):
        raise ValueError("vision-distill source paths must be nonempty")
    workers = _allocate_workers(source_names, int(num_workers))
    loaders: dict[str, Any] = {}
    provenance: dict[str, Any] = {}
    for source_index, name in enumerate(source_names):
        path = str(sources[name])
        source_seed = int(seed) + 1_009 * source_index
        if name == "imagenet":
            dataset = ImageNetVisionDistillDataset(path)
            root = Path(path).expanduser().resolve()
            provenance[name] = {
                "kind": "imagenet-1k-train",
                "root": str(root),
                "class_count": 1_000,
                "sample_count": len(dataset),
            }
            loaders[name] = _InfiniteImageNetLoader(
                dataset,
                batch_size=batch_size,
                num_workers=workers[name],
                seed=source_seed,
            )
        elif name == "dcvlm":
            shards = dcvlm_shards(path)
            provenance[name] = dcvlm_dataset_provenance(path)
            loaders[name] = build_image_wds_vision_distill_loader(
                shards,
                batch_size=batch_size,
                num_workers=workers[name],
                shard_shuffle_size=shard_shuffle_size,
                seed=source_seed,
            )
        else:
            shards = cc12m_shards(path)
            provenance[name] = cc12m_dataset_provenance(path)
            loaders[name] = build_image_wds_vision_distill_loader(
                shards,
                batch_size=batch_size,
                num_workers=workers[name],
                shard_shuffle_size=shard_shuffle_size,
                seed=source_seed,
            )
    per_rank = balanced_source_totals(source_names, int(batch_size), total_micro_batches_per_rank)
    contract = {
        "balance_unit": "post-decode individual_image_rows",
        "scheduler": "equal_base_quota_with_rotating_remainder",
        "source_order": list(source_names),
        "source_workers_per_rank": workers,
        "micro_batches_per_rank": int(total_micro_batches_per_rank),
        "expected_images_per_rank": per_rank,
        "expected_images_global": {
            name: count * int(world_size) for name, count in per_rank.items()
        },
        "total_expected_images_global": int(batch_size)
        * int(total_micro_batches_per_rank)
        * int(world_size),
    }
    return (
        BalancedVisionDistillLoader(loaders, int(batch_size), int(start_micro_batch)),
        {"kind": "equal-image-vision-distill-mixture", "sources": provenance},
        contract,
    )
