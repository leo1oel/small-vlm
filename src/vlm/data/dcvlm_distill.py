"""Image-only Stage-1 streaming from local WebDataset shards."""

from __future__ import annotations

import hashlib
import io
import json
import logging
import re
from collections.abc import Iterable, Iterator
from pathlib import Path
from typing import Any

import torch
import webdataset as wds
from PIL import Image

from .energon_dataset import prepare_vision_distill_image

log = logging.getLogger(__name__)
# The application root logger is DEBUG; PIL otherwise emits one record per PNG
# chunk, producing hundreds of megabytes of logs for document-heavy shards.
logging.getLogger("PIL").setLevel(logging.WARNING)

_IMAGE_KEY = re.compile(
    r"^(?:(\d+)\.)?(?:jpg|jpeg|png|webp|bmp|gif)$",
    re.IGNORECASE,
)


def dcvlm_shards(path: str | Path) -> list[Path]:
    root = Path(path).expanduser().resolve()
    if not root.is_dir():
        raise FileNotFoundError(f"DCVLM shard directory not found: {root}")
    shards = sorted(root.rglob("*.tar"))
    if not shards:
        raise FileNotFoundError(f"DCVLM shard directory contains no tar files: {root}")
    if len({shard.stem for shard in shards}) != len(shards):
        raise ValueError("DCVLM shard basenames must be unique")
    return shards


def dcvlm_dataset_provenance(path: str | Path) -> dict[str, Any]:
    """Describe the publication metadata and the exact locally available subset."""
    shard_root = Path(path).expanduser().resolve()
    shards = dcvlm_shards(shard_root)
    dataset_root = shard_root
    while (
        dataset_root != dataset_root.parent and not (dataset_root / "dataset_info.json").is_file()
    ):
        dataset_root = dataset_root.parent
    info_path = dataset_root / "dataset_info.json"
    if not info_path.is_file():
        raise FileNotFoundError(f"DCVLM dataset_info.json not found above {shard_root}")
    info_bytes = info_path.read_bytes()
    info = json.loads(info_bytes)
    inventory = "".join(
        f"{shard.relative_to(shard_root)}\t{shard.stat().st_size}\n" for shard in shards
    ).encode()
    indices = sorted(int(shard.stem) for shard in shards)
    return {
        "kind": "dcvlm-baseline-200b-local-shard-subset",
        "dataset_root": str(dataset_root),
        "shard_root": str(shard_root),
        "declared_name": str(info.get("name")),
        "declared_shard_count": int(info.get("num_shards", 0)),
        "declared_sample_count": int(info.get("num_samples", 0)),
        "declared_total_length_tokens": float(info.get("total_length_tokens", 0)),
        "declared_globally_shuffled": bool(info.get("globally_shuffled", False)),
        "available_shard_count": len(shards),
        "available_first_shard": indices[0],
        "available_last_shard": indices[-1],
        "available_total_bytes": sum(shard.stat().st_size for shard in shards),
        "dataset_info_sha256": hashlib.sha256(info_bytes).hexdigest(),
        "shard_inventory_sha256": hashlib.sha256(inventory).hexdigest(),
        "sample_unit": "individual_image; text-only records skipped; multi-image records expanded",
    }


def _expand_images(samples: Iterable[dict[str, Any]]) -> Iterator[dict[str, torch.Tensor]]:
    consecutive_failures = 0
    for sample in samples:
        image_keys = sorted(
            (key for key in sample if _IMAGE_KEY.fullmatch(key)),
            key=lambda key: (
                int(match.group(1))
                if (match := _IMAGE_KEY.fullmatch(key)) and match.group(1)
                else -1
            ),
        )
        for key in image_keys:
            try:
                with Image.open(io.BytesIO(sample[key])) as image:
                    prepared = prepare_vision_distill_image(image.convert("RGB"))
                consecutive_failures = 0
                yield prepared
            except Exception as error:
                consecutive_failures += 1
                log.warning(
                    "Skipping corrupt WebDataset image %s/%s (%s: %s)",
                    sample.get("__key__", "?"),
                    key,
                    type(error).__name__,
                    error,
                )
                if consecutive_failures >= 100:
                    raise RuntimeError(
                        "100 consecutive WebDataset images failed preprocessing"
                    ) from error


# Streaming sources have no data cursor in the checkpoint. A resumed segment
# reseeds every source from the resumed global step, so a requeue draws a fresh
# shuffle instead of replaying the stream head; step 0 keeps the base seed.
DCVLM_RESUME_POLICY = "model_optimizer_exact; data_stream_reseeded_from_resume_step"
MIXTURE_RESUME_POLICY = (
    "model_optimizer_exact; source_streams_reseeded_from_resume_step; no_data_cursor_checkpoint"
)
# Pre-reseed checkpoints ran their only segment on the base seed, which is the
# step-0 stream of the current policy, so they resume under it unchanged.
LEGACY_RESUME_POLICIES = {
    "model_optimizer_exact; deterministic_data_stream_restarts_from_seed": DCVLM_RESUME_POLICY,
    "model_optimizer_exact; source_streams_restart_from_seed; no_data_cursor_checkpoint": (
        MIXTURE_RESUME_POLICY
    ),
}


def resumed_stream_seed(seed: int, resume_step: int) -> int:
    """Seed for a streaming image source resumed at optimizer step ``resume_step``."""
    if resume_step < 0:
        raise ValueError(f"resume_step must be non-negative, got {resume_step}")
    if resume_step == 0:
        return int(seed)
    return (int(seed) + 1_000_003 * int(resume_step)) % (2**31 - 1)


def _collate_images(rows: list[dict[str, torch.Tensor]]) -> dict[str, torch.Tensor]:
    return {key: torch.stack([row[key] for row in rows]) for key in rows[0]}


def build_image_wds_vision_distill_loader(
    shards: Iterable[str | Path],
    *,
    batch_size: int,
    num_workers: int,
    shard_shuffle_size: int,
    seed: int,
) -> Any:
    """Build an infinite, DDP/worker-sharded image stream from WDS tar files."""
    if batch_size <= 0 or num_workers < 0:
        raise ValueError("WebDataset batch_size must be positive and num_workers nonnegative")
    shard_paths = [str(Path(shard)) for shard in shards]
    if not shard_paths:
        raise ValueError("WebDataset image stream requires at least one shard")
    shuffle_size = min(max(1, int(shard_shuffle_size)), len(shard_paths))
    dataset = wds.WebDataset(
        shard_paths,
        shardshuffle=shuffle_size,
        detshuffle=True,
        nodesplitter=wds.split_by_node,
        workersplitter=wds.split_by_worker,
        handler=wds.warn_and_continue,
        seed=int(seed),
    ).repeat()
    dataset = dataset.compose(_expand_images).batched(
        batch_size,
        collation_fn=_collate_images,
        partial=False,
    )
    return wds.WebLoader(
        dataset,
        batch_size=None,
        num_workers=num_workers,
        pin_memory=True,
        persistent_workers=num_workers > 0,
    )


def build_dcvlm_vision_distill_loader(
    path: str | Path,
    *,
    batch_size: int,
    num_workers: int,
    shard_shuffle_size: int,
    seed: int,
) -> Any:
    """Build an infinite, DDP/worker-sharded stream of fixed-size image batches."""
    return build_image_wds_vision_distill_loader(
        dcvlm_shards(path),
        batch_size=batch_size,
        num_workers=num_workers,
        shard_shuffle_size=shard_shuffle_size,
        seed=seed,
    )
