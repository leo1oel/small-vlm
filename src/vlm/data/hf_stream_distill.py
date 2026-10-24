"""Stage-1 image stream that interleaves Hugging Face datasets without downloading them.

Each source is either a Hugging Face dataset repository read with `datasets` streaming
(parquet or WebDataset tar files at a pinned revision) or the local ImageNet train split.
Every source has its own loader and workers; the mixing loader takes a fixed number of
decoded image rows from each source per microbatch, set by the source weights through a
deterministic carry-over apportionment, so a run's per-source image counts are known
before it starts and no random draw decides the mix.

Connections: a streaming worker reads one file at a time over one HTTP connection, so a
rank holds at most the sum of its streaming sources' workers, and
``max_stream_connections_per_rank`` bounds that sum. Files a cluster has already
downloaded (any subset, under ``local_dir`` with the repository's layout) are read from
disk instead; nothing is cached otherwise.

Resume: every batch carries the state of the worker that made it; the mixing loader keeps
the state of the last batch it handed out per source and worker, which
``HFStreamStateCallback`` writes into each checkpoint. A resumed run continues every
stream where the checkpoint left it, so no image is shown twice; it skips the images
that sat in shuffle buffers, the untaken rows of a source batch the scheduler had begun,
and the remaining pages of a multi-page document, a few thousand images per rank at most.

Exclusion: every image whose ``dhash_pair`` is within ``exclusion_radius`` bits of a pair in
the exclusion file, in both hashes, is dropped before preprocessing and counted per source.
"""

from __future__ import annotations

import fnmatch
import hashlib
import io
import json
import logging
import os
import time
from collections.abc import Iterator, Mapping
from dataclasses import dataclass, field
from fractions import Fraction
from pathlib import Path
from typing import Any

import torch
from PIL import Image
from torch.utils.data import DataLoader, DistributedSampler, IterableDataset
from transformers import TrainerCallback

from .energon_dataset import prepare_vision_distill_image
from .image_hash import DHASH_VERSION, ExclusionHashes, dhash_pair

log = logging.getLogger(__name__)
# The application root logger is DEBUG; streaming would otherwise log every HTTP range
# request of every loader worker, and PIL every PNG chunk.
for _name in ("PIL", "httpx", "httpcore", "huggingface_hub", "fsspec", "urllib3", "datasets"):
    logging.getLogger(_name).setLevel(logging.WARNING)

HF_STREAM_RESUME_POLICY = (
    "model_optimizer_exact; per_worker_stream_state_in_checkpoint; "
    "shuffle_buffers_and_partial_batches_skipped"
)
STATE_FILE = "hf_stream_state_rank{rank}.json"
_BATCH_FIELDS = (
    "pixel_patches",
    "teacher_patches",
    "pixel_attention_mask",
    "spatial_shapes",
    "mrope_coords",
)
_BUILDERS = {".parquet": "parquet", ".tar": "webdataset"}
_STAT_KEYS = ("examples", "images", "excluded", "failed", "bytes")


@dataclass(frozen=True)
class StreamSource:
    """One Stage-1 image source; ``imagenet_root`` selects the local ImageNet train split."""

    name: str
    weight: float
    workers: int
    repo: str | None = None
    revision: str | None = None
    data_files: tuple[str, ...] = ()
    image_key: str = "image"
    # Images read per row: the frames of a multi-frame image (a document TIFF) or the
    # items of a list column (the pages of a Docmatix document).
    max_frames: int = 1
    shuffle_buffer: int = 1000
    local_dir: str | None = None
    imagenet_root: str | None = None

    @property
    def streams(self) -> bool:
        return self.imagenet_root is None


def stream_sources_from_config(
    sources: Mapping[str, Any], shuffle_buffer: int
) -> list[StreamSource]:
    """Validate ``dataset.stream_sources`` and return the sources in configuration order."""
    result = []
    for name, spec in sources.items():
        spec = dict(spec)
        source = StreamSource(
            name=str(name),
            weight=float(spec["weight"]),
            workers=int(spec["workers"]),
            repo=spec.get("repo") or None,
            revision=spec.get("revision") or None,
            data_files=tuple(str(pattern) for pattern in (spec.get("data_files") or ())),
            image_key=str(spec.get("image_key") or "image"),
            max_frames=int(spec.get("max_frames") or 1),
            shuffle_buffer=int(spec.get("shuffle_buffer") or shuffle_buffer),
            local_dir=spec.get("local_dir") or None,
            imagenet_root=spec.get("imagenet_root") or None,
        )
        if source.weight <= 0 or source.workers < 0 or source.max_frames < 1:
            raise ValueError(f"stream source {name}: weight > 0, workers >= 0, max_frames >= 1")
        if source.streams:
            if source.repo is None and source.local_dir is None:
                raise ValueError(f"stream source {name} needs repo, local_dir or imagenet_root")
            if source.repo is not None and not source.revision:
                raise ValueError(f"stream source {name} must pin a revision")
            if not source.data_files:
                raise ValueError(f"stream source {name} needs data_files patterns")
            if source.workers < 1:
                raise ValueError(f"streaming source {name} needs at least one worker")
        result.append(source)
    if not result:
        raise ValueError("dataset.stream_sources is empty")
    return result


@dataclass
class SourceFiles:
    """The pinned files of a streaming source and where this cluster reads each one."""

    builder: str
    names: list[str]
    locations: list[str]
    inventory_sha256: str
    total_bytes: int
    local_count: int = 0
    extra: dict[str, Any] = field(default_factory=dict)


def _matches(path: str, patterns: tuple[str, ...]) -> bool:
    return any(fnmatch.fnmatchcase(path, pattern) for pattern in patterns)


def resolve_source_files(source: StreamSource) -> SourceFiles:
    """List the source's files at its pinned revision (or under ``local_dir``), sorted."""
    sizes: dict[str, int] = {}
    if source.repo is not None:
        from huggingface_hub import HfApi

        for entry in HfApi().list_repo_tree(
            source.repo, revision=source.revision, repo_type="dataset", recursive=True
        ):
            path = getattr(entry, "path", "")
            if hasattr(entry, "size") and _matches(path, source.data_files):
                sizes[path] = int(entry.size)
    else:
        assert source.local_dir is not None
        root = Path(source.local_dir).expanduser().resolve()
        for path in root.rglob("*"):
            relative = path.relative_to(root).as_posix()
            if path.is_file() and _matches(relative, source.data_files):
                sizes[relative] = path.stat().st_size
    names = sorted(sizes)
    if not names:
        raise FileNotFoundError(f"stream source {source.name}: no files match {source.data_files}")
    builders = {_BUILDERS.get(Path(name).suffix) for name in names}
    if len(builders) != 1 or None in builders:
        raise ValueError(f"stream source {source.name} must be all parquet or all tar files")
    locations, local_count = [], 0
    local_root = Path(source.local_dir).expanduser().resolve() if source.local_dir else None
    for name in names:
        local = local_root / name if local_root is not None else None
        if local is not None and local.is_file():
            if source.repo is not None and local.stat().st_size != sizes[name]:
                raise ValueError(
                    f"{local} is {local.stat().st_size} bytes, the Hub has {sizes[name]}"
                )
            locations.append(str(local))
            local_count += 1
        else:
            locations.append(f"hf://datasets/{source.repo}@{source.revision}/{name}")
    inventory = "".join(f"{name}\t{sizes[name]}\n" for name in names).encode()
    return SourceFiles(
        builder=builders.pop() or "",
        names=names,
        locations=locations,
        inventory_sha256=hashlib.sha256(inventory).hexdigest(),
        total_bytes=sum(sizes.values()),
        local_count=local_count,
    )


def rank_files(locations: list[str], rank: int, world_size: int, workers: int) -> list[str]:
    """Every rank takes every world_size-th file, and each of its workers at least one."""
    files = locations[rank::world_size]
    if len(files) < max(1, workers):
        raise ValueError(
            f"{len(locations)} files give rank {rank} of {world_size} only {len(files)}, "
            f"fewer than its {workers} workers"
        )
    return files


def decode_frames(raw: bytes, max_frames: int) -> list[Image.Image]:
    """The first ``max_frames`` frames as RGB; a broken later frame (the second picture of
    a multi-picture JPEG, a damaged page) ends the list instead of losing the first."""
    with Image.open(io.BytesIO(raw)) as image:
        frames = [image.convert("RGB")]
        for index in range(1, min(int(getattr(image, "n_frames", 1)), max_frames)):
            try:
                image.seek(index)
                frames.append(image.convert("RGB"))
            except Exception:
                break
    return frames


def _collate(rows: list[dict[str, torch.Tensor]]) -> dict[str, torch.Tensor]:
    return {key: torch.stack([row[key] for row in rows]) for key in rows[0]}


class HFImageStream(IterableDataset):
    """Infinite fixed-size batches of one streaming source's images on one rank.

    `datasets` hands each DataLoader worker its share of the rank's files; each batch
    carries ``_stream`` with the worker id, the worker's `datasets` state after the batch
    and the counts since the previous batch.
    """

    def __init__(
        self,
        source: StreamSource,
        builder: str,
        files: list[str],
        *,
        batch_size: int,
        seed: int,
        exclusion_path: str | None = None,
        exclusion_radius: int = 0,
        start_states: Mapping[int, dict[str, Any]] | None = None,
    ) -> None:
        super().__init__()
        if batch_size <= 0:
            raise ValueError("batch_size must be positive")
        self.source = source
        self.builder = builder
        self.files = list(files)
        self.batch_size = int(batch_size)
        self.seed = int(seed)
        self.exclusion_path = exclusion_path
        self.exclusion_radius = int(exclusion_radius)
        self.start_states = {int(key): value for key, value in (start_states or {}).items()}

    def _dataset(self) -> Any:
        from datasets import Image as HFImage
        from datasets import load_dataset

        key = self.source.image_key
        dataset = load_dataset(
            self.builder, data_files={"train": self.files}, split="train", streaming=True
        )
        dataset = dataset.select_columns([key])
        feature = (dataset.features or {}).get(key)
        inner = getattr(feature, "feature", None)
        # A row holds one image or, as in Docmatix, a list of a document's pages.
        undecoded = (
            type(feature)(HFImage(decode=False)) if inner is not None else HFImage(decode=False)
        )
        dataset = dataset.cast_column(key, undecoded)
        if self.source.shuffle_buffer > 1:
            dataset = dataset.shuffle(seed=self.seed, buffer_size=self.source.shuffle_buffer)
        return dataset

    def __iter__(self) -> Iterator[dict[str, Any]]:
        info = torch.utils.data.get_worker_info()
        worker = info.id if info is not None else 0
        exclusion = ExclusionHashes(self.exclusion_path) if self.exclusion_path else None
        dataset = self._dataset()
        start = self.start_states.get(worker)
        epoch = int(start["epoch"]) if start else 0
        if start:
            dataset.load_state_dict(start)
        key = self.source.image_key
        rows: list[dict[str, torch.Tensor]] = []
        stats = dict.fromkeys(_STAT_KEYS, 0)
        consecutive_failures = 0
        while True:
            dataset.set_epoch(epoch)
            for example in dataset:
                stats["examples"] += 1
                value = example.get(key)
                items = value if isinstance(value, list) else [value]
                raws = [item["bytes"] for item in items if item and item.get("bytes")]
                if not raws:
                    stats["failed"] += 1
                    continue
                stats["bytes"] += sum(len(raw) for raw in raws)
                try:
                    frames = decode_frames(raws[0], self.source.max_frames)
                    for raw in raws[1:]:
                        if len(frames) >= self.source.max_frames:
                            break
                        frames += decode_frames(raw, self.source.max_frames - len(frames))
                    consecutive_failures = 0
                except Exception as error:
                    stats["failed"] += 1
                    consecutive_failures += 1
                    log.warning("%s: skipping an undecodable image (%s)", self.source.name, error)
                    if consecutive_failures >= 100:
                        raise RuntimeError(
                            f"{self.source.name}: 100 consecutive images failed to decode"
                        ) from error
                    continue
                for frame in frames:
                    if exclusion is not None and exclusion.near(
                        dhash_pair(frame), self.exclusion_radius
                    ):
                        stats["excluded"] += 1
                        continue
                    rows.append(prepare_vision_distill_image(frame))
                    stats["images"] += 1
                    if len(rows) == self.batch_size:
                        yield {
                            **_collate(rows),
                            "_stream": {
                                "worker": worker,
                                "state": dataset.state_dict(),
                                "stats": stats,
                            },
                        }
                        rows = []
                        stats = dict.fromkeys(_STAT_KEYS, 0)
            epoch += 1


class ResumableMapLoader:
    """A map-style source (the local ImageNet train split) as an infinite, resumable stream.

    The order is DistributedSampler's for the seed and epoch; the state is the epoch and the
    batches already handed out in it, so a resumed run continues exactly.
    """

    def __init__(
        self,
        dataset: Any,
        *,
        batch_size: int,
        num_workers: int,
        seed: int,
        rank: int,
        world_size: int,
        start_state: dict[str, Any] | None = None,
    ) -> None:
        self.dataset = dataset
        self.batch_size = int(batch_size)
        self.num_workers = int(num_workers)
        self.sampler = DistributedSampler(
            dataset, num_replicas=world_size, rank=rank, shuffle=True, seed=int(seed)
        )
        self.epoch = int((start_state or {}).get("epoch", 0))
        self.batches = int((start_state or {}).get("batches", 0))

    def __iter__(self) -> Iterator[dict[str, Any]]:
        while True:
            self.sampler.set_epoch(self.epoch)
            indices = list(self.sampler)[self.batches * self.batch_size :]
            kwargs: dict[str, Any] = {"prefetch_factor": 2} if self.num_workers > 0 else {}
            loader = DataLoader(
                self.dataset,
                batch_size=self.batch_size,
                sampler=indices,
                num_workers=self.num_workers,
                pin_memory=True,
                drop_last=False,
                **kwargs,
            )
            for batch in loader:
                self.batches += 1
                rows = int(batch["pixel_patches"].shape[0])
                yield {
                    **batch,
                    "_stream": {
                        "worker": 0,
                        "state": {"epoch": self.epoch, "batches": self.batches},
                        "stats": {**dict.fromkeys(_STAT_KEYS, 0), "examples": rows, "images": rows},
                    },
                }
            self.epoch += 1
            self.batches = 0


class CarryQuotaScheduler:
    """Rows per source per microbatch: each source's cumulative count stays within one row
    of weight x rows so far, and every microbatch has exactly ``batch_size`` rows."""

    def __init__(
        self,
        names: tuple[str, ...],
        weights: Mapping[str, float],
        batch_size: int,
        given: Mapping[str, int] | None = None,
    ) -> None:
        total = sum(Fraction(str(weights[name])) for name in names)
        self.names = names
        self.shares = {name: Fraction(str(weights[name])) / total for name in names}
        self.batch_size = int(batch_size)
        if any(share * self.batch_size < 1 for share in self.shares.values()):
            raise ValueError("every source's weight must give it at least one row per microbatch")
        self.given = {name: int((given or {}).get(name, 0)) for name in names}

    def next(self) -> dict[str, int]:
        rows = sum(self.given.values()) + self.batch_size
        due = {name: self.shares[name] * rows - self.given[name] for name in self.names}
        quotas = {name: int(due[name]) for name in self.names}
        extra = self.batch_size - sum(quotas.values())
        by_remainder = sorted(
            self.names, key=lambda name: (-(due[name] - quotas[name]), self.names.index(name))
        )
        for name in by_remainder[:extra]:
            quotas[name] += 1
        for name, count in quotas.items():
            self.given[name] += count
        return quotas


def scheduled_totals(
    names: tuple[str, ...], weights: Mapping[str, float], batch_size: int, micro_batches: int
) -> dict[str, int]:
    scheduler = CarryQuotaScheduler(names, weights, batch_size)
    for _ in range(micro_batches):
        scheduler.next()
    return dict(scheduler.given)


class _StreamCursor:
    def __init__(self, loader: Any) -> None:
        self.iterator = iter(loader)
        self.batch: dict[str, Any] | None = None
        self.offset = 0
        self.states: dict[int, dict[str, Any]] = {}
        self.stats = dict.fromkeys(_STAT_KEYS, 0)

    def take(self, count: int) -> dict[str, torch.Tensor]:
        chunks: dict[str, list[torch.Tensor]] = {name: [] for name in _BATCH_FIELDS}
        remaining = count
        while remaining > 0:
            if self.batch is None or self.offset >= int(self.batch["pixel_patches"].shape[0]):
                self.batch = next(self.iterator)
                self.offset = 0
                stream = self.batch.pop("_stream")
                self.states[int(stream["worker"])] = stream["state"]
                for key in _STAT_KEYS:
                    self.stats[key] += int(stream["stats"].get(key, 0))
            available = int(self.batch["pixel_patches"].shape[0]) - self.offset
            take = min(remaining, available)
            for name in _BATCH_FIELDS:
                chunks[name].append(self.batch[name][self.offset : self.offset + take])
            self.offset += take
            remaining -= take
        return {name: torch.cat(values, dim=0) for name, values in chunks.items()}


class StreamMixLoader:
    """Infinite microbatches of ``batch_size`` rows drawn from every source by its quota."""

    def __init__(
        self,
        loaders: Mapping[str, Any],
        weights: Mapping[str, float],
        batch_size: int,
        start_state: dict[str, Any] | None = None,
    ) -> None:
        self.names = tuple(loaders)
        self.loaders = dict(loaders)
        self.batch_size = int(batch_size)
        start_state = start_state or {}
        self.micro_batches = int(start_state.get("micro_batches", 0))
        self.scheduler = CarryQuotaScheduler(
            self.names, weights, self.batch_size, start_state.get("source_rows")
        )
        self._states = {
            name: {
                int(k): v for k, v in (start_state.get("worker_states", {}).get(name) or {}).items()
            }
            for name in self.names
        }
        self._stats = {
            name: {**dict.fromkeys(_STAT_KEYS, 0), **(start_state.get("stats", {}).get(name) or {})}
            for name in self.names
        }
        self._cursors: dict[str, _StreamCursor] = {}

    def __iter__(self) -> Iterator[dict[str, torch.Tensor]]:
        self._cursors = {name: _StreamCursor(self.loaders[name]) for name in self.names}
        waited = 0.0
        while True:
            quotas = self.scheduler.next()
            started = time.perf_counter()
            parts = {name: self._cursors[name].take(quotas[name]) for name in self.names}
            waited += time.perf_counter() - started
            self.micro_batches += 1
            if self.micro_batches % 64 == 0:
                # Time the training loop spent waiting for images; near zero means the
                # stream keeps up and the step time is the GPU's.
                log.info(
                    "stream mix: %.1f s waiting for images over the last 64 microbatches",
                    waited,
                )
                waited = 0.0
            yield {
                field_name: torch.cat([parts[name][field_name] for name in self.names], dim=0)
                for field_name in _BATCH_FIELDS
            }

    def state_dict(self) -> dict[str, Any]:
        worker_states, stats = {}, {}
        for name in self.names:
            cursor = self._cursors.get(name)
            worker_states[name] = {**self._states[name], **(cursor.states if cursor else {})}
            stats[name] = {
                key: self._stats[name][key] + (cursor.stats[key] if cursor else 0)
                for key in _STAT_KEYS
            }
        return {
            "micro_batches": self.micro_batches,
            "source_rows": dict(self.scheduler.given),
            "worker_states": worker_states,
            "stats": stats,
        }


def _rank_world() -> tuple[int, int]:
    if torch.distributed.is_available() and torch.distributed.is_initialized():
        return torch.distributed.get_rank(), torch.distributed.get_world_size()
    return int(os.environ.get("RANK", "0")), int(os.environ.get("WORLD_SIZE", "1"))


def load_stream_state(checkpoint: str, rank: int) -> dict[str, Any]:
    """The rank's saved mixing-loader payload: ``loader_state`` and ``topology``."""
    path = os.path.join(checkpoint, STATE_FILE.format(rank=rank))
    if not os.path.isfile(path):
        raise FileNotFoundError(f"{checkpoint} has no stream state for rank {rank} ({path})")
    with open(path) as handle:
        return json.load(handle)


class HFStreamStateCallback(TrainerCallback):
    """Writes each rank's mixing-loader state into every checkpoint it saves."""

    def __init__(self, loader: StreamMixLoader, topology: dict[str, Any]) -> None:
        self.loader = loader
        self.topology = topology

    def on_save(self, args: Any, state: Any, control: Any, **kwargs: Any) -> None:
        checkpoint = os.path.join(args.output_dir, f"checkpoint-{state.global_step}")
        os.makedirs(checkpoint, exist_ok=True)
        path = os.path.join(checkpoint, STATE_FILE.format(rank=args.process_index))
        with open(f"{path}.tmp", "w") as handle:
            json.dump({"topology": self.topology, "loader_state": self.loader.state_dict()}, handle)
        os.replace(f"{path}.tmp", path)


def build_stream_mix_loader(
    sources: list[StreamSource],
    *,
    batch_size: int,
    seed: int,
    total_micro_batches_per_rank: int,
    exclusion_hashes: str | None,
    exclusion_hashes_sha256: str | None,
    max_connections_per_rank: int,
    exclusion_radius: int = 2,
    start_state: dict[str, Any] | None = None,
) -> tuple[StreamMixLoader, dict[str, Any], dict[str, Any], dict[str, Any]]:
    """Return the loader, the dataset provenance, the mixture contract and the topology."""
    rank, world_size = _rank_world()
    connections = sum(source.workers for source in sources if source.streams)
    if connections > max_connections_per_rank:
        raise ValueError(
            f"streaming sources use {connections} workers (one HTTP connection each) per rank, "
            f"above dataset.max_stream_connections_per_rank={max_connections_per_rank}"
        )
    exclusion = None
    if exclusion_hashes:
        exclusion = ExclusionHashes(exclusion_hashes, exclusion_hashes_sha256)
    elif exclusion_hashes_sha256:
        raise ValueError("exclusion_hashes_sha256 is set without exclusion_hashes")
    start_states = (start_state or {}).get("worker_states", {})
    names = tuple(source.name for source in sources)
    weights = {source.name: source.weight for source in sources}
    loaders: dict[str, Any] = {}
    provenance: dict[str, Any] = {}
    for index, source in enumerate(sources):
        source_seed = int(seed) + 1_009 * index + 7_919 * rank
        states = start_states.get(source.name) or {}
        if not source.streams:
            from .imagenet_distill import ImageNetVisionDistillDataset

            dataset = ImageNetVisionDistillDataset(str(source.imagenet_root))
            provenance[source.name] = {
                "kind": "imagenet-1k-train",
                "root": str(Path(str(source.imagenet_root)).resolve()),
                "sample_count": len(dataset),
                "exclusion_applied": False,
            }
            loaders[source.name] = ResumableMapLoader(
                dataset,
                batch_size=batch_size,
                num_workers=source.workers,
                seed=int(seed) + 1_009 * index,
                rank=rank,
                world_size=world_size,
                start_state=states.get(0) or states.get("0"),
            )
            continue
        files = resolve_source_files(source)
        provenance[source.name] = {
            "kind": "hf-stream" if source.repo else "local-files",
            "repository": source.repo,
            "revision": source.revision,
            "data_files": list(source.data_files),
            "builder": files.builder,
            "file_count": len(files.names),
            "file_inventory_sha256": files.inventory_sha256,
            "total_bytes": files.total_bytes,
            "image_key": source.image_key,
            "max_frames": source.max_frames,
            "shuffle_buffer": source.shuffle_buffer,
            "exclusion_applied": exclusion is not None,
        }
        if files.local_count:
            log.info(
                "%s: %d of %d files read from %s",
                source.name,
                files.local_count,
                len(files.names),
                source.local_dir,
            )
        stream = HFImageStream(
            source,
            files.builder,
            rank_files(files.locations, rank, world_size, source.workers),
            batch_size=batch_size,
            seed=source_seed,
            exclusion_path=str(exclusion.path) if exclusion is not None else None,
            exclusion_radius=exclusion_radius,
            start_states=states,
        )
        loaders[source.name] = DataLoader(
            stream,
            batch_size=None,
            num_workers=source.workers,
            pin_memory=True,
            persistent_workers=True,
            prefetch_factor=2,
        )
    total_rows = scheduled_totals(names, weights, batch_size, total_micro_batches_per_rank)
    contract = {
        "balance_unit": "post-decode individual_image_rows",
        "scheduler": "carry_over_apportionment_by_weight",
        "source_order": list(names),
        "weights": weights,
        "source_workers_per_rank": {source.name: source.workers for source in sources},
        "micro_batches_per_rank": int(total_micro_batches_per_rank),
        "expected_images_per_rank": total_rows,
        "expected_images_global": {name: rows * world_size for name, rows in total_rows.items()},
        "total_expected_images_global": int(batch_size)
        * int(total_micro_batches_per_rank)
        * world_size,
        "exclusion": None
        if exclusion is None
        else {
            "hash": DHASH_VERSION,
            "count": len(exclusion),
            "sha256": exclusion.sha256,
            "hamming_radius": int(exclusion_radius),
        },
    }
    topology = {
        "world_size": world_size,
        "batch_size": int(batch_size),
        "source_workers": {source.name: source.workers for source in sources},
    }
    return (
        StreamMixLoader(loaders, weights, batch_size, start_state),
        {"kind": "hf-stream-vision-distill-mixture", "sources": provenance},
        contract,
        topology,
    )
