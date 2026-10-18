"""The encoder-recap samples a training stream reads, replayed without reading the shards.

Energon gives each data-loader worker of each rank a contiguous slice of the sample
index, cut into sequences of max_samples_per_sequence, and every worker reads its
sequences in an order drawn from a seeded generator (the worker's global id and
dataset.stream_seed_offset). This script builds the same slicing and the same
WebdatasetSampleLoaderDataset, with a reader that returns the global sample index
instead of reading the tar, so it lists in seconds which samples each worker reads.
encoder-recap's sample key is its 12-digit global index.

A finished run is replayed exactly: `--state <checkpoint>[:OFFSET]` reads its
energon_state_rank*.pt, whose sample loader of every worker records how many samples it
read and where it stood (the open sequences and how many were drawn), replays each worker
that many samples and checks it stands at the same place, which proves the replay. A run
not yet trained is a layout WORLD:OFFSET:SAMPLES, a world size, a stream seed offset (0
for seed 42, 1 for seed 43) and the samples each rank will consume; per worker that is
about SAMPLES / workers plus the shuffle buffer it fills and some bucketing slack, which
`--margin` widens so the set covers every sample the layout can read. The output is a
manifest of the keys read, which materialize_caption_eval_set.py --exclude-manifest
keeps out of a new evaluation set, and <output stem>-record.json the same without the keys.

  python devtools/stream_heldout.py --state <run>/checkpoint-22667 --layout 4:1:331450 \\
      --output seen.json [--wds-path <encoder-recap root>] [--workers 8]
"""

from __future__ import annotations

import argparse
import json
import math
import os
from pathlib import Path
from typing import Any

import numpy as np


class IndexReader:
    """Stands in for energon's ITarReader: sample i is just its global index."""

    def __getitem__(self, index: int) -> dict[str, Any]:
        return {"__key__": index, "__shard__": None}


def loader_states(checkpoint: Path) -> tuple[int, int, list[list[dict[str, Any]]]]:
    """(world size, workers, per rank and worker: the sample loader's saved fields)."""
    import torch

    files = sorted(checkpoint.glob("energon_state_rank*.pt"))
    if not files:
        raise SystemExit(f"{checkpoint} has no energon_state_rank*.pt")
    ranks = []
    world = workers = 0
    for path in files:
        state = torch.load(path, weights_only=False)
        world, workers = int(state["world_size"]), int(state["num_workers"])
        per_worker = []
        for worker in state["loader_state"].worker_states:
            node = worker.state.dataset_state
            while node.get("__class__") != "WebdatasetSampleLoaderDataset":
                node = (node.get("datasets") or [node.get("dataset")])[0]
            per_worker.append(node)
        ranks.append(per_worker)
    if len(ranks) != world:
        raise SystemExit(f"{checkpoint}: {len(ranks)} rank states for world size {world}")
    return world, workers, ranks


def worker_orders(
    shards: list[Any],
    world: int,
    rank: int,
    workers: int,
    offset: int,
    per_sequence: int,
    take: int | list[int],
    expected: list[dict[str, Any]] | None = None,
) -> list[np.ndarray]:
    """The first `take` global sample indices every worker of `rank` reads (`take` may
    differ per worker); with `expected` saved states, check each worker ends there."""
    from megatron.energon.flavors.webdataset.sample_loader import WebdatasetSampleLoaderDataset
    from megatron.energon.flavors.webdataset.sharder import Sharder
    from megatron.energon.worker import WorkerConfig

    config = WorkerConfig(rank=rank, world_size=world, num_workers=workers, seed_offset=offset)
    offsets = Sharder.shard_workers(
        shards, worker_config=config, max_samples_per_sequence=per_sequence
    )
    takes = take if isinstance(take, list) else [take] * workers
    orders = []
    for worker in range(workers):
        loader = WebdatasetSampleLoaderDataset(
            join_readers=[IndexReader()],
            workers_sample_slice_offsets=offsets,
            worker_config=config,
            shuffle_over_epochs=1,
            parallel_slice_iters=16,  # energon's training default (BaseWebdatasetFactory.build)
        )
        config.worker_activate(0, override_global_rank=rank * workers + worker)
        try:
            seen = []
            for sample in loader:
                seen.append(sample.data[0]["__key__"])
                if len(seen) >= takes[worker]:
                    break
        finally:
            config.worker_deactivate()
        if expected is not None:
            saved = expected[worker]
            now = [(s.index, s.current) for s in loader._active_slice_state if s is not None]
            then = [(s.index, s.current) for s in saved["_active_slice_state"] if s is not None]
            if (
                loader._sample_count != saved["_sample_count"]
                or loader._pending_slices_offset != saved["_pending_slices_offset"]
                or now != then
            ):
                raise RuntimeError(
                    f"replay of rank {rank} worker {worker} does not reach the saved state: "
                    f"{loader._sample_count} vs {saved['_sample_count']} samples, "
                    f"{loader._pending_slices_offset} vs {saved['_pending_slices_offset']} sequences"
                )
        orders.append(np.asarray(seen, dtype=np.int64))
    return orders


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--layout", action="append", default=[], help="WORLD:OFFSET:SAMPLES")
    parser.add_argument(
        "--state", action="append", default=[], help="a run's checkpoint dir[:OFFSET]"
    )
    parser.add_argument(
        "--wds-path",
        default=os.path.join(os.environ.get("VLM_DATASETS", "."), "encoder-recap-clean-v1"),
    )
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--max-samples-per-sequence", type=int, default=100)
    parser.add_argument("--shuffle-buffer", type=int, default=2000)
    parser.add_argument("--margin", type=float, default=0.15)
    parser.add_argument("--slack", type=int, default=500, help="bucketing and skipped samples")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    from megatron.energon.worker import WorkerConfig

    from vlm.data.energon_wds import manifest_shard_layout

    # The replay runs outside data-loader workers; energon only checks that it is inside one.
    WorkerConfig.assert_worker = lambda self: None  # type: ignore[method-assign]
    layout = manifest_shard_layout(args.wds_path)
    if layout is None:
        raise SystemExit(f"{args.wds_path} has no encoder-recap pipeline manifest")
    _, shards = layout
    total = sum(shard.count for shard in shards)
    seen = np.zeros(total, dtype=bool)
    summary: list[dict[str, Any]] = []
    for spec in args.state:
        path, _, offset_text = spec.partition(":")
        offset = int(offset_text or 0)
        world, workers, ranks = loader_states(Path(path))
        before = int(seen.sum())
        for rank, saved in enumerate(ranks):
            takes = [int(worker["_sample_count"]) for worker in saved]
            for order in worker_orders(
                shards,
                world,
                rank,
                workers,
                offset,
                args.max_samples_per_sequence,
                takes,
                expected=saved,
            ):
                seen[order] = True
        summary.append(
            {
                "checkpoint": path,
                "world": world,
                "workers": workers,
                "stream_seed_offset": offset,
                "samples_read": sum(int(w["_sample_count"]) for r in ranks for w in r),
                "replay_checked": True,
                "new_keys": int(seen.sum()) - before,
            }
        )
        print(f"[heldout] state {spec}: {summary[-1]}", flush=True)
    for spec in args.layout:
        world, offset, samples = (int(x) for x in spec.split(":"))
        take = math.ceil((1 + args.margin) * samples / args.workers)
        take += args.shuffle_buffer + args.slack
        before = int(seen.sum())
        for rank in range(world):
            for order in worker_orders(
                shards, world, rank, args.workers, offset, args.max_samples_per_sequence, take
            ):
                seen[order] = True
        summary.append(
            {
                "world": world,
                "workers": args.workers,
                "stream_seed_offset": offset,
                "samples_per_rank": samples,
                "read_per_worker": take,
                "new_keys": int(seen.sum()) - before,
            }
        )
        print(f"[heldout] layout {spec}: {summary[-1]}", flush=True)
    keys = np.flatnonzero(seen)
    manifest = {
        "dataset": str(args.wds_path),
        "selection_kind": "samples training streams read (stream_heldout.py)",
        "total_samples": total,
        "streams": summary,
        "max_samples_per_sequence": args.max_samples_per_sequence,
        "shuffle_buffer": args.shuffle_buffer,
        "margin": args.margin,
        "seen_fraction": round(len(keys) / total, 4),
        "samples": [{"key": f"{int(k):012d}"} for k in keys],
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(manifest) + "\n")
    # The same record without the key list, small enough for experiments.py collect.
    record = {key: value for key, value in manifest.items() if key != "samples"}
    record["keys_read"] = len(keys)
    args.output.with_name(args.output.stem + "-record.json").write_text(
        json.dumps(record, indent=2) + "\n"
    )
    print(f"[heldout] {len(keys)} of {total} samples read ({manifest['seen_fraction']:.1%})")


if __name__ == "__main__":
    main()
