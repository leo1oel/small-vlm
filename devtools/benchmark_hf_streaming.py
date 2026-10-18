"""Measure Hugging Face `datasets` streaming as a Stage-2 data source, without a GPU.

The three loader measurements of the campaign design (section 5.3 steps 2-4), run against
a pinned revision of lmms-lab/LLaVA-ReCap-CC12M (943 parquet files) so they can be set
against devtools/benchmark_data_loader.py's numbers for the same rank on Azure and on
local disk (`benchmark_streaming_sources.slurm` runs all of them in one job):

  throughput  one rank streams through a StatefulDataLoader with --workers workers for
              --duration seconds, decoding every image as training would; one JSON line
              per --interval with samples/s, payload MB/s (image + caption bytes), node
              network receive MB/s, and the Hub requests and HTTP 429s the workers made.
  resume      2 ranks x 2 workers (split_dataset_by_node): each rank reads 2 x --half
              samples uninterrupted, then again with a StatefulDataLoader state saved after
              --half samples and restored into a fresh loader; reports whether the second
              half's sample ids match, with and without .shuffle().
  split       rank 0 of world sizes 4, 8 and 16: the shards it is given, and the bytes
              its loader downloads per sample it keeps (`datasets` hands every rank every
              shard, keeping one sample in world_size, unless the shard count divides).

The verdict follows the design's rule: streaming is acceptable for training only if one
rank sustains at least twice what it consumes (--consumption samples/s per rank, 38 for
the 0.6B default-lever run) with no 429s, and resume is exact.

Needs torchdata (StatefulDataLoader), which the training env does not ship; the launcher
installs it into a scratch --target directory and puts that on PYTHONPATH.

  python devtools/benchmark_hf_streaming.py throughput --duration 600 --out <dir>
"""

from __future__ import annotations

import argparse
import io
import json
import multiprocessing as mp
import os
import sys
import time
from pathlib import Path
from typing import Any

REPO = "lmms-lab/LLaVA-ReCap-CC12M"
REVISION = "45e2e1fa96161ccbc1415074c843347a8f3315e6"
SHARDS = 943

# Hub HTTP counters shared with forked loader workers: requests, 429s, other errors.
_COUNTS = mp.get_context("fork").Array("q", 3)


def count_hub_requests() -> None:
    """Count every request the huggingface_hub client makes, in this process and in the
    loader workers forked from it."""
    import huggingface_hub
    from huggingface_hub.utils._http import default_client_factory

    def on_response(response: Any) -> None:
        with _COUNTS.get_lock():
            _COUNTS[0] += 1
            if response.status_code == 429:
                _COUNTS[1] += 1
            elif response.status_code >= 400:
                _COUNTS[2] += 1

    def factory() -> Any:
        client = default_client_factory()
        client.event_hooks["response"].append(on_response)
        return client

    huggingface_hub.set_client_factory(factory)


def hub_counts() -> dict[str, int]:
    with _COUNTS.get_lock():
        return {"requests": _COUNTS[0], "http_429": _COUNTS[1], "http_errors": _COUNTS[2]}


def network_rx_bytes() -> int:
    """Bytes received on every non-loopback interface (node-wide)."""
    total = 0
    for line in Path("/proc/net/dev").read_text().splitlines()[2:]:
        name, fields = line.split(":", 1)
        if name.strip() != "lo":
            total += int(fields.split()[0])
    return total


def stream(shuffle: bool = False, seed: int = 42) -> Any:
    """The streamed dataset with raw image bytes, so payload sizes can be recorded."""
    from datasets import Image, load_dataset

    dataset = load_dataset(REPO, revision=REVISION, split="train", streaming=True)
    dataset = dataset.cast_column("image", Image(decode=False))
    if shuffle:
        dataset = dataset.shuffle(seed=seed, buffer_size=1000)
    return dataset


def decode(row: dict[str, Any]) -> dict[str, Any]:
    """What a loader worker does per sample besides fetching: decode the image."""
    from PIL import Image as PILImage

    data = row["image"]["bytes"] or b""
    with PILImage.open(io.BytesIO(data)) as image:
        image.convert("RGB")
    caption = next((turn["value"] for turn in row["conversations"] if turn["from"] == "gpt"), "")
    return {"id": row["id"], "payload_bytes": len(data) + len(caption.encode())}


def loader(dataset: Any, workers: int) -> Any:
    from torchdata.stateful_dataloader import StatefulDataLoader

    return StatefulDataLoader(
        dataset.map(decode, remove_columns=["image", "conversations", "data_source"]),
        batch_size=16,
        num_workers=workers,
        collate_fn=list,
    )


def throughput(args: argparse.Namespace) -> dict[str, Any]:
    start = time.time()
    deadline = start + args.duration
    samples = payload = 0
    first: tuple[float, int, int, int, dict[str, int]] | None = None
    previous = (start, 0, 0, network_rx_bytes(), hub_counts())
    window = None
    next_report = start + args.interval
    for batch in loader(stream(), args.workers):
        if first is None:
            first = (time.time(), 0, 0, network_rx_bytes(), hub_counts())
            print(json.dumps({"first_batch_after_s": round(first[0] - start, 1)}), flush=True)
        samples += len(batch)
        payload += sum(row["payload_bytes"] for row in batch)
        now = time.time()
        if now >= next_report or now >= deadline:
            current = (now, samples, payload, network_rx_bytes(), hub_counts())
            print(json.dumps({"t": round(now - start), **_rates(previous, current)}), flush=True)
            if window is None and now - start >= args.warmup:
                window = current
            previous = current
            next_report += args.interval
        if now >= deadline:
            break
    result = {
        "workers": args.workers,
        "overall": _rates(first or previous, previous),
        "steady_state": _rates(window, previous) if window and previous[0] > window[0] else None,
    }
    print(json.dumps(result), flush=True)
    return result


def _rates(before: tuple, after: tuple) -> dict[str, Any]:
    seconds = max(after[0] - before[0], 1e-9)
    samples = after[1] - before[1]
    return {
        "seconds": round(seconds, 1),
        "samples_per_s": round(samples / seconds, 1),
        "payload_mb_per_s": round((after[2] - before[2]) / seconds / 1e6, 2),
        "payload_kb_per_sample": round((after[2] - before[2]) / max(samples, 1) / 1e3, 1),
        "node_rx_mb_per_s": round((after[3] - before[3]) / seconds / 1e6, 2),
        **{key: after[4][key] - before[4][key] for key in after[4]},
    }


def resume(args: argparse.Namespace) -> dict[str, Any]:
    from datasets.distributed import split_dataset_by_node

    def ids(dataset_loader: Any, count: int) -> list[str]:
        out: list[str] = []
        for batch in dataset_loader:
            out += [row["id"] for row in batch]
            if len(out) >= count:
                return out[:count]
        return out

    results: dict[str, Any] = {}
    for shuffle in (False, True):
        for rank in range(2):

            def build(rank: int = rank, shuffle: bool = shuffle) -> Any:
                return split_dataset_by_node(stream(shuffle), rank=rank, world_size=2)

            started = time.time()
            uninterrupted = ids(loader(build(), 2), 2 * args.half)
            first_loader = loader(build(), 2)
            head = ids(first_loader, args.half)
            state = first_loader.state_dict()
            del first_loader
            restored = loader(build(), 2)
            restored.load_state_dict(state)
            tail = ids(restored, args.half)
            expected = uninterrupted[args.half :]
            row = {
                "shuffle": shuffle,
                "rank": rank,
                "head_matches": head == uninterrupted[: args.half],
                "resumed_tail_exact": tail == expected,
                "resumed_tail_overlap": round(
                    len(set(tail) & set(expected)) / max(len(expected), 1), 4
                ),
                "resumed_repeats_head": len(set(tail) & set(head)),
                "seconds": round(time.time() - started, 1),
                **hub_counts(),
            }
            print(json.dumps(row), flush=True)
            results[f"shuffle={shuffle},rank={rank}"] = row
    return results


def split(args: argparse.Namespace) -> dict[str, Any]:
    from datasets.distributed import split_dataset_by_node

    results: dict[str, Any] = {}
    for world_size in (4, 8, 16):
        dataset = split_dataset_by_node(stream(), rank=0, world_size=world_size)
        before_rx, before = network_rx_bytes(), hub_counts()
        started = time.time()
        kept = payload = 0
        for batch in loader(dataset, 0):
            kept += len(batch)
            payload += sum(item["payload_bytes"] for item in batch)
            if kept >= args.samples:
                break
        rx = network_rx_bytes() - before_rx
        after = hub_counts()
        row = {
            "world_size": world_size,
            "shards_divide": SHARDS % world_size == 0,
            "rank0_n_shards": dataset.n_shards,
            "kept_samples": kept,
            "payload_kb_per_kept_sample": round(payload / max(kept, 1) / 1e3, 1),
            "node_rx_kb_per_kept_sample": round(rx / max(kept, 1) / 1e3, 1),
            "requests": after["requests"] - before["requests"],
            "seconds": round(time.time() - started, 1),
        }
        print(json.dumps(row), flush=True)
        results[str(world_size)] = row
    return results


def verdict(results: dict[str, Any], consumption: float) -> dict[str, Any]:
    steady = (results.get("throughput") or {}).get("steady_state") or {}
    rate = steady.get("samples_per_s")
    resume_rows = (results.get("resume") or {}).values()
    checks = {
        "rank_rate_at_least_2x_consumption": rate is not None and rate >= 2 * consumption,
        "no_http_429": all(
            (part or {}).get("http_429", 0) == 0 for part in [steady, *(row for row in resume_rows)]
        ),
        "resume_exact": bool(resume_rows) and all(row["resumed_tail_exact"] for row in resume_rows),
    }
    return {
        "consumption_samples_per_s_per_rank": consumption,
        "rank_samples_per_s": rate,
        **checks,
        "hf_streaming_acceptable": all(checks.values()),
    }


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument(
        "steps",
        nargs="*",
        default=["throughput", "resume", "split"],
        choices=["throughput", "resume", "split"],
    )
    parser.add_argument("--duration", type=float, default=600)
    parser.add_argument("--warmup", type=float, default=120)
    parser.add_argument("--interval", type=float, default=30)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--half", type=int, default=5000, help="resume: samples per half")
    parser.add_argument("--samples", type=int, default=200, help="split: samples per world size")
    parser.add_argument("--consumption", type=float, default=38.0)
    parser.add_argument("--out", type=Path, required=True, help="directory for results.json")
    args = parser.parse_args()
    count_hub_requests()
    args.out.mkdir(parents=True, exist_ok=True)
    results: dict[str, Any] = {"repo": REPO, "revision": REVISION}
    for step in args.steps:
        print(json.dumps({"step": step}), flush=True)
        results[step] = {"throughput": throughput, "resume": resume, "split": split}[step](args)
        (args.out / "results.json").write_text(json.dumps(results, indent=1) + "\n")
    results["verdict"] = verdict(results, args.consumption)
    print(json.dumps({"verdict": results["verdict"]}), flush=True)
    (args.out / "results.json").write_text(json.dumps(results, indent=1) + "\n")


if __name__ == "__main__":
    main()
    # The measurements leave loaders they stopped early with live worker processes, which
    # keep the interpreter from exiting; everything is written by now.
    sys.stdout.flush()
    os._exit(0)
