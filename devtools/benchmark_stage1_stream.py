"""Measure the streamed Stage-1 mixture (dataset.type hf_stream_mix) for one rank, no GPU.

Builds the loader exactly as training does, from a Hydra config (default
exp-campaign-s1-arm-e-mix) as rank --rank of --world-size, and pulls microbatches of
--batch-size rows for --duration seconds, printing one JSON line per --interval: rows/s,
each source's images, payload MB, excluded and undecodable images, and the node's network
receive MB/s. Then it saves the loader state, builds a fresh loader from it as a resumed
run would, and reports the seconds to its first microbatch.

  python devtools/benchmark_stage1_stream.py mix --duration 600 --out <dir>
  python devtools/benchmark_stage1_stream.py sources --duration 120 --out <dir>

`sources` measures every streaming source alone with its configured workers, which finds
the one that limits the mix. The verdict compares the mix's sustained rows/s (after
--warmup seconds) with --need, the rows/s one rank consumes: 157 for the ImageNet
Stage-1 at 1.63 s per step of 1,024 images on four H200s.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

NEED_ROWS_PER_SECOND = 157


def network_rx_bytes() -> int:
    total = 0
    for line in Path("/proc/net/dev").read_text().splitlines()[2:]:
        name, data = line.split(":", 1)
        if name.strip() != "lo":
            total += int(data.split()[0])
    return total


def load_config(name: str, overrides: list[str]) -> Any:
    from hydra import compose, initialize_config_dir

    from vlm.vlm import CONFIG_PATH

    with initialize_config_dir(version_base=None, config_dir=str(CONFIG_PATH)):
        return compose(config_name=name, overrides=overrides)


def build(cfg: Any, sources: list[Any], batch_size: int, start_state: Any = None) -> Any:
    from vlm.data.hf_stream_distill import build_stream_mix_loader

    return build_stream_mix_loader(
        sources,
        batch_size=batch_size,
        seed=int(cfg.trainer.seed),
        total_micro_batches_per_rank=int(cfg.trainer.max_steps)
        * int(cfg.trainer.gradient_accumulation_steps),
        exclusion_hashes=cfg.dataset.exclusion_hashes,
        exclusion_hashes_sha256=cfg.dataset.exclusion_hashes_sha256,
        max_connections_per_rank=int(cfg.dataset.max_stream_connections_per_rank),
        exclusion_radius=int(cfg.dataset.exclusion_hamming_radius),
        start_state=start_state,
    )


def run(loader: Any, duration: float, interval: float, label: str, log: Any) -> dict[str, Any]:
    start = last = time.time()
    rx_start = rx_last = network_rx_bytes()
    rows = rows_last = 0
    first_batch = None
    previous = loader.state_dict()["stats"]
    records = []
    for batch in loader:
        rows += int(batch["pixel_patches"].shape[0])
        now = time.time()
        if first_batch is None:
            first_batch = now - start
        if now - last >= interval or now - start >= duration:
            rx = network_rx_bytes()
            stats = loader.state_dict()["stats"]
            record = {
                "label": label,
                "t": round(now - start, 1),
                "rows_per_s": round((rows - rows_last) / (now - last), 1),
                "net_rx_mb_per_s": round((rx - rx_last) / (now - last) / 1e6, 1),
                "sources": {
                    name: {
                        "images": values["images"] - previous[name]["images"],
                        "payload_mb": round((values["bytes"] - previous[name]["bytes"]) / 1e6, 1),
                        "excluded": values["excluded"] - previous[name]["excluded"],
                        "failed": values["failed"] - previous[name]["failed"],
                    }
                    for name, values in stats.items()
                },
            }
            print(json.dumps(record), file=log, flush=True)
            print(json.dumps(record), flush=True)
            records.append(record)
            previous, last, rows_last, rx_last = stats, now, rows, rx
        if now - start >= duration:
            break
    elapsed = time.time() - start
    return {
        "rows": rows,
        "seconds": round(elapsed, 1),
        "first_batch_s": round(first_batch or 0.0, 1),
        "net_rx_mb_per_s": round((network_rx_bytes() - rx_start) / elapsed / 1e6, 1),
        "records": records,
        "stats": loader.state_dict()["stats"],
    }


def sustained(records: list[dict[str, Any]], warmup: float) -> float:
    kept = [record["rows_per_s"] for record in records if record["t"] > warmup]
    return round(sum(kept) / len(kept), 1) if kept else 0.0


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("mode", choices=("mix", "sources"))
    parser.add_argument("--config", default="exp-campaign-s1-arm-e-mix")
    parser.add_argument("--override", action="append", default=[])
    parser.add_argument("--only", action="append", default=[], help="sources mode: these sources")
    parser.add_argument("--rank", type=int, default=0)
    parser.add_argument("--world-size", type=int, default=4)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--duration", type=float, default=600)
    parser.add_argument("--interval", type=float, default=30)
    parser.add_argument("--warmup", type=float, default=120)
    parser.add_argument("--need", type=float, default=NEED_ROWS_PER_SECOND)
    parser.add_argument("--out", required=True, type=Path)
    args = parser.parse_args()
    os.environ["RANK"], os.environ["WORLD_SIZE"] = str(args.rank), str(args.world_size)
    from vlm.data.hf_stream_distill import stream_sources_from_config

    cfg = load_config(args.config, args.override)
    sources = stream_sources_from_config(
        dict(cfg.dataset.stream_sources), int(cfg.dataset.shuffle_buffer_size)
    )
    args.out.mkdir(parents=True, exist_ok=True)
    result: dict[str, Any] = {
        "host": os.uname().nodename,
        "cpus": os.environ.get("SLURM_CPUS_PER_TASK"),
        "rank": args.rank,
        "world_size": args.world_size,
        "batch_size": args.batch_size,
        "need_rows_per_s": args.need,
    }
    with open(args.out / f"{args.mode}.jsonl", "w") as log:
        if args.mode == "sources":
            for source in sources:
                if not source.streams or (args.only and source.name not in args.only):
                    continue
                single = [type(source)(**{**source.__dict__, "weight": 1.0})]
                loader, *_ = build(cfg, single, args.batch_size)
                measured = run(loader, args.duration, args.interval, source.name, log)
                result[source.name] = {
                    "workers": source.workers,
                    "rows_per_s": sustained(measured["records"], args.warmup / 4),
                    "first_batch_s": measured["first_batch_s"],
                    "net_rx_mb_per_s": measured["net_rx_mb_per_s"],
                    "stats": measured["stats"][source.name],
                }
        else:
            loader, provenance, contract, topology = build(cfg, sources, args.batch_size)
            measured = run(loader, args.duration, args.interval, "mix", log)
            state = json.loads(json.dumps(loader.state_dict()))
            started = time.time()
            resumed, *_ = build(cfg, sources, args.batch_size, start_state=state)
            iterator = iter(resumed)
            next(iterator)
            rate = sustained(measured["records"], args.warmup)
            result.update(
                {
                    "rows_per_s": rate,
                    "times_need": round(rate / args.need, 2),
                    "first_batch_s": measured["first_batch_s"],
                    "net_rx_mb_per_s": measured["net_rx_mb_per_s"],
                    "stats": measured["stats"],
                    "resume_first_batch_s": round(time.time() - started, 1),
                    "resumed_source_rows": resumed.state_dict()["source_rows"],
                    "saved_source_rows": state["source_rows"],
                    "state_bytes": len(json.dumps(state)),
                    "contract": contract,
                    "provenance": provenance,
                    "topology": topology,
                    "verdict": (
                        "gpu-bound with margin"
                        if rate >= 2 * args.need
                        else "gpu-bound"
                        if rate >= args.need
                        else "loader-bound"
                    ),
                }
            )
    (args.out / f"{args.mode}-results.json").write_text(json.dumps(result, indent=2) + "\n")
    print(
        json.dumps(
            {key: value for key, value in result.items() if key not in ("provenance", "contract")},
            indent=2,
        )
    )
    # Streaming workers can hold sockets open past the loop; leave without waiting on them.
    os._exit(0)


if __name__ == "__main__":
    raise SystemExit(main())
