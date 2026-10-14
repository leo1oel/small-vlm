"""Measure how fast the Stage-2 data pipeline delivers samples, without a GPU.

Builds the processor and the energon loader the way Stage-2 training does
(`vlm.vlm.load_model` on CPU, `get_data_args`, `build_energon_train_loader` with the
config's dataset section and its `num_workers`), then forks one process per simulated
rank, each with its own energon `WorkerConfig` (ranks 0..--ranks-1 of --world-size), so
those ranks' workers read and decode at once, as in a training job. Nothing throttles the
loaders, so the result is the pipeline's ceiling, to compare with what training consumes
(docs/clusters/data.md).

Prints one JSON line per --interval with the samples/s, text tokens/s and per-interface
network receive rate over that interval, and a final line averaged over the window after
--warmup seconds (the first seconds fill the shuffle buffers). Trailing arguments are
Hydra overrides, e.g. `dataset.wds_path=yiming/encoder-recap-clean-v1` to stream from Azure.

  python devtools/benchmark_data_loader.py --ranks 1 --world-size 4 --duration 600 \\
    -cn exp-native-qwen3-siglip2-naflex-arm-e-attn-copy-continued-distill-caption-full \\
    dataset.wds_path=yiming/encoder-recap-clean-v1
"""

from __future__ import annotations

import argparse
import json
import multiprocessing as mp
import time
from pathlib import Path
from typing import Any


def network_rx_bytes() -> dict[str, int]:
    """Bytes received per interface since boot (node-wide, so other jobs' traffic counts)."""
    rx = {}
    for line in Path("/proc/net/dev").read_text().splitlines()[2:]:
        name, fields = line.split(":", 1)
        if name.strip() != "lo":
            rx[name.strip()] = int(fields.split()[0])
    return rx


def rates(
    before: tuple[float, int, int, dict[str, int]], after: tuple[float, int, int, dict[str, int]]
) -> dict[str, Any]:
    """Samples/s, tokens/s and per-interface MB/s between two (time, samples, tokens, rx)."""
    seconds = after[0] - before[0]
    network = {
        name: round((after[3][name] - before[3].get(name, 0)) / seconds / 1e6, 2)
        for name in after[3]
        if after[3][name] != before[3].get(name, 0)
    }
    return {
        "seconds": round(seconds, 1),
        "samples_per_s": round((after[1] - before[1]) / seconds, 1),
        "tokens_per_s": round((after[2] - before[2]) / seconds),
        "rx_mb_per_s": network,
    }


def run_rank(
    rank: int,
    world_size: int,
    cfg: Any,
    processor: Any,
    data_args: Any,
    counts: Any,
    deadline: float,
) -> None:
    from vlm.data.energon_dataset import WorkerConfig, build_energon_train_loader

    worker_config = WorkerConfig(
        rank=rank, world_size=world_size, num_workers=int(cfg.dataset.num_workers)
    )
    loader = build_energon_train_loader(
        cfg.dataset,
        processor,
        data_args,
        batch_size=cfg.trainer.per_device_train_batch_size,
        worker_config=worker_config,
    )
    for batch in loader:
        with counts.get_lock():
            counts[2 * rank] += int(batch["input_ids"].shape[0])
            counts[2 * rank + 1] += int(batch["attention_mask"].sum())
        if time.time() > deadline:
            break


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--ranks", type=int, default=1, help="ranks (GPUs) to run here")
    parser.add_argument("--world-size", type=int, default=4, help="ranks in the simulated job")
    parser.add_argument("--duration", type=float, default=480, help="seconds after setup")
    parser.add_argument("--warmup", type=float, default=180, help="seconds left out of the mean")
    parser.add_argument("--interval", type=float, default=30)
    parser.add_argument("-cn", "--config-name", required=True)
    parser.add_argument("overrides", nargs="*")
    args = parser.parse_args()

    from hydra import compose, initialize_config_dir

    from vlm.data.data_arguments import get_data_args
    from vlm.vlm import CONFIG_PATH, load_model

    with initialize_config_dir(config_dir=str(CONFIG_PATH), version_base=None):
        cfg = compose(config_name=args.config_name, overrides=args.overrides)
    _, processor = load_model(cfg.model, cfg.trainer)
    data_args = get_data_args(cfg.dataset, cfg.model)
    print(
        json.dumps(
            {
                "wds_path": str(cfg.dataset.wds_path),
                "ranks": args.ranks,
                "world_size": args.world_size,
                "num_workers_per_rank": int(cfg.dataset.num_workers),
            }
        ),
        flush=True,
    )

    context = mp.get_context("fork")
    counts = context.Array("q", 2 * args.ranks)
    start = time.time()
    deadline = start + args.duration
    procs = [
        context.Process(
            target=run_rank,
            args=(rank, args.world_size, cfg, processor, data_args, counts, deadline),
        )
        for rank in range(args.ranks)
    ]
    for proc in procs:
        proc.start()

    def snapshot() -> tuple[float, int, int, dict[str, int]]:
        with counts.get_lock():
            values = list(counts)
        return time.time(), sum(values[0::2]), sum(values[1::2]), network_rx_bytes()

    previous = first = snapshot()
    window_start = None
    while time.time() < deadline and any(proc.is_alive() for proc in procs):
        time.sleep(min(args.interval, max(deadline - time.time(), 0.1)))
        current = snapshot()
        print(json.dumps({"t": round(current[0] - start), **rates(previous, current)}), flush=True)
        if window_start is None and current[0] - start >= args.warmup:
            window_start = current
        previous = current
    for proc in procs:
        proc.join(timeout=120)
        if proc.is_alive():
            proc.terminate()
    if window_start is not None and previous[0] > window_start[0]:
        print(json.dumps({"steady_state": rates(window_start, previous)}), flush=True)
    print(
        json.dumps(
            {"overall": rates(first, previous), "exit_codes": [proc.exitcode for proc in procs]}
        ),
        flush=True,
    )


if __name__ == "__main__":
    main()
