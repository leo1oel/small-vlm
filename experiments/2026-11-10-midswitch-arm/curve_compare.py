"""Compare two runs' logged training curves step by step (README, Smoke).

    python experiments/2026-11-10-midswitch-arm/curve_compare.py <reference trainer_state.json> \
        <arm trainer_state.json> --steps 400 --output <summary.json>

Both runs log every optimizer step (logging_steps 1) and see the same samples at each
step when they share the seed and the slice, so the per-step loss difference is paired.
Reports, over steps 1..--steps: the first step's loss and grad norm of each, whether every
loss and grad norm is finite, the mean loss and mean grad norm in windows of 50 steps, the
50-step moving average of the loss at the last step, and the mean of the paired per-step
loss difference (arm minus reference) per window. Plain Python, no torch or numpy.
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

WINDOW = 50


def curve(path: Path, steps: int) -> dict[int, dict[str, float]]:
    history = json.loads(path.read_text())["log_history"]
    rows: dict[int, dict[str, float]] = {}
    for entry in history:
        step = int(entry.get("step", 0))
        if 1 <= step <= steps and "loss" in entry:
            rows[step] = {
                "loss": float(entry["loss"]),
                "grad_norm": float(entry.get("grad_norm", math.nan)),
                "step_time_s": float(entry.get("step_time_s", math.nan)),
                "peak_memory_allocated_gib": float(
                    entry.get("peak_memory_allocated_gib", math.nan)
                ),
            }
    missing = [s for s in range(1, steps + 1) if s not in rows]
    if missing:
        raise ValueError(f"{path}: no logged loss at {len(missing)} steps, first {missing[:5]}")
    return rows


def mean(values: list[float]) -> float:
    return sum(values) / len(values)


def summary(rows: dict[int, dict[str, float]], steps: int) -> dict:
    losses = [rows[s]["loss"] for s in range(1, steps + 1)]
    norms = [rows[s]["grad_norm"] for s in range(1, steps + 1)]
    times = [rows[s]["step_time_s"] for s in range(21, steps + 1)]
    return {
        "step1_loss": losses[0],
        "step1_grad_norm": norms[0],
        "all_finite": all(math.isfinite(v) for v in losses + norms),
        "max_grad_norm": max(norms),
        "loss_ma50_at_end": mean(losses[-WINDOW:]),
        "windows": [
            {
                "steps": [start, min(start + WINDOW - 1, steps)],
                "mean_loss": mean(losses[start - 1 : start - 1 + WINDOW]),
                "mean_grad_norm": mean(norms[start - 1 : start - 1 + WINDOW]),
            }
            for start in range(1, steps + 1, WINDOW)
        ],
        "median_step_time_s_after_20": sorted(times)[len(times) // 2] if times else math.nan,
        "peak_memory_allocated_gib": max(rows[s]["peak_memory_allocated_gib"] for s in rows),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("reference", type=Path)
    parser.add_argument("arm", type=Path)
    parser.add_argument("--steps", type=int, required=True)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    ref, arm = curve(args.reference, args.steps), curve(args.arm, args.steps)
    diff = [arm[s]["loss"] - ref[s]["loss"] for s in range(1, args.steps + 1)]
    out = {
        "reference": str(args.reference),
        "arm": str(args.arm),
        "steps": args.steps,
        "reference_summary": summary(ref, args.steps),
        "arm_summary": summary(arm, args.steps),
        "paired_loss_difference": {
            "step1": diff[0],
            "windows": [
                {
                    "steps": [start, min(start + WINDOW - 1, args.steps)],
                    "mean": mean(diff[start - 1 : start - 1 + WINDOW]),
                }
                for start in range(1, args.steps + 1, WINDOW)
            ],
            "ma50_at_end": mean(diff[-WINDOW:]),
        },
    }
    text = json.dumps(out, indent=2) + "\n"
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(text)
    print(text)


if __name__ == "__main__":
    main()
