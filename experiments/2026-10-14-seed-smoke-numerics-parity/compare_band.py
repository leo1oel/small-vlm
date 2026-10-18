"""Compare a 300-step replay of the fp32 control against Tillicum's run-to-run band.

    uv run --no-sync python experiments/<id>/compare_band.py <trainer_state.json or CSV> [--reference CSV] [--out band.json]

The replay's per-step loss and grad norm come from the final checkpoint's
trainer_state.json (`log_history`, full precision) or from a CSV with step, loss and
grad_norm columns. The reference (tillicum-300-step-reference.csv next to this file)
holds Tillicum's three unchanged-code baselines A/B/C and the default-levers run, read
from W&B at full precision. The four metrics are those of docs/training-throughput.md
(Validation): mean and max relative loss difference per step, the relative difference of
the 50-step moving averages at step 300, and the mean relative grad-norm difference after
step 50. The band is the largest Tillicum-vs-Tillicum value of each metric over every
pair of the four runs; the replay passes when, against every Tillicum run, no metric
exceeds 1.5x that band (the SMA-19 rule). Stdlib only.
"""

import argparse
import csv
import itertools
import json
import math
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
STEPS = 300
TOLERANCE = 1.5


def read_reference(path: Path) -> dict[str, dict[int, tuple[float, float]]]:
    runs: dict[str, dict[int, tuple[float, float]]] = {}
    with path.open() as f:
        for row in csv.DictReader(f):
            runs.setdefault(row["run"], {})[int(row["step"])] = (
                float(row["loss"]),
                float(row["grad_norm"]),
            )
    return runs


def read_replay(path: Path) -> dict[int, tuple[float, float]]:
    if path.suffix == ".json":
        history = json.loads(path.read_text())["log_history"]
        rows = [(h["step"], h["loss"], h["grad_norm"]) for h in history if "loss" in h]
    else:
        with path.open() as f:
            rows = [(r["step"], r["loss"], r["grad_norm"]) for r in csv.DictReader(f)]
    return {int(s): (float(loss), float(g)) for s, loss, g in rows}


def metrics(
    a: dict[int, tuple[float, float]], b: dict[int, tuple[float, float]]
) -> dict[str, float]:
    steps = range(1, STEPS + 1)
    missing = [s for s in steps if s not in a or s not in b]
    if missing:
        raise ValueError(f"steps missing from a run: {missing[:5]}...")
    rel = [abs(a[s][0] - b[s][0]) / b[s][0] for s in steps]
    window = range(STEPS - 49, STEPS + 1)
    ma_a = sum(a[s][0] for s in window) / 50
    ma_b = sum(b[s][0] for s in window) / 50
    grad = [abs(a[s][1] - b[s][1]) / b[s][1] for s in steps if s > 50]
    return {
        "mean_rel_loss_pct": 100 * sum(rel) / len(rel),
        "max_rel_loss_pct": 100 * max(rel),
        "ma50_at_300_pct": 100 * abs(ma_a - ma_b) / ma_b,
        "grad_norm_after_50_pct": 100 * sum(grad) / len(grad),
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("replay", type=Path)
    parser.add_argument("--reference", type=Path, default=HERE / "tillicum-300-step-reference.csv")
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    reference = read_reference(args.reference)
    replay = read_replay(args.replay)
    values = [v for step in range(1, STEPS + 1) for v in replay.get(step, ())]
    finite = all(math.isfinite(v) for v in values)
    pairs = {
        f"{x} vs {y}": metrics(reference[x], reference[y])
        for x, y in itertools.combinations(sorted(reference), 2)
    }
    band = {k: max(p[k] for p in pairs.values()) for k in next(iter(pairs.values()))}
    against = {name: metrics(replay, run) for name, run in sorted(reference.items())}
    worst = {k: max(m[k] for m in against.values()) for k in band}
    inside = all(worst[k] <= TOLERANCE * band[k] for k in band)
    step1 = replay.get(1, (math.nan, math.nan))[0]
    passed = finite and inside and step1 <= 12.3
    result = {
        "pass": passed,
        "finite": finite,
        "step1_loss": step1,
        "band": band,
        "replay_worst": worst,
        "limit": {k: TOLERANCE * v for k, v in band.items()},
        "replay_vs": against,
        "tillicum_pairs": pairs,
    }
    text = json.dumps(result, indent=2)
    if args.out:
        args.out.write_text(text + "\n")
    print(text)
    return 0 if passed else 1


if __name__ == "__main__":
    sys.exit(main())
