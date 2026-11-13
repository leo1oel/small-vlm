"""Training curves of P, A and M from their final checkpoints' trainer_state.json (README, Results).

  python experiments/2026-11-10-p-early-read-arms/training_curves.py <P state> <A state> <M state>

Writes figures/training-ce.png: the two-pass caption CE per step as a 200-step running mean
(left) and A - P, M - P on those means (right), and prints each run's summary row.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

HERE = Path(__file__).resolve().parent
WINDOW = 200
# The first steps sit far off both scales (step-1 CE 12.4 for P, 8.2-8.3 for A and M).
START = 1000
# Categorical slots 1-3 of the dataviz reference palette, validated for light mode; every
# line is direct-labelled, since slot 3 sits below 3:1 contrast on the surface.
RUNS = (("P", "#2a78d6"), ("A", "#eb6834"), ("M", "#1baf7a"))
INK, MUTED, GRID = "#1f1f1e", "#6b6a64", "#e4e3df"


def load(path: str) -> dict[str, np.ndarray]:
    rows = [
        r for r in json.loads(Path(path).read_text())["log_history"] if "caption_two_pass_ce" in r
    ]
    return {
        "step": np.array([r["step"] for r in rows]),
        "ce": np.array([r["caption_two_pass_ce"] for r in rows]),
        "step_time": np.array([r["step_time_s"] for r in rows if "step_time_s" in r]),
        "tokens": np.array([rows[-1]["num_input_tokens_seen"]]),
    }


def running_mean(x: np.ndarray) -> np.ndarray:
    kernel = np.ones(WINDOW) / WINDOW
    return np.convolve(x, kernel, mode="valid")


def style(ax) -> None:
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(MUTED)
    ax.tick_params(colors=MUTED, labelsize=9)
    ax.grid(axis="y", color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)


def main() -> None:
    data = {name: load(path) for (name, _), path in zip(RUNS, sys.argv[1:4], strict=True)}
    for name, d in data.items():
        ce = d["ce"]
        print(
            f"{name}: steps {len(ce)}, step-1 CE {ce[0]:.4f}, mean steps 1-1000 {ce[:1000].mean():.4f}, "
            f"last 1000 {ce[-1000:].mean():.4f}, tokens {int(d['tokens'][0])}, "
            f"median step {np.median(d['step_time']):.3f} s"
        )
    steps = data["P"]["step"][WINDOW - 1 :]
    means = {name: running_mean(d["ce"]) for name, d in data.items()}
    fig, (left, right) = plt.subplots(1, 2, figsize=(10, 3.8), dpi=150)
    for name, color in RUNS:
        left.plot(steps, means[name], color=color, linewidth=1.6, label=name)
        left.annotate(
            name,
            (steps[-1], means[name][-1]),
            xytext=(6, (RUNS.index((name, color)) - 1) * 9),
            textcoords="offset points",
            color=INK,
            fontsize=9,
            va="center",
        )
    left.set_ylim(1.3, 2.0)
    left.set_title(
        f"Two-pass caption CE, {WINDOW}-step running mean, from step {START:,}",
        color=INK,
        fontsize=10,
        loc="left",
    )
    right.axhline(0.0, color=MUTED, linewidth=0.8)
    for name, color in RUNS[1:]:
        diff = means[name] - means["P"]
        right.plot(steps, diff, color=color, linewidth=1.6, label=f"{name} - P")
        right.annotate(
            f"{name} - P",
            (steps[-1], diff[-1]),
            xytext=(6, 0),
            textcoords="offset points",
            color=INK,
            fontsize=9,
            va="center",
        )
    right.set_ylim(-0.005, 0.035)
    right.set_title(
        "Difference from P on the same steps (nats)", color=INK, fontsize=10, loc="left"
    )
    for ax in (left, right):
        ax.set_xlim(START, steps[-1])
        style(ax)
        ax.set_xlabel("optimizer step", color=MUTED, fontsize=9)
        ax.legend(frameon=False, fontsize=9, loc="upper right", labelcolor=INK)
    fig.tight_layout()
    out = HERE / "figures/training-ce.png"
    out.parent.mkdir(exist_ok=True)
    fig.savefig(out, facecolor="#fcfcfb")
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
