"""Figures of the learned image read depth (SMA-56) from the checkpoints' read_depth_weights.json.

  uv run --no-project --with matplotlib python experiments/<id>/plot_read_depth.py \
      --arm "read depth=<run dir>" [--arm "both=<run dir>"] --output-dir experiments/<id>/figures

Writes read-depth-weights.png (the final K and V weights per text layer over the 29
image depths, one row per arm) and read-depth-expected.png (each text layer's expected
read depth at every saved checkpoint, K and V), and read-depth-summary.json.
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap

# Sequential blue, light to dark (dataviz reference palette), from a near-surface start.
BLUES = ["#f4f8fd", "#cde2fb", "#9ec5f4", "#6da7ec", "#3987e5", "#256abf", "#184f95", "#0d366b"]
INK, MUTED, GRID = "#1f1f1e", "#6b6a66", "#d9d8d4"
KINDS = (("key", "K"), ("value", "V"))


def checkpoints(run: Path) -> list[tuple[int, dict]]:
    found = []
    for path in run.glob("checkpoint-*/read_depth_weights.json"):
        data = json.loads(path.read_text())
        found.append((int(data["step"]), data))
    found.sort(key=lambda item: item[0])
    if found and found[0][0] != 0:
        found.insert(0, (0, initial(found[0][1])))
    return found


def initial(data: dict) -> dict:
    """Step-0 weights from the recorded init (checkpoint-0 carries no weights file)."""
    layers = len(data["key"])
    temperature, bias = float(data["temperature"]), float(data["init_bias"])
    rows = []
    for layer in range(layers):
        target = layer if data.get("init_depth", "native") == "native" else layers
        logits = [bias / temperature if d == target else 0.0 for d in range(layers + 1)]
        total = sum(math.exp(x) for x in logits)
        rows.append([math.exp(x) / total for x in logits])
    return {**data, "step": 0, "key": rows, "value": rows}


def expected(weights: list[list[float]]) -> list[float]:
    return [sum(d * w for d, w in enumerate(row)) for row in weights]


def summary(step: int, data: dict) -> dict:
    out: dict = {"step": step}
    for kind, name in KINDS:
        weights = data[kind]
        layers = len(weights)
        out[name] = {
            "expected_depth": [round(x, 3) for x in expected(weights)],
            "native_weight": [round(weights[i][i], 4) for i in range(layers)],
            "final_weight": [round(row[-1], 4) for row in weights],
            "mean_depth_shift": round(
                sum(e - i for i, e in enumerate(expected(weights))) / layers, 3
            ),
        }
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--arm", action="append", required=True, help="label=<run dir>")
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    arms = [(label, Path(path)) for label, path in (a.split("=", 1) for a in args.arm)]
    series = {label: checkpoints(run) for label, run in arms}
    for label, found in series.items():
        if not found:
            raise SystemExit(f"{label}: no read_depth_weights.json under its run directory")
    args.output_dir.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update(
        {
            "font.size": 9,
            "text.color": INK,
            "axes.labelcolor": INK,
            "xtick.color": MUTED,
            "ytick.color": MUTED,
            "axes.edgecolor": GRID,
        }
    )
    cmap = LinearSegmentedColormap.from_list("blues", BLUES)

    fig, axes = plt.subplots(
        len(arms), 2, figsize=(9, 4.1 * len(arms)), squeeze=False, constrained_layout=True
    )
    image = None
    for row, (label, _) in enumerate(arms):
        step, data = series[label][-1]
        for col, (kind, name) in enumerate(KINDS):
            ax = axes[row][col]
            weights = data[kind]
            layers = len(weights)
            image = ax.imshow(
                weights,
                cmap=cmap,
                vmin=0,
                vmax=1,
                aspect="auto",
                origin="lower",
                extent=(-0.5, layers + 0.5, 0.5, layers + 0.5),
                interpolation="nearest",
            )
            ax.plot([0, layers - 1], [1, layers], color=MUTED, lw=0.8, ls=(0, (3, 3)))
            ax.set_title(f"{label}: {name} weights at step {step:,}", loc="left", fontsize=10)
            ax.set_xlabel("image depth read (0 = stem, 28 = last layer)")
            ax.set_ylabel("text layer")
            ax.text(
                layers - 3, layers - 9, "dashed: native depth", color=MUTED, ha="right", fontsize=8
            )
    assert image is not None
    fig.colorbar(image, ax=axes, shrink=0.6, label="softmax weight")
    fig.savefig(args.output_dir / "read-depth-weights.png", dpi=160)
    plt.close(fig)

    fig, axes = plt.subplots(
        len(arms),
        2,
        figsize=(9, 3.6 * len(arms)),
        squeeze=False,
        sharey=True,
        constrained_layout=True,
    )
    for row, (label, _) in enumerate(arms):
        found = series[label]
        ramp = LinearSegmentedColormap.from_list("ordinal", BLUES[2:])
        for col, (kind, name) in enumerate(KINDS):
            ax = axes[row][col]
            layers = len(found[-1][1][kind])
            xs = list(range(1, layers + 1))
            ax.plot(xs, [x - 1 for x in xs], color=MUTED, lw=1, ls=(0, (3, 3)))
            ax.axhline(layers, color=MUTED, lw=1, ls=(0, (1, 2)))
            ax.text(1.2, layers - 1.6, "encoder reading (depth 28)", color=MUTED, fontsize=8)
            ax.text(layers, 2, "dashed: native depth", color=MUTED, ha="right", fontsize=8)
            for index, (step, data) in enumerate(found):
                tone = ramp(index / max(1, len(found) - 1))
                ax.plot(
                    xs,
                    expected(data[kind]),
                    color=MUTED if step == 0 else tone,
                    lw=2,
                    label="step 0 (init)" if step == 0 else f"step {step:,}",
                )
            ax.set_title(f"{label}: expected {name} read depth", loc="left", fontsize=10)
            ax.set_xlabel("text layer")
            ax.set_ylabel("expected image depth")
            ax.grid(color=GRID, lw=0.5)
            ax.set_axisbelow(True)
        axes[row][1].legend(frameon=False, fontsize=8, loc="upper left", bbox_to_anchor=(0, 0.92))
    fig.savefig(args.output_dir / "read-depth-expected.png", dpi=160)
    plt.close(fig)

    (args.output_dir / "read-depth-summary.json").write_text(
        json.dumps(
            {label: [summary(s, d) for s, d in found] for label, found in series.items()}, indent=1
        )
        + "\n"
    )


if __name__ == "__main__":
    main()
