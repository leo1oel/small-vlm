#!/usr/bin/env python3
"""Validate and plot completed strict-native MMVP fusion-window runs."""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
from typing import Any

MODELS = {
    "neo10_2": "NEO1.0-2B",
    "neo10_9": "NEO1.0-9B",
    "neo15_2": "NEO1.5-2B",
    "neo15_9": "NEO1.5-9B",
    "sail": "SAIL-7B",
    "gemma12": "Gemma-4-12B-it",
    "mono": "Mono-InternVL-2B",
    "eve2": "EVE-7B-HD-v2.0",
    "fuyu": "Fuyu-8B",
}

COLORS = {
    "neo10_2": "#7a5195",
    "neo10_9": "#bc5090",
    "neo15_2": "#ef5675",
    "neo15_9": "#ff764a",
    "sail": "#ffa600",
    "gemma12": "#2f4b7c",
    "mono": "#00876c",
    "eve2": "#1f9eb7",
    "fuyu": "#665191",
}


def _read_csv(path: Path) -> list[dict[str, Any]]:
    with path.open(newline="") as handle:
        return [dict(row) for row in csv.DictReader(handle)]


def _write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    with path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def _interval(value: float, interval: list[float]) -> str:
    return f"{value:.3f} [{interval[0]:.3f}, {interval[1]:.3f}]"


def load_results(root: Path) -> tuple[dict[str, list[dict[str, float]]], list[dict[str, Any]]]:
    summaries: dict[str, list[dict[str, float]]] = {}
    metrics_rows = []
    script_hashes = set()
    protocol_fingerprints = set()
    for tag, label in MODELS.items():
        model_dir = root / tag
        metadata = json.loads((model_dir / "metadata.json").read_text())
        if metadata.get("status") != "complete" or metadata.get("pair_count") != 150:
            raise RuntimeError(f"{tag}: result is not a complete 150-pair run")
        layers = int(metadata["num_layers"])
        depths = metadata["depths"]
        if depths != list(range(layers + 1)):
            raise RuntimeError(f"{tag}: non-contiguous depth sweep {depths}")
        script_hashes.add(metadata["script_sha256"])
        protocol_fingerprints.add(json.dumps(metadata["protocol"], sort_keys=True))

        summary = _read_csv(model_dir / "summary.csv")
        if len(summary) != 2 * (layers + 1):
            raise RuntimeError(f"{tag}: expected {2 * (layers + 1)} summary rows")
        converted = []
        for row in summary:
            converted.append(
                {
                    "regime": row["regime"],
                    "depth": int(row["depth"]),
                    "normalized_depth": float(row["normalized_depth"]),
                    "accuracy": float(row["accuracy"]),
                    "pair_accuracy": float(row["pair_accuracy"]),
                    "paired_image_signal": float(row["paired_image_signal"]),
                    "paired_image_signal_ci95_low": float(row["paired_image_signal_ci95_low"]),
                    "paired_image_signal_ci95_high": float(row["paired_image_signal_ci95_high"]),
                    "retained_signal": float(row["retained_signal"]),
                }
            )
        summaries[tag] = converted

        metrics = json.loads((model_dir / "fusion_metrics.json").read_text())
        intact = next(row for row in converted if row["regime"] == "prefix" and row["depth"] == 0)
        full = next(
            row for row in converted if row["regime"] == "prefix" and row["depth"] == layers
        )
        metrics_rows.append(
            {
                "tag": tag,
                "model": label,
                "family": metadata["model"]["family"],
                "layers": layers,
                "intact_item_accuracy": metrics["intact_accuracy"],
                "intact_pair_accuracy": metrics["intact_pair_accuracy"],
                "full_cut_item_accuracy": metrics["full_cut_accuracy"],
                "full_cut_pair_accuracy": metrics["full_cut_pair_accuracy"],
                "pair_accuracy_drop": (
                    metrics["intact_pair_accuracy"] - metrics["full_cut_pair_accuracy"]
                ),
                "intact_paired_image_signal": metrics["intact_paired_image_signal"],
                "intact_signal_ci95_low": intact["paired_image_signal_ci95_low"],
                "intact_signal_ci95_high": intact["paired_image_signal_ci95_high"],
                "full_cut_paired_image_signal": metrics["full_cut_paired_image_signal"],
                "full_cut_signal_ci95_low": full["paired_image_signal_ci95_low"],
                "full_cut_signal_ci95_high": full["paired_image_signal_ci95_high"],
                "timing_identifiable": intact["paired_image_signal_ci95_low"] > 0,
                "d20": metrics["d20"],
                "d20_ci95_low": metrics["d20_ci95"][0],
                "d20_ci95_high": metrics["d20_ci95"][1],
                "d50": metrics["d50"],
                "d50_ci95_low": metrics["d50_ci95"][0],
                "d50_ci95_high": metrics["d50_ci95"][1],
                "d80": metrics["d80"],
                "d80_ci95_low": metrics["d80_ci95"][0],
                "d80_ci95_high": metrics["d80_ci95"][1],
                "isotonic_rmse": metrics["isotonic_rmse"],
            }
        )
    if len(script_hashes) != 1:
        raise RuntimeError(f"full runs used different scripts: {sorted(script_hashes)}")
    if len(protocol_fingerprints) != 1:
        raise RuntimeError("full runs used different protocol metadata")
    return summaries, metrics_rows


def render_figure(
    summaries: dict[str, list[dict[str, float]]],
    metrics_rows: list[dict[str, Any]],
    output: Path,
) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams.update(
        {
            "font.size": 10,
            "axes.titlesize": 12,
            "axes.labelsize": 10,
            "legend.fontsize": 8,
            "figure.dpi": 150,
            "savefig.dpi": 300,
        }
    )
    figure, axes = plt.subplots(2, 2, figsize=(14, 10), constrained_layout=True)
    metrics_by_tag = {row["tag"]: row for row in metrics_rows}

    for tag, label in MODELS.items():
        color = COLORS[tag]
        suffix = [row for row in summaries[tag] if row["regime"] == "suffix"]
        prefix = [row for row in summaries[tag] if row["regime"] == "prefix"]
        if metrics_by_tag[tag]["timing_identifiable"]:
            axes[0, 0].plot(
                [row["normalized_depth"] for row in suffix],
                [row["retained_signal"] for row in suffix],
                label=label,
                color=color,
                linewidth=2,
            )
            axes[0, 1].plot(
                [row["normalized_depth"] for row in prefix],
                [row["retained_signal"] for row in prefix],
                label=label,
                color=color,
                linewidth=2,
            )
        intact_pair = prefix[0]["pair_accuracy"]
        axes[1, 0].plot(
            [row["normalized_depth"] for row in prefix],
            [100 * (intact_pair - row["pair_accuracy"]) for row in prefix],
            label=label,
            color=color,
            linewidth=2,
        )

    axes[0, 0].set_title(
        "A. Early layers allowed; later text→image attention cut\n"
        "(identifiable intact visual signal only)"
    )
    axes[0, 0].set_ylabel("Retained paired-image signal")
    axes[0, 1].set_title(
        "B. Early text→image attention cut; late layers allowed\n"
        "(identifiable intact visual signal only)"
    )
    axes[0, 1].set_ylabel("Retained paired-image signal")
    axes[1, 0].set_title("C. Prefix-cut drop in forced-choice MMVP pair accuracy")
    axes[1, 0].set_ylabel("Pair-accuracy drop (percentage points)")
    for axis in (axes[0, 0], axes[0, 1], axes[1, 0]):
        axis.set_xlabel("Normalized decoder boundary d/L")
        axis.axhline(0, color="#999999", linewidth=0.8)
        axis.grid(alpha=0.2)
        axis.set_xlim(0, 1)
    axes[0, 0].axhline(1, color="#999999", linewidth=0.8, linestyle="--")
    axes[0, 1].axhline(1, color="#999999", linewidth=0.8, linestyle="--")

    forest = axes[1, 1]
    y_positions = list(range(len(metrics_rows)))
    markers = {"d20": "o", "d50": "D", "d80": "s"}
    offsets = {"d20": -0.20, "d50": 0.0, "d80": 0.20}
    for metric_name in ("d20", "d50", "d80"):
        selected = [row for row in metrics_rows if row["timing_identifiable"]]
        values = [float(row[metric_name]) for row in selected]
        lower = [
            value - float(row[f"{metric_name}_ci95_low"])
            for value, row in zip(values, selected, strict=True)
        ]
        upper = [
            float(row[f"{metric_name}_ci95_high"]) - value
            for value, row in zip(values, selected, strict=True)
        ]
        forest.errorbar(
            values,
            [
                y_positions[metrics_rows.index(row)] + offsets[metric_name]
                for row in selected
            ],
            xerr=[lower, upper],
            fmt=markers[metric_name],
            capsize=2,
            linewidth=1,
            markersize=5,
            label=metric_name.upper(),
        )
    forest.set_title("D. Suffix fusion-depth thresholds (pair bootstrap 95% CI)")
    forest.set_xlabel("Normalized decoder depth")
    forest.set_xlim(0, 1)
    forest.set_yticks(y_positions, [row["model"] for row in metrics_rows])
    forest.invert_yaxis()
    forest.grid(axis="x", alpha=0.2)
    forest.legend(loc="upper left", ncols=3, frameon=False)

    handles, labels = axes[1, 0].get_legend_handles_labels()
    figure.legend(handles, labels, loc="outside lower center", ncols=5, frameon=False)
    figure.suptitle(
        "Strict-native decoder modality-fusion timing on MMVP\n"
        "Only text-query → image-key/value attention is intervened",
        fontsize=15,
        fontweight="bold",
    )
    figure.savefig(output.with_suffix(".png"), bbox_inches="tight")
    figure.savefig(output.with_suffix(".pdf"), bbox_inches="tight")
    plt.close(figure)


def write_report(path: Path, metrics_rows: list[dict[str, Any]]) -> None:
    lines = [
        "# Strict-native MMVP modality-fusion timing",
        "",
        "This is a forced-choice diagnostic using the pinned lmms-eval MMVP prompt, not the "
        "official free-generation score. The primary signal subtracts each item's gold A/B "
        "margin under its paired opposite image from the margin under the correct image.",
        "It estimates when answer-text states can causally access task-relevant visual "
        "evidence; it does not by itself prove that the hidden representations have become "
        "fully modality-invariant. Each checkpoint keeps its native image-before-question "
        "layout; text-first is excluded because it changes both the causal graph and the "
        "checkpoint's prompt distribution.",
        "",
        "| Model | L | Intact item | Intact pair | Full-cut pair | Pair drop | Paired-image signal (95% CI) | D20 (95% CI) | D50 (95% CI) | D80 (95% CI) | Identifiable? |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|:---:|",
    ]
    for row in metrics_rows:
        timing = (
            (
                f"{_interval(row['d20'], [row['d20_ci95_low'], row['d20_ci95_high']])} | "
                f"{_interval(row['d50'], [row['d50_ci95_low'], row['d50_ci95_high']])} | "
                f"{_interval(row['d80'], [row['d80_ci95_low'], row['d80_ci95_high']])}"
            )
            if row["timing_identifiable"]
            else "— | — | —"
        )
        lines.append(
            f"| {row['model']} | {row['layers']} | {100 * row['intact_item_accuracy']:.1f}% | "
            f"{100 * row['intact_pair_accuracy']:.1f}% | {100 * row['full_cut_pair_accuracy']:.1f}% | "
            f"{100 * row['pair_accuracy_drop']:.1f} pp | "
            f"{row['intact_paired_image_signal']:.3f} "
            f"[{row['intact_signal_ci95_low']:.3f}, {row['intact_signal_ci95_high']:.3f}] | "
            f"{timing} | "
            f"{'yes' if row['timing_identifiable'] else 'no'} |"
        )
    lines.extend(
        [
            "",
            "`D20/D50/D80` are crossings of an isotonic fit to the suffix curve, where "
            "0 means all decoder layers are cut and 1 means intact. A timing estimate is "
            "marked identifiable only when the intact paired-image signal's pair-bootstrap "
            "95% CI is strictly above zero.",
            "",
        ]
    )
    path.write_text("\n".join(lines))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path, help="Directory containing one completed subdir per tag")
    parser.add_argument("output", type=Path, help="Output basename (without extension)")
    args = parser.parse_args()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    summaries, metrics_rows = load_results(args.root)

    combined_summary = []
    for tag, rows in summaries.items():
        combined_summary.extend({"tag": tag, "model": MODELS[tag], **row} for row in rows)
    _write_csv(args.output.with_name(f"{args.output.name}_curves.csv"), combined_summary)
    _write_csv(args.output.with_name(f"{args.output.name}_metrics.csv"), metrics_rows)
    render_figure(summaries, metrics_rows, args.output)
    write_report(args.output.with_suffix(".md"), metrics_rows)
    print(f"wrote {args.output}.{{png,pdf,md}} and combined CSVs")


if __name__ == "__main__":
    main()
