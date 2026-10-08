"""Render the matched ARM-C tower-learning-rate causal controls.

This plot intentionally treats held-out representation diagnostics and caption
outcomes as separate evidence.  The former traces where a transient collapse
starts; the latter checks whether preserving geometry trades away useful
caption learning.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any


@dataclass(frozen=True)
class Arm:
    key: str
    label: str
    color: str
    marker: str
    manifold: Path
    trainer: Path
    recap: Path
    capeval: Path


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    root = Path("/gpfs/scrubbed/jiawei/vision-distill-stage1")
    controls = root / "caption-armc-external-tower-lr-controls-20260827"
    analysis = root / "caption-interface-analysis/tower-lr-controls-20260827"
    capeval = root / "capeval/judgments"
    for key, run_name, analysis_name, capeval_name in (
        ("lr0", "lr0-current-full", "tower-lr0-current", "armc-tower-lr0-current"),
        (
            "lr0p1",
            "lr0p1-corrected-full",
            "tower-lr0p1-corrected",
            "armc-tower-lr0p1-corrected",
        ),
        ("lr1", "lr1-current-full", "tower-lr1-current", "armc-tower-lr1-current"),
    ):
        run = controls / run_name
        parser.add_argument(
            f"--{key}-manifold",
            type=Path,
            default=analysis / analysis_name / "caption_manifold_trajectory_data.json",
        )
        parser.add_argument(
            f"--{key}-trainer",
            type=Path,
            default=run / "checkpoint-22667/trainer_state.json",
        )
        parser.add_argument(
            f"--{key}-recap",
            type=Path,
            default=run / "eval/checkpoint-22667/results.json",
        )
        parser.add_argument(
            f"--{key}-capeval",
            type=Path,
            default=capeval / capeval_name / "results_summary.json",
        )
    parser.add_argument("--output-dir", type=Path, default=analysis / "combined-current")
    return parser.parse_args()


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(8 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def read_json(path: Path) -> dict[str, Any]:
    if not path.is_file():
        raise FileNotFoundError(path)
    return json.loads(path.read_text())


def arm_specs(args: argparse.Namespace) -> tuple[Arm, ...]:
    return (
        Arm(
            "lr0",
            "Tower frozen (0×)",
            "#2a9d8f",
            "o",
            args.lr0_manifold,
            args.lr0_trainer,
            args.lr0_recap,
            args.lr0_capeval,
        ),
        Arm(
            "lr0p1",
            "Tower LR 0.1×",
            "#f4a261",
            "s",
            args.lr0p1_manifold,
            args.lr0p1_trainer,
            args.lr0p1_recap,
            args.lr0p1_capeval,
        ),
        Arm(
            "lr1",
            "Tower LR 1×",
            "#e76f51",
            "D",
            args.lr1_manifold,
            args.lr1_trainer,
            args.lr1_recap,
            args.lr1_capeval,
        ),
    )


def site_series(data: dict[str, Any], site: str, metric: str) -> list[dict[str, float]]:
    rows = [row for row in data["metrics"] if row["kind"] == "external" and row["site"] == site]
    rows.sort(key=lambda row: int(row["step"]))
    if not rows:
        raise ValueError(f"no external rows for {site}")
    return [{"step": int(row["step"]), "value": float(row[metric])} for row in rows]


def final_log_row(trainer: dict[str, Any]) -> dict[str, Any]:
    rows = [row for row in trainer["log_history"] if row.get("loss") is not None]
    if not rows:
        raise ValueError("trainer state contains no loss rows")
    return max(rows, key=lambda row: int(row["step"]))


def collect(arms: tuple[Arm, ...]) -> dict[str, Any]:
    result: dict[str, Any] = {"arms": {}, "sources": {}}
    manifest_hash = None
    final_steps = set()
    token_exposures = set()
    for arm in arms:
        manifold = read_json(arm.manifold)
        trainer = read_json(arm.trainer)
        recap = read_json(arm.recap)
        capeval = read_json(arm.capeval)
        current_manifest = manifold["protocol"]["manifest_sha256"]
        if manifest_hash is None:
            manifest_hash = current_manifest
        elif current_manifest != manifest_hash:
            raise ValueError("manifold controls do not use the same ImageNet manifest")
        final = final_log_row(trainer)
        final_steps.add(int(trainer["global_step"]))
        token_exposures.add(int(final["num_input_tokens_seen"]))
        metrics = recap["metrics"]
        result["arms"][arm.key] = {
            "label": arm.label,
            "tower_top1": site_series(manifold, "tower_native", "nearest_centroid_top1"),
            "l1_top1": site_series(manifold, "lm_L1", "nearest_centroid_top1"),
            "l28_top1": site_series(manifold, "lm_L28", "nearest_centroid_top1"),
            "tower_cka_to_stage1": site_series(manifold, "tower_native", "cka_to_stage1"),
            "tower_effective_rank": site_series(manifold, "tower_native", "entropy_effective_rank"),
            "final": {
                "global_step": int(trainer["global_step"]),
                "num_input_tokens_seen": int(final["num_input_tokens_seen"]),
                "train_loss": float(final["loss"]),
                "reference_nll_correct": float(metrics["reference_nll/correct"]),
                "shuffle_nll_gap": float(metrics["reference_nll_gap/shuffled_minus_correct"]),
                "blank_nll_gap": float(metrics["reference_nll_gap/blank_minus_correct"]),
                "capeval_coverage": float(capeval["C"]),
                "capeval_precision": float(capeval["P"]),
            },
        }
        result["sources"][arm.key] = {
            name: {"path": str(path.resolve()), "sha256": sha256(path)}
            for name, path in (
                ("manifold", arm.manifold),
                ("trainer", arm.trainer),
                ("recap", arm.recap),
                ("capeval", arm.capeval),
            )
        }
    if final_steps != {22667}:
        raise ValueError(f"controls have unmatched final steps: {sorted(final_steps)}")
    # The current-code controls should be truly matched, not merely close.
    if len(token_exposures) != 1:
        raise ValueError(f"controls have unmatched token exposure: {sorted(token_exposures)}")
    result["protocol"] = {
        "manifest_sha256": manifest_hash,
        "representation_probe": (
            "deterministic ImageNet-val 100 classes x 20 images; cosine centroids fit on "
            "15/class and evaluated on disjoint 5/class"
        ),
        "caption_training": (
            "current code and EOS protocol; matched data, seed, optimizer schedule, LM LR, "
            "connector LR, 22,667 steps, and token exposure; only ARM-C tower LR differs"
        ),
        "uncertainty": "single training seed; representation probe is diagnostic",
    }
    return result


def write_json(path: Path, payload: dict[str, Any]) -> None:
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(payload, indent=2) + "\n")
    temporary.replace(path)


def render(data: dict[str, Any], arms: tuple[Arm, ...], output: Path) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D
    from matplotlib.ticker import FuncFormatter

    background = "#fffdfb"
    text = "#29242d"
    muted = "#716a74"
    grid_color = "#ded8de"
    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 10.5,
            "axes.titleweight": "bold",
            "axes.edgecolor": "#b8b0ba",
            "axes.labelcolor": text,
            "xtick.color": "#514a54",
            "ytick.color": "#514a54",
        }
    )
    figure, axes = plt.subplots(2, 3, figsize=(15, 9), facecolor=background)
    for axis in axes.flat:
        axis.set_facecolor(background)

    def trajectory(axis: Any, field: str, title: str, ylabel: str, scale: float = 1.0) -> None:
        for arm in arms:
            series = data["arms"][arm.key][field]
            axis.plot(
                [row["step"] for row in series],
                [scale * row["value"] for row in series],
                color=arm.color,
                marker=arm.marker,
                linewidth=2.25,
                markersize=5.2,
            )
        axis.set_xscale("log")
        axis.set_xlim(80, 28000)
        axis.set_xlabel("Caption-training step (log scale)")
        axis.set_ylabel(ylabel)
        axis.set_title(title, loc="left", fontsize=12.5)
        axis.grid(axis="y", color=grid_color, linewidth=0.7, alpha=0.7)
        axis.xaxis.set_major_formatter(
            FuncFormatter(
                lambda value, _pos: f"{value / 1000:g}k" if value >= 1000 else f"{value:g}"
            )
        )

    trajectory(
        axes[0, 0],
        "tower_top1",
        "A   Collapse begins inside the ARM-C tower",
        "Held-out nearest-centroid top-1 (%)",
        100.0,
    )
    axes[0, 0].set_ylim(0, 92)
    axes[0, 0].axhline(84.8, color="#9c949d", linestyle=(0, (2, 2)), linewidth=1.1)
    axes[0, 0].text(85, 86.3, "Stage-1 anchor", color=muted, fontsize=8)
    trajectory(
        axes[0, 1],
        "l1_top1",
        "B   The damage reaches the LM immediately",
        "LM L1 top-1 (%)",
        100.0,
    )
    axes[0, 1].set_ylim(0, 92)
    trajectory(
        axes[0, 2],
        "l28_top1",
        "C   Deep-LM reorganization remains",
        "LM L28 top-1 (%)",
        100.0,
    )
    axes[0, 2].set_ylim(0, 82)
    trajectory(
        axes[1, 0],
        "tower_cka_to_stage1",
        "D   Similarity to the Stage-1 geometry",
        "Centered linear CKA",
    )
    axes[1, 0].set_ylim(0, 1.04)
    trajectory(
        axes[1, 1],
        "tower_effective_rank",
        "E   Collapse is also a rank contraction",
        "Entropy effective rank",
    )
    axes[1, 1].set_ylim(0, 200)

    outcome = axes[1, 2]
    y_positions = list(range(len(arms)))
    for y, arm in zip(y_positions, arms, strict=True):
        final = data["arms"][arm.key]["final"]
        coverage = final["capeval_coverage"]
        precision = final["capeval_precision"]
        outcome.plot([coverage, precision], [y, y], color=arm.color, linewidth=2.6, alpha=0.8)
        outcome.scatter(coverage, y, color=arm.color, marker="o", s=62, zorder=3)
        outcome.scatter(precision, y, color=arm.color, marker="^", s=70, zorder=3)
        outcome.annotate(
            f"ΔNLL(shuffle) +{final['shuffle_nll_gap']:.3f}",
            (max(coverage, precision), y),
            xytext=(7, 0),
            textcoords="offset points",
            va="center",
            fontsize=8,
            color=muted,
        )
    outcome.set_yticks(y_positions, [arm.label for arm in arms])
    outcome.invert_yaxis()
    outcome.set_xlabel("CAPEval-style score (%)")
    outcome.set_title("F   Final caption trade-off", loc="left", fontsize=12.5)
    outcome.grid(axis="x", color=grid_color, linewidth=0.7, alpha=0.7)
    outcome.legend(
        handles=[
            Line2D([], [], color="#625b65", marker="o", linestyle="none", label="Coverage C"),
            Line2D([], [], color="#625b65", marker="^", linestyle="none", label="Precision P"),
        ],
        loc="lower right",
        frameon=False,
        fontsize=8.5,
    )

    figure.legend(
        handles=[
            Line2D(
                [],
                [],
                color=arm.color,
                marker=arm.marker,
                linewidth=2.4,
                label=arm.label,
            )
            for arm in arms
        ],
        loc="upper right",
        bbox_to_anchor=(0.955, 0.965),
        frameon=False,
        ncol=3,
        fontsize=9.5,
    )
    figure.suptitle(
        "Tower updates cause the dominant transient visual collapse",
        x=0.055,
        y=0.974,
        ha="left",
        fontsize=19,
        fontweight="bold",
        color=text,
    )
    figure.text(
        0.055,
        0.933,
        "Matched current-code caption runs; only the ARM-C tower learning rate changes",
        ha="left",
        fontsize=10.5,
        color=muted,
    )
    figure.text(
        0.055,
        0.018,
        (
            "Representation protocol: ImageNet-val 100 classes × 20 images; centroids fit on "
            "15/class and tested on disjoint 5/class. CKA/rank use all 2,000 images.\n"
            "Caption outcomes: fixed 12-image paired NLL diagnostic and CAPEval-style N=300. "
            "Single seed; recipe intervention, not an architecture-only causal claim."
        ),
        ha="left",
        va="bottom",
        fontsize=7.8,
        color=muted,
    )
    figure.subplots_adjust(left=0.075, right=0.96, top=0.88, bottom=0.13, hspace=0.42, wspace=0.3)
    figure.savefig(output, dpi=200, facecolor=background)
    plt.close(figure)


def main() -> None:
    args = parse_args()
    arms = arm_specs(args)
    data = collect(arms)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    data_path = args.output_dir / "tower_lr_causal_controls_data.json"
    image_path = args.output_dir / "tower_lr_causal_controls.png"
    write_json(data_path, data)
    render(data, arms, image_path)
    print(data_path.resolve())
    print(image_path.resolve())


if __name__ == "__main__":
    main()
