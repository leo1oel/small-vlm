"""Compare the three matched frozen native-layer probe curves after completion."""

import argparse
import json

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt


def main():
    from pathlib import Path

    parser = argparse.ArgumentParser(__doc__)
    parser.add_argument("root", type=Path)
    args = parser.parse_args()
    labels = {
        "baseline": "Final + matched intermediate targets",
        "intermediate-only": "Matched intermediates only (L28 unsupervised)",
        "final-target": "Final + final target at every intermediate",
    }
    curves, protocols = {}, []
    for arm in labels:
        data = json.loads((args.root / arm / "imagenet-all-native-layers/results.json").read_text())
        protocols.append(
            {
                k: v
                for k, v in data["protocol"].items()
                if k not in {"checkpoint", "weights_sha256", "stage1_manifest"}
            }
        )
        curves[arm] = [
            100 * data["representations"][f"native_layer_{i:02d}"]["top1"] for i in range(1, 29)
        ]
    assert all(p == protocols[0] for p in protocols), "probe protocols differ"
    threshold = 0.9 * curves["baseline"][-1]
    summary = {
        arm: {
            "top1_percent_by_layer": curve,
            "first_layer_at_90pct_baseline_final": next(
                (i for i, value in enumerate(curve, 1) if value >= threshold), None
            ),
            "mean_top1_percent_over_28_layers": sum(curve) / 28,
        }
        for arm, curve in curves.items()
    }
    (args.root / "layer-curve-summary.json").write_text(
        json.dumps(
            {
                "threshold_top1_percent": threshold,
                "arms": summary,
                "caveat": "Single-seed 1-epoch attentive probe; earlier category readout is not proof of caption gains.",
            },
            indent=2,
        )
        + "\n"
    )
    fig, ax = plt.subplots(figsize=(10, 6), layout="constrained")
    for arm, curve in curves.items():
        ax.plot(range(1, 29), curve, marker=".", label=labels[arm])
    ax.axhline(
        threshold, color="gray", linestyle="--", linewidth=1, label="90% of baseline L28 accuracy"
    )
    ax.set(
        xlabel="Student layer",
        ylabel="ImageNet validation Top-1 (%)",
        title="Frozen native states: matched attentive probes",
        xlim=(1, 28),
        ylim=(0, 100),
    )
    ax.legend(fontsize=9)
    ax.grid(alpha=0.2)
    fig.savefig(args.root / "layer-curves.png", dpi=180)
    plt.close(fig)


if __name__ == "__main__":
    main()
