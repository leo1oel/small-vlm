"""Plot matched tower-LR controls in one held-out aligned PCA gauge.

The figure is deliberately supplementary: Procrustes alignment removes global
rotations before a single reference PCA is applied, while CKA, effective rank,
and held-out classification remain the quantitative evidence.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import torch
from torch import Tensor

STEPS = (100, 500, 3000, 22667)
SITES = ("tower_native", "lm_L28")
SELECTED_SYNSETS = (
    "n01443537",  # goldfish
    "n02085620",  # Chihuahua
    "n02123045",  # tabby
    "n02391049",  # zebra
    "n02958343",  # car
    "n09472597",  # volcano
)


@dataclass(frozen=True)
class Arm:
    key: str
    label: str
    color: str
    root: Path


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    root = Path(
        "/gpfs/scrubbed/jiawei/vision-distill-stage1/"
        "caption-interface-analysis/tower-lr-controls-20260827"
    )
    parser.add_argument("--lr0-root", type=Path, default=root / "tower-lr0-current")
    parser.add_argument("--lr0p1-root", type=Path, default=root / "tower-lr0p1-corrected")
    parser.add_argument("--lr1-root", type=Path, default=root / "tower-lr1-current")
    parser.add_argument("--output-dir", type=Path, default=root / "combined-current")
    return parser.parse_args()


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(8 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def arms(args: argparse.Namespace) -> tuple[Arm, ...]:
    return (
        Arm("lr0", "Tower frozen (0×)", "#2a9d8f", args.lr0_root),
        Arm("lr0p1", "Tower LR 0.1×", "#f4a261", args.lr0p1_root),
        Arm("lr1", "Tower LR 1×", "#e76f51", args.lr1_root),
    )


def class_centroids(features: Tensor, labels: Tensor, classes: int) -> Tensor:
    result = []
    for label in range(classes):
        selected = features[labels == label]
        if selected.numel() == 0:
            raise ValueError(f"class {label} has no features")
        result.append(selected.mean(0))
    return torch.stack(result)


def procrustes_map(
    source: Tensor, target: Tensor, fit_mask: Tensor
) -> tuple[Tensor, Tensor, Tensor]:
    source = source.float()
    target = target.float()
    source_mean = source[fit_mask].mean(0, keepdim=True)
    target_mean = target[fit_mask].mean(0, keepdim=True)
    cross = (source[fit_mask] - source_mean).T @ (target[fit_mask] - target_mean)
    u, _, vh = torch.linalg.svd(cross, full_matrices=False)
    return u @ vh, source_mean, target_mean


def map_features(
    source: Tensor,
    target: Tensor,
    fit_mask: Tensor,
    values: Tensor | None = None,
) -> Tensor:
    rotation, source_mean, target_mean = procrustes_map(source, target, fit_mask)
    values = source if values is None else values.float()
    return (values.float() - source_mean) @ rotation + target_mean


def load_inputs(
    arm_list: tuple[Arm, ...], device: torch.device
) -> tuple[dict[str, Any], dict[str, dict[int, dict[str, Any]]]]:
    manifests = []
    payloads: dict[str, dict[int, dict[str, Any]]] = {}
    manifest_hash = None
    for arm in arm_list:
        manifest_path = arm.root / "balanced_imagenet_manifest.json"
        if not manifest_path.is_file():
            raise FileNotFoundError(manifest_path)
        current_hash = sha256(manifest_path)
        if manifest_hash is None:
            manifest_hash = current_hash
        elif current_hash != manifest_hash:
            raise ValueError("control manifests differ")
        manifests.append(json.loads(manifest_path.read_text()))
        payloads[arm.key] = {}
        for step in STEPS:
            path = arm.root / "features" / f"external-step{step}.pt"
            if not path.is_file():
                raise FileNotFoundError(path)
            payload = torch.load(path, map_location="cpu", weights_only=False)
            payloads[arm.key][step] = {
                "path": path,
                "labels": payload["labels"].long().to(device),
                "indices": payload["indices"].long(),
                "features": {
                    site: payload["features"][site].to(device=device, dtype=torch.float32)
                    for site in SITES
                },
                "text_L28": payload["local_text"]["text_L28"].to(
                    device=device, dtype=torch.float32
                ),
            }
    reference_indices = payloads[arm_list[0].key][STEPS[0]]["indices"]
    reference_labels = payloads[arm_list[0].key][STEPS[0]]["labels"]
    for arm in arm_list:
        for step in STEPS:
            payload = payloads[arm.key][step]
            if not torch.equal(payload["indices"], reference_indices):
                raise ValueError(f"sample order differs for {arm.key} step {step}")
            if not torch.equal(payload["labels"], reference_labels):
                raise ValueError(f"labels differ for {arm.key} step {step}")
    return {"manifest": manifests[0], "manifest_sha256": manifest_hash}, payloads


def analyze(
    arm_list: tuple[Arm, ...],
    common: dict[str, Any],
    payloads: dict[str, dict[int, dict[str, Any]]],
    device: torch.device,
) -> dict[str, Any]:
    manifest = common["manifest"]
    fit_mask = torch.tensor(
        [row["split"] == "fit" for row in manifest["rows"]],
        dtype=torch.bool,
        device=device,
    )
    eval_mask = ~fit_mask
    labels = payloads[arm_list[0].key][STEPS[0]]["labels"]
    classes = int(labels.max().item()) + 1
    class_rows = manifest["rows"][:: int(manifest["images_per_class"])]
    if len(class_rows) != classes:
        raise ValueError("manifest class count differs from feature labels")
    class_info = [
        {"index": index, "synset": row["synset"], "name": row["class_name"]}
        for index, row in enumerate(class_rows)
    ]

    coordinates: dict[str, dict[str, dict[str, Any]]] = {}
    sources: dict[str, dict[str, dict[str, str]]] = {}
    for site in SITES:
        reference = payloads["lr0"][STEPS[0]]["features"][site]
        reference_centroids = class_centroids(reference[eval_mask], labels[eval_mask], classes)
        center = reference_centroids.mean(0, keepdim=True)
        _, _, vh = torch.linalg.svd(reference_centroids - center, full_matrices=False)
        basis = vh[:2].T
        coordinates[site] = {}
        for arm in arm_list:
            coordinates[site][arm.key] = {}
            sources.setdefault(arm.key, {})
            for step in STEPS:
                payload = payloads[arm.key][step]
                source = payload["features"][site]
                mapped = map_features(source, reference, fit_mask)
                centroids = class_centroids(mapped[eval_mask], labels[eval_mask], classes)
                entry: dict[str, Any] = {"centroids": ((centroids - center) @ basis).cpu().tolist()}
                if site == "lm_L28" and step == STEPS[-1]:
                    mapped_text = map_features(
                        source,
                        reference,
                        fit_mask,
                        values=payload["text_L28"],
                    )
                    entry["text"] = ((mapped_text - center) @ basis).cpu().tolist()
                coordinates[site][arm.key][str(step)] = entry
                path = payload["path"]
                sources[arm.key][str(step)] = {
                    "path": str(path.resolve()),
                    "sha256": sha256(path),
                }
    return {
        "protocol": {
            "manifest_sha256": common["manifest_sha256"],
            "steps": list(STEPS),
            "sites": list(SITES),
            "alignment": (
                "each checkpoint is orthogonally Procrustes-aligned on centroid-fit images "
                "to frozen-tower step 100 at the same site"
            ),
            "pca": (
                "one basis per site, fit once on frozen-tower step-100 held-out class centroids; "
                "the same basis and axis limits are used across all three LR arms"
            ),
            "role": "diagnostic visualization; quantitative claims use CKA/rank/held-out top-1",
        },
        "classes": class_info,
        "selected_synsets": list(SELECTED_SYNSETS),
        "coordinates": coordinates,
        "sources": sources,
    }


def render(data: dict[str, Any], arm_list: tuple[Arm, ...], output: Path) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import numpy as np
    from matplotlib.lines import Line2D

    background = "#fffdfb"
    text_color = "#29242d"
    muted = "#716a74"
    class_colors = ("#0077b6", "#8f2d56", "#2a9d8f", "#f4a261", "#6a4c93", "#d1495b")
    step_markers = {100: "o", 500: "s", 3000: "^", 22667: "*"}
    class_by_synset = {row["synset"]: row for row in data["classes"]}
    selected = [class_by_synset[synset] for synset in SELECTED_SYNSETS]

    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 10,
            "axes.edgecolor": "#b8b0ba",
            "axes.labelcolor": text_color,
            "xtick.color": "#514a54",
            "ytick.color": "#514a54",
        }
    )
    figure, axes = plt.subplots(2, 3, figsize=(15, 9), facecolor=background)
    limits = {}
    for site in SITES:
        points = []
        for arm in arm_list:
            for step in STEPS:
                entry = data["coordinates"][site][arm.key][str(step)]
                points.extend(entry["centroids"])
                points.extend(entry.get("text", []))
        array = np.asarray(points)
        low = np.quantile(array, 0.01, axis=0)
        high = np.quantile(array, 0.99, axis=0)
        margin = np.maximum((high - low) * 0.14, 0.25)
        limits[site] = (low - margin, high + margin)

    for row_index, site in enumerate(SITES):
        for column_index, arm in enumerate(arm_list):
            axis = axes[row_index, column_index]
            axis.set_facecolor(background)
            final = np.asarray(data["coordinates"][site][arm.key][str(STEPS[-1])]["centroids"])
            axis.scatter(final[:, 0], final[:, 1], s=10, color="#c8c1c8", alpha=0.5)
            for class_row, color in zip(selected, class_colors, strict=True):
                index = class_row["index"]
                path = np.asarray(
                    [
                        data["coordinates"][site][arm.key][str(step)]["centroids"][index]
                        for step in STEPS
                    ]
                )
                for start, end in zip(path[:-1], path[1:], strict=True):
                    axis.annotate(
                        "",
                        xy=end,
                        xytext=start,
                        arrowprops={"arrowstyle": "->", "color": color, "lw": 1.5, "alpha": 0.8},
                    )
                for step, point in zip(STEPS, path, strict=True):
                    axis.scatter(
                        point[0],
                        point[1],
                        marker=step_markers[step],
                        s=75 if step == STEPS[-1] else 35,
                        color=color,
                        edgecolor="white",
                        linewidth=0.6,
                        zorder=3,
                    )
                axis.annotate(
                    class_row["name"].split(",", 1)[0],
                    path[-1],
                    xytext=(4, 3),
                    textcoords="offset points",
                    fontsize=7.2,
                    color=color,
                )
                if site == "lm_L28":
                    text_point = np.asarray(
                        data["coordinates"][site][arm.key][str(STEPS[-1])]["text"][index]
                    )
                    axis.plot(
                        [path[-1, 0], text_point[0]],
                        [path[-1, 1], text_point[1]],
                        color=color,
                        linestyle=(0, (2, 2)),
                        linewidth=0.9,
                        alpha=0.65,
                    )
                    axis.scatter(
                        text_point[0],
                        text_point[1],
                        marker="x",
                        s=30,
                        color=color,
                        linewidth=1.2,
                    )
            low, high = limits[site]
            axis.set_xlim(low[0], high[0])
            axis.set_ylim(low[1], high[1])
            axis.grid(color="#ded8de", linewidth=0.6, alpha=0.55)
            axis.set_xlabel("Aligned PC1")
            axis.set_ylabel("Aligned PC2")
            if row_index == 0:
                axis.set_title(arm.label, fontsize=12.5, fontweight="bold", color=arm.color)
            if column_index == 0:
                row_name = "ARM-C tower output" if site == "tower_native" else "LM L28 image rows"
                axis.text(
                    -0.19,
                    0.5,
                    row_name,
                    transform=axis.transAxes,
                    rotation=90,
                    ha="center",
                    va="center",
                    fontsize=11,
                    fontweight="bold",
                    color=text_color,
                )

    figure.legend(
        handles=[
            Line2D(
                [],
                [],
                marker=step_markers[step],
                color="#625b65",
                linestyle="none",
                label=(f"step {step / 1000:g}k" if step >= 1000 else f"step {step}"),
            )
            for step in STEPS
        ]
        + [
            Line2D(
                [], [], marker="x", color="#625b65", linestyle="none", label="final text prototype"
            )
        ],
        loc="upper right",
        bbox_to_anchor=(0.96, 0.96),
        frameon=False,
        ncol=5,
        fontsize=8.8,
    )
    figure.suptitle(
        "How tower learning rate changes the visual trajectory",
        x=0.055,
        y=0.975,
        ha="left",
        fontsize=19,
        fontweight="bold",
        color=text_color,
    )
    figure.text(
        0.055,
        0.935,
        "Shared held-out coordinate systems; arrows trace 100 → 500 → 3k → 22.7k",
        ha="left",
        fontsize=10.3,
        color=muted,
    )
    figure.text(
        0.055,
        0.017,
        (
            "Diagnostic only: orthogonal alignment is fit on disjoint centroid-fit images; all "
            "displayed visual centroids use held-out images. Gray = other final classes.\n"
            "Text crosses are matching final-checkpoint prompts (‘A photo of a {class}’); 2-D "
            "distance is not a substitute for high-dimensional CKA, rank, or held-out accuracy."
        ),
        ha="left",
        va="bottom",
        fontsize=7.7,
        color=muted,
    )
    figure.subplots_adjust(left=0.08, right=0.96, top=0.87, bottom=0.13, hspace=0.28, wspace=0.25)
    figure.savefig(output, dpi=200, facecolor=background)
    plt.close(figure)


def write_json(path: Path, payload: dict[str, Any]) -> None:
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(payload, indent=2) + "\n")
    temporary.replace(path)


def main() -> None:
    args = parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    arm_list = arms(args)
    common, payloads = load_inputs(arm_list, device)
    data = analyze(arm_list, common, payloads, device)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    data_path = args.output_dir / "tower_lr_aligned_pca_data.json"
    image_path = args.output_dir / "tower_lr_aligned_pca.png"
    write_json(data_path, data)
    render(data, arm_list, image_path)
    print(data_path.resolve())
    print(image_path.resolve())


if __name__ == "__main__":
    main()
