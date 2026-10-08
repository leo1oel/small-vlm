"""Render an interactive, audit-friendly Plotly report for the ARM-C study.

Run without changing the project's locked environment:

    uv run --frozen --with plotly==6.3.0 \
      python devtools/render_armc_evidence_plotly.py

The report deliberately keeps the standard fixed-12 recap protocol separate
from the 64-token read-map intervention protocol. Bootstrap intervals quantify
sample-set uncertainty only; they are not model-seed confidence intervals.
"""

from __future__ import annotations

import argparse
import base64
import hashlib
import html
import json
from pathlib import Path
from typing import Any

import numpy as np
import plotly.graph_objects as go
import plotly.io as pio
import torch
from plotly.subplots import make_subplots

ROOT = Path("/gpfs/scrubbed/jiawei/vision-distill-stage1")
STANDARD_RESULTS = {
    "siglip2": ROOT / "caption-qwen3-0.6b-siglip2-so400m-naflex-1m/eval/final-recap/results.json",
    "external_armc": ROOT / "caption-qwen3-0.6b-arm-c-encoder-1m/eval/final-recap/results.json",
    "integrated": ROOT
    / "caption-siglip2-naflex-arm-c-copy-1m-continued-distill/eval/final-recap/results.json",
    "arm_lora": ROOT / "caption-siglip2-naflex-arm-lora-r64-1m/eval/final-recap/results.json",
}
INTERFACE_ROOT = ROOT / "caption-interface-analysis"
ROTATION_RESULTS = Path("neo_report/per-layer-rotation-sweep-results.json")
NONLINEAR_512_RESULTS = Path("neo_report/nonlinear-read-transform-sweep-results.json")
NONLINEAR_4K_RESULTS = Path("neo_report/nonlinear-read-transform-4k-sweep-results.json")
ACTIVATION_CACHE = INTERFACE_ROOT / "conditioned-message-reachability-64/activations.pt"
ACTIVATION_RESULTS = INTERFACE_ROOT / "conditioned-message-reachability-64/results.json"
ACTIVATION_MANIFEST = INTERFACE_ROOT / "training-subspace-set-64/manifest.json"

DISPLAY = {
    "siglip2": "SigLIP2 encoder",
    "external_armc": "External ARM-C",
    "integrated": "Integrated ARM-C",
    "arm_lora": "Routed ARM-LoRA",
}
COLORS = {
    "siglip2": "#0F4D92",
    "external_armc": "#42949E",
    "integrated": "#767676",
    "arm_lora": "#B64342",
    "baseline": "#4D4D4D",
    "orthogonal": "#8BCF8B",
    "linear": "#B64342",
    "nonlinear_512": "#9A4D8E",
    "nonlinear_4k": "#3775BA",
    "teacher": "#0F4D92",
    "student": "#B64342",
}
PLOT_CONFIG = {
    "displaylogo": False,
    "responsive": True,
    "toImageButtonOptions": {"format": "svg", "filename": "armc-evidence-figure", "scale": 1},
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output", type=Path, default=Path("neo_report/armc-interface-evidence.html")
    )
    parser.add_argument(
        "--data-output",
        type=Path,
        default=Path("neo_report/armc-interface-evidence-data.json"),
    )
    parser.add_argument("--bootstrap-resamples", type=int, default=50_000)
    parser.add_argument("--bootstrap-seed", type=int, default=20260817)
    return parser.parse_args()


def load_json(path: Path) -> dict[str, Any]:
    if not path.is_file():
        raise FileNotFoundError(path)
    value = json.loads(path.read_text())
    if not isinstance(value, dict):
        raise TypeError(f"expected object in {path}")
    return value


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def paper_style(fig: go.Figure, *, height: int, legend: bool = True) -> go.Figure:
    fig.update_layout(
        template="none",
        paper_bgcolor="white",
        plot_bgcolor="white",
        height=height,
        margin={"l": 88, "r": 42, "t": 110, "b": 145 if legend else 72},
        font={
            "family": "Arial, Helvetica, sans-serif",
            "size": 16,
            "color": "#111111",
        },
        hoverlabel={"font": {"family": "Arial, Helvetica, sans-serif", "size": 14}},
        showlegend=legend,
        legend={
            "orientation": "h",
            "x": 0,
            "xanchor": "left",
            "y": -0.2,
            "yanchor": "top",
            "bgcolor": "rgba(0,0,0,0)",
            "borderwidth": 0,
        },
    )
    axis = {
        "showgrid": False,
        "zeroline": False,
        "showline": True,
        "linecolor": "#111111",
        "linewidth": 2,
        "ticks": "outside",
        "ticklen": 7,
        "tickwidth": 1.5,
        "tickcolor": "#111111",
        "automargin": True,
    }
    fig.update_xaxes(**axis)
    fig.update_yaxes(**axis)
    return fig


def bootstrap_summary(
    values: np.ndarray, indices: np.ndarray
) -> tuple[dict[str, float], np.ndarray]:
    boot = values[indices].mean(axis=1)
    leave_one_out = np.asarray(
        [np.delete(values, index).mean() for index in range(values.shape[0])]
    )
    summary = {
        "mean": float(values.mean()),
        "ci_low": float(np.quantile(boot, 0.025)),
        "ci_high": float(np.quantile(boot, 0.975)),
        "bootstrap_positive_fraction": float(np.mean(boot > 0)),
        "sample_positive_fraction": float(np.mean(values > 0)),
        "leave_one_out_min": float(leave_one_out.min()),
        "leave_one_out_max": float(leave_one_out.max()),
    }
    return summary, boot


def validate_standard_protocol(
    results: dict[str, dict[str, Any]],
) -> dict[str, Any]:
    anchor = results["siglip2"]["rows"]
    anchor_keys = [row["key"] for row in anchor]
    anchor_donors = [row["shuffled_donor_key"] for row in anchor]
    anchor_references = [row["reference"] for row in anchor]
    checks: dict[str, Any] = {}
    for label, result in results.items():
        rows = result["rows"]
        checks[label] = {
            "keys_match": [row["key"] for row in rows] == anchor_keys,
            "donors_match": [row["shuffled_donor_key"] for row in rows] == anchor_donors,
            "references_match": [row["reference"] for row in rows] == anchor_references,
            "num_samples": len(rows),
            "selection_kind": result.get("selection_kind"),
        }
    if not all(
        row[check]
        for row in checks.values()
        for check in ("keys_match", "donors_match", "references_match")
    ):
        raise ValueError("standard recap results do not share an exact paired protocol")
    return {"sample_keys": anchor_keys, "donor_keys": anchor_donors, "checks": checks}


def standard_bootstrap(
    results: dict[str, dict[str, Any]], resamples: int, seed: int
) -> tuple[dict[str, Any], dict[str, dict[str, np.ndarray]]]:
    sample_count = len(results["siglip2"]["rows"])
    rng = np.random.default_rng(seed)
    indices = rng.integers(0, sample_count, size=(resamples, sample_count))
    payload: dict[str, Any] = {}
    boot_means: dict[str, dict[str, np.ndarray]] = {"shuffled": {}, "blank": {}}
    for method, result in results.items():
        rows = result["rows"]
        payload[method] = {}
        for condition in ("shuffled", "blank"):
            values = np.asarray(
                [row[f"nll_{condition}"] - row["nll_correct"] for row in rows],
                dtype=np.float64,
            )
            summary, boot = bootstrap_summary(values, indices)
            summary["per_sample"] = values.tolist()
            payload[method][condition] = summary
            boot_means[condition][method] = boot
        payload[method]["correct_nll"] = float(np.mean([row["nll_correct"] for row in rows]))
    return payload, boot_means


def forest_figure(bootstrap: dict[str, Any]) -> go.Figure:
    methods = ["siglip2", "external_armc", "integrated", "arm_lora"]
    fig = make_subplots(
        rows=1,
        cols=2,
        horizontal_spacing=0.16,
        subplot_titles=("Shuffled image − correct image", "Gray image − correct image"),
    )
    for column, condition in enumerate(("shuffled", "blank"), start=1):
        for method in methods:
            item = bootstrap[method][condition]
            fig.add_trace(
                go.Scatter(
                    x=[item["mean"]],
                    y=[DISPLAY[method]],
                    mode="markers",
                    name=DISPLAY[method],
                    legendgroup=method,
                    showlegend=column == 1,
                    marker={
                        "size": 14,
                        "color": COLORS[method],
                        "line": {"color": "#111111", "width": 1.1},
                    },
                    error_x={
                        "type": "data",
                        "symmetric": False,
                        "array": [item["ci_high"] - item["mean"]],
                        "arrayminus": [item["mean"] - item["ci_low"]],
                        "thickness": 2.4,
                        "width": 7,
                        "color": COLORS[method],
                    },
                    customdata=[
                        [
                            item["ci_low"],
                            item["ci_high"],
                            item["sample_positive_fraction"],
                            item["leave_one_out_min"],
                            item["leave_one_out_max"],
                        ]
                    ],
                    hovertemplate=(
                        "<b>%{y}</b><br>mean gap=%{x:.4f}"
                        "<br>95% paired bootstrap CI=[%{customdata[0]:.4f}, %{customdata[1]:.4f}]"
                        "<br>positive samples=%{customdata[2]:.0%}"
                        "<br>leave-one-out range=[%{customdata[3]:.4f}, %{customdata[4]:.4f}]"
                        "<extra></extra>"
                    ),
                ),
                row=1,
                col=column,
            )
        fig.add_vline(
            x=0, line={"color": "#999999", "width": 1.5, "dash": "dash"}, row=1, col=column
        )
        fig.update_xaxes(title_text="Reference NLL gap ↑", row=1, col=column)
    fig.update_yaxes(
        categoryorder="array", categoryarray=list(reversed([DISPLAY[m] for m in methods]))
    )
    paper_style(fig, height=510, legend=False)
    fig.update_layout(
        title={
            "text": "Image conditioning is strong only<br>with an external reader",
            "x": 0.01,
        }
    )
    return fig


def win_matrix_figure(boot_means: dict[str, dict[str, np.ndarray]]) -> go.Figure:
    methods = ["siglip2", "external_armc", "integrated", "arm_lora"]
    matrix = np.full((len(methods), len(methods)), 0.5, dtype=np.float64)
    for row, left in enumerate(methods):
        for column, right in enumerate(methods):
            if row != column:
                matrix[row, column] = np.mean(
                    boot_means["shuffled"][left] > boot_means["shuffled"][right]
                )
    text = [
        ["—" if row == column else f"{matrix[row, column]:.1%}" for column in range(len(methods))]
        for row in range(len(methods))
    ]
    fig = go.Figure(
        go.Heatmap(
            z=matrix,
            x=[DISPLAY[method] for method in methods],
            y=[DISPLAY[method] for method in methods],
            zmin=0,
            zmax=1,
            zmid=0.5,
            colorscale=[[0, "#F6CFCB"], [0.5, "#F7F7F7"], [1, "#0F4D92"]],
            xgap=4,
            ygap=4,
            text=text,
            texttemplate="%{text}",
            textfont={"size": 16},
            colorbar={"title": {"text": "Row wins"}, "tickformat": ".0%", "thickness": 16},
            hovertemplate="P(%{y} gap > %{x} gap)=%{z:.1%}<extra></extra>",
        )
    )
    paper_style(fig, height=570, legend=False)
    fig.update_layout(
        title={
            "text": "Paired-bootstrap ranking stability<br>for shuffled-image sensitivity",
            "x": 0.01,
        }
    )
    fig.update_yaxes(autorange="reversed", title_text="Row method")
    fig.update_xaxes(title_text="Column method")
    return fig


def joint_pca_scores(left: np.ndarray, right: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    left = left / np.maximum(np.linalg.norm(left, axis=1, keepdims=True), 1.0e-12)
    right = right / np.maximum(np.linalg.norm(right, axis=1, keepdims=True), 1.0e-12)
    joined = np.concatenate((left, right), axis=0)
    joined = joined - joined.mean(axis=0, keepdims=True)
    gram = joined @ joined.T
    eigenvalues, eigenvectors = np.linalg.eigh(gram)
    order = np.argsort(eigenvalues)[::-1]
    eigenvalues = np.maximum(eigenvalues[order], 0)
    eigenvectors = eigenvectors[:, order]
    scores = eigenvectors[:, :2] * np.sqrt(eigenvalues[:2])[None, :]
    explained = eigenvalues[:2] / np.maximum(eigenvalues.sum(), 1.0e-12)
    return scores, explained


def activation_analysis() -> tuple[dict[str, Any], go.Figure, go.Figure]:
    cache = torch.load(ACTIVATION_CACHE, map_location="cpu", weights_only=True, mmap=True)
    expected = {"student_delta", "target", "query_real", "query_gray", "input_real", "input_gray"}
    if set(cache) != expected:
        raise ValueError(f"unexpected activation cache keys: {sorted(cache)}")
    student = cache["student_delta"]
    scaled_target = cache["target"]
    if tuple(student.shape) != (64, 28, 8, 1024) or student.shape != scaled_target.shape:
        raise ValueError(f"unexpected message shape: {tuple(student.shape)}")

    # target was persisted as 0.25 * teacher_delta; compare against the full teacher delta.
    student_norm = torch.linalg.vector_norm(student, dim=-1)
    teacher_norm = torch.linalg.vector_norm(scaled_target, dim=-1) / 0.25
    ratio = (student_norm / teacher_norm.clamp_min(1.0e-12)).numpy()
    cosine = torch.nn.functional.cosine_similarity(student, scaled_target, dim=-1).numpy()
    median_ratio = np.median(ratio, axis=0)
    median_cosine = np.median(cosine, axis=0)

    manifest = load_json(ACTIVATION_MANIFEST)
    samples = manifest["samples"][:64]
    sample_labels = [
        f"{index + 1:02d} · {sample['source_caption']}" for index, sample in enumerate(samples)
    ]
    pca_payload: dict[str, Any] = {}
    pca_fig = make_subplots(
        rows=1,
        cols=2,
        horizontal_spacing=0.11,
        subplot_titles=("Layer 15", "Layer 28"),
    )
    for column, layer_index in enumerate((14, 27), start=1):
        native = student[:, layer_index].mean(dim=1).numpy()
        teacher = (scaled_target[:, layer_index].mean(dim=1) / 0.25).numpy()
        scores, explained = joint_pca_scores(native, teacher)
        native_scores = scores[:64]
        teacher_scores = scores[64:]
        connector_x: list[float | None] = []
        connector_y: list[float | None] = []
        for native_row, teacher_row in zip(native_scores, teacher_scores, strict=True):
            connector_x.extend((float(native_row[0]), float(teacher_row[0]), None))
            connector_y.extend((float(native_row[1]), float(teacher_row[1]), None))
        pca_fig.add_trace(
            go.Scatter(
                x=connector_x,
                y=connector_y,
                mode="lines",
                line={"color": "rgba(118,118,118,0.18)", "width": 1},
                hoverinfo="skip",
                showlegend=False,
            ),
            row=1,
            col=column,
        )
        for name, values, color, symbol in (
            ("Native ARM-C Δmessage", native_scores, COLORS["student"], "circle"),
            ("External-reader Δmessage", teacher_scores, COLORS["teacher"], "diamond"),
        ):
            pca_fig.add_trace(
                go.Scatter(
                    x=values[:, 0],
                    y=values[:, 1],
                    mode="markers",
                    name=name,
                    legendgroup=name,
                    showlegend=column == 1,
                    marker={
                        "size": 8,
                        "color": color,
                        "symbol": symbol,
                        "opacity": 0.78,
                        "line": {"color": "white", "width": 0.7},
                    },
                    customdata=np.asarray(sample_labels)[:, None],
                    hovertemplate=(
                        "<b>%{customdata[0]}</b><br>PC1=%{x:.3f}<br>PC2=%{y:.3f}<extra>"
                        + name
                        + "</extra>"
                    ),
                ),
                row=1,
                col=column,
            )
        pair_cosine = np.sum(native * teacher, axis=1) / np.maximum(
            np.linalg.norm(native, axis=1) * np.linalg.norm(teacher, axis=1), 1.0e-12
        )
        pca_payload[f"layer_{layer_index + 1}"] = {
            "explained_variance": explained.tolist(),
            "mean_pair_cosine": float(pair_cosine.mean()),
            "median_pair_cosine": float(np.median(pair_cosine)),
        }
        pca_fig.update_xaxes(
            title_text=f"PC1 ({explained[0]:.1%})", row=1, col=column, constrain="domain"
        )
        pca_fig.update_yaxes(
            title_text=f"PC2 ({explained[1]:.1%})",
            row=1,
            col=column,
            scaleanchor=f"x{column if column > 1 else ''}",
            scaleratio=1,
        )
    paper_style(pca_fig, height=610)
    pca_fig.update_layout(
        title={
            "text": "Direction-only PCA: native and<br>reader-compatible message deltas separate",
            "x": 0.01,
        }
    )

    log_ratio = np.log2(np.maximum(median_ratio, 1.0e-8))
    limit = max(1.0, float(np.quantile(np.abs(log_ratio), 0.98)))
    heatmap_fig = go.Figure(
        go.Heatmap(
            z=log_ratio,
            x=[f"q{query}" for query in range(1, 9)],
            y=list(range(1, 29)),
            customdata=np.stack((median_ratio, median_cosine), axis=-1),
            colorscale=[
                [0, "#0F4D92"],
                [0.5, "#F7F7F7"],
                [1, "#B64342"],
            ],
            zmin=-limit,
            zmax=limit,
            zmid=0,
            xgap=2,
            ygap=1,
            colorbar={"title": {"text": "log₂ norm ratio"}, "thickness": 16},
            hovertemplate=(
                "Layer %{y}, %{x}<br>median native/teacher norm=%{customdata[0]:.2f}×"
                "<br>median cosine=%{customdata[1]:.3f}<extra></extra>"
            ),
        )
    )
    paper_style(heatmap_fig, height=760, legend=False)
    heatmap_fig.update_layout(
        title={"text": "Magnitude mismatch is<br>layer- and query-dependent", "x": 0.01}
    )
    heatmap_fig.update_xaxes(title_text="First eight caption queries")
    heatmap_fig.update_yaxes(title_text="Decoder layer", dtick=2)
    activation_payload = {
        "cache": str(ACTIVATION_CACHE),
        "cache_bytes": ACTIVATION_CACHE.stat().st_size,
        "student_checkpoint": load_json(ACTIVATION_RESULTS)["student_checkpoint"],
        "teacher_checkpoint": load_json(ACTIVATION_RESULTS)["teacher_checkpoint"],
        "num_samples": 64,
        "message_shape": list(student.shape),
        "comparison": "student real-minus-gray message versus full teacher real-minus-gray message",
        "pca": pca_payload,
        "median_norm_ratio_by_layer_query": median_ratio.tolist(),
        "median_cosine_by_layer_query": median_cosine.tolist(),
    }
    return activation_payload, pca_fig, heatmap_fig


def pareto_points() -> tuple[list[dict[str, Any]], go.Figure]:
    rotation = load_json(ROTATION_RESULTS)["nll_summary"]
    nonlinear_512 = load_json(NONLINEAR_512_RESULTS)["nll_summary"]
    nonlinear_4k = load_json(NONLINEAR_4K_RESULTS)["nll_summary"]
    points: list[dict[str, Any]] = []

    def append(group: str, label: str, step: int, summary: dict[str, Any]) -> None:
        points.append(
            {
                "group": group,
                "label": label,
                "step": step,
                "correct_nll": summary["all"]["correct"],
                "shuffle_gap": summary["all"]["shuffled_minus_correct"],
                "first8_nll": summary["first_8"]["correct"],
                "first8_gap": summary["first_8"]["shuffled_minus_correct"],
            }
        )

    append("baseline", "Baseline", 0, rotation["baseline"])
    for label in (
        "orth-lr1e-5-step500",
        "orth-lr1e-5-step1000",
        "orth-lr1e-5-step2000",
        "orth-lr1e-5-step3000",
    ):
        append(
            "orthogonal",
            f"Orthogonal · {label.rsplit('step', 1)[1]} steps",
            int(label.rsplit("step", 1)[1]),
            rotation[label],
        )
    append("linear", "Linear · 2000 steps", 2000, rotation["linear-step2000"])
    for label in ("mlp-r64-s500", "mlp-r64-s1000", "mlp-r64-s2000", "mlp-r64-s3000"):
        step = int(label.rsplit("s", 1)[1])
        append(
            "nonlinear_512",
            f"Nonlinear r64 / 512 images · {step} steps",
            step,
            nonlinear_512[label],
        )
    for label in (
        "mlp-r64-4k-s2000",
        "mlp-r64-4k-s4000",
        "mlp-r64-4k-s6000",
        "mlp-r64-4k-s8000",
        "mlp-r64-4k-s10000",
        "mlp-r64-4k-s12000",
    ):
        step = int(label.rsplit("s", 1)[1])
        append(
            "nonlinear_4k", f"Nonlinear r64 / 4096 images · {step} steps", step, nonlinear_4k[label]
        )

    fig = go.Figure()
    group_style = {
        "orthogonal": ("Orthogonal rotation · 512 images", "circle"),
        "linear": ("Unrestricted linear · 512 images", "x"),
        "nonlinear_512": ("Nonlinear r64 · 512 images", "square"),
        "nonlinear_4k": ("Nonlinear r64 · 4096 images", "diamond"),
    }
    baseline = next(point for point in points if point["group"] == "baseline")
    fig.add_hline(
        y=baseline["shuffle_gap"],
        line={"color": "#A0A0A0", "width": 1.3, "dash": "dot"},
    )
    fig.add_vline(
        x=baseline["correct_nll"],
        line={"color": "#A0A0A0", "width": 1.3, "dash": "dot"},
    )
    fig.add_trace(
        go.Scatter(
            x=[baseline["correct_nll"]],
            y=[baseline["shuffle_gap"]],
            mode="markers+text",
            text=["baseline"],
            textposition="bottom right",
            name="Baseline",
            marker={
                "size": 17,
                "color": COLORS["baseline"],
                "symbol": "star",
                "line": {"color": "white", "width": 1},
            },
            hovertemplate="Baseline<br>correct NLL=%{x:.4f}<br>shuffle gap=%{y:.4f}<extra></extra>",
        )
    )
    for group, (display, symbol) in group_style.items():
        rows = sorted(
            (point for point in points if point["group"] == group), key=lambda item: item["step"]
        )
        fig.add_trace(
            go.Scatter(
                x=[row["correct_nll"] for row in rows],
                y=[row["shuffle_gap"] for row in rows],
                mode="markers+lines" if len(rows) > 1 else "markers",
                name=display,
                line={"color": COLORS[group], "width": 2.7},
                marker={
                    "size": [9 + 4 * index / max(1, len(rows) - 1) for index in range(len(rows))],
                    "color": COLORS[group],
                    "symbol": symbol,
                    "line": {"color": "white", "width": 0.8},
                },
                customdata=np.asarray(
                    [[row["label"], row["first8_nll"], row["first8_gap"]] for row in rows],
                    dtype=object,
                ),
                hovertemplate=(
                    "<b>%{customdata[0]}</b><br>correct NLL=%{x:.4f}"
                    "<br>shuffle gap=%{y:.4f}<br>first-8 NLL=%{customdata[1]:.4f}"
                    "<br>first-8 gap=%{customdata[2]:.4f}<extra></extra>"
                ),
            )
        )
    fig.add_annotation(
        x=2.174,
        y=0.42,
        text="desirable region<br><b>lower NLL, higher gap</b>",
        showarrow=True,
        ax=78,
        ay=42,
        arrowcolor="#0F4D92",
        arrowwidth=2,
        font={"color": "#0F4D92", "size": 14},
        bgcolor="rgba(255,255,255,0.88)",
        borderpad=5,
    )
    paper_style(fig, height=650)
    fig.update_layout(
        title={
            "text": "Sensitivity is not semantic correctness:<br>the read-interface Pareto",
            "x": 0.01,
        }
    )
    fig.update_xaxes(title_text="Correct-image NLL ↓", range=[2.155, 2.51])
    fig.update_yaxes(title_text="Shuffled − correct NLL gap ↑", range=[0.12, 0.45])
    return points, fig


def excerpt(text: str, limit: int = 190) -> str:
    compact = " ".join(text.split())
    return compact if len(compact) <= limit else compact[: limit - 1].rstrip() + "…"


def image_data_uri(path: Path) -> str:
    suffix = path.suffix.lower()
    mime = "image/jpeg" if suffix in {".jpg", ".jpeg"} else "image/png"
    return f"data:{mime};base64,{base64.b64encode(path.read_bytes()).decode('ascii')}"


def qualitative_gallery(
    standard: dict[str, dict[str, Any]], nonlinear_4k: dict[str, Any]
) -> tuple[list[dict[str, Any]], str]:
    keys = ("000007040017", "000007043188", "000007043901")
    nonlinear_rows = {row["key"]: row for row in nonlinear_4k["rows"]}
    standard_rows = {
        method: {row["key"]: row for row in result["rows"]} for method, result in standard.items()
    }
    method_rows = (
        ("siglip2", "SigLIP2 encoder", COLORS["siglip2"]),
        ("external_armc", "External ARM-C", COLORS["external_armc"]),
        ("integrated", "Integrated ARM-C", COLORS["integrated"]),
        ("arm_lora", "Routed ARM-LoRA", COLORS["arm_lora"]),
    )
    payload: list[dict[str, Any]] = []
    cards = []
    for key in keys:
        anchor = standard_rows["arm_lora"][key]
        rows = []
        for method, display, color in method_rows:
            caption = standard_rows[method][key]["generated_correct"]
            rows.append(
                f'<div class="caption-row"><span class="method" style="color:{color}">{html.escape(display)}</span>'
                f"<span>{html.escape(excerpt(caption))}</span></div>"
            )
        nonlinear_caption = nonlinear_rows[key]["mlp-r64-4k-s10000_correct"]
        rows.append(
            '<div class="caption-row separate"><span class="method" style="color:#3775BA">'
            "Nonlinear KV · 4K</span><span>"
            + html.escape(excerpt(nonlinear_caption))
            + '</span><span class="protocol-tag">separate 64-token harness</span></div>'
        )
        payload.append(
            {
                "key": key,
                "source_caption": anchor["source_caption"],
                "captions": {
                    method: standard_rows[method][key]["generated_correct"]
                    for method, _, _ in method_rows
                }
                | {"nonlinear_4k_step10000": nonlinear_caption},
            }
        )
        cards.append(
            '<article class="example-card">'
            f'<img src="{image_data_uri(Path(anchor["image_path"]))}" alt="sample {html.escape(key)}">'
            '<div class="example-copy">'
            f'<div class="sample-key">{html.escape(key)}</div>'
            f"<h3>{html.escape(anchor['source_caption'])}</h3>" + "".join(rows) + "</div></article>"
        )
    return payload, '<div class="example-grid">' + "".join(cards) + "</div>"


def figure_fragment(fig: go.Figure, include_plotly: bool, identifier: str) -> str:
    return pio.to_html(
        fig,
        full_html=False,
        include_plotlyjs="cdn" if include_plotly else False,
        config=PLOT_CONFIG,
        div_id=f"plot-{identifier}",
    )


def render_report(
    figures: list[tuple[str, str, str]], gallery: str, evidence: dict[str, Any]
) -> str:
    figure_html = []
    for index, (identifier, caption, fragment) in enumerate(figures, start=1):
        figure_html.append(
            f'<section class="figure-section" id="{identifier}"><div class="figure-number">Figure {index}</div>'
            f'{fragment}<p class="figure-caption">{caption}</p></section>'
        )
    checks = evidence["standard_protocol"]["checks"]
    integrity = all(
        row[check]
        for row in checks.values()
        for check in ("keys_match", "donors_match", "references_match")
    )
    source_rows = "".join(
        f"<tr><td>{html.escape(name)}</td><td><code>{html.escape(item['path'])}</code></td>"
        f"<td><code>{item['sha256'][:12]}…</code></td></tr>"
        for name, item in evidence["sources"].items()
        if "sha256" in item
    )
    return f"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>ARM-C evidence figures · Plotly report</title>
<style>
:root {{--ink:#111;--muted:#626262;--blue:#0F4D92;--teal:#42949E;--red:#B64342;--line:#dedede;--soft:#f7f7f5;}}
* {{box-sizing:border-box}} body {{margin:0;background:#f2f3f5;color:var(--ink);font-family:Arial,Helvetica,sans-serif;line-height:1.55}}
.page {{max-width:1360px;margin:0 auto;background:#fff;min-height:100vh;box-shadow:0 0 36px rgba(0,0,0,.08)}}
header {{padding:72px 78px 52px;background:linear-gradient(125deg,#071d35 0%,#0F4D92 62%,#42949E 100%);color:white}}
.eyebrow {{font-size:13px;letter-spacing:.16em;text-transform:uppercase;font-weight:700;opacity:.78}}
h1 {{font-size:48px;line-height:1.05;max-width:900px;margin:16px 0 20px;letter-spacing:-.025em}}
.dek {{font-size:20px;max-width:930px;color:rgba(255,255,255,.86)}}
.header-meta {{display:flex;gap:12px;flex-wrap:wrap;margin-top:28px}} .pill {{border:1px solid rgba(255,255,255,.35);border-radius:999px;padding:7px 12px;font-size:13px}}
main {{padding:52px 64px 80px}} h2 {{font-size:30px;line-height:1.15;margin:0 0 12px;letter-spacing:-.015em}} h3 {{line-height:1.25}}
.claims {{display:grid;grid-template-columns:repeat(3,1fr);gap:18px;margin:0 0 48px}} .claim {{border-top:5px solid var(--blue);background:var(--soft);padding:24px 24px 20px}} .claim:nth-child(2) {{border-color:#9A4D8E}} .claim:nth-child(3) {{border-color:var(--red)}} .claim b {{display:block;font-size:18px;margin-bottom:8px}}
.trust-grid {{display:grid;grid-template-columns:repeat(4,1fr);gap:14px;margin:22px 0 52px}} .trust-card {{border:1px solid var(--line);border-radius:8px;padding:18px;background:white}} .trust-card .status {{font-size:12px;text-transform:uppercase;letter-spacing:.1em;font-weight:800;color:var(--teal)}} .trust-card.warn .status {{color:#9b6200}} .trust-card p {{font-size:14px;color:var(--muted);margin:8px 0 0}}
.figure-section {{border-top:1px solid var(--line);padding:44px 0 50px;scroll-margin-top:20px}} .figure-number {{font-size:12px;text-transform:uppercase;letter-spacing:.14em;font-weight:800;color:var(--blue);margin-bottom:6px}} .figure-caption {{max-width:1120px;margin:10px auto 0;font-size:15px;color:#444;border-left:3px solid #c9d8e8;padding:8px 0 8px 16px}}
.plotly-graph-div {{margin:auto}} .qualitative {{border-top:1px solid var(--line);padding-top:44px}}
.modebar {{background:rgba(255,255,255,.92)!important;border:1px solid #d4d4d4;border-radius:4px}} .modebar-btn path {{fill:#3f3f3f!important}}
.example-grid {{display:grid;grid-template-columns:1fr;gap:22px;margin-top:24px}} .example-card {{display:grid;grid-template-columns:240px 1fr;border:1px solid var(--line);border-radius:10px;overflow:hidden;background:#fff}} .example-card img {{width:240px;height:100%;min-height:270px;object-fit:contain;background:#f2f2f0;padding:12px}} .example-copy {{padding:22px 26px}} .sample-key {{font:12px ui-monospace,SFMono-Regular,Menlo,monospace;color:#777}} .example-copy h3 {{font-size:18px;margin:5px 0 15px}} .caption-row {{display:grid;grid-template-columns:150px 1fr;gap:14px;padding:9px 0;border-top:1px solid #ececec;font-size:14px}} .caption-row .method {{font-weight:800}} .caption-row.separate {{grid-template-columns:150px 1fr auto;background:#f5f8fc;margin:6px -9px -2px;padding:10px 9px}} .protocol-tag {{font-size:10px;text-transform:uppercase;letter-spacing:.07em;color:#666;align-self:start;border:1px solid #bbb;border-radius:999px;padding:3px 7px}}
.audit {{margin-top:48px;padding:28px;background:#f7f7f5;border-radius:8px}} details summary {{cursor:pointer;font-weight:800}} table {{border-collapse:collapse;width:100%;margin-top:18px;font-size:13px}} th,td {{text-align:left;border-bottom:1px solid #ddd;padding:9px;vertical-align:top}} code {{font:12px ui-monospace,SFMono-Regular,Menlo,monospace;word-break:break-all}}
.footer-note {{margin-top:28px;color:#666;font-size:13px}}
@media (max-width:900px) {{header {{padding:48px 28px}} h1 {{font-size:36px}} main {{padding:34px 20px}} .claims,.trust-grid {{grid-template-columns:1fr}} .figure-section {{padding-top:36px}} #plot-conditioning-gap {{height:850px!important}} #plot-bootstrap-ranking {{height:620px!important}} #plot-direction-pca {{height:940px!important}} #plot-read-interface-pareto {{height:850px!important}} .modebar-container {{display:none!important}} .example-card {{grid-template-columns:1fr}} .example-card img {{width:100%;height:260px}} .caption-row,.caption-row.separate {{grid-template-columns:1fr}} .audit {{padding:22px 16px;overflow-x:auto}} .audit table {{min-width:720px}} .audit code {{word-break:normal}}}}
</style>
</head>
<body><div class="page">
<header><div class="eyebrow">ARM-C · native visual-language fusion</div>
<h1>Visual information exists.<br>The reader interface still fails.</h1>
<div class="dek">A compact set of interactive, paper-oriented figures that separates image sensitivity, semantic fit, activation geometry, and qualitative grounding. Every quantitative panel states its protocol boundary.</div>
<div class="header-meta"><span class="pill">Plotly · desktop SVG export</span><span class="pill">fixed-12 paired diagnostic</span><span class="pill">50,000 sample bootstraps</span><span class="pill">64-image activation cache</span></div></header>
<main>
<section class="claims"><div class="claim"><b>External readers ground better.</b>Both external encoders show materially larger image-condition gaps; the routed ARM-LoRA configuration remains nearly image-insensitive.</div><div class="claim"><b>Nonlinearity is a real factor.</b>The 4K nonlinear K/V read adapter increases shuffled sensitivity without the NLL collapse seen in the 512-image and unrestricted-linear fits.</div><div class="claim"><b>Sensitivity is not correctness.</b>Larger gaps and changed captions do not establish object-language binding; the gallery keeps the actual generated objects visible.</div></section>
<h2>Can the comparison metric be trusted?</h2>
<div class="trust-grid"><div class="trust-card"><div class="status">paired protocol ✓</div><p>{"All four runs have identical keys, cyclic donors, and references." if integrity else "Protocol mismatch detected."}</p></div><div class="trust-card warn"><div class="status">small diagnostic set</div><p>n=12. Intervals expose sample-set uncertainty, but the set is not a benchmark.</p></div><div class="trust-card warn"><div class="status">not guaranteed held out</div><p>The source JSON labels it a “fixed functionality set; not guaranteed held out.” Read it as a diagnostic.</p></div><div class="trust-card warn"><div class="status">single checkpoints</div><p>No training-seed replicates. Bootstrap intervals are over images only—not model uncertainty.</p></div></div>
{"".join(figure_html)}
<section class="qualitative"><div class="figure-number">Qualitative audit</div><h2>Three examples prevent the metric from telling the whole story</h2><p>The source caption supplies a compact target anchor; generated text is shown without an automated semantic score. The nonlinear adapter row is marked separately because its NLL harness differs.</p>{gallery}</section>
<section class="audit"><details><summary>Reproducibility and source audit</summary><p>The standard recap panel macro-averages per-image NLL gaps. Its 95% intervals resample the 12 paired sample keys with replacement using seed {evidence["bootstrap"]["seed"]}. The activation PCA jointly fits unit-normalized, first-eight-query mean real-minus-gray message deltas; it therefore visualizes direction rather than magnitude. The magnitude heatmap compares native deltas with the full external-reader teacher delta (the cache stores a 0.25× target and is rescaled here).</p><table><thead><tr><th>Artifact</th><th>Path</th><th>SHA-256</th></tr></thead><tbody>{source_rows}</tbody></table></details></section>
<p class="footer-note">Generated by <code>devtools/render_armc_evidence_plotly.py</code>. On desktop, use each Plotly panel’s camera button to export SVG. This report does not claim benchmark-level generalization, training-seed significance, or exact grounding from NLL gaps alone.</p>
</main></div>
<script>
window.addEventListener("load", () => {{
  if (!window.matchMedia("(max-width: 900px)").matches) return;
  const common = {{"title.font.size": 14, "font.size": 12}};
  Plotly.relayout("plot-conditioning-gap", {{
    ...common, height: 850, "margin.l": 58, "margin.r": 22, "margin.t": 115, "margin.b": 82,
    "title.y": 0.98, "title.yanchor": "bottom",
    "xaxis.domain": [0, 1], "yaxis.domain": [0.60, 0.86],
    "xaxis2.domain": [0, 1], "yaxis2.domain": [0.08, 0.34],
    "annotations[0].x": 0.5, "annotations[0].y": 0.88, "annotations[0].font.size": 12,
    "annotations[1].x": 0.5, "annotations[1].y": 0.36, "annotations[1].font.size": 12
  }});
  Plotly.restyle("plot-bootstrap-ranking", {{texttemplate: "", "textfont.size": 10}});
  Plotly.relayout("plot-bootstrap-ranking", {{
    ...common, height: 620, "margin.l": 74, "margin.r": 62, "margin.t": 105, "margin.b": 112,
    "xaxis.tickvals": ["SigLIP2 encoder", "External ARM-C", "Integrated ARM-C", "Routed ARM-LoRA"],
    "xaxis.ticktext": ["SigLIP2", "External", "Integrated", "ARM-LoRA"], "xaxis.tickangle": 35,
    "yaxis.tickvals": ["SigLIP2 encoder", "External ARM-C", "Integrated ARM-C", "Routed ARM-LoRA"],
    "yaxis.ticktext": ["SigLIP2", "External", "Integrated", "ARM-LoRA"]
  }});
  Plotly.relayout("plot-direction-pca", {{
    ...common, height: 940, "margin.l": 56, "margin.r": 24, "margin.t": 112, "margin.b": 175,
    "title.y": 0.98, "title.yanchor": "bottom",
    "xaxis.domain": [0, 1], "yaxis.domain": [0.58, 0.86],
    "xaxis2.domain": [0, 1], "yaxis2.domain": [0.08, 0.36],
    "annotations[0].x": 0.5, "annotations[0].y": 0.88, "annotations[0].font.size": 12,
    "annotations[1].x": 0.5, "annotations[1].y": 0.38, "annotations[1].font.size": 12,
    "legend.orientation": "v", "legend.font.size": 10,
    "legend.x": 0, "legend.y": -0.13, "legend.yanchor": "top"
  }});
  Plotly.relayout("plot-magnitude-heatmap", {{
    ...common, height: 760, "margin.l": 55, "margin.r": 65, "margin.t": 105, "margin.b": 78
  }});
  Plotly.relayout("plot-read-interface-pareto", {{
    ...common, height: 850, "margin.l": 62, "margin.r": 22, "margin.t": 110, "margin.b": 230,
    "legend.orientation": "v", "legend.font.size": 10,
    "legend.x": 0, "legend.y": -0.19, "legend.yanchor": "top"
  }});
}});
</script>
</body></html>"""


def main() -> None:
    args = parse_args()
    if args.bootstrap_resamples <= 0:
        raise ValueError("bootstrap-resamples must be positive")
    standard = {label: load_json(path) for label, path in STANDARD_RESULTS.items()}
    protocol = validate_standard_protocol(standard)
    bootstrap, boot_means = standard_bootstrap(
        standard, args.bootstrap_resamples, args.bootstrap_seed
    )
    activation, pca_fig, magnitude_fig = activation_analysis()
    pareto, pareto_fig = pareto_points()
    nonlinear_4k = load_json(NONLINEAR_4K_RESULTS)
    qualitative, gallery = qualitative_gallery(standard, nonlinear_4k)

    evidence = {
        "standard_protocol": protocol,
        "bootstrap": {
            "seed": args.bootstrap_seed,
            "resamples": args.bootstrap_resamples,
            "unit": "paired sample key",
            "scope": "sample-set uncertainty only; not training-seed uncertainty",
            "metrics": bootstrap,
        },
        "activation": activation,
        "pareto": pareto,
        "qualitative": qualitative,
        "sources": {
            **{
                label: {"path": str(path), "sha256": sha256(path)}
                for label, path in STANDARD_RESULTS.items()
            },
            "rotation_sweep": {
                "path": str(ROTATION_RESULTS.resolve()),
                "sha256": sha256(ROTATION_RESULTS),
            },
            "nonlinear_512_sweep": {
                "path": str(NONLINEAR_512_RESULTS.resolve()),
                "sha256": sha256(NONLINEAR_512_RESULTS),
            },
            "nonlinear_4k_sweep": {
                "path": str(NONLINEAR_4K_RESULTS.resolve()),
                "sha256": sha256(NONLINEAR_4K_RESULTS),
            },
            "activation_cache": {
                "path": str(ACTIVATION_CACHE),
                "bytes": ACTIVATION_CACHE.stat().st_size,
            },
        },
    }
    args.data_output.parent.mkdir(parents=True, exist_ok=True)
    args.data_output.write_text(json.dumps(evidence, indent=2, ensure_ascii=False) + "\n")

    figures = [
        (
            "conditioning-gap",
            "<b>Image-conditioning gap with uncertainty.</b> Points are macro means over the same 12 sample keys; bars are 95% paired nonparametric bootstrap intervals over images. Positive means the correct image lowers reference NLL. These intervals do not cover training-seed or checkpoint uncertainty.",
            figure_fragment(
                forest_figure(bootstrap), include_plotly=True, identifier="conditioning-gap"
            ),
        ),
        (
            "bootstrap-ranking",
            "<b>Ranking stability, not a p-value.</b> Each cell is the fraction of paired bootstrap resamples in which the row method has a larger shuffled-image gap than the column method. The strong external-vs-native ordering is stable on this set; fine rankings among weak native variants are not the main claim.",
            figure_fragment(
                win_matrix_figure(boot_means),
                include_plotly=False,
                identifier="bootstrap-ranking",
            ),
        ),
        (
            "direction-pca",
            "<b>Direction-only activation comparison.</b> Joint PCA of unit-normalized real-minus-gray post-attention message deltas, averaged over the first eight caption queries for 64 images. Thin lines pair the same image across native and external-reader deltas. PCA is descriptive; the source checkpoint and cache are listed in the audit and are not the fixed-12 ARM-LoRA run.",
            figure_fragment(pca_fig, include_plotly=False, identifier="direction-pca"),
        ),
        (
            "magnitude-heatmap",
            "<b>Magnitude is a separate failure mode.</b> Each cell is the median over 64 images of log₂(native message-delta norm / external-reader message-delta norm). Hover also reports median cosine. This avoids asking one PCA projection to explain both direction and scale.",
            figure_fragment(magnitude_fig, include_plotly=False, identifier="magnitude-heatmap"),
        ),
        (
            "read-interface-pareto",
            "<b>Read-interface interventions use a separate 64-target-token evaluator.</b> Lower correct-image NLL and larger shuffled gap are jointly desirable. The unrestricted linear and late 512-image nonlinear fits buy sensitivity by degrading fit; the 4096-image nonlinear trajectory raises sensitivity while staying near baseline NLL. This supports a content-dependent interface factor, not exact semantic recovery.",
            figure_fragment(pareto_fig, include_plotly=False, identifier="read-interface-pareto"),
        ),
    ]
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(render_report(figures, gallery, evidence))
    print(f"report={args.output.resolve()}")
    print(f"data={args.data_output.resolve()}")


if __name__ == "__main__":
    main()
