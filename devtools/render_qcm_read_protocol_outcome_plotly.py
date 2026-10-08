"""Render the query-conditioned ARM-C read-protocol outcome report."""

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
from plotly.subplots import make_subplots

ROOT = Path("/gpfs/scrubbed/jiawei/vision-distill-stage1")
INTERFACE = ROOT / "caption-interface-analysis"
RESULTS = {
    "wbr": INTERFACE
    / "coco-karpathy-grounding-128-seed20260819-qcm/wbr-base/results.json",
    "qcm": INTERFACE
    / "coco-karpathy-grounding-128-seed20260819-qcm/qcm-r64-s1000/results.json",
    "external": INTERFACE
    / "coco-karpathy-grounding-128-seed20260818/external-armc/results.json",
}
RETRIEVAL = (
    INTERFACE
    / "coco-karpathy-grounding-128-seed20260819-qcm/siglip2-retrieval/results.json"
)
ROUTING = {
    "wbr": INTERFACE / "write-before-read-routing/wbr-message-results.json",
    "qcm": ROOT
    / "caption-arm-c-wbr-query-conditioned-message-r64-ce-1k/eval/routing-step1000/results.json",
}
PREALIGN = [
    ROOT / "caption-arm-c-wbr-qcm-r64-centered-content-prealign-100/trainer_state.json",
    ROOT
    / "caption-arm-c-wbr-qcm-r64-centered-content-prealign-continue400/trainer_state.json",
]
DISPLAY = {"wbr": "WBR baseline", "qcm": "QCM rank-64", "external": "External ARM-C"}
COLORS = {"wbr": "#747B83", "qcm": "#A04F92", "external": "#147D92"}
INK = "#17202A"
GOOD = "#247A4D"
BAD = "#B64342"
CONFIG = {
    "displaylogo": False,
    "responsive": True,
    "toImageButtonOptions": {
        "format": "svg",
        "filename": "qcm-read-protocol-outcome",
        "scale": 1,
    },
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("neo_report/query-conditioned-read-protocol.html"),
    )
    parser.add_argument(
        "--data-output",
        type=Path,
        default=Path("neo_report/query-conditioned-read-protocol-data.json"),
    )
    parser.add_argument("--bootstrap-resamples", type=int, default=50_000)
    parser.add_argument("--bootstrap-seed", type=int, default=20260819)
    return parser.parse_args()


def load_json(path: Path) -> dict[str, Any]:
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
        margin={"l": 90, "r": 45, "t": 110, "b": 135 if legend else 75},
        font={"family": "Arial, Helvetica, sans-serif", "size": 15, "color": INK},
        hoverlabel={"font": {"family": "Arial, Helvetica, sans-serif", "size": 13}},
        showlegend=legend,
        legend={
            "orientation": "h",
            "x": 0,
            "xanchor": "left",
            "y": -0.2,
            "yanchor": "top",
            "bgcolor": "rgba(0,0,0,0)",
        },
    )
    axis = {
        "showgrid": False,
        "zeroline": False,
        "showline": True,
        "linecolor": INK,
        "linewidth": 1.5,
        "ticks": "outside",
        "ticklen": 6,
        "automargin": True,
    }
    fig.update_xaxes(**axis)
    fig.update_yaxes(**axis)
    return fig


def nll_index(payload: dict[str, Any]) -> dict[tuple[str, str], dict[str, Any]]:
    return {(row["key"], row["condition"]): row["nll"] for row in payload["nll_rows"]}


def ordered_keys(payload: dict[str, Any]) -> list[str]:
    return [row["key"] for row in payload["rows"]]


def nll_values(payload: dict[str, Any], condition: str, metric: str) -> np.ndarray:
    rows = nll_index(payload)
    return np.asarray(
        [float(rows[(key, condition)][metric]) for key in ordered_keys(payload)], dtype=float
    )


def bootstrap_summary(values: np.ndarray, draws: np.ndarray) -> dict[str, float]:
    boot = values[draws].mean(axis=1)
    return {
        "mean": float(values.mean()),
        "ci_low": float(np.quantile(boot, 0.025)),
        "ci_high": float(np.quantile(boot, 0.975)),
    }


def nll_bootstrap(
    results: dict[str, dict[str, Any]], resamples: int, seed: int
) -> dict[str, dict[str, dict[str, float]]]:
    keys = ordered_keys(results["wbr"])
    if any(ordered_keys(payload) != keys for payload in results.values()):
        raise ValueError("COCO result files do not use the same ordered sample keys")
    draws = np.random.default_rng(seed).integers(0, len(keys), size=(resamples, len(keys)))
    output = {}
    for method, payload in results.items():
        correct = nll_values(payload, "correct", "all")
        shuffled = nll_values(payload, "shuffled", "all")
        output[method] = {
            "correct_nll": bootstrap_summary(correct, draws),
            "shuffle_gap": bootstrap_summary(shuffled - correct, draws),
        }
    qcm_correct_delta = nll_values(results["qcm"], "correct", "all") - nll_values(
        results["wbr"], "correct", "all"
    )
    qcm_gap_delta = (
        nll_values(results["qcm"], "shuffled", "all")
        - nll_values(results["qcm"], "correct", "all")
        - nll_values(results["wbr"], "shuffled", "all")
        + nll_values(results["wbr"], "correct", "all")
    )
    output["qcm_minus_wbr"] = {
        "correct_nll": bootstrap_summary(qcm_correct_delta, draws),
        "shuffle_gap": bootstrap_summary(qcm_gap_delta, draws),
    }
    return output


def nll_pareto_figure(summary: dict[str, dict[str, dict[str, float]]]) -> go.Figure:
    fig = go.Figure()
    for method in ("wbr", "qcm", "external"):
        x = summary[method]["correct_nll"]
        y = summary[method]["shuffle_gap"]
        fig.add_trace(
            go.Scatter(
                x=[x["mean"]],
                y=[y["mean"]],
                mode="markers+text",
                name=DISPLAY[method],
                text=[DISPLAY[method]],
                textposition={"wbr": "bottom right", "qcm": "top right", "external": "top left"}[
                    method
                ],
                marker={
                    "size": 16,
                    "color": COLORS[method],
                    "symbol": {"wbr": "circle", "qcm": "diamond", "external": "star"}[
                        method
                    ],
                    "line": {"color": "white", "width": 1},
                },
                error_x={
                    "type": "data",
                    "symmetric": False,
                    "array": [x["ci_high"] - x["mean"]],
                    "arrayminus": [x["mean"] - x["ci_low"]],
                    "thickness": 1.8,
                    "width": 5,
                },
                error_y={
                    "type": "data",
                    "symmetric": False,
                    "array": [y["ci_high"] - y["mean"]],
                    "arrayminus": [y["mean"] - y["ci_low"]],
                    "thickness": 1.8,
                    "width": 5,
                },
                customdata=[[x["ci_low"], x["ci_high"], y["ci_low"], y["ci_high"]]],
                hovertemplate=(
                    "<b>%{text}</b><br>correct NLL=%{x:.4f} [%{customdata[0]:.4f}, "
                    "%{customdata[1]:.4f}]<br>shuffle gap=%{y:+.4f} "
                    "[%{customdata[2]:+.4f}, %{customdata[3]:+.4f}]<extra></extra>"
                ),
            )
        )
    fig.add_annotation(
        x=5.22,
        y=0.57,
        text="desirable region<br><b>lower NLL, larger gap</b>",
        showarrow=True,
        ax=80,
        ay=45,
        arrowcolor=GOOD,
        font={"color": GOOD},
        bgcolor="rgba(255,255,255,0.9)",
    )
    paper_style(fig, height=600)
    fig.update_layout(
        title={
            "text": "QCM creates reliable image dependence—but trades away reference fit",
            "x": 0.01,
        }
    )
    fig.update_xaxes(title_text="Correct-image reference NLL ↓")
    fig.update_yaxes(title_text="Shuffled − correct NLL gap ↑")
    return fig


def retrieval_figure(retrieval: dict[str, Any]) -> go.Figure:
    methods = ["wbr-base", "qcm-r64", "external-armc"]
    names = ["WBR baseline", "QCM rank-64", "External ARM-C"]
    colors = [COLORS["wbr"], COLORS["qcm"], COLORS["external"]]
    fig = make_subplots(
        rows=1,
        cols=2,
        horizontal_spacing=0.15,
        subplot_titles=["A · Image → generated-caption retrieval", "B · Median retrieval rank"],
    )
    for field, label, opacity in [("r1", "R@1", 1.0), ("r5", "R@5", 0.72), ("r10", "R@10", 0.45)]:
        fig.add_trace(
            go.Bar(
                x=names,
                y=[100 * retrieval["metrics"][method]["image_to_text"][field] for method in methods],
                name=label,
                marker={"color": colors, "opacity": opacity},
                hovertemplate="%{x}<br>" + label + "=%{y:.1f}%<extra></extra>",
            ),
            row=1,
            col=1,
        )
    for name, color, method in zip(names, colors, methods, strict=True):
        image_rank = retrieval["metrics"][method]["image_to_text"]["median_rank"]
        text_rank = retrieval["metrics"][method]["text_to_image"]["median_rank"]
        fig.add_trace(
            go.Scatter(
                x=[image_rank, text_rank],
                y=[name, name],
                mode="lines",
                line={"color": "#C2C7CC", "width": 3},
                showlegend=False,
                hoverinfo="skip",
            ),
            row=1,
            col=2,
        )
        fig.add_trace(
            go.Scatter(
                x=[image_rank],
                y=[name],
                mode="markers",
                marker={"size": 13, "color": color},
                name="Image → text",
                legendgroup="rank-i2t",
                showlegend=method == "wbr-base",
                hovertemplate="%{y}<br>image→text median rank=%{x:.0f}<extra></extra>",
            ),
            row=1,
            col=2,
        )
        fig.add_trace(
            go.Scatter(
                x=[text_rank],
                y=[name],
                mode="markers",
                marker={"size": 13, "color": "white", "line": {"color": color, "width": 3}},
                name="Text → image",
                legendgroup="rank-t2i",
                showlegend=method == "wbr-base",
                hovertemplate="%{y}<br>text→image median rank=%{x:.0f}<extra></extra>",
            ),
            row=1,
            col=2,
        )
    paper_style(fig, height=590)
    fig.update_layout(
        title={"text": "An independent semantic metric detects a real—but incomplete—gain", "x": 0.01},
        barmode="group",
    )
    fig.update_yaxes(title_text="Recall (%)", range=[0, 100], row=1, col=1)
    fig.update_xaxes(title_text="Rank ↓", range=[0, 64], row=1, col=2)
    return fig


def retrieval_distribution_figure(retrieval: dict[str, Any]) -> go.Figure:
    labels = [("wbr-base", "WBR baseline", COLORS["wbr"]), ("qcm-r64", "QCM rank-64", COLORS["qcm"]), ("external-armc", "External ARM-C", COLORS["external"])]
    fig = go.Figure()
    for method, name, color in labels:
        rows = [row for row in retrieval["rows"] if row["variant"] == method]
        margins = [row["image_caption_cosine"] - row["cyclic_mismatch_cosine"] for row in rows]
        fig.add_trace(
            go.Violin(
                y=margins,
                name=name,
                line={"color": color},
                fillcolor=color,
                opacity=0.58,
                box_visible=True,
                meanline_visible=True,
                points="all",
                pointpos=0,
                jitter=0.22,
                hovertemplate=name + "<br>matched − cyclic=%{y:+.3f}<extra></extra>",
            )
        )
    fig.add_hline(y=0, line={"color": INK, "dash": "dot", "width": 1.3})
    paper_style(fig, height=590, legend=False)
    fig.update_layout(
        title={"text": "The gain is distributed across images, not driven by a few outliers", "x": 0.01},
        violinmode="group",
    )
    fig.update_yaxes(title_text="SigLIP2 cosine: matched image − cyclic mismatch ↑")
    return fig


def routing_metrics(payload: dict[str, Any], layers: range) -> tuple[float, float]:
    metrics = payload["metrics"]
    cosine = np.mean([metrics[f"attention_routing_l{layer}_message_cosine"] for layer in layers])
    student = np.mean(
        [metrics[f"attention_routing_l{layer}_message_student_rms"] for layer in layers]
    )
    teacher = np.mean(
        [metrics[f"attention_routing_l{layer}_message_teacher_rms"] for layer in layers]
    )
    return float(cosine), float(student / teacher)


def message_quadrant_figure(routing: dict[str, dict[str, Any]]) -> go.Figure:
    fig = go.Figure()
    for layers, label, symbol in [(range(1, 29), "All 28 layers", "circle"), (range(21, 29), "Late 8 layers", "diamond")]:
        start = routing_metrics(routing["wbr"], layers)
        end = routing_metrics(routing["qcm"], layers)
        fig.add_trace(
            go.Scatter(
                x=[start[0], end[0]],
                y=[start[1], end[1]],
                mode="lines+markers+text",
                name=label,
                line={"color": COLORS["qcm"], "width": 3},
                marker={
                    "size": [12, 15],
                    "color": [COLORS["wbr"], COLORS["qcm"]],
                    "symbol": symbol,
                    "line": {"color": "white", "width": 1},
                },
                text=["WBR", "QCM"],
                textposition=["bottom left", "top right"],
                customdata=[[label], [label]],
                hovertemplate=(
                    "%{text} · %{customdata[0]}<br>teacher cosine=%{x:.3f}"
                    "<br>student/teacher RMS=%{y:.3f}×<extra></extra>"
                ),
            )
        )
        fig.add_annotation(
            x=end[0],
            y=end[1],
            ax=start[0],
            ay=start[1],
            xref="x",
            yref="y",
            axref="x",
            ayref="y",
            showarrow=True,
            arrowhead=3,
            arrowsize=1.2,
            arrowwidth=2,
            arrowcolor=COLORS["qcm"],
            text="",
        )
    fig.add_trace(
        go.Scatter(
            x=[1],
            y=[1],
            mode="markers+text",
            marker={"size": 15, "symbol": "star", "color": GOOD},
            text=["teacher ideal"],
            textposition="bottom left",
            name="Teacher ideal",
            hovertemplate="teacher ideal: cosine=1, RMS ratio=1<extra></extra>",
        )
    )
    paper_style(fig, height=610)
    fig.update_layout(
        title={"text": "CE amplifies the message without moving it toward the teacher direction", "x": 0.01}
    )
    fig.update_xaxes(title_text="Cosine with external-reader image message ↑", range=[0, 1.05])
    fig.update_yaxes(title_text="Student / teacher message RMS", range=[0, 1.05])
    return fig


def layer_heatmap_figure(routing: dict[str, dict[str, Any]]) -> go.Figure:
    layers = list(range(1, 29))
    cosines = np.asarray(
        [
            [routing[method]["metrics"][f"attention_routing_l{layer}_message_cosine"] for method in ("wbr", "qcm")]
            for layer in layers
        ]
    )
    ratios = np.asarray(
        [
            [
                routing[method]["metrics"][f"attention_routing_l{layer}_message_student_rms"]
                / routing[method]["metrics"][f"attention_routing_l{layer}_message_teacher_rms"]
                for method in ("wbr", "qcm")
            ]
            for layer in layers
        ]
    )
    fig = make_subplots(
        rows=1,
        cols=2,
        horizontal_spacing=0.2,
        subplot_titles=["A · Direction cosine", "B · log₂(student / teacher RMS)"],
    )
    fig.add_trace(
        go.Heatmap(
            z=cosines,
            x=["WBR", "QCM"],
            y=layers,
            zmin=0,
            zmax=max(0.25, float(cosines.max())),
            colorscale=[[0, "#F4F4F4"], [1, "#147D92"]],
            colorbar={"title": "cosine", "x": 0.43, "len": 0.72},
            hovertemplate="layer %{y}<br>%{x}<br>cosine=%{z:.3f}<extra></extra>",
            xgap=3,
            ygap=1,
        ),
        row=1,
        col=1,
    )
    fig.add_trace(
        go.Heatmap(
            z=np.log2(ratios),
            x=["WBR", "QCM"],
            y=layers,
            zmid=0,
            colorscale=[[0, "#0F4D92"], [0.5, "#F7F7F7"], [1, "#B64342"]],
            customdata=ratios,
            colorbar={"title": "log₂ ratio", "len": 0.72},
            hovertemplate=(
                "layer %{y}<br>%{x}<br>student/teacher RMS=%{customdata:.3f}×<extra></extra>"
            ),
            xgap=3,
            ygap=1,
        ),
        row=1,
        col=2,
    )
    paper_style(fig, height=760, legend=False)
    fig.update_layout(
        title={"text": "The same amplitude–direction trade-off appears throughout depth", "x": 0.01}
    )
    fig.update_yaxes(title_text="Decoder layer", dtick=2, row=1, col=1)
    fig.update_yaxes(title_text="Decoder layer", dtick=2, row=1, col=2)
    return fig


def rolling(values: np.ndarray, window: int = 20) -> np.ndarray:
    output = np.empty_like(values)
    prefix = np.cumsum(np.insert(values, 0, 0.0))
    for index in range(len(values)):
        start = max(0, index + 1 - window)
        output[index] = (prefix[index + 1] - prefix[start]) / (index + 1 - start)
    return output


def prealign_history(states: list[dict[str, Any]]) -> dict[str, list[float]]:
    output = {"step": [], "loss": [], "cosine": [], "student_rms": [], "teacher_rms": []}
    offset = 0
    for state in states:
        rows = [row for row in state["log_history"] if "loss" in row]
        for row in rows:
            output["step"].append(offset + int(row["step"]))
            output["loss"].append(float(row["attention_routing_message_content_loss"]))
            output["cosine"].append(float(row["attention_routing_message_content_cosine"]))
            output["student_rms"].append(
                float(row["attention_routing_message_content_student_rms"])
            )
            output["teacher_rms"].append(
                float(row["attention_routing_message_content_teacher_rms"])
            )
        offset += max(int(row["step"]) for row in rows)
    return output


def prealignment_figure(history: dict[str, list[float]]) -> go.Figure:
    steps = np.asarray(history["step"])
    loss = np.asarray(history["loss"])
    cosine = np.asarray(history["cosine"])
    fig = make_subplots(
        rows=1,
        cols=2,
        horizontal_spacing=0.14,
        subplot_titles=["A · Centered content-message objective", "B · Teacher-direction cosine"],
    )
    for column, values, color, name in [
        (1, loss, BAD, "Objective ↓"),
        (2, cosine, GOOD, "Cosine ↑"),
    ]:
        fig.add_trace(
            go.Scatter(
                x=steps,
                y=values,
                mode="lines",
                line={"color": color, "width": 1},
                opacity=0.2,
                name="Training batch",
                showlegend=column == 1,
                hovertemplate="step=%{x}<br>value=%{y:.4f}<extra></extra>",
            ),
            row=1,
            col=column,
        )
        fig.add_trace(
            go.Scatter(
                x=steps,
                y=rolling(values),
                mode="lines",
                line={"color": color, "width": 3},
                name="20-step rolling mean",
                showlegend=column == 1,
                hovertemplate="step=%{x}<br>rolling value=%{y:.4f}<extra></extra>",
            ),
            row=1,
            col=column,
        )
        fig.add_vline(x=100, line={"color": INK, "dash": "dot", "width": 1.2}, row=1, col=column)
    paper_style(fig, height=560)
    fig.update_layout(
        title={"text": "Removing CE makes the intended semantic direction directly optimizable", "x": 0.01}
    )
    fig.update_xaxes(title_text="Cumulative pre-alignment step", row=1, col=1)
    fig.update_xaxes(title_text="Cumulative pre-alignment step", row=1, col=2)
    fig.update_yaxes(title_text="Loss ↓", row=1, col=1)
    fig.update_yaxes(title_text="Cosine ↑", row=1, col=2)
    return fig


def figure_html(fig: go.Figure, *, include_plotly: bool) -> str:
    return pio.to_html(
        fig,
        full_html=False,
        include_plotlyjs="cdn" if include_plotly else False,
        config=CONFIG,
    )


def image_data_uri(path: Path) -> str:
    return "data:image/jpeg;base64," + base64.b64encode(path.read_bytes()).decode("ascii")


def clip(text: str, limit: int = 330) -> str:
    compact = " ".join(text.split())
    return compact if len(compact) <= limit else compact[: limit - 1].rstrip() + "…"


def example_cards(results: dict[str, dict[str, Any]]) -> str:
    chosen = [
        "coco-482022",
        "coco-371135",
        "coco-541202",
        "coco-406395",
        "coco-303706",
        "coco-526257",
    ]
    indices = {
        method: {row["key"]: row for row in payload["rows"]}
        for method, payload in results.items()
    }
    image_root = RESULTS["qcm"].parent
    cards = []
    for key in chosen:
        row = indices["qcm"][key]
        cards.append(
            "<article class='example-card'>"
            f"<img src='{image_data_uri(image_root / row['image'])}' alt='{html.escape(key)}'>"
            "<div>"
            f"<h3>{html.escape(key)}</h3>"
            f"<p><b>Human reference</b> {html.escape(clip(row['reference'], 220))}</p>"
            f"<p><b>WBR</b> {html.escape(clip(indices['wbr'][key]['baseline_correct']))}</p>"
            f"<p><b>QCM</b> {html.escape(clip(row['baseline_correct']))}</p>"
            f"<p><b>External ARM-C</b> {html.escape(clip(indices['external'][key]['baseline_correct']))}</p>"
            "</div></article>"
        )
    return "".join(cards)


def main() -> None:
    args = parse_args()
    if args.bootstrap_resamples < 1:
        raise ValueError("bootstrap-resamples must be positive")
    required = [*RESULTS.values(), RETRIEVAL, *ROUTING.values(), *PREALIGN]
    missing = [str(path) for path in required if not path.is_file()]
    if missing:
        raise FileNotFoundError("missing report inputs:\n" + "\n".join(missing))

    results = {method: load_json(path) for method, path in RESULTS.items()}
    retrieval = load_json(RETRIEVAL)
    routing = {method: load_json(path) for method, path in ROUTING.items()}
    prealign_states = [load_json(path) for path in PREALIGN]
    bootstrap = nll_bootstrap(results, args.bootstrap_resamples, args.bootstrap_seed)
    history = prealign_history(prealign_states)

    figures = [
        (
            "Figure 1",
            nll_pareto_figure(bootstrap),
            "<b>Paired COCO-128 endpoint.</b> Bars are 95% nonparametric bootstrap intervals over the same image keys. QCM gains a clearly positive shuffle gap, but its correct-reference NLL also rises. The plot therefore rejects both “no visual use” and “grounding solved.”",
        ),
        (
            "Figure 2",
            retrieval_figure(retrieval),
            "<b>Frozen SigLIP2 semantic diagnostic.</b> QCM raises image→caption R@1 from 0.8% to 5.5% and lowers median rank from 49 to 18, while external ARM-C reaches 52.3% R@1 and rank 1. This is a substantial coarse-semantic gain, not exact object-language recovery.",
        ),
        (
            "Figure 3",
            retrieval_distribution_figure(retrieval),
            "<b>Per-image evidence.</b> The matched-minus-cyclic margin is near zero for WBR, positive for QCM, and much larger for external ARM-C. The QCM 95% bootstrap interval is [0.038, 0.058]; this distribution view exposes outliers hidden by an aggregate mean.",
        ),
        (
            "Figure 4",
            message_quadrant_figure(routing),
            "<b>Mechanistic fixed-12 diagnostic.</b> Caption CE increases message amplitude, especially late in depth, but absolute teacher-message cosine falls. This metric is not itself a semantic score: COCO retrieval improves at the same time. It diagnoses that CE does not directly optimize the known-good read direction.",
        ),
        (
            "Figure 5",
            layer_heatmap_figure(routing),
            "<b>All-layer audit.</b> QCM applies one rank-64 rule in every layer. The heatmaps show that the amplitude change is distributed through depth rather than isolated to hand-picked upper layers; directional alignment remains weak throughout.",
        ),
        (
            "Figure 6",
            prealignment_figure(history),
            "<b>Optimization-sufficiency check.</b> This run removes caption CE and trains only the real-minus-gray external-reader message objective. Curves are training-batch values, so descent proves gradient reach and optimization—not held-out grounding. The dotted line marks the checkpoint handoff after step 100.",
        ),
    ]
    figure_sections = "".join(
        f"<section class='figure'><div class='figure-no'>{number}</div><div class='plot-shell'>"
        + figure_html(figure, include_plotly=index == 0)
        + f"</div><p class='caption'>{caption}</p></section>"
        for index, (number, figure, caption) in enumerate(figures)
    )

    qcm_delta = bootstrap["qcm_minus_wbr"]
    source_rows = "".join(
        f"<tr><td>{html.escape(str(path))}</td><td><code>{sha256(path)}</code></td></tr>"
        for path in required
    )
    report = f"""<!doctype html>
<html lang='en'><head><meta charset='utf-8'><meta name='viewport' content='width=device-width,initial-scale=1'>
<title>ARM-C query-conditioned read protocol</title>
<style>
:root{{--ink:#17202A;--muted:#58636d;--paper:#fff;--wash:#f4f1eb;--qcm:#A04F92;--teal:#147D92;--red:#B64342;--green:#247A4D}}
*{{box-sizing:border-box}} body{{margin:0;background:var(--wash);color:var(--ink);font-family:Arial,Helvetica,sans-serif;line-height:1.55}}
header{{background:#12212d;color:white;padding:68px max(6vw,28px) 58px;border-bottom:8px solid var(--qcm)}}
header h1{{font-size:48px;line-height:1.04;max-width:1050px;margin:12px 0 20px}} header p{{max-width:980px;font-size:20px;color:#dce5eb}}
.eyebrow,.figure-no{{font-size:13px;font-weight:800;letter-spacing:.14em;text-transform:uppercase;color:#c99bc1}}
.meta{{display:flex;gap:10px;flex-wrap:wrap;margin-top:24px}} .pill{{border:1px solid #74828d;border-radius:20px;padding:6px 12px;font-size:13px}}
main{{max-width:1240px;margin:auto;background:white;padding:48px 56px 80px;box-shadow:0 0 30px #0001}}
.verdict{{display:grid;grid-template-columns:repeat(3,1fr);gap:18px;margin:12px 0 42px}} .claim{{padding:22px;border-top:5px solid var(--qcm);background:#f8f6f2}}
.claim b{{display:block;font-size:28px;line-height:1.1;margin-bottom:8px}} .claim span{{color:var(--muted)}}
.figure{{padding:42px 0;border-top:1px solid #d7dce0}} .figure-no{{color:var(--qcm)}} .caption{{max-width:1030px;color:#38444d;font-size:15px}}
.trust{{display:grid;grid-template-columns:repeat(2,1fr);gap:16px;margin:24px 0 44px}} .trust div{{padding:18px 20px;border-left:4px solid var(--teal);background:#f2f6f7}}
.examples{{padding-top:42px;border-top:1px solid #d7dce0}} .example-card{{display:grid;grid-template-columns:280px 1fr;gap:24px;padding:24px 0;border-bottom:1px solid #d7dce0}}
.example-card img{{width:280px;height:190px;object-fit:cover;border:1px solid #cdd3d7}} .example-card h3{{margin:0 0 10px}} .example-card p{{margin:8px 0;font-size:14px}}
.audit{{margin-top:46px;background:#1b2934;color:#e8eef2;padding:24px;overflow:auto}} .audit table{{border-collapse:collapse;min-width:900px;font-size:12px}} .audit td,.audit th{{padding:8px;border-bottom:1px solid #40505d;text-align:left}} .audit code{{word-break:break-all}}
@media(max-width:850px){{header h1{{font-size:36px}} main{{padding:32px 20px}} .verdict,.trust{{grid-template-columns:1fr}} .plot-shell{{max-width:100%;overflow-x:auto;overscroll-behavior-inline:contain}} .plot-shell>div{{min-width:800px}} .example-card{{grid-template-columns:1fr}} .example-card img{{width:100%;height:250px}} .modebar-container{{display:none!important}}}}
</style></head><body>
<header><div class='eyebrow'>ARM-C native fusion · causal outcome</div><h1>Image dependence is recoverable before exact grounding is recovered</h1>
<p>A 28-layer, rank-64 query-conditioned message decoder was trained with the original caption CE only. It makes generated text reliably image-dependent and measurably more semantic, but still misses exact objects and actions. The failure is no longer “the LM never looks”; it is an underidentified read protocol that settles on coarse semantics.</p>
<div class='meta'><span class='pill'>COCO Karpathy test · deterministic 128</span><span class='pill'>50,000 paired bootstraps</span><span class='pill'>frozen SigLIP2 retrieval</span><span class='pill'>fixed-12 layer audit</span></div></header>
<main><section class='verdict'>
<div class='claim'><b>+{qcm_delta['shuffle_gap']['mean']:.3f}</b><span>QCM − WBR shuffle-gap change; 95% CI [{qcm_delta['shuffle_gap']['ci_low']:.3f}, {qcm_delta['shuffle_gap']['ci_high']:.3f}]</span></div>
<div class='claim'><b>5.5% R@1</b><span>image→QCM-caption retrieval, versus 0.8% WBR and 52.3% external ARM-C</span></div>
<div class='claim'><b>Not solved</b><span>correct NLL worsens by {qcm_delta['correct_nll']['mean']:+.3f}; representative captions remain wrong at object/action level</span></div>
</section>
<section><h2>Which measurements are trustworthy for which claim?</h2><div class='trust'>
<div><b>Shuffle gap measures causal dependence, not correctness.</b><br>The correct and shuffled runs differ only in image assignment. A positive gap proves the model uses image identity, but an arbitrary image-conditioned code can also pass.</div>
<div><b>Reference NLL is paired but style-sensitive.</b><br>COCO supplies short captions while training used verbose recaps. NLL is useful for within-key interventions and fit, but cannot alone rank generated semantic quality.</div>
<div><b>SigLIP2 retrieval adds an independent semantic endpoint.</b><br>It uses actual generated text and all 128 candidates. It is still a frozen model-based metric related to the vision teacher, so examples remain necessary.</div>
<div><b>Intervals cover samples—not training seeds.</b><br>All 95% intervals resample the same 128 keys. They do not quantify checkpoint, seed, or evaluator uncertainty; fixed-12 mechanism plots are functionality diagnostics only.</div>
</div></section>
{figure_sections}
<section class='examples'><div class='figure-no'>Generation audit</div><h2>Coarse scene transfer and exact-binding failures coexist</h2>
<p>The positive retrieval result is visible in scene-level changes (kitchen→kitchen, sports→sports). It is equally clear that nouns and actions remain wrong (tennis→basketball, baseball→football, cat→person/interior). This is why neither NLL gap nor a few fluent samples is sufficient.</p>
{example_cards(results)}</section>
<section class='audit'><details><summary><b>Reproducibility and source audit</b></summary><p>Generated by <code>devtools/render_qcm_read_protocol_outcome_plotly.py</code>. COCO intervals use seed {args.bootstrap_seed} and {args.bootstrap_resamples:,} paired resamples. SHA-256 values identify every numeric source.</p><table><thead><tr><th>Artifact</th><th>SHA-256</th></tr></thead><tbody>{source_rows}</tbody></table></details></section>
</main></body></html>"""

    evidence = {
        "bootstrap": {
            "seed": args.bootstrap_seed,
            "resamples": args.bootstrap_resamples,
            "scope": "paired COCO-128 sample-set uncertainty only",
            "metrics": bootstrap,
        },
        "retrieval": retrieval,
        "routing": {
            method: {
                "all_layers": routing_metrics(payload, range(1, 29)),
                "late_8_layers": routing_metrics(payload, range(21, 29)),
            }
            for method, payload in routing.items()
        },
        "prealignment": history,
        "sources": {str(path): sha256(path) for path in required},
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.data_output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(report)
    args.data_output.write_text(json.dumps(evidence, indent=2) + "\n")
    print(f"report={args.output}")
    print(f"data={args.data_output}")


if __name__ == "__main__":
    main()
