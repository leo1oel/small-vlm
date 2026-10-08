"""Render the ARM-C next-embedding mechanism audit as a standalone Plotly report."""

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

AUDIT = Path(
    "/gpfs/scrubbed/jiawei/vision-distill-stage1/armc-next-embedding-shortcut-audit/results.json"
)
ORDINARY = Path(
    "/gpfs/scrubbed/jiawei/vision-distill-stage1/eval-siglip2-naflex-arm-c-copy-step12520"
)
CAUSAL_SAME = Path(
    "/gpfs/scrubbed/jiawei/vision-distill-stage1/"
    "campaign-siglip2-naflex-imagenet-10ep-arm-c-copy-causal-same-position/eval"
)
CAUSAL_NEXT = Path(
    "/gpfs/scrubbed/jiawei/vision-distill-stage1/"
    "campaign-siglip2-naflex-imagenet-10ep-arm-c-copy-causal-next-position/eval"
)
VISUAL_NEXT = Path("/gpfs/scrubbed/jiawei/visual-next-onevision-formal-4m-r3/eval/results")
CAPTION_CONTROL = Path(
    "/gpfs/scrubbed/jiawei/visual-next-caption-only-control-r1/probes/step100.json"
)
READ_NCE_RUN = Path(
    "/gpfs/scrubbed/jiawei/vision-distill-stage1/"
    "caption-siglip2-naflex-arm-c-copy-read-nce-matched-1k"
)
READ_NCE_RESULTS = READ_NCE_RUN / "eval/checkpoint-1000/results.json"
INTEGRATED_RESULTS = Path(
    "/gpfs/scrubbed/jiawei/vision-distill-stage1/"
    "caption-siglip2-naflex-arm-c-copy-1m-continued-distill/"
    "eval/step-1000/final-recap-first8-audit/results.json"
)
EXTERNAL_RESULTS = Path(
    "/gpfs/scrubbed/jiawei/vision-distill-stage1/"
    "caption-qwen3-0.6b-arm-c-encoder-1m/eval/recap-step1000-first8-audit/results.json"
)
INTEGRATED_TRAINER_STATE = Path(
    "/gpfs/scrubbed/jiawei/vision-distill-stage1/"
    "caption-siglip2-naflex-arm-c-copy-1m-continued-distill/"
    "checkpoint-1000/trainer_state.json"
)
READ_NCE_TRAINER_STATE = READ_NCE_RUN / "checkpoint-1000/trainer_state.json"

COLORS = {
    "navy": "#1F3A5F",
    "teal": "#15807C",
    "orange": "#D2693C",
    "red": "#B9473E",
    "gold": "#D6A33D",
    "gray": "#93A3B5",
    "ink": "#203040",
    "grid": "#E5EAF0",
}


def _read(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text())


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(8 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _data_uri(path: Path) -> str:
    media_type = "image/png" if path.suffix.lower() == ".png" else "image/jpeg"
    return f"data:{media_type};base64,{base64.b64encode(path.read_bytes()).decode()}"


def _shorten(text: str, limit: int = 320) -> str:
    collapsed = " ".join(text.split())
    return collapsed if len(collapsed) <= limit else collapsed[: limit - 1].rstrip() + "…"


def _metric(path: Path, keys: tuple[str, ...]) -> float:
    value: Any = _read(path)
    for key in keys:
        value = value[key]
    return float(value)


def _probe_table() -> dict[str, list[float]]:
    roots = {
        "Ordinary bidirectional": ORDINARY,
        "Causal · same target": CAUSAL_SAME,
        "Causal · next target": CAUSAL_NEXT,
    }
    paths = {
        "Ordinary bidirectional": {
            "imagenet": "imagenet-attentive/results.json",
            "ade": "ade20k-native/results.json",
            "coco": "coco-karpathy-retrieval-attentive/results.json",
        },
        "Causal · same target": {
            "imagenet": "imagenet-attentive-probe/results.json",
            "ade": "ade20k-native-probe/results.json",
            "coco": "coco-karpathy-retrieval-attentive/results.json",
        },
        "Causal · next target": {
            "imagenet": "imagenet-attentive-probe/results.json",
            "ade": "ade20k-native-probe/results.json",
            "coco": "coco-karpathy-retrieval-attentive/results.json",
        },
    }
    result = {}
    for label, root in roots.items():
        own = paths[label]
        result[label] = [
            100
            * _metric(
                root / own["imagenet"],
                ("representations", "native_hidden", "top1"),
            ),
            100 * _metric(root / own["ade"], ("metrics", "miou")),
            100
            * _metric(
                root / own["coco"],
                ("metrics", "student_attentive", "image_to_text", "r1"),
            ),
        ]
    return result


def _base_layout(title: str, height: int = 500) -> dict[str, Any]:
    return {
        "title": {"text": title, "x": 0.01, "xanchor": "left"},
        "height": height,
        "margin": {"l": 72, "r": 36, "t": 92, "b": 68},
        "font": {"family": "Inter, Arial, sans-serif", "size": 14, "color": COLORS["ink"]},
        "paper_bgcolor": "#FFFFFF",
        "plot_bgcolor": "#FFFFFF",
        "hoverlabel": {"bgcolor": "#FFFFFF", "font": {"size": 13}},
        "legend": {
            "orientation": "h",
            "yanchor": "bottom",
            "y": 1.02,
            "xanchor": "left",
            "x": 0,
        },
    }


def _html_figure(fig: go.Figure, caption: str) -> str:
    graph = pio.to_html(
        fig,
        full_html=False,
        include_plotlyjs=False,
        config={
            "displaylogo": False,
            "responsive": True,
            "modeBarButtonsToRemove": ["lasso2d", "select2d"],
        },
    )
    return (
        '<figure><div class="plot-shell"><div class="plot-inner">'
        f"{graph}</div></div><figcaption>{caption}</figcaption></figure>"
    )


def _probe_figure() -> go.Figure:
    probes = _probe_table()
    colors = [COLORS["navy"], COLORS["gold"], COLORS["red"]]
    fig = go.Figure()
    for (label, values), color in zip(probes.items(), colors, strict=True):
        fig.add_bar(
            name=label,
            x=["ImageNet<br>top-1", "ADE20K<br>mIoU", "COCO I→T<br>R@1"],
            y=values,
            marker={"color": color},
            text=[f"{value:.2f}" for value in values],
            textposition="outside",
            cliponaxis=False,
            hovertemplate="%{x}<br>%{y:.2f}%<extra>%{fullData.name}</extra>",
        )
    fig.update_layout(
        **_base_layout("Causal raster prediction pays for context with full-image semantics"),
        barmode="group",
        yaxis={
            "title": "Frozen-probe score (%)",
            "range": [0, 76],
            "gridcolor": COLORS["grid"],
            "zeroline": False,
        },
        xaxis={"showgrid": False, "linecolor": "#CAD3DE"},
    )
    return fig


def _counterfactual_figure(audit: dict[str, Any]) -> go.Figure:
    conditions = audit["sampled_prefix_counterfactuals"]["conditions"]
    labels = ["Proper causal", "Self only", "Wrong-image prefix", "Zero prefix"]
    keys = ["causal", "self_only", "shuffled_prefix", "zero_prefix"]
    colors = [COLORS["teal"], COLORS["gray"], COLORS["orange"], COLORS["red"]]
    fig = make_subplots(
        rows=1,
        cols=2,
        subplot_titles=("Next-target cosine ↑", "Within-image retrieval NLL ↓"),
        horizontal_spacing=0.13,
    )
    for column, metric in enumerate(("cosine", "nll"), start=1):
        values = [conditions[key]["all"][metric]["mean"] for key in keys]
        for index, (label, value, color) in enumerate(zip(labels, values, colors, strict=True)):
            fig.add_trace(
                go.Scatter(
                    x=[value],
                    y=[label],
                    mode="markers+text",
                    marker={"size": 15, "color": color, "line": {"color": "white", "width": 1}},
                    text=[f"{value:.3f}"],
                    textposition="middle right",
                    showlegend=False,
                    hovertemplate=f"{label}<br>{metric}=%{{x:.4f}}<extra></extra>",
                ),
                row=1,
                col=column,
            )
        low, high = min(values), max(values)
        padding = (high - low) * 0.28
        fig.update_xaxes(
            range=[low - padding, high + padding],
            gridcolor=COLORS["grid"],
            zeroline=False,
            row=1,
            col=column,
        )
        if column == 2:
            fig.update_yaxes(showticklabels=False, row=1, col=column)
    fig.update_yaxes(autorange="reversed", gridcolor="rgba(0,0,0,0)")
    fig.update_layout(
        **_base_layout("The native model uses image-specific prefix context", height=470),
        showlegend=False,
    )
    return fig


def _forest_figure(audit: dict[str, Any]) -> go.Figure:
    paired = audit["sampled_prefix_counterfactuals"]["paired_differences"]
    comparisons = [
        ("causal_minus_self_only", "Proper vs self only"),
        ("causal_minus_shuffled_prefix", "Proper vs wrong-image prefix"),
        ("causal_minus_zero_prefix", "Proper vs zero prefix"),
    ]
    subsets = [("all", "All sampled"), ("within_row", "Within row"), ("row_boundary", "Across row")]
    fig = make_subplots(
        rows=1,
        cols=2,
        subplot_titles=("Cosine gain", "NLL reduction"),
        horizontal_spacing=0.15,
    )
    palette = [COLORS["navy"], COLORS["teal"], COLORS["orange"]]
    y_labels = []
    rows: list[tuple[str, str, str, str]] = []
    for comp_key, comp_label in comparisons:
        for subset_key, subset_label in subsets:
            y_labels.append(f"{comp_label} · {subset_label}")
            rows.append((comp_key, comp_label, subset_key, subset_label))
    for column, metric in enumerate(("cosine", "nll"), start=1):
        for index, (comp_key, _, subset_key, _) in enumerate(rows):
            stat = paired[comp_key][subset_key][metric]
            mean = float(stat["mean"])
            low, high = map(float, stat["image_bootstrap_95_ci"])
            if metric == "nll":
                mean, low, high = -mean, -high, -low
            fig.add_trace(
                go.Scatter(
                    x=[mean],
                    y=[y_labels[index]],
                    mode="markers",
                    marker={"size": 10, "color": palette[index // 3]},
                    error_x={
                        "type": "data",
                        "symmetric": False,
                        "array": [high - mean],
                        "arrayminus": [mean - low],
                        "thickness": 1.8,
                        "width": 4,
                    },
                    showlegend=False,
                    hovertemplate=(
                        f"{y_labels[index]}<br>effect=%{{x:.4f}}"
                        f"<br>95% CI [{low:.4f}, {high:.4f}]<extra></extra>"
                    ),
                ),
                row=1,
                col=column,
            )
        fig.add_vline(x=0, line={"color": "#7A8795", "dash": "dot"}, row=1, col=column)
        fig.update_xaxes(gridcolor=COLORS["grid"], zeroline=False, row=1, col=column)
        if column == 2:
            fig.update_yaxes(showticklabels=False, row=1, col=column)
    fig.update_yaxes(autorange="reversed", gridcolor="rgba(0,0,0,0)")
    layout = _base_layout(
        "Prefix effects survive image-level bootstrap and row-boundary controls", 650
    )
    layout["margin"] = {"l": 230, "r": 36, "t": 92, "b": 68}
    fig.update_layout(**layout, showlegend=False)
    return fig


def _bootstrap(values: np.ndarray, seed: int = 20260822) -> tuple[float, float]:
    generator = np.random.default_rng(seed)
    indices = generator.integers(0, values.size, size=(100_000, values.size))
    return tuple(np.quantile(values[indices].mean(1), [0.025, 0.975]).tolist())


def _visual_next_figure() -> tuple[go.Figure, dict[str, Any]]:
    arms = ["c-nce", "c-nl", "n-nce", "n-nl"]
    labels = [
        "CLIP obs. · NCE",
        "CLIP obs. · regression",
        "Native obs. · NCE",
        "Native obs. · regression",
    ]
    records = {arm: _read(VISUAL_NEXT / f"{arm}-caption-nll.json") for arm in arms}
    summary: dict[str, Any] = {}
    fig = go.Figure()
    for condition, color in (("shuffle", COLORS["orange"]), ("blank", COLORS["navy"])):
        means, plus, minus = [], [], []
        for arm in arms:
            values = np.asarray(
                [
                    row["shuffled" if condition == "shuffle" else "blank"] - row["true"]
                    for row in records[arm]["per_record"]
                ]
            )
            low, high = _bootstrap(values)
            means.append(float(values.mean()))
            plus.append(high - values.mean())
            minus.append(values.mean() - low)
            summary.setdefault(arm, {})[condition] = {
                "mean": float(values.mean()),
                "image_bootstrap_95_ci": [low, high],
            }
        fig.add_bar(
            name=f"{condition.title()} gap",
            x=labels,
            y=means,
            marker={"color": color},
            error_y={"type": "data", "symmetric": False, "array": plus, "arrayminus": minus},
            text=[f"{value:+.3f}" for value in means],
            textposition="outside",
            cliponaxis=False,
            hovertemplate="%{x}<br>gap=%{y:+.4f}<extra>%{fullData.name}</extra>",
        )
    fig.update_layout(
        **_base_layout(
            "On a separate 4M campaign, contrastive prediction beats regression modestly"
        ),
        barmode="group",
        yaxis={
            "title": "Wrong-image / blank NLL − correct-image NLL",
            "range": [0, 0.31],
            "gridcolor": COLORS["grid"],
            "zeroline": False,
        },
        xaxis={"showgrid": False, "linecolor": "#CAD3DE"},
    )
    return fig, summary


def _caption_pilot() -> tuple[dict[str, dict[str, Any]], dict[str, dict[str, Any]]]:
    results = {
        "Read-NCE": _read(READ_NCE_RESULTS),
        "Integrated C_COPY": _read(INTEGRATED_RESULTS),
        "External ARM-C": _read(EXTERNAL_RESULTS),
    }
    baseline_rows = results["Integrated C_COPY"]["rows"]
    expected_keys = [row["key"] for row in baseline_rows]
    expected_donors = [row["shuffled_donor_key"] for row in baseline_rows]
    for label, result in results.items():
        if [row["key"] for row in result["rows"]] != expected_keys:
            raise ValueError(f"{label} does not use the matched 12 caption keys")
        if [row["shuffled_donor_key"] for row in result["rows"]] != expected_donors:
            raise ValueError(f"{label} does not use the matched shuffled-image donors")

    read_rows = {row["key"]: row for row in results["Read-NCE"]["rows"]}
    base_rows = {row["key"]: row for row in baseline_rows}
    fields = {
        "Correct NLL ↓": (
            lambda row: row["nll_correct"],
            -1.0,
        ),
        "Shuffle gap ↑": (
            lambda row: row["nll_shuffled"] - row["nll_correct"],
            1.0,
        ),
        "Blank gap ↑": (
            lambda row: row["nll_blank"] - row["nll_correct"],
            1.0,
        ),
        "First-8 correct NLL ↓": (
            lambda row: row["first8_nll_correct"],
            -1.0,
        ),
        "First-8 shuffle gap ↑": (
            lambda row: row["first8_nll_shuffled"] - row["first8_nll_correct"],
            1.0,
        ),
        "First-8 blank gap ↑": (
            lambda row: row["first8_nll_blank"] - row["first8_nll_correct"],
            1.0,
        ),
    }
    paired: dict[str, dict[str, Any]] = {}
    for index, (label, (value, favorable_sign)) in enumerate(fields.items()):
        raw = np.asarray(
            [value(read_rows[key]) - value(base_rows[key]) for key in expected_keys],
            dtype=np.float64,
        )
        favorable = favorable_sign * raw
        low, high = _bootstrap(favorable, seed=20260822 + index)
        paired[label] = {
            "favorable_mean": float(favorable.mean()),
            "favorable_image_bootstrap_95_ci": [low, high],
            "raw_read_nce_minus_integrated_mean": float(raw.mean()),
            "per_image_favorable_effect": favorable.tolist(),
        }
    return results, paired


def _training_trace_figure() -> go.Figure:
    history = [
        row for row in _read(READ_NCE_TRAINER_STATE)["log_history"] if "read_nce_top1" in row
    ]
    steps = np.asarray([row["step"] for row in history], dtype=np.float64)
    top1 = 100 * np.asarray([row["read_nce_top1"] for row in history], dtype=np.float64)
    chance = 100 / np.asarray([row["visual_valid_pairs"] for row in history], dtype=np.float64)
    weighted_loss = np.asarray([row["visual_loss_weighted"] for row in history], dtype=np.float64)

    def rolling(values: np.ndarray, window: int = 25) -> tuple[np.ndarray, np.ndarray]:
        if values.size < window:
            return steps, values
        kernel = np.ones(window, dtype=np.float64) / window
        return steps[window - 1 :], np.convolve(values, kernel, mode="valid")

    smooth_steps, smooth_top1 = rolling(top1)
    _, smooth_chance = rolling(chance)
    _, smooth_loss = rolling(weighted_loss)
    fig = make_subplots(specs=[[{"secondary_y": True}]])
    fig.add_trace(
        go.Scatter(
            x=smooth_steps,
            y=smooth_top1,
            name="Read-NCE top-1",
            mode="lines",
            line={"color": COLORS["teal"], "width": 3},
            hovertemplate="step %{x:.0f}<br>top-1 %{y:.1f}%<extra></extra>",
        ),
        secondary_y=False,
    )
    fig.add_trace(
        go.Scatter(
            x=smooth_steps,
            y=smooth_chance,
            name="In-batch chance",
            mode="lines",
            line={"color": COLORS["gray"], "width": 2, "dash": "dot"},
            hovertemplate="step %{x:.0f}<br>chance %{y:.1f}%<extra></extra>",
        ),
        secondary_y=False,
    )
    fig.add_trace(
        go.Scatter(
            x=smooth_steps,
            y=smooth_loss,
            name="Weighted auxiliary loss",
            mode="lines",
            line={"color": COLORS["orange"], "width": 2.5},
            hovertemplate="step %{x:.0f}<br>0.1 × NCE %{y:.3f}<extra></extra>",
        ),
        secondary_y=True,
    )
    layout = _base_layout("The first text query learns image identity decisively", 480)
    layout["legend"] = {
        "orientation": "h",
        "yanchor": "bottom",
        "y": 1.02,
        "xanchor": "left",
        "x": 0,
    }
    fig.update_layout(**layout)
    fig.update_xaxes(title="Optimizer step", gridcolor=COLORS["grid"], zeroline=False)
    fig.update_yaxes(
        title="In-batch retrieval top-1 (%)",
        range=[0, 100],
        gridcolor=COLORS["grid"],
        zeroline=False,
        secondary_y=False,
    )
    fig.update_yaxes(
        title="Weighted NCE loss",
        range=[0, max(0.32, float(smooth_loss.max()) * 1.08)],
        showgrid=False,
        zeroline=False,
        secondary_y=True,
    )
    return fig


def _caption_outcome_figure(paired: dict[str, dict[str, Any]]) -> go.Figure:
    labels = list(paired)
    means = [paired[label]["favorable_mean"] for label in labels]
    lows = [paired[label]["favorable_image_bootstrap_95_ci"][0] for label in labels]
    highs = [paired[label]["favorable_image_bootstrap_95_ci"][1] for label in labels]
    colors = [COLORS["teal"] if mean > 0 else COLORS["red"] for mean in means]
    fig = go.Figure(
        go.Scatter(
            x=means,
            y=labels,
            mode="markers",
            marker={"size": 13, "color": colors, "line": {"color": "white", "width": 1}},
            error_x={
                "type": "data",
                "symmetric": False,
                "array": [high - mean for high, mean in zip(highs, means, strict=True)],
                "arrayminus": [mean - low for mean, low in zip(means, lows, strict=True)],
                "thickness": 2,
                "width": 5,
            },
            customdata=np.asarray(list(zip(lows, highs, strict=True))),
            hovertemplate=(
                "%{y}<br>favorable effect=%{x:+.4f}"
                "<br>95% CI [%{customdata[0]:+.4f}, %{customdata[1]:+.4f}]<extra></extra>"
            ),
        )
    )
    fig.add_vline(x=0, line={"color": "#6D7B89", "dash": "dot", "width": 2})
    layout = _base_layout("Auxiliary success does not transfer to caption grounding", 530)
    layout["margin"] = {"l": 205, "r": 36, "t": 92, "b": 78}
    fig.update_layout(**layout, showlegend=False)
    fig.update_xaxes(
        title="Read-NCE − integrated C_COPY, oriented so positive is better",
        gridcolor=COLORS["grid"],
        zeroline=False,
    )
    fig.update_yaxes(autorange="reversed", gridcolor="rgba(0,0,0,0)")
    return fig


def _paired_nll_figure(results: dict[str, dict[str, Any]]) -> go.Figure:
    baseline = {row["key"]: row for row in results["Integrated C_COPY"]["rows"]}
    read_rows = results["Read-NCE"]["rows"]
    fig = go.Figure()
    for row in read_rows:
        before = baseline[row["key"]]["nll_correct"]
        after = row["nll_correct"]
        fig.add_trace(
            go.Scatter(
                x=["Integrated C_COPY", "Read-NCE"],
                y=[before, after],
                mode="lines",
                line={"color": "rgba(147,163,181,.58)", "width": 1.5},
                customdata=[row["source_caption"], row["source_caption"]],
                hovertemplate="%{customdata}<br>NLL %{y:.4f}<extra></extra>",
                showlegend=False,
            )
        )
    fig.add_trace(
        go.Scatter(
            x=["Integrated C_COPY"] * len(read_rows),
            y=[baseline[row["key"]]["nll_correct"] for row in read_rows],
            mode="markers",
            marker={"size": 10, "color": COLORS["navy"]},
            name="Integrated C_COPY",
            customdata=[row["source_caption"] for row in read_rows],
            hovertemplate="%{customdata}<br>NLL %{y:.4f}<extra></extra>",
        )
    )
    fig.add_trace(
        go.Scatter(
            x=["Read-NCE"] * len(read_rows),
            y=[row["nll_correct"] for row in read_rows],
            mode="markers",
            marker={"size": 10, "color": COLORS["red"]},
            name="Read-NCE",
            customdata=[row["source_caption"] for row in read_rows],
            hovertemplate="%{customdata}<br>NLL %{y:.4f}<extra></extra>",
        )
    )
    fig.add_annotation(
        x=0.5,
        y=1.08,
        xref="paper",
        yref="paper",
        text="12 / 12 images worsen",
        showarrow=False,
        font={"color": COLORS["red"], "size": 15},
    )
    fig.update_layout(
        **_base_layout("Correct-caption NLL worsens on every matched image", 500),
        yaxis={"title": "Teacher-forced correct-caption NLL ↓", "gridcolor": COLORS["grid"]},
        xaxis={"showgrid": False},
    )
    return fig


def _caption_cards(results: dict[str, dict[str, Any]]) -> str:
    selected = {"000007040017", "000007040331", "000007043901", "000007046301"}
    baseline = {row["key"]: row for row in results["Integrated C_COPY"]["rows"]}
    cards = []
    for row in results["Read-NCE"]["rows"]:
        if row["key"] not in selected:
            continue
        base = baseline[row["key"]]
        cards.append(
            '<article class="caption-card">'
            f'<img src="{_data_uri(Path(row["image_path"]))}" alt="caption audit image">'
            '<div class="caption-copy">'
            f"<h3>{html.escape(_shorten(row['source_caption'], 92))}</h3>"
            f"<p><strong>Integrated C_COPY</strong> {html.escape(_shorten(base['generated_correct']))}</p>"
            f"<p><strong>Read-NCE</strong> {html.escape(_shorten(row['generated_correct']))}</p>"
            "</div></article>"
        )
    return '<div class="caption-grid">' + "".join(cards) + "</div>"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output", type=Path, default=Path("neo_report/armc-next-embedding-audit.html")
    )
    args = parser.parse_args()
    if not AUDIT.is_file():
        raise FileNotFoundError(AUDIT)

    audit = _read(AUDIT)
    control = _read(CAPTION_CONTROL)
    visual_next_fig, visual_next_summary = _visual_next_figure()
    caption_results, caption_paired = _caption_pilot()
    audit_sha = _sha256(AUDIT)

    integrated_state = _read(INTEGRATED_TRAINER_STATE)
    read_nce_state = _read(READ_NCE_TRAINER_STATE)
    matched_steps = [1, 100, 250, 500, 1000]
    matched_training = []
    for step in matched_steps:
        integrated_log = next(
            row for row in integrated_state["log_history"] if row.get("step") == step
        )
        read_nce_log = next(row for row in read_nce_state["log_history"] if row.get("step") == step)
        for key in ("samples_seen", "num_input_tokens_seen"):
            if integrated_log[key] != read_nce_log[key]:
                raise ValueError(f"training stream mismatch at step {step}: {key}")
        integrated_lr = float(integrated_log["learning_rate"])
        read_nce_lr = float(read_nce_log["learning_rate"])
        relative_lr_difference = (
            abs(read_nce_lr - integrated_lr) / integrated_lr if integrated_lr > 0 else 0.0
        )
        if relative_lr_difference > 0.0006:
            raise ValueError(f"learning-rate mismatch at step {step}: {relative_lr_difference}")
        matched_training.append(
            {
                "step": step,
                "samples_seen": integrated_log["samples_seen"],
                "num_input_tokens_seen": integrated_log["num_input_tokens_seen"],
                "integrated_learning_rate": integrated_lr,
                "read_nce_learning_rate": read_nce_lr,
                "relative_learning_rate_difference": relative_lr_difference,
            }
        )
    read_nce_last = next(row for row in read_nce_state["log_history"] if row.get("step") == 1000)

    figures = [
        _html_figure(
            _probe_figure(),
            "All three checkpoints use C_COPY and the same 10-epoch ImageNet exposure. The ordinary arm uses bidirectional image attention; the two causal arms differ only in same-position versus offset-1 target. These are frozen-head diagnostics, not caption metrics.",
        ),
        _html_figure(
            _counterfactual_figure(audit),
            "512 held-out ImageNet images, eight preregistered query positions per image. Wrong-image and zero-prefix interventions preserve the current raw patch, positions, mask, checkpoint, and frozen SigLIP2 target.",
        ),
        _html_figure(
            _forest_figure(audit),
            "Points are paired means; bars are 100,000-draw image-bootstrap 95% CIs. Positive is always favorable to the proper prefix. Row-boundary results rule out a conclusion based only on adjacent same-row texture.",
        ),
        _html_figure(
            visual_next_fig,
            "A separate Qwen3-0.6B / 4M OneVision campaign (32 held-out caption examples) compares next-NCE with NextLat regression. NCE consistently raises image-dependence gaps, but this campaign is not ARM-C and its image states are not a causal raw-patch encoder; it is supporting evidence for the loss form only.",
        ),
        _html_figure(
            _training_trace_figure(),
            "Twenty-five-step moving means. The fixed-weight training-only head uses τ=0.07 and λ=0.1; each batch contains roughly 40–80 paired images, so chance retrieval is about 1–2.5%. The logged step-1000 batch reaches 90.2%.",
        ),
        _html_figure(
            _caption_outcome_figure(caption_paired),
            "Each point is a paired Read-NCE minus integrated-C_COPY effect over the same 12 image keys and shuffled donors; bars are 100,000-draw image-bootstrap 95% CIs. Signs are oriented so positive always means improvement. Intervals cover images, not training seeds.",
        ),
        _html_figure(
            _paired_nll_figure(caption_results),
            "Every connector links the same image before and after adding Read-NCE. All 12 correct-caption NLLs increase; the mean raw Read-NCE minus integrated delta is +0.1017 [0.0935, 0.1099].",
        ),
    ]

    metric_keys = [
        ("Correct NLL ↓", "reference_nll/correct"),
        ("Shuffle gap ↑", "reference_nll_gap/shuffled_minus_correct"),
        ("Blank gap ↑", "reference_nll_gap/blank_minus_correct"),
        ("First-8 NLL ↓", "reference_nll_first8/correct"),
        ("First-8 shuffle gap ↑", "reference_nll_first8_gap/shuffled_minus_correct"),
        ("First-8 blank gap ↑", "reference_nll_first8_gap/blank_minus_correct"),
    ]
    metric_rows = []
    for label in ("Read-NCE", "Integrated C_COPY", "External ARM-C"):
        metrics = caption_results[label]["metrics"]
        metric_rows.append(
            "<tr>"
            f"<td><strong>{label}</strong></td>"
            + "".join(f"<td>{float(metrics[key]):.4f}</td>" for _, key in metric_keys)
            + "</tr>"
        )
    caption_metric_table = (
        '<div class="table-shell"><div class="table-inner"><table><thead><tr>'
        "<th>Step-1000 reader</th>"
        + "".join(f"<th>{label}</th>" for label, _ in metric_keys)
        + "</tr></thead><tbody>"
        + "".join(metric_rows)
        + "</tbody></table></div></div>"
    )
    caption_cards = _caption_cards(caption_results)

    provenance = {
        "audit_results": str(AUDIT),
        "audit_sha256": audit_sha,
        "audit_checkpoint_sha256": audit["checkpoint_sha256"],
        "audit_script_sha256": audit["script_sha256"],
        "probe_roots": [str(ORDINARY), str(CAUSAL_SAME), str(CAUSAL_NEXT)],
        "visual_next_root": str(VISUAL_NEXT),
        "visual_next_gap_summary": visual_next_summary,
        "caption_only_step100_retrieval_top1": control["representations"][
            "prediction_target_discrimination"
        ]["retrieval_top1"],
        "read_nce_results": str(READ_NCE_RESULTS),
        "read_nce_results_sha256": _sha256(READ_NCE_RESULTS),
        "integrated_results": str(INTEGRATED_RESULTS),
        "integrated_results_sha256": _sha256(INTEGRATED_RESULTS),
        "external_results": str(EXTERNAL_RESULTS),
        "external_results_sha256": _sha256(EXTERNAL_RESULTS),
        "read_nce_paired_effects": caption_paired,
        "matched_training_stream": matched_training,
    }
    html = f"""<!doctype html>
<html lang="zh-CN"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>ARM-C next-embedding mechanism audit</title>
<script src="https://cdn.plot.ly/plotly-3.7.0.min.js"></script>
<style>
:root{{--ink:#203040;--muted:#607080;--navy:#1f3a5f;--teal:#15807c;--red:#b9473e;--paper:#fff;--wash:#f3f6f8;--line:#dfe6ed}}
*{{box-sizing:border-box}} body{{margin:0;background:var(--wash);color:var(--ink);font-family:Inter,Arial,sans-serif;line-height:1.62}}
main{{max-width:1160px;margin:0 auto;background:var(--paper);padding:54px 62px 80px;box-shadow:0 0 42px rgba(31,58,95,.08)}}
h1{{font-size:42px;line-height:1.1;letter-spacing:-.035em;margin:0 0 16px;color:var(--navy)}} h2{{font-size:27px;line-height:1.2;margin:58px 0 12px;color:var(--navy)}}
p{{font-size:16px;margin:8px 0 18px}} .deck{{font-size:20px;color:var(--muted);max-width:930px}}
.verdict{{border-left:5px solid var(--teal);background:#edf8f6;padding:20px 24px;margin:30px 0;font-size:18px}}
.cards{{display:grid;grid-template-columns:repeat(3,1fr);gap:14px;margin:28px 0}} .card{{border:1px solid var(--line);border-radius:12px;padding:18px;background:#fff}}
.card b{{display:block;font-size:28px;color:var(--navy);line-height:1.15;margin-bottom:8px}} .card span{{color:var(--muted);font-size:14px}}
.diagram{{display:grid;grid-template-columns:1fr 64px 1fr;align-items:stretch;gap:12px;margin:22px 0}}
.path{{border:1px solid var(--line);border-radius:12px;padding:20px;background:#fafcfd}} .path strong{{color:var(--navy);font-size:18px}} .arrow{{display:flex;align-items:center;justify-content:center;font-size:32px;color:var(--muted)}}
.node{{display:inline-block;border-radius:8px;padding:7px 10px;margin:5px 3px;background:#eaf0f6;font-size:14px}} .warn{{background:#faece8}} .good{{background:#e8f5f2}}
figure{{margin:26px 0 42px}} .plot-shell{{max-width:100%;overflow-x:auto;border:1px solid var(--line);border-radius:12px;background:#fff}} .plot-inner{{min-width:800px}} figcaption{{color:var(--muted);font-size:14px;margin:10px 8px 0}}
table{{width:100%;border-collapse:collapse;font-size:14px}} th,td{{padding:11px 12px;border-bottom:1px solid var(--line);text-align:left;vertical-align:top}} th{{background:#eef3f7;color:var(--navy)}}
.table-shell{{max-width:100%;overflow-x:auto;border:1px solid var(--line);border-radius:10px}} .table-inner{{min-width:760px}}
.flow{{display:flex;align-items:center;gap:8px;overflow-x:auto;padding:20px;border:1px solid var(--line);border-radius:12px;background:#fafcfd;margin:20px 0}} .flow .node{{flex:0 0 auto}} .flow .branch{{display:flex;flex-direction:column;gap:8px;flex:0 0 auto}} .flow .arrow{{font-size:24px;transform:none}}
.caption-grid{{display:grid;grid-template-columns:repeat(2,minmax(0,1fr));gap:18px;margin:24px 0}} .caption-card{{border:1px solid var(--line);border-radius:12px;overflow:hidden;background:#fff}} .caption-card img{{display:block;width:100%;height:250px;object-fit:contain;background:#eef2f4}} .caption-copy{{padding:16px 18px}} .caption-copy h3{{font-size:17px;line-height:1.3;color:var(--navy);margin:0 0 12px}} .caption-copy p{{font-size:14px;margin:8px 0}} .caption-copy strong{{color:var(--navy)}}
code{{font-family:ui-monospace,SFMono-Regular,monospace;font-size:.9em;background:#eef2f5;padding:2px 5px;border-radius:4px;overflow-wrap:anywhere}}
details{{max-width:100%}} pre{{max-width:100%;overflow-x:auto;padding:12px;background:#f7f9fb;border:1px solid var(--line);border-radius:8px}}
.small{{font-size:13px;color:var(--muted)}}
@media(max-width:700px){{main{{padding:30px 20px 60px}}h1{{font-size:34px}}.cards{{grid-template-columns:1fr}}.diagram{{grid-template-columns:1fr}}.diagram>.arrow{{transform:rotate(90deg)}}.caption-grid{{grid-template-columns:1fr}}}}
</style></head><body><main>
<h1>Next-embedding prediction can learn image identity<br>— without teaching the LM to caption</h1>
<p class="deck">Two falsifiable adaptations of arXiv 2607.09657 isolate writing from reading in encoder-free ARM-C. Raster-causal prediction damages the visual representation. A cleaner read-side objective reaches 90% image retrieval, yet makes the matched caption model less accurate and less image-dependent.</p>
<div class="verdict"><strong>Decision.</strong> Reject both the verbatim raster-causal objective and the current two-layer Read-NCE head. The first removes full-image context before ARM-C has built it. The second successfully makes the first text hidden state decodable, but its private prediction head does not force the existing LM head to use that state for lexical grounding. This is a localization result—not evidence that visual information is absent.</div>
<div class="cards">
  <div class="card"><b>{100 * float(read_nce_last["read_nce_top1"]):.1f}%</b><span>step-1000 Read-NCE paired-image top-1; in-batch chance is about 2%</span></div>
  <div class="card"><b>+{caption_paired["Correct NLL ↓"]["raw_read_nce_minus_integrated_mean"]:.4f}</b><span>correct-caption NLL, Read-NCE minus matched integrated C_COPY; 12/12 images worsen</span></div>
  <div class="card"><b>{caption_paired["First-8 blank gap ↑"]["raw_read_nce_minus_integrated_mean"]:.4f}</b><span>first-8 blank gap change; visual dependence becomes weaker, not stronger</span></div>
</div>

<h2>1. The paper and native ARM-C do not receive the same information</h2>
<div class="diagram">
  <div class="path"><strong>Paper</strong><br><span class="node good">pixels</span> → <span class="node good">frozen bidirectional ViT</span> → <span class="node">globally contextual zᵢ</span> → <span class="node">causal LLM predicts zᵢ₊₁</span><p class="small">The causal LLM is not the only visual contextualizer. Each input latent can already contain evidence from the whole image/page.</p></div>
  <div class="arrow">≠</div>
  <div class="path"><strong>Encoder-free ARM-C</strong><br><span class="node warn">raw patch i</span> → <span class="node warn">causal shared LM</span> → <span class="node">predict SigLIP zᵢ₊₁</span><p class="small">At position i the model cannot see right/bottom/future patches. The bottleneck is scan-order missingness, not compression of a complete low-dimensional image manifold.</p></div>
</div>

<h2>2. The target is optimized, but full-image semantic probes fall</h2>
{figures[0]}

<h2>3. Local texture alone does not explain the learned prediction</h2>
{figures[1]}
{figures[2]}

<h2>4. NCE is better than regression—but that is not yet a reader solution</h2>
{figures[3]}
<p>The independent caption-only control has 0/32 image-level prediction retrieval at step 100 (chance 1/32), so ordinary CE does not spontaneously produce this predictive geometry. Nevertheless, the ARM-C all-layer-retention experiment already showed that an image-side auxiliary can be optimized while correct-vs-shuffle grounding becomes worse. Image-position prediction and text-query reading are different causal paths.</p>

<h2>5. A matched read-side pilot removes the raster confound</h2>
<div class="table-shell"><div class="table-inner"><table><thead><tr><th>Candidate</th><th>Changes</th><th>Why it tests the measured failure</th><th>Pre-registered rejection gate</th></tr></thead><tbody>
<tr><td><strong>Paper verbatim</strong></td><td>Causalize image rows; image hᵢ predicts external zᵢ₊₁</td><td>Forces prefix aggregation</td><td><strong>Reject now:</strong> three semantic probes fall monotonically, and it never constrains text queries.</td></tr>
<tr><td><strong>Read-side embedding prediction</strong></td><td>Keep ordinary bidirectional C_COPY. At the first genuine caption text-query row, predict the stop-gradient pooled final image state with in-batch NCE. Two-layer 4.20M training-only head; no inference path, mask, architecture, data, or caption-CE change.</td><td>The query cannot identify the paired image from its usually generic first caption token; the auxiliary path must recover image-specific state. Raster order is untouched and the full 865.3M trunk remains trainable.</td><td><strong>Reject now:</strong> retrieval rises far above chance, but correct NLL and first-8 NLL worsen while blank dependence falls.</td></tr>
</tbody></table></div></div>
<p>This is an unusually tight training comparison. Read-NCE and the historical integrated baseline use the same C_COPY Stage-1 source, seed, batches, and token counts at every checked milestone (steps 1, 100, 250, 500, and 1000). Their 681-step warmup is identical; afterward Read-NCE holds the peak rate constant while the historical cosine schedule remains within 0.052% of it through step 1000. Both finish at exactly 54,600 samples and 33,530,278 input tokens. The only material optimization delta is τ=0.07, λ=0.1 Read-NCE and its removable head; there is no QCM, LoRA, α sweep, or frozen trunk.</p>
{figures[4]}

<h2>6. The accepted endpoint moves in the wrong direction</h2>
{figures[5]}
{figures[6]}
{caption_metric_table}
<p>The external ARM-C reader is shown as the correct comparator—not SigLIP. At the same step-1000 horizon it has much larger shuffle and blank gaps, especially over the first eight tokens. Read-NCE does not move the integrated model toward that behavior. Empty fraction remains 0 and unique fraction 1 for all three, so the result is not an empty-output or duplicate-string artifact.</p>

<h2>7. Real generations remain semantically wrong</h2>
{caption_cards}
<p>These are not cherry-picked successes: all 12 Read-NCE generations remain incorrect. The four cards span a macro beetle, guacamole, a luxury-yacht lounge, and a tropical resort pier; Read-NCE instead emits a metal object, comic character, white bottle, and a fabricated film synopsis. It changes the prior’s preferred mistake, not object–language binding.</p>

<h2>8. Mechanism: the auxiliary head becomes another probe</h2>
<div class="flow">
  <span class="node good">image tokens</span><span class="arrow">→</span><span class="node">shared attention</span><span class="arrow">→</span><span class="node">first text state h</span><span class="arrow">→</span>
  <span class="branch"><span class="node warn">existing LM head → caption CE</span><span class="node good">private MLP → image NCE</span></span>
</div>
<p>The stop-gradient target prevents the image side from chasing the query, and the high retrieval accuracy proves that <em>h</em> carries enough paired-image or geometry signal to identify its pooled target; it does not by itself prove semantic content. The two-layer MLP is free to learn a coordinate conversion that the tied LM unembedding never uses. The result therefore reproduces the central ARM-C distinction in a stronger form: <strong>probe-decodable information is not equivalent to lexical utilization</strong>. Scaling this objective, tuning λ, or training longer would optimize the wrong acceptance signal more strongly.</p>
<p>The next admissible experiment should remove the private decoder rather than add another interface module. First, audit whether the image-specific component of the first text state lies near the existing LM-head null space. If it does, the minimal intervention is a <strong>headless lexical-anticipation loss through the existing LM head</strong>: at the first caption query, predict a fixed set of future caption tokens already present in the same training example. It adds no data, no inference parameters, no QCM/LoRA, and directly tests whether shortening lexical credit assignment—rather than making image identity probeable—restores first-8 counterfactual gaps. It should be rejected early unless those gaps improve without correct NLL degradation.</p>

<h2>9. Statistical scope and provenance</h2>
<ul>
<li>Shortcut audit: 512 deterministic held-out ImageNet validation images; 130,560 all-position pairs and 4,096 preregistered prefix-counterfactual pairs; 100,000-draw image bootstrap.</li>
<li>Probe comparison: full ImageNet validation (50k), ADE20K validation (2k), and COCO Karpathy retrieval test (5k images); one checkpoint per arm, so these do not estimate seed variance.</li>
<li>Visual-next comparison: 32 held-out examples from a separate 4M OneVision campaign. Its paired intervals estimate example uncertainty only and cannot establish ARM-C caption success.</li>
<li>Read-side pilot: one matched training seed and 12 fixed functionality images with identical keys and shuffled donors across readers. Paired intervals estimate image uncertainty only; they do not estimate run-to-run variance. The all-12 direction of correct-NLL change is nevertheless incompatible with a hidden average improvement on this fixed set.</li>
<li>The final eval wrote <code>results.json</code> before optional W&amp;B logging. W&amp;B artifact staging later hit the user disk quota, so the Slurm wrapper exited nonzero; the local result, report, images, and metrics were already complete and are the evidence used here.</li>
<li>Audit JSON SHA-256: <code>{audit_sha}</code>. Frozen checkpoint SHA-256: <code>{audit["checkpoint_sha256"]}</code>.</li>
</ul>
<details><summary>Machine-readable provenance</summary><pre>{json.dumps(provenance, indent=2, sort_keys=True)}</pre></details>
</main></body></html>"""
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(html)
    print(f"wrote {args.output} ({args.output.stat().st_size} bytes)")
    print(f"sha256={_sha256(args.output)}")


if __name__ == "__main__":
    main()
