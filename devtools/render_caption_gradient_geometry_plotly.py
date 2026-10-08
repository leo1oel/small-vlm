"""Render the ARM-C caption-gradient audit as separate Plotly figures.

Run without changing the locked project environment:

    uv run --frozen --with plotly==6.3.0 \
      python devtools/render_caption_gradient_geometry_plotly.py \
      --input /path/to/results.json --output neo_report/caption-gradient-geometry.html
"""

from __future__ import annotations

import argparse
import html
import json
from pathlib import Path
from typing import Any

import numpy as np
import plotly.graph_objects as go
import plotly.io as pio
from plotly.subplots import make_subplots

COLORS = {
    "first8": "#9A4D8E",
    "first8_contribution": "#D79CCB",
    "late_contribution": "#767676",
    "full": "#111111",
    "retention": "#3775BA",
}
GROUP_NAMES = {
    "connector": "Patch connector",
    "visual_ffn": "Visual FFN",
    "visual_norm": "Visual norm",
    "shared_attention": "Shared attention",
    "text_ffn": "Text FFN",
    "text_norm": "Text norm",
    "token_embedding_and_head": "Tied embedding / LM head",
    "read_adapter": "Read adapter",
    "all": "All optimized parameters",
}
GROUP_ORDER = [
    "connector",
    "visual_ffn",
    "visual_norm",
    "shared_attention",
    "text_ffn",
    "text_norm",
    "token_embedding_and_head",
    "read_adapter",
    "all",
]
PLOT_CONFIG = {
    "displaylogo": False,
    "responsive": True,
    "toImageButtonOptions": {
        "format": "svg",
        "filename": "armc-caption-gradient-geometry",
        "scale": 1,
    },
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    return parser.parse_args()


def paper_style(fig: go.Figure, *, height: int, legend: bool = True) -> go.Figure:
    fig.update_layout(
        template="none",
        paper_bgcolor="white",
        plot_bgcolor="white",
        height=height,
        margin={"l": 105, "r": 50, "t": 105, "b": 125 if legend else 70},
        font={"family": "Arial, Helvetica, sans-serif", "size": 15, "color": "#111"},
        hoverlabel={"font": {"family": "Arial, Helvetica, sans-serif", "size": 13}},
        showlegend=legend,
        legend={
            "orientation": "h",
            "x": 0,
            "xanchor": "left",
            "y": -0.18,
            "yanchor": "top",
            "bgcolor": "rgba(0,0,0,0)",
        },
    )
    axis = {
        "showgrid": False,
        "zeroline": False,
        "showline": True,
        "linecolor": "#111",
        "linewidth": 1.7,
        "ticks": "outside",
        "ticklen": 6,
        "automargin": True,
    }
    fig.update_xaxes(**axis)
    fig.update_yaxes(**axis)
    return fig


def aggregate_rows(model: dict[str, Any]) -> dict[tuple[str, int | None], dict[str, Any]]:
    return {(row["group"], row["layer"]): row for row in model["aggregate"]}


def available_groups(rows: dict[tuple[str, int | None], dict[str, Any]]) -> list[str]:
    present = {group for group, layer in rows if layer is None}
    return [group for group in GROUP_ORDER if group in present]


def interval_value(item: dict[str, Any]) -> tuple[float, float, float]:
    mean = item["mean"]
    if mean is None:
        return np.nan, np.nan, np.nan
    return float(mean), float(item["ci_low"]), float(item["ci_high"])


def gradient_energy_figure(models: dict[str, Any]) -> go.Figure:
    labels = list(models)
    fig = make_subplots(
        rows=1,
        cols=len(labels),
        horizontal_spacing=0.12,
        shared_yaxes=True,
        subplot_titles=labels,
    )
    objectives = ("first8", "first8_contribution", "late_contribution", "retention")
    objective_names = {
        "first8": "First8 · per-token mean",
        "first8_contribution": "First8 · actual full-CE contribution",
        "late_contribution": "Late · actual full-CE contribution",
        "retention": "Stage-1 retention",
    }
    for column, (label, model) in enumerate(models.items(), start=1):
        rows = aggregate_rows(model)
        groups = available_groups(rows)
        y = [GROUP_NAMES.get(group, group) for group in groups]
        for objective in objectives:
            values = [
                interval_value(rows[(group, None)]["objectives"][objective]["rms"])
                for group in groups
            ]
            means = np.asarray([value[0] for value in values])
            lows = np.asarray([value[1] for value in values])
            highs = np.asarray([value[2] for value in values])
            fig.add_trace(
                go.Scatter(
                    x=means,
                    y=y,
                    mode="markers",
                    name=objective_names[objective],
                    legendgroup=objective,
                    showlegend=column == 1,
                    marker={
                        "size": 10,
                        "color": COLORS[objective],
                        "line": {"width": 0.8, "color": "white"},
                    },
                    error_x={
                        "type": "data",
                        "symmetric": False,
                        "array": highs - means,
                        "arrayminus": means - lows,
                        "thickness": 1.7,
                        "width": 5,
                    },
                    hovertemplate=(
                        f"<b>{html.escape(label)}</b><br>%{{y}}<br>{objective_names[objective]}"
                        "<br>gradient RMS=%{x:.3e}<extra></extra>"
                    ),
                ),
                row=1,
                col=column,
            )
        fig.update_xaxes(type="log", title_text="Parameter-gradient RMS", row=1, col=column)
    paper_style(fig, height=max(640, 90 * len(available_groups(aggregate_rows(models[labels[0]])))))
    fig.update_layout(
        title={
            "text": "Unit-token signal versus its actual weight<br>inside the complete caption CE",
            "x": 0.01,
        }
    )
    return fig


def cosine_heatmap(model_label: str, model: dict[str, Any]) -> go.Figure:
    rows = aggregate_rows(model)
    groups = [
        group for group in GROUP_ORDER if any((group, layer) in rows for layer in range(1, 29))
    ]
    values = np.full((len(groups), 28), np.nan)
    conflicts = np.full_like(values, np.nan)
    for group_index, group in enumerate(groups):
        for layer in range(1, 29):
            row = rows.get((group, layer))
            if row is None:
                continue
            cosine = row["pairs"]["full_vs_retention"]["cosine"]["mean"]
            conflict = row["pairs"]["full_vs_retention"]["pcgrad_conflict_fraction"]["mean"]
            if cosine is not None:
                values[group_index, layer - 1] = float(cosine)
            if conflict is not None:
                conflicts[group_index, layer - 1] = float(conflict)
    fig = go.Figure(
        go.Heatmap(
            z=values,
            x=list(range(1, 29)),
            y=[GROUP_NAMES.get(group, group) for group in groups],
            customdata=conflicts,
            zmin=-1,
            zmax=1,
            zmid=0,
            colorscale=[[0, "#B64342"], [0.5, "#F7F7F7"], [1, "#0F4D92"]],
            xgap=1.5,
            ygap=3,
            colorbar={"title": {"text": "Gradient cosine"}, "thickness": 16},
            hovertemplate=(
                "Layer %{x}<br>%{y}<br>mean CE–retention cosine=%{z:.3f}"
                "<br>negative-dot sample fraction=%{customdata:.1%}<extra></extra>"
            ),
        )
    )
    paper_style(fig, height=max(500, 95 * len(groups)), legend=False)
    fig.update_layout(
        title={"text": f"CE–retention direction by layer and pathway<br>{model_label}", "x": 0.01}
    )
    fig.update_xaxes(title_text="Decoder layer", dtick=2)
    fig.update_yaxes(autorange="reversed")
    return fig


def visual_read_horizon_figure(models: dict[str, Any]) -> go.Figure:
    labels = list(models)
    fig = make_subplots(
        rows=1,
        cols=len(labels),
        horizontal_spacing=0.1,
        shared_yaxes=True,
        subplot_titles=labels,
    )
    objectives = (
        ("first8_contribution", "First8 contribution", COLORS["first8"]),
        ("late_contribution", "Late-token contribution", COLORS["late_contribution"]),
    )
    for column, (label, model) in enumerate(models.items(), start=1):
        sample_rows = [
            {(row["group"], row["layer"]): row for row in sample["gradients"]}
            for sample in model["samples"]
        ]
        rng = np.random.default_rng(20260818)
        indices = rng.integers(0, len(sample_rows), size=(20_000, len(sample_rows)))
        for objective, objective_label, color in objectives:
            means = []
            lows = []
            highs = []
            for layer in range(1, 29):
                ratios = np.asarray(
                    [
                        rows[("visual_ffn", layer)]["objectives"][objective]["rms"]
                        / rows[("visual_ffn", layer)]["objectives"]["full"]["rms"]
                        for rows in sample_rows
                    ],
                    dtype=np.float64,
                )
                distribution = ratios[indices].mean(axis=1)
                means.append(float(ratios.mean()))
                lows.append(float(np.quantile(distribution, 0.025)))
                highs.append(float(np.quantile(distribution, 0.975)))
            mean_array = np.asarray(means)
            fig.add_trace(
                go.Scatter(
                    x=list(range(1, 29)),
                    y=mean_array,
                    mode="lines+markers",
                    name=objective_label,
                    legendgroup=objective,
                    showlegend=column == 1,
                    line={"color": color, "width": 2.7},
                    marker={"color": color, "size": 7},
                    error_y={
                        "type": "data",
                        "symmetric": False,
                        "array": np.asarray(highs) - mean_array,
                        "arrayminus": mean_array - np.asarray(lows),
                        "thickness": 1,
                        "width": 0,
                        "color": color,
                    },
                    hovertemplate=(
                        f"<b>{html.escape(label)}</b><br>Layer %{{x}}<br>{objective_label}"
                        " / full-CE gradient RMS=%{y:.1%}<extra></extra>"
                    ),
                ),
                row=1,
                col=column,
            )
        fig.add_vline(
            x=28, line={"color": "#B64342", "dash": "dot", "width": 1.5}, row=1, col=column
        )
        fig.add_annotation(
            x=28,
            y=0.04,
            text="late = 0 exactly",
            textangle=-90,
            showarrow=False,
            xanchor="right",
            font={"size": 12, "color": "#B64342"},
            row=1,
            col=column,
        )
        fig.update_xaxes(title_text="Visual FFN layer", dtick=3, row=1, col=column)
    paper_style(fig, height=640)
    fig.update_layout(
        title={
            "text": "The visual write horizon closes before<br>the caption objective can read it",
            "x": 0.01,
        }
    )
    fig.update_yaxes(
        title_text="Contribution-gradient RMS / full-gradient RMS",
        tickformat=".0%",
        range=[-0.04, 1.12],
        row=1,
        col=1,
    )
    return fig


def conflict_figure(models: dict[str, Any]) -> go.Figure:
    labels = list(models)
    rows_by_model = {label: aggregate_rows(model) for label, model in models.items()}
    groups = [
        group
        for group in GROUP_ORDER
        if all((group, None) in rows_by_model[label] for label in labels)
    ]
    fig = go.Figure()
    palette = ("#0F4D92", "#B64342", "#42949E", "#9A4D8E")
    for index, label in enumerate(labels):
        rows = rows_by_model[label]
        values = [
            interval_value(
                rows[(group, None)]["pairs"]["full_vs_retention"]["pcgrad_conflict_fraction"]
            )
            for group in groups
        ]
        means = np.asarray([value[0] for value in values])
        lows = np.asarray([value[1] for value in values])
        highs = np.asarray([value[2] for value in values])
        fig.add_trace(
            go.Bar(
                x=means,
                y=[GROUP_NAMES.get(group, group) for group in groups],
                orientation="h",
                name=label,
                marker={"color": palette[index % len(palette)]},
                error_x={
                    "type": "data",
                    "symmetric": False,
                    "array": highs - means,
                    "arrayminus": means - lows,
                    "thickness": 1.5,
                    "width": 4,
                },
                hovertemplate=(
                    f"<b>{html.escape(label)}</b><br>%{{y}}"
                    "<br>negative CE–retention dot=%{x:.1%} of images<extra></extra>"
                ),
            )
        )
    paper_style(fig, height=max(620, 80 * len(groups)))
    fig.update_layout(
        barmode="group",
        bargap=0.28,
        title={
            "text": "How often do caption CE and retention<br>request opposing updates?",
            "x": 0.01,
        },
    )
    fig.update_xaxes(title_text="Sample-conditioned PCGrad conflict fraction", tickformat=".0%")
    fig.update_yaxes(autorange="reversed")
    return fig


def token_weight_figure(models: dict[str, Any]) -> go.Figure:
    fig = go.Figure()
    palette = ("#3775BA", "#9A4D8E", "#42949E", "#B64342")
    for index, (label, model) in enumerate(models.items()):
        values = np.asarray(
            [sample["first8_full_ce_weight"] for sample in model["samples"]], dtype=np.float64
        )
        fig.add_trace(
            go.Violin(
                x=[label] * len(values),
                y=values,
                name=label,
                box_visible=True,
                meanline_visible=True,
                points="all",
                jitter=0.18,
                scalemode="width",
                fillcolor=palette[index % len(palette)],
                opacity=0.72,
                line={"color": "#222", "width": 1},
                customdata=np.asarray([sample["target_tokens"] for sample in model["samples"]])[
                    :, None
                ],
                hovertemplate=(
                    "<b>%{x}</b><br>first8 full-CE weight=%{y:.2%}"
                    "<br>caption targets=%{customdata[0]}<extra></extra>"
                ),
            )
        )
    paper_style(fig, height=590, legend=False)
    fig.update_layout(
        violinmode="group",
        title={
            "text": "Complete GPT captions heavily dilute<br>the first eight target positions",
            "x": 0.01,
        },
    )
    fig.update_yaxes(title_text="First8 coefficient in full mean CE", tickformat=".1%")
    fig.update_xaxes(title_text="Checkpoint")
    return fig


def figure_fragment(fig: go.Figure, include_plotly: bool, identifier: str) -> str:
    return pio.to_html(
        fig,
        full_html=False,
        include_plotlyjs="cdn" if include_plotly else False,
        config=PLOT_CONFIG,
        div_id=f"plot-{identifier}",
    )


def render_report(payload: dict[str, Any], figures: list[tuple[str, str, str]]) -> str:
    model_cards = []
    for label, model in payload["models"].items():
        model_cards.append(
            '<div class="model-card">'
            f"<b>{html.escape(label)}</b>"
            f"<span>{len(model['samples'])} images · {model['parameter_count'] / 1e6:.1f}M audited params</span>"
            f"<code>{html.escape(model['checkpoint'])}</code></div>"
        )
    sections = []
    for index, (identifier, caption, fragment) in enumerate(figures, start=1):
        sections.append(
            f'<section class="figure" id="{identifier}"><div class="figure-no">Figure {index}</div>'
            f'{fragment}<p class="caption">{caption}</p></section>'
        )
    contract = payload["data_contract"]
    return f"""<!doctype html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>ARM-C caption gradient geometry</title>
<style>
:root {{--blue:#0F4D92;--red:#B64342;--ink:#111;--muted:#626262;--line:#dedede;--soft:#f6f7f8}}
* {{box-sizing:border-box}} body {{margin:0;background:#eef0f2;color:var(--ink);font-family:Arial,Helvetica,sans-serif;line-height:1.55}}
.page {{max-width:1380px;margin:auto;background:white;min-height:100vh;box-shadow:0 0 36px rgba(0,0,0,.08)}}
header {{padding:68px 78px 54px;background:linear-gradient(125deg,#071d35,#0F4D92 64%,#42949E);color:white}}
.eyebrow,.figure-no {{font-size:12px;letter-spacing:.15em;text-transform:uppercase;font-weight:800}}
h1 {{font-size:48px;line-height:1.05;max-width:940px;margin:16px 0 20px;letter-spacing:-.025em}}
.dek {{font-size:20px;max-width:980px;color:rgba(255,255,255,.86)}} main {{padding:50px 64px 78px}}
.contract {{display:grid;grid-template-columns:repeat(3,1fr);gap:16px;margin-bottom:44px}} .contract>div {{background:var(--soft);border-top:4px solid var(--blue);padding:21px}}
.contract b {{display:block;font-size:17px;margin-bottom:7px}} .contract span {{font-size:14px;color:var(--muted)}}
.model-grid {{display:grid;grid-template-columns:repeat(2,1fr);gap:14px;margin:18px 0 45px}} .model-card {{border:1px solid var(--line);padding:18px;border-radius:8px}}
.model-card b,.model-card span,.model-card code {{display:block}} .model-card span {{font-size:13px;color:var(--muted);margin:4px 0 9px}} code {{font:11px ui-monospace,SFMono-Regular,Menlo,monospace;word-break:break-all;color:#555}}
.figure {{border-top:1px solid var(--line);padding:44px 0 52px}} .figure-no {{color:var(--blue);margin-bottom:7px}} .caption {{max-width:1120px;margin:12px auto 0;border-left:3px solid #c8d8e8;padding:8px 0 8px 16px;color:#444;font-size:15px}}
.audit {{margin-top:42px;background:var(--soft);padding:25px;border-radius:8px}} .audit b {{display:block;margin-bottom:7px}} .audit p {{margin:5px 0;color:#555;font-size:14px}}
@media(max-width:900px) {{header {{padding:46px 27px}} h1 {{font-size:35px}} main {{padding:34px 19px}} .contract,.model-grid {{grid-template-columns:1fr}} .modebar-container {{display:none!important}}}}
</style></head><body><div class="page">
<header><div class="eyebrow">ARM-C · optimization audit</div><h1>Does caption CE train the visual route—or merely preserve it?</h1>
<div class="dek">A read-only, same-image, same-complete-caption decomposition of parameter-gradient strength and direction. The plots separate per-token signal, its actual weight in full CE, and conflict with Stage-1 retention.</div></header>
<main><div class="contract">
<div><b>Unchanged data</b><span>{html.escape(str(contract["caption"]))}; no hard negatives, truncation, rewriting, or alternate decoding target.</span></div>
<div><b>Exact forward contract</b><span>{html.escape(str(contract["forward"]))}.</span></div>
<div><b>Uncertainty boundary</b><span>Bootstrap intervals resample the {contract["num_samples"]} fixed images only. They do not estimate checkpoint-seed or training-run uncertainty.</span></div>
</div><div class="model-grid">{"".join(model_cards)}</div>{"".join(sections)}
<div class="audit"><b>Interpretation guardrails</b><p>Gradient RMS answers whether an objective reaches a parameter pathway and at what per-parameter scale; it does not by itself prove semantic correctness.</p><p>A negative dot product is a PCGrad-style local conflict diagnostic, not proof that gradient surgery will improve generation. A positive cosine does not rule out starvation by coefficient dilution.</p><p>Source: <code>{html.escape(str(contract["manifest"]))}</code>. Selection: {html.escape(str(contract.get("selection_kind")))}.</p></div>
</main></div></body></html>"""


def main() -> None:
    args = parse_args()
    payload = json.loads(args.input.read_text())
    if payload.get("schema_version") != 1 or not payload.get("models"):
        raise ValueError("input is not a completed caption-gradient-geometry result")
    models = payload["models"]
    figures: list[tuple[str, str, str]] = [
        (
            "gradient-energy",
            "<b>Signal strength and coefficient dilution.</b> First8 and retention are each normalized by their own target counts; first8-contribution and late-contribution multiply those gradients by the exact coefficients used in the complete-caption mean CE. Bars are 95% image-bootstrap intervals, not seed intervals.",
            figure_fragment(gradient_energy_figure(models), True, "gradient-energy"),
        ),
        (
            "token-weight",
            "<b>Objective geometry before any backward pass.</b> Each point is one unchanged complete GPT caption. The violin shows how much of full mean CE is assigned to its first eight supervised targets; hover reports the full target count.",
            figure_fragment(token_weight_figure(models), False, "token-weight"),
        ),
        (
            "visual-read-horizon",
            "<b>Causal read horizon.</b> The visual FFN writes after same-layer self-attention, so its output can reach text queries only in later layers. At layer 28, late-caption gradient is identically zero for all 12 images and both checkpoints; its complete-caption gradient is exactly the first-target gradient divided by the target count. Error bars are 95% fixed-image bootstrap intervals.",
            figure_fragment(visual_read_horizon_figure(models), False, "visual-read-horizon"),
        ),
        (
            "conflict-rate",
            "<b>Conflict frequency.</b> For each pathway, the bar is the fraction of images whose complete-caption CE gradient has a negative groupwise dot product with the Stage-1 retention gradient. This tests conflict directly instead of inferring it from loss curves.",
            figure_fragment(conflict_figure(models), False, "conflict-rate"),
        ),
    ]
    for model_index, (label, model) in enumerate(models.items()):
        figures.append(
            (
                f"cosine-heatmap-{model_index}",
                "<b>Layer-resolved direction.</b> Red cells request opposing parameter updates; blue cells are aligned. Blank cells indicate that one objective has no gradient on that pathway. Hover adds the image-level negative-dot fraction.",
                figure_fragment(
                    cosine_heatmap(label, model), False, f"cosine-heatmap-{model_index}"
                ),
            )
        )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(render_report(payload, figures))
    print(args.output.resolve())


if __name__ == "__main__":
    main()
