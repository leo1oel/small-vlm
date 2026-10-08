"""Render the matched write-before-read causal audit as a Plotly report.

This report intentionally separates representation, optimization, caption metrics,
and generation examples so that no single proxy is presented as grounding.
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

OLD = "#6E7781"
WBR = "#147D92"
GOOD = "#247A4D"
BAD = "#B64342"
INK = "#17202A"
PURPLE = "#7656A5"
CONFIG = {
    "displaylogo": False,
    "responsive": True,
    "toImageButtonOptions": {
        "format": "svg",
        "filename": "write-before-read-causal-audit",
        "scale": 1,
    },
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--old-eval", type=Path, required=True)
    parser.add_argument("--wbr-eval", type=Path, required=True)
    parser.add_argument("--old-trainer-state", type=Path, required=True)
    parser.add_argument("--wbr-trainer-state", type=Path, required=True)
    parser.add_argument("--old-probe", type=Path, required=True)
    parser.add_argument("--wbr-probe", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    return parser.parse_args()


def load_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text())


def paper_style(fig: go.Figure, *, height: int, legend: bool = True) -> go.Figure:
    fig.update_layout(
        template="none",
        paper_bgcolor="white",
        plot_bgcolor="white",
        height=height,
        margin={"l": 90, "r": 45, "t": 105, "b": 115 if legend else 70},
        font={"family": "Arial, Helvetica, sans-serif", "size": 14, "color": INK},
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
        "linecolor": INK,
        "linewidth": 1.4,
        "ticks": "outside",
        "ticklen": 5,
        "automargin": True,
    }
    fig.update_xaxes(**axis)
    fig.update_yaxes(**axis)
    return fig


def row_index(payload: dict[str, Any]) -> dict[tuple[str, str], dict[str, Any]]:
    return {(row["key"], row["condition"]): row for row in payload["nll_rows"]}


def generation_index(payload: dict[str, Any]) -> dict[str, dict[str, Any]]:
    return {row["key"]: row for row in payload["rows"]}


def ordered_keys(payload: dict[str, Any]) -> list[str]:
    return [row["key"] for row in payload["rows"]]


def values(
    payload: dict[str, Any], condition: str, metric: str, field: str = "mean_nll"
) -> np.ndarray:
    rows = row_index(payload)

    def extract(key: str) -> float:
        nll = rows[(key, condition)]["nll"]
        if field == "count":
            return float(nll["target_tokens"])
        return float(nll[metric])

    return np.asarray(
        [extract(key) for key in ordered_keys(payload)],
        dtype=float,
    )


def gaps(payload: dict[str, Any], condition: str, metric: str) -> np.ndarray:
    return values(payload, condition, metric) - values(payload, "correct", metric)


def paired_ci(delta: np.ndarray, rng: np.random.Generator) -> tuple[float, float, float]:
    draws = rng.integers(0, len(delta), size=(200_000, len(delta)))
    bootstrap = delta[draws].mean(axis=1)
    return (
        float(delta.mean()),
        float(np.quantile(bootstrap, 0.025)),
        float(np.quantile(bootstrap, 0.975)),
    )


def probe_top1(payload: dict[str, Any], representation: str) -> float:
    return 100 * float(payload["representations"][representation]["top1"])


def representation_and_caption_figure(
    old_eval: dict[str, Any],
    wbr_eval: dict[str, Any],
    old_probe: dict[str, Any],
    wbr_probe: dict[str, Any],
) -> tuple[go.Figure, list[dict[str, Any]]]:
    fig = make_subplots(
        rows=1,
        cols=2,
        column_widths=[0.38, 0.62],
        horizontal_spacing=0.16,
        subplot_titles=[
            "A · Stage-1 visual decoding",
            "B · Caption change, WBR − old schedule",
        ],
    )
    representations = ["native_hidden", "student_projected"]
    names = ["Native hidden", "Student projected"]
    old_values = [probe_top1(old_probe, name) for name in representations]
    wbr_values = [probe_top1(wbr_probe, name) for name in representations]
    for y, old_value, wbr_value in zip(names, old_values, wbr_values, strict=True):
        fig.add_trace(
            go.Scatter(
                x=[old_value, wbr_value],
                y=[y, y],
                mode="lines",
                line={"color": "#B7BEC5", "width": 3},
                showlegend=False,
                hoverinfo="skip",
            ),
            row=1,
            col=1,
        )
    fig.add_trace(
        go.Scatter(
            x=old_values,
            y=names,
            mode="markers",
            name="Old schedule",
            marker={"size": 12, "color": "white", "line": {"color": OLD, "width": 3}},
            hovertemplate="%{y}<br>old=%{x:.3f}%<extra></extra>",
        ),
        row=1,
        col=1,
    )
    fig.add_trace(
        go.Scatter(
            x=wbr_values,
            y=names,
            mode="markers+text",
            name="Write before read",
            marker={"size": 12, "color": WBR},
            text=[f"+{new - old:.3f} pp" for old, new in zip(old_values, wbr_values, strict=True)],
            textposition="middle right",
            hovertemplate="%{y}<br>WBR=%{x:.3f}%<extra></extra>",
        ),
        row=1,
        col=1,
    )

    metric_specs = [
        (
            "Correct NLL ↓",
            values(wbr_eval, "correct", "all") - values(old_eval, "correct", "all"),
            False,
        ),
        (
            "First8 NLL ↓",
            values(wbr_eval, "correct", "first_8") - values(old_eval, "correct", "first_8"),
            False,
        ),
        (
            "Shuffled gap ↑",
            gaps(wbr_eval, "shuffled", "all") - gaps(old_eval, "shuffled", "all"),
            True,
        ),
        (
            "First8 shuffle gap ↑",
            gaps(wbr_eval, "shuffled", "first_8") - gaps(old_eval, "shuffled", "first_8"),
            True,
        ),
        ("Blank gap ↑", gaps(wbr_eval, "blank", "all") - gaps(old_eval, "blank", "all"), True),
    ]
    rng = np.random.default_rng(20260819)
    intervals: list[dict[str, Any]] = []
    for label, delta, higher_is_better in metric_specs:
        mean, low, high = paired_ci(delta, rng)
        significant = low > 0 or high < 0
        favorable = mean > 0 if higher_is_better else mean < 0
        color = (GOOD if favorable else BAD) if significant else "#7A8288"
        intervals.append({"label": label, "mean": mean, "low": low, "high": high, "color": color})
    fig.add_trace(
        go.Scatter(
            x=[item["mean"] for item in intervals],
            y=[item["label"] for item in intervals],
            mode="markers",
            marker={"size": 11, "color": [item["color"] for item in intervals]},
            error_x={
                "type": "data",
                "symmetric": False,
                "array": [item["high"] - item["mean"] for item in intervals],
                "arrayminus": [item["mean"] - item["low"] for item in intervals],
                "thickness": 2,
                "width": 6,
            },
            name="Paired mean ± 95% CI",
            showlegend=False,
            customdata=[[item["low"], item["high"]] for item in intervals],
            hovertemplate=(
                "%{y}<br>Δ=%{x:+.4f} nat/token"
                "<br>95% CI [%{customdata[0]:+.4f}, %{customdata[1]:+.4f}]<extra></extra>"
            ),
        ),
        row=1,
        col=2,
    )
    fig.add_vline(x=0, line={"color": "#444", "width": 1.4, "dash": "dot"}, row=1, col=2)
    paper_style(fig, height=570)
    fig.update_layout(
        title={
            "text": "The code defect was real; the caption hypothesis was not supported",
            "x": 0.01,
            "xanchor": "left",
            "font": {"size": 24},
        }
    )
    fig.update_xaxes(title_text="ImageNet-1k top-1 (%)", range=[66.8, 74.6], row=1, col=1)
    fig.update_xaxes(title_text="Paired Δ (nat / supervised token)", row=1, col=2)
    return fig, intervals


def matched_training_figure(old_state: dict[str, Any], wbr_state: dict[str, Any]) -> go.Figure:
    old = {row["step"]: row for row in old_state["log_history"] if "loss" in row}
    wbr = {row["step"]: row for row in wbr_state["log_history"] if "loss" in row}
    steps = np.asarray(sorted(old.keys() & wbr.keys()), dtype=int)
    loss_delta = np.asarray([wbr[step]["loss"] - old[step]["loss"] for step in steps])
    cosine_delta = np.asarray(
        [
            wbr[step]["retention_token_cosine"] - old[step]["retention_token_cosine"]
            for step in steps
        ]
    )

    def rolling(values_: np.ndarray, window: int = 50) -> np.ndarray:
        prefix = np.cumsum(np.insert(values_, 0, 0.0))
        output = np.empty_like(values_)
        for index in range(len(values_)):
            start = max(0, index + 1 - window)
            output[index] = (prefix[index + 1] - prefix[start]) / (index + 1 - start)
        return output

    fig = make_subplots(
        rows=1,
        cols=2,
        horizontal_spacing=0.14,
        subplot_titles=["A · Total training objective", "B · Stage-1 token retention"],
    )
    for column, delta, color, label in [
        (1, loss_delta, PURPLE, "WBR − old loss"),
        (2, cosine_delta, WBR, "WBR − old cosine"),
    ]:
        fig.add_trace(
            go.Scatter(
                x=steps,
                y=delta,
                mode="lines",
                line={"color": color, "width": 1},
                opacity=0.22,
                name="Per logged step",
                legendgroup=f"raw-{column}",
                showlegend=column == 1,
                hovertemplate=f"step=%{{x}}<br>{label}=%{{y:+.5f}}<extra></extra>",
            ),
            row=1,
            col=column,
        )
        fig.add_trace(
            go.Scatter(
                x=steps,
                y=rolling(delta),
                mode="lines",
                line={"color": color, "width": 3},
                name="50-step rolling mean",
                legendgroup=f"rolling-{column}",
                showlegend=column == 1,
                hovertemplate=f"step=%{{x}}<br>rolling {label}=%{{y:+.5f}}<extra></extra>",
            ),
            row=1,
            col=column,
        )
        fig.add_hline(y=0, line={"color": "#444", "width": 1.2, "dash": "dot"}, row=1, col=column)
    paper_style(fig, height=500)
    fig.update_layout(
        title={
            "text": "The matched model did optimize; this is not a frozen-module failure",
            "x": 0.01,
            "xanchor": "left",
            "font": {"size": 24},
        }
    )
    fig.update_xaxes(title_text="Caption-training step", row=1, col=1)
    fig.update_xaxes(title_text="Caption-training step", row=1, col=2)
    fig.update_yaxes(title_text="Δ loss (lower favors WBR)", row=1, col=1)
    fig.update_yaxes(title_text="Δ cosine (higher favors WBR)", row=1, col=2)
    return fig


def control_gap_decomposition_figure(
    old_eval: dict[str, Any], wbr_eval: dict[str, Any]
) -> go.Figure:
    categories: list[str] = []
    first_contributions: list[float] = []
    text_contributions: list[float] = []
    totals: list[float] = []
    for schedule, payload in [("Old", old_eval), ("WBR", wbr_eval)]:
        correct_count = values(payload, "correct", "all", "count")
        for condition in ["shuffled", "blank"]:
            total = gaps(payload, condition, "all")
            first = gaps(payload, condition, "first_1") / correct_count
            categories.append(f"{schedule}<br>{condition}")
            first_contributions.append(float(first.mean()))
            text_contributions.append(float((total - first).mean()))
            totals.append(float(total.mean()))
    fig = go.Figure()
    fig.add_trace(
        go.Bar(
            x=categories,
            y=first_contributions,
            name="First target: final image-row query",
            marker_color="#D99A43",
            hovertemplate="%{x}<br>first-target contribution=%{y:+.4f}<extra></extra>",
        )
    )
    fig.add_trace(
        go.Bar(
            x=categories,
            y=text_contributions,
            name="Remaining 63 text queries",
            marker_color=WBR,
            hovertemplate="%{x}<br>text-query contribution=%{y:+.4f}<extra></extra>",
        )
    )
    fig.add_trace(
        go.Scatter(
            x=categories,
            y=totals,
            mode="markers+text",
            name="Reported all-token gap",
            marker={"size": 11, "color": INK, "symbol": "diamond"},
            text=[f"{value:+.3f}" for value in totals],
            textposition=["top center" if value >= 0 else "bottom center" for value in totals],
            hovertemplate="%{x}<br>total gap=%{y:+.4f}<extra></extra>",
        )
    )
    paper_style(fig, height=560)
    fig.update_layout(
        barmode="relative",
        title={
            "text": "Blank sensitivity is not evidence that text queries read image semantics",
            "x": 0.01,
            "xanchor": "left",
            "font": {"size": 24},
        },
    )
    fig.add_hline(y=0, line={"color": "#444", "width": 1.2})
    fig.update_yaxes(title_text="Contribution to 64-token NLL gap (nat / token)")
    return fig


def per_image_figure(old_eval: dict[str, Any], wbr_eval: dict[str, Any]) -> go.Figure:
    old_values = values(old_eval, "correct", "all")
    wbr_values = values(wbr_eval, "correct", "all")
    keys = ordered_keys(old_eval)
    rows = generation_index(old_eval)
    labels = [f"{index:02d}" for index in range(1, len(keys) + 1)]
    low = float(min(old_values.min(), wbr_values.min()) - 0.04)
    high = float(max(old_values.max(), wbr_values.max()) + 0.04)
    fig = go.Figure()
    fig.add_trace(
        go.Scatter(
            x=[low, high],
            y=[low, high],
            mode="lines",
            line={"color": "#777", "width": 1.5, "dash": "dash"},
            showlegend=False,
            hoverinfo="skip",
        )
    )
    fig.add_trace(
        go.Scatter(
            x=old_values,
            y=wbr_values,
            mode="markers+text",
            marker={
                "size": 13,
                "color": np.where(wbr_values < old_values, GOOD, BAD),
                "line": {"color": "white", "width": 1},
            },
            text=labels,
            textposition="top center",
            customdata=[[key, rows[key]["reference"][:180]] for key in keys],
            hovertemplate=(
                "sample %{text} · %{customdata[0]}<br>old=%{x:.4f}<br>WBR=%{y:.4f}"
                "<br>reference: %{customdata[1]}<extra></extra>"
            ),
            showlegend=False,
        )
    )
    paper_style(fig, height=620, legend=False)
    fig.update_layout(
        title={
            "text": "No hidden aggregate win: only 5 of 12 images improve in correct NLL",
            "x": 0.01,
            "xanchor": "left",
            "font": {"size": 24},
        }
    )
    fig.update_xaxes(title_text="Old-schedule correct NLL", range=[low, high])
    fig.update_yaxes(title_text="Write-before-read correct NLL", range=[low, high], scaleanchor="x")
    return fig


def first_sentence(text: str) -> str:
    for separator in [". ", "! ", "? "]:
        if separator in text:
            return text.split(separator, 1)[0] + separator.strip()
    return text


def caption_table(old_eval: dict[str, Any], wbr_eval: dict[str, Any]) -> str:
    old_rows = generation_index(old_eval)
    wbr_rows = generation_index(wbr_eval)
    rows = []
    for index, key in enumerate(ordered_keys(old_eval), start=1):
        old_row = old_rows[key]
        wbr_row = wbr_rows[key]
        rows.append(
            "<tr>"
            f"<td><b>{index:02d}</b><br><code>{html.escape(key)}</code></td>"
            f"<td>{html.escape(first_sentence(old_row['reference']))}</td>"
            f"<td>{html.escape(first_sentence(old_row['baseline_correct']))}</td>"
            f"<td>{html.escape(first_sentence(wbr_row['baseline_correct']))}</td>"
            "</tr>"
        )
    return (
        '<div class="verdict"><b>Strict primary-subject match</b>'
        "<span><em>Old schedule</em> 0 / 12</span>"
        "<span><em>Write before read</em> 0 / 12</span></div>"
        '<div class="table-wrap"><table><thead><tr><th>Sample</th><th>Reference opening</th>'
        f"<th>Old generation</th><th>WBR generation</th></tr></thead><tbody>{''.join(rows)}"
        "</tbody></table></div>"
    )


def fragment(fig: go.Figure, include_plotly: bool, identifier: str) -> str:
    return pio.to_html(
        fig,
        full_html=False,
        include_plotlyjs="cdn" if include_plotly else False,
        config=CONFIG,
        div_id=f"plot-{identifier}",
    )


def render_report(
    *,
    old_eval: dict[str, Any],
    wbr_eval: dict[str, Any],
    figures: list[tuple[str, str, str]],
    intervals: list[dict[str, Any]],
) -> str:
    sections = []
    for index, (identifier, caption, figure_html) in enumerate(figures, start=1):
        sections.append(
            f'<section class="figure" id="{identifier}"><div class="figure-no">Figure {index}</div>'
            f'{figure_html}<p class="caption">{caption}</p></section>'
        )
    correct_interval = next(item for item in intervals if item["label"] == "Correct NLL ↓")
    return f"""<!doctype html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>Write-before-read causal audit</title>
<style>
:root{{--teal:{WBR};--ink:{INK};--muted:#606A73;--line:#DDE2E5;--soft:#F5F7F8;--bad:{BAD}}}
*{{box-sizing:border-box}} body{{margin:0;background:#EDF0F1;color:var(--ink);font-family:Arial,Helvetica,sans-serif;line-height:1.55}}
.page{{max-width:1380px;margin:auto;background:white;min-height:100vh;box-shadow:0 0 36px rgba(0,0,0,.08)}}
header{{padding:70px 78px 58px;background:linear-gradient(125deg,#09262D,#126B79 62%,#47A0A3);color:white}}
.eyebrow,.figure-no{{font-size:12px;letter-spacing:.15em;text-transform:uppercase;font-weight:800}} h1{{font-size:50px;line-height:1.04;max-width:1020px;margin:16px 0 20px;letter-spacing:-.03em}}
.dek{{font-size:20px;max-width:1030px;color:rgba(255,255,255,.88)}} main{{padding:48px 64px 80px}}
.answer{{display:grid;grid-template-columns:1.25fr .75fr;gap:20px;margin-bottom:42px}} .answer>div{{padding:24px 26px;background:var(--soft);border-top:5px solid var(--teal)}}
.answer .negative{{border-color:var(--bad)}} .answer b{{display:block;font-size:20px;margin-bottom:7px}} .answer span{{color:var(--muted)}}
.reliability{{display:grid;grid-template-columns:repeat(4,1fr);gap:13px;margin:16px 0 45px}} .reliability>div{{border:1px solid var(--line);border-radius:8px;padding:18px}}
.reliability b{{display:block;font-size:15px;margin-bottom:6px}} .reliability span{{font-size:13px;color:var(--muted)}}
.figure{{border-top:1px solid var(--line);padding:44px 0 52px}} .figure-no{{color:var(--teal);margin-bottom:8px}} .caption{{max-width:1120px;margin:14px auto 0;border-left:3px solid #AACFD2;padding:8px 0 8px 16px;color:#414B52;font-size:15px}}
.verdict{{display:flex;gap:25px;align-items:center;background:#FFF5F4;border-left:5px solid var(--bad);padding:18px 22px;margin:14px 0 22px}} .verdict b{{margin-right:auto}} .verdict span{{font-weight:700}} .verdict em{{display:block;font-size:11px;font-style:normal;text-transform:uppercase;color:var(--muted)}}
.table-wrap{{overflow-x:auto}} table{{width:100%;border-collapse:collapse;font-size:13px;line-height:1.42}} th{{background:#132B31;color:white;text-align:left;padding:12px;min-width:230px}} th:first-child{{min-width:105px}} td{{vertical-align:top;padding:12px;border-bottom:1px solid var(--line)}} tbody tr:nth-child(even){{background:var(--soft)}} code{{font:11px ui-monospace,SFMono-Regular,Menlo,monospace;color:#5C6670;word-break:break-all}}
.guardrails{{margin-top:42px;background:var(--soft);padding:25px;border-radius:8px}} .guardrails b{{display:block;margin-bottom:8px}} .guardrails p{{margin:5px 0;color:#525C64;font-size:14px}}
@media(max-width:900px){{header{{padding:45px 26px}} h1{{font-size:35px}} main{{padding:32px 18px}} .answer,.reliability{{grid-template-columns:1fr}} .verdict{{display:block}} .verdict span{{display:inline-block;margin:12px 18px 0 0}} .modebar-container{{display:none!important}}}}
</style></head><body><div class="page">
<header><div class="eyebrow">ARM-C · matched causal audit</div><h1>Fixing the read horizon restores gradients—not grounding</h1>
<div class="dek">A strict old-schedule versus write-before-read comparison separates four claims that are easy to conflate: gradient reachability, visual decodability, optimization, and semantic caption use.</div></header>
<main><div class="answer"><div><b>Mechanism result: positive</b><span>The final Visual FFN now receives late-caption gradient, and matched Stage-1 ImageNet attentive-probe top-1 rises by 3.57–3.75 percentage points.</span></div>
<div class="negative"><b>Grounding result: negative</b><span>Correct-caption NLL changes by {correct_interval["mean"]:+.4f} nat/token (95% fixed-image CI {correct_interval["low"]:+.4f} to {correct_interval["high"]:+.4f}); strict subject recovery remains 0/12.</span></div></div>
<div class="reliability"><div><b>Gradient reachability</b><span>Same old checkpoint, same 12 image-caption pairs, same loss: layer-28 late gradient changes from 12/12 exact zero to 12/12 nonzero.</span></div>
<div><b>Representation</b><span>Attentive probe on ImageNet-1k validation. This tests decodability, not language grounding.</span></div>
<div><b>Optimization</b><span>Exactly matched 1,000-step runs: 59,865 samples, 36.75M tokens, and all 861.1M parameters trainable in both arms.</span></div>
<div><b>Caption causality</b><span>Same 12 fixed image-caption keys with paired 200k bootstrap. Good for a functionality diagnostic; not a seed-level or broad held-out estimate.</span></div></div>
{"".join(sections)}
<section class="figure" id="generation-audit"><div class="figure-no">Generation audit</div><h2>Actual greedy captions remain template-driven in both arms</h2>{caption_table(old_eval, wbr_eval)}
<p class="caption"><b>Semantic end point.</b> The strict audit asks whether the generated opening identifies the reference image's primary subject. This is deliberately shown separately from token NLL and perturbation sensitivity.</p></section>
<div class="guardrails"><b>What this comparison can—and cannot—support</b><p>The causal defect is established: write-after-read removes the last layer's late-caption path, and reordering restores it. The matched retrain also verifies that the modified computation is optimizable.</p><p>The caption hypothesis is not supported: none of the paired NLL intervals shows a reliable semantic improvement, and actual subjects remain wrong. Blank-image sensitivity is especially unsafe because the first supervised target is predicted directly from the final image row.</p><p>The remaining bottleneck is therefore downstream of visual feature existence and gradient reachability: the shared attention/query route still fails to turn those features into correct object-language binding.</p></div>
</main></div></body></html>"""


def main() -> None:
    args = parse_args()
    old_eval = load_json(args.old_eval)
    wbr_eval = load_json(args.wbr_eval)
    old_state = load_json(args.old_trainer_state)
    wbr_state = load_json(args.wbr_trainer_state)
    old_probe = load_json(args.old_probe)
    wbr_probe = load_json(args.wbr_probe)
    overview, intervals = representation_and_caption_figure(
        old_eval, wbr_eval, old_probe, wbr_probe
    )
    figures = [
        (
            "claim-separation",
            "<b>Different claims require different endpoints.</b> The Stage-1 probe result is a clear representation gain. In the paired caption forest plot, every semantic/sensitivity interval crosses zero except the blank gap, which moves in the adverse direction. Intervals resample the 12 fixed images, not training seeds.",
            fragment(overview, True, "claim-separation"),
        ),
        (
            "optimization",
            "<b>Experimental-sufficiency check.</b> Both runs expose all model parameters to the same 1,000 caption batches. WBR retains the Stage-1 target better on 986/1,000 logged steps; the final 100-step mean total loss is effectively tied. Failure is therefore not explained by freezing the rest of the model or by an inactive modified route.",
            fragment(matched_training_figure(old_state, wbr_state), False, "optimization"),
        ),
        (
            "control-decomposition",
            "<b>Query-origin decomposition.</b> Each bar exactly decomposes the reported 64-token perturbation gap. Under WBR, nearly the entire positive blank gap comes from the first target, whose query is the final image row; the remaining 63 genuine text queries contribute negatively. Shuffle is a cleaner semantic control, but its increase is not distinguishable on fixed12.",
            fragment(
                control_gap_decomposition_figure(old_eval, wbr_eval),
                False,
                "control-decomposition",
            ),
        ),
        (
            "paired-images",
            "<b>Paired endpoint.</b> Points below the diagonal favor WBR; points above favor the old schedule. The near-balanced 5/7 split and diagonal cloud show why a small aggregate NLL difference should not be narrated as recovery.",
            fragment(per_image_figure(old_eval, wbr_eval), False, "paired-images"),
        ),
    ]
    report = render_report(
        old_eval=old_eval,
        wbr_eval=wbr_eval,
        figures=figures,
        intervals=intervals,
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(report)
    print(args.output.resolve())


if __name__ == "__main__":
    main()
