"""Render the ARM-C protocol causality report from checked experimental artifacts."""

from __future__ import annotations

import argparse
import base64
import html
import json
from pathlib import Path

import numpy as np
import plotly.graph_objects as go
from plotly.subplots import make_subplots

COLORS = {
    "external": "#167D8D",
    "integrated": "#D55E00",
    "control": "#3D5A80",
    "shared": "#C8553D",
    "neutral": "#64748B",
}


def load_json(path: Path) -> dict:
    with path.open() as f:
        return json.load(f)


def percentile_ci(values: np.ndarray) -> tuple[float, float]:
    return float(np.quantile(values, 0.025)), float(np.quantile(values, 0.975))


def paired_bootstrap(
    base: dict[str, float], variant: dict[str, float], seed: int = 20260821
) -> tuple[float, float, float, float]:
    keys = sorted(base.keys() & variant.keys())
    delta = np.asarray([variant[k] - base[k] for k in keys], dtype=np.float64)
    if not len(delta):
        raise ValueError("No paired samples")
    rng = np.random.default_rng(seed)
    draws = delta[rng.integers(0, len(delta), size=(20_000, len(delta)))].mean(axis=1)
    low, high = percentile_ci(draws)
    return float(delta.mean()), low, high, float((delta > 0).mean())


def mean_bootstrap(values: list[float], seed: int = 20260821) -> tuple[float, float, float]:
    array = np.asarray(values, dtype=np.float64)
    rng = np.random.default_rng(seed)
    draws = array[rng.integers(0, len(array), size=(20_000, len(array)))].mean(axis=1)
    low, high = percentile_ci(draws)
    return float(array.mean()), low, high


def paired_mean_ratio_bootstrap(
    numerator: dict[str, float], denominator: dict[str, float], seed: int = 20260821
) -> tuple[float, float, float]:
    keys = sorted(numerator.keys() & denominator.keys())
    top = np.asarray([numerator[key] for key in keys], dtype=np.float64)
    bottom = np.asarray([denominator[key] for key in keys], dtype=np.float64)
    if not len(keys) or np.any(bottom <= 0):
        raise ValueError("paired ratio requires matched samples with positive denominators")
    rng = np.random.default_rng(seed)
    indices = rng.integers(0, len(keys), size=(20_000, len(keys)))
    draws = top[indices].mean(axis=1) / bottom[indices].mean(axis=1)
    low, high = percentile_ci(draws)
    return float(top.mean() / bottom.mean()), low, high


def apply_style(fig: go.Figure, *, height: int = 500) -> None:
    fig.update_layout(
        template="plotly_white",
        height=height,
        margin=dict(l=80, r=42, t=86, b=70),
        font=dict(family="Inter, Arial, sans-serif", size=14, color="#253347"),
        paper_bgcolor="#FFFFFF",
        plot_bgcolor="#FFFFFF",
        hoverlabel=dict(bgcolor="#FFFFFF", font_size=13),
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="left", x=0),
    )
    fig.update_xaxes(showgrid=False, zeroline=False, linecolor="#CBD5E1")
    fig.update_yaxes(gridcolor="#E8EEF3", zeroline=False, linecolor="#CBD5E1")


def trajectory_figure(control: dict, shared: dict, metric: str, title: str, ytitle: str) -> go.Figure:
    fig = go.Figure()
    for name, data, color, fill_color in (
        ("Final-only control", control, COLORS["control"], "rgba(61,90,128,0.13)"),
        ("Shared readout", shared, COLORS["shared"], "rgba(200,85,61,0.13)"),
    ):
        points = data["trajectory"][1:]
        x = [p["depth"] for p in points]
        mean = [p["metrics"][metric]["mean"] for p in points]
        low = [p["metrics"][metric]["ci_low"] for p in points]
        high = [p["metrics"][metric]["ci_high"] for p in points]
        fig.add_trace(
            go.Scatter(
                x=x + x[::-1],
                y=high + low[::-1],
                fill="toself",
                fillcolor=fill_color,
                line=dict(color="rgba(0,0,0,0)"),
                hoverinfo="skip",
                showlegend=False,
            )
        )
        fig.add_trace(
            go.Scatter(
                x=x,
                y=mean,
                name=name,
                mode="lines",
                line=dict(color=color, width=3),
                hovertemplate="Layer %{x}<br>mean=%{y:.3f}<extra>" + name + "</extra>",
            )
        )
    fig.update_layout(title=dict(text=title, x=0.01), xaxis_title="ARM-C layer", yaxis_title=ytitle)
    apply_style(fig)
    return fig


def handoff_arrays(
    data: dict, variant: str, depth: int, metric: str = "all"
) -> tuple[list[str], np.ndarray, np.ndarray]:
    rows = {(r["key"], r["variant"], r["depth"]): r for r in data["rows"]}
    keys = sorted({r["key"] for r in data["rows"]})
    gap = np.asarray(
        [
            rows[(key, "shuffled", -1)]["nll"][metric]
            - rows[(key, "correct", -1)]["nll"][metric]
            for key in keys
        ],
        dtype=np.float64,
    )
    recovery = np.asarray(
        [
            rows[(key, "shuffled", -1)]["nll"][metric]
            - rows[(key, variant, depth)]["nll"][metric]
            for key in keys
        ],
        dtype=np.float64,
    )
    return keys, gap, recovery


def normalized_handoff_trajectory(
    data: dict, variant: str, *, seed: int
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    num_layers = len(data["summary"][variant]) - 1
    means, lows, highs = [], [], []
    for depth in range(num_layers + 1):
        _, gap, recovery = handoff_arrays(data, variant, depth)
        rng = np.random.default_rng(seed + depth)
        indices = rng.integers(0, len(gap), size=(20_000, len(gap)))
        draws = recovery[indices].mean(axis=1) / gap[indices].mean(axis=1)
        means.append(float(recovery.mean() / gap.mean()))
        low, high = percentile_ci(draws)
        lows.append(low)
        highs.append(high)
    return np.asarray(means), np.asarray(lows), np.asarray(highs)


def handoff_figure(native: dict, external: dict) -> tuple[go.Figure, dict[str, float]]:
    if not native["replay_exact"] or not external["replay_exact"]:
        raise ValueError("handoff artifacts must pass exact replay")
    native_keys, _, _ = handoff_arrays(native, "image_rows", 0)
    external_keys, _, _ = handoff_arrays(external, "image_rows", 0)
    if native_keys != external_keys:
        raise ValueError("native and external handoff artifacts must use the same sample keys")

    fig = make_subplots(
        rows=1,
        cols=2,
        subplot_titles=(
            "Correct evidence still recoverable from image rows",
            "Correct evidence already acquired by text rows",
        ),
        horizontal_spacing=0.14,
    )
    trajectories: dict[tuple[str, str], tuple[np.ndarray, np.ndarray, np.ndarray]] = {}
    for variant_index, variant in enumerate(("image_rows", "text_rows")):
        for model_index, (name, data, color, fill) in enumerate(
            (
                ("External ARM-C reader", external, COLORS["external"], "rgba(22,125,141,0.13)"),
                ("Integrated/native", native, COLORS["integrated"], "rgba(213,94,0,0.12)"),
            )
        ):
            mean, low, high = normalized_handoff_trajectory(
                data,
                variant,
                seed=20260821 + 1000 * variant_index + 100 * model_index,
            )
            trajectories[(name, variant)] = (mean, low, high)
            depth = np.arange(len(mean))
            fig.add_trace(
                go.Scatter(
                    x=np.concatenate([depth, depth[::-1]]),
                    y=np.concatenate([high, low[::-1]]),
                    fill="toself",
                    fillcolor=fill,
                    line=dict(color="rgba(0,0,0,0)"),
                    hoverinfo="skip",
                    showlegend=False,
                ),
                row=1,
                col=variant_index + 1,
            )
            fig.add_trace(
                go.Scatter(
                    x=depth,
                    y=mean,
                    name=name,
                    legendgroup=name,
                    showlegend=variant_index == 0,
                    mode="lines",
                    line=dict(color=color, width=3),
                    hovertemplate=(
                        "Layer %{x}<br>fraction of total gap=%{y:.1%}<extra>" + name + "</extra>"
                    ),
                ),
                row=1,
                col=variant_index + 1,
            )
        fig.add_hline(
            y=0.5,
            line_dash="dot",
            line_color="#94A3B8",
            row=1,
            col=variant_index + 1,
        )
        fig.update_xaxes(title_text="Decoder boundary", dtick=4, row=1, col=variant_index + 1)
        fig.update_yaxes(tickformat=".0%", range=[-0.06, 1.08], row=1, col=variant_index + 1)

    def midpoint(model_name: str, variant: str) -> int:
        values = trajectories[(model_name, variant)][0]
        if variant == "image_rows":
            return int(np.flatnonzero(values <= 0.5)[0])
        return int(np.flatnonzero(values >= 0.5)[0])

    native_mid = midpoint("Integrated/native", "image_rows")
    external_mid = midpoint("External ARM-C reader", "image_rows")
    native_text_mid = midpoint("Integrated/native", "text_rows")
    external_text_mid = midpoint("External ARM-C reader", "text_rows")
    fig.add_annotation(
        x=native_mid,
        y=0.5,
        text=f"Native midpoint: L{native_mid}",
        showarrow=True,
        arrowhead=2,
        ax=-55,
        ay=-48,
        font=dict(color=COLORS["integrated"]),
        row=1,
        col=1,
    )
    fig.add_annotation(
        x=external_mid,
        y=0.5,
        text=f"External midpoint: L{external_mid}",
        showarrow=True,
        arrowhead=2,
        ax=48,
        ay=48,
        font=dict(color=COLORS["external"]),
        row=1,
        col=1,
    )
    fig.update_layout(
        title=dict(text="Native hands off its much weaker visual effect about seven layers early", x=0.01)
    )
    apply_style(fig, height=510)

    _, native_gap, native_l16 = handoff_arrays(native, "image_rows", 16)
    _, external_gap, external_l16 = handoff_arrays(external, "image_rows", 16)
    rng = np.random.default_rng(20260821)
    indices = rng.integers(0, len(native_gap), size=(20_000, len(native_gap)))
    ratio_delta = (
        external_l16[indices].mean(axis=1) / external_gap[indices].mean(axis=1)
        - native_l16[indices].mean(axis=1) / native_gap[indices].mean(axis=1)
    )
    gap_delta = (external_gap - native_gap)[indices].mean(axis=1)
    ratio_low, ratio_high = percentile_ci(ratio_delta)
    gap_low, gap_high = percentile_ci(gap_delta)
    stats = {
        "native_gap": float(native_gap.mean()),
        "external_gap": float(external_gap.mean()),
        "gap_delta": float(external_gap.mean() - native_gap.mean()),
        "gap_delta_low": gap_low,
        "gap_delta_high": gap_high,
        "native_l16_fraction": float(native_l16.mean() / native_gap.mean()),
        "external_l16_fraction": float(external_l16.mean() / external_gap.mean()),
        "l16_fraction_delta": float(
            external_l16.mean() / external_gap.mean() - native_l16.mean() / native_gap.mean()
        ),
        "l16_fraction_delta_low": ratio_low,
        "l16_fraction_delta_high": ratio_high,
        "native_image_midpoint": native_mid,
        "external_image_midpoint": external_mid,
        "native_text_midpoint": native_text_mid,
        "external_text_midpoint": external_text_mid,
    }
    return fig, stats


def visual_maturation_figure(
    maturation: dict, native_handoff: dict
) -> tuple[go.Figure, dict[str, float]]:
    replay = maturation["protocol"]["final_replay"]
    if not replay["allclose"] or replay["projection_max_absolute_error"] != 0:
        raise ValueError("visual-maturation artifact did not pass final-readout replay")
    rows = maturation["rows"]
    keys = sorted({row["key"] for row in rows})
    handoff_keys, _, _ = handoff_arrays(native_handoff, "text_rows", 16)
    if keys != handoff_keys:
        raise ValueError("visual maturation and native handoff must use the same sample keys")

    fig = make_subplots(
        rows=1,
        cols=2,
        subplot_titles=(
            "One frozen readout: alignment to the same SigLIP2 target",
            "Every image becomes more aligned after L16",
        ),
        horizontal_spacing=0.16,
        column_widths=(0.58, 0.42),
    )
    metric_specs = (
        ("token_cosine", "Token cosine", COLORS["external"], "rgba(22,125,141,0.13)"),
        (
            "centered_token_cosine",
            "Centered-token cosine",
            COLORS["integrated"],
            "rgba(213,94,0,0.12)",
        ),
    )
    for metric, name, color, fill in metric_specs:
        depth = [point["depth"] for point in maturation["trajectory"]]
        mean = [point["metrics"][metric]["mean"] for point in maturation["trajectory"]]
        low = [point["metrics"][metric]["ci_low"] for point in maturation["trajectory"]]
        high = [point["metrics"][metric]["ci_high"] for point in maturation["trajectory"]]
        fig.add_trace(
            go.Scatter(
                x=depth + depth[::-1],
                y=high + low[::-1],
                fill="toself",
                fillcolor=fill,
                line=dict(color="rgba(0,0,0,0)"),
                hoverinfo="skip",
                showlegend=False,
            ),
            row=1,
            col=1,
        )
        fig.add_trace(
            go.Scatter(
                x=depth,
                y=mean,
                name=name,
                legendgroup=name,
                mode="lines",
                line=dict(color=color, width=3),
                hovertemplate="Layer %{x}<br>cosine=%{y:.3f}<extra>" + name + "</extra>",
            ),
            row=1,
            col=1,
        )
    fig.add_vrect(
        x0=16,
        x1=28,
        fillcolor="rgba(100,116,139,0.08)",
        line_width=0,
        annotation_text="native text acquisition has nearly plateaued",
        annotation_position="top left",
        row=1,
        col=1,
    )
    fig.update_xaxes(title_text="Shared-decoder boundary", dtick=4, row=1, col=1)
    fig.update_yaxes(title_text="Cosine to frozen teacher target", range=[-0.03, 0.59], row=1, col=1)

    centered = {
        (row["key"], row["depth"]): row["metrics"]["centered_token_cosine"] for row in rows
    }
    ordered = sorted(keys, key=lambda key: centered[(key, 16)])
    for index, key in enumerate(ordered):
        fig.add_trace(
            go.Scatter(
                x=[centered[(key, 16)], centered[(key, 28)]],
                y=[index, index],
                mode="lines",
                line=dict(color="#CBD5E1", width=2),
                hoverinfo="skip",
                showlegend=False,
            ),
            row=1,
            col=2,
        )
    for depth, name, color, symbol in (
        (16, "At reader plateau (L16)", COLORS["integrated"], "circle"),
        (28, "Final writer (L28)", COLORS["external"], "diamond"),
    ):
        fig.add_trace(
            go.Scatter(
                x=[centered[(key, depth)] for key in ordered],
                y=list(range(len(ordered))),
                name=name,
                mode="markers",
                marker=dict(size=9, color=color, symbol=symbol),
                hovertemplate="sample %{y}<br>centered cosine=%{x:.3f}<extra>" + name + "</extra>",
            ),
            row=1,
            col=2,
        )
    fig.update_xaxes(title_text="Centered-token cosine", row=1, col=2)
    fig.update_yaxes(
        title_text="Fixed caption sample",
        tickmode="array",
        tickvals=list(range(len(ordered))),
        ticktext=[str(index + 1) for index in range(len(ordered))],
        row=1,
        col=2,
    )
    fig.update_layout(
        title=dict(text="The native reader stops before the visual writer finishes", x=0.01)
    )
    apply_style(fig, height=540)

    def depth_values(metric: str, depth: int) -> dict[str, float]:
        return {
            row["key"]: row["metrics"][metric]
            for row in rows
            if int(row["depth"]) == depth
        }

    token_delta = paired_bootstrap(depth_values("token_cosine", 16), depth_values("token_cosine", 28))
    centered_delta = paired_bootstrap(
        depth_values("centered_token_cosine", 16), depth_values("centered_token_cosine", 28)
    )
    pooled_delta = paired_bootstrap(
        depth_values("pooled_cosine", 16), depth_values("pooled_cosine", 28)
    )
    text_mean, _, _ = normalized_handoff_trajectory(native_handoff, "text_rows", seed=20260821)
    return fig, {
        "token_delta": token_delta[0],
        "token_delta_low": token_delta[1],
        "token_delta_high": token_delta[2],
        "token_positive_fraction": token_delta[3],
        "centered_delta": centered_delta[0],
        "centered_delta_low": centered_delta[1],
        "centered_delta_high": centered_delta[2],
        "centered_positive_fraction": centered_delta[3],
        "pooled_delta": pooled_delta[0],
        "pooled_delta_low": pooled_delta[1],
        "pooled_delta_high": pooled_delta[2],
        "pooled_positive_fraction": pooled_delta[3],
        "native_text_l16": float(text_mean[16]),
        "native_text_l24": float(text_mean[24]),
        "native_text_l28": float(text_mean[28]),
        "loss_replay_error": float(replay["continued_loss_max_absolute_error"]),
    }


def counterfactual_gradient_figure(data: dict) -> tuple[go.Figure, dict[str, float]]:
    """Compare ordinary CE pressure with its image-specific reader component."""

    required = {"external1000", "external_final", "integrated1000", "integrated_final"}
    if not required.issubset(data["models"]):
        raise ValueError("counterfactual-gradient artifact is missing required checkpoints")

    def rows(model: str, group: str) -> dict[str, dict]:
        result = {}
        for sample in data["models"][model]["samples"]:
            matches = [
                row
                for row in sample["gradients"]
                if row["group"] == group and row["layer"] is None
            ]
            if len(matches) != 1:
                raise ValueError(f"expected one {group} aggregate for {model}/{sample['key']}")
            result[sample["key"]] = matches[0]
        return result

    def correct_rms(model: str) -> dict[str, float]:
        return {
            key: row["objectives"]["full"]["conditions"]["correct"]["rms"]
            for key, row in rows(model, "reader_attention").items()
        }

    def residual_rms(model: str) -> dict[str, float]:
        return {
            key: row["objectives"]["full"]["comparisons"]["shuffled"][
                "counterfactual_residual_l2"
            ]
            / np.sqrt(row["numel"])
            for key, row in rows(model, "reader_attention").items()
        }

    def residual_fraction(model: str) -> dict[str, float]:
        return {
            key: row["objectives"]["full"]["comparisons"]["shuffled"][
                "counterfactual_residual_to_correct_l2"
            ]
            for key, row in rows(model, "reader_attention").items()
        }

    def nll_gap(model: str) -> dict[str, float]:
        return {
            sample["key"]: sample["conditions"]["shuffled"]["nll_full"]
            - sample["conditions"]["correct"]["nll_full"]
            for sample in data["models"][model]["samples"]
        }

    final_models = ("external_final", "integrated_final")
    names = ("External ARM-C", "Integrated/native")
    colors = (COLORS["external"], COLORS["integrated"])
    correct_stats = [mean_bootstrap(list(correct_rms(model).values())) for model in final_models]
    residual_stats = [mean_bootstrap(list(residual_rms(model).values())) for model in final_models]

    fig = make_subplots(
        rows=1,
        cols=2,
        subplot_titles=(
            "Final reader attention: total CE versus image-specific credit",
            "Does image-specific credit grow during caption training?",
        ),
        horizontal_spacing=0.16,
        column_widths=(0.48, 0.52),
    )
    scale = 1_000.0
    fig.add_trace(
        go.Bar(
            x=list(names),
            y=[stat[0] * scale for stat in correct_stats],
            name="Ordinary correct-image CE",
            marker=dict(color="#A8B4C2"),
            error_y=dict(
                type="data",
                symmetric=False,
                array=[(stat[2] - stat[0]) * scale for stat in correct_stats],
                arrayminus=[(stat[0] - stat[1]) * scale for stat in correct_stats],
                thickness=2,
                width=5,
            ),
            hovertemplate="%{x}<br>gradient RMS=%{y:.3f} ×10⁻³<extra></extra>",
        ),
        row=1,
        col=1,
    )
    fig.add_trace(
        go.Bar(
            x=list(names),
            y=[stat[0] * scale for stat in residual_stats],
            name="Image-specific residual (correct − shuffle)",
            marker=dict(color=list(colors)),
            error_y=dict(
                type="data",
                symmetric=False,
                array=[(stat[2] - stat[0]) * scale for stat in residual_stats],
                arrayminus=[(stat[0] - stat[1]) * scale for stat in residual_stats],
                thickness=2,
                width=5,
            ),
            hovertemplate="%{x}<br>residual RMS=%{y:.3f} ×10⁻³<extra></extra>",
        ),
        row=1,
        col=1,
    )
    fig.update_xaxes(title_text="Same 176.2M reader-attention parameters", row=1, col=1)
    fig.update_yaxes(title_text="Parameter-gradient RMS (×10⁻³)", rangemode="tozero", row=1, col=1)

    trajectory_stats = {}
    for name, stem, color in zip(names, ("external", "integrated"), colors, strict=True):
        models = (f"{stem}1000", f"{stem}_final")
        stats = [mean_bootstrap(list(residual_fraction(model).values())) for model in models]
        trajectory_stats[stem] = stats
        fig.add_trace(
            go.Scatter(
                x=["Step 1000", "Final"],
                y=[stat[0] for stat in stats],
                name=name,
                mode="lines+markers",
                line=dict(color=color, width=3),
                marker=dict(color=color, size=11),
                error_y=dict(
                    type="data",
                    symmetric=False,
                    array=[stat[2] - stat[0] for stat in stats],
                    arrayminus=[stat[0] - stat[1] for stat in stats],
                    thickness=2,
                    width=5,
                ),
                hovertemplate=(
                    "%{x}<br>image-specific / correct gradient=%{y:.3f}<extra>" + name + "</extra>"
                ),
            ),
            row=1,
            col=2,
        )
    fig.update_xaxes(title_text="Caption checkpoint", row=1, col=2)
    fig.update_yaxes(
        title_text="||g(correct) − g(shuffle)|| / ||g(correct)||",
        range=[0.18, 1.02],
        row=1,
        col=2,
    )
    fig.update_layout(
        barmode="group",
        title=dict(text="Native CE keeps updating the reader, but not in an image-specific direction", x=0.01),
    )
    apply_style(fig, height=520)

    external_ratio_change = paired_bootstrap(
        residual_fraction("external1000"), residual_fraction("external_final")
    )
    integrated_ratio_change = paired_bootstrap(
        residual_fraction("integrated1000"), residual_fraction("integrated_final")
    )
    external_gap_change = paired_bootstrap(nll_gap("external1000"), nll_gap("external_final"))
    integrated_gap_change = paired_bootstrap(
        nll_gap("integrated1000"), nll_gap("integrated_final")
    )
    correct_rms_difference = paired_bootstrap(
        correct_rms("integrated_final"), correct_rms("external_final")
    )
    residual_rms_difference = paired_bootstrap(
        residual_rms("integrated_final"), residual_rms("external_final")
    )
    target_tokens = [
        sample["conditions"]["correct"]["target_tokens"]
        for sample in data["models"]["integrated_final"]["samples"]
    ]
    first8_weights = [
        sample["conditions"]["correct"]["first8_full_ce_weight"]
        for sample in data["models"]["integrated_final"]["samples"]
    ]
    return fig, {
        "external_correct_rms": correct_stats[0][0],
        "integrated_correct_rms": correct_stats[1][0],
        "correct_rms_difference": correct_rms_difference[0],
        "correct_rms_difference_low": correct_rms_difference[1],
        "correct_rms_difference_high": correct_rms_difference[2],
        "external_residual_rms": residual_stats[0][0],
        "integrated_residual_rms": residual_stats[1][0],
        "residual_rms_difference": residual_rms_difference[0],
        "residual_rms_difference_low": residual_rms_difference[1],
        "residual_rms_difference_high": residual_rms_difference[2],
        "external_ratio_step1000": trajectory_stats["external"][0][0],
        "external_ratio_final": trajectory_stats["external"][1][0],
        "external_ratio_change": external_ratio_change[0],
        "external_ratio_change_low": external_ratio_change[1],
        "external_ratio_change_high": external_ratio_change[2],
        "integrated_ratio_step1000": trajectory_stats["integrated"][0][0],
        "integrated_ratio_final": trajectory_stats["integrated"][1][0],
        "integrated_ratio_change": integrated_ratio_change[0],
        "integrated_ratio_change_low": integrated_ratio_change[1],
        "integrated_ratio_change_high": integrated_ratio_change[2],
        "external_gap_change": external_gap_change[0],
        "external_gap_change_low": external_gap_change[1],
        "external_gap_change_high": external_gap_change[2],
        "integrated_gap_change": integrated_gap_change[0],
        "integrated_gap_change_low": integrated_gap_change[1],
        "integrated_gap_change_high": integrated_gap_change[2],
        "target_tokens": mean_bootstrap(target_tokens)[0],
        "first8_weight": mean_bootstrap(first8_weights)[0],
    }


def delayed_read_figure(
    baseline: dict, variants: dict[int, dict]
) -> tuple[go.Figure, dict[str, object]]:
    """Show when full-caption CE prefers language suffixes over visual grounding."""

    def baseline_values(metric: str, condition: str) -> dict[str, float]:
        return variant_values(baseline, metric, condition)

    def variant_values(data: dict, metric: str, condition: str) -> dict[str, float]:
        stem = "first8_nll" if metric == "first_8" else "nll"
        return {row["key"]: float(row[f"{stem}_{condition}"]) for row in data["rows"]}

    def late_values(data: dict) -> dict[str, float]:
        return {
            row["key"]: (
                float(row["nll_correct"]) * int(row["target_tokens_correct"])
                - float(row["first8_nll_correct"]) * int(row["first8_tokens_correct"])
            )
            / (int(row["target_tokens_correct"]) - int(row["first8_tokens_correct"]))
            for row in data["rows"]
        }

    baseline_keys = sorted(baseline_values("all", "correct"))
    for onset, data in {1: baseline, **variants}.items():
        if int(data["text_fusion_start_layer"]) != onset:
            raise ValueError(f"delayed-read artifact mismatch for onset {onset}")
        if [row["key"] for row in data["rows"]] != baseline_keys:
            raise ValueError(f"delayed-read sample keys do not match baseline at onset {onset}")

    onsets = [1, *sorted(variants)]
    trajectory: dict[int, dict[str, tuple[float, float, float]]] = {}
    for onset in onsets:
        data = baseline if onset == 1 else variants[onset]
        correct = variant_values(data, "all", "correct")
        shuffled = variant_values(data, "all", "shuffled")
        first_correct = variant_values(data, "first_8", "correct")
        first_shuffled = variant_values(data, "first_8", "shuffled")
        trajectory[onset] = {
            "correct": mean_bootstrap(list(correct.values()), seed=20260821 + onset),
            "gap": mean_bootstrap(
                [shuffled[key] - correct[key] for key in baseline_keys], seed=20260871 + onset
            ),
            "first8": mean_bootstrap(list(first_correct.values()), seed=20260921 + onset),
            "first8_gap": mean_bootstrap(
                [first_shuffled[key] - first_correct[key] for key in baseline_keys],
                seed=20260971 + onset,
            ),
        }

    selected = 15
    if selected not in variants:
        raise ValueError("delayed-read report requires the onset-15 diagnostic")
    selected_data = variants[selected]
    base_all = baseline_values("all", "correct")
    delayed_all = variant_values(selected_data, "all", "correct")
    base_first = baseline_values("first_8", "correct")
    delayed_first = variant_values(selected_data, "first_8", "correct")
    base_late = late_values(baseline)
    delayed_late = late_values(selected_data)
    delta_all = paired_bootstrap(base_all, delayed_all)
    delta_first = paired_bootstrap(base_first, delayed_first)
    delta_late = paired_bootstrap(base_late, delayed_late)

    token_counts = {
        row["key"]: int(row["target_tokens_correct"]) for row in baseline["rows"]
    }
    first_counts = {
        row["key"]: int(row["first8_tokens_correct"]) for row in baseline["rows"]
    }
    first_contribution = float(
        np.mean(
            [
                first_counts[key] / token_counts[key] * (delayed_first[key] - base_first[key])
                for key in baseline_keys
            ]
        )
    )
    late_contribution = float(
        np.mean(
            [
                (token_counts[key] - first_counts[key])
                / token_counts[key]
                * (delayed_late[key] - base_late[key])
                for key in baseline_keys
            ]
        )
    )
    if not np.isclose(first_contribution + late_contribution, delta_all[0], atol=1e-6):
        raise ValueError("first-eight and late-token NLL changes do not reconstruct full CE")
    first_weight = float(
        np.mean([first_counts[key] / token_counts[key] for key in baseline_keys])
    )

    fig = make_subplots(
        rows=1,
        cols=2,
        subplot_titles=(
            "A · Why a large early failure looks small in aggregate CE",
            "B · Grounding disappears as the reader is delayed",
        ),
        horizontal_spacing=0.17,
        column_widths=(0.43, 0.57),
    )
    fig.add_trace(
        go.Waterfall(
            x=["First 8 tokens", "Later caption tokens", "Full-caption CE"],
            y=[first_contribution, late_contribution, 0.0],
            measure=["relative", "relative", "total"],
            connector=dict(line=dict(color="#94A3B8", width=1.5)),
            increasing=dict(marker=dict(color=COLORS["integrated"])),
            decreasing=dict(marker=dict(color=COLORS["external"])),
            totals=dict(marker=dict(color="#334155")),
            text=[f"{first_contribution:+.3f}", f"{late_contribution:+.3f}", f"{delta_all[0]:+.3f}"],
            textposition="outside",
            hovertemplate="%{x}<br>weighted ΔNLL=%{y:+.4f}<extra></extra>",
            showlegend=False,
        ),
        row=1,
        col=1,
    )
    fig.update_yaxes(title_text="Contribution to Δ full-caption NLL", zeroline=True, row=1, col=1)

    for label, metric, color, dash in (
        ("First-8 shuffle gap", "first8_gap", COLORS["integrated"], "solid"),
        ("Full-caption shuffle gap", "gap", COLORS["external"], "dash"),
    ):
        stats = [trajectory[onset][metric] for onset in onsets]
        fig.add_trace(
            go.Scatter(
                x=onsets,
                y=[stat[0] for stat in stats],
                name=label,
                mode="lines+markers",
                line=dict(color=color, width=3, dash=dash),
                marker=dict(size=10),
                error_y=dict(
                    type="data",
                    symmetric=False,
                    array=[stat[2] - stat[0] for stat in stats],
                    arrayminus=[stat[0] - stat[1] for stat in stats],
                    thickness=2,
                    width=4,
                ),
                hovertemplate="First read at L%{x}<br>gap=%{y:.3f}<extra>" + label + "</extra>",
            ),
            row=1,
            col=2,
        )
    fig.update_xaxes(title_text="First layer where text may read image keys", dtick=7, row=1, col=2)
    fig.update_yaxes(title_text="Correct-vs-shuffled NLL gap", rangemode="tozero", row=1, col=2)
    fig.update_layout(
        title=dict(text="Full-caption CE dilutes the cost of losing early grounding", x=0.01)
    )
    apply_style(fig, height=535)

    baseline_gap = {
        key: baseline_values("all", "shuffled")[key] - base_all[key] for key in baseline_keys
    }
    delayed_gap = {
        key: variant_values(selected_data, "all", "shuffled")[key] - delayed_all[key]
        for key in baseline_keys
    }
    baseline_first_gap = {
        key: baseline_values("first_8", "shuffled")[key] - base_first[key]
        for key in baseline_keys
    }
    delayed_first_gap = {
        key: variant_values(selected_data, "first_8", "shuffled")[key] - delayed_first[key]
        for key in baseline_keys
    }
    return fig, {
        "onsets": onsets,
        "trajectory": trajectory,
        "selected": selected,
        "delta_all": delta_all,
        "delta_first": delta_first,
        "delta_late": delta_late,
        "delta_gap": paired_bootstrap(baseline_gap, delayed_gap),
        "delta_first_gap": paired_bootstrap(baseline_first_gap, delayed_first_gap),
        "first_contribution": first_contribution,
        "late_contribution": late_contribution,
        "first_weight": first_weight,
        "mean_target_tokens": float(np.mean(list(token_counts.values()))),
    }


def position_depth_gradient_figures(
    data: dict,
) -> tuple[go.Figure, go.Figure, dict[str, object]]:
    """Contrast how position-normalized caption credit reaches image rows."""
    models = list(data["models"].values())
    external = next(model for model in models if model["architecture"] == "external_encoder")
    native = next(model for model in models if model["architecture"] == "native_integrated")
    external_samples = {row["key"]: row for row in external["samples"]}
    native_samples = {row["key"]: row for row in native["samples"]}
    if sorted(external_samples) != sorted(native_samples):
        raise ValueError("position-depth external/native keys do not match")
    if any(
        row["predictor_protocol"]
        != {"target_1": "image_row", "targets_2_8": "text_rows"}
        for row in [*external["samples"], *native["samples"]]
    ):
        raise ValueError("position-depth predictor protocol was not verified")

    def sample_index(model: dict) -> dict[tuple[str, str, int], dict]:
        return {
            (sample["key"], row["objective"], int(row["depth"])): row
            for sample in model["samples"]
            for row in sample["depth_gradients"]
        }

    indices = {
        "external": sample_index(external),
        "native": sample_index(native),
    }
    keys = sorted(external_samples)
    objectives = ("tokens_2_8", "tokens_9_32", "tokens_33_128", "tokens_129_plus")
    labels = ("Targets 2–8", "Targets 9–32", "Targets 33–128", "Targets 129+")
    depths = list(range(int(external["num_decoder_layers"])))

    heatmap = make_subplots(
        rows=1,
        cols=2,
        subplot_titles=("External ARM-C reader", "Integrated/native reader"),
        horizontal_spacing=0.13,
    )
    for column, model_name in enumerate(("external", "native"), start=1):
        values = np.asarray(
            [
                [
                    np.mean(
                        [
                            indices[model_name][key, objective, depth][
                                "image_to_text_gradient_rms"
                            ]
                            for key in keys
                        ]
                    )
                    for depth in depths
                ]
                for objective in objectives
            ],
            dtype=np.float64,
        )
        heatmap.add_trace(
            go.Heatmap(
                x=depths,
                y=list(labels),
                z=np.log10(values),
                zmin=-3.0,
                zmax=0.0,
                colorscale=(
                    (0.0, "#F4F7F8"),
                    (0.25, "#D6E9E8"),
                    (0.55, "#76B7B2"),
                    (0.8, "#247A82"),
                    (1.0, "#123B50"),
                ),
                colorbar=(
                    dict(title="log10(image/text<br>gradient RMS)", x=1.02)
                    if column == 2
                    else None
                ),
                showscale=column == 2,
                customdata=values,
                hovertemplate=(
                    "After L%{x}<br>%{y}<br>image/text gradient RMS="
                    "%{customdata:.4f}<extra></extra>"
                ),
            ),
            row=1,
            col=column,
        )
        heatmap.add_vline(x=16, line_dash="dot", line_color="#D55E00", row=1, col=column)
        heatmap.update_xaxes(title_text="Decoder boundary", dtick=4, row=1, col=column)
        heatmap.update_yaxes(showticklabels=column == 1, row=1, col=column)
    heatmap.update_layout(
        title=dict(
            text="Equalized token-bin CE reaches the external image memory—not the native one",
            x=0.01,
        )
    )
    apply_style(heatmap, height=510)

    depth = 16
    bar = go.Figure()
    stats: dict[str, object] = {"depth": depth, "bins": {}}
    for model_name, label, color in (
        ("external", "External ARM-C", COLORS["external"]),
        ("native", "Integrated/native", COLORS["integrated"]),
    ):
        summaries = []
        for objective in objectives:
            values = [
                float(indices[model_name][key, objective, depth]["image_to_text_gradient_rms"])
                for key in keys
            ]
            summaries.append(mean_bootstrap(values, seed=20261000 + objectives.index(objective)))
        bar.add_trace(
            go.Bar(
                x=[summary[0] for summary in summaries],
                y=list(labels),
                name=label,
                orientation="h",
                marker_color=color,
                error_x=dict(
                    type="data",
                    symmetric=False,
                    array=[summary[2] - summary[0] for summary in summaries],
                    arrayminus=[summary[0] - summary[1] for summary in summaries],
                    thickness=2,
                    width=4,
                ),
                hovertemplate="%{y}<br>image/text gradient RMS=%{x:.4f}<extra>"
                + label
                + "</extra>",
            )
        )
    for objective, label in zip(objectives, labels, strict=True):
        external_ratio = {
            key: float(indices["external"][key, objective, depth]["image_to_text_gradient_rms"])
            for key in keys
        }
        native_ratio = {
            key: float(indices["native"][key, objective, depth]["image_to_text_gradient_rms"])
            for key in keys
        }
        external_residual = {
            key: float(indices["external"][key, objective, depth]["counterfactual_residual_rms"])
            / float(indices["external"][key, objective, depth]["text_gradient_rms"])
            for key in keys
        }
        native_residual = {
            key: float(indices["native"][key, objective, depth]["counterfactual_residual_rms"])
            / float(indices["native"][key, objective, depth]["text_gradient_rms"])
            for key in keys
        }
        weights = [
            float(indices["native"][key, objective, 0]["full_ce_weight"]) for key in keys
        ]
        stats["bins"][objective] = {
            "label": label,
            "external": mean_bootstrap(list(external_ratio.values())),
            "native": mean_bootstrap(list(native_ratio.values())),
            "external_to_native": paired_mean_ratio_bootstrap(
                external_ratio, native_ratio, seed=20261100 + objectives.index(objective)
            ),
            "residual_external_to_native": paired_mean_ratio_bootstrap(
                external_residual,
                native_residual,
                seed=20261200 + objectives.index(objective),
            ),
            "full_ce_weight": mean_bootstrap(weights),
        }
    first1_external = {
        key: float(indices["external"][key, "first1", 28]["image_gradient_rms"])
        for key in keys
    }
    first1_native = {
        key: float(indices["native"][key, "first1", 28]["image_gradient_rms"])
        for key in keys
    }
    stats["first1"] = {
        "full_ce_weight": mean_bootstrap(
            [float(indices["native"][key, "first1", 0]["full_ce_weight"]) for key in keys]
        ),
        "external": mean_bootstrap(list(first1_external.values())),
        "native": mean_bootstrap(list(first1_native.values())),
        "external_to_native": paired_mean_ratio_bootstrap(first1_external, first1_native),
    }
    bar.update_layout(
        title=dict(text="At L16, native backward visual sensitivity is 14–61× weaker", x=0.01),
        barmode="group",
        xaxis_type="log",
        xaxis_range=[-3.0, 0.1],
        xaxis_title="Image-row gradient RMS / text-row gradient RMS (log scale)",
        yaxis=dict(autorange="reversed"),
    )
    apply_style(bar, height=500)
    return heatmap, bar, stats


def position_gradient_training_figure(
    early: dict, final: dict
) -> tuple[go.Figure, dict[str, object]]:
    """Show how the same backward-sensitivity diagnostic changes during caption training."""

    def architecture(data: dict, name: str) -> dict:
        return next(model for model in data["models"].values() if model["architecture"] == name)

    def sample_index(model: dict) -> dict[tuple[str, str, int], dict]:
        return {
            (sample["key"], row["objective"], int(row["depth"])): row
            for sample in model["samples"]
            for row in sample["depth_gradients"]
        }

    architecture_specs = (
        ("external_encoder", "External ARM-C reader", COLORS["external"]),
        ("native_integrated", "Integrated/native reader", COLORS["integrated"]),
    )
    objectives = ("tokens_2_8", "tokens_9_32", "tokens_33_128", "tokens_129_plus")
    labels = ("Targets 2–8", "Targets 9–32", "Targets 33–128", "Targets 129+")
    depth = 16
    fig = make_subplots(
        rows=1,
        cols=2,
        subplot_titles=tuple(spec[1] for spec in architecture_specs),
        horizontal_spacing=0.13,
    )
    stats: dict[str, object] = {"depth": depth, "architectures": {}}
    shared_keys: list[str] | None = None
    for column, (architecture_name, label, color) in enumerate(architecture_specs, start=1):
        early_model = architecture(early, architecture_name)
        final_model = architecture(final, architecture_name)
        early_index = sample_index(early_model)
        final_index = sample_index(final_model)
        keys = sorted({sample["key"] for sample in early_model["samples"]})
        if keys != sorted({sample["key"] for sample in final_model["samples"]}):
            raise ValueError("position-gradient checkpoint keys do not match")
        if shared_keys is None:
            shared_keys = keys
        elif keys != shared_keys:
            raise ValueError("position-gradient architecture keys do not match")

        early_summaries = []
        final_summaries = []
        changes = {}
        line_x: list[float | None] = []
        line_y: list[str | None] = []
        for objective, bin_label in zip(objectives, labels, strict=True):
            early_values = {
                key: float(early_index[key, objective, depth]["image_to_text_gradient_rms"])
                for key in keys
            }
            final_values = {
                key: float(final_index[key, objective, depth]["image_to_text_gradient_rms"])
                for key in keys
            }
            early_summary = mean_bootstrap(list(early_values.values()))
            final_summary = mean_bootstrap(list(final_values.values()))
            early_summaries.append(early_summary)
            final_summaries.append(final_summary)
            changes[objective] = paired_mean_ratio_bootstrap(
                final_values,
                early_values,
                seed=20261300 + column * 10 + objectives.index(objective),
            )
            line_x.extend((early_summary[0], final_summary[0], None))
            line_y.extend((bin_label, bin_label, None))
        stats["architectures"][architecture_name] = {
            "changes": changes,
            "early": dict(zip(objectives, early_summaries, strict=True)),
            "final": dict(zip(objectives, final_summaries, strict=True)),
        }
        fig.add_trace(
            go.Scatter(
                x=line_x,
                y=line_y,
                mode="lines",
                line=dict(color="#B8C5CE", width=3),
                hoverinfo="skip",
                showlegend=False,
            ),
            row=1,
            col=column,
        )
        for checkpoint_label, summaries, marker in (
            ("Step 1000", early_summaries, dict(color="white", line=dict(color=color, width=3))),
            ("Final", final_summaries, dict(color=color, line=dict(color=color, width=2))),
        ):
            fig.add_trace(
                go.Scatter(
                    x=[summary[0] for summary in summaries],
                    y=list(labels),
                    mode="markers",
                    name=checkpoint_label,
                    legendgroup=checkpoint_label,
                    showlegend=column == 1,
                    marker={"size": 12, **marker},
                    error_x=dict(
                        type="data",
                        symmetric=False,
                        array=[summary[2] - summary[0] for summary in summaries],
                        arrayminus=[summary[0] - summary[1] for summary in summaries],
                        thickness=2,
                        width=4,
                    ),
                    hovertemplate=(
                        "%{y}<br>image/text gradient RMS=%{x:.4f}<extra>"
                        + label
                        + " · "
                        + checkpoint_label
                        + "</extra>"
                    ),
                ),
                row=1,
                col=column,
            )
        fig.update_xaxes(
            type="log",
            range=[-2.65, -0.05],
            title_text="Image/text gradient RMS at L16",
            row=1,
            col=column,
        )
        fig.update_yaxes(
            showticklabels=column == 1,
            autorange="reversed",
            row=1,
            col=column,
        )
    fig.update_layout(
        title=dict(text="Caption training amplifies late-target visual credit only externally", x=0.01)
    )
    apply_style(fig, height=550)
    fig.update_layout(
        legend=dict(
            orientation="h",
            yanchor="top",
            y=-0.22,
            xanchor="center",
            x=0.5,
        ),
        margin=dict(l=80, r=42, t=86, b=120),
    )
    return fig, stats


def condition_values(data: dict, condition: str, *, first8: bool = False) -> dict[str, float]:
    canonical = "shuffled" if condition in {"shuffle", "shuffled"} else condition
    if data.get("samples"):
        rows = data["samples"]
        if first8:
            rows = [r for r in rows if r["first8_token_count"] > 0]
            return {
                r["key"]: r["first8_nll"]
                for r in rows
                if r["condition"] in {condition, canonical}
            }
        return {
            r["key"]: r["nll"] for r in rows if r["condition"] in {condition, canonical}
        }
    if data.get("nll_rows"):
        metric = "first_8" if first8 else "all"
        return {
            r["key"]: r["nll"][metric]
            for r in data["nll_rows"]
            if r["condition"] in {condition, canonical}
            and r.get("variant", "baseline") == "baseline"
        }
    metric = f"first8_nll_{canonical}" if first8 else f"nll_{canonical}"
    token_count = f"first8_tokens_{canonical}"
    return {
        r["key"]: r[metric]
        for r in data["rows"]
        if not first8 or r[token_count] > 0
    }


def writer_reset_figure(results: dict[str, dict]) -> tuple[go.Figure, list[dict]]:
    baseline = results["baseline"]
    base_correct = condition_values(baseline, "correct")
    base_gap = {
        k: condition_values(baseline, "shuffle")[k] - value for k, value in base_correct.items()
    }
    labels = {
        "qk_norm": "Q/K RMSNorm",
        "attention_proj": "Q/K/V/O projections",
        "visual_ffn_norm": "Visual FFN + norms",
        "both": "Attention + Visual FFN",
    }
    records = []
    for i, condition in enumerate(labels):
        correct = condition_values(results[condition], "correct")
        shuffled = condition_values(results[condition], "shuffle")
        gap = {k: shuffled[k] - correct[k] for k in correct}
        nll = paired_bootstrap(base_correct, correct, seed=20260821 + i)
        grounding = paired_bootstrap(base_gap, gap, seed=20260831 + i)
        records.append(
            {
                "condition": condition,
                "label": labels[condition],
                "nll": nll,
                "gap": grounding,
            }
        )

    fig = make_subplots(
        rows=1,
        cols=2,
        subplot_titles=("Damage to correct-caption NLL", "Change in shuffle grounding gap"),
        horizontal_spacing=0.18,
    )
    y = [r["label"] for r in records]
    for col, field, color in ((1, "nll", COLORS["integrated"]), (2, "gap", COLORS["external"])):
        means = [r[field][0] for r in records]
        fig.add_trace(
            go.Scatter(
                x=means,
                y=y,
                mode="markers",
                marker=dict(size=12, color=color, line=dict(color="#FFFFFF", width=1.5)),
                error_x=dict(
                    type="data",
                    symmetric=False,
                    array=[r[field][2] - r[field][0] for r in records],
                    arrayminus=[r[field][0] - r[field][1] for r in records],
                    thickness=2,
                    width=5,
                    color=color,
                ),
                customdata=np.asarray([[r[field][3]] for r in records]),
                hovertemplate="%{y}<br>effect=%{x:.3f}<br>positive fraction=%{customdata[0]:.0%}<extra></extra>",
                showlegend=False,
            ),
            row=1,
            col=col,
        )
        fig.add_vline(x=0, line_dash="dash", line_color="#94A3B8", row=1, col=col)
    fig.update_xaxes(title_text="Δ NLL after resetting to Stage-1", row=1, col=1)
    fig.update_xaxes(title_text="Δ (shuffle NLL − correct NLL)", row=1, col=2)
    fig.update_layout(title=dict(text="Causal writer reset: what caption training made load-bearing", x=0.01))
    apply_style(fig, height=510)
    return fig, records


def metric_map(data: dict, *, first8: bool = False) -> dict[str, tuple[float, float, float]]:
    correct = condition_values(data, "correct", first8=first8)
    shuffle = condition_values(data, "shuffle", first8=first8)
    gap = [shuffle[k] - correct[k] for k in correct]
    return {
        "Correct NLL": mean_bootstrap(list(correct.values())),
        "Shuffle gap": mean_bootstrap(gap),
    }


def reference_baseline_figure(external: dict, integrated: dict) -> go.Figure:
    ext = metric_map(external)
    ext_first8 = metric_map(external, first8=True)
    native = metric_map(integrated)
    native_first8 = metric_map(integrated, first8=True)
    labels = ["Correct caption NLL ↓", "Shuffle grounding gap ↑", "First-8 grounding gap ↑"]
    external_stats = [ext["Correct NLL"], ext["Shuffle gap"], ext_first8["Shuffle gap"]]
    native_stats = [native["Correct NLL"], native["Shuffle gap"], native_first8["Shuffle gap"]]
    fig = make_subplots(rows=1, cols=3, subplot_titles=labels, horizontal_spacing=0.12)
    for col, (a, b) in enumerate(zip(external_stats, native_stats, strict=True), start=1):
        for name, stat, y, color in (
            ("External ARM-C reader", a, 1, COLORS["external"]),
            ("Integrated/native", b, 0, COLORS["integrated"]),
        ):
            fig.add_trace(
                go.Scatter(
                    x=[stat[0]],
                    y=[y],
                    mode="markers",
                    marker=dict(size=14, color=color),
                    error_x=dict(
                        type="data",
                        symmetric=False,
                        array=[stat[2] - stat[0]],
                        arrayminus=[stat[0] - stat[1]],
                        thickness=2,
                        width=6,
                    ),
                    name=name,
                    legendgroup=name,
                    showlegend=col == 1,
                    hovertemplate=f"{name}<br>mean=%{{x:.3f}}<extra></extra>",
                ),
                row=1,
                col=col,
            )
        fig.update_yaxes(tickmode="array", tickvals=[0, 1], ticktext=["Native", "External"], row=1, col=col)
    fig.update_layout(title=dict(text="The correct caption reference: same Stage-1 ARM-C, different read protocol", x=0.01))
    apply_style(fig, height=430)
    return fig


def writer_geometry_figure(data: dict) -> go.Figure:
    labels = ["Ext 100", "Ext 250", "Ext 500", "Native 100", "Native 200", "Native 300"]
    internal_labels = [
        "external_100",
        "external_250",
        "external_500",
        "writer_only_100",
        "writer_only_200",
        "writer_only_300",
    ]

    def matrix(branch: str) -> np.ndarray:
        result = np.eye(6, dtype=np.float64)
        for pair, cosine in data["branches"][branch]["cosine"].items():
            first, second = pair.split("__")
            i = internal_labels.index(first)
            j = internal_labels.index(second)
            result[i, j] = result[j, i] = cosine
        return result

    fig = make_subplots(rows=1, cols=2, subplot_titles=("Attention Q/K/V/O updates", "Visual FFN updates"))
    for col, branch in enumerate(("attention", "visual_ffn"), start=1):
        values = matrix(branch)
        fig.add_trace(
            go.Heatmap(
                z=values,
                x=labels,
                y=labels,
                zmin=-0.05,
                zmax=1,
                colorscale=[[0, "#F7FAFC"], [0.2, "#D5E8E2"], [0.65, "#4D9C8B"], [1, "#174C4F"]],
                text=np.vectorize(lambda v: f"{v:.2f}")(values),
                texttemplate="%{text}",
                hovertemplate="%{y} × %{x}<br>cosine=%{z:.4f}<extra></extra>",
                showscale=col == 2,
                colorbar=dict(title="cosine", len=0.8),
            ),
            row=1,
            col=col,
        )
    fig.update_layout(title=dict(text="Optimization follows a different update direction in the native path", x=0.01))
    apply_style(fig, height=570)
    fig.update_yaxes(autorange="reversed")
    return fig


def to_fragment(fig: go.Figure, include_js: bool = False) -> str:
    graph = fig.to_html(
        full_html=False,
        include_plotlyjs="cdn" if include_js else False,
        config={"displaylogo": False, "responsive": True, "modeBarButtonsToRemove": ["lasso2d", "select2d"]},
    )
    return f'<div class="plot-shell"><div class="plot-inner">{graph}</div></div>'


def image_data_uri(path: Path) -> str:
    mime = "image/jpeg" if path.suffix.lower() in {".jpg", ".jpeg"} else "image/png"
    return f"data:{mime};base64,{base64.b64encode(path.read_bytes()).decode()}"


def clip_text(text: str, length: int = 520) -> str:
    return text if len(text) <= length else text[:length].rstrip() + "…"


def model_comparison_caption_cards(external: dict, integrated: dict, image_root: Path) -> str:
    integrated_rows = {r["key"]: r for r in integrated["rows"]}
    external_rows = external["rows"]
    cards = []
    for index in (0, 4, 6, 7):
        row = external_rows[index]
        native = integrated_rows[row["key"]]
        image_path = image_root / row["image"]
        image = image_data_uri(image_path) if image_path.exists() else ""
        cards.append(
            f"""
            <article class="caption-card">
              <img src="{image}" alt="COCO validation sample">
              <div class="caption-copy">
                <div><span class="tag ref">Reference</span>{html.escape(row['reference'])}</div>
                <div><span class="tag ext">External ARM-C</span>{html.escape(clip_text(row['baseline_correct']))}</div>
                <div><span class="tag native">Integrated</span>{html.escape(clip_text(native['baseline_correct']))}</div>
              </div>
            </article>
            """
        )
    return "".join(cards)


def caption_cards(baseline: dict, reset_both: dict, count: int = 4) -> str:
    base_rows = {r["key"]: r for r in baseline["rows"]}
    reset_rows = {r["key"]: r for r in reset_both["rows"]}
    keys = [k for k in base_rows if k in reset_rows][:count]
    cards = []
    for key in keys:
        row = base_rows[key]
        image_path = Path(row["image_path"])
        image = image_data_uri(image_path) if image_path.exists() else ""
        cards.append(
            f"""
            <article class="caption-card">
              <img src="{image}" alt="COCO validation sample">
              <div class="caption-copy">
                <div><span class="tag ref">Reference</span>{html.escape(row['reference'])}</div>
                <div><span class="tag ext">External ARM-C</span>{html.escape(clip_text(row['generated_correct']))}</div>
                <div><span class="tag reset">Writer reset</span>{html.escape(clip_text(reset_rows[key]['generated_correct']))}</div>
              </div>
            </article>
            """
        )
    return "".join(cards)


def fmt_ci(stat: tuple[float, float, float, float]) -> str:
    return f"{stat[0]:+.3f} [{stat[1]:+.3f}, {stat[2]:+.3f}]"


def render(args: argparse.Namespace) -> None:
    control = load_json(args.trajectory_control)
    shared = load_json(args.trajectory_shared)
    handoff_native = load_json(args.handoff_native)
    handoff_external = load_json(args.handoff_external)
    visual_maturation = load_json(args.visual_maturation)
    counterfactual_gradient = load_json(args.counterfactual_gradient)
    delayed_read_baseline = load_json(args.delayed_read_baseline)
    delayed_read_variants = {
        onset: load_json(args.delayed_read_root / f"onset-{onset}" / "results.json")
        for onset in (8, 15, 22, 28)
    }
    position_depth_gradient = load_json(args.position_depth_gradient)
    position_depth_gradient_early = load_json(args.position_depth_gradient_early)
    reset_results = {
        name: load_json(args.writer_reset_root / f"fixed12-{name}" / "results.json")
        for name in ("baseline", "qk_norm", "attention_proj", "visual_ffn_norm", "both")
    }
    external = load_json(args.external_coco128)
    integrated = load_json(args.integrated_coco128)
    geometry = load_json(args.writer_geometry)
    role_baseline = load_json(args.role_oracle_root / "fixed12-baseline" / "results.json")
    role_transplant = load_json(args.role_oracle_root / "fixed12-both" / "results.json")
    writer_only = load_json(args.writer_only)

    pooled = trajectory_figure(
        control,
        shared,
        "pooled_cosine",
        "One readout becomes usable near the start of the visual stack",
        "Pooled cosine",
    )
    token = trajectory_figure(
        control,
        shared,
        "centered_token_cosine",
        "Early patch semantics improve, then plateau below the control",
        "Centered token cosine",
    )
    handoff_fig, handoff_stats = handoff_figure(handoff_native, handoff_external)
    maturation_fig, maturation_stats = visual_maturation_figure(
        visual_maturation, handoff_native
    )
    gradient_fig, gradient_stats = counterfactual_gradient_figure(counterfactual_gradient)
    delayed_read_fig, delayed_read_stats = delayed_read_figure(
        delayed_read_baseline, delayed_read_variants
    )
    position_heatmap, position_bar, position_stats = position_depth_gradient_figures(
        position_depth_gradient
    )
    position_training, position_training_stats = position_gradient_training_figure(
        position_depth_gradient_early, position_depth_gradient
    )
    reset_fig, reset_records = writer_reset_figure(reset_results)
    baseline_fig = reference_baseline_figure(external, integrated)
    geometry_fig = writer_geometry_figure(geometry)
    comparison_cards = model_comparison_caption_cards(external, integrated, args.external_coco128.parent)

    trajectory_step = int(Path(shared["protocol"]["checkpoint"]).name.rsplit("-", 1)[-1])

    def trajectory_mean(data: dict, depth: int, metric: str) -> float:
        point = next(row for row in data["trajectory"] if int(row["depth"]) == depth)
        return float(point["metrics"][metric]["mean"])

    control_l2_centered = trajectory_mean(control, 2, "centered_token_cosine")
    shared_l2_centered = trajectory_mean(shared, 2, "centered_token_cosine")
    control_l28_centered = trajectory_mean(control, 28, "centered_token_cosine")
    shared_l28_centered = trajectory_mean(shared, 28, "centered_token_cosine")
    shared_l8_to_final = trajectory_mean(shared, 8, "prediction_to_final_cosine")

    role_base_correct = condition_values(role_baseline, "correct")
    role_base_shuffle = condition_values(role_baseline, "shuffle")
    role_trans_correct = condition_values(role_transplant, "correct")
    role_trans_shuffle = condition_values(role_transplant, "shuffle")
    role_base_gap = {k: role_base_shuffle[k] - role_base_correct[k] for k in role_base_correct}
    role_trans_gap = {k: role_trans_shuffle[k] - role_trans_correct[k] for k in role_trans_correct}
    transplant_nll = paired_bootstrap(role_base_correct, role_trans_correct)
    transplant_gap = paired_bootstrap(role_base_gap, role_trans_gap)

    writer_only_correct = condition_values(writer_only, "correct")
    writer_only_shuffle = condition_values(writer_only, "shuffle")
    writer_only_gap = mean_bootstrap([writer_only_shuffle[k] - v for k, v in writer_only_correct.items()])

    reset_rows = "".join(
        f"<tr><td>{r['label']}</td><td>{fmt_ci(r['nll'])}</td><td>{fmt_ci(r['gap'])}</td>"
        f"<td>{r['nll'][3]:.0%} / {r['gap'][3]:.0%}</td></tr>" for r in reset_records
    )
    delayed_rows = "".join(
        "<tr>"
        f"<td>L{onset}</td>"
        f"<td>{delayed_read_stats['trajectory'][onset]['correct'][0]:.3f}</td>"
        f"<td>{delayed_read_stats['trajectory'][onset]['first8'][0]:.3f}</td>"
        f"<td>{delayed_read_stats['trajectory'][onset]['gap'][0]:+.3f}</td>"
        f"<td>{delayed_read_stats['trajectory'][onset]['first8_gap'][0]:+.3f}</td>"
        "</tr>"
        for onset in delayed_read_stats["onsets"]
    )
    position_rows = "".join(
        "<tr>"
        f"<td>{position_stats['bins'][objective]['label']}</td>"
        f"<td>{position_stats['bins'][objective]['full_ce_weight'][0]:.2%}</td>"
        f"<td>{position_stats['bins'][objective]['external'][0]:.3f}</td>"
        f"<td>{position_stats['bins'][objective]['native'][0]:.4f}</td>"
        f"<td>{position_stats['bins'][objective]['external_to_native'][0]:.1f}× "
        f"[{position_stats['bins'][objective]['external_to_native'][1]:.1f}, "
        f"{position_stats['bins'][objective]['external_to_native'][2]:.1f}]</td>"
        f"<td>{position_stats['bins'][objective]['residual_external_to_native'][0]:.1f}× "
        f"[{position_stats['bins'][objective]['residual_external_to_native'][1]:.1f}, "
        f"{position_stats['bins'][objective]['residual_external_to_native'][2]:.1f}]</td>"
        "</tr>"
        for objective in ("tokens_2_8", "tokens_9_32", "tokens_33_128", "tokens_129_plus")
    )

    css = """
    :root{--ink:#1f2d3d;--muted:#5d6b7a;--line:#dbe4ea;--paper:#fff;--wash:#f4f7f8;--teal:#167d8d;--orange:#d55e00}
    *{box-sizing:border-box} body{margin:0;background:var(--wash);color:var(--ink);font-family:Inter,Arial,sans-serif;line-height:1.62}
    main{max-width:1180px;margin:0 auto;background:var(--paper);padding:54px 62px 80px;box-shadow:0 10px 40px #20304012}
    h1{font-family:Georgia,serif;font-size:44px;line-height:1.12;margin:0 0 12px;letter-spacing:-.02em} h2{font-family:Georgia,serif;font-size:29px;margin:54px 0 12px}
    h3{font-size:18px;margin:18px 0 8px} p{max-width:850px} .dek{font-size:20px;color:var(--muted);max-width:910px}.meta{font-size:13px;color:var(--muted);letter-spacing:.03em}
    .verdict{border-left:5px solid var(--teal);background:#edf7f6;padding:19px 23px;margin:32px 0;font-size:18px}.warning{border-left-color:var(--orange);background:#fff5ed}
    .claim-grid{display:grid;grid-template-columns:repeat(3,1fr);gap:14px;margin:24px 0}.claim{border:1px solid var(--line);padding:19px;border-radius:8px;background:#fff}.claim b{display:block;font-size:22px;color:var(--teal);margin-bottom:5px}.claim span{font-size:14px;color:var(--muted)}
    figure{margin:26px 0 42px;border:1px solid var(--line);border-radius:10px;padding:12px;background:#fff}.plot-shell{overflow-x:auto}.plot-inner{min-width:800px}figcaption{font-size:14px;color:var(--muted);padding:0 14px 13px}
    table{border-collapse:collapse;width:100%;font-size:14px;margin:18px 0 32px}th,td{text-align:left;padding:11px 12px;border-bottom:1px solid var(--line);vertical-align:top}th{background:#f1f5f7;color:#34495e}.table-shell{max-width:100%;overflow-x:auto;margin:18px 0 32px}.table-shell>.matrix{min-width:760px;margin:0}
    .matrix td:nth-child(n+2){text-align:center}.yes{color:#087f5b;font-weight:700}.no{color:#c2410c;font-weight:700}.caption-grid{display:grid;grid-template-columns:1fr 1fr;gap:16px}.caption-card{border:1px solid var(--line);border-radius:8px;overflow:hidden;background:#fff}.caption-card img{width:100%;height:235px;object-fit:cover;background:#edf1f3}.caption-copy{padding:15px;font-size:14px}.caption-copy>div{margin-bottom:10px}.tag{display:inline-block;padding:2px 7px;margin-right:7px;border-radius:4px;font-size:11px;font-weight:700;text-transform:uppercase}.ref{background:#e2e8f0}.ext{background:#dff3f3;color:#0b6572}.native,.reset{background:#ffeadb;color:#a84200}
    .audit{font-size:13px;color:#425466}.next{background:#f7fafc;border:1px solid var(--line);border-radius:8px;padding:20px 24px}.next ol{margin-bottom:0}
    @media(max-width:700px){main{padding:30px 20px 60px}h1{font-size:34px}.claim-grid,.caption-grid{grid-template-columns:1fr}.plot-inner{min-width:800px}figure{padding:7px}.caption-card img{height:210px}}
    """

    document = f"""<!doctype html><html><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>ARM-C Native Captioning: Protocol Evidence</title><style>{css}</style></head><body><main>
    <div class="meta">ARM-C MECHANISM NOTE · ARTIFACT-DRIVEN · 21 AUGUST 2026</div>
    <h1>The vision is present.<br>The native reader stops listening too early.</h1>
    <p class="dek">A causal comparison against the successful <b>same Stage-1 ARM-C used as an external encoder</b>—not against SigLIP—now localizes the failure in depth. The integrated reader performs a small visual-to-text handoff around the middle of the stack and then nearly stops, even though the visual writer continues becoming more semantically aligned through the late layers.</p>
    <div class="verdict"><b>Current conclusion.</b> Caption CE does not erase the visual representation. Two measured effects make the shortcut stable: the first eight targets receive only {position_stats['first1']['full_ce_weight'][0] + position_stats['bins']['tokens_2_8']['full_ce_weight'][0]:.2%} of per-example CE, and even after each target-position bin is normalized separately, backward sensitivity from native text-query losses to image rows at L16 is 14–61× weaker than in the external ARM-C reader. The result is a premature, weak handoff: the <i>reader closes before the writer finishes</i>. This is not missing vision, a pure scale mismatch, or a total absence of cross-modal communication.</div>

    <div class="claim-grid">
      <div class="claim"><b>3.5× gap</b><span>External same-key image grounding is 0.476 NLL versus 0.134 for native in the handoff audit.</span></div>
      <div class="claim"><b>7 layers early</b><span>The image-evidence and text-acquisition midpoints both occur seven layers earlier in native.</span></div>
      <div class="claim"><b>12 / 12</b><span>Every fixed image becomes more teacher-aligned from L16 to L28, after native reading has nearly plateaued.</span></div>
    </div>

    <h2>1. Use the right reference model</h2>
    <p>Both arms start from the same working Stage-1 ARM-C. The external arm presents a mature final visual memory through a connector to a new language reader; the integrated arm asks text tokens to read evolving image states inside the shared stack. This isolates the read protocol rather than visual-information availability.</p>
    <figure>{to_fragment(baseline_fig, include_js=True)}<figcaption>COCO held-out sample keys with image-bootstrap 95% CIs. Correct NLL is lower-is-better; shuffle gaps are higher-is-better. This is the caption comparison the mechanism argument must explain.</figcaption></figure>
    <p>The external checkpoint is a <i>relative grounding reference, not a perfect caption oracle</i>: it still hallucinates and can miss the exact object, but it more often enters the correct scene/object domain. The integrated model remains less reliably tied to the image. These fixed examples accompany—rather than replace—the 128-key aggregate test.</p>
    <div class="caption-grid">{comparison_cards}</div>

    <h2>2. Exact residual handoff localizes the read horizon</h2>
    <p>For each of the same 12 image–caption keys, a wrong donor image was resized to the correct image geometry so token count, mask, and 2D positions were identical. At every layer boundary, either the correct image rows or the correct text rows were patched into the shuffled trajectory. Patching all rows exactly replays the correct run at every depth; both models have zero maximum final-hidden replay error.</p>
    <figure>{to_fragment(handoff_fig)}<figcaption>Each curve is normalized by that model's own correct-vs-shuffled NLL gap; ribbons are paired-image bootstrap 95% CIs with 20,000 resamples. “Image rows” and “text rows” are separate interventions and need not add to 100%. The midpoint is a causal localization statistic, not a tuned layer hyperparameter.</figcaption></figure>
    <div class="table-shell"><table class="matrix"><thead><tr><th>Causal quantity</th><th>Integrated/native</th><th>External ARM-C</th><th>Paired contrast</th></tr></thead><tbody>
      <tr><td>Total correct-vs-shuffled gap</td><td>{handoff_stats['native_gap']:.3f}</td><td>{handoff_stats['external_gap']:.3f}</td><td>+{handoff_stats['gap_delta']:.3f} [{handoff_stats['gap_delta_low']:+.3f}, {handoff_stats['gap_delta_high']:+.3f}]</td></tr>
      <tr><td>Image evidence still recoverable at L16</td><td>{handoff_stats['native_l16_fraction']:.1%}</td><td>{handoff_stats['external_l16_fraction']:.1%}</td><td>+{handoff_stats['l16_fraction_delta']:.1%} [{handoff_stats['l16_fraction_delta_low']:+.1%}, {handoff_stats['l16_fraction_delta_high']:+.1%}]</td></tr>
      <tr><td>50% image-evidence midpoint</td><td>L{handoff_stats['native_image_midpoint']}</td><td>L{handoff_stats['external_image_midpoint']}</td><td>7 layers later</td></tr>
      <tr><td>50% text-acquisition midpoint</td><td>L{handoff_stats['native_text_midpoint']}</td><td>L{handoff_stats['external_text_midpoint']}</td><td>7 layers later</td></tr>
    </tbody></table></div>
    <div class="verdict"><b>What this rules out.</b> Native is not completely blind: text rows do acquire correct-image evidence. But the acquired effect is much weaker, and its handoff is compressed into an earlier window. Handoff alone does not reveal whether late image rows keep maturing; the next diagnostic measures that missing quantity directly.</div>

    <h2>3. Direct evidence: the reader closes before the writer finishes</h2>
    <p>The integrated final checkpoint was replayed on the same 12 image–caption sequences. At every shared-decoder boundary, only the checkpoint's <b>one frozen final RMSNorm and Stage-1 projection</b> read the image rows; no layerwise probe was fit. Every depth was compared with the exact same frozen SigLIP2 NaFlex patch target used by continued distillation. The final projection replay is exact, and the reconstructed continued-distill loss differs from the model's native path by at most {maturation_stats['loss_replay_error']:.2e}.</p>
    <figure>{to_fragment(maturation_fig)}<figcaption>Left: image-bootstrap 95% CIs on the same fixed 12 keys. Right: paired L16→L28 centered-token cosine for every image; all 12 move in the same direction. The gray region begins where native text acquisition has already reached 88% of its own much weaker final image effect.</figcaption></figure>
    <div class="table-shell"><table class="matrix"><thead><tr><th>Same-key timing quantity</th><th>At reader plateau</th><th>Late/final writer</th><th>Paired change [95% CI]</th></tr></thead><tbody>
      <tr><td>Visual token cosine to teacher</td><td>L16</td><td>L28</td><td>{maturation_stats['token_delta']:+.3f} [{maturation_stats['token_delta_low']:+.3f}, {maturation_stats['token_delta_high']:+.3f}] · {maturation_stats['token_positive_fraction']:.0%} positive</td></tr>
      <tr><td>Centered-token cosine to teacher</td><td>L16</td><td>L28</td><td>{maturation_stats['centered_delta']:+.3f} [{maturation_stats['centered_delta_low']:+.3f}, {maturation_stats['centered_delta_high']:+.3f}] · {maturation_stats['centered_positive_fraction']:.0%} positive</td></tr>
      <tr><td>Pooled cosine to teacher</td><td>L16</td><td>L28</td><td>{maturation_stats['pooled_delta']:+.3f} [{maturation_stats['pooled_delta_low']:+.3f}, {maturation_stats['pooled_delta_high']:+.3f}] · {maturation_stats['pooled_positive_fraction']:.0%} positive</td></tr>
      <tr><td>Native text effect already acquired</td><td>{maturation_stats['native_text_l16']:.1%} at L16</td><td>{maturation_stats['native_text_l24']:.1%} at L24</td><td>Only {maturation_stats['native_text_l24'] - maturation_stats['native_text_l16']:+.1%} of its own weak total effect</td></tr>
    </tbody></table></div>
    <div class="verdict"><b>Mechanism localized.</b> The late visual layers are not redundant: teacher alignment continues increasing on every image after the native reader has extracted almost all the image-specific effect it will use. External ARM-C delays and sustains the handoff instead. This is the first direct evidence for a writer–reader timing mismatch, rather than an inference from probeability alone.</div>

    <h2>4. Why ordinary caption CE accepts the premature handoff</h2>
    <p>For the same complete GPT caption and same 12 keys, we differentiated ordinary teacher-forced CE under the correct image and a deterministic shuffled image. The difference <b>g(correct) − g(shuffle)</b> is not a proposed training loss: it is a counterfactual audit of how much of the ordinary CE update depends on image identity. The most controlled comparison is the reader-attention group, which has the same 176.2M parameters in both models.</p>
    <figure>{to_fragment(gradient_fig)}<figcaption>Image-bootstrap 95% CIs over matched keys. Left: full-caption gradient RMS at the final checkpoint. Right: the image-specific fraction of the ordinary reader-attention gradient. A ratio of zero would mean the update direction is image-agnostic. This is a diagnostic of the existing CE objective; no counterfactual loss or hard-negative mining is used for the candidate method.</figcaption></figure>
    <div class="table-shell"><table class="matrix"><thead><tr><th>Same-key full-caption CE quantity</th><th>External ARM-C</th><th>Integrated/native</th><th>Paired implication</th></tr></thead><tbody>
      <tr><td>Final ordinary reader-gradient RMS</td><td>{gradient_stats['external_correct_rms']:.6f}</td><td>{gradient_stats['integrated_correct_rms']:.6f}</td><td>External − native {gradient_stats['correct_rms_difference']:+.6f} [{gradient_stats['correct_rms_difference_low']:+.6f}, {gradient_stats['correct_rms_difference_high']:+.6f}]</td></tr>
      <tr><td>Final image-specific reader residual RMS</td><td>{gradient_stats['external_residual_rms']:.6f}</td><td>{gradient_stats['integrated_residual_rms']:.6f}</td><td>External − native {gradient_stats['residual_rms_difference']:+.6f} [{gradient_stats['residual_rms_difference_low']:+.6f}, {gradient_stats['residual_rms_difference_high']:+.6f}]</td></tr>
      <tr><td>Image-specific fraction, step 1000 → final</td><td>{gradient_stats['external_ratio_step1000']:.3f} → {gradient_stats['external_ratio_final']:.3f}</td><td>{gradient_stats['integrated_ratio_step1000']:.3f} → {gradient_stats['integrated_ratio_final']:.3f}</td><td>Δ external {gradient_stats['external_ratio_change']:+.3f} [{gradient_stats['external_ratio_change_low']:+.3f}, {gradient_stats['external_ratio_change_high']:+.3f}]; native {gradient_stats['integrated_ratio_change']:+.3f} [{gradient_stats['integrated_ratio_change_low']:+.3f}, {gradient_stats['integrated_ratio_change_high']:+.3f}]</td></tr>
      <tr><td>Correct-vs-shuffle NLL gap growth</td><td>{gradient_stats['external_gap_change']:+.3f} [{gradient_stats['external_gap_change_low']:+.3f}, {gradient_stats['external_gap_change_high']:+.3f}]</td><td>{gradient_stats['integrated_gap_change']:+.3f} [{gradient_stats['integrated_gap_change_low']:+.3f}, {gradient_stats['integrated_gap_change_high']:+.3f}]</td><td>Same direction as the gradient audit</td></tr>
    </tbody></table></div>
    <div class="verdict"><b>Why CE can “hack” the task.</b> Native reader attention receives an ordinary gradient on the same scale as external attention (external is only about 5% larger), but less than half as much image-specific residual. From step 1000 to final, external training makes its update direction substantially more image-dependent; native training does not. Across these same 12 targets, the mean GPT caption has {gradient_stats['target_tokens']:.0f} tokens, so the first eight tokens carry only {gradient_stats['first8_weight']:.2%} of uniform full-caption CE. This does not prove caption length alone is causal, but it shows the optimization pressure is real and mostly compatible with an image-agnostic language update once a weak early handoff exists. Combined with the exact handoff and maturation audits, the missing credit is specifically for <i>waiting for and reading the late visual writer</i>.</div>

    <h2>5. Full-caption CE barely penalizes a large grounding failure</h2>
    <p>A parameter-free inference intervention now tests the shortcut directly on the final native checkpoint. For the same 12 images and complete GPT captions, text-query→image-key edges are blocked before a chosen read-onset layer; image rows, image self-attention, text causal attention, weights, and targets remain unchanged. This is a diagnostic sweep, not a layer hyperparameter for the proposed model.</p>
    <figure>{to_fragment(delayed_read_fig)}<figcaption>Paired-image bootstrap 95% CIs. In the waterfall, positive means worse NLL. At onset L15, both the first eight image-bearing targets and the teacher-forced suffix get worse; exact per-example token weighting shows why the much larger early failure appears as only a small aggregate change.</figcaption></figure>
    <div class="table-shell"><table class="matrix"><thead><tr><th>First text→image read</th><th>Correct NLL<br>full caption</th><th>Correct NLL<br>first 8</th><th>Shuffle gap<br>full caption</th><th>Shuffle gap<br>first 8</th></tr></thead><tbody>{delayed_rows}</tbody></table></div>
    <div class="verdict"><b>Direct answer to “why does CE hack?”</b> Delaying image access to L{delayed_read_stats['selected']} makes full-caption correct NLL worse by {fmt_ci(delayed_read_stats['delta_all'])}, so this intervention does <i>not</i> show that CE rewards closing the visual path. It shows that CE prices the failure very cheaply: first-eight NLL worsens by {fmt_ci(delayed_read_stats['delta_first'])} and its shuffle gap falls by {fmt_ci(delayed_read_stats['delta_first_gap'])}, while later caption-token NLL worsens by only {fmt_ci(delayed_read_stats['delta_late'])}. At mean target length {delayed_read_stats['mean_target_tokens']:.0f}, the first eight positions carry just {delayed_read_stats['first_weight']:.1%} of per-example CE. The suffix's {1 - delayed_read_stats['first_weight']:.1%} weight therefore dilutes a severe loss of early semantic grounding into a +{delayed_read_stats['delta_all'][0]:.3f} aggregate penalty.</div>

    <h2>6. The failure remains after equalizing target-position losses</h2>
    <p>The preceding loss arithmetic does not tell us whether reweighting CE would be enough. To separate objective dilution from pathway weakness, each disjoint target-position bin was therefore differentiated as its own <b>mean CE</b> with respect to every decoder boundary. Correct and deterministically shuffled images were resized to identical geometry; splice length, masks, M-RoPE positions, labels, weights, and target counts were asserted equal. The metric below is image-row gradient RMS divided by text-row gradient RMS, so model-wide gradient scale cannot explain the contrast.</p>
    <figure>{to_fragment(position_heatmap)}<figcaption>Same 12 complete GPT captions and final checkpoints. Color is log10 of per-element image-row/text-row gradient RMS for independently normalized target bins. Depth k measures all downstream reads after block k; depth 28 is omitted because text-query targets have no attention block left. The dotted line marks L16, where native handoff has plateaued while image states keep maturing.</figcaption></figure>
    <figure>{to_fragment(position_bar)}<figcaption>Image-bootstrap 95% CIs at L16. This is a backward credit-path measurement—not attention mass or a standalone proof of semantic correctness. The correct-minus-shuffled residual gives the same conclusion, so the contrast is not merely a large image-agnostic gradient.</figcaption></figure>
    <div class="table-shell"><table class="matrix"><thead><tr><th>Independently normalized targets</th><th>Weight in ordinary<br>full-caption CE</th><th>External image/text<br>gradient RMS at L16</th><th>Native image/text<br>gradient RMS at L16</th><th>External/native<br>paired ratio [95% CI]</th><th>External/native residual/text<br>paired ratio [95% CI]</th></tr></thead><tbody>{position_rows}</tbody></table></div>
    <p>The causal shift was checked explicitly: under the plain template, target 1 is predicted directly from the final image-row position, while targets 2–8 are predicted from text rows. That direct first-token objective carries only {position_stats['first1']['full_ce_weight'][0]:.2%} of ordinary CE. Even at the final image boundary its gradient is {position_stats['first1']['external_to_native'][0]:.1f}× [{position_stats['first1']['external_to_native'][1]:.1f}, {position_stats['first1']['external_to_native'][2]:.1f}] stronger in the external model.</p>
    <figure>{to_fragment(position_training)}<figcaption>Open markers are the earliest common saved checkpoint (step 1000); filled markers are final. Lines connect the same architecture and independently normalized target bin. Error bars are 12-image bootstrap CIs at each checkpoint. Checkpoint step is matched, but training-token exposure is not, so this is trajectory localization rather than a controlled learning-rate estimate.</figcaption></figure>
    <p>From step 1000 to final, external L16 sensitivity for targets 9–32 grows {position_training_stats['architectures']['external_encoder']['changes']['tokens_9_32'][0]:.2f}× [{position_training_stats['architectures']['external_encoder']['changes']['tokens_9_32'][1]:.2f}, {position_training_stats['architectures']['external_encoder']['changes']['tokens_9_32'][2]:.2f}], while native changes only {position_training_stats['architectures']['native_integrated']['changes']['tokens_9_32'][0]:.2f}× [{position_training_stats['architectures']['native_integrated']['changes']['tokens_9_32'][1]:.2f}, {position_training_stats['architectures']['native_integrated']['changes']['tokens_9_32'][2]:.2f}]. For targets 129+, the corresponding factors are {position_training_stats['architectures']['external_encoder']['changes']['tokens_129_plus'][0]:.2f}× externally and {position_training_stats['architectures']['native_integrated']['changes']['tokens_129_plus'][0]:.2f}× natively. Native targets 2–8 do improve {position_training_stats['architectures']['native_integrated']['changes']['tokens_2_8'][0]:.2f}×, but finish with a {position_stats['bins']['tokens_2_8']['external_to_native'][0]:.1f}× deficit.</p>
    <div class="verdict"><b>Root cause narrowed.</b> Long-caption averaging is real but not sufficient. With bin length removed from the loss, native targets 2–8 still send only {position_stats['bins']['tokens_2_8']['native'][0]:.3f} image-row gradient per unit text-row gradient at L16, versus {position_stats['bins']['tokens_2_8']['external'][0]:.3f} externally—a {position_stats['bins']['tokens_2_8']['external_to_native'][0]:.1f}× paired deficit. For targets 9–32 the deficit is {position_stats['bins']['tokens_9_32']['external_to_native'][0]:.1f}×. The weakness is already present by the earliest common saved checkpoint; later training amplifies external late-target credit while native late-target credit stays flat or shrinks. We cannot tell whether it existed at initialization or formed in the first 1000 updates. Thus native optimization has both a weak price for grounding <i>and</i> a weak backward read path through which that price could reach the evolving image memory. Reweighting the same CE or delaying access alone is therefore unlikely to be sufficient.</div>

    <h2>7. A zero-overhead candidate: make one visual readout usable early</h2>
    <p>The shared-readout Stage-1 intervention applies the <b>same existing final RMSNorm and distillation projection</b> to all 28 post-block image states. It adds no per-layer head, inference parameter, inference FLOP, gate, α, QCM, or LoRA. The comparison below uses matched step-{trajectory_step} checkpoints and the standard schedule.</p>
    <figure>{to_fragment(pooled)}<figcaption>Image-bootstrap 95% CIs over 512 ImageNet examples. The intervention makes the common readout nearly final-like from the first layers, proving that the training objective is actually optimized.</figcaption></figure>
    <figure>{to_fragment(token)}<figcaption>Centered patch-level cosine—not only a pooled summary—improves strongly in the early layers (L2: {shared_l2_centered:.3f} versus {control_l2_centered:.3f}). It then plateaus; at L28 it is {shared_l28_centered:.3f} versus {control_l28_centered:.3f} for the final-only control. This exposes a real early-readability versus final-quality trade-off.</figcaption></figure>
    <div class="verdict warning"><b>Candidate, not result.</b> Shared readout fixes the timing variable but currently over-compresses the visual trajectory: by L8, its state has prediction-to-final cosine {shared_l8_to_final:.3f}, while its final centered-token quality remains below the matched control. The full Stage-1 run must pass retention/probe checks and then improve same-key native caption NLL, shuffle/blank gaps, first-8 gap, and real captions before it counts as a solution.</div>

    <h2>8. Caption training changes the visual writer causally</h2>
    <p>In the successful external ARM-C reader, each visual component was reset in memory to its Stage-1 value while the connector and language reader were held fixed. The same 12 examples and conditions were used for every intervention.</p>
    <figure>{to_fragment(reset_fig)}<figcaption>Paired sample bootstrap, 20,000 resamples. Positive Δ correct NLL means worse caption prediction; negative Δ shuffle gap means weaker grounding. Q/K RMSNorm alone is essentially inert, while projection and Visual-FFN updates are load-bearing.</figcaption></figure>
    <div class="table-shell"><table class="matrix"><thead><tr><th>Reset component</th><th>Δ correct NLL [95% CI]</th><th>Δ shuffle gap [95% CI]</th><th>Positive fraction<br>NLL / gap</th></tr></thead><tbody>{reset_rows}</tbody></table></div>

    <h2>9. But the writer is not a portable solution</h2>
    <p>The decisive sufficiency test copies the successful external visual writer into a role-separated native model, without changing its native connector or text reader. If “the visual feature simply needed one better writer” were enough, this should recover a positive grounding gap. It does not.</p>
    <div class="table-shell"><table class="matrix"><thead><tr><th>Intervention</th><th>Needed in external?</th><th>Restores native grounding?</th><th>Paired evidence</th></tr></thead><tbody>
      <tr><td>Reset external attention projections</td><td class="yes">Yes</td><td>—</td><td>Causal degradation above</td></tr>
      <tr><td>Reset external Visual FFN + norms</td><td class="yes">Yes</td><td>—</td><td>Causal degradation above</td></tr>
      <tr><td>Transplant external writer into native path</td><td>—</td><td class="no">No</td><td>ΔNLL {fmt_ci(transplant_nll)}; Δgap {fmt_ci(transplant_gap)}</td></tr>
      <tr><td>Freeze reader; train only native visual writer</td><td>—</td><td class="no">No</td><td>final gap {writer_only_gap[0]:+.3f} [{writer_only_gap[1]:+.3f}, {writer_only_gap[2]:+.3f}]</td></tr>
    </tbody></table></div>
    <figure>{to_fragment(geometry_fig)}<figcaption>Cosine between flattened checkpoint-update vectors. Successful external updates form a coherent trajectory; every external–native cross-pair is near zero. This is descriptive single-run geometry, not a confidence interval, so the claim is directional rather than population-level.</figcaption></figure>

    <h2>10. Endpoint loss can hide semantic failure</h2>
    <p>Train loss falling is not enough. The generation audit below keeps the image and reference fixed while comparing the successful external ARM-C checkpoint with the same checkpoint after resetting its full visual writer. It is an interpretability spot-check, not an aggregate estimate.</p>
    <div class="caption-grid">{caption_cards(reset_results['baseline'], reset_results['both'])}</div>

    <h2>11. What is established—and what is not</h2>
    <div class="table-shell"><table class="matrix"><thead><tr><th>Claim</th><th>Status</th><th>What would change the conclusion</th></tr></thead><tbody>
      <tr><td>Visual information is absent from ARM-C</td><td class="no">Rejected</td><td>Contradicted by ImageNet probes and successful external ARM-C captioning.</td></tr>
      <tr><td>Norm/scale or Q/K norm is the root cause</td><td class="no">Rejected as sufficient</td><td>Q/K norm reset would need a material paired effect; it does not.</td></tr>
      <tr><td>Native has no visual-to-text handoff</td><td class="no">Rejected</td><td>Correct text-row patches recover the native gap after the middle layers.</td></tr>
      <tr><td>Native and external use the same read horizon</td><td class="no">Rejected</td><td>Both causal midpoints move by seven layers on the same keys; L16 normalized difference excludes zero.</td></tr>
      <tr><td>Native image rows stop maturing when its reader plateaus</td><td class="no">Rejected</td><td>One frozen readout improves from L16→L28 on all 12 images; all three paired semantic CIs exclude zero.</td></tr>
      <tr><td>Native reader closes before its visual writer finishes</td><td class="yes">Supported</td><td>A matched late-layer handoff that grows with writer alignment would overturn the timing mismatch.</td></tr>
      <tr><td>Caption CE supplies no optimization pressure to native attention</td><td class="no">Rejected</td><td>Ordinary reader-gradient RMS is on the same scale as external; the missing component is image-specific credit.</td></tr>
      <tr><td>Native CE broadly amplifies image-specific reader credit across caption positions</td><td class="no">Rejected on this trajectory</td><td>Targets 2–8 improve 1.47× from step 1000 to final, but later-bin L16 sensitivity stays flat or shrinks while external increases 1.8–2.1×.</td></tr>
      <tr><td>Full-caption CE gives early grounding failure a commensurate penalty</td><td class="no">Rejected on this trajectory</td><td>Blocking reads until L15 raises first-eight NLL by {delayed_read_stats['delta_first'][0]:+.3f}, but the full-caption penalty is only {delayed_read_stats['delta_all'][0]:+.3f} because those positions carry {delayed_read_stats['first_weight']:.1%} of per-example CE.</td></tr>
      <tr><td>A late-only read window already exposes a better native solution</td><td class="no">Rejected at inference</td><td>Every delayed onset worsens first-eight NLL and monotonically collapses the shuffle gap; L28 does not recover the mature visual signal.</td></tr>
      <tr><td>Long-caption averaging alone explains the native failure</td><td class="no">Rejected as sufficient</td><td>Each position bin was normalized independently; at L16 the native image/text gradient ratio remains 14–61× below external.</td></tr>
      <tr><td>Native text-query loss has much weaker backward sensitivity to image rows</td><td class="yes">Supported</td><td>Both ordinary and correct-minus-shuffled image-row gradients show the paired deficit across every text-query target bin.</td></tr>
      <tr><td>Shared Stage-1 readout fixes caption grounding</td><td>Open</td><td>Requires final retention plus a matched native caption run; early readability alone is insufficient.</td></tr>
      <tr><td>A separately good visual writer is sufficient</td><td class="no">Rejected</td><td>Writer transplant would need to restore native shuffle/first-8 gaps and captions.</td></tr>
      <tr><td>Writer–connector–reader co-adaptation is required</td><td class="yes">Supported</td><td>A fixed reader/connector intervention that makes the transplanted writer work would localize the requirement further.</td></tr>
      <tr><td>Unconditional final mature K/V is the cure</td><td class="no">Rejected</td><td>Exact identity controls pass, but final-K/V replacement is OOD and single-layer clamps do not restore grounding.</td></tr>
    </tbody></table></div>

    <h2>12. The next experiment stays simple and tests the measured bottleneck</h2>
    <div class="next"><b>Decision sequence:</b><ol>
      <li>Finish the active shared-readout Stage-1 run; measure ImageNet/probe retention against the matched ordinary ARM-C checkpoint.</li>
      <li>If retention is acceptable, train one strictly matched native caption model. No architecture module is added. Success requires movement toward the external ARM-C reference on NLL, shuffle/blank gaps, first-8, empty/unique, and real captions.</li>
      <li>If shared readout remains over-compressed or does not strengthen the measured backward read path, do not stack a module or merely reweight CE. Implement one all-layer rule: complete existing image-query work first, then let existing text queries read the updated rows. Reuse the same Q/K/V/O, norms, and FFNs—no QCM, LoRA, gate, α, or new parameter.</li>
      <li>Before training that schedule, require forward and gradient parity with the existing parameter-shared serialized reference while skipping its discarded image/text query work, then benchmark latency. This turns the idea into a compute-efficient Gauss–Seidel block rather than the prior two-full-block implementation.</li>
      <li>Reject any intervention that increases sensitivity without improving semantic correctness, or whose optimization/replay controls do not verify that the intended hypothesis was actually tested.</li>
    </ol></div>
    <p>These branches preserve the user's constraints: no new caption data, donor mining, hard negatives, QCM, LoRA, gate, or α sweep. Shared-readout changes only Stage-1 supervision and adds zero deployed parameters/FLOPs. The fallback changes causal execution order uniformly in all layers; its acceptance gate includes speed as well as grounding, so a semantically better but 2× slower serialized model is not the target.</p>

    <h2>Audit trail and statistical scope</h2>
    <div class="audit"><ul>
      <li><b>External vs integrated caption reference:</b> 128 held-out COCO keys; image-bootstrap 95% CIs. One checkpoint per arm, so CIs quantify sample uncertainty, not training-seed uncertainty.</li>
      <li><b>Layerwise handoff:</b> the same 12 keys, captions, donor permutation, masks, positions, and target tokens for native and external; paired 20,000-draw image bootstrap. All-row and depth-zero replay errors are exactly zero. Sample CIs do not measure training-seed uncertainty.</li>
      <li><b>Visual maturation:</b> the same 12 native keys and real caption splices; one checkpointed RMSNorm+projection at all 29 boundaries; exact final projection replay and continued-loss agreement within {maturation_stats['loss_replay_error']:.2e}. Paired bootstrap measures sample, not seed, uncertainty.</li>
      <li><b>Counterfactual gradients:</b> the same 12 complete captions under correct and deterministic shuffled images; no update was applied. Reader attention has the same 176,167,936 parameters in both models. CIs are paired-image uncertainty, not training-seed uncertainty; step 1000 and final do not reconstruct every intermediate optimization step.</li>
      <li><b>Delayed-read intervention:</b> the same final native checkpoint, 12 keys, complete GPT-caption targets, weights, and image states; only text-query→image-key edges before L8/L15/L22/L28 are removed. CIs are paired-image uncertainty, not training-seed uncertainty. The scan diagnoses the trained model's causal dependence and does not prove that a separately trained delayed-access model must fail.</li>
      <li><b>Position × depth gradients:</b> the same 12 complete captions at step 1000 and final external/native checkpoints; no update. The shuffled donor is resized to exact target geometry, and splice length, masks, 2D positions, labels, weights, target counts, and predictor-row protocol are asserted equal. Every bin is a separate mean CE, every one of 29 boundaries is graph-connected, and CIs are paired-image—not seed—uncertainty. Gradient magnitude localizes credit flow but is not itself semantic correctness; the correct-minus-shuffled residual is reported separately. Checkpoint step is matched across architectures, but cumulative training-token exposure is not, and no common step-zero artifact exists.</li>
      <li><b>Shared-readout trajectory:</b> matched step-{trajectory_step} checkpoints, 512 ImageNet samples, image-bootstrap CIs. The full run is still active, so no caption-success claim is made.</li>
      <li><b>Writer reset/transplant:</b> fixed 12-key causal audit; paired bootstrap with 20,000 resamples. High internal comparability, low population precision; generation inspection remains mandatory.</li>
      <li><b>Update geometry:</b> exact flattened checkpoint deltas from one trajectory; no resampling claim.</li>
      <li><b>Interpretation limit:</b> handoff patching localizes when correct-image effects remain usable or have entered text, but image-row and text-row interventions are non-additive. The frozen readout measures alignment to the Stage-1 teacher coordinate system; it does not identify one attention head or prove that early readability alone will fix training.</li>
    </ul></div>
    </main></body></html>"""
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(document)
    print(f"Wrote {args.output} ({args.output.stat().st_size:,} bytes)")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--trajectory-control", type=Path, required=True)
    parser.add_argument("--trajectory-shared", type=Path, required=True)
    parser.add_argument("--handoff-native", type=Path, required=True)
    parser.add_argument("--handoff-external", type=Path, required=True)
    parser.add_argument("--visual-maturation", type=Path, required=True)
    parser.add_argument("--counterfactual-gradient", type=Path, required=True)
    parser.add_argument("--delayed-read-baseline", type=Path, required=True)
    parser.add_argument("--delayed-read-root", type=Path, required=True)
    parser.add_argument("--position-depth-gradient", type=Path, required=True)
    parser.add_argument("--position-depth-gradient-early", type=Path, required=True)
    parser.add_argument("--writer-reset-root", type=Path, required=True)
    parser.add_argument("--external-coco128", type=Path, required=True)
    parser.add_argument("--integrated-coco128", type=Path, required=True)
    parser.add_argument("--writer-geometry", type=Path, required=True)
    parser.add_argument("--role-oracle-root", type=Path, required=True)
    parser.add_argument("--writer-only", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    return parser.parse_args()


if __name__ == "__main__":
    render(parse_args())
