"""Render the ARM-C interface diagnostics as article-ready SVGs and HTML."""

from __future__ import annotations

import argparse
import base64
import html
import json
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.axes import Axes
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

BLUE = "#2563eb"
ORANGE = "#ea580c"
GREEN = "#15803d"
RED = "#c2413b"
PURPLE = "#7c3aed"
GRAY = "#64748b"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--two-pass", type=Path, required=True)
    parser.add_argument("--cross-model", type=Path, required=True)
    parser.add_argument("--attention", type=Path, required=True)
    parser.add_argument("--continued-probe", type=Path, required=True)
    parser.add_argument("--standalone-probe", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    return parser.parse_args()


def load_json(path: Path) -> dict[str, Any]:
    value = json.loads(path.read_text())
    if not isinstance(value, dict):
        raise ValueError(f"expected a JSON object in {path}")
    return value


def save_figure(fig: plt.Figure, path: Path) -> None:
    fig.savefig(path, format="svg", bbox_inches="tight", metadata={"Date": None})
    plt.close(fig)


def add_box(
    ax: Axes,
    x: float,
    y: float,
    width: float,
    height: float,
    text: str,
    color: str,
) -> None:
    ax.add_patch(
        FancyBboxPatch(
            (x, y),
            width,
            height,
            boxstyle="round,pad=0.02,rounding_size=0.025",
            facecolor=color,
            edgecolor="none",
            alpha=0.12,
        )
    )
    ax.text(
        x + width / 2,
        y + height / 2,
        text,
        ha="center",
        va="center",
        fontsize=10,
        color="#172033",
    )


def add_arrow(ax: Axes, start: tuple[float, float], end: tuple[float, float]) -> None:
    ax.add_patch(
        FancyArrowPatch(
            start,
            end,
            arrowstyle="-|>",
            mutation_scale=13,
            linewidth=1.5,
            color="#475569",
        )
    )


def render_architecture(path: Path) -> None:
    fig, ax = plt.subplots(figsize=(14, 6.8))
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")
    ax.text(0.01, 0.94, "A  External ARM-C encoder → Qwen LM", fontsize=14, weight="bold")
    top = [
        (0.02, 0.69, 0.11, "image\npatches", GRAY),
        (0.17, 0.64, 0.19, "ARM-C tower\n28 visual layers", GREEN),
        (0.40, 0.64, 0.17, "projection +\n2-layer connector", PURPLE),
        (0.61, 0.64, 0.23, "Qwen LM layers 1…28\ntext FFN route", BLUE),
        (0.88, 0.69, 0.10, "caption", ORANGE),
    ]
    for x, y, width, text, color in top:
        add_box(ax, x, y, width, 0.15 if x not in (0.17, 0.40, 0.61) else 0.24, text, color)
    for left, right in zip(top[:-1], top[1:], strict=True):
        add_arrow(ax, (left[0] + left[2], 0.76), (right[0], 0.76))
    ax.text(
        0.49,
        0.59,
        "mature visual memory is present before LM layer 1 · scalar 1-D RoPE",
        ha="center",
        fontsize=10,
        color=GREEN,
    )

    ax.text(0.01, 0.44, "B  Integrated ARM-C (Visual FFN)", fontsize=14, weight="bold")
    bottom = [
        (0.02, 0.12, 0.11, "image\npatches", GRAY),
        (0.17, 0.12, 0.13, "patch\nprojection", PURPLE),
        (0.35, 0.08, 0.43, "[ shared self-attention → routed Visual/Text FFN ] × 28", BLUE),
        (0.84, 0.12, 0.14, "caption", ORANGE),
    ]
    for x, y, width, text, color in bottom:
        add_box(ax, x, y, width, 0.18 if x != 0.35 else 0.26, text, color)
    for left, right in zip(bottom[:-1], bottom[1:], strict=True):
        add_arrow(ax, (left[0] + left[2], 0.21), (right[0], 0.21))
    add_box(ax, 0.35, 0.35, 0.13, 0.09, "text tokens", ORANGE)
    add_arrow(ax, (0.415, 0.35), (0.415, 0.34))
    ax.text(
        0.565,
        0.035,
        "visual semantics mature during the same 28-layer pass · mixed M-RoPE",
        ha="center",
        fontsize=10,
        color=RED,
    )
    save_figure(fig, path)


def probe_curve(probe: dict[str, Any], stem: str) -> list[float]:
    reps = probe["representations"]
    return [float(reps[f"{stem}_{layer:02d}"]["top1"]) * 100 for layer in range(1, 29)]


def render_layerwise(
    attention: dict[str, Any],
    continued_probe: dict[str, Any],
    standalone_probe: dict[str, Any],
    path: Path,
) -> None:
    layers = np.arange(1, 29)
    continued = attention["continued"]["layers"]
    standalone = attention["standalone"]["layers"]
    fig, axes = plt.subplots(2, 2, figsize=(14, 9), sharex=True)

    ax = axes[0, 0]
    ax.plot(
        layers, [row["attention_image_mass"] for row in continued], color=RED, label="integrated"
    )
    ax.plot(
        layers,
        [row["attention_image_mass"] for row in standalone],
        color=GREEN,
        label="external encoder",
    )
    ax.set_yscale("log")
    ax.set_ylabel("text→image attention mass")
    ax.set_title("A  Routing strength")
    ax.legend(frameon=False)

    ax = axes[0, 1]
    ax.plot(
        layers,
        [row["image_output_over_residual"] for row in continued],
        color=RED,
        label="integrated",
    )
    ax.plot(
        layers,
        [row["image_output_over_residual"] for row in standalone],
        color=GREEN,
        label="external encoder",
    )
    ax.set_yscale("log")
    ax.set_ylabel("image message / text residual RMS")
    ax.set_title("B  Effective message amplitude")
    ax.legend(frameon=False)

    for ax, probe, title in (
        (axes[1, 0], continued_probe, "C  Integrated: semantics appear, then leak"),
        (axes[1, 1], standalone_probe, "D  External encoder: readable from layer 1"),
    ):
        ax.plot(layers, probe_curve(probe, "value_tokens"), color=GREEN, label="image V tokens")
        ax.plot(layers, probe_curve(probe, "image_message"), color=PURPLE, label="image message")
        ax.plot(layers, probe_curve(probe, "text_hidden"), color=ORANGE, label="text hidden")
        ax.set_ylabel("ImageNet linear probe top-1 (%)")
        ax.set_xlabel("decoder layer")
        ax.set_title(title)
        ax.set_ylim(0, 70)
        ax.legend(frameon=False, fontsize=9)
    for ax in axes.flat:
        ax.grid(alpha=0.18)
    fig.suptitle(
        "ARM-C: where visual information exists versus where the LM can use it",
        fontsize=16,
        weight="bold",
    )
    fig.tight_layout()
    save_figure(fig, path)


def render_geometry(cross_model: dict[str, Any], path: Path) -> None:
    rows = cross_model["interface_similarity"]
    layers = [row["layer"] for row in rows]
    fig, axes = plt.subplots(1, 2, figsize=(14, 4.8))
    axes[0].plot(
        layers, [row["image_hidden_cosine"] for row in rows], label="image hidden", color=GREEN
    )
    axes[0].plot(layers, [row["image_K_cosine"] for row in rows], label="image K", color=PURPLE)
    axes[0].plot(layers, [row["image_V_cosine"] for row in rows], label="image V", color=RED)
    axes[0].plot(layers, [row["text_Q_cosine"] for row in rows], label="text Q", color=BLUE)
    axes[0].axhline(0, color="#94a3b8", linewidth=1)
    axes[0].set_title("A  Exact 1024-D cosine (no t-SNE)")
    axes[0].set_ylabel("cosine between model activations")
    axes[0].set_xlabel("layer")
    axes[0].legend(frameon=False, ncol=2)

    ratio = [row["image_hidden_rms_integrated"] / row["image_hidden_rms_encoder"] for row in rows]
    axes[1].plot(layers, ratio, color=RED, linewidth=2)
    axes[1].axhline(1, color="#94a3b8", linewidth=1, linestyle="--")
    axes[1].set_yscale("log")
    axes[1].set_title("B  Scale diverges but scalar matching is insufficient")
    axes[1].set_ylabel("integrated / external image-hidden RMS")
    axes[1].set_xlabel("layer")
    for ax in axes:
        ax.grid(alpha=0.18)
    fig.tight_layout()
    save_figure(fig, path)


def short_variant(name: str) -> str:
    replacements = (
        ("replay_final_", ""),
        ("fixed_final_", "fixed · "),
        ("finetuned_map", "tuned-map"),
        ("mapped", "frozen-map"),
        ("text_route", "text-route"),
        ("visual", "visual-route"),
        ("scalar_rope", "1D-RoPE"),
        ("_rms", " · RMS"),
        ("_", " "),
    )
    for old, new in replacements:
        name = name.replace(old, new)
    return name


def render_two_pass(two_pass: dict[str, Any], path: Path) -> None:
    summary = two_pass["summary"]["integrated"]
    order = list(summary)
    labels = [short_variant(name) for name in order]
    nll = [summary[name]["all"]["correct"] for name in order]
    gap = [summary[name]["all"]["shuffled_minus_correct"] for name in order]
    colors = [
        BLUE
        if name == "baseline"
        else PURPLE
        if "scalar_rope" in name
        else ORANGE
        if "mapped" in name
        else GRAY
        for name in order
    ]
    y = np.arange(len(order))
    fig, axes = plt.subplots(1, 2, figsize=(14, max(6.5, len(order) * 0.43)), sharey=True)
    axes[0].barh(y, nll, color=colors)
    axes[0].set_xlabel("correct-image NLL (lower is better)")
    axes[0].set_yticks(y, labels=labels, fontsize=8)
    axes[0].invert_yaxis()
    axes[0].grid(axis="x", alpha=0.18)
    axes[1].barh(y, gap, color=colors)
    axes[1].axvline(0, color="#334155", linewidth=1)
    axes[1].set_xlabel("shuffled − correct NLL (higher is more grounded)")
    axes[1].grid(axis="x", alpha=0.18)
    fig.suptitle(
        "Causal two-pass replay into the same integrated reader", fontsize=16, weight="bold"
    )
    fig.tight_layout()
    save_figure(fig, path)


def svg_image(path: Path) -> str:
    payload = base64.b64encode(path.read_bytes()).decode("ascii")
    alt = html.escape(path.stem)
    return f'<img src="data:image/svg+xml;base64,{payload}" alt="{alt}">'


def metric(summary: dict[str, Any], variant: str, field: str = "all") -> tuple[float, float, float]:
    values = summary[variant][field]
    return (
        float(values["correct"]),
        float(values["shuffled"]),
        float(values["shuffled_minus_correct"]),
    )


def table_rows(summary: dict[str, Any]) -> str:
    rows = []
    for name, values in summary.items():
        all_values = values["all"]
        first8 = values["first_8"]
        rows.append(
            "<tr>"
            f"<td>{html.escape(short_variant(name))}</td>"
            f"<td>{all_values['correct']:.3f}</td>"
            f"<td>{all_values['shuffled_minus_correct']:+.3f}</td>"
            f"<td>{first8['shuffled_minus_correct']:+.3f}</td>"
            "</tr>"
        )
    return "".join(rows)


def render_html(
    two_pass: dict[str, Any],
    cross_model: dict[str, Any],
    attention: dict[str, Any],
    continued_probe: dict[str, Any],
    figures: list[Path],
    path: Path,
) -> None:
    two_summary = two_pass["summary"]["integrated"]
    encoder_summary = two_pass["summary"]["external_encoder"]
    baseline = metric(two_summary, "baseline")
    external = metric(encoder_summary, "baseline")
    mrope = metric(two_summary, "replay_final_mapped_text_route_rms")
    scalar = metric(two_summary, "replay_final_mapped_text_route_rms_scalar_rope")
    scalar_tuned = metric(two_summary, "replay_final_finetuned_map_text_route_rms_scalar_rope")
    transplant = metric(
        cross_model["summary"]["encoder"],
        "integrated_final_via_frozen_integrated_projection_and_encoder_connector_direct",
    )
    continued_layers = attention["continued"]["layers"]
    standalone_layers = attention["standalone"]["layers"]
    mean_mass_continued = float(np.mean([row["attention_image_mass"] for row in continued_layers]))
    mean_mass_standalone = float(
        np.mean([row["attention_image_mass"] for row in standalone_layers])
    )
    mean_ratio_continued = float(
        np.mean([row["image_output_over_residual"] for row in continued_layers])
    )
    mean_ratio_standalone = float(
        np.mean([row["image_output_over_residual"] for row in standalone_layers])
    )
    final_probe = continued_probe["representations"]

    if scalar[0] < mrope[0] * 0.8:
        rope_verdict = "1D RoPE 显著改善 replay，说明 positional interface 是因果因素。"
    else:
        rope_verdict = (
            "1D RoPE 没有救回 replay，因此 positional mismatch 不是剩余的主要瓶颈。"
        )
    if min(scalar[0], scalar_tuned[0]) > baseline[0] + 1.0:
        main_verdict = (
            "即使逐项满足 mature feature、connector、RMS、text route 和 1D RoPE，现有 "
            "integrated reader 仍无法消费 replayed memory。因此，late semantics、scalar norm、"
            "Visual-FFN 擦除或 RoPE 中的任何一个都不是充分解释。"
        )
    else:
        main_verdict = (
            "某个受控 replay 条件显著恢复了 integrated reader；对应的 ablation 识别出了因果接口。"
        )

    page = f"""<!doctype html>
<html lang="zh"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>ARM-C visual feature → LM interface analysis</title>
<style>
:root{{--ink:#172033;--muted:#5c667a;--line:#d8deea;--paper:#fff;--soft:#f5f7fb;--red:#c2413b;--blue:#2563eb}}
*{{box-sizing:border-box}} body{{margin:0;background:#eef1f6;color:var(--ink);font:15px/1.58 system-ui,sans-serif}}
main{{max-width:1260px;margin:28px auto;background:var(--paper);padding:42px 54px;box-shadow:0 8px 35px #17203318}}
h1{{font-size:34px;line-height:1.15;margin:0 0 12px}} h2{{margin-top:42px;font-size:24px}} h3{{font-size:18px}}
.lead{{font-size:18px;color:var(--muted);max-width:1000px}} .verdict{{border-left:5px solid var(--red);background:#fff4f1;padding:16px 20px;margin:24px 0}}
.method{{border-left:5px solid var(--blue);background:#f1f5ff;padding:14px 20px;margin:22px 0}}
.cards{{display:grid;grid-template-columns:repeat(4,1fr);gap:12px;margin:24px 0}} .card{{background:var(--soft);padding:15px;border:1px solid var(--line)}}
.card b{{font-size:23px;display:block}} .card span{{color:var(--muted);font-size:12px}} figure{{margin:34px 0}} img{{width:100%;height:auto}} figcaption{{color:var(--muted);font-size:12px;text-align:center}}
table{{border-collapse:collapse;width:100%;font-size:13px}} th,td{{border:1px solid var(--line);padding:7px 9px;text-align:right}} th:first-child,td:first-child{{text-align:left}} th{{background:var(--soft)}}
code{{background:#eef1f6;padding:2px 5px}} li{{margin:8px 0}} .small{{color:var(--muted);font-size:13px}}
@media(max-width:800px){{main{{margin:0;padding:24px 16px}}.cards{{grid-template-columns:1fr 1fr}}}}
</style></head><body><main>
<h1>ARM-C 有视觉语义，为什么 integrated VLM 仍不会读？</h1>
<p class="lead">从 observational probe 到 causal activation replay：区分“feature 存在”“attention 取到信息”和“LM 在正确接口上稳定使用信息”。所有 NLL 均来自同一 fixed 12-image recap 与真实 reference caption。</p>
<div class="verdict"><b>当前结论：</b>{main_verdict} {rope_verdict}</div>
<div class="cards">
  <div class="card"><b>{mean_mass_continued * 100:.2f}%</b><span>integrated text→image mass</span></div>
  <div class="card"><b>{mean_mass_standalone * 100:.2f}%</b><span>external encoder text→image mass</span></div>
  <div class="card"><b>{final_probe["image_message_28"]["top1"] * 100:.2f}%</b><span>L28 image-message ImageNet probe</span></div>
  <div class="card"><b>{final_probe["text_hidden_28"]["top1"] * 100:.2f}%</b><span>L28 text-hidden ImageNet probe</span></div>
</div>

<h2>1. 两种架构真正不同的地方</h2>
<p>二者都在 self-attention 中做 text–image 交互，但 external VLM 在 LM 第 1 层之前已经提供成熟、connector 映射后的视觉 memory；integrated VLM 则要求同一 token stream 一边形成视觉语义、一边建立读取接口。相同的 self-attention 公式不代表相同的输入分布、位置相位或逐层坐标系。</p>
{svg_image(figures[0])}

<h2>2. 视觉语义存在，但有效读出通路很弱</h2>
<p>Integrated ARM-C 的 visual probe 随深度上升，说明不是“没有视觉 feature”。但 text→image attention mass 平均仅 {mean_mass_continued * 100:.2f}%（external 为 {mean_mass_standalone * 100:.2f}%），image-message/residual RMS 仅 {mean_ratio_continued * 100:.2f}%（external 为 {mean_ratio_standalone * 100:.2f}%）。到 L28，image message 仍可 probe 到 {final_probe["image_message_28"]["top1"] * 100:.2f}% top-1，而 text hidden 只有 {final_probe["text_hidden_28"]["top1"] * 100:.2f}%：信息到过 attention message，但没有成为稳定的 text residual state。</p>
{svg_image(figures[1])}

<h2>3. 不是简单的 norm/scale，也不是 t-SNE 印象</h2>
<p>下图直接在原始 1024-D activation 上计算 cosine。两模型的 text-Q 仍高度一致，但 image hidden/V 的方向几乎正交；同时 integrated image RMS 在深层显著膨胀。已有 RMS-only intervention 没有恢复 grounding，因此 scale 是症状/接口的一部分，不是充分原因。</p>
{svg_image(figures[2])}

<h2>4. Causal activation transplant：feature 本身确实可用</h2>
<p>把 integrated final image state 经过成功的 Stage-1 projection + connector 后送入 external LM，correct NLL={transplant[0]:.3f}，shuffle gap={transplant[2]:+.3f}；external 自身 baseline 为 NLL={external[0]:.3f}，gap={external[2]:+.3f}。因此 integrated feature 并非只对 ImageNet probe 有效，它确实包含 caption 可用的 object semantics。</p>

<h2>5. Two-pass replay：逐项满足猜想条件</h2>
<div class="method"><b>Pass A：</b>integrated ARM-C 正常运行，捕获 L15/final image states。<br><b>Pass B：</b>把 mature state 放回同一个 integrated Qwen 的第 1 层；分别控制 connector mapping、RMS、Visual/Text FFN route、固定 memory，以及 mixed M-RoPE/标准 1D RoPE。<br><b>判据：</b>不只看 correct NLL，还看 shuffled−correct 和 first-8-token gap。</div>
{svg_image(figures[3])}
<table><thead><tr><th>condition</th><th>correct NLL</th><th>shuffle gap</th><th>first-8 gap</th></tr></thead><tbody>{table_rows(two_summary)}</tbody></table>
<p>关键对照：integrated baseline NLL={baseline[0]:.3f}, gap={baseline[2]:+.3f}；mapped+text-route+RMS 在 M-RoPE 下 NLL={mrope[0]:.3f}, gap={mrope[2]:+.3f}；相同条件改为 1D RoPE 后 NLL={scalar[0]:.3f}, gap={scalar[2]:+.3f}；换成在 external VLM 中 finetuned 的 projection 后为 NLL={scalar_tuned[0]:.3f}, gap={scalar_tuned[2]:+.3f}。</p>

<h2>6. 我们现在能说什么，不能说什么</h2>
<ul>
  <li><b>能说：</b>视觉语义已在 integrated image states 中出现，并能经成功 external interface 支持 caption；“feature 不够好”不是完整解释。</li>
  <li><b>能说：</b>真实 integrated attention message 仍含视觉语义，因此 mask/KV-cache 完全阻断也不是解释。</li>
  <li><b>能说：</b>单独做 norm/RMS matching 不足；方向、位置相位、layer-conditioned coordinate 与 reader co-adaptation 必须一起考虑。</li>
  <li><b>不能说：</b>某个 linear probe 高就等于 LM 可以读取。Probe 会学习新的 decision boundary，而 frozen LM 只有训练中形成的 Q/K/V 和 residual interface。</li>
  <li><b>不能说：</b>固定同一个 final memory 到每层失败就证明逐层 memory 没用；同一个 layer-1 state 强塞到所有深度本身是 OOD。它只排除了“静态共享 memory 就足够”的简单版本。</li>
</ul>

<h2>7. 架构含义</h2>
<p>最值得追求的不是继续在 Stage 2 末端补 attention mass，而是在 Stage 1 就训练一个 <b>depth-consistent visual memory interface</b>：视觉状态既要保留 native shared-attention 的逐层计算，又要在每层进入 K/V 前处于该层 text reader 可消费的坐标系。这个约束应该全层共享、按相对深度泛化，而不是手工定义上/中/下层。</p>
<p class="small">Raw sources: two-pass replay {html.escape(str(two_pass.get("integrated_checkpoint", "")))}; cross-model intervention {html.escape(str(cross_model.get("integrated_checkpoint", "")))}. Report generated from exact JSON outputs; plots do not use dimensionality reduction.</p>
</main></body></html>"""
    path.write_text(page)


def main() -> None:
    args = parse_args()
    two_pass = load_json(args.two_pass)
    cross_model = load_json(args.cross_model)
    attention = load_json(args.attention)
    continued_probe = load_json(args.continued_probe)
    standalone_probe = load_json(args.standalone_probe)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    figures = [
        args.output_dir / "figure-1-architecture.svg",
        args.output_dir / "figure-2-layerwise-information-flow.svg",
        args.output_dir / "figure-3-interface-geometry.svg",
        args.output_dir / "figure-4-two-pass-replay.svg",
    ]
    render_architecture(figures[0])
    render_layerwise(attention, continued_probe, standalone_probe, figures[1])
    render_geometry(cross_model, figures[2])
    render_two_pass(two_pass, figures[3])
    render_html(
        two_pass,
        cross_model,
        attention,
        continued_probe,
        figures,
        args.output_dir / "armc-two-pass-analysis.html",
    )


if __name__ == "__main__":
    main()
