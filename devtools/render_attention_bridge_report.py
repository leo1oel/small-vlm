"""Render the completed ARM C Text/Image attention-bridge diagnostics."""

from __future__ import annotations

import argparse
import html
import json
import shutil
from pathlib import Path
from typing import Any


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--caption", type=Path, required=True)
    parser.add_argument("--dynamics", type=Path, required=True)
    parser.add_argument("--continued-probe", type=Path, required=True)
    parser.add_argument("--standalone-probe", type=Path, required=True)
    parser.add_argument("--weight-deltas", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    return parser.parse_args()


def load(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text())


def average(rows: list[dict[str, Any]], key: str) -> float:
    return sum(float(row[key]) for row in rows) / len(rows)


def probe_curves(result: dict[str, Any]) -> dict[str, list[float]]:
    representations = result["representations"]
    curves: dict[str, list[float]] = {}
    for key, metrics in representations.items():
        kind, layer = key.rsplit("_", 1)
        curves.setdefault(kind, [0.0] * 28)[int(layer) - 1] = float(metrics["top1"])
    return curves


def render_plots(
    caption: dict[str, Any],
    dynamics: dict[str, Any],
    probes: dict[str, dict[str, Any]],
    weight_deltas: dict[str, Any],
    output: Path,
) -> list[str]:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    layers = list(range(1, 29))
    colors = {"continued": "#d14b3f", "standalone": "#2864dc"}
    names = []

    figure, axes = plt.subplots(2, 2, figsize=(14, 10), constrained_layout=True)
    for label, result in caption.items():
        rows = result["layers"]
        axes[0, 0].plot(
            layers,
            [row["attention_image_mass"] for row in rows],
            marker="o",
            markersize=3,
            color=colors[label],
            label=label,
        )
    axes[0, 0].plot(
        layers,
        [row["attention_image_uniform_mass"] for row in caption["continued"]["layers"]],
        linestyle="--",
        color="#555",
        label="uniform token-count baseline",
    )
    continued_rows = caption["continued"]["layers"]
    axes[0, 1].plot(
        layers,
        [row["attention_image_mass"] for row in continued_rows],
        label="actual M-RoPE",
        color=colors["continued"],
    )
    axes[0, 1].plot(
        layers,
        [row["attention_image_mass_pre_rope"] for row in continued_rows],
        label="without RoPE (diagnostic)",
        color="#8c62aa",
    )
    axes[0, 1].plot(
        layers,
        [row["attention_image_mass_k_rms_matched"] for row in continued_rows],
        label="Image-K RMS matched to Text-K",
        color="#e39d27",
    )
    axes[0, 1].plot(
        layers,
        [row["attention_image_uniform_mass"] for row in continued_rows],
        linestyle="--",
        color="#555",
        label="uniform baseline",
    )
    for label, result in caption.items():
        rows = result["layers"]
        axes[1, 0].plot(
            layers,
            [row["image_output_over_residual"] for row in rows],
            color=colors[label],
            label=label,
        )
    axes[1, 0].plot(
        layers,
        [row["image_output_over_residual_v_rms_matched"] for row in continued_rows],
        color="#e39d27",
        linestyle="--",
        label="continued, Image-V RMS matched",
    )
    query_metrics = (
        ("attention_image_mass_first_text_query", "first Text query"),
        ("attention_image_mass_first_8_text_queries", "first 8 Text queries"),
        ("attention_image_mass", "all Text queries"),
    )
    for label, result in caption.items():
        rows = result["layers"]
        for metric, description in query_metrics:
            axes[1, 1].plot(
                layers,
                [row[metric] for row in rows],
                color=colors[label],
                alpha={"first Text query": 1.0, "first 8 Text queries": 0.65}.get(description, 0.3),
                linestyle={"first Text query": "-", "first 8 Text queries": "--"}.get(
                    description, ":"
                ),
                label=f"{label}: {description}",
            )
    for axis, title, ylabel in (
        (axes[0, 0], "Actual Text→Image attention mass", "softmax mass"),
        (axes[0, 1], "Continued ARM C: scale/RoPE counterfactuals", "softmax mass"),
        (axes[1, 0], "Image message RMS / Text residual RMS", "RMS ratio"),
        (axes[1, 1], "Does image reading persist across caption tokens?", "softmax mass"),
    ):
        axis.set_title(title)
        axis.set_xlabel("layer")
        axis.set_ylabel(ylabel)
        axis.grid(alpha=0.25)
        axis.legend(fontsize=7, loc="upper left", bbox_to_anchor=(1.01, 1.0))
    name = "attention-bridge-main.png"
    figure.savefig(output / name, dpi=170)
    plt.close(figure)
    names.append(name)

    figure, axes = plt.subplots(2, 2, figsize=(14, 10), constrained_layout=True)
    kinds = ("value_tokens", "value_available", "image_message", "text_hidden")
    titles = {
        "value_tokens": "Image V tokens after W_O (attentive probe)",
        "value_available": "Mean Image V after W_O (linear probe)",
        "image_message": "Actual Text-query Image message (linear probe)",
        "text_hidden": "Text hidden after complete layer (linear probe)",
    }
    for axis, kind in zip(axes.flat, kinds, strict=True):
        for label, result in probes.items():
            values = probe_curves(result)[kind]
            axis.plot(
                layers,
                [100 * value for value in values],
                marker="o",
                markersize=3,
                color=colors[label],
                label=label,
            )
        axis.axhline(0.1, color="#777", linestyle=":", label="chance (0.1%)")
        axis.set_title(titles[kind])
        axis.set_xlabel("layer")
        axis.set_ylabel("ImageNet top-1 (%)")
        axis.grid(alpha=0.25)
        axis.legend(fontsize=8)
    name = "imagenet-bridge-probes.png"
    figure.savefig(output / name, dpi=170)
    plt.close(figure)
    names.append(name)

    figure, axes = plt.subplots(1, 2, figsize=(14, 5), constrained_layout=True)
    for label, result in dynamics.items():
        axes[0].plot(
            layers,
            [row["attention_image_mass"] for row in result["layers"]],
            label=label,
        )
    axes[0].set_title("Continued-distill training dynamics")
    axes[0].set_ylabel("Text→Image attention mass")
    axes[0].set_xlabel("layer")
    axes[0].legend(fontsize=8)
    axes[0].grid(alpha=0.25)
    for pair, label, color in (
        ("stage1_to_continued", "Stage1 → continued shared attention", "#d14b3f"),
        ("qwen_to_standalone", "Qwen → standalone LM attention", "#2864dc"),
        (
            "stage1_to_standalone_encoder",
            "Stage1 → standalone ARM C encoder attention",
            "#138a57",
        ),
    ):
        rows = weight_deltas[pair]
        values = [
            sum(row[projection]["relative_l2"] for projection in ("q_proj", "k_proj")) / 2
            for row in rows
        ]
        axes[1].plot(layers, values, label=label, color=color)
    axes[1].set_title("Q/K parameter movement")
    axes[1].set_ylabel("mean relative L2 change")
    axes[1].set_xlabel("layer")
    axes[1].legend(fontsize=8)
    axes[1].grid(alpha=0.25)
    name = "training-dynamics-and-weight-change.png"
    figure.savefig(output / name, dpi=170)
    plt.close(figure)
    names.append(name)
    return names


def render_html(
    caption: dict[str, Any],
    dynamics: dict[str, Any],
    probes: dict[str, dict[str, Any]],
    plots: list[str],
    output: Path,
) -> None:
    rows_by_model = {label: result["layers"] for label, result in caption.items()}
    summary_rows = []
    for label, rows in rows_by_model.items():
        summary_rows.append(
            "<tr>"
            f"<td>{html.escape(label)}</td>"
            f"<td>{average(rows, 'attention_image_mass'):.4f}</td>"
            f"<td>{average(rows, 'attention_image_uniform_mass'):.4f}</td>"
            f"<td>{average(rows, 'attention_image_mass_first_text_query'):.4f}</td>"
            f"<td>{average(rows, 'attention_image_mass_first_8_text_queries'):.4f}</td>"
            f"<td>{average(rows, 'image_output_over_residual'):.4f}</td>"
            "</tr>"
        )

    detailed = []
    for layer in range(1, 29):
        cells = [f"<td>{layer}</td>"]
        for label in ("continued", "standalone"):
            row = rows_by_model[label][layer - 1]
            cells.extend(
                [
                    f"<td>{row['attention_image_mass']:.4f}</td>",
                    f"<td>{row['attention_image_mass_pre_rope']:.4f}</td>",
                    f"<td>{row['attention_image_mass_k_rms_matched']:.4f}</td>",
                    f"<td>{row['image_output_over_residual']:.4f}</td>",
                    f"<td>{row['v_image_rms']:.3f}/{row['v_text_rms']:.3f}</td>",
                ]
            )
        detailed.append(f"<tr>{''.join(cells)}</tr>")

    probe_tables = {label: probe_curves(result) for label, result in probes.items()}
    probe_rows = []
    for layer in range(1, 29):
        cells = [f"<td>{layer}</td>"]
        for label in ("continued", "standalone"):
            for kind in ("value_tokens", "value_available", "image_message", "text_hidden"):
                cells.append(f"<td>{100 * probe_tables[label][kind][layer - 1]:.2f}</td>")
        probe_rows.append(f"<tr>{''.join(cells)}</tr>")

    dynamics_rows = []
    for label, result in dynamics.items():
        rows = result["layers"]
        dynamics_rows.append(
            f"<tr><td>{html.escape(label)}</td>"
            f"<td>{average(rows, 'attention_image_mass'):.4f}</td>"
            f"<td>{average(rows, 'image_output_over_residual'):.4f}</td></tr>"
        )

    images = "".join(
        f'<figure><img src="{html.escape(name)}"><figcaption>{html.escape(name)}</figcaption></figure>'
        for name in plots
    )
    output.write_text(
        f"""<!doctype html><html><head><meta charset="utf-8">
<title>ARM C Text–Image Attention Bridge Analysis</title>
<style>
body{{font-family:system-ui,sans-serif;max-width:1500px;margin:28px auto;padding:0 22px;color:#202124;line-height:1.5}}
h1,h2{{line-height:1.2}} .finding{{border-left:5px solid #d14b3f;background:#fff4f1;padding:12px 18px;margin:18px 0}}
.method{{border-left:5px solid #2864dc;background:#f2f6ff;padding:12px 18px;margin:18px 0}}
table{{border-collapse:collapse;font-size:13px;display:block;overflow-x:auto;margin:14px 0 28px}}
th,td{{border:1px solid #bbb;padding:6px 8px;text-align:right;white-space:nowrap}}th:first-child,td:first-child{{text-align:left}}
figure{{margin:30px 0}}img{{max-width:100%;height:auto;border:1px solid #ddd}}code{{background:#eee;padding:2px 5px}}
</style></head><body>
<h1>ARM C 的 Text–Image Attention Bridge：定量分析</h1>
<div class="finding"><b>结论：</b>visual feature 不但仍然存在，Text attention 实际读出的 Image message 也含有很强的视觉语义；问题是 integrated continued-distill 把这条通路的 softmax mass 和真实幅度压得很低，并在后半段的 text residual/FFN 中逐层覆盖它。Mask 没有堵住连接；QK basis 不匹配解释低 attention mass，causal teacher-forcing 的 language shortcut 则解释模型为什么没有动力持续使用这条通路。Standalone encoder+LM 通过独立 LM 与 connector 建立了稳定接口。</div>
<ul>
<li>全层平均 Text→Image mass：continued <b>{average(rows_by_model["continued"], "attention_image_mass"):.4f}</b>，standalone <b>{average(rows_by_model["standalone"], "attention_image_mass"):.4f}</b>，按可见 token 数的均匀基线 <b>{average(rows_by_model["continued"], "attention_image_uniform_mass"):.4f}</b>。</li>
<li>continued 去掉 RoPE 后仅升到 <b>{average(rows_by_model["continued"], "attention_image_mass_pre_rope"):.4f}</b>；把 Image-K RMS 对齐到 Text-K 也仅升到 <b>{average(rows_by_model["continued"], "attention_image_mass_k_rms_matched"):.4f}</b>。所以主要不是 RoPE 或 norm scale，而是方向/basis。</li>
<li>ImageNet probe 在 continued L28 上从 Image V 的 <b>{100 * probe_tables["continued"]["value_tokens"][27]:.2f}%</b> 到实际 image message 仍有 <b>{100 * probe_tables["continued"]["image_message"][27]:.2f}%</b>，但完整 layer 后的 text hidden 降到 <b>{100 * probe_tables["continued"]["text_hidden"][27]:.2f}%</b>。这排除了“attention 根本拿不到视觉语义”，指向低幅度和 text-side 覆盖。</li>
<li>continued 的首个 Text query 尚有一小次视觉读取，但在前 8 个 text queries 内快速衰减；这是长 GPT caption 的 causal teacher forcing 允许 language-only shortcut 的直接迹象。</li>
<li>attention 重建与真实 SDPA 输出的最大相对 MAE 为 <b>{max(row["reconstruction_relative_mae"] for result in caption.values() for row in result["layers"]):.3e}</b>，说明下面的 Q/K/V 分解对应真实 forward，而不是近似 mask。</li>
</ul>
<h2>总体指标</h2>
<table><thead><tr><th>model</th><th>all-query image mass</th><th>uniform mass</th><th>first-query mass</th><th>first-8 mass</th><th>image-msg / residual</th></tr></thead><tbody>{"".join(summary_rows)}</tbody></table>
{images}
<h2>训练动态</h2><table><thead><tr><th>checkpoint</th><th>image mass</th><th>image-msg / residual</th></tr></thead><tbody>{"".join(dynamics_rows)}</tbody></table>
<h2>逐层 Attention 数值</h2>
<p><code>pre</code> 是不施加 RoPE 的纯诊断；<code>K-match</code> 只把每个 head 的 Image-K RMS 校准到 Text-K，未训练或改写 checkpoint。</p>
<table><thead><tr><th rowspan="2">L</th><th colspan="5">continued</th><th colspan="5">standalone</th></tr><tr><th>mass</th><th>pre</th><th>K-match</th><th>msg/resid</th><th>V img/text</th><th>mass</th><th>pre</th><th>K-match</th><th>msg/resid</th><th>V img/text</th></tr></thead><tbody>{"".join(detailed)}</tbody></table>
<h2>逐层 ImageNet Probe（top-1 %）</h2>
<table><thead><tr><th rowspan="2">L</th><th colspan="4">continued</th><th colspan="4">standalone</th></tr><tr><th>V tokens</th><th>mean V</th><th>actual msg</th><th>text hidden</th><th>V tokens</th><th>mean V</th><th>actual msg</th><th>text hidden</th></tr></thead><tbody>{"".join(probe_rows)}</tbody></table>
<div class="method"><b>方法：</b>固定 12 张 recap 图片和原始 reference caption 做真实 teacher-forced forward，保留 checkpoint 的 visual routing、image_encoder mask、mixed M-RoPE 与 SDPA；hook 原始 Q/K/V projection 并在 fp32 重建 softmax。ImageNet readout 冻结两个 VLM，只训练相同 probe；<code>V tokens</code> 用 attentive probe，其余单向量用 non-affine BN + linear probe。Probe 的 BN 会移除绝对 scale，因此必须与上面的真实 RMS 同看。</div>
</body></html>"""
    )


def main() -> None:
    args = parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    caption = load(args.caption)
    dynamics = load(args.dynamics)
    probes = {
        "continued": load(args.continued_probe),
        "standalone": load(args.standalone_probe),
    }
    weight_deltas = load(args.weight_deltas)
    plots = render_plots(caption, dynamics, probes, weight_deltas, args.output_dir)
    caption_dir = args.caption.parent
    for name in (
        "head-heatmaps-continued.png",
        "head-heatmaps-standalone.png",
        "attention-matrices-continued.png",
        "attention-matrices-standalone.png",
    ):
        shutil.copy2(caption_dir / name, args.output_dir / name)
        plots.append(name)
    render_html(caption, dynamics, probes, plots, args.output_dir / "index.html")
    for name, source in (
        ("caption-attention.json", args.caption),
        ("training-dynamics.json", args.dynamics),
        ("imagenet-probe-continued.json", args.continued_probe),
        ("imagenet-probe-standalone.json", args.standalone_probe),
        ("attention-weight-deltas.json", args.weight_deltas),
    ):
        shutil.copy2(source, args.output_dir / name)
    print(args.output_dir / "index.html")


if __name__ == "__main__":
    main()
