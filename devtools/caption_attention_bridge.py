"""Detailed Text->Image attention audit on the fixed 12-image caption recap.

Runs each supplied checkpoint on the exact teacher-forced reference captions and
records every layer's activation scale, Text/Image QK statistics, per-head image
attention mass, and the exact Image-V contribution after W_O.  It does not swap
images, alter attention, or add a training objective.
"""

from __future__ import annotations

import argparse
import gc
import html
import json
from pathlib import Path
from typing import Any

import torch
from attention_bridge_common import (
    AttentionBridgeCapture,
    finite_mean,
    layer_weight_scales,
    prepare_backbone_batch,
    run_prepared_backbone,
)
from PIL import Image

from vlm.data.dataset import preprocess
from vlm.inference.eval import _data_args_from_config, load_model, prepare_media_inputs
from vlm.utils import conversation as conversation_lib

MATRIX_LAYERS = {1, 8, 15, 22, 28}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--model",
        action="append",
        required=True,
        metavar="LABEL=CHECKPOINT",
        help="repeat for each checkpoint",
    )
    parser.add_argument("--eval-set-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    return parser.parse_args()


def parse_models(values: list[str]) -> list[tuple[str, Path]]:
    result = []
    for value in values:
        if "=" not in value:
            raise ValueError(f"model must be LABEL=CHECKPOINT, got {value!r}")
        label, path = value.split("=", 1)
        checkpoint = Path(path).expanduser().resolve()
        if not label or not checkpoint.is_dir():
            raise ValueError(f"invalid model spec {value!r}")
        result.append((label, checkpoint))
    if len({label for label, _ in result}) != len(result):
        raise ValueError("model labels must be unique")
    return result


def reference_inputs(
    model: Any, processor: Any, reference: str
) -> tuple[torch.Tensor, torch.Tensor]:
    data_args = _data_args_from_config(model.config)
    sources = [
        [
            {"from": "human", "value": data_args.image_token},
            {"from": "gpt", "value": reference},
        ]
    ]
    encoded = preprocess(sources, processor.tokenizer, data_args, has_image=True)
    return (
        encoded["input_ids"][0].unsqueeze(0).to(model.device),
        encoded["labels"][0].unsqueeze(0).to(model.device),
    )


def aggregate_layers(sample_rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    num_layers = len(sample_rows[0]["layers"])
    result = []
    for layer_index in range(num_layers):
        rows = [sample["layers"][layer_index] for sample in sample_rows]
        aggregate: dict[str, Any] = {"layer": layer_index + 1}
        for key, first in rows[0].items():
            if key in {"layer", "num_caption_queries", "num_image_keys"}:
                continue
            if isinstance(first, list):
                aggregate[key] = [
                    finite_mean([float(row[key][head]) for row in rows])
                    for head in range(len(first))
                ]
            elif isinstance(first, int | float):
                aggregate[key] = finite_mean([float(row[key]) for row in rows])
        aggregate["mean_caption_queries"] = finite_mean(
            [float(row["num_caption_queries"]) for row in rows]
        )
        aggregate["mean_image_keys"] = finite_mean([float(row["num_image_keys"]) for row in rows])
        result.append(aggregate)
    return result


def evaluate_model(label: str, checkpoint: Path, samples: list[dict[str, Any]]) -> dict[str, Any]:
    model, processor, model_info = load_model(str(checkpoint), bf16=True)
    if str(getattr(model.config, "conversation_version", "")) != "plain":
        raise ValueError(f"{checkpoint} is not a plain caption checkpoint")
    conversation_lib.default_conversation = conversation_lib.conv_templates["plain"]
    capture = AttentionBridgeCapture(
        model,
        query_mode="caption",
        keep_matrices_at=MATRIX_LAYERS,
    )
    rows = []
    first_matrices: dict[int, list[list[float]]] = {}
    try:
        for sample_index, sample in enumerate(samples):
            image_path = Path(sample["image_path"])
            with Image.open(image_path) as source:
                image = source.convert("RGB")
            input_ids, labels = reference_inputs(model, processor, sample["reference"])
            data_args = _data_args_from_config(model.config)
            media = prepare_media_inputs(model, processor, [image], [], data_args)
            prepared = prepare_backbone_batch(
                model,
                input_ids,
                torch.ones_like(input_ids),
                labels,
                media,
            )
            with torch.inference_mode():
                run_prepared_backbone(model, prepared, capture)
            if any(record is None for record in capture.layer_records):
                raise RuntimeError("one or more attention layers were not captured")
            layer_rows = [
                {"layer": index + 1, **record}
                for index, record in enumerate(capture.layer_records)
                if record is not None
            ]
            rows.append(
                {
                    "key": sample["key"],
                    "reference": sample["reference"],
                    "sequence_length": int(prepared.inputs_embeds.shape[1]),
                    "image_tokens": int(prepared.image_mask.sum()),
                    "layers": layer_rows,
                }
            )
            if sample_index == 0:
                for layer, matrix in capture.matrices.items():
                    target = (min(256, matrix.shape[0]), min(256, matrix.shape[1]))
                    if target != tuple(matrix.shape):
                        matrix = torch.nn.functional.adaptive_avg_pool2d(
                            matrix[None, None], target
                        )[0, 0]
                    first_matrices[layer] = matrix.float().tolist()
            print(
                f"[{label}] {sample_index + 1:02d}/{len(samples)} {sample['key']} "
                f"seq={prepared.inputs_embeds.shape[1]} image={int(prepared.image_mask.sum())}",
                flush=True,
            )
    finally:
        capture.close()
    result = {
        "label": label,
        "checkpoint": str(checkpoint),
        "model_info": model_info,
        "weight_scales": layer_weight_scales(model),
        "layers": aggregate_layers(rows),
        "samples": rows,
        "representative_matrices": first_matrices,
        "max_cuda_memory_gb": torch.cuda.max_memory_allocated() / 2**30,
    }
    del capture, model, processor
    gc.collect()
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    return result


def write_plots(results: dict[str, Any], output_dir: Path) -> list[str]:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import numpy as np

    plot_names = []
    scalar_panels = [
        ("attention_image_mass", "Text→Image attention mass"),
        ("image_output_over_residual", "Image message RMS / residual RMS"),
        ("image_output_cosine_full", "cos(Image message, full attention output)"),
        ("attention_normalized_entropy", "Normalized attention entropy"),
        ("qk_text_image_mean", "Scaled Text–Image QK mean"),
        ("qk_text_image_std", "Scaled Text–Image QK std"),
        ("v_image_rms", "Image V RMS"),
        ("v_text_rms", "Text V RMS"),
    ]
    figure, axes = plt.subplots(4, 2, figsize=(14, 18), constrained_layout=True)
    for axis, (key, title) in zip(axes.flat, scalar_panels, strict=True):
        for label, result in results.items():
            layers = result["layers"]
            axis.plot(
                [row["layer"] for row in layers],
                [row[key] for row in layers],
                marker="o",
                markersize=3,
                label=label,
            )
        axis.set_title(title)
        axis.set_xlabel("Layer")
        axis.grid(alpha=0.25)
    axes[0, 0].legend()
    name = "layerwise-scales-and-reading.png"
    figure.savefig(output_dir / name, dpi=170)
    plt.close(figure)
    plot_names.append(name)

    for label, result in results.items():
        mass = np.asarray([row["attention_image_mass_by_head"] for row in result["layers"]])
        message = np.asarray([row["image_head_message_rms_by_head"] for row in result["layers"]])
        figure, axes = plt.subplots(1, 2, figsize=(16, 7), constrained_layout=True)
        for axis, values, title in (
            (axes[0], mass, "Text→Image attention mass"),
            (axes[1], message, "Pre-WO Image message RMS"),
        ):
            image = axis.imshow(values, aspect="auto", origin="lower", cmap="viridis")
            axis.set_xlabel("Attention head")
            axis.set_ylabel("Layer")
            axis.set_yticks(range(0, values.shape[0], 3), range(1, values.shape[0] + 1, 3))
            axis.set_title(title)
            figure.colorbar(image, ax=axis, shrink=0.8)
        name = f"head-heatmaps-{label}.png"
        figure.savefig(output_dir / name, dpi=170)
        plt.close(figure)
        plot_names.append(name)

        matrices = result["representative_matrices"]
        figure, axes = plt.subplots(
            1, len(matrices), figsize=(4 * len(matrices), 5), constrained_layout=True
        )
        if len(matrices) == 1:
            axes = [axes]
        for axis, (layer, values) in zip(
            axes, sorted(matrices.items(), key=lambda item: int(item[0])), strict=True
        ):
            matrix = np.asarray(values)
            image = axis.imshow(matrix, aspect="auto", origin="lower", cmap="magma")
            axis.set_title(f"Layer {layer}")
            axis.set_xlabel("Image + previous-text keys")
            axis.set_ylabel("Caption text queries")
            figure.colorbar(image, ax=axis, shrink=0.65)
        name = f"attention-matrices-{label}.png"
        figure.savefig(output_dir / name, dpi=150)
        plt.close(figure)
        plot_names.append(name)
    return plot_names


def write_html(results: dict[str, Any], plot_names: list[str], output_path: Path) -> None:
    summaries = []
    for label, result in results.items():
        layers = result["layers"]
        peak = max(layers, key=lambda row: row["attention_image_mass"])
        max_error = max(row.get("reconstruction_relative_mae", 0.0) for row in layers)
        summaries.append(
            "<tr>"
            f"<td>{html.escape(label)}</td>"
            f"<td>{sum(row['attention_image_mass'] for row in layers) / len(layers):.4f}</td>"
            f"<td>L{peak['layer']} ({peak['attention_image_mass']:.4f})</td>"
            f"<td>{sum(row['image_output_over_residual'] for row in layers) / len(layers):.4f}</td>"
            f"<td>{max_error:.3e}</td>"
            "</tr>"
        )
    images = "\n".join(
        f'<figure><img src="{html.escape(name)}"><figcaption>{html.escape(name)}</figcaption></figure>'
        for name in plot_names
    )
    output_path.write_text(
        f"""<!doctype html>
<html><head><meta charset="utf-8"><title>ARM C attention bridge audit</title>
<style>
body{{font-family:system-ui,sans-serif;max-width:1500px;margin:30px auto;padding:0 20px;color:#202124}}
table{{border-collapse:collapse}}th,td{{border:1px solid #bbb;padding:8px;text-align:right}}th:first-child,td:first-child{{text-align:left}}
figure{{margin:28px 0}}img{{max-width:100%;height:auto;border:1px solid #ddd}}code{{background:#f3f3f3;padding:2px 5px}}
</style></head><body>
<h1>Text→Image Attention Bridge Audit</h1>
<p>Fixed 12-image recap, exact reference-caption teacher forcing. No image swaps, no attention intervention, and no added loss.</p>
<table><thead><tr><th>Model</th><th>Mean image mass</th><th>Peak image mass</th><th>Mean image-output/residual</th><th>Max reconstruction rel. MAE</th></tr></thead>
<tbody>{"".join(summaries)}</tbody></table>
<p><code>Image message</code> is the exact linear decomposition <code>WO Σ(image keys) a·V</code>. Reconstruction error compares our fp32 decomposition of the full output against the real SDPA attention module.</p>
{images}
</body></html>"""
    )


def main() -> None:
    args = parse_args()
    model_specs = parse_models(args.model)
    manifest = json.loads((args.eval_set_dir / "manifest.json").read_text())
    samples = []
    for sample in manifest["samples"]:
        image_path = args.eval_set_dir / sample["image"]
        if not image_path.is_file():
            raise FileNotFoundError(image_path)
        samples.append({**sample, "image_path": str(image_path)})
    args.output_dir.mkdir(parents=True, exist_ok=True)
    results = {}
    for label, checkpoint in model_specs:
        results[label] = evaluate_model(label, checkpoint, samples)
        (args.output_dir / f"{label}.json").write_text(
            json.dumps(results[label], indent=2, ensure_ascii=False) + "\n"
        )
    plot_names = write_plots(results, args.output_dir)
    write_html(results, plot_names, args.output_dir / "report.html")
    (args.output_dir / "results.json").write_text(
        json.dumps(results, indent=2, ensure_ascii=False) + "\n"
    )
    print(f"results={args.output_dir / 'results.json'}", flush=True)
    print(f"report={args.output_dir / 'report.html'}", flush=True)


if __name__ == "__main__":
    main()
