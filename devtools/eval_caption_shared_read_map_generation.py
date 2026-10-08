"""Greedy cached generation for trained shared or per-layer visual read maps."""

from __future__ import annotations

import argparse
import gc
import html
import json
import shutil
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import torch
from caption_cross_model_intervention import nll_metrics, prepare_batch
from caption_nonlinear_read_transform import PerLayerResidualMLP, load_residual_mlp
from caption_visual_coordinate_map import (
    InterfaceSnapshot,
    ReadTransformHooks,
    load_samples,
    open_image,
    run_capture,
    run_read_transform,
    summarize_nll,
)
from PIL import Image
from torch import Tensor

from vlm.inference.eval import generate_response, load_model
from vlm.utils import conversation as conversation_lib


@dataclass(frozen=True)
class MapSpec:
    label: str
    path: Path
    route: str


@dataclass
class GenerationPrefill:
    snapshot: InterfaceSnapshot = field(default_factory=InterfaceSnapshot)
    image_mask: Tensor | None = None


class GenerationPrefillCapture:
    """Capture only the first (multimodal prefill) call, never cached decode."""

    def __init__(self, model: Any) -> None:
        self.model = model
        self.result = GenerationPrefill()
        self.handles = []
        for index, layer in enumerate(model.model.layers):
            self.handles.append(
                layer.register_forward_pre_hook(self._raw_hook(index), with_kwargs=True)
            )
            self.handles.append(
                layer.self_attn.register_forward_pre_hook(
                    self._attention_hook(index), with_kwargs=True
                )
            )

    def _capture_mask(self, hidden: Tensor) -> None:
        if self.result.image_mask is not None:
            return
        routed = getattr(self.model.model, "_visual_routed_modules", [])
        mask = next(
            (
                getattr(module, "_visual_mask", None)
                for module in routed
                if getattr(module, "_visual_mask", None) is not None
            ),
            None,
        )
        if not isinstance(mask, Tensor) or mask.shape[:2] != hidden.shape[:2]:
            raise RuntimeError("generation prefill did not expose its visual routing mask")
        self.result.image_mask = mask[..., 0].detach().clone().bool()

    def _raw_hook(self, index: int):
        def hook(_module: Any, args: tuple[Any, ...], kwargs: dict[str, Any]) -> None:
            if index in self.result.snapshot.raw_inputs:
                return
            hidden = kwargs.get("hidden_states", args[0] if args else None)
            if not isinstance(hidden, Tensor):
                raise RuntimeError("decoder layer did not receive hidden states")
            self._capture_mask(hidden)
            self.result.snapshot.raw_inputs[index] = hidden.detach().clone()

        return hook

    def _attention_hook(self, index: int):
        def hook(_module: Any, args: tuple[Any, ...], kwargs: dict[str, Any]) -> None:
            if index in self.result.snapshot.attention_inputs:
                return
            hidden = kwargs.get("hidden_states", args[0] if args else None)
            if not isinstance(hidden, Tensor):
                raise RuntimeError("attention did not receive hidden states")
            self.result.snapshot.attention_inputs[index] = hidden.detach().clone()

        return hook

    def close(self) -> None:
        for handle in self.handles:
            handle.remove()
        self.handles.clear()


def parse_map_spec(value: str) -> MapSpec:
    try:
        label, path, route = value.split(":", 2)
    except ValueError as error:
        raise argparse.ArgumentTypeError("map must be LABEL:PATH:ROUTE") from error
    if route not in {"k", "v", "kv"}:
        raise argparse.ArgumentTypeError(f"map route must be k, v, or kv; got {route}")
    map_path = Path(path)
    if not map_path.is_file():
        raise argparse.ArgumentTypeError(f"map checkpoint does not exist: {map_path}")
    return MapSpec(label, map_path, route)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--eval-set-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--map", type=parse_map_spec, action="append", default=[])
    parser.add_argument("--max-samples", type=int, default=12)
    parser.add_argument("--max-new-tokens", type=int, default=96)
    return parser.parse_args()


ReadTransform = Tensor | PerLayerResidualMLP


def load_transform(spec: MapSpec, device: torch.device) -> ReadTransform:
    payload = torch.load(spec.path, map_location="cpu", weights_only=True)
    if not isinstance(payload, dict):
        raise ValueError(f"invalid map checkpoint: {spec.path}")
    if payload.get("route") != spec.route:
        raise ValueError(
            f"route mismatch for {spec.path}: file={payload.get('route')} cli={spec.route}"
        )
    if payload.get("kind") == "per_layer_residual_mlp":
        return load_residual_mlp(spec.path, device)
    if not isinstance(payload.get("map"), Tensor):
        raise ValueError(f"invalid map checkpoint: {spec.path}")
    matrix = payload["map"].float().to(device)
    if matrix.shape not in {(1024, 1024), (28, 1024, 1024)} or not bool(
        torch.isfinite(matrix).all()
    ):
        raise ValueError(f"invalid read map tensor in {spec.path}: {tuple(matrix.shape)}")
    return matrix


def transform_function(transform: ReadTransform):
    if isinstance(transform, PerLayerResidualMLP):
        return transform.transform

    def apply_matrix(layer_index: int, rows: Tensor) -> Tensor:
        matrix = transform[layer_index] if transform.ndim == 3 else transform
        return rows @ matrix

    return apply_matrix


def generate_baseline_and_capture(
    model: Any,
    processor: Any,
    image: Image.Image,
    max_new_tokens: int,
) -> tuple[str, GenerationPrefill]:
    capture = GenerationPrefillCapture(model)
    try:
        caption = generate_response(
            model,
            processor,
            query="<image>",
            images=image,
            conv_mode="plain",
            temperature=0.0,
            max_new_tokens=max_new_tokens,
        )
    finally:
        capture.close()
    if capture.result.image_mask is None:
        raise RuntimeError("generation did not capture an image mask")
    if len(capture.result.snapshot.raw_inputs) != 28:
        raise RuntimeError("generation did not capture all 28 native layer inputs")
    return caption, capture.result


def generate_mapped(
    model: Any,
    processor: Any,
    image: Image.Image,
    max_new_tokens: int,
    prefill: GenerationPrefill,
    transform: ReadTransform,
    route: str,
) -> tuple[str, dict[str, float]]:
    if prefill.image_mask is None:
        raise RuntimeError("mapped generation needs a captured image mask")
    hooks = ReadTransformHooks(
        model,
        prefill.snapshot,
        prefill.image_mask,
        transform_function(transform),
        route,
    )
    try:
        caption = generate_response(
            model,
            processor,
            query="<image>",
            images=image,
            conv_mode="plain",
            temperature=0.0,
            max_new_tokens=max_new_tokens,
        )
        diagnostics = {
            "max_raw_replay_error": hooks.max_raw_replay_error,
            "max_attention_input_replay_error": hooks.max_attention_input_replay_error,
        }
        return caption, diagnostics
    finally:
        hooks.close()


def normalized(value: str) -> str:
    return " ".join(value.lower().split())


def summarize(rows: list[dict[str, Any]], labels: list[str]) -> dict[str, Any]:
    result = {}
    for label in labels:
        correct = [normalized(row[f"{label}_correct"]) for row in rows]
        shuffled = [normalized(row[f"{label}_shuffled"]) for row in rows]
        blank = [normalized(row[f"{label}_blank"]) for row in rows]
        result[label] = {
            "empty_fraction": sum(not value for value in correct) / len(correct),
            "unique_fraction": len(set(correct)) / len(correct),
            "correct_shuffled_changed_fraction": sum(
                left != right for left, right in zip(correct, shuffled, strict=True)
            )
            / len(correct),
            "correct_blank_changed_fraction": sum(
                left != right for left, right in zip(correct, blank, strict=True)
            )
            / len(correct),
        }
    return result


def write_html(
    rows: list[dict[str, Any]],
    labels: list[str],
    metrics: dict[str, Any],
    nll_summary: dict[str, Any],
    path: Path,
) -> None:
    metric_rows = "".join(
        "<tr>"
        f"<td>{html.escape(label)}</td>"
        f"<td>{value['empty_fraction']:.1%}</td>"
        f"<td>{value['unique_fraction']:.1%}</td>"
        f"<td>{value['correct_shuffled_changed_fraction']:.1%}</td>"
        f"<td>{value['correct_blank_changed_fraction']:.1%}</td>"
        f"<td>{nll_summary[label]['all']['correct']:.4f}</td>"
        f"<td>{nll_summary[label]['all']['shuffled_minus_correct']:+.4f}</td>"
        f"<td>{nll_summary[label]['all']['blank_minus_correct']:+.4f}</td></tr>"
        for label, value in metrics.items()
    )
    cards = []
    for row in rows:
        captions = []
        for label in labels:
            captions.append(
                f"<div class='caption'><h3>{html.escape(label)}</h3>"
                f"<p><b>Correct:</b> {html.escape(row[f'{label}_correct'] or '<EMPTY>')}</p>"
                f"<p class='control'><b>Shuffled:</b> {html.escape(row[f'{label}_shuffled'] or '<EMPTY>')}</p>"
                f"<p class='control'><b>Blank:</b> {html.escape(row[f'{label}_blank'] or '<EMPTY>')}</p></div>"
            )
        cards.append(
            f"<section><h2>{html.escape(row['key'])}</h2>"
            f"<img src='{html.escape(row['image'])}' loading='lazy'>"
            + "".join(captions)
            + f"<details><summary>GPT reference</summary><p>{html.escape(row['reference'])}</p></details></section>"
        )
    path.write_text(
        """<!doctype html><meta charset="utf-8"><title>Shared read-map greedy captions</title>
<style>body{font:15px/1.55 system-ui;max-width:1200px;margin:auto;padding:28px;background:#f5f5f5;color:#222}table{border-collapse:collapse;width:100%;background:white}th,td{padding:9px;border-bottom:1px solid #ddd;text-align:right}th:first-child,td:first-child{text-align:left}section{background:white;border:1px solid #ddd;border-radius:12px;padding:18px;margin:22px 0}img{display:block;max-width:560px;max-height:390px;margin:10px auto}.caption{border-left:5px solid #7c3aed;padding:1px 14px;margin:12px 0}.caption h3{margin-bottom:0}.control{color:#666}details{margin-top:14px}</style>
<h1>ARM-C shared visual read map: cached greedy captions</h1>
<p>Each mapped run restores the native image trajectory at every prefill layer, writes mapped image K/V into the cache, and leaves all subsequent text decode steps unchanged.</p>
<table><thead><tr><th>Variant</th><th>Empty</th><th>Unique</th><th>Correct≠shuffled</th><th>Correct≠blank</th><th>Correct NLL</th><th>Shuffle gap</th><th>Blank gap</th></tr></thead><tbody>"""
        + metric_rows
        + "</tbody></table>"
        + "".join(cards),
        encoding="utf-8",
    )


def main() -> None:
    args = parse_args()
    if args.max_samples < 2 or args.max_new_tokens < 1:
        raise ValueError("max-samples must be >=2 and max-new-tokens must be positive")
    samples = load_samples(args.eval_set_dir, args.max_samples)
    labels = ["baseline", *[spec.label for spec in args.map]]
    if len(labels) != len(set(labels)):
        raise ValueError(f"map labels must be unique: {labels}")
    conversation_lib.default_conversation = conversation_lib.conv_templates["plain"]
    model, processor, model_info = load_model(str(args.checkpoint), bf16=True)
    transforms = {spec.label: load_transform(spec, model.device) for spec in args.map}
    args.output_dir.mkdir(parents=True, exist_ok=True)
    image_dir = args.output_dir / "images"
    image_dir.mkdir(exist_ok=True)
    rows = []
    nll_rows = []
    replay_diagnostics = []
    try:
        images = [open_image(args.eval_set_dir, sample) for sample in samples]
        for index, sample in enumerate(samples):
            destination = image_dir / Path(sample["image"]).name
            shutil.copy2(args.eval_set_dir / sample["image"], destination)
            row = {
                "key": sample["key"],
                "image": f"images/{destination.name}",
                "reference": sample["reference"],
            }
            for condition, image in (
                ("correct", images[index]),
                ("shuffled", images[(index + 1) % len(images)]),
                ("blank", Image.new("RGB", images[index].size, color=(127, 127, 127))),
            ):
                batch, _, _ = prepare_batch(
                    model,
                    processor,
                    image,
                    sample["reference"],
                    max_target_tokens=64,
                )
                native = run_capture(model, batch)
                nll_rows.append(
                    {
                        "key": sample["key"],
                        "condition": condition,
                        "variant": "baseline",
                        "nll": nll_metrics(model, native, batch),
                    }
                )
                for spec in args.map:
                    mapped, _, replay = run_read_transform(
                        model,
                        batch,
                        native,
                        transform_function(transforms[spec.label]),
                        spec.route,
                        collect_bridge=False,
                    )
                    nll_rows.append(
                        {
                            "key": sample["key"],
                            "condition": condition,
                            "variant": spec.label,
                            "nll": nll_metrics(model, mapped, batch),
                        }
                    )
                    replay_diagnostics.append(
                        {
                            "key": sample["key"],
                            "condition": condition,
                            "variant": spec.label,
                            "phase": "teacher_forced",
                            **replay,
                        }
                    )
                if args.map:
                    baseline, prefill = generate_baseline_and_capture(
                        model, processor, image, args.max_new_tokens
                    )
                else:
                    baseline = generate_response(
                        model,
                        processor,
                        query="<image>",
                        images=image,
                        conv_mode="plain",
                        temperature=0.0,
                        max_new_tokens=args.max_new_tokens,
                    )
                    prefill = None
                row[f"baseline_{condition}"] = baseline
                for spec in args.map:
                    if prefill is None:
                        raise RuntimeError("mapped generation requires a captured prefill")
                    caption, replay = generate_mapped(
                        model,
                        processor,
                        image,
                        args.max_new_tokens,
                        prefill,
                        transforms[spec.label],
                        spec.route,
                    )
                    row[f"{spec.label}_{condition}"] = caption
                    replay_diagnostics.append(
                        {
                            "key": sample["key"],
                            "condition": condition,
                            "variant": spec.label,
                            "phase": "generation",
                            **replay,
                        }
                    )
            rows.append(row)
            print(
                f"[{index + 1:02d}/{len(samples)}] {sample['key']} "
                + " | ".join(f"{label}={row[f'{label}_correct'][:100]!r}" for label in labels),
                flush=True,
            )
        metrics = summarize(rows, labels)
        nll_summary = summarize_nll(nll_rows)
        result = {
            "checkpoint": str(args.checkpoint.resolve()),
            "model_info": model_info,
            "map_specs": [
                {"label": spec.label, "path": str(spec.path.resolve()), "route": spec.route}
                for spec in args.map
            ],
            "metrics": metrics,
            "nll_summary": nll_summary,
            "nll_rows": nll_rows,
            "replay_diagnostics": replay_diagnostics,
            "rows": rows,
            "max_cuda_memory_gb": torch.cuda.max_memory_allocated() / 2**30,
        }
        (args.output_dir / "results.json").write_text(
            json.dumps(result, indent=2, ensure_ascii=False) + "\n"
        )
        write_html(rows, labels, metrics, nll_summary, args.output_dir / "index.html")
        print(json.dumps(metrics, indent=2), flush=True)
        print(json.dumps(nll_summary, indent=2), flush=True)
        print(f"results={args.output_dir / 'results.json'}", flush=True)
        print(f"report={args.output_dir / 'index.html'}", flush=True)
    finally:
        del model, processor
        gc.collect()
        torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
