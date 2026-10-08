"""Compare image-specific caption gradients in external and native ARM-C VLMs.

For the same complete teacher-forced caption, this diagnostic computes
parameter gradients under the correct image, a deterministic shuffled image,
and a same-size gray image.  It reports whether the correct-image gradient is
distinct from the image-ablated controls, rather than inferring visual use from
loss, attention mass, or nonzero gradients alone.  No model state is updated.
"""

from __future__ import annotations

import argparse
import gc
import json
import math
import re
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np
import torch
from attention_bridge_common import prepare_backbone_batch
from caption_gradient_geometry import caption_losses, reference_inputs, run_backbone
from PIL import Image
from torch import Tensor

from vlm.inference.eval import load_model, prepare_media_inputs
from vlm.utils import conversation as conversation_lib

CONDITIONS = ("correct", "shuffled", "blank")
OBJECTIVES = ("first8", "full")
CONTROLS = ("shuffled", "blank")
LAYER_PATTERN = re.compile(r"(?:^|\.)layers\.(\d+)\.")


def parse_model(value: str) -> tuple[str, Path]:
    try:
        label, raw_path = value.split("=", 1)
    except ValueError as error:
        raise argparse.ArgumentTypeError("model must be LABEL=/path/to/checkpoint") from error
    checkpoint = Path(raw_path).expanduser().resolve()
    if not label or not checkpoint.is_dir():
        raise argparse.ArgumentTypeError(f"invalid model specification: {value}")
    return label, checkpoint


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=parse_model, action="append", required=True)
    parser.add_argument("--eval-set-dir", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--max-samples", type=int, default=12)
    parser.add_argument("--bootstrap-resamples", type=int, default=20_000)
    parser.add_argument("--bootstrap-seed", type=int, default=20260821)
    return parser.parse_args()


def parameter_group(name: str) -> tuple[str, int | None]:
    """Return a comparable optimization pathway and one-based layer index."""
    match = LAYER_PATTERN.search(name)
    layer = int(match.group(1)) + 1 if match else None
    if "vision_model" in name:
        return "external_vision_encoder", layer
    if "connector" in name:
        return "connector", layer
    if "embed_tokens" in name or name.startswith("lm_head"):
        return "token_embedding_and_head", layer
    if ".self_attn." in name:
        return "reader_attention", layer
    if ".mlp_visual." in name:
        return "visual_ffn", layer
    if ".norm_visual." in name:
        return "visual_norm", layer
    if ".mlp." in name:
        return "text_ffn", layer
    if "layernorm" in name or name.startswith("model.norm"):
        return "text_norm", layer
    return "other", layer


def condition_gradients(
    model: Any,
    processor: Any,
    image: Image.Image,
    reference: str,
    parameters: list[tuple[str, Tensor]],
) -> tuple[dict[str, float | int], dict[str, tuple[Tensor | None, ...]]]:
    input_ids, labels, data_args = reference_inputs(model, processor, reference)
    media = prepare_media_inputs(model, processor, [image], [], data_args)
    batch = prepare_backbone_batch(
        model,
        input_ids,
        torch.ones_like(input_ids),
        labels,
        media,
    )
    hidden = run_backbone(model, batch)
    if batch.labels is None:
        raise RuntimeError("multimodal splice dropped caption labels")
    losses, target_count = caption_losses(model, hidden, batch.labels)
    gradients = {}
    for index, objective in enumerate(OBJECTIVES):
        gradients[objective] = torch.autograd.grad(
            losses[objective],
            [parameter for _, parameter in parameters],
            retain_graph=index + 1 < len(OBJECTIVES),
            allow_unused=True,
        )
    metrics: dict[str, float | int] = {
        "target_tokens": target_count,
        "first8_full_ce_weight": min(8, target_count) / target_count,
        **{f"nll_{objective}": float(losses[objective].detach()) for objective in OBJECTIVES},
    }
    del hidden, losses, batch, media, input_ids, labels
    return metrics, gradients


def reduce_gradients(
    parameters: list[tuple[str, Tensor]],
    gradients: dict[str, dict[str, tuple[Tensor | None, ...]]],
) -> list[dict[str, Any]]:
    """Reduce exact parameter gradients to group/layer counterfactual geometry."""

    def accumulator() -> dict[str, Any]:
        return {
            "numel": 0,
            "parameter_tensors": 0,
            "sq": defaultdict(float),
            "dot": defaultdict(float),
            "diff_sq": defaultdict(float),
        }

    totals: dict[tuple[str, int | None], dict[str, Any]] = defaultdict(accumulator)
    for parameter_index, (name, parameter) in enumerate(parameters):
        group, layer = parameter_group(name)
        local = accumulator()
        local["numel"] = int(parameter.numel())
        local["parameter_tensors"] = 1
        values: dict[tuple[str, str], Tensor | None] = {}
        for objective in OBJECTIVES:
            for condition in CONDITIONS:
                gradient = gradients[condition][objective][parameter_index]
                value = gradient.detach().float() if gradient is not None else None
                values[(objective, condition)] = value
                if value is not None:
                    local["sq"][(objective, condition)] = float(torch.sum(value * value))
            correct = values[(objective, "correct")]
            for control in CONTROLS:
                controlled = values[(objective, control)]
                if correct is not None and controlled is not None:
                    local["dot"][(objective, control)] = float(torch.sum(correct * controlled))
                    difference = correct - controlled
                    local["diff_sq"][(objective, control)] = float(
                        torch.sum(difference * difference)
                    )
                elif correct is not None:
                    local["diff_sq"][(objective, control)] = local["sq"][(objective, "correct")]
                elif controlled is not None:
                    local["diff_sq"][(objective, control)] = local["sq"][(objective, control)]

        keys = {("all", None), (group, None)}
        if layer is not None and group in {
            "external_vision_encoder",
            "reader_attention",
            "visual_ffn",
            "visual_norm",
            "text_ffn",
            "text_norm",
        }:
            keys.add((group, layer))
        for key in keys:
            target = totals[key]
            target["numel"] += local["numel"]
            target["parameter_tensors"] += 1
            for metric in ("sq", "dot", "diff_sq"):
                for metric_key, value in local[metric].items():
                    target[metric][metric_key] += value

    rows = []
    for (group, layer), values in sorted(
        totals.items(), key=lambda item: (item[0][0], item[0][1] or 0)
    ):
        objectives = {}
        for objective in OBJECTIVES:
            conditions = {}
            for condition in CONDITIONS:
                sq = values["sq"][(objective, condition)]
                conditions[condition] = {
                    "l2": math.sqrt(max(0.0, sq)),
                    "rms": math.sqrt(max(0.0, sq) / values["numel"]),
                }
            comparisons = {}
            correct_sq = values["sq"][(objective, "correct")]
            for control in CONTROLS:
                control_sq = values["sq"][(objective, control)]
                denominator = math.sqrt(max(0.0, correct_sq) * max(0.0, control_sq))
                correct_l2 = math.sqrt(max(0.0, correct_sq))
                comparisons[control] = {
                    "dot": values["dot"][(objective, control)],
                    "cosine": (
                        values["dot"][(objective, control)] / denominator
                        if denominator > 0
                        else None
                    ),
                    "control_to_correct_l2": (
                        math.sqrt(max(0.0, control_sq)) / correct_l2 if correct_l2 > 0 else None
                    ),
                    "counterfactual_residual_l2": math.sqrt(
                        max(0.0, values["diff_sq"][(objective, control)])
                    ),
                    "counterfactual_residual_to_correct_l2": (
                        math.sqrt(max(0.0, values["diff_sq"][(objective, control)])) / correct_l2
                        if correct_l2 > 0
                        else None
                    ),
                }
            objectives[objective] = {"conditions": conditions, "comparisons": comparisons}
        rows.append(
            {
                "group": group,
                "layer": layer,
                "numel": values["numel"],
                "parameter_tensors": values["parameter_tensors"],
                "objectives": objectives,
            }
        )
    return rows


def bootstrap(values: list[float], resamples: int, seed: int) -> dict[str, float | int | None]:
    if not values:
        return {"n": 0, "mean": None, "ci_low": None, "ci_high": None}
    array = np.asarray(values, dtype=np.float64)
    rng = np.random.default_rng(seed)
    indices = rng.integers(0, len(array), size=(resamples, len(array)))
    distribution = array[indices].mean(axis=1)
    return {
        "n": len(values),
        "mean": float(array.mean()),
        "ci_low": float(np.quantile(distribution, 0.025)),
        "ci_high": float(np.quantile(distribution, 0.975)),
    }


def aggregate_samples(
    samples: list[dict[str, Any]], resamples: int, seed: int
) -> list[dict[str, Any]]:
    by_key: dict[tuple[str, int | None], list[dict[str, Any]]] = defaultdict(list)
    for sample in samples:
        for row in sample["gradients"]:
            by_key[(row["group"], row["layer"])].append(row)
    aggregate = []
    for (group, layer), rows in sorted(
        by_key.items(), key=lambda item: (item[0][0], item[0][1] or 0)
    ):
        objectives = {}
        for objective in OBJECTIVES:
            conditions = {
                condition: {
                    metric: bootstrap(
                        [
                            row["objectives"][objective]["conditions"][condition][metric]
                            for row in rows
                        ],
                        resamples,
                        seed,
                    )
                    for metric in ("l2", "rms")
                }
                for condition in CONDITIONS
            }
            comparisons = {}
            for control in CONTROLS:
                comparisons[control] = {}
                for metric in (
                    "cosine",
                    "control_to_correct_l2",
                    "counterfactual_residual_l2",
                    "counterfactual_residual_to_correct_l2",
                ):
                    comparisons[control][metric] = bootstrap(
                        [
                            row["objectives"][objective]["comparisons"][control][metric]
                            for row in rows
                            if row["objectives"][objective]["comparisons"][control][metric]
                            is not None
                        ],
                        resamples,
                        seed,
                    )
            objectives[objective] = {"conditions": conditions, "comparisons": comparisons}
        aggregate.append(
            {
                "group": group,
                "layer": layer,
                "numel": rows[0]["numel"],
                "objectives": objectives,
            }
        )
    return aggregate


def evaluate_model(
    label: str,
    checkpoint: Path,
    eval_set_dir: Path,
    samples: list[dict[str, Any]],
    resamples: int,
    seed: int,
) -> dict[str, Any]:
    torch.cuda.reset_peak_memory_stats()
    model, processor, model_info = load_model(str(checkpoint), bf16=True)
    if str(getattr(model.config, "conversation_version", "")) != "plain":
        raise ValueError(f"{checkpoint} is not a plain caption checkpoint")
    conversation_lib.default_conversation = conversation_lib.conv_templates["plain"]
    model.config.loss_chunk_size = 0
    model.eval()
    parameters = []
    for name, parameter in model.named_parameters():
        parameter.requires_grad_(True)
        parameters.append((name, parameter))

    pil_images = []
    for sample in samples:
        with Image.open(eval_set_dir / sample["image"]) as source:
            pil_images.append(source.convert("RGB"))

    sample_rows = []
    for sample_index, (sample, correct) in enumerate(zip(samples, pil_images, strict=True)):
        conditions = {
            "correct": correct,
            "shuffled": pil_images[(sample_index + 1) % len(pil_images)],
            "blank": Image.new("RGB", correct.size, color=(127, 127, 127)),
        }
        condition_metrics = {}
        gradients = {}
        for condition, image in conditions.items():
            condition_metrics[condition], gradients[condition] = condition_gradients(
                model,
                processor,
                image,
                sample["reference"],
                parameters,
            )
            gc.collect()
            torch.cuda.empty_cache()
        rows = reduce_gradients(parameters, gradients)
        sample_rows.append(
            {
                "key": sample["key"],
                "image": sample["image"],
                "shuffled_donor_key": samples[(sample_index + 1) % len(samples)]["key"],
                "conditions": condition_metrics,
                "gradients": rows,
            }
        )
        del gradients
        gc.collect()
        torch.cuda.empty_cache()
        print(
            f"[{label}] {sample_index + 1:02d}/{len(samples)} {sample['key']} "
            f"full={condition_metrics['correct']['nll_full']:.4f}/"
            f"{condition_metrics['shuffled']['nll_full']:.4f}/"
            f"{condition_metrics['blank']['nll_full']:.4f} "
            f"max_mem={torch.cuda.max_memory_allocated() / 2**30:.1f}GiB",
            flush=True,
        )

    result = {
        "label": label,
        "checkpoint": str(checkpoint),
        "model_info": model_info,
        "parameter_count": sum(parameter.numel() for _, parameter in parameters),
        "architecture": (
            "native_integrated"
            if bool(getattr(model.config, "vision_distill_transplant", False))
            else "external_encoder"
        ),
        "samples": sample_rows,
        "aggregate": aggregate_samples(sample_rows, resamples, seed),
        "max_cuda_memory_gb": torch.cuda.max_memory_allocated() / 2**30,
    }
    del model, processor
    gc.collect()
    torch.cuda.empty_cache()
    return result


def main() -> None:
    args = parse_args()
    if args.max_samples < 1 or args.bootstrap_resamples < 1:
        raise ValueError("sample and bootstrap counts must be positive")
    labels = [label for label, _ in args.model]
    if len(labels) != len(set(labels)):
        raise ValueError("model labels must be unique")
    manifest_path = args.eval_set_dir / "manifest.json"
    manifest = json.loads(manifest_path.read_text())
    samples = manifest["samples"][: args.max_samples]
    payload = {
        "schema_version": 1,
        "diagnostic": "same-caption correct/shuffled/blank parameter-gradient geometry",
        "data_contract": {
            "manifest": str(manifest_path.resolve()),
            "dataset": manifest.get("dataset"),
            "selection_kind": manifest.get("selection_kind"),
            "num_samples": len(samples),
            "caption": "complete GPT reference; unchanged teacher forcing",
            "controls": "next fixed-set image and same-size RGB(127,127,127) image",
            "updates": "none",
        },
        "metrics": {
            "cosine": "same-sample correct/control parameter-gradient cosine",
            "counterfactual_residual": "Euclidean norm of g_correct - g_control",
            "counterfactual_residual_to_correct_l2": (
                "||g_correct - g_control|| / ||g_correct||; zero means a fully "
                "image-agnostic optimization direction"
            ),
            "uncertainty": "paired image bootstrap 95% interval; not a seed interval",
        },
        "models": {},
    }
    for label, checkpoint in args.model:
        payload["models"][label] = evaluate_model(
            label,
            checkpoint,
            args.eval_set_dir,
            samples,
            args.bootstrap_resamples,
            args.bootstrap_seed,
        )
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(payload, indent=2) + "\n")
    print(args.output.resolve())


if __name__ == "__main__":
    main()
