"""Audit where caption-position gradients can still reach image states by depth.

For complete teacher-forced captions, this diagnostic captures every decoder
layer boundary and differentiates logarithmic target-position bins with respect
to the image rows at each boundary.  Correct and deterministic shuffled images
share the exact same geometry, mask, positions, caption, and weights.  No model
state is updated.
"""

from __future__ import annotations

import argparse
import gc
import json
import math
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F
from attention_bridge_common import PreparedBackboneBatch, prepare_backbone_batch
from caption_gradient_geometry import reference_inputs, run_backbone
from PIL import Image
from torch import Tensor

from vlm.inference.eval import load_model, prepare_media_inputs
from vlm.utils import conversation as conversation_lib

OBJECTIVES = (
    "first1",
    "tokens_2_8",
    "first8",
    "tokens_9_32",
    "tokens_33_128",
    "tokens_129_plus",
    "full",
)
PARTITION_OBJECTIVES = (
    "first1",
    "tokens_2_8",
    "tokens_9_32",
    "tokens_33_128",
    "tokens_129_plus",
)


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


def position_losses(
    model: Any, hidden: Tensor, labels: Tensor
) -> tuple[dict[str, Tensor], dict[str, int]]:
    """Return disjoint position-bin means plus the exact full-caption mean."""
    ignore_index = int(getattr(model.config, "ignore_index", -100))
    targets = labels[:, 1:]
    predictors = hidden[:, :-1]
    positions = targets.ne(ignore_index).nonzero(as_tuple=False)
    selected_hidden = predictors[positions[:, 0], positions[:, 1]]
    selected_targets = targets[positions[:, 0], positions[:, 1]]
    token_losses = F.cross_entropy(
        model.lm_head(selected_hidden).float(), selected_targets, reduction="none"
    )
    target_count = int(token_losses.numel())
    if target_count <= 128:
        raise ValueError("position-depth audit requires more than 128 supervised targets")
    slices = {
        "first1": slice(0, 1),
        "tokens_2_8": slice(1, 8),
        "first8": slice(0, 8),
        "tokens_9_32": slice(8, 32),
        "tokens_33_128": slice(32, 128),
        "tokens_129_plus": slice(128, target_count),
        "full": slice(0, target_count),
    }
    losses = {name: token_losses[index].mean() for name, index in slices.items()}
    counts = {
        name: int(token_losses[index].numel()) for name, index in slices.items()
    }
    weighted = sum(
        losses[name] * (counts[name] / target_count) for name in PARTITION_OBJECTIVES
    )
    if not torch.allclose(losses["full"], weighted, atol=2e-6, rtol=2e-6):
        raise RuntimeError("position bins do not reconstruct full-caption CE")
    return losses, counts


def run_with_boundaries(
    model: Any, batch: PreparedBackboneBatch
) -> tuple[Tensor, dict[int, Tensor]]:
    """Run the exact checkpoint path while retaining all post-block states."""
    boundaries: dict[int, Tensor] = {0: batch.inputs_embeds}
    handles = []

    def capture(depth: int):
        def hook(_module: Any, _args: Any, output: Any) -> None:
            boundaries[depth] = output[0] if isinstance(output, tuple) else output

        return hook

    for depth, layer in enumerate(model.model.layers, start=1):
        handles.append(layer.register_forward_hook(capture(depth)))
    try:
        hidden = run_backbone(model, batch)
    finally:
        for handle in handles:
            handle.remove()
    expected = list(range(len(model.model.layers) + 1))
    if sorted(boundaries) != expected:
        raise RuntimeError(f"missing decoder boundaries: got {sorted(boundaries)}, expected {expected}")
    return hidden, boundaries


def condition_depth_gradients(
    model: Any,
    processor: Any,
    image: Image.Image,
    reference: str,
) -> dict[str, Any]:
    input_ids, labels, data_args = reference_inputs(model, processor, reference)
    media = prepare_media_inputs(model, processor, [image], [], data_args)
    batch = prepare_backbone_batch(
        model,
        input_ids,
        torch.ones_like(input_ids),
        labels,
        media,
    )
    hidden, boundaries = run_with_boundaries(model, batch)
    if batch.labels is None:
        raise RuntimeError("multimodal splice dropped caption labels")
    losses, counts = position_losses(model, hidden, batch.labels)
    image_mask = batch.image_mask.bool()
    text_mask = batch.attention_mask.bool() & ~image_mask
    target_positions = batch.labels[:, 1:].ne(
        int(getattr(model.config, "ignore_index", -100))
    ).nonzero(as_tuple=False)
    predictor_is_image = image_mask[target_positions[:, 0], target_positions[:, 1]]
    if not bool(predictor_is_image[0]) or bool(torch.any(predictor_is_image[1:8])):
        raise RuntimeError(
            "plain-caption protocol changed: expected target 1 to use an image-row "
            "predictor and targets 2-8 to use text-row predictors"
        )
    ordered_depths = sorted(boundaries)
    image_gradients: dict[str, dict[int, Tensor]] = {}
    rows: dict[str, dict[int, dict[str, float | int]]] = {}
    for objective_index, objective in enumerate(OBJECTIVES):
        gradients = torch.autograd.grad(
            losses[objective],
            [boundaries[depth] for depth in ordered_depths],
            retain_graph=objective_index + 1 < len(OBJECTIVES),
            allow_unused=False,
        )
        image_gradients[objective] = {}
        rows[objective] = {}
        for depth, gradient in zip(ordered_depths, gradients, strict=True):
            image_gradient = gradient[image_mask].detach().float().cpu()
            text_gradient = gradient[text_mask].detach().float()
            image_sq = float(torch.sum(image_gradient * image_gradient))
            text_sq = float(torch.sum(text_gradient * text_gradient))
            image_numel = int(image_gradient.numel())
            text_numel = int(text_gradient.numel())
            image_rms = math.sqrt(max(0.0, image_sq) / image_numel)
            text_rms = math.sqrt(max(0.0, text_sq) / text_numel)
            image_gradients[objective][depth] = image_gradient
            rows[objective][depth] = {
                "image_numel": image_numel,
                "text_numel": text_numel,
                "image_gradient_l2": math.sqrt(max(0.0, image_sq)),
                "image_gradient_rms": image_rms,
                "text_gradient_rms": text_rms,
                "image_to_text_gradient_rms": image_rms / text_rms if text_rms > 0 else 0.0,
            }
    signature = {
        "labels": batch.labels.detach().cpu(),
        "image_mask": image_mask.detach().cpu(),
        "image_position_ids": (
            batch.image_position_ids.detach().cpu()
            if isinstance(batch.image_position_ids, Tensor)
            else batch.image_position_ids
        ),
    }
    result = {
        "losses": {name: float(loss.detach()) for name, loss in losses.items()},
        "target_counts": counts,
        "predictor_protocol": {
            "target_1": "image_row",
            "targets_2_8": "text_rows",
        },
        "depth_rows": rows,
        "image_gradients": image_gradients,
        "signature": signature,
    }
    del hidden, boundaries, losses, batch, media, input_ids, labels
    return result


def assert_same_geometry(correct: dict[str, Any], shuffled: dict[str, Any]) -> None:
    def equal(left: Any, right: Any) -> bool:
        if isinstance(left, Tensor) and isinstance(right, Tensor):
            return torch.equal(left, right)
        if isinstance(left, (list, tuple)) and isinstance(right, (list, tuple)):
            return len(left) == len(right) and all(
                equal(left_item, right_item)
                for left_item, right_item in zip(left, right, strict=True)
            )
        return bool(left == right)

    for name in ("labels", "image_mask"):
        if not torch.equal(correct["signature"][name], shuffled["signature"][name]):
            raise RuntimeError(f"correct/shuffled {name} mismatch")
    correct_positions = correct["signature"]["image_position_ids"]
    shuffled_positions = shuffled["signature"]["image_position_ids"]
    if not equal(correct_positions, shuffled_positions):
        raise RuntimeError("correct/shuffled image-position mismatch")
    if correct["target_counts"] != shuffled["target_counts"]:
        raise RuntimeError("correct/shuffled target-count mismatch")


def reduce_conditions(correct: dict[str, Any], shuffled: dict[str, Any]) -> list[dict[str, Any]]:
    """Compute exact correct-vs-shuffled image-state gradient geometry."""
    rows = []
    full_count = correct["target_counts"]["full"]
    for objective in OBJECTIVES:
        for depth in sorted(correct["depth_rows"][objective]):
            correct_gradient = correct["image_gradients"][objective][depth]
            shuffled_gradient = shuffled["image_gradients"][objective][depth]
            if correct_gradient.shape != shuffled_gradient.shape:
                raise RuntimeError(
                    f"image-gradient shape mismatch at {objective} depth {depth}: "
                    f"{correct_gradient.shape} vs {shuffled_gradient.shape}"
                )
            correct_sq = float(torch.sum(correct_gradient * correct_gradient))
            shuffled_sq = float(torch.sum(shuffled_gradient * shuffled_gradient))
            dot = float(torch.sum(correct_gradient * shuffled_gradient))
            difference = correct_gradient - shuffled_gradient
            residual_sq = float(torch.sum(difference * difference))
            numel = int(correct_gradient.numel())
            correct_l2 = math.sqrt(max(0.0, correct_sq))
            denominator = math.sqrt(max(0.0, correct_sq) * max(0.0, shuffled_sq))
            row = {
                "objective": objective,
                "depth": depth,
                "remaining_reader_layers": len(correct["depth_rows"][objective]) - 1 - depth,
                "target_tokens": correct["target_counts"][objective],
                "full_ce_weight": (
                    1.0
                    if objective == "full"
                    else correct["target_counts"][objective] / full_count
                ),
                **correct["depth_rows"][objective][depth],
                "shuffled_image_gradient_rms": math.sqrt(
                    max(0.0, shuffled_sq) / numel
                ),
                "correct_shuffled_image_gradient_cosine": (
                    dot / denominator if denominator > 0 else None
                ),
                "counterfactual_residual_l2": math.sqrt(max(0.0, residual_sq)),
                "counterfactual_residual_rms": math.sqrt(max(0.0, residual_sq) / numel),
                "counterfactual_residual_to_correct_l2": (
                    math.sqrt(max(0.0, residual_sq)) / correct_l2 if correct_l2 > 0 else None
                ),
            }
            rows.append(row)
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
    by_key: dict[tuple[str, int], list[dict[str, Any]]] = defaultdict(list)
    for sample in samples:
        for row in sample["depth_gradients"]:
            by_key[(row["objective"], row["depth"])].append(row)
    metric_names = (
        "image_gradient_rms",
        "text_gradient_rms",
        "image_to_text_gradient_rms",
        "shuffled_image_gradient_rms",
        "correct_shuffled_image_gradient_cosine",
        "counterfactual_residual_rms",
        "counterfactual_residual_to_correct_l2",
    )
    result = []
    for (objective, depth), rows in sorted(
        by_key.items(), key=lambda item: (OBJECTIVES.index(item[0][0]), item[0][1])
    ):
        metrics = {}
        for metric in metric_names:
            values = [float(row[metric]) for row in rows if row[metric] is not None]
            metrics[metric] = bootstrap(values, resamples, seed + depth)
        result.append(
            {
                "objective": objective,
                "depth": depth,
                "remaining_reader_layers": rows[0]["remaining_reader_layers"],
                "target_tokens_mean": float(np.mean([row["target_tokens"] for row in rows])),
                "full_ce_weight_mean": float(np.mean([row["full_ce_weight"] for row in rows])),
                "metrics": metrics,
            }
        )
    return result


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
    model.gradient_checkpointing_disable()
    model.eval()
    for parameter in model.parameters():
        parameter.requires_grad_(True)

    images = []
    for sample in samples:
        with Image.open(eval_set_dir / sample["image"]) as source:
            images.append(source.convert("RGB"))

    sample_rows = []
    for sample_index, (sample, correct_image) in enumerate(zip(samples, images, strict=True)):
        donor = images[(sample_index + 1) % len(images)]
        shuffled_image = donor.resize(correct_image.size, Image.Resampling.BICUBIC)
        correct = condition_depth_gradients(
            model, processor, correct_image, sample["reference"]
        )
        gc.collect()
        torch.cuda.empty_cache()
        shuffled = condition_depth_gradients(
            model, processor, shuffled_image, sample["reference"]
        )
        assert_same_geometry(correct, shuffled)
        depth_rows = reduce_conditions(correct, shuffled)
        sample_rows.append(
            {
                "key": sample["key"],
                "image": sample["image"],
                "shuffled_donor_key": samples[(sample_index + 1) % len(samples)]["key"],
                "shuffled_resize": list(correct_image.size),
                "target_tokens": correct["target_counts"]["full"],
                "predictor_protocol": correct["predictor_protocol"],
                "condition_nll": {
                    condition: result["losses"]
                    for condition, result in (("correct", correct), ("shuffled", shuffled))
                },
                "depth_gradients": depth_rows,
            }
        )
        del correct, shuffled, depth_rows
        gc.collect()
        torch.cuda.empty_cache()
        print(
            f"[{label}] {sample_index + 1:02d}/{len(samples)} {sample['key']} "
            f"targets={sample_rows[-1]['target_tokens']} "
            f"full={sample_rows[-1]['condition_nll']['correct']['full']:.4f}/"
            f"{sample_rows[-1]['condition_nll']['shuffled']['full']:.4f} "
            f"max_mem={torch.cuda.max_memory_allocated() / 2**30:.1f}GiB",
            flush=True,
        )

    result = {
        "label": label,
        "checkpoint": str(checkpoint),
        "model_info": model_info,
        "architecture": (
            "native_integrated"
            if bool(getattr(model.config, "vision_distill_transplant", False))
            else "external_encoder"
        ),
        "num_decoder_layers": len(model.model.layers),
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
    if args.max_samples < 2:
        raise ValueError("max-samples must be at least two for a shuffled-image donor")
    if args.bootstrap_resamples < 1:
        raise ValueError("bootstrap-resamples must be positive")
    labels = [label for label, _ in args.model]
    if len(labels) != len(set(labels)):
        raise ValueError("model labels must be unique")
    manifest_path = args.eval_set_dir / "manifest.json"
    manifest = json.loads(manifest_path.read_text())
    samples = manifest["samples"][: args.max_samples]
    if len(samples) < 2:
        raise ValueError("evaluation manifest must provide at least two samples")
    payload = {
        "schema_version": 1,
        "diagnostic": "caption-position by decoder-depth image-state gradient geometry",
        "data_contract": {
            "manifest": str(manifest_path.resolve()),
            "dataset": manifest.get("dataset"),
            "selection_kind": manifest.get("selection_kind"),
            "num_samples": len(samples),
            "caption": "complete GPT reference; unchanged teacher forcing",
            "shuffled_control": (
                "next fixed-set image resized to the correct image dimensions; exact same "
                "splice length, mask, image positions, labels, and weights asserted"
            ),
            "updates": "none",
        },
        "position_bins": {
            "first1": (
                "first supervised target; under the plain template it is predicted directly "
                "from the final image-row position"
            ),
            "tokens_2_8": "supervised targets 2-8; first positions requiring text-query reads",
            "first8": "supervised targets 1-8",
            "tokens_9_32": "supervised targets 9-32",
            "tokens_33_128": "supervised targets 33-128",
            "tokens_129_plus": "all supervised targets from 129 onward",
            "full": "all supervised targets",
        },
        "depth_convention": (
            "depth 0 is the spliced decoder input; depth k is post decoder block k; "
            "gradient at depth k measures all downstream reads in blocks k+1..final"
        ),
        "metrics": {
            "image_gradient_rms": "RMS of correct-image d(position-bin mean CE)/d(image rows)",
            "text_gradient_rms": "RMS of correct-image d(position-bin mean CE)/d(text rows)",
            "counterfactual_residual_rms": (
                "RMS of correct-image image-row gradient minus shuffled-image image-row gradient"
            ),
            "counterfactual_residual_to_correct_l2": (
                "||g_image(correct)-g_image(shuffled)|| / ||g_image(correct)||"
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
