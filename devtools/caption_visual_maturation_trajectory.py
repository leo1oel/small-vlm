"""Measure visual-writer maturation inside an integrated caption sequence.

At every shared-decoder boundary, apply the checkpoint's one frozen Stage-1
RMSNorm + SigLIP2 projection to image rows and compare them with the exact
continued-distillation teacher target.  The readout, target, multimodal splice,
and fixed caption samples are unchanged across depth; no layerwise probe is fit.

This diagnostic complements caption_layerwise_handoff.py: handoff measures how
long the suffix can read image rows, while this script measures whether those
rows continue to become more SigLIP2-aligned after the native reader plateaus.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F
from attention_bridge_common import prepare_backbone_batch
from caption_cross_model_intervention import reference_inputs, run_backbone
from PIL import Image
from torch import Tensor

from vlm.inference.eval import _data_args_from_config, load_model, prepare_media_inputs
from vlm.models.visual_distill import siglip2_distill_loss_sums
from vlm.utils import conversation as conversation_lib
from vlm.vlm import attach_continued_distill_teacher


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--eval-set-dir", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--max-samples", type=int, default=12)
    parser.add_argument("--max-target-tokens", type=int, default=64)
    parser.add_argument("--bootstrap-resamples", type=int, default=20_000)
    parser.add_argument("--bootstrap-seed", type=int, default=20260821)
    return parser.parse_args()


def bootstrap(values: list[float], resamples: int, seed: int) -> dict[str, float | int]:
    array = np.asarray(values, dtype=np.float64)
    generator = np.random.default_rng(seed)
    indices = generator.integers(0, len(array), size=(resamples, len(array)))
    distribution = array[indices].mean(1)
    return {
        "n": len(array),
        "mean": float(array.mean()),
        "ci_low": float(np.quantile(distribution, 0.025)),
        "ci_high": float(np.quantile(distribution, 0.975)),
    }


def per_image_metrics(prediction: Tensor, target: Tensor) -> dict[str, float]:
    prediction = prediction.float()
    target = target.float()
    prediction_mean = prediction.mean(0, keepdim=True)
    target_mean = target.mean(0, keepdim=True)
    token_cosine = F.cosine_similarity(prediction, target, dim=-1).mean()
    centered_token_cosine = F.cosine_similarity(
        prediction - prediction_mean, target - target_mean, dim=-1
    ).mean()
    error_square = (prediction - target).square().mean()
    target_square = target.square().mean()
    return {
        "token_cosine": float(token_cosine),
        "centered_token_cosine": float(centered_token_cosine),
        "pooled_cosine": float(
            F.cosine_similarity(prediction_mean, target_mean, dim=-1).squeeze(0)
        ),
        "relative_rmse": float(error_square.sqrt() / target_square.sqrt().clamp_min(1.0e-8)),
    }


def teacher_target(model: Any, raw: Tensor, coords: Tensor) -> Tensor:
    projection = model.continued_distill_projection
    max_patches = int(model.config.vision_distill_continue_max_patches)
    count = int(raw.shape[0])
    if raw.shape != (count, 768) or coords.shape != (count, 2):
        raise ValueError("expected raw NaFlex patches (N,768) and XY coordinates (N,2)")
    if count <= 0 or count > max_patches:
        raise ValueError(f"invalid patch count {count}; configured maximum is {max_patches}")
    height = int(coords[:, 1].max().item()) + 1
    width = int(coords[:, 0].max().item()) + 1
    if height * width != count:
        raise ValueError("teacher target requires a dense NaFlex patch grid")

    device = projection.weight.device
    dtype = projection.weight.dtype
    patches = torch.zeros(1, max_patches, 768, device=device, dtype=dtype)
    mask = torch.zeros(1, max_patches, device=device, dtype=torch.bool)
    shapes = torch.tensor([[height, width]], device=device, dtype=torch.long)
    patches[0, :count] = raw.to(device=device, dtype=dtype).mul(2.0).sub(1.0)
    mask[0, :count] = True
    teacher_box = getattr(model, "_continued_distill_teacher", None)
    if not teacher_box:
        raise RuntimeError("continued-distillation teacher was not attached")
    teacher = teacher_box[0]
    teacher.align_to(device, dtype)
    return teacher.encode_naflex(patches, mask, shapes)[0, :count].detach()


def direct_continued_loss(model: Any, prediction: Tensor, target: Tensor) -> Tensor:
    sums = siglip2_distill_loss_sums(
        prediction.unsqueeze(0),
        target.to(prediction).unsqueeze(0),
        beta=float(model.config.vision_distill_continue_smooth_l1_beta),
        amplitude_loss=str(model.config.vision_distill_continue_amplitude_loss),
    )
    amplitude = sums["amplitude_sum"] / sums["amplitude_count"]
    direction = sums["direction_sum"] / sums["direction_count"]
    return (
        float(model.config.vision_distill_continue_amplitude_weight) * amplitude
        + float(model.config.vision_distill_continue_direction_weight) * direction
    )


def main() -> None:
    args = parse_args()
    if not torch.cuda.is_available():
        raise RuntimeError("caption visual-maturation trajectory requires CUDA")
    if args.output.exists():
        raise FileExistsError(f"refusing to overwrite existing output: {args.output}")
    if min(args.max_samples, args.max_target_tokens, args.bootstrap_resamples) < 1:
        raise ValueError("sample, target-token, and bootstrap counts must be positive")

    manifest_path = args.eval_set_dir / "manifest.json"
    manifest = json.loads(manifest_path.read_text())
    samples = sorted(manifest["samples"], key=lambda item: int(item["display_index"]))[
        : args.max_samples
    ]
    if not samples:
        raise ValueError("the fixed evaluation manifest selected no samples")

    model, processor, _ = load_model(
        str(args.checkpoint), bf16=True, attn_implementation="eager", device="cuda"
    )
    if str(getattr(model.config, "conversation_version", "")) != "plain":
        raise ValueError("visual-maturation diagnostic requires a plain caption checkpoint")
    conversation_lib.default_conversation = conversation_lib.conv_templates["plain"]
    if not bool(getattr(model.config, "vision_distill_continue", False)):
        raise ValueError("checkpoint does not carry the continued-distillation contract")
    attach_continued_distill_teacher(model)
    layers = len(model.model.layers)
    metric_names = (
        "token_cosine",
        "centered_token_cosine",
        "pooled_cosine",
        "relative_rmse",
        "prediction_to_final_cosine",
    )
    by_depth: list[dict[str, list[float]]] = [
        {metric: [] for metric in metric_names} for _ in range(layers + 1)
    ]
    rows: list[dict[str, Any]] = []
    replay_errors: list[float] = []
    final_loss_errors: list[float] = []

    with torch.inference_mode():
        for sample_index, item in enumerate(samples):
            image_path = args.eval_set_dir / item["image"]
            with Image.open(image_path) as source:
                image = source.convert("RGB")
            input_ids, labels = reference_inputs(
                model,
                processor,
                str(item["reference"]),
                args.max_target_tokens,
            )
            data_args = _data_args_from_config(model.config)
            media = prepare_media_inputs(model, processor, [image], [], data_args)
            batch = prepare_backbone_batch(
                model,
                input_ids,
                torch.ones_like(input_ids),
                labels,
                media,
            )
            snapshot = run_backbone(model, batch, capture=True)
            if snapshot.final_hidden is None:
                raise RuntimeError("backbone capture did not return final hidden states")
            if len(snapshot.hidden) != layers:
                raise RuntimeError(
                    f"captured {len(snapshot.hidden)} layer inputs for a {layers}-layer model"
                )
            image_rows = batch.image_block_ids[0] >= 0
            raw = media["images"][0]
            coords = media["image_position_ids"][0]
            count = int(image_rows.sum())
            if count != int(raw.shape[0]):
                raise RuntimeError(
                    f"caption splice kept {count} rows but source image has {raw.shape[0]} patches"
                )
            target = teacher_target(model, raw, coords)
            projection = model.continued_distill_projection
            predictions: list[Tensor] = []
            for depth in range(layers):
                normalized = model.model.norm(snapshot.hidden[depth])
                predictions.append(projection(normalized[0, image_rows]))
            predictions.append(projection(snapshot.final_hidden[0, image_rows]))
            final_prediction = predictions[-1]

            replay_loss, _ = model.compute_continued_distill_loss(
                snapshot.final_hidden,
                batch.image_block_ids,
                media["images"],
                media["image_position_ids"],
            )
            direct_loss = direct_continued_loss(model, final_prediction, target)
            loss_error = float((replay_loss.float() - direct_loss.float()).abs())
            final_loss_errors.append(loss_error)
            if not torch.allclose(replay_loss.float(), direct_loss.float(), atol=1.0e-6, rtol=1.0e-6):
                raise RuntimeError(
                    "final continued-distillation replay failed: "
                    f"native={float(replay_loss):.9g} direct={float(direct_loss):.9g}"
                )

            replay_prediction = projection(snapshot.final_hidden[0, image_rows])
            replay_error = float((final_prediction - replay_prediction).abs().max())
            replay_errors.append(replay_error)
            if replay_error != 0.0:
                raise RuntimeError(f"final image-row projection replay was not exact: {replay_error}")

            for depth, prediction in enumerate(predictions):
                metrics = per_image_metrics(prediction, target)
                metrics["prediction_to_final_cosine"] = float(
                    F.cosine_similarity(prediction.float(), final_prediction.float(), dim=-1).mean()
                )
                for metric, value in metrics.items():
                    by_depth[depth][metric].append(value)
                rows.append(
                    {
                        "key": item["key"],
                        "depth": depth,
                        "state": "caption_splice" if depth == 0 else f"post_block_{depth}",
                        "image_tokens": count,
                        "metrics": metrics,
                    }
                )
            print(
                f"sample {sample_index + 1}/{len(samples)} key={item['key']} patches={count} "
                f"final_replay_loss_error={loss_error:.3g}",
                flush=True,
            )

    trajectory = [
        {
            "depth": depth,
            "state": "caption_splice" if depth == 0 else f"post_block_{depth}",
            "metrics": {
                metric: bootstrap(values, args.bootstrap_resamples, args.bootstrap_seed)
                for metric, values in depth_metrics.items()
            },
        }
        for depth, depth_metrics in enumerate(by_depth)
    ]
    result = {
        "experiment": "integrated_caption_visual_maturation_trajectory",
        "checkpoint": str(args.checkpoint.resolve()),
        "num_samples": len(samples),
        "max_target_tokens": args.max_target_tokens,
        "protocol": {
            "samples": "same fixed keys and reference captions as layerwise handoff",
            "sequence": "actual integrated image/text multimodal splice under teacher forcing",
            "student_states": "caption-splice image rows and post-block image rows 1..28",
            "readout": (
                "one frozen checkpointed final model.norm + continued_distill_projection at every "
                "depth; no fitted layerwise heads"
            ),
            "target": (
                "same frozen SigLIP2 final NaFlex patch target used by continued distillation"
            ),
            "uncertainty": "paired image bootstrap 95% interval; not a seed interval",
            "final_replay": {
                "projection_max_absolute_error": max(replay_errors),
                "continued_loss_max_absolute_error": max(final_loss_errors),
                "allclose": True,
            },
        },
        "trajectory": trajectory,
        "rows": rows,
        "max_cuda_memory_gb": torch.cuda.max_memory_allocated() / 2**30,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    temporary = args.output.with_suffix(args.output.suffix + ".tmp")
    temporary.write_text(json.dumps(result, indent=2) + "\n")
    temporary.replace(args.output)
    print(args.output.resolve())


if __name__ == "__main__":
    main()
