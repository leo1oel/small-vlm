"""Compare standalone and integrated ARM-C internal visual feature spaces.

The successful external-encoder caption model and the weaker integrated model
start from the same Stage-1 ARM-C checkpoint.  This frozen audit follows the
same ImageNet images through three visual trajectories:

* the original Stage-1 ARM-C checkpoint;
* the ARM-C tower after external-encoder caption fine-tuning; and
* the image rows inside the integrated caption model.

Every post-block state is decoded through that checkpoint's own final RMSNorm.
The audit compares image-pooled structure and within-image-centered patch
structure using linear CKA, spectra, and held-out orthogonal Procrustes maps.
It also compares the external tower's actual projection+connector output with
the integrated model's final image rows.  No model parameter or probe is fit;
the Procrustes maps use disjoint images and are diagnostic only.
"""

from __future__ import annotations

import argparse
import gc
import hashlib
import json
import math
from collections.abc import Iterable
from pathlib import Path
from typing import Any

import torch
import torch.nn.functional as F
from attention_bridge_common import prepare_backbone_batch
from caption_visual_coordinate_map import run_capture
from imagenet_attention_bridge_probe import FIXED_PREFIX
from vision_distill_geometry_analysis import ImageNetValDataset
from visual_ffn_manifold_analysis import spectrum_metrics

from vlm.data.dataset import tokenizer_multimodal_token
from vlm.inference.eval import _data_args_from_config, load_model
from vlm.models.image_processing_raw import prepare_siglip2_naflex_batch
from vlm.models.vision_distill_student import ArmCVisionEncoder

NUM_LAYERS = 28
SELECTED_LAYERS = (1, 8, 15, 22, 28)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage1-checkpoint", type=Path, required=True)
    parser.add_argument("--external-checkpoint", type=Path, required=True)
    parser.add_argument("--integrated-checkpoint", type=Path, required=True)
    parser.add_argument("--imagenet-root", type=Path, default=Path("/gpfs/datasets/imagenet"))
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--num-images", type=int, default=1536)
    parser.add_argument("--fit-images", type=int, default=1280)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--samples-per-image", type=int, default=4)
    return parser.parse_args()


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(8 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def masked_mean(value: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    weight = mask[..., None].to(value.dtype)
    return (value * weight).sum(1) / weight.sum(1).clamp_min(1)


def quantile_indices(mask: torch.Tensor, count: int) -> torch.Tensor:
    valid = mask.sum(1)
    fractions = torch.linspace(
        1 / (count + 1), count / (count + 1), count, device=mask.device
    )
    return ((valid[:, None] - 1) * fractions).round().long()


class FeatureAccumulator:
    def __init__(self, samples_per_image: int) -> None:
        self.samples_per_image = samples_per_image
        self.pooled: list[list[torch.Tensor]] = [[] for _ in range(NUM_LAYERS)]
        self.centered_patch: list[list[torch.Tensor]] = [[] for _ in range(NUM_LAYERS)]
        self.raw_rms: list[list[torch.Tensor]] = [[] for _ in range(NUM_LAYERS)]
        self.common_mode_fraction: list[list[torch.Tensor]] = [
            [] for _ in range(NUM_LAYERS)
        ]

    def add(
        self,
        normalized_states: Iterable[torch.Tensor],
        raw_states: Iterable[torch.Tensor],
        valid: torch.Tensor,
    ) -> None:
        normalized_states = tuple(normalized_states)
        raw_states = tuple(raw_states)
        if len(normalized_states) != NUM_LAYERS or len(raw_states) != NUM_LAYERS:
            raise ValueError("feature capture must contain all 28 post-block states")
        indices = quantile_indices(valid, self.samples_per_image)
        batch = torch.arange(valid.shape[0], device=valid.device)[:, None]
        valid_count = valid.sum(1).to(torch.float32)
        for layer, (normalized, raw) in enumerate(
            zip(normalized_states, raw_states, strict=True)
        ):
            if normalized.shape[:2] != valid.shape or raw.shape != normalized.shape:
                raise ValueError(f"layer {layer + 1} state geometry does not match the mask")
            pooled = masked_mean(normalized, valid).float()
            selected = normalized[batch, indices].float()
            centered = selected - pooled[:, None]
            raw_power = (raw.float().square().mean(-1) * valid).sum(1) / valid_count
            normalized_power = (
                normalized.float().square().mean(-1) * valid
            ).sum(1) / valid_count
            pooled_power = pooled.square().mean(-1)
            self.pooled[layer].append(pooled.to(dtype=torch.float16, device="cpu"))
            self.centered_patch[layer].append(
                centered.flatten(0, 1).to(dtype=torch.float16, device="cpu")
            )
            self.raw_rms[layer].append(raw_power.sqrt().cpu())
            self.common_mode_fraction[layer].append(
                (pooled_power / normalized_power.clamp_min(1.0e-12)).cpu()
            )

    def finish(self) -> dict[str, Any]:
        return {
            "pooled": torch.stack([torch.cat(parts) for parts in self.pooled]),
            "centered_patch": torch.stack(
                [torch.cat(parts) for parts in self.centered_patch]
            ),
            "layer_statistics": [
                {
                    "layer": layer + 1,
                    "raw_rms": float(torch.cat(self.raw_rms[layer]).mean()),
                    "common_mode_fraction": float(
                        torch.cat(self.common_mode_fraction[layer]).mean()
                    ),
                }
                for layer in range(NUM_LAYERS)
            ],
        }


def add_single_state(
    storage: dict[str, list[torch.Tensor]],
    state: torch.Tensor,
    valid: torch.Tensor,
    samples_per_image: int,
) -> None:
    pooled = masked_mean(state, valid).float()
    indices = quantile_indices(valid, samples_per_image)
    batch = torch.arange(valid.shape[0], device=valid.device)[:, None]
    centered = state[batch, indices].float() - pooled[:, None]
    storage["pooled"].append(pooled.to(dtype=torch.float16, device="cpu"))
    storage["centered_patch"].append(
        centered.flatten(0, 1).to(dtype=torch.float16, device="cpu")
    )


def image_loader(args: argparse.Namespace):
    from torch.utils.data import DataLoader

    dataset = ImageNetValDataset(args.imagenet_root, args.num_images)
    return DataLoader(
        dataset,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.workers,
        pin_memory=True,
        persistent_workers=args.workers > 0,
    )


def shared_batch(images: torch.Tensor, device: torch.device) -> dict[str, torch.Tensor]:
    prepared = prepare_siglip2_naflex_batch(
        images.mul(255).round().to(torch.uint8), max_num_patches=256
    )
    return {name: value.to(device, non_blocking=True) for name, value in prepared.items()}


def capture_student(
    label: str,
    student: Any,
    args: argparse.Namespace,
    *,
    connector: torch.nn.Module | None = None,
) -> tuple[dict[str, Any], dict[str, torch.Tensor] | None]:
    device = next(student.parameters()).device
    accumulator = FeatureAccumulator(args.samples_per_image)
    interface_parts = {"pooled": [], "centered_patch": []}
    with torch.inference_mode():
        for batch_index, images in enumerate(image_loader(args)):
            shared = shared_batch(images, device)
            valid = shared["pixel_attention_mask"].bool()
            with torch.autocast("cuda", dtype=torch.bfloat16):
                encoded = student._encode(
                    shared["pixel_patches"],
                    shared["mrope_coords"],
                    valid,
                    return_intermediates=True,
                )
                if not isinstance(encoded, tuple):
                    raise RuntimeError("student did not return intermediate states")
                final, raw_states = encoded
                normalized_states = tuple(
                    final if layer == NUM_LAYERS - 1 else student.model.norm(raw)
                    for layer, raw in enumerate(raw_states)
                )
                if connector is not None:
                    interface = connector(student.distill_projection(final))
                    add_single_state(
                        interface_parts,
                        interface,
                        valid,
                        args.samples_per_image,
                    )
            accumulator.add(normalized_states, raw_states, valid)
            print(
                f"[{label}] batch {batch_index + 1}/{math.ceil(args.num_images / args.batch_size)}",
                flush=True,
            )
    interface = None
    if connector is not None:
        interface = {name: torch.cat(parts) for name, parts in interface_parts.items()}
    return accumulator.finish(), interface


class FinalNormInputCapture:
    def __init__(self, model: Any) -> None:
        self.value: torch.Tensor | None = None
        self.handle = model.model.norm.register_forward_pre_hook(self._hook)

    def _hook(self, _module: Any, args: tuple[Any, ...]) -> None:
        if not args or not isinstance(args[0], torch.Tensor):
            raise RuntimeError("final RMSNorm did not receive hidden states")
        self.value = args[0].detach().clone()

    def close(self) -> None:
        self.handle.remove()


def reshape_image_rows(state: torch.Tensor, image_mask: torch.Tensor) -> torch.Tensor:
    counts = image_mask.sum(1)
    if not bool((counts == counts[0]).all()):
        raise ValueError("fixed ImageNet crop unexpectedly produced unequal image-row counts")
    return state[image_mask].reshape(image_mask.shape[0], int(counts[0]), state.shape[-1])


def capture_integrated(
    model: Any,
    processor: Any,
    args: argparse.Namespace,
) -> dict[str, Any]:
    device = model.device
    data_args = _data_args_from_config(model.config)
    prompt_ids = tokenizer_multimodal_token(
        data_args.image_token + FIXED_PREFIX,
        processor.tokenizer,
        data_args,
        return_tensors="pt",
    ).to(device)
    accumulator = FeatureAccumulator(args.samples_per_image)
    with torch.inference_mode():
        for batch_index, images in enumerate(image_loader(args)):
            shared = shared_batch(images, device)
            valid = shared["pixel_attention_mask"].bool()
            media = {
                "images": [
                    row[mask]
                    for row, mask in zip(shared["pixel_patches"], valid, strict=True)
                ],
                "image_position_ids": [
                    row[mask]
                    for row, mask in zip(shared["image_position_ids"], valid, strict=True)
                ],
            }
            input_ids = prompt_ids.unsqueeze(0).expand(images.shape[0], -1)
            prepared = prepare_backbone_batch(
                model,
                input_ids,
                torch.ones_like(input_ids),
                None,
                media,
            )
            final_input_capture = FinalNormInputCapture(model)
            try:
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    snapshot = run_capture(model, prepared)
            finally:
                final_input_capture.close()
            if snapshot.final_hidden is None or final_input_capture.value is None:
                raise RuntimeError("integrated capture missed the final hidden state")
            raw_full = tuple(snapshot.raw_inputs[layer] for layer in range(1, NUM_LAYERS)) + (
                final_input_capture.value,
            )
            normalized_full = tuple(
                model.model.norm(raw) for raw in raw_full[:-1]
            ) + (snapshot.final_hidden,)
            raw_states = tuple(
                reshape_image_rows(state, prepared.image_mask) for state in raw_full
            )
            normalized_states = tuple(
                reshape_image_rows(state, prepared.image_mask) for state in normalized_full
            )
            dense_valid = torch.ones(
                normalized_states[0].shape[:2], dtype=torch.bool, device=device
            )
            if not bool((valid.sum(1) == dense_valid.shape[1]).all()):
                raise RuntimeError("integrated image-row geometry disagrees with NaFlex geometry")
            accumulator.add(normalized_states, raw_states, dense_valid)
            print(
                "[integrated_caption] batch "
                f"{batch_index + 1}/{math.ceil(args.num_images / args.batch_size)}",
                flush=True,
            )
    return accumulator.finish()


def normalized_gram_stack(features: torch.Tensor, device: torch.device) -> torch.Tensor:
    grams = []
    for layer in range(features.shape[0]):
        value = features[layer].to(device=device, dtype=torch.float32)
        value = value - value.mean(0, keepdim=True)
        gram = value @ value.T
        gram = gram / torch.linalg.vector_norm(gram).clamp_min(1.0e-30)
        grams.append(gram.flatten().to(torch.bfloat16))
    return torch.stack(grams)


def cka_matrix(
    left: torch.Tensor,
    right: torch.Tensor,
    eval_slice: slice,
    device: torch.device,
) -> list[list[float]]:
    left_gram = normalized_gram_stack(left[:, eval_slice], device)
    right_gram = normalized_gram_stack(right[:, eval_slice], device)
    result = (left_gram.float() @ right_gram.float().T).clamp(-1, 1)
    return result.cpu().tolist()


def effective_rank(values: torch.Tensor) -> float:
    probability = values.double().clamp_min(0)
    probability = probability / probability.sum().clamp_min(1.0e-30)
    positive = probability > 0
    return float(torch.exp(-(probability[positive] * probability[positive].log()).sum()))


def retrieval(prediction: torch.Tensor, target: torch.Tensor) -> dict[str, float]:
    similarity = F.normalize(prediction.float(), dim=-1) @ F.normalize(
        target.float(), dim=-1
    ).T
    order = similarity.argsort(dim=1, descending=True)
    expected = torch.arange(similarity.shape[0], device=similarity.device)
    ranks = (order == expected[:, None]).nonzero(as_tuple=False)[:, 1] + 1
    return {
        "recall_at_1": float((ranks <= 1).float().mean()),
        "recall_at_5": float((ranks <= 5).float().mean()),
        "median_rank": float(ranks.float().median()),
    }


def procrustes(
    source: torch.Tensor,
    target: torch.Tensor,
    fit_rows: int,
    device: torch.device,
) -> dict[str, Any]:
    source = source.to(device=device, dtype=torch.float32)
    target = target.to(device=device, dtype=torch.float32)
    fit_source, eval_source = source[:fit_rows], source[fit_rows:]
    fit_target, eval_target = target[:fit_rows], target[fit_rows:]
    source_mean = fit_source.mean(0, keepdim=True)
    target_mean = fit_target.mean(0, keepdim=True)
    cross = (fit_source - source_mean).T @ (fit_target - target_mean)
    u, singular_values, vh = torch.linalg.svd(cross, full_matrices=False)
    rotation = u @ vh
    mapped = (eval_source - source_mean) @ rotation + target_mean
    direct_cosine = F.cosine_similarity(eval_source, eval_target, dim=-1)
    mapped_cosine = F.cosine_similarity(mapped, eval_target, dim=-1)
    return {
        "fit_rows": fit_rows,
        "eval_rows": int(eval_source.shape[0]),
        "cross_covariance_effective_rank": effective_rank(singular_values),
        "direct_mean_row_cosine": float(direct_cosine.mean()),
        "mapped_mean_row_cosine": float(mapped_cosine.mean()),
        "mapped_normalized_mse": float(
            (mapped - eval_target).square().sum()
            / eval_target.square().sum().clamp_min(1.0e-30)
        ),
        "direct_retrieval": retrieval(eval_source, eval_target),
        "mapped_retrieval": retrieval(mapped, eval_target),
    }


def selected_spectra(
    features: dict[str, Any], device: torch.device
) -> dict[str, list[dict[str, Any]]]:
    result: dict[str, list[dict[str, Any]]] = {}
    for space in ("pooled", "centered_patch"):
        result[space] = []
        for layer in SELECTED_LAYERS:
            result[space].append(
                {
                    "layer": layer,
                    **spectrum_metrics(features[space][layer - 1], device),
                }
            )
    return result


def within_model_cka(
    features: dict[str, Any], args: argparse.Namespace, device: torch.device
) -> dict[str, list[list[float]]]:
    return {
        "pooled": cka_matrix(
            features["pooled"],
            features["pooled"],
            slice(args.fit_images, args.num_images),
            device,
        ),
        "centered_patch": cka_matrix(
            features["centered_patch"],
            features["centered_patch"],
            slice(
                args.fit_images * args.samples_per_image,
                args.num_images * args.samples_per_image,
            ),
            device,
        ),
    }


def paired_analysis(
    source: dict[str, Any],
    target: dict[str, Any],
    args: argparse.Namespace,
    device: torch.device,
) -> dict[str, Any]:
    eval_slice = slice(args.fit_images, args.num_images)
    result = {
        "pooled_cka": cka_matrix(source["pooled"], target["pooled"], eval_slice, device),
        "centered_patch_cka": cka_matrix(
            source["centered_patch"],
            target["centered_patch"],
            slice(
                args.fit_images * args.samples_per_image,
                args.num_images * args.samples_per_image,
            ),
            device,
        ),
        "held_out_procrustes": {"pooled": [], "centered_patch": []},
    }
    for layer in SELECTED_LAYERS:
        result["held_out_procrustes"]["pooled"].append(
            {
                "layer": layer,
                **procrustes(
                    source["pooled"][layer - 1],
                    target["pooled"][layer - 1],
                    args.fit_images,
                    device,
                ),
            }
        )
        result["held_out_procrustes"]["centered_patch"].append(
            {
                "layer": layer,
                **procrustes(
                    source["centered_patch"][layer - 1],
                    target["centered_patch"][layer - 1],
                    args.fit_images * args.samples_per_image,
                    device,
                ),
            }
        )
    return result


def interface_analysis(
    interface: dict[str, torch.Tensor],
    integrated: dict[str, Any],
    args: argparse.Namespace,
    device: torch.device,
) -> dict[str, Any]:
    result = {}
    for space, fit_rows in (
        ("pooled", args.fit_images),
        ("centered_patch", args.fit_images * args.samples_per_image),
    ):
        external = interface[space]
        native = integrated[space][-1]
        eval_start = fit_rows
        x = external[eval_start:].to(device=device, dtype=torch.float32)
        y = native[eval_start:].to(device=device, dtype=torch.float32)
        x_centered = x - x.mean(0, keepdim=True)
        y_centered = y - y.mean(0, keepdim=True)
        numerator = (x_centered.T @ y_centered).square().sum()
        denominator = (
            (x_centered.T @ x_centered).square().sum()
            * (y_centered.T @ y_centered).square().sum()
        ).sqrt()
        result[space] = {
            "linear_cka": float(numerator / denominator.clamp_min(1.0e-30)),
            "held_out_procrustes": procrustes(external, native, fit_rows, device),
            "external_spectrum": spectrum_metrics(external, device),
            "native_L28_spectrum": spectrum_metrics(native, device),
        }
    return result


def main() -> None:
    args = parse_args()
    if not torch.cuda.is_available():
        raise RuntimeError("internal feature-space audit requires CUDA")
    if not 2 <= args.fit_images < args.num_images:
        raise ValueError("fit-images must be in [2, num-images)")
    if min(args.batch_size, args.workers + 1, args.samples_per_image) < 1:
        raise ValueError("batch size and samples-per-image must be positive")
    if args.output_dir.exists():
        raise FileExistsError(f"refusing to overwrite existing output: {args.output_dir}")
    for checkpoint in (
        args.stage1_checkpoint,
        args.external_checkpoint,
        args.integrated_checkpoint,
    ):
        if not checkpoint.is_dir():
            raise FileNotFoundError(checkpoint)

    device = torch.device("cuda")
    torch.manual_seed(0)
    args.output_dir.mkdir(parents=True)

    stage1_encoder = ArmCVisionEncoder.from_stage1_checkpoint(args.stage1_checkpoint)
    stage1_encoder = stage1_encoder.to(device=device, dtype=torch.bfloat16).eval().requires_grad_(False)
    stage1, _ = capture_student("stage1", stage1_encoder.student, args)
    del stage1_encoder
    gc.collect()
    torch.cuda.empty_cache()

    external_model, _, external_info = load_model(
        str(args.external_checkpoint), bf16=True, device=device
    )
    tower = external_model.model.vision_model
    if not isinstance(tower, ArmCVisionEncoder):
        raise TypeError("external checkpoint does not contain an ARM-C vision tower")
    external, external_interface = capture_student(
        "external_caption",
        tower.student,
        args,
        connector=external_model.model.connector,
    )
    if external_interface is None:
        raise RuntimeError("external interface was not captured")
    del tower, external_model
    gc.collect()
    torch.cuda.empty_cache()

    integrated_model, integrated_processor, integrated_info = load_model(
        str(args.integrated_checkpoint), bf16=True, device=device
    )
    if not bool(getattr(integrated_model.config, "vision_distill_transplant", False)):
        raise ValueError("integrated checkpoint does not carry a Stage-1 transplant")
    integrated = capture_integrated(integrated_model, integrated_processor, args)
    del integrated_model, integrated_processor
    gc.collect()
    torch.cuda.empty_cache()

    pair_data = {
        "stage1_to_external_caption": paired_analysis(stage1, external, args, device),
        "stage1_to_integrated_caption": paired_analysis(stage1, integrated, args, device),
        "external_to_integrated_caption": paired_analysis(external, integrated, args, device),
    }
    result = {
        "protocol": {
            "stage1_checkpoint": str(args.stage1_checkpoint.resolve()),
            "external_checkpoint": str(args.external_checkpoint.resolve()),
            "integrated_checkpoint": str(args.integrated_checkpoint.resolve()),
            "weight_sha256": {
                "stage1": sha256(args.stage1_checkpoint / "model.safetensors"),
                "external": sha256(args.external_checkpoint / "model.safetensors"),
                "integrated": sha256(args.integrated_checkpoint / "model.safetensors"),
            },
            "external_model_info": external_info,
            "integrated_model_info": integrated_info,
            "images": args.num_images,
            "fit_images": args.fit_images,
            "held_out_images": args.num_images - args.fit_images,
            "image_selection": "evenly spaced official ImageNet validation indices",
            "geometry": "224 center crop and shared SigLIP2 NaFlex patch16/max256 processing",
            "fixed_integrated_text": FIXED_PREFIX,
            "integrated_execution": (
                "actual multimodal splice, image_encoder mask, routed visual path, and mixed M-RoPE"
            ),
            "representation": (
                "post-block visual state through each checkpoint's one final RMSNorm"
            ),
            "feature_spaces": {
                "pooled": "mean over every valid image patch",
                "centered_patch": (
                    f"{args.samples_per_image} deterministic quantile patches per image minus "
                    "that image's full-patch mean"
                ),
            },
            "procrustes": (
                "translation plus orthogonal map fit on the first disjoint image split"
            ),
            "selected_spectrum_layers": list(SELECTED_LAYERS),
        },
        "models": {
            "stage1": {
                "layer_statistics": stage1["layer_statistics"],
                "spectra": selected_spectra(stage1, device),
                "within_layer_cka": within_model_cka(stage1, args, device),
            },
            "external_caption": {
                "layer_statistics": external["layer_statistics"],
                "spectra": selected_spectra(external, device),
                "within_layer_cka": within_model_cka(external, args, device),
            },
            "integrated_caption": {
                "layer_statistics": integrated["layer_statistics"],
                "spectra": selected_spectra(integrated, device),
                "within_layer_cka": within_model_cka(integrated, args, device),
            },
        },
        "pairs": pair_data,
        "external_interface_vs_integrated_L28": interface_analysis(
            external_interface, integrated, args, device
        ),
        "max_cuda_memory_gb": torch.cuda.max_memory_allocated() / 2**30,
    }
    temporary = args.output_dir / "results.json.tmp"
    temporary.write_text(json.dumps(result, indent=2) + "\n")
    temporary.replace(args.output_dir / "results.json")
    print((args.output_dir / "results.json").resolve(), flush=True)


if __name__ == "__main__":
    main()
