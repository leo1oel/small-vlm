"""Test whether the ARM-C visual FFN acts as a functional bottleneck.

This is a frozen-checkpoint, label-free diagnostic.  At every decoder layer it
captures the visual state immediately before and after the routed visual FFN,
then measures spectra in three complementary sample spaces:

* image-pooled states (cross-image structure),
* sampled patch states (joint image/patch structure), and
* within-image-centered patch states (spatial residual structure).

The FFN is structurally 1024 -> 3072 -> 1024 with a residual, so any bottleneck
must be an empirical reduction in effective dimension rather than a narrow
architectural layer.  Both the ordinary attention-then-FFN schedule and the
write-before-read FFN-then-attention schedule are supported from their saved
Stage-1 contracts.  No parameter is fitted or changed.
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from typing import Any

import torch
import torch.nn.functional as F
from vision_distill_geometry_analysis import ImageNetValDataset, masked_mean


def sampled_tokens(
    tokens: torch.Tensor,
    mask: torch.Tensor,
    samples_per_image: int,
    *,
    center_within_image: bool,
) -> torch.Tensor:
    """Select deterministic quantile-spaced valid patch rows from each image."""
    counts = mask.sum(1)
    fractions = torch.linspace(
        1 / (samples_per_image + 1),
        samples_per_image / (samples_per_image + 1),
        samples_per_image,
        device=tokens.device,
    )
    indices = ((counts[:, None] - 1) * fractions[None]).round().long()
    batch = torch.arange(tokens.shape[0], device=tokens.device)[:, None]
    selected = tokens[batch, indices]
    if center_within_image:
        selected = selected - masked_mean(tokens, mask)[:, None]
    return selected.flatten(0, 1)


def spectrum_metrics(features: torch.Tensor, device: torch.device) -> dict[str, Any]:
    """Return exact covariance-spectrum dimensions for a sample-by-channel matrix."""
    if features.ndim != 2 or min(features.shape) < 2:
        raise ValueError("spectral features must be a matrix with at least two rows/columns")
    values = features.to(device=device, dtype=torch.float32)
    values = values - values.mean(0, keepdim=True)
    # The non-zero eigenvalues of X X^T and X^T X are identical.  Use the
    # smaller matrix, which also makes the pooled 512-image analysis exact and
    # inexpensive despite the 1024-channel hidden state.
    gram = values @ values.T if values.shape[0] <= values.shape[1] else values.T @ values
    eigenvalues = torch.linalg.eigvalsh(gram).clamp_min_(0).flip(0)
    total = eigenvalues.sum()
    if not bool(torch.isfinite(total)) or not bool(total > 0):
        raise ValueError("spectral features have zero or non-finite centered variance")
    probability = eigenvalues / total
    positive = probability > torch.finfo(probability.dtype).eps
    entropy_rank = torch.exp(-(probability[positive] * probability[positive].log()).sum())
    participation_ratio = total.square() / eigenvalues.square().sum().clamp_min(1.0e-30)
    stable_rank = total / eigenvalues[0].clamp_min(1.0e-30)
    cumulative = probability.cumsum(0)

    def explained_dimension(fraction: float) -> int:
        return int(torch.searchsorted(cumulative, fraction).item() + 1)

    return {
        "samples": int(features.shape[0]),
        "channels": int(features.shape[1]),
        "participation_ratio": float(participation_ratio),
        "entropy_effective_rank": float(entropy_rank),
        "stable_rank": float(stable_rank),
        "pca_dimension_90": explained_dimension(0.90),
        "pca_dimension_95": explained_dimension(0.95),
        "pca_dimension_99": explained_dimension(0.99),
        "top1_variance_fraction": float(probability[0]),
        "top10_variance_fraction": float(probability[:10].sum()),
    }


def load_student(run_dir: Path, step: int, device: torch.device):
    from safetensors.torch import load_file
    from transformers import AutoConfig

    from vlm.models.vision_distill_student import (
        VisionDistillStudent,
        load_vision_distill_checkpoint,
    )

    checkpoint = run_dir / f"checkpoint-{step}"
    manifest = json.loads((checkpoint / "vision_distill_config.json").read_text())
    config = AutoConfig.from_pretrained(
        manifest["source"], revision=manifest.get("source_revision")
    )
    config._attn_implementation = manifest["attention"]
    layerwise = manifest.get("layerwise_distillation", {})
    standardization = manifest.get("teacher_feature_standardization", {})
    visual_lora = manifest.get("visual_lora") or {}
    student = VisionDistillStudent(
        config,
        teacher_dim=int(manifest["teacher_dim"]),
        num_source_layers=int(manifest["num_source_layers"]),
        arm=manifest.get("arm", "A"),
        shared_down_projection=bool(manifest.get("visual_expert_shared_down_projection", False)),
        write_before_read=bool(manifest.get("visual_expert_write_before_read", False)),
        message_only=bool(manifest.get("visual_expert_message_only", False)),
        layerwise_weight=float(layerwise.get("weight", 0.0)),
        layerwise_alignment=str(layerwise.get("alignment", "fixed")),
        lora_rank=int(visual_lora.get("rank", 64)),
        lora_alpha=int(visual_lora.get("alpha", 8)),
        lora_use_rslora=bool(visual_lora.get("use_rslora", True)),
        lora_targets=visual_lora.get("targets"),
        teacher_stats_mode=standardization.get("mode", "none"),
        teacher_stats_momentum=float(standardization.get("momentum", 0.99)),
        teacher_stats_eps=float(standardization.get("eps", 1.0e-6)),
    ).to(device)
    load_vision_distill_checkpoint(student, load_file(checkpoint / "model.safetensors"))
    student.eval().requires_grad_(False)
    if student.arm not in {"C", "C_COPY", "C_COPY_LORA"}:
        raise ValueError(f"visual FFN analysis requires ARM C, got {student.arm}")
    return student, manifest, checkpoint


def layer_ffn_states(
    student: Any,
    pixel_patches: torch.Tensor,
    mrope_coords: torch.Tensor | None,
    valid_mask: torch.Tensor,
) -> tuple[list[tuple[torch.Tensor, torch.Tensor, torch.Tensor]], torch.Tensor]:
    """Reproduce Stage-1 and return per-layer FFN states plus final hidden state."""
    hidden = student.patch_projection(pixel_patches)
    batch, length = hidden.shape[:2]
    visual_mask = valid_mask
    if mrope_coords is not None and mrope_coords.shape[-1] == 2:
        xy = mrope_coords
        mrope_coords = torch.cat((torch.zeros_like(xy[..., :1]), xy[..., 1:], xy[..., :1]), -1)
    if mrope_coords is None:
        raise ValueError("manifold analysis requires explicit NaFlex M-RoPE coordinates")
    if mrope_coords.shape != (batch, length, 3):
        raise ValueError("mrope_coords must be (B,N,3)")
    student.model.rotary_emb._mrope_positions = mrope_coords.permute(2, 0, 1)
    position_ids = torch.arange(length, device=hidden.device).expand(batch, -1)
    position_embeddings = student.model.rotary_emb(hidden, position_ids)
    attention_mask = torch.zeros(
        (batch, 1, length, length), device=hidden.device, dtype=hidden.dtype
    ).masked_fill(~valid_mask[:, None, None, :], torch.finfo(hidden.dtype).min)
    states = []
    try:
        for layer in student.model.layers:
            if student.write_before_read:
                pre_ffn = hidden
                normalized = layer.post_attention_layernorm.norm_visual(pre_ffn)
                delta = layer.mlp.mlp_visual(normalized)
                post_ffn = pre_ffn + delta * visual_mask[..., None].to(delta.dtype)
                residual = post_ffn
                normalized = student._route_tokenwise(
                    layer.input_layernorm,
                    layer.input_layernorm.norm_visual,
                    post_ffn,
                    visual_mask,
                )
                attended, _ = layer.self_attn(
                    hidden_states=normalized,
                    attention_mask=attention_mask,
                    position_ids=position_ids,
                    position_embeddings=position_embeddings,
                    use_cache=False,
                )
                hidden = residual + attended
            else:
                residual = hidden
                normalized = student._route_tokenwise(
                    layer.input_layernorm,
                    layer.input_layernorm.norm_visual,
                    hidden,
                    visual_mask,
                )
                attended, _ = layer.self_attn(
                    hidden_states=normalized,
                    attention_mask=attention_mask,
                    position_ids=position_ids,
                    position_embeddings=position_embeddings,
                    use_cache=False,
                )
                pre_ffn = residual + attended
                normalized = student._route_tokenwise(
                    layer.post_attention_layernorm,
                    layer.post_attention_layernorm.norm_visual,
                    pre_ffn,
                    visual_mask,
                )
                delta = student._route_tokenwise(
                    layer.mlp, layer.mlp.mlp_visual, normalized, visual_mask
                )
                post_ffn = pre_ffn + delta
                hidden = post_ffn
            states.append((pre_ffn, delta, post_ffn))
    finally:
        student.model.rotary_emb._mrope_positions = None
    return states, student.model.norm(hidden).masked_fill(~valid_mask[..., None], 0)


def empty_geometry() -> dict[str, float]:
    return {
        "pre_square_sum": 0.0,
        "delta_square_sum": 0.0,
        "post_square_sum": 0.0,
        "value_count": 0.0,
        "pre_post_cosine_sum": 0.0,
        "pre_delta_cosine_sum": 0.0,
        "cancellation_ratio_sum": 0.0,
        "token_count": 0.0,
    }


def accumulate_geometry(
    statistics: dict[str, float],
    pre_ffn: torch.Tensor,
    delta: torch.Tensor,
    post_ffn: torch.Tensor,
    mask: torch.Tensor,
) -> None:
    pre = pre_ffn[mask].float()
    change = delta[mask].float()
    post = post_ffn[mask].float()
    statistics["pre_square_sum"] += pre.square().sum().item()
    statistics["delta_square_sum"] += change.square().sum().item()
    statistics["post_square_sum"] += post.square().sum().item()
    statistics["value_count"] += pre.numel()
    statistics["pre_post_cosine_sum"] += F.cosine_similarity(pre, post, dim=-1).sum().item()
    statistics["pre_delta_cosine_sum"] += F.cosine_similarity(pre, change, dim=-1).sum().item()
    denominator = torch.linalg.vector_norm(pre, dim=-1) + torch.linalg.vector_norm(change, dim=-1)
    statistics["cancellation_ratio_sum"] += (
        (torch.linalg.vector_norm(post, dim=-1) / denominator.clamp_min(1.0e-8)).sum().item()
    )
    statistics["token_count"] += pre.shape[0]


def finalize_geometry(statistics: dict[str, float]) -> dict[str, float]:
    values = statistics["value_count"]
    tokens = statistics["token_count"]
    return {
        "pre_rms": math.sqrt(statistics["pre_square_sum"] / values),
        "delta_rms": math.sqrt(statistics["delta_square_sum"] / values),
        "post_rms": math.sqrt(statistics["post_square_sum"] / values),
        "delta_to_pre_rms_ratio": math.sqrt(
            statistics["delta_square_sum"] / statistics["pre_square_sum"]
        ),
        "pre_post_cosine": statistics["pre_post_cosine_sum"] / tokens,
        "pre_delta_cosine": statistics["pre_delta_cosine_sum"] / tokens,
        "residual_cancellation_ratio": statistics["cancellation_ratio_sum"] / tokens,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run_dir", type=Path)
    parser.add_argument("--step", type=int, default=12520)
    parser.add_argument("--imagenet-root", type=Path, default=Path("/gpfs/datasets/imagenet"))
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--num-images", type=int, default=512)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--samples-per-image", type=int, default=4)
    args = parser.parse_args()
    if not torch.cuda.is_available():
        raise RuntimeError("visual FFN manifold analysis requires CUDA")
    if args.output.exists():
        raise FileExistsError(f"refusing to overwrite existing output: {args.output}")
    if args.samples_per_image <= 0:
        raise ValueError("samples-per-image must be positive")

    from torch.utils.data import DataLoader

    from vlm.models.image_processing_raw import prepare_siglip2_naflex_batch

    device = torch.device("cuda")
    torch.manual_seed(0)
    dataset = ImageNetValDataset(args.imagenet_root, args.num_images)
    loader = DataLoader(
        dataset,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.workers,
        pin_memory=True,
        persistent_workers=args.workers > 0,
    )
    student, manifest, checkpoint = load_student(args.run_dir, args.step, device)
    layers = len(student.model.layers)
    feature_spaces = ("image_pooled", "sampled_patch", "centered_patch")
    captures = {
        space: [{"pre_ffn": [], "post_ffn": []} for _ in range(layers)] for space in feature_spaces
    }
    geometry = [empty_geometry() for _ in range(layers)]
    replay_validation: dict[str, float | bool] | None = None

    with torch.inference_mode():
        for batch_index, images in enumerate(loader):
            shared = prepare_siglip2_naflex_batch(
                images.mul(255).round().to(torch.uint8), int(manifest["max_num_patches"])
            )
            shared = {key: value.to(device, non_blocking=True) for key, value in shared.items()}
            mask = shared["pixel_attention_mask"]
            with torch.autocast("cuda", dtype=torch.bfloat16):
                layer_states, replayed_final = layer_ffn_states(
                    student,
                    shared["pixel_patches"],
                    shared["mrope_coords"],
                    mask,
                )
                if replay_validation is None:
                    native_final = student._encode(
                        shared["pixel_patches"], shared["mrope_coords"], mask
                    )
                    if not isinstance(native_final, torch.Tensor):
                        raise RuntimeError(
                            "native Stage-1 replay unexpectedly returned intermediates"
                        )
                    difference = (replayed_final.float() - native_final.float()).abs()
                    replay_validation = {
                        "allclose": bool(
                            torch.allclose(
                                replayed_final.float(),
                                native_final.float(),
                                atol=1.0e-5,
                                rtol=1.0e-5,
                            )
                        ),
                        "max_absolute_error": float(difference.max()),
                        "mean_absolute_error": float(difference.mean()),
                        "cosine": float(
                            F.cosine_similarity(
                                replayed_final[mask].float(),
                                native_final[mask].float(),
                                dim=-1,
                            ).mean()
                        ),
                    }
                    if not replay_validation["allclose"]:
                        raise RuntimeError(
                            f"manual FFN capture does not replay native Stage-1: "
                            f"{replay_validation}"
                        )
            for layer_index, (pre_ffn, delta, post_ffn) in enumerate(layer_states):
                accumulate_geometry(geometry[layer_index], pre_ffn, delta, post_ffn, mask)
                for name, values in (("pre_ffn", pre_ffn), ("post_ffn", post_ffn)):
                    captures["image_pooled"][layer_index][name].append(
                        masked_mean(values, mask).float().cpu()
                    )
                    captures["sampled_patch"][layer_index][name].append(
                        sampled_tokens(
                            values,
                            mask,
                            args.samples_per_image,
                            center_within_image=False,
                        )
                        .float()
                        .cpu()
                    )
                    captures["centered_patch"][layer_index][name].append(
                        sampled_tokens(
                            values,
                            mask,
                            args.samples_per_image,
                            center_within_image=True,
                        )
                        .float()
                        .cpu()
                    )
            print(f"capture batch {batch_index + 1}/{len(loader)}", flush=True)

    spectra: dict[str, list[dict[str, Any]]] = {}
    for space in feature_spaces:
        spectra[space] = []
        for layer_index, layer_capture in enumerate(captures[space]):
            pre = spectrum_metrics(torch.cat(layer_capture["pre_ffn"]), device)
            post = spectrum_metrics(torch.cat(layer_capture["post_ffn"]), device)
            spectra[space].append(
                {
                    "layer": layer_index + 1,
                    "pre_ffn": pre,
                    "post_ffn": post,
                    "post_minus_pre": {
                        key: post[key] - pre[key]
                        for key in (
                            "participation_ratio",
                            "entropy_effective_rank",
                            "stable_rank",
                            "pca_dimension_90",
                            "pca_dimension_95",
                            "pca_dimension_99",
                            "top1_variance_fraction",
                            "top10_variance_fraction",
                        )
                    },
                }
            )
            print(f"spectrum {space} layer {layer_index + 1}/{layers}", flush=True)

    result = {
        "protocol": {
            "checkpoint": str(checkpoint.resolve()),
            "images": args.num_images,
            "image_selection": "evenly spaced indices over official ImageNet val order",
            "geometry": "224 center crop then shared SigLIP2 NaFlex processor",
            "samples_per_image": args.samples_per_image,
            "schedule": (
                "message_only"
                if student.message_only
                else "write_before_read"
                if student.write_before_read
                else "attention_before_ffn"
            ),
            "ffn_shape": {
                "hidden_size": int(student.config.hidden_size),
                "intermediate_size": int(student.config.intermediate_size),
                "residual": True,
            },
            "spectrum": (
                "exact eigenvalues of the smaller centered sample Gram or channel covariance; "
                "no fitted projection"
            ),
            "replay_validation": replay_validation,
        },
        "manifest": {
            "arm": manifest.get("arm"),
            "visual_expert_write_before_read": bool(
                manifest.get("visual_expert_write_before_read", False)
            ),
            "visual_expert_message_only": bool(manifest.get("visual_expert_message_only", False)),
            "teacher": manifest.get("teacher_name"),
            "student_layers": layers,
        },
        "residual_geometry": [
            {"layer": index + 1, **finalize_geometry(values)}
            for index, values in enumerate(geometry)
        ],
        "spectra": spectra,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    temporary = args.output.with_suffix(args.output.suffix + ".tmp")
    temporary.write_text(json.dumps(result, indent=2) + "\n")
    temporary.replace(args.output)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
