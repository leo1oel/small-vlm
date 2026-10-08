"""Audit whether native causal next-latent prediction uses image context.

The audited checkpoint was trained from raw patches with causal image attention:
student position i predicts the frozen SigLIP2 target at raster position i+1.
This evaluator keeps the checkpoint and target fixed, then compares proper
causal context with self-only, bidirectional-leakage, shuffled-prefix, and
zero-prefix counterfactuals on held-out ImageNet validation images.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F

from devtools.vision_distill_geometry_analysis import ImageNetValDataset, load_models

CONDITIONS = ("causal", "self_only", "bidirectional", "teacher_current")
PREFIX_CONDITIONS = ("causal", "self_only", "shuffled_prefix", "zero_prefix")
SUBSETS = ("all", "within_row", "row_boundary")
METRICS = ("cosine", "nll", "top1")


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(8 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def build_attention_mask(
    valid_mask: torch.Tensor, dtype: torch.dtype, pattern: str
) -> torch.Tensor:
    """Build the additive image attention mask for one frozen counterfactual."""

    if valid_mask.ndim != 2 or valid_mask.dtype != torch.bool:
        raise ValueError("valid_mask must be a boolean (batch, length) tensor")
    if pattern not in {"bidirectional", "causal", "self_only"}:
        raise ValueError(f"unknown image attention pattern: {pattern!r}")
    batch, length = valid_mask.shape
    blocked = ~valid_mask[:, None, None, :]
    if pattern == "causal":
        blocked = (
            blocked
            | torch.ones((length, length), dtype=torch.bool, device=valid_mask.device).triu(1)[
                None, None
            ]
        )
    elif pattern == "self_only":
        blocked = (
            blocked | ~torch.eye(length, dtype=torch.bool, device=valid_mask.device)[None, None]
        )
    return torch.zeros(
        (batch, 1, length, length), dtype=dtype, device=valid_mask.device
    ).masked_fill(blocked, torch.finfo(dtype).min)


def selected_query_indices(height: int, width: int, count_each: int = 4) -> torch.Tensor:
    """Select matched within-row and row-boundary queries across image height."""

    if height < 2 or width < 2 or count_each <= 0:
        raise ValueError("query sampling requires height,width >= 2 and a positive count")
    rows = torch.linspace(0, height - 2, count_each).round().long().unique()
    boundary = rows * width + (width - 1)
    within = rows * width + max(0, width // 2 - 1)
    result = torch.cat((within, boundary)).sort().values
    if bool((result >= height * width - 1).any()):
        raise RuntimeError("selected query has no next-position target")
    return result


def pair_subset_masks(count: int, width: int, device: torch.device) -> dict[str, torch.Tensor]:
    """Return masks over query i for the target pair (i, i+1)."""

    query = torch.arange(count - 1, device=device)
    boundary = (query + 1).remainder(width) == 0
    return {
        "all": torch.ones_like(boundary),
        "within_row": ~boundary,
        "row_boundary": boundary,
    }


def _encode_with_pattern(
    student: Any,
    pixel_patches: torch.Tensor,
    mrope_coords: torch.Tensor,
    valid_mask: torch.Tensor,
    pattern: str,
) -> torch.Tensor:
    """Run the frozen Stage-1 trunk under an explicit image visibility pattern."""

    if student.arm != "C_COPY" or student.write_before_read:
        raise ValueError("audit requires the standard-order C_COPY checkpoint")
    hidden = student.patch_projection(pixel_patches)
    batch, length = hidden.shape[:2]
    if mrope_coords.shape != (batch, length, 3):
        raise ValueError("mrope_coords must be (batch, length, 3)")
    mrope = mrope_coords.permute(2, 0, 1)
    student.model.rotary_emb._mrope_positions = mrope
    try:
        position_ids = torch.arange(length, device=hidden.device).expand(batch, -1)
        position_embeddings = student.model.rotary_emb(hidden, position_ids)
        attention_mask = build_attention_mask(valid_mask, hidden.dtype, pattern)
        for layer in student.model.layers:
            hidden = student._visual_layer_forward(
                layer,
                hidden,
                visual_token_mask=valid_mask,
                attention_mask=attention_mask,
                position_ids=position_ids,
                position_embeddings=position_embeddings,
            )
        return student.model.norm(hidden).masked_fill(~valid_mask[..., None], 0)
    finally:
        student.model.rotary_emb._mrope_positions = None


def _pair_values(
    prediction: torch.Tensor,
    target: torch.Tensor,
    width: int,
    temperature: float,
    selected: torch.Tensor | None = None,
) -> dict[str, dict[str, float]]:
    """Compute per-image next-target metrics, stratified by raster transition."""

    count = int(target.shape[0])
    if prediction.shape != (count - 1, target.shape[-1]):
        raise ValueError("prediction must contain one row for each next-target pair")
    candidates = F.normalize(target.float(), dim=-1)
    normalized = F.normalize(prediction.float(), dim=-1)
    logits = normalized @ candidates.T / temperature
    labels = torch.arange(1, count, device=target.device)
    cosine = (normalized * candidates[1:]).sum(-1)
    nll = F.cross_entropy(logits, labels, reduction="none")
    top1 = (logits.argmax(-1) == labels).float()
    subsets = pair_subset_masks(count, width, target.device)
    if selected is not None:
        keep = torch.zeros(count - 1, dtype=torch.bool, device=target.device)
        keep[selected.to(target.device)] = True
        subsets = {name: mask & keep for name, mask in subsets.items()}
    result: dict[str, dict[str, float]] = {}
    for name, mask in subsets.items():
        if not bool(mask.any()):
            continue
        result[name] = {
            "cosine": float(cosine[mask].mean()),
            "nll": float(nll[mask].mean()),
            "top1": float(top1[mask].mean()),
            "pairs": int(mask.sum()),
        }
    return result


def _append_record(
    storage: dict[str, dict[str, dict[str, list[float]]]],
    condition: str,
    values: dict[str, dict[str, float]],
) -> None:
    for subset, metrics in values.items():
        for metric in METRICS:
            storage[condition][subset][metric].append(metrics[metric])
        storage[condition][subset]["pairs"].append(metrics["pairs"])


def _empty_storage(conditions: tuple[str, ...]) -> dict[str, dict[str, dict[str, list[float]]]]:
    return {
        condition: {subset: {metric: [] for metric in (*METRICS, "pairs")} for subset in SUBSETS}
        for condition in conditions
    }


def _bootstrap_ci(values: np.ndarray, samples: int, seed: int) -> list[float]:
    if values.ndim != 1 or values.size < 2:
        raise ValueError("bootstrap requires at least two image-level values")
    generator = np.random.default_rng(seed)
    means = []
    for start in range(0, samples, 2000):
        size = min(2000, samples - start)
        indices = generator.integers(0, values.size, size=(size, values.size))
        means.append(values[indices].mean(1))
    return np.quantile(np.concatenate(means), [0.025, 0.975]).tolist()


def _summarize(
    storage: dict[str, dict[str, dict[str, list[float]]]],
    comparisons: tuple[tuple[str, str], ...],
    bootstrap_samples: int,
    bootstrap_seed: int,
) -> dict[str, Any]:
    conditions: dict[str, Any] = {}
    for condition, subsets in storage.items():
        conditions[condition] = {}
        for subset, metrics in subsets.items():
            if not metrics["cosine"]:
                continue
            conditions[condition][subset] = {
                metric: {
                    "mean": float(np.mean(values)),
                    "image_bootstrap_95_ci": _bootstrap_ci(
                        np.asarray(values), bootstrap_samples, bootstrap_seed
                    ),
                }
                for metric, values in metrics.items()
                if metric != "pairs"
            }
            conditions[condition][subset]["images"] = len(metrics["cosine"])
            conditions[condition][subset]["pairs"] = int(sum(metrics["pairs"]))

    paired: dict[str, Any] = {}
    for left, right in comparisons:
        label = f"{left}_minus_{right}"
        paired[label] = {}
        for subset in SUBSETS:
            if not storage[left][subset]["cosine"] or not storage[right][subset]["cosine"]:
                continue
            paired[label][subset] = {}
            for metric in METRICS:
                left_values = np.asarray(storage[left][subset][metric])
                right_values = np.asarray(storage[right][subset][metric])
                if left_values.shape != right_values.shape:
                    raise RuntimeError("paired conditions contain different image counts")
                delta = left_values - right_values
                paired[label][subset][metric] = {
                    "mean": float(delta.mean()),
                    "image_bootstrap_95_ci": _bootstrap_ci(
                        delta, bootstrap_samples, bootstrap_seed
                    ),
                }
    return {"conditions": conditions, "paired_differences": paired}


def _expanded_prefix_counterfactuals(
    student: Any,
    patches: torch.Tensor,
    coords: torch.Tensor,
    valid: torch.Tensor,
    shapes: torch.Tensor,
    chunk_size: int,
) -> tuple[list[torch.Tensor], list[torch.Tensor]]:
    """Return shuffled- and zero-prefix predictions at selected query positions."""

    examples: list[tuple[int, int]] = []
    for image_index, (height_t, width_t) in enumerate(shapes.tolist()):
        queries = selected_query_indices(int(height_t), int(width_t))
        examples.extend((image_index, int(query)) for query in queries.tolist())

    shuffled_rows, zero_rows = [], []
    for start in range(0, len(examples), chunk_size):
        group = examples[start : start + chunk_size]
        shuffled_patches, zero_patches, group_coords, group_valid = [], [], [], []
        for image_index, query in group:
            donor = (image_index + 1) % patches.shape[0]
            shuffled = patches[donor].clone()
            shuffled[query] = patches[image_index, query]
            zero = torch.zeros_like(patches[image_index])
            zero[query] = patches[image_index, query]
            shuffled_patches.append(shuffled)
            zero_patches.append(zero)
            group_coords.append(coords[image_index])
            group_valid.append(valid[image_index])
        stacked_coords = torch.stack(group_coords)
        stacked_valid = torch.stack(group_valid)
        for source, output in (
            (torch.stack(shuffled_patches), shuffled_rows),
            (torch.stack(zero_patches), zero_rows),
        ):
            hidden = _encode_with_pattern(student, source, stacked_coords, stacked_valid, "causal")
            projected = student.distill_projection(hidden).float()
            output.extend(projected[index, query].cpu() for index, (_, query) in enumerate(group))
    return shuffled_rows, zero_rows


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run_dir", type=Path)
    parser.add_argument("--step", type=int, default=12520)
    parser.add_argument("--imagenet-root", type=Path, default=Path("/gpfs/datasets/imagenet"))
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--num-images", type=int, default=512)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--prefix-chunk-size", type=int, default=8)
    parser.add_argument("--temperature", type=float, default=0.07)
    parser.add_argument("--bootstrap-samples", type=int, default=100_000)
    parser.add_argument("--bootstrap-seed", type=int, default=20260822)
    args = parser.parse_args()

    if not torch.cuda.is_available():
        raise RuntimeError("next-embedding shortcut audit requires CUDA")
    if args.output.exists():
        raise FileExistsError(f"refusing to overwrite existing result: {args.output}")
    if args.num_images < 2 or args.batch_size < 2:
        raise ValueError("audit requires at least two images per run and batch")
    if args.temperature <= 0 or args.bootstrap_samples <= 0:
        raise ValueError("temperature and bootstrap_samples must be positive")

    from torch.utils.data import DataLoader

    from vlm.models.image_processing_raw import prepare_siglip2_naflex_batch

    device = torch.device("cuda")
    dataset = ImageNetValDataset(args.imagenet_root, args.num_images)
    loader = DataLoader(
        dataset,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.workers,
        pin_memory=True,
        persistent_workers=args.workers > 0,
    )
    student, teacher, manifest = load_models(args.run_dir, args.step, device)
    target_contract = manifest.get("distillation_target") or {}
    if manifest.get("image_attention_pattern") != "causal" or target_contract.get("offset") != 1:
        raise ValueError("checkpoint must be the causal offset-1 native distillation arm")
    if manifest.get("teacher_kind") != "siglip2":
        raise ValueError("audit requires a frozen SigLIP2 target")

    full = _empty_storage(CONDITIONS)
    sampled = _empty_storage(PREFIX_CONDITIONS)
    image_offset = 0
    with torch.inference_mode():
        for images in loader:
            shared = prepare_siglip2_naflex_batch(
                images.mul(255).round().to(torch.uint8), int(manifest["max_num_patches"])
            )
            shared = {key: value.to(device, non_blocking=True) for key, value in shared.items()}
            patches = shared["pixel_patches"]
            coords = shared["mrope_coords"]
            valid = shared["pixel_attention_mask"]
            shapes = shared["spatial_shapes"]
            with torch.autocast("cuda", dtype=torch.bfloat16):
                teacher_final = teacher.encode_naflex(shared["teacher_patches"], valid, shapes)
                hidden = {
                    pattern: _encode_with_pattern(student, patches, coords, valid, pattern)
                    for pattern in ("causal", "self_only", "bidirectional")
                }
                prediction = {
                    pattern: student.distill_projection(value).float()
                    for pattern, value in hidden.items()
                }
                shuffled_rows, zero_rows = _expanded_prefix_counterfactuals(
                    student,
                    patches,
                    coords,
                    valid,
                    shapes,
                    args.prefix_chunk_size,
                )

            sampled_cursor = 0
            for index in range(images.shape[0]):
                height, width = map(int, shapes[index].tolist())
                count = int(valid[index].sum())
                if count != height * width:
                    raise RuntimeError("valid NaFlex rows must form one dense raster grid")
                target = teacher_final[index, :count].float()
                condition_predictions = {
                    pattern: value[index, : count - 1] for pattern, value in prediction.items()
                }
                condition_predictions["teacher_current"] = target[:-1]
                for condition, values in condition_predictions.items():
                    _append_record(
                        full,
                        condition,
                        _pair_values(values, target, width, args.temperature),
                    )

                selected = selected_query_indices(height, width)
                selected_count = int(selected.numel())
                sampled_predictions = {
                    "causal": prediction["causal"][index, : count - 1],
                    "self_only": prediction["self_only"][index, : count - 1],
                    "shuffled_prefix": torch.stack(
                        shuffled_rows[sampled_cursor : sampled_cursor + selected_count]
                    ).to(device),
                    "zero_prefix": torch.stack(
                        zero_rows[sampled_cursor : sampled_cursor + selected_count]
                    ).to(device),
                }
                for condition, values in sampled_predictions.items():
                    if condition in {"shuffled_prefix", "zero_prefix"}:
                        dense = torch.zeros(
                            (count - 1, values.shape[-1]), device=device, dtype=values.dtype
                        )
                        dense[selected.to(device)] = values
                        values = dense
                    _append_record(
                        sampled,
                        condition,
                        _pair_values(values, target, width, args.temperature, selected=selected),
                    )
                sampled_cursor += selected_count
                image_offset += 1
            if sampled_cursor != len(shuffled_rows) or sampled_cursor != len(zero_rows):
                raise RuntimeError("prefix counterfactual rows were not consumed exactly once")
            print(f"audited_images={image_offset}/{args.num_images}", flush=True)

    checkpoint = args.run_dir / f"checkpoint-{args.step}"
    result = {
        "schema": "small-vlm.armc-next-embedding-shortcut-audit/v1",
        "question": (
            "Does a converged raw-patch causal next-SigLIP ARM-C model use image-specific "
            "prefix context, or can the current patch/position explain its prediction?"
        ),
        "checkpoint": str(checkpoint.resolve()),
        "checkpoint_sha256": _sha256(checkpoint / "model.safetensors"),
        "manifest_sha256": _sha256(checkpoint / "vision_distill_config.json"),
        "script_sha256": _sha256(Path(__file__)),
        "protocol": {
            "dataset": "ImageNet-1K official validation",
            "images": args.num_images,
            "selection": "deterministic linspace over all 50,000 validation images",
            "image_preprocessing": "Resize(256)+CenterCrop(224), then shared SigLIP2 NaFlex",
            "target": "frozen SigLIP2 final contextual patch latent at raster i+1",
            "student_input": "raw 16x16 RGB patches",
            "prediction": "C_COPY final norm plus trained 1024-to-1152 distill projection",
            "candidate_set": "all frozen SigLIP2 patch latents from the same image",
            "temperature": args.temperature,
            "prefix_queries_per_image": 8,
            "prefix_query_policy": "four within-row and four row-boundary positions",
            "bootstrap_unit": "image",
            "bootstrap_samples": args.bootstrap_samples,
            "bootstrap_seed": args.bootstrap_seed,
        },
        "condition_definitions": {
            "causal": "trained visibility: raw patches 0..i",
            "self_only": "only raw patch i is attention-visible",
            "bidirectional": "leakage upper bound: raw patch i can attend to future raw patches",
            "teacher_current": (
                "external-tower local shortcut: use contextual frozen target z_i directly to "
                "retrieve z_{i+1}; this mirrors the paper's already-contextualized visual input"
            ),
            "shuffled_prefix": (
                "prefix raw patches come from the next image in the batch; current patch i and "
                "positions remain correct"
            ),
            "zero_prefix": "all raw patches except current patch i are zero",
        },
        "all_pairs": _summarize(
            full,
            (
                ("causal", "self_only"),
                ("causal", "teacher_current"),
                ("bidirectional", "causal"),
            ),
            args.bootstrap_samples,
            args.bootstrap_seed,
        ),
        "sampled_prefix_counterfactuals": _summarize(
            sampled,
            (
                ("causal", "self_only"),
                ("causal", "shuffled_prefix"),
                ("causal", "zero_prefix"),
            ),
            args.bootstrap_samples,
            args.bootstrap_seed,
        ),
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    temporary = args.output.with_suffix(args.output.suffix + ".tmp")
    temporary.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n")
    temporary.replace(args.output)
    print(json.dumps(result, indent=2, sort_keys=True), flush=True)


if __name__ == "__main__":
    main()
