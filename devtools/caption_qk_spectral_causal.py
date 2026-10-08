"""Test whether dominant QK modes suppress visual grounding in a native VLM.

The experiment has two parts:

1. Compare per-head query-key product spectra across supplied checkpoints.
2. Apply matched, in-memory query-only edits to one native checkpoint and
   measure teacher-forced Text->Image reading, correct-vs-shuffled caption NLL,
   and greedy COCO captions.

The default causal variants reproduce the fixed Qwen setting from
arXiv:2606.20419v1 without tuning on this model: 1-based layers 10--18,
alpha=1, global QK top-3, symmetric top/bottom-3, antisymmetric top-6, and a
deterministic random global-QK rank-3 control. Checkpoints are never modified.
"""

from __future__ import annotations

import argparse
import gc
import json
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import torch
from attention_bridge_common import AttentionBridgeCapture, run_prepared_backbone
from caption_cross_model_intervention import nll_metrics, prepare_batch, run_backbone
from caption_visual_coordinate_map import load_samples, open_image
from PIL import Image
from torch import Tensor

from vlm.inference.eval import generate_response, load_model
from vlm.utils import conversation as conversation_lib

DEFAULT_VARIANTS = (
    "baseline",
    "qk_top3",
    "qk_random3",
    "sym_top3",
    "sym_bottom3",
    "antisym_top6",
)


@dataclass(frozen=True)
class LowRankEdit:
    left: Tensor
    values: Tensor
    right: Tensor
    selected_indices: tuple[int, ...]


def parse_model_spec(value: str) -> tuple[str, Path]:
    try:
        label, raw_path = value.split("=", 1)
    except ValueError as error:
        raise argparse.ArgumentTypeError("model must be LABEL=CHECKPOINT") from error
    path = Path(raw_path).expanduser().resolve()
    if not label or not path.is_dir():
        raise argparse.ArgumentTypeError(f"invalid model spec: {value}")
    return label, path


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--spectrum-model", type=parse_model_spec, action="append", required=True)
    parser.add_argument("--target-checkpoint", type=Path, required=True)
    parser.add_argument("--attention-eval-set", type=Path, required=True)
    parser.add_argument("--caption-eval-set", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--attention-samples", type=int, default=12)
    parser.add_argument("--caption-samples", type=int, default=128)
    parser.add_argument("--max-target-tokens", type=int, default=64)
    parser.add_argument("--max-new-tokens", type=int, default=96)
    parser.add_argument("--first-layer", type=int, default=10)
    parser.add_argument("--last-layer", type=int, default=18)
    parser.add_argument("--alpha", type=float, default=1.0)
    parser.add_argument("--ridge-epsilon", type=float, default=1.0e-6)
    parser.add_argument("--random-seed", type=int, default=260620419)
    parser.add_argument("--bootstrap-resamples", type=int, default=10_000)
    parser.add_argument("--bootstrap-seed", type=int, default=20260826)
    parser.add_argument(
        "--variant",
        action="append",
        choices=DEFAULT_VARIANTS,
        help="repeat to override the default causal variants",
    )
    return parser.parse_args()


def _thin_qk_factors(query_weight: Tensor, key_weight: Tensor) -> tuple[Tensor, Tensor]:
    if query_weight.ndim != 2 or key_weight.ndim != 2:
        raise ValueError("Q/K head weights must be matrices")
    if query_weight.shape != key_weight.shape:
        raise ValueError(
            f"Q/K head shapes differ: {tuple(query_weight.shape)} != {tuple(key_weight.shape)}"
        )
    return query_weight.detach().float().T, key_weight.detach().float().T


def _global_qk_modes(query_weight: Tensor, key_weight: Tensor) -> tuple[Tensor, Tensor, Tensor]:
    left_factor, right_factor = _thin_qk_factors(query_weight, key_weight)
    q_left, r_left = torch.linalg.qr(left_factor, mode="reduced")
    q_right, r_right = torch.linalg.qr(right_factor, mode="reduced")
    small = r_left @ r_right.T
    u_small, singular_values, vh_small = torch.linalg.svd(small, full_matrices=False)
    return q_left @ u_small, singular_values, q_right @ vh_small.T


def _component_modes(
    query_weight: Tensor,
    key_weight: Tensor,
) -> tuple[Tensor, Tensor, Tensor, Tensor, Tensor]:
    """Return a shared basis plus compact symmetric eigensystem and antisymmetric SVD."""
    left_factor, right_factor = _thin_qk_factors(query_weight, key_weight)
    basis, _ = torch.linalg.qr(torch.cat((left_factor, right_factor), dim=1), mode="reduced")
    left_small = basis.T @ left_factor
    right_small = basis.T @ right_factor
    product_small = left_small @ right_small.T
    symmetric = 0.5 * (product_small + product_small.T)
    antisymmetric = 0.5 * (product_small - product_small.T)
    symmetric_values, symmetric_vectors = torch.linalg.eigh(symmetric)
    anti_u, anti_values, anti_vh = torch.linalg.svd(antisymmetric, full_matrices=False)
    return basis, symmetric_values, symmetric_vectors, anti_values, (anti_u, anti_vh.T)


def _energy_fraction(values: Tensor, count: int, *, largest: bool = True) -> float:
    energy = values.float().square()
    if not bool((energy.sum() > 0).item()):
        return 0.0
    ordered = torch.sort(energy, descending=largest).values
    return float(ordered[: min(count, ordered.numel())].sum() / energy.sum())


def head_spectrum(query_weight: Tensor, key_weight: Tensor) -> dict[str, float]:
    _, singular_values, _ = _global_qk_modes(query_weight, key_weight)
    _, symmetric_values, _, anti_values, _ = _component_modes(query_weight, key_weight)
    qk_energy = float(singular_values.square().sum())
    symmetric_energy = float(symmetric_values.square().sum())
    antisymmetric_energy = float(anti_values.square().sum())
    decomposition_error = abs(qk_energy - symmetric_energy - antisymmetric_energy) / max(
        qk_energy, 1.0e-12
    )
    return {
        "qk_frobenius": math.sqrt(qk_energy),
        "qk_top1_energy_fraction": _energy_fraction(singular_values, 1),
        "qk_top3_energy_fraction": _energy_fraction(singular_values, 3),
        "symmetric_energy_fraction": symmetric_energy / max(qk_energy, 1.0e-12),
        "symmetric_top1_energy_fraction": _energy_fraction(symmetric_values.abs(), 1),
        "symmetric_top3_energy_fraction": _energy_fraction(symmetric_values.abs(), 3),
        "antisymmetric_energy_fraction": antisymmetric_energy / max(qk_energy, 1.0e-12),
        "antisymmetric_top2_energy_fraction": _energy_fraction(anti_values, 2),
        "antisymmetric_top6_energy_fraction": _energy_fraction(anti_values, 6),
        "decomposition_relative_error": decomposition_error,
    }


def _head_weights(attention: Any, query_head: int) -> tuple[Tensor, Tensor, int]:
    num_query_heads = int(attention.config.num_attention_heads)
    num_key_value_heads = int(attention.config.num_key_value_heads)
    head_dim = int(attention.head_dim)
    if num_query_heads % num_key_value_heads:
        raise ValueError("query heads must be divisible by key/value heads")
    if not 0 <= query_head < num_query_heads:
        raise IndexError(query_head)
    group_size = num_query_heads // num_key_value_heads
    key_head = query_head // group_size
    query = attention.q_proj.weight[query_head * head_dim : (query_head + 1) * head_dim]
    key = attention.k_proj.weight[key_head * head_dim : (key_head + 1) * head_dim]
    return query, key, key_head


def analyze_model_spectrum(model: Any) -> dict[str, Any]:
    layer_rows = []
    max_decomposition_error = 0.0
    for layer_index, layer in enumerate(model.model.layers, start=1):
        attention = layer.self_attn
        heads = []
        for query_head in range(int(attention.config.num_attention_heads)):
            query, key, key_head = _head_weights(attention, query_head)
            row = {
                "query_head": query_head,
                "key_value_head": key_head,
                **head_spectrum(query, key),
            }
            max_decomposition_error = max(
                max_decomposition_error, row["decomposition_relative_error"]
            )
            heads.append(row)
        numeric_keys = [
            key
            for key, value in heads[0].items()
            if isinstance(value, float) and key != "decomposition_relative_error"
        ]
        layer_rows.append(
            {
                "layer": layer_index,
                "heads": heads,
                "head_mean": {
                    key: sum(float(row[key]) for row in heads) / len(heads) for key in numeric_keys
                },
                "head_min": {key: min(float(row[key]) for row in heads) for key in numeric_keys},
                "head_max": {key: max(float(row[key]) for row in heads) for key in numeric_keys},
            }
        )
    return {
        "layers": layer_rows,
        "max_decomposition_relative_error": max_decomposition_error,
        "caveats": [
            "The weight-only QK product omits RoPE.",
            "Qwen3 applies Q/K RMSNorm after projection, so Wq^T Wk is not the complete input-dependent logit operator.",
        ],
    }


def _select_indices(
    values: Tensor,
    count: int,
    selection: str,
    *,
    seed: int,
) -> Tensor:
    count = min(count, values.numel())
    if selection == "top":
        return torch.argsort(values.abs(), descending=True)[:count]
    if selection == "bottom":
        return torch.argsort(values.abs())[:count]
    if selection == "random":
        generator = torch.Generator(device="cpu").manual_seed(seed)
        return torch.randperm(values.numel(), generator=generator)[:count].to(values.device)
    raise ValueError(f"unknown mode selection: {selection}")


def build_low_rank_edit(
    query_weight: Tensor,
    key_weight: Tensor,
    variant: str,
    *,
    alpha: float,
    seed: int,
) -> LowRankEdit:
    if variant in {"qk_top3", "qk_random3"}:
        left, values, right = _global_qk_modes(query_weight, key_weight)
        selection = "top" if variant == "qk_top3" else "random"
        indices = _select_indices(values, 3, selection, seed=seed)
        return LowRankEdit(
            left=left[:, indices],
            values=-alpha * values[indices],
            right=right[:, indices],
            selected_indices=tuple(int(index) for index in indices.cpu()),
        )

    basis, sym_values, sym_vectors, anti_values, anti_vectors = _component_modes(
        query_weight, key_weight
    )
    if variant in {"sym_top3", "sym_bottom3"}:
        selection = "top" if variant == "sym_top3" else "bottom"
        indices = _select_indices(sym_values, 3, selection, seed=seed)
        vectors = basis @ sym_vectors[:, indices]
        return LowRankEdit(
            left=vectors,
            values=-alpha * sym_values[indices],
            right=vectors,
            selected_indices=tuple(int(index) for index in indices.cpu()),
        )
    if variant == "antisym_top6":
        indices = _select_indices(anti_values, 6, "top", seed=seed)
        anti_u, anti_v = anti_vectors
        return LowRankEdit(
            left=basis @ anti_u[:, indices],
            values=-alpha * anti_values[indices],
            right=basis @ anti_v[:, indices],
            selected_indices=tuple(int(index) for index in indices.cpu()),
        )
    raise ValueError(f"unsupported edit variant: {variant}")


def apply_query_only_edit(
    query_weight: Tensor,
    key_weight: Tensor,
    edit: LowRankEdit,
    *,
    ridge_epsilon: float,
) -> dict[str, float | list[int]]:
    original = query_weight.detach().float().clone()
    key = key_weight.detach().float()
    gram = key @ key.T
    ridge = ridge_epsilon * float(torch.trace(gram) / gram.shape[0])
    target_delta = (edit.left * edit.values) @ edit.right.T
    right_term = (key @ edit.right * edit.values) @ edit.left.T
    delta = torch.linalg.solve(
        gram + ridge * torch.eye(gram.shape[0], device=gram.device, dtype=gram.dtype),
        right_term,
    )
    with torch.no_grad():
        query_weight.copy_((original + delta).to(query_weight.dtype))
    actual_delta = query_weight.detach().float() - original
    achieved_delta = actual_delta.T @ key
    target_norm = float(torch.linalg.vector_norm(target_delta))
    return {
        "selected_indices": list(edit.selected_indices),
        "ridge": ridge,
        "target_delta_frobenius": target_norm,
        "achieved_delta_frobenius": float(torch.linalg.vector_norm(achieved_delta)),
        "target_relative_residual": float(
            torch.linalg.vector_norm(achieved_delta - target_delta) / max(target_norm, 1.0e-12)
        ),
        "query_relative_change": float(
            torch.linalg.vector_norm(actual_delta)
            / torch.linalg.vector_norm(original).clamp_min(1.0e-12)
        ),
    }


def apply_model_edit(
    model: Any,
    variant: str,
    *,
    first_layer: int,
    last_layer: int,
    alpha: float,
    ridge_epsilon: float,
    random_seed: int,
) -> dict[str, Any]:
    if variant == "baseline":
        return {"variant": variant, "edited_heads": 0, "heads": []}
    reports = []
    for layer_number in range(first_layer, last_layer + 1):
        attention = model.model.layers[layer_number - 1].self_attn
        for query_head in range(int(attention.config.num_attention_heads)):
            query, key, key_head = _head_weights(attention, query_head)
            seed = random_seed + layer_number * 10_000 + query_head
            edit = build_low_rank_edit(query, key, variant, alpha=alpha, seed=seed)
            report = apply_query_only_edit(
                query,
                key,
                edit,
                ridge_epsilon=ridge_epsilon,
            )
            reports.append(
                {
                    "layer": layer_number,
                    "query_head": query_head,
                    "key_value_head": key_head,
                    **report,
                }
            )
    return {
        "variant": variant,
        "layers": [first_layer, last_layer],
        "alpha": alpha,
        "ridge_epsilon": ridge_epsilon,
        "edited_heads": len(reports),
        "mean_query_relative_change": sum(float(row["query_relative_change"]) for row in reports)
        / len(reports),
        "mean_target_relative_residual": sum(
            float(row["target_relative_residual"]) for row in reports
        )
        / len(reports),
        "max_target_relative_residual": max(
            float(row["target_relative_residual"]) for row in reports
        ),
        "heads": reports,
    }


def _mean(values: list[float]) -> float:
    return sum(values) / len(values)


def _bootstrap(values: list[float], resamples: int, seed: int) -> dict[str, float]:
    tensor = torch.tensor(values, dtype=torch.float64)
    generator = torch.Generator().manual_seed(seed)
    indices = torch.randint(len(values), (resamples, len(values)), generator=generator)
    means = tensor[indices].mean(dim=1)
    low, high = torch.quantile(means, torch.tensor([0.025, 0.975], dtype=torch.float64))
    return {"mean": float(tensor.mean()), "ci_low": float(low), "ci_high": float(high)}


def evaluate_attention(
    model: Any,
    processor: Any,
    eval_set: Path,
    sample_count: int,
) -> dict[str, Any]:
    samples = load_samples(eval_set, sample_count)
    capture = AttentionBridgeCapture(model, query_mode="caption")
    sample_layers = []
    try:
        for sample in samples:
            image = open_image(eval_set, sample)
            batch, _, _ = prepare_batch(model, processor, image, sample["reference"], 256)
            with torch.inference_mode():
                run_prepared_backbone(model, batch, capture)
            if any(row is None for row in capture.layer_records):
                raise RuntimeError("attention capture missed one or more layers")
            sample_layers.append([dict(row) for row in capture.layer_records if row is not None])
    finally:
        capture.close()

    keys = (
        "attention_image_mass",
        "attention_image_mass_first_8_text_queries",
        "attention_modality_margin",
        "v_image_rms",
        "v_text_rms",
        "image_output_over_residual",
        "image_output_over_residual_first_8_text_queries",
        "full_output_over_residual",
    )
    layers = []
    for layer_index in range(len(sample_layers[0])):
        layers.append(
            {
                "layer": layer_index + 1,
                **{
                    key: _mean([float(sample[layer_index][key]) for sample in sample_layers])
                    for key in keys
                },
            }
        )

    def band(first: int, last: int) -> dict[str, float]:
        selected = layers[first - 1 : last]
        return {key: _mean([float(row[key]) for row in selected]) for key in keys}

    return {
        "num_samples": len(samples),
        "layers": layers,
        "bands": {
            "upstream_L1_9": band(1, 9),
            "edited_L10_18": band(10, 18),
            "downstream_L19_28": band(19, 28),
            "all_L1_28": band(1, 28),
        },
    }


def evaluate_captions(
    model: Any,
    processor: Any,
    eval_set: Path,
    sample_count: int,
    max_target_tokens: int,
    max_new_tokens: int,
    bootstrap_resamples: int,
    bootstrap_seed: int,
) -> dict[str, Any]:
    samples = load_samples(eval_set, sample_count)
    images = [open_image(eval_set, sample) for sample in samples]
    rows = []
    for index, sample in enumerate(samples):
        correct = images[index]
        shuffled = images[(index + 1) % len(images)]
        blank = Image.new("RGB", correct.size, color=(127, 127, 127))
        row: dict[str, Any] = {
            "key": sample["key"],
            "reference": sample["reference"],
            "shuffled_donor_key": samples[(index + 1) % len(samples)]["key"],
        }
        for condition, image in (("correct", correct), ("shuffled", shuffled), ("blank", blank)):
            batch, _, _ = prepare_batch(
                model,
                processor,
                image,
                sample["reference"],
                max_target_tokens,
            )
            snapshot = run_backbone(model, batch)
            row[f"nll_{condition}"] = nll_metrics(model, snapshot, batch)["all"]
        row["baseline_correct"] = generate_response(
            model,
            processor,
            query="<image>",
            images=correct,
            conv_mode="plain",
            temperature=0.0,
            max_new_tokens=max_new_tokens,
        )
        rows.append(row)
        print(
            f"caption {index + 1:03d}/{len(samples)} {sample['key']} "
            f"nll={row['nll_correct']:.4f}/{row['nll_shuffled']:.4f}/"
            f"{row['nll_blank']:.4f} text={row['baseline_correct'][:100]!r}",
            flush=True,
        )

    correct = [float(row["nll_correct"]) for row in rows]
    shuffled = [float(row["nll_shuffled"]) for row in rows]
    blank = [float(row["nll_blank"]) for row in rows]
    shuffle_gap = [right - left for left, right in zip(correct, shuffled, strict=True)]
    blank_gap = [right - left for left, right in zip(correct, blank, strict=True)]
    normalized = [" ".join(str(row["baseline_correct"]).casefold().split()) for row in rows]
    metrics = {
        "num_samples": len(rows),
        "reference_nll_correct": _mean(correct),
        "reference_nll_shuffled": _mean(shuffled),
        "reference_nll_blank": _mean(blank),
        "shuffle_minus_correct": _bootstrap(shuffle_gap, bootstrap_resamples, bootstrap_seed),
        "blank_minus_correct": _bootstrap(blank_gap, bootstrap_resamples, bootstrap_seed + 1),
        "generation_empty_fraction": _mean([float(not value) for value in normalized]),
        "generation_unique_fraction": len(set(normalized)) / len(normalized),
        "generation_mean_words": _mean([float(len(value.split())) for value in normalized]),
    }
    return {"metrics": metrics, "rows": rows}


def _delete_model(model: Any, processor: Any) -> None:
    del model, processor
    gc.collect()
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()


def main() -> None:
    args = parse_args()
    variants = tuple(args.variant or DEFAULT_VARIANTS)
    if len(variants) != len(set(variants)):
        raise ValueError("causal variants must be unique")
    if not 1 <= args.first_layer <= args.last_layer <= 28:
        raise ValueError("edited layers must lie in [1, 28]")
    if args.attention_samples < 1 or args.caption_samples < 2:
        raise ValueError("attention samples must be positive and caption samples at least two")
    if args.bootstrap_resamples < 1:
        raise ValueError("bootstrap resamples must be positive")
    for path in (args.target_checkpoint, args.attention_eval_set, args.caption_eval_set):
        if not path.exists():
            raise FileNotFoundError(path)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    conversation_lib.default_conversation = conversation_lib.conv_templates["plain"]

    spectra = {}
    seen_labels = set()
    for label, checkpoint in args.spectrum_model:
        if label in seen_labels:
            raise ValueError(f"duplicate spectrum label: {label}")
        seen_labels.add(label)
        model, processor, model_info = load_model(str(checkpoint), bf16=True)
        spectrum = analyze_model_spectrum(model)
        spectra[label] = {
            "checkpoint": str(checkpoint),
            "model_info": model_info,
            **spectrum,
        }
        (args.output_dir / f"spectrum-{label}.json").write_text(
            json.dumps(spectra[label], indent=2, ensure_ascii=False) + "\n"
        )
        print(f"spectrum complete: {label}", flush=True)
        _delete_model(model, processor)

    causal = {}
    for variant in variants:
        print(f"causal variant start: {variant}", flush=True)
        model, processor, model_info = load_model(str(args.target_checkpoint), bf16=True)
        if str(getattr(model.config, "conversation_version", "")) != "plain":
            raise ValueError("target checkpoint must use the plain caption template")
        model.config.loss_chunk_size = 0
        edit_report = apply_model_edit(
            model,
            variant,
            first_layer=args.first_layer,
            last_layer=args.last_layer,
            alpha=args.alpha,
            ridge_epsilon=args.ridge_epsilon,
            random_seed=args.random_seed,
        )
        attention = evaluate_attention(
            model,
            processor,
            args.attention_eval_set,
            args.attention_samples,
        )
        captions = evaluate_captions(
            model,
            processor,
            args.caption_eval_set,
            args.caption_samples,
            args.max_target_tokens,
            args.max_new_tokens,
            args.bootstrap_resamples,
            args.bootstrap_seed,
        )
        result = {
            "variant": variant,
            "checkpoint": str(args.target_checkpoint.resolve()),
            "model_info": model_info,
            "edit": edit_report,
            "attention": attention,
            **captions,
            "max_cuda_memory_gb": torch.cuda.max_memory_allocated() / 2**30,
        }
        variant_dir = args.output_dir / variant
        variant_dir.mkdir(exist_ok=True)
        (variant_dir / "results.json").write_text(
            json.dumps(result, indent=2, ensure_ascii=False) + "\n"
        )
        causal[variant] = result
        print(f"causal variant complete: {variant}", flush=True)
        _delete_model(model, processor)

    combined = {
        "protocol": {
            "paper": "arXiv:2606.20419v1",
            "target_checkpoint": str(args.target_checkpoint.resolve()),
            "spectrum_models": {
                label: str(checkpoint) for label, checkpoint in args.spectrum_model
            },
            "attention_eval_set": str(args.attention_eval_set.resolve()),
            "caption_eval_set": str(args.caption_eval_set.resolve()),
            "attention_samples": args.attention_samples,
            "caption_samples": args.caption_samples,
            "edited_layers_1_based": [args.first_layer, args.last_layer],
            "alpha": args.alpha,
            "ridge_epsilon": args.ridge_epsilon,
            "random_seed": args.random_seed,
            "variants": list(variants),
            "selection": "paper-fixed replication settings; no tuning on native outcomes",
        },
        "spectra": spectra,
        "causal": causal,
    }
    (args.output_dir / "results.json").write_text(
        json.dumps(combined, indent=2, ensure_ascii=False) + "\n"
    )
    print(f"results={args.output_dir / 'results.json'}", flush=True)


if __name__ == "__main__":
    main()
