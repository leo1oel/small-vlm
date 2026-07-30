"""Sealed estimands, processed-patch controls, and immutable result storage."""

from __future__ import annotations

import fcntl
import hashlib
import json
import math
import os
import tempfile
from collections import Counter
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F

from devtools.breen_probe_common import discrimination_metrics
from devtools.visual_next_panel import fixed_patch_permutation, validate_sha256
from vlm.models.modeling_vlm import visual_next_representations

RESULT_SCHEMA = "small-vlm.visual-next-result/v2"
CONDITIONS = ("true", "swap", "blank", "content_shuffle", "position_shuffle")
BOOTSTRAP_SEED = 20260730
BOOTSTRAP_SAMPLES = 2000
ROLLOUT_DEPTHS = (1, 2, 4, 8)
SEMANTIC_SCORERS: dict[str, dict[str, str]] = {}


def processed_patch_conditions(
    patches: torch.Tensor,
    positions: torch.Tensor,
    donor_patches: torch.Tensor,
    donor_positions: torch.Tensor,
    *,
    content_seed: int,
    position_seed: int,
) -> dict[str, tuple[torch.Tensor, torch.Tensor]]:
    """Construct controls after resize/patchification, never by shuffling words."""
    if patches.ndim != 2 or positions.shape != (patches.shape[0], 2):
        raise ValueError("native patches/positions must be (N,D)/(N,2)")
    content_order = torch.tensor(
        fixed_patch_permutation(patches.shape[0], content_seed), device=patches.device
    )
    position_order = torch.tensor(
        fixed_patch_permutation(positions.shape[0], position_seed), device=positions.device
    )
    return {
        "true": (patches, positions),
        "swap": (donor_patches, donor_positions),
        "blank": (torch.zeros_like(patches), positions),
        "content_shuffle": (patches[content_order], positions),
        "position_shuffle": (patches, positions[position_order]),
    }


def effective_rank(rows: torch.Tensor) -> float:
    centered = rows.float() - rows.float().mean(0, keepdim=True)
    values = torch.linalg.svdvals(centered).square()
    if rows.ndim != 2 or rows.shape[0] < 2 or values.sum() <= 0:
        return 0.0
    probabilities = values / values.sum()
    return float((-(probabilities * probabilities.clamp_min(1e-30).log()).sum()).exp())


def representation_summary(rows: torch.Tensor) -> dict[str, float]:
    values = rows.float()
    centered = values - values.mean(0, keepdim=True)
    spectrum = torch.linalg.svdvals(centered).square()
    total = spectrum.sum()
    normalized = F.normalize(values, dim=-1)
    similarities = normalized @ normalized.T
    off_diagonal = similarities[~torch.eye(len(values), dtype=torch.bool, device=values.device)]
    return {
        "effective_rank": effective_rank(values),
        "participation_ratio": float(total.square() / spectrum.square().sum().clamp_min(1e-30)),
        "total_variance": float(centered.square().sum() / max(len(values) - 1, 1)),
        "mean_feature_variance": float(centered.var(0, unbiased=len(values) > 1).mean()),
        "mean_offdiag_cosine": float(off_diagonal.mean()),
    }


def representation_metrics(
    prediction: torch.Tensor,
    realized_target: torch.Tensor,
    pre_head: torch.Tensor,
    post_head: torch.Tensor,
) -> dict[str, Any]:
    """Discriminate only same-width prediction/target; rank pre/post separately."""
    if prediction.shape != realized_target.shape or prediction.ndim != 2:
        raise ValueError("prediction and realized target must be paired, same-width (N,D)")
    return {
        "discrimination": discrimination_metrics(
            F.normalize(prediction.float(), dim=-1), F.normalize(realized_target.float(), dim=-1)
        ),
        "pre": representation_summary(pre_head),
        "post": representation_summary(post_head),
    }


def checkpoint_representation_hook(
    head: torch.nn.Module,
    objective: str,
    current_hidden: torch.Tensor,
    next_observation: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    observation = next_observation.to(device=current_hidden.device, dtype=current_hidden.dtype)
    parameters = list(head.parameters())
    if parameters and (
        parameters[0].device != current_hidden.device or parameters[0].dtype != current_hidden.dtype
    ):
        raise ValueError("visual-next head parameters do not match hidden dtype/device")
    pre, post = visual_next_representations(head, objective, current_hidden, observation)
    if post.device != current_hidden.device:
        raise ValueError("visual-next head changed device")
    return pre.detach().float(), post.detach().float()


def bootstrap_ci(
    values: Sequence[float], *, seed: int = BOOTSTRAP_SEED, samples: int = BOOTSTRAP_SAMPLES
) -> tuple[float, float]:
    data = np.asarray(values, dtype=np.float64)
    if data.size < 2 or not np.isfinite(data).all():
        raise ValueError("bootstrap needs at least two finite values")
    rng = np.random.default_rng(seed)
    means = data[rng.integers(0, data.size, (samples, data.size))].mean(1)
    return float(np.quantile(means, 0.025)), float(np.quantile(means, 0.975))


def bootstrap_mean_ci(
    values: Sequence[float],
    *,
    seed: int = BOOTSTRAP_SEED,
    samples: int = BOOTSTRAP_SAMPLES,
    alpha: float = 0.05,
) -> dict[str, float | int]:
    """Stable public helper retained for standalone evaluator consumers."""
    data = np.asarray(values, dtype=np.float64)
    if data.ndim != 1 or data.size < 2 or not np.isfinite(data).all():
        raise ValueError("bootstrap requires at least two finite paired values")
    rng = np.random.default_rng(seed)
    means = data[rng.integers(0, data.size, (samples, data.size))].mean(1)
    return {
        "n": int(data.size),
        "mean": float(data.mean()),
        "ci_low": float(np.quantile(means, alpha / 2)),
        "ci_high": float(np.quantile(means, 1 - alpha / 2)),
    }


def gap_estimands(
    records: Sequence[dict[str, tuple[float, int]]],
    *,
    seed: int = BOOTSTRAP_SEED,
    samples: int = BOOTSTRAP_SAMPLES,
) -> dict[str, Any]:
    """NLL tuples are (token-loss sum, valid-token count)."""
    output = {}
    for offset, condition in enumerate(CONDITIONS[1:]):
        sample_gaps = [
            row[condition][0] / row[condition][1] - row["true"][0] / row["true"][1]
            for row in records
        ]
        token_gap = sum(row[condition][0] for row in records) / sum(
            row[condition][1] for row in records
        ) - sum(row["true"][0] for row in records) / sum(row["true"][1] for row in records)
        low, high = bootstrap_ci(sample_gaps, seed=seed + offset, samples=samples)
        output[condition] = {
            "n": len(sample_gaps),
            "token_weighted_mean": token_gap,
            "sample_mean": float(np.mean(sample_gaps)),
            "sample_median": float(np.median(sample_gaps)),
            "positive_fraction": float(np.mean(np.asarray(sample_gaps) > 0)),
            "bootstrap_ci": [low, high],
        }
    return output


def qa_estimands(records: Sequence[dict[str, Sequence[bool]]]) -> dict[str, Any]:
    flattened = {
        condition: [value for row in records for value in row[condition]]
        for condition in CONDITIONS
    }
    true_accuracy = float(np.mean(flattened["true"]))
    return {
        condition: {
            "n_items": len(values),
            "accuracy": float(np.mean(values)),
            "visual_dependence": true_accuracy - float(np.mean(values))
            if condition != "true"
            else 0.0,
        }
        for condition, values in flattened.items()
    }


def nce_controls(
    prediction: torch.Tensor, candidates: torch.Tensor, temperature: float
) -> dict[str, float]:
    logits = F.normalize(prediction.float(), dim=-1) @ F.normalize(candidates.float(), dim=-1).T
    logits /= temperature
    true = torch.arange(1, candidates.shape[0], device=logits.device)
    identity = torch.arange(prediction.shape[0], device=logits.device)
    reverse = deranged_reverse_labels(true)
    picked = logits.argmax(1)
    true_score = logits.gather(1, true[:, None]).squeeze(1)
    hardest_wrong = (
        logits.masked_fill(F.one_hot(true, logits.shape[1]).bool(), -torch.inf).max(1).values
    )
    return {
        "n_pairs": prediction.shape[0],
        "candidate_count": candidates.shape[0],
        "random_top1_baseline": 1 / candidates.shape[0],
        "next_nll": float(F.cross_entropy(logits, true)),
        "identity_nll": float(F.cross_entropy(logits, identity)),
        "reverse_nll": float(F.cross_entropy(logits, reverse)),
        "next_top1": float((picked == true).float().mean()),
        "identity_top1": float((picked == identity).float().mean()),
        "reverse_top1": float((picked == reverse).float().mean()),
        "next_margin": float((true_score - hardest_wrong).mean()),
    }


def deranged_reverse_labels(true: torch.Tensor) -> torch.Tensor:
    reverse = true.flip(0)
    reverse = torch.where(reverse == true, torch.zeros_like(reverse), reverse)
    if bool((reverse == true).any()):
        raise AssertionError("NCE reverse control must be a derangement")
    return reverse


def nextlat_rollout_raw(
    transition: torch.nn.Module, hidden: torch.Tensor, observations: torch.Tensor
) -> dict[str, dict[str, Any]]:
    step: Callable[[torch.Tensor, torch.Tensor], torch.Tensor] = transition.transition  # type: ignore[attr-defined]
    output = {}
    with torch.no_grad():
        for depth in ROLLOUT_DEPTHS:
            rollout_errors, identity_errors, targets = [], [], []
            for start in range(hidden.shape[0] - depth):
                state = hidden[start : start + 1]
                for offset in range(1, depth + 1):
                    observation = observations[start + offset : start + offset + 1].to(
                        state.device, state.dtype
                    )
                    state = step(state, observation)
                target = hidden[start + depth : start + depth + 1]
                rollout_errors.append(float(F.smooth_l1_loss(state.float(), target.float())))
                identity_errors.append(
                    float(F.smooth_l1_loss(hidden[start : start + 1].float(), target.float()))
                )
                targets.append(target.squeeze(0).float().cpu().tolist())
            output[str(depth)] = {
                "rollout": rollout_errors,
                "identity": identity_errors,
                "targets": targets,
            }
    return output


def summarize_rollouts(per_image: Sequence[dict[str, dict[str, Any]]]) -> dict[str, Any]:
    output = {}
    for offset, depth in enumerate(ROLLOUT_DEPTHS):
        rollout = [value for image in per_image for value in image[str(depth)]["rollout"]]
        identity = [value for image in per_image for value in image[str(depth)]["identity"]]
        targets = np.asarray(
            [value for image in per_image for value in image[str(depth)]["targets"]],
            dtype=np.float64,
        )
        target_variance = float(np.var(targets, axis=0).mean())
        identity_normalized = [
            1 - left / max(right, 1e-12) for left, right in zip(rollout, identity, strict=True)
        ]
        variance_normalized = [left / max(target_variance, 1e-12) for left in rollout]
        identity_ci, variance_ci = _clustered_rollout_cis(
            per_image, str(depth), seed=BOOTSTRAP_SEED + offset
        )
        output[str(depth)] = {
            "n_pairs": len(rollout),
            "rollout_smooth_l1_mean": float(np.mean(rollout)),
            "identity_smooth_l1_mean": float(np.mean(identity)),
            "target_state_variance_mean": target_variance,
            "identity_normalized_improvement": float(np.mean(identity_normalized)),
            "target_variance_normalized_error": float(np.mean(variance_normalized)),
            "identity_normalized_bootstrap_ci": list(identity_ci),
            "target_variance_normalized_bootstrap_ci": list(variance_ci),
        }
    return output


def _clustered_rollout_cis(
    per_image: Sequence[dict[str, dict[str, Any]]],
    depth: str,
    *,
    seed: int,
    samples: int = BOOTSTRAP_SAMPLES,
) -> tuple[tuple[float, float], tuple[float, float]]:
    """Bootstrap panel images as clusters while retaining all within-image pairs."""
    identity_sums, rollout_sums, counts, target_rows = [], [], [], []
    for image in per_image:
        rollout = image[depth]["rollout"]
        identity = image[depth]["identity"]
        targets = image[depth]["targets"]
        identity_sums.append(
            sum(1 - left / max(right, 1e-12) for left, right in zip(rollout, identity, strict=True))
        )
        rollout_sums.append(sum(rollout))
        counts.append(len(rollout))
        target_rows.append(np.asarray(targets, dtype=np.float64))
    rng = np.random.default_rng(seed)
    selections = rng.integers(0, len(per_image), (samples, len(per_image)))
    selected_counts = np.asarray(counts)[selections].sum(1)
    identity_means = np.asarray(identity_sums)[selections].sum(1) / selected_counts
    variance_means = []
    for selection, count in zip(selections, selected_counts, strict=True):
        selected_targets = np.concatenate([target_rows[index] for index in selection])
        between_target_variance = float(np.var(selected_targets, axis=0).mean())
        rollout_mean = float(np.asarray(rollout_sums)[selection].sum() / count)
        variance_means.append(rollout_mean / max(between_target_variance, 1e-12))
    quantiles = (0.025, 0.975)
    return (
        tuple(float(value) for value in np.quantile(identity_means, quantiles)),
        tuple(float(value) for value in np.quantile(variance_means, quantiles)),
    )


def caption_degeneration(captions: Sequence[str]) -> dict[str, float | int]:
    normalized = [" ".join(caption.casefold().split()) for caption in captions]
    tokens = [caption.split() for caption in normalized]
    all_tokens = [token for caption in tokens for token in caption]
    bigrams = [pair for caption in tokens for pair in zip(caption, caption[1:])]
    trigrams = [
        tuple(caption[index : index + 3]) for caption in tokens for index in range(len(caption) - 2)
    ]
    lengths = [len(caption) for caption in tokens]
    prefix_duplicates = [
        any(
            index != other
            and candidate != normalized[other]
            and normalized[other].startswith(candidate)
            for other in range(len(normalized))
        )
        for index, candidate in enumerate(normalized)
    ]
    repeated = [
        len(row) >= 3
        and len({tuple(row[index : index + 3]) for index in range(len(row) - 2)}) < len(row) - 2
        for row in tokens
    ]
    failure_markers = ("error", "unable to", "cannot describe", "i can't", "i cannot")
    failures = [not row or any(marker in row for marker in failure_markers) for row in normalized]
    jaccards = []
    for left in range(len(tokens)):
        for right in range(left + 1, len(tokens)):
            union = set(tokens[left]) | set(tokens[right])
            jaccards.append(len(set(tokens[left]) & set(tokens[right])) / max(len(union), 1))
    return {
        "n": len(captions),
        "empty_fraction": float(np.mean([not caption for caption in tokens])),
        "unique_caption_fraction": len(set(normalized)) / len(normalized),
        "most_common_caption_fraction": Counter(normalized).most_common(1)[0][1] / len(normalized),
        "distinct_1": len(set(all_tokens)) / max(len(all_tokens), 1),
        "distinct_2": len(set(bigrams)) / max(len(bigrams), 1),
        "distinct_3": len(set(trigrams)) / max(len(trigrams), 1),
        "duplicate_fraction": 1 - len(set(normalized)) / len(normalized),
        "prefix_duplicate_fraction": float(np.mean(prefix_duplicates)),
        "repetition_fraction": float(np.mean(repeated)),
        "failure_fraction": float(np.mean(failures)),
        "self_similarity_jaccard_mean": float(np.mean(jaccards)),
        "self_similarity_jaccard_max": float(np.max(jaccards)),
        "length_mean": float(np.mean(lengths)),
        "length_median": float(np.median(lengths)),
        "length_zero_fraction": float(np.mean(np.asarray(lengths) == 0)),
    }


def atomic_write_result(path: Path, result: dict[str, Any]) -> None:
    validate_result(result)
    if path.exists():
        raise FileExistsError(f"immutable run result already exists: {path}")
    path.parent.mkdir(parents=True, exist_ok=True)
    descriptor, temporary_name = tempfile.mkstemp(prefix=f".{path.name}.", dir=path.parent)
    try:
        with os.fdopen(descriptor, "w") as stream:
            json.dump(result, stream, sort_keys=True)
            stream.write("\n")
            stream.flush()
            os.fsync(stream.fileno())
        os.link(temporary_name, path)
    finally:
        Path(temporary_name).unlink(missing_ok=True)


def collect_results(run_dir: Path, output: Path) -> None:
    rows = [json.loads(path.read_text()) for path in sorted(run_dir.glob("*.json"))]
    for row in rows:
        validate_result(row)
    output.parent.mkdir(parents=True, exist_ok=True)
    lock = output.with_suffix(output.suffix + ".lock")
    with lock.open("w") as lock_stream:
        fcntl.flock(lock_stream, fcntl.LOCK_EX)
        temporary = output.with_suffix(output.suffix + ".tmp")
        temporary.write_text("".join(json.dumps(row, sort_keys=True) + "\n" for row in rows))
        temporary.replace(output)


def validate_result(result: dict[str, Any]) -> None:
    expected_keys = {
        "schema",
        "provenance",
        "split",
        "panel_sha256",
        "processor_fingerprint",
        "estimator",
        "semantic_scorer",
        "successful_ids",
        "counts",
        "metrics",
    }
    if set(result) != expected_keys or result.get("schema") != RESULT_SCHEMA:
        raise ValueError("unsupported result schema")
    if result.get("split") not in {"quick-64", "full-256"}:
        raise ValueError("result split is invalid")
    expected = 64 if result["split"] == "quick-64" else 256
    counts = result.get("counts", {})
    if set(counts) != {"requested", "succeeded", "skipped", "failures"}:
        raise ValueError("result counts schema is invalid")
    if counts.get("requested") != expected or counts.get("succeeded") != expected:
        raise ValueError("result is incomplete; exact split success count required")
    if counts.get("skipped") or counts.get("failures"):
        raise ValueError("incomplete runs cannot emit formal results")
    successful_ids = result.get("successful_ids", [])
    if len(successful_ids) != expected or len(set(successful_ids)) != expected:
        raise ValueError("successful IDs do not match split")
    provenance = result.get("provenance", {})
    if set(provenance) != {
        "campaign",
        "arm",
        "objective",
        "observation",
        "stage",
        "step",
        "seed",
        "run_metadata_sha256",
        "checkpoint",
        "checkpoint_sha256",
        "checkpoint_manifest",
    }:
        raise ValueError("run provenance schema is incomplete")
    validate_sha256(result.get("panel_sha256"), "panel_sha256")
    validate_sha256(provenance.get("checkpoint_sha256"), "checkpoint_sha256")
    checkpoint_manifest = provenance.get("checkpoint_manifest")
    if (
        not isinstance(checkpoint_manifest, list)
        or not checkpoint_manifest
        or any(not isinstance(artifact, dict) for artifact in checkpoint_manifest)
        or checkpoint_manifest
        != sorted(checkpoint_manifest, key=lambda artifact: artifact.get("path", ""))
        or len({artifact.get("path") for artifact in checkpoint_manifest})
        != len(checkpoint_manifest)
        or any(
            set(artifact) != {"path", "size_bytes", "sha256"}
            or not isinstance(artifact["size_bytes"], int)
            or artifact["size_bytes"] < 0
            or validate_sha256(artifact["sha256"], "checkpoint artifact") != artifact["sha256"]
            for artifact in checkpoint_manifest
        )
        or sha256_json(checkpoint_manifest) != provenance["checkpoint_sha256"]
    ):
        raise ValueError("checkpoint artifact manifest is invalid")
    validate_sha256(provenance.get("run_metadata_sha256"), "run_metadata_sha256")
    processor = result.get("processor_fingerprint", {})
    processor_sha = validate_sha256(processor.get("sha256"), "processor_sha256")
    if processor_sha != sha256_json(
        {key: value for key, value in processor.items() if key != "sha256"}
    ):
        raise ValueError("processor fingerprint content hash mismatch")
    if result.get("semantic_scorer") is not None:
        raise ValueError("semantic scorer metrics are not implemented in result v2")
    if set(result.get("estimator", {})) != {"bootstrap_seed", "bootstrap_samples"}:
        raise ValueError("estimator schema is incomplete")
    metrics = result.get("metrics", {})
    if (
        set(metrics)
        != {
            "caption_nll_gaps",
            "qa",
            "representations",
            "objective",
            "caption_degeneration",
        }
        or set(metrics["caption_nll_gaps"]) != set(CONDITIONS[1:])
        or set(metrics["qa"]) != set(CONDITIONS)
    ):
        raise ValueError("preregistered metric schema is incomplete")
    gap_fields = {
        "n",
        "token_weighted_mean",
        "sample_mean",
        "sample_median",
        "positive_fraction",
        "bootstrap_ci",
    }
    for value in metrics["caption_nll_gaps"].values():
        if set(value) != gap_fields or value["n"] != expected or len(value["bootstrap_ci"]) != 2:
            raise ValueError("caption NLL estimand schema/count is invalid")
    for value in metrics["qa"].values():
        if (
            set(value) != {"n_items", "accuracy", "visual_dependence"}
            or value["n_items"] != 2 * expected
        ):
            raise ValueError("QA estimand schema/count is invalid")
    representation = metrics["representations"]
    if set(representation) != {"conditions", "corruption"} or set(representation["conditions"]) != {
        "true",
        "content_shuffle",
        "position_shuffle",
    }:
        raise ValueError("representation control schema is invalid")
    discrimination_fields = {
        "n_images",
        "chance_top1",
        "self_pooled",
        "cross_pooled",
        "self_minus_cross",
        "retrieval_top1",
        "median_rank",
        "q_spread_offdiag",
        "k_spread_offdiag",
        "self_centered",
        "cross_centered",
        "retrieval_top1_centered",
    }
    for value in representation["conditions"].values():
        if (
            set(value) != {"discrimination", "pre", "post"}
            or set(value["discrimination"]) != discrimination_fields
            or value["discrimination"]["n_images"] != expected
            or any(
                set(value[stage])
                != {
                    "effective_rank",
                    "participation_ratio",
                    "total_variance",
                    "mean_feature_variance",
                    "mean_offdiag_cosine",
                }
                for stage in ("pre", "post")
            )
        ):
            raise ValueError("representation estimand schema/count is invalid")
    corruption_fields = {
        "content_shuffle_gap",
        "position_shuffle_gap",
        "content_minus_position_gap",
        "content_to_position_gap_ratio",
    }
    if set(representation["corruption"]) != corruption_fields:
        raise ValueError("representation corruption schema is invalid")
    objective = metrics["objective"]
    if (
        set(objective) != {"conditions", "corruption"}
        or set(objective["conditions"])
        != {
            "true",
            "content_shuffle",
            "position_shuffle",
        }
        or set(objective["corruption"]) != corruption_fields
    ):
        raise ValueError("objective control schema is invalid")
    if provenance["objective"] == "next_nce":
        fields = {
            "n_pairs",
            "candidate_count_mean",
            "random_top1_baseline",
            "next_nll",
            "identity_nll",
            "reverse_nll",
            "next_top1",
            "identity_top1",
            "reverse_top1",
            "next_margin",
        }
        if any(
            set(value) != fields or value["n_pairs"] < expected
            for value in objective["conditions"].values()
        ):
            raise ValueError("NCE estimand schema/count is invalid")
    elif provenance["objective"] == "nextlat":
        rollout_fields = {
            "n_pairs",
            "rollout_smooth_l1_mean",
            "identity_smooth_l1_mean",
            "target_state_variance_mean",
            "identity_normalized_improvement",
            "target_variance_normalized_error",
            "identity_normalized_bootstrap_ci",
            "target_variance_normalized_bootstrap_ci",
        }
        if any(
            set(value) != {"1", "2", "4", "8"}
            or any(
                set(depth) != rollout_fields
                or depth["n_pairs"] < expected
                or len(depth["identity_normalized_bootstrap_ci"]) != 2
                or len(depth["target_variance_normalized_bootstrap_ci"]) != 2
                for depth in value.values()
            )
            for value in objective["conditions"].values()
        ):
            raise ValueError("NextLat rollout schema/count is invalid")
    else:
        raise ValueError("result objective is not a Visual-Next objective")
    degeneration = metrics["caption_degeneration"]
    if (
        set(degeneration)
        != {
            "n",
            "empty_fraction",
            "unique_caption_fraction",
            "most_common_caption_fraction",
            "distinct_1",
            "distinct_2",
            "distinct_3",
            "duplicate_fraction",
            "prefix_duplicate_fraction",
            "repetition_fraction",
            "failure_fraction",
            "self_similarity_jaccard_mean",
            "self_similarity_jaccard_max",
            "length_mean",
            "length_median",
            "length_zero_fraction",
        }
        or degeneration["n"] != expected
    ):
        raise ValueError("caption degeneration schema/count is invalid")
    for number in _numbers(result.get("metrics", {})):
        if not math.isfinite(number):
            raise ValueError("metrics must be finite")


def _numbers(value: Any):
    if isinstance(value, dict):
        for child in value.values():
            yield from _numbers(child)
    elif isinstance(value, list):
        for child in value:
            yield from _numbers(child)
    elif isinstance(value, int | float) and not isinstance(value, bool):
        yield float(value)


def sha256_json(value: Any) -> str:
    return hashlib.sha256(json.dumps(value, sort_keys=True, default=str).encode()).hexdigest()
