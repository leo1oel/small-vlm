"""Model-independent metrics and checkpoint hooks for Visual-Next evaluation.

Heavy checkpoint runners should use these functions after the existing inference
loader has produced hidden states/observations. No teacher model is loaded here.
The optional semantic caption scorer is an explicit plugin and must not be CLIP,
which remains independent training-teacher evidence rather than an evaluator.
"""

from __future__ import annotations

import hashlib
import importlib
import json
import math
from collections import Counter
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Any, Protocol

import numpy as np
import torch
import torch.nn.functional as F

from devtools.breen_probe_common import discrimination_metrics
from vlm.models.modeling_vlm import visual_next_representations

RESULT_SCHEMA = "small-vlm.visual-next-result/v1"
CAPTION_CONDITIONS = ("true", "swap", "blank", "shuffle")
ROLLOUT_DEPTHS = (2, 4, 8)
NCE_METRIC_KEYS = {
    "next_top1",
    "identity_top1",
    "reverse_top1",
    "next_margin",
    "next_nll",
    "identity_nll",
}
ROLLOUT_METRIC_KEYS = {
    "rollout_mse",
    "identity_mse",
    "improvement_vs_identity",
    "rollout_cosine",
}


class SemanticCaptionScorer(Protocol):
    name: str

    def __call__(self, image_paths: Sequence[str], captions: Sequence[str]) -> Sequence[float]: ...


def load_semantic_scorer(spec: str | None) -> SemanticCaptionScorer | None:
    """Load ``module:attribute`` only when explicitly requested; never downloads."""
    if spec is None:
        return None
    if "clip" in spec.casefold():
        raise ValueError("CLIP teacher must remain independent of the semantic evaluation scorer")
    module_name, separator, attr = spec.partition(":")
    if not separator:
        raise ValueError("semantic scorer must be module:attribute")
    scorer = getattr(importlib.import_module(module_name), attr)
    return scorer() if isinstance(scorer, type) else scorer


def effective_rank(representations: torch.Tensor) -> float:
    """Entropy effective rank of centered representation covariance."""
    if representations.ndim != 2 or representations.shape[0] < 2:
        raise ValueError("effective_rank requires an (N,D) tensor with N>=2")
    centered = representations.float() - representations.float().mean(0, keepdim=True)
    values = torch.linalg.svdvals(centered).square()
    total = values.sum()
    if not torch.isfinite(total) or total <= 0:
        return 0.0
    probabilities = values / total
    entropy = -(
        probabilities * probabilities.clamp_min(torch.finfo(probabilities.dtype).tiny).log()
    ).sum()
    return float(entropy.exp())


def representation_metrics(
    pre_head: torch.Tensor,
    post_head: torch.Tensor,
    paired_post_head: torch.Tensor | None = None,
) -> dict[str, Any]:
    """Effective rank pre/post plus centered discrimination on paired post views.

    NCE's pre/post dimensions usually match, so the pre-head rows are the default
    paired view. NextLat pre-head rows concatenate state+observation and therefore
    differ in width; its checkpoint runner must pass a second post-head view
    (for example, the fixed position-permuted control) explicitly.
    """
    if pre_head.ndim != 2 or post_head.ndim != 2 or pre_head.shape[0] != post_head.shape[0]:
        raise ValueError("pre/post representations must have aligned (N,D) rows")
    paired = pre_head if paired_post_head is None else paired_post_head
    if paired.shape != post_head.shape:
        raise ValueError("centered discrimination requires two paired post-width views")
    left = F.normalize(paired.float(), dim=-1)
    right = F.normalize(post_head.float(), dim=-1)
    return {
        "discrimination": discrimination_metrics(left, right),
        "effective_rank_pre": effective_rank(pre_head),
        "effective_rank_post": effective_rank(post_head),
    }


def checkpoint_representation_hook(
    head: torch.nn.Module,
    objective: str,
    current_hidden: torch.Tensor,
    next_observation: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Consume the core's evaluator-facing pre/post-head representation contract."""
    pre, post = visual_next_representations(head, objective, current_hidden, next_observation)
    return pre.detach().float(), post.detach().float()


def bootstrap_mean_ci(
    values: Sequence[float], *, seed: int = 20260730, samples: int = 2000, alpha: float = 0.05
) -> dict[str, float | int]:
    data = np.asarray(values, dtype=np.float64)
    if data.ndim != 1 or data.size < 2 or not np.isfinite(data).all():
        raise ValueError("bootstrap requires at least two finite paired values")
    rng = np.random.default_rng(seed)
    means = data[rng.integers(0, data.size, size=(samples, data.size))].mean(axis=1)
    return {
        "n": int(data.size),
        "mean": float(data.mean()),
        "ci_low": float(np.quantile(means, alpha / 2)),
        "ci_high": float(np.quantile(means, 1 - alpha / 2)),
    }


def caption_nll_gaps(
    records: Sequence[dict[str, float]], *, seed: int = 20260730, samples: int = 2000
) -> dict[str, dict[str, float | int]]:
    """Positive comparator-minus-true NLL means the image supports its caption."""
    if not records:
        raise ValueError("caption NLL records are empty")
    for index, record in enumerate(records):
        missing = sorted(set(CAPTION_CONDITIONS) - record.keys())
        if missing:
            raise ValueError(f"caption NLL record {index} missing {missing}")
    return {
        condition: bootstrap_mean_ci(
            [float(row[condition]) - float(row["true"]) for row in records],
            seed=seed + index,
            samples=samples,
        )
        for index, condition in enumerate(CAPTION_CONDITIONS[1:])
    }


def nce_controls(
    prediction: torch.Tensor, candidates: torch.Tensor, temperature: float = 0.07
) -> dict[str, float]:
    """Shifted-next retrieval plus identity-label and deterministic reverse controls."""
    if (
        prediction.ndim != 2
        or candidates.ndim != 2
        or prediction.shape[0] + 1 != candidates.shape[0]
    ):
        raise ValueError("NCE expects prediction (M-1,D) and candidates (M,D)")
    logits = F.normalize(prediction.float(), dim=-1) @ F.normalize(candidates.float(), dim=-1).t()
    logits = logits / temperature
    true = torch.arange(1, candidates.shape[0], device=logits.device)
    identity = torch.arange(prediction.shape[0], device=logits.device)
    reverse = true.flip(0)
    picked = logits.argmax(-1)
    true_score = logits.gather(1, true[:, None]).squeeze(1)
    hardest_wrong = (
        logits.masked_fill(F.one_hot(true, logits.shape[1]).bool(), -torch.inf).max(-1).values
    )
    return {
        "next_top1": float((picked == true).float().mean()),
        "identity_top1": float((picked == identity).float().mean()),
        "reverse_top1": float((picked == reverse).float().mean()),
        "next_margin": float((true_score - hardest_wrong).mean()),
        "next_nll": float(F.cross_entropy(logits, true)),
        "identity_nll": float(F.cross_entropy(logits, identity)),
    }


def nextlat_rollout_metrics(
    transition: torch.nn.Module,
    hidden: torch.Tensor,
    observations: torch.Tensor,
    depths: Sequence[int] = ROLLOUT_DEPTHS,
) -> dict[str, dict[str, float]]:
    """Roll the trained transition recursively and compare against identity state."""
    if hidden.ndim != 2 or observations.ndim != 2 or hidden.shape[0] != observations.shape[0]:
        raise ValueError("rollout expects aligned hidden/observation (T,D) sequences")
    step: Callable[[torch.Tensor, torch.Tensor], torch.Tensor] = getattr(
        transition, "transition", transition
    )
    output: dict[str, dict[str, float]] = {}
    with torch.no_grad():
        for depth in depths:
            if depth <= 0 or hidden.shape[0] <= depth:
                raise ValueError(f"rollout depth {depth} requires sequence length > {depth}")
            predictions = []
            for start in range(hidden.shape[0] - depth):
                state = hidden[start : start + 1]
                for offset in range(1, depth + 1):
                    observation = observations[start + offset : start + offset + 1].to(
                        device=state.device, dtype=state.dtype
                    )
                    next_state = step(state, observation)
                    if next_state.shape != state.shape or next_state.device != state.device:
                        raise ValueError("NextLat transition changed state shape or device")
                    state = next_state
                predictions.append(state.squeeze(0))
            prediction = torch.stack(predictions).float()
            target = hidden[depth:].float()
            identity = hidden[:-depth].float()
            rollout_mse = F.mse_loss(prediction, target)
            identity_mse = F.mse_loss(identity, target)
            output[str(depth)] = {
                "rollout_mse": float(rollout_mse),
                "identity_mse": float(identity_mse),
                "improvement_vs_identity": float(identity_mse - rollout_mse),
                "rollout_cosine": float(F.cosine_similarity(prediction, target).mean()),
            }
    return output


def generated_caption_distinctness(captions: Sequence[str]) -> dict[str, float | int]:
    if not captions:
        raise ValueError("captions are empty")
    normalized = [" ".join(caption.casefold().split()) for caption in captions]
    tokens = [caption.split() for caption in normalized]
    unigrams = [token for row in tokens for token in row]
    bigrams = [pair for row in tokens for pair in zip(row, row[1:])]
    return {
        "n": len(captions),
        "unique_caption_fraction": len(set(normalized)) / len(normalized),
        "distinct_1": len(set(unigrams)) / len(unigrams) if unigrams else 0.0,
        "distinct_2": len(set(bigrams)) / len(bigrams) if bigrams else 0.0,
        "most_common_caption_fraction": Counter(normalized).most_common(1)[0][1] / len(normalized),
    }


def generate_panel_captions(
    model: Any,
    processor: Any,
    image_paths: Sequence[str],
    *,
    prompt: str = "Describe the image precisely.",
    max_new_tokens: int = 64,
) -> list[str]:
    """Greedy caption hook using the repository's prompt/media inference path."""
    from vlm.inference.eval import generate_response

    return [
        generate_response(
            model,
            processor,
            query=prompt,
            images=image_path,
            temperature=0.0,
            do_sample=False,
            num_beams=1,
            max_new_tokens=max_new_tokens,
        )
        for image_path in image_paths
    ]


def metric_gates(metrics: dict[str, Any], objective: str) -> dict[str, bool]:
    """Conservative pre-training gates; all must pass before benchmark-free selection."""
    disc = metrics["representations"]["discrimination"]
    gaps = metrics["caption_nll_gaps"]
    rollout = metrics.get("nextlat_rollout")
    return {
        "centered_discrimination": disc["self_centered"] > disc["cross_centered"],
        "retrieval_above_chance": disc["retrieval_top1_centered"] > disc["chance_top1"],
        "effective_rank_nontrivial": metrics["representations"]["effective_rank_post"] >= 2.0,
        "all_caption_gap_ci_positive": all(gap["ci_low"] > 0 for gap in gaps.values()),
        "nextlat_beats_identity": objective != "nextlat"
        or (
            rollout is not None
            and all(depth["improvement_vs_identity"] > 0 for depth in rollout.values())
        ),
    }


def panel_sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def build_result(
    *,
    checkpoint: str,
    panel_sha256: str,
    split: str,
    objective: str,
    n_examples: int,
    metrics: dict[str, Any],
    scorer: str | None,
) -> dict[str, Any]:
    result = {
        "schema": RESULT_SCHEMA,
        "checkpoint": checkpoint,
        "panel_sha256": panel_sha256,
        "split": split,
        "objective": objective,
        "n_examples": n_examples,
        "semantic_scorer": scorer,
        "metrics": metrics,
        "gates": metric_gates(metrics, objective),
    }
    validate_result(result)
    return result


def validate_result(result: dict[str, Any]) -> None:
    expected = {
        "schema",
        "checkpoint",
        "panel_sha256",
        "split",
        "objective",
        "n_examples",
        "semantic_scorer",
        "metrics",
        "gates",
    }
    if set(result) != expected or result.get("schema") != RESULT_SCHEMA:
        raise ValueError("unstable or unsupported Visual-Next result schema")
    if result["split"] not in {"quick-64", "full-256"}:
        raise ValueError("result split must be quick-64 or full-256")
    expected_n = 64 if result["split"] == "quick-64" else 256
    if result["n_examples"] != expected_n:
        raise ValueError(f"{result['split']} requires n_examples={expected_n}")
    objective = result["objective"]
    if objective not in {"next_nce", "nextlat"}:
        raise ValueError("objective must be next_nce or nextlat")
    required_metrics = {"representations", "caption_nll_gaps", "caption_distinctness"}
    missing = sorted(required_metrics - result["metrics"].keys())
    if missing:
        raise ValueError(f"result metrics missing {missing}")
    allowed_metrics = required_metrics | {"semantic_caption"}
    objective_key = "nce" if objective == "next_nce" else "nextlat_rollout"
    allowed_metrics.add(objective_key)
    if set(result["metrics"]) != allowed_metrics and set(result["metrics"]) != (
        allowed_metrics - {"semantic_caption"}
    ):
        raise ValueError("unstable objective metric schema")
    digest = result["panel_sha256"]
    try:
        int(digest, 16)
    except (TypeError, ValueError) as error:
        raise ValueError("panel_sha256 must be a hexadecimal SHA-256") from error
    if len(digest) != 64:
        raise ValueError("panel_sha256 must be a hexadecimal SHA-256")
    representations = result["metrics"]["representations"]
    if (
        set(representations)
        != {
            "discrimination",
            "effective_rank_pre",
            "effective_rank_post",
        }
        or representations["discrimination"].get("n_images") != expected_n
    ):
        raise ValueError("representation metrics have an unstable schema or wrong sample count")
    gaps = result["metrics"]["caption_nll_gaps"]
    if set(gaps) != set(CAPTION_CONDITIONS[1:]) or any(
        set(gap) != {"n", "mean", "ci_low", "ci_high"} or gap["n"] != expected_n
        for gap in gaps.values()
    ):
        raise ValueError("caption NLL gap schema/count is invalid")
    distinctness = result["metrics"]["caption_distinctness"]
    if (
        set(distinctness)
        != {
            "n",
            "unique_caption_fraction",
            "distinct_1",
            "distinct_2",
            "most_common_caption_fraction",
        }
        or distinctness["n"] != expected_n
    ):
        raise ValueError("caption distinctness schema/count is invalid")
    if objective == "next_nce" and set(result["metrics"]["nce"]) != NCE_METRIC_KEYS:
        raise ValueError("NCE control schema is incomplete")
    if objective == "nextlat":
        rollout = result["metrics"]["nextlat_rollout"]
        if set(rollout) != {str(depth) for depth in ROLLOUT_DEPTHS} or any(
            set(depth_metrics) != ROLLOUT_METRIC_KEYS for depth_metrics in rollout.values()
        ):
            raise ValueError("NextLat rollout schema must contain complete d=2/4/8 metrics")
    recomputed_gates = metric_gates(result["metrics"], objective)
    if result["gates"] != recomputed_gates:
        raise ValueError("result gates do not match recomputed metric gates")
    for value in _walk_numbers(result["metrics"]):
        if not math.isfinite(value):
            raise ValueError("result metrics must be finite")


def _walk_numbers(value: Any):
    if isinstance(value, dict):
        for child in value.values():
            yield from _walk_numbers(child)
    elif isinstance(value, (list, tuple)):
        for child in value:
            yield from _walk_numbers(child)
    elif isinstance(value, (int, float)) and not isinstance(value, bool):
        yield float(value)


def append_result(path: Path, result: dict[str, Any]) -> None:
    validate_result(result)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a") as stream:
        stream.write(json.dumps(result, sort_keys=True) + "\n")
