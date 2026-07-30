"""CPU contracts for the sealed Visual-Next panel and evaluator metrics."""

import copy

import pytest
import torch

from devtools.visual_next_eval import (
    RESULT_SCHEMA,
    bootstrap_mean_ci,
    build_result,
    caption_nll_gaps,
    checkpoint_representation_hook,
    effective_rank,
    generated_caption_distinctness,
    nce_controls,
    nextlat_rollout_metrics,
    representation_metrics,
    validate_result,
)
from vlm.models.modeling_vlm import NextLatTransition


def test_representation_metrics_effective_rank_and_core_hook():
    torch.manual_seed(0)
    reps = torch.eye(4)
    metrics = representation_metrics(reps, reps)
    assert metrics["discrimination"]["retrieval_top1_centered"] == 1.0
    assert metrics["effective_rank_post"] == pytest.approx(3.0, rel=1e-5)
    assert effective_rank(torch.ones(4, 3)) == 0.0

    transition = NextLatTransition(4, 2, 6)
    hidden = torch.randn(3, 4)
    observation = torch.randn(3, 2)
    pre, post = checkpoint_representation_hook(transition, "nextlat", hidden, observation)
    assert pre.shape == (3, 6) and post.shape == (3, 4)
    assert not pre.requires_grad and not post.requires_grad


def test_bootstrap_caption_gaps_and_nce_controls_are_deterministic():
    ci = bootstrap_mean_ci([1.0, 2.0, 3.0], samples=100)
    assert ci == bootstrap_mean_ci([1.0, 2.0, 3.0], samples=100)
    gaps = caption_nll_gaps(
        [
            {"true": 1.0, "swap": 2.0, "blank": 3.0, "shuffle": 4.0},
            {"true": 1.5, "swap": 2.5, "blank": 3.5, "shuffle": 4.5},
        ],
        samples=100,
    )
    assert all(gap["ci_low"] > 0 for gap in gaps.values())

    candidates = torch.eye(4)
    prediction = candidates[1:].clone()
    controls = nce_controls(prediction, candidates, temperature=0.01)
    assert controls["next_top1"] == 1.0
    assert controls["identity_top1"] == 0.0
    assert controls["next_nll"] < controls["identity_nll"]


class _AddObservation(torch.nn.Module):
    def transition(self, hidden: torch.Tensor, observation: torch.Tensor) -> torch.Tensor:
        return hidden + observation


def test_nextlat_rollout_beats_identity_at_d2_d4_d8():
    hidden = torch.arange(10, dtype=torch.float32).unsqueeze(1)
    observations = torch.ones_like(hidden)
    metrics = nextlat_rollout_metrics(_AddObservation(), hidden, observations)
    assert set(metrics) == {"2", "4", "8"}
    assert all(row["rollout_mse"] == 0.0 for row in metrics.values())
    assert all(row["improvement_vs_identity"] > 0 for row in metrics.values())


def test_result_schema_stability_gates_and_caption_distinctness():
    representations = representation_metrics(torch.eye(64), torch.eye(64))
    nll_rows = [{"true": 1.0, "swap": 2.0, "blank": 2.0, "shuffle": 2.0} for _ in range(64)]
    gaps = caption_nll_gaps(nll_rows, samples=100)
    nce = nce_controls(torch.eye(4)[1:], torch.eye(4), temperature=0.01)
    metrics = {
        "representations": representations,
        "caption_nll_gaps": gaps,
        "nce": nce,
        "caption_distinctness": generated_caption_distinctness(
            [f"generated caption number {index}" for index in range(64)]
        ),
    }
    result = build_result(
        checkpoint="checkpoint-1000",
        panel_sha256="a" * 64,
        split="quick-64",
        objective="next_nce",
        n_examples=64,
        metrics=metrics,
        scorer=None,
    )
    assert result["schema"] == RESULT_SCHEMA
    assert all(result["gates"].values())
    validate_result(result)
    unstable = copy.deepcopy(result)
    unstable["unexpected"] = True
    with pytest.raises(ValueError, match="unstable"):
        validate_result(unstable)
