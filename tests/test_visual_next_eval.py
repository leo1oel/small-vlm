"""CPU contracts for Visual-Next controls, estimands, hooks, and storage."""

import json
from pathlib import Path

import pytest
import torch

from devtools.visual_next_eval import (
    CONDITIONS,
    RESULT_SCHEMA,
    _clustered_rollout_cis,
    atomic_write_result,
    caption_degeneration,
    checkpoint_representation_hook,
    deranged_reverse_labels,
    gap_estimands,
    nce_controls,
    processed_patch_conditions,
    qa_estimands,
    representation_metrics,
    sha256_json,
    summarize_rollouts,
)
from devtools.visual_next_probe import transition_controls
from vlm.models.modeling_vlm import NextLatTransition


def test_processed_patch_controls_are_distinct_and_variable_grid_safe():
    patches = torch.arange(35).reshape(7, 5).float()
    positions = torch.stack((torch.arange(7), torch.arange(7)), 1)
    donor = patches + 100
    controls = processed_patch_conditions(
        patches, positions, donor, positions.flip(0), content_seed=3, position_seed=5
    )
    assert set(controls) == set(CONDITIONS)
    assert torch.equal(controls["blank"][0], torch.zeros_like(patches))
    assert torch.equal(controls["content_shuffle"][1], positions)
    assert not torch.equal(controls["content_shuffle"][0], patches)
    assert torch.equal(controls["position_shuffle"][0], patches)
    assert not torch.equal(controls["position_shuffle"][1], positions)


def test_gap_and_qa_estimands_keep_both_shuffle_conditions():
    nll = []
    qa = []
    for _ in range(8):
        nll.append({name: (10.0 + index, 5) for index, name in enumerate(CONDITIONS)})
        qa.append({name: [name == "true", True] for name in CONDITIONS})
    gaps = gap_estimands(nll, samples=100)
    assert set(gaps) == set(CONDITIONS[1:])
    assert gaps["content_shuffle"]["sample_median"] != gaps["position_shuffle"]["sample_median"]
    assert gaps["swap"]["n"] == 8
    qa_metrics = qa_estimands(qa)
    assert qa_metrics["true"]["n_items"] == 16
    assert "visual_dependence" in qa_metrics["position_shuffle"]


def test_hook_casts_observation_before_transition_and_checks_head_dtype():
    transition = NextLatTransition(4, 2, 6).double()
    hidden = torch.randn(3, 4, dtype=torch.float64)
    observation = torch.randn(3, 2, dtype=torch.float32)
    pre, post = checkpoint_representation_hook(transition, "nextlat", hidden, observation)
    assert pre.dtype == torch.float32 and post.dtype == torch.float32
    with pytest.raises(ValueError, match="dtype/device"):
        checkpoint_representation_hook(transition.float(), "nextlat", hidden, observation)


def test_nextlat_collapse_controls_detect_identity_and_observation_use():
    hidden = torch.tensor([[0.0], [1.0], [3.0], [6.0]])
    observations = torch.tensor([[0.0], [1.0], [2.0], [3.0]])

    class Identity(torch.nn.Module):
        def transition(self, current, _observation):
            return current

    class UsesObservation(torch.nn.Module):
        def transition(self, current, observation):
            return current + observation

    collapsed = transition_controls(Identity(), hidden, observations)
    predictive = transition_controls(UsesObservation(), hidden, observations)
    assert collapsed["identity_normalized_improvement"] == 0.0
    assert collapsed["shuffle_observation_effect"] == 0.0
    assert predictive["true_smooth_l1"] == 0.0
    assert predictive["identity_normalized_improvement"] == 1.0
    assert predictive["shuffled_smooth_l1"] > predictive["true_smooth_l1"]
    assert predictive["shuffle_observation_effect"] > 0.0


def test_nextlat_delta_collapse_controls_use_normalized_delta_and_cross_image_shuffle():
    hidden = torch.tensor([[0.0], [1.0], [3.0], [6.0]])
    observations = torch.tensor([[0.0], [1.0], [1.0], [1.0]])
    shuffled = torch.tensor([[0.0], [-1.0], [-1.0], [-1.0]])

    class PredictsDelta(torch.nn.Module):
        def raw_delta(self, _current, observation):
            return observation

    metrics = transition_controls(
        PredictsDelta(),
        hidden,
        observations,
        nextlat_delta=True,
        shuffled_observations=shuffled,
    )
    assert metrics["zero_delta_smooth_l1"] > metrics["true_smooth_l1"]
    assert metrics["normalized_delta_improvement"] > 0
    assert metrics["true_target_cosine"] == pytest.approx(1.0)
    assert metrics["shuffled_target_cosine"] == pytest.approx(-1.0)
    assert metrics["true_shuffled_cosine_gap"] == pytest.approx(2.0)
    assert "identity_normalized_improvement" not in metrics


def test_nce_shortcut_and_caption_degeneration_metrics():
    candidates = torch.eye(4)
    metrics = nce_controls(candidates[1:], candidates, 0.01)
    assert metrics["next_top1"] == 1.0
    assert metrics["random_top1_baseline"] == 0.25
    assert "reverse_nll" in metrics
    for pair_count in (1, 3, 4):
        true = torch.arange(1, pair_count + 1)
        reverse = deranged_reverse_labels(true)
        assert not torch.any(reverse == true)
        expected = true.flip(0)
        expected = torch.where(expected == true, torch.zeros_like(expected), expected)
        assert torch.equal(reverse, expected)
    # Odd/even reversals must remain null controls, not retain a true label.
    for candidate_count in (4, 6):
        candidates = torch.eye(candidate_count)
        prediction = candidates[1:]
        metrics = nce_controls(prediction, candidates, 0.01)
        assert metrics["reverse_top1"] == 0.0
    assert nce_controls(torch.eye(2)[1:], torch.eye(2), 0.01)["reverse_top1"] == 0.0
    captions = caption_degeneration(["red car", "red car", "blue boat", ""])
    assert captions["empty_fraction"] == 0.25
    assert captions["most_common_caption_fraction"] == 0.5


def test_rollout_bootstrap_resamples_images_as_clusters():
    per_image = []
    for rollout, count in ((0.1, 1), (0.9, 7), (0.2, 2)):
        per_image.append(
            {
                "1": {
                    "rollout": [rollout] * count,
                    "identity": [1.0] * count,
                    "targets": [[float(len(per_image)), 1.0]] * count,
                }
            }
        )
    first = _clustered_rollout_cis(per_image, "1", seed=17, samples=200)
    second = _clustered_rollout_cis(per_image, "1", seed=17, samples=200)
    assert first == second
    assert first[0][0] < first[0][1]


def test_rollout_target_variance_is_between_states_not_within_vectors():
    per_image = []
    for state in (0.0, 2.0):
        per_image.append(
            {
                str(depth): {
                    "rollout": [0.5, 0.5],
                    "identity": [1.0, 1.0],
                    "targets": [[state, state], [state, state]],
                }
                for depth in (1, 2, 4, 8)
            }
        )
    summary = summarize_rollouts(per_image)
    assert summary["1"]["target_state_variance_mean"] == 1.0


def _result() -> dict:
    nll = [{name: (10.0 + index, 5) for index, name in enumerate(CONDITIONS)}] * 64
    qa_rows = [{name: [True, False] for name in CONDITIONS}] * 64
    rows = torch.eye(64)
    representations = representation_metrics(rows, rows, rows, rows)
    nce = {
        "n_pairs": 64,
        "candidate_count_mean": 4.0,
        "random_top1_baseline": 0.25,
        "next_nll": 0.1,
        "identity_nll": 1.0,
        "reverse_nll": 1.1,
        "next_top1": 1.0,
        "identity_top1": 0.0,
        "reverse_top1": 0.0,
        "next_margin": 0.5,
    }
    corruption = {
        "content_shuffle_gap": 0.0,
        "position_shuffle_gap": 0.0,
        "content_minus_position_gap": 0.0,
        "content_to_position_gap_ratio": 0.0,
    }
    checkpoint_manifest = [{"path": "fake", "size_bytes": 1, "sha256": "a" * 64}]
    return {
        "schema": RESULT_SCHEMA,
        "provenance": {
            "campaign": "visual-next-4m",
            "arm": "test",
            "objective": "next_nce",
            "observation": "native",
            "stage": "s1",
            "step": 1,
            "seed": 7,
            "run_metadata_sha256": "d" * 64,
            "checkpoint": "fixture",
            "checkpoint_sha256": sha256_json(checkpoint_manifest),
            "checkpoint_manifest": checkpoint_manifest,
        },
        "split": "quick-64",
        "panel_sha256": "b" * 64,
        "processor_fingerprint": {
            "class": "fixture",
            "sha256": sha256_json({"class": "fixture"}),
        },
        "estimator": {"bootstrap_seed": 1, "bootstrap_samples": 10},
        "semantic_scorer": None,
        "successful_ids": [str(index) for index in range(64)],
        "counts": {"requested": 64, "succeeded": 64, "skipped": 0, "failures": []},
        "metrics": {
            "caption_nll_gaps": gap_estimands(nll, samples=10),
            "qa": qa_estimands(qa_rows),
            "representations": {
                "conditions": {
                    name: representations
                    for name in ("true", "content_shuffle", "position_shuffle")
                },
                "corruption": corruption,
            },
            "objective": {
                "conditions": {
                    name: nce for name in ("true", "content_shuffle", "position_shuffle")
                },
                "corruption": corruption,
            },
            "caption_degeneration": caption_degeneration([f"caption {i}" for i in range(64)]),
        },
    }


def test_atomic_result_is_immutable(tmp_path: Path):
    path = tmp_path / "run.json"
    atomic_write_result(path, _result())
    assert json.loads(path.read_text())["counts"]["succeeded"] == 64
    with pytest.raises(FileExistsError, match="immutable"):
        atomic_write_result(path, _result())
