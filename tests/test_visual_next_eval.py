"""CPU contracts for the sealed Visual-Next panel and evaluator metrics."""

import copy
import json
from pathlib import Path

import numpy as np
import pytest
import torch
from PIL import Image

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
from devtools.visual_next_panel import (
    PANEL_SCHEMA,
    build_panel,
    image_sha256,
    perceptual_hash,
    validate_panel,
)
from vlm.models.modeling_vlm import NextLatTransition


def _write_inventory(root: Path, count: int = 8) -> Path:
    rng = np.random.default_rng(41)
    rows = []
    for index in range(count):
        # Independent noise avoids accidental near-duplicate pHashes while
        # retaining deterministic fixture bytes.
        pixels = rng.integers(0, 256, size=(48, 48, 3), dtype=np.uint8)
        image = root / f"image-{index}.png"
        Image.fromarray(pixels).save(image)
        rows.append(
            {
                "id": f"local-{index}",
                "image": image.name,
                "provenance": {
                    "source": "locally-curated",
                    "source_id": f"record-{index}",
                    "license": "CC-BY-4.0",
                    "uri": f"https://example.invalid/{index}",
                },
                "caption": f"A deterministic scene number {index} with colored texture",
                "qa": [
                    {
                        "question": "Which record is shown?",
                        "choices": [str(index), "other-a", "other-b", "other-c"],
                        "answer_index": 0,
                    },
                    {
                        "question": "Is this a single image?",
                        "choices": ["yes", "no", "audio", "video"],
                        "answer_index": 0,
                    },
                ],
            }
        )
    path = root / "candidates.jsonl"
    path.write_text("".join(json.dumps(row) + "\n" for row in rows))
    return path


def _empty_references(root: Path) -> list[Path]:
    paths = [root / "bee.jsonl", root / "clean-honey.jsonl"]
    for path in paths:
        path.write_text("")
    return paths


def test_panel_is_deterministic_balanced_and_deranged(tmp_path: Path):
    candidates = _write_inventory(tmp_path)
    references = _empty_references(tmp_path)
    first = build_panel(candidates, references, expected_count=8)
    second = build_panel(candidates, references, expected_count=8)
    assert json.dumps(first, sort_keys=True) == json.dumps(second, sort_keys=True)
    assert first["schema"] == PANEL_SCHEMA
    validate_panel(first, expected_count=8)
    ids = [row["id"] for row in first["examples"]]
    donors = [row["donor_id"] for row in first["examples"]]
    assert set(ids) == set(donors)
    assert all(left != right for left, right in zip(ids, donors, strict=True))
    assert all(row["splits"] == ["quick-64", "full-256"] for row in first["examples"])
    assert all(Path(row["image"]).is_absolute() for row in first["examples"])
    assert all(sorted(row["position_permutation"]) == list(range(16)) for row in first["examples"])
    assert all(
        sorted(row["content_permutation"]) == list(range(len(row["caption"].split())))
        for row in first["examples"]
    )
    positions = [item["answer_index"] for row in first["examples"] for item in row["qa"]]
    assert [positions.count(index) for index in range(4)] == [4, 4, 4, 4]


def test_panel_rejects_reference_exact_duplicate(tmp_path: Path):
    candidates = _write_inventory(tmp_path)
    rows = [json.loads(line) for line in candidates.read_text().splitlines()]
    image = tmp_path / rows[0]["image"]
    references = _empty_references(tmp_path)
    references[0].write_text(
        json.dumps({"image_sha256": image_sha256(image), "perceptual_hash": perceptual_hash(image)})
        + "\n"
    )
    with pytest.raises(ValueError, match="exact duplicate"):
        build_panel(candidates, references, expected_count=8)


def test_panel_rejects_near_duplicate_and_forbidden_source(tmp_path: Path):
    candidates = _write_inventory(tmp_path)
    rows = [json.loads(line) for line in candidates.read_text().splitlines()]
    image = tmp_path / rows[0]["image"]
    references = _empty_references(tmp_path)
    references[0].write_text(
        json.dumps({"image_sha256": "0" * 64, "perceptual_hash": perceptual_hash(image)}) + "\n"
    )
    with pytest.raises(ValueError, match="near duplicate"):
        build_panel(candidates, references, expected_count=8)

    references = _empty_references(tmp_path)
    rows[0]["provenance"]["source"] = "HallusionBench-image"
    candidates.write_text("".join(json.dumps(row) + "\n" for row in rows))
    with pytest.raises(ValueError, match="forbidden final-benchmark"):
        build_panel(candidates, references, expected_count=8)


def test_formal_panel_fails_without_inputs_or_two_dedup_manifests(tmp_path: Path):
    missing = tmp_path / "missing.jsonl"
    with pytest.raises(ValueError, match="requires two distinct provided Bee and clean-Honey"):
        build_panel(missing, [])
    with pytest.raises(FileNotFoundError, match="manifest does not exist"):
        build_panel(missing, [tmp_path / "bee.jsonl", tmp_path / "honey.jsonl"])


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
