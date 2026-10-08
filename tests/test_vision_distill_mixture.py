from itertools import repeat

import torch

from vlm.data.vision_distill_mixture import (
    BalancedVisionDistillLoader,
    _distributed_rank_world,
    balanced_image_quotas,
    balanced_source_totals,
)

_FIELDS = (
    "pixel_patches",
    "teacher_patches",
    "pixel_attention_mask",
    "spatial_shapes",
    "mrope_coords",
)


def _source(value: int, source_batch_size: int = 2):
    batch = {
        field: torch.full((source_batch_size, 1), value, dtype=torch.int64) for field in _FIELDS
    }
    return repeat(batch)


def test_three_source_remainder_rotates_to_exact_balance() -> None:
    names = ("imagenet", "dcvlm", "cc12m")
    assert balanced_image_quotas(names, 8, 0) == {"imagenet": 3, "dcvlm": 3, "cc12m": 2}
    assert balanced_image_quotas(names, 8, 1) == {"imagenet": 3, "dcvlm": 2, "cc12m": 3}
    assert balanced_image_quotas(names, 8, 2) == {"imagenet": 2, "dcvlm": 3, "cc12m": 3}
    assert balanced_source_totals(names, 8, 3) == {"imagenet": 8, "dcvlm": 8, "cc12m": 8}


def test_balanced_loader_slices_source_batches_by_image_rows() -> None:
    loader = BalancedVisionDistillLoader(
        {
            "imagenet": _source(1),
            "dcvlm": _source(2),
            "cc12m": _source(3),
        },
        batch_size=8,
    )
    iterator = iter(loader)
    expected_counts = (
        {1: 3, 2: 3, 3: 2},
        {1: 3, 2: 2, 3: 3},
        {1: 2, 2: 3, 3: 3},
    )
    for expected in expected_counts:
        batch = next(iterator)
        assert set(batch) == set(_FIELDS)
        assert all(value.shape == (8, 1) for value in batch.values())
        values, counts = torch.unique(batch["pixel_patches"], return_counts=True)
        assert dict(zip(values.tolist(), counts.tolist(), strict=True)) == expected
    assert loader.source_counts == {"imagenet": 8, "dcvlm": 8, "cc12m": 8}


def test_full_training_contract_keeps_total_compute_fixed() -> None:
    totals = balanced_source_totals(("imagenet", "dcvlm", "cc12m"), 128, 25_040)
    assert sum(totals.values()) == 128 * 25_040
    assert max(totals.values()) - min(totals.values()) == 1


def test_rank_sharding_is_available_before_process_group_initialization(monkeypatch) -> None:
    monkeypatch.setenv("RANK", "3")
    monkeypatch.setenv("WORLD_SIZE", "4")
    assert _distributed_rank_world() == (3, 4)
