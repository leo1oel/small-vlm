from __future__ import annotations

import pytest
import torch

from devtools.armc_next_embedding_shortcut_audit import (
    build_attention_mask,
    pair_subset_masks,
    selected_query_indices,
)


def test_attention_patterns_keep_only_the_intended_valid_keys() -> None:
    valid = torch.tensor([[True, True, True, False]])
    minimum = torch.finfo(torch.float32).min

    bidirectional = build_attention_mask(valid, torch.float32, "bidirectional")[0, 0]
    assert torch.equal(bidirectional[:, :3], torch.zeros(4, 3))
    assert torch.equal(bidirectional[:, 3], torch.full((4,), minimum))

    causal = build_attention_mask(valid, torch.float32, "causal")[0, 0]
    assert causal[0].tolist() == [0.0, minimum, minimum, minimum]
    assert causal[1].tolist() == [0.0, 0.0, minimum, minimum]
    assert causal[2].tolist() == [0.0, 0.0, 0.0, minimum]

    self_only = build_attention_mask(valid, torch.float32, "self_only")[0, 0]
    assert self_only[1].tolist() == [minimum, 0.0, minimum, minimum]


def test_attention_mask_rejects_unknown_pattern() -> None:
    with pytest.raises(ValueError, match="unknown image attention pattern"):
        build_attention_mask(torch.ones(1, 2, dtype=torch.bool), torch.float32, "prefix_lm")


def test_pair_subsets_partition_raster_transitions() -> None:
    subsets = pair_subset_masks(12, 4, torch.device("cpu"))
    assert subsets["all"].sum().item() == 11
    assert subsets["row_boundary"].nonzero(as_tuple=True)[0].tolist() == [3, 7]
    assert not bool((subsets["within_row"] & subsets["row_boundary"]).any())
    assert torch.equal(subsets["within_row"] | subsets["row_boundary"], subsets["all"])


def test_selected_queries_include_within_row_and_boundaries_without_last_patch() -> None:
    selected = selected_query_indices(14, 14)
    assert selected.numel() == 8
    assert bool((selected < 14 * 14 - 1).all())
    boundary = (selected + 1).remainder(14) == 0
    assert boundary.sum().item() == 4
    assert (~boundary).sum().item() == 4
