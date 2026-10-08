"""CPU checks for source-pixel box mapping and matched key controls."""

from types import SimpleNamespace

import pytest
import torch
from region_key_read_audit import region_keys


def test_region_keys_preserve_sequence_positions_and_match_control():
    xy = torch.tensor([[x, y] for y in range(4) for x in range(4)])
    image_mask = torch.tensor([[False] + [True] * 16 + [False] * 3])
    batch = SimpleNamespace(image_position_ids=[xy], image_mask=image_mask)
    masks, grid = region_keys(batch, (400, 200), (0, 0, 200, 100))
    assert grid == [4, 4]
    assert masks["roi"].nonzero().flatten().tolist() == [1, 2, 5, 6]
    assert int(masks["control"].sum()) == 4
    assert not bool((masks["roi"] & masks["control"]).any())
    assert torch.equal(masks["all"], image_mask[0])
    assert not bool(masks["control"][~image_mask[0]].any())


@pytest.mark.parametrize("bbox", [(0, 0, 1, 1), (0, 0, 400, 200)])
def test_region_keys_reject_empty_or_unmatchable_region(bbox):
    xy = torch.tensor([[x, y] for y in range(4) for x in range(4)])
    batch = SimpleNamespace(image_position_ids=[xy], image_mask=torch.ones(1, 16, dtype=torch.bool))
    with pytest.raises(ValueError, match="disjoint matched control"):
        region_keys(batch, (400, 200), bbox)
