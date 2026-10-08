"""Asymmetric and reordered grid tests for natural oracle regions."""

from types import SimpleNamespace

import pytest
import torch
from caption_natural_roi import box_mask


def test_nonsquare_reordered_xy_and_text_rows():
    # 3 columns x 2 rows, deliberately not raster-ordered, with interspersed text.
    batch = SimpleNamespace(
        image_position_ids=[torch.tensor([[2, 1], [0, 0], [1, 1], [2, 0], [0, 1], [1, 0]])],
        image_mask=torch.tensor([[False, True, True, False, True, True, True, True, False]]),
    )
    result = box_mask(batch, [[0.6, 0.5, 1.0, 1.0], [0, 0, 0.34, 0.5]])
    assert result.tolist() == [False, True, True, False, False, False, False, False, False]
    assert box_mask(batch, [[0.34, 0, 0.66, 1]]).nonzero().flatten().tolist() == [4, 7]


def test_missing_grid_cell_is_rejected():
    batch = SimpleNamespace(
        image_position_ids=[torch.tensor([[0, 0], [2, 0]])],
        image_mask=torch.ones(1, 2, dtype=torch.bool),
    )
    with pytest.raises(ValueError, match="dense"):
        box_mask(batch, [[0, 0, 1, 1]])
