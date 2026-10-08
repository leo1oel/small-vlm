"""CPU-only contracts for the oracle ROI SDPA intervention."""

from types import SimpleNamespace

import pytest
import torch
import torch.nn.functional as F
from caption_shape_roi import ReaderSDPAIntervention, shape_key_masks


class Attention(torch.nn.Module):
    def __init__(self, layer_idx):
        super().__init__()
        self.layer_idx = layer_idx
        self._source_conditional_separate_sources = True

    def forward(self, x, k, v, mask):
        a = F.scaled_dot_product_attention(x, k, v, attn_mask=mask, dropout_p=0.0)
        b = F.scaled_dot_product_attention(x, k, v, attn_mask=mask, dropout_p=0.0)
        return a + b


def model():
    layers = [SimpleNamespace(self_attn=Attention(i)) for i in range(28)]
    return SimpleNamespace(model=SimpleNamespace(layers=layers))


def test_asymmetric_replacement_changes_only_last_row_and_preserves_norm_and_masked_keys():
    torch.manual_seed(3)
    m = model()
    q = torch.randn(1, 2, 5, 4)
    k = torch.randn(1, 2, 5, 4)
    v = torch.randn(1, 2, 5, 4)
    mask = torch.ones(1, 1, 5, 5, dtype=torch.bool)
    keys = torch.tensor([True, False, True, False, False])
    base = m.model.layers[21].self_attn(q, k, v, mask)
    with ReaderSDPAIntervention(m, keys):
        changed = m.model.layers[21].self_attn(q, k, v, mask)
    assert torch.equal(base[:, :, :-1], changed[:, :, :-1])
    assert not torch.equal(base[:, :, -1], changed[:, :, -1])
    original_reader = F.scaled_dot_product_attention(q, k, v, attn_mask=mask, dropout_p=0.0)
    native = original_reader
    torch.testing.assert_close(
        (changed - native)[:, :, -1].norm(), original_reader[:, :, -1].norm()
    )
    v2 = v.clone()
    v2[:, :, ~keys] += 1000
    with ReaderSDPAIntervention(m, keys):
        changed2 = m.model.layers[21].self_attn(q, k, v2, mask)
    native2 = F.scaled_dot_product_attention(q, k, v2, attn_mask=mask, dropout_p=0.0)
    reader = (changed - native)[:, :, -1].flatten()
    reader2 = (changed2 - native2)[:, :, -1].flatten()
    # Excluded values can alter the requested original total norm, but not the
    # ROI message direction: they never enter the alternate attention.
    torch.testing.assert_close(
        F.cosine_similarity(reader, reader2, dim=0), torch.tensor(1.0), atol=1e-6, rtol=0
    )


def test_self_is_exact_and_cleanup_occurs_after_exception():
    m = model()
    q = torch.randn(1, 2, 1, 4)
    k = torch.randn(1, 2, 5, 4)
    v = torch.randn_like(k)
    mask = torch.ones(1, 1, 1, 5, dtype=torch.bool)
    original = F.scaled_dot_product_attention
    base = m.model.layers[21].self_attn(q, k, v, mask)
    with ReaderSDPAIntervention(m, torch.ones(5, dtype=torch.bool)):
        assert torch.equal(base, m.model.layers[21].self_attn(q, k, v, mask))
    with pytest.raises(RuntimeError):
        with ReaderSDPAIntervention(m, torch.zeros(5, dtype=torch.bool)):
            m.model.layers[21].self_attn(q, k, v, mask)
    assert F.scaled_dot_product_attention is original
    assert not m.model.layers[21].self_attn._forward_hooks
    assert not m.model.layers[21].self_attn._forward_pre_hooks


def test_shape_masks_use_xy_positions_not_patch_order():
    xy = torch.tensor([[x, y] for y in range(16) for x in range(16)])[torch.randperm(256)]
    image_mask = torch.cat(
        (torch.tensor([False]), torch.ones(256, dtype=torch.bool), torch.tensor([False]))
    )[None]
    batch = SimpleNamespace(image_position_ids=[xy], image_mask=image_mask)
    circle = {"subject": "the circle", "geometry": {"center": [32, 32], "half_extent": 20}}
    square = {"subject": "the square", "geometry": {"center": [224, 224], "half_extent": 20}}
    masks = shape_key_masks(batch, circle, square)
    assert masks["own_roi"].any() and masks["other_shape_roi"].any()
    assert not bool((masks["own_roi"] & masks["other_shape_roi"]).any())
    assert torch.equal(masks["self"], image_mask[0])
