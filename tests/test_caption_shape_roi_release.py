"""Contracts for color-triggered ROI release."""

from types import SimpleNamespace

import pytest
import torch
import torch.nn.functional as F
from caption_shape_roi_release import ReleaseAfterColorIntervention


class Attention(torch.nn.Module):
    _source_conditional_separate_sources = True

    def forward(self, q, k, v, mask):
        a = F.scaled_dot_product_attention(q, k, v, attn_mask=mask)
        return a + F.scaled_dot_product_attention(q, k, v, attn_mask=mask)


class Model(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.model = SimpleNamespace(
            layers=[SimpleNamespace(self_attn=Attention()) for _ in range(28)]
        )

    def forward(self, input_ids, *, past_key_values=None):
        return input_ids


def test_release_only_on_cached_one_token_any_color_and_resets_on_prefill():
    m = Model()
    roi = torch.tensor([True, False])
    full = torch.ones(2, dtype=torch.bool)
    q = torch.randn(1, 1, 1, 3)
    k = torch.randn(1, 1, 2, 3)
    v = torch.randn_like(k)
    mask = torch.ones(1, 1, 1, 2, dtype=torch.bool)
    native = m.model.layers[21].self_attn(q, k, v, mask)
    with ReleaseAfterColorIntervention(m, roi, full, {7, 8}) as intervention:
        m(torch.tensor([[7]]))
        assert not intervention.released
        m(torch.tensor([[1, 7]]), past_key_values=object())
        assert not intervention.released
        m(torch.tensor([[8]]), past_key_values=object())
        assert intervention.released and torch.equal(intervention.keys, full)
        assert intervention.switch_token_id == 8
        torch.testing.assert_close(m.model.layers[21].self_attn(q, k, v, mask), native)
        m(torch.tensor([[3]]), past_key_values=object())
        assert intervention.post_release_tokens == [3]
        m(torch.tensor([[1, 2]]))
        assert not intervention.released and torch.equal(intervention.keys, roi)


def test_exception_cleans_model_attention_and_sdpa_hooks():
    m = Model()
    original = F.scaled_dot_product_attention
    with pytest.raises(ValueError):
        with ReleaseAfterColorIntervention(m, torch.tensor([True]), torch.tensor([True]), {7}):
            raise ValueError("boom")
    assert F.scaled_dot_product_attention is original
    assert not m._forward_pre_hooks
    assert all(
        not layer.self_attn._forward_hooks and not layer.self_attn._forward_pre_hooks
        for layer in m.model.layers
    )
