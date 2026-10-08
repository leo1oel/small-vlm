"""An anisotropic O distinguishes post-O from pre-O norm matching."""

from types import SimpleNamespace

import pytest
import torch
import torch.nn.functional as F
from caption_roi_post_o import PostOIntervention
from caption_shape_roi import ReaderSDPAIntervention


class Attention(torch.nn.Module):
    _source_conditional_separate_sources = True

    def __init__(self):
        super().__init__()
        self.conditional_image_o_proj = torch.nn.Linear(2, 2, bias=False)
        with torch.no_grad():
            self.conditional_image_o_proj.weight.copy_(torch.diag(torch.tensor([10.0, 1.0])))

    def forward(self, q, k, v, mask):
        F.scaled_dot_product_attention(q, k, v, attn_mask=mask)
        image = F.scaled_dot_product_attention(q, k, v, attn_mask=mask)
        return self.conditional_image_o_proj(image.transpose(1, 2).reshape(1, q.shape[2], 2))


def test_post_o_matches_norm_preserves_direction_and_other_rows():
    m = SimpleNamespace(
        model=SimpleNamespace(layers=[SimpleNamespace(self_attn=Attention()) for _ in range(28)])
    )
    a = m.model.layers[21].self_attn
    q = k = torch.zeros(1, 1, 2, 2)
    v = torch.tensor([[[[1.0, 0.0], [0.0, 4.0]]]])
    mask = torch.ones(1, 1, 2, 2, dtype=torch.bool)
    keys = torch.tensor([False, True])
    base = a(q, k, v, mask)  # original pre-O=(.5,2), post-O=(5,2)
    with ReaderSDPAIntervention(m, keys):
        pre = a(q, k, v, mask)
    with PostOIntervention(m, keys) as intervention:
        post = a(q, k, v, mask)
    torch.testing.assert_close(post[0, -1], torch.tensor([0.0, 29.0**0.5]))
    assert torch.equal(post[:, :-1], base[:, :-1])
    assert abs(pre[0, -1].norm().item() - base[0, -1].norm().item()) > 3
    assert intervention.pending is None and len(intervention.norm_audit) == 1
    with PostOIntervention(m, torch.ones(2, dtype=torch.bool)) as control:
        assert torch.equal(a(q, k, v, mask), base)
        assert control.norm_audit == []
    original = F.scaled_dot_product_attention
    with pytest.raises(RuntimeError):
        with PostOIntervention(m, keys):
            raise RuntimeError("stop")
    assert F.scaled_dot_product_attention is original
    assert not a.conditional_image_o_proj._forward_hooks
