from types import SimpleNamespace

import torch
from caption_reader_ffn_audit import ffn_intervention
from torch import nn


class Block(nn.Module):
    def __init__(self):
        super().__init__()
        self.self_attn = nn.Module()
        self.self_attn.conditional_image_o_proj = nn.Identity()
        self.post_attention_layernorm = nn.Linear(2, 2, bias=False)
        with torch.no_grad():
            self.post_attention_layernorm.weight.copy_(torch.tensor([[2.0, 1.0], [-1.0, 3.0]]))

    def forward(self, a, v):
        z = a + self.self_attn.conditional_image_o_proj(v)
        return z + self.post_attention_layernorm(z).square()


def test_bypass_preserves_residual_and_only_changes_target_row():
    block = Block()
    model = SimpleNamespace(model=SimpleNamespace(layers=[block]))
    a = torch.tensor([[[2.0, -1.0], [3.0, 4.0], [5.0, -2.0]]])
    v = torch.tensor([[[1.0, 3.0], [-2.0, 1.0], [2.0, 4.0]]])
    baseline = block(a, v)
    for mode in ("normal", "bypass", "zero"):
        with ffn_intervention(model, 1, (1,), mode):
            actual = block(a, v)
        expected = baseline.clone()
        # Independently evaluated N([3,4])=[10,9], F(N(a))=[100,81].
        # A subtraction AFTER normalization must fail this check.
        ffn_without_message = torch.tensor([100.0, 81.0])
        if mode == "bypass":
            expected[0, 1] = a[0, 1] + v[0, 1] + ffn_without_message
        elif mode == "zero":
            expected[0, 1] = a[0, 1] + ffn_without_message
        torch.testing.assert_close(actual, expected, atol=0, rtol=0)
        assert not block.post_attention_layernorm._forward_pre_hooks
        assert not block.self_attn.conditional_image_o_proj._forward_hooks
        torch.testing.assert_close(block(a, v), baseline)
