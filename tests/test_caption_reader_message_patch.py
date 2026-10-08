from types import SimpleNamespace

import pytest
import torch
from caption_reader_message_patch import reader_hooks, replace_message


def test_direction_changes_without_gain_and_self_is_exact():
    recipient = torch.tensor([3.0, 4.0, 0.0])
    donor = torch.tensor([0.0, 0.0, 2.0])
    assert torch.equal(replace_message(recipient, donor, "reset"), torch.tensor([0.0, 0.0, 5.0]))
    assert torch.equal(replace_message(recipient, donor, "self"), donor)
    assert torch.equal(replace_message(recipient, donor, "gain2"), torch.tensor([6.0, 8.0, 0.0]))
    assert torch.equal(replace_message(recipient, donor, "zero"), torch.zeros(3))


def test_hook_only_changes_last_prefill_row_and_cleans_up():
    projection = torch.nn.Identity()
    attention = SimpleNamespace(
        conditional_image_o_proj=projection,
        _source_conditional_separate_sources=True,
        _source_conditional_reuse_visual_o=False,
        _source_shared_reader_o=None,
    )
    model = SimpleNamespace(model=SimpleNamespace(layers=[SimpleNamespace(self_attn=attention)]))
    prefill = torch.tensor([[[1.0, 2.0], [3.0, 4.0], [5.0, 6.0]]])
    decode = torch.tensor([[[7.0, 8.0]]])
    with reader_hooks(model, mode="gain2", band=[1]):
        result = projection(prefill)
        assert torch.equal(result, torch.tensor([[[1.0, 2.0], [3.0, 4.0], [10.0, 12.0]]]))
        assert torch.equal(projection(decode), decode)
    assert torch.equal(projection(prefill), prefill)
    assert not projection._forward_hooks


def test_bidirectional_swap_preserves_recipient_norm_not_donor_scale():
    a = torch.tensor([3.0, 4.0, 0.0])
    b = torch.tensor([0.0, 0.0, -2.0])
    torch.testing.assert_close(replace_message(a, b, "swap"), torch.tensor([0.0, 0.0, -5.0]))
    torch.testing.assert_close(replace_message(b, a, "swap"), torch.tensor([1.2, 1.6, 0.0]))
    with pytest.raises(ValueError, match="zero donor"):
        replace_message(a, torch.zeros_like(b), "swap")
