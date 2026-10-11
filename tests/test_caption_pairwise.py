import math

import pytest
import torch
from torch import nn

from vlm.models.modeling_vlm import caption_pairwise_scores, caption_pairwise_softplus


def test_pairwise_is_per_sample_and_both_gradient_directions():
    real = torch.tensor([-1.0, -4.0], requires_grad=True)
    negative = torch.tensor([-3.0, -1.0], requires_grad=True)
    loss = caption_pairwise_softplus(real, negative).mean()
    expected = (math.log1p(math.exp(-2)) + math.log1p(math.exp(3))) / 2
    assert loss.item() == pytest.approx(expected)
    assert abs(loss.item() - math.log1p(math.exp(0.5))) > 0.1
    loss.backward()
    assert real.grad is not None and negative.grad is not None
    assert torch.all(real.grad < 0)
    assert torch.all(negative.grad > 0)
    torch.testing.assert_close(real.grad, -negative.grad)


@pytest.mark.parametrize("checkpoint", [False, True])
def test_caption_scores_shift_ignore_length_and_backward(monkeypatch, checkpoint):
    monkeypatch.setenv("VLM_CHECKPOINT_CHUNKED_CE", "1" if checkpoint else "0")
    # Row 0 has one supervised target, row 1 has two. Padding/image rows ignored.
    hidden = torch.tensor(
        [
            [[0.0, 2.0], [9.0, -9.0], [1.0, 0.0]],
            [[3.0, 0.0], [0.0, 1.0], [8.0, -8.0]],
        ],
        requires_grad=True,
    )
    labels = torch.tensor([[-7, 1, -7], [-7, 0, 0]])
    scores = caption_pairwise_scores(hidden, labels, nn.Identity(), 1, -7)
    expected = torch.tensor(
        [
            -math.log1p(math.exp(-2)),
            (-math.log1p(math.exp(-3)) - math.log1p(math.exp(1))) / 2,
        ]
    )
    torch.testing.assert_close(scores, expected)
    scores.sum().backward()
    assert hidden.grad[0, 1:].abs().sum() == 0
    assert hidden.grad[1, 2].abs().sum() == 0
    assert hidden.grad[1, 1].abs().sum() > 0


def test_pairwise_logs_use_sample_counts_not_summed_microbatch_means():
    from vlm.train.vlm_trainer import reduce_counted_components

    # Unequal microbatches: 1/2 and 3/8 correct, total 4/10, not 0.875.
    result = reduce_counted_components(
        {
            "pair_correct_fraction_sum": torch.tensor(4.0),
            "pair_valid_samples": torch.tensor(10.0),
            "pair_real_nll_sum": torch.tensor(25.0),
        },
        world_size=1,
    )
    assert result["pair_correct_fraction"].item() == pytest.approx(0.4)
    assert result["pair_real_nll"].item() == pytest.approx(2.5)
    assert result["pair_valid_samples"].item() == 10
