import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "devtools"))
from caption_weight_signal_audit import allocation_stats, token_nll


def test_allocation_ranking_and_zero_credit():
    result = allocation_stats(
        torch.tensor([1.0, 5.0, 2.0, 3.0, 4.0]), torch.tensor([2.0, 6.0, 1.0, 0.0, 1.0])
    )
    credit_mass, effective_fraction = (
        result["teacher_credit_mass_in_top"],
        result["effective_token_fraction"],
    )
    assert credit_mass is not None and effective_fraction is not None
    assert abs(credit_mass - 0.6) < 1e-8
    assert result["top_fraction"] == 0.2
    assert abs(effective_fraction - 225 / 275) < 1e-8
    assert allocation_stats(torch.ones(5), torch.zeros(5))["teacher_credit_mass_in_top"] is None


def test_nll_chunk_boundary():
    logits = torch.tensor([[1.0, 2.0, -1.0], [3.0, -2.0, 0.0]]).repeat(33, 1)
    targets = torch.tensor([0, 2]).repeat(33)
    actual = token_nll(torch.nn.Identity(), logits, targets)
    expected = logits.logsumexp(-1) - logits.gather(1, targets[:, None]).squeeze(1)
    torch.testing.assert_close(actual, expected)
