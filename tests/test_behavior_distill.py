import pytest
import torch

from vlm.models.modeling_vlm import (
    centered_logit_gram,
    cyclic_image_donors,
    distinct_visual_donors,
)


def test_centered_logit_gram_matches_explicit_vocab_cosine() -> None:
    torch.manual_seed(7)
    weight = torch.randn(17, 5)
    ds = torch.randn(9, 5)
    dt = torch.randn(9, 5)
    gram = centered_logit_gram(weight)
    lhs = ds @ weight.t()
    rhs = dt @ weight.t()
    lhs = lhs - lhs.mean(-1, keepdim=True)
    rhs = rhs - rhs.mean(-1, keepdim=True)
    explicit = torch.nn.functional.cosine_similarity(lhs, rhs)
    implicit = ((ds @ gram) * dt).sum(-1) / (
        (((ds @ gram) * ds).sum(-1) * ((dt @ gram) * dt).sum(-1)).sqrt()
    )
    torch.testing.assert_close(implicit, explicit, rtol=2e-5, atol=2e-5)
    torch.testing.assert_close((1 - implicit).mean(), (1 - explicit).mean())


def test_cyclic_donors_are_deterministic_non_self() -> None:
    ids = torch.tensor([[-1, 0, 0], [-1, -1, -1], [1, 1, -1], [2, 2, -1]])
    rows, donors, masks = cyclic_image_donors(ids)
    assert rows == [0, 2, 3]
    assert donors == [2, 3, 0]
    assert all(row != donor for row, donor in zip(rows, donors, strict=True))
    assert [int(mask.sum()) for mask in masks] == [2, 2, 2]
    assert cyclic_image_donors(ids)[1] == donors


def test_cyclic_donors_group_equal_surviving_shapes() -> None:
    ids = torch.tensor([[0, 0, -1], [1, -1, -1], [2, 2, -1], [3, -1, -1], [4, 4, 4]])
    rows, donors, masks = cyclic_image_donors(ids)
    assert rows == [0, 2, 1, 3]
    assert donors == [2, 0, 3, 1]
    assert [int(mask.sum()) for mask in masks] == [2, 2, 1, 1]


def test_cyclic_donors_reject_multiple_blocks() -> None:
    with pytest.raises(ValueError, match="one image block"):
        cyclic_image_donors(torch.tensor([[0, 1, -1], [2, 2, -1]]))


def test_distinct_visual_donors_skip_repeated_images() -> None:
    rows = [0, 1, 2, 3]
    masks = [torch.tensor([True, True])] * 4
    visual = {
        0: torch.tensor([[1.0], [2.0]]),
        1: torch.tensor([[1.0], [2.0]]),
        2: torch.tensor([[3.0], [4.0]]),
        3: torch.tensor([[3.0], [4.0]]),
    }
    kept, donors, _ = distinct_visual_donors(rows, masks, visual)
    assert kept == rows
    assert donors == [2, 2, 0, 0]


def test_centered_logit_cosine_zero_target_has_finite_backward() -> None:
    ds = torch.randn(4, 5, requires_grad=True)
    dt = torch.zeros_like(ds)
    gram = centered_logit_gram(torch.randn(17, 5))
    aa = ((ds @ gram) * ds).sum(-1).clamp_min(0)
    bb = ((dt @ gram) * dt).sum(-1).clamp_min(0)
    numerator = ((ds @ gram) * dt).sum(-1)
    loss = (1 - numerator / (aa * bb).clamp_min(1e-12).sqrt()).mean()
    loss.backward()
    assert torch.isfinite(ds.grad).all()
