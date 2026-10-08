from __future__ import annotations

import torch

from devtools.vision_distill_geometry_analysis import (
    linear_cka_matrix,
    monotone_injection_path,
    normalized_linear_gram,
)


def test_monotone_injection_selects_ordered_student_layers() -> None:
    similarity = torch.tensor(
        [
            [0.9, 0.0, 0.0],
            [0.1, 0.2, 0.0],
            [0.0, 0.8, 0.1],
            [0.0, 0.1, 0.95],
        ]
    )
    path, score = monotone_injection_path(similarity)
    assert path == [0, 2, 3]
    assert abs(score - (0.9 + 0.8 + 0.95) / 3) < 1e-6


def test_normalized_linear_gram_is_scale_invariant() -> None:
    features = torch.tensor([[1.0, 2.0], [2.0, -1.0], [-1.0, 0.5]])
    assert torch.allclose(
        normalized_linear_gram(features),
        normalized_linear_gram(features * 7),
        atol=1e-6,
    )


def test_linear_cka_identifies_matching_layers() -> None:
    torch.manual_seed(0)
    first = torch.randn(12, 5)
    second = torch.randn(12, 5)
    matrix = linear_cka_matrix(
        [first, second],
        [first * 2, second * 3],
        torch.device("cpu"),
    )
    assert matrix.shape == (2, 2)
    assert torch.diag(matrix).min() > 0.99
    assert matrix[0, 0] > matrix[0, 1]
    assert matrix[1, 1] > matrix[1, 0]
