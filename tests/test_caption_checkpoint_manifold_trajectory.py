import torch
from caption_checkpoint_manifold_trajectory import (
    centered_linear_cka,
    class_rsa,
    nearest_centroid_metrics,
    procrustes_map,
)


def test_centered_linear_cka_is_invariant_to_orthogonal_rotation() -> None:
    torch.manual_seed(7)
    features = torch.randn(32, 8)
    q, _ = torch.linalg.qr(torch.randn(8, 8))
    assert centered_linear_cka(features, features @ q) > 0.99999


def test_class_rsa_matches_shared_geometry_across_dimensions() -> None:
    torch.manual_seed(9)
    latent = torch.randn(12, 5)
    left = latent @ torch.randn(5, 17)
    right = latent @ torch.randn(5, 19)
    assert class_rsa(left, right) > 0.45


def test_nearest_centroid_uses_disjoint_fit_and_eval_rows() -> None:
    features = torch.tensor(
        [
            [1.0, 0.0],
            [0.9, 0.1],
            [1.0, 0.1],
            [0.8, -0.1],
            [1.2, 0.1],
            [1.1, -0.1],
            [0.0, 1.0],
            [0.1, 0.9],
            [0.1, 1.0],
            [-0.1, 0.8],
            [0.1, 1.2],
            [-0.1, 1.1],
        ]
    )
    labels = torch.tensor([0] * 6 + [1] * 6)
    fit = torch.tensor([True] * 5 + [False] + [True] * 5 + [False])
    metrics = nearest_centroid_metrics(features, labels, fit, classes=2)
    assert metrics == {"nearest_centroid_top1": 1.0, "knn5_top1": 1.0}


def test_procrustes_recovers_rotation_on_fit_and_eval_rows() -> None:
    torch.manual_seed(11)
    source = torch.randn(20, 6)
    q, _ = torch.linalg.qr(torch.randn(6, 6))
    target = source @ q + 3.0
    fit = torch.arange(20) < 14
    rotation, source_mean, target_mean = procrustes_map(source, target, fit)
    mapped = (source - source_mean) @ rotation + target_mean
    torch.testing.assert_close(mapped, target, atol=1e-5, rtol=1e-5)
