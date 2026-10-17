"""Geometry math of the campaign evaluation suite (devtools/geometry_eval.py), on CPU."""

import itertools

import numpy as np
import pytest
import torch
from geometry_eval import (
    cka_matrix,
    dispersion,
    faq_qap,
    foscttm,
    linear_assignment,
    linear_cka,
    mutual_knn,
    unpaired_procrustes,
)


def test_linear_assignment_finds_the_brute_force_optimum():
    rng = np.random.default_rng(0)
    for n in (1, 2, 5, 7):
        cost = rng.normal(size=(n, n))
        best = min(
            itertools.permutations(range(n)), key=lambda p: cost[np.arange(n), list(p)].sum()
        )
        found = linear_assignment(cost)
        assert sorted(found) == list(range(n))
        assert cost[np.arange(n), found].sum() == pytest.approx(
            cost[np.arange(n), list(best)].sum()
        )


def test_faq_recovers_a_planted_permutation():
    rng = np.random.default_rng(1)
    points = rng.normal(size=(12, 3))
    a = points @ points.T
    sigma = rng.permutation(12)
    b = a[np.ix_(np.argsort(sigma), np.argsort(sigma))]
    found = faq_qap(a, b, restarts=4)
    assert (a * b[np.ix_(found, found)]).sum() == pytest.approx((a * a).sum())


def test_cka_is_invariant_to_rotation_and_scale_and_matches_the_matrix_form():
    rng = np.random.default_rng(2)
    x = rng.normal(size=(50, 8))
    q, _ = np.linalg.qr(rng.normal(size=(8, 8)))
    assert linear_cka(x, 3.0 * x @ q) == pytest.approx(1.0)
    y = rng.normal(size=(50, 6))
    assert cka_matrix([x], [y])[0, 0] == pytest.approx(linear_cka(x, y))


def test_foscttm_and_mutual_knn_are_perfect_for_identical_spaces():
    rng = np.random.default_rng(3)
    x = rng.normal(size=(40, 5))
    assert foscttm(x, x) == 0.0
    assert mutual_knn(x, x, k=5) == 1.0
    assert 0.3 < foscttm(x, rng.normal(size=(40, 5))) < 0.7


def test_unpaired_procrustes_aligns_a_rotated_clustered_cloud():
    rng = np.random.default_rng(4)
    centers = rng.normal(scale=4.0, size=(8, 16))
    x = centers[rng.integers(8, size=300)] + rng.normal(scale=0.3, size=(300, 16))
    q, _ = np.linalg.qr(rng.normal(size=(16, 16)))
    out = unpaired_procrustes(x, x @ q, dims=16, clusters=8, repeats=4, iterations=10)
    assert out["foscttm_paired_procrustes"] < 0.01
    assert out["foscttm_unpaired"] < 0.2


def test_dispersion_matches_portals_definitions():
    torch.manual_seed(0)
    z = torch.randn(2000, 64)
    out = dispersion(z)
    assert out["effective_dim"] == pytest.approx(64, rel=0.1)
    # Equal-length isotropic tokens: omega^2 is about 1 / d_eff (Proposition 1).
    unit = z / z.norm(dim=1, keepdim=True)
    equal = dispersion(unit)
    assert equal["kappa"] == pytest.approx(0.0, abs=1e-5)
    assert equal["omega"] ** 2 == pytest.approx(1 / equal["effective_dim"], rel=0.1)
    assert dispersion(z + 10.0)["mean_cosine"] > 0.9
