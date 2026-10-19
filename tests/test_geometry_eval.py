"""Geometry math of the campaign evaluation suite (devtools/geometry_eval.py), on CPU."""

import itertools
from types import SimpleNamespace

import numpy as np
import pytest
import torch
from geometry_eval import (
    TowerLayerCapture,
    arm_e_tower,
    cka_matrix,
    dispersion,
    faq_qap,
    foscttm,
    linear_assignment,
    linear_cka,
    mutual_knn,
    unpaired_procrustes,
)
from transformers import Qwen3Config

from vlm.models.vision_distill_student import ArmCVisionEncoder, VisionDistillStudent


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


def _tiny_arm_e_tower(layers: int = 3) -> ArmCVisionEncoder:
    config = Qwen3Config(
        hidden_size=32,
        intermediate_size=64,
        num_hidden_layers=layers,
        num_attention_heads=2,
        num_key_value_heads=1,
        head_dim=128,
        vocab_size=64,
        layer_types=["full_attention"] * layers,
    )
    torch.manual_seed(0)
    student = VisionDistillStudent(config, teacher_dim=16, num_source_layers=layers, arm="E")
    return ArmCVisionEncoder(student).eval()


def test_tower_capture_pools_every_arm_e_block_through_the_towers_final_norm():
    tower = _tiny_arm_e_tower()
    seen: dict[str, torch.Tensor] = {}
    tower.student.patch_projection.register_forward_hook(
        lambda _m, _a, out: seen.__setitem__("input", out)
    )
    # The tower's own final-normed rows are what its distill projection reads.
    tower.student.distill_projection.register_forward_pre_hook(
        lambda _m, args: seen.__setitem__("final", args[0])
    )
    mask = torch.tensor([[1] * 6, [1, 1, 1, 0, 0, 0]])
    capture = TowerLayerCapture(tower)
    with torch.no_grad():
        tower(torch.rand(2, 6, 768) * 2 - 1, mask, torch.tensor([[2, 3], [1, 3]]))
        pooled = capture.pooled(mask.float())
        expected_input = tower.student.model.norm(seen["input"])
    capture.close()

    assert list(pooled) == ["T00", "T01", "T02", "T03"]
    for name, rows in (("T00", expected_input), ("T03", seen["final"])):
        for index, count in enumerate((6, 3)):
            torch.testing.assert_close(pooled[name][index], rows[index, :count].float().mean(0))
    # Padded rows never enter a mean, and every hook is gone after close().
    assert not torch.allclose(pooled["T03"][1], seen["final"][1].float().mean(0))
    assert all(
        not layer._forward_hooks and not layer._forward_pre_hooks
        for layer in tower.student.model.layers
    )
    with pytest.raises(RuntimeError, match="missed a layer"):
        capture.reset()
        capture.pooled(mask.float())


def test_arm_e_tower_skips_other_towers():
    tower = _tiny_arm_e_tower(layers=1)

    def model(vision_model):
        return SimpleNamespace(model=SimpleNamespace(vision_model=vision_model))

    assert arm_e_tower(model(tower)) is tower
    assert arm_e_tower(model(None)) is None
    assert arm_e_tower(model(SimpleNamespace(student=SimpleNamespace(arm="C")))) is None
    assert arm_e_tower(model(torch.nn.Linear(2, 2))) is None
