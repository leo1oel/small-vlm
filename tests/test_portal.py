"""PORTAL closed-form maps (vlm.models.portal), init_state loading and the N2 assembler."""

import json

import pytest
import torch
from campaign_init_state import n2a, n2b
from safetensors.torch import save_file

from vlm.models.modeling_vlm import retention_weight_factor
from vlm.models.portal import (
    Moments,
    apply_to_projection,
    connector_state,
    per_head_maps,
    portal_map,
    principal,
)
from vlm.utils.init_state import apply_init_state


def _gaussian(n, mean, cov, seed):
    generator = torch.Generator().manual_seed(seed)
    chol = torch.linalg.cholesky(cov)
    return mean + torch.randn(n, len(mean), generator=generator, dtype=torch.float64) @ chol.T


def _moments(rows):
    moments = Moments(rows.shape[1])
    moments.add(rows)
    return moments


def _random_cov(d, seed):
    generator = torch.Generator().manual_seed(seed)
    a = torch.randn(d, d, generator=generator, dtype=torch.float64)
    return a @ a.T / d + 0.1 * torch.eye(d, dtype=torch.float64)


def test_full_rank_map_carries_the_source_moments_onto_the_target():
    src = _gaussian(4000, torch.linspace(-1, 1, 6, dtype=torch.float64), _random_cov(6, 1), 0)
    tgt = _gaussian(5000, torch.linspace(2, 3, 4, dtype=torch.float64), _random_cov(4, 2), 1)
    source, target = _moments(src), _moments(tgt)
    weight, bias = portal_map(source, target, k=4)
    assert weight.shape == (4, 6) and bias.shape == (4,)
    mapped = src @ weight.T + bias
    torch.testing.assert_close(mapped.mean(0), target.mean(), atol=1e-8, rtol=0)
    # The mapped covariance is the target's (rank min(d_s, d_t) = 4: all of it).
    torch.testing.assert_close(
        torch.cov(mapped.T, correction=0), target.second_moment(centered=True), atol=1e-8, rtol=1e-8
    )


def test_rank_k_map_keeps_the_targets_top_k_spectrum():
    src = _gaussian(4000, torch.zeros(8, dtype=torch.float64), _random_cov(8, 3), 2)
    tgt = _gaussian(4000, torch.zeros(8, dtype=torch.float64), _random_cov(8, 4), 3)
    weight, bias = portal_map(_moments(src), _moments(tgt), k=3)
    mapped = src @ weight.T + bias
    covariance = torch.cov(mapped.T, correction=0)
    assert torch.linalg.matrix_rank(covariance, atol=1e-8) == 3
    top = principal(_moments(tgt), 3)
    torch.testing.assert_close(
        torch.linalg.eigvalsh(covariance)[-3:].flip(0), top.scales**2, atol=1e-8, rtol=1e-8
    )


def test_uncentered_map_matches_second_moments_without_an_offset():
    src = _gaussian(3000, torch.full((5,), 0.7, dtype=torch.float64), _random_cov(5, 5), 4)
    tgt = _gaussian(3000, torch.full((5,), -0.3, dtype=torch.float64), _random_cov(5, 6), 5)
    weight, bias = portal_map(_moments(src), _moments(tgt), k=5, centered=False)
    assert torch.count_nonzero(bias) == 0
    mapped = src @ weight.T
    torch.testing.assert_close(
        mapped.T @ mapped / len(mapped), _moments(tgt).second_moment(False), atol=1e-8, rtol=1e-8
    )


def test_degenerate_source_directions_are_floored_not_blown_up():
    src = torch.zeros(1000, 3, dtype=torch.float64)
    src[:, 0] = torch.randn(1000, dtype=torch.float64)
    tgt = torch.randn(1000, 3, dtype=torch.float64)
    weight, _ = portal_map(_moments(src), _moments(tgt), k=3, min_scale=1e-3)
    assert torch.isfinite(weight).all() and weight.abs().max() < 1e4


def test_moments_merge_equals_one_pass():
    rows = torch.randn(100, 4, dtype=torch.float64)
    split = _moments(rows[:30])
    split.merge(_moments(rows[30:]))
    whole = _moments(rows)
    assert split.count == 100
    torch.testing.assert_close(split.second_moment(True), whole.second_moment(True))


def test_per_head_maps_are_block_diagonal_and_fold_into_the_projection():
    heads, dim = 3, 4
    rows = [torch.randn(500, dim, dtype=torch.float64) for _ in range(heads)]
    targets = [2.0 * torch.randn(500, dim, dtype=torch.float64) for _ in range(heads)]
    head_map = per_head_maps([_moments(r) for r in rows], [_moments(t) for t in targets], k=dim)
    assert head_map.shape == (heads * dim, heads * dim)
    assert torch.count_nonzero(head_map[:dim, dim:]) == 0
    projection = torch.randn(heads * dim, 6)
    folded = apply_to_projection(projection, head_map)
    x = torch.randn(7, 6)
    torch.testing.assert_close(
        x @ folded.T,
        (x @ projection.T).double() @ head_map.T.to(torch.float64),
        atol=1e-4,
        rtol=1e-4,
        check_dtype=False,
    )


def test_connector_state_is_the_map_then_identity():
    state = connector_state("model.connector.projection_layer", torch.ones(3, 5), torch.zeros(3))
    assert state["model.connector.projection_layer.0.weight"].shape == (3, 5)
    torch.testing.assert_close(state["model.connector.projection_layer.2.weight"], torch.eye(3))
    assert set(state) == {
        f"model.connector.projection_layer.{i}.{p}" for i in (0, 2) for p in ("weight", "bias")
    }


class _Tiny(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.first = torch.nn.Linear(4, 3).to(torch.bfloat16)
        self.second = torch.nn.Linear(3, 2)
        self.register_buffer("scale", torch.ones(2))


def test_init_state_copies_named_tensors_and_refuses_strangers(tmp_path):
    model = _Tiny()
    path = tmp_path / "init.safetensors"
    save_file({"first.weight": torch.full((3, 4), 0.5), "scale": torch.full((2,), 3.0)}, str(path))
    summary = apply_init_state(model, path)
    assert model.first.weight.dtype == torch.float32  # fp32 init keeps fp32 storage
    assert torch.all(model.first.weight == 0.5) and torch.all(model.scale == 3.0)
    assert summary["tensors"] == 2 and len(summary["sha256"]) == 64
    save_file({"third.weight": torch.zeros(1)}, str(tmp_path / "bad.safetensors"))
    with pytest.raises(ValueError, match="does not have"):
        apply_init_state(model, tmp_path / "bad.safetensors")
    save_file({"second.weight": torch.zeros(3, 3)}, str(tmp_path / "shape.safetensors"))
    with pytest.raises(ValueError, match="shapes that differ"):
        apply_init_state(model, tmp_path / "shape.safetensors")


def _native():
    return {
        "model.embed_tokens.weight": torch.full((5, 2), 1.0),
        "model.layers.0.self_attn.q_proj.weight": torch.full((2, 2), 2.0),
        "model.layers.0.self_attn.q_proj.proj_visual.weight": torch.full((2, 2), 3.0),
        "model.layers.0.mlp.up_proj.weight": torch.full((4, 2), 4.0),
        "model.norm.weight": torch.full((2,), 5.0),
        "model.connector.projection_layer.weight": torch.full((2, 768), 6.0),
        "model.connector.projection_layer.bias": torch.full((2,), 7.0),
    }


def _sig():
    return {
        "model.embed_tokens.weight": torch.zeros(5, 2),
        "model.layers.0.self_attn.q_proj.weight": torch.zeros(2, 2),
        "model.layers.0.mlp.up_proj.weight": torch.zeros(4, 2),
        "model.norm.weight": torch.zeros(2),
        "model.vision_model.vision_model.embeddings.patch_embedding.weight": torch.full(
            (3, 768), 8.0
        ),
        "model.connector.projection_layer.0.weight": torch.zeros(2, 3),
    }


def test_n2a_takes_the_native_text_weights_and_the_sig_tower():
    state = n2a(_native(), _sig())
    assert torch.all(state["model.layers.0.self_attn.q_proj.weight"] == 2.0)
    assert torch.all(
        state["model.vision_model.vision_model.embeddings.patch_embedding.weight"] == 8.0
    )
    assert not any(".proj_visual." in name or name.startswith("model.connector.") for name in state)


def test_n2b_turns_the_native_backbone_into_the_tower():
    stage1 = {
        "distill_projection.weight": torch.ones(1152, 2),
        "distill_projection.bias": torch.zeros(1152),
    }
    state = n2b(_native(), stage1, _sig())
    student = "model.vision_model.student."
    assert torch.all(state[student + "patch_projection.weight"] == 6.0)
    assert torch.all(state[student + "model.layers.0.self_attn.q_proj.proj_visual.weight"] == 3.0)
    assert torch.all(state[student + "model.norm.weight"] == 5.0)
    assert state[student + "distill_projection.weight"].shape == (1152, 2)
    assert torch.all(state["model.layers.0.self_attn.q_proj.weight"] == 0.0)  # X-sig's LM
    assert not any(name.startswith("model.connector.") for name in state)
    assert json.dumps(sorted(state))  # names only, serializable


def test_retention_weight_schedules():
    assert retention_weight_factor("constant", 900, 1000, 0.5) == 1.0
    assert retention_weight_factor("cosine", 0, 1000, 0.5) == pytest.approx(1.0)
    assert retention_weight_factor("cosine", 500, 1000, 0.5) == pytest.approx(0.5)
    assert retention_weight_factor("cosine", 1000, 1000, 0.5) == pytest.approx(0.0)
    assert retention_weight_factor("first_fraction", 499, 1000, 0.5) == 1.0
    assert retention_weight_factor("first_fraction", 500, 1000, 0.5) == 0.0
    with pytest.raises(ValueError):
        retention_weight_factor("linear", 1, 10, 0.5)
