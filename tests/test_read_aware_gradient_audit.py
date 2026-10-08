import pytest
import torch
from read_aware_gradient_audit import geometry, parameter_group


def test_parameter_roles_exclude_frozen_text_weights():
    assert parameter_group("model.layers.0.self_attn.q_proj.weight") is None
    assert parameter_group("model.layers.0.self_attn.q_proj.proj_visual.weight") == ("visual_q", 1)
    assert parameter_group("model.layers.27.self_attn.conditional_image_o_proj.weight") == (
        "reader_o",
        28,
    )


def test_geometry_distinguishes_opposition_from_joint_descent():
    names = [
        ("model.layers.0.self_attn.q_proj.proj_visual.weight", None),
        ("model.layers.0.self_attn.conditional_image_o_proj.weight", None),
    ]
    result = geometry(
        names, [torch.tensor([-1.0, 0]), torch.tensor([9.0])], [torch.tensor([2.0, 0]), None]
    )
    writer = result["writer_total"]
    assert writer["cosine"] == pytest.approx(-1)
    assert writer["ce_to_distill_norm"] == pytest.approx(0.5)
    # Negative cosine alone does not imply the joint SGD direction raises distillation.
    assert writer["joint_dot_distill"] == pytest.approx(2)
    assert result["reader_o"]["distill_norm"] == 0
    assert result["reader_o"]["cosine"] is None


def test_canonical_loss_subtraction_isolates_objectives():
    writer = torch.tensor(2.0, requires_grad=True)
    reader = torch.tensor(3.0, requires_grad=True)
    ce = (writer * reader - 1).square()
    distill = (writer - 4).square()
    separated = (ce + distill) - distill
    expected = torch.autograd.grad(ce, (writer, reader), retain_graph=True)
    actual = torch.autograd.grad(separated, (writer, reader))
    assert all(torch.equal(a, b) for a, b in zip(expected, actual, strict=True))
