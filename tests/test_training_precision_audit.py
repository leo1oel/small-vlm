from __future__ import annotations

import torch
from audit_training_precision import audit_tensor


def test_asymmetric_scalar_scale_regression_matches_real_adamw_branches() -> None:
    values = torch.tensor([0.02, 0.001, 1.0])
    gradients = torch.tensor([3e-4, -2e-5, 7e-3])
    result = audit_tensor(values, gradients, 2e-5)

    assert result["active_elements"] == 3
    assert result["fp32_update_l2"] > 0
    assert result["update_error_l2"] > 0
    # BF16 spacing grows with magnitude: the unit-scale value cannot represent
    # this ordinary fresh AdamW step, while smaller values can.
    assert result["bf16_unchanged_active"] >= 1


def test_zero_gradient_has_empty_active_denominator_even_with_weight_decay() -> None:
    result = audit_tensor(torch.tensor([0.02, 0.001, 1.0]), torch.zeros(3), 2e-3)

    assert result["fp32_nonzero_gradient"] == 0
    assert result["active_elements"] == 0
    assert result["bf16_unchanged_active"] == 0
    assert result["bf16_unchanged_active_fraction"] == 0.0


def test_audit_never_modifies_source_weights_or_gradients():
    parameter = torch.nn.Parameter(torch.tensor([0.02, 0.001, 1.0]))
    gradient = torch.tensor([0.3, -0.4, 0.1])
    initial = parameter.detach().clone()
    original_gradient = gradient.clone()
    first = audit_tensor(parameter, gradient, 2e-5)
    audit_tensor(parameter, gradient, 2e-3)
    second = audit_tensor(parameter, gradient, 2e-5)
    assert first == second
    torch.testing.assert_close(parameter, initial, rtol=0, atol=0)
    torch.testing.assert_close(gradient, original_gradient, rtol=0, atol=0)
