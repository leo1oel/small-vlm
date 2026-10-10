"""The bf16_legacy precision-control arm must store trainables in BF16 (audit 3, 3.7).

d944e69 loads transplanted Stage-1 tensors in FP32. The legacy arm only skipped
the FP32 promotion, so it trained 617M of 773M elements in FP32 and no longer
reproduced the direct BF16 AdamW updates it exists to measure.
"""

import json

import pytest
import torch
from test_caption_structure import tiny_model
from train_precision_control import (
    check_existing_contract,
    restore_legacy_bf16_storage,
    trainable_elements_by_dtype,
)


def _transplanted_model():
    model = tiny_model().to(torch.bfloat16)
    # What d944e69 now does: transplanted tensors arrive in FP32 (here the visual
    # attention copies), and the freshly built connector is FP32 as before.
    for name, parameter in model.named_parameters():
        if "_visual" in name or name.startswith("model.connector."):
            parameter.data = parameter.data.float().add(1e-3 * torch.randn_like(parameter.float()))
    return model


def test_legacy_storage_puts_every_trainable_outside_the_connector_in_bf16():
    model = _transplanted_model()
    before = {name: p.detach().clone() for name, p in model.named_parameters()}
    assert any(
        p.dtype == torch.float32 and not name.startswith("model.connector.")
        for name, p in model.named_parameters()
    )
    connector = sum(
        p.numel() for n, p in model.named_parameters() if n.startswith("model.connector.")
    )
    demoted = restore_legacy_bf16_storage(model)
    assert demoted > 0
    for name, parameter in model.named_parameters():
        expected = torch.float32 if name.startswith("model.connector.") else torch.bfloat16
        assert parameter.dtype == expected, name
        assert torch.equal(parameter, before[name].to(expected)), name
    assert trainable_elements_by_dtype(model)["torch.float32"] == connector


def test_existing_run_refuses_a_different_storage_contract(tmp_path):
    path = tmp_path / "precision-contract.json"
    saved = {
        "parameter_storage": "bf16_legacy",
        "trainable_elements_by_dtype": {"torch.bfloat16": 772210688, "torch.float32": 787456},
    }
    path.write_text(json.dumps(saved))
    check_existing_contract(path, dict(saved))
    drifted = {
        "parameter_storage": "bf16_legacy",
        "trainable_elements_by_dtype": {"torch.bfloat16": 155583488, "torch.float32": 617414656},
    }
    with pytest.raises(ValueError, match="trainable_elements_by_dtype"):
        check_existing_contract(path, drifted)
    with pytest.raises(ValueError, match="parameter_storage"):
        check_existing_contract(path, {**saved, "parameter_storage": "fp32"})
