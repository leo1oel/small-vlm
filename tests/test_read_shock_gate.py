"""The scheduled text-to-image attention gate of the read-shock control
(experiments/2026-10-10-read-shock-control, devtools/train_read_shock_control.py):
gate 1 is the untouched fused path, gate 0 is delayed fusion at every transplant layer,
and a gate between them scales text rows' reads of image keys without touching image rows."""

import importlib.util
import math
from pathlib import Path

import pytest
import torch
from test_xmodal_forward_state import _build, _image_forward

IMAGE_ROWS = slice(0, 6)  # the 3x2 patch grid spliced at the front of IMAGE_IDS
TEXT_ROWS = slice(6, 11)

_DRIVER = importlib.util.spec_from_file_location(
    "train_read_shock_control",
    Path(__file__).resolve().parents[1] / "devtools/train_read_shock_control.py",
)
assert _DRIVER is not None and _DRIVER.loader is not None
driver = importlib.util.module_from_spec(_DRIVER)
_DRIVER.loader.exec_module(driver)


def _gated(gate):
    model = _build()
    if gate is not None:
        model.config.cross_modal_text_image_gate = gate
    return _image_forward(model).logits


@torch.no_grad()
def test_gate_one_is_the_ungated_model_and_gate_zero_is_full_delayed_fusion():
    assert torch.equal(_gated(1.0), _gated(None))
    # Two transplant layers: fusion starting after both is text isolated everywhere.
    delayed = _image_forward(_build(cross_modal_text_fusion_start_layer=3)).logits
    assert torch.equal(_gated(0.0), delayed)


@torch.no_grad()
def test_partial_gate_moves_text_rows_only():
    open_, shut, half = _gated(1.0), _gated(0.0), _gated(0.5)
    assert torch.equal(half[0, IMAGE_ROWS], open_[0, IMAGE_ROWS])
    assert torch.equal(open_[0, IMAGE_ROWS], shut[0, IMAGE_ROWS])
    assert not torch.allclose(half[0, TEXT_ROWS], open_[0, TEXT_ROWS])
    assert not torch.allclose(half[0, TEXT_ROWS], shut[0, TEXT_ROWS])
    # A vanishing gate approaches the isolated text rows.
    tiny = _gated(1e-30)
    assert torch.allclose(tiny[0, TEXT_ROWS], shut[0, TEXT_ROWS], atol=1e-5)


def test_gate_outside_unit_interval_is_rejected():
    with pytest.raises(ValueError, match="cross_modal_text_image_gate"):
        _gated(1.5)


def test_schedule_blocks_then_ramps_to_one():
    assert driver.gate_at(0, 0, 0, "linear", 1e-3) == 1.0  # baseline arm
    assert driver.gate_at(680, 681, 0, "linear", 1e-3) == 0.0  # delayed, during warmup
    assert driver.gate_at(681, 681, 0, "linear", 1e-3) == 1.0
    assert driver.gate_at(681, 681, 1000, "log", 1e-14) == pytest.approx(
        math.exp(math.log(1e-14) * (1 - 1 / 1000))
    )
    assert driver.gate_at(681 + 999, 681, 1000, "log", 1e-14) == 1.0
    assert driver.gate_at(681 + 499, 681, 1000, "linear", 1e-3) == pytest.approx(0.5)
