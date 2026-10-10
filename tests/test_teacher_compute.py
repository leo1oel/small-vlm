"""Frozen-teacher precision (audit 3, section 3.3).

Every teacher ran inside the trainer's bf16 autocast, so even the fp32-stored
Stage-1 SigLIP2 teacher computed its matmuls in bf16. trainer.teacher_compute
keeps that behavior by default and opts into exact fp32 targets with "fp32".
"""

import pytest
import torch
from torch import nn
from transformers import Siglip2VisionConfig, Siglip2VisionModel

from vlm.models.visual_distill import VisualDistillTeacher


def _teacher(compute=None):
    torch.manual_seed(0)
    config = Siglip2VisionConfig(
        hidden_size=32,
        intermediate_size=64,
        num_hidden_layers=2,
        num_attention_heads=2,
        num_patches=16,
        patch_size=16,
    )
    teacher = VisualDistillTeacher(kind="siglip2", name="tiny", model=Siglip2VisionModel(config))
    if compute is not None:
        teacher.set_compute(compute)
    return teacher


def _inputs():
    torch.manual_seed(1)
    pixels = torch.randn(2, 16, 3 * 16 * 16)
    mask = torch.ones(2, 16, dtype=torch.long)
    mask[1, 12:] = 0
    shapes = torch.tensor([[4, 4], [3, 4]])
    return pixels, mask, shapes


def _linear_records(teacher):
    records = []

    def hook(module, args, output):
        records.append((torch.is_autocast_enabled("cpu"), output.dtype))

    handles = [
        module.register_forward_hook(hook)
        for module in teacher.model.modules()
        if isinstance(module, nn.Linear)
    ]
    return records, handles


@pytest.mark.parametrize("method", ["encode_naflex", "encode_naflex_with_blocks"])
def test_default_teacher_keeps_running_under_the_trainer_autocast(method):
    teacher = _teacher()
    teacher.align_to(torch.device("cpu"), torch.float32)  # Stage-1 aligns to the fp32 student
    records, _ = _linear_records(teacher)
    with torch.autocast("cpu", dtype=torch.bfloat16):
        getattr(teacher, method)(*_inputs())
    assert records and all(enabled and dtype == torch.bfloat16 for enabled, dtype in records)


@pytest.mark.parametrize("method", ["encode_naflex", "encode_naflex_with_blocks"])
def test_fp32_teacher_disables_autocast_and_matches_a_plain_fp32_forward(method):
    pixels, mask, shapes = _inputs()
    reference = _teacher()
    reference.align_to(torch.device("cpu"), torch.float32)
    # The bf16 caller rounds the inputs; the fp32 teacher must not round anything else.
    expected = reference.encode_naflex(pixels.bfloat16().float(), mask, shapes)

    teacher = _teacher("fp32")
    # Stage-2 aligns its teacher to the bf16 load dtype; fp32 compute keeps fp32 weights.
    teacher.align_to(torch.device("cpu"), torch.bfloat16)
    assert all(parameter.dtype == torch.float32 for parameter in teacher.parameters())
    records, _ = _linear_records(teacher)
    with torch.autocast("cpu", dtype=torch.bfloat16):
        actual = getattr(teacher, method)(pixels.bfloat16(), mask, shapes)
        assert torch.is_autocast_enabled("cpu")  # restored after the teacher region
    assert records and all(not enabled and dtype == torch.float32 for enabled, dtype in records)
    final = actual[0] if isinstance(actual, tuple) else actual
    assert final.dtype == torch.float32
    assert torch.equal(final, expected)


def test_fp32_teacher_restores_the_matmul_precision():
    matmul = torch.backends.cuda.matmul
    saved = matmul.fp32_precision
    matmul.fp32_precision = "tf32"
    try:
        teacher = _teacher("fp32")
        seen = []
        teacher.model.register_forward_hook(lambda *_: seen.append(matmul.fp32_precision))
        teacher.encode_naflex(*_inputs())
        assert seen == ["ieee"]
        assert matmul.fp32_precision == "tf32"
    finally:
        matmul.fp32_precision = saved


def test_unknown_teacher_compute_is_rejected():
    with pytest.raises(ValueError, match="teacher compute"):
        _teacher("bf16")
