from types import SimpleNamespace

import pytest
import torch
from torch import nn

from vlm.models.modeling_vlm import caption_only_eos_inputs
from vlm.train.vlm_trainer import alternating_update_counts, reverse_native_task
from vlm.vlm import attach_reverse_native_teacher


def test_caption_only_inputs_extract_only_supervised_suffix_and_true_eos() -> None:
    labels = torch.tensor(
        [
            [-100, -100, 31, 32, 2],
            [-100, 41, 2, -100, -100],
        ]
    )
    token_ids, mask, eos_positions = caption_only_eos_inputs(
        labels, ignore_index=-100, eos_token_id=2, pad_token_id=0
    )
    assert token_ids.tolist() == [[31, 32, 2], [41, 2, 0]]
    assert mask.tolist() == [[True, True, True], [True, True, False]]
    assert eos_positions.tolist() == [2, 1]
    assert not bool((token_ids == -200).any())


def test_caption_only_inputs_reject_noncontiguous_or_missing_eos() -> None:
    with pytest.raises(ValueError, match="contiguous"):
        caption_only_eos_inputs(
            torch.tensor([[-100, 7, -100, 2]]),
            ignore_index=-100,
            eos_token_id=2,
            pad_token_id=0,
        )
    with pytest.raises(ValueError, match="must end in EOS"):
        caption_only_eos_inputs(
            torch.tensor([[-100, 7, 8]]),
            ignore_index=-100,
            eos_token_id=2,
            pad_token_id=0,
        )


def test_alternation_is_optimizer_step_based_and_resume_stable() -> None:
    assert [reverse_native_task(step) for step in range(6)] == [
        False,
        True,
        False,
        True,
        False,
        True,
    ]
    assert alternating_update_counts(0) == (0, 0)
    assert alternating_update_counts(3) == (2, 1)
    assert alternating_update_counts(4) == (2, 2)
    assert alternating_update_counts(45_334) == (22_667, 22_667)
    with pytest.raises(ValueError, match="non-negative"):
        reverse_native_task(-1)


def test_reverse_teacher_is_frozen_and_kept_out_of_checkpoint_tree(monkeypatch) -> None:
    class FakeTeacher(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.student = SimpleNamespace(config=SimpleNamespace(hidden_size=4))
            self.weight = nn.Parameter(torch.randn(4, 4))
            self.student.model = SimpleNamespace(layers=[object()] * 28)

    fake = FakeTeacher()
    monkeypatch.setattr(
        "vlm.models.vision_distill_student.ArmCVisionEncoder.from_stage1_checkpoint",
        lambda _: fake,
    )
    model = nn.Module()
    model.config = SimpleNamespace(
        hidden_size=4,
        reverse_native_alignment=True,
        reverse_native_teacher_checkpoint="approved-stage1",
    )
    model.shared = nn.Linear(4, 4)

    attach_reverse_native_teacher(model)

    assert model._reverse_native_teacher == [fake]
    assert not fake.training
    assert all(not parameter.requires_grad for parameter in fake.parameters())
    assert all("reverse_native" not in name for name in model.state_dict())
    assert set(dict(model.named_parameters())) == {"shared.weight", "shared.bias"}
