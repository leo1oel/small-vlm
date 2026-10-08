from types import SimpleNamespace

import torch
from torch import nn

from vlm.config.config_schema import VisualEffectDistillConfig
from vlm.models.modeling_vlm import (
    align_caption_effect_states,
    chunked_visual_evidence_loss,
)
from vlm.train.vlm_trainer import reduce_counted_components
from vlm.vlm import attach_visual_effect_teacher


def test_visual_effect_defaults_are_one_auxiliary_without_manual_depth() -> None:
    config = VisualEffectDistillConfig()
    assert not config.enabled
    assert config.weight == 1.0
    assert config.teacher_checkpoint is None
    assert config.loss_chunk_size > 0


def test_caption_effect_alignment_uses_caption_ordinal_not_image_prefix_length() -> None:
    student_real = torch.arange(2 * 7 * 3, dtype=torch.float32).reshape(2, 7, 3)
    student_null = student_real + 100
    teacher_real = torch.arange(2 * 5 * 3, dtype=torch.float32).reshape(2, 5, 3)
    teacher_null = teacher_real + 200
    student_labels = torch.tensor(
        [[-100, -100, 11, 12, 13, -100, -100], [-100, 21, 22, -100, -100, -100, -100]]
    )
    teacher_labels = torch.tensor([[-100, 11, 12, 13, -100], [-100, 21, 22, -100, -100]])

    sr, sn, tr, tn, targets = align_caption_effect_states(
        student_real,
        student_null,
        student_labels,
        teacher_real,
        teacher_null,
        teacher_labels,
        torch.tensor([True, False]),
        ignore_index=-100,
    )

    assert targets.tolist() == [11, 12, 13]
    torch.testing.assert_close(sr, student_real[0, torch.tensor([1, 2, 3])])
    torch.testing.assert_close(sn, student_null[0, torch.tensor([1, 2, 3])])
    torch.testing.assert_close(tr, teacher_real[0, torch.tensor([0, 1, 2])])
    torch.testing.assert_close(tn, teacher_null[0, torch.tensor([0, 1, 2])])


def test_checkpointed_visual_effect_matches_direct_loss_and_gradients() -> None:
    torch.manual_seed(37)
    direct_real = torch.randn(7, 5, requires_grad=True)
    checkpointed_real = direct_real.detach().clone().requires_grad_(True)
    student_null = torch.randn(7, 5)
    teacher_real = torch.randn(7, 5)
    teacher_null = torch.randn(7, 5)
    direct_head = nn.Linear(5, 13, bias=False)
    checkpointed_head = nn.Linear(5, 13, bias=False)
    checkpointed_head.load_state_dict(direct_head.state_dict())
    teacher_head = nn.Linear(5, 13, bias=False)

    direct_loss, _ = chunked_visual_evidence_loss(
        direct_real,
        student_null,
        teacher_real,
        teacher_null,
        direct_head,
        teacher_head,
        chunk_size=3,
    )
    checkpointed_loss, _ = chunked_visual_evidence_loss(
        checkpointed_real,
        student_null,
        teacher_real,
        teacher_null,
        checkpointed_head,
        teacher_head,
        chunk_size=3,
        checkpoint_chunks=True,
    )
    torch.testing.assert_close(checkpointed_loss, direct_loss)
    direct_loss.backward()
    checkpointed_loss.backward()
    torch.testing.assert_close(checkpointed_real.grad, direct_real.grad)
    torch.testing.assert_close(checkpointed_head.weight.grad, direct_head.weight.grad)
    assert all(parameter.grad is None for parameter in teacher_head.parameters())


def test_visual_effect_teacher_is_frozen_and_off_checkpoint_tree(monkeypatch) -> None:
    class Tokenizer:
        def get_vocab(self) -> dict[str, int]:
            return {"a": 0, "b": 1}

    class FakeTeacher(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.lm_head = nn.Linear(4, 2, bias=False)
            self.config = SimpleNamespace(conversation_version="plain")
            self.model = SimpleNamespace(vision_model=object())

    teacher = FakeTeacher()
    teacher_processor = SimpleNamespace(tokenizer=Tokenizer())
    monkeypatch.setattr(
        "vlm.inference.eval.load_model",
        lambda *_args, **_kwargs: (teacher, teacher_processor, {}),
    )
    model = nn.Module()
    model.config = SimpleNamespace(
        visual_effect_distill=True,
        visual_effect_teacher_checkpoint="external",
    )
    model.lm_head = nn.Linear(4, 2, bias=False)
    before = set(model.state_dict())

    attach_visual_effect_teacher(model, SimpleNamespace(tokenizer=Tokenizer()))

    assert model._visual_effect_teacher == [teacher]
    assert not teacher.training
    assert all(not parameter.requires_grad for parameter in teacher.parameters())
    assert set(model.state_dict()) == before
    assert all("visual_effect_teacher" not in name for name, _ in model.named_parameters())


def test_visual_effect_metrics_reduce_by_supervised_token_count() -> None:
    reduced = reduce_counted_components(
        {
            "visual_effect_loss_sum": torch.tensor(6.0),
            "visual_effect_cosine_sum": torch.tensor(3.0),
            "visual_effect_valid_tokens": torch.tensor(3.0),
            "visual_effect_finite": torch.tensor(1.0),
        },
        world_size=1,
    )
    torch.testing.assert_close(reduced["visual_effect_loss"], torch.tensor(2.0))
    torch.testing.assert_close(reduced["visual_effect_cosine"], torch.tensor(1.0))
    torch.testing.assert_close(reduced["visual_effect_valid_tokens"], torch.tensor(3.0))
