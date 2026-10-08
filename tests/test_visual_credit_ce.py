from types import SimpleNamespace

import torch
from torch import nn

from vlm.config.config_schema import VisualCreditCEConfig
from vlm.models.modeling_vlm import (
    align_caption_credit_states,
    distributed_weighted_mean,
    shape_matched_cyclic_raw_patches,
    visual_credit_weighted_ce_sums,
)
from vlm.train.vlm_trainer import reduce_counted_components
from vlm.vlm import attach_visual_credit_teacher


def test_visual_credit_defaults_add_no_manual_weight_or_threshold() -> None:
    config = VisualCreditCEConfig()
    assert not config.enabled
    assert config.teacher_checkpoint is None
    assert config.loss_chunk_size > 0
    assert not hasattr(config, "weight")
    assert not hasattr(config, "threshold")


def test_positive_teacher_credit_exactly_reweights_student_ce_and_gradients() -> None:
    student = torch.tensor(
        [[0.1, 0.2, 0.3], [0.4, -0.1, 0.2], [-0.2, 0.5, 0.1]],
        requires_grad=True,
    )
    teacher_real = torch.tensor([[3.0, 0.0, 0.0], [0.0, 0.5, 0.0], [0.0, 0.0, 0.1]])
    teacher_shuffled = torch.tensor([[0.0, 0.0, 0.0], [0.0, 3.0, 0.0], [0.0, 0.0, -1.0]])
    targets = torch.tensor([0, 1, 2])
    student_head = nn.Linear(3, 3, bias=False)
    teacher_head = nn.Linear(3, 3, bias=False)
    with torch.no_grad():
        student_head.weight.copy_(torch.eye(3))
        teacher_head.weight.copy_(torch.eye(3))

    weighted_sum, metrics = visual_credit_weighted_ce_sums(
        student,
        teacher_real,
        teacher_shuffled,
        targets,
        student_head,
        teacher_head,
        chunk_size=2,
    )
    real_nll = nn.functional.cross_entropy(teacher_real, targets, reduction="none")
    shuffled_nll = nn.functional.cross_entropy(teacher_shuffled, targets, reduction="none")
    weights = (shuffled_nll - real_nll).clamp_min(0)
    student_nll = nn.functional.cross_entropy(student, targets, reduction="none")
    expected = (weights * student_nll).sum()
    torch.testing.assert_close(weighted_sum, expected)
    torch.testing.assert_close(metrics["weight_sum"], weights.sum())
    torch.testing.assert_close(metrics["positive_tokens"], weights.gt(0).sum().float())
    assert weights[1].item() == 0.0

    weighted_sum.backward()
    expected_student = student.detach().clone().requires_grad_(True)
    (
        weights * nn.functional.cross_entropy(expected_student, targets, reduction="none")
    ).sum().backward()
    torch.testing.assert_close(student.grad, expected_student.grad)
    assert all(parameter.grad is None for parameter in teacher_head.parameters())


def test_checkpointed_visual_credit_ce_matches_direct_loss_and_gradients() -> None:
    torch.manual_seed(41)
    direct = torch.randn(7, 5, requires_grad=True)
    checkpointed = direct.detach().clone().requires_grad_(True)
    teacher_real = torch.randn(7, 5)
    teacher_shuffled = torch.randn(7, 5)
    targets = torch.randint(0, 11, (7,))
    direct_head = nn.Linear(5, 11, bias=False)
    checkpointed_head = nn.Linear(5, 11, bias=False)
    checkpointed_head.load_state_dict(direct_head.state_dict())
    teacher_head = nn.Linear(5, 11, bias=False)

    direct_loss, _ = visual_credit_weighted_ce_sums(
        direct,
        teacher_real,
        teacher_shuffled,
        targets,
        direct_head,
        teacher_head,
        chunk_size=3,
    )
    checkpointed_loss, _ = visual_credit_weighted_ce_sums(
        checkpointed,
        teacher_real,
        teacher_shuffled,
        targets,
        checkpointed_head,
        teacher_head,
        chunk_size=3,
        checkpoint_chunks=True,
    )
    torch.testing.assert_close(checkpointed_loss, direct_loss)
    direct_loss.backward()
    checkpointed_loss.backward()
    torch.testing.assert_close(checkpointed.grad, direct.grad)
    torch.testing.assert_close(checkpointed_head.weight.grad, direct_head.weight.grad)


def test_distributed_weighted_mean_world_one_and_zero_anchor() -> None:
    parameter = torch.tensor(3.0, requires_grad=True)
    loss, total_weight = distributed_weighted_mean(parameter * 2.0, torch.tensor(4.0))
    torch.testing.assert_close(loss, torch.tensor(1.5))
    torch.testing.assert_close(total_weight, torch.tensor(4.0, dtype=torch.float64))
    loss.backward()
    torch.testing.assert_close(parameter.grad, torch.tensor(0.5))

    parameter.grad = None
    zero, zero_weight = distributed_weighted_mean(parameter, torch.tensor(0.0))
    assert zero.item() == 0.0 and zero_weight.item() == 0.0
    zero.backward()
    assert parameter.grad is not None and parameter.grad.item() == 0.0


def test_shape_matched_cyclic_donor_preserves_recipient_grid_without_fixed_point() -> None:
    # 2x2 RGB patches: image 0 is 1x2, image 1 is 2x1.
    image0 = torch.zeros(2, 12)
    image0[0] = 0.1
    image0[1] = 0.2
    image1 = torch.zeros(2, 12)
    image1[0] = 0.8
    image1[1] = 0.9
    positions0 = torch.tensor([[0, 0], [1, 0]])
    positions1 = torch.tensor([[0, 0], [0, 1]])

    shuffled = shape_matched_cyclic_raw_patches([image0, image1], [positions0, positions1])
    assert shuffled[0].shape == image0.shape
    assert shuffled[1].shape == image1.shape
    assert float(shuffled[0].mean()) > 0.7
    assert float(shuffled[1].mean()) < 0.3


def test_caption_credit_alignment_uses_caption_ordinal() -> None:
    student = torch.arange(2 * 7 * 3, dtype=torch.float32).reshape(2, 7, 3)
    teacher_real = torch.arange(2 * 5 * 3, dtype=torch.float32).reshape(2, 5, 3)
    teacher_shuffled = teacher_real + 100
    student_labels = torch.tensor(
        [[-100, -100, 11, 12, 13, -100, -100], [-100, 21, 22, -100, -100, -100, -100]]
    )
    teacher_labels = torch.tensor([[-100, 11, 12, 13, -100], [-100, 21, 22, -100, -100]])

    aligned_student, aligned_real, aligned_shuffled, targets = align_caption_credit_states(
        student,
        student_labels,
        teacher_real,
        teacher_shuffled,
        teacher_labels,
        torch.tensor([True, False]),
        ignore_index=-100,
    )
    assert targets.tolist() == [11, 12, 13]
    torch.testing.assert_close(aligned_student, student[0, torch.tensor([1, 2, 3])])
    torch.testing.assert_close(aligned_real, teacher_real[0, torch.tensor([0, 1, 2])])
    torch.testing.assert_close(aligned_shuffled, teacher_shuffled[0, torch.tensor([0, 1, 2])])


def test_visual_credit_teacher_is_frozen_off_tree_and_checkpoint_unchanged(monkeypatch) -> None:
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
        visual_credit_ce=True,
        visual_credit_teacher_checkpoint="external",
    )
    model.lm_head = nn.Linear(4, 2, bias=False)
    before = set(model.state_dict())

    attach_visual_credit_teacher(model, SimpleNamespace(tokenizer=Tokenizer()))

    assert model._visual_credit_teacher == [teacher]
    assert not teacher.training
    assert all(not parameter.requires_grad for parameter in teacher.parameters())
    assert set(model.state_dict()) == before
    assert all("visual_credit" not in name for name, _ in model.named_parameters())


def test_visual_credit_metrics_use_weight_and_token_denominators() -> None:
    reduced = reduce_counted_components(
        {
            "visual_credit_loss_weighted_sum": torch.tensor(6.0),
            "visual_credit_raw_sum": torch.tensor(1.0),
            "visual_credit_positive_sum": torch.tensor(3.0),
            "visual_credit_positive_tokens": torch.tensor(2.0),
            "visual_credit_weight_sum": torch.tensor(3.0),
            "visual_credit_weight_sq_sum": torch.tensor(5.0),
            "visual_credit_tokens": torch.tensor(4.0),
            "visual_credit_max": torch.tensor(2.0),
            "visual_credit_finite": torch.tensor(1.0),
        },
        world_size=1,
    )
    torch.testing.assert_close(reduced["visual_credit_weighted_ce"], torch.tensor(2.0))
    torch.testing.assert_close(reduced["visual_credit_raw_mean"], torch.tensor(0.25))
    torch.testing.assert_close(reduced["visual_credit_positive_mean"], torch.tensor(1.5))
    torch.testing.assert_close(reduced["visual_credit_positive_fraction"], torch.tensor(0.5))
    torch.testing.assert_close(reduced["visual_credit_effective_tokens"], torch.tensor(1.8))
