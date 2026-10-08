from types import SimpleNamespace

import torch
from torch import nn

from vlm.config.config_schema import AttentionRoutingDistillConfig, ModelConfig
from vlm.models import get_dynamic_vlm
from vlm.models.modeling_vlm import (
    attention_routing_margin,
    attention_routing_margin_and_image_message,
    caption_routing_query_indices,
    center_attention_messages,
    chunked_teacher_student_kl,
    chunked_visual_evidence_loss,
    chunked_visual_intervention_teacher_kl,
    chunked_visual_weighted_teacher_kl,
    normalized_depth_interpolation,
    uniform_attention_content_message_loss,
    uniform_attention_distribution_kl,
    uniform_attention_message_loss,
    uniform_attention_null_correction_loss,
    uniform_attention_routing_huber,
)
from vlm.train.vlm_trainer import reduce_counted_components
from vlm.vlm import attach_attention_routing_teacher


def test_attention_routing_defaults_are_disabled() -> None:
    config = ModelConfig(name="test")
    assert config.attention_routing_distill == AttentionRoutingDistillConfig()
    assert not config.attention_routing_distill.enabled
    assert config.attention_routing_distill.margin_weight == 1.0
    assert config.attention_routing_distill.message_weight == 0.0
    assert config.attention_routing_distill.message_content_weight == 0.0
    assert not config.attention_routing_distill.message_content_centered
    assert config.attention_routing_distill.message_content_vector_weight == 0.0
    assert config.attention_routing_distill.message_content_target_scale == 1.0
    assert config.attention_routing_distill.message_null_preservation_weight == 0.0
    assert config.attention_routing_distill.message_null_reference_checkpoint is None
    assert config.attention_routing_distill.message_null_reference_weight == 0.0
    assert config.attention_routing_distill.distribution_weight == 0.0
    assert config.attention_routing_distill.logit_weight == 0.0
    assert config.attention_routing_distill.visual_evidence_weight == 0.0
    assert config.attention_routing_distill.visual_target_weight == 0.0
    assert config.attention_routing_distill.visual_weighted_kl_weight == 0.0
    assert config.attention_routing_distill.visual_intervention_kl_weight == 0.0
    assert config.attention_routing_distill.caption_ce_weight == 1.0


def test_dynamic_vlm_exposes_attention_routing_loss_method() -> None:
    model_class, _ = get_dynamic_vlm("Qwen/Qwen3-0.6B")
    assert callable(model_class.compute_attention_routing_distill_loss)


def test_normalized_depth_mapping_is_exact_or_interpolated() -> None:
    assert normalized_depth_interpolation(4, 4) == [
        (0, 1, 0.0),
        (1, 2, 0.0),
        (2, 3, 0.0),
        (3, 3, 0.0),
    ]
    assert normalized_depth_interpolation(2, 4) == [(0, 1, 0.5), (2, 3, 0.5)]


def test_uniform_routing_loss_weights_every_student_layer_equally() -> None:
    students = [torch.tensor([[1.0]], requires_grad=True) for _ in range(3)]
    teachers = [torch.zeros((1, 1)) for _ in range(3)]
    valid = torch.ones((1, 1), dtype=torch.bool)
    loss_sum, count, layer_sums, _ = uniform_attention_routing_huber(
        students, teachers, valid, delta=1.0
    )
    assert count == 3
    torch.testing.assert_close(torch.stack(layer_sums), torch.full((3,), 0.5))
    (loss_sum / count).backward()
    for student in students:
        torch.testing.assert_close(student.grad, torch.full((1, 1), 1.0 / 3.0))


def test_null_correction_loss_preserves_zero_branch_and_penalizes_drift() -> None:
    valid = torch.tensor([[True, True]])
    target = [torch.ones((1, 2, 4))]
    zero = torch.zeros((1, 2, 4), requires_grad=True)
    loss, count, _, rms, relative = uniform_attention_null_correction_loss(
        [zero], target, valid, delta=1.0, amplitude_eps=1e-3
    )
    assert count == 2
    torch.testing.assert_close(loss, torch.zeros(()))
    torch.testing.assert_close(rms[0], torch.zeros(()))
    torch.testing.assert_close(relative[0], torch.zeros(()))

    drift = torch.full((1, 2, 4), 0.5, requires_grad=True)
    drift_loss, _, _, _, _ = uniform_attention_null_correction_loss(
        [drift], target, valid, delta=1.0, amplitude_eps=1e-3
    )
    drift_loss.backward()
    assert float(drift_loss.detach()) > 0
    assert drift.grad is not None and bool(drift.grad.gt(0).all())


def test_uniform_routing_loss_interpolates_unequal_teacher_depth() -> None:
    students = [torch.tensor([[1.0]]), torch.tensor([[5.0]])]
    teachers = [torch.full((1, 1), value) for value in (0.0, 2.0, 4.0, 6.0)]
    valid = torch.ones((1, 1), dtype=torch.bool)
    loss_sum, count, _, targets = uniform_attention_routing_huber(
        students, teachers, valid, delta=1.0
    )
    assert count == 2
    torch.testing.assert_close(loss_sum, torch.zeros(()))
    torch.testing.assert_close(targets[0], students[0])
    torch.testing.assert_close(targets[1], students[1])


def test_uniform_attention_distribution_kl_matches_each_head_and_backpropagates() -> None:
    student_logits = torch.tensor(
        [[[[2.0, 0.0, -1.0]], [[-1.0, 1.0, 0.0]]]], requires_grad=True
    )
    teacher_logits = torch.tensor([[[[0.0, 2.0, -1.0]], [[1.0, -1.0, 0.0]]]])
    student = student_logits.log_softmax(dim=-1)
    teacher = teacher_logits.log_softmax(dim=-1)
    valid = torch.ones((1, 1), dtype=torch.bool)
    loss_sum, count, layer_sums = uniform_attention_distribution_kl(
        [student, student], [teacher, teacher], valid
    )
    expected = nn.functional.kl_div(
        student, teacher.exp(), reduction="none"
    ).sum(dim=-1).mean(dim=1).sum()
    assert count == 2
    torch.testing.assert_close(torch.stack(layer_sums), expected.expand(2))
    torch.testing.assert_close(loss_sum, 2 * expected)
    loss_sum.backward()
    assert student_logits.grad is not None
    assert bool(torch.isfinite(student_logits.grad).all())


def test_uniform_message_loss_weights_all_layers_and_preserves_scale() -> None:
    students = [torch.tensor([[[2.0, 0.0]]], requires_grad=True) for _ in range(3)]
    teachers = [torch.tensor([[[1.0, 0.0]]]) for _ in range(3)]
    valid = torch.ones((1, 1), dtype=torch.bool)
    loss_sum, count, layer_sums, targets, direction_sums, amplitude_sums = (
        uniform_attention_message_loss(
            students,
            teachers,
            valid,
            amplitude_weight=0.25,
            delta=1.0,
            amplitude_eps=1e-3,
            cosine_eps=1e-6,
        )
    )
    assert count == 3
    torch.testing.assert_close(torch.stack(direction_sums), torch.zeros(3))
    assert bool((torch.stack(amplitude_sums) > 0).all())
    torch.testing.assert_close(torch.stack(layer_sums), 0.25 * torch.stack(amplitude_sums))
    assert all(target.shape == (1, 1, 2) for target in targets)
    (loss_sum / count).backward()
    for student in students:
        assert student.grad is not None
        assert student.grad[0, 0, 0] > 0
        torch.testing.assert_close(student.grad[0, 0, 1], torch.tensor(0.0))


def test_uniform_message_loss_has_finite_gradient_at_zero_message() -> None:
    student = torch.zeros((1, 1, 4), requires_grad=True)
    teacher = torch.ones((1, 1, 4))
    valid = torch.ones((1, 1), dtype=torch.bool)
    loss_sum, count, *_ = uniform_attention_message_loss(
        [student],
        [teacher],
        valid,
        amplitude_weight=0.25,
        delta=1.0,
        amplitude_eps=1e-3,
        cosine_eps=1e-6,
    )
    assert count == 1
    loss_sum.backward()
    assert student.grad is not None
    assert bool(torch.isfinite(student.grad).all())


def test_uniform_content_message_loss_matches_real_minus_null_and_backpropagates() -> None:
    student_real = torch.tensor([[[2.0, 1.0]]], requires_grad=True)
    student_null = torch.tensor([[[1.0, 1.0]]], requires_grad=True)
    teacher_real = torch.tensor([[[3.0, 2.0]]])
    teacher_null = torch.tensor([[[1.0, 2.0]]])
    valid = torch.ones((1, 1), dtype=torch.bool)
    loss_sum, count, _, targets, direction_sums, _ = (
        uniform_attention_content_message_loss(
            [student_real],
            [student_null],
            [teacher_real],
            [teacher_null],
            valid,
            amplitude_weight=0.25,
            delta=1.0,
            amplitude_eps=1e-3,
            cosine_eps=1e-6,
        )
    )
    assert count == 1
    torch.testing.assert_close(targets[0], torch.tensor([[[2.0, 0.0]]]))
    torch.testing.assert_close(direction_sums[0], torch.zeros(()))
    loss_sum.backward()
    assert student_real.grad is not None and student_null.grad is not None
    torch.testing.assert_close(student_real.grad, -student_null.grad)
    assert bool(torch.isfinite(student_real.grad).all())


def test_content_message_relative_vector_term_penalizes_orthogonal_energy() -> None:
    student_real = torch.tensor([[[1.0, 4.0]]], requires_grad=True)
    student_null = torch.zeros_like(student_real, requires_grad=True)
    teacher_real = torch.tensor([[[1.0, 0.0]]])
    teacher_null = torch.zeros_like(teacher_real)
    valid = torch.ones((1, 1), dtype=torch.bool)

    baseline, _, *_ = uniform_attention_content_message_loss(
        [student_real],
        [student_null],
        [teacher_real],
        [teacher_null],
        valid,
        amplitude_weight=0.0,
        delta=1.0,
        amplitude_eps=1e-3,
        cosine_eps=1e-6,
    )
    vector_loss, _, *_ = uniform_attention_content_message_loss(
        [student_real],
        [student_null],
        [teacher_real],
        [teacher_null],
        valid,
        amplitude_weight=0.0,
        delta=1.0,
        amplitude_eps=1e-3,
        cosine_eps=1e-6,
        vector_weight=1.0,
    )
    assert vector_loss > baseline
    vector_loss.backward()
    assert student_real.grad is not None and student_null.grad is not None
    assert student_real.grad[0, 0, 1] > 0
    torch.testing.assert_close(student_real.grad, -student_null.grad)


def test_content_message_target_scale_matches_causal_intervention_alpha() -> None:
    student_real = torch.tensor([[[0.5, 0.0]]], requires_grad=True)
    student_null = torch.zeros_like(student_real, requires_grad=True)
    teacher_real = torch.tensor([[[2.0, 0.0]]])
    teacher_null = torch.zeros_like(teacher_real)
    valid = torch.ones((1, 1), dtype=torch.bool)

    loss, count, _, targets, *_ = uniform_attention_content_message_loss(
        [student_real],
        [student_null],
        [teacher_real],
        [teacher_null],
        valid,
        amplitude_weight=0.25,
        delta=1.0,
        amplitude_eps=1e-3,
        cosine_eps=1e-6,
        vector_weight=1.0,
        target_scale=0.25,
    )
    assert count == 1
    torch.testing.assert_close(targets[0], torch.tensor([[[0.5, 0.0]]]))
    torch.testing.assert_close(loss, torch.zeros(()))
    loss.backward()
    assert student_real.grad is not None and student_null.grad is not None
    assert bool(torch.isfinite(student_real.grad).all())


def test_center_attention_messages_removes_per_query_image_mean() -> None:
    messages = [
        torch.tensor(
            [
                [[1.0, 2.0], [4.0, 8.0]],
                [[3.0, 4.0], [6.0, 10.0]],
                [[5.0, 6.0], [99.0, 99.0]],
            ]
        )
    ]
    valid = torch.tensor([[True, True], [True, True], [True, False]])
    centered, centered_valid = center_attention_messages(messages, valid)
    torch.testing.assert_close(
        centered[0][:, 0],
        torch.tensor([[-2.0, -2.0], [0.0, 0.0], [2.0, 2.0]]),
    )
    torch.testing.assert_close(
        centered[0][:2, 1], torch.tensor([[-1.0, -1.0], [1.0, 1.0]])
    )
    torch.testing.assert_close(centered_valid, valid)


def test_chunked_teacher_student_kl_matches_full_distribution_and_backpropagates() -> None:
    torch.manual_seed(7)
    student_hidden = torch.randn(7, 3, requires_grad=True)
    teacher_hidden = torch.randn(7, 3)
    student_head = nn.Linear(3, 11, bias=False)
    teacher_head = nn.Linear(3, 11, bias=False)
    student_logits = student_head(student_hidden).float()
    teacher_logits = teacher_head(teacher_hidden).float()
    teacher_logp = teacher_logits.log_softmax(dim=-1)
    expected = (teacher_logp.exp() * (teacher_logp - student_logits.log_softmax(dim=-1))).sum()

    actual = chunked_teacher_student_kl(
        student_hidden,
        teacher_hidden,
        student_head,
        teacher_head,
        chunk_size=3,
    )
    torch.testing.assert_close(actual, expected)
    actual.backward()
    assert student_hidden.grad is not None
    assert bool(torch.isfinite(student_hidden.grad).all())
    assert all(parameter.grad is None for parameter in teacher_head.parameters())


def test_chunked_visual_evidence_matches_centered_full_distribution() -> None:
    torch.manual_seed(11)
    student_real = torch.randn(5, 3, requires_grad=True)
    student_null = torch.randn(5, 3)
    teacher_real = torch.randn(5, 3)
    teacher_null = torch.randn(5, 3)
    student_head = nn.Linear(3, 7, bias=False)
    teacher_head = nn.Linear(3, 7, bias=False)

    sr = student_head(student_real).float().log_softmax(dim=-1)
    sn = student_head(student_null).float().log_softmax(dim=-1)
    tr = teacher_head(teacher_real).float().log_softmax(dim=-1)
    tn = teacher_head(teacher_null).float().log_softmax(dim=-1)
    weight = 0.5 * (tr.exp() + tn.exp())

    def centered(real: torch.Tensor, null: torch.Tensor) -> torch.Tensor:
        evidence = real - null
        return evidence - (weight * evidence).sum(-1, keepdim=True) / weight.sum(
            -1, keepdim=True
        )

    expected = (weight * (centered(sr, sn) - centered(tr, tn)).square()).sum()
    actual, metrics = chunked_visual_evidence_loss(
        student_real,
        student_null,
        teacher_real,
        teacher_null,
        student_head,
        teacher_head,
        target_token_ids=torch.tensor([0, 1, 2, 3, 4]),
        chunk_size=2,
    )
    torch.testing.assert_close(actual, expected)
    torch.testing.assert_close(metrics["loss_sum"], expected)
    target = torch.tensor([[0], [1], [2], [3], [4]])
    expected_target = (
        (sr - sn).gather(1, target) - (tr - tn).gather(1, target)
    ).square().sum()
    torch.testing.assert_close(metrics["target_loss_sum"], expected_target)
    actual.backward()
    assert student_real.grad is not None
    assert bool(torch.isfinite(student_real.grad).all())
    assert student_null.grad is None
    assert all(parameter.grad is None for parameter in teacher_head.parameters())


def test_chunked_visual_weighted_kl_matches_full_distribution_and_backpropagates() -> None:
    torch.manual_seed(19)
    student_real = torch.randn(6, 3, requires_grad=True)
    teacher_real = torch.randn(6, 3)
    teacher_null = torch.randn(6, 3)
    student_head = nn.Linear(3, 9, bias=False)
    teacher_head = nn.Linear(3, 9, bias=False)

    student_logp = student_head(student_real).float().log_softmax(dim=-1)
    teacher_real_logp = teacher_head(teacher_real).float().log_softmax(dim=-1)
    teacher_null_logp = teacher_head(teacher_null).float().log_softmax(dim=-1)
    teacher_probability = teacher_real_logp.exp()
    sensitivity = (
        teacher_probability * (teacher_real_logp - teacher_null_logp)
    ).sum(dim=-1)
    token_kl = (
        teacher_probability * (teacher_real_logp - student_logp)
    ).sum(dim=-1)
    expected = (sensitivity * token_kl).sum() * sensitivity.numel() / sensitivity.sum()

    actual, metrics = chunked_visual_weighted_teacher_kl(
        student_real,
        teacher_real,
        teacher_null,
        student_head,
        teacher_head,
        chunk_size=2,
    )
    torch.testing.assert_close(actual, expected)
    torch.testing.assert_close(metrics["loss_sum"], expected)
    torch.testing.assert_close(metrics["sensitivity_sum"], sensitivity.sum())
    torch.testing.assert_close(metrics["unweighted_kl_sum"], token_kl.sum())
    actual.backward()
    assert student_real.grad is not None
    assert bool(torch.isfinite(student_real.grad).all())
    assert all(parameter.grad is None for parameter in teacher_head.parameters())


def test_visual_intervention_kl_matches_both_distributions_and_backpropagates() -> None:
    torch.manual_seed(23)
    student_real = torch.randn(6, 3, requires_grad=True)
    student_null = torch.randn(6, 3, requires_grad=True)
    teacher_real = torch.randn(6, 3)
    teacher_null = torch.randn(6, 3)
    student_head = nn.Linear(3, 9, bias=False)
    teacher_head = nn.Linear(3, 9, bias=False)

    sr = student_head(student_real).float().log_softmax(dim=-1)
    sn = student_head(student_null).float().log_softmax(dim=-1)
    tr = teacher_head(teacher_real).float().log_softmax(dim=-1)
    tn = teacher_head(teacher_null).float().log_softmax(dim=-1)
    trp = tr.exp()
    tnp = tn.exp()
    sensitivity = (trp * (tr - tn)).sum(dim=-1).clamp_min(0.0)
    real_kl = (trp * (tr - sr)).sum(dim=-1)
    null_kl = (tnp * (tn - sn)).sum(dim=-1)
    expected = (
        (sensitivity * 0.5 * (real_kl + null_kl)).sum()
        * sensitivity.numel()
        / sensitivity.sum()
    )

    actual, metrics = chunked_visual_intervention_teacher_kl(
        student_real,
        student_null,
        teacher_real,
        teacher_null,
        student_head,
        teacher_head,
        chunk_size=2,
    )
    torch.testing.assert_close(actual, expected)
    torch.testing.assert_close(metrics["loss_sum"], expected)
    torch.testing.assert_close(metrics["sensitivity_sum"], sensitivity.sum())
    torch.testing.assert_close(metrics["real_kl_sum"], real_kl.sum())
    torch.testing.assert_close(metrics["null_kl_sum"], null_kl.sum())
    actual.backward()
    assert student_real.grad is not None and student_null.grad is not None
    assert bool(torch.isfinite(student_real.grad).all())
    assert bool(torch.isfinite(student_null.grad).all())
    assert all(parameter.grad is None for parameter in teacher_head.parameters())


def test_caption_queries_are_deterministic_and_require_an_image() -> None:
    labels = torch.tensor([[-100, -100, 10, 11, 12], [-100, -100, 20, 21, 22]])
    image_ids = torch.tensor([[0, -1, -1, -1, -1], [-1, -1, -1, -1, -1]])
    indices, valid = caption_routing_query_indices(
        labels,
        image_ids,
        ignore_index=-100,
        max_queries_per_sample=2,
    )
    torch.testing.assert_close(indices, torch.tensor([[1, 3], [0, 0]]))
    torch.testing.assert_close(
        valid,
        torch.tensor([[True, True], [False, False]]),
    )


class _ToyAttention(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.head_dim = 2
        self.num_key_value_groups = 1
        self.scaling = 1.0
        self.q_proj = nn.Linear(2, 2, bias=False)
        self.k_proj = nn.Linear(2, 2, bias=False)
        self.v_proj = nn.Linear(2, 2, bias=False)
        self.o_proj = nn.Linear(2, 2, bias=False)
        self.q_norm = nn.Identity()
        self.k_norm = nn.Identity()
        self.attention_dropout = 0.0
        with torch.no_grad():
            self.q_proj.weight.copy_(torch.eye(2))
            self.k_proj.weight.copy_(torch.eye(2))
            self.v_proj.weight.copy_(torch.eye(2))
            self.o_proj.weight.copy_(torch.eye(2))


def test_attention_margin_uses_exact_causal_image_and_text_key_sets() -> None:
    attention = _ToyAttention()
    hidden = torch.tensor([[[-1.0, 0.0], [1.0, 0.0], [0.0, 1.0], [1.0, 0.0]]])
    cos = torch.ones((1, 4, 2))
    sin = torch.zeros_like(cos)
    image_ids = torch.tensor([[-1, 0, 0, -1]])
    query = torch.tensor([[3]])
    causal = torch.ones((1, 1, 4, 4), dtype=torch.bool).tril()
    capture = {
        "hidden_states": hidden,
        "position_embeddings": (cos, sin),
        "attention_mask": causal,
    }
    margin = attention_routing_margin(capture, attention, query, image_ids)
    expected = torch.logsumexp(torch.tensor([1.0, 0.0]), dim=0) - torch.logsumexp(
        torch.tensor([-1.0, 1.0]), dim=0
    )
    torch.testing.assert_close(margin, expected.reshape(1, 1))

    # Masking one image key must remove it from the image log-sum-exp exactly.
    masked = causal.clone()
    masked[..., 3, 2] = False
    capture["attention_mask"] = masked
    masked_margin = attention_routing_margin(capture, attention, query, image_ids)
    masked_expected = torch.tensor(1.0) - torch.logsumexp(torch.tensor([-1.0, 1.0]), dim=0)
    torch.testing.assert_close(masked_margin, masked_expected.reshape(1, 1))


def test_attention_message_is_exact_image_contribution_after_softmax_and_o_proj() -> None:
    attention = _ToyAttention()
    hidden = torch.tensor([[[-1.0, 0.0], [1.0, 0.0], [0.0, 1.0], [1.0, 0.0]]])
    cos = torch.ones((1, 4, 2))
    sin = torch.zeros_like(cos)
    image_ids = torch.tensor([[-1, 0, 0, -1]])
    query = torch.tensor([[3]])
    causal = torch.ones((1, 1, 4, 4), dtype=torch.bool).tril()
    capture = {
        "hidden_states": hidden,
        "position_embeddings": (cos, sin),
        "attention_mask": causal,
    }
    margin, message = attention_routing_margin_and_image_message(
        capture, attention, query, image_ids
    )
    logits = torch.tensor([-1.0, 1.0, 0.0, 1.0])
    denominator = logits.exp().sum()
    expected_message = torch.tensor([torch.exp(torch.tensor(1.0)), 1.0]) / denominator
    torch.testing.assert_close(message, expected_message.reshape(1, 1, 2))
    torch.testing.assert_close(
        margin,
        attention_routing_margin(capture, attention, query, image_ids),
    )


def test_attention_message_includes_cross_modal_value_adapter_and_backpropagates() -> None:
    attention = _ToyAttention()
    attention.cross_modal_value_A = nn.Linear(2, 1, bias=False)
    attention.cross_modal_value_B = nn.Linear(1, 2, bias=False)
    attention.cross_modal_value_scaling = 1.0
    attention.cross_modal_value_log_gate = nn.Parameter(torch.tensor(-0.5))
    with torch.no_grad():
        attention.cross_modal_value_A.weight.copy_(torch.tensor([[1.0, 0.0]]))
        attention.cross_modal_value_B.weight.copy_(torch.tensor([[0.5], [-0.25]]))
    hidden = torch.tensor([[[-1.0, 0.0], [1.0, 0.0], [0.0, 1.0], [1.0, 0.0]]])
    cos = torch.ones((1, 4, 2))
    sin = torch.zeros_like(cos)
    capture = {
        "hidden_states": hidden,
        "position_embeddings": (cos, sin),
        "attention_mask": torch.ones((1, 1, 4, 4), dtype=torch.bool).tril(),
    }
    _, message = attention_routing_margin_and_image_message(
        capture,
        attention,
        torch.tensor([[3]]),
        torch.tensor([[-1, 0, 0, -1]]),
    )
    logits = torch.tensor([-1.0, 1.0, 0.0, 1.0])
    base = torch.tensor([torch.exp(torch.tensor(1.0)), 1.0]) / logits.exp().sum()
    expected = (base + torch.tensor([0.5 * base[0], -0.25 * base[0]])) * torch.exp(
        torch.tensor(-0.5)
    )
    torch.testing.assert_close(message, expected.reshape(1, 1, 2))
    message.square().sum().backward()
    assert attention.cross_modal_value_A.weight.grad is not None
    assert attention.cross_modal_value_B.weight.grad is not None
    assert attention.cross_modal_value_log_gate.grad is not None


def test_padded_fully_masked_query_cannot_poison_valid_message_gradients() -> None:
    attention = _ToyAttention()
    hidden = torch.tensor(
        [
            [[-1.0, 0.0], [1.0, 0.0], [0.0, 1.0], [1.0, 0.0]],
            [[-1.0, 0.0], [1.0, 0.0], [0.0, 1.0], [1.0, 0.0]],
        ],
        requires_grad=True,
    )
    cos = torch.ones((2, 4, 2))
    sin = torch.zeros_like(cos)
    image_ids = torch.tensor([[-1, 0, 0, -1], [-1, -1, -1, -1]])
    query = torch.tensor([[3], [0]])
    attention_mask = torch.ones((2, 1, 4, 4), dtype=torch.bool).tril()
    attention_mask[1] = False
    margin, message = attention_routing_margin_and_image_message(
        {
            "hidden_states": hidden,
            "position_embeddings": (cos, sin),
            "attention_mask": attention_mask,
        },
        attention,
        query,
        image_ids,
    )
    assert bool(torch.isfinite(margin).all())
    assert bool(torch.isfinite(message).all())
    valid = torch.tensor([[True], [False]])
    route_sum, *_ = uniform_attention_routing_huber([margin], [margin.detach()], valid, delta=1.0)
    message_sum, *_ = uniform_attention_message_loss(
        [message],
        [message.detach()],
        valid,
        amplitude_weight=0.25,
        delta=1.0,
        amplitude_eps=1e-3,
        cosine_eps=1e-6,
    )
    (route_sum + message_sum).backward()
    assert hidden.grad is not None
    assert bool(torch.isfinite(hidden.grad).all())
    assert all(
        parameter.grad is not None and bool(torch.isfinite(parameter.grad).all())
        for parameter in attention.parameters()
    )


def test_attention_routing_metrics_use_global_and_per_layer_query_counts() -> None:
    reduced = reduce_counted_components(
        {
            "attention_routing_loss_sum": torch.tensor(12.0),
            "attention_routing_student_margin_sum": torch.tensor(-8.0),
            "attention_routing_queries": torch.tensor(4.0),
            "attention_routing_l1_loss_sum": torch.tensor(3.0),
            "attention_routing_l1_margin_sum": torch.tensor(-2.0),
            "attention_routing_message_loss_sum": torch.tensor(2.0),
            "attention_routing_l1_message_loss_sum": torch.tensor(1.0),
            "attention_routing_logit_kl_sum": torch.tensor(6.0),
            "attention_routing_l1_queries": torch.tensor(2.0),
            "attention_routing_finite": torch.tensor(1.0),
        },
        world_size=1,
    )
    torch.testing.assert_close(reduced["attention_routing_loss"], torch.tensor(3.0))
    torch.testing.assert_close(reduced["attention_routing_student_margin"], torch.tensor(-2.0))
    torch.testing.assert_close(reduced["attention_routing_l1_loss"], torch.tensor(1.5))
    torch.testing.assert_close(reduced["attention_routing_l1_margin"], torch.tensor(-1.0))
    torch.testing.assert_close(reduced["attention_routing_message_loss"], torch.tensor(0.5))
    torch.testing.assert_close(reduced["attention_routing_logit_kl"], torch.tensor(1.5))
    torch.testing.assert_close(reduced["attention_routing_l1_message_loss"], torch.tensor(0.5))


def test_disabled_routing_teacher_is_not_loaded_or_serialized() -> None:
    model = nn.Linear(3, 2)
    model.config = SimpleNamespace(attention_routing_distill=False)
    before = set(model.state_dict())
    attach_attention_routing_teacher(model)
    assert not hasattr(model, "_attention_routing_teacher")

    teacher = nn.Linear(3, 2)
    model._attention_routing_teacher = [teacher]
    assert set(model.state_dict()) == before
    assert not any("teacher" in name for name, _ in model.named_parameters())
