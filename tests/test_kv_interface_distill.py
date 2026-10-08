from types import SimpleNamespace

import torch
from torch import nn

from vlm.config.config_schema import KVInterfaceDistillConfig, ModelConfig
from vlm.models import get_dynamic_vlm
from vlm.models.modeling_vlm import normalized_interface_mse_sum
from vlm.train.vlm_trainer import reduce_counted_components
from vlm.vlm import attach_kv_interface_teacher


def test_kv_interface_defaults_are_disabled() -> None:
    config = ModelConfig(name="test")
    assert config.kv_interface_distill == KVInterfaceDistillConfig()
    assert not config.kv_interface_distill.enabled


def test_dynamic_vlm_exposes_kv_interface_loss_method() -> None:
    model_class, _ = get_dynamic_vlm("Qwen/Qwen3-0.6B")
    assert callable(model_class.compute_kv_interface_distill_loss)


def test_normalized_interface_mse_is_zero_for_equal_rows() -> None:
    student = torch.randn(3, 2, 4, requires_grad=True)
    loss_sum, count = normalized_interface_mse_sum(student, student.detach().clone())
    assert count == 3
    torch.testing.assert_close(loss_sum, torch.zeros(()))
    loss_sum.backward()
    assert student.grad is not None
    assert torch.count_nonzero(student.grad) == 0


def test_normalized_interface_mse_uses_rows_and_only_trains_student() -> None:
    student = torch.zeros(2, 4, requires_grad=True)
    target = torch.ones(2, 4, requires_grad=True)
    loss_sum, count = normalized_interface_mse_sum(student, target)
    assert count == 2
    torch.testing.assert_close(loss_sum, torch.tensor(2.0))
    loss_sum.backward()
    assert student.grad is not None and torch.count_nonzero(student.grad) == student.numel()
    assert target.grad is None


def test_kv_interface_metrics_reduce_by_global_and_layer_rows() -> None:
    reduced = reduce_counted_components(
        {
            "kv_interface_loss_sum": torch.tensor(12.0),
            "kv_interface_k_sum": torch.tensor(4.0),
            "kv_interface_v_sum": torch.tensor(8.0),
            "kv_interface_rows": torch.tensor(4.0),
            "kv_interface_l16_k_sum": torch.tensor(3.0),
            "kv_interface_l16_v_sum": torch.tensor(5.0),
            "kv_interface_l16_rows": torch.tensor(2.0),
            "kv_interface_finite": torch.tensor(1.0),
        },
        world_size=1,
    )
    torch.testing.assert_close(reduced["kv_interface_loss"], torch.tensor(3.0))
    torch.testing.assert_close(reduced["kv_interface_k"], torch.tensor(1.0))
    torch.testing.assert_close(reduced["kv_interface_v"], torch.tensor(2.0))
    torch.testing.assert_close(reduced["kv_interface_l16_k"], torch.tensor(1.5))
    torch.testing.assert_close(reduced["kv_interface_l16_v"], torch.tensor(2.5))


def test_disabled_kv_interface_does_not_load_or_serialize_teacher() -> None:
    model = nn.Linear(3, 2)
    model.config = SimpleNamespace(kv_interface_distill=False)
    before = set(model.state_dict())
    attach_kv_interface_teacher(model)
    assert not hasattr(model, "_kv_interface_teacher")

    teacher = nn.Linear(3, 2)
    model._kv_interface_teacher = [teacher]
    assert set(model.state_dict()) == before
    assert not any("teacher" in name for name, _ in model.named_parameters())


def test_causal_teacher_prefix_matches_full_kv_with_padding_and_live_student_gradients():
    from test_caption_structure import tiny_model

    student = tiny_model()
    teacher = tiny_model(source_routed_attention_mode="none", visual_expert_attention=False)
    teacher.config.cross_modal_mask_mode = "none"
    teacher.eval().requires_grad_(False)
    student.config.kv_interface_layers = [1, 2]
    student.config.kv_interface_eps = 1e-6
    student.config.kv_interface_k_weight = 1.0
    student.config.kv_interface_v_weight = 1.0
    student._kv_interface_teacher = [teacher]
    embeds = torch.randn(2, 9, teacher.config.hidden_size)
    mask = torch.tensor([[1] * 9, [0, 0, 1, 1, 1, 1, 1, 1, 1]])
    positions = mask.cumsum(-1).sub(1).clamp_min(0)
    blocks = torch.tensor([[0, 0, 0, 0, -1, -1, -1, -1, -1], [-1, -1, 1, 1, -1, -1, -1, -1, -1]])
    k, v, handles = {}, {}, []

    def capture(store, index):
        return lambda _m, _a, out: store.__setitem__(index, out.detach().clone())

    for i, layer in enumerate(teacher.model.layers, 1):
        handles += [
            layer.self_attn.k_norm.register_forward_hook(capture(k, i)),
            layer.self_attn.v_proj.register_forward_hook(capture(v, i)),
        ]
    teacher.model(
        inputs_embeds=embeds, attention_mask=mask, position_ids=positions, use_cache=False
    )
    for h in handles:
        h.remove()
    teacher.encode_images = lambda *a: (None, None)
    teacher.prepare_inputs_labels_for_multimodal = lambda *a, **kw: (
        None,
        positions,
        mask,
        None,
        embeds,
        None,
        blocks,
        None,
        None,
    )
    lengths = []
    handle = teacher.model.register_forward_pre_hook(
        lambda _m, _a, kw: lengths.append(kw["inputs_embeds"].shape[1]), with_kwargs=True
    )
    k = {i: t.requires_grad_() for i, t in k.items()}
    v = {i: t.requires_grad_() for i, t in v.items()}
    inputs = dict(
        image_block_ids=blocks,
        teacher_input_ids=torch.ones(2, 6, dtype=torch.long),
        teacher_attention_mask=None,
        teacher_position_ids=None,
        teacher_labels=torch.ones(2, 6, dtype=torch.long),
        teacher_images=[torch.rand(4, 768), torch.rand(2, 768)],
        teacher_image_positions=[
            torch.tensor([[0, 0], [1, 0], [0, 1], [1, 1]]),
            torch.tensor([[0, 0], [1, 0]]),
        ],
    )
    loss, _ = student.compute_kv_interface_distill_loss(k, v, **inputs)
    torch.testing.assert_close(loss, torch.zeros(()), atol=1e-10, rtol=0)
    shifted_v = {i: t + 0.2 for i, t in v.items()}
    loss, _ = student.compute_kv_interface_distill_loss(k, shifted_v, **inputs)
    assert loss > 0
    loss.backward()
    assert all(t.grad[blocks >= 0].abs().sum() > 0 for t in v.values())
    assert all(t.grad[blocks < 0].abs().sum() == 0 for t in v.values())
    assert all(p.grad is None for p in teacher.parameters())
    assert lengths == [4, 4]  # Full sequence was 9, no image row was dropped.
    handle.remove()
