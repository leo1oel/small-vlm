import json
from types import SimpleNamespace
from typing import Any

import pytest
import torch
from PIL import Image
from safetensors.torch import save_file
from torch import nn
from transformers.models.qwen3.configuration_qwen3 import Qwen3Config
from transformers.models.qwen3.modeling_qwen3 import Qwen3Model

from vlm.data.energon_dataset import prepare_vision_distill_image
from vlm.models.modeling_vlm import (
    continued_distill_readout_states,
    init_visual_lora,
    install_visual_experts,
    install_visual_lora,
)
from vlm.models.vision_distill_student import (
    ArmCVisionEncoder,
    VisionDistillStudent,
    encode_stage1_features,
    initialize_continued_distill_projection,
    initialize_shared_down_from_stage1,
    load_continued_distill_contract,
    load_vision_distill_checkpoint,
    load_vision_distill_vlm_checkpoint,
    native_trunk_state_dict,
    stage1_objective_kwargs,
    stage1_preprocessing_errors,
    transplant_vision_distill_checkpoint,
)
from vlm.models.visual_distill import VisualDistillTeacher
from vlm.train.vision_distill_trainer import (
    VISION_DISTILL_MANIFEST,
    VisionDistillTrainer,
    ddp_counted_loss,
    render_feature_visualizations,
    validate_vision_distill_manifest,
    vision_distill_optimizer_groups,
)
from vlm.vlm import _init_fresh_visual_lora


def test_reference_loss_sums() -> None:
    student = torch.tensor([[[0.0, 2.0], [1.0, 0.0]]])
    teacher = torch.tensor([[[1.0, 2.0], [0.0, 1.0]]])
    got = VisionDistillStudent.loss_sums(student, teacher, beta=0.001)
    expected = torch.nn.functional.smooth_l1_loss(student, teacher, beta=0.001, reduction="sum")
    assert torch.equal(got["amplitude_sum"], expected)
    assert got["amplitude_count"].item() == 4
    assert got["direction_count"].item() == 2


def test_reference_mse_loss_sum() -> None:
    student = torch.tensor([[[0.0, 2.0], [1.0, 0.0]]])
    teacher = torch.tensor([[[1.0, 2.0], [0.0, 1.0]]])
    got = VisionDistillStudent.loss_sums(student, teacher, amplitude_loss="mse")
    expected = torch.nn.functional.mse_loss(student, teacher, reduction="sum")
    assert torch.equal(got["amplitude_sum"], expected)
    assert got["amplitude_count"].item() == student.numel()


def test_patch_relation_matches_cosine_gram_and_preserves_patch_order() -> None:
    student = torch.tensor([[[1.0, 0.0], [1.0, 1.0], [0.0, 1.0]]], requires_grad=True)
    teacher = torch.tensor([[[1.0, 0.0], [0.0, 1.0], [1.0, 1.0]]])
    mask = torch.ones(1, 3, dtype=torch.bool)
    got = VisionDistillStudent.patch_relation_loss_sums(student, teacher, mask)
    student_unit = torch.nn.functional.normalize(student, dim=-1)
    teacher_unit = torch.nn.functional.normalize(teacher, dim=-1)
    expected = (
        (student_unit @ student_unit.transpose(1, 2) - teacher_unit @ teacher_unit.transpose(1, 2))
        .square()
        .mean()
    )
    torch.testing.assert_close(got["patch_relation_sum"], expected)
    assert got["patch_relation_count"].item() == 1

    reordered = VisionDistillStudent.patch_relation_loss_sums(student, teacher[:, [0, 2, 1]], mask)
    assert not torch.equal(got["patch_relation_sum"], reordered["patch_relation_sum"])


def test_patch_relation_is_padding_and_grid_size_invariant() -> None:
    student = torch.tensor(
        [
            [[1.0, 0.0], [1.0, 1.0], [100.0, -100.0]],
            [[0.0, 1.0], [1.0, 1.0], [1.0, 0.0]],
        ],
        requires_grad=True,
    )
    teacher = torch.tensor(
        [
            [[1.0, 0.0], [0.0, 1.0], [-999.0, 999.0]],
            [[1.0, 0.0], [1.0, 1.0], [0.0, 1.0]],
        ]
    )
    mask = torch.tensor([[True, True, False], [True, True, True]])
    batched = VisionDistillStudent.patch_relation_loss_sums(student, teacher, mask)
    singles = [
        VisionDistillStudent.patch_relation_loss_sums(
            student[index : index + 1, :length],
            teacher[index : index + 1, :length],
            torch.ones(1, length, dtype=torch.bool),
        )["patch_relation_sum"]
        for index, length in enumerate((2, 3))
    ]
    torch.testing.assert_close(batched["patch_relation_sum"], sum(singles))
    assert batched["patch_relation_count"].item() == 2
    batched["patch_relation_sum"].backward()
    assert torch.count_nonzero(student.grad[0, 2]) == 0


def test_patch_relation_zero_weight_preserves_raw_mse_objective() -> None:
    model = VisionDistillStudent(
        _qwen_config(1),
        teacher_dim=8,
        num_source_layers=1,
        amplitude_loss="mse",
        amplitude_weight=1.0,
        direction_weight=0.0,
        patch_relation_weight=0.0,
    )
    output = model(
        torch.randn(2, 4, 768),
        teacher_targets=torch.randn(2, 4, 8),
        pixel_attention_mask=torch.tensor([[True, True, True, True], [True, True, False, False]]),
    )
    assert "patch_relation_sum" not in output.metrics
    torch.testing.assert_close(
        output.loss,
        output.metrics["amplitude_sum"] / output.metrics["amplitude_count"],
    )


def test_patch_relation_ddp_counted_mean_keeps_gradient() -> None:
    local_sums = [torch.tensor(0.6, requires_grad=True), torch.tensor(1.2, requires_grad=True)]
    global_count = torch.tensor(3.0)
    rank_losses = [ddp_counted_loss(value, global_count, 2) for value in local_sums]
    torch.testing.assert_close(torch.stack(rank_losses).mean(), torch.tensor(0.6))
    sum(rank_losses).backward()
    assert all(value.grad is not None for value in local_sums)
    torch.testing.assert_close(
        torch.stack([value.grad for value in local_sums]), torch.full((2,), 2 / 3)
    )


def test_stage1_objective_manifest_reconstruction() -> None:
    assert stage1_objective_kwargs({}) == {
        "stage1_projector": "linear",
        "attention_distill_weight": 0.0,
        "value_relation_distill_weight": 0.0,
    }
    assert stage1_objective_kwargs(
        {
            "unic_ladder_of_projectors": {},
            "attention_distillation": {
                "weight": 0.1,
                "value_relation": {"weight": 0.2},
            },
        }
    ) == {
        "stage1_projector": "unic_lp",
        "attention_distill_weight": 0.1,
        "value_relation_distill_weight": 0.2,
    }


def test_unic_ladder_uses_independent_unnormalized_projectors() -> None:
    model = VisionDistillStudent(
        _qwen_config(2),
        teacher_dim=8,
        num_source_layers=2,
        arm="E",
        stage1_projector="unic_lp",
    )
    assert model.unic_lp_projectors is not None
    first, final = model.unic_lp_projectors
    assert first.fc1.weight.shape == (1024, 1024)
    assert final.fc1.weight.shape == (4096, 1024)
    assert not any(isinstance(module, nn.LayerNorm | nn.RMSNorm) for module in first.modules())
    assert not model.distill_projection.weight.requires_grad
    blocks = (torch.randn(1, 3, 1024), torch.randn(1, 3, 1024))
    mask = torch.tensor([[True, True, False]])
    projected = model._project_training_features(torch.empty(1, 3, 1024), blocks, mask)
    expected = first(blocks[0]) + final(blocks[1])
    torch.testing.assert_close(projected[:, :2], expected[:, :2])
    assert torch.count_nonzero(projected[:, 2]) == 0
    projected.sum().backward()
    assert first.fc1.weight.grad is not None
    assert final.fc2.weight.grad is not None


def test_dune_transformer_projector_masks_padding_and_preserves_valid_rows() -> None:
    torch.manual_seed(5)
    model = VisionDistillStudent(
        _qwen_config(1), teacher_dim=8, num_source_layers=1, stage1_projector="dune_tp"
    ).eval()
    assert model.dune_tp_projector is not None
    projector = model.dune_tp_projector
    assert torch.equal(projector.layer_scale1, torch.full_like(projector.layer_scale1, 1.0e-4))
    assert torch.equal(projector.layer_scale2, torch.full_like(projector.layer_scale2, 1.0e-4))
    valid = torch.randn(1, 2, 1024)
    mask = torch.tensor([[True, True, False]])
    first = projector(torch.cat((valid, torch.randn(1, 1, 1024)), 1), mask)
    second = projector(torch.cat((valid, torch.randn(1, 1, 1024) * 1000), 1), mask)
    torch.testing.assert_close(first[:, :2], second[:, :2])
    projected = model._project_training_features(
        torch.cat((valid, torch.randn(1, 1, 1024)), 1), (), mask
    )
    assert torch.count_nonzero(projected[:, 2]) == 0


def test_attention_relation_kl_is_head_count_independent_and_masks_padding() -> None:
    torch.manual_seed(9)
    left = torch.randn(2, 16, 3, 8, requires_grad=True)
    right = torch.randn(2, 16, 3, 8, requires_grad=True)
    mask = torch.tensor([[True, True, False], [True, True, True]])
    relation = VisionDistillStudent._head_averaged_relation(left, right, mask, 8**-0.5)
    assert relation.shape == (2, 3, 3)
    assert torch.count_nonzero(relation[0, 2]) == 0
    torch.testing.assert_close(relation[0, :2, :2].sum(-1), torch.ones(2))
    loss = VisionDistillStudent._relation_kl_sum(relation, relation.detach(), mask)
    torch.testing.assert_close(loss, torch.zeros_like(loss), atol=1.0e-6, rtol=0)
    loss.backward()
    assert torch.count_nonzero(left.grad[0, :, 2]) == 0
    assert torch.count_nonzero(right.grad[0, :, 2]) == 0


def test_siglip2_teacher_relation_api_keeps_final_target_and_masks_padding() -> None:
    class FakeAttention(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.head_dim = 2
            self.scale = 2**-0.5
            self.q_proj = nn.Linear(4, 4)
            self.k_proj = nn.Linear(4, 4)
            self.v_proj = nn.Linear(4, 4)

    class FakeLayer(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.layer_norm1 = nn.Identity()
            self.self_attn = FakeAttention()

    class FakeSiglip2(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.config = SimpleNamespace(hidden_size=4, num_hidden_layers=2)
            self.encoder = nn.Module()
            self.encoder.layers = nn.ModuleList([FakeLayer(), FakeLayer()])

        def forward(self, **kwargs):
            assert kwargs["output_hidden_states"] is True
            embedding = kwargs["pixel_values"][..., :4]
            blocks = (embedding + 1, embedding + 2)
            return SimpleNamespace(
                last_hidden_state=torch.full_like(embedding, 99),
                hidden_states=(embedding, *blocks),
            )

    teacher = VisualDistillTeacher("siglip2", "unused", model=FakeSiglip2())
    mask = torch.tensor([[True, True, False]])
    final, attention, values = teacher.encode_naflex_with_relations(
        torch.randn(1, 3, 768), mask, torch.tensor([[1, 2]]), include_values=True
    )
    assert torch.equal(final, torch.full_like(final, 99))
    assert len(attention) == len(values) == 2
    assert attention[0].shape == values[0].shape == (1, 3, 3)
    assert torch.count_nonzero(attention[0][:, 2]) == 0
    assert torch.count_nonzero(values[0][:, 2]) == 0
    torch.testing.assert_close(attention[0][:, :2, :2].sum(-1), torch.ones(1, 2))
    torch.testing.assert_close(values[0][:, :2, :2].sum(-1), torch.ones(1, 2))


def test_encode_stage1_features_executes_expendable_ladder() -> None:
    model = VisionDistillStudent(
        _qwen_config(1), teacher_dim=8, num_source_layers=1, stage1_projector="unic_lp"
    ).eval()
    mask = torch.tensor([[True, True, False]])
    native, projected = encode_stage1_features(
        model,
        torch.randn(1, 3, 768),
        torch.tensor([[[0, 0, 0], [0, 0, 1], [0, 0, 0]]]),
        mask,
    )
    assert native.shape == (1, 3, 1024)
    assert projected.shape == (1, 3, 8)
    assert torch.count_nonzero(projected[:, 2]) == 0


def test_padded_tokens_contribute_zero_loss_and_counts() -> None:
    student = torch.tensor([[[1.0, 0.0], [100.0, -100.0]]], requires_grad=True)
    teacher = torch.tensor([[[1.0, 0.0], [-999.0, 999.0]]])
    mask = torch.tensor([[True, False]])
    sums = VisionDistillStudent.loss_sums(student, teacher, valid_mask=mask)
    assert sums["amplitude_sum"].item() == 0
    assert sums["direction_sum"].item() == 0
    assert sums["amplitude_count"].item() == 2
    assert sums["direction_count"].item() == 1
    (sums["amplitude_sum"] + sums["direction_sum"]).backward()
    assert torch.count_nonzero(student.grad[:, 1]) == 0


def test_siglip2_teacher_wrapper_forwards_naflex_api_and_last_hidden_state() -> None:
    class FakeSiglip2(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.anchor = nn.Parameter(torch.ones(()))
            self.config = SimpleNamespace(hidden_size=1152, num_hidden_layers=27, patch_size=16)
            self.seen = None

        def forward(self, **kwargs):
            self.seen = kwargs
            return SimpleNamespace(last_hidden_state=torch.randn(2, 4, 1152))

    fake = FakeSiglip2()
    teacher = VisualDistillTeacher(
        kind="siglip2",
        name="unused",
        revision="exact-revision",
        model=fake,
    )
    patches = torch.randn(2, 4, 768)
    mask = torch.tensor([[1, 1, 1, 0], [1, 1, 0, 0]])
    shapes = torch.tensor([[1, 3], [1, 2]])
    target = teacher.encode_naflex(patches, mask, shapes)
    assert target.shape == (2, 4, 1152)
    assert fake.seen == {
        "pixel_values": patches,
        "pixel_attention_mask": mask,
        "spatial_shapes": shapes,
    }
    assert not fake.anchor.requires_grad


def test_arm_c_standalone_encoder_matches_stage1_projected_features() -> None:
    torch.manual_seed(3)
    student = VisionDistillStudent(
        _qwen_config(1), teacher_dim=8, num_source_layers=1, arm="C"
    ).eval()
    encoder = ArmCVisionEncoder(student).eval()
    normalized = torch.randn(2, 6, 768)
    valid = torch.tensor(
        [[True, True, True, True, True, True], [True, True, False, False, False, False]]
    )
    shapes = torch.tensor([[2, 3], [1, 2]])
    index = torch.arange(6).expand(2, -1)
    coords = torch.stack(
        (torch.zeros_like(index), index // shapes[:, 1, None], index % shapes[:, 1, None]),
        dim=-1,
    )
    coords.masked_fill_(~valid[..., None], 0)
    raw = normalized.mul(0.5).add(0.5).masked_fill(~valid[..., None], 0)

    with torch.no_grad():
        expected_hidden = student._encode(raw, coords, valid)
        expected = student.distill_projection(expected_hidden).masked_fill(~valid[..., None], 0)
        output = encoder(
            normalized,
            pixel_attention_mask=valid,
            spatial_shapes=shapes,
            output_hidden_states=True,
        )

    torch.testing.assert_close(output.last_hidden_state, expected)
    assert output.hidden_states is not None
    torch.testing.assert_close(output.hidden_states[0], expected)
    assert torch.count_nonzero(output.last_hidden_state[1, 2:]) == 0


def test_arm_c_copy_is_supported_as_a_standalone_encoder() -> None:
    student = VisionDistillStudent(
        _qwen_config(1),
        teacher_dim=8,
        num_source_layers=1,
        arm="C_COPY",
        write_before_read=True,
    )

    encoder = ArmCVisionEncoder(student)

    assert encoder.student is student
    assert encoder.student.write_before_read


def test_arm_e_standalone_encoder_matches_stage1_projected_features() -> None:
    torch.manual_seed(5)
    student = VisionDistillStudent(
        _qwen_config(1), teacher_dim=8, num_source_layers=1, arm="E"
    ).eval()
    encoder = ArmCVisionEncoder(student).eval()
    normalized = torch.randn(2, 4, 768)
    valid = torch.tensor([[True, True, True, True], [True, True, False, False]])
    shapes = torch.tensor([[2, 2], [1, 2]])
    index = torch.arange(4).expand(2, -1)
    coords = torch.stack(
        (torch.zeros_like(index), index // shapes[:, 1, None], index % shapes[:, 1, None]),
        dim=-1,
    )
    coords.masked_fill_(~valid[..., None], 0)
    raw = normalized.mul(0.5).add(0.5).masked_fill(~valid[..., None], 0)

    with torch.no_grad():
        expected_hidden = student._encode(raw, coords, valid)
        expected = student.distill_projection(expected_hidden).masked_fill(~valid[..., None], 0)
        output = encoder(
            normalized,
            pixel_attention_mask=valid,
            spatial_shapes=shapes,
        )

    torch.testing.assert_close(output.last_hidden_state, expected)
    assert torch.count_nonzero(output.last_hidden_state[1, 2:]) == 0


def test_arm_c_standalone_encoder_loads_a_checkpoint_layer_prefix(monkeypatch, tmp_path) -> None:
    source = VisionDistillStudent(_qwen_config(3), teacher_dim=1152, num_source_layers=3, arm="C")
    save_file(source.state_dict(), tmp_path / "model.safetensors")
    manifest = {
        "arm": "C",
        "attention": "sdpa",
        "source": "Qwen/Qwen3-0.6B",
        "source_revision": "test-revision",
        "teacher_kind": "siglip2",
        "teacher_dim": 1152,
        "num_source_layers": 28,
        "max_num_patches": 256,
        "mrope_section": [24, 20, 20],
    }
    (tmp_path / "vision_distill_config.json").write_text(json.dumps(manifest))
    monkeypatch.setattr(
        "vlm.models.vision_distill_student.AutoConfig.from_pretrained",
        lambda *_args, **_kwargs: _qwen_config(3),
    )

    encoder = ArmCVisionEncoder.from_stage1_checkpoint(tmp_path, num_layers=2)

    assert encoder.num_layers == 2
    assert len(encoder.student.model.layers) == 2
    expected = source.state_dict()
    actual = encoder.student.state_dict()
    torch.testing.assert_close(
        actual["patch_projection.weight"], expected["patch_projection.weight"]
    )
    torch.testing.assert_close(
        actual["model.layers.1.self_attn.q_proj.weight"],
        expected["model.layers.1.self_attn.q_proj.weight"],
    )
    torch.testing.assert_close(
        actual["distill_projection.weight"], expected["distill_projection.weight"]
    )


@pytest.mark.parametrize("source_name", ["Qwen/Qwen3-0.6B", "Qwen/Qwen3-1.7B"])
def test_arm_e_standalone_encoder_strict_loads_checkpoint(
    monkeypatch, tmp_path, source_name
) -> None:
    source = VisionDistillStudent(_qwen_config(1), teacher_dim=1152, num_source_layers=1, arm="E")
    save_file(source.state_dict(), tmp_path / "model.safetensors")
    manifest = {
        "arm": "E",
        "attention": "sdpa",
        "source": source_name,
        "source_revision": "test-revision",
        "teacher_kind": "siglip2",
        "teacher_dim": 1152,
        "num_source_layers": 28,
        "max_num_patches": 256,
        "mrope_section": [24, 20, 20],
        "visual_expert_state_dict_schema": "canonical_vlm_v1",
    }
    (tmp_path / "vision_distill_config.json").write_text(json.dumps(manifest))
    monkeypatch.setattr(
        "vlm.models.vision_distill_student.AutoConfig.from_pretrained",
        lambda *_args, **_kwargs: _qwen_config(1),
    )

    encoder = ArmCVisionEncoder.from_stage1_checkpoint(tmp_path, num_layers=1)

    assert encoder.student.arm == "E"
    expected = source.state_dict()
    actual = encoder.student.state_dict()
    assert actual.keys() == expected.keys()
    for name in expected:
        torch.testing.assert_close(actual[name], expected[name])


def test_arm_c_full_finetune_excludes_only_dormant_text_path() -> None:
    student = VisionDistillStudent(_qwen_config(1), teacher_dim=8, num_source_layers=1, arm="C")
    encoder = ArmCVisionEncoder(student)
    encoder.requires_grad_(True)
    encoder.freeze_unused_text_parameters()
    parameters = dict(encoder.named_parameters())

    assert parameters["student.model.layers.0.self_attn.q_proj.weight"].requires_grad
    assert parameters["student.model.layers.0.mlp.mlp_visual.gate_proj.weight"].requires_grad
    assert parameters["student.model.layers.0.input_layernorm.norm_visual.weight"].requires_grad
    assert parameters["student.patch_projection.weight"].requires_grad
    assert parameters["student.distill_projection.weight"].requires_grad
    assert not parameters["student.model.layers.0.mlp.gate_proj.weight"].requires_grad
    assert not parameters["student.model.layers.0.input_layernorm.weight"].requires_grad
    assert not parameters["student.model.layers.0.post_attention_layernorm.weight"].requires_grad


def test_arm_e_full_finetune_excludes_only_dormant_text_attention() -> None:
    student = VisionDistillStudent(_qwen_config(1), teacher_dim=8, num_source_layers=1, arm="E")
    encoder = ArmCVisionEncoder(student)
    encoder.requires_grad_(True)
    encoder.freeze_unused_text_parameters()
    parameters = dict(encoder.named_parameters())

    for projection in ("q_proj", "k_proj", "v_proj", "o_proj"):
        prefix = f"student.model.layers.0.self_attn.{projection}"
        assert not parameters[f"{prefix}.weight"].requires_grad
        assert parameters[f"{prefix}.proj_visual.weight"].requires_grad
    assert parameters["student.model.layers.0.self_attn.q_norm.weight"].requires_grad
    assert parameters["student.model.layers.0.self_attn.k_norm.weight"].requires_grad
    assert parameters["student.model.layers.0.mlp.gate_proj.weight"].requires_grad
    assert parameters["student.model.layers.0.input_layernorm.weight"].requires_grad
    assert parameters["student.model.layers.0.post_attention_layernorm.weight"].requires_grad
    assert parameters["student.model.norm.weight"].requires_grad
    assert parameters["student.patch_projection.weight"].requires_grad
    assert parameters["student.distill_projection.weight"].requires_grad


def test_stage1_write_before_read_matches_explicit_visual_ffn_then_attention() -> None:
    torch.manual_seed(9)
    model = VisionDistillStudent(
        _qwen_config(1),
        teacher_dim=8,
        num_source_layers=1,
        arm="C",
        write_before_read=True,
    ).eval()
    layer = model.model.layers[0]
    hidden = torch.randn(1, 4, 1024)
    visual_mask = torch.tensor([[True, True, True, False]])
    attention_mask = torch.zeros(1, 1, 4, 4)
    positions = torch.arange(4).unsqueeze(0)
    mrope = torch.stack((positions, positions, positions))
    model.model.rotary_emb._mrope_positions = mrope
    position_embeddings = model.model.rotary_emb(hidden, positions)

    visual_delta = layer.mlp.mlp_visual(layer.post_attention_layernorm.norm_visual(hidden))
    written = hidden + visual_delta * visual_mask[..., None]
    normalized = model._route_tokenwise(
        layer.input_layernorm,
        layer.input_layernorm.norm_visual,
        written,
        visual_mask,
    )
    attended, _ = layer.self_attn(
        hidden_states=normalized,
        attention_mask=attention_mask,
        position_ids=positions,
        position_embeddings=position_embeddings,
        use_cache=False,
    )
    expected = written + attended
    actual = model._visual_layer_forward(
        layer,
        hidden,
        visual_token_mask=visual_mask,
        attention_mask=attention_mask,
        position_ids=positions,
        position_embeddings=position_embeddings,
    )
    torch.testing.assert_close(actual, expected)
    model.model.rotary_emb._mrope_positions = None


def test_stage1_message_only_routes_visual_delta_through_attention_only() -> None:
    torch.manual_seed(10)
    model = VisionDistillStudent(
        _qwen_config(1),
        teacher_dim=8,
        num_source_layers=1,
        arm="C",
        write_before_read=True,
        message_only=True,
    ).eval()
    layer = model.model.layers[0]
    hidden = torch.randn(1, 4, 1024)
    visual_mask = torch.tensor([[True, True, True, False]])
    attention_mask = torch.zeros(1, 1, 4, 4)
    positions = torch.arange(4).unsqueeze(0)
    mrope = torch.stack((positions, positions, positions))
    model.model.rotary_emb._mrope_positions = mrope
    position_embeddings = model.model.rotary_emb(hidden, positions)

    visual_delta = layer.mlp.mlp_visual(layer.post_attention_layernorm.norm_visual(hidden))
    attention_input = hidden + visual_delta * visual_mask[..., None]
    normalized = model._route_tokenwise(
        layer.input_layernorm,
        layer.input_layernorm.norm_visual,
        attention_input,
        visual_mask,
    )
    attended, _ = layer.self_attn(
        hidden_states=normalized,
        attention_mask=attention_mask,
        position_ids=positions,
        position_embeddings=position_embeddings,
        use_cache=False,
    )
    expected = hidden + attended
    actual = model._visual_layer_forward(
        layer,
        hidden,
        visual_token_mask=visual_mask,
        attention_mask=attention_mask,
        position_ids=positions,
        position_embeddings=position_embeddings,
    )
    torch.testing.assert_close(actual, expected)
    model.model.rotary_emb._mrope_positions = None


def test_stage1_student_can_rebuild_on_meta_for_vlm_checkpoint_reload() -> None:
    with torch.device("meta"):
        student = VisionDistillStudent(_qwen_config(1), teacher_dim=8, num_source_layers=1, arm="C")
    assert student.patch_projection.weight.is_meta
    assert student.model.layers[0].mlp.mlp_visual.gate_proj.weight.is_meta


def test_stage1_student_supports_wider_qwen3_hidden_states() -> None:
    config = _qwen_config(1)
    config.hidden_size = 2048
    config.num_attention_heads = 16
    config.num_key_value_heads = 8
    with torch.device("meta"):
        student = VisionDistillStudent(
            config,
            teacher_dim=1152,
            num_source_layers=1,
            arm="C_COPY",
            layerwise_weight=0.0,
        )
    assert student.patch_projection.weight.shape == (2048, 768)
    assert student.distill_projection.weight.shape == (1152, 2048)
    assert student.model.layers[0].mlp.mlp_visual.gate_proj.weight.shape[1] == 2048


def test_shared_vision_distill_preprocessing_is_deterministic_and_aligned() -> None:
    image = Image.new("RGB", (320, 240), color=(255, 128, 0))
    first = prepare_vision_distill_image(image)
    second = prepare_vision_distill_image(image)
    assert first.keys() == second.keys()
    assert all(torch.equal(first[key], second[key]) for key in first)
    assert first["pixel_patches"].shape == (256, 768)
    assert first["teacher_patches"].shape == (256, 768)
    assert first["pixel_attention_mask"].shape == (256,)
    assert first["spatial_shapes"].tolist() == [14, 18]
    assert first["pixel_attention_mask"].sum().item() == 252
    valid = first["pixel_attention_mask"]
    assert torch.allclose(
        first["teacher_patches"][valid],
        first["pixel_patches"][valid] * 2 - 1,
        atol=1.0e-7,
    )
    assert torch.count_nonzero(first["pixel_patches"][~valid]) == 0
    assert torch.count_nonzero(first["teacher_patches"][~valid]) == 0
    coords = first["mrope_coords"][valid]
    assert torch.equal(coords[:, 0], torch.zeros_like(coords[:, 0]))
    assert torch.equal(coords[:, 1], torch.arange(252) // 18)
    assert torch.equal(coords[:, 2], torch.arange(252) % 18)


def test_fixed_224_regression_is_14x14_in_original_patch_order() -> None:
    image = Image.new("RGB", (224, 224))
    prepared = prepare_vision_distill_image(image, max_num_patches=196)
    assert prepared["spatial_shapes"].tolist() == [14, 14]
    assert prepared["pixel_attention_mask"].all()
    assert prepared["pixel_patches"].shape == (196, 768)
    assert torch.equal(prepared["image_position_ids"][:, 0], torch.arange(196) % 14)
    assert torch.equal(prepared["image_position_ids"][:, 1], torch.arange(196) // 14)


def test_direction_loss_has_bounded_gradient_at_zero_student() -> None:
    student = torch.zeros(2, 196, 768, requires_grad=True)
    teacher = torch.randn_like(student)
    sums = VisionDistillStudent.loss_sums(student, teacher)
    loss = sums["direction_sum"] / sums["direction_count"]
    loss.backward()
    assert torch.isfinite(student.grad).all()
    assert student.grad.abs().max() < 1.0


def test_fixed_teacher_normalization_is_applied_before_loss(monkeypatch) -> None:
    mean = torch.tensor([1.0, -2.0])
    std = torch.tensor([2.0, 4.0])
    model = VisionDistillStudent(
        _qwen_config(1),
        teacher_dim=2,
        num_source_layers=1,
        teacher_mean=mean,
        teacher_std=std,
    )
    monkeypatch.setattr(
        model,
        "_encode",
        lambda patches, positions, mask, visual_mask: torch.zeros(1, 196, 1024),
    )
    with torch.no_grad():
        model.distill_projection.weight.zero_()
        model.distill_projection.bias.zero_()
    raw = torch.empty(1, 196, 2)
    raw[..., 0] = 3.0
    raw[..., 1] = 2.0
    output = model(torch.zeros(1, 196, 768), teacher_targets=raw)
    assert torch.equal(output.teacher_hidden_states, torch.ones_like(raw))


def test_teacher_normalization_requires_valid_paired_statistics() -> None:
    config = _qwen_config(1)
    try:
        VisionDistillStudent(
            config, teacher_dim=2, num_source_layers=1, teacher_mean=torch.zeros(2)
        )
    except ValueError as error:
        assert "provided together" in str(error)
    else:
        raise AssertionError("unpaired teacher statistics were accepted")
    try:
        VisionDistillStudent(
            config,
            teacher_dim=2,
            num_source_layers=1,
            teacher_mean=torch.zeros(2),
            teacher_std=torch.tensor([1.0, 0.0]),
        )
    except ValueError as error:
        assert "strictly positive" in str(error)
    else:
        raise AssertionError("zero teacher standard deviation was accepted")


def test_online_teacher_standardization_uses_valid_patches_and_preserves_raw_output() -> None:
    model = VisionDistillStudent(
        _qwen_config(1),
        teacher_dim=2,
        num_source_layers=1,
        teacher_stats_mode="online_symmetric",
        teacher_stats_momentum=0.0,
        amplitude_weight=0.1,
        direction_weight=0.9,
    )
    mask = torch.tensor([[True, True, False, False]])
    teacher = torch.tensor([[[1.0, 3.0], [3.0, 7.0], [1e4, -1e4], [-1e4, 1e4]]])
    output = model(
        torch.randn(1, 4, 768),
        teacher_targets=teacher,
        pixel_attention_mask=mask,
    )
    torch.testing.assert_close(model.teacher_mean, torch.tensor([2.0, 5.0]))
    torch.testing.assert_close(model.teacher_std, torch.tensor([1.0, 2.0]))
    assert model.teacher_stats_updates.item() == 1
    # Symmetric normalization is loss-only: diagnostics/projector output stay
    # in raw SigLIP2 coordinates, and padded teacher rows remain excluded.
    torch.testing.assert_close(output.teacher_hidden_states[:, :2], teacher[:, :2])
    assert torch.count_nonzero(output.teacher_hidden_states[:, 2:]) == 0
    output.loss.backward()
    assert model.distill_projection.weight.grad is not None
    assert torch.isfinite(model.distill_projection.weight.grad).all()

    state = model.state_dict()
    assert {
        "teacher_mean",
        "teacher_std",
        "teacher_second_moment",
        "teacher_stats_updates",
    } <= set(state)
    reloaded = VisionDistillStudent(
        _qwen_config(1),
        teacher_dim=2,
        num_source_layers=1,
        teacher_stats_mode="online_symmetric",
        teacher_stats_momentum=0.0,
    )
    load_vision_distill_checkpoint(reloaded, state)
    torch.testing.assert_close(reloaded.teacher_mean, model.teacher_mean)
    torch.testing.assert_close(reloaded.teacher_std, model.teacher_std)
    assert reloaded.teacher_stats_updates.item() == 1


def test_feature_visualization_uses_shared_student_teacher_frame() -> None:
    torch.manual_seed(3)
    teacher = torch.randn(2, 196, 8)
    images = torch.rand(2, 3, 224, 224)
    center = teacher.flatten(0, 1).mean(0)
    basis = torch.linalg.svd(teacher.flatten(0, 1) - center, full_matrices=False)[2][:3].T
    scale = ((teacher.flatten(0, 1) - center) @ basis).std(0)
    rendered = render_feature_visualizations(teacher.clone(), teacher, images, center, basis, scale)
    assert rendered["student_rgb"].shape == (2, 224, 224, 3)
    assert rendered["student_rgb"].dtype == torch.uint8
    assert rendered["patch_cosine"].shape == (2, 224, 224, 3)
    assert rendered["norm_log_ratio"].shape == (2, 224, 224, 3)
    assert rendered["relative_error"].shape == (2, 224, 224, 3)
    assert torch.equal(rendered["student_rgb"], rendered["teacher_rgb"])
    assert torch.equal(rendered["relative_error"], torch.zeros_like(rendered["relative_error"]))
    assert torch.allclose(rendered["cosine_values"], torch.ones(2, 196), atol=1.0e-6)


def test_feature_visualization_ignores_dynamic_padding() -> None:
    teacher = torch.randn(2, 6, 8)
    student = teacher.clone()
    mask = torch.tensor([[1, 1, 1, 1, 0, 0], [1, 1, 1, 1, 1, 1]], dtype=torch.bool)
    shapes = torch.tensor([[2, 2], [2, 3]])
    valid = torch.cat([row[row_mask] for row, row_mask in zip(teacher, mask, strict=True)])
    center = valid.mean(0)
    basis = torch.linalg.svd(valid - center, full_matrices=False)[2][:3].T
    scale = ((valid - center) @ basis).std(0).clamp_min(1.0e-6)
    rendered = render_feature_visualizations(
        student,
        teacher,
        torch.rand(2, 3, 224, 224),
        center,
        basis,
        scale,
        mask,
        shapes,
    )
    assert rendered["student_rgb"].shape == (2, 224, 224, 3)
    assert torch.count_nonzero(rendered["cosine_values"][~mask]) == 0
    assert torch.count_nonzero(rendered["relative_error"]) == 0


def test_unequal_count_ddp_correction() -> None:
    # Rank sums 2 and 12 over counts 1 and 3: after DDP's gradient average,
    # world*local/global_count gives the global derivative (2+12)/4.
    count = torch.tensor(4.0)
    rank_losses = [ddp_counted_loss(torch.tensor(x), count, 2) for x in (2.0, 12.0)]
    assert torch.stack(rank_losses).mean().item() == 3.5


def test_unequal_gradient_accumulation_uses_one_window_denominator() -> None:
    # Two microbatches contribute sums 2 and 12 over counts 1 and 3. Trainer
    # sums these window-normalized losses without another grad-accum division.
    count = torch.tensor(4.0)
    losses = [ddp_counted_loss(torch.tensor(x), count, 1) for x in (2.0, 12.0)]
    assert torch.stack(losses).sum().item() == 3.5


def test_trainer_reconstructs_monotone_latent_ddp_loss() -> None:
    class FakeAlignmentStudent(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.layerwise_alignment_logits = nn.Parameter(torch.zeros(3))
            self.distill_projection = nn.Linear(1, 2)
            self.layerwise_num_layers = 2
            self.amplitude_weight = 0.1
            self.direction_weight = 0.9
            self.patch_relation_weight = 0.0

        def effective_layerwise_weight(self):
            return 0.2

        def forward(self, **_):
            return SimpleNamespace(
                metrics={
                    "amplitude_sum": torch.zeros((), requires_grad=True),
                    "amplitude_count": torch.tensor(4.0),
                    "direction_sum": torch.zeros((), requires_grad=True),
                    "direction_count": torch.tensor(2.0),
                    "layerwise_candidate_amplitude_sum": torch.tensor(
                        [8.0, 4.0, 0.0], requires_grad=True
                    ),
                    "layerwise_candidate_direction_sum": torch.tensor(
                        [4.0, 2.0, 0.0], requires_grad=True
                    ),
                    "layerwise_amplitude_count": torch.tensor(8.0),
                    "layerwise_direction_count": torch.tensor(4.0),
                }
            )

    model = FakeAlignmentStudent()
    trainer = SimpleNamespace(
        accelerator=SimpleNamespace(unwrap_model=lambda wrapped: wrapped),
        state=SimpleNamespace(global_step=0),
        args=SimpleNamespace(world_size=1),
        _maybe_capture_feature_snapshot=lambda *_: None,
        _global_images_in_accumulation=None,
        _local_samples=0,
        _cumulative_local_samples=0,
        _component_accumulator={},
    )
    loss = VisionDistillTrainer.compute_loss(
        trainer,
        model,
        {"pixel_patches": torch.empty(1, 2, 768)},
        num_items_in_batch=torch.tensor(2.0),
    )
    torch.testing.assert_close(loss, torch.tensor(0.1))
    loss.backward()
    torch.testing.assert_close(
        model.layerwise_alignment_logits.grad,
        torch.tensor([1.0 / 30.0, 0.0, -1.0 / 30.0]),
    )
    assert "layerwise_alignment_entropy_sum" in trainer._component_accumulator
    assert "layerwise_candidate_amplitude_sum" not in trainer._component_accumulator


def test_accumulation_window_counts_valid_tokens() -> None:
    batches = [
        {
            "pixel_patches": torch.empty(2, 4, 768),
            "pixel_attention_mask": torch.tensor([[1, 1, 0, 0], [1, 1, 1, 0]]),
        },
        {
            "pixel_patches": torch.empty(1, 4, 768),
            "pixel_attention_mask": torch.tensor([[1, 0, 0, 0]]),
        },
    ]
    trainer = SimpleNamespace(_global_images_in_accumulation=None)
    count = VisionDistillTrainer._get_num_items_in_batch(trainer, batches, torch.device("cpu"))
    assert count.item() == 6
    assert trainer._global_images_in_accumulation.item() == 3


def test_resume_manifest_rejects_changed_objective(tmp_path) -> None:
    expected: dict[str, Any] = {
        "source": "qwen",
        "direction_weight": 1.0,
        "training_contract": {"max_steps": 1000, "gradient_accumulation_steps": 2},
    }
    path = tmp_path / VISION_DISTILL_MANIFEST
    path.write_text(json.dumps(expected))
    validate_vision_distill_manifest(str(tmp_path), expected)
    changed = {
        **expected,
        "training_contract": {**expected["training_contract"], "max_steps": 2000},
    }
    path.write_text(json.dumps(changed))
    try:
        validate_vision_distill_manifest(str(tmp_path), expected)
    except ValueError as error:
        assert "training_contract" in str(error)
    else:
        raise AssertionError("changed resume objective was accepted")


def test_resume_manifest_rejects_changed_layerwise_contract(tmp_path) -> None:
    expected: dict[str, Any] = {
        "source": "qwen",
        "layerwise_distillation": {
            "weight": 0.2,
            "mapping": "student_blocks_1_27_to_teacher_blocks_1_27",
        },
    }
    (tmp_path / VISION_DISTILL_MANIFEST).write_text(json.dumps(expected))
    validate_vision_distill_manifest(str(tmp_path), expected)
    changed = {
        **expected,
        "layerwise_distillation": {**expected["layerwise_distillation"], "weight": 0.1},
    }
    try:
        validate_vision_distill_manifest(str(tmp_path), changed)
    except ValueError as error:
        assert "layerwise_distillation" in str(error)
    else:
        raise AssertionError("changed layerwise objective was accepted")


class _TinyStudent(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.model = nn.Sequential(nn.Linear(2, 2), nn.LayerNorm(2))
        self.patch_projection = nn.Linear(2, 2)
        self.distill_projection = nn.Linear(2, 2)
        self.layerwise_alignment_logits = nn.Parameter(torch.zeros(3))


def test_optimizer_groups_complete_and_nonoverlapping() -> None:
    model = _TinyStudent()
    args = SimpleNamespace(
        language_model_lr=1e-4,
        language_model_wd=0.1,
        connector_lr=2e-4,
        connector_wd=0.2,
    )
    groups = vision_distill_optimizer_groups(model, args)
    grouped = [parameter for group in groups for parameter in group["params"]]
    assert len(grouped) == len({id(parameter) for parameter in grouped})
    assert {id(parameter) for parameter in grouped} == {id(p) for p in model.parameters()}
    connector_ids = {
        id(parameter)
        for name, parameter in model.named_parameters()
        if name.startswith(("patch_projection.", "distill_projection."))
    }
    for group in groups:
        if any(id(parameter) in connector_ids for parameter in group["params"]):
            assert group["lr"] == 2e-4
    alignment_id = id(model.layerwise_alignment_logits)
    alignment_group = next(
        group
        for group in groups
        if any(id(parameter) == alignment_id for parameter in group["params"])
    )
    assert alignment_group["lr"] == 2e-4
    assert alignment_group["weight_decay"] == 0.0


def test_optimizer_groups_decay_only_matrices_unless_legacy() -> None:
    model = _TinyStudent()
    model.model.append(nn.RMSNorm(2))
    model.patch_projection.pos_embedding = nn.Parameter(torch.zeros(4, 2))
    model.position = nn.Embedding(4, 2)
    args = SimpleNamespace(
        language_model_lr=1e-4,
        language_model_wd=0.1,
        connector_lr=2e-4,
        connector_wd=0.2,
    )

    def decay_by_name(groups):
        by_id = {id(p): group["weight_decay"] for group in groups for p in group["params"]}
        return {name: by_id[id(p)] for name, p in model.named_parameters()}

    decay = decay_by_name(vision_distill_optimizer_groups(model, args))
    assert {name for name, wd in decay.items() if wd} == {
        "model.0.weight",
        "patch_projection.weight",
        "distill_projection.weight",
    }
    args.weight_decay_matrices_only = False
    legacy = decay_by_name(vision_distill_optimizer_groups(model, args))
    assert legacy["model.2.weight"] == 0.1
    assert legacy["patch_projection.pos_embedding"] == 0.2
    assert legacy["position.weight"] == 0.1
    assert legacy["model.1.weight"] == 0.0
    assert legacy["layerwise_alignment_logits"] == 0.0


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
def test_transplant_loader_changes_only_patch_stem_and_prefix_layers(tmp_path, dtype) -> None:
    class Backbone(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.layers = nn.ModuleList([nn.Linear(4, 4) for _ in range(3)])
            self.norm = nn.LayerNorm(4)
            self.connector = nn.Module()
            self.connector.projection_layer = nn.Linear(768, 4)

    class FakeVLM(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.model = Backbone()
            self.config = SimpleNamespace(
                hidden_size=4,
                vision_distill_transplant_mrope_section=[1, 1, 0],
            )

    model = FakeVLM().to(dtype)
    untouched_layer = {
        key: value.clone() for key, value in model.model.layers[2].state_dict().items()
    }
    untouched_norm = {key: value.clone() for key, value in model.model.norm.state_dict().items()}
    state = {
        "patch_projection.weight": torch.randn(4, 768),
        "patch_projection.bias": torch.randn(4),
        "model.norm.weight": torch.randn(4),
        "distill_projection.weight": torch.randn(7, 4),
        "distill_projection.bias": torch.randn(7),
        "model.rotary_emb.inv_freq": torch.randn(2),
    }
    for layer_idx in range(2):
        for name, tensor in model.model.layers[layer_idx].state_dict().items():
            state[f"model.layers.{layer_idx}.{name}"] = torch.randn_like(
                tensor, dtype=torch.float32
            )
    save_file(state, tmp_path / "model.safetensors")
    (tmp_path / "vision_distill_config.json").write_text(
        json.dumps(
            {
                "source": "tiny-qwen",
                "num_source_layers": 2,
                "mrope_section": [1, 1, 0],
            }
        )
    )

    provenance = transplant_vision_distill_checkpoint(
        model, tmp_path, num_layers=2, expected_source="tiny-qwen"
    )

    assert torch.equal(
        model.model.connector.projection_layer.weight, state["patch_projection.weight"]
    )
    for layer_idx in range(2):
        for name, tensor in model.model.layers[layer_idx].state_dict().items():
            assert torch.equal(tensor, state[f"model.layers.{layer_idx}.{name}"])
    for name, tensor in model.model.layers[2].state_dict().items():
        assert torch.equal(tensor, untouched_layer[name])
    for name, tensor in model.model.norm.state_dict().items():
        assert torch.equal(tensor, untouched_norm[name])
    # A bf16 build keeps the exact fp32 Stage-1 values instead of rounding them.
    assert model.model.connector.projection_layer.weight.dtype == torch.float32
    assert model.model.layers[0].weight.dtype == torch.float32
    assert model.model.layers[2].weight.dtype == dtype
    assert model.config.vision_distill_transplant_applied is True
    assert len(provenance["weights_sha256"]) == 64


def _visual_encoder(**overrides):
    fields = dict(
        patch_size=16,
        pooling_kernel_size=1,
        fixed_grid_size=None,
        pad_to_square=False,
        crop_to_square=False,
        max_soft_tokens=256,
        image_mean=None,
        image_std=None,
    )
    return SimpleNamespace(**{**fields, **overrides})


def test_transplant_only_preprocessing_must_match_stage1_manifest(tmp_path) -> None:
    manifest = {
        "schema": 2,
        "geometry": "transformers.Siglip2ImageProcessor",
        "patch_size": 16,
        "max_num_patches": 256,
        "student_input_normalization": "raw_rgb_[0,1]",
    }
    (tmp_path / "vision_distill_config.json").write_text(json.dumps(manifest))
    assert stage1_preprocessing_errors(tmp_path, _visual_encoder()) == []
    fixed224 = _visual_encoder(fixed_grid_size=14, max_soft_tokens=196, crop_to_square=True)
    assert "NaFlex" in stage1_preprocessing_errors(tmp_path, fixed224)[0]
    assert stage1_preprocessing_errors(tmp_path, _visual_encoder(max_soft_tokens=196))
    normalized = _visual_encoder(image_mean=[0.5] * 3, image_std=[0.5] * 3)
    assert "image_mean" in stage1_preprocessing_errors(tmp_path, normalized)[0]

    # Pre-schema manifests record no geometry; the coarse config checks apply.
    (tmp_path / "vision_distill_config.json").write_text(json.dumps({"source": "tiny"}))
    assert stage1_preprocessing_errors(tmp_path, fixed224) == []
    assert stage1_preprocessing_errors(tmp_path / "missing", fixed224) == []


def test_continued_distill_contract_loads_and_freezes_original_readout(tmp_path) -> None:
    state = {
        "distill_projection.weight": torch.randn(3, 1024),
        "distill_projection.bias": torch.randn(3),
        "model.norm.weight": torch.randn(1024),
    }
    save_file(state, tmp_path / "model.safetensors")
    (tmp_path / "vision_distill_config.json").write_text(
        json.dumps(
            {
                "schema": 2,
                "objective": "distillation_only",
                "source": "Qwen/Qwen3-0.6B",
                "arm": "C",
                "num_source_layers": 28,
                "mrope_section": [24, 20, 20],
                "teacher_kind": "siglip2",
                "teacher_name": "teacher",
                "teacher_revision": "immutable-revision",
                "teacher_target": "last_hidden_state",
                "teacher_output_layer": -1,
                "teacher_dim": 3,
                "geometry": "transformers.Siglip2ImageProcessor",
                "patch_size": 16,
                "max_num_patches": 256,
                "student_input_normalization": "raw_rgb_[0,1]",
                "teacher_input_normalization": "siglip2_mean_std_0.5",
                "amplitude_weight": 0.1,
                "direction_weight": 0.9,
                "amplitude_loss": "smooth_l1",
                "smooth_l1_beta": 0.001,
            }
        )
    )
    contract = load_continued_distill_contract(tmp_path)
    assert contract["teacher_dim"] == 3
    assert contract["amplitude_weight"] == 0.1

    model = nn.Module()
    model.continued_distill_projection = nn.Linear(1024, 3)
    initialize_continued_distill_projection(model, tmp_path)
    assert torch.equal(
        model.continued_distill_projection.weight, state["distill_projection.weight"]
    )
    assert torch.equal(model.continued_distill_projection.bias, state["distill_projection.bias"])
    assert not any(parameter.requires_grad for parameter in model.parameters())

    exact_model = nn.Module()
    exact_model.continued_distill_projection = nn.Linear(1024, 3)
    exact_model.continued_distill_norm = nn.RMSNorm(1024)
    initialize_continued_distill_projection(exact_model, tmp_path)
    assert torch.equal(exact_model.continued_distill_norm.weight, state["model.norm.weight"])
    assert not any(parameter.requires_grad for parameter in exact_model.parameters())

    # The frozen head is never promoted by the AMP master-weight pass, so a bf16
    # build must keep the Stage-1 fp32 readout instead of its bf16 rounding.
    bf16_model = nn.Module()
    bf16_model.continued_distill_projection = nn.Linear(1024, 3).bfloat16()
    bf16_model.continued_distill_norm = nn.RMSNorm(1024).bfloat16()
    initialize_continued_distill_projection(bf16_model, tmp_path)
    for parameter, key in (
        (bf16_model.continued_distill_projection.weight, "distill_projection.weight"),
        (bf16_model.continued_distill_projection.bias, "distill_projection.bias"),
        (bf16_model.continued_distill_norm.weight, "model.norm.weight"),
    ):
        assert parameter.dtype == torch.float32
        assert torch.equal(parameter, state[key])


def test_continued_distill_contract_accepts_only_routed_lora_schema_three(tmp_path) -> None:
    state = {
        "distill_projection.weight": torch.randn(3, 1024),
        "distill_projection.bias": torch.randn(3),
    }
    save_file(state, tmp_path / "model.safetensors")
    manifest = {
        "schema": 3,
        "objective": "distillation_only",
        "source": "Qwen/Qwen3-0.6B",
        "arm": "LORA",
        "num_source_layers": 28,
        "mrope_section": [24, 20, 20],
        "teacher_kind": "siglip2",
        "teacher_name": "teacher",
        "teacher_revision": "immutable-revision",
        "teacher_target": "last_hidden_state",
        "teacher_output_layer": -1,
        "teacher_dim": 3,
        "geometry": "transformers.Siglip2ImageProcessor",
        "patch_size": 16,
        "max_num_patches": 256,
        "student_input_normalization": "raw_rgb_[0,1]",
        "teacher_input_normalization": "siglip2_mean_std_0.5",
        "amplitude_weight": 0.1,
        "direction_weight": 0.9,
        "amplitude_loss": "smooth_l1",
        "smooth_l1_beta": 0.001,
        "adapter_state_dict_schema": "routed_lora_v1",
        "visual_lora": {
            "rank": 512,
            "alpha": 8,
            "targets": [
                "q_proj",
                "k_proj",
                "v_proj",
                "o_proj",
                "gate_proj",
                "up_proj",
                "down_proj",
            ],
        },
    }
    manifest_path = tmp_path / "vision_distill_config.json"
    manifest_path.write_text(json.dumps(manifest))
    assert load_continued_distill_contract(tmp_path)["arm"] == "LORA"

    manifest["adapter_state_dict_schema"] = "unknown"
    manifest_path.write_text(json.dumps(manifest))
    try:
        load_continued_distill_contract(tmp_path)
    except ValueError as error:
        assert "complete routed-LoRA" in str(error)
    else:
        raise AssertionError("unknown schema-3 adapter contract was accepted")


def test_continued_distill_all_layers_reuses_final_norm_and_preserves_gradients() -> None:
    final = torch.tensor([[[11.0, 13.0]]], requires_grad=True)
    first = torch.tensor([[[1.0, 3.0]]], requires_grad=True)
    second = torch.tensor([[[5.0, 7.0]]], requires_grad=True)
    norm = nn.LayerNorm(2)

    states = continued_distill_readout_states(
        final,
        {1: first, 2: second},
        norm,
        3,
        all_layers=True,
    )

    assert len(states) == 3
    torch.testing.assert_close(states[0], norm(first))
    torch.testing.assert_close(states[1], norm(second))
    assert states[2] is final
    sum(state.sum() for state in states).backward()
    assert first.grad is not None
    assert second.grad is not None
    assert final.grad is not None
    assert norm.weight.grad is not None


def test_continued_distill_exact_readout_normalizes_raw_final_capture() -> None:
    final = torch.tensor([[[11.0, 13.0]]], requires_grad=True)
    first = torch.tensor([[[1.0, 3.0]]], requires_grad=True)
    second = torch.tensor([[[5.0, 7.0]]], requires_grad=True)
    raw_final = torch.tensor([[[9.0, 4.0]]], requires_grad=True)
    norm = nn.LayerNorm(2)

    states = continued_distill_readout_states(
        final,
        {1: first, 2: second, 3: raw_final},
        norm,
        3,
        all_layers=True,
        exact_readout=True,
    )

    assert len(states) == 3
    torch.testing.assert_close(states[0], norm(first))
    torch.testing.assert_close(states[1], norm(second))
    torch.testing.assert_close(states[2], norm(raw_final))
    sum(state.sum() for state in states).backward()
    assert first.grad is not None
    assert second.grad is not None
    assert raw_final.grad is not None
    assert final.grad is None


def test_continued_distill_final_only_does_not_read_intermediate_states() -> None:
    final = torch.randn(1, 2, 4)
    states = continued_distill_readout_states(
        final,
        {},
        nn.LayerNorm(4),
        28,
        all_layers=False,
    )
    assert states == (final,)


def test_transplant_maps_legacy_arm_c_experts_without_loading_stage1_heads(tmp_path) -> None:
    class RoutedNorm(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.weight = nn.Parameter(torch.ones(4))
            self.norm_visual = nn.Linear(4, 4, bias=False)

    class RoutedMlp(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.gate_proj = nn.Linear(4, 4, bias=False)
            self.mlp_visual = nn.Linear(4, 4, bias=False)

    class Layer(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.self_attn = nn.Linear(4, 4, bias=False)
            self.mlp = RoutedMlp()
            self.input_layernorm = RoutedNorm()
            self.post_attention_layernorm = RoutedNorm()

    class Backbone(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.layers = nn.ModuleList([Layer() for _ in range(2)])
            self.norm = nn.LayerNorm(4, elementwise_affine=True, bias=False)
            self.connector = nn.Module()
            self.connector.projection_layer = nn.Linear(768, 4)

    class FakeVLM(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.model = Backbone()
            self.config = SimpleNamespace(
                hidden_size=4,
                visual_expert=True,
                visual_expert_ffn=True,
                visual_expert_norm=True,
                visual_expert_attention=False,
                vision_distill_transplant_mrope_section=[1, 1, 0],
            )

    model = FakeVLM()
    final_norm_before = model.model.norm.weight.detach().clone()
    canonical = {
        "patch_projection.weight": torch.randn(4, 768),
        "patch_projection.bias": torch.randn(4),
        "model.norm.weight": torch.full((4,), 99.0),
        "distill_projection.weight": torch.randn(8, 4),
        "distill_projection.bias": torch.randn(8),
    }
    for layer_idx, layer in enumerate(model.model.layers):
        for name, tensor in layer.state_dict().items():
            canonical[f"model.layers.{layer_idx}.{name}"] = torch.randn_like(tensor)
    legacy = {}
    for key, tensor in canonical.items():
        key = key.replace(".mlp.mlp_visual.", ".visual_mlp.")
        key = key.replace(".input_layernorm.norm_visual.", ".visual_input_layernorm.")
        key = key.replace(
            ".post_attention_layernorm.norm_visual.", ".visual_post_attention_layernorm."
        )
        legacy[key] = tensor
    save_file(legacy, tmp_path / "model.safetensors")
    (tmp_path / "vision_distill_config.json").write_text(
        json.dumps(
            {
                "source": "tiny-qwen",
                "arm": "C",
                "num_source_layers": 2,
                "mrope_section": [1, 1, 0],
            }
        )
    )

    provenance = transplant_vision_distill_checkpoint(
        model, tmp_path, num_layers=2, expected_source="tiny-qwen"
    )

    for layer_idx, layer in enumerate(model.model.layers):
        for name, tensor in layer.state_dict().items():
            torch.testing.assert_close(tensor, canonical[f"model.layers.{layer_idx}.{name}"])
    torch.testing.assert_close(model.model.norm.weight, final_norm_before)
    assert not any("distill_projection" in key for key in model.state_dict())
    assert provenance["arm"] == "C"
    assert provenance["visual_expert_state_dict_schema"] == "legacy_stage1_v0"


def test_transplant_loads_dual_visual_ffn_and_ignores_layerwise_head(tmp_path) -> None:
    class RoutedNorm(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.weight = nn.Parameter(torch.ones(4))
            self.norm_visual = nn.Linear(4, 4, bias=False)

    class RoutedMlp(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.gate_proj = nn.Linear(4, 4, bias=False)
            self.mlp_visual = nn.Linear(4, 4, bias=False)

    class Layer(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.self_attn = nn.Linear(4, 4, bias=False)
            self.mlp = RoutedMlp()
            self.input_layernorm = RoutedNorm()
            self.post_attention_layernorm = RoutedNorm()
            self.pre_attention_visual_ffn = nn.Linear(4, 4, bias=False)
            self.pre_attention_visual_ffn_layernorm = nn.LayerNorm(
                4, elementwise_affine=True, bias=False
            )

    class Backbone(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.layers = nn.ModuleList([Layer()])
            self.norm = nn.LayerNorm(4, elementwise_affine=True, bias=False)
            self.connector = nn.Module()
            self.connector.projection_layer = nn.Linear(768, 4)

    model = SimpleNamespace(
        model=Backbone(),
        config=SimpleNamespace(
            hidden_size=4,
            visual_expert=True,
            visual_expert_ffn=True,
            visual_expert_dual_ffn=True,
            visual_expert_norm=True,
            visual_expert_attention=False,
            vision_distill_transplant_mrope_section=[1, 1, 0],
        ),
    )
    state = {
        "patch_projection.weight": torch.randn(4, 768),
        "patch_projection.bias": torch.randn(4),
        "model.norm.weight": torch.randn(4),
        "distill_projection.weight": torch.randn(8, 4),
        "distill_projection.bias": torch.randn(8),
        "layerwise_projection.0.weight": torch.randn(4),
        "layerwise_projection.1.weight": torch.randn(8, 4),
        "layerwise_projection.1.bias": torch.randn(8),
    }
    for name, tensor in model.model.layers[0].state_dict().items():
        state[f"model.layers.0.{name}"] = torch.randn_like(tensor)
    save_file(state, tmp_path / "model.safetensors")
    (tmp_path / "vision_distill_config.json").write_text(
        json.dumps(
            {
                "source": "tiny-qwen",
                "arm": "C_COPY",
                "dual_visual_ffn": True,
                "num_source_layers": 1,
                "mrope_section": [1, 1, 0],
                "visual_expert_state_dict_schema": "canonical_vlm_v1",
            }
        )
    )

    provenance = transplant_vision_distill_checkpoint(
        model, tmp_path, num_layers=1, expected_source="tiny-qwen"
    )

    for name, tensor in model.model.layers[0].state_dict().items():
        torch.testing.assert_close(tensor, state[f"model.layers.0.{name}"])
    assert provenance["dual_visual_ffn"] is True
    assert model.config.vision_distill_transplant_dual_visual_ffn is True


def test_transplant_can_drop_source_experts_above_one_time_handoff(tmp_path) -> None:
    source = VisionDistillStudent(
        _qwen_config(2),
        teacher_dim=8,
        num_source_layers=2,
        arm="C_COPY",
    )
    save_file(source.state_dict(), tmp_path / "model.safetensors")
    (tmp_path / "vision_distill_config.json").write_text(
        json.dumps(
            {
                "source": "tiny-qwen",
                "arm": "C_COPY",
                "num_source_layers": 2,
                "mrope_section": [24, 20, 20],
                "visual_expert_state_dict_schema": "canonical_vlm_v1",
            }
        )
    )

    target = VisionDistillStudent(
        _qwen_config(2),
        teacher_dim=8,
        num_source_layers=2,
        arm="A",
    )
    target.config.visual_expert = True
    target.config.visual_expert_ffn = True
    target.config.visual_expert_norm = True
    target.config.visual_expert_attention = False
    target.config.visual_expert_dual_ffn = False
    target.config.visual_expert_shared_down_projection = False
    target.config.visual_expert_write_before_read = False
    target.config.visual_expert_message_only = False
    target.config.visual_expert_layers = [0]
    target.config.vision_distill_transplant_mrope_section = [24, 20, 20]
    install_visual_experts(target.model, target.config)
    target.model.connector = nn.Module()
    target.model.connector.projection_layer = target.patch_projection

    provenance = transplant_vision_distill_checkpoint(
        target,
        tmp_path,
        num_layers=2,
        expected_source="tiny-qwen",
    )

    for name, tensor in target.model.layers[0].state_dict().items():
        torch.testing.assert_close(tensor, source.model.layers[0].state_dict()[name])
    assert not any("visual" in name for name in target.model.layers[1].state_dict())
    for name, tensor in target.model.layers[1].state_dict().items():
        torch.testing.assert_close(tensor, source.model.layers[1].state_dict()[name])
    assert provenance["visual_expert_layers"] == [0]
    assert target.config.vision_distill_transplant_visual_expert_layers == [0]


def test_lora_checkpoint_round_trip_and_transplant_contract(tmp_path) -> None:
    kwargs = {
        "teacher_dim": 8,
        "num_source_layers": 1,
        "arm": "LORA",
        "lora_rank": 4,
        "lora_alpha": 2,
        "lora_use_rslora": True,
    }
    source = VisionDistillStudent(_qwen_config(1), **kwargs)
    # A layerwise checkpoint carries a training-only shared projection head.
    # It must round-trip for resume but be ignored by Stage-1 -> VLM transplant.
    source.layerwise_projection = nn.Sequential(nn.RMSNorm(1024), nn.Linear(1024, 8))
    with torch.no_grad():
        routed: list[nn.Module] = source.model._visual_routed_modules
        for module in routed:
            module.lora_B.weight.normal_()
    save_file(source.state_dict(), tmp_path / "model.safetensors")
    manifest = {
        "source": "tiny-qwen",
        "arm": "LORA",
        "num_source_layers": 1,
        "mrope_section": [24, 20, 20],
        "adapter_state_dict_schema": "routed_lora_v1",
        "visual_lora": {
            "rank": 4,
            "alpha": 2,
            "use_rslora": True,
            "targets": [
                "q_proj",
                "k_proj",
                "v_proj",
                "o_proj",
                "gate_proj",
                "up_proj",
                "down_proj",
            ],
        },
    }
    (tmp_path / "vision_distill_config.json").write_text(json.dumps(manifest))

    reloaded = VisionDistillStudent(_qwen_config(1), **kwargs)
    reloaded.layerwise_projection = nn.Sequential(nn.RMSNorm(1024), nn.Linear(1024, 8))
    load_vision_distill_checkpoint(reloaded, source.state_dict())
    for key, value in source.state_dict().items():
        torch.testing.assert_close(reloaded.state_dict()[key], value)

    class FakeVLM(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            target = VisionDistillStudent(_qwen_config(1), **kwargs)
            self.model = target.model
            self.model.connector = nn.Module()
            self.model.connector.projection_layer = nn.Linear(768, 1024)
            self.config = SimpleNamespace(
                hidden_size=1024,
                visual_expert=False,
                visual_expert_ffn=False,
                visual_expert_norm=False,
                visual_expert_attention=False,
                visual_expert_lora=True,
                visual_lora_rank=4,
                visual_lora_alpha=2,
                visual_lora_use_rslora=True,
                visual_lora_targets=manifest["visual_lora"]["targets"],
                vision_distill_transplant_mrope_section=[24, 20, 20],
            )

    target = FakeVLM()
    transplant_vision_distill_checkpoint(
        target, tmp_path, num_layers=1, expected_source="tiny-qwen"
    )
    transplanted_adapters = {
        name: tensor.clone()
        for name, tensor in target.model.layers[0].state_dict().items()
        if ".lora_A." in name or ".lora_B." in name
    }
    _init_fresh_visual_lora(target)
    for name, tensor in target.model.layers[0].state_dict().items():
        torch.testing.assert_close(tensor, source.model.layers[0].state_dict()[name])
    for name, tensor in transplanted_adapters.items():
        torch.testing.assert_close(target.model.layers[0].state_dict()[name], tensor)

    target.config.visual_lora_rank = 8
    try:
        transplant_vision_distill_checkpoint(
            target, tmp_path, num_layers=1, expected_source="tiny-qwen"
        )
    except ValueError as error:
        assert "visual_lora contract" in str(error)
    else:
        raise AssertionError("mismatched LoRA rank was accepted")


def test_arm_c_transplant_preserves_fresh_caption_kv_lora(tmp_path) -> None:
    """ARM C supplies the trained visual trunk while a caption-only routed K/V
    adapter starts fresh. The transplant must load every Stage-1 tensor without
    requiring nonexistent adapter keys or mutating their zero-B initialization."""
    source = VisionDistillStudent(_qwen_config(1), teacher_dim=8, num_source_layers=1, arm="C")
    save_file(source.state_dict(), tmp_path / "model.safetensors")
    (tmp_path / "vision_distill_config.json").write_text(
        json.dumps(
            {
                "source": "tiny-qwen",
                "arm": "C",
                "num_source_layers": 1,
                "mrope_section": [24, 20, 20],
            }
        )
    )

    target = VisionDistillStudent(_qwen_config(1), teacher_dim=8, num_source_layers=1, arm="C")
    target.config.visual_expert_lora = True
    target.config.visual_lora_rank = 4
    target.config.visual_lora_alpha = 8
    target.config.visual_lora_use_rslora = False
    target.config.visual_lora_condition_on_input = False
    target.config.visual_lora_targets = ["k_proj", "v_proj"]
    target.config.visual_expert_layers = None
    install_visual_lora(target.model, target.config)
    init_visual_lora(target.model)
    adapter_before = {
        name: tensor.clone()
        for name, tensor in target.model.layers[0].state_dict().items()
        if ".lora_A." in name or ".lora_B." in name
    }

    target.model.connector = nn.Module()
    target.model.connector.projection_layer = target.patch_projection
    vlm = SimpleNamespace(
        model=target.model,
        config=SimpleNamespace(
            hidden_size=1024,
            visual_expert=True,
            visual_expert_ffn=True,
            visual_expert_norm=True,
            visual_expert_attention=False,
            visual_expert_lora=True,
            vision_distill_transplant_mrope_section=[24, 20, 20],
        ),
    )
    transplant_vision_distill_checkpoint(vlm, tmp_path, num_layers=1, expected_source="tiny-qwen")

    target_layer = target.model.layers[0].state_dict()
    for name, tensor in source.model.layers[0].state_dict().items():
        torch.testing.assert_close(target_layer[name], tensor)
    for name, tensor in adapter_before.items():
        torch.testing.assert_close(target_layer[name], tensor)
        if ".lora_B." in name:
            assert torch.count_nonzero(target_layer[name]) == 0


def _qwen_config(num_layers: int) -> Qwen3Config:
    config = Qwen3Config(
        vocab_size=32,
        hidden_size=1024,
        intermediate_size=64,
        num_hidden_layers=num_layers,
        num_attention_heads=8,
        num_key_value_heads=4,
        head_dim=128,
        max_position_embeddings=512,
        attention_dropout=0.0,
    )
    config._attn_implementation = "eager"
    return config


def _write_integrated_arm_c_checkpoint(
    path, source: VisionDistillStudent, *, omit: str | None = None
) -> dict[str, torch.Tensor]:
    state = {}
    for index, (target_name, tensor) in enumerate(source.state_dict().items(), start=1):
        if target_name.startswith("distill_projection."):
            continue
        source_name = (
            target_name.replace("patch_projection.", "model.connector.projection_layer.", 1)
            if target_name.startswith("patch_projection.")
            else target_name
        )
        if source_name != omit:
            state[source_name] = torch.full_like(tensor, index / 100)
    state["model.embed_tokens.weight"] = torch.randn(32, 1024)
    save_file(state, path / "model.safetensors")
    (path / "config.json").write_text(
        json.dumps(
            {
                "vision_distill_transplant_applied": True,
                "vision_distill_transplant_arm": "C",
                "vision_distill_transplant_num_layers": len(source.model.layers),
                "vision_distill_transplant_mrope_section": [24, 20, 20],
                "visual_expert": True,
                "visual_expert_ffn": True,
                "visual_expert_norm": True,
                "visual_expert_attention": False,
                "visual_expert_lora": False,
            }
        )
    )
    return state


def test_integrated_vlm_loader_restores_every_native_visual_path_tensor(tmp_path) -> None:
    source = VisionDistillStudent(_qwen_config(1), teacher_dim=8, num_source_layers=1, arm="C")
    state = _write_integrated_arm_c_checkpoint(tmp_path, source)
    target = VisionDistillStudent(_qwen_config(1), teacher_dim=8, num_source_layers=1, arm="C")
    distill_before = {
        name: tensor.clone()
        for name, tensor in target.state_dict().items()
        if name.startswith("distill_projection.")
    }

    provenance = load_vision_distill_vlm_checkpoint(target, tmp_path)

    target_state = target.state_dict()
    checked = {
        "patch_projection.weight": "model.connector.projection_layer.weight",
        "model.layers.0.self_attn.q_proj.weight": "model.layers.0.self_attn.q_proj.weight",
        "model.layers.0.mlp.mlp_visual.gate_proj.weight": (
            "model.layers.0.mlp.mlp_visual.gate_proj.weight"
        ),
        "model.layers.0.input_layernorm.norm_visual.weight": (
            "model.layers.0.input_layernorm.norm_visual.weight"
        ),
        "model.layers.0.post_attention_layernorm.norm_visual.weight": (
            "model.layers.0.post_attention_layernorm.norm_visual.weight"
        ),
        "model.norm.weight": "model.norm.weight",
        "model.rotary_emb.inv_freq": "model.rotary_emb.inv_freq",
    }
    for target_name, source_name in checked.items():
        torch.testing.assert_close(target_state[target_name], state[source_name])
    for name, tensor in distill_before.items():
        torch.testing.assert_close(target_state[name], tensor)
    assert provenance["loaded_tensor_count"] == len(target_state) - len(distill_before)
    assert provenance["excluded_targets"] == sorted(distill_before)


def test_integrated_vlm_loader_strictly_rejects_missing_native_tensor(tmp_path) -> None:
    source = VisionDistillStudent(_qwen_config(1), teacher_dim=8, num_source_layers=1, arm="C")
    _write_integrated_arm_c_checkpoint(tmp_path, source, omit="model.norm.weight")
    target = VisionDistillStudent(_qwen_config(1), teacher_dim=8, num_source_layers=1, arm="C")
    try:
        load_vision_distill_vlm_checkpoint(target, tmp_path)
    except RuntimeError as error:
        assert "model.norm.weight" in str(error)
    else:
        raise AssertionError("integrated VLM with a missing final visual-path norm was accepted")


def test_student_contract_is_full_28_layers_without_vocabulary_parameters() -> None:
    model = VisionDistillStudent(_qwen_config(28), teacher_dim=16, num_source_layers=28, arm="C")
    keys = set(model.state_dict())
    assert len(model.model.layers) == 28
    assert not any("embed_tokens" in key or "lm_head" in key for key in keys)
    assert "model.rotary_emb.inv_freq" in keys
    assert "model.layers.27.self_attn.q_proj.weight" in keys
    assert "model.norm.weight" in keys
    assert sum(".mlp.mlp_visual.gate_proj.weight" in key for key in keys) == 28
    assert sum(".norm_visual.weight" in key for key in keys) == 56
    assert not any(".visual_mlp." in key or ".visual_input_layernorm." in key for key in keys)
    assert model.patch_projection.weight.shape == (1024, 768)
    assert torch.count_nonzero(model.patch_projection.bias) == 1024
    exported = native_trunk_state_dict(model)
    assert exported
    assert all(key.startswith("model.layers.") for key in exported)
    assert "model.norm.weight" not in exported


def test_shared_down_student_trains_only_visual_gate_up_through_frozen_text_writer() -> None:
    model = VisionDistillStudent(
        _qwen_config(1),
        teacher_dim=8,
        num_source_layers=1,
        arm="C_COPY",
        shared_down_projection=True,
    )
    names = set(model.state_dict())
    assert "model.layers.0.mlp.mlp_visual.gate_proj.weight" in names
    assert "model.layers.0.mlp.mlp_visual.up_proj.weight" in names
    assert not any("mlp_visual.down_proj" in name for name in names)
    assert not any("norm_visual" in name for name in names)
    assert set(model.trainable_contract()["trainable_parameter_names"]) == {
        "model.layers.0.mlp.mlp_visual.gate_proj.weight",
        "model.layers.0.mlp.mlp_visual.up_proj.weight",
    }

    output = model(
        torch.randn(2, 4, 768),
        teacher_targets=torch.randn(2, 4, 8),
        pixel_attention_mask=torch.ones(2, 4, dtype=torch.bool),
    )
    output.loss.backward()
    mlp = model.model.layers[0].mlp
    assert mlp.mlp_visual.gate_proj.weight.grad is not None
    assert mlp.mlp_visual.up_proj.weight.grad is not None
    assert mlp.down_proj.weight.grad is None
    assert model.patch_projection.weight.grad is None
    assert model.distill_projection.weight.grad is None


def test_qwen_init_shared_down_trains_visual_gate_up_and_support_projections() -> None:
    model = VisionDistillStudent(
        _qwen_config(1),
        teacher_dim=8,
        num_source_layers=1,
        arm="C_COPY",
        shared_down_projection=True,
        train_support_projections=True,
    )

    assert set(model.trainable_contract()["trainable_parameter_names"]) == {
        "distill_projection.bias",
        "distill_projection.weight",
        "model.layers.0.mlp.mlp_visual.gate_proj.weight",
        "model.layers.0.mlp.mlp_visual.up_proj.weight",
        "patch_projection.bias",
        "patch_projection.weight",
    }
    assert not model.model.layers[0].mlp.down_proj.weight.requires_grad
    assert not model.model.layers[0].input_layernorm.weight.requires_grad


def test_shared_down_initialization_discards_only_removed_visual_writer(tmp_path) -> None:
    source = VisionDistillStudent(_qwen_config(1), teacher_dim=8, num_source_layers=1, arm="C_COPY")
    with torch.no_grad():
        for index, tensor in enumerate(source.state_dict().values(), start=1):
            if tensor.is_floating_point():
                tensor.fill_(index / 1000)
    save_file(source.state_dict(), tmp_path / "model.safetensors")
    (tmp_path / "vision_distill_config.json").write_text(
        json.dumps(
            {
                "source": "unused",
                "arm": "C_COPY",
                "num_source_layers": 1,
                "visual_expert_shared_down_projection": False,
            }
        )
    )
    target_config = _qwen_config(1)
    target_config.vision_distill_source = "unused"
    target = VisionDistillStudent(
        target_config,
        teacher_dim=8,
        num_source_layers=1,
        arm="C_COPY",
        shared_down_projection=True,
    )

    provenance = initialize_shared_down_from_stage1(target, tmp_path)

    source_state = source.state_dict()
    for name, tensor in target.state_dict().items():
        torch.testing.assert_close(tensor, source_state[name])
    assert provenance["loaded_tensor_count"] == len(target.state_dict())
    assert set(provenance["discarded_source_tensors"]) == {
        "model.layers.0.input_layernorm.norm_visual.weight",
        "model.layers.0.mlp.mlp_visual.down_proj.weight",
        "model.layers.0.post_attention_layernorm.norm_visual.weight",
    }


def test_random_qwen_trunk_initialization_matches_qwen_scale(monkeypatch) -> None:
    config = _qwen_config(1)
    config.initializer_range = 0.02
    monkeypatch.setattr(
        "vlm.models.vision_distill_student.AutoConfig.from_pretrained", lambda _: config
    )
    model = VisionDistillStudent.from_qwen_pretrained(
        "unused",
        teacher_dim=16,
        num_source_layers=1,
        attn_implementation="eager",
        arm="B",
    )
    q_proj = model.model.layers[0].self_attn.q_proj
    assert abs(float(q_proj.weight.detach().std()) - 0.02) < 0.001
    assert q_proj.bias is None or torch.count_nonzero(q_proj.bias) == 0
    assert torch.equal(model.model.norm.weight, torch.ones_like(model.model.norm.weight))
    assert model.config.vision_distill_random_init is True


def test_arm_c_keeps_pretrained_attention_and_text_norm(monkeypatch) -> None:
    config = _qwen_config(1)
    config.initializer_range = 0.02
    source = Qwen3Model(config)
    with torch.no_grad():
        source.layers[0].self_attn.q_proj.weight.fill_(0.125)
        source.layers[0].mlp.gate_proj.weight.fill_(0.25)
        source.norm.weight.fill_(0.75)
    monkeypatch.setattr(
        "vlm.models.vision_distill_student.AutoConfig.from_pretrained", lambda _: config
    )
    monkeypatch.setattr(
        "vlm.models.vision_distill_student.Qwen3Model.from_pretrained",
        lambda *args, **kwargs: source,
    )

    model = VisionDistillStudent.from_qwen_pretrained(
        "unused",
        teacher_dim=16,
        num_source_layers=1,
        attn_implementation="eager",
        arm="C",
    )

    assert torch.equal(
        model.model.layers[0].self_attn.q_proj.weight,
        source.layers[0].self_attn.q_proj.weight,
    )
    assert torch.equal(model.model.norm.weight, source.norm.weight)
    assert torch.equal(
        model.model.layers[0].mlp.gate_proj.weight,
        source.layers[0].mlp.gate_proj.weight,
    )
    gate = model.model.layers[0].mlp.mlp_visual.gate_proj.weight
    assert not torch.equal(gate, source.layers[0].mlp.gate_proj.weight)
    assert abs(float(gate.detach().std()) - 0.02) < 0.001
    assert model.config.vision_distill_random_init is False
    assert model.config.vision_distill_random_init_ffn is False
    assert model.config.vision_distill_arm == "C"


def test_arm_c_copy_initializes_visual_ffn_and_norm_from_text(monkeypatch) -> None:
    config = _qwen_config(1)
    source = Qwen3Model(config)
    with torch.no_grad():
        source.layers[0].mlp.gate_proj.weight.fill_(0.25)
        source.layers[0].input_layernorm.weight.fill_(0.5)
        source.layers[0].post_attention_layernorm.weight.fill_(0.75)
    monkeypatch.setattr(
        "vlm.models.vision_distill_student.AutoConfig.from_pretrained", lambda _: config
    )
    monkeypatch.setattr(
        "vlm.models.vision_distill_student.Qwen3Model.from_pretrained",
        lambda *args, **kwargs: source,
    )
    model = VisionDistillStudent.from_qwen_pretrained(
        "unused", teacher_dim=8, num_source_layers=1, arm="C_COPY", attn_implementation="eager"
    )
    layer = model.model.layers[0]
    assert torch.equal(layer.mlp.mlp_visual.gate_proj.weight, layer.mlp.gate_proj.weight)
    assert torch.equal(layer.input_layernorm.norm_visual.weight, layer.input_layernorm.weight)
    assert torch.equal(
        layer.post_attention_layernorm.norm_visual.weight,
        layer.post_attention_layernorm.weight,
    )
    trainable = {name for name, parameter in model.named_parameters() if parameter.requires_grad}
    assert any(".mlp_visual." in name for name in trainable)
    assert any(".norm_visual." in name for name in trainable)
    assert not layer.self_attn.q_proj.weight.requires_grad
    assert not layer.mlp.gate_proj.weight.requires_grad
    assert not model.model.norm.weight.requires_grad


def test_arm_c_copy_lora_adds_zero_init_qk_adapters_only(monkeypatch) -> None:
    config = _qwen_config(1)
    source = Qwen3Model(config)
    monkeypatch.setattr(
        "vlm.models.vision_distill_student.AutoConfig.from_pretrained", lambda _: config
    )
    monkeypatch.setattr(
        "vlm.models.vision_distill_student.Qwen3Model.from_pretrained",
        lambda *args, **kwargs: source,
    )
    model = VisionDistillStudent.from_qwen_pretrained(
        "unused",
        teacher_dim=8,
        num_source_layers=1,
        arm="C_COPY_LORA",
        attn_implementation="eager",
        lora_rank=4,
        lora_alpha=8,
        lora_use_rslora=True,
        lora_targets=["q_proj", "k_proj"],
    )
    layer = model.model.layers[0]
    routed: list[nn.Module] = model.model._visual_routed_modules
    assert routed == [layer.self_attn.q_proj, layer.self_attn.k_proj]
    assert all(module.lora_scaling == 4.0 for module in routed)
    assert all(torch.count_nonzero(module.lora_B.weight) == 0 for module in routed)
    assert torch.equal(layer.mlp.mlp_visual.gate_proj.weight, layer.mlp.gate_proj.weight)
    assert torch.equal(layer.input_layernorm.norm_visual.weight, layer.input_layernorm.weight)

    hidden = torch.randn(1, 3, config.hidden_size)
    layer.self_attn.q_proj._visual_mask = torch.ones(1, 3, 1)
    routed_output = layer.self_attn.q_proj(hidden)
    layer.self_attn.q_proj._visual_mask = None
    torch.testing.assert_close(routed_output, layer.self_attn.q_proj(hidden), rtol=0, atol=0)

    trainable = {name for name, parameter in model.named_parameters() if parameter.requires_grad}
    assert all(
        name.startswith(("patch_projection.", "distill_projection."))
        or ".mlp_visual." in name
        or ".norm_visual." in name
        or ".lora_A." in name
        or ".lora_B." in name
        for name in trainable
    )
    lora_parameters = sum(
        parameter.numel()
        for name, parameter in model.named_parameters()
        if ".lora_A." in name or ".lora_B." in name
    )
    expected = 4 * (
        layer.self_attn.q_proj.in_features
        + layer.self_attn.q_proj.out_features
        + layer.self_attn.k_proj.in_features
        + layer.self_attn.k_proj.out_features
    )
    assert lora_parameters == expected
    assert not layer.self_attn.q_proj.weight.requires_grad
    assert not layer.mlp.gate_proj.weight.requires_grad
    assert not model.model.norm.weight.requires_grad


def test_arm_e_copies_and_trains_only_visual_attention(monkeypatch) -> None:
    config = _qwen_config(1)
    source = Qwen3Model(config)
    with torch.no_grad():
        source.layers[0].self_attn.q_proj.weight.fill_(0.125)
    monkeypatch.setattr(
        "vlm.models.vision_distill_student.AutoConfig.from_pretrained", lambda _: config
    )
    monkeypatch.setattr(
        "vlm.models.vision_distill_student.Qwen3Model.from_pretrained",
        lambda *args, **kwargs: source,
    )
    model = VisionDistillStudent.from_qwen_pretrained(
        "unused", teacher_dim=8, num_source_layers=1, arm="E", attn_implementation="eager"
    )
    layer = model.model.layers[0]
    assert torch.equal(layer.self_attn.q_proj.proj_visual.weight, layer.self_attn.q_proj.weight)
    trainable = {name for name, parameter in model.named_parameters() if parameter.requires_grad}
    assert all(
        name.startswith(("patch_projection.", "distill_projection.")) or ".proj_visual." in name
        for name in trainable
    )
    assert sum(".proj_visual." in name for name in trainable) == 4
    assert not layer.self_attn.q_proj.weight.requires_grad
    assert not layer.mlp.gate_proj.weight.requires_grad
    assert not layer.input_layernorm.weight.requires_grad
    assert not model.model.norm.weight.requires_grad
    output = model(
        torch.randn(1, 4, 768),
        mrope_coords=torch.tensor([[[0, 0, 0], [0, 0, 1], [0, 1, 0], [0, 1, 1]]]),
        teacher_targets=torch.randn(1, 4, 8),
    )
    assert torch.isfinite(output.loss)
    output.loss.backward()
    assert layer.self_attn.q_proj.proj_visual.weight.grad is not None
    assert layer.self_attn.q_proj.weight.grad is None


def test_arm_e_shared_text_k_trains_only_visual_qvo(monkeypatch) -> None:
    config = _qwen_config(1)
    source = Qwen3Model(config)
    with torch.no_grad():
        for name in ("q_proj", "k_proj", "v_proj", "o_proj"):
            getattr(source.layers[0].self_attn, name).weight.fill_(0.125)
    monkeypatch.setattr(
        "vlm.models.vision_distill_student.AutoConfig.from_pretrained", lambda _: config
    )
    monkeypatch.setattr(
        "vlm.models.vision_distill_student.Qwen3Model.from_pretrained",
        lambda *args, **kwargs: source,
    )
    model = VisionDistillStudent.from_qwen_pretrained(
        "unused",
        teacher_dim=8,
        num_source_layers=1,
        arm="E",
        visual_attention_shared_text_k=True,
        attn_implementation="eager",
    )
    layer = model.model.layers[0]
    for name in ("q_proj", "v_proj", "o_proj"):
        projection = getattr(layer.self_attn, name)
        assert torch.equal(projection.proj_visual.weight, projection.weight)
    assert not hasattr(layer.self_attn.k_proj, "proj_visual")
    assert not layer.self_attn.k_proj.weight.requires_grad
    trainable = {name for name, parameter in model.named_parameters() if parameter.requires_grad}
    assert sum(".proj_visual." in name for name in trainable) == 3
    assert all(
        name.startswith(("patch_projection.", "distill_projection.")) or ".proj_visual." in name
        for name in trainable
    )
    output = model(
        torch.randn(1, 4, 768),
        mrope_coords=torch.tensor([[[0, 0, 0], [0, 0, 1], [0, 1, 0], [0, 1, 1]]]),
        teacher_targets=torch.randn(1, 4, 8),
    )
    assert torch.isfinite(output.loss)
    output.loss.backward()
    assert layer.self_attn.q_proj.proj_visual.weight.grad is not None
    assert layer.self_attn.v_proj.proj_visual.weight.grad is not None
    assert layer.self_attn.o_proj.proj_visual.weight.grad is not None
    assert layer.self_attn.k_proj.weight.grad is None
    assert model.config.vision_distill_visual_attention_shared_text_k is True


def test_arm_e_shared_text_o_trains_only_visual_qkv(monkeypatch) -> None:
    config = _qwen_config(1)
    source = Qwen3Model(config)
    with torch.no_grad():
        for name in ("q_proj", "k_proj", "v_proj", "o_proj"):
            getattr(source.layers[0].self_attn, name).weight.fill_(0.125)
    monkeypatch.setattr(
        "vlm.models.vision_distill_student.AutoConfig.from_pretrained", lambda _: config
    )
    monkeypatch.setattr(
        "vlm.models.vision_distill_student.Qwen3Model.from_pretrained",
        lambda *args, **kwargs: source,
    )
    model = VisionDistillStudent.from_qwen_pretrained(
        "unused",
        teacher_dim=8,
        num_source_layers=1,
        arm="E",
        visual_attention_shared_text_o=True,
        attn_implementation="eager",
    )
    layer = model.model.layers[0]
    for name in ("q_proj", "k_proj", "v_proj"):
        projection = getattr(layer.self_attn, name)
        assert torch.equal(projection.proj_visual.weight, projection.weight)
    assert not hasattr(layer.self_attn.o_proj, "proj_visual")
    assert not layer.self_attn.o_proj.weight.requires_grad
    trainable = {name for name, parameter in model.named_parameters() if parameter.requires_grad}
    assert sum(".proj_visual." in name for name in trainable) == 3
    assert all(
        name.startswith(("patch_projection.", "distill_projection.")) or ".proj_visual." in name
        for name in trainable
    )
    output = model(
        torch.randn(1, 4, 768),
        mrope_coords=torch.tensor([[[0, 0, 0], [0, 0, 1], [0, 1, 0], [0, 1, 1]]]),
        teacher_targets=torch.randn(1, 4, 8),
    )
    assert torch.isfinite(output.loss)
    output.loss.backward()
    assert layer.self_attn.q_proj.proj_visual.weight.grad is not None
    assert layer.self_attn.k_proj.proj_visual.weight.grad is not None
    assert layer.self_attn.v_proj.proj_visual.weight.grad is not None
    assert layer.self_attn.o_proj.weight.grad is None
    assert model.config.vision_distill_visual_attention_shared_text_o is True


def test_arm_e_visual_norms_copy_and_train_independently(monkeypatch) -> None:
    config = _qwen_config(1)
    source = Qwen3Model(config)
    with torch.no_grad():
        source.layers[0].input_layernorm.weight.fill_(0.75)
        source.layers[0].post_attention_layernorm.weight.fill_(1.25)
    monkeypatch.setattr(
        "vlm.models.vision_distill_student.AutoConfig.from_pretrained", lambda _: config
    )
    monkeypatch.setattr(
        "vlm.models.vision_distill_student.Qwen3Model.from_pretrained",
        lambda *args, **kwargs: source,
    )
    baseline = VisionDistillStudent.from_qwen_pretrained(
        "unused", teacher_dim=8, num_source_layers=1, arm="E", attn_implementation="eager"
    )
    model = VisionDistillStudent.from_qwen_pretrained(
        "unused",
        teacher_dim=8,
        num_source_layers=1,
        arm="E",
        visual_attention_train_norms=True,
        attn_implementation="eager",
    )
    layer = model.model.layers[0]
    assert torch.equal(layer.input_layernorm.norm_visual.weight, layer.input_layernorm.weight)
    assert torch.equal(
        layer.post_attention_layernorm.norm_visual.weight,
        layer.post_attention_layernorm.weight,
    )
    trainable = {name for name, parameter in model.named_parameters() if parameter.requires_grad}
    baseline_trainable = {
        name for name, parameter in baseline.named_parameters() if parameter.requires_grad
    }
    added = trainable - baseline_trainable
    assert added == {
        "model.layers.0.input_layernorm.norm_visual.weight",
        "model.layers.0.post_attention_layernorm.norm_visual.weight",
    }
    assert sum(model.get_parameter(name).numel() for name in added) == 2 * config.hidden_size
    assert all(model.get_parameter(name).requires_grad for name in added)
    assert not layer.input_layernorm.weight.requires_grad
    assert not layer.post_attention_layernorm.weight.requires_grad
    assert not model.model.norm.weight.requires_grad
    assert model.config.vision_distill_visual_attention_train_norms is True


def test_arm_e_random_initializes_only_visual_attention(monkeypatch) -> None:
    config = _qwen_config(1)
    source = Qwen3Model(config)
    with torch.no_grad():
        for name in ("q_proj", "k_proj", "v_proj", "o_proj"):
            getattr(source.layers[0].self_attn, name).weight.fill_(0.125)
    monkeypatch.setattr(
        "vlm.models.vision_distill_student.AutoConfig.from_pretrained", lambda _: config
    )
    monkeypatch.setattr(
        "vlm.models.vision_distill_student.Qwen3Model.from_pretrained",
        lambda *args, **kwargs: source,
    )

    copy_model = VisionDistillStudent.from_qwen_pretrained(
        "unused", teacher_dim=8, num_source_layers=1, arm="E", attn_implementation="eager"
    )
    random_model = VisionDistillStudent.from_qwen_pretrained(
        "unused",
        teacher_dim=8,
        num_source_layers=1,
        arm="E",
        visual_attention_initialization="random",
        attn_implementation="eager",
    )

    copy_trainable = {
        name for name, parameter in copy_model.named_parameters() if parameter.requires_grad
    }
    random_trainable = {
        name for name, parameter in random_model.named_parameters() if parameter.requires_grad
    }
    assert random_trainable == copy_trainable
    assert sum(random_model.get_parameter(name).numel() for name in random_trainable) == sum(
        copy_model.get_parameter(name).numel() for name in copy_trainable
    )
    for name in ("q_proj", "k_proj", "v_proj", "o_proj"):
        projection = getattr(random_model.model.layers[0].self_attn, name)
        assert torch.isfinite(projection.proj_visual.weight).all()
        assert not torch.equal(projection.proj_visual.weight, projection.weight)
        assert (
            abs(float(projection.proj_visual.weight.detach().std()) - config.initializer_range)
            < 0.003
        )
    assert random_model.config.vision_distill_visual_attention_initialization == "random"


def test_random_visual_attention_initialization_requires_arm_e() -> None:
    try:
        VisionDistillStudent(
            _qwen_config(1),
            teacher_dim=8,
            num_source_layers=1,
            arm="C",
            visual_attention_initialization="random",
        )
    except ValueError as error:
        assert "requires ARM E" in str(error)
    else:
        raise AssertionError("random visual attention initialization unexpectedly accepted ARM C")


def test_visual_attention_norms_require_arm_e() -> None:
    try:
        VisionDistillStudent(
            _qwen_config(1),
            teacher_dim=8,
            num_source_layers=1,
            arm="C",
            visual_attention_train_norms=True,
        )
    except ValueError as error:
        assert "require ARM E" in str(error)
    else:
        raise AssertionError("visual attention norms unexpectedly accepted ARM C")


def test_shared_text_k_requires_arm_e() -> None:
    try:
        VisionDistillStudent(
            _qwen_config(1),
            teacher_dim=8,
            num_source_layers=1,
            arm="C",
            visual_attention_shared_text_k=True,
        )
    except ValueError as error:
        assert "requires ARM E" in str(error)
    else:
        raise AssertionError("shared text K unexpectedly accepted ARM C")


def test_shared_text_o_requires_arm_e_and_is_mutually_exclusive_with_shared_k() -> None:
    for kwargs in (
        {"arm": "C", "visual_attention_shared_text_o": True},
        {
            "arm": "E",
            "visual_attention_shared_text_k": True,
            "visual_attention_shared_text_o": True,
        },
    ):
        try:
            VisionDistillStudent(
                _qwen_config(1),
                teacher_dim=8,
                num_source_layers=1,
                **kwargs,
            )
        except ValueError as error:
            assert "text O" in str(error)
        else:
            raise AssertionError(f"invalid shared-O contract unexpectedly accepted: {kwargs}")


def test_arm_lora_is_zero_init_routed_and_trains_only_adapters(monkeypatch) -> None:
    config = _qwen_config(1)
    source = Qwen3Model(config)
    monkeypatch.setattr(
        "vlm.models.vision_distill_student.AutoConfig.from_pretrained", lambda _: config
    )
    monkeypatch.setattr(
        "vlm.models.vision_distill_student.Qwen3Model.from_pretrained",
        lambda *args, **kwargs: source,
    )
    model = VisionDistillStudent.from_qwen_pretrained(
        "unused",
        teacher_dim=8,
        num_source_layers=1,
        arm="LORA",
        attn_implementation="eager",
        lora_rank=4,
        lora_alpha=2,
        lora_use_rslora=True,
    )
    routed: list[nn.Module] = model.model._visual_routed_modules
    assert len(routed) == 7
    assert all(module.lora_scaling == 1.0 for module in routed)
    assert all(torch.count_nonzero(module.lora_B.weight) == 0 for module in routed)
    trainable = {name for name, parameter in model.named_parameters() if parameter.requires_grad}
    assert all(
        name.startswith(("patch_projection.", "distill_projection."))
        or ".lora_A." in name
        or ".lora_B." in name
        for name in trainable
    )
    assert not model.model.layers[0].self_attn.q_proj.weight.requires_grad
    assert not model.model.layers[0].mlp.gate_proj.weight.requires_grad
    assert not model.model.layers[0].input_layernorm.weight.requires_grad
    assert not model.model.norm.weight.requires_grad

    model.gradient_checkpointing_enable()
    patches = torch.randn(1, 4, 768)
    coords = torch.tensor([[[0, 0, 0], [0, 0, 1], [0, 1, 0], [0, 1, 1]]])
    output = model(patches, mrope_coords=coords, teacher_targets=torch.randn(1, 4, 8))
    output.loss.backward()
    assert all(module.lora_B.weight.grad is not None for module in routed)
    assert all(torch.isfinite(module.lora_B.weight.grad).all() for module in routed)


def test_arm_lora_padding_mask_blocks_adapter_delta() -> None:
    model = VisionDistillStudent(
        _qwen_config(1),
        teacher_dim=8,
        num_source_layers=1,
        arm="LORA",
        lora_rank=4,
        lora_alpha=2,
        lora_use_rslora=True,
    ).eval()
    module = model.model.layers[0].self_attn.q_proj
    with torch.no_grad():
        module.lora_B.weight.normal_()
    hidden = torch.randn(1, 3, module.in_features)
    module._visual_mask = torch.tensor([[[1.0], [1.0], [0.0]]])
    routed = module(hidden)
    module._visual_mask = None
    base = module(hidden)
    assert not torch.equal(routed[:, :2], base[:, :2])
    assert torch.equal(routed[:, 2], base[:, 2])


def test_layerwise_mapping_uses_one_shared_projector_and_ignores_padding() -> None:
    model = VisionDistillStudent(
        _qwen_config(1), teacher_dim=8, num_source_layers=1, arm="LORA", lora_rank=4
    )
    model.layerwise_weight = 0.2
    model.layerwise_num_layers = 27
    model.layerwise_projection = nn.Sequential(nn.RMSNorm(1024), nn.Linear(1024, 8))
    model.layerwise_projection.requires_grad_(True)

    def fake_encode(patches, _coords, mask, _visual_mask, return_intermediates=False):
        hidden = model.patch_projection(patches).masked_fill(~mask[..., None], 0)
        if return_intermediates:
            # Distinct values prove the ordered 1..27 zip is used, while the
            # module tree still contains only one shared auxiliary projector.
            return hidden, tuple(hidden + index for index in range(27))
        return hidden

    model._encode = fake_encode
    patches = torch.randn(1, 3, 768)
    mask = torch.tensor([[True, True, False]])
    final_target = torch.randn(1, 3, 8)
    block_targets = tuple(torch.randn(1, 3, 8) for _ in range(27))
    changed_padding = tuple(target.clone() for target in block_targets)
    for target in changed_padding:
        target[:, 2] = 1.0e6

    first = model(
        patches,
        teacher_targets=final_target,
        teacher_block_targets=block_targets,
        pixel_attention_mask=mask,
    )
    second = model(
        patches,
        teacher_targets=final_target,
        teacher_block_targets=changed_padding,
        pixel_attention_mask=mask,
    )
    torch.testing.assert_close(first.loss, second.loss)
    assert first.metrics["layerwise_direction_count"].item() == 27 * 2
    assert first.metrics["layerwise_amplitude_count"].item() == 27 * 2 * 8
    assert sum(1 for name, _ in model.named_modules() if name == "layerwise_projection") == 1
    assert first.metrics["layerwise_direction_sum"].requires_grad
    # Mirror VisionDistillTrainer.compute_loss: it reconstructs the objective
    # from globally counted metric sums rather than using output.loss directly.
    trainer_layerwise_loss = 0.2 * (
        0.1 * first.metrics["layerwise_amplitude_sum"] / first.metrics["layerwise_amplitude_count"]
        + 0.9
        * first.metrics["layerwise_direction_sum"]
        / first.metrics["layerwise_direction_count"]
    )
    trainer_layerwise_loss.backward()
    assert model.layerwise_projection[1].weight.grad is not None
    assert torch.isfinite(model.layerwise_projection[1].weight.grad).all()


def test_shared_readout_deep_supervision_is_uniform_and_parameter_free() -> None:
    baseline = VisionDistillStudent(_qwen_config(2), teacher_dim=8, num_source_layers=2, arm="C")
    model = VisionDistillStudent(
        _qwen_config(2),
        teacher_dim=8,
        num_source_layers=2,
        arm="C",
        amplitude_weight=0.0,
        direction_weight=1.0,
        shared_readout_deep_supervision=True,
    )
    assert model.state_dict().keys() == baseline.state_dict().keys()

    captured = {}

    def fake_encode(patches, _coords, mask, _visual_mask, return_intermediates=False):
        raw = model.patch_projection(patches).masked_fill(~mask[..., None], 0)
        blocks = (raw * 0.5, raw)
        captured["blocks"] = blocks
        final = model.model.norm(blocks[-1]).masked_fill(~mask[..., None], 0)
        return (final, blocks) if return_intermediates else final

    model._encode = fake_encode
    patches = torch.randn(1, 3, 768)
    mask = torch.tensor([[True, True, False]])
    target = torch.randn(1, 3, 8)
    output = model(patches, teacher_targets=target, pixel_attention_mask=mask)
    projected = [
        model.distill_projection(model.model.norm(block)).masked_fill(~mask[..., None], 0)
        for block in captured["blocks"]
    ]
    expected = torch.stack(
        [
            (
                1.0 - torch.nn.functional.cosine_similarity(value[:, :2], target[:, :2], dim=-1)
            ).mean()
            for value in projected
        ]
    ).mean()
    torch.testing.assert_close(output.loss, expected)
    assert output.metrics["direction_count"].item() == 2 * 2
    assert output.metrics["amplitude_count"].item() == 2 * 2 * 8
    output.loss.backward()
    assert model.patch_projection.weight.grad is not None
    assert torch.isfinite(model.patch_projection.weight.grad).all()


def test_layerwise_weight_warmup_uses_optimizer_step() -> None:
    model = VisionDistillStudent(
        _qwen_config(28),
        teacher_dim=8,
        num_source_layers=28,
        layerwise_weight=0.2,
        layerwise_warmup_steps=100,
    )
    assert model.effective_layerwise_weight() == 0.0
    model._layerwise_step = 25
    assert model.effective_layerwise_weight() == 0.05
    model._layerwise_step = 100
    assert model.effective_layerwise_weight() == 0.2
    model._layerwise_step = 1000
    assert model.effective_layerwise_weight() == 0.2


def test_monotone_latent_alignment_enumerates_legal_paths_and_backpropagates() -> None:
    model = VisionDistillStudent(
        _qwen_config(1),
        teacher_dim=8,
        num_source_layers=1,
        amplitude_weight=0.0,
        direction_weight=1.0,
    )
    model.layerwise_weight = 0.2
    model.layerwise_num_layers = 2
    model.layerwise_alignment = "monotone_latent"
    model.layerwise_alignment_logits = nn.Parameter(torch.zeros(3))
    model.layerwise_projection = nn.Sequential(nn.RMSNorm(1024), nn.Linear(1024, 8))

    student_blocks = tuple(torch.randn(1, 2, 1024) + index for index in range(3))

    def fake_encode(patches, _coords, mask, _visual_mask, return_intermediates=False):
        hidden = model.patch_projection(patches).masked_fill(~mask[..., None], 0)
        return (hidden, student_blocks) if return_intermediates else hidden

    model._encode = fake_encode
    patches = torch.randn(1, 2, 768)
    mask = torch.ones(1, 2, dtype=torch.bool)
    final_target = torch.randn(1, 2, 8)
    block_targets = tuple(torch.randn(1, 2, 8) for _ in range(2))
    output = model(
        patches,
        teacher_targets=final_target,
        teacher_block_targets=block_targets,
        pixel_attention_mask=mask,
    )

    projected = [model.layerwise_projection(block) for block in student_blocks]
    expected = []
    for blank in range(3):
        path = [index for index in range(3) if index != blank]
        expected.append(
            sum(
                model.loss_sums(projected[student], block_targets[teacher])["direction_sum"]
                for teacher, student in enumerate(path)
            )
        )
    torch.testing.assert_close(
        output.metrics["layerwise_candidate_direction_sum"], torch.stack(expected)
    )
    assert output.metrics["layerwise_direction_count"].item() == 2 * 2
    output.loss.backward()
    assert model.layerwise_alignment_logits.grad is not None
    assert torch.count_nonzero(model.layerwise_alignment_logits.grad) > 0
    assert model.layerwise_projection[1].weight.grad is not None
    assert torch.isfinite(model.layerwise_projection[1].weight.grad).all()


def test_layerwise_online_standardization_is_per_layer_and_ignores_padding() -> None:
    model = VisionDistillStudent(
        _qwen_config(1),
        teacher_dim=8,
        num_source_layers=1,
        teacher_stats_mode="online_symmetric",
        teacher_stats_momentum=0.0,
        amplitude_loss="mse",
        amplitude_weight=1.0,
        direction_weight=0.0,
    )
    model.layerwise_weight = 0.2
    model.layerwise_num_layers = 2
    model.layerwise_projection = nn.Sequential(nn.RMSNorm(1024), nn.Linear(1024, 8))
    model.layerwise_teacher_mean = torch.zeros(2, 8)
    model.layerwise_teacher_std = torch.ones(2, 8)
    model.layerwise_teacher_second_moment = torch.zeros(2, 8)

    def fake_encode(patches, _coords, mask, _visual_mask, return_intermediates=False):
        hidden = model.patch_projection(patches).masked_fill(~mask[..., None], 0)
        return (hidden, (hidden, hidden + 1)) if return_intermediates else hidden

    model._encode = fake_encode
    patches = torch.randn(1, 3, 768)
    mask = torch.tensor([[True, True, False]])
    final_target = torch.randn(1, 3, 8)
    block_targets = (
        torch.tensor([[[1.0] * 8, [3.0] * 8, [1.0e4] * 8]]),
        torch.tensor([[[10.0] * 8, [14.0] * 8, [-1.0e4] * 8]]),
    )
    first = model(
        patches,
        teacher_targets=final_target,
        teacher_block_targets=block_targets,
        pixel_attention_mask=mask,
    )
    torch.testing.assert_close(
        model.layerwise_teacher_mean,
        torch.tensor([[2.0] * 8, [12.0] * 8]),
    )
    torch.testing.assert_close(
        model.layerwise_teacher_std,
        torch.tensor([[1.0] * 8, [2.0] * 8]),
    )
    assert model.layerwise_teacher_stats_updates.item() == 1

    changed_padding = tuple(target.clone() for target in block_targets)
    changed_padding[0][:, 2] = -3.0e5
    changed_padding[1][:, 2] = 3.0e5
    second = model(
        patches,
        teacher_targets=final_target,
        teacher_block_targets=changed_padding,
        pixel_attention_mask=mask,
    )
    torch.testing.assert_close(first.loss, second.loss)
    assert first.metrics["layerwise_amplitude_sum"].requires_grad
    assert model.layerwise_teacher_stats_updates.item() == 2


def test_final_only_path_does_not_request_or_create_layerwise_state() -> None:
    model = VisionDistillStudent(_qwen_config(1), teacher_dim=8, num_source_layers=1)
    assert model.layerwise_projection is None
    assert model.layerwise_num_layers == 0
    output = model(
        torch.randn(1, 4, 768),
        teacher_targets=torch.randn(1, 4, 8),
        pixel_attention_mask=torch.ones(1, 4, dtype=torch.bool),
    )
    assert not any(key.startswith("layerwise_") for key in output.metrics)


def test_layerwise_feature_probe_inference_does_not_require_teacher_blocks() -> None:
    model = VisionDistillStudent(_qwen_config(1), teacher_dim=8, num_source_layers=1).eval()
    # Feature visualization only needs the student's final projected features;
    # it must not enter the training objective merely because layerwise KD is on.
    model.layerwise_weight = 0.2
    model.layerwise_num_layers = 27
    output = model(
        torch.randn(1, 4, 768),
        pixel_attention_mask=torch.ones(1, 4, dtype=torch.bool),
    )
    assert output.loss is None
    assert output.metrics is None
    assert output.hidden_states.shape == (1, 4, 8)


def test_siglip2_teacher_block_api_excludes_embedding_and_keeps_final_post_norm() -> None:
    class FakeSiglip2(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.config = SimpleNamespace(hidden_size=8, num_hidden_layers=3)
            self.anchor = nn.Parameter(torch.zeros(()))

        def forward(self, **kwargs):
            assert kwargs["output_hidden_states"] is True
            embedding = torch.full((1, 2, 8), -1.0)
            blocks = tuple(torch.full((1, 2, 8), float(index)) for index in range(1, 4))
            final = torch.full((1, 2, 8), 99.0)
            return SimpleNamespace(last_hidden_state=final, hidden_states=(embedding, *blocks))

    teacher = VisualDistillTeacher("siglip2", "unused", model=FakeSiglip2())
    final, blocks = teacher.encode_naflex_with_blocks(
        torch.zeros(1, 2, 768), torch.ones(1, 2, dtype=torch.bool), torch.tensor([[1, 2]])
    )
    assert len(blocks) == 3
    assert torch.equal(blocks[0], torch.ones_like(blocks[0]))
    assert torch.equal(blocks[-1], torch.full_like(blocks[-1], 3.0))
    assert torch.equal(final, torch.full_like(final, 99.0))


def test_student_is_bidirectional_uses_explicit_mrope_and_backpropagates() -> None:
    torch.manual_seed(7)
    model = VisionDistillStudent(_qwen_config(1), teacher_dim=16, num_source_layers=1).eval()
    assert model.model.layers[0].self_attn.is_causal is False

    captured = []
    original_forward = model.model.rotary_emb.forward

    def capture_mrope(hidden, position_ids):
        captured.append(model.model.rotary_emb._mrope_positions.clone())
        return original_forward(hidden, position_ids)

    model.model.rotary_emb.forward = capture_mrope
    patches = torch.randn(1, 196, 768)
    xy = torch.stack((torch.arange(196) % 14, torch.arange(196) // 14), dim=-1)[None]
    with torch.no_grad():
        before = model._encode(patches, xy)
        changed = patches.clone()
        changed[:, -1] += 1.0
        after = model._encode(changed, xy)
    # A causal decoder cannot propagate a change at token 195 to token 0.
    assert not torch.equal(before[:, 0], after[:, 0])
    positions = captured[0]
    assert torch.equal(positions[0], torch.zeros_like(positions[0]))
    assert torch.equal(positions[1], xy[..., 1])
    assert torch.equal(positions[2], xy[..., 0])
    assert model.model.rotary_emb._mrope_positions is None

    model.train()
    output = model(patches, xy, teacher_targets=torch.randn(1, 196, 16))
    assert output.hidden_states.shape == (1, 196, 16)
    assert output.teacher_hidden_states.shape == (1, 196, 16)
    assert torch.isfinite(output.loss)
    output.loss.backward()
    assert torch.isfinite(model.patch_projection.weight.grad).all()


def test_valid_outputs_are_invariant_to_extra_padded_tokens() -> None:
    torch.manual_seed(19)
    model = VisionDistillStudent(_qwen_config(1), teacher_dim=8, num_source_layers=1).eval()
    valid_patches = torch.randn(1, 3, 768)
    valid_coords = torch.tensor([[[0, 0, 0], [0, 0, 1], [0, 0, 2]]])
    with torch.no_grad():
        single = model(
            valid_patches,
            mrope_coords=valid_coords,
            pixel_attention_mask=torch.ones(1, 3, dtype=torch.bool),
        ).hidden_states
        padded = model(
            torch.cat((valid_patches, torch.randn(1, 2, 768)), dim=1),
            mrope_coords=torch.cat((valid_coords, torch.zeros(1, 2, 3, dtype=torch.long)), dim=1),
            pixel_attention_mask=torch.tensor([[1, 1, 1, 0, 0]], dtype=torch.bool),
        ).hidden_states
    assert torch.allclose(single, padded[:, :3], atol=1.0e-5, rtol=1.0e-5)
    assert torch.count_nonzero(padded[:, 3:]) == 0


def test_ab_initialization_has_matching_full_trainable_architecture(monkeypatch) -> None:
    config = _qwen_config(1)
    source = Qwen3Model(config)
    with torch.no_grad():
        source.layers[0].self_attn.q_proj.weight.fill_(0.125)
    monkeypatch.setattr(
        "vlm.models.vision_distill_student.AutoConfig.from_pretrained", lambda _: config
    )
    monkeypatch.setattr(
        "vlm.models.vision_distill_student.Qwen3Model.from_pretrained",
        lambda *args, **kwargs: source,
    )
    arm_a = VisionDistillStudent.from_qwen_pretrained(
        "unused", teacher_dim=8, num_source_layers=1, arm="A", attn_implementation="eager"
    )
    arm_b = VisionDistillStudent.from_qwen_pretrained(
        "unused", teacher_dim=8, num_source_layers=1, arm="B", attn_implementation="eager"
    )
    assert set(dict(arm_a.named_parameters())) == set(dict(arm_b.named_parameters()))
    assert all(parameter.requires_grad for parameter in arm_a.parameters())
    assert all(parameter.requires_grad for parameter in arm_b.parameters())
    assert torch.equal(
        arm_a.model.layers[0].self_attn.q_proj.weight, source.layers[0].self_attn.q_proj.weight
    )
    assert not torch.equal(
        arm_b.model.layers[0].self_attn.q_proj.weight,
        source.layers[0].self_attn.q_proj.weight,
    )


def test_cd_visual_routing_and_exact_trainable_boundaries() -> None:
    torch.manual_seed(23)
    arm_c = VisionDistillStudent(_qwen_config(1), teacher_dim=8, num_source_layers=1, arm="C")
    arm_d = VisionDistillStudent(_qwen_config(1), teacher_dim=8, num_source_layers=1, arm="D")
    c_names = {name for name, parameter in arm_c.named_parameters() if parameter.requires_grad}
    d_names = {name for name, parameter in arm_d.named_parameters() if parameter.requires_grad}
    assert all(
        name.startswith(("patch_projection.", "distill_projection."))
        or ".mlp_visual." in name
        or ".norm_visual." in name
        for name in c_names
    )
    assert all(
        name.startswith(("patch_projection.", "distill_projection.")) or ".mlp_visual." in name
        for name in d_names
    )
    assert any("input_layernorm.norm_visual" in name for name in c_names)
    assert not any("input_layernorm.norm_visual" in name for name in d_names)
    assert not arm_c.model.norm.weight.requires_grad
    assert not arm_d.model.norm.weight.requires_grad
    assert not arm_c.model.layers[0].self_attn.q_proj.weight.requires_grad
    assert not arm_d.model.layers[0].input_layernorm.weight.requires_grad
    assert not torch.equal(
        arm_c.model.layers[0].mlp.mlp_visual.gate_proj.weight,
        arm_c.model.layers[0].mlp.gate_proj.weight,
    )
    assert any(".mlp.mlp_visual." in key for key in arm_c.state_dict())
    assert any(".input_layernorm.norm_visual." in key for key in arm_c.state_dict())
    assert not any(".visual_mlp." in key for key in arm_c.state_dict())

    class Scale(nn.Module):
        def __init__(self, value: float) -> None:
            super().__init__()
            self.value = value

        def forward(self, hidden):
            return hidden * self.value

    hidden = torch.ones(1, 3, 2)
    routed = arm_c._route_tokenwise(
        Scale(2), Scale(5), hidden, torch.tensor([[False, True, False]])
    )
    assert torch.equal(routed[0, :, 0], torch.tensor([2.0, 5.0, 2.0]))


def test_legacy_arm_c_checkpoint_keys_load_into_canonical_modules() -> None:
    source = VisionDistillStudent(_qwen_config(1), teacher_dim=8, num_source_layers=1, arm="C")
    legacy = {}
    for key, value in source.state_dict().items():
        key = key.replace(".mlp.mlp_visual.", ".visual_mlp.")
        key = key.replace(".input_layernorm.norm_visual.", ".visual_input_layernorm.")
        key = key.replace(
            ".post_attention_layernorm.norm_visual.", ".visual_post_attention_layernorm."
        )
        legacy[key] = value.clone()
    legacy.pop("model.rotary_emb.inv_freq")
    target = VisionDistillStudent(_qwen_config(1), teacher_dim=8, num_source_layers=1, arm="C")
    load_vision_distill_checkpoint(target, legacy)
    for key, value in source.state_dict().items():
        torch.testing.assert_close(target.state_dict()[key], value)


def test_teacher_is_chunked_before_student_autograd_graph(monkeypatch) -> None:
    events = []

    class FakeTeacher:
        def align_to(self, device, dtype) -> None:
            events.append(("align", device, dtype))

        def encode(self, images):
            events.append(("teacher", len(images)))
            return {"grid": torch.zeros(len(images), 14, 14, 16)}

    model = VisionDistillStudent(
        _qwen_config(1), teacher=FakeTeacher(), teacher_dim=16, num_source_layers=1
    ).eval()
    original_encode = model._encode

    def record_student(*args, **kwargs):
        events.append(("student", len(args[0])))
        return original_encode(*args, **kwargs)

    monkeypatch.setattr("vlm.models.vision_distill_student.TEACHER_MICROBATCH_SIZE", 2)
    monkeypatch.setattr(model, "_encode", record_student)
    output = model(
        torch.randn(3, 196, 768),
        teacher_images=torch.randn(3, 3, 224, 224),
    )
    assert output.hidden_states.shape == (3, 196, 16)
    assert [event[0] for event in events] == ["align", "teacher", "teacher", "student"]
    assert [event[1] for event in events[1:3]] == [2, 1]


@pytest.mark.parametrize("arm", ["C_COPY", "E"])
def test_shared_readout_deep_supervision_trains_copy_arms(arm) -> None:
    torch.manual_seed(0)
    model = VisionDistillStudent(
        _qwen_config(2),
        teacher_dim=8,
        num_source_layers=2,
        arm=arm,
        shared_readout_deep_supervision=True,
    )
    patches = torch.rand(2, 4, 768)
    mask = torch.tensor([[True, True, True, False], [True, True, True, True]])
    target = torch.randn(2, 4, 8)
    output = model(patches, teacher_targets=target, pixel_attention_mask=mask)
    assert torch.isfinite(output.loss)
    assert output.metrics["direction_count"].item() == 2 * int(mask.sum())
    output.loss.backward()
    trainable = [p for p in model.parameters() if p.requires_grad]
    assert trainable and all(p.grad is not None for p in trainable)


def test_isolated_stem_init_ignores_optional_objective_modules() -> None:
    def stem(isolated, **extra):
        torch.manual_seed(42)
        model = VisionDistillStudent(
            _qwen_config(1),
            teacher_dim=8,
            num_source_layers=1,
            isolated_stem_init=isolated,
            **extra,
        )
        state = [
            model.patch_projection.weight,
            model.patch_projection.bias,
            model.distill_projection.weight,
        ]
        return [t.detach().clone() for t in state], model.stem_init_differs_from_legacy

    legacy_final, flag = stem(False)
    assert not flag
    legacy_dune, _ = stem(False, stage1_projector="dune_tp")
    # The bug: an optional module changed the stem/head draw despite the seed.
    assert not torch.equal(legacy_final[0], legacy_dune[0])

    isolated_final, flag = stem(True)
    assert not flag
    isolated_dune, flag = stem(True, stage1_projector="dune_tp")
    assert flag
    for final, legacy, dune in zip(isolated_final, legacy_final, isolated_dune, strict=True):
        assert torch.equal(final, legacy)  # final-only arms are unchanged
        assert torch.equal(final, dune)  # optional modules no longer shift it
