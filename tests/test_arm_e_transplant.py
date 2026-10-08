"""Focused contract test for strict-native Stage-1 Arm-E transplantation."""

from __future__ import annotations

import json
from types import SimpleNamespace

import pytest
import torch
from safetensors.torch import save_file
from torch import nn

from vlm.models.vision_distill_student import transplant_vision_distill_checkpoint


class _RoutedProjection(nn.Linear):
    def __init__(self) -> None:
        super().__init__(4, 4, bias=False)
        self.proj_visual = nn.Linear(4, 4, bias=False)


class _Attention(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.q_proj = _RoutedProjection()
        self.k_proj = _RoutedProjection()
        self.v_proj = _RoutedProjection()
        self.o_proj = _RoutedProjection()


class _Layer(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.self_attn = _Attention()
        self.mlp = nn.Linear(4, 4, bias=False)
        self.input_layernorm = nn.RMSNorm(4)
        self.post_attention_layernorm = nn.RMSNorm(4)


class _Backbone(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.layers = nn.ModuleList([_Layer()])
        self.norm = nn.RMSNorm(4)
        self.connector = nn.Module()
        self.connector.projection_layer = nn.Linear(768, 4)


class _VLM(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.model = _Backbone()
        self.config = SimpleNamespace(
            hidden_size=4,
            visual_expert=True,
            visual_expert_ffn=False,
            visual_expert_norm=False,
            visual_expert_attention=True,
            visual_expert_shared_down_projection=False,
            visual_expert_message_only=False,
            visual_expert_layers=None,
            visual_expert_lora=False,
            vision_distill_transplant_mrope_section=[1, 1, 0],
        )


@pytest.mark.parametrize("temperature", [False, True])
@pytest.mark.parametrize("output_scale", [False, True])
def test_arm_e_transplants_standard_routed_visual_qkvo(tmp_path, temperature, output_scale) -> None:
    model = _VLM()
    expected = {
        "patch_projection.weight": torch.randn(4, 768),
        "patch_projection.bias": torch.randn(4),
        "model.norm.weight": torch.randn(4),
        "distill_projection.weight": torch.randn(8, 4),
        "distill_projection.bias": torch.randn(8),
    }
    for name, tensor in model.model.layers[0].state_dict().items():
        expected[f"model.layers.0.{name}"] = torch.randn_like(tensor)
    save_file(expected, tmp_path / "model.safetensors")
    (tmp_path / "vision_distill_config.json").write_text(
        json.dumps(
            {
                "source": "tiny-qwen",
                "arm": "E",
                "num_source_layers": 1,
                "mrope_section": [1, 1, 0],
                "visual_expert_state_dict_schema": "canonical_vlm_v1",
            }
        )
    )

    if temperature:
        model.model.layers[0].self_attn.conditional_image_log_temperature = nn.Parameter(
            torch.tensor([0.3])
        )
    if output_scale:
        model.model.layers[0].self_attn.conditional_image_output_scale = nn.Parameter(
            torch.tensor(0.0)
        )
    provenance = transplant_vision_distill_checkpoint(
        model,
        tmp_path,
        num_layers=1,
        expected_source="tiny-qwen",
    )

    assert provenance["arm"] == "E"
    assert model.config.vision_distill_transplant_arm == "E"
    for name, tensor in model.model.layers[0].state_dict().items():
        if name.endswith("conditional_image_output_scale"):
            assert tensor.item() == 0.0
            continue
        if name.endswith("conditional_image_log_temperature"):
            torch.testing.assert_close(tensor, torch.tensor([0.3]))
            continue
        torch.testing.assert_close(tensor, expected[f"model.layers.0.{name}"])
    assert sum("proj_visual" in name for name, _ in model.named_parameters()) == 4
    assert not any(
        "mlp_visual" in name or "norm_visual" in name for name, _ in model.named_parameters()
    )


def test_arm_e_transplant_leaves_fresh_separate_reader_for_caption_init(tmp_path) -> None:
    model = _VLM()
    model.config.separate_image_reader = True
    attention = model.model.layers[0].self_attn
    attention.image_reader_norm = nn.RMSNorm(4)
    attention.image_reader_k_proj = nn.Linear(4, 4, bias=False)
    attention.image_reader_v_proj = nn.Linear(4, 4, bias=False)
    attention.image_reader_k_norm = nn.RMSNorm(4)
    attention.image_reader_o_proj = nn.Linear(4, 4, bias=False)
    reader_before = {
        name: tensor.clone()
        for name, tensor in attention.state_dict().items()
        if name.startswith("image_reader_")
    }
    expected = {
        "patch_projection.weight": torch.randn(4, 768),
        "patch_projection.bias": torch.randn(4),
        "model.norm.weight": torch.randn(4),
        "distill_projection.weight": torch.randn(8, 4),
        "distill_projection.bias": torch.randn(8),
    }
    for name, tensor in model.model.layers[0].state_dict().items():
        if ".image_reader_" not in name:
            expected[f"model.layers.0.{name}"] = torch.randn_like(tensor)
    save_file(expected, tmp_path / "model.safetensors")
    (tmp_path / "vision_distill_config.json").write_text(
        json.dumps(
            {
                "source": "tiny-qwen",
                "arm": "E",
                "num_source_layers": 1,
                "mrope_section": [1, 1, 0],
                "visual_expert_state_dict_schema": "canonical_vlm_v1",
            }
        )
    )

    transplant_vision_distill_checkpoint(
        model,
        tmp_path,
        num_layers=1,
        expected_source="tiny-qwen",
    )

    for name, tensor in attention.state_dict().items():
        if name.startswith("image_reader_"):
            torch.testing.assert_close(tensor, reader_before[name])
        else:
            torch.testing.assert_close(tensor, expected[f"model.layers.0.self_attn.{name}"])


@pytest.mark.parametrize(
    ("reader_name", "bias"),
    [
        ("multimodal_text_o_proj", False),
        ("conditional_image_o_proj", False),
        ("conditional_image_gate", True),
        ("conditional_image_q_down", False),
        ("conditional_image_q_up", False),
    ],
)
def test_arm_e_transplant_leaves_fresh_single_pass_reader_for_caption_init(
    tmp_path, reader_name: str, bias: bool
) -> None:
    model = _VLM()
    attention = model.model.layers[0].self_attn
    setattr(attention, reader_name, nn.Linear(4, 4, bias=bias))
    reader_before = {
        name: tensor.detach().clone()
        for name, tensor in getattr(attention, reader_name).state_dict().items()
    }
    expected = {
        "patch_projection.weight": torch.randn(4, 768),
        "patch_projection.bias": torch.randn(4),
        "model.norm.weight": torch.randn(4),
        "distill_projection.weight": torch.randn(8, 4),
        "distill_projection.bias": torch.randn(8),
    }
    for name, tensor in model.model.layers[0].state_dict().items():
        if not name.startswith(f"self_attn.{reader_name}."):
            expected[f"model.layers.0.{name}"] = torch.randn_like(tensor)
    save_file(expected, tmp_path / "model.safetensors")
    (tmp_path / "vision_distill_config.json").write_text(
        json.dumps(
            {
                "source": "tiny-qwen",
                "arm": "E",
                "num_source_layers": 1,
                "mrope_section": [1, 1, 0],
                "visual_expert_state_dict_schema": "canonical_vlm_v1",
            }
        )
    )

    transplant_vision_distill_checkpoint(
        model,
        tmp_path,
        num_layers=1,
        expected_source="tiny-qwen",
    )

    for name, tensor in getattr(attention, reader_name).state_dict().items():
        torch.testing.assert_close(tensor, reader_before[name])
    for name, tensor in attention.state_dict().items():
        if not name.startswith(f"{reader_name}."):
            torch.testing.assert_close(tensor, expected[f"model.layers.0.self_attn.{name}"])
