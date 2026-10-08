"""Budget and Stage1 gradient contracts for the two independent experiments."""

import torch
from test_source_routed_attention import HIDDEN, _build, _image_encoder_mask, _set_masks
from test_vision_distill_stage1 import _qwen_config

from vlm.models.vision_distill_student import VisionDistillStudent


def test_reallocated_full_q_has_same_total_budget_and_receives_gradient():
    baseline = _build("separate_sources")
    model = _build("q_reallocation")
    assert sum(p.numel() for p in model.parameters()) == sum(
        p.numel() for p in baseline.parameters()
    )
    for layer in model.layers:
        a = layer.self_attn
        assert not hasattr(a.q_proj, "proj_visual")
        assert torch.equal(a.q_proj.weight, a.conditional_image_q_proj.weight)
        assert a.q_proj.weight.data_ptr() != a.conditional_image_q_proj.weight.data_ptr()
        with torch.no_grad():
            a.conditional_image_o_proj.weight.normal_(std=0.02)
    mask = torch.zeros(1, 7, 1, dtype=torch.bool)
    mask[:, :3] = True
    _set_masks(model, mask)
    out = model(
        inputs_embeds=torch.randn(1, 7, HIDDEN),
        attention_mask=_image_encoder_mask(mask),
        use_cache=False,
    ).last_hidden_state
    out[:, 3:].square().sum().backward()
    assert all(
        layer.self_attn.conditional_image_q_proj.weight.grad.abs().sum() > 0
        for layer in model.layers
    )


def test_stage1_shared_q_only_trains_visual_kvo():
    model = VisionDistillStudent(
        _qwen_config(1),
        num_source_layers=1,
        arm="E",
        teacher_dim=8,
        visual_attention_shared_text_q=True,
    )
    a = model.model.layers[0].self_attn
    assert not hasattr(a.q_proj, "proj_visual") and not a.q_proj.weight.requires_grad
    output = model(
        torch.randn(1, 4, 768),
        mrope_coords=torch.tensor([[[0, 0, 0], [0, 0, 1], [0, 1, 0], [0, 1, 1]]]),
        teacher_targets=torch.randn(1, 4, 8),
    )
    output.loss.backward()
    assert a.q_proj.weight.grad is None
    for name in ("k_proj", "v_proj", "o_proj"):
        assert getattr(a, name).proj_visual.weight.grad is not None
