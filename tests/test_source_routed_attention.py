"""Focused contracts for single-pass Balanced and query-routed native MoT."""

from typing import Any

import pytest
import torch
from transformers import DynamicCache
from transformers.models.qwen3 import modeling_qwen3 as M

from vlm.models.modeling_vlm import (
    init_separate_image_readers,
    init_source_routed_attention,
    init_visual_experts_from_text,
    install_separate_image_readers,
    install_source_routed_attention,
    install_visual_experts,
    is_visual_expert_param,
)
from vlm.models.xmodal_mask import build_image_encoder_mask

HIDDEN = 32


def _config(layers: int = 2) -> Any:
    config = M.Qwen3Config(
        hidden_size=HIDDEN,
        intermediate_size=64,
        num_hidden_layers=layers,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=8,
        vocab_size=64,
        max_position_embeddings=128,
    )
    config._attn_implementation = "sdpa_xmodal"
    config.visual_expert = True
    config.visual_expert_ffn = False
    config.visual_expert_norm = False
    config.visual_expert_attention = True
    config.visual_expert_role_separated_attention = False
    config.visual_expert_gate = False
    config.visual_expert_layers = None
    return config


def _build(
    mode: str,
    *,
    conditional_query_gate: bool = False,
    preserve_image_mass: bool = False,
    layers: int = 2,
) -> Any:
    torch.manual_seed(0)
    config = _config(layers)
    config.visual_expert_attention_shared_text_q = mode == "q_reallocation"
    if mode == "ffn_sources":
        config.visual_expert_attention = False
        config.visual_expert_ffn = True
        config.visual_expert_norm = True
    model = M.Qwen3Model(config)
    install_visual_experts(model, config)
    init_visual_experts_from_text(model)
    config.source_conditional_text_kv_image_read = mode == "text_kv"
    config.source_conditional_cross_layer_source = 1 if mode == "cross_layer" else 0
    config.source_conditional_shared_reader_o = mode == "shared_reader_o"
    config.source_conditional_content_only_image_read = mode == "content_sources"
    config.source_conditional_reuse_visual_o = mode in {"shared_visual_o", "reuse_qo", "o_scale"}
    config.source_conditional_reuse_visual_q = mode in {"reuse_q", "reuse_qo", "o_scale", "o_copy"}
    config.source_conditional_zero_output_scale = mode == "o_scale"
    config.source_conditional_o_init_from_visual = mode == "o_copy"
    config.source_conditional_image_q_rank = 4 if mode == "image_q" else 0
    config.source_conditional_image_q_full = mode == "q_reallocation"
    config.source_conditional_image_temperature = mode == "image_temperature"
    config.source_conditional_joint_mass = mode == "joint_sources"
    config.source_conditional_separate_sources = mode in {
        "joint_sources",
        "cross_layer",
        "shared_reader_o",
        "o_scale",
        "o_copy",
        "reuse_q",
        "reuse_qo",
        "text_kv",
        "q_reallocation",
        "ffn_sources",
        "separate_sources",
        "content_sources",
        "shared_visual_o",
        "image_q",
        "image_temperature",
    }
    if config.source_conditional_separate_sources:
        mode = "conditional_image_reader"
    config.source_routed_attention_mode = mode
    config.source_router_top_k = 2
    config.source_router_init_std = 1e-4
    config.source_conditional_query_gate = conditional_query_gate
    config.source_conditional_preserve_image_mass = preserve_image_mass
    install_source_routed_attention(model, config)
    init_source_routed_attention(model)
    return model


def _build_shared_kv_independent_o() -> Any:
    torch.manual_seed(0)
    config = _config()
    model = M.Qwen3Model(config)
    install_visual_experts(model, config)
    init_visual_experts_from_text(model)
    config.separate_image_reader = True
    config.separate_image_reader_reuse_native_projections = False
    config.separate_image_reader_reuse_native_kv = True
    config.separate_image_reader_reuse_native_o = False
    config.separate_image_reader_start_layer = 1
    config.separate_image_reader_end_layer = len(model.layers)
    config.cross_modal_value_adapter = False
    config.edge_read_adapter = False
    install_separate_image_readers(model, config)
    init_separate_image_readers(model)
    return model


def _set_masks(model: Any, image_mask: torch.Tensor | None) -> None:
    for module in model._visual_routed_modules:
        module._visual_mask = None if image_mask is None else image_mask.float()
    for attention in getattr(model, "_source_routed_attention_modules", []):
        attention._cross_modal_value_image_mask = image_mask


def _image_encoder_mask(image_mask: torch.Tensor) -> torch.Tensor:
    blocks = torch.where(
        image_mask.squeeze(-1),
        torch.zeros_like(image_mask.squeeze(-1), dtype=torch.long),
        torch.full_like(image_mask.squeeze(-1), -1, dtype=torch.long),
    )
    return build_image_encoder_mask(
        torch.ones_like(blocks, dtype=torch.bool), blocks, text_reads_image=True
    )


def test_balanced_mot_is_zero_init_and_receives_gradient() -> None:
    baseline = _build("none").eval()
    balanced = _build("balanced").eval()
    missing, unexpected = balanced.load_state_dict(baseline.state_dict(), strict=False)
    assert not unexpected
    assert len(missing) == len(balanced.layers)
    assert all(name.endswith("source_balance") for name in missing)
    init_source_routed_attention(balanced)

    image_mask = torch.zeros(1, 6, 1, dtype=torch.bool)
    image_mask[:, :2] = True
    attention_mask = _image_encoder_mask(image_mask)
    inputs = torch.randn(1, 6, HIDDEN)
    _set_masks(baseline, image_mask)
    _set_masks(balanced, image_mask)
    with torch.inference_mode():
        expected = baseline(
            inputs_embeds=inputs, attention_mask=attention_mask, use_cache=False
        ).last_hidden_state
        initial = balanced(
            inputs_embeds=inputs, attention_mask=attention_mask, use_cache=False
        ).last_hidden_state
    torch.testing.assert_close(initial, expected, rtol=2e-5, atol=2e-5)

    balanced.train()
    balanced(
        inputs_embeds=inputs, attention_mask=attention_mask, use_cache=False
    ).last_hidden_state[:, 2:].square().mean().backward()
    gradients = [layer.self_attn.source_balance.grad for layer in balanced.layers]
    assert all(gradient is not None for gradient in gradients)
    assert all(torch.count_nonzero(gradient) > 0 for gradient in gradients)
    assert all(
        is_visual_expert_param(name)
        for name, _ in balanced.named_parameters()
        if "source_balance" in name
    )


@pytest.mark.parametrize(
    "mode",
    [
        "balanced",
        "image_bias",
        "query_router",
        "multimodal_text_o",
        "o_scale",
        "o_copy",
        "reuse_q",
        "reuse_qo",
        "conditional_image_reader",
        "text_kv",
        "ffn_sources",
        "q_reallocation",
        "separate_sources",
        "joint_sources",
        "content_sources",
        "shared_visual_o",
        "image_q",
        "image_temperature",
    ],
)
def test_source_routing_state_roundtrip_and_cached_decode(mode: str) -> None:
    model = _build(mode).eval()
    clone = _build(mode).eval()
    clone.load_state_dict(model.state_dict())
    if mode in {"balanced", "image_bias"}:
        with torch.no_grad():
            for layer in model.layers:
                layer.self_attn.source_balance.normal_(mean=0.25, std=0.05)
        clone.load_state_dict(model.state_dict())
    elif mode == "multimodal_text_o":
        with torch.no_grad():
            for layer in model.layers:
                layer.self_attn.multimodal_text_o_proj.weight.add_(0.01)
        clone.load_state_dict(model.state_dict())
    elif mode in {
        "reuse_q",
        "text_kv",
        "conditional_image_reader",
        "q_reallocation",
        "ffn_sources",
        "separate_sources",
        "joint_sources",
        "content_sources",
        "image_q",
        "image_temperature",
    }:
        with torch.no_grad():
            for layer in model.layers:
                layer.self_attn.conditional_image_o_proj.weight.normal_(std=0.01)
                if mode == "image_q":
                    layer.self_attn.conditional_image_q_up.weight.normal_(std=0.1)
                if mode == "image_temperature":
                    layer.self_attn.conditional_image_log_temperature.normal_(std=0.4)
        clone.load_state_dict(model.state_dict())

    if mode == "o_scale":
        with torch.no_grad():
            for layer in model.layers:
                layer.self_attn.conditional_image_output_scale.fill_(0.37)
        clone.load_state_dict(model.state_dict())
    if mode in {"reuse_q", "reuse_qo", "o_scale", "o_copy"}:
        with torch.no_grad():
            for layer in model.layers:
                layer.self_attn.q_proj.proj_visual.weight.normal_(std=0.2)
        clone.load_state_dict(model.state_dict())
    sequence = torch.randn(1, 6, HIDDEN)
    full_image_mask = torch.zeros(1, 6, 1, dtype=torch.bool)
    full_image_mask[:, :2] = True
    full_attention_mask = _image_encoder_mask(full_image_mask)
    _set_masks(model, full_image_mask)
    _set_masks(clone, full_image_mask)
    with torch.inference_mode():
        full = model(
            inputs_embeds=sequence, attention_mask=full_attention_mask, use_cache=False
        ).last_hidden_state[:, -1]
        restored = clone(
            inputs_embeds=sequence, attention_mask=full_attention_mask, use_cache=False
        ).last_hidden_state[:, -1]
    torch.testing.assert_close(restored, full, rtol=0, atol=0)

    cache = DynamicCache(config=model.config)
    prefill_image_mask = full_image_mask[:, :5]
    _set_masks(model, prefill_image_mask)
    with torch.inference_mode():
        model(
            inputs_embeds=sequence[:, :5],
            attention_mask=_image_encoder_mask(prefill_image_mask),
            past_key_values=cache,
            use_cache=True,
        )
    _set_masks(model, None)
    with torch.inference_mode():
        cached = model(
            inputs_embeds=sequence[:, 5:], past_key_values=cache, use_cache=True
        ).last_hidden_state[:, -1]
    torch.testing.assert_close(cached, full, rtol=3e-5, atol=3e-5)


def test_query_router_has_exact_capacity_and_differentiable_gate() -> None:
    model = _build("query_router")
    router_parameters = [
        parameter for name, parameter in model.named_parameters() if ".source_router." in name
    ]
    assert sum(parameter.numel() for parameter in router_parameters) == 2 * (HIDDEN * 4 + 4)
    assert all(
        is_visual_expert_param(name)
        for name, _ in model.named_parameters()
        if ".source_router." in name
    )

    image_mask = torch.zeros(2, 7, 1, dtype=torch.bool)
    image_mask[:, :3] = True
    _set_masks(model, image_mask)
    output = model(
        inputs_embeds=torch.randn(2, 7, HIDDEN),
        attention_mask=_image_encoder_mask(image_mask),
        use_cache=False,
    ).last_hidden_state
    output[:, 3:].square().mean().backward()
    assert all(parameter.grad is not None for parameter in router_parameters)
    assert all(torch.count_nonzero(parameter.grad) > 0 for parameter in router_parameters)
    for layer in model.layers:
        usage = layer.self_attn._source_router_last_usage
        assert usage.shape == (4,)
        torch.testing.assert_close(usage.sum(), torch.tensor(2.0), rtol=0, atol=1e-6)
        assert torch.isfinite(layer.self_attn._source_router_last_entropy)


def test_multimodal_text_o_exact_init_and_text_only_route() -> None:
    baseline = _build("none").eval()
    model = _build("multimodal_text_o").eval()
    missing, unexpected = model.load_state_dict(baseline.state_dict(), strict=False)
    assert not unexpected
    assert len(missing) == len(model.layers)
    assert all(name.endswith("multimodal_text_o_proj.weight") for name in missing)
    init_source_routed_attention(model)

    image_mask = torch.zeros(1, 6, 1, dtype=torch.bool)
    image_mask[:, :2] = True
    inputs = torch.randn(1, 6, HIDDEN)
    _set_masks(baseline, image_mask)
    _set_masks(model, image_mask)
    with torch.inference_mode():
        expected = baseline(
            inputs_embeds=inputs,
            attention_mask=_image_encoder_mask(image_mask),
            use_cache=False,
        ).last_hidden_state
        initial = model(
            inputs_embeds=inputs,
            attention_mask=_image_encoder_mask(image_mask),
            use_cache=False,
        ).last_hidden_state
    torch.testing.assert_close(initial, expected, rtol=0, atol=0)

    with torch.no_grad():
        for layer in model.layers:
            layer.self_attn.multimodal_text_o_proj.weight.add_(0.05)
    _set_masks(model, image_mask)
    with torch.inference_mode():
        changed = model(
            inputs_embeds=inputs,
            attention_mask=_image_encoder_mask(image_mask),
            use_cache=False,
        ).last_hidden_state
    assert torch.count_nonzero(changed[:, 2:] - initial[:, 2:]) > 0
    torch.testing.assert_close(changed[:, :2], initial[:, :2], rtol=0, atol=0)

    no_image = torch.zeros_like(image_mask)
    _set_masks(baseline, no_image)
    _set_masks(model, no_image)
    with torch.inference_mode():
        expected_text = baseline(inputs_embeds=inputs, use_cache=False).last_hidden_state
        actual_text = model(inputs_embeds=inputs, use_cache=False).last_hidden_state
    torch.testing.assert_close(actual_text, expected_text, rtol=0, atol=0)


def test_conditional_reader_matches_second_image_only_softmax() -> None:
    reference = _build_shared_kv_independent_o().eval()
    model = _build("conditional_image_reader").eval()
    model.load_state_dict(
        {
            key: value
            for key, value in reference.state_dict().items()
            if "image_reader_o_proj" not in key
        },
        strict=False,
    )
    init_source_routed_attention(model)
    torch.manual_seed(7)
    with torch.no_grad():
        for reference_layer, layer in zip(reference.layers, model.layers, strict=True):
            weight = torch.randn_like(layer.self_attn.conditional_image_o_proj.weight) * 0.01
            layer.self_attn.conditional_image_o_proj.weight.copy_(weight)
            reference_layer.self_attn.image_reader_o_proj.weight.copy_(weight)

    image_mask = torch.zeros(2, 7, 1, dtype=torch.bool)
    image_mask[:, :3] = True
    inputs = torch.randn(2, 7, HIDDEN)
    for attention in reference._separate_image_reader_modules:
        attention._cross_modal_value_image_mask = image_mask
    _set_masks(model, image_mask)
    mask = _image_encoder_mask(image_mask)
    with torch.inference_mode():
        expected = reference(
            inputs_embeds=inputs, attention_mask=mask, use_cache=False
        ).last_hidden_state
        actual = model(inputs_embeds=inputs, attention_mask=mask, use_cache=False).last_hidden_state
    torch.testing.assert_close(actual, expected, rtol=2e-4, atol=2e-4)


def test_mass_preserving_reader_keeps_native_qk_image_mass() -> None:
    normalized = _build("conditional_image_reader").eval()
    preserved = _build("conditional_image_reader", preserve_image_mass=True).eval()
    preserved.load_state_dict(normalized.state_dict())

    captures: dict[str, torch.Tensor] = {}

    def capture(name: str):
        def hook(_module, inputs):
            captures[name] = inputs[0].detach()

        return hook

    handles = [
        normalized.layers[0].self_attn.conditional_image_o_proj.register_forward_pre_hook(
            capture("normalized")
        ),
        preserved.layers[0].self_attn.conditional_image_o_proj.register_forward_pre_hook(
            capture("preserved")
        ),
    ]
    try:
        image_mask = torch.zeros(1, 7, 1, dtype=torch.bool)
        image_mask[:, :3] = True
        inputs = torch.randn(1, 7, HIDDEN)
        mask = _image_encoder_mask(image_mask)
        _set_masks(normalized, image_mask)
        _set_masks(preserved, image_mask)
        with torch.no_grad():
            normalized_output = normalized(
                inputs_embeds=inputs, attention_mask=mask, use_cache=False
            ).last_hidden_state
            preserved_output = preserved(
                inputs_embeds=inputs, attention_mask=mask, use_cache=False
            ).last_hidden_state
    finally:
        for handle in handles:
            handle.remove()

    normalized_message = captures["normalized"].view(1, 7, 4, 8)
    preserved_message = captures["preserved"].view(1, 7, 4, 8)
    query = (
        normalized.layers[0]
        .self_attn.q_norm(normalized.layers[0].self_attn.q_proj(inputs).view(1, 7, 4, 8))
        .transpose(1, 2)
    )
    key = (
        normalized.layers[0]
        .self_attn.k_norm(normalized.layers[0].self_attn.k_proj(inputs).view(1, 7, 2, 8))
        .transpose(1, 2)
    )
    cos, sin = normalized.rotary_emb(inputs, torch.arange(7).unsqueeze(0))
    query, key = M.apply_rotary_pos_emb(query, key, cos, sin)
    key = torch.repeat_interleave(key, 2, dim=1)
    logits = torch.matmul(query, key.transpose(-2, -1)) * normalized.layers[0].self_attn.scaling
    logits = logits.masked_fill(~mask, torch.finfo(logits.dtype).min)
    attention = logits.softmax(dim=-1)
    image_mass = attention[..., :3].sum(dim=-1).transpose(1, 2).unsqueeze(-1)
    torch.testing.assert_close(
        preserved_message[:, 3:],
        normalized_message[:, 3:] * image_mass[:, 3:],
        rtol=2e-5,
        atol=2e-5,
    )
    # Both fresh readers are zero-init, so preserving image mass changes no
    # baseline behavior before caption training.
    torch.testing.assert_close(preserved_output, normalized_output, rtol=2e-5, atol=2e-5)

    with torch.no_grad():
        for layer in preserved.layers:
            layer.self_attn.conditional_image_o_proj.weight.normal_(std=0.01)
    _set_masks(preserved, image_mask)
    with torch.inference_mode():
        full = preserved(
            inputs_embeds=inputs, attention_mask=mask, use_cache=False
        ).last_hidden_state[:, -1]
    cache = DynamicCache(config=preserved.config)
    prefill_image_mask = image_mask[:, :6]
    _set_masks(preserved, prefill_image_mask)
    with torch.inference_mode():
        preserved(
            inputs_embeds=inputs[:, :6],
            attention_mask=_image_encoder_mask(prefill_image_mask),
            past_key_values=cache,
            use_cache=True,
        )
    _set_masks(preserved, None)
    with torch.inference_mode():
        cached = preserved(
            inputs_embeds=inputs[:, 6:], past_key_values=cache, use_cache=True
        ).last_hidden_state[:, -1]
    torch.testing.assert_close(cached, full, rtol=3e-5, atol=3e-5)


def test_conditional_query_gate_is_identity_initialized_and_receives_gradient() -> None:
    baseline = _build("conditional_image_reader").eval()
    model = _build("conditional_image_reader", conditional_query_gate=True).eval()
    missing, unexpected = model.load_state_dict(baseline.state_dict(), strict=False)
    assert not unexpected
    assert len(missing) == 2 * len(model.layers)
    assert all("conditional_image_gate" in name for name in missing)
    init_source_routed_attention(model)

    gate_parameters = [
        parameter
        for name, parameter in model.named_parameters()
        if ".conditional_image_gate." in name
    ]
    assert sum(parameter.numel() for parameter in gate_parameters) == 2 * (HIDDEN * 4 + 4)
    assert all(
        is_visual_expert_param(name)
        for name, _ in model.named_parameters()
        if ".conditional_image_gate." in name
    )
    assert all(torch.count_nonzero(parameter) == 0 for parameter in gate_parameters)

    image_mask = torch.zeros(2, 7, 1, dtype=torch.bool)
    image_mask[:, :3] = True
    inputs = torch.randn(2, 7, HIDDEN)
    mask = _image_encoder_mask(image_mask)
    _set_masks(baseline, image_mask)
    _set_masks(model, image_mask)
    with torch.inference_mode():
        expected = baseline(
            inputs_embeds=inputs, attention_mask=mask, use_cache=False
        ).last_hidden_state
        initial = model(
            inputs_embeds=inputs, attention_mask=mask, use_cache=False
        ).last_hidden_state
    torch.testing.assert_close(initial, expected, rtol=0, atol=0)

    # The reader O is intentionally zero at caption initialization, so the gate
    # has no first-update gradient. Once O carries a nonzero image residual (as it
    # does after the first optimizer step), CE trains every dense gate directly.
    with torch.no_grad():
        for layer in model.layers:
            layer.self_attn.conditional_image_o_proj.weight.normal_(std=0.01)
    model.train()
    _set_masks(model, image_mask)
    model(inputs_embeds=inputs, attention_mask=mask, use_cache=False).last_hidden_state[
        :, 3:
    ].square().mean().backward()
    assert all(parameter.grad is not None for parameter in gate_parameters)
    assert all(torch.count_nonzero(parameter.grad) > 0 for parameter in gate_parameters)
    for layer in model.layers:
        gate_mean = layer.self_attn._conditional_image_gate_last_mean
        torch.testing.assert_close(gate_mean, torch.tensor(1.0), rtol=0, atol=0)


@pytest.mark.parametrize(
    ("mode", "parameter_name"),
    [
        ("multimodal_text_o", "multimodal_text_o_proj.weight"),
        ("conditional_image_reader", "conditional_image_o_proj.weight"),
        ("ffn_sources", "conditional_image_o_proj.weight"),
        ("separate_sources", "conditional_image_o_proj.weight"),
        ("content_sources", "conditional_image_o_proj.weight"),
    ],
)
def test_single_pass_output_reader_capacity_and_gradient(mode: str, parameter_name: str) -> None:
    model = _build(mode)
    parameters = [
        parameter for name, parameter in model.named_parameters() if parameter_name in name
    ]
    assert sum(parameter.numel() for parameter in parameters) == 2 * HIDDEN * HIDDEN
    assert all(
        is_visual_expert_param(name)
        for name, _ in model.named_parameters()
        if parameter_name in name
    )
    image_mask = torch.zeros(2, 7, 1, dtype=torch.bool)
    image_mask[:, :3] = True
    _set_masks(model, image_mask)
    output = model(
        inputs_embeds=torch.randn(2, 7, HIDDEN),
        attention_mask=_image_encoder_mask(image_mask),
        use_cache=False,
    ).last_hidden_state
    output[:, 3:].square().mean().backward()
    assert all(parameter.grad is not None for parameter in parameters)
    assert all(torch.count_nonzero(parameter.grad) > 0 for parameter in parameters)


@pytest.mark.parametrize("mode", ["text_kv", "separate_sources", "content_sources", "ffn_sources"])
def test_separated_sources_masks_and_no_image_leak(monkeypatch, mode) -> None:
    model = _build(mode).eval()
    image = torch.zeros(2, 7, 1, dtype=torch.bool)
    image[0, :3] = True  # Second sample deliberately has no image.
    mask = _image_encoder_mask(image)
    mask[..., -1] = False  # Padding key must remain inaccessible in both routes.
    inputs = torch.randn(2, 7, HIDDEN)
    _set_masks(model, image)
    calls = []
    sdpa = torch.nn.functional.scaled_dot_product_attention

    def capture(q, k, v, **kwargs):
        calls.append(kwargs["attn_mask"].clone())
        assert q.shape[-1] == k.shape[-1] == v.shape[-1]
        return sdpa(q, k, v, **kwargs)

    monkeypatch.setattr(torch.nn.functional, "scaled_dot_product_attention", capture)
    with torch.no_grad():
        initial = model(
            inputs_embeds=inputs, attention_mask=mask, use_cache=False
        ).last_hidden_state
        changed_inputs = inputs.clone()
        changed_inputs[0, :3] = torch.randn_like(changed_inputs[0, :3]) * 4
        changed = model(
            inputs_embeds=changed_inputs, attention_mask=mask, use_cache=False
        ).last_hidden_state
    # Independent image O is zero initially: no remaining mixed visual path.
    torch.testing.assert_close(initial[:, 3:], changed[:, 3:], rtol=0, atol=0)
    assert torch.isfinite(initial).all()
    for text_mask, image_mask in zip(calls[::2], calls[1::2], strict=True):
        assert not text_mask[0, :, 3:, :3].any()
        assert not image_mask[..., 3:].any()
        assert not image_mask[1].any()
        assert not text_mask[..., -1].any()
        assert not image_mask[..., -1].any()
        assert text_mask[0, :, :3, :3].all()

    # Once the readout learns, image changes can reach text; image rows remain
    # isolated from caption changes through every layer.
    with torch.no_grad():
        for layer in model.layers:
            layer.self_attn.conditional_image_o_proj.weight.normal_(std=0.05)
        actual = model(inputs_embeds=inputs, attention_mask=mask, use_cache=False).last_hidden_state
        changed = model(
            inputs_embeds=changed_inputs, attention_mask=mask, use_cache=False
        ).last_hidden_state
        assert torch.count_nonzero(actual[0, 3:] - changed[0, 3:]) > 0
        changed_inputs = inputs.clone()
        changed_inputs[:, 3:] *= 4
        changed = model(
            inputs_embeds=changed_inputs, attention_mask=mask, use_cache=False
        ).last_hidden_state
    torch.testing.assert_close(actual[0, :3], changed[0, :3], rtol=0, atol=0)


@pytest.mark.parametrize(
    "mode",
    [
        "text_kv",
        "o_scale",
        "o_copy",
        "reuse_q",
        "reuse_qo",
        "separate_sources",
        "content_sources",
        "shared_visual_o",
        "image_q",
        "image_temperature",
    ],
)
def test_separated_sources_checkpoint_gradients(mode) -> None:
    regular = _build(mode).train()
    checkpointed = _build(mode).train()
    with torch.no_grad():
        for layer in regular.layers:
            if mode in {"shared_visual_o", "reuse_qo", "o_scale"}:
                layer.self_attn.o_proj.proj_visual.weight.normal_(std=0.02)
                if mode == "o_scale":
                    layer.self_attn.conditional_image_output_scale.fill_(0.37)
            else:
                layer.self_attn.conditional_image_o_proj.weight.normal_(std=0.02)
            if mode == "image_q":
                layer.self_attn.conditional_image_q_up.weight.normal_(std=0.1)
            if mode == "image_temperature":
                layer.self_attn.conditional_image_log_temperature.normal_(std=0.4)
    checkpointed.load_state_dict(regular.state_dict())
    checkpointed.gradient_checkpointing_enable(
        gradient_checkpointing_kwargs={"use_reentrant": False}
    )
    image = torch.zeros(1, 7, 1, dtype=torch.bool)
    image[:, :3] = True
    inputs = torch.randn(1, 7, HIDDEN)
    outputs = []
    for model in (regular, checkpointed):
        _set_masks(model, image)
        output = model(
            inputs_embeds=inputs.clone().requires_grad_(),
            attention_mask=_image_encoder_mask(image),
            use_cache=False,
        ).last_hidden_state
        output[:, 3:].square().mean().backward()
        outputs.append(output)
    torch.testing.assert_close(*outputs)
    for (_, left), (_, right) in zip(
        regular.named_parameters(), checkpointed.named_parameters(), strict=True
    ):
        if left.grad is not None:
            torch.testing.assert_close(left.grad, right.grad)


def test_content_read_position_invariance_and_single_cache() -> None:
    model = _build("content_sources").eval()
    ordinary = _build("separate_sources").eval()
    with torch.no_grad():
        for layer in model.layers:
            layer.self_attn.conditional_image_o_proj.weight.normal_(std=0.05)
    ordinary.load_state_dict(model.state_dict())
    image = torch.zeros(1, 7, 1, dtype=torch.bool)
    image[:, :3] = True
    inputs = torch.randn(1, 7, HIDDEN)
    positions = torch.tensor([[4, 8, 12, 20, 21, 22, 23]])
    shifted = positions.clone()
    shifted[:, 3:] += 100
    mask = _image_encoder_mask(image)
    outputs = []
    for candidate in (model, ordinary):
        _set_masks(candidate, image)
        with torch.no_grad():
            pair = [
                candidate.layers[0].self_attn(
                    hidden_states=inputs,
                    attention_mask=mask,
                    position_embeddings=candidate.rotary_emb(inputs, pos),
                )[0]
                for pos in (positions, shifted)
            ]
        outputs.append(pair)
    # Fixed hidden states, shifted caption offset: only the old cross-modal
    # positional term changes. Within-image outputs are unchanged by the mode.
    torch.testing.assert_close(outputs[0][0], outputs[0][1], rtol=2e-5, atol=2e-5)
    assert (outputs[1][0][:, 3:] - outputs[1][1][:, 3:]).abs().max() > 1e-4
    torch.testing.assert_close(outputs[0][0][:, :3], outputs[1][0][:, :3], rtol=0, atol=0)

    cache = DynamicCache(config=model.config)
    attention = model.layers[0].self_attn
    _set_masks(model, image)
    with torch.no_grad():
        raw = attention.k_norm(attention.k_proj(inputs).view(1, 7, -1, 8)).transpose(1, 2)
        cos, sin = model.rotary_emb(inputs, positions)
        _, rotated = M.apply_rotary_pos_emb(raw, raw, cos, sin)
        attention(
            hidden_states=inputs,
            attention_mask=mask,
            position_embeddings=(cos, sin),
            past_key_values=cache,
        )
    cached = cache.layers[0].keys
    assert cached.shape == raw.shape
    torch.testing.assert_close(cached[:, :, :3], raw[:, :, :3])
    torch.testing.assert_close(cached[:, :, 3:], rotated[:, :, 3:])


def test_shared_visual_o_preserves_weights_and_sums_both_path_gradients() -> None:
    shared = _build("shared_visual_o")
    baseline = _build("none")
    assert shared.state_dict().keys() == baseline.state_dict().keys()
    assert sum(p.numel() for p in shared.parameters()) == sum(
        p.numel() for p in baseline.parameters()
    )
    assert all(not hasattr(layer.self_attn, "conditional_image_o_proj") for layer in shared.layers)
    with torch.no_grad():
        for layer in shared.layers:
            layer.self_attn.o_proj.proj_visual.weight.normal_(std=0.05)
    before = {k: v.clone() for k, v in shared.state_dict().items()}
    init_source_routed_attention(shared)
    for key, value in shared.state_dict().items():
        torch.testing.assert_close(value, before[key], rtol=0, atol=0)

    independent = _build("separate_sources")
    independent.load_state_dict(shared.state_dict(), strict=False)
    with torch.no_grad():
        for layer in independent.layers:
            layer.self_attn.conditional_image_o_proj.weight.copy_(
                layer.self_attn.o_proj.proj_visual.weight
            )
    image = torch.zeros(1, 7, 1, dtype=torch.bool)
    image[:, :3] = True
    inputs = torch.randn(1, 7, HIDDEN)
    outputs = []
    for model in (shared, independent):
        _set_masks(model, image)
        output = model(
            inputs_embeds=inputs, attention_mask=_image_encoder_mask(image), use_cache=False
        ).last_hidden_state
        # Include both image construction and caption reading in the objective.
        output[..., 0].sum().backward()
        outputs.append(output)
    torch.testing.assert_close(*outputs)
    for tied, split in zip(shared.layers, independent.layers, strict=True):
        visual_grad = split.self_attn.o_proj.proj_visual.weight.grad
        reader_grad = split.self_attn.conditional_image_o_proj.weight.grad
        assert torch.count_nonzero(visual_grad) > 0
        assert torch.count_nonzero(reader_grad) > 0
        torch.testing.assert_close(
            tied.self_attn.o_proj.proj_visual.weight.grad,
            visual_grad + reader_grad,
            rtol=2e-4,
            atol=2e-6,
        )


@pytest.mark.parametrize("mode", ["image_q", "image_temperature"])
def test_image_query_controls_identity_gradients_and_visual_invariance(mode):
    baseline = _build("separate_sources").eval()
    model = _build(mode).eval()
    with torch.no_grad():
        for layer in baseline.layers:
            layer.self_attn.conditional_image_o_proj.weight.normal_(std=0.1)
    missing, unexpected = model.load_state_dict(baseline.state_dict(), strict=False)
    assert not unexpected and missing
    assert all(is_visual_expert_param(name) for name in missing)
    image = torch.zeros(1, 7, 1, dtype=torch.bool)
    image[:, :3] = True
    inputs = torch.randn(1, 7, HIDDEN)

    def run(m):
        _set_masks(m, image)
        return m(
            inputs_embeds=inputs, attention_mask=_image_encoder_mask(image), use_cache=False
        ).last_hidden_state

    expected = run(baseline).detach()
    initial = run(model)
    torch.testing.assert_close(initial, expected, rtol=0, atol=0)
    initial[:, 3:, 0].sum().backward()
    for layer in model.layers:
        a = layer.self_attn
        p = (
            a.conditional_image_q_up.weight
            if mode == "image_q"
            else a.conditional_image_log_temperature
        )
        assert p.grad is not None and p.grad.abs().sum() > 0
        with torch.no_grad():
            p.normal_(std=0.4)
    model.zero_grad()
    changed = run(model)
    torch.testing.assert_close(changed[:, :3], expected[:, :3], rtol=0, atol=0)
    assert (changed[:, 3:] - expected[:, 3:]).abs().max() > 1e-4
    changed[:, 3:, 0].sum().backward()
    if mode == "image_q":
        assert all(
            layer.self_attn.conditional_image_q_down.weight.grad.abs().sum() > 0
            for layer in model.layers
        )


def test_text_kv_reader_preserves_writer_without_new_parameters() -> None:
    baseline = _build("separate_sources").eval()
    model = _build("text_kv").eval()
    with torch.no_grad():
        for layer in baseline.layers:
            layer.self_attn.k_proj.proj_visual.weight.normal_(std=0.2)
            layer.self_attn.v_proj.proj_visual.weight.normal_(std=0.2)
            layer.self_attn.conditional_image_o_proj.weight.normal_(std=0.1)
    model.load_state_dict(baseline.state_dict(), strict=True)
    assert sum(p.numel() for p in model.parameters()) == sum(
        p.numel() for p in baseline.parameters()
    )
    image = torch.zeros(1, 6, 1, dtype=torch.bool)
    image[:, :3] = True
    inputs = torch.randn(1, 6, HIDDEN)
    results = []
    for net in (baseline, model):
        _set_masks(net, image)
        results.append(
            net(
                inputs_embeds=inputs, attention_mask=_image_encoder_mask(image), use_cache=False
            ).last_hidden_state
        )
    torch.testing.assert_close(results[0][:, :3], results[1][:, :3], rtol=0, atol=0)
    assert (results[0][:, 3:] - results[1][:, 3:]).abs().max() > 1e-4
    cache = DynamicCache(config=model.config)
    _set_masks(model, image[:, :5])
    model(
        inputs_embeds=inputs[:, :5],
        attention_mask=_image_encoder_mask(image[:, :5]),
        past_key_values=cache,
        use_cache=True,
    )
    _set_masks(model, None)
    decoded = model(
        inputs_embeds=inputs[:, 5:], past_key_values=cache, use_cache=True
    ).last_hidden_state
    torch.testing.assert_close(decoded, results[1][:, 5:], rtol=3e-5, atol=3e-5)


@pytest.mark.parametrize(
    "mode,reference", [("reuse_q", "separate_sources"), ("reuse_qo", "shared_visual_o")]
)
def test_reused_visual_q_changes_reading_not_construction(mode, reference) -> None:
    model, baseline = _build(mode), _build(reference)
    with torch.no_grad():
        for layer in model.layers:
            layer.self_attn.q_proj.proj_visual.weight.normal_(std=0.2)
            if mode == "reuse_q":
                layer.self_attn.conditional_image_o_proj.weight.normal_(std=0.1)
    baseline.load_state_dict(model.state_dict(), strict=True)
    assert sum(p.numel() for p in model.parameters()) == sum(
        p.numel() for p in baseline.parameters()
    )
    assert not any("conditional_image_q" in name for name, _ in model.named_parameters())
    assert hasattr(model.layers[0].self_attn, "conditional_image_o_proj") == (mode == "reuse_q")
    image = torch.zeros(2, 6, 1, dtype=torch.bool)
    image[0, :3] = True
    inputs = torch.randn(2, 6, HIDDEN)
    outputs = []
    for net in (model, baseline):
        _set_masks(net, image)
        outputs.append(
            net(
                inputs_embeds=inputs, attention_mask=_image_encoder_mask(image), use_cache=False
            ).last_hidden_state
        )
    torch.testing.assert_close(outputs[0][0, :3], outputs[1][0, :3], atol=0, rtol=0)
    torch.testing.assert_close(outputs[0][1], outputs[1][1], atol=0, rtol=0)
    assert (outputs[0][0, 3:] - outputs[1][0, 3:]).abs().max() > 1e-4
    outputs[0][0, 3:, 0].sum().backward()
    assert all(
        layer.self_attn.q_proj.proj_visual.weight.grad.abs().sum() > 0 for layer in model.layers
    )


def test_o_initialization_controls_preserve_the_intended_starting_functions():
    zero, scaled, shared, copied = [
        _build(mode) for mode in ("reuse_q", "o_scale", "reuse_qo", "o_copy")
    ]
    image = torch.zeros(2, 6, 1, dtype=torch.bool)
    image[0, :3] = True
    inputs = torch.randn(2, 6, HIDDEN)

    def run(model):
        _set_masks(model, image)
        return model(
            inputs_embeds=inputs, attention_mask=_image_encoder_mask(image), use_cache=False
        ).last_hidden_state

    torch.testing.assert_close(run(zero), run(scaled), rtol=0, atol=0)
    torch.testing.assert_close(run(shared), run(copied), rtol=0, atol=0)
    assert (
        sum(p.numel() for p in scaled.parameters())
        == sum(p.numel() for p in shared.parameters()) + 2
    )
    for layer in copied.layers:
        a = layer.self_attn
        assert (
            a.conditional_image_o_proj.weight.data_ptr() != a.o_proj.proj_visual.weight.data_ptr()
        )
        torch.testing.assert_close(a.conditional_image_o_proj.weight, a.o_proj.proj_visual.weight)
    run(scaled)[0, 3:, 0].sum().backward()
    for name, p in scaled.named_parameters():
        if "conditional_image_output_scale" in name:
            assert is_visual_expert_param(name) and p.grad is not None and p.grad.abs() > 0
    with torch.no_grad():
        for layer in scaled.layers:
            layer.self_attn.conditional_image_output_scale.fill_(1)
    torch.testing.assert_close(run(scaled), run(shared), rtol=0, atol=0)
    # Fresh initialization must copy the current (e.g. transplanted) visual O,
    # never a stale text O or an alias. Loading trained checkpoints skips init.
    with torch.no_grad():
        copied.layers[0].self_attn.o_proj.proj_visual.weight.fill_(0.123)
    init_source_routed_attention(copied)
    torch.testing.assert_close(
        copied.layers[0].self_attn.conditional_image_o_proj.weight,
        copied.layers[0].self_attn.o_proj.proj_visual.weight,
    )


@pytest.mark.parametrize("mode", ["cross_layer", "shared_reader_o"])
def test_reader_architecture_writer_cache_and_reload(mode: str, tmp_path: Any) -> None:
    from safetensors.torch import load_file, save_file

    baseline = _build("separate_sources", layers=3).eval()
    model = _build(mode, layers=3).eval()
    with torch.no_grad():
        for layer in baseline.layers:
            layer.self_attn.conditional_image_o_proj.weight.normal_(std=0.15)
        if mode == "shared_reader_o":
            for layer in baseline.layers[1:]:
                layer.self_attn.conditional_image_o_proj.weight.copy_(
                    baseline.layers[0].self_attn.conditional_image_o_proj.weight
                )
    state = baseline.state_dict()
    if mode == "shared_reader_o":
        state = {
            k: v
            for k, v in state.items()
            if not ("conditional_image_o_proj" in k and not k.startswith("layers.0."))
        }
    model.load_state_dict(state, strict=True)
    image = torch.zeros(1, 7, 1, dtype=torch.bool)
    image[:, 1:4] = True
    inputs = torch.randn(1, 7, HIDDEN)

    def run(net: Any, x: torch.Tensor) -> torch.Tensor:
        _set_masks(net, image)
        return net(
            inputs_embeds=x, attention_mask=_image_encoder_mask(image), use_cache=False
        ).last_hidden_state

    expected, actual = run(baseline, inputs), run(model, inputs)
    torch.testing.assert_close(expected[:, 1:4], actual[:, 1:4], rtol=0, atol=0)
    if mode == "cross_layer":
        assert (expected[:, 4:] - actual[:, 4:]).abs().max() > 1e-4
        source = model.layers[2].self_attn._source_cross_layer_state[0]
        source.retain_grad()
        actual[:, 4:, 0].sum().backward()
        assert source.grad[:, 1:4].abs().sum() > 0
    else:
        torch.testing.assert_close(expected, actual, rtol=0, atol=0)
        owner = model.layers[0].self_attn.conditional_image_o_proj
        assert all(
            layer.self_attn._source_shared_reader_o[0] is owner for layer in model.layers[1:]
        )
        assert sum("conditional_image_o_proj" in k for k in model.state_dict()) == 1
        expected[:, 4:, 0].sum().backward()
        actual[:, 4:, 0].sum().backward()
        torch.testing.assert_close(
            owner.weight.grad,
            sum(layer.self_attn.conditional_image_o_proj.weight.grad for layer in baseline.layers),
            rtol=1e-5,
            atol=1e-5,
        )
    # Two independent images on one instance: no stale source or prefix cache.
    for offset in (0.0, 0.7):
        x = inputs + offset
        expected = run(model, x)
        cache = DynamicCache(config=model.config)
        _set_masks(model, image[:, :6])
        model(
            inputs_embeds=x[:, :6],
            attention_mask=_image_encoder_mask(image[:, :6]),
            past_key_values=cache,
            use_cache=True,
        )
        _set_masks(model, None)
        decoded = model(
            inputs_embeds=x[:, 6:], past_key_values=cache, use_cache=True
        ).last_hidden_state
        torch.testing.assert_close(decoded, expected[:, 6:], rtol=2e-5, atol=2e-5)
    path = str(tmp_path / "model.safetensors")
    save_file(model.state_dict(), path)
    restored = _build(mode, layers=3).eval()
    restored.load_state_dict(load_file(path), strict=True)
    torch.testing.assert_close(run(restored, inputs), run(model, inputs), rtol=0, atol=0)


def test_cross_layer_rejects_checkpoint_replay() -> None:
    model = _build("cross_layer", layers=3).train()
    model.gradient_checkpointing = True
    with pytest.raises(ValueError, match="checkpoint replay"):
        model(inputs_embeds=torch.randn(1, 4, HIDDEN), use_cache=False)
