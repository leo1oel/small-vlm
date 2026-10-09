"""Tests for the vision-pathway routed LoRA (nepacap F1) + CapPa [MASK] parallel
decoding (nepacap F3, arXiv:2306.07915).

F1 is a parameter-efficient alternative to the full-untie MoT visual expert: for
IMAGE tokens the routed projection is ``W + (alpha/rank)*B(A(x))`` on the SHARED
frozen base weight; TEXT tokens use ``W`` unchanged. Routed at the SAME per-token
image mask as the MoT untie.

Three layers:
  * unit    — install/route/init on a tiny raw Qwen3 backbone (fast, no VLM):
              installs on the target sublayers, routes ONLY image tokens, the
              zero-B init is a step-0 identity, and the adapters classify as
              visual-expert params.
  * regress — a tiny CPU encoder-free VLM: ``generate()`` must APPLY the routed
              LoRA at inference. This locks in the nepacap fix — the routing mask
              (``_ve_gen_mask``) was built ONLY for ``visual_expert`` (MoT), so for
              ``visual_expert_lora`` the forward saw ``_visual_mask=None`` and
              ``_routed_lora_forward`` returned the FROZEN BASE LM (the LoRA was
              silently never applied at generation). ON vs OFF must differ; a
              byte-identical result means the bug is back.
  * cappa    — the parallel-caption 4D mask makes the caption region non-causal.
"""

from typing import Any

import pytest
import torch
import torch.nn as nn
from transformers import AutoConfig, AutoTokenizer, DynamicCache
from transformers.models.qwen3 import modeling_qwen3 as M

from vlm.models.modeling_vlm import (
    _cross_modal_logit_augmented_qkv,
    _cross_modal_logit_delta,
    fold_global_lora_fp32,
    init_cappa_mask_token,
    init_cross_modal_correction_adapters,
    init_cross_modal_logit_adapters,
    init_cross_modal_value_adapters,
    init_cross_modal_value_gates,
    init_edge_read_adapters,
    init_global_lora,
    init_separate_image_readers,
    init_text_query_lora,
    init_visual_lora,
    install_cross_modal_value_adapters,
    install_edge_read_adapters,
    install_global_lora,
    install_separate_image_readers,
    install_text_query_lora,
    install_visual_lora,
    is_visual_expert_param,
    load_edge_read_adapter_payload,
)
from vlm.models.xmodal_mask import build_cappa_parallel_mask, build_image_encoder_mask

BASE_LM = "Qwen/Qwen3-0.6B"
LORA_TARGETS = ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]

# ---------------------------------------------------------------------------
# unit layer: tiny raw Qwen3 backbone
# ---------------------------------------------------------------------------

HID = 32


def _tiny_qwen3_config() -> Any:
    return M.Qwen3Config(
        hidden_size=HID,
        intermediate_size=64,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=8,
        vocab_size=64,
        max_position_embeddings=128,
    )


def _build_tiny_lm(
    *,
    enabled: bool = True,
    rank: int = 4,
    alpha: int = 8,
    use_rslora: bool = False,
    condition_on_input: bool = False,
    targets: list[str] | None = None,
    layers: list[int] | None = None,
) -> Any:
    """A 2-layer Qwen3 backbone with the routed LoRA installed + init."""
    cfg = _tiny_qwen3_config()
    torch.manual_seed(0)
    model = M.Qwen3Model(cfg)
    cfg.visual_expert_lora = enabled
    cfg.visual_lora_rank = rank
    cfg.visual_lora_alpha = alpha
    cfg.visual_lora_use_rslora = use_rslora
    cfg.visual_lora_condition_on_input = condition_on_input
    cfg.visual_lora_targets = targets if targets is not None else LORA_TARGETS
    cfg.visual_lora_layers = layers
    install_visual_lora(model, cfg)
    init_visual_lora(model)
    return model


def _build_text_query_lora_lm(*, rank: int = 4, alpha: int = 4) -> Any:
    cfg = _tiny_qwen3_config()
    torch.manual_seed(0)
    model = M.Qwen3Model(cfg)
    cfg.text_query_lora = True
    cfg.text_query_lora_rank = rank
    cfg.text_query_lora_alpha = alpha
    install_text_query_lora(model, cfg)
    init_text_query_lora(model)
    return model


def _build_cross_modal_value_lm(
    *,
    rank: int = 4,
    alpha: int = 4,
    gated: bool = False,
    query_conditioned: bool = False,
    logit_adapter: bool = False,
    logit_headwise: bool = False,
    correction: bool = False,
) -> Any:
    cfg = _tiny_qwen3_config()
    torch.manual_seed(0)
    model = M.Qwen3Model(cfg)
    cfg.cross_modal_value_adapter = True
    cfg.cross_modal_value_adapter_rank = rank
    cfg.cross_modal_value_adapter_alpha = alpha
    cfg.cross_modal_value_gate = gated
    cfg.cross_modal_value_query_conditioned = query_conditioned
    cfg.cross_modal_logit_adapter = logit_adapter
    cfg.cross_modal_logit_rank = 4
    cfg.cross_modal_logit_alpha = 4
    cfg.cross_modal_logit_headwise = logit_headwise
    cfg.cross_modal_correction_adapter = correction
    cfg.cross_modal_correction_rank = 2
    cfg.cross_modal_correction_alpha = 2
    install_cross_modal_value_adapters(model, cfg)
    init_cross_modal_value_adapters(model)
    init_cross_modal_value_gates(model)
    init_cross_modal_logit_adapters(model)
    init_cross_modal_correction_adapters(model)
    return model


def _build_edge_read_lm(*, rank: int = 4) -> Any:
    cfg = _tiny_qwen3_config()
    torch.manual_seed(0)
    model = M.Qwen3Model(cfg)
    cfg.edge_read_adapter = True
    cfg.edge_read_adapter_rank = rank
    install_edge_read_adapters(model, cfg)
    init_edge_read_adapters(model)
    return model


def _set_edge_image_mask(model: Any, mask: torch.Tensor | None) -> None:
    for attention in model._edge_read_adapter_modules:
        attention._cross_modal_value_image_mask = mask


def _random_edge_payload(model: Any, rank: int = 4) -> dict[str, Any]:
    generator = torch.Generator().manual_seed(17)
    layers = len(model.layers)
    hidden = int(model.config.hidden_size)
    return {
        "kind": "per_layer_residual_mlp",
        "version": 1,
        "route": "kv",
        "num_layers": layers,
        "hidden_size": hidden,
        "bottleneck_size": rank,
        "state_dict": {
            "down_weight": torch.randn(layers, hidden, rank, generator=generator) * 0.1,
            "down_bias": torch.randn(layers, rank, generator=generator) * 0.1,
            "up_weight": torch.randn(layers, rank, hidden, generator=generator) * 0.1,
            "up_bias": torch.randn(layers, hidden, generator=generator) * 0.1,
        },
    }


def _build_separate_image_reader_lm(
    *,
    head_dim: int = 8,
    reuse_native_projections: bool = False,
    reuse_native_kv: bool | None = None,
    reuse_native_o: bool | None = None,
    start_layer: int = 1,
    end_layer: int | None = None,
) -> Any:
    cfg = _tiny_qwen3_config()
    cfg.head_dim = head_dim
    torch.manual_seed(0)
    model = M.Qwen3Model(cfg)
    cfg.separate_image_reader = True
    cfg.separate_image_reader_reuse_native_projections = reuse_native_projections
    cfg.separate_image_reader_reuse_native_kv = reuse_native_kv
    cfg.separate_image_reader_reuse_native_o = reuse_native_o
    cfg.separate_image_reader_start_layer = start_layer
    cfg.separate_image_reader_end_layer = end_layer
    install_separate_image_readers(model, cfg)
    init_separate_image_readers(model)
    return model


def _set_separate_reader_image_mask(model: Any, mask: torch.Tensor | None) -> None:
    for attention in model._separate_image_reader_modules:
        attention._cross_modal_value_image_mask = mask


def test_edge_read_adapter_is_noop_then_changes_only_language_reader() -> None:
    torch.manual_seed(0)
    baseline = M.Qwen3Model(_tiny_qwen3_config()).eval()
    model = _build_edge_read_lm().eval()
    image_mask = torch.zeros(1, 6, 1, dtype=torch.bool)
    image_mask[:, :2] = True
    _set_edge_image_mask(model, image_mask)
    x = torch.randn(1, 6, HID)

    with torch.inference_mode():
        expected = baseline(inputs_embeds=x, use_cache=False).last_hidden_state
        identity = model(inputs_embeds=x, use_cache=False).last_hidden_state
    assert torch.equal(identity, expected), "zero-init edge reader changed native logits"

    load_edge_read_adapter_payload(model, _random_edge_payload(model))
    with torch.inference_mode():
        adapted = model(inputs_embeds=x, use_cache=False).last_hidden_state
    assert torch.equal(adapted[:, :2], expected[:, :2]), "edge reader changed image states"
    assert not torch.equal(adapted[:, 2:], expected[:, 2:]), "language rows ignored read K/V"

    _set_edge_image_mask(model, torch.zeros_like(image_mask))
    with torch.inference_mode():
        text_only = model(inputs_embeds=x, use_cache=False).last_hidden_state
    assert torch.equal(text_only, expected), "edge reader changed a text-only sequence"


def test_edge_read_adapter_matches_offline_replay_text_states() -> None:
    torch.manual_seed(0)
    offline = M.Qwen3Model(_tiny_qwen3_config()).eval()
    native = _build_edge_read_lm().eval()
    payload = _random_edge_payload(native)
    load_edge_read_adapter_payload(native, payload)
    image_mask = torch.zeros(1, 6, 1, dtype=torch.bool)
    image_mask[:, :2] = True
    _set_edge_image_mask(native, image_mask)
    x = torch.randn(1, 6, HID)

    raw_inputs: list[torch.Tensor] = []
    capture_handles = [
        layer.register_forward_pre_hook(
            lambda _module, args, _kwargs, rows=raw_inputs: rows.append(args[0].detach().clone()),
            with_kwargs=True,
        )
        for layer in offline.layers
    ]
    with torch.inference_mode():
        offline(inputs_embeds=x, use_cache=False)
    for handle in capture_handles:
        handle.remove()
    assert len(raw_inputs) == len(offline.layers)

    handles = []
    state = payload["state_dict"]
    flat_mask = image_mask.squeeze(-1)
    for layer_index, layer in enumerate(offline.layers):
        native_rows = raw_inputs[layer_index]

        def restore(_module: Any, args: tuple[Any, ...], kwargs: dict[str, Any], rows=native_rows):
            hidden = args[0].clone()
            hidden[flat_mask] = rows[flat_mask]
            return (hidden, *args[1:]), kwargs

        def transform(_module: Any, args: tuple[Any, ...], index=layer_index):
            hidden = args[0].clone()
            rows = hidden[flat_mask].float()
            low = rows @ state["down_weight"][index] + state["down_bias"][index]
            mapped = rows + torch.nn.functional.silu(low) @ state["up_weight"][index]
            mapped = mapped + state["up_bias"][index]
            hidden[flat_mask] = mapped.to(hidden.dtype)
            return (hidden, *args[1:])

        handles.append(layer.register_forward_pre_hook(restore, with_kwargs=True))
        handles.append(layer.self_attn.k_proj.register_forward_pre_hook(transform))
        handles.append(layer.self_attn.v_proj.register_forward_pre_hook(transform))
    try:
        with torch.inference_mode():
            replay = offline(inputs_embeds=x, use_cache=False).last_hidden_state
            edge = native(inputs_embeds=x, use_cache=False).last_hidden_state
    finally:
        for handle in handles:
            handle.remove()
    # nn.Linear/F.linear and the offline row-wise matmul differ only by the final
    # fp32 accumulation order; the native intervention is otherwise identical.
    torch.testing.assert_close(edge[:, 2:], replay[:, 2:], rtol=2e-7, atol=5e-8)


def test_edge_read_adapter_gradients_are_isolated_and_cache_matches_full_decode() -> None:
    model = _build_edge_read_lm()
    image_mask = torch.zeros(1, 5, 1, dtype=torch.bool)
    image_mask[:, :2] = True
    _set_edge_image_mask(model, image_mask)
    for parameter in model.parameters():
        parameter.requires_grad_(False)
    for attention in model._edge_read_adapter_modules:
        attention.edge_read_A.requires_grad_(True)
        attention.edge_read_B.requires_grad_(True)
    x = torch.randn(1, 5, HID)
    model(inputs_embeds=x, use_cache=False).last_hidden_state[:, 2:].square().mean().backward()
    trainable = [parameter for parameter in model.parameters() if parameter.requires_grad]
    assert all(parameter.grad is not None for parameter in trainable)
    assert any(torch.count_nonzero(parameter.grad) > 0 for parameter in trainable)
    assert all(
        parameter.grad is None
        for name, parameter in model.named_parameters()
        if ".edge_read_" not in name
    )

    model.eval()
    load_edge_read_adapter_payload(model, _random_edge_payload(model))
    sequence = torch.randn(1, 6, HID)
    full_mask = torch.zeros(1, 6, 1, dtype=torch.bool)
    full_mask[:, :2] = True
    _set_edge_image_mask(model, full_mask)
    with torch.inference_mode():
        full = model(inputs_embeds=sequence, use_cache=False).last_hidden_state[:, -1]

    cache = DynamicCache(config=model.config)
    _set_edge_image_mask(model, image_mask)
    with torch.inference_mode():
        model(inputs_embeds=sequence[:, :5], past_key_values=cache, use_cache=True)
    _set_edge_image_mask(model, None)
    with torch.inference_mode():
        cached = model(
            inputs_embeds=sequence[:, 5:], past_key_values=cache, use_cache=True
        ).last_hidden_state[:, -1]
    torch.testing.assert_close(cached, full, rtol=2e-5, atol=2e-5)


def test_separate_image_reader_is_exact_then_changes_only_visible_text_rows() -> None:
    torch.manual_seed(0)
    baseline = M.Qwen3Model(_tiny_qwen3_config()).eval()
    model = _build_separate_image_reader_lm().eval()
    image_mask = torch.zeros(1, 6, 1, dtype=torch.bool)
    image_mask[:, 1:3] = True
    _set_separate_reader_image_mask(model, image_mask)
    x = torch.randn(1, 6, HID)

    with torch.inference_mode():
        expected = baseline(inputs_embeds=x, use_cache=False).last_hidden_state
        identity = model(inputs_embeds=x, use_cache=False).last_hidden_state
    assert torch.equal(identity, expected), "zero-init separate reader changed the native model"

    with torch.no_grad():
        for attention in model._separate_image_reader_modules:
            attention.image_reader_o_proj.weight.normal_(std=0.1)
    with torch.inference_mode():
        adapted = model(inputs_embeds=x, use_cache=False).last_hidden_state
    # Row 0 precedes the image; image rows themselves retain the exact writer.
    assert torch.equal(adapted[:, :3], expected[:, :3])
    assert not torch.equal(adapted[:, 3:], expected[:, 3:])

    _set_separate_reader_image_mask(model, torch.zeros_like(image_mask))
    with torch.inference_mode():
        text_only = model(inputs_embeds=x, use_cache=False).last_hidden_state
    assert torch.equal(text_only, expected), "separate reader changed a text-only sequence"


def test_separate_image_reader_supports_attention_width_larger_than_hidden_size() -> None:
    model = _build_separate_image_reader_lm(head_dim=16).eval()
    attention = model.layers[0].self_attn
    assert attention.image_reader_o_proj.in_features == 64
    assert attention.image_reader_o_proj.out_features == HID
    image_mask = torch.zeros(1, 5, 1, dtype=torch.bool)
    image_mask[:, :2] = True
    _set_separate_reader_image_mask(model, image_mask)
    with torch.inference_mode():
        output = model(inputs_embeds=torch.randn(1, 5, HID), use_cache=False).last_hidden_state
    assert output.shape == (1, 5, HID)


def test_separate_image_reader_gradients_and_cached_decode_match_full() -> None:
    model = _build_separate_image_reader_lm()
    image_mask = torch.zeros(1, 5, 1, dtype=torch.bool)
    image_mask[:, :2] = True
    _set_separate_reader_image_mask(model, image_mask)
    for parameter in model.parameters():
        parameter.requires_grad_(False)
    for attention in model._separate_image_reader_modules:
        for module in (
            attention.image_reader_norm,
            attention.image_reader_k_proj,
            attention.image_reader_v_proj,
            attention.image_reader_k_norm,
            attention.image_reader_o_proj,
        ):
            module.requires_grad_(True)
    x = torch.randn(1, 5, HID)
    model(inputs_embeds=x, use_cache=False).last_hidden_state[:, 2:].square().mean().backward()
    trainable = [parameter for parameter in model.parameters() if parameter.requires_grad]
    assert all(parameter.grad is not None for parameter in trainable)
    assert all(
        torch.count_nonzero(attention.image_reader_o_proj.weight.grad) > 0
        for attention in model._separate_image_reader_modules
    )

    model.eval()
    with torch.no_grad():
        for attention in model._separate_image_reader_modules:
            attention.image_reader_o_proj.weight.normal_(std=0.05)
    sequence = torch.randn(1, 6, HID)
    full_mask = torch.zeros(1, 6, 1, dtype=torch.bool)
    full_mask[:, :2] = True
    _set_separate_reader_image_mask(model, full_mask)
    with torch.inference_mode():
        full = model(inputs_embeds=sequence, use_cache=False).last_hidden_state[:, -1]

    cache = DynamicCache(config=model.config)
    _set_separate_reader_image_mask(model, image_mask)
    with torch.inference_mode():
        model(inputs_embeds=sequence[:, :5], past_key_values=cache, use_cache=True)
    _set_separate_reader_image_mask(model, None)
    with torch.inference_mode():
        cached = model(
            inputs_embeds=sequence[:, 5:], past_key_values=cache, use_cache=True
        ).last_hidden_state[:, -1]
    torch.testing.assert_close(cached, full, rtol=2e-5, atol=2e-5)


def test_shared_projection_image_reader_is_tiny_exact_and_cache_correct() -> None:
    torch.manual_seed(0)
    baseline = M.Qwen3Model(_tiny_qwen3_config()).eval()
    model = _build_separate_image_reader_lm(reuse_native_projections=True).eval()
    reader_parameters = [
        (name, parameter)
        for name, parameter in model.named_parameters()
        if ".image_reader_" in name
    ]
    assert len(reader_parameters) == len(model.layers)
    assert all(name.endswith("image_reader_head_gain") for name, _ in reader_parameters)
    assert sum(parameter.numel() for _, parameter in reader_parameters) == (
        len(model.layers) * model.config.num_attention_heads
    )

    image_mask = torch.zeros(1, 5, 1, dtype=torch.bool)
    image_mask[:, :2] = True
    _set_separate_reader_image_mask(model, image_mask)
    sequence = torch.randn(1, 6, HID)
    with torch.inference_mode():
        expected = baseline(inputs_embeds=sequence[:, :5], use_cache=False).last_hidden_state
        identity = model(inputs_embeds=sequence[:, :5], use_cache=False).last_hidden_state
    assert torch.equal(identity, expected)

    model.train()
    model(inputs_embeds=sequence[:, :5], use_cache=False).last_hidden_state[
        :, 2:
    ].square().mean().backward()
    assert all(
        attention.image_reader_head_gain.grad is not None
        and torch.count_nonzero(attention.image_reader_head_gain.grad) > 0
        for attention in model._separate_image_reader_modules
    )
    model.zero_grad(set_to_none=True)
    model.eval()
    with torch.no_grad():
        for attention in model._separate_image_reader_modules:
            attention.image_reader_head_gain.fill_(0.25)
    full_mask = torch.zeros(1, 6, 1, dtype=torch.bool)
    full_mask[:, :2] = True
    _set_separate_reader_image_mask(model, full_mask)
    with torch.inference_mode():
        adapted = model(inputs_embeds=sequence, use_cache=False).last_hidden_state
        expected_full = baseline(inputs_embeds=sequence, use_cache=False).last_hidden_state
    assert torch.equal(adapted[:, :2], expected_full[:, :2])
    assert not torch.equal(adapted[:, 2:], expected_full[:, 2:])

    cache = DynamicCache(config=model.config)
    _set_separate_reader_image_mask(model, image_mask)
    with torch.inference_mode():
        model(inputs_embeds=sequence[:, :5], past_key_values=cache, use_cache=True)
    _set_separate_reader_image_mask(model, None)
    with torch.inference_mode():
        cached = model(
            inputs_embeds=sequence[:, 5:], past_key_values=cache, use_cache=True
        ).last_hidden_state[:, -1]
    torch.testing.assert_close(cached, adapted[:, -1], rtol=2e-5, atol=2e-5)


def test_factorized_image_readers_isolate_kv_and_o_capacity() -> None:
    torch.manual_seed(0)
    baseline = M.Qwen3Model(_tiny_qwen3_config()).eval()
    sequence = torch.randn(1, 6, HID)
    image_mask = torch.zeros(1, 6, 1, dtype=torch.bool)
    image_mask[:, :2] = True
    with torch.inference_mode():
        expected = baseline(inputs_embeds=sequence, use_cache=False).last_hidden_state

    for reuse_kv, reuse_o in ((False, True), (True, False)):
        model = _build_separate_image_reader_lm(
            reuse_native_kv=reuse_kv,
            reuse_native_o=reuse_o,
        ).eval()
        _set_separate_reader_image_mask(model, image_mask)
        attention = model.layers[0].self_attn
        assert hasattr(attention, "image_reader_k_proj") is (not reuse_kv)
        assert hasattr(attention, "image_reader_v_proj") is (not reuse_kv)
        assert hasattr(attention, "image_reader_norm") is (not reuse_kv)
        assert hasattr(attention, "image_reader_o_proj") is (not reuse_o)
        assert hasattr(attention, "image_reader_head_gain") is reuse_o
        with torch.inference_mode():
            identity = model(inputs_embeds=sequence, use_cache=False).last_hidden_state
        assert torch.equal(identity, expected)

        with torch.no_grad():
            for reader in model._separate_image_reader_modules:
                if reuse_o:
                    reader.image_reader_head_gain.fill_(0.25)
                else:
                    reader.image_reader_o_proj.weight.normal_(std=0.05)
        with torch.inference_mode():
            adapted = model(inputs_embeds=sequence, use_cache=False).last_hidden_state
        assert torch.equal(adapted[:, :2], expected[:, :2])
        assert not torch.equal(adapted[:, 2:], expected[:, 2:])

        cache = DynamicCache(config=model.config)
        prefill_mask = image_mask[:, :5]
        _set_separate_reader_image_mask(model, prefill_mask)
        with torch.inference_mode():
            model(inputs_embeds=sequence[:, :5], past_key_values=cache, use_cache=True)
        _set_separate_reader_image_mask(model, None)
        with torch.inference_mode():
            cached = model(
                inputs_embeds=sequence[:, 5:], past_key_values=cache, use_cache=True
            ).last_hidden_state[:, -1]
        torch.testing.assert_close(cached, adapted[:, -1], rtol=2e-5, atol=2e-5)


def test_separate_image_reader_layer_window_is_exact_and_selective() -> None:
    torch.manual_seed(0)
    baseline = M.Qwen3Model(_tiny_qwen3_config()).eval()
    model = _build_separate_image_reader_lm(
        reuse_native_kv=True,
        reuse_native_o=False,
        start_layer=2,
        end_layer=2,
    ).eval()
    assert model._separate_image_reader_layer_range == (2, 2)
    assert model._separate_image_reader_modules == [model.layers[1].self_attn]
    assert not hasattr(model.layers[0].self_attn, "image_reader_o_proj")
    assert hasattr(model.layers[1].self_attn, "image_reader_o_proj")

    image_mask = torch.zeros(1, 6, 1, dtype=torch.bool)
    image_mask[:, :2] = True
    _set_separate_reader_image_mask(model, image_mask)
    sequence = torch.randn(1, 6, HID)
    with torch.inference_mode():
        expected = baseline(inputs_embeds=sequence, use_cache=False).last_hidden_state
        identity = model(inputs_embeds=sequence, use_cache=False).last_hidden_state
    assert torch.equal(identity, expected)

    with torch.no_grad():
        model.layers[1].self_attn.image_reader_o_proj.weight.normal_(std=0.05)
    with torch.inference_mode():
        adapted = model(inputs_embeds=sequence, use_cache=False).last_hidden_state
    assert not torch.equal(adapted[:, 2:], expected[:, 2:])


def test_reader_bottleneck_reader_bypasses_native_isolation_and_caches() -> None:
    from types import SimpleNamespace

    from vlm.models.modeling_vlm import install_xmodal_masks

    torch.manual_seed(0)
    model = _build_separate_image_reader_lm(
        reuse_native_kv=True,
        reuse_native_o=False,
        start_layer=2,
        end_layer=2,
    ).eval()
    model.config._attn_implementation = "sdpa_xmodal"
    model.config.cross_modal_mask_mode = "reader_bottleneck"
    wrapper = SimpleNamespace(config=model.config, model=model)
    sequence = torch.randn(1, 6, HID)
    full_image_mask = torch.zeros(1, 6, 1, dtype=torch.bool)
    full_image_mask[:, 1:3] = True
    blocks = torch.where(
        full_image_mask.squeeze(-1),
        torch.zeros(1, 6, dtype=torch.long),
        torch.full((1, 6), -1, dtype=torch.long),
    )
    native_input_mask = install_xmodal_masks(
        wrapper, torch.ones(1, 6, dtype=torch.bool), blocks, None
    )
    _set_separate_reader_image_mask(model, full_image_mask)

    with torch.inference_mode():
        identity = model(
            inputs_embeds=sequence,
            attention_mask=native_input_mask,
            use_cache=False,
        ).last_hidden_state
    with torch.no_grad():
        model.layers[1].self_attn.image_reader_o_proj.weight.normal_(std=0.05)
    with torch.inference_mode():
        adapted = model(
            inputs_embeds=sequence,
            attention_mask=native_input_mask,
            use_cache=False,
        ).last_hidden_state
    assert torch.equal(adapted[:, :3], identity[:, :3])
    assert not torch.equal(adapted[:, 3:], identity[:, 3:])

    prefill_blocks = blocks[:, :5]
    prefill_attention = install_xmodal_masks(
        wrapper, torch.ones(1, 5, dtype=torch.bool), prefill_blocks, None
    )
    cache = DynamicCache(config=model.config)
    _set_separate_reader_image_mask(model, full_image_mask[:, :5])
    with torch.inference_mode():
        model(
            inputs_embeds=sequence[:, :5],
            attention_mask=prefill_attention,
            past_key_values=cache,
            use_cache=True,
        )
    _set_separate_reader_image_mask(model, None)
    with torch.inference_mode():
        cached = model(
            inputs_embeds=sequence[:, 5:],
            past_key_values=cache,
            use_cache=True,
        ).last_hidden_state[:, -1]
    torch.testing.assert_close(cached, adapted[:, -1], rtol=2e-5, atol=2e-5)


def test_cross_modal_correction_is_zero_identity_then_changes_only_text_rows():
    base = _build_cross_modal_value_lm().eval()
    corrected = _build_cross_modal_value_lm(correction=True).eval()
    missing, unexpected = corrected.load_state_dict(base.state_dict(), strict=False)
    assert len(missing) == 2 * len(corrected.layers)
    assert all("cross_modal_correction_" in key for key in missing)
    assert not unexpected
    init_cross_modal_correction_adapters(corrected)

    x = torch.randn(1, 5, corrected.config.hidden_size)
    image_mask = torch.zeros(1, 5, 1)
    image_mask[:, :2] = 1.0
    for model in (base, corrected):
        for attention in model._cross_modal_value_adapter_modules:
            attention._cross_modal_value_image_mask = image_mask
    with torch.inference_mode():
        expected = base(inputs_embeds=x, use_cache=False).last_hidden_state
        identity = corrected(inputs_embeds=x, use_cache=False).last_hidden_state
    torch.testing.assert_close(identity, expected, rtol=0, atol=0)

    with torch.no_grad():
        for attention in corrected._cross_modal_value_adapter_modules:
            attention.cross_modal_correction_B.weight.normal_(std=0.01)
    with torch.inference_mode():
        changed = corrected(inputs_embeds=x, use_cache=False).last_hidden_state
    torch.testing.assert_close(changed[:, :2], expected[:, :2], rtol=0, atol=0)
    assert not torch.equal(changed[:, 2:], expected[:, 2:])


def test_cross_modal_logit_adapter_is_exact_identity_then_changes_only_text_image_edges():
    torch.manual_seed(0)
    baseline = M.Qwen3Model(_tiny_qwen3_config()).eval()
    model = _build_cross_modal_value_lm(logit_adapter=True).eval()
    image_mask = torch.zeros(1, 5, 1)
    image_mask[:, :2] = 1.0
    for attention in model._cross_modal_value_adapter_modules:
        attention._cross_modal_value_image_mask = image_mask

    x = torch.randn(1, 5, HID)
    with torch.inference_mode():
        expected = baseline(inputs_embeds=x, use_cache=False).last_hidden_state
        zero_init = model(inputs_embeds=x, use_cache=False).last_hidden_state
    assert torch.equal(zero_init, expected), "zero-init logit retrofit changed the model"

    attention = model.layers[0].self_attn
    query = torch.randn(1, 4, 5, 8)
    key = torch.randn(1, 2, 5, 8)
    query_is_image = torch.tensor([[True, True, False, False, False]])
    with torch.no_grad():
        attention.cross_modal_logit_k.normal_(std=0.1)
    delta = _cross_modal_logit_delta(
        attention,
        query,
        key,
        image_mask.squeeze(-1).bool(),
        query_is_image,
    )
    assert delta is not None and delta.shape == (1, 1, 5, 5)
    assert torch.count_nonzero(delta[:, :, :2]) == 0, "image-query logits changed"
    assert torch.count_nonzero(delta[:, :, 2:, 2:]) == 0, "text-key logits changed"
    assert torch.count_nonzero(delta[:, :, 2:, :2]) > 0, "text-to-image logits did not change"

    with torch.inference_mode():
        adapted = model(inputs_embeds=x, use_cache=False).last_hidden_state
    assert torch.equal(adapted[:, :2], expected[:, :2]), "logit adapter changed image rows"
    assert not torch.equal(adapted[:, 2:], expected[:, 2:]), "text rows did not read logit bias"


def test_cross_modal_logit_adapter_zero_init_distill_gradient_bootstraps_both_factors():
    model = _build_cross_modal_value_lm(logit_adapter=True)
    attention = model.layers[0].self_attn
    query = torch.randn(2, 4, 3, 8)
    key = torch.randn(2, 2, 5, 8)
    key_image = torch.tensor([[True, True, False, False, False]]).expand(2, -1)
    query_image = torch.zeros(2, 3, dtype=torch.bool)

    delta = _cross_modal_logit_delta(attention, query, key, key_image, query_image, force=True)
    assert delta is not None and torch.count_nonzero(delta) == 0
    delta.square().sum().add(delta.sum()).backward()
    assert attention.cross_modal_logit_k.grad is not None
    assert torch.count_nonzero(attention.cross_modal_logit_k.grad) > 0
    assert attention.cross_modal_logit_q.grad is not None
    assert torch.count_nonzero(attention.cross_modal_logit_q.grad) == 0

    with torch.no_grad():
        attention.cross_modal_logit_k.add_(attention.cross_modal_logit_k.grad, alpha=-0.1)
    attention.zero_grad(set_to_none=True)
    delta = _cross_modal_logit_delta(attention, query, key, key_image, query_image, force=True)
    assert delta is not None
    delta.square().mean().backward()
    for parameter in (attention.cross_modal_logit_q, attention.cross_modal_logit_k):
        assert parameter.grad is not None and torch.count_nonzero(parameter.grad) > 0


def test_cross_modal_logit_qk_augmentation_matches_explicit_bias_per_head():
    model = _build_cross_modal_value_lm(logit_adapter=True)
    attention = model.layers[0].self_attn
    query = torch.randn(1, 4, 3, 8)
    key = torch.randn(1, 2, 5, 8)
    value = torch.randn(1, 2, 5, 8)
    key_image = torch.tensor([[True, True, False, False, False]])
    query_image = torch.tensor([[False, True, False]])
    with torch.no_grad():
        attention.cross_modal_logit_k.normal_(std=0.1)

    explicit = _cross_modal_logit_delta(attention, query, key, key_image, query_image)
    query_aug, key_aug, value_aug = _cross_modal_logit_augmented_qkv(
        attention, query, key, value, key_image, query_image
    )
    repeated_key = key.repeat_interleave(attention.num_key_value_groups, dim=1)
    baseline = torch.matmul(query.float(), repeated_key.float().transpose(2, 3)) * float(
        attention.scaling
    )
    repeated_key_aug = key_aug.repeat_interleave(attention.num_key_value_groups, dim=1)
    augmented = torch.matmul(query_aug.float(), repeated_key_aug.float().transpose(2, 3)) * float(
        attention.scaling
    )
    assert explicit is not None
    torch.testing.assert_close(
        augmented - baseline, explicit.expand_as(augmented), atol=2e-5, rtol=2e-5
    )
    assert value_aug.shape == value.shape


def test_headwise_cross_modal_logit_is_per_head_and_uses_fewer_gqa_parameters():
    model = _build_cross_modal_value_lm(logit_adapter=True, logit_headwise=True)
    attention = model.layers[0].self_attn
    query = torch.randn(1, 4, 3, 8)
    key = torch.randn(1, 2, 5, 8)
    value = torch.randn(1, 2, 5, 8)
    key_image = torch.tensor([[True, True, False, False, False]])
    query_image = torch.tensor([[False, True, False]])
    with torch.no_grad():
        attention.cross_modal_logit_k.normal_(std=0.1)

    explicit = _cross_modal_logit_delta(attention, query, key, key_image, query_image)
    query_aug, key_aug, value_aug = _cross_modal_logit_augmented_qkv(
        attention, query, key, value, key_image, query_image
    )
    repeated_key = key.repeat_interleave(attention.num_key_value_groups, dim=1)
    repeated_key_aug = key_aug.repeat_interleave(attention.num_key_value_groups, dim=1)
    baseline = torch.matmul(query.float(), repeated_key.float().transpose(2, 3)) * float(
        attention.scaling
    )
    augmented = torch.matmul(query_aug.float(), repeated_key_aug.float().transpose(2, 3)) * float(
        attention.scaling
    )

    assert explicit is not None and explicit.shape == (1, 4, 3, 5)
    torch.testing.assert_close(augmented - baseline, explicit, atol=2e-5, rtol=2e-5)
    assert not torch.equal(explicit[:, 0], explicit[:, 1])
    assert value_aug.shape == value.shape
    shared = _build_cross_modal_value_lm(logit_adapter=True).layers[0].self_attn
    assert (
        attention.cross_modal_logit_q.numel() + attention.cross_modal_logit_k.numel()
        < shared.cross_modal_logit_q.numel() + shared.cross_modal_logit_k.numel()
    )


def test_cross_modal_logit_adapter_retains_image_keys_for_cached_decode():
    baseline = _build_cross_modal_value_lm(logit_adapter=True).eval()
    adapted = _build_cross_modal_value_lm(logit_adapter=True).eval()
    adapted.load_state_dict(baseline.state_dict())
    with torch.no_grad():
        adapted.layers[0].self_attn.cross_modal_logit_k.normal_(std=0.1)

    prefill = torch.randn(1, 5, HID)
    positions = torch.arange(5).unsqueeze(0)
    image_mask = torch.zeros(1, 5, 1)
    image_mask[:, :2] = 1.0
    baseline_cache = DynamicCache(config=baseline.config)
    adapted_cache = DynamicCache(config=adapted.config)
    for model, cache in ((baseline, baseline_cache), (adapted, adapted_cache)):
        attention = model.layers[0].self_attn
        attention._cross_modal_value_image_mask = image_mask
        with torch.inference_mode():
            attention(
                hidden_states=prefill,
                position_embeddings=model.rotary_emb(prefill, positions),
                attention_mask=None,
                past_key_values=cache,
            )
        attention._cross_modal_value_image_mask = None

    decode = torch.randn(1, 1, HID)
    decode_positions = torch.tensor([[5]])
    with torch.inference_mode():
        expected, _ = baseline.layers[0].self_attn(
            hidden_states=decode,
            position_embeddings=baseline.rotary_emb(decode, decode_positions),
            attention_mask=None,
            past_key_values=baseline_cache,
        )
        actual, _ = adapted.layers[0].self_attn(
            hidden_states=decode,
            position_embeddings=adapted.rotary_emb(decode, decode_positions),
            attention_mask=None,
            past_key_values=adapted_cache,
        )
    assert torch.equal(
        adapted.layers[0].self_attn._cross_modal_value_cached_key_mask,
        torch.tensor([[True, True, False, False, False, False]]),
    )
    assert not torch.equal(actual, expected), "cached decode skipped text-to-image logit bias"


def test_cross_modal_value_adapter_preserves_image_and_text_only_states_exactly():
    torch.manual_seed(0)
    baseline = M.Qwen3Model(_tiny_qwen3_config()).eval()
    model = _build_cross_modal_value_lm().eval()
    image_mask = torch.zeros(2, 5, 1)
    image_mask[:, :2] = 1.0
    for attention in model._cross_modal_value_adapter_modules:
        attention._cross_modal_value_image_mask = image_mask

    x = torch.randn(2, 5, HID)
    with torch.inference_mode():
        expected = baseline(inputs_embeds=x, use_cache=False).last_hidden_state
        zero_init = model(inputs_embeds=x, use_cache=False).last_hidden_state
    assert torch.equal(zero_init, expected), "zero-init adapter changed the stock model"

    with torch.no_grad():
        for attention in model._cross_modal_value_adapter_modules:
            attention.cross_modal_value_B.weight.normal_(std=0.1)
    with torch.inference_mode():
        adapted = model(inputs_embeds=x, use_cache=False).last_hidden_state
    assert torch.equal(adapted[:, :2], expected[:, :2]), "trained adapter changed image rows"
    assert not torch.equal(adapted[:, 2:], expected[:, 2:]), "visible text rows did not change"

    for attention in model._cross_modal_value_adapter_modules:
        attention._cross_modal_value_image_mask = torch.zeros_like(image_mask)
    with torch.inference_mode():
        text_only = model(inputs_embeds=x, use_cache=False).last_hidden_state
    assert torch.equal(text_only, expected), "trained adapter changed a text-only sequence"


def test_query_conditioned_value_adapter_is_exact_then_requires_the_text_query():
    torch.manual_seed(0)
    baseline = M.Qwen3Model(_tiny_qwen3_config()).eval()
    model = _build_cross_modal_value_lm(query_conditioned=True).eval()
    image_mask = torch.zeros(1, 5, 1)
    image_mask[:, :2] = 1.0
    for attention in model._cross_modal_value_adapter_modules:
        attention._cross_modal_value_image_mask = image_mask

    x = torch.randn(1, 5, HID)
    with torch.inference_mode():
        expected = baseline(inputs_embeds=x, use_cache=False).last_hidden_state
        identity = model(inputs_embeds=x, use_cache=False).last_hidden_state
    assert torch.equal(identity, expected), "zero-B query decoder changed the stock model"

    with torch.no_grad():
        for attention in model._cross_modal_value_adapter_modules:
            attention.cross_modal_value_B.weight.normal_(std=0.1)
    with torch.inference_mode():
        conditioned = model(inputs_embeds=x, use_cache=False).last_hidden_state
    assert torch.equal(conditioned[:, :2], expected[:, :2])
    assert not torch.equal(conditioned[:, 2:], expected[:, 2:])

    # Removing Q(q) must remove the complete learned delta: this mode has no
    # static value-map bypass that can optimize caption CE without consulting
    # the current language query.
    with torch.no_grad():
        for attention in model._cross_modal_value_adapter_modules:
            attention.cross_modal_value_query.weight.zero_()
    with torch.inference_mode():
        no_query = model(inputs_embeds=x, use_cache=False).last_hidden_state
    assert torch.equal(no_query, expected)

    init_cross_modal_value_adapters(model)
    with torch.no_grad():
        for attention in model._cross_modal_value_adapter_modules:
            attention.cross_modal_value_B.weight.normal_(std=0.1)
    model.zero_grad(set_to_none=True)
    model(inputs_embeds=x, use_cache=False).last_hidden_state[:, 2:].square().mean().backward()
    assert all(
        attention.cross_modal_value_query.weight.grad is not None
        and torch.count_nonzero(attention.cross_modal_value_query.weight.grad) > 0
        for attention in model._cross_modal_value_adapter_modules
    )


def test_zero_log_gate_is_exact_adapter_identity_and_only_scales_text_image_message():
    ungated = _build_cross_modal_value_lm().eval()
    gated = _build_cross_modal_value_lm(gated=True).eval()
    missing, unexpected = gated.load_state_dict(ungated.state_dict(), strict=False)
    assert missing == [
        f"layers.{layer}.self_attn.cross_modal_value_log_gate" for layer in range(len(gated.layers))
    ]
    assert not unexpected

    with torch.no_grad():
        for attention in ungated._cross_modal_value_adapter_modules:
            attention.cross_modal_value_B.weight.normal_(std=0.1)
        for source, target in zip(
            ungated._cross_modal_value_adapter_modules,
            gated._cross_modal_value_adapter_modules,
            strict=True,
        ):
            target.cross_modal_value_B.weight.copy_(source.cross_modal_value_B.weight)

    image_mask = torch.zeros(1, 5, 1)
    image_mask[:, :2] = 1.0
    for model in (ungated, gated):
        for attention in model._cross_modal_value_adapter_modules:
            attention._cross_modal_value_image_mask = image_mask
    x = torch.randn(1, 5, HID)
    with torch.inference_mode():
        expected = ungated(inputs_embeds=x, use_cache=False).last_hidden_state
        zero_gate = gated(inputs_embeds=x, use_cache=False).last_hidden_state
    assert torch.equal(zero_gate, expected), "zero log-gates changed the trained adapter"

    gated.zero_grad(set_to_none=True)
    gated(inputs_embeds=x, use_cache=False).last_hidden_state[..., 0].sum().backward()
    assert all(
        attention.cross_modal_value_log_gate.grad is not None
        and torch.isfinite(attention.cross_modal_value_log_gate.grad)
        and attention.cross_modal_value_log_gate.grad.abs().item() > 0.0
        for attention in gated._cross_modal_value_adapter_modules
    ), "runtime message path did not backpropagate into every scalar gate"

    with torch.no_grad():
        for attention in gated._cross_modal_value_adapter_modules:
            attention.cross_modal_value_log_gate.fill_(torch.log(torch.tensor(0.5)))
    with torch.inference_mode():
        scaled = gated(inputs_embeds=x, use_cache=False).last_hidden_state
    assert torch.equal(scaled[:, :2], expected[:, :2]), "gate changed ARM-C image rows"
    assert not torch.equal(scaled[:, 2:], expected[:, 2:]), "gate did not scale text image-readout"


def test_cross_modal_value_adapter_changes_only_text_rows_that_can_read_image_keys():
    model = _build_cross_modal_value_lm().eval()
    attention = model.layers[0].self_attn
    image_mask = torch.zeros(1, 5, 1)
    image_mask[:, :2] = 1.0
    attention._cross_modal_value_image_mask = image_mask
    x = torch.randn(1, 5, HID)
    positions = torch.arange(5).unsqueeze(0)
    position_embeddings = model.rotary_emb(x, positions)
    allowed = torch.ones(5, 5, dtype=torch.bool).tril().view(1, 1, 5, 5)
    # Text row 2 is explicitly unable to read either image key; rows 3/4 retain
    # normal causal image visibility.
    allowed[:, :, 2, :2] = False

    with torch.inference_mode():
        expected, _ = attention(
            hidden_states=x,
            position_embeddings=position_embeddings,
            attention_mask=allowed,
        )
    with torch.no_grad():
        attention.cross_modal_value_B.weight.normal_(std=0.1)
    with torch.inference_mode():
        adapted, _ = attention(
            hidden_states=x,
            position_embeddings=position_embeddings,
            attention_mask=allowed,
        )
    assert torch.equal(adapted[:, :3], expected[:, :3])
    assert not torch.equal(adapted[:, 3:], expected[:, 3:])


def test_cross_modal_value_adapter_retains_image_key_mask_for_cached_decode():
    zero = _build_cross_modal_value_lm().eval()
    adapted = _build_cross_modal_value_lm().eval()
    adapted.load_state_dict(zero.state_dict())
    zero_attention = zero.layers[0].self_attn
    adapted_attention = adapted.layers[0].self_attn
    with torch.no_grad():
        adapted_attention.cross_modal_value_B.weight.normal_(std=0.1)

    prefill = torch.randn(1, 5, HID)
    prefill_positions = torch.arange(5).unsqueeze(0)
    image_mask = torch.zeros(1, 5, 1)
    image_mask[:, :2] = 1.0
    zero_attention._cross_modal_value_image_mask = image_mask
    adapted_attention._cross_modal_value_image_mask = image_mask
    zero_cache = DynamicCache(config=zero.config)
    adapted_cache = DynamicCache(config=adapted.config)
    with torch.inference_mode():
        zero_attention(
            hidden_states=prefill,
            position_embeddings=zero.rotary_emb(prefill, prefill_positions),
            attention_mask=None,
            past_key_values=zero_cache,
        )
        adapted_attention(
            hidden_states=prefill,
            position_embeddings=adapted.rotary_emb(prefill, prefill_positions),
            attention_mask=None,
            past_key_values=adapted_cache,
        )

    decode = torch.randn(1, 1, HID)
    decode_positions = torch.tensor([[5]])
    zero_attention._cross_modal_value_image_mask = None
    adapted_attention._cross_modal_value_image_mask = None
    with torch.inference_mode():
        zero_decode, _ = zero_attention(
            hidden_states=decode,
            position_embeddings=zero.rotary_emb(decode, decode_positions),
            attention_mask=None,
            past_key_values=zero_cache,
        )
        adapted_decode, _ = adapted_attention(
            hidden_states=decode,
            position_embeddings=adapted.rotary_emb(decode, decode_positions),
            attention_mask=None,
            past_key_values=adapted_cache,
        )
    expected_mask = torch.tensor([[True, True, False, False, False, False]])
    assert torch.equal(adapted_attention._cross_modal_value_cached_key_mask, expected_mask)
    assert not torch.equal(adapted_decode, zero_decode), "cached text decode skipped image adapter"


def test_text_query_lora_is_identity_then_routes_only_non_image_rows():
    model = _build_text_query_lora_lm()
    assert len(model._text_query_lora_modules) == len(model.layers)
    for module in model._text_query_lora_modules:
        x = torch.randn(2, 5, module.in_features)
        base = module._text_lora_base_forward(module, x)
        module._text_query_image_mask = torch.zeros(2, 5, 1)
        assert torch.equal(module(x), base), "zero-B text adapter is not exact identity"

        with torch.no_grad():
            module.text_lora_B.weight.fill_(1.0)
        image_mask = torch.zeros(2, 5, 1)
        image_mask[:, :2] = 1.0
        module._text_query_image_mask = image_mask
        mixed = module(x)
        assert torch.equal(mixed[:, :2], base[:, :2]), "image query rows changed"
        assert not torch.equal(mixed[:, 2:], base[:, 2:]), "text query rows did not change"

        # Cached generation supplies only a text row and therefore has no image mask.
        module._text_query_image_mask = None
        decoded = module(x[:, :1])
        decoded_base = module._text_lora_base_forward(module, x[:, :1])
        assert not torch.equal(decoded, decoded_base), "cached text decode skipped the adapter"


def test_global_lora_is_all_token_and_folds_to_plain_fp32_linears():
    cfg = _tiny_qwen3_config()
    model = M.Qwen3Model(cfg).float()
    cfg.global_lora = True
    cfg.global_lora_rank = 4
    cfg.global_lora_alpha = 4
    cfg.global_lora_targets = LORA_TARGETS
    install_global_lora(model, cfg)
    init_global_lora(model)
    modules = list(model._global_lora_modules)
    assert len(modules) == 2 * len(LORA_TARGETS)

    # Make the delta nonzero and prove no per-token modality mask participates.
    with torch.no_grad():
        for module in modules:
            module.lora_B.weight.normal_(std=0.01)
    x = torch.randn(2, 5, HID)
    before = model(inputs_embeds=x, use_cache=False).last_hidden_state
    count = fold_global_lora_fp32(model)
    after = model(inputs_embeds=x, use_cache=False).last_hidden_state

    assert count == 2 * len(LORA_TARGETS)
    assert (before - after).abs().max().item() <= 1e-5
    assert not any(".lora_A." in key or ".lora_B." in key for key in model.state_dict())
    for module in modules:
        assert isinstance(module, nn.Linear)
        assert module.weight.dtype == torch.float32
        assert module.forward.__func__ is nn.Linear.forward
        assert not hasattr(module, "_visual_mask")
    assert not hasattr(cfg, "global_lora")


def test_disabled_installs_nothing():
    model = _build_tiny_lm(enabled=False)
    assert not getattr(model, "_visual_routed_modules", [])
    assert not any(getattr(m, "_visual_lora_installed", False) for m in model.modules())


def test_installs_on_target_sublayers():
    model = _build_tiny_lm()
    routed = model._visual_routed_modules
    # 7 targets x 2 layers = 14 routed Linear sublayers.
    assert len(routed) == len(LORA_TARGETS) * 2
    for m in routed:
        assert getattr(m, "_visual_lora_installed", False)
        assert isinstance(m.lora_A, nn.Linear) and isinstance(m.lora_B, nn.Linear)
        assert m.lora_A.out_features == 4 and m.lora_B.in_features == 4
        assert m.lora_scaling == 8 / 4


def test_rslora_uses_rank_stabilized_scaling():
    model = _build_tiny_lm(rank=16, alpha=8, use_rslora=True)
    assert all(module.lora_use_rslora for module in model._visual_routed_modules)
    assert all(module.lora_scaling == 2.0 for module in model._visual_routed_modules)


def test_targets_and_layers_select_subset():
    model = _build_tiny_lm(targets=["q_proj"], layers=[1])
    routed = model._visual_routed_modules
    assert len(routed) == 1  # only layer 1's q_proj
    assert getattr(model.layers[1].self_attn.q_proj, "_visual_lora_installed", False)
    assert not getattr(model.layers[0].self_attn.q_proj, "_visual_lora_installed", False)


@pytest.mark.parametrize("layers", [[], [0, 0], [-1], [2]])
def test_rejects_invalid_explicit_layers(layers):
    with pytest.raises(ValueError, match="visual_lora_layers"):
        _build_tiny_lm(targets=["k_proj"], layers=layers)


def test_missing_visual_lora_layers_keeps_old_checkpoint_all_layer_behavior():
    cfg = _tiny_qwen3_config()
    model = M.Qwen3Model(cfg)
    cfg.visual_expert_lora = True
    cfg.visual_lora_rank = 4
    cfg.visual_lora_alpha = 8
    cfg.visual_lora_targets = ["k_proj"]
    assert not hasattr(cfg, "visual_lora_layers")
    install_visual_lora(model, cfg)
    assert len(model._visual_routed_modules) == 2


def test_is_visual_expert_param_catches_lora():
    model = _build_tiny_lm()
    names = [n for n, _ in model.named_parameters()]
    flagged = [n for n in names if is_visual_expert_param(n)]
    assert any(".lora_A." in n for n in flagged)
    assert any(".lora_B." in n for n in flagged)
    # the shared (text) base weights are NOT flagged.
    assert not is_visual_expert_param("layers.0.self_attn.q_proj.weight")
    assert not is_visual_expert_param("layers.0.mlp.gate_proj.weight")


def test_zero_b_init_is_step0_identity():
    """Standard LoRA init: lora_A Kaiming, lora_B zero -> delta B(A(x)) == 0 at
    step 0, so routing any token through the adapter equals the frozen base."""
    model = _build_tiny_lm()
    for module in model._visual_routed_modules:
        assert torch.count_nonzero(module.lora_B.weight) == 0
        x = torch.randn(2, 5, module.in_features)
        module._visual_mask = None
        base = module(x)
        module._visual_mask = torch.ones(2, 5, 1)
        routed = module(x)
        assert torch.allclose(base, routed, atol=1e-6), "zero-B delta not identity"


def test_routes_only_image_tokens():
    """Per-token mask: image tokens get base+delta, text tokens are bit-identical
    to the frozen base (the text pathway stays untouched)."""
    model = _build_tiny_lm()
    for module in model._visual_routed_modules:
        with torch.no_grad():  # move lora_B off zero so the delta is real
            module.lora_B.weight.add_(1.0)
        x = torch.randn(2, 6, module.in_features)
        module._visual_mask = None
        base = module(x)
        # token 0 = image, tokens 1.. = text
        mask = torch.zeros(2, 6, 1)
        mask[:, 0, :] = 1.0
        module._visual_mask = mask
        mixed = module(x)
        assert torch.allclose(mixed[:, 1:], base[:, 1:], atol=1e-6), "text token perturbed"
        assert not torch.allclose(mixed[:, 0], base[:, 0]), "image token not routed"
        # all-zero mask collapses back to the frozen base.
        module._visual_mask = torch.zeros(2, 6, 1)
        assert torch.allclose(module(x), base, atol=1e-6)


def test_text_query_backpropagates_into_image_kv_lora():
    """A causal text row after an image row reads that row's routed K/V, so a
    text-hidden loss must reach both image-only K and V adapters."""
    model = _build_tiny_lm(targets=["k_proj", "v_proj"], layers=[0])
    image_mask = torch.zeros(2, 6, 1)
    image_mask[:, :2] = 1.0
    for module in model._visual_routed_modules:
        module._visual_mask = image_mask

    x = torch.randn(2, 6, HID)
    text_loss = model(inputs_embeds=x, use_cache=False).last_hidden_state[:, -1].square().mean()
    text_loss.backward()

    assert len(model._visual_routed_modules) == 2
    for module in model._visual_routed_modules:
        grad = module.lora_B.weight.grad
        assert grad is not None and torch.isfinite(grad).all()
        assert torch.count_nonzero(grad) > 0


def test_image_kv_lora_backpropagates_with_gradient_checkpointing():
    model = _build_tiny_lm(targets=["k_proj", "v_proj"], layers=[1])
    model.gradient_checkpointing_enable()
    model.train()
    image_mask = torch.zeros(2, 6, 1)
    image_mask[:, :2] = 1.0
    for module in model._visual_routed_modules:
        module._visual_mask = image_mask

    x = torch.randn(2, 6, HID, requires_grad=True)
    loss = model(inputs_embeds=x, use_cache=False).last_hidden_state[:, -1].square().mean()
    loss.backward()

    for module in model._visual_routed_modules:
        grad = module.lora_B.weight.grad
        assert grad is not None and torch.isfinite(grad).all()
        assert torch.count_nonzero(grad) > 0


def test_input_conditioned_route_uses_original_visual_source():
    model = _build_tiny_lm(condition_on_input=True, targets=["k_proj"], layers=[0])
    module = model._visual_routed_modules[0]
    with torch.no_grad():
        module.lora_B.weight.add_(1.0)
    hidden = torch.randn(2, 6, module.in_features)
    source = torch.randn_like(hidden)
    module._visual_mask = torch.ones(2, 6, 1)
    module._visual_source = source
    expected = module._lora_base_forward(module, hidden) + (
        module.lora_B(module.lora_A(source)) * module.lora_scaling
    )
    torch.testing.assert_close(module(hidden), expected)
    module._visual_source = None
    assert not torch.allclose(module(hidden), expected)


# ---------------------------------------------------------------------------
# regress layer: tiny CPU encoder-free VLM — generate() must apply the LoRA
# ---------------------------------------------------------------------------

VISION_DIALS = dict(patch_size=4, pooling_kernel_size=1, max_soft_tokens=16)
PATCH_DIM = (4 * 1) ** 2 * 3  # 48


def _tiny_vlm_config_kwargs(**overrides: Any) -> dict:
    base_cfg = AutoConfig.from_pretrained(BASE_LM)
    base_cfg.hidden_size = 32
    base_cfg.intermediate_size = 64
    base_cfg.num_hidden_layers = 2
    base_cfg.layer_types = ["full_attention"] * 2
    base_cfg.num_attention_heads = 4
    base_cfg.num_key_value_heads = 2
    base_cfg.head_dim = 8
    base_cfg.max_position_embeddings = 512
    kwargs = dict(
        hf_name=BASE_LM,
        vision_config={**VISION_DIALS, "hf_name": None, "hidden_size": PATCH_DIM},
        connector_config={
            "name": "raw_patch",
            "type": "raw_patch",
            "mm_embed_dim": 32,
            "mm_posemb_size": VISION_DIALS["max_soft_tokens"],
        },
        audio_config=None,
        **base_cfg.to_dict(),
        image_token="<image>",
        image_token_index=-200,
        audio_token="<audio>",
        audio_token_index=-201,
        ignore_index=-100,
        max_seq_length=512,
        padding_side="left",
        use_start_end_tokens=False,
        image_start_token="<im_start>",
        image_end_token="<im_end>",
        conversation_version="qwen_2_5",
    )
    # flat visual_lora / cappa fields (normally set by vlm.load_model).
    kwargs["visual_expert_lora"] = overrides.get("visual_expert_lora", False)
    kwargs["visual_lora_rank"] = overrides.get("visual_lora_rank", 8)
    kwargs["visual_lora_alpha"] = overrides.get("visual_lora_alpha", 16)
    kwargs["visual_lora_targets"] = overrides.get("visual_lora_targets", LORA_TARGETS)
    kwargs["visual_lora_layers"] = overrides.get("visual_lora_layers", None)
    kwargs["text_query_lora"] = overrides.get("text_query_lora", False)
    kwargs["text_query_lora_rank"] = overrides.get("text_query_lora_rank", 4)
    kwargs["text_query_lora_alpha"] = overrides.get("text_query_lora_alpha", 4)
    kwargs["cross_modal_value_adapter"] = overrides.get("cross_modal_value_adapter", False)
    kwargs["cross_modal_value_adapter_rank"] = overrides.get("cross_modal_value_adapter_rank", 4)
    kwargs["cross_modal_value_adapter_alpha"] = overrides.get("cross_modal_value_adapter_alpha", 4)
    kwargs["cross_modal_value_query_conditioned"] = overrides.get(
        "cross_modal_value_query_conditioned", False
    )
    kwargs["cross_modal_value_gate"] = overrides.get("cross_modal_value_gate", False)
    kwargs["cross_modal_logit_adapter"] = overrides.get("cross_modal_logit_adapter", False)
    kwargs["cross_modal_logit_rank"] = overrides.get("cross_modal_logit_rank", 4)
    kwargs["cross_modal_logit_alpha"] = overrides.get("cross_modal_logit_alpha", 4)
    kwargs["cross_modal_correction_adapter"] = overrides.get(
        "cross_modal_correction_adapter", False
    )
    kwargs["cross_modal_correction_rank"] = overrides.get("cross_modal_correction_rank", 2)
    kwargs["cross_modal_correction_alpha"] = overrides.get("cross_modal_correction_alpha", 2)
    kwargs["edge_read_adapter"] = overrides.get("edge_read_adapter", False)
    kwargs["edge_read_adapter_rank"] = overrides.get("edge_read_adapter_rank", 4)
    kwargs["separate_image_reader"] = overrides.get("separate_image_reader", False)
    kwargs["separate_image_reader_reuse_native_projections"] = overrides.get(
        "separate_image_reader_reuse_native_projections", False
    )
    kwargs["separate_image_reader_reuse_native_kv"] = overrides.get(
        "separate_image_reader_reuse_native_kv", None
    )
    kwargs["separate_image_reader_reuse_native_o"] = overrides.get(
        "separate_image_reader_reuse_native_o", None
    )
    kwargs["separate_image_reader_start_layer"] = overrides.get(
        "separate_image_reader_start_layer", 1
    )
    kwargs["separate_image_reader_end_layer"] = overrides.get(
        "separate_image_reader_end_layer", None
    )
    kwargs["cappa_parallel_fraction"] = overrides.get("cappa_parallel_fraction", 0.0)
    return kwargs


def _build_vlm(**overrides: Any) -> Any:
    from vlm.models import get_dynamic_vlm

    VLMForCausalLM, VLMConfig = get_dynamic_vlm(BASE_LM)
    config = VLMConfig(**_tiny_vlm_config_kwargs(**overrides))
    torch.manual_seed(0)
    model = VLMForCausalLM(config)
    # mirror vlm.load_model's fresh-build init steps.
    if getattr(config, "visual_expert_lora", False):
        init_visual_lora(model.model)
    if getattr(config, "text_query_lora", False):
        init_text_query_lora(model.model)
    if getattr(config, "cross_modal_value_adapter", False):
        init_cross_modal_value_adapters(model.model)
        init_cross_modal_value_gates(model.model)
        init_cross_modal_logit_adapters(model.model)
        init_cross_modal_correction_adapters(model.model)
    if getattr(config, "edge_read_adapter", False):
        init_edge_read_adapters(model.model)
    if getattr(config, "separate_image_reader", False):
        init_separate_image_readers(model.model)
    if float(getattr(config, "cappa_parallel_fraction", 0.0) or 0.0) > 0.0:
        init_cappa_mask_token(model)
    model.eval()
    return model


def _processor() -> Any:
    from vlm.models import VLMProcessor
    from vlm.models.image_processing_raw import RawImageProcessor

    return VLMProcessor(
        image_processor=RawImageProcessor(**VISION_DIALS),
        tokenizer=AutoTokenizer.from_pretrained(BASE_LM),
    )


def test_full_model_installs_lora_and_serializes():
    model = _build_vlm(visual_expert_lora=True)
    routed = model.model._visual_routed_modules
    assert len(routed) == len(LORA_TARGETS) * 2
    sd = model.state_dict()
    assert any(".lora_A." in k for k in sd)
    assert any(".lora_B." in k for k in sd)


def test_step0_full_forward_and_text_only_are_bit_identical_to_baseline():
    baseline = _build_vlm()
    routed = _build_vlm(
        visual_expert_lora=True,
        visual_lora_layers=[1],
        visual_lora_targets=["k_proj", "v_proj"],
    )
    result = routed.load_state_dict(baseline.state_dict(), strict=False)
    assert not result.unexpected_keys
    assert result.missing_keys and all(".lora_" in key for key in result.missing_keys)

    text_ids = torch.tensor([[3, 4, 5, 6]])
    image_batch = dict(
        input_ids=torch.tensor([[-200, 5, 6, 7]]),
        labels=torch.tensor([[-100, 5, 6, 7]]),
        images=[torch.randn(4, PATCH_DIM)],
        image_position_ids=[torch.zeros(4, 2, dtype=torch.long)],
    )
    with torch.inference_mode():
        baseline_text = baseline(input_ids=text_ids).logits
        routed_text = routed(input_ids=text_ids).logits
        baseline_image = baseline(**image_batch).logits
        routed_image = routed(**image_batch).logits
    assert torch.equal(routed_text, baseline_text)
    assert torch.equal(routed_image, baseline_image)


def test_selected_layers_save_reload_preserves_config_weights_and_behavior(tmp_path):
    from vlm.models import get_dynamic_vlm

    model = _build_vlm(
        visual_expert_lora=True,
        visual_lora_layers=[1],
        visual_lora_targets=["k_proj", "v_proj"],
    )
    with torch.no_grad():
        for module in model.model._visual_routed_modules:
            module.lora_B.weight.normal_(std=0.01)
    model.save_pretrained(tmp_path)

    VLMForCausalLM, _ = get_dynamic_vlm(BASE_LM)
    reloaded = VLMForCausalLM.from_pretrained(tmp_path).eval()
    assert reloaded.config.visual_lora_layers == [1]
    assert len(reloaded.model._visual_routed_modules) == 2
    original = model.model.layers[1].self_attn.k_proj
    restored = reloaded.model.layers[1].self_attn.k_proj
    assert torch.equal(restored.lora_A.weight, original.lora_A.weight)
    assert torch.equal(restored.lora_B.weight, original.lora_B.weight)

    x = torch.randn(2, 5, original.in_features)
    mask = torch.zeros(2, 5, 1)
    mask[:, :2] = 1.0
    original._visual_mask = mask
    restored._visual_mask = mask
    with torch.inference_mode():
        expected = original(x)
        actual = restored(x)
    assert torch.equal(actual, expected)


def test_text_query_lora_save_reload_preserves_weights_and_routing(tmp_path):
    from vlm.models import get_dynamic_vlm

    model = _build_vlm(text_query_lora=True)
    with torch.no_grad():
        for module in model.model._text_query_lora_modules:
            module.text_lora_B.weight.normal_(std=0.01)
    model.save_pretrained(tmp_path)

    VLMForCausalLM, _ = get_dynamic_vlm(BASE_LM)
    reloaded = VLMForCausalLM.from_pretrained(tmp_path).eval()
    assert len(reloaded.model._text_query_lora_modules) == 2
    original = model.model.layers[0].self_attn.q_proj
    restored = reloaded.model.layers[0].self_attn.q_proj
    assert torch.equal(restored.text_lora_A.weight, original.text_lora_A.weight)
    assert torch.equal(restored.text_lora_B.weight, original.text_lora_B.weight)

    x = torch.randn(2, 5, original.in_features)
    mask = torch.zeros(2, 5, 1)
    mask[:, :2] = 1.0
    original._text_query_image_mask = mask
    restored._text_query_image_mask = mask
    with torch.inference_mode():
        expected = original(x)
        actual = restored(x)
    assert torch.equal(actual, expected)


def test_text_query_lora_retrofit_preserves_old_checkpoint_weights(tmp_path):
    from vlm.models import get_dynamic_vlm

    baseline = _build_vlm()
    baseline.save_pretrained(tmp_path)
    VLMForCausalLM, VLMConfig = get_dynamic_vlm(BASE_LM)
    config = VLMConfig.from_pretrained(tmp_path)
    config.text_query_lora = True
    config.text_query_lora_rank = 4
    config.text_query_lora_alpha = 4
    retrofitted = VLMForCausalLM.from_pretrained(tmp_path, config=config).eval()
    init_text_query_lora(retrofitted.model)

    retrofitted_state = retrofitted.state_dict()
    for key, value in baseline.state_dict().items():
        assert torch.equal(retrofitted_state[key], value), (
            f"retrofit changed checkpoint tensor {key}"
        )
    assert len(retrofitted.model._text_query_lora_modules) == 2
    assert all(
        torch.count_nonzero(module.text_lora_B.weight) == 0
        for module in retrofitted.model._text_query_lora_modules
    )


def test_cross_modal_value_adapter_save_reload_preserves_weights(tmp_path):
    from vlm.models import get_dynamic_vlm

    model = _build_vlm(
        cross_modal_value_adapter=True,
        cross_modal_value_query_conditioned=True,
        cross_modal_value_gate=True,
        cross_modal_logit_adapter=True,
    )
    with torch.no_grad():
        for attention in model.model._cross_modal_value_adapter_modules:
            attention.cross_modal_value_B.weight.normal_(std=0.01)
            attention.cross_modal_value_query.weight.normal_(std=0.01)
            attention.cross_modal_value_log_gate.fill_(-0.75)
            attention.cross_modal_logit_k.normal_(std=0.01)
    model.save_pretrained(tmp_path)

    VLMForCausalLM, _ = get_dynamic_vlm(BASE_LM)
    reloaded = VLMForCausalLM.from_pretrained(tmp_path).eval()
    assert len(reloaded.model._cross_modal_value_adapter_modules) == 2
    for original, restored in zip(
        model.model._cross_modal_value_adapter_modules,
        reloaded.model._cross_modal_value_adapter_modules,
        strict=True,
    ):
        assert torch.equal(restored.cross_modal_value_A.weight, original.cross_modal_value_A.weight)
        assert torch.equal(restored.cross_modal_value_B.weight, original.cross_modal_value_B.weight)
        assert torch.equal(
            restored.cross_modal_value_query.weight,
            original.cross_modal_value_query.weight,
        )
        assert torch.equal(restored.cross_modal_value_log_gate, original.cross_modal_value_log_gate)
        assert torch.equal(restored.cross_modal_logit_q, original.cross_modal_logit_q)
        assert torch.equal(restored.cross_modal_logit_k, original.cross_modal_logit_k)


def test_edge_read_adapter_save_reload_preserves_weights(tmp_path):
    from vlm.models import get_dynamic_vlm

    model = _build_vlm(edge_read_adapter=True)
    load_edge_read_adapter_payload(model.model, _random_edge_payload(model.model))
    model.save_pretrained(tmp_path)

    VLMForCausalLM, _ = get_dynamic_vlm(BASE_LM)
    reloaded = VLMForCausalLM.from_pretrained(tmp_path).eval()
    assert len(reloaded.model._edge_read_adapter_modules) == 2
    for original, restored in zip(
        model.model._edge_read_adapter_modules,
        reloaded.model._edge_read_adapter_modules,
        strict=True,
    ):
        assert torch.equal(restored.edge_read_A.weight, original.edge_read_A.weight)
        assert torch.equal(restored.edge_read_A.bias, original.edge_read_A.bias)
        assert torch.equal(restored.edge_read_B.weight, original.edge_read_B.weight)
        assert torch.equal(restored.edge_read_B.bias, original.edge_read_B.bias)


def test_separate_image_reader_save_reload_preserves_weights(tmp_path):
    from vlm.models import get_dynamic_vlm

    model = _build_vlm(separate_image_reader=True)
    with torch.no_grad():
        for attention in model.model._separate_image_reader_modules:
            attention.image_reader_o_proj.weight.normal_(std=0.01)
    model.save_pretrained(tmp_path)

    VLMForCausalLM, _ = get_dynamic_vlm(BASE_LM)
    reloaded = VLMForCausalLM.from_pretrained(tmp_path).eval()
    assert reloaded.config.separate_image_reader
    assert len(reloaded.model._separate_image_reader_modules) == 2
    for original, restored in zip(
        model.model._separate_image_reader_modules,
        reloaded.model._separate_image_reader_modules,
        strict=True,
    ):
        for name in (
            "image_reader_norm",
            "image_reader_k_proj",
            "image_reader_v_proj",
            "image_reader_k_norm",
            "image_reader_o_proj",
        ):
            assert torch.equal(getattr(restored, name).weight, getattr(original, name).weight)


@pytest.mark.parametrize("parameterization", ["linear", "log"])
def test_shared_projection_image_reader_save_reload_preserves_gains(tmp_path, parameterization):
    from vlm.models import get_dynamic_vlm

    model = _build_vlm(
        separate_image_reader=True,
        separate_image_reader_reuse_native_projections=True,
    )
    model.config.separate_image_reader_gain_parameterization = parameterization
    model.config.separate_image_reader_gain_init = 1.0
    with torch.no_grad():
        for attention in model.model._separate_image_reader_modules:
            attention.image_reader_head_gain.fill_(0.125)
    model.save_pretrained(tmp_path)

    VLMForCausalLM, _ = get_dynamic_vlm(BASE_LM)
    reloaded = VLMForCausalLM.from_pretrained(tmp_path).eval()
    assert reloaded.config.separate_image_reader
    assert reloaded.config.separate_image_reader_reuse_native_projections
    assert reloaded.config.separate_image_reader_gain_parameterization == parameterization
    assert len(reloaded.model._separate_image_reader_modules) == 2
    for original, restored in zip(
        model.model._separate_image_reader_modules,
        reloaded.model._separate_image_reader_modules,
        strict=True,
    ):
        assert torch.equal(restored.image_reader_head_gain, original.image_reader_head_gain)
        assert not hasattr(restored, "image_reader_k_proj")


def test_factorized_image_reader_save_reload_preserves_structure(tmp_path):
    from vlm.models import get_dynamic_vlm

    for reuse_kv, reuse_o in ((False, True), (True, False)):
        run_dir = tmp_path / f"kv-{int(reuse_kv)}-o-{int(reuse_o)}"
        model = _build_vlm(
            separate_image_reader=True,
            separate_image_reader_reuse_native_kv=reuse_kv,
            separate_image_reader_reuse_native_o=reuse_o,
        )
        with torch.no_grad():
            for attention in model.model._separate_image_reader_modules:
                if reuse_o:
                    attention.image_reader_head_gain.fill_(0.125)
                else:
                    attention.image_reader_o_proj.weight.normal_(std=0.01)
        model.save_pretrained(run_dir)

        VLMForCausalLM, _ = get_dynamic_vlm(BASE_LM)
        reloaded = VLMForCausalLM.from_pretrained(run_dir).eval()
        assert reloaded.config.separate_image_reader_reuse_native_kv is reuse_kv
        assert reloaded.config.separate_image_reader_reuse_native_o is reuse_o
        for original, restored in zip(
            model.model._separate_image_reader_modules,
            reloaded.model._separate_image_reader_modules,
            strict=True,
        ):
            assert hasattr(restored, "image_reader_k_proj") is (not reuse_kv)
            assert hasattr(restored, "image_reader_o_proj") is (not reuse_o)
            if reuse_o:
                assert torch.equal(restored.image_reader_head_gain, original.image_reader_head_gain)
            else:
                assert torch.equal(
                    restored.image_reader_o_proj.weight,
                    original.image_reader_o_proj.weight,
                )


def test_separate_image_reader_layer_window_roundtrips(tmp_path):
    from vlm.models import get_dynamic_vlm

    model = _build_vlm(
        separate_image_reader=True,
        separate_image_reader_reuse_native_kv=True,
        separate_image_reader_reuse_native_o=False,
        separate_image_reader_start_layer=2,
        separate_image_reader_end_layer=2,
    )
    model.save_pretrained(tmp_path)

    VLMForCausalLM, _ = get_dynamic_vlm(BASE_LM)
    reloaded = VLMForCausalLM.from_pretrained(tmp_path).eval()
    assert reloaded.config.separate_image_reader_start_layer == 2
    assert reloaded.config.separate_image_reader_end_layer == 2
    assert reloaded.model._separate_image_reader_layer_range == (2, 2)
    assert reloaded.model._separate_image_reader_modules == [reloaded.model.layers[1].self_attn]
    assert not hasattr(reloaded.model.layers[0].self_attn, "image_reader_o_proj")


def test_cross_modal_correction_retrofit_is_exact_and_roundtrips(tmp_path):
    from vlm.models import get_dynamic_vlm

    trained = _build_vlm(
        cross_modal_value_adapter=True,
        cross_modal_value_gate=True,
        cross_modal_logit_adapter=True,
    )
    with torch.no_grad():
        for attention in trained.model._cross_modal_value_adapter_modules:
            attention.cross_modal_value_B.weight.normal_(std=0.01)
            attention.cross_modal_value_log_gate.fill_(-0.5)
            attention.cross_modal_logit_k.normal_(std=0.01)
    trained.save_pretrained(tmp_path / "base")

    VLMForCausalLM, VLMConfig = get_dynamic_vlm(BASE_LM)
    config = VLMConfig.from_pretrained(tmp_path / "base")
    config.cross_modal_correction_adapter = True
    config.cross_modal_correction_rank = 2
    config.cross_modal_correction_alpha = 2
    retrofitted = VLMForCausalLM.from_pretrained(tmp_path / "base", config=config).eval()
    init_cross_modal_correction_adapters(retrofitted.model)

    state = retrofitted.state_dict()
    for key, value in trained.state_dict().items():
        assert torch.equal(state[key], value), f"correction retrofit changed tensor {key}"
    assert all(
        torch.count_nonzero(attention.cross_modal_correction_B.weight) == 0
        for attention in retrofitted.model._cross_modal_value_adapter_modules
    )
    image_batch = dict(
        input_ids=torch.tensor([[-200, 5, 6, 7]]),
        labels=torch.tensor([[-100, 5, 6, 7]]),
        images=[torch.randn(4, PATCH_DIM)],
        image_position_ids=[torch.zeros(4, 2, dtype=torch.long)],
    )
    with torch.inference_mode():
        expected = trained(**image_batch).logits
        identity = retrofitted(**image_batch).logits
    torch.testing.assert_close(identity, expected, rtol=0, atol=0)

    with torch.no_grad():
        for attention in retrofitted.model._cross_modal_value_adapter_modules:
            attention.cross_modal_correction_B.weight.normal_(std=0.01)
    retrofitted.save_pretrained(tmp_path / "corrected")
    reloaded = VLMForCausalLM.from_pretrained(tmp_path / "corrected").eval()
    for original, restored in zip(
        retrofitted.model._cross_modal_value_adapter_modules,
        reloaded.model._cross_modal_value_adapter_modules,
        strict=True,
    ):
        assert torch.equal(
            restored.cross_modal_correction_A.weight,
            original.cross_modal_correction_A.weight,
        )
        assert torch.equal(
            restored.cross_modal_correction_B.weight,
            original.cross_modal_correction_B.weight,
        )


def test_cross_modal_logit_retrofit_preserves_trained_gated_checkpoint(tmp_path):
    from vlm.models import get_dynamic_vlm

    trained = _build_vlm(cross_modal_value_adapter=True, cross_modal_value_gate=True)
    with torch.no_grad():
        for attention in trained.model._cross_modal_value_adapter_modules:
            attention.cross_modal_value_B.weight.normal_(std=0.01)
            attention.cross_modal_value_log_gate.fill_(-0.5)
    trained.save_pretrained(tmp_path)

    VLMForCausalLM, VLMConfig = get_dynamic_vlm(BASE_LM)
    config = VLMConfig.from_pretrained(tmp_path)
    config.cross_modal_logit_adapter = True
    config.cross_modal_logit_rank = 4
    config.cross_modal_logit_alpha = 4
    retrofitted = VLMForCausalLM.from_pretrained(tmp_path, config=config).eval()
    init_cross_modal_logit_adapters(retrofitted.model)

    state = retrofitted.state_dict()
    for key, value in trained.state_dict().items():
        assert torch.equal(state[key], value), f"logit retrofit changed checkpoint tensor {key}"
    for attention in retrofitted.model._cross_modal_value_adapter_modules:
        assert torch.count_nonzero(attention.cross_modal_logit_q) > 0
        assert torch.count_nonzero(attention.cross_modal_logit_k) == 0


def test_cross_modal_value_gate_retrofit_preserves_trained_adapter(tmp_path):
    from vlm.models import get_dynamic_vlm

    trained = _build_vlm(cross_modal_value_adapter=True)
    with torch.no_grad():
        for attention in trained.model._cross_modal_value_adapter_modules:
            attention.cross_modal_value_B.weight.normal_(std=0.01)
    trained.save_pretrained(tmp_path)

    VLMForCausalLM, VLMConfig = get_dynamic_vlm(BASE_LM)
    config = VLMConfig.from_pretrained(tmp_path)
    config.cross_modal_value_gate = True
    retrofitted = VLMForCausalLM.from_pretrained(tmp_path, config=config).eval()
    init_cross_modal_value_gates(retrofitted.model)

    retrofitted_state = retrofitted.state_dict()
    for key, value in trained.state_dict().items():
        assert torch.equal(retrofitted_state[key], value), f"gate retrofit changed tensor {key}"
    assert all(
        attention.cross_modal_value_log_gate.item() == 0.0
        for attention in retrofitted.model._cross_modal_value_adapter_modules
    )


def test_generate_routes_text_query_lora_at_prefill_and_cached_decode():
    from PIL import Image as PIL_Image

    from vlm.inference.eval import generate_response
    from vlm.models import modeling_vlm as mv

    model = _build_vlm(text_query_lora=True)
    processor = _processor()
    image = PIL_Image.new("RGB", (20, 10), (123, 50, 200))
    seen = {"prefill": 0, "decode": 0}
    original = mv._text_query_lora_forward

    def counting_forward(self: Any, hidden_states: Any) -> Any:
        mask = self._text_query_image_mask
        if mask is None:
            seen["decode"] += 1
        elif bool(mask.any()) and bool((mask == 0).any()):
            seen["prefill"] += 1
        return original(self, hidden_states)

    for module in model.model._text_query_lora_modules:
        module.forward = counting_forward.__get__(module, type(module))
    generate_response(model, processor, query="What is this?", images=image, max_new_tokens=3)

    assert seen["prefill"] == len(model.model.layers)
    assert seen["decode"] >= len(model.model.layers)


def test_generate_applies_vision_lora():
    """REGRESSION (nepacap fix 2026-07-13): generate() must apply the routed LoRA at
    inference. lora_B starts at zero (delta 0 == frozen base); after a large lora_B
    perturbation the routed image pathway is materially different, so greedy
    generation MUST diverge. If generate() stops building the routing mask for
    visual_expert_lora, _routed_lora_forward silently runs the frozen base and the
    two outputs go byte-identical — which is exactly the bug this guards."""
    from PIL import Image as PIL_Image

    from vlm.inference.eval import generate_response

    model = _build_vlm(visual_expert_lora=True)
    processor = _processor()
    image = PIL_Image.new("RGB", (20, 10), (123, 50, 200))

    # OFF: zero-B -> the routed delta is 0, i.e. the frozen base LM.
    out_off = generate_response(
        model, processor, query="What is this?", images=image, max_new_tokens=8
    )
    # count how many times the routed delta is actually applied during generate.
    from vlm.models import modeling_vlm as mv

    applied = {"n": 0}
    orig = mv._routed_lora_forward

    def _counting_forward(self: Any, hidden_states: Any) -> Any:
        if self._visual_mask is not None and bool((self._visual_mask != 0).any()):
            applied["n"] += 1
        return orig(self, hidden_states)

    # ON: move lora_B far off zero so the image pathway changes drastically.
    with torch.no_grad():
        for module in model.model._visual_routed_modules:
            module.lora_B.weight.fill_(3.0)

    mv._routed_lora_forward = _counting_forward
    for module in model.model._visual_routed_modules:
        module.forward = mv._routed_lora_forward.__get__(module, type(module))
    try:
        out_on = generate_response(
            model, processor, query="What is this?", images=image, max_new_tokens=8
        )
    finally:
        mv._routed_lora_forward = orig
        for module in model.model._visual_routed_modules:
            module.forward = orig.__get__(module, type(module))

    # the routed delta was applied to image tokens at least once (the fix is live).
    assert applied["n"] > 0, "routed LoRA never applied at generation (the fix regressed)"
    # and it materially changed the generated text (byte-identical == bug is back).
    assert out_on != out_off, "vision-LoRA had no effect at generation"


# ---------------------------------------------------------------------------
# cappa layer: the parallel-caption 4D mask
# ---------------------------------------------------------------------------


def test_build_cappa_parallel_mask_makes_caption_non_causal():
    # L=5: [ctx0, ctx1, ans0, ans1, ans2]; caption = labels != ignore_index.
    ignore = -100
    labels = torch.tensor([[ignore, ignore, 7, 8, 9]])
    attn2d = torch.ones(1, 5, dtype=torch.long)
    parallel = torch.tensor([True])
    mask = build_cappa_parallel_mask(attn2d, labels, parallel, ignore_index=ignore)
    assert mask.shape == (1, 1, 5, 5) and mask.dtype == torch.bool
    m = mask[0, 0]
    # context (image/prompt) rows stay causal.
    assert m[0].tolist() == [True, False, False, False, False]
    assert m[1].tolist() == [True, True, False, False, False]
    # caption rows attend context keys (0,1) + self only, never other caption tokens.
    assert m[2].tolist() == [True, True, True, False, False]
    assert m[3].tolist() == [True, True, False, True, False]
    assert m[4].tolist() == [True, True, False, False, True]
    # the diagonal is always set (SDPA all-masked-row NaN guard).
    assert bool(m.diagonal().all())


def test_build_cappa_parallel_mask_non_parallel_is_plain_causal():
    ignore = -100
    labels = torch.tensor([[ignore, ignore, 7, 8, 9]])
    attn2d = torch.ones(1, 5, dtype=torch.long)
    parallel = torch.tensor([False])  # this sample keeps normal AR causal
    mask = build_cappa_parallel_mask(attn2d, labels, parallel, ignore_index=ignore)
    m = mask[0, 0]
    causal = torch.ones(5, 5, dtype=torch.bool).tril()
    assert torch.equal(m, causal)


def test_build_cappa_parallel_mask_composes_with_image_encoder_mask():
    """CapPa removes caption shortcuts without erasing ARM-C image isolation."""
    ignore = -100
    labels = torch.tensor([[ignore, ignore, ignore, 7, 8]])
    attn2d = torch.ones(1, 5, dtype=torch.long)
    image_blocks = torch.tensor([[-1, 0, 0, -1, -1]])
    base = build_image_encoder_mask(attn2d, image_blocks, text_reads_image=True)

    mask = build_cappa_parallel_mask(base, labels, torch.tensor([True]), ignore_index=ignore)

    # Image rows preserve their bidirectional same-image-only mask exactly.
    assert torch.equal(mask[0, 0, 1], base[0, 0, 1])
    assert torch.equal(mask[0, 0, 2], base[0, 0, 2])
    # Caption rows retain their permitted prefix/image keys + self, but cannot read
    # another caption key.
    assert mask[0, 0, 3].tolist() == [True, True, True, True, False]
    assert mask[0, 0, 4].tolist() == [True, True, True, False, True]


def test_cappa_mask_token_built_only_when_enabled():
    off = _build_vlm()
    assert getattr(off, "cappa_mask_token", None) is None
    on = _build_vlm(cappa_parallel_fraction=0.75)
    tok = on.cappa_mask_token
    assert isinstance(tok, nn.Parameter) and tok.shape == (32,)
    # init_cappa_mask_token seeds it from the mean input embedding (not all-zero).
    assert torch.count_nonzero(tok) > 0


def test_lora_and_cappa_reach_the_optimizer():
    """configure_optimizers SILENTLY DROPS any param group it doesn't map (trainable
    but never stepped). Under a frozen-LM S1 recipe the routed LoRA adapters and the
    CapPa mask token are force-trained; both must also land in the optimizer — the
    LoRA at the LM lr ('model' bucket via is_visual_expert_param), the mask token at
    the connector lr — or the features train nothing."""
    import types

    from vlm.train.optimizer import configure_optimizers
    from vlm.train.set_trainable import set_trainable_params

    model = _build_vlm(visual_expert_lora=True, cappa_parallel_fraction=0.75)
    # frozen-LM S1: base trunk frozen, only connector + the force-trained visual path.
    unfreeze = types.SimpleNamespace(
        train_vision_model=False, train_language_model=False, train_connector=True
    )
    set_trainable_params(model, unfreeze)
    tc = types.SimpleNamespace(
        visual_encoder_lr=1.0,
        visual_encoder_wd=0.01,
        language_model_lr=2.0,
        language_model_wd=0.02,
        connector_lr=3.0,
        connector_wd=0.03,
        visual_aux_head_lr=None,
        visual_aux_head_wd=None,
        learning_rate=9.0,
        exclude_rmsnorm_from_weight_decay=False,
    )
    id_to_name = {id(p): n for n, p in model.named_parameters()}
    assigned = {}
    for group in configure_optimizers(model, tc):
        for p in group["params"]:
            assigned[id_to_name[id(p)]] = group["lr"]

    lora = {n: lr for n, lr in assigned.items() if ".lora_A." in n or ".lora_B." in n}
    assert lora, "routed LoRA adapters silently dropped from the optimizer"
    assert all(lr == tc.language_model_lr for lr in lora.values()), (
        "LoRA adapters must train at the LM lr (the 'model' bucket)"
    )
    cappa = {n: lr for n, lr in assigned.items() if "cappa_mask_token" in n}
    assert cappa, "CapPa mask token silently dropped from the optimizer (never stepped)"
    assert all(lr == tc.connector_lr for lr in cappa.values()), (
        "CapPa mask token must train at the connector lr"
    )


def test_apply_cappa_parallel_is_eval_noop():
    """CapPa is train-only: at inference (self.training=False) it must be a
    bit-identical no-op so decoding stays plain autoregressive."""
    model = _build_vlm(cappa_parallel_fraction=1.0)
    model.eval()
    ie = torch.randn(2, 6, 32)
    labels = torch.tensor([[-100, -100, 3, 4, 5, 6]] * 2)
    attn2d = torch.ones(2, 6, dtype=torch.long)
    out_ie, out_mask = model._apply_cappa_parallel(ie, labels, attn2d)
    assert out_ie is ie and out_mask is attn2d


def test_apply_cappa_parallel_keeps_mask_token_in_graph_when_none_selected(monkeypatch):
    """DeepSpeed ZeRO uneven-participation guard (mirrors the visual-expert routing):
    on a training step whose random draw selects NO example, the [MASK] token must
    STILL enter the autograd graph so it receives a (zero) gradient every rank/step.
    If it were skipped, ranks that happen to select an example would diverge and ZeRO
    asserts on uneven param participation."""
    model = _build_vlm(cappa_parallel_fraction=0.5)
    model.train()
    # Force the per-example draw all-False: torch.rand -> 1.0, and 1.0 < 0.5 is False.
    monkeypatch.setattr(torch, "rand", lambda *a, **k: torch.ones(*a, **k))
    ie = torch.randn(2, 6, 32)
    labels = torch.tensor([[-100, -100, 3, 4, 5, 6]] * 2)
    attn2d = torch.ones(2, 6, dtype=torch.long)
    out_ie, out_mask = model._apply_cappa_parallel(ie, labels, attn2d)
    # Inputs are numerically unchanged (no example masked) ...
    assert torch.equal(out_ie, ie)
    # ... but the mask token is in the graph: backward gives it a (zero) gradient.
    model.cappa_mask_token.grad = None
    out_ie.sum().backward()
    assert model.cappa_mask_token.grad is not None, (
        "CapPa [MASK] token skipped the graph on an all-unselected batch (uneven ZeRO)"
    )
    assert torch.count_nonzero(model.cappa_mask_token.grad) == 0
    # The 4D mask reduces to the plain causal+padding mask (behavior preserved).
    assert out_mask.shape == (2, 1, 6, 6)
    causal = torch.ones(6, 6, dtype=torch.bool).tril()
    assert torch.equal(out_mask[0, 0], causal)


def test_visual_lora_and_mot_attention_expert_are_mutually_exclusive():
    """The full-untie MoT attention expert and the routed LoRA both override the
    instance forward of the SAME q/k/v/o projections. Installing LoRA on a leaf that
    already carries a MoT sibling would silently replace its routed forward (dropping
    the sibling from the graph -> no gradient, uneven ZeRO participation), so
    install_visual_lora must refuse rather than clobber it."""
    from vlm.models.modeling_vlm import install_visual_experts

    cfg = _tiny_qwen3_config()
    torch.manual_seed(0)
    model = M.Qwen3Model(cfg)
    # MoT attention expert on q/k/v/o only (no ffn/norm sibling) so the overlap with
    # the LoRA targets is exactly the attention projections.
    cfg.visual_expert = True
    cfg.visual_expert_ffn = False
    cfg.visual_expert_norm = False
    cfg.visual_expert_attention = True
    cfg.visual_expert_layers = None
    install_visual_experts(model, cfg)
    # LoRA targeting the same projections must be rejected, not silently clobber them.
    cfg.visual_expert_lora = True
    cfg.visual_lora_rank = 4
    cfg.visual_lora_alpha = 8
    cfg.visual_lora_targets = ["q_proj", "k_proj", "v_proj", "o_proj"]
    with pytest.raises(ValueError, match="mutually exclusive"):
        install_visual_lora(model, cfg)


def test_visual_lora_and_mot_ffn_expert_are_mutually_exclusive():
    """LoRA on a text-path FFN projection is discarded for image tokens when the
    parent MLP routes them through its full-untie visual sibling."""
    from vlm.models.modeling_vlm import install_visual_experts

    cfg = _tiny_qwen3_config()
    torch.manual_seed(0)
    model = M.Qwen3Model(cfg)
    cfg.visual_expert = True
    cfg.visual_expert_ffn = True
    cfg.visual_expert_norm = False
    cfg.visual_expert_attention = False
    cfg.visual_expert_layers = None
    install_visual_experts(model, cfg)
    cfg.visual_expert_lora = True
    cfg.visual_lora_rank = 4
    cfg.visual_lora_alpha = 8
    cfg.visual_lora_targets = ["gate_proj", "up_proj", "down_proj"]
    with pytest.raises(ValueError, match="mutually exclusive"):
        install_visual_lora(model, cfg)
