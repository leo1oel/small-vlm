"""Tests for the three independently-toggleable per-decoder-layer visual experts
(EVEv2 "divide-and-conquer" / Mono-InternVL / BREEN; spec 2026-06-14): the FFN
expert (`mlp.mlp_visual`), the norm expert (`input_layernorm`/
`post_attention_layernorm` -> `.norm_visual`) and the attention expert
(`self_attn.{q,k,v,o}_proj.proj_visual`).

Two layers:
  * unit  — install/route/init/gate on a tiny raw Qwen3 backbone (fast, no VLM):
            independent toggling, routes ONLY vision(+query) tokens, init_from_text
            step-0 identity, near-identity gate, param classification.
  * model — a tiny CPU encoder-free VLM: experts wire from config at build, the
            text path stays bit-identical when init_from_text + gate off, and a
            save -> reload round-trip rebuilds the same experts and generates
            identically (train/infer parity; exercises the attention expert
            through KV-cache decode).
"""

from pathlib import Path
from typing import Any

import pytest
import torch
import torch.nn as nn
from transformers import AutoConfig, AutoTokenizer
from transformers.models.qwen3 import modeling_qwen3 as M

from vlm.models.modeling_vlm import (
    VisualResidualBridge,
    init_visual_expert_gates,
    init_visual_experts_from_text,
    init_visual_residual_bridge,
    install_dual_visual_ffn,
    install_role_separated_attention,
    install_serialized_visual_write_read,
    install_visual_experts,
    install_visual_write_before_read,
    is_visual_expert_param,
)

BASE_LM = "Qwen/Qwen3-0.6B"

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
        head_dim=8,  # 4*8=32==hidden here; o_proj.in_features still read directly
        vocab_size=64,
        max_position_embeddings=128,
    )


def _build_tiny_lm(
    *,
    ffn: bool = False,
    norm: bool = False,
    attention: bool = False,
    gate: bool = False,
    layers: list[int] | None = None,
    enabled: bool = True,
    dual_ffn: bool = False,
    write_before_read: bool = False,
    message_only: bool = False,
    role_separated_attention: bool = False,
    serialized_write_read: bool = False,
    shared_down_projection: bool = False,
) -> Any:
    """A 2-layer Qwen3 backbone with the requested experts installed + init."""
    cfg = _tiny_qwen3_config()
    torch.manual_seed(0)
    model = M.Qwen3Model(cfg)
    cfg.visual_expert = enabled
    cfg.visual_expert_ffn = ffn
    cfg.visual_expert_shared_down_projection = shared_down_projection
    cfg.visual_expert_dual_ffn = dual_ffn
    cfg.visual_expert_norm = norm
    cfg.visual_expert_attention = attention
    cfg.visual_expert_role_separated_attention = role_separated_attention
    cfg.visual_expert_gate = gate
    cfg.visual_expert_layers = layers
    cfg.visual_expert_write_before_read = write_before_read
    cfg.visual_expert_serialized_write_read = serialized_write_read
    cfg.visual_expert_message_only = message_only
    install_visual_experts(model, cfg)
    install_dual_visual_ffn(model, cfg)
    install_role_separated_attention(model, cfg)
    install_visual_write_before_read(model, cfg)
    install_serialized_visual_write_read(model, cfg)
    init_visual_experts_from_text(model)
    if gate:
        init_visual_expert_gates(model)
    return model


def _siblings_of(model: Any, attr: str) -> list[nn.Module]:
    return [
        m for m in getattr(model, "_visual_routed_modules", []) if m._visual_sibling_attr == attr
    ]


def test_disabled_installs_nothing():
    model = _build_tiny_lm(enabled=False, ffn=True, norm=True, attention=True)
    assert not getattr(model, "_visual_routed_modules", [])
    # no module gained the routing override
    assert not any(getattr(m, "_visual_expert_installed", False) for m in model.modules())


@pytest.mark.parametrize(
    ("ffn", "norm", "attention", "exp_ffn", "exp_norm", "exp_attn"),
    [
        (True, False, False, 2, 0, 0),  # 2 layers x 1 mlp
        (False, True, False, 0, 4, 0),  # 2 layers x 2 norms
        (False, False, True, 0, 0, 8),  # 2 layers x 4 projections
        (True, True, True, 2, 4, 8),  # all three, independent
    ],
)
def test_experts_toggle_independently(ffn, norm, attention, exp_ffn, exp_norm, exp_attn):
    model = _build_tiny_lm(ffn=ffn, norm=norm, attention=attention)
    assert len(_siblings_of(model, "mlp_visual")) == exp_ffn
    assert len(_siblings_of(model, "norm_visual")) == exp_norm
    assert len(_siblings_of(model, "proj_visual")) == exp_attn
    # exactly the requested sublayers carry the override, nothing else
    assert len(model._visual_routed_modules) == exp_ffn + exp_norm + exp_attn


def test_layers_selects_subset():
    model = _build_tiny_lm(ffn=True, norm=True, attention=True, layers=[1])
    # only layer 1 -> 1 mlp + 2 norms + 4 projections
    assert len(_siblings_of(model, "mlp_visual")) == 1
    assert len(_siblings_of(model, "norm_visual")) == 2
    assert len(_siblings_of(model, "proj_visual")) == 4
    assert not getattr(model.layers[0].mlp, "_visual_expert_installed", False)
    assert getattr(model.layers[1].mlp, "_visual_expert_installed", False)


@pytest.mark.parametrize("which", ["ffn", "norm", "attention"])
def test_init_from_text_is_step0_identity(which):
    """After init_from_text (gate off) the visual sibling == the text sublayer, so
    routing any token through it is a no-op vs the text path."""
    model = _build_tiny_lm(**{which: True})
    for module in model._visual_routed_modules:
        sibling = getattr(module, module._visual_sibling_attr)
        text_sd = {
            k: v
            for k, v in module.state_dict().items()
            if not k.startswith(f"{module._visual_sibling_attr}.")
            and not k.startswith("expert_gate")
        }
        sib_sd = sibling.state_dict()
        assert set(sib_sd) == set(text_sd)
        for k in sib_sd:
            assert torch.equal(sib_sd[k], text_sd[k]), f"{which}:{k} sibling != text after init"
        # forward identity: routing with an all-vision mask == the text path
        in_dim = module.in_features if isinstance(module, nn.Linear) else HID
        x = torch.randn(2, 5, in_dim)
        module._visual_mask = None
        text_out = module(x)
        module._visual_mask = torch.ones(2, 5, 1)
        vis_out = module(x)
        assert torch.allclose(text_out, vis_out, atol=1e-6)


def test_shared_down_ffn_routes_visual_gate_up_through_text_writer():
    model = _build_tiny_lm(ffn=True, shared_down_projection=True)
    mlp = model.layers[0].mlp
    assert set(mlp.mlp_visual.state_dict()) == {
        "gate_proj.weight",
        "up_proj.weight",
    }
    assert not any("mlp_visual.down_proj" in name for name, _ in model.named_parameters())

    with torch.no_grad():
        mlp.mlp_visual.gate_proj.weight.add_(0.5)
    hidden = torch.randn(2, 4, HID, requires_grad=True)
    mask = torch.zeros(2, 4, 1)
    mask[:, :2] = 1
    mlp._visual_mask = None
    text = mlp(hidden)
    visual = mlp.down_proj(mlp.mlp_visual(hidden))
    mlp._visual_mask = mask
    actual = mlp(hidden)
    expected = torch.where(mask.bool(), visual, text)
    torch.testing.assert_close(actual, expected)
    torch.testing.assert_close(actual[:, 2:], text[:, 2:])
    assert not torch.equal(actual[:, :2], text[:, :2])

    actual.sum().backward()
    assert mlp.mlp_visual.gate_proj.weight.grad is not None
    assert mlp.mlp_visual.up_proj.weight.grad is not None
    assert mlp.down_proj.weight.grad is not None


@pytest.mark.parametrize("conflict", ["norm", "attention", "gate", "dual_ffn"])
def test_shared_down_ffn_rejects_stacked_expert_structures(conflict):
    with pytest.raises(ValueError, match="shared visual down projection"):
        _build_tiny_lm(
            ffn=True,
            shared_down_projection=True,
            **{conflict: True},
        )


@pytest.mark.parametrize("which", ["ffn", "norm", "attention"])
def test_routes_only_vision_tokens(which):
    """Per-token mask: vision tokens use the (perturbed) visual sibling, text
    tokens are bit-identical to the no-expert text path."""
    model = _build_tiny_lm(**{which: True})
    for module in model._visual_routed_modules:
        sibling = getattr(module, module._visual_sibling_attr)
        with torch.no_grad():  # make the visual sibling differ from text
            for p in sibling.parameters():
                p.add_(1.0)
        in_dim = module.in_features if isinstance(module, nn.Linear) else HID
        x = torch.randn(2, 6, in_dim)
        module._visual_mask = None
        text_out = module(x)
        # token 0 vision, tokens 1.. text
        mask = torch.zeros(2, 6, 1)
        mask[:, 0, :] = 1.0
        module._visual_mask = mask
        mixed = module(x)
        assert torch.allclose(mixed[:, 1:], text_out[:, 1:], atol=1e-6), "text tokens perturbed"
        assert not torch.allclose(mixed[:, 0], text_out[:, 0]), "vision token not routed"
        # mask=None and all-zero mask both collapse to the text path
        module._visual_mask = torch.zeros(2, 6, 1)
        assert torch.allclose(module(x), text_out, atol=1e-6)


def test_role_separated_attention_isolates_writer_and_reader_parameters():
    """Writer projections affect image queries only; reader projections affect
    text queries only, even though both query types share one attention layer."""
    model = _build_tiny_lm(attention=True, role_separated_attention=True)
    attention = model.layers[0].self_attn
    hidden = torch.randn(1, 6, HID)
    image_mask = torch.zeros(1, 6, 1)
    image_mask[:, :2] = 1
    positions = torch.arange(6).unsqueeze(0)
    position_embeddings = model.rotary_emb(hidden, positions)
    allow = torch.ones(1, 1, 6, 6, dtype=torch.bool)

    def run() -> torch.Tensor:
        attention._cross_modal_value_image_mask = image_mask
        attention._cross_modal_value_cached_key_mask = None
        attention._role_separated_writer_cached_keys = None
        attention._role_separated_writer_cached_values = None
        with torch.no_grad():
            return attention(
                hidden,
                position_embeddings=position_embeddings,
                attention_mask=allow,
                past_key_values=None,
            )[0]

    baseline = run()
    stock = _build_tiny_lm(attention=True)
    stock.load_state_dict(model.state_dict())
    stock_attention = stock.layers[0].self_attn
    for projection in (
        stock_attention.q_proj,
        stock_attention.k_proj,
        stock_attention.v_proj,
        stock_attention.o_proj,
    ):
        projection._visual_mask = image_mask
    with torch.no_grad():
        stock_output = stock_attention(
            hidden,
            position_embeddings=position_embeddings,
            attention_mask=allow,
            past_key_values=None,
        )[0]
    torch.testing.assert_close(baseline, stock_output, rtol=0, atol=0)

    with torch.no_grad():
        for projection in (
            attention.q_proj,
            attention.k_proj,
            attention.v_proj,
            attention.o_proj,
        ):
            projection.proj_visual.weight.add_(0.1)
    changed_writer = run()
    torch.testing.assert_close(changed_writer[:, 2:], baseline[:, 2:], rtol=0, atol=0)
    assert not torch.equal(changed_writer[:, :2], baseline[:, :2])

    with torch.no_grad():
        attention.k_proj.weight.add_(0.1)
    changed_reader = run()
    torch.testing.assert_close(changed_reader[:, :2], changed_writer[:, :2], rtol=0, atol=0)
    assert not torch.equal(changed_reader[:, 2:], changed_writer[:, 2:])


@pytest.mark.parametrize("experts", [dict(ffn=True, norm=True), dict(attention=True)])
def test_serialized_write_read_preserves_image_only_stage1_and_parameter_count(experts):
    """Pure images still execute exactly one ordinary Stage-1 block per layer."""
    baseline = _build_tiny_lm(**experts)
    serialized = _build_tiny_lm(**experts, serialized_write_read=True)
    serialized.load_state_dict(baseline.state_dict())
    assert serialized.state_dict().keys() == baseline.state_dict().keys()

    hidden = torch.randn(1, 6, HID)
    image_mask = torch.ones(1, 6, 1)
    for model in (baseline, serialized):
        for module in model._visual_routed_modules:
            module._visual_mask = image_mask
    with torch.no_grad():
        expected = baseline(inputs_embeds=hidden, use_cache=False).last_hidden_state
        actual = serialized(inputs_embeds=hidden, use_cache=False).last_hidden_state
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)


@pytest.mark.parametrize("attention", [False, True])
def test_serialized_write_read_exposes_complete_visual_block_to_same_layer_text(attention):
    """The schedule, unlike stock ARM-C, exposes the Visual FFN write immediately."""
    experts = dict(attention=True) if attention else dict(ffn=True, norm=True)
    baseline = _build_tiny_lm(**experts)
    serialized = _build_tiny_lm(**experts, serialized_write_read=True)
    serialized.load_state_dict(baseline.state_dict())
    image_mask = torch.zeros(1, 6, 1)
    image_mask[:, :2] = 1
    hidden = torch.randn(1, 6, HID)
    positions = torch.arange(6).unsqueeze(0)
    allow = torch.ones(1, 1, 6, 6, dtype=torch.bool)

    def run(model: Any) -> torch.Tensor:
        layer = model.layers[0]
        for module in model._visual_routed_modules:
            module._visual_mask = image_mask
        position_embeddings = model.rotary_emb(hidden, positions)
        with torch.no_grad():
            return layer(
                hidden,
                position_embeddings=position_embeddings,
                attention_mask=allow,
                past_key_values=None,
                use_cache=False,
            )

    baseline_before = run(baseline)
    serialized_before = run(serialized)
    with torch.no_grad():
        for model in (baseline, serialized):
            writer = (
                model.layers[0].self_attn.o_proj.proj_visual
                if attention
                else model.layers[0].mlp.mlp_visual
            )
            for parameter in writer.parameters():
                parameter.add_(0.1)
    baseline_after = run(baseline)
    serialized_after = run(serialized)
    torch.testing.assert_close(baseline_after[:, 2:], baseline_before[:, 2:], rtol=0, atol=0)
    assert not torch.equal(serialized_after[:, 2:], serialized_before[:, 2:])


def test_serialized_arm_e_cached_decode_matches_full_and_writer_receives_gradient():
    from transformers import DynamicCache

    model = _build_tiny_lm(attention=True, serialized_write_read=True).eval()
    hidden = torch.randn(1, 7, HID, requires_grad=True)
    mask = torch.zeros(1, 7, 1)
    mask[:, :3] = 1
    # Prefix image block is bidirectional; images never read caption rows.
    allow = torch.ones(7, 7, dtype=torch.bool).tril()
    allow[:3, :3] = True
    for module in model._visual_routed_modules:
        module._visual_mask = mask
    full = model(
        inputs_embeds=hidden, attention_mask=allow[None, None], use_cache=False
    ).last_hidden_state
    full[:, -1].square().sum().backward()
    assert model.layers[0].self_attn.o_proj.proj_visual.weight.grad.abs().sum() > 0
    cache = DynamicCache(config=model.config)
    with torch.no_grad():
        for module in model._visual_routed_modules:
            module._visual_mask = mask[:, :6]
        model(
            inputs_embeds=hidden[:, :6],
            attention_mask=allow[None, None, :6, :6],
            past_key_values=cache,
            use_cache=True,
        )
        assert cache.get_seq_length() == 6
        for module in model._visual_routed_modules:
            module._visual_mask = None
        step = model(
            inputs_embeds=hidden[:, 6:],
            position_ids=torch.tensor([[6]]),
            attention_mask=allow[None, None, 6:],
            past_key_values=cache,
            use_cache=True,
        ).last_hidden_state
    assert cache.get_seq_length() == 7
    torch.testing.assert_close(step[:, 0], full[:, -1], atol=1e-5, rtol=1e-5)


def test_gate_near_identity_and_input_dims():
    model = _build_tiny_lm(ffn=True, norm=True, attention=True, gate=True)
    for module in model._visual_routed_modules:
        assert module._expert_gate
        for gname in ("expert_gate_text", "expert_gate_visual"):
            g = getattr(module, gname)
            # gate consumes the module input: in_features for a projection,
            # hidden for FFN/norm. o_proj differs in general (here head_dim*heads).
            expected_in = module.in_features if isinstance(module, nn.Linear) else HID
            assert g.in_features == expected_in and g.out_features == 1
            assert torch.allclose(g.bias, torch.full_like(g.bias, 4.0))
            assert torch.allclose(g.weight, torch.zeros_like(g.weight))


def test_gate_off_is_bit_identical_baseline():
    """Ungated + init_from_text routing must equal the unrouted backbone exactly."""
    plain = M.Qwen3Model(_tiny_qwen3_config())
    expert = _build_tiny_lm(ffn=True, norm=True, attention=True, gate=False)
    expert.load_state_dict(
        {k: v for k, v in plain.state_dict().items()}, strict=False
    )  # share text weights
    init_visual_experts_from_text(expert)  # re-copy text -> visual after the load
    ids = torch.randint(0, 64, (2, 7))
    with torch.no_grad():
        ref = plain(input_ids=ids).last_hidden_state
        # drive an all-vision mask through every expert: still identity (visual==text)
        for m in expert._visual_routed_modules:
            m._visual_mask = torch.ones(2, 7, 1)
        got = expert(input_ids=ids).last_hidden_state
    assert torch.allclose(ref, got, atol=1e-5)


def test_write_before_read_opens_same_layer_visual_to_text_gradient() -> None:
    standard = _build_tiny_lm(ffn=True, norm=True)
    corrected = _build_tiny_lm(ffn=True, norm=True, write_before_read=True)
    assert sum(parameter.numel() for parameter in standard.parameters()) == sum(
        parameter.numel() for parameter in corrected.parameters()
    )
    image_mask = torch.zeros(1, 6, 1)
    image_mask[:, :2] = 1
    inputs = torch.randn(1, 6, HID)

    def run(model: Any, mask: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        model.zero_grad(set_to_none=True)
        for module in model._visual_routed_modules:
            module._visual_mask = mask
        output = model(inputs_embeds=inputs, use_cache=False).last_hidden_state
        output[:, 2:].square().mean().backward()
        gradient = model.layers[-1].mlp.mlp_visual.down_proj.weight.grad
        assert gradient is not None
        return output.detach(), gradient.detach()

    _, standard_gradient = run(standard, image_mask)
    _, corrected_gradient = run(corrected, image_mask)
    assert torch.count_nonzero(standard_gradient) == 0
    assert torch.count_nonzero(corrected_gradient) > 0

    zero_mask = torch.zeros_like(image_mask)
    standard_output, _ = run(standard, zero_mask)
    corrected_output, _ = run(corrected, zero_mask)
    assert torch.equal(corrected_output, standard_output), "text-only path changed"


def test_dual_visual_ffn_writes_before_attention_and_preserves_text_only_path() -> None:
    model = _build_tiny_lm(ffn=True, norm=True, dual_ffn=True)
    assert len(model._dual_visual_ffn_layers) == len(model.layers)
    for layer in model.layers:
        assert hasattr(layer, "pre_attention_visual_ffn")
        assert hasattr(layer, "pre_attention_visual_ffn_layernorm")
        assert torch.equal(
            layer.pre_attention_visual_ffn.gate_proj.weight,
            layer.mlp.gate_proj.weight,
        )
        assert torch.equal(
            layer.pre_attention_visual_ffn_layernorm.weight,
            layer.post_attention_layernorm.weight,
        )

    hidden = torch.randn(1, 6, HID)
    image_mask = torch.zeros(1, 6, 1)
    image_mask[:, :2] = 1

    def run(mask: torch.Tensor) -> torch.Tensor:
        for module in model._visual_routed_modules:
            module._visual_mask = mask
        with torch.no_grad():
            return model(inputs_embeds=hidden, use_cache=False).last_hidden_state

    mixed_before = run(image_mask)
    text_only_before = run(torch.zeros_like(image_mask))
    with torch.no_grad():
        for layer in model.layers:
            for parameter in layer.pre_attention_visual_ffn.parameters():
                parameter.add_(0.1)
    mixed_after = run(image_mask)
    text_only_after = run(torch.zeros_like(image_mask))

    assert not torch.equal(mixed_after[:, 2:], mixed_before[:, 2:])
    torch.testing.assert_close(text_only_after, text_only_before, rtol=0, atol=0)


def test_message_only_removes_direct_visual_delta_but_keeps_attention_effect() -> None:
    wbr = _build_tiny_lm(ffn=True, norm=True, write_before_read=True)
    message_only = _build_tiny_lm(
        ffn=True,
        norm=True,
        write_before_read=True,
        message_only=True,
    )
    assert sum(parameter.numel() for parameter in wbr.parameters()) == sum(
        parameter.numel() for parameter in message_only.parameters()
    )
    image_mask = torch.zeros(1, 5, 1)
    image_mask[:, :2] = 1
    hidden = torch.randn(1, 5, HID)
    positions = torch.arange(5).unsqueeze(0)
    attention_mask = torch.zeros(1, 1, 5, 5)

    def run(model: Any) -> torch.Tensor:
        for module in model._visual_routed_modules:
            module._visual_mask = image_mask
        position_embeddings = model.rotary_emb(hidden, positions)
        return model.layers[0](
            hidden,
            attention_mask=attention_mask,
            position_ids=positions,
            position_embeddings=position_embeddings,
            use_cache=False,
        )

    with torch.no_grad():
        visual_delta = wbr.layers[0].mlp.mlp_visual(
            wbr.layers[0].post_attention_layernorm.norm_visual(hidden)
        )
        expected_direct_delta = visual_delta * image_mask
        wbr_output = run(wbr)
        message_output = run(message_only)

    torch.testing.assert_close(wbr_output - message_output, expected_direct_delta)
    assert torch.count_nonzero(message_output[:, 2:] - hidden[:, 2:]) > 0
    assert message_only.layers[0]._visual_message_only_delta is None


def test_is_visual_expert_param_classification():
    model = _build_tiny_lm(ffn=True, norm=True, attention=True, gate=True)
    names = [n for n, _ in model.named_parameters()]
    flagged = [n for n in names if is_visual_expert_param(n)]
    assert any(".mlp_visual." in n for n in flagged)
    assert any(".norm_visual." in n for n in flagged)
    assert any(".proj_visual." in n for n in flagged)
    assert any("expert_gate" in n for n in flagged)
    # the shared (text) sublayers are NOT flagged
    assert not is_visual_expert_param("layers.0.mlp.gate_proj.weight")
    assert not is_visual_expert_param("layers.0.input_layernorm.weight")
    assert not is_visual_expert_param("layers.0.self_attn.q_proj.weight")


# ---------------------------------------------------------------------------
# model layer: tiny CPU encoder-free VLM (config -> build -> reload parity)
# ---------------------------------------------------------------------------

VISION_DIALS = dict(patch_size=4, pooling_kernel_size=1, max_soft_tokens=16)
PATCH_DIM = (4 * 1) ** 2 * 3  # 48


def _tiny_vlm_config_kwargs(**visual_expert: Any) -> dict:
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
    # flat visual_expert.* fields (normally set by vlm.load_model)
    kwargs["visual_expert"] = visual_expert.get("enabled", False)
    kwargs["visual_expert_ffn"] = visual_expert.get("ffn", True)
    kwargs["visual_expert_shared_down_projection"] = visual_expert.get(
        "shared_down_projection", False
    )
    kwargs["visual_expert_dual_ffn"] = visual_expert.get("dual_ffn", False)
    kwargs["visual_expert_norm"] = visual_expert.get("norm", False)
    kwargs["visual_expert_attention"] = visual_expert.get("attention", False)
    kwargs["visual_expert_role_separated_attention"] = visual_expert.get(
        "role_separated_attention", False
    )
    kwargs["visual_expert_gate"] = visual_expert.get("gate", False)
    kwargs["visual_expert_layers"] = visual_expert.get("layers", None)
    kwargs["visual_expert_init_from_text"] = visual_expert.get("init_from_text", True)
    kwargs["visual_expert_write_before_read"] = visual_expert.get("write_before_read", False)
    kwargs["visual_expert_serialized_write_read"] = visual_expert.get(
        "serialized_write_read", False
    )
    kwargs["visual_expert_message_only"] = visual_expert.get("message_only", False)
    return kwargs


def _build_vlm(**visual_expert: Any) -> Any:
    from vlm.models import get_dynamic_vlm

    VLMForCausalLM, VLMConfig = get_dynamic_vlm(BASE_LM)
    config = VLMConfig(**_tiny_vlm_config_kwargs(**visual_expert))
    torch.manual_seed(0)
    model = VLMForCausalLM(config)
    # mirror vlm.load_model's fresh-build init steps for the experts
    if config.visual_expert and config.visual_expert_init_from_text:
        init_visual_experts_from_text(model.model)
    if config.visual_expert and config.visual_expert_gate:
        init_visual_expert_gates(model.model)
    model.eval()
    return model


def _build_bridge_vlm(*, layer: int = 2) -> Any:
    """Tiny VLM carrying only the image-only residual bridge."""
    from vlm.models import get_dynamic_vlm

    VLMForCausalLM, VLMConfig = get_dynamic_vlm(BASE_LM)
    kwargs = _tiny_vlm_config_kwargs(enabled=False)
    kwargs["visual_residual_bridge"] = True
    kwargs["visual_residual_bridge_layer"] = layer
    config = VLMConfig(**kwargs)
    torch.manual_seed(0)
    model = VLMForCausalLM(config)
    init_visual_residual_bridge(model)
    return model


def test_full_model_installs_three_experts():
    model = _build_vlm(enabled=True, ffn=True, norm=True, attention=True, gate=True)
    routed = model.model._visual_routed_modules
    assert len([m for m in routed if m._visual_sibling_attr == "mlp_visual"]) == 2
    assert len([m for m in routed if m._visual_sibling_attr == "norm_visual"]) == 4
    assert len([m for m in routed if m._visual_sibling_attr == "proj_visual"]) == 8
    assert all(m._expert_gate for m in routed)
    # the expert/gate params are present in the serialized state_dict
    sd = model.state_dict()
    assert any(".mlp_visual." in k for k in sd)
    assert any(".norm_visual." in k for k in sd)
    assert any(".proj_visual." in k for k in sd)
    assert any("expert_gate" in k for k in sd)


def test_shared_down_full_model_save_reload_preserves_structure(tmp_path: Path):
    from vlm.models import get_dynamic_vlm

    model = _build_vlm(enabled=True, ffn=True, shared_down_projection=True)
    assert model.config.visual_expert_shared_down_projection
    assert not any("mlp_visual.down_proj" in name for name in model.state_dict())
    checkpoint = tmp_path / "shared-down"
    model.save_pretrained(checkpoint)

    VLMForCausalLM, _ = get_dynamic_vlm(BASE_LM)
    reloaded = VLMForCausalLM.from_pretrained(checkpoint)
    assert reloaded.config.visual_expert_shared_down_projection
    assert len(reloaded.model._visual_routed_modules) == 2
    assert not any("mlp_visual.down_proj" in name for name in reloaded.state_dict())
    for name, tensor in model.state_dict().items():
        torch.testing.assert_close(reloaded.state_dict()[name], tensor)


def test_text_forward_bit_identical_when_initfromtext_gate_off():
    """A full VLM with all three experts on (init_from_text, gate off) produces
    the same text-only logits as the same backbone with the experts off."""
    expert = _build_vlm(enabled=True, ffn=True, norm=True, attention=True, gate=False)
    baseline = _build_vlm(enabled=False)
    # give the baseline the expert model's shared (non-expert) weights
    shared = {k: v for k, v in expert.state_dict().items() if not is_visual_expert_param(k)}
    missing, unexpected = baseline.load_state_dict(shared, strict=False)
    assert not unexpected, f"unexpected keys loading shared weights: {unexpected[:3]}"
    ids = torch.randint(0, 100, (1, 8))
    with torch.no_grad():
        lo_expert = expert(input_ids=ids).logits
        lo_base = baseline(input_ids=ids).logits
    assert torch.allclose(lo_expert, lo_base, atol=1e-5)


@pytest.mark.parametrize("serialized", [False, True])
def test_generate_save_reload_parity(tmp_path: Path, require_deepspeed: None, serialized):
    """Experts serialize into config.json + weights; a reloaded checkpoint rebuilds
    the same experts and generates identically (train/infer parity). The greedy
    image generation also drives the attention expert through KV-cache decode."""
    from PIL import Image as PIL_Image

    from vlm.inference.eval import generate_response
    from vlm.models import VLMProcessor
    from vlm.models.image_processing_raw import RawImageProcessor

    model = _build_vlm(
        enabled=True,
        ffn=not serialized,
        norm=not serialized,
        attention=True,
        gate=not serialized,
        serialized_write_read=serialized,
    )
    processor = VLMProcessor(
        image_processor=RawImageProcessor(**VISION_DIALS),
        tokenizer=AutoTokenizer.from_pretrained(BASE_LM),
    )
    image = PIL_Image.new("RGB", (20, 10), (123, 50, 200))
    out1 = generate_response(
        model, processor, query="What is this?", images=image, max_new_tokens=4
    )

    ckpt = tmp_path / "ckpt"
    model.save_pretrained(ckpt)
    processor.save_pretrained(ckpt)

    from vlm.models import get_dynamic_vlm

    VLMForCausalLM, _ = get_dynamic_vlm(BASE_LM)
    reloaded = VLMForCausalLM.from_pretrained(ckpt)
    reloaded.eval()
    # config persisted the toggles, install rebuilt the same experts at load
    assert reloaded.config.visual_expert_norm == (not serialized)
    assert reloaded.config.visual_expert_attention
    assert reloaded.config.visual_expert_serialized_write_read == serialized
    routed = reloaded.model._visual_routed_modules
    assert len(routed) == (8 if serialized else 2 + 4 + 8)
    assert all(m._expert_gate == (not serialized) for m in routed)
    out2 = generate_response(
        reloaded, processor, query="What is this?", images=image, max_new_tokens=4
    )
    assert out1 == out2


def test_visual_residual_bridge_zero_init_and_image_only_rows():
    """Step zero is exact; after an update only selected rows change at layer 2."""
    model = _build_bridge_vlm(layer=2).eval()
    hidden = torch.randn(1, 6, HID)
    image_mask = torch.zeros(1, 6, 1)
    image_mask[:, 1:3] = 1

    model._set_visual_bridge_mask(None)
    with torch.no_grad():
        reference = model.model(inputs_embeds=hidden, use_cache=False).last_hidden_state
    model._set_visual_bridge_mask(image_mask)
    with torch.no_grad():
        step_zero = model.model(inputs_embeds=hidden, use_cache=False).last_hidden_state
    assert torch.equal(step_zero, reference)

    with torch.no_grad():
        model.visual_residual_bridge.weight.copy_(torch.eye(HID) * 0.25)
        adapted = model.model(inputs_embeds=hidden, use_cache=False).last_hidden_state
    text = ~image_mask.squeeze(-1).bool()
    image = image_mask.squeeze(-1).bool()
    assert torch.equal(adapted[text], reference[text])
    assert not torch.equal(adapted[image], reference[image])


def test_visual_residual_bridge_only_ce_gradient_and_checkpointing():
    """Checkpoint recompute re-runs the persistent hook; only W receives CE grad."""
    from vlm.train.set_trainable import apply_visual_residual_bridge_only

    model = _build_bridge_vlm(layer=1)
    model.gradient_checkpointing_enable()
    model.train()
    model.config.use_cache = False
    stats = apply_visual_residual_bridge_only(model)

    hidden = torch.randn(2, 7, HID, requires_grad=True)
    image_mask = torch.zeros(2, 7, 1)
    image_mask[:, :3] = 1
    model._set_visual_bridge_mask(image_mask)
    output = model.model(inputs_embeds=hidden, use_cache=False).last_hidden_state
    logits = model.lm_head(output[:, :-1])
    labels = torch.randint(0, logits.shape[-1], logits.shape[:2])
    torch.nn.functional.cross_entropy(logits.flatten(0, 1), labels.flatten()).backward()

    bridge = model.visual_residual_bridge.weight
    assert bridge.grad is not None and float(bridge.grad.abs().sum()) > 0
    assert bridge.numel() == HID**2
    assert VisualResidualBridge(1024, 1e-6).weight.numel() == 1_048_576
    assert {name for name, parameter in model.named_parameters() if parameter.requires_grad} == {
        "visual_residual_bridge.weight"
    }
    assert all(
        parameter.grad is None
        for name, parameter in model.named_parameters()
        if name != "visual_residual_bridge.weight"
    )
    component = stats["components"]["visual_residual_bridge"][""]
    assert component == (HID**2, HID**2)


def test_visual_residual_bridge_save_reload_and_old_checkpoint_compatibility(tmp_path: Path):
    from vlm.models import get_dynamic_vlm

    model = _build_bridge_vlm(layer=2).eval()
    with torch.no_grad():
        model.visual_residual_bridge.weight.normal_(std=0.01)
    hidden = torch.randn(1, 5, HID)
    mask = torch.tensor([[[1], [1], [0], [0], [0]]], dtype=torch.float32)
    model._set_visual_bridge_mask(mask)
    with torch.no_grad():
        expected = model.model(inputs_embeds=hidden, use_cache=False).last_hidden_state

    bridge_ckpt = tmp_path / "bridge"
    model.save_pretrained(bridge_ckpt)
    VLMForCausalLM, _ = get_dynamic_vlm(BASE_LM)
    reloaded = VLMForCausalLM.from_pretrained(bridge_ckpt).eval()
    assert reloaded.config.visual_residual_bridge
    assert reloaded.config.visual_residual_bridge_layer == 2
    assert torch.equal(reloaded.visual_residual_bridge.weight, model.visual_residual_bridge.weight)
    reloaded._set_visual_bridge_mask(mask)
    with torch.no_grad():
        actual = reloaded.model(inputs_embeds=hidden, use_cache=False).last_hidden_state
    assert torch.equal(actual, expected)

    old_ckpt = tmp_path / "old"
    _build_vlm(enabled=False).save_pretrained(old_ckpt)
    old_reloaded = VLMForCausalLM.from_pretrained(old_ckpt)
    assert getattr(old_reloaded, "visual_residual_bridge", None) is None
