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
from transformers import AutoConfig, AutoTokenizer
from transformers.models.qwen3 import modeling_qwen3 as M

from vlm.models.modeling_vlm import (
    init_cappa_mask_token,
    init_visual_lora,
    install_visual_lora,
    is_visual_expert_param,
)
from vlm.models.xmodal_mask import build_cappa_parallel_mask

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
    cfg.visual_lora_targets = targets if targets is not None else LORA_TARGETS
    cfg.visual_expert_layers = layers
    install_visual_lora(model, cfg)
    init_visual_lora(model)
    return model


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


def test_targets_and_layers_select_subset():
    model = _build_tiny_lm(targets=["q_proj"], layers=[1])
    routed = model._visual_routed_modules
    assert len(routed) == 1  # only layer 1's q_proj
    assert getattr(model.layers[1].self_attn.q_proj, "_visual_lora_installed", False)
    assert not getattr(model.layers[0].self_attn.q_proj, "_visual_lora_installed", False)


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
    kwargs["visual_expert_layers"] = overrides.get("visual_expert_layers", None)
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
