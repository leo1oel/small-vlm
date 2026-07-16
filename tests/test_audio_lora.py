"""Tests for the audio-pathway routed LoRA (audio port of nepacap F1) and CapPa
[MASK] parallel decoding composed with the AUDIO splice (nepacap F3,
arXiv:2306.07915).

The low-level routing machinery (``_install_routed_lora`` / ``_routed_lora_forward``
/ the per-token ``_visual_mask`` stash) is shared with the vision LoRA and is
unit-tested in ``test_vision_lora.py``. What is AUDIO-specific — and pinned here —
is that the routing SOURCE is the spliced audio soft tokens, not image patches:

  * install   — install_audio_lora attaches the adapters on the configured
                targets/layers and they classify as visual-expert params (so a
                frozen-LM audio recipe force-trains them at the LM lr).
  * routing   — a full audio VLM forward routes the LoRA delta EXACTLY to the
                spliced audio-token positions (audio_block_ids >= 0) and to nothing
                else (prompt + answer text stay on the frozen base). An audio batch
                gives the adapters a real gradient; a text-only batch gives them a
                ZERO gradient (the routing mask is all-zero).
  * generate  — generate() must APPLY the routed audio LoRA at inference. This locks
                in, on the audio side FROM THE START, the vision generate() bug the
                nepacap 2026-07-13 fix repaired (routed forward ran the frozen base).
  * cappa     — the parallel-caption 4D mask composes with the audio splice: answer
                tokens attend the AUDIO context in parallel (never other answer
                tokens), the answer input embeds become the [MASK] token, and a
                training forward's loss changes vs CapPa-off while staying finite.
"""

import math
from typing import Any

import torch
import torch.nn as nn
from transformers import AutoConfig
from transformers.models.qwen3 import modeling_qwen3 as M

from vlm.models.modeling_vlm import (
    init_cappa_mask_token,
    init_visual_lora,
    install_audio_lora,
    is_visual_expert_param,
)

BASE_LM = "Qwen/Qwen3-0.6B"
AUD_TOK = -201
N_MELS = 16
R = 2  # time reduction: one audio soft token per 2 mel frames
LORA_TARGETS = ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]

# ---------------------------------------------------------------------------
# unit layer: install_audio_lora on a raw Qwen3 backbone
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
    cfg = _tiny_qwen3_config()
    torch.manual_seed(0)
    model = M.Qwen3Model(cfg)
    cfg.audio_expert_lora = enabled
    cfg.audio_lora_rank = rank
    cfg.audio_lora_alpha = alpha
    cfg.audio_lora_targets = targets if targets is not None else LORA_TARGETS
    cfg.audio_lora_layers = layers
    install_audio_lora(model, cfg)
    init_visual_lora(model)  # shared init walks _visual_routed_modules (incl. audio)
    return model


def test_audio_lora_disabled_installs_nothing():
    model = _build_tiny_lm(enabled=False)
    assert not getattr(model, "_visual_routed_modules", [])
    assert not any(getattr(m, "_visual_lora_installed", False) for m in model.modules())


def test_audio_lora_installs_on_target_sublayers():
    model = _build_tiny_lm()
    routed = model._visual_routed_modules
    assert len(routed) == len(LORA_TARGETS) * 2  # 7 targets x 2 layers
    for m in routed:
        assert getattr(m, "_visual_lora_installed", False)
        assert isinstance(m.lora_A, nn.Linear) and isinstance(m.lora_B, nn.Linear)
        assert m.lora_A.out_features == 4 and m.lora_B.in_features == 4
        assert m.lora_scaling == 8 / 4


def test_audio_lora_targets_and_layers_select_subset():
    model = _build_tiny_lm(targets=["q_proj"], layers=[1])
    routed = model._visual_routed_modules
    assert len(routed) == 1
    assert getattr(model.layers[1].self_attn.q_proj, "_visual_lora_installed", False)
    assert not getattr(model.layers[0].self_attn.q_proj, "_visual_lora_installed", False)


def test_is_visual_expert_param_catches_audio_lora():
    model = _build_tiny_lm()
    names = [n for n, _ in model.named_parameters()]
    flagged = [n for n in names if is_visual_expert_param(n)]
    assert any(".lora_A." in n for n in flagged)
    assert any(".lora_B." in n for n in flagged)
    assert not is_visual_expert_param("layers.0.self_attn.q_proj.weight")


# ---------------------------------------------------------------------------
# regress layer: a full CPU audio-only VLM
# ---------------------------------------------------------------------------


def _tiny_audio_vlm_kwargs(**overrides: Any) -> dict:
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
        # Audio-only: no vision tower (hf_name None) and no image connector
        # (connector.enabled False), exactly like qwen3-1.7b-audio.yaml.
        vision_config={"hf_name": None, "hidden_size": 32, "patch_size": 16},
        connector_config={"enabled": False, "name": "none", "type": "none"},
        audio_config={
            "enabled": True,
            "type": "mel_patch",
            "name": "mel_patch",
            "n_mels": N_MELS,
            "time_reduction": R,
            "sampling_rate": 16000,
        },
        **base_cfg.to_dict(),
        image_token="<image>",
        image_token_index=-200,
        audio_token="<audio>",
        audio_token_index=AUD_TOK,
        ignore_index=-100,
        max_seq_length=512,
        padding_side="left",
        use_start_end_tokens=False,
        conversation_version="qwen_2_5",
    )
    kwargs["audio_expert_lora"] = overrides.get("audio_expert_lora", False)
    kwargs["audio_lora_rank"] = overrides.get("audio_lora_rank", 8)
    kwargs["audio_lora_alpha"] = overrides.get("audio_lora_alpha", 16)
    kwargs["audio_lora_targets"] = overrides.get("audio_lora_targets", LORA_TARGETS)
    kwargs["audio_lora_layers"] = overrides.get("audio_lora_layers", None)
    kwargs["cappa_parallel_fraction"] = overrides.get("cappa_parallel_fraction", 0.0)
    # vision LoRA explicitly off (the audio model has no vision pathway).
    kwargs["visual_expert_lora"] = False
    kwargs["visual_lora_rank"] = 8
    kwargs["visual_lora_alpha"] = 16
    kwargs["visual_lora_targets"] = LORA_TARGETS
    kwargs["visual_expert_layers"] = None
    return kwargs


def _build_audio_vlm(**overrides: Any) -> Any:
    from vlm.models import get_dynamic_vlm

    VLMForCausalLM, VLMConfig = get_dynamic_vlm(BASE_LM)
    config = VLMConfig(**_tiny_audio_vlm_kwargs(**overrides))
    torch.manual_seed(0)
    model = VLMForCausalLM(config)
    # mirror vlm.load_model's fresh-build init steps.
    if getattr(config, "audio_expert_lora", False):
        init_visual_lora(model.model)
    if float(getattr(config, "cappa_parallel_fraction", 0.0) or 0.0) > 0.0:
        init_cappa_mask_token(model)
    return model


def _audio_batch(t_frames: int = 6):
    """One audio-bearing sample: [text, <audio>, text, answer].

    The <audio> sentinel splices to ceil(t_frames / R) soft tokens; the answer
    tokens are supervised, everything before them is label-masked."""
    input_ids = torch.tensor([[10, 11, AUD_TOK, 12, 20, 21, 22]])
    labels = torch.tensor([[-100, -100, -100, -100, 20, 21, 22]])
    attn = torch.ones_like(input_ids)
    audios = [torch.randn(t_frames, N_MELS)]
    return input_ids, labels, attn, audios


def test_full_audio_model_installs_lora_and_serializes():
    model = _build_audio_vlm(audio_expert_lora=True)
    routed = model.model._visual_routed_modules
    assert len(routed) == len(LORA_TARGETS) * 2
    sd = model.state_dict()
    assert any(".lora_A." in k for k in sd)
    assert any(".lora_B." in k for k in sd)


def test_forward_routes_lora_to_audio_positions():
    """The routed audio LoRA fires EXACTLY on the spliced audio soft tokens: the
    per-token routing mask stashed during the forward equals (audio_block_ids >= 0)
    and nothing else — no prompt or supervised-answer position is routed."""
    model = _build_audio_vlm(audio_expert_lora=True)
    model.train()
    t_frames = 6
    input_ids, labels, attn, audios = _audio_batch(t_frames)

    _ = model(input_ids=input_ids, attention_mask=attn, labels=labels, audios=audios)

    # the mask stashed on every routed sublayer is the per-token audio mask.
    routed = model.model._visual_routed_modules
    mask = routed[0]._visual_mask  # (B, N, 1)
    assert mask is not None
    for m in routed:
        assert torch.equal(m._visual_mask, mask), "routed sublayers disagree on the mask"

    # recover the ground-truth audio positions from the splice.
    audio_features = model.encode_raw_audio(audios)
    (*_, audio_block_ids) = model.prepare_inputs_labels_for_multimodal(
        input_ids, None, attn, None, labels, None, audio_features, with_image_block_ids=True
    )
    expected = audio_block_ids >= 0  # (B, N)
    assert torch.equal(mask.squeeze(-1).bool(), expected)
    # exactly ceil(T/R) audio soft tokens routed, and NO other position.
    assert int(expected.sum()) == math.ceil(t_frames / R)
    # no supervised-answer position is routed (answer stays on the frozen base).
    (_, _, _, _, _, spliced_labels, _, _, _) = model.prepare_inputs_labels_for_multimodal(
        input_ids, None, attn, None, labels, None, audio_features, with_image_block_ids=True
    )
    answer_pos = spliced_labels != model.config.ignore_index
    assert int((expected & answer_pos).sum()) == 0


def test_audio_lora_gradient_only_on_audio_positions():
    """Audio present -> the adapters receive a real gradient (routed on the audio
    tokens). Text-only -> the routing mask is all-zero, so the adapters get a ZERO
    gradient: they learn from AUDIO positions alone, never from text."""
    model = _build_audio_vlm(audio_expert_lora=True)
    model.train()
    routed = model.model._visual_routed_modules

    # (a) audio batch -> nonzero lora_B gradient (lora_A is zero at init since B=0).
    input_ids, labels, attn, audios = _audio_batch()
    model.zero_grad(set_to_none=True)
    out = model(input_ids=input_ids, attention_mask=attn, labels=labels, audios=audios)
    assert torch.isfinite(out.loss)
    out.loss.backward()
    grad_norm = sum(
        float(m.lora_B.weight.grad.abs().sum()) for m in routed if m.lora_B.weight.grad is not None
    )
    assert grad_norm > 0, "audio LoRA got no gradient on an audio-bearing batch"

    # (b) text-only batch -> the routing mask is all-zero -> zero LoRA gradient.
    text_ids = torch.tensor([[10, 11, 12, 20, 21, 22]])
    text_labels = torch.tensor([[-100, -100, -100, 20, 21, 22]])
    text_attn = torch.ones_like(text_ids)
    model.zero_grad(set_to_none=True)
    out_txt = model(input_ids=text_ids, attention_mask=text_attn, labels=text_labels)
    out_txt.loss.backward()
    for m in routed:
        g = m.lora_B.weight.grad
        assert g is None or int(torch.count_nonzero(g)) == 0, (
            "audio LoRA received a gradient from TEXT tokens (routing leaked off audio)"
        )


def test_generate_applies_audio_lora():
    """REGRESSION: generate() must apply the routed audio LoRA at inference. With
    lora_B at zero the delta is 0 (== frozen base); after a large lora_B perturbation
    the audio pathway differs materially, so greedy generation MUST diverge. A
    byte-identical result means generate() stopped building the routing mask for the
    audio LoRA — the exact vision bug the nepacap 2026-07-13 fix repaired, guarded
    here on the audio side."""
    model = _build_audio_vlm(audio_expert_lora=True)
    model.eval()
    input_ids, _, attn, audios = _audio_batch()
    prompt_ids = torch.tensor([[10, 11, AUD_TOK, 12]])  # prompt only; generate the rest

    gen_kwargs = dict(max_new_tokens=8, do_sample=False, num_beams=1)
    out_off = model.generate(
        prompt_ids, audios=audios, attention_mask=torch.ones_like(prompt_ids), **gen_kwargs
    )

    # count how many times the routed delta is actually applied during generate.
    from vlm.models import modeling_vlm as mv

    applied = {"n": 0}
    orig = mv._routed_lora_forward

    def _counting_forward(self: Any, hidden_states: Any) -> Any:
        if self._visual_mask is not None and bool((self._visual_mask != 0).any()):
            applied["n"] += 1
        return orig(self, hidden_states)

    with torch.no_grad():
        for module in model.model._visual_routed_modules:
            module.lora_B.weight.fill_(3.0)
    mv._routed_lora_forward = _counting_forward
    for module in model.model._visual_routed_modules:
        module.forward = mv._routed_lora_forward.__get__(module, type(module))
    try:
        out_on = model.generate(
            prompt_ids, audios=audios, attention_mask=torch.ones_like(prompt_ids), **gen_kwargs
        )
    finally:
        mv._routed_lora_forward = orig
        for module in model.model._visual_routed_modules:
            module.forward = orig.__get__(module, type(module))

    assert applied["n"] > 0, "routed audio LoRA never applied at generation (the fix regressed)"
    assert not torch.equal(out_on, out_off), "audio LoRA had no effect at generation"


# ---------------------------------------------------------------------------
# cappa layer: the parallel-caption 4D mask composed with the audio splice
# ---------------------------------------------------------------------------


def test_cappa_mask_composes_with_audio_splice():
    """After the audio splice, CapPa makes the answer region non-causal: each answer
    query row attends the AUDIO context (+ prompt + self) but NOT other answer tokens,
    and the answer INPUT embeds become the learned [MASK] token — so the answer is
    predicted in parallel from the audio alone."""
    model = _build_audio_vlm(cappa_parallel_fraction=1.0)  # frac 1.0 -> all samples parallel
    model.train()
    input_ids, labels, attn, audios = _audio_batch()
    audio_features = model.encode_raw_audio(audios)
    (_, _, attn2d, _, inputs_embeds, spliced_labels, _, _, audio_block_ids) = (
        model.prepare_inputs_labels_for_multimodal(
            input_ids, None, attn, None, labels, None, audio_features, with_image_block_ids=True
        )
    )
    out_ie, mask4d = model._apply_cappa_parallel(inputs_embeds, spliced_labels, attn2d)

    assert mask4d.dim() == 4 and mask4d.shape[-1] == mask4d.shape[-2]
    m = mask4d[0, 0]  # (L, L) bool
    ans = (spliced_labels[0] != model.config.ignore_index).nonzero(as_tuple=True)[0].tolist()
    aud = (audio_block_ids[0] >= 0).nonzero(as_tuple=True)[0].tolist()
    assert len(ans) >= 2 and len(aud) >= 1
    for r in ans:
        assert bool(m[r, r]), "answer row lost its diagonal (SDPA all-masked-row NaN guard)"
        for a in aud:
            assert bool(m[r, a]), "answer row does not attend the audio context in parallel"
        for other in ans:
            if other != r:
                assert not bool(m[r, other]), (
                    "answer token attends another answer token (not parallel)"
                )

    # answer INPUT embeds were replaced by the [MASK] token (predict from audio alone).
    mask_emb = model.cappa_mask_token.to(out_ie.dtype)
    for r in ans:
        assert torch.allclose(out_ie[0, r], mask_emb, atol=1e-5)
    # audio (context) positions keep their real embeddings.
    for a in aud:
        assert not torch.allclose(out_ie[0, a], mask_emb, atol=1e-5)


def test_cappa_changes_audio_training_loss_and_stays_finite():
    """The CapPa parallel mask must CHANGE the training loss vs CapPa-off (it swaps
    teacher-forced AR for parallel decode from the audio) and both must be finite and
    backprop-able. Same model + weights, toggled only by cappa_parallel_fraction."""
    model = _build_audio_vlm(cappa_parallel_fraction=1.0)
    # the 4D parallel-caption mask requires SDPA (it bypasses FA2); force it on CPU.
    model.config._attn_implementation = "sdpa"
    model.model.config._attn_implementation = "sdpa"
    model.train()
    input_ids, labels, attn, audios = _audio_batch()

    loss_on = model(input_ids=input_ids, attention_mask=attn, labels=labels, audios=audios).loss
    assert torch.isfinite(loss_on)
    loss_on.backward()
    assert model.cappa_mask_token.grad is not None

    model.config.cappa_parallel_fraction = 0.0  # CapPa off -> plain autoregressive
    loss_off = model(input_ids=input_ids, attention_mask=attn, labels=labels, audios=audios).loss
    assert torch.isfinite(loss_off)
    assert not torch.allclose(loss_on.detach(), loss_off.detach()), (
        "CapPa parallel mask did not change the audio training loss"
    )


def test_lora_and_cappa_compose_on_audio_training():
    """The flagship native+LoRA+CapPa arm: both levers on together must run a finite
    training forward+backward and BOTH sets of fresh params get a gradient — the
    routed audio LoRA (routes the audio tokens) and the CapPa [MASK] token (masks the
    answer tokens) are orthogonal, so they compose."""
    model = _build_audio_vlm(audio_expert_lora=True, cappa_parallel_fraction=1.0)
    model.config._attn_implementation = "sdpa"  # CapPa's 4D mask needs SDPA
    model.model.config._attn_implementation = "sdpa"
    model.train()
    input_ids, labels, attn, audios = _audio_batch()

    model.zero_grad(set_to_none=True)
    out = model(input_ids=input_ids, attention_mask=attn, labels=labels, audios=audios)
    assert torch.isfinite(out.loss)
    out.loss.backward()

    # CapPa [MASK] token trained.
    assert model.cappa_mask_token.grad is not None
    # routed audio LoRA trained (routed on the audio tokens even under the parallel mask).
    lora_grad = sum(
        float(m.lora_B.weight.grad.abs().sum())
        for m in model.model._visual_routed_modules
        if m.lora_B.weight.grad is not None
    )
    assert lora_grad > 0, "audio LoRA got no gradient with CapPa also on"
