"""Forward-path cross-modal mask state: stale per-layer stashes and the
missing-attention_mask default (tiny CPU ARM-E image_encoder model)."""

import pytest
import torch
from test_vision_lora import _tiny_vlm_config_kwargs

from vlm.models import get_dynamic_vlm

GRID = torch.tensor([[x, y] for y in range(2) for x in range(3)])  # (x, y), 3x2 patches
IMAGE = torch.rand(6, 48, generator=torch.Generator().manual_seed(3))
IMAGE_IDS = torch.tensor([[-200, 5, 6, 7, 8, 9]])  # spliced length 11
TEXT_IDS = torch.tensor([[0, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20]])  # 1 left pad, length 11
TEXT_MASK = torch.tensor([[0] + [1] * 10])


def _build(**extra):
    cls, config_cls = get_dynamic_vlm("Qwen/Qwen3-0.6B")
    kw = _tiny_vlm_config_kwargs()
    kw.update(
        vocab_size=64,
        eos_token_id=63,
        pad_token_id=0,
        bos_token_id=1,
        vision_distill_transplant=True,
        vision_distill_transplant_num_layers=2,
        vision_distill_transplant_mrope_section=[2, 1, 1],
        connector_config={"name": "vision_distill_patch", "type": "vision_distill_patch"},
        conversation_version="plain",
        plain_caption_terminal="eos",
        cross_modal_mask_mode="image_encoder",
        cross_modal_mask_window=[1, 2],
        cross_modal_text_fusion_start_layer=1,
        visual_expert=True,
        visual_expert_ffn=False,
        visual_expert_norm=False,
        visual_expert_attention=True,
    )
    kw.update(extra)
    torch.manual_seed(0)
    config = config_cls(**kw)
    config._attn_implementation = "sdpa_xmodal"
    return cls(config).eval()


def _image_forward(model, attention=True):
    kwargs = {"attention_mask": torch.ones_like(IMAGE_IDS)} if attention else {}
    return model(input_ids=IMAGE_IDS, images=[IMAGE], image_position_ids=[GRID], **kwargs)


@torch.no_grad()
def test_image_free_forward_ignores_stale_image_masks():
    """An image forward's per-layer masks must not apply to a later padded
    text-only forward of the same spliced length (audit report Appendix A)."""
    model = _build()
    clean = model(input_ids=TEXT_IDS, attention_mask=TEXT_MASK).logits
    _image_forward(model)
    assert any(layer.self_attn._xmodal_mask is not None for layer in model.model.layers)

    after_image = model(input_ids=TEXT_IDS, attention_mask=TEXT_MASK).logits
    assert torch.equal(after_image[0, 1:], clean[0, 1:])
    assert all(layer.self_attn._xmodal_mask is None for layer in model.model.layers)

    # Causality: position 2 must not depend on the future token at position 4.
    _image_forward(model)
    changed = TEXT_IDS.clone()
    changed[0, 4] = 40
    leaked = model(input_ids=changed, attention_mask=TEXT_MASK).logits
    assert torch.equal(leaked[0, 2], clean[0, 2])


@torch.no_grad()
def test_delayed_fusion_shorter_image_free_forward_after_image_forward():
    model = _build(cross_modal_text_fusion_start_layer=2)
    _image_forward(model)
    assert any(
        layer.self_attn._xmodal_blocked_image_keys is not None for layer in model.model.layers
    )
    short_ids = torch.tensor([[0, 11, 12, 13]])
    short_mask = torch.tensor([[0, 1, 1, 1]])
    expected = _build(cross_modal_text_fusion_start_layer=2)(
        input_ids=short_ids, attention_mask=short_mask
    ).logits
    # Used to raise "delayed-fusion image-key mask is longer than the KV cache".
    logits = model(input_ids=short_ids, attention_mask=short_mask).logits
    assert torch.equal(logits[0, 1:], expected[0, 1:])


@pytest.mark.parametrize("fusion_start", [1, 2])
@torch.no_grad()
def test_forward_without_attention_mask_keeps_image_encoder_mask(fusion_start):
    with_mask = _image_forward(_build(cross_modal_text_fusion_start_layer=fusion_start)).logits
    without = _image_forward(
        _build(cross_modal_text_fusion_start_layer=fusion_start), attention=False
    ).logits
    assert torch.equal(without, with_mask)
