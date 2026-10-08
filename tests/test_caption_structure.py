"""Leakage, shared-pass autograd, cache and parameter contracts for the pilots."""

import copy

import pytest
import torch
from test_vision_lora import _tiny_vlm_config_kwargs

from vlm.models import get_dynamic_vlm
from vlm.models.gen_rope import Gen2DRotaryEmbedding
from vlm.models.xmodal_mask import (
    build_caption_block_mask,
    build_image_encoder_mask,
    caption_block_layout,
)


def tiny_model(**overrides):
    cls, config_cls = get_dynamic_vlm("Qwen/Qwen3-0.6B")
    kwargs = _tiny_vlm_config_kwargs()
    kwargs.update(vocab_size=64, eos_token_id=63, pad_token_id=0, bos_token_id=1)
    kwargs.update(
        cross_modal_mask_mode="image_encoder",
        cross_modal_mask_window=[1, 2],
        vision_distill_transplant_num_layers=2,
        source_routed_attention_mode="conditional_image_reader",
    )
    kwargs.update(
        visual_expert=True,
        visual_expert_attention=True,
        visual_expert_ffn=False,
        visual_expert_norm=False,
        visual_expert_gate=False,
        visual_expert_layers=None,
    )
    kwargs.update(overrides)
    torch.manual_seed(72)
    model = cls(config_cls(**kwargs))
    model.model.rotary_emb = Gen2DRotaryEmbedding(model.model.rotary_emb)
    model.config.vision_distill_transplant = True
    model.config.vision_distill_transplant_mrope_section = model.model.rotary_emb.mrope_section
    # Exercise actual (nonzero) reader/expert paths, not identity init only.
    with torch.no_grad():
        for name, parameter in model.named_parameters():
            if "conditional_image_o_proj" in name or ".lora_B." in name:
                parameter.normal_(std=0.03)
    return model


def inputs():
    ids = torch.tensor([[-200, 10, 11, 4, 20, 21, 63]])
    return dict(
        input_ids=ids,
        labels=ids.masked_fill(ids.lt(0), -100),
        attention_mask=torch.ones_like(ids),
        images=[torch.randn(4, 48)],
        image_position_ids=[torch.tensor([[0, 0], [1, 0], [0, 1], [1, 1]])],
        use_cache=False,
    )


def test_blocks_preserve_labels_full_rows_and_image_edges():
    labels = torch.tensor([[-7, -7, 10, 11, 4, 20, 63, -7]]).expand(2, -1).clone()
    before = labels.clone()
    selected = torch.tensor([True, False])
    groups, starts = caption_block_layout(labels, [4], selected, ignore_index=-7)
    assert groups[0].tolist() == [-1, -1, 0, 0, 1, 1, 1, -1]
    assert starts[0].nonzero().flatten().tolist() == [4]
    base = build_image_encoder_mask(
        torch.tensor([[1, 1, 1, 1, 1, 1, 1, 0]]).expand(2, -1),
        torch.tensor([[0, 0, -1, -1, -1, -1, -1, -1]]).expand(2, -1),
        text_reads_image=True,
    )
    mask = build_caption_block_mask(base, groups, selected)
    assert torch.equal(labels, before) and torch.equal(mask[1], base[1])
    assert torch.equal(mask[0, :, :2], base[0, :, :2])
    assert mask[0, 0, 4, :2].all() and not mask[0, 0, 4:, 2:4].any()
    assert mask[0, 0, 5, 4] and not mask[..., 7].any()


def test_actual_multilayer_blocks_cannot_leak_previous_sentence():
    model = tiny_model(
        caption_block_fraction=1.0, caption_block_end_token_ids=[4], caption_block_start_token_id=2
    ).train()
    batch = inputs()
    labels = batch["labels"].clone()
    first = model(**batch).logits.detach()
    # Keep boundaries, later block and image identical; change previous words.
    batch["input_ids"] = batch["input_ids"].clone()
    batch["input_ids"][:, 1:3] = torch.tensor([30, 31])
    batch["labels"][:, 1:3] = torch.tensor([30, 31])
    second = model(**batch).logits.detach()
    # Spliced image consumes four rows. Punctuation at input offset 3 becomes
    # predictor row 6, including the first-word prediction of the next block.
    torch.testing.assert_close(first[:, 6:], second[:, 6:], rtol=0, atol=0)
    assert not torch.equal(first[:, 4:6], second[:, 4:6])
    assert labels[:, 3:].equal(batch["labels"][:, 3:])
    model.eval()
    with torch.no_grad():
        actual = model(**batch).logits
        model.config.caption_block_fraction = 0
        expected = model(**batch).logits
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)


def test_preparation_checkpoint_gradients_and_route_restoration():
    plain = tiny_model(shared_image_preparation=True).train()
    checkpointed = copy.deepcopy(plain)
    checkpointed.gradient_checkpointing_enable(
        gradient_checkpointing_kwargs={"use_reentrant": False}
    )
    batch = inputs()
    for key in ("input_ids", "labels", "attention_mask"):
        batch[key] = batch[key].repeat(2, 1)
    batch["images"].append(torch.randn(2, 48))
    batch["image_position_ids"].append(torch.tensor([[0, 0], [1, 0]]))
    reference = plain(**batch).loss
    reference.backward()
    actual = checkpointed(**batch).loss
    actual.backward()
    torch.testing.assert_close(actual, reference, atol=1e-6, rtol=1e-6)
    for (name, p), (other_name, q) in zip(
        plain.named_parameters(), checkpointed.named_parameters(), strict=True
    ):
        assert name == other_name and (p.grad is None) == (q.grad is None), name
        if p.grad is not None:
            torch.testing.assert_close(p.grad, q.grad, atol=2e-6, rtol=2e-5, msg=name)
    assert any(
        p.grad is not None and p.grad.abs().sum() > 0
        for p in checkpointed.model.connector.parameters()
    )
    assert all(layer.gradient_checkpointing for layer in checkpointed.model.layers)
    assert checkpointed.model.rotary_emb._mrope_positions is None
    assert checkpointed.model.layers[0].self_attn._cross_modal_value_image_mask.shape[1] == 10


def test_preparation_variable_images_independent_and_preserves_rms():
    model = tiny_model(shared_image_preparation=True).eval()
    rows = [torch.randn(4, 32), torch.randn(2, 32)]
    positions = [torch.tensor([[0, 0], [1, 0], [0, 1], [1, 1]]), torch.tensor([[0, 0], [1, 0]])]
    with torch.no_grad():
        both = model.prepare_images_with_shared_backbone(rows, positions)
        alone = model.prepare_images_with_shared_backbone(rows[:1], positions[:1])
    torch.testing.assert_close(both[0], alone[0], atol=1e-6, rtol=1e-6)
    for before, after in zip(rows, both, strict=True):
        torch.testing.assert_close(before.square().mean(-1), after.square().mean(-1))
        assert not torch.equal(before, after)


@pytest.mark.parametrize("cached", [True, False])
def test_preparation_only_once_per_generation_and_reload(tmp_path, cached):
    model = tiny_model(shared_image_preparation=True).eval()
    names = set(model.state_dict())
    model.save_pretrained(tmp_path)
    restored = type(model).from_pretrained(tmp_path).eval()
    assert restored.config.shared_image_preparation and set(restored.state_dict()) == names
    count = []
    hook = restored.model.connector.register_forward_hook(lambda *args: count.append(1))
    batch = inputs()
    kwargs = dict(
        inputs=batch["input_ids"][:, :1],
        images=batch["images"],
        image_position_ids=batch["image_position_ids"],
        max_new_tokens=3,
        min_new_tokens=3,
        do_sample=False,
        use_cache=cached,
    )
    try:
        first = restored.generate(**kwargs)
        second = restored.generate(**kwargs)
    finally:
        hook.remove()
    assert len(count) == 2 and torch.equal(first, second)
    kwargs["use_cache"] = not cached
    torch.testing.assert_close(first, restored.generate(**kwargs), rtol=0, atol=0)
    assert restored.model.rotary_emb._mrope_positions is None
