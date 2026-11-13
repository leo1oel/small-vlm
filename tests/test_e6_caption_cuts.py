import copy

import torch
from test_vision_lora import _tiny_vlm_config_kwargs

from devtools.attention_bridge_common import prepare_backbone_batch
from devtools.e6_caption_cuts import (
    cut_layer_indices,
    install_text_image_cut,
    score_normal_forward,
    score_prepared,
    validate_full_cut_image_invariance,
)
from vlm.models import get_dynamic_vlm
from vlm.models.xmodal_mask import build_base_mask


def _external_model_and_batch():
    model_cls, config_cls = get_dynamic_vlm("Qwen/Qwen3-0.6B")
    config = config_cls(
        **_tiny_vlm_config_kwargs(),
        attn_implementation="sdpa_xmodal",
        cross_modal_mask_mode="none",
    )
    torch.manual_seed(72)
    model = model_cls(config).eval()
    ids = torch.tensor([[-200, 10, 11, 20, 21, 63]])
    raw = {
        "input_ids": ids,
        "labels": ids.masked_fill(ids.lt(0), -100),
        "attention_mask": torch.ones_like(ids),
        "images": [torch.randn(4, 48)],
        "image_position_ids": [torch.tensor([[0, 0], [1, 0], [0, 1], [1, 1]])],
    }
    media = {
        "images": raw["images"],
        "image_position_ids": raw["image_position_ids"],
    }
    batch = prepare_backbone_batch(
        model,
        raw["input_ids"],
        raw["attention_mask"],
        raw["labels"],
        media,
    )
    return model, raw, media, batch


def test_prefix_suffix_boundaries_are_half_open_and_correct_direction():
    assert cut_layer_indices("prefix", 0, 4) == ()
    assert cut_layer_indices("prefix", 1, 4) == (0,)
    assert cut_layer_indices("prefix", 4, 4) == (0, 1, 2, 3)
    assert cut_layer_indices("suffix", 0, 4) == (0, 1, 2, 3)
    assert cut_layer_indices("suffix", 3, 4) == (3,)
    assert cut_layer_indices("suffix", 4, 4) == ()


def test_actual_attention_cut_preserves_image_rows_and_blocks_text_reads():
    model, _, _, batch = _external_model_and_batch()
    base = build_base_mask(batch.attention_mask)
    install_text_image_cut(model, batch, "prefix", 1)
    cut = model.model.layers[0].self_attn._xmodal_mask
    assert model.model.layers[1].self_attn._xmodal_mask is None
    image = batch.image_mask
    assert torch.equal(cut[:, :, image[0], :], base[:, :, image[0], :])
    text_image = (~image)[:, None, :, None] & image[:, None, None, :]
    assert not cut[text_image].any()


def test_repeated_actual_forwards_rebuild_masks_instead_of_accumulating():
    model, _, _, batch = _external_model_and_batch()
    depth = len(model.model.layers)
    install_text_image_cut(model, batch, "prefix", depth)
    assert not model.model.layers[-1].self_attn._xmodal_mask[0, 0, -1, 0]
    install_text_image_cut(model, batch, "suffix", depth)
    assert all(layer.self_attn._xmodal_mask is None for layer in model.model.layers)


def test_external_full_cut_is_consumed_and_removes_image_value_dependence():
    model, raw, media, batch = _external_model_and_batch()
    assert model.config._attn_implementation == "sdpa_xmodal"
    depth = len(model.model.layers)

    no_cut, count = score_prepared(model, batch, "prefix", 0)
    full_cut, full_count = score_prepared(model, batch, "prefix", depth)
    assert count == full_count
    assert abs(no_cut - full_cut) > 1e-6
    validate_full_cut_image_invariance(model, batch)

    assert batch.labels is not None
    normal, normal_count = score_normal_forward(
        model,
        raw["input_ids"],
        raw["attention_mask"],
        raw["labels"],
        media,
        batch.labels,
    )
    assert normal_count == count
    torch.testing.assert_close(torch.tensor(normal), torch.tensor(no_cut), atol=2e-5, rtol=0)

    changed_media = copy.deepcopy(media)
    changed_media["images"] = [-media["images"][0] + 0.25]
    changed_batch = prepare_backbone_batch(
        model,
        raw["input_ids"],
        raw["attention_mask"],
        raw["labels"],
        changed_media,
    )
    changed_no_cut, _ = score_prepared(model, changed_batch, "prefix", 0)
    assert abs(no_cut - changed_no_cut) > 1e-6


def _image_encoder_stub():
    """A native image_encoder layout: every layer's installed mask lets image rows read
    their whole image (bidirectionally) and text read the image causally."""
    from types import SimpleNamespace

    from vlm.models.xmodal_mask import build_image_encoder_mask

    ids = torch.tensor([[0, 0, 0, -1, -1, -1]])  # three image rows, then three text rows
    attention = torch.ones_like(ids, dtype=torch.bool)
    fused = build_image_encoder_mask(attention, ids, text_reads_image=True)
    layers = [SimpleNamespace(self_attn=SimpleNamespace()) for _ in range(3)]

    def install_xmodal_masks(attn2d, image_block_ids, labels, _query):
        for layer in layers:
            layer.self_attn._xmodal_mask = fused
        return fused

    model = SimpleNamespace(
        model=SimpleNamespace(layers=layers),
        config=SimpleNamespace(cross_modal_mask_mode="image_encoder"),
        install_xmodal_masks=install_xmodal_masks,
    )
    batch = SimpleNamespace(
        attention_mask=attention, image_block_ids=ids, labels=None, image_mask=ids.ge(0)
    )
    return model, batch, fused


def test_edges_only_cut_keeps_image_encoder_rows_and_the_legacy_cut_does_not():
    from devtools.e6_caption_cuts import install_text_image_cut_layers

    model, batch, fused = _image_encoder_stub()
    image = batch.image_mask[0]
    text_image = (~batch.image_mask)[:, None, :, None] & batch.image_mask[:, None, None, :]
    assert fused[:, :, image][..., image].all()  # image rows read their whole image

    install_text_image_cut_layers(model, batch, {0, 1}, edges_only=True)
    for index, layer in enumerate(model.model.layers):
        mask = layer.self_attn._xmodal_mask
        if index in (0, 1):
            assert not mask[text_image].any()
            assert torch.equal(mask[:, :, image], fused[:, :, image])
            assert torch.equal(mask | text_image, fused)
        else:
            assert torch.equal(mask, fused)

    # The legacy cut removes the same text reads but also the image rows' forward edges.
    install_text_image_cut_layers(model, batch, {0, 1})
    legacy = model.model.layers[0].self_attn._xmodal_mask
    assert not legacy[text_image].any()
    assert not torch.equal(legacy[:, :, image], fused[:, :, image])
    assert not legacy[0, 0, 0, 1]  # the first image row no longer reads the second
