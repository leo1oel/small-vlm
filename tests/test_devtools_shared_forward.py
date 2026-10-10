"""Analysis devtools must run the checkpoint's real forward (audit 3, 3.13).

caption_cross_model_intervention and caption_visual_coordinate_map kept private
backbone forwards without native_image_rope 2D RoPE or the reader masks, so their
hidden states differed from the model's by 9.3e-2 (direct) and 2.4-2.7 (readers).
"""

import pytest
import torch
from attention_bridge_common import prepare_backbone_batch
from caption_cross_model_intervention import run_backbone
from caption_visual_coordinate_map import run_capture
from PIL import Image as PIL_Image
from test_caption_structure import tiny_model
from test_model_bugfixes_t3 import _TOKENIZER, VISION_DIALS, _build_tiny_model

from vlm.data.data_arguments import DataArguments
from vlm.data.dataset import tokenizer_multimodal_token
from vlm.models.image_processing_raw import RawImageProcessor


def _direct():
    return _build_tiny_model(
        native_image_rope=True, vision_distill_transplant_mrope_section=[2, 1, 1]
    )


def _reader():
    model = tiny_model()
    model.config._attn_implementation = "sdpa_xmodal"
    return model.eval()


def _inputs(model):
    patch = int(model.config.vision_config.patch_size)
    processor = RawImageProcessor(
        patch_size=patch, pooling_kernel_size=1, max_soft_tokens=VISION_DIALS["max_soft_tokens"]
    )
    out = processor.preprocess(PIL_Image.new("RGB", (4 * patch, 3 * patch), (40, 90, 160)))
    out["pixel_values"][0].uniform_(generator=torch.Generator().manual_seed(0))
    ids = tokenizer_multimodal_token(
        "<image>\na red bus", _TOKENIZER, DataArguments(audio_enabled=False), return_tensors="pt"
    ).unsqueeze(0)
    ids = ids.clamp(max=int(model.config.vocab_size) - 1).where(ids.ge(0), ids)
    media = dict(images=out["pixel_values"], image_position_ids=out["image_position_ids"])
    return ids, torch.ones_like(ids), media


@pytest.mark.parametrize("build", [_direct, _reader], ids=["native_image_rope", "reader"])
def test_devtools_forwards_match_the_model_forward(build):
    model = build()
    ids, mask, media = _inputs(model)
    with torch.no_grad():
        # The devtools run first: a preceding model forward would leave its
        # reader stash behind and hide a forward that never installs one.
        batch = prepare_backbone_batch(model, ids, mask, None, media)
        hidden = [run_backbone(model, batch).final_hidden, run_capture(model, batch).final_hidden]
        assert all(layer.self_attn._xmodal_mask is None for layer in model.model.layers)
        full = model(input_ids=ids, attention_mask=mask, **media).logits
    for state in hidden:
        torch.testing.assert_close(model.lm_head(state), full, rtol=0, atol=1e-5)
