"""The COCO-1000 scorer forward must match the model forward on native_image_rope.

caption_gradient_geometry.run_backbone built the mixed 2D image RoPE only for
vision_distill_transplant checkpoints, so native_image_rope-only checkpoints
(the direct pair, E1/E3) were scored with 1D RoPE and overstated caption NLL.
"""

import pytest
import torch
from attention_bridge_common import prepare_backbone_batch
from caption_gradient_geometry import run_backbone
from PIL import Image as PIL_Image
from test_model_bugfixes_t3 import _TOKENIZER, VISION_DIALS, _build_tiny_model

from vlm.data.data_arguments import DataArguments
from vlm.data.dataset import tokenizer_multimodal_token
from vlm.models.image_processing_raw import RawImageProcessor


@pytest.mark.parametrize(
    "flags",
    [
        dict(native_image_rope=True),
        dict(vision_distill_transplant=True, vision_distill_transplant_num_layers=2),
    ],
)
def test_scorer_forward_matches_model_forward(flags):
    model = _build_tiny_model(vision_distill_transplant_mrope_section=[2, 1, 1], **flags)
    processor = RawImageProcessor(**VISION_DIALS)
    out = processor.preprocess(PIL_Image.new("RGB", (16, 12), (40, 90, 160)))
    out["pixel_values"][0].uniform_(generator=torch.Generator().manual_seed(0))
    ids = tokenizer_multimodal_token(
        "<image>\na red bus", _TOKENIZER, DataArguments(audio_enabled=False), return_tensors="pt"
    ).unsqueeze(0)
    mask = torch.ones_like(ids)
    media = dict(images=out["pixel_values"], image_position_ids=out["image_position_ids"])
    with torch.no_grad():
        full = model(input_ids=ids, attention_mask=mask, **media).logits
        batch = prepare_backbone_batch(model, ids, mask, None, media)
        scored = model.lm_head(run_backbone(model, batch))
    torch.testing.assert_close(scored, full, rtol=0, atol=1e-5)
