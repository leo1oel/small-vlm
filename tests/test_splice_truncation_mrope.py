"""Over-length splice truncation must not crash mixed 2D MRoPE.

The splice truncates every sequence to ``max_seq_length`` after image rows are
inserted, which can keep only the first patches of an image block. Mixed MRoPE
then has to place that strict prefix with the image's first coordinates.
"""

import pytest
import torch
from PIL import Image as PIL_Image
from test_model_bugfixes_t3 import VISION_DIALS, _build_tiny_model

from vlm.data.data_arguments import DataArguments
from vlm.data.dataset import tokenizer_multimodal_token
from vlm.models.gen_rope import build_mixed_mrope_position_ids
from vlm.models.image_processing_raw import RawImageProcessor


def test_mixed_mrope_places_tail_truncated_block_on_its_first_coordinates():
    xy = [torch.tensor([[0, 0], [1, 0], [0, 1], [1, 1]])]
    blocks = torch.tensor([[-1, 0, 0, 0]])
    pos = build_mixed_mrope_position_ids(None, blocks, xy)
    assert torch.equal(pos[1, 0, 1:], torch.tensor([1, 1, 2]))
    assert torch.equal(pos[2, 0, 1:], torch.tensor([1, 2, 1]))
    too_long = torch.tensor([[0, 0, 0, 0, 0]])
    with pytest.raises(ValueError, match="spliced tokens"):
        build_mixed_mrope_position_ids(None, too_long, xy)


def test_native_rope_forward_survives_truncation_inside_image_block():
    from test_model_bugfixes_t3 import _TOKENIZER

    model = _build_tiny_model(
        native_image_rope=True,
        vision_distill_transplant_mrope_section=[2, 1, 1],
        max_seq_length=10,
    )
    processor = RawImageProcessor(**VISION_DIALS)
    out = processor.preprocess(PIL_Image.new("RGB", (16, 16), (7, 9, 11)))
    assert out["num_patches_per_image"] == [16]
    ids = tokenizer_multimodal_token(
        "hi<image>\nhello", _TOKENIZER, DataArguments(audio_enabled=False), return_tensors="pt"
    ).unsqueeze(0)
    with torch.no_grad():
        logits = model(
            input_ids=ids,
            attention_mask=torch.ones_like(ids),
            images=out["pixel_values"],
            image_position_ids=out["image_position_ids"],
        ).logits
    assert logits.shape[1] == 10
    assert torch.isfinite(logits).all()
