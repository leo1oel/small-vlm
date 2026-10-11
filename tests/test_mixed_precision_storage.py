"""Trainable fp32 + frozen bf16 storage (prepare_trainable_parameter_precision).

With the LM trainable, embeddings and the residual stream become fp32 while
autocast keeps matmul outputs bf16, so in-place index writes that mix the two
must cast explicitly.
"""

from types import SimpleNamespace
from typing import Any

import pytest
import torch
from test_caption_structure import tiny_model
from test_precomputed_reader import batch

from vlm.train.train import prepare_trainable_parameter_precision

SEP = dict(source_conditional_separate_sources=True)
FOUR_LAYERS = dict(
    num_hidden_layers=4,
    layer_types=["full_attention"] * 4,
    vision_distill_transplant_num_layers=4,
    cross_modal_mask_window=[1, 4],
)
VARIANTS = {
    "separate_sources": SEP,
    "cross_layer_source": {**SEP, "source_conditional_cross_layer_source": 1},
    "text_kv_image_read": {**SEP, "source_conditional_text_kv_image_read": True},
    "precomputed_text_kvo": {
        **SEP,
        **FOUR_LAYERS,
        "source_conditional_precomputed_source": "final",
        "source_conditional_reuse_text_o": True,
        "source_conditional_text_kv_image_read": True,
    },
    "dual_linear_delta": dict(
        source_routed_attention_mode="none", native_dual_image_stream="linear_delta"
    ),
}


@pytest.mark.parametrize("name", list(VARIANTS))
def test_full_trainable_mixed_storage_trains(name):
    torch.manual_seed(0)
    model = tiny_model(**VARIANTS[name])
    model.config._attn_implementation = "sdpa_xmodal"
    model = model.to(torch.bfloat16).train()
    args = SimpleNamespace(bf16=True, fp16=False, deepspeed=None, fsdp=[])
    assert prepare_trainable_parameter_precision(model, args) > 0
    data: dict[str, Any] = batch()
    data["images"] = [image.to(torch.bfloat16) for image in data["images"]]
    with torch.autocast("cpu", dtype=torch.bfloat16):
        loss = model(**data).loss
    assert torch.isfinite(loss)
    loss.backward()
    for parameter in model.parameters():
        if parameter.grad is not None:
            assert parameter.grad.dtype == torch.float32
            assert torch.isfinite(parameter.grad).all()
