import argparse
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "devtools"))
from devtools.reader_handoff_audit import DEFAULT_CAPTURE_LAYERS, parse_capture_layers


def test_e5_default_preserves_original_l15_l28_capture():
    assert DEFAULT_CAPTURE_LAYERS == frozenset(range(15, 29))


def test_e5_capture_layer_parser_supports_missing_handoff_range():
    assert parse_capture_layers("1-14") == set(range(1, 15))
    assert parse_capture_layers("1-3,8,10-11") == {1, 2, 3, 8, 10, 11}


@pytest.mark.parametrize("value", ["", "0", "4-2", "1-2-3"])
def test_e5_capture_layer_parser_rejects_invalid_ranges(value):
    with pytest.raises((argparse.ArgumentTypeError, ValueError)):
        parse_capture_layers(value)


def test_attention_mass_uses_image_keys_not_message_norm():
    import torch
    from test_vision_lora import _tiny_vlm_config_kwargs

    from devtools.attention_bridge_common import (
        AttentionBridgeCapture,
        prepare_backbone_batch,
        run_prepared_backbone,
    )
    from vlm.models import get_dynamic_vlm

    model_cls, config_cls = get_dynamic_vlm("Qwen/Qwen3-0.6B")
    model = model_cls(
        config_cls(**_tiny_vlm_config_kwargs(), attn_implementation="sdpa_xmodal")
    ).eval()
    # Uniform logits: the last text query sees four image and two text keys.
    with torch.no_grad():
        for layer in model.model.layers:
            layer.self_attn.q_proj.weight.zero_()
            layer.self_attn.k_proj.weight.zero_()
    ids = torch.tensor([[-200, 10, 11]])
    batch = prepare_backbone_batch(
        model,
        ids,
        torch.ones_like(ids),
        None,
        {
            "images": [torch.randn(4, 48)],
            "image_position_ids": [torch.tensor([[0, 0], [1, 0], [0, 1], [1, 1]])],
        },
    )
    capture = AttentionBridgeCapture(model, query_mode="last_text", collect_features=True)
    run_prepared_backbone(model, batch, capture)
    capture.close()
    for layer in range(1, 3):
        torch.testing.assert_close(
            capture.features[f"attention_image_mass_{layer:02d}"], torch.tensor([2 / 3])
        )
