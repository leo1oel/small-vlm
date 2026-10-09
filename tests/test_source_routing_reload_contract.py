from types import SimpleNamespace

from vlm.config.config_schema import SourceRoutedAttentionConfig
from vlm.vlm import _source_routing_structure_mismatch


def _flattened(**overrides):
    """A checkpoint config as vlm.load_model flattens SourceRoutedAttentionConfig."""
    cfg = SourceRoutedAttentionConfig(**overrides)
    return SimpleNamespace(
        source_routed_attention_mode=cfg.mode,
        source_router_top_k=cfg.top_k,
        source_conditional_separate_sources=cfg.conditional_separate_sources,
        source_conditional_shared_reader_o=cfg.conditional_shared_reader_o,
        source_conditional_cross_layer_source=cfg.conditional_cross_layer_source,
    )


def test_matching_or_absent_source_routing_reloads():
    assert (
        _source_routing_structure_mismatch(SourceRoutedAttentionConfig(), SimpleNamespace()) == {}
    )
    reader = dict(mode="conditional_image_reader", conditional_separate_sources=True)
    assert (
        _source_routing_structure_mismatch(
            SourceRoutedAttentionConfig(**reader, image_bias_lr_multiplier=10.0),
            _flattened(**reader),
        )
        == {}
    )


def test_requested_reader_missing_from_checkpoint_is_reported():
    requested = SourceRoutedAttentionConfig(
        mode="conditional_image_reader",
        conditional_separate_sources=True,
        conditional_shared_reader_o=True,
    )
    assert set(_source_routing_structure_mismatch(requested, SimpleNamespace())) == {
        "mode",
        "conditional_separate_sources",
        "conditional_shared_reader_o",
    }
    loaded = _flattened(mode="conditional_image_reader", conditional_separate_sources=True)
    assert set(_source_routing_structure_mismatch(requested, loaded)) == {
        "conditional_shared_reader_o"
    }


def test_checkpoint_reader_dropped_by_request_is_reported():
    loaded = _flattened(mode="image_bias")
    assert _source_routing_structure_mismatch(SourceRoutedAttentionConfig(), loaded) == {
        "mode": {"requested": "none", "checkpoint": "image_bias"}
    }
