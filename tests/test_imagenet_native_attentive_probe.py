import importlib.util
import sys
from pathlib import Path

import torch

DEVTOOLS = Path(__file__).parents[1] / "devtools"
sys.path.insert(0, str(DEVTOOLS))
_SPEC = importlib.util.spec_from_file_location(
    "native_probe", DEVTOOLS / "imagenet_native_attentive_probe.py"
)
assert _SPEC and _SPEC.loader
probe = importlib.util.module_from_spec(_SPEC)
sys.modules[_SPEC.name] = probe
_SPEC.loader.exec_module(probe)


def test_registry_keeps_strict_nine_and_eve1_boundary_separate():
    strict, boundary = probe.strict_and_boundary_tags()
    assert len(strict) == 9
    assert set(strict) == {
        "neo10_2",
        "neo10_9",
        "neo15_2",
        "neo15_9",
        "sail",
        "gemma12",
        "mono",
        "eve2",
        "fuyu",
    }
    assert boundary == ("eve1",)
    assert probe.MODEL_SPECS["eve1"].status == "boundary-case"
    assert probe.encoder_backed_tags() == ("llava15_7", "qwen25vl_7")
    assert all(
        probe.MODEL_SPECS[tag].status == "encoder-backed" for tag in probe.encoder_backed_tags()
    )


def test_masked_tokens_pads_variable_visual_lengths():
    state = torch.arange(2 * 4 * 3).reshape(2, 4, 3)
    mask = torch.tensor([[1, 0, 1, 0], [0, 1, 1, 1]], dtype=torch.bool)
    tokens, valid = probe.masked_tokens(state, mask)
    assert tokens.shape == (2, 3, 3)
    assert valid.tolist() == [[True, True, False], [True, True, True]]
    torch.testing.assert_close(tokens[0, :2], state[0, [0, 2]])
    torch.testing.assert_close(tokens[1], state[1, [1, 2, 3]])
    assert torch.count_nonzero(tokens[0, 2]) == 0


def test_backbone_token_range_accumulates_without_in_place_minimum_api():
    backbone = object.__new__(probe.NativeTokenBackbone)
    backbone.minimum_tokens = torch.tensor(torch.iinfo(torch.long).max)
    backbone.maximum_tokens = torch.tensor(0)
    backbone._record_tokens(torch.tensor([[1, 1, 0], [1, 1, 1]], dtype=torch.bool))
    backbone._record_tokens(torch.ones(1, 4, dtype=torch.bool))
    assert int(backbone.minimum_tokens) == 2
    assert int(backbone.maximum_tokens) == 4


def test_output_layers_use_shared_norm_and_do_not_double_norm_final():
    hidden = tuple(torch.full((2, 3, 4), float(layer)) for layer in range(4))
    mask = torch.tensor([[1, 1, 0], [1, 0, 0]], dtype=torch.bool)

    class Norm(torch.nn.Module):
        def forward(self, value):
            return value * 10

    values, valid = probe.normalized_output_layers(
        hidden, mask, Norm(), 3, final_state_normalized=True
    )
    assert len(values) == 3
    torch.testing.assert_close(values[0][valid], torch.full_like(values[0][valid], 10.0))
    torch.testing.assert_close(values[1][valid], torch.full_like(values[1][valid], 20.0))
    torch.testing.assert_close(values[2][valid], torch.full_like(values[2][valid], 3.0))


def test_vectorized_layer_batch_norm_matches_independent_batch_norms():
    torch.manual_seed(4)
    representations = tuple(torch.randn(3, 5, 64) for _ in range(2))
    valid = torch.tensor([[1, 1, 1, 0, 0], [1, 1, 1, 1, 0], [1, 1, 1, 1, 1]], dtype=torch.bool)
    heads = probe.LayerwiseAttentiveHeads(2, 64, 7, seed=9)
    normalized = heads._normalize(representations, valid)
    for layer, value in enumerate(representations):
        expected = torch.zeros_like(value)
        independent = torch.nn.BatchNorm1d(64, eps=1e-6, affine=False)
        expected[valid] = independent(value[valid])
        torch.testing.assert_close(normalized[layer], expected)


def test_layerwise_heads_have_identical_but_independent_aim_parameters():
    heads = probe.LayerwiseAttentiveHeads(2, 64, 3, seed=11)
    first = heads.probes["layer_01"]
    second = heads.probes["layer_02"]
    assert isinstance(first.norm, torch.nn.Identity)
    for left, right in zip(first.parameters(), second.parameters(), strict=True):
        torch.testing.assert_close(left, right)
        assert left is not right
    logits = heads(tuple(torch.randn(2, 4, 64) for _ in range(2)), torch.ones(2, 4).bool())
    assert tuple(logits) == ("layer_01", "layer_02")
    assert all(value.shape == (2, 3) for value in logits.values())
