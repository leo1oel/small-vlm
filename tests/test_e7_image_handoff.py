import importlib.util
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

SPEC = importlib.util.spec_from_file_location(
    "e7", Path(__file__).parents[1] / "devtools/e7_image_handoff.py"
)
e7 = importlib.util.module_from_spec(SPEC)
assert SPEC.loader
SPEC.loader.exec_module(e7)


def test_gqa_post_o_reconstruction_has_exact_source_closure():
    torch.manual_seed(2)
    attention = torch.softmax(torch.randn(1, 4, 3, 5), -1)
    values = torch.randn(1, 5, 2, 3)
    image = torch.tensor([[True, True, False, False, False]])
    projection = torch.nn.Linear(12, 7, bias=True)
    image_o, other_o, total_o = e7.reconstruct_post_o(attention, values, image, projection)
    expanded = e7.repeat_kv(values, 4).transpose(1, 2)
    pre_o = torch.matmul(attention, expanded).transpose(1, 2).contiguous().flatten(2)
    actual = projection(pre_o)
    assert torch.allclose(total_o, actual, atol=2e-6)
    assert torch.allclose(image_o + other_o + projection.bias, actual, atol=2e-6)


def test_last_query_capture_preserves_real_decoder_output():
    from transformers import Qwen3Config, Qwen3Model

    config = Qwen3Config(
        hidden_size=32,
        intermediate_size=48,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=8,
        vocab_size=40,
        attn_implementation="eager",
    )
    model = Qwen3Model(config).eval()
    ids = torch.tensor([[1, 7, 4, 6, 2]])
    with torch.no_grad():
        original = model(input_ids=ids, use_cache=False, output_attentions=True)
        with e7.capture_attention_io(model.layers) as captured:
            sliced = model(input_ids=ids, use_cache=False, output_attentions=True)
    torch.testing.assert_close(sliced.last_hidden_state, original.last_hidden_state)
    for i in range(2):
        assert sliced.attentions[i].shape == (1, 4, 1, 5)
        torch.testing.assert_close(sliced.attentions[i], original.attentions[i][..., -1:, :])
        assert captured[i]["post_o"].shape == (1, 5, 32)


@pytest.mark.parametrize("boolean", [False, True])
def test_sdpa_observer_respects_mask_scale_and_grouped_values(boolean):
    torch.manual_seed(11)
    q, k, v = torch.randn(1, 4, 5, 8), torch.randn(1, 2, 5, 8), torch.randn(1, 2, 5, 8)
    allowed = torch.tril(torch.ones(5, 5, dtype=torch.bool))[None, None]
    allowed[..., -1, 1] = False
    mask = (
        allowed
        if boolean
        else torch.zeros_like(allowed, dtype=q.dtype).masked_fill(~allowed, -torch.inf)
    )
    weights = e7.last_sdpa_probabilities(q, k, mask, scale=0.27)
    expected = torch.nn.functional.scaled_dot_product_attention(
        q, k, v, mask, scale=0.27, enable_gqa=True
    )
    actual = weights @ v.repeat_interleave(2, dim=1)
    torch.testing.assert_close(actual, expected[..., -1:, :])
    assert torch.equal(weights[..., 1], torch.zeros_like(weights[..., 1]))


def test_selection_is_fit15_heldout5(tmp_path):
    val = tmp_path / "val"
    for class_id in range(100):
        directory = val / f"n{class_id:08d}"
        directory.mkdir(parents=True)
        for image_id in range(20):
            (directory / f"{image_id:02d}.JPEG").touch()
    rows = e7.select_imagenet_100x20(tmp_path)
    assert len(rows) == 2000
    assert sum(split == "fit" for _, _, split in rows) == 1500
    assert sum(split == "heldout" for _, _, split in rows) == 500
    assert e7.PROMPT == "A photo of"


def test_cls_loc_flat_validation_matches_class_directory_layout(tmp_path):
    flat = tmp_path / "flat"
    val = flat / "ILSVRC/Data/CLS-LOC/val"
    val.mkdir(parents=True)
    grouped = tmp_path / "grouped"
    entries = ["ImageId,PredictionString"]
    for class_id in range(101):
        synset = f"n{class_id:08d}"
        directory = grouped / "val" / synset
        directory.mkdir(parents=True)
        for image_id in range(21):
            name = f"ILSVRC2012_val_{class_id:03d}{image_id:03d}"
            (val / f"{name}.JPEG").touch()
            (directory / f"{name}.JPEG").touch()
            entries.append(f"{name},{synset} 1 2 3 4")
    # CSV order must not change selection or fit/heldout assignment.
    (flat / "LOC_val_solution.csv").write_text(
        entries[0] + "\n" + "\n".join(reversed(entries[1:])) + "\n"
    )
    compact = lambda rows: [(p.name, label, split) for p, label, split in rows]
    assert compact(e7.select_imagenet_100x20(flat)) == compact(e7.select_imagenet_100x20(grouped))


def test_sail_native_step_uses_returned_attention_value_and_post_o():
    class NativeAttention(torch.nn.Module):
        num_key_value_heads = 1
        head_dim = 2

        def __init__(self):
            super().__init__()
            self.v_proj = torch.nn.Linear(4, 2, bias=False)
            self.o_proj = torch.nn.Linear(4, 4, bias=False)

        def forward(self, hidden_states, **kwargs):
            assert kwargs["output_attentions"] is True
            values = self.v_proj(hidden_states).view(1, 3, 1, 2)
            probabilities = torch.softmax(torch.randn(1, 2, 3, 3), -1)
            expanded = e7.repeat_kv(values, 2).transpose(1, 2)
            pre_o = (probabilities @ expanded).transpose(1, 2).contiguous().flatten(2)
            return self.o_proj(pre_o), probabilities, None

    class Layer(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.input_layernorm = torch.nn.Identity()
            self.post_attention_layernorm = torch.nn.Identity()
            self.self_attn = NativeAttention()
            self.mlp = torch.nn.Linear(4, 4, bias=False)

    torch.manual_seed(7)
    layer = Layer()
    state = torch.randn(1, 3, 4)
    _, incoming, attention, values, actual_o = e7.sail_native_layer_step(
        layer, state, torch.zeros(1, 1, 3, 3), torch.arange(3)[None]
    )
    image = torch.tensor([[True, False, False]])
    _, _, reconstructed = e7.reconstruct_post_o(attention, values, image, layer.self_attn.o_proj)
    assert incoming is state
    assert torch.allclose(reconstructed, actual_o, atol=2e-6)


def test_eve_routed_o_uses_visual_projection_only_for_visual_queries():
    attention = torch.ones(1, 1, 2, 2) / 2
    values = torch.tensor([[[[1.0]], [[3.0]]]])
    image_keys = torch.tensor([[True, False]])
    text_o = torch.nn.Linear(1, 1, bias=False)
    visual_o = torch.nn.Linear(1, 1, bias=False)
    text_o.weight.data.fill_(2)
    visual_o.weight.data.fill_(5)
    image, other, total = e7.routed_post_o(
        attention, values, image_keys, text_o, visual_o, torch.tensor([[True, False]])
    )
    assert torch.allclose(image[:, :, 0], torch.tensor([[2.5, 1.0]]))
    assert torch.allclose(other[:, :, 0], torch.tensor([[7.5, 3.0]]))
    assert torch.allclose(total, image + other)
    text_o.bias = torch.nn.Parameter(torch.tensor([3.0]))
    visual_o.bias = torch.nn.Parameter(torch.tensor([-7.0]))
    image, other, total = e7.routed_post_o(
        attention, values, image_keys, text_o, visual_o, torch.tensor([[True, False]])
    )
    assert torch.allclose(image[:, :, 0], torch.tensor([[2.5, 1.0]]))
    assert torch.allclose(other[:, :, 0], torch.tensor([[7.5, 3.0]]))
    assert torch.allclose(total[:, :, 0], torch.tensor([[3.0, 7.0]]))


def test_closure_threshold_metric_is_relative_mae():
    error = e7.closure_error(torch.tensor([0.0, 102.0]), torch.tensor([1.0, 100.0]))
    assert abs(error["relative_mae"] - 3 / 101) < 1e-7


def test_flex_observer_uses_last_real_query_and_native_mask_not_padded_last_row():
    torch.manual_seed(41)
    q, k = torch.randn(1, 4, 8, 6), torch.randn(1, 2, 8, 6)
    # Five actual tokens, three padded. Also exclude a real key so merely
    # truncating the sequence is insufficient to reproduce this kernel mask.
    block = SimpleNamespace(mask_mod=lambda b, h, qi, ki: (ki <= qi) & (ki != 1))
    weights = e7.last_flex_probabilities(q, k, block, length=5, scale=0.37)
    logits = q[:, :, 4:5] @ k.repeat_interleave(2, dim=1)[:, :, :5].transpose(-1, -2) * 0.37
    logits[..., 1] = -torch.inf
    torch.testing.assert_close(weights, logits.softmax(-1))
    assert weights.shape == (1, 4, 1, 5)


def test_bf16_source_reconstruction_accumulates_before_rounding():
    attention = torch.tensor([[[[0.5, 0.5]]]], dtype=torch.bfloat16)
    values = torch.tensor([[[[258.0]], [[-256.0]]]], dtype=torch.bfloat16)
    projection = torch.nn.Linear(1, 1, bias=False).to(torch.bfloat16)
    projection.weight.data.fill_(1.25)
    _, _, total = e7.reconstruct_post_o(
        attention, values, torch.tensor([[True, False]]), projection
    )
    # Separate BF16 source projections round 161.25 to 161, yielding 1 instead.
    assert total.dtype == torch.float32
    assert total.item() == 1.25


@pytest.mark.parametrize("tag,size", [("neo10_2", 256), ("mono", 448), ("sail", 224)])
def test_native_preprocessing_uses_adapter_owned_transform(tag, size):
    images = [object()]

    def transform(actual_images, actual_size):
        assert actual_images is images
        assert actual_size == size
        raise RuntimeError("reached adapter transform")

    adapter = SimpleNamespace(
        impl=None,
        model=None,
        device="cpu",
        base_module=SimpleNamespace(image_net_tensor=transform),
    )
    with pytest.raises(RuntimeError, match="reached adapter transform"):
        if tag == "sail":
            e7.prepare_sail_native(adapter, images)
        else:
            e7.prepare_native(adapter, images, tag)
