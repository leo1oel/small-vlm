"""Parallel writer/carrier states: lag, routing, gradients, cache and reload."""

import copy

import pytest
import torch
from test_caption_structure import inputs, tiny_model
from test_precomputed_reader import batch


def build(mode="delta"):
    model = tiny_model(source_routed_attention_mode="none", native_dual_image_stream=mode)
    model.config._attn_implementation = "sdpa_xmodal"
    return model


def test_writer_exact_and_cannot_see_caption_or_mapping():
    ordinary, dual = build("none").eval(), build("linear_delta").eval()
    dual.load_state_dict(ordinary.state_dict(), strict=False)
    source = []
    handle = ordinary.model.norm.register_forward_pre_hook(lambda _m, a: source.append(a[0]))
    data = batch()
    ordinary(**data)
    handle.remove()
    dual(**data)
    rows = dual.model.layers[0].self_attn.q_proj._visual_mask.squeeze(-1).bool()
    actual = dual.model.dual_image_stream.visual.detach().clone()
    torch.testing.assert_close(actual[rows], source[0][rows], atol=1e-6, rtol=1e-5)
    changed = copy.deepcopy(data)
    changed["input_ids"][:, 1:] = 30
    with torch.no_grad():
        dual.model.dual_image_stream.weight.normal_()
    dual(**changed)
    torch.testing.assert_close(
        actual[rows], dual.model.dual_image_stream.visual[rows], atol=1e-6, rtol=1e-5
    )


def test_identity_mapping_has_same_initial_function_and_live_gradients():
    plain, linear = build().train(), build("linear_delta").train()
    missing, unexpected = linear.load_state_dict(plain.state_dict(), strict=False)
    assert missing == ["model.dual_image_stream.weight"] and not unexpected
    data = batch()
    a, b = plain(**data), linear(**data)
    torch.testing.assert_close(a.logits, b.logits, atol=1e-6, rtol=1e-5)
    a.loss.backward()
    b.loss.backward()
    assert linear.model.dual_image_stream.weight.grad.abs().sum() > 0
    assert linear.model.layers[0].self_attn.o_proj.proj_visual.weight.grad.abs().sum() > 0
    for name, parameter in plain.named_parameters():
        other = dict(linear.named_parameters())[name]
        assert (parameter.grad is None) == (other.grad is None), name
        if parameter.grad is not None:
            torch.testing.assert_close(parameter.grad, other.grad, atol=2e-6, rtol=2e-4)


@pytest.mark.parametrize("mode", ["delta", "linear_delta"])
def test_cache_reload_batch_padding_and_fresh_images(mode, tmp_path):
    model = build(mode).eval()
    if mode == "linear_delta":
        with torch.no_grad():
            model.model.dual_image_stream.weight.add_(0.03)
    model.save_pretrained(tmp_path)
    restored = type(model).from_pretrained(tmp_path).eval()
    assert set(restored.state_dict()) == set(model.state_dict())
    for name, value in model.state_dict().items():
        torch.testing.assert_close(restored.state_dict()[name], value)
    for offset in (0.0, 0.7):
        data = batch()
        data["images"][0] += offset
        kwargs = dict(
            inputs=data["input_ids"][:, :1],
            images=data["images"],
            image_position_ids=data["image_position_ids"],
            min_new_tokens=4,
            max_new_tokens=4,
            do_sample=False,
            return_dict_in_generate=True,
            output_scores=True,
        )
        cached = restored.generate(**kwargs, use_cache=True)
        full = restored.generate(**kwargs, use_cache=False)
        expected = model.generate(**kwargs, use_cache=True)
        assert torch.equal(cached.sequences, full.sequences)
        for a, b, c in zip(cached.scores, full.scores, expected.scores, strict=True):
            torch.testing.assert_close(a, b, atol=1e-5, rtol=1e-4)
            torch.testing.assert_close(a, c, atol=1e-5, rtol=1e-4)
        assert cached.past_key_values.get_seq_length() == 7  # 4 image slots +3 fed tokens
        assert cached.past_key_values.layers[0].keys.shape[0] == 2  # reader B, not packed2B
        assert restored.model.dual_image_stream.visual is None
    text = torch.tensor([[10, 11, 12]])
    ordinary = build("none").eval()
    ordinary.load_state_dict(
        {
            k: v
            for k, v in model.state_dict().items()
            if not k.startswith("model.dual_image_stream.")
        }
    )
    torch.testing.assert_close(model(input_ids=text).logits, ordinary(input_ids=text).logits)


def test_same_layer_visual_output_does_not_feed_same_layer_reader():
    model = build().eval()
    data = inputs()
    first_reader = []
    handle = model.model.layers[0].register_forward_hook(
        lambda _m, _a, out: first_reader.append(out)
    )
    model(**data)
    before = first_reader[-1].detach().clone()
    with torch.no_grad():
        model.model.layers[0].self_attn.o_proj.proj_visual.weight.add_(0.2)
    model(**data)
    handle.remove()
    # Wrong same-layer coupling changes this output. Correct lag changes only
    # the NEXT reader layer through the stored writer increment.
    torch.testing.assert_close(before, first_reader[-1], atol=0, rtol=0)


def test_backbone_checkpoint_replay_rejected():
    model = build().train()
    model.gradient_checkpointing_enable()
    with pytest.raises(ValueError, match="checkpoint replay"):
        model(**inputs())
