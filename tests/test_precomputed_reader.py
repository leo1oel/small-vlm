"""Precomputed image sources: exact control, depth mapping, gradients and cache."""

import copy

import pytest
import torch
from test_caption_structure import inputs, tiny_model


def build(mode):
    return tiny_model(
        source_conditional_separate_sources=True,
        source_conditional_precomputed_source="final" if mode.startswith("final-text-") else mode,
        source_conditional_reuse_text_o=mode.startswith("final-text-"),
        source_conditional_text_kv_image_read=mode == "final-text-kvo",
        num_hidden_layers=4,
        layer_types=["full_attention"] * 4,
        vision_distill_transplant_num_layers=4,
        cross_modal_mask_window=[1, 4],
    )


def batch():
    data = inputs()
    for key in ("input_ids", "labels", "attention_mask"):
        data[key] = data[key].repeat(2, 1)
    data["input_ids"][1, 1:3] = torch.tensor([25, 26])
    data["images"].append(torch.randn(2, 48))
    data["image_position_ids"].append(torch.tensor([[0, 0], [1, 0]]))
    return data


def test_same_source_matches_native_outputs_and_all_gradients():
    native, same = build("none").train(), build("same").train()
    same.load_state_dict(native.state_dict(), strict=True)
    data = batch()
    expected, actual = native(**data), same(**data)
    torch.testing.assert_close(actual.logits, expected.logits, atol=2e-6, rtol=2e-5)
    expected.loss.backward()
    actual.loss.backward()
    for (name, p), (other, q) in zip(
        native.named_parameters(), same.named_parameters(), strict=True
    ):
        assert name == other and (p.grad is None) == (q.grad is None), name
        if p.grad is not None:
            torch.testing.assert_close(p.grad, q.grad, atol=2e-6, rtol=2e-4, msg=name)


@pytest.mark.parametrize(
    "mode,depths", [("same", [0, 1, 2, 3]), ("final", [4] * 4), ("double", [2, 4, 4, 4])]
)
def test_sources_match_main_visual_states_and_cannot_see_caption(mode, depths):
    model = build(mode).eval()
    data = batch()
    states = []
    handles = [
        layer.register_forward_pre_hook(lambda _m, a: states.append(a[0]))
        for layer in model.model.layers
    ]
    handles.append(model.model.norm.register_forward_pre_hook(lambda _m, a: states.append(a[0])))
    try:
        model(**data)
    finally:
        for handle in handles:
            handle.remove()
    # First five states are image-only; last five are the ordinary caption pass.
    assert len(states) == 10
    sources = [layer.self_attn._source_precomputed_state for layer in model.model.layers]
    for source, depth in zip(sources, depths, strict=True):
        # The shorter caption row receives two LEFT padding rows after splice.
        expected = torch.cat([states[5 + depth][0, :4], states[5 + depth][1, 2:4]])
        torch.testing.assert_close(source, expected, atol=2e-6, rtol=2e-5)
    changed = copy.deepcopy(data)
    changed["input_ids"][:, 1:4] = 31
    model(**changed)
    for old, layer in zip(sources, model.model.layers, strict=True):
        torch.testing.assert_close(old, layer.self_attn._source_precomputed_state, atol=0, rtol=0)
    if mode != "same":
        model.train()
        out = model(**data)
        source = model.model.layers[0].self_attn._source_precomputed_state
        source.retain_grad()
        out.loss.backward()
        assert source.grad is not None and source.grad.abs().sum() > 0


@pytest.mark.parametrize("mode", ["same", "final", "double", "final-text-o", "final-text-kvo"])
def test_generation_cache_reload_and_fresh_image(mode, tmp_path):
    model = build(mode).eval()
    model.save_pretrained(tmp_path)
    restored = type(model).from_pretrained(tmp_path).eval()
    assert set(restored.state_dict()) == set(model.state_dict())
    for offset in (0.0, 0.7):
        data = inputs()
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
        uncached = restored.generate(**kwargs, use_cache=False)
        torch.testing.assert_close(cached.sequences, uncached.sequences)
        for a, b in zip(cached.scores, uncached.scores, strict=True):
            torch.testing.assert_close(a, b, atol=2e-6, rtol=2e-5)
        original = model.generate(**kwargs, use_cache=True)
        torch.testing.assert_close(cached.sequences, original.sequences)


def test_precomputed_sources_reject_checkpoint_replay():
    model = build("final").train()
    model.gradient_checkpointing_enable()
    with pytest.raises(ValueError, match="checkpoint replay"):
        model(**inputs())


def test_final_text_kv_uses_normalized_final_source_not_current_image_rows(monkeypatch):
    model = build("final-text-kvo").train()
    reference = build("final-text-o").train()
    with torch.no_grad():
        for layer in model.model.layers:
            layer.self_attn.k_proj.proj_visual.weight.normal_(mean=0.1, std=0.08)
            layer.self_attn.v_proj.proj_visual.weight.normal_(mean=-0.1, std=0.08)
    reference.load_state_dict(model.state_dict(), strict=True)
    captured = {}
    for index, layer in enumerate(model.model.layers):
        for name in ("k_proj", "v_proj"):
            proj = getattr(layer.self_attn, name)
            original = proj._text_cls_forward

            def record(module, states, original=original, key=(index, name)):
                if states.ndim == 2:
                    captured[key] = states
                return original(module, states)

            monkeypatch.setattr(proj, "_text_cls_forward", record)
    data = batch()
    actual = model(**data)
    expected = reference(**data)
    assert not torch.allclose(actual.logits, expected.logits, atol=1e-6, rtol=1e-5)
    for index, (layer, old) in enumerate(
        zip(model.model.layers, reference.model.layers, strict=True)
    ):
        attn = layer.self_attn
        source = attn._source_precomputed_state
        torch.testing.assert_close(source, old.self_attn._source_precomputed_state)
        normalized = attn._source_cross_layer_norm[0](source)
        for name in ("k_proj", "v_proj"):
            torch.testing.assert_close(captured[index, name], normalized)
    source = model.model.layers[-1].self_attn._source_precomputed_state
    source.retain_grad()
    actual.loss.backward()
    assert source.grad is not None and source.grad.abs().sum() > 0
    for layer in model.model.layers:
        for name in ("k_proj", "v_proj"):
            assert getattr(layer.self_attn, name).weight.grad.abs().sum() > 0


def test_text_o_reuse_equals_tied_independent_o_and_sums_gradients():
    reference, shared = build("final").train(), build("final-text-o").train()
    with torch.no_grad():
        for layer in reference.model.layers:
            attn = layer.self_attn
            # Deliberately distinct visual/text O catches wrong projection routing.
            attn.o_proj.proj_visual.weight.normal_(mean=0.1, std=0.05)
            attn.conditional_image_o_proj.weight.copy_(attn.o_proj.weight)
    shared.load_state_dict(
        {k: v for k, v in reference.state_dict().items() if "conditional_image_o_proj" not in k},
        strict=True,
    )
    assert not any("conditional_image_o_proj" in k for k in shared.state_dict())
    expected_removed = sum(
        layer.self_attn.conditional_image_o_proj.weight.numel() for layer in reference.model.layers
    )
    assert (
        sum(p.numel() for p in reference.parameters()) - sum(p.numel() for p in shared.parameters())
        == expected_removed
    )
    data = batch()
    expected, actual = reference(**data), shared(**data)
    torch.testing.assert_close(actual.logits, expected.logits, atol=3e-6, rtol=3e-5)
    expected.loss.backward()
    actual.loss.backward()
    for old, new in zip(reference.model.layers, shared.model.layers, strict=True):
        a, b = old.self_attn, new.self_attn
        torch.testing.assert_close(
            b.o_proj.weight.grad,
            a.o_proj.weight.grad + a.conditional_image_o_proj.weight.grad,
            atol=3e-6,
            rtol=3e-4,
        )
        torch.testing.assert_close(
            b.o_proj.proj_visual.weight.grad, a.o_proj.proj_visual.weight.grad, atol=3e-6, rtol=3e-4
        )


def test_final_text_kvo_matches_explicit_two_softmax_attention():
    from transformers.models.qwen3.modeling_qwen3 import apply_rotary_pos_emb

    model = build("final-text-kvo").eval()
    captured = []

    def capture(module, args, kwargs, output):
        if not module._source_precompute_running:
            captured.append((module, kwargs, output[0]))

    handles = [
        layer.self_attn.register_forward_hook(capture, with_kwargs=True)
        for layer in model.model.layers
    ]
    try:
        model(**inputs())
    finally:
        for handle in handles:
            handle.remove()
    assert len(captured) == 4
    for attn, kwargs, actual in captured:
        hidden = kwargs["hidden_states"]
        source = attn._source_cross_layer_norm[0](attn._source_precomputed_state)
        n_image = len(source)
        memory = torch.cat([source[None], hidden[:, n_image:]], dim=1)

        def project(rows, proj, norm=None, head_dim=attn.head_dim):
            values = torch.nn.functional.linear(rows, proj.weight, proj.bias)
            values = values.view(1, rows.shape[1], -1, head_dim)
            return (norm(values) if norm is not None else values).transpose(1, 2)

        q = project(hidden, attn.q_proj, attn.q_norm)
        k = project(memory, attn.k_proj, attn.k_norm)
        v = project(memory, attn.v_proj)
        q, k = apply_rotary_pos_emb(q, k, *kwargs["position_embeddings"])
        k = k.repeat_interleave(attn.num_key_value_groups, dim=1)
        v = v.repeat_interleave(attn.num_key_value_groups, dim=1)
        scores = (q[:, :, n_image:] @ k.transpose(-1, -2)) * attn.scaling
        # Independent reference: explicit source softmaxes, no production SDPA
        # or source-mask helper. The fixture has one image followed by text.
        image_weights = scores[..., :n_image].softmax(dim=-1)
        text_scores = scores[..., n_image:]
        causal = torch.ones_like(text_scores, dtype=torch.bool).tril()
        text_weights = text_scores.masked_fill(~causal, -torch.inf).softmax(dim=-1)
        message = image_weights @ v[:, :, :n_image] + text_weights @ v[:, :, n_image:]
        message = message.transpose(1, 2).reshape(1, hidden.shape[1] - n_image, -1)
        expected = torch.nn.functional.linear(message, attn.o_proj.weight, attn.o_proj.bias)
        torch.testing.assert_close(actual[:, n_image:], expected, atol=2e-6, rtol=2e-5)
        # Same memory/Q/K/V/O does NOT make this ordinary joint attention.
        joint_scores = torch.cat(
            [scores[..., :n_image], text_scores.masked_fill(~causal, -torch.inf)], dim=-1
        )
        joint = joint_scores.softmax(dim=-1) @ v
        joint = joint.transpose(1, 2).reshape_as(message)
        joint = torch.nn.functional.linear(joint, attn.o_proj.weight, attn.o_proj.bias)
        assert not torch.allclose(actual[:, n_image:], joint, atol=2e-6, rtol=2e-5)
