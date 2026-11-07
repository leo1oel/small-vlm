"""SMA-66: the training controls of the two-pass and separate-softmax thesis.

P+SEP (``n-twopass-rsep``) is SMA-65's P with R-SEP proper in the second pass: text
queries read text keys alone in the plain softmax and the second pass's image rows alone
in a separate softmax through a per-layer W_O that starts at zero, so the second pass has
no mixed read. R-JOINT (``n-reader-joint``) is SMA-60's R-SEP with the joint softmax mass:
one softmax over text and image keys, its text part through the native O and its image
part through the reader W_O, so it differs from R-SEP only in how each source's message
is weighted. P-none (``n-none-twopass``) is P on N-none's init. Each arm's step-0
reference is pinned here; the default paths are pinned by the experiment's before/after
bit-identity run (experiments/2026-11-07-thesis-controls/setup/).
"""

import copy
import math
import os
import subprocess
import sys
import types
from pathlib import Path
from typing import Any

import pytest
import torch
from hydra import compose, initialize_config_dir
from test_caption_structure import tiny_model
from test_route_selfdistill import (
    LAYERS,
    batch,
    flex_levers_match_stock_attention_on_cuda,
    own_teacher,
)
from test_sma60_readers import IMAGE_ROWS, SEPARATE, _forward, _n_dist
from test_source_routed_attention import _config
from test_twopass_reader import (
    TWO_PASS,
    generate,
    logits,
    plain_two_pass,
    prompt_first,
    prompt_length,
    rotate,
    two_pass_states,
    with_reader,
)
from transformers.models.qwen3 import modeling_qwen3 as M

from vlm.inference.eval import set_self_distill_eval_path
from vlm.models.modeling_vlm import (
    init_source_routed_attention,
    init_visual_experts_from_text,
    install_source_routed_attention,
    install_visual_experts,
    plain_reader_pass,
    repeat_kv,
    self_distill_reader_attentions,
)
from vlm.train.optimizer import configure_optimizers
from vlm.train.training_arguments import TrainingArguments
from vlm.vlm import CONFIG_PATH, _source_routing_structure_mismatch, load_model

SEP = dict(self_distill_second_pass_separate_sources=True)
JOINT = {**SEPARATE, "source_conditional_joint_mass": True}


def p_sep(plain, perturb=False, **overrides):
    """P+SEP on P's weights: the reader's W_O at its fresh zero, or moved off it."""
    return with_reader(plain, perturb=perturb, **SEP, **overrides)


def other_images(data):
    """The same captions with different images."""
    torch.manual_seed(5)
    data = dict(data)
    data["images"] = [torch.randn_like(image) for image in data["images"]]
    return data


def without_the_first_caption_target(data):
    """The batch with the target the last image row predicts (the first caption token
    after the image) ignored, so every remaining target is predicted by a text row."""
    data = dict(data)
    labels = data["labels"].clone()
    first = (data["input_ids"] == -200).int().argmax(dim=1) + 1
    labels[torch.arange(labels.shape[0]), first] = -100
    data["labels"] = labels
    return data


def text_after_image(prepared):
    """Text rows after the first image row, and image rows, of a spliced batch."""
    image = prepared.image_mask
    positions = torch.arange(image.shape[1])[None]
    before = positions < image.float().argmax(dim=1, keepdim=True)
    return ~image & ~before, image


# ---------------------------------------------------------------------------
# P+SEP: R-SEP proper in the second pass
# ---------------------------------------------------------------------------


def test_second_pass_separate_sources_need_the_reader():
    with pytest.raises(ValueError, match="require the second-pass image reader"):
        own_teacher(perturb=False, **TWO_PASS, **SEP)
    plain = plain_two_pass()
    reader = with_reader(plain)
    assert not any(a._self_distill_reader_separate for a in self_distill_reader_attentions(reader))
    model = p_sep(plain)
    attentions = self_distill_reader_attentions(model)
    assert len(attentions) == LAYERS and all(a._self_distill_reader_separate for a in attentions)


@pytest.mark.parametrize("make", [batch, prompt_first])
def test_a_fresh_p_sep_second_pass_text_reads_no_image(make):
    # Step 0: text queries read text keys alone and the zero W_O adds nothing, so the
    # second pass's text rows do not depend on the image at all. The last image row,
    # which predicts the first caption token, still reads the image rows as in P.
    plain = plain_two_pass().eval()
    model = p_sep(plain).eval()
    set_self_distill_eval_path(plain, "two_pass")
    set_self_distill_eval_path(model, "two_pass")
    data = make()
    ours, prepared = two_pass_states(model, data)
    theirs, _ = two_pass_states(plain, data)
    after, image = text_after_image(prepared)
    # Image rows and text before the first image row run P's second pass.
    torch.testing.assert_close(ours[~after], theirs[~after], atol=1e-6, rtol=1e-5)
    # Text after the image is the same function of the caption whatever the image.
    swapped, _ = two_pass_states(model, other_images(data))
    torch.testing.assert_close(swapped[after], ours[after], atol=0, rtol=0)
    # P's text reads the image, so there the swap moves it.
    moved, _ = two_pass_states(plain, other_images(data))
    assert (moved[after] - theirs[after]).abs().max() > 1e-4
    # The training loss sees the image only through the first caption target: without
    # it, P+SEP's loss is exactly the same with other images; with it, it is not.
    model.train()
    blind = without_the_first_caption_target(data)
    torch.testing.assert_close(
        model(**other_images(blind)).loss, model(**blind).loss, atol=0, rtol=0
    )
    assert not torch.equal(model(**other_images(data)).loss, model(**data).loss)


def test_a_fresh_p_sep_is_the_caption_alone_at_its_two_pass_positions():
    # The step-0 reference: the second pass over the caption tokens alone, no image rows,
    # each at the position it holds after the image (1D RoPE, the second pass's norms).
    model = p_sep(plain_two_pass()).eval()
    data = batch()
    rows = data["images"][0].shape[0]
    caption = data["input_ids"][:, 1:]
    positions = torch.arange(rows, rows + caption.shape[1])[None].expand(caption.shape[0], -1)
    full = logits(model, data, "two_pass")
    with torch.no_grad():
        alone = model(input_ids=caption, position_ids=positions, use_cache=False).logits
    torch.testing.assert_close(full[:, rows:], alone, atol=2e-5, rtol=2e-5)


def r_sep(**overrides):
    """SMA-60 R-SEP on the tiny native backbone of test_route_selfdistill.native."""
    return tiny_model(
        source_routed_attention_mode="conditional_image_reader",
        source_conditional_separate_sources=True,
        attn_implementation="sdpa_xmodal",
        num_hidden_layers=LAYERS,
        layer_types=["full_attention"] * LAYERS,
        vision_distill_transplant_num_layers=LAYERS,
        cross_modal_mask_window=[1, LAYERS],
        **overrides,
    )


def test_a_fresh_p_sep_shares_r_seps_text_blind_caption_rows():
    # The caption rows of a fresh P+SEP and a fresh R-SEP compute the same function: the
    # caption reads only itself, on the text weights and the LM's norm gains, at the same
    # positions (the native MRoPE gives text rows their sequence positions, as the second
    # pass's 1D RoPE does). The two step-0 losses differ only in the first caption
    # target, which each model's last image row predicts from its own image path (the
    # second pass's re-encoded rows against the single pass's rows).
    _, plain = own_teacher(perturb=False, **TWO_PASS)
    model = p_sep(plain).train()
    reference = r_sep().train()
    missing, unexpected = reference.load_state_dict(model.state_dict(), strict=False)
    assert missing and all("conditional_image_o_proj" in key for key in missing)
    assert unexpected and all(".self_distill_teacher." in key for key in unexpected)
    with torch.no_grad():
        for layer in reference.model.layers:
            layer.self_attn.conditional_image_o_proj.weight.zero_()
    data = batch()
    assert bool((data["input_ids"][:, 0] == -200).all())
    caption = without_the_first_caption_target(data)
    torch.testing.assert_close(model(**caption).loss, reference(**caption).loss, atol=0, rtol=1e-5)
    assert not torch.allclose(model(**data).loss, reference(**data).loss, rtol=1e-5)
    # Text before the image too.
    other = without_the_first_caption_target(prompt_first())
    torch.testing.assert_close(model(**other).loss, reference(**other).loss, atol=0, rtol=1e-5)


def test_p_sep_reads_text_and_image_in_two_softmaxes():
    model = p_sep(plain_two_pass(), perturb=True).eval()
    data = prompt_first()
    attention = model.model.layers[1].self_attn
    calls = []
    pre = attention.register_forward_pre_hook(
        lambda _m, args, kwargs: calls.append([dict(kwargs), args]), with_kwargs=True
    )
    post = attention.register_forward_hook(lambda _m, _a, out: calls[-1].append(out[0]))
    try:
        set_self_distill_eval_path(model, "two_pass")
        with torch.no_grad():
            model(**data)
    finally:
        pre.remove()
        post.remove()
    assert len(calls) == 2
    kwargs, args, output = calls[1]
    hidden = kwargs.get("hidden_states", args[0] if args else None)
    cos, sin = kwargs["position_embeddings"]
    mask = kwargs.get("attention_mask")
    batch_size, length, _ = hidden.shape
    image = torch.zeros(batch_size, length, dtype=torch.bool)
    image[:, 1:5] = True  # the text token, then the image's four rows
    with torch.no_grad(), plain_reader_pass(model):
        plain_read = type(attention).forward(attention, hidden, (cos, sin), mask)[0]
        shape = (batch_size, length, -1, attention.head_dim)
        q = attention.q_norm(attention.q_proj(hidden).view(shape)).transpose(1, 2)
        k = attention.k_norm(attention.k_proj(hidden).view(shape)).transpose(1, 2)
        v = attention.v_proj(hidden).view(shape).transpose(1, 2)
        q, k = (
            q * cos.unsqueeze(1) + rotate(q) * sin.unsqueeze(1),
            k * cos.unsqueeze(1) + rotate(k) * sin.unsqueeze(1),
        )
        groups = attention.num_key_value_groups
        k, v = repeat_kv(k, groups), repeat_kv(v, groups)
        scores = q @ k.transpose(-1, -2) / math.sqrt(attention.head_dim)
        causal = torch.ones(length, length, dtype=torch.bool).tril()[None, None]
        keys = image[:, None, None, :]

        def read(allowed):
            weights = scores.masked_fill(~allowed, float("-inf")).softmax(dim=-1)
            out = weights.nan_to_num(0.0) @ v
            return out.transpose(1, 2).reshape(batch_size, length, -1)

        text_read = attention.o_proj(read(causal & ~keys))
        expected = text_read + attention._self_distill_reader_o[0](read(causal & keys))
        expected[:, 0] = text_read[:, 0]  # no image key before the first text token
        expected = torch.where(image.unsqueeze(-1), plain_read, expected)
    torch.testing.assert_close(output, expected, atol=1e-5, rtol=1e-4)
    # Text before the image and the image rows: P's plain read.
    torch.testing.assert_close(output[:, :5], plain_read[:, :5], atol=1e-6, rtol=1e-5)
    # Text after the image no longer reads it in the plain softmax.
    assert (text_read[:, 5:] - plain_read[:, 5:]).abs().max() > 1e-4


def image_path_gradients(model, data):
    model.zero_grad(set_to_none=True)
    model(**data).loss.backward()
    return {
        name: parameter.grad
        for name, parameter in model.named_parameters()
        if "proj_visual" in name or ".self_distill_teacher.connector." in name
    }


def test_at_step_zero_the_image_reaches_the_loss_through_the_last_image_row_alone():
    # Text starts blind to the image, so at step 0 the image path (the single pass's
    # visual weights, the connector, the second pass's image rows) is trained only by
    # the first caption target, which the last image row predicts; the writers get
    # gradient from every caption row after the image, as R-SEP's do.
    model = p_sep(plain_two_pass()).train()
    data = batch()
    grads = image_path_gradients(model, data)
    writers = list(model.model.self_distill_teacher.reader_o)
    assert all(w.weight.grad is not None and w.weight.grad.abs().sum() > 0 for w in writers)
    assert grads and all(g is not None and bool(g.ne(0).any()) for g in grads.values())
    for name, grad in image_path_gradients(model, without_the_first_caption_target(data)).items():
        assert grad is None or not bool(grad.ne(0).any()), name
    assert all(w.weight.grad is not None and w.weight.grad.abs().sum() > 0 for w in writers)
    # Once the writers move, every caption row reads the image through them.
    with torch.no_grad():
        for writer in writers:
            writer.weight.normal_(std=0.05)
    moved = image_path_gradients(model, without_the_first_caption_target(data))
    assert any(g is not None and bool(g.ne(0).any()) for g in moved.values())


def test_the_p_sep_checkpoint_reloads_exactly(tmp_path):
    model = p_sep(plain_two_pass(), perturb=True).eval()
    model.save_pretrained(tmp_path)
    restored = (
        type(model)
        .from_pretrained(tmp_path, attn_implementation=model.config._attn_implementation)
        .eval()
    )
    assert restored.config.self_distill_second_pass_separate_sources
    attentions = self_distill_reader_attentions(restored)
    assert len(attentions) == LAYERS and all(a._self_distill_reader_separate for a in attentions)
    saved, loaded = model.state_dict(), restored.state_dict()
    assert set(loaded) == set(saved)
    for name in saved:
        torch.testing.assert_close(loaded[name], saved[name], atol=0, rtol=0, msg=name)
    data = prompt_first()
    for path in ("single", "two_pass"):
        torch.testing.assert_close(
            logits(restored, data, path), logits(model, data, path), atol=0, rtol=0
        )
    first, second = generate(model, data, "two_pass"), generate(restored, data, "two_pass")
    torch.testing.assert_close(second.sequences, first.sequences, atol=0, rtol=0)


@pytest.mark.parametrize("make", [batch, prompt_first])
def test_cached_p_sep_generation_reads_the_prompt_image_only_through_the_reader(make):
    model = p_sep(plain_two_pass(), perturb=True).eval()
    data = make()
    out = generate(model, data, "two_pass")
    prompt = prompt_length(data)
    ids = torch.cat([data["input_ids"][:, :prompt], out.sequences], dim=1)
    with torch.no_grad():
        forced = model(
            input_ids=ids,
            attention_mask=torch.ones_like(ids),
            images=data["images"],
            image_position_ids=data["image_position_ids"],
            use_cache=False,
        ).logits
    start = prompt - 1 + data["images"][0].shape[0] - 1
    for step, step_logits in enumerate(out.logits):
        torch.testing.assert_close(step_logits, forced[:, start + step], atol=2e-5, rtol=2e-4)
    uncached = generate(model, data, "two_pass", use_cache=False)
    torch.testing.assert_close(uncached.sequences, out.sequences)
    assert all(
        a._self_distill_reader_cached_keys is None for a in self_distill_reader_attentions(model)
    )
    # The decode steps read the image only through the reader: without it they move.
    blind = copy.deepcopy(model)
    with torch.no_grad():
        for writer in blind.model.self_distill_teacher.reader_o:
            writer.weight.zero_()
    assert not torch.allclose(generate(blind, data, "two_pass").logits[-1], out.logits[-1])


# ---------------------------------------------------------------------------
# R-JOINT: R-SEP's two paths under the joint softmax
# ---------------------------------------------------------------------------


def _single_pass_reader(base: Any, **attributes: Any) -> Any:
    """A reader on N-dist's weights, in the production order (SMA-60's ``_arm``)."""
    torch.manual_seed(1)
    config = _config()
    for key, value in attributes.items():
        setattr(config, key, value)
    model = M.Qwen3Model(config)
    install_visual_experts(model, config)
    install_source_routed_attention(model, config)
    missing, unexpected = model.load_state_dict(base.state_dict(), strict=False)
    assert not unexpected and missing
    assert all("conditional_image_o_proj" in key for key in missing)
    init_source_routed_attention(model)
    return model


def _layer_call(model: Any, layer: int = 0) -> tuple[dict, Any, torch.Tensor]:
    """The inputs and output of one attention call in ``_forward``."""
    attention = model.layers[layer].self_attn
    calls = []
    pre = attention.register_forward_pre_hook(
        lambda _m, args, kwargs: calls.append([dict(kwargs), args]), with_kwargs=True
    )
    post = attention.register_forward_hook(lambda _m, _a, out: calls[-1].append(out[0]))
    try:
        with torch.no_grad():
            _forward(model)
    finally:
        pre.remove()
        post.remove()
    assert len(calls) == 1
    return calls[0][0], calls[0][1], calls[0][2]


def _layer_reads(attention: Any, kwargs: dict, args: Any) -> dict[str, torch.Tensor]:
    """By hand: the joint softmax's text and image parts, R-SEP's two messages and the
    joint text mass alpha_T, per head, for every query of one attention call."""
    hidden = kwargs.get("hidden_states", args[0] if args else None)
    cos, sin = kwargs["position_embeddings"]
    mask = kwargs["attention_mask"]
    allowed = mask if mask.dtype == torch.bool else mask > -1.0e4
    batch_size, length, _ = hidden.shape
    shape = (batch_size, length, -1, attention.head_dim)
    q = attention.q_norm(attention.q_proj(hidden).view(shape)).transpose(1, 2)
    k = attention.k_norm(attention.k_proj(hidden).view(shape)).transpose(1, 2)
    v = attention.v_proj(hidden).view(shape).transpose(1, 2)
    q, k = M.apply_rotary_pos_emb(q, k, cos, sin)
    k = repeat_kv(k, attention.num_key_value_groups)
    v = repeat_kv(v, attention.num_key_value_groups)
    scores = (q @ k.transpose(-1, -2)) * attention.scaling
    image = torch.zeros(batch_size, length, dtype=torch.bool)
    image[:, :IMAGE_ROWS] = True
    keys = image[:, None, None, :]

    def softmax(edges):
        return scores.masked_fill(~edges, float("-inf")).softmax(dim=-1).nan_to_num(0.0)

    def flat(x):
        return x.transpose(1, 2).reshape(batch_size, length, -1)

    joint = softmax(allowed)
    return {
        "joint_text": flat(joint.masked_fill(keys, 0.0) @ v),
        "joint_image": flat(joint.masked_fill(~keys, 0.0) @ v),
        "joint": flat(joint @ v),
        "sep_text": softmax(allowed & ~keys) @ v,
        "sep_image": softmax(allowed & keys) @ v,
        "alpha_text": joint.masked_fill(keys, 0.0).sum(dim=-1, keepdim=True),
    }


def test_a_fresh_r_joint_starts_at_n_dist_with_the_image_values_dropped_from_text():
    base = _n_dist().eval()
    model = _single_pass_reader(base, **JOINT).eval()
    for layer in model.layers:
        writer = layer.self_attn.conditional_image_o_proj
        assert writer.bias is None and writer.weight.abs().sum() == 0
    kwargs, args, output = _layer_call(model)
    attention = model.layers[0].self_attn
    with torch.no_grad():
        reads = _layer_reads(attention, kwargs, args)
        # Text rows: the joint softmax's text part alone, through the native (text) O.
        expected_text = attention.o_proj(reads["joint_text"])
        # Image rows: N-dist's read (their image_encoder rows hold image keys alone).
        expected_image = attention.o_proj(reads["joint"])
    torch.testing.assert_close(
        output[:, IMAGE_ROWS:], expected_text[:, IMAGE_ROWS:], atol=1e-5, rtol=1e-4
    )
    torch.testing.assert_close(
        output[:, :IMAGE_ROWS], expected_image[:, :IMAGE_ROWS], atol=1e-5, rtol=1e-4
    )
    # Whole model: image rows are N-dist's; text rows are neither N-dist's (the image
    # writes nothing yet) nor text-blind N-dist's (the image keys still take mass).
    with torch.no_grad():
        actual, native, blind = (
            _forward(model),
            _forward(base),
            _forward(base, text_reads_image=False),
        )
    torch.testing.assert_close(actual[:, :IMAGE_ROWS], native[:, :IMAGE_ROWS], atol=1e-5, rtol=1e-5)
    assert (actual[:, IMAGE_ROWS:] - native[:, IMAGE_ROWS:]).abs().max() > 1e-3
    assert (actual[:, IMAGE_ROWS:] - blind[:, IMAGE_ROWS:]).abs().max() > 1e-3


def test_r_joint_differs_from_r_sep_only_in_the_softmax_normalization():
    base = _n_dist().eval()
    joint = _single_pass_reader(base, **JOINT).eval()
    separate = _single_pass_reader(base, **SEPARATE).eval()
    with torch.no_grad():
        for a, b in zip(joint.layers, separate.layers, strict=True):
            weight = torch.randn_like(a.self_attn.conditional_image_o_proj.weight) * 0.1
            a.self_attn.conditional_image_o_proj.weight.copy_(weight)
            b.self_attn.conditional_image_o_proj.weight.copy_(weight)
    kwargs, args, joint_out = _layer_call(joint)
    _, _, separate_out = _layer_call(separate)
    attention = joint.layers[0].self_attn
    with torch.no_grad():
        reads = _layer_reads(attention, kwargs, args)
        alpha = reads["alpha_text"]
        batch_size, length = alpha.shape[0], alpha.shape[2]

        def flat(x):
            return x.transpose(1, 2).reshape(batch_size, length, -1)

        # The algebra: the joint softmax's parts are R-SEP's messages times each
        # source's joint mass.
        torch.testing.assert_close(
            reads["joint_text"], flat(alpha * reads["sep_text"]), atol=1e-6, rtol=1e-5
        )
        torch.testing.assert_close(
            reads["joint_image"], flat((1 - alpha) * reads["sep_image"]), atol=1e-6, rtol=1e-5
        )
        writer = attention.conditional_image_o_proj
        expected_joint = attention.o_proj(flat(alpha * reads["sep_text"])) + writer(
            flat((1 - alpha) * reads["sep_image"])
        )
        expected_separate = attention.o_proj(flat(reads["sep_text"])) + writer(
            flat(reads["sep_image"])
        )
    text = slice(IMAGE_ROWS, None)
    torch.testing.assert_close(joint_out[:, text], expected_joint[:, text], atol=1e-5, rtol=1e-4)
    torch.testing.assert_close(
        separate_out[:, text], expected_separate[:, text], atol=1e-5, rtol=1e-4
    )
    # Image rows are built the same way in both.
    torch.testing.assert_close(
        joint_out[:, :IMAGE_ROWS], separate_out[:, :IMAGE_ROWS], atol=1e-6, rtol=1e-5
    )
    assert float(alpha[:, :, IMAGE_ROWS:].amax()) < 1.0  # the image keys hold real mass


def test_r_joint_with_the_text_o_as_its_writer_is_n_dist():
    # The joint softmax is N-dist's mixed read: writing its image part through the text O
    # instead of the reader W_O gives back N-dist's forward.
    base = _n_dist().eval()
    model = _single_pass_reader(base, **JOINT).eval()
    with torch.no_grad():
        for layer in model.layers:
            attention = layer.self_attn
            attention.conditional_image_o_proj.weight.copy_(attention.o_proj.weight)
        torch.testing.assert_close(_forward(model), _forward(base), atol=1e-5, rtol=1e-5)


def test_r_joint_writes_from_step_zero_and_trains_at_the_lm_lr(tmp_path):
    model = _single_pass_reader(_n_dist(), **JOINT).train()
    _forward(model)[:, IMAGE_ROWS:].square().mean().backward()
    writers = [layer.self_attn.conditional_image_o_proj.weight for layer in model.layers]
    assert all(w.grad is not None and w.grad.abs().sum() > 0 for w in writers)
    args = TrainingArguments(
        output_dir=str(tmp_path), learning_rate=2e-5, language_model_lr=2e-5, report_to=[]
    )
    groups = configure_optimizers(model, args)
    lr = {id(p): group["lr"] for group in groups for p in group["params"]}
    assert set(lr) == {id(p) for p in model.parameters()}
    assert all(lr[id(w)] == pytest.approx(2e-5) for w in writers)


@pytest.mark.parametrize(
    "extra",
    [
        {"source_conditional_separate_sources": False},
        {"source_conditional_text_kv_image_read": True},
        {"source_conditional_reuse_visual_o": True},
        {"source_conditional_image_temperature": True},
    ],
)
def test_r_joint_rejects_any_other_read(extra):
    config = _config()
    for key, value in {**JOINT, **extra}.items():
        setattr(config, key, value)
    model = M.Qwen3Model(config)
    install_visual_experts(model, config)
    with pytest.raises(ValueError, match="joint-mass separate sources"):
        install_source_routed_attention(model, config)


def test_r_joint_is_part_of_the_reload_structure():
    requested = types.SimpleNamespace(
        mode="conditional_image_reader", conditional_separate_sources=True
    )
    requested.conditional_joint_mass = True
    loaded = types.SimpleNamespace(
        source_routed_attention_mode="conditional_image_reader",
        source_conditional_separate_sources=True,
    )
    assert "conditional_joint_mass" in _source_routing_structure_mismatch(requested, loaded)
    loaded.source_conditional_joint_mass = True
    assert _source_routing_structure_mismatch(requested, loaded) == {}


# ---------------------------------------------------------------------------
# P-none: P on N-none's init
# ---------------------------------------------------------------------------


def test_p_on_n_nones_init_trains_its_single_pass_through_the_second_pass_from_step_zero():
    # N-none's init copies the language Q/K/V/O into the visual experts; with the
    # two-pass objective the loss is the two-pass CE alone, and the single pass and the
    # stem get gradient at step 0 through the residual connector, from every caption
    # target.
    _, model = own_teacher(perturb=False, **TWO_PASS)
    init_visual_experts_from_text(model.model)
    for layer in model.model.layers:
        for name in ("q_proj", "k_proj", "v_proj", "o_proj"):
            projection = getattr(layer.self_attn, name)
            torch.testing.assert_close(
                projection.proj_visual.weight, projection.weight, atol=0, rtol=0
            )
    model.train()
    output = model(**batch())
    parts = model._last_ce_components
    assert "caption_single_ce_sum" not in parts and "caption_self_distill_kl_sum" not in parts
    two = float(parts["caption_two_pass_ce_sum"]) / float(parts["caption_valid_tokens"])
    assert float(output.loss) == pytest.approx(two, rel=1e-6)
    output.loss.backward()
    # Every caption target trains the visual weights, not only the one the last image row
    # predicts (the connector's first layer waits for its zero output layer to move).
    grads = image_path_gradients(model, without_the_first_caption_target(batch()))
    visual = {name: g for name, g in grads.items() if "proj_visual" in name}
    assert visual and all(g is not None and bool(g.ne(0).any()) for g in visual.values())
    model.zero_grad(set_to_none=True)
    model(**batch()).loss.backward()
    backbone = ("model.layers.", "model.embed_tokens.", "model.norm.", "lm_head.")
    stem = [
        (name, p)
        for name, p in model.named_parameters()
        if not name.startswith(backbone) and ".self_distill_teacher." not in name
    ]
    assert stem
    for name, parameter in stem:
        assert parameter.grad is not None and bool(parameter.grad.ne(0).any()), name
    visual = [p.grad for n, p in model.named_parameters() if "proj_visual" in n]
    assert all(g is not None and bool(g.ne(0).any()) for g in visual)


# ---------------------------------------------------------------------------
# The arm configs
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "config",
    ["exp-campaign-n-twopass-rsep", "exp-campaign-n-reader-joint", "exp-campaign-n-none-twopass"],
)
def test_arm_configs_pass_load_time_validation(config, monkeypatch):
    with initialize_config_dir(version_base=None, config_dir=str(CONFIG_PATH)):
        cfg = compose(config_name=config)
    sentinel = RuntimeError("validation passed")

    def stop(*_args, **_kwargs):
        raise sentinel

    monkeypatch.setattr("vlm.vlm.VLMProcessor.from_pretrained", stop, raising=False)
    monkeypatch.setattr("vlm.vlm.AutoConfig.from_pretrained", stop, raising=False)
    with pytest.raises(Exception) as excinfo:
        load_model(cfg.model, cfg.trainer)
    assert excinfo.value is sentinel, excinfo.value


@pytest.mark.parametrize(
    ("config", "overrides", "message"),
    [
        (
            "exp-campaign-n-twopass",
            ["model.self_distill.second_pass_separate_sources=true"],
            "requires second_pass_image_reader=true",
        ),
        (
            "exp-campaign-n-dist",
            ["model.self_distill.second_pass_separate_sources=true"],
            "require enabled=true",
        ),
        (
            "exp-campaign-n-reader",
            ["model.source_routed_attention.conditional_joint_mass=true"],
            "requires conditional_separate_sources",
        ),
    ],
)
def test_invalid_control_options_are_rejected(config, overrides, message):
    with initialize_config_dir(version_base=None, config_dir=str(CONFIG_PATH)):
        cfg = compose(config_name=config, overrides=overrides)
    with pytest.raises(ValueError, match=message):
        load_model(cfg.model, cfg.trainer)


# ---------------------------------------------------------------------------
# CUDA: the default training-throughput levers
# ---------------------------------------------------------------------------


def run_in_clean_interpreter(function_name):
    """Run a torch.compile-dependent check in a fresh interpreter."""
    subprocess.run(
        [sys.executable, "-c", f"import test_thesis_controls as t; t.{function_name}()"],
        check=True,
        cwd=Path(__file__).parent,
        env={**os.environ, "PYTHONPATH": os.pathsep.join(sys.path)},
    )


def _cuda(data):
    data = {
        key: [v.cuda() for v in value] if isinstance(value, list) else value
        for key, value in data.items()
    }
    return {k: v.cuda() if isinstance(v, torch.Tensor) else v for k, v in data.items()}


def p_sep_under_the_default_levers_matches_stock_on_cuda():
    def build():
        return p_sep(plain_two_pass(head_dim=16), perturb=True, head_dim=16)

    flex_levers_match_stock_attention_on_cuda(
        build,
        {"flex_attention": True, "fused_elementwise_kernels": True},
        applied={"flex_attention", "fused_rms_norms", "fused_rotary"},
    )


def fresh_p_sep_caption_rows_under_the_default_levers_read_no_image_on_cuda():
    from vlm.train.throughput import configure_training_throughput

    levers = types.SimpleNamespace(
        bf16=True,
        fp16=False,
        autocast_activations=True,
        flex_attention=True,
        fused_elementwise_kernels=True,
    )
    plain = plain_two_pass(head_dim=16)
    model = with_reader(plain, head_dim=16, **SEP).cuda().train()
    record = configure_training_throughput(model, levers)
    assert {"flex_attention", "fused_rotary"} <= set(record["applied"]), record
    data = without_the_first_caption_target(batch())
    with torch.autocast("cuda", dtype=torch.bfloat16):
        first = model(**_cuda(data)).loss
        second = model(**_cuda(other_images(data))).loss
    torch.testing.assert_close(second, first, atol=0, rtol=0)


def r_joint_on_cuda_matches_its_cpu_forward():
    # The joint softmax's widened values run on the CUDA SDPA kernels too, in fp32 and
    # under bf16 autocast.
    base = _n_dist().eval()
    model = _single_pass_reader(base, **JOINT).eval()
    with torch.no_grad():
        for layer in model.layers:
            layer.self_attn.conditional_image_o_proj.weight.normal_(std=0.1)
        expected = _forward(model)
        model.cuda()
        image = torch.zeros(2, 7, 1, dtype=torch.bool, device="cuda")
        image[:, :IMAGE_ROWS] = True
        for module in model._visual_routed_modules:
            module._visual_mask = image.float()
        for attention in model._cross_modal_value_adapter_modules:
            attention._cross_modal_value_image_mask = image
        from vlm.models.xmodal_mask import build_image_encoder_mask

        blocks = torch.where(image.squeeze(-1), 0, -1)
        mask = build_image_encoder_mask(
            torch.ones_like(blocks, dtype=torch.bool), blocks, text_reads_image=True
        )
        inputs = torch.randn(2, 7, expected.shape[-1], generator=torch.Generator().manual_seed(3))
        actual = model(
            inputs_embeds=inputs.cuda(), attention_mask=mask, use_cache=False
        ).last_hidden_state
        with torch.autocast("cuda", dtype=torch.bfloat16):
            low = model(
                inputs_embeds=inputs.cuda(), attention_mask=mask, use_cache=False
            ).last_hidden_state
    torch.testing.assert_close(actual.cpu(), expected, atol=1e-4, rtol=1e-4)
    torch.testing.assert_close(low.float().cpu(), expected, atol=5e-2, rtol=5e-2)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="FlexAttention kernels need CUDA")
@pytest.mark.parametrize(
    "check",
    [
        "p_sep_under_the_default_levers_matches_stock_on_cuda",
        "fresh_p_sep_caption_rows_under_the_default_levers_read_no_image_on_cuda",
        "r_joint_on_cuda_matches_its_cpu_forward",
    ],
)
def test_the_controls_on_cuda(check):
    run_in_clean_interpreter(check)
