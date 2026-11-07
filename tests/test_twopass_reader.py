"""SMA-65: the native two-pass model trained on its two-pass CE alone (P), and its
second-pass image reader (P+R), SMA-60 R-SEP's separate image softmax in the second pass.

P is S-own's architecture (the second pass on its own norms, the spliced image rows
through a connector) with ``self_distill.single_pass_ce: false``: the loss is the
two-pass caption CE, X-dist's objective. P+R adds, in the second pass only, a softmax of
each text query over the image keys alone, written through a per-layer W_O that starts
at zero, so a fresh P+R is exactly P.
"""

import copy
import math
import os
import subprocess
import sys
import types
from pathlib import Path

import pytest
import torch
from attention_bridge_common import prepare_backbone_batch, run_prepared_backbone
from hydra import compose, initialize_config_dir
from test_caption_structure import inputs
from test_route_selfdistill import (
    LAYERS,
    batch,
    flex_levers_match_stock_attention_on_cuda,
    native,
    own_teacher,
    self_distilled,
)

from vlm.inference.eval import set_self_distill_eval_path
from vlm.models.modeling_vlm import (
    init_self_distill_teacher,
    install_self_distill_teacher,
    plain_reader_pass,
    repeat_kv,
    self_distill_reader_attentions,
)
from vlm.train.optimizer import configure_optimizers
from vlm.vlm import CONFIG_PATH, load_model

TWO_PASS = dict(self_distill_single_pass_ce=False, self_distill_kl_weight=0.0)
READER = dict(
    self_distill_teacher_norms=True,
    self_distill_teacher_connector=True,
    self_distill_second_pass_image_reader=True,
)
STEPS = 4


def plain_two_pass(**overrides):
    """P: S-own's two passes, teacher norms and connector moved off their start."""
    return own_teacher(**{**TWO_PASS, **overrides})[1]


def with_reader(plain, perturb=False, **overrides):
    """P+R on P's weights: the reader's W_O at its fresh zero, or moved off it."""
    model = self_distilled(**{**READER, **TWO_PASS, **overrides})
    missing, unexpected = model.load_state_dict(plain.state_dict(), strict=False)
    assert not unexpected
    assert missing and all(".self_distill_teacher.reader_o." in key for key in missing)
    with torch.no_grad():
        for writer in model.model.self_distill_teacher.reader_o:
            if perturb:
                writer.weight.normal_(std=0.2)
            else:
                writer.weight.zero_()
    return model


def prompt_first():
    """Two samples with a text token before the image, so some text reads no image key."""
    data = inputs()
    ids = torch.tensor([[10, -200, 11, 4, 20, 21, 63], [12, -200, 13, 5, 22, 23, 63]])
    data.update(
        input_ids=ids,
        labels=ids.masked_fill(ids.lt(0), -100),
        attention_mask=torch.ones_like(ids),
        images=[torch.randn(4, 48), torch.randn(4, 48)],
        image_position_ids=[torch.tensor([[0, 0], [1, 0], [0, 1], [1, 1]])] * 2,
    )
    return data


def media(data):
    return {"images": data["images"], "image_position_ids": data["image_position_ids"]}


def two_pass_states(model, data):
    """The two-pass path's final hidden states and the spliced batch it ran on."""
    prepared = prepare_backbone_batch(
        model, data["input_ids"], data["attention_mask"], data["labels"], media(data)
    )
    with torch.no_grad():
        return run_prepared_backbone(model, prepared).last_hidden_state, prepared


def prompt_length(data):
    """The prompt generation starts from: everything up to and including the image."""
    return int((data["input_ids"][0] == -200).nonzero()[0]) + 1


def generate(model, data, path, **overrides):
    set_self_distill_eval_path(model, path)
    kwargs = dict(
        inputs=data["input_ids"][:, : prompt_length(data)],
        images=data["images"],
        image_position_ids=data["image_position_ids"],
        min_new_tokens=STEPS,
        max_new_tokens=STEPS,
        do_sample=False,
        return_dict_in_generate=True,
        output_logits=True,
    )
    kwargs.update(overrides)
    with torch.no_grad():
        return model.generate(**kwargs)


def logits(model, data, path):
    set_self_distill_eval_path(model, path)
    with torch.no_grad():
        return model(**data).logits


def test_options_off_install_nothing():
    for model in (native(), self_distilled(), own_teacher(perturb=False)[1]):
        assert not self_distill_reader_attentions(model)
        for layer in model.model.layers:
            assert "forward" not in vars(layer.self_attn)
            assert not hasattr(layer.self_attn, "_self_distill_reader_o")
        teacher = getattr(model.model, "self_distill_teacher", None)
        assert teacher is None or teacher.reader_o is None
    # The objective options at their defaults leave Arm S's loss untouched.
    data = batch()
    default = self_distilled().train()
    explicit = self_distilled(self_distill_single_pass_ce=True).train()
    explicit.load_state_dict(default.state_dict(), strict=True)
    torch.testing.assert_close(explicit(**data).loss, default(**data).loss, atol=0, rtol=0)
    assert "caption_single_ce_sum" in explicit._last_ce_components


def test_a_fresh_build_starts_the_reader_at_zero_and_unarmed():
    model = self_distilled(**READER, **TWO_PASS)
    with torch.no_grad():
        for writer in model.model.self_distill_teacher.reader_o:
            writer.weight.normal_()
    init_self_distill_teacher(model.model)
    teacher = model.model.self_distill_teacher
    assert len(teacher.reader_o) == LAYERS
    torch.testing.assert_close(teacher.final_norm, model.model.norm.weight, atol=0, rtol=0)
    for layer, writer in zip(model.model.layers, teacher.reader_o, strict=True):
        attention = layer.self_attn
        width = attention.config.num_attention_heads * attention.head_dim
        assert tuple(writer.weight.shape) == (attention.config.hidden_size, width)
        assert writer.bias is None and writer.weight.abs().sum() == 0
        assert attention._self_distill_reader_o[0] is writer
        assert not attention._self_distill_reader_armed
    # The writers are the teacher's parameters, not the attention modules'.
    names = [name for name, _ in model.named_parameters() if "reader_o" in name]
    assert names == [f"model.self_distill_teacher.reader_o.{i}.weight" for i in range(LAYERS)]
    # plain_reader_pass arms the reader for its scope only.
    with plain_reader_pass(model, torch.tensor([[0, 0, -1]])):
        assert all(a._self_distill_reader_armed for a in self_distill_reader_attentions(model))
    assert not any(a._self_distill_reader_armed for a in self_distill_reader_attentions(model))


def test_the_reader_needs_the_attention_class_forward():
    model = own_teacher(perturb=False)[1]
    model.model.layers[1].self_attn.forward = lambda *a, **k: None
    model.config.self_distill_second_pass_image_reader = True
    with pytest.raises(ValueError, match="class forward"):
        install_self_distill_teacher(model.model, model.config)


@pytest.mark.parametrize("make", [batch, prompt_first])
def test_a_fresh_reader_is_exactly_the_plain_two_pass_path(make):
    plain = plain_two_pass()
    reader = with_reader(plain)
    data = make()
    torch.testing.assert_close(
        reader.train()(**data).loss, plain.train()(**data).loss, atol=0, rtol=0
    )
    assert reader._last_ce_components.keys() == plain._last_ce_components.keys()
    plain.eval()
    reader.eval()
    for path in ("single", "two_pass"):
        torch.testing.assert_close(
            logits(reader, data, path), logits(plain, data, path), atol=0, rtol=0
        )
    first, second = generate(plain, data, "two_pass"), generate(reader, data, "two_pass")
    torch.testing.assert_close(second.sequences, first.sequences, atol=0, rtol=0)
    for ours, theirs in zip(second.logits, first.logits, strict=True):
        torch.testing.assert_close(ours, theirs, atol=0, rtol=0)


@pytest.mark.parametrize("make", [batch, prompt_first])
def test_the_reader_writes_only_second_pass_text_rows_after_an_image(make):
    plain = plain_two_pass().eval()
    reader = with_reader(plain, perturb=True).eval()
    data = make()
    # The single pass never runs the reader.
    torch.testing.assert_close(
        logits(reader, data, "single"), logits(plain, data, "single"), atol=0, rtol=0
    )
    set_self_distill_eval_path(plain, "two_pass")
    set_self_distill_eval_path(reader, "two_pass")
    ours, prepared = two_pass_states(reader, data)
    theirs, _ = two_pass_states(plain, data)
    image = prepared.image_mask
    positions = torch.arange(image.shape[1])[None]
    before = positions < image.float().argmax(dim=1, keepdim=True)
    untouched = image | before
    # Image rows and text before the first image row: the plain path, bit for bit.
    torch.testing.assert_close(ours[untouched], theirs[untouched], atol=0, rtol=0)
    # Every text row after an image reads it.
    changed = (ours[~untouched] - theirs[~untouched]).abs().amax(dim=-1)
    assert bool(changed.gt(0).all()), changed
    # Text-only rows have no image to read: the second pass alone, unchanged.
    ids = torch.tensor([[10, 11, 4, 20, 21]])
    with torch.no_grad():
        torch.testing.assert_close(
            reader(input_ids=ids, use_cache=False).logits,
            plain(input_ids=ids, use_cache=False).logits,
            atol=0,
            rtol=0,
        )


def test_the_reader_message_is_a_softmax_over_the_image_keys_alone():
    reader = with_reader(plain_two_pass(), perturb=True).eval()
    data = prompt_first()
    attention = reader.model.layers[1].self_attn
    calls = []
    pre = attention.register_forward_pre_hook(
        lambda _m, args, kwargs: calls.append([dict(kwargs), args]), with_kwargs=True
    )
    post = attention.register_forward_hook(lambda _m, _a, out: calls[-1].append(out[0]))
    try:
        set_self_distill_eval_path(reader, "two_pass")
        with torch.no_grad():
            reader(**data)
    finally:
        pre.remove()
        post.remove()
    # The single pass's call, then the second pass's.
    assert len(calls) == 2
    kwargs, args, output = calls[1]
    hidden = kwargs.get("hidden_states", args[0] if args else None)
    cos, sin = kwargs["position_embeddings"]
    mask = kwargs.get("attention_mask")
    batch_size, length, _ = hidden.shape
    image = torch.zeros(batch_size, length, dtype=torch.bool)
    image[:, 1:5] = True  # the text token, then the image's four rows
    # The reference runs in the second pass's state: its masks cleared, its norms swapped.
    with torch.no_grad(), plain_reader_pass(reader):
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
        causal = torch.ones(length, length, dtype=torch.bool).tril()
        allowed = causal[None, None] & image[:, None, None, :]
        weights = scores.masked_fill(~allowed, float("-inf")).softmax(dim=-1).nan_to_num(0.0)
        message = (weights @ v).transpose(1, 2).reshape(batch_size, length, -1)
        expected = plain_read + attention._self_distill_reader_o[0](message)
        expected = torch.where(image.unsqueeze(-1), plain_read, expected)
    torch.testing.assert_close(output, expected, atol=1e-5, rtol=1e-4)
    # The text token before the image gets no message.
    torch.testing.assert_close(output[:, 0], plain_read[:, 0], atol=0, rtol=0)


def rotate(x):
    first, second = x.chunk(2, dim=-1)
    return torch.cat((-second, first), dim=-1)


def test_fresh_writers_get_gradient_and_train_at_the_lm_lr():
    from vlm.train.set_trainable import set_trainable_params

    plain = plain_two_pass().train()
    reader = with_reader(plain).train()
    data = batch()
    plain(**data).loss.backward()
    reader(**data).loss.backward()
    writers = list(reader.model.self_distill_teacher.reader_o)
    for writer in writers:
        assert writer.weight.grad is not None and writer.weight.grad.abs().sum() > 0
    # At a zero W_O the reader adds exact zeros, so every other gradient is P's.
    theirs = dict(plain.named_parameters())
    for name, parameter in reader.named_parameters():
        if ".reader_o." in name:
            continue
        other = theirs[name].grad
        if parameter.grad is None or other is None:
            assert parameter.grad is None and other is None, name
        else:
            torch.testing.assert_close(parameter.grad, other, atol=0, rtol=0, msg=name)
    set_trainable_params(
        reader,
        types.SimpleNamespace(
            train_language_model=False, train_vision_model=False, train_connector=False
        ),
    )
    assert all(writer.weight.requires_grad for writer in writers)
    trainer_config = types.SimpleNamespace(
        visual_encoder_lr=1.0,
        visual_encoder_wd=0.01,
        language_model_lr=2.0,
        language_model_wd=0.0,
        connector_lr=3.0,
        connector_wd=0.03,
        visual_aux_head_lr=None,
        visual_aux_head_wd=None,
        cross_modal_value_gate_lr=4.0,
        cross_modal_logit_lr=5.0,
        learning_rate=9.0,
        weight_decay_matrices_only=False,
    )
    groups = configure_optimizers(reader, trainer_config)
    ids = {id(writer.weight) for writer in writers}
    owning = [group for group in groups if ids & {id(p) for p in group["params"]}]
    assert owning and all(group["lr"] == 2.0 for group in owning)
    assert ids <= {id(p) for group in owning for p in group["params"]}


@pytest.mark.parametrize("reader_on", [False, True])
def test_the_two_pass_objective_is_the_two_pass_ce_alone(reader_on):
    plain = plain_two_pass()
    model = with_reader(plain, perturb=True) if reader_on else plain
    model.train()
    data = batch()
    output = model(**data)
    parts = model._last_ce_components
    assert "caption_single_ce_sum" not in parts and "caption_self_distill_kl_sum" not in parts
    two = float(parts["caption_two_pass_ce_sum"]) / float(parts["caption_valid_tokens"])
    assert float(output.loss) == pytest.approx(two, rel=1e-6)
    output.loss.backward()
    actual = {name: p.grad.clone() for name, p in model.named_parameters() if p.grad is not None}
    # The reference: the evaluation route's two-pass caption CE, by full logits.
    model.zero_grad()
    model.eval()
    set_self_distill_eval_path(model, "two_pass")
    reference = model(**data).loss
    assert float(reference) == pytest.approx(two, rel=1e-5)
    reference.backward()
    expected = {name: p.grad for name, p in model.named_parameters() if p.grad is not None}
    assert set(actual) == set(expected)
    for name, grad in expected.items():
        torch.testing.assert_close(actual[name], grad, atol=2e-5, rtol=2e-3, msg=name)


def test_the_reader_checkpoint_reloads_exactly(tmp_path):
    model = with_reader(plain_two_pass(), perturb=True).eval()
    model.save_pretrained(tmp_path)
    # _attn_implementation never serializes; the evaluation loader passes sdpa_xmodal.
    restored = (
        type(model)
        .from_pretrained(tmp_path, attn_implementation=model.config._attn_implementation)
        .eval()
    )
    assert restored.config.self_distill_second_pass_image_reader
    assert len(self_distill_reader_attentions(restored)) == LAYERS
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
def test_cached_two_pass_generation_reads_the_prompt_image_rows(make):
    model = with_reader(plain_two_pass(), perturb=True).eval()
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
    # The prompt's last row (the last image row) predicts the first new token.
    start = prompt - 1 + data["images"][0].shape[0] - 1
    for step, step_logits in enumerate(out.logits):
        torch.testing.assert_close(step_logits, forced[:, start + step], atol=2e-5, rtol=2e-4)
    uncached = generate(model, data, "two_pass", use_cache=False)
    torch.testing.assert_close(uncached.sequences, out.sequences)
    # The reader's key record does not outlive the call.
    assert all(
        a._self_distill_reader_cached_keys is None for a in self_distill_reader_attentions(model)
    )
    # And the reader is what the decode steps read: without it the logits move.
    plain = copy.deepcopy(model)
    with torch.no_grad():
        for writer in plain.model.self_distill_teacher.reader_o:
            writer.weight.zero_()
    assert not torch.allclose(generate(plain, data, "two_pass").logits[-1], out.logits[-1])


def test_the_scorer_backbone_reads_through_the_reader():
    model = with_reader(plain_two_pass(), perturb=True).eval()
    set_self_distill_eval_path(model, "two_pass")
    data = prompt_first()
    hidden, _ = two_pass_states(model, data)
    direct = logits(model, data, "two_pass")
    torch.testing.assert_close(model.lm_head(hidden), direct, atol=1e-5, rtol=1e-5)


@pytest.mark.parametrize("config", ["exp-campaign-n-twopass", "exp-campaign-n-twopass-sep"])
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
        ("exp-campaign-n-twopass", ["model.self_distill.kl_weight=1.0"], "requires kl_weight=0"),
        ("exp-campaign-n-twopass", ["trainer.aux_exit_layers=[2]"], "cannot stack with aux"),
        (
            "exp-campaign-n-dist",
            ["model.self_distill.second_pass_image_reader=true"],
            "require enabled=true",
        ),
        (
            "exp-campaign-n-dist",
            ["model.self_distill.single_pass_ce=false"],
            "require enabled=true",
        ),
    ],
)
def test_invalid_two_pass_options_are_rejected(config, overrides, message):
    with initialize_config_dir(version_base=None, config_dir=str(CONFIG_PATH)):
        cfg = compose(config_name=config, overrides=overrides)
    with pytest.raises(ValueError, match=message):
        load_model(cfg.model, cfg.trainer)


def run_in_clean_interpreter(function_name):
    """Run a torch.compile-dependent check in a fresh interpreter."""
    subprocess.run(
        [sys.executable, "-c", f"import test_twopass_reader as t; t.{function_name}()"],
        check=True,
        cwd=Path(__file__).parent,
        env={**os.environ, "PYTHONPATH": os.pathsep.join(sys.path)},
    )


def reader_under_the_default_levers_matches_stock_on_cuda():
    # FlexAttention runs the single pass and the fused rotary the reader's own read.
    def build():
        return with_reader(plain_two_pass(head_dim=16), perturb=True, head_dim=16)

    flex_levers_match_stock_attention_on_cuda(
        build,
        {"flex_attention": True, "fused_elementwise_kernels": True},
        applied={"flex_attention", "fused_rms_norms", "fused_rotary"},
    )


def fresh_reader_under_the_default_levers_is_the_plain_two_pass_on_cuda():
    from vlm.train.throughput import configure_training_throughput

    levers = types.SimpleNamespace(
        bf16=True,
        fp16=False,
        autocast_activations=True,
        flex_attention=True,
        fused_elementwise_kernels=True,
    )
    plain = plain_two_pass(head_dim=16).cuda().train()
    reader = with_reader(plain, head_dim=16).cuda().train()
    for model in (plain, reader):
        record = configure_training_throughput(model, levers)
        assert {"flex_attention", "fused_rotary"} <= set(record["applied"]), record
    data = batch()
    data = {
        key: [v.cuda() for v in value] if isinstance(value, list) else value
        for key, value in data.items()
    }
    data = {k: v.cuda() if isinstance(v, torch.Tensor) else v for k, v in data.items()}
    with torch.autocast("cuda", dtype=torch.bfloat16):
        torch.testing.assert_close(reader(**data).loss, plain(**data).loss, atol=0, rtol=0)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="FlexAttention kernels need CUDA")
@pytest.mark.parametrize(
    "check",
    [
        "reader_under_the_default_levers_matches_stock_on_cuda",
        "fresh_reader_under_the_default_levers_is_the_plain_two_pass_on_cuda",
    ],
)
def test_the_reader_under_the_throughput_levers_on_cuda(check):
    run_in_clean_interpreter(check)
