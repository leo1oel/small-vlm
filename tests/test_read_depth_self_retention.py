"""SMA-56: learned image read depth (idea 1) and image self-retention (idea 2)."""

import copy
import math
import types

import pytest
import torch
from hydra import compose, initialize_config_dir
from test_caption_structure import inputs, tiny_model

from vlm.models import modeling_vlm
from vlm.models.modeling_vlm import (
    _read_depth_layer_output_hook,
    attach_image_self_retention_target,
    image_self_retention_target_rows,
    init_read_depth_mix,
)
from vlm.train.optimizer import configure_optimizers
from vlm.vlm import CONFIG_PATH, load_model

LAYERS = 4


def build(**overrides):
    return tiny_model(
        source_routed_attention_mode="none",
        # The recipe's attention: plain sdpa would ignore the image_encoder mask.
        attn_implementation="sdpa_xmodal",
        num_hidden_layers=LAYERS,
        layer_types=["full_attention"] * LAYERS,
        vision_distill_transplant_num_layers=LAYERS,
        cross_modal_mask_window=[1, LAYERS],
        **overrides,
    )


def build_read_depth(**overrides):
    model = build(read_depth_mix=True, **overrides)
    init_read_depth_mix(model.model)
    return model


def batch():
    data = inputs()
    for key in ("input_ids", "labels", "attention_mask"):
        data[key] = data[key].repeat(2, 1)
    data["input_ids"][1, 1:3] = torch.tensor([25, 26])
    data["labels"][1, 1:3] = torch.tensor([25, 26])
    data["images"].append(torch.randn(2, 48))
    data["image_position_ids"].append(torch.tensor([[0, 0], [1, 0]]))
    return data


def one_hot(model, depths):
    mixer = model.model.read_depth_mixer
    with torch.no_grad():
        for logits in (mixer.key_logits, mixer.value_logits):
            logits.fill_(-1e4)
            logits[torch.arange(LAYERS), torch.tensor(depths)] = 1e4


def assert_same_outputs_and_gradients(reference, model, data):
    expected, actual = reference(**data), model(**data)
    torch.testing.assert_close(actual.logits, expected.logits, atol=2e-5, rtol=2e-4)
    torch.testing.assert_close(actual.loss, expected.loss, atol=2e-6, rtol=2e-5)
    expected.loss.backward()
    actual.loss.backward()
    others = dict(model.named_parameters())
    for name, parameter in reference.named_parameters():
        other = others[name]
        assert (parameter.grad is None) == (other.grad is None), name
        if parameter.grad is not None:
            torch.testing.assert_close(other.grad, parameter.grad, atol=2e-5, rtol=2e-3, msg=name)


def test_options_off_leave_the_native_model_untouched():
    default, off = build(), build(read_depth_mix=False, image_self_retention=False)
    assert set(default.state_dict()) == set(off.state_dict())
    assert getattr(off.model, "read_depth_mixer", None) is None
    for layer in off.model.layers:
        assert "forward" not in vars(layer.self_attn)
        assert _read_depth_layer_output_hook not in layer._forward_hooks.values()
    off.load_state_dict(default.state_dict(), strict=True)
    data = batch()
    first, second = default.train()(**data), off.train()(**data)
    torch.testing.assert_close(second.logits, first.logits, atol=0, rtol=0)
    torch.testing.assert_close(second.loss, first.loss, atol=0, rtol=0)


def test_initial_weights_put_084_on_the_native_depth_and_spread_the_rest():
    model = build_read_depth()
    mixer = model.model.read_depth_mixer
    native = math.exp(3.0 / 0.6) / (math.exp(3.0 / 0.6) + LAYERS)
    for kind in ("key", "value"):
        weights = mixer.weights(kind)
        assert weights.shape == (LAYERS, LAYERS + 1)
        torch.testing.assert_close(weights.sum(-1), torch.ones(LAYERS))
        diagonal = weights[torch.arange(LAYERS), torch.arange(LAYERS)]
        torch.testing.assert_close(diagonal, torch.full((LAYERS,), native))
        off = weights.masked_select(~torch.eye(LAYERS, LAYERS + 1, dtype=torch.bool))
        torch.testing.assert_close(off, torch.full_like(off, (1 - native) / LAYERS))
    # At 28 layers the native depth carries the spec's 0.84.
    assert round(math.exp(5) / (math.exp(5) + 28), 2) == 0.84
    summary = mixer.summary()
    assert summary["read_depth/k/L01/native_weight"] == pytest.approx(native)
    # The last depth is no layer's native depth.
    assert summary["read_depth/v/mean_final_weight"] == pytest.approx((1 - native) / LAYERS)
    assert summary["read_depth/k/mean_depth_shift"] == pytest.approx(
        (1 - native) / LAYERS * sum(range(LAYERS + 1)) - 1.5 * (1 - native) * (1 + 1 / LAYERS),
        abs=1e-5,
    )


def test_depth_logits_get_gradient_on_every_depth_and_reach_the_optimizer():
    model = build_read_depth().train()
    model(**batch()).loss.backward()
    mixer = model.model.read_depth_mixer
    for logits in (mixer.key_logits, mixer.value_logits):
        assert logits.grad is not None and torch.isfinite(logits.grad).all()
        # Not saturated: every depth's logit, native or not, receives gradient.
        assert (logits.grad.abs() > 0).all()
    image_k = model.model.layers[0].self_attn.k_proj.proj_visual.weight
    assert image_k.grad is not None and image_k.grad.abs().sum() > 0
    model.config.read_depth_mix_lr = 1e-3
    trainer_config = types.SimpleNamespace(
        visual_encoder_lr=1.0,
        visual_encoder_wd=0.01,
        language_model_lr=2.0,
        language_model_wd=0.02,
        connector_lr=3.0,
        connector_wd=0.03,
        visual_aux_head_lr=None,
        visual_aux_head_wd=None,
        cross_modal_value_gate_lr=4.0,
        cross_modal_logit_lr=5.0,
        learning_rate=9.0,
        weight_decay_matrices_only=False,
    )
    groups = configure_optimizers(model, trainer_config)
    mixer_ids = {id(mixer.key_logits), id(mixer.value_logits)}
    owning = [group for group in groups if mixer_ids & {id(p) for p in group["params"]}]
    assert len(owning) == 1 and {id(p) for p in owning[0]["params"]} == mixer_ids
    assert owning[0]["lr"] == 1e-3 and owning[0]["weight_decay"] == 0.0
    stepped = {id(p) for group in groups for p in group["params"]}
    assert all(id(p) in stepped for p in model.parameters() if p.requires_grad)


def test_one_hot_native_depth_reproduces_native_reading():
    native = build().train()
    model = build_read_depth().train()
    missing, unexpected = model.load_state_dict(native.state_dict(), strict=False)
    assert not unexpected and set(missing) == {
        "model.read_depth_mixer.key_logits",
        "model.read_depth_mixer.value_logits",
    }
    one_hot(model, list(range(LAYERS)))
    assert_same_outputs_and_gradients(native, model, batch())


def test_one_hot_final_depth_reads_the_normalized_final_image_rows():
    model = build_read_depth().eval()
    one_hot(model, [LAYERS] * LAYERS)
    mixer = model.model.read_depth_mixer
    mixer.capture = []
    with torch.no_grad():
        model(**batch())
    final = mixer.depth(LAYERS).float()
    expected = final * torch.rsqrt(final.square().mean(-1, keepdim=True) + 1e-6)
    assert [index for index, _, _ in mixer.capture] == list(range(LAYERS))
    for _, key, value in mixer.capture:
        torch.testing.assert_close(key, expected, atol=1e-6, rtol=1e-5)
        torch.testing.assert_close(value, expected, atol=1e-6, rtol=1e-5)


def test_image_rows_stay_the_image_stream_and_cannot_see_the_caption():
    model = build_read_depth().eval()
    data = batch()
    finals = []
    handle = model.model.norm.register_forward_pre_hook(lambda _m, a: finals.append(a[0]))
    try:
        with torch.no_grad():
            model(**data)
            sources = model.model.read_depth_mixer._sources.clone()
            changed = copy.deepcopy(data)
            changed["input_ids"][:, 1:4] = 31
            model(**changed)
    finally:
        handle.remove()
    # Image-only pass, then the caption pass, per forward; the caption pass keeps
    # the image-only pass's final rows at the image positions.
    caption = finals[1]
    expected = torch.cat([caption[0, :4], caption[1, 2:4]])
    torch.testing.assert_close(expected, sources[LAYERS], atol=0, rtol=0)
    torch.testing.assert_close(model.model.read_depth_mixer._sources, sources, atol=0, rtol=0)


def test_index_scatter_matches_masked_scatter_bitwise(monkeypatch):
    def masked(target, index, source):
        rows = torch.zeros(target.shape[0] * target.shape[1], dtype=torch.bool)
        rows[index] = True
        select = rows.view(*target.shape[:2], *([1] * (target.ndim - 2)))
        return target.masked_scatter(select, source)

    model = build_read_depth().train()
    reference = copy.deepcopy(model)
    data = batch()
    actual = model(**data)
    actual.loss.backward()
    monkeypatch.setattr(modeling_vlm, "scatter_image_rows", masked)
    expected = reference(**data)
    expected.loss.backward()
    torch.testing.assert_close(actual.logits, expected.logits, atol=0, rtol=0)
    others = dict(model.named_parameters())
    for name, parameter in reference.named_parameters():
        if parameter.grad is not None:
            torch.testing.assert_close(others[name].grad, parameter.grad, atol=0, rtol=0, msg=name)


def test_generation_cache_and_reload_keep_the_learned_depths(tmp_path):
    model = build_read_depth().eval()
    with torch.no_grad():
        model.model.read_depth_mixer.key_logits.normal_(std=2.0)
        model.model.read_depth_mixer.value_logits.normal_(std=2.0)
    model.save_pretrained(tmp_path)
    restored = type(model).from_pretrained(tmp_path).eval()
    assert set(restored.state_dict()) == set(model.state_dict())
    torch.testing.assert_close(
        restored.model.read_depth_mixer.value_logits, model.model.read_depth_mixer.value_logits
    )
    data = inputs()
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


def build_self_retention(read_depth=False):
    overrides = dict(
        image_self_retention=True,
        image_self_retention_weight=1.0,
        image_self_retention_amplitude_weight=1.0,
        image_self_retention_direction_weight=1.0,
        image_self_retention_smooth_l1_beta=0.001,
        loss_chunk_size=4,
    )
    model = build_read_depth(**overrides) if read_depth else build(**overrides)
    return model.train()


@pytest.mark.parametrize("read_depth", [False, True])
def test_self_retention_is_zero_at_step_0_against_a_frozen_target(read_depth):
    model = build_self_retention(read_depth)
    keys = set(model.state_dict())
    attach_image_self_retention_target(model)
    assert set(model.state_dict()) == keys
    stepped = {id(p) for p in model.parameters()}
    assert all(id(t) not in stepped for _, _, t in model._image_self_retention_target)
    data = batch()
    model(**data).loss.backward()
    parts = model._last_ce_components
    assert int(parts["self_retention_valid_images"]) == 2
    assert int(parts["self_retention_amplitude_count"]) > 0
    assert float(parts["self_retention_amplitude_sum"]) < 1e-8
    assert float(parts["self_retention_direction_sum"]) < 1e-5
    before = [t.clone() for _, _, t in model._image_self_retention_target]
    step0 = build_self_retention(read_depth)
    step0.load_state_dict(model.state_dict(), strict=True)
    attach_image_self_retention_target(step0)
    with torch.no_grad():
        for name, parameter in model.named_parameters():
            if name.startswith("model.layers.") or name.startswith("model.connector."):
                parameter.add_(0.02 * torch.randn_like(parameter))
    model.zero_grad()
    model(**data).loss.backward()
    parts = model._last_ce_components
    assert float(parts["self_retention_amplitude_sum"]) > 1e-4
    for (_, _, tensor), old in zip(model._image_self_retention_target, before, strict=True):
        assert tensor.grad is None and torch.equal(tensor, old)
    # The target rows are the step-0 model's rows, not the moved model's.
    with torch.no_grad():
        target = image_self_retention_target_rows(model, data["images"], data["image_position_ids"])
        reference = image_self_retention_target_rows(
            step0, data["images"], data["image_position_ids"]
        )
    for a, b in zip(target, reference, strict=True):
        torch.testing.assert_close(a, b, atol=0, rtol=0)
    # The student, not the target, receives the retention gradient.
    assert model.model.layers[-1].self_attn.v_proj.proj_visual.weight.grad.abs().sum() > 0


@pytest.mark.parametrize(
    "config",
    ["exp-campaign-n-readdepth", "exp-campaign-n-selfret", "exp-campaign-n-readdepth-selfret"],
)
def test_sma56_arm_configs_pass_load_time_validation(config, monkeypatch):
    # The N-dist recipe's encoder-free connector is vision_distill_patch, not raw_patch.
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
