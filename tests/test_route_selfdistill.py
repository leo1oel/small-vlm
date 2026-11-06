"""Routed X-dist (Arm R, image-row router) and shared-weight self-distillation (Arm S)."""

import copy
import os
import subprocess
import sys
import types
from pathlib import Path

import pytest
import torch
from attention_bridge_common import prepare_backbone_batch, run_prepared_backbone
from hydra import compose, initialize_config_dir
from test_caption_structure import inputs, tiny_model

from vlm.models.modeling_vlm import (
    _image_router_output_hook,
    _image_router_pre_hook,
    image_router_penalty_weight,
    image_router_temperature,
    init_image_depth_router,
    init_self_distill_teacher,
    run_image_only_backbone,
)
from vlm.train.optimizer import configure_optimizers
from vlm.train.vlm_trainer import (
    RouteBlindAlarm,
    RouteBlindError,
    reduce_counted_components,
    route_blind_alarm,
)
from vlm.vlm import CONFIG_PATH, load_model

LAYERS = 4


def batch():
    data = inputs()
    for key in ("input_ids", "labels", "attention_mask"):
        data[key] = data[key].repeat(2, 1)
    data["input_ids"][1, 1:3] = torch.tensor([25, 26])
    data["labels"][1, 1:3] = torch.tensor([25, 26])
    data["images"].append(torch.randn(4, 48))
    data["image_position_ids"].append(torch.tensor([[0, 0], [1, 0], [0, 1], [1, 1]]))
    return data


def reader(**overrides):
    """A plain causal reader, X-dist's LM: no visual experts, no cross-modal mask."""
    model = tiny_model(
        source_routed_attention_mode="none",
        cross_modal_mask_mode="none",
        visual_expert=False,
        visual_expert_attention=False,
        attn_implementation="sdpa",
        num_hidden_layers=LAYERS,
        layer_types=["full_attention"] * LAYERS,
        **overrides,
    )
    model.config.vision_distill_transplant = False
    return model


def routed(**overrides):
    model = reader(image_depth_router=True, image_depth_router_init_bias=3.0, **overrides)
    init_image_depth_router(model.model)
    return model


def soft_routed(**overrides):
    return routed(image_depth_router_gating="soft", **overrides)


def set_bias(model, values):
    with torch.no_grad():
        model.model.image_depth_router.bias.copy_(torch.tensor(values, dtype=torch.float32))


def native(**overrides):
    """The N-dist recipe's structure: ARM-E visual attention and the image_encoder mask."""
    return tiny_model(
        source_routed_attention_mode="none",
        attn_implementation="sdpa_xmodal",
        num_hidden_layers=LAYERS,
        layer_types=["full_attention"] * LAYERS,
        vision_distill_transplant_num_layers=LAYERS,
        cross_modal_mask_window=[1, LAYERS],
        **overrides,
    )


def self_distilled(**overrides):
    settings = dict(
        self_distill=True,
        self_distill_two_pass_ce_weight=1.0,
        self_distill_kl_weight=1.0,
        loss_chunk_size=4,
    )
    settings.update(overrides)
    return native(**settings)


def own_teacher(perturb=True, **overrides):
    """Arm S with the teacher's own norms and connector, its shared weights equal to
    ``self_distilled(**overrides)``'s; ``perturb`` moves every teacher parameter off
    its start so a wrong path cannot pass by coincidence."""
    base = self_distilled(**overrides)
    with torch.no_grad():
        for name, parameter in base.model.named_parameters():
            if name.endswith("norm.weight"):
                parameter.mul_(1 + 0.2 * torch.randn_like(parameter))
    model = self_distilled(
        self_distill_teacher_norms=True, self_distill_teacher_connector=True, **overrides
    )
    missing, unexpected = model.load_state_dict(base.state_dict(), strict=False)
    assert not unexpected and all(key.startswith("model.self_distill_teacher.") for key in missing)
    init_self_distill_teacher(model.model)
    if perturb:
        with torch.no_grad():
            for parameter in model.model.self_distill_teacher.parameters():
                parameter.add_(0.1 * torch.randn_like(parameter))
    return base, model


def test_options_off_leave_the_models_untouched():
    for build, flag in ((reader, "image_depth_router"), (native, "self_distill")):
        default, off = build(), build(**{flag: False})
        assert set(default.state_dict()) == set(off.state_dict())
        assert getattr(off.model, "image_depth_router", None) is None
        for layer in off.model.layers:
            assert _image_router_pre_hook not in layer._forward_pre_hooks.values()
            assert _image_router_output_hook not in layer._forward_hooks.values()
        off.load_state_dict(default.state_dict(), strict=True)
        data = batch()
        first, second = default.train()(**data), off.train()(**data)
        torch.testing.assert_close(second.logits, first.logits, atol=0, rtol=0)
        torch.testing.assert_close(second.loss, first.loss, atol=0, rtol=0)


def test_router_starts_by_keeping_every_row_and_a_saturated_gate_is_the_plain_reader():
    plain, model = reader().eval(), routed().eval()
    missing, unexpected = model.load_state_dict(plain.state_dict(), strict=False)
    assert not unexpected and set(missing) == {
        "model.image_depth_router.weight",
        "model.image_depth_router.bias",
    }
    router = model.model.image_depth_router
    assert router.weight.abs().sum() == 0
    torch.testing.assert_close(router.bias, torch.full((LAYERS,), 3.0))
    data = batch()
    router.start_recording()
    with torch.no_grad():
        model(**data)
    summary = router.summary()
    # Two images of four patches, every one kept at every layer at step 0.
    assert summary["image_rows_per_layer"] == [8] * LAYERS
    assert summary["keep_fraction_per_layer"] == [1.0] * LAYERS
    assert summary["image_kv_fraction"] == 1.0 and summary["image_prefill_passes"] == 2.0
    set_bias(model, [1e4] * LAYERS)
    with torch.no_grad():
        expected, actual = plain(**data), model(**data)
    torch.testing.assert_close(actual.logits, expected.logits, atol=1e-5, rtol=1e-5)


def test_skipped_rows_keep_their_residual_and_are_invisible_to_the_caption():
    model = routed().eval()
    set_bias(model, [-1e4] * LAYERS)
    data = batch()
    finals = []
    handle = model.model.norm.register_forward_pre_hook(lambda _m, a: finals.append(a[0]))
    try:
        with torch.no_grad():
            first = model(**data).logits
            changed = dict(data, images=[torch.randn(4, 48), torch.randn(4, 48)])
            second = model(**changed).logits
            stems = model.encode_raw_patches(changed["images"], changed["image_position_ids"])
    finally:
        handle.remove()
    # Image rows skip every layer, so they leave the stack as they entered it.
    torch.testing.assert_close(finals[1][0, :4], stems[0], atol=0, rtol=0)
    torch.testing.assert_close(finals[1][1, :4], stems[1], atol=0, rtol=0)
    # The caption never reads them: new pixels leave every text logit unchanged.
    torch.testing.assert_close(second[:, 4:], first[:, 4:], atol=1e-6, rtol=1e-6)
    assert not torch.allclose(second[:, :4], first[:, :4])


def test_kept_rows_take_the_gate_scaled_layer_update():
    model = routed().eval()
    set_bias(model, [3.0, -1e4, 3.0, 3.0])
    states = {}
    hooks = [
        layer.register_forward_hook(
            lambda _m, a, out, i=index: states.__setitem__(i, (a[0].detach(), out.detach()))
        )
        for index, layer in enumerate(model.model.layers)
    ]
    try:
        with torch.no_grad():
            model(**batch())
    finally:
        for hook in hooks:
            hook.remove()
    # Hooks registered after the router's see its output: layer 2 is skipped.
    before, after = states[1]
    torch.testing.assert_close(after[:, :4], before[:, :4], atol=0, rtol=0)
    assert not torch.allclose(after[:, 4:], before[:, 4:])
    # Layer 1 kept every image row: the update is sigmoid(3) of the plain update.
    plain = reader().eval()
    plain.load_state_dict(model.state_dict(), strict=False)
    plain_states = {}
    hook = plain.model.layers[0].register_forward_hook(
        lambda _m, a, out: plain_states.__setitem__(0, (a[0].detach(), out.detach()))
    )
    try:
        with torch.no_grad():
            plain(**batch())
    finally:
        hook.remove()
    plain_before, plain_after = plain_states[0]
    torch.testing.assert_close(states[0][0], plain_before)
    gate = torch.sigmoid(torch.tensor(3.0))
    expected = plain_before[:, :4] + gate * (plain_after[:, :4] - plain_before[:, :4])
    torch.testing.assert_close(states[0][1][:, :4], expected, atol=1e-6, rtol=1e-5)
    torch.testing.assert_close(states[0][1][:, 4:], plain_after[:, 4:], atol=0, rtol=0)


def test_penalty_ramps_in_reaches_the_router_and_logs_the_keep_fraction():
    model = routed(loss_chunk_size=4, image_depth_router_penalty_weight=0.03).train()
    config = types.SimpleNamespace(
        image_depth_router_penalty_weight=0.03,
        image_depth_router_schedule_steps=1000,
        image_depth_router_penalty_start=0.03,
        image_depth_router_penalty_ramp=0.07,
    )
    assert image_router_penalty_weight(config, 0) == 0.0
    assert image_router_penalty_weight(config, 30) == 0.0
    assert image_router_penalty_weight(config, 65) == pytest.approx(0.015)
    assert image_router_penalty_weight(config, 100) == pytest.approx(0.03)
    assert image_router_penalty_weight(config, 999) == pytest.approx(0.03)
    with torch.no_grad():
        model.model.image_depth_router.weight.normal_(std=0.5)
    model.config.image_depth_router_schedule_steps = 0  # no schedule: the full weight
    output = model(**batch())
    parts = model._last_ce_components
    router = model.model.image_depth_router
    gates = torch.cat(router._gates)
    assert int(parts["route_image_rows"]) == 8
    assert float(parts["route_penalty_weight"]) == pytest.approx(0.03)
    reduced = reduce_counted_components(parts, world_size=1)
    keep = [float(reduced[f"route_keep_l{i:02d}"]) for i in range(1, LAYERS + 1)]
    expected = [float((g > 0.5).float().mean()) for g in router._gates]
    assert keep == pytest.approx(expected)
    assert float(reduced["route_gate"]) == pytest.approx(float(gates.detach().mean()), rel=1e-5)
    assert float(reduced["route_keep"]) == pytest.approx(sum(expected) / LAYERS)
    output.loss.backward()
    assert router.weight.grad is not None and router.weight.grad.abs().sum() > 0
    assert router.bias.grad is not None and torch.isfinite(router.bias.grad).all()
    # With caption CE removed, only the penalty acts: it lowers every gate.
    model.zero_grad()
    model(**batch())
    penalty, _ = router.penalty()
    penalty.backward()
    assert (router.bias.grad > 0).all()


def test_soft_gates_below_half_still_get_caption_gradient_in_training():
    grads = {}
    for gating in ("hard", "soft"):
        model = routed(
            image_depth_router_gating=gating,
            loss_chunk_size=4,
            image_depth_router_penalty_weight=0.0,
        ).train()
        set_bias(model, [3.0, -1.0, 3.0, 3.0])
        model(**batch()).loss.backward()
        router = model.model.image_depth_router
        # Layer 2's gates are sigmoid(-1) = 0.27: no row passes the inference rule.
        assert int(router._kept[1]) == 0
        grads[gating] = (router.bias.grad.clone(), router.weight.grad.clone())
    # Hard gating skips layer 2's rows, so the caption loss never reaches their gate
    # (SMA-58's absorbing state); soft gating still prices them.
    assert grads["hard"][0][1] == 0 and grads["hard"][1][1].abs().sum() == 0
    assert grads["soft"][0][1] != 0 and grads["soft"][1][1].abs().sum() > 0
    assert all(torch.isfinite(g).all() for g in grads["soft"])


def layer_rows(model, data, index):
    """Model logits (None in chunked training) and layer ``index``'s input and output
    (after the router)."""
    states = {}
    hook = model.model.layers[index].register_forward_hook(
        lambda _m, a, out: states.__setitem__("io", (a[0].detach(), out.detach()))
    )
    try:
        with torch.no_grad():
            logits = model(**data).logits
    finally:
        hook.remove()
    return (logits, *states["io"])


def test_soft_gating_processes_every_row_in_training_and_applies_the_hard_rule_at_inference():
    soft, hard = soft_routed(loss_chunk_size=4), routed(loss_chunk_size=4)
    missing, unexpected = soft.load_state_dict(hard.state_dict(), strict=False)
    # The temperature buffer is the soft router's only extra state.
    assert not unexpected and missing == ["model.image_depth_router.temperature"]
    for model in (soft, hard):
        set_bias(model, [1e4, -1.0, 1e4, 1e4])
    data = batch()
    # Training: layer 2's image rows (gate 0.27) still take a scaled update, and the
    # text reads them there.
    _, train_in, train_out = layer_rows(soft.train(), data, 1)
    assert not torch.allclose(train_out[:, :4], train_in[:, :4])
    # Inference drops them exactly as the hard router does, and with saturated kept
    # gates (log gate 0, scale 1) the two routers agree.
    soft_logits, eval_in, eval_out = layer_rows(soft.eval(), data, 1)
    torch.testing.assert_close(eval_in, train_in, atol=1e-6, rtol=1e-6)
    torch.testing.assert_close(eval_out[:, :4], eval_in[:, :4], atol=0, rtol=0)
    assert not torch.allclose(eval_out[:, 4:], train_out[:, 4:])
    hard_logits, _, _ = layer_rows(hard.eval(), data, 1)
    torch.testing.assert_close(soft_logits, hard_logits, atol=1e-5, rtol=1e-5)
    # A kept row's key carries log(gate) at inference as in training.
    set_bias(soft, [0.5, -1.0, 1e4, 1e4])
    set_bias(hard, [0.5, -1.0, 1e4, 1e4])
    assert not torch.allclose(layer_rows(soft, data, 0)[0], layer_rows(hard, data, 0)[0])


def test_soft_temperature_anneals_without_moving_the_inference_rule():
    config = types.SimpleNamespace(
        image_depth_router_temperature_end=0.05,
        image_depth_router_anneal_start=0.5,
        image_depth_router_schedule_steps=1000,
    )
    assert image_router_temperature(config, 0) == 1.0
    assert image_router_temperature(config, 500) == 1.0
    assert image_router_temperature(config, 750) == pytest.approx(0.05**0.5)
    assert image_router_temperature(config, 1000) == pytest.approx(0.05)
    assert image_router_temperature(config, 2000) == pytest.approx(0.05)
    config.image_depth_router_temperature_end = 1.0
    assert image_router_temperature(config, 1000) == 1.0
    model = soft_routed(
        loss_chunk_size=4,
        image_depth_router_temperature_end=0.05,
        image_depth_router_anneal_start=0.5,
        image_depth_router_schedule_steps=1000,
    ).train()
    with torch.no_grad():
        model.model.image_depth_router.weight.normal_(std=0.5)
    set_bias(model, [0.3, -0.3, 0.1, 0.0])
    router = model.model.image_depth_router
    data = batch()
    model(**data)
    warm = router._gates[0].detach()
    assert float(router.temperature) == 1.0
    # A training forward reads the optimizer step and anneals the gates toward 0 or 1;
    # layer 1's input does not depend on the gates, so its rows are the same rows.
    model._caption_dropout_step.fill_(1000)
    model(**data)
    cold = router._gates[0].detach()
    assert float(router.temperature) == pytest.approx(0.05)
    assert torch.equal(warm > 0.5, cold > 0.5)
    assert ((cold - 0.5).abs() > (warm - 0.5).abs()).all()
    # Inference uses the saved temperature; it never reads the step.
    model.eval()
    model._caption_dropout_step.fill_(0)
    with torch.no_grad():
        model(**data)
    assert float(router.temperature) == pytest.approx(0.05)


def test_anneal_end_holds_the_end_temperature_and_its_default_is_the_schedule_end():
    config = types.SimpleNamespace(
        image_depth_router_temperature_end=0.05,
        image_depth_router_anneal_start=0.03,
        image_depth_router_schedule_steps=1000,
    )

    def unheld(step):  # the schedule before anneal_end existed
        return 0.05 ** min(max((step / 1000 - 0.03) / (1.0 - 0.03), 0.0), 1.0)

    for step in (0, 30, 100, 517, 999, 1000, 1500):
        assert image_router_temperature(config, step) == unheld(step)
    config.image_depth_router_anneal_end = 1.0
    for step in (0, 30, 100, 517, 999, 1000, 1500):
        assert image_router_temperature(config, step) == unheld(step)
    config.image_depth_router_anneal_end = 0.53
    assert image_router_temperature(config, 30) == 1.0
    assert image_router_temperature(config, 280) == pytest.approx(0.05**0.5)
    for step in (530, 700, 1000):
        assert image_router_temperature(config, step) == pytest.approx(0.05)


def gated_soft(spread=True, **overrides):
    """A soft router whose layer 2 keeps no row; with ``spread``, the other layers' gates
    vary by row, and without it every row's logit is its layer's bias."""
    model = soft_routed(loss_chunk_size=4, image_depth_router_penalty_weight=0.0, **overrides)
    if spread:
        with torch.no_grad():
            weight = model.model.image_depth_router.weight
            weight.copy_(
                0.1 * torch.randn(weight.shape, generator=torch.Generator().manual_seed(0))
            )
    set_bias(model, [3.0, -3.0, 0.0, 3.0])
    return model


def test_straight_through_trains_on_the_inference_forward_and_prices_skipped_rows():
    data = batch()
    model = gated_soft(image_depth_router_straight_through=True)
    eval_rows = [layer_rows(model.eval(), data, index)[1:] for index in range(LAYERS)]
    model.train()
    router = model.model.image_depth_router
    for index in range(LAYERS):
        _, train_in, train_out = layer_rows(model, data, index)
        assert router.straight_through
        # Bitwise the inference forward: skipped rows stay out of the keys and updates.
        torch.testing.assert_close(train_in, eval_rows[index][0], atol=0, rtol=0)
        torch.testing.assert_close(train_out, eval_rows[index][1], atol=0, rtol=0)
    model.zero_grad(set_to_none=True)
    model(**data).loss.backward()
    assert int(router._kept[1]) == 0
    # Layer 2 keeps no row, yet its router still gets the caption gradient of its updates.
    assert router.bias.grad[1] != 0 and router.weight.grad[1].abs().sum() > 0
    assert torch.isfinite(router.bias.grad).all() and torch.isfinite(router.weight.grad).all()
    # Off (the default), the same weights train on the soft forward.
    soft = gated_soft()
    soft.load_state_dict(model.state_dict())
    _, soft_in, _ = layer_rows(soft.train(), data, 3)
    assert not soft.model.image_depth_router.straight_through
    assert not torch.allclose(soft_in, eval_rows[3][0])


def test_soft_keys_price_a_skipped_rows_key_and_keep_the_inference_updates():
    data = batch()
    # No caption token is predicted from an image row's final state (the last image row
    # would predict the first caption token), so a last-layer image update reaches no loss.
    data["labels"][:, 1] = -100
    models = {
        soft_keys: gated_soft(
            image_depth_router_straight_through=True, image_depth_router_soft_keys=soft_keys
        )
        for soft_keys in (False, True)
    }
    models[True].load_state_dict(models[False].state_dict())
    runs = {}
    for soft_keys, model in models.items():
        # Layer 4 keeps no row. Its image rows' updates reach no caption token, so the
        # only value they hold is what the text reads from their keys (T's layers 20-28).
        set_bias(model, [3.0, -3.0, 0.0, -3.0])
        model.train()
        _, train_in, train_out = layer_rows(model, data, 3)
        model.zero_grad(set_to_none=True)
        model(**data).loss.backward()
        router = model.model.image_depth_router
        assert router.soft_keys == soft_keys and int(router._kept[3]) == 0
        runs[soft_keys] = (train_in, train_out, router.bias.grad.clone(), router.weight.grad)
    for train_in, train_out, *_ in runs.values():
        # Either way a skipped row takes no update in training, as at inference.
        torch.testing.assert_close(train_out[:, :4], train_in[:, :4], atol=0, rtol=0)
    off, on = runs[False], runs[True]
    # Plain straight-through hides the skipped keys, so layer 4's router gets nothing;
    # soft keys show them to the text with their log(gate) bias and price them.
    assert off[2][3] == 0 and off[3][3].abs().sum() == 0
    assert on[2][3] != 0 and on[3][3].abs().sum() > 0
    assert all(torch.isfinite(g).all() for g in on[2:])
    assert not torch.allclose(on[1][:, 4:], off[1][:, 4:])
    # Inference never reads the option.
    eval_rows = [layer_rows(model.eval(), data, 3)[1:] for model in models.values()]
    for expected, actual in zip(eval_rows[0], eval_rows[1], strict=True):
        torch.testing.assert_close(actual, expected, atol=0, rtol=0)


def test_penalty_layer_weights_price_each_layer_and_default_to_one():
    model = routed(loss_chunk_size=4, image_depth_router_penalty_weight=0.03).train()
    with torch.no_grad():
        model.model.image_depth_router.weight.normal_(std=0.5)
    model.config.image_depth_router_schedule_steps = 0  # no schedule: the full weight
    router = model.model.image_depth_router
    data = batch()
    plain_loss = model(**data).loss.detach()
    gates = [gate.detach() for gate in router._gates]
    unweighted, logs = router.penalty()
    for empty in (None, [], [1.0] * LAYERS):
        same, _ = router.penalty(empty)
        torch.testing.assert_close(same, unweighted, atol=0, rtol=0)
    weights = [1.0, 2.0, 0.5, 0.0]
    priced, priced_logs = router.penalty(weights)
    expected = torch.cat([gate * w for gate, w in zip(gates, weights, strict=True)]).mean()
    torch.testing.assert_close(priced, expected)
    assert not torch.allclose(priced, unweighted)
    # The logged gate and keep values stay unweighted.
    assert priced_logs.keys() == logs.keys()
    for key, value in logs.items():
        torch.testing.assert_close(priced_logs[key], value, atol=0, rtol=0)
    # The training loss carries the priced penalty in place of the plain one.
    model.config.image_depth_router_penalty_layer_weights = weights
    loss = model(**data).loss.detach()
    torch.testing.assert_close(loss - 0.03 * priced, plain_loss - 0.03 * unweighted)
    # With caption CE removed, the last layer priced 0 keeps its rows for free (an earlier
    # layer's gates also move the inputs of the gates after it, so only the last is free).
    model.zero_grad()
    model(**data)
    penalty, _ = router.penalty(weights)
    penalty.backward()
    assert router.bias.grad[3] == 0 and router.bias.grad[1] > 0
    with pytest.raises(ValueError, match="penalty layer weights"):
        router.penalty([1.0] * (LAYERS - 1))


def test_grad_floor_moves_saturated_gates_without_changing_the_forward():
    data = batch()
    runs = {}
    for floor in (0.0, 0.05):
        model = gated_soft(
            spread=False,
            image_depth_router_grad_floor=floor,
            image_depth_router_temperature_end=0.01,
            image_depth_router_anneal_start=0.0,
            image_depth_router_schedule_steps=10,
        ).train()
        model._caption_dropout_step.fill_(10)
        loss = model(**data).loss
        loss.backward()
        router = model.model.image_depth_router
        assert router.grad_floor == floor
        runs[floor] = (loss.detach(), router.bias.grad.clone(), router.weight.grad.clone())
    torch.testing.assert_close(runs[0.05][0], runs[0.0][0], atol=0, rtol=0)
    # At T = 0.01 layer 1's and 4's gates (logit 3 / 0.01) are saturated open: their
    # sigmoid derivative underflows to 0, and only the floor gives them a gradient.
    for layer in (0, 3):
        assert runs[0.0][1][layer] == 0
        assert runs[0.05][1][layer] != 0
    assert all(torch.isfinite(g).all() for g in runs[0.05][1:])


def test_floored_gate_backward_is_the_sigmoid_backward_above_the_floor():
    from vlm.models.modeling_vlm import _FlooredGate

    logits = torch.tensor([-60.0, -8.0, -1.0, 0.0, 0.5, 2.0, 9.0, 80.0], requires_grad=True)
    weights = (torch.linspace(-1.0, 1.0, 8), torch.linspace(0.5, -0.5, 8))
    floor = torch.tensor(0.01)
    gate, log_gate = _FlooredGate.apply(logits, floor)
    ((gate * weights[0]).sum() + (log_gate * weights[1]).sum()).backward()
    floored = logits.grad.clone()
    logits.grad = None
    plain = torch.sigmoid(logits), torch.nn.functional.logsigmoid(logits)
    torch.testing.assert_close(gate, plain[0], atol=0, rtol=0)
    torch.testing.assert_close(log_gate, plain[1], atol=0, rtol=0)
    ((plain[0] * weights[0]).sum() + (plain[1] * weights[1]).sum()).backward()
    slope = (plain[0] * (1 - plain[0])).detach()
    above = slope >= floor
    torch.testing.assert_close(floored[above], logits.grad[above])
    # Below the floor: d g / d u = floor, and d log g / d u = floor / g capped at 1 (the
    # most the true d log g / d u reaches), so a gate saturated closed keeps its plain
    # log-gate gradient instead of one scaled by 1 / g.
    g = plain[0].detach()
    lifted = torch.maximum(1 - g, torch.clamp(floor / g.clamp_min(1e-38), max=1.0))
    expected = weights[0] * floor + weights[1] * lifted
    torch.testing.assert_close(floored[~above], expected[~above])
    assert floored[~above].abs().max() <= weights[0].abs().max() * floor + weights[1].abs().max()
    assert torch.isfinite(floored).all()


def test_blind_alarm_stops_a_run_with_no_kept_row_at_any_layer():
    blind = {f"route_keep_l{i:02d}": 0.0 for i in range(1, LAYERS + 1)}
    alarm = RouteBlindAlarm(patience=3, start_step=10)

    def log(keeps, step):
        logs = {"loss": 1.0, **keeps}
        alarm.update(logs, step)
        alarm.check(step)
        return logs

    # Before the penalty starts, a blind router is not counted.
    assert "route_blind_logs" not in log(blind, 9)
    assert log(blind, 10)["route_blind_logs"] == 1
    assert log(blind, 11)["route_blind_logs"] == 2
    # One kept row anywhere resets the streak.
    assert log({**blind, "route_keep_l03": 1e-4}, 12)["route_blind_logs"] == 0
    assert log(blind, 13)["route_blind_logs"] == 1
    assert log(blind, 14)["route_blind_logs"] == 2
    with pytest.raises(RouteBlindError, match="no image row kept at any layer for 3"):
        log(blind, 15)
    # Logs without router keys (eval records) leave it alone.
    quiet = RouteBlindAlarm(patience=1, start_step=0)
    quiet.update({"eval_loss": 1.0}, 5)
    quiet.check(5)
    # The run config: counted from the first step with a nonzero penalty.
    config = types.SimpleNamespace(
        image_depth_router=True,
        image_depth_router_blind_alarm_logs=20,
        image_depth_router_schedule_steps=22_667,
        image_depth_router_penalty_start=0.03,
    )
    built = route_blind_alarm(config)
    assert built is not None and (built.patience, built.start_step) == (20, 681)
    assert (
        image_router_penalty_weight(
            types.SimpleNamespace(
                image_depth_router_penalty_weight=0.03,
                image_depth_router_schedule_steps=22_667,
                image_depth_router_penalty_start=0.03,
                image_depth_router_penalty_ramp=0.07,
            ),
            680,
        )
        == 0.0
    )
    config.image_depth_router_blind_alarm_logs = 0
    assert route_blind_alarm(config) is None
    assert route_blind_alarm(types.SimpleNamespace(image_depth_router=False)) is None


def test_router_is_force_trained_and_reaches_the_optimizer():
    from vlm.train.set_trainable import set_trainable_params

    model = routed()
    set_trainable_params(
        model,
        types.SimpleNamespace(
            train_language_model=False, train_vision_model=False, train_connector=False
        ),
    )
    router = model.model.image_depth_router
    assert router.weight.requires_grad and router.bias.requires_grad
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
    groups = configure_optimizers(model, trainer_config)
    owning = [
        g for g in groups if {id(router.weight), id(router.bias)} & {id(p) for p in g["params"]}
    ]
    assert owning and all(group["lr"] == 2.0 for group in owning)
    stepped = {id(p) for group in groups for p in group["params"]}
    assert all(id(p) in stepped for p in model.parameters() if p.requires_grad)


@pytest.mark.parametrize("gating", ["hard", "soft"])
def test_router_generation_cache_matches_uncached_and_reload(tmp_path, gating):
    model = routed(image_depth_router_gating=gating).eval()
    with torch.no_grad():
        model.model.image_depth_router.weight.normal_(std=2.0)
    set_bias(model, [0.0, -1e4, 0.5, 0.0])
    if gating == "soft":
        model.model.image_depth_router.set_temperature(0.5)
    model.save_pretrained(tmp_path)
    restored = type(model).from_pretrained(tmp_path).eval()
    torch.testing.assert_close(
        restored.model.image_depth_router.weight, model.model.image_depth_router.weight
    )
    assert restored.model.image_depth_router.soft == (gating == "soft")
    if gating == "soft":
        # The annealed temperature is part of the checkpoint.
        assert float(restored.model.image_depth_router.temperature) == 0.5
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
    # Decoding never leaves routing state behind.
    router = restored.model.image_depth_router
    assert router._rows is None and all(keep is None for keep in router._key_keep)
    assert all(bias is None for bias in router._key_bias)


def test_teacher_options_off_build_no_teacher():
    default = self_distilled()
    off = self_distilled(self_distill_teacher_norms=False, self_distill_teacher_connector=False)
    assert getattr(off.model, "self_distill_teacher", None) is None
    assert set(off.state_dict()) == set(default.state_dict())
    _, model = own_teacher(perturb=False)
    teacher = model.model.self_distill_teacher
    names = {name for name, _ in teacher.named_parameters()}
    assert {"final_norm", "q_norms.0", "k_norms.3", "connector.0.weight"} <= names
    assert len(teacher.input_norms) == LAYERS
    assert teacher.q_norms[0].shape == model.model.layers[0].self_attn.q_norm.weight.shape


def test_own_teacher_starts_exactly_at_the_shared_weight_path():
    base, model = own_teacher(perturb=False)
    teacher = model.model.self_distill_teacher
    torch.testing.assert_close(teacher.final_norm, model.model.norm.weight, atol=0, rtol=0)
    torch.testing.assert_close(
        teacher.k_norms[2], model.model.layers[2].self_attn.k_norm.weight, atol=0, rtol=0
    )
    assert not torch.equal(teacher.final_norm, torch.ones_like(teacher.final_norm))
    assert teacher.connector[2].weight.abs().sum() == 0
    data = batch()
    first, second = base.train()(**data), model.train()(**data)
    torch.testing.assert_close(second.loss, first.loss, atol=0, rtol=0)
    base.eval()
    model.eval()
    for path in ("single", "two_pass"):
        base.config.self_distill_eval_path = model.config.self_distill_eval_path = path
        with torch.no_grad():
            torch.testing.assert_close(model(**data).logits, base(**data).logits, atol=0, rtol=0)


def test_own_teacher_leaves_the_single_pass_and_restores_the_lm_norms():
    base, model = own_teacher()
    norms = {name: p for name, p in model.named_parameters() if name.endswith("norm.weight")}
    data = batch()
    model.train()(**data).loss.backward()
    # The swap is undone: the LM's norm modules hold their own parameters again.
    after = {n: p for n, p in model.named_parameters() if n.endswith("norm.weight")}
    assert set(after) == set(norms) and all(after[n] is p for n, p in norms.items())
    base.eval()
    model.eval()
    with torch.no_grad():
        torch.testing.assert_close(model(**data).logits, base(**data).logits, atol=0, rtol=0)
        model.config.self_distill_eval_path = base.config.self_distill_eval_path = "two_pass"
        assert not torch.allclose(model(**data).logits, base(**data).logits)
    single = dict(
        inputs=data["input_ids"][:1, :1],
        images=data["images"][:1],
        image_position_ids=data["image_position_ids"][:1],
        max_new_tokens=4,
        do_sample=False,
    )
    model.config.self_distill_eval_path = base.config.self_distill_eval_path = "single"
    torch.testing.assert_close(model.generate(**single), base.generate(**single))


def test_own_teacher_trains_only_through_the_two_pass_ce():
    data = batch()
    _, model = own_teacher(self_distill_kl_weight=0.0)
    model.train()(**data).loss.backward()
    teacher = dict(model.model.self_distill_teacher.named_parameters())
    for name, parameter in teacher.items():
        assert parameter.grad is not None and parameter.grad.abs().sum() > 0, name
    # CE(single) + KL: the teacher gets nothing and the KL reads the teacher's own
    # path, so the student's gradient is CE(single) + KL to the eval two-pass logits.
    _, model = own_teacher(self_distill_two_pass_ce_weight=0.0)
    model.train()(**data).loss.backward()
    actual = {name: p.grad.clone() for name, p in model.named_parameters() if p.grad is not None}
    for name, parameter in model.model.self_distill_teacher.named_parameters():
        assert parameter.grad is None or parameter.grad.abs().sum() == 0, name
    model.zero_grad()
    kl_reference(model, data).backward()
    expected = {name: p.grad for name, p in model.named_parameters() if p.grad is not None}
    assert set(expected) <= set(actual)
    assert not any(name.startswith("model.self_distill_teacher.") for name in expected)
    for name, grad in expected.items():
        torch.testing.assert_close(actual[name], grad, atol=2e-5, rtol=2e-3, msg=name)


def test_own_teacher_is_force_trained_reaches_the_optimizer_and_reloads(tmp_path):
    from vlm.train.set_trainable import set_trainable_params

    _, model = own_teacher()
    set_trainable_params(
        model,
        types.SimpleNamespace(
            train_language_model=False, train_vision_model=False, train_connector=False
        ),
    )
    teacher = list(model.model.self_distill_teacher.parameters())
    assert all(p.requires_grad for p in teacher)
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
    groups = configure_optimizers(model, trainer_config)
    ids = {id(p) for p in teacher}
    owning = [g for g in groups if ids & {id(p) for p in g["params"]}]
    assert owning and all(group["lr"] == 2.0 for group in owning)
    assert ids <= {id(p) for group in owning for p in group["params"]}
    # The checkpoint rebuilds the teacher from config.json and carries its weights.
    model.save_pretrained(tmp_path)
    restored = type(model).from_pretrained(tmp_path)
    assert restored.config.self_distill_teacher_norms
    assert restored.config.self_distill_teacher_connector
    saved, loaded = model.state_dict(), restored.state_dict()
    assert set(loaded) == set(saved)
    for name in saved:
        if name.startswith("model.self_distill_teacher."):
            torch.testing.assert_close(loaded[name], saved[name], atol=0, rtol=0, msg=name)


def test_single_pass_image_rows_are_the_image_only_pass():
    model = self_distilled().eval()
    data = batch()
    with torch.no_grad():
        finals = []
        handle = model.model.norm.register_forward_hook(lambda _m, _a, out: finals.append(out))
        try:
            model(**data)
        finally:
            handle.remove()
        features = model.encode_raw_patches(data["images"], data["image_position_ids"])
        _, keep, _, alone = run_image_only_backbone(
            model, features, data["image_position_ids"], all_depths=False
        )
    torch.testing.assert_close(finals[0][:, :4], alone[:, :4], atol=1e-5, rtol=1e-4)


def kl_reference(model, data):
    """CE of the single pass plus KL(two-pass || single), the teacher detached."""
    model.config.self_distill = False
    model.eval()
    try:
        with torch.no_grad():
            model.config.self_distill_eval_path = "two_pass"
            teacher = model(**data).logits.float()
        model.config.self_distill_eval_path = "single"
        single = model(**data)
    finally:
        model.config.self_distill = True
        model.train()
    # The splice turns each leading image sentinel into four ignored image rows.
    spliced = torch.cat([torch.full((2, 4), -100), data["labels"][:, 1:]], dim=1)
    targets = torch.nn.functional.pad(spliced, (0, 1), value=-100)[..., 1:]
    valid = targets.ne(-100)
    student = single.logits.float()[valid].log_softmax(-1)
    teacher = teacher[valid].log_softmax(-1)
    kl = (teacher.exp() * (teacher - student)).sum(-1).mean()
    return single.loss + kl


def test_self_distill_loss_is_both_ces_plus_kl_with_a_detached_teacher():
    model = self_distilled().train()
    data = batch()
    output = model(**data)
    parts = model._last_ce_components
    count = float(parts["caption_valid_tokens"])
    single = float(parts["caption_single_ce_sum"]) / count
    two = float(parts["caption_two_pass_ce_sum"]) / count
    kl = float(parts["caption_self_distill_kl_sum"]) / count
    assert kl > 0 and two != pytest.approx(single)
    assert float(output.loss) == pytest.approx(single + two + kl, rel=1e-5)
    reduced = reduce_counted_components(parts, world_size=1)
    assert float(reduced["caption_two_pass_ce"]) == pytest.approx(two)
    # Without the two-pass CE, the gradient is CE(single) + KL to a fixed teacher.
    model = self_distilled(self_distill_two_pass_ce_weight=0.0).train()
    model(**data).loss.backward()
    actual = {name: p.grad.clone() for name, p in model.named_parameters() if p.grad is not None}
    model.zero_grad()
    kl_reference(model, data).backward()
    expected = {name: p.grad for name, p in model.named_parameters() if p.grad is not None}
    assert set(actual) == set(expected)
    for name, grad in expected.items():
        torch.testing.assert_close(actual[name], grad, atol=2e-5, rtol=2e-3, msg=name)


def test_two_pass_ce_trains_the_image_stream_through_the_second_pass():
    data = batch()
    # A prompt token follows the image, so no image row predicts a caption token.
    data["labels"][:, 1] = -100
    model = self_distilled(self_distill_kl_weight=0.0).train()
    model(**data).loss.backward()
    with_two = model.model.layers[-1].self_attn.o_proj.proj_visual.weight.grad.clone()
    model.zero_grad()
    model.config.self_distill = False
    model(**data).loss.backward()
    # The last layer's visual O writes only the image rows' final output, which the
    # caption reads only through the second pass, as its spliced image rows.
    without = model.model.layers[-1].self_attn.o_proj.proj_visual.weight.grad
    assert without is None or without.abs().sum() == 0
    assert with_two.abs().sum() > 0


@pytest.mark.parametrize("arm", ["router", "soft_router", "self_distill", "own_teacher"])
def test_scorer_backbone_matches_the_model_forward(arm):
    if arm in ("router", "soft_router"):
        model = (soft_routed() if arm == "soft_router" else routed()).eval()
        with torch.no_grad():
            model.model.image_depth_router.weight.normal_(std=2.0)
        set_bias(model, [0.0, -1e4, 0.5, 0.0])
    else:
        model = (own_teacher()[1] if arm == "own_teacher" else self_distilled()).eval()
        model.config.self_distill_eval_path = "two_pass"
    data = inputs()
    media = {"images": data["images"], "image_position_ids": data["image_position_ids"]}
    with torch.no_grad():
        direct = model(**data).logits
        prepared = prepare_backbone_batch(
            model, data["input_ids"], data["attention_mask"], data["labels"], media
        )
        hidden = run_prepared_backbone(model, prepared).last_hidden_state
    torch.testing.assert_close(model.lm_head(hidden), direct, atol=1e-5, rtol=1e-5)
    if arm in ("self_distill", "own_teacher"):
        model.config.self_distill_eval_path = "single"
        with torch.no_grad():
            assert not torch.allclose(model(**data).logits, direct)


@pytest.mark.parametrize(
    "config",
    [
        "exp-campaign-x-route",
        "exp-campaign-x-route-soft",
        "exp-campaign-x-route-anneal",
        "exp-campaign-x-route-floor",
        "exp-campaign-x-route-straight",
        "exp-campaign-x-route-straight-keys",
        "exp-campaign-x-route-priced",
        "exp-campaign-x-route-priced-l009",
        "exp-campaign-x-route-priced-l015",
        "exp-campaign-x-route-priced-l024",
        "exp-campaign-x-route-priced-l015-held",
        "exp-campaign-n-selfdistill",
        "exp-campaign-n-selfdistill-own",
    ],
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


def test_invalid_stacks_are_rejected(monkeypatch):
    with initialize_config_dir(version_base=None, config_dir=str(CONFIG_PATH)):
        routed_native = compose(
            config_name="exp-campaign-n-dist", overrides=["model.image_depth_router.enabled=true"]
        )
        distilled_tower = compose(
            config_name="exp-campaign-x-dist", overrides=["model.self_distill.enabled=true"]
        )
        teacher_alone = compose(
            config_name="exp-campaign-n-dist", overrides=["model.self_distill.teacher_norms=true"]
        )
        bad_routers = [
            compose(config_name="exp-campaign-x-route", overrides=[override])
            for override in (
                "model.image_depth_router.straight_through=true",
                "model.image_depth_router.grad_floor=0.05",
            )
        ] + [
            compose(config_name="exp-campaign-x-route-soft", overrides=overrides)
            for overrides in (
                ["model.image_depth_router.anneal_end=0.5"],
                ["model.image_depth_router.anneal_end=1.5"],
                ["model.image_depth_router.grad_floor=-0.1"],
                ["model.image_depth_router.soft_keys=true"],
                ["model.image_depth_router.penalty_layer_weights=[1.0,-0.5]"],
            )
        ]
    with pytest.raises(ValueError, match="invalid image_depth_router config"):
        load_model(routed_native.model, routed_native.trainer)
    for cfg in bad_routers:
        with pytest.raises(ValueError, match="invalid image_depth_router config"):
            load_model(cfg.model, cfg.trainer)
    with pytest.raises(ValueError, match="invalid self_distill config"):
        load_model(distilled_tower.model, distilled_tower.trainer)
    with pytest.raises(ValueError, match="teacher options require enabled=true"):
        load_model(teacher_alone.model, teacher_alone.trainer)


def run_in_clean_interpreter(function_name):
    """Run a torch.compile-dependent check in a fresh interpreter (see
    test_training_throughput.run_in_clean_interpreter)."""
    subprocess.run(
        [sys.executable, "-c", f"import test_route_selfdistill as t; t.{function_name}()"],
        check=True,
        cwd=Path(__file__).parent,
        env={**os.environ, "PYTHONPATH": os.pathsep.join(sys.path)},
    )


def flex_levers_match_stock_attention_on_cuda(build, flags, applied=None):
    """Loss and gradients of ``build()`` with the FlexAttention levers ``flags`` on and off;
    ``applied`` names the levers the record must show (default: ``flags``)."""
    from vlm.train.throughput import configure_training_throughput

    stock = build().cuda().train()
    flex = copy.deepcopy(stock)
    base = {"bf16": True, "fp16": False, "autocast_activations": True}
    configure_training_throughput(stock, types.SimpleNamespace(**base))
    record = configure_training_throughput(flex, types.SimpleNamespace(**base, **flags))
    assert set(applied or flags) <= set(record["applied"]), record
    data = batch()
    data = {
        key: [v.cuda() for v in value] if isinstance(value, list) else value
        for key, value in data.items()
    }
    data = {k: v.cuda() if isinstance(v, torch.Tensor) else v for k, v in data.items()}

    def run(model):
        model.zero_grad(set_to_none=True)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            loss = model(**data).loss
        loss.backward()
        return loss.detach(), {n: p.grad for n, p in model.named_parameters() if p.grad is not None}

    cudnn = torch.backends.cuda.cudnn_sdp_enabled()
    torch.backends.cuda.enable_cudnn_sdp(False)
    try:
        stock_loss, stock_grads = run(stock)
        flex_loss, flex_grads = run(flex)
    finally:
        torch.backends.cuda.enable_cudnn_sdp(cudnn)
    torch.testing.assert_close(flex_loss, stock_loss, rtol=2e-2, atol=2e-2)
    assert set(flex_grads) == set(stock_grads)
    for name, grad in stock_grads.items():
        scale = grad.abs().max().clamp_min(1e-6)
        assert (flex_grads[name] - grad).abs().max() / scale < 5e-2, name
    return flex


def router_with_flex_causal_attention_matches_sdpa_on_cuda():
    import vlm.models.xmodal_mask as xmodal_mask

    calls = []
    flex_attention = xmodal_mask._flex_xmodal_attention
    xmodal_mask._flex_xmodal_attention = lambda *a, **k: calls.append(1) or flex_attention(*a, **k)

    def build():
        model = routed(head_dim=16, loss_chunk_size=4)
        with torch.no_grad():
            model.model.image_depth_router.weight.normal_(std=2.0)
        set_bias(model, [0.0, -1e4, 0.5, 0.0])
        return model

    flex = flex_levers_match_stock_attention_on_cuda(build, {"flex_causal_attention": True})
    # Every layer's routed mask ran through FlexAttention, and layer 2 skipped every row.
    assert len(calls) == LAYERS
    assert not bool(flex.model.image_depth_router._kept[1])


def soft_router_trains_under_the_flex_lever_on_cuda():
    def build():
        model = soft_routed(head_dim=16, loss_chunk_size=4)
        with torch.no_grad():
            model.model.image_depth_router.weight.normal_(std=2.0)
        set_bias(model, [0.0, -2.0, 0.5, 0.0])
        return model

    # The soft mask is a float bias with a gradient, so the lever leaves it on SDPA.
    flex = flex_levers_match_stock_attention_on_cuda(build, {"flex_causal_attention": True})
    grad = flex.model.image_depth_router.bias.grad
    assert grad is not None and torch.isfinite(grad).all() and (grad != 0).all()


def self_distill_with_flex_attention_matches_sdpa_on_cuda():
    flex_levers_match_stock_attention_on_cuda(
        lambda: self_distilled(head_dim=16), {"flex_attention": True}
    )


def own_teacher_under_the_default_levers_matches_stock_on_cuda():
    # The fused RMSNorm reads each norm's swapped-in teacher gain.
    flex_levers_match_stock_attention_on_cuda(
        lambda: own_teacher(head_dim=16)[1],
        {"flex_attention": True, "fused_elementwise_kernels": True},
        applied={"flex_attention", "fused_rms_norms"},
    )


@pytest.mark.skipif(not torch.cuda.is_available(), reason="FlexAttention kernels need CUDA")
@pytest.mark.parametrize(
    "check",
    [
        "router_with_flex_causal_attention_matches_sdpa_on_cuda",
        "soft_router_trains_under_the_flex_lever_on_cuda",
        "self_distill_with_flex_attention_matches_sdpa_on_cuda",
        "own_teacher_under_the_default_levers_matches_stock_on_cuda",
    ],
)
def test_arms_match_stock_attention_under_the_flex_levers_on_cuda(check):
    run_in_clean_interpreter(check)
