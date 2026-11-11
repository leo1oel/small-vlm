"""The P early-read arms: SMA-65's P with its second pass split at layer n (14 of 28 in
the runs, 2 of 4 here).

Arm A (``self_distill.second_pass_text_image_cut_layers`` = n): second-pass text reads no
image row but each sample's first one (the attention sink) in layers 1..n; the image rows
run every layer as in P. Arm M (``second_pass_image_insert_layer`` = n as well): the image
rows but that first one also skip layers 1..n, entering layer n + 1 as their second-pass
inputs rescaled to the RMS of the rows they replace. Both act in training, scoring and
two-pass generation alike, and off leaves P exactly as it was.
"""

import contextlib
import copy

import pytest
import torch
from attention_bridge_common import prepare_backbone_batch, run_prepared_backbone
from hydra import compose, initialize_config_dir
from test_route_selfdistill import LAYERS, batch
from test_twopass_reader import (
    generate,
    logits,
    media,
    plain_two_pass,
    prompt_first,
    prompt_length,
    with_reader,
)
from two_pass_split import SecondPassSplit

from vlm.inference.eval import set_self_distill_eval_path
from vlm.models.modeling_vlm import (
    _second_pass_sink,
    plain_reader_pass,
    second_pass_early_read,
    self_distill_early_read_layers,
)
from vlm.vlm import CONFIG_PATH, load_model

CUT = 2
FIELDS = (
    "self_distill_second_pass_text_image_cut_layers",
    "self_distill_second_pass_image_insert_layer",
)


def arm(plain, cut=CUT, insert=0):
    """P's weights with the split set on its config (the arms add no parameters)."""
    model = copy.deepcopy(plain)
    model.config.self_distill_second_pass_text_image_cut_layers = cut
    model.config.self_distill_second_pass_image_insert_layer = insert
    return model


def arm_a(plain):
    return arm(plain)


def arm_m(plain):
    return arm(plain, insert=CUT)


def rms(rows):
    return rows.square().mean(-1, keepdim=True).clamp_min(1e-12).sqrt()


@contextlib.contextmanager
def probe(model, seen, edit=None, delta=None):
    """Record every second-pass layer's input (after the arm's own hooks) in ``seen``.

    ``edit(embeds, image, sink)`` rewrites the second pass's input embeddings before
    any layer (or Arm M's record of them) sees them; ``delta`` (a zero leaf) is added
    to the non-sink image rows entering layer 2, so its gradient says whether any
    later row reads what layer 1 made of those rows.
    """

    @contextlib.contextmanager
    def scope(_model, image_block_ids):
        image = image_block_ids.ge(0)
        sink = _second_pass_sink(image)
        handles = []

        def inputs(_module, args, kwargs):
            if edit is not None:
                kwargs["inputs_embeds"] = edit(kwargs["inputs_embeds"], image, sink)
            return args, kwargs

        def pre(index):
            def hook(_module, args, kwargs):
                hidden = args[0] if args else kwargs["hidden_states"]
                if index == 1 and delta is not None:
                    rows = (image & ~sink).unsqueeze(-1)
                    hidden = hidden + delta * rows
                seen.append(hidden.detach().clone())
                if args:
                    return (hidden, *args[1:]), kwargs
                kwargs["hidden_states"] = hidden
                return args, kwargs

            return hook

        handles.append(model.model.register_forward_pre_hook(inputs, with_kwargs=True))
        for index, layer in enumerate(model.model.layers):
            handles.append(layer.register_forward_pre_hook(pre(index), with_kwargs=True))
        try:
            yield
        finally:
            for handle in handles:
                handle.remove()

    model._second_pass_intervention = scope
    try:
        yield
    finally:
        model._second_pass_intervention = None


def second_pass_inputs(model, data, edit=None):
    """Every second-pass layer's input and the final states, on the scorers' backbone."""
    set_self_distill_eval_path(model, "two_pass")
    prepared = prepare_backbone_batch(
        model, data["input_ids"], data["attention_mask"], data["labels"], media(data)
    )
    seen = []
    with torch.no_grad(), probe(model, seen, edit=edit):
        final = run_prepared_backbone(model, prepared).last_hidden_state
    return seen, final, prepared


def noise_rows(which):
    """An ``edit`` that perturbs the chosen image rows of layer 1's input."""

    def edit(hidden, image, sink):
        rows = {"rest": image & ~sink, "sink": sink}[which].unsqueeze(-1)
        torch.manual_seed(5)
        return hidden + rows * torch.randn_like(hidden)

    return edit


def hooks_left(model):
    return sum(
        len(module._forward_pre_hooks) + len(module._forward_hooks) for module in model.modules()
    )


def training_step(model, data):
    model.train()
    model.zero_grad()
    output = model(**data)
    output.loss.backward()
    grads = {name: p.grad.clone() for name, p in model.named_parameters() if p.grad is not None}
    return output.loss.detach(), grads


@pytest.mark.parametrize("make", [batch, prompt_first])
def test_the_split_off_is_p_exactly(make):
    plain = plain_two_pass()
    data = make()
    off = arm(plain, cut=0, insert=0)
    assert not any(hasattr(plain.config, field) for field in FIELDS)
    assert self_distill_early_read_layers(plain.config) == (0, 0)
    assert self_distill_early_read_layers(off.config) == (0, 0)
    before = hooks_left(plain)
    loss, grads = training_step(copy.deepcopy(plain), data)
    off_loss, off_grads = training_step(off, data)
    assert torch.equal(off_loss, loss)
    assert set(off_grads) == set(grads)
    for name, grad in grads.items():
        assert torch.equal(off_grads[name], grad), name
    plain.eval()
    off.eval()
    for path in ("single", "two_pass"):
        assert torch.equal(logits(off, data, path), logits(plain, data, path))
    first, second = generate(plain, data, "two_pass"), generate(off, data, "two_pass")
    assert torch.equal(second.sequences, first.sequences)
    for a, b in zip(first.logits, second.logits, strict=True):
        assert torch.equal(a, b)
    # Off installs nothing and leaves no record behind.
    assert hooks_left(plain) == hooks_left(off) == before
    assert getattr(off, "_self_distill_cut_record", None) is None


def test_the_sink_is_each_samples_first_image_row():
    image = torch.tensor(
        [
            [True, True, True, False, False],
            [False, False, True, True, False],  # left padding or a text prefix
            [False, False, False, False, False],  # a text-only row
        ]
    )
    sink = _second_pass_sink(image)
    assert sink.tolist() == [
        [True, False, False, False, False],
        [False, False, True, False, False],
        [False, False, False, False, False],
    ]


@pytest.mark.parametrize("make", [batch, prompt_first])
def test_a_text_reads_no_image_row_but_the_sink_below_the_cut(make):
    plain = plain_two_pass().eval()
    a = arm_a(plain).eval()
    data = make()
    seen_p, final_p, prepared = second_pass_inputs(plain, data)
    image = prepared.image_mask
    seen_a, final_a, _ = second_pass_inputs(a, data)
    text = ~image
    # Image rows read only earlier image rows, so A leaves them exactly as P has them.
    for p_rows, a_rows in zip(seen_p, seen_a, strict=True):
        assert torch.equal(a_rows[image], p_rows[image])
    assert torch.equal(final_a[image], final_p[image])
    # Text rows do change: P's text reads the image below the cut and A's does not.
    assert not torch.allclose(seen_a[CUT][text], seen_p[CUT][text])
    # Below the cut, A's text is blind to every image row but the sink...
    noisy, noisy_final, _ = second_pass_inputs(a, data, edit=noise_rows("rest"))
    for index in range(1, CUT + 1):
        assert torch.equal(noisy[index][text], seen_a[index][text]), index
    # ...and reads them from the layer after it on.
    assert not torch.allclose(noisy_final[text], final_a[text])
    # The sink stays readable below the cut.
    sunk, _, _ = second_pass_inputs(a, data, edit=noise_rows("sink"))
    first_text_after_image = (text & image.cumsum(1).gt(0)).float().argmax(1)
    rows = torch.arange(text.shape[0])
    assert not torch.allclose(
        sunk[1][rows, first_text_after_image], seen_a[1][rows, first_text_after_image]
    )


@pytest.mark.parametrize("make", [batch, prompt_first])
def test_m_inserts_the_second_pass_inputs_at_the_layer_after_the_cut(make):
    plain = plain_two_pass().eval()
    a, m = arm_a(plain).eval(), arm_m(plain).eval()
    data = make()
    seen_a, _, prepared = second_pass_inputs(a, data)
    image = prepared.image_mask
    seen_m, final_m, _ = second_pass_inputs(m, data)
    replace = image & ~_second_pass_sink(image)
    keep = ~replace
    # Below the insertion M is A, and every row M does not replace enters it as in A.
    for index in range(CUT):
        assert torch.equal(seen_m[index], seen_a[index]), index
    assert torch.equal(seen_m[CUT][keep], seen_a[CUT][keep])
    # The replaced rows enter layer CUT + 1 as their second-pass inputs (layer 1's input),
    # rescaled to the RMS of the rows they replace (A's rows there).
    source, target = seen_m[0][replace].float(), seen_a[CUT][replace].float()
    expected = (source * (rms(target) / rms(source))).to(seen_m[CUT].dtype)
    torch.testing.assert_close(seen_m[CUT][replace], expected, atol=1e-6, rtol=1e-6)
    assert not torch.allclose(seen_m[CUT][replace], seen_a[CUT][replace])
    # Perturbing those rows' second-pass inputs moves what M's text reads from the
    # layer after the cut on, through the inserted rows.
    noisy, noisy_final, _ = second_pass_inputs(m, data, edit=noise_rows("rest"))
    for index in range(1, CUT + 1):
        assert torch.equal(noisy[index][~image], seen_m[index][~image]), index
    assert not torch.allclose(noisy_final[~image], final_m[~image])


@pytest.mark.parametrize(("make_arm", "reads"), [(arm_a, True), (arm_m, False)])
def test_only_m_cuts_the_lower_layers_out_of_the_image_rows(make_arm, reads):
    # A zero added to the non-sink image rows entering layer 2 gets gradient only if a
    # later row reads what layer 1 made of them: in A text does from layer CUT + 1 on,
    # in M nothing does (the rows are replaced, their scale is detached).
    model = make_arm(plain_two_pass()).eval()
    set_self_distill_eval_path(model, "two_pass")
    data = batch()
    hidden = model.config.hidden_size
    delta = torch.zeros(hidden, requires_grad=True)
    with probe(model, [], delta=delta):
        model(**data).loss.backward()
    assert delta.grad is not None
    assert bool(delta.grad.abs().sum() > 0) is reads


@pytest.mark.parametrize("make_arm", [arm_a, arm_m])
def test_the_single_pass_is_untouched(make_arm):
    plain = plain_two_pass().eval()
    model = make_arm(plain).eval()
    data = prompt_first()
    assert torch.equal(logits(model, data, "single"), logits(plain, data, "single"))
    assert not torch.allclose(logits(model, data, "two_pass"), logits(plain, data, "two_pass"))


@pytest.mark.parametrize("make_arm", [arm_a, arm_m])
def test_training_runs_the_split_and_matches_the_evaluation_route(make_arm):
    model = make_arm(plain_two_pass())
    data = batch()
    loss, grads = training_step(model, data)
    parts = model._last_ce_components
    two = float(parts["caption_two_pass_ce_sum"]) / float(parts["caption_valid_tokens"])
    assert float(loss) == pytest.approx(two, rel=1e-6)
    # The training forward runs the split: P's loss on the same weights differs.
    plain_loss, _ = training_step(plain_two_pass(), data)
    assert not torch.isclose(loss, plain_loss)
    # The reference: the evaluation route's two-pass caption CE, by full logits.
    model.zero_grad()
    model.eval()
    set_self_distill_eval_path(model, "two_pass")
    reference = model(**data).loss
    assert float(reference) == pytest.approx(two, rel=1e-5)
    reference.backward()
    expected = {name: p.grad for name, p in model.named_parameters() if p.grad is not None}
    assert set(grads) == set(expected)
    for name, grad in expected.items():
        torch.testing.assert_close(grads[name], grad, atol=2e-5, rtol=2e-3, msg=name)


@pytest.mark.parametrize("make_arm", [arm_a, arm_m])
def test_scorers_and_forward_agree_with_or_without_a_mask(make_arm):
    model = make_arm(plain_two_pass()).eval()
    data = prompt_first()
    seen, hidden, prepared = second_pass_inputs(model, data)
    direct = logits(model, data, "two_pass")
    torch.testing.assert_close(model.lm_head(hidden), direct, atol=1e-5, rtol=1e-5)
    # Given no mask (SDPA would run causal), the cut builds the causal mask itself.
    with torch.no_grad(), plain_reader_pass(model, prepared.image_block_ids):
        unmasked = model.model(
            inputs_embeds=seen[0], attention_mask=None, use_cache=False
        ).last_hidden_state
    torch.testing.assert_close(unmasked, hidden, atol=1e-5, rtol=1e-5)


@pytest.mark.parametrize("make", [batch, prompt_first])
@pytest.mark.parametrize("make_arm", [arm_a, arm_m])
def test_cached_two_pass_generation_keeps_the_cut(make_arm, make):
    plain = plain_two_pass().eval()
    model = make_arm(plain).eval()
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
    # The prompt's last row (the last image row) predicts the first new token; every
    # decode step must read the cache as the uncached forward reads the full sequence.
    start = prompt - 1 + data["images"][0].shape[0] - 1
    for step, step_logits in enumerate(out.logits):
        torch.testing.assert_close(step_logits, forced[:, start + step], atol=2e-5, rtol=2e-4)
    uncached = generate(model, data, "two_pass", use_cache=False)
    torch.testing.assert_close(uncached.sequences, out.sequences)
    # The prompt's cut record does not outlive the call.
    assert getattr(model, "_self_distill_cut_record", None) is None
    # And the split is what the decode steps run: P's logits differ.
    assert not torch.allclose(generate(plain, data, "two_pass").logits[-1], out.logits[-1])


@pytest.mark.parametrize("make_arm", [arm_a, arm_m])
def test_the_split_checkpoint_reloads_exactly(make_arm, tmp_path):
    model = make_arm(plain_two_pass()).eval()
    model.save_pretrained(tmp_path)
    restored = (
        type(model)
        .from_pretrained(tmp_path, attn_implementation=model.config._attn_implementation)
        .eval()
    )
    assert self_distill_early_read_layers(restored.config) == self_distill_early_read_layers(
        model.config
    )
    data = prompt_first()
    for path in ("single", "two_pass"):
        assert torch.equal(logits(restored, data, path), logits(model, data, path))
    first, second = generate(model, data, "two_pass"), generate(restored, data, "two_pass")
    assert torch.equal(second.sequences, first.sequences)


def test_runtime_checks_refuse_a_split_the_model_cannot_run():
    plain = plain_two_pass().eval()
    image = torch.zeros(1, 3, dtype=torch.long)
    for cut, insert, message in (
        (LAYERS, 0, "must lie inside"),
        (CUT, CUT - 1, "needs the cut"),
        (0, CUT, "must lie inside"),
    ):
        model = arm(plain, cut=cut, insert=insert)
        with pytest.raises(ValueError, match=message), second_pass_early_read(model, image):
            pass
    reader = arm(with_reader(plain_two_pass()))
    with pytest.raises(ValueError, match="does not stack"), plain_reader_pass(reader, image):
        pass
    with pytest.raises(ValueError, match="already runs an early-read split"):
        SecondPassSplit(arm_a(plain), "a")


@pytest.mark.parametrize(
    "config", ["exp-campaign-n-twopass-cut14", "exp-campaign-n-twopass-insert14"]
)
def test_arm_configs_pass_load_time_validation(config, monkeypatch):
    with initialize_config_dir(version_base=None, config_dir=str(CONFIG_PATH)):
        cfg = compose(config_name=config)
    assert cfg.model.self_distill.second_pass_text_image_cut_layers == 14
    assert cfg.model.self_distill.second_pass_image_insert_layer == (
        14 if "insert" in config else 0
    )
    assert not cfg.model.self_distill.single_pass_ce and cfg.model.self_distill.kl_weight == 0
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
            ["model.self_distill.second_pass_image_insert_layer=14"],
            "needs second_pass_text_image_cut_layers",
        ),
        (
            "exp-campaign-n-twopass-insert14",
            ["model.self_distill.second_pass_text_image_cut_layers=10"],
            "needs second_pass_text_image_cut_layers",
        ),
        (
            "exp-campaign-n-twopass-cut14",
            ["model.self_distill.second_pass_image_reader=true"],
            "cannot stack with second_pass_image_reader",
        ),
        (
            "exp-campaign-n-twopass",
            ["model.self_distill.second_pass_text_image_cut_layers=-1"],
            "must be >= 0",
        ),
        (
            "exp-campaign-n-dist",
            ["model.self_distill.second_pass_text_image_cut_layers=14"],
            "require enabled=true",
        ),
    ],
)
def test_invalid_split_options_are_rejected(config, overrides, message):
    with initialize_config_dir(version_base=None, config_dir=str(CONFIG_PATH)):
        cfg = compose(config_name=config, overrides=overrides)
    with pytest.raises(ValueError, match=message):
        load_model(cfg.model, cfg.trainer)
