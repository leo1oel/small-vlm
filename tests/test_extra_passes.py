"""Extra passes before the two-pass path's reading pass (devtools/extra_passes.py).

Each schedule must equal composing the committed pieces by hand: an e step is pass 1 (the
single path) with its image rows replaced by the previous rows rescaled to the stem RMS, a
t step is the committed splice and reading pass on the previous rows, and the last step's
image rows (through a ridge map, if given) go to the committed splice and reading pass.
Unset, nothing is installed and the scorers run the committed path.
"""

from dataclasses import replace

import pytest
import torch
from attention_bridge_common import prepare_backbone_batch, run_prepared_backbone
from extra_passes import ExtraPasses, install_from_args, load_maps, parse_condition, rms
from inference_cost import analytic_flops
from test_caption_structure import inputs
from test_route_selfdistill import own_teacher, self_distilled
from two_pass_split import SecondPassSplit

from vlm.inference.eval import set_self_distill_eval_path
from vlm.models.modeling_vlm import plain_reader_pass, self_distill_two_pass_embeds

IMAGE_ROWS = 4  # inputs(): one image of 4 rows at positions 0..3, then 6 text rows
ARMS = ["self_distill", "own_teacher"]
SCHEDULES = ["e", "t", "ee", "tt", "et", "te"]


def arm(name):
    model = own_teacher()[1] if name == "own_teacher" else self_distilled()
    model.eval()
    set_self_distill_eval_path(model, "two_pass")
    return model


def batch_for(model, data):
    media = {"images": data["images"], "image_position_ids": data["image_position_ids"]}
    return prepare_backbone_batch(
        model, data["input_ids"], data["attention_mask"], data["labels"], media
    )


def hidden(model, data, schedule=None, **kwargs):
    """Reading-pass last_hidden_state by the COCO scorer's route (run_prepared_backbone)."""
    probe = None if schedule is None else ExtraPasses(model, schedule, **kwargs).install()
    try:
        with torch.no_grad():
            return run_prepared_backbone(model, batch_for(model, data)).last_hidden_state
    finally:
        if probe is not None:
            probe.remove()


def logits(model, data, schedule=None, **kwargs):
    """Logits by the ReCap scorer's route (the model forward)."""
    probe = None if schedule is None else ExtraPasses(model, schedule, **kwargs).install()
    try:
        with torch.no_grad():
            return model(**data).logits
    finally:
        if probe is not None:
            probe.remove()


def pass_one(model, batch, image_rows=None):
    """The single path on ``batch``, its image-row inputs replaced by ``image_rows``."""
    if image_rows is not None:
        rows = batch.image_block_ids.ge(0)
        embeds = batch.inputs_embeds.masked_scatter(rows.unsqueeze(-1), image_rows)
        batch = replace(batch, inputs_embeds=embeds)
    set_self_distill_eval_path(model, "single")
    try:
        with torch.no_grad():
            return run_prepared_backbone(model, batch).last_hidden_state
    finally:
        set_self_distill_eval_path(model, "two_pass")


def reading(model, batch, previous):
    """The committed splice of ``previous``'s image rows and the reading pass on them."""
    embeds = self_distill_two_pass_embeds(
        batch.inputs_embeds,
        previous,
        batch.image_block_ids,
        getattr(model.model, "self_distill_teacher", None),
    )
    with torch.no_grad(), plain_reader_pass(model, batch.image_block_ids):
        return model.model(
            inputs_embeds=embeds, attention_mask=batch.attention_mask, use_cache=False
        ).last_hidden_state


def by_hand(model, data, schedule, ridge=None):
    """The schedule composed from the committed pieces, then the committed reading."""
    batch = batch_for(model, data)
    rows = batch.image_block_ids.ge(0)
    first = current = pass_one(model, batch)
    for step in schedule:
        if step == "e":
            stem, mature = batch.inputs_embeds[rows], current[rows]
            current = pass_one(model, batch, mature * (rms(stem) / rms(mature)))
        else:
            current = reading(model, batch, current)
    if ridge is not None:
        current = first.masked_scatter(rows.unsqueeze(-1), current[rows] @ ridge[:-1] + ridge[-1])
    return reading(model, batch, current)


@pytest.mark.parametrize("name", ARMS)
def test_unset_is_the_committed_path_and_the_hand_composition_matches_it(name):
    model, data = arm(name), inputs()
    committed = hidden(model, data)
    assert install_from_args(model, None, None) is None
    assert getattr(model, "_second_pass_intervention", None) is None
    torch.testing.assert_close(by_hand(model, data, ""), committed)
    torch.testing.assert_close(hidden(model, data), committed, atol=0, rtol=0)


@pytest.mark.parametrize("name", ARMS)
@pytest.mark.parametrize("schedule", SCHEDULES)
def test_each_schedule_is_its_steps_composed_by_hand(name, schedule):
    model, data = arm(name), inputs()
    committed = hidden(model, data)
    got = hidden(model, data, schedule)
    torch.testing.assert_close(got, by_hand(model, data, schedule))
    assert not torch.allclose(got, committed, atol=1e-4)
    # Installing and removing the passes leaves the committed path as it was.
    torch.testing.assert_close(hidden(model, data), committed, atol=0, rtol=0)
    assert getattr(model, "_second_pass_intervention", None) is None


@pytest.mark.parametrize("schedule", ["e", "t", "et"])
def test_the_model_forward_route_runs_the_same_schedule(schedule):
    model, data = arm("own_teacher"), inputs()
    via_backbone = model.lm_head(hidden(model, data, schedule))
    torch.testing.assert_close(logits(model, data, schedule), via_backbone, atol=1e-5, rtol=1e-4)
    assert not torch.allclose(via_backbone, logits(model, data), atol=1e-4)


def test_one_t_step_reads_the_committed_reading_pass_image_rows():
    """Image rows come first and attend causally, so they never see text: a t step's rows
    are the committed reading pass's own final image rows; the recorder sees them and
    pass 1's rows."""
    model, data = arm("own_teacher"), inputs()
    committed = hidden(model, data)
    batch = batch_for(model, data)
    seen = []
    hidden(model, data, "t", recorder=lambda source, target: seen.append((source, target)))
    ((source, target),) = seen
    torch.testing.assert_close(source, committed[0, :IMAGE_ROWS].float())
    torch.testing.assert_close(target, pass_one(model, batch)[0, :IMAGE_ROWS].float())


@pytest.mark.parametrize("schedule", ["e", "t"])
def test_ridge_maps_apply_to_the_last_step_rows(schedule, tmp_path):
    model, data = arm("own_teacher"), inputs()
    width = int(model.config.hidden_size)
    identity = torch.cat([torch.eye(width), torch.zeros(1, width)])
    torch.save({"schedule": schedule, "ridge": identity}, tmp_path / "identity.pt")
    maps = load_maps(tmp_path / "identity.pt", torch.device("cpu"))
    torch.testing.assert_close(
        hidden(model, data, schedule, maps=maps), hidden(model, data, schedule)
    )
    ridge = 0.5 * identity + 0.05 * torch.randn(width + 1, width)
    torch.save({"schedule": schedule, "ridge": ridge}, tmp_path / "ridge.pt")
    maps = load_maps(tmp_path / "ridge.pt", torch.device("cpu"))
    torch.testing.assert_close(
        hidden(model, data, schedule, maps=maps), by_hand(model, data, schedule, ridge)
    )
    probe = install_from_args(model, f"{schedule}-ridge", tmp_path / "ridge.pt")
    try:
        assert probe.describe() == {"schedule": schedule, "passes": 3, "map": "ridge"}
    finally:
        probe.remove()


def test_passes_without_image_rows_are_left_plain():
    model = arm("own_teacher")
    ids = torch.tensor([[10, 11, 4, 20, 21]])
    with torch.no_grad():
        plain = model(input_ids=ids, use_cache=False).logits
    probe = ExtraPasses(model, "et").install()
    try:
        with torch.no_grad():
            got = model(input_ids=ids, use_cache=False).logits
    finally:
        probe.remove()
    torch.testing.assert_close(got, plain, atol=0, rtol=0)
    assert probe.passes_run == 0 and probe.readings == 0


def test_analytic_flops_add_one_encoding_or_reading_per_step():
    model = arm("own_teacher")
    committed = analytic_flops(model, 9, "two_pass")
    got = analytic_flops(model, 9, "two_pass", "et")
    assert {k: got[k] for k in committed if k != "total"} == {
        k: v for k, v in committed.items() if k != "total"
    }
    encode, read = got["extra_passes"]["per_step"]
    assert encode == committed["encode"]
    assert read > committed["read"]  # the reading's FLOPs plus the teacher connector's
    assert got["total"] == committed["total"] + encode + read


def test_refusals(tmp_path):
    model = arm("own_teacher")
    for bad in ("", "x", "e-map", "e-ridge-ridge", "E"):
        with pytest.raises(ValueError):
            parse_condition(bad)
    assert parse_condition("tt-ridge") == ("tt", "ridge")
    with pytest.raises(ValueError, match="string of e and t"):
        ExtraPasses(model, "et ")
    torch.save({"schedule": "e", "ridge": torch.zeros(1)}, tmp_path / "e.pt")
    with pytest.raises(ValueError, match="fitted for schedule"):
        ExtraPasses(model, "t", maps=load_maps(tmp_path / "e.pt", torch.device("cpu")))
    with pytest.raises(ValueError, match="exactly for -ridge"):
        install_from_args(model, "e-ridge", None)
    with pytest.raises(ValueError, match="exactly for -ridge"):
        install_from_args(model, "e", tmp_path / "e.pt")
    split = SecondPassSplit(model, "a", boundary=2).install()
    with pytest.raises(RuntimeError, match="already installed"):
        ExtraPasses(model, "e").install()
    split.remove()
    set_self_distill_eval_path(model, "single")
    with pytest.raises(ValueError, match="two_pass"):
        install_from_args(model, "e", None)
    with pytest.raises(ValueError, match="self-distilled"):
        ExtraPasses(self_distilled(self_distill=False), "e")


def pass_one_at_depth(model, batch, depth):
    """Pass 1's rows at ``depth`` (layer output, 0 = stem) through the final norm."""
    if depth == 0:
        return model.model.norm(batch.inputs_embeds)
    kept = []

    def keep(_module, _args, output):
        kept.append(output[0] if isinstance(output, tuple) else output)

    handle = model.model.layers[depth - 1].register_forward_hook(keep)
    try:
        pass_one(model, batch)
    finally:
        handle.remove()
    (output,) = kept
    return model.model.norm(output)


@pytest.mark.parametrize("name", ARMS)
def test_depth_schedules_read_pass_one_rows_at_that_depth(name):
    model, data = arm(name), inputs()
    batch = batch_for(model, data)
    committed = hidden(model, data)
    depth = len(model.model.layers)
    torch.testing.assert_close(hidden(model, data, f"d{depth}"), committed, atol=0, rtol=0)
    for k in range(depth):
        got = hidden(model, data, f"d{k}")
        expected = reading(model, batch, pass_one_at_depth(model, batch, k))
        torch.testing.assert_close(got, expected)
        assert not torch.allclose(got, committed, atol=1e-4)
    torch.testing.assert_close(hidden(model, data), committed, atol=0, rtol=0)
    assert getattr(model, "_second_pass_intervention", None) is None


def test_depth_schedule_runs_on_the_model_forward_route_with_maps(tmp_path):
    model, data = arm("own_teacher"), inputs()
    batch = batch_for(model, data)
    rows = batch.image_block_ids.ge(0)
    width = int(model.config.hidden_size)
    ridge = 0.5 * torch.cat([torch.eye(width), torch.zeros(1, width)])
    ridge += 0.05 * torch.randn(width + 1, width)
    torch.save({"schedule": "d1", "ridge": ridge}, tmp_path / "d1.pt")
    probe = install_from_args(model, "d1-ridge", tmp_path / "d1.pt")
    try:
        assert probe.describe() == {
            "schedule": "d1",
            "passes": 2,
            "map": "ridge",
            "pass1_depth": 1,
        }
        with torch.no_grad():
            got = model(**data).logits
    finally:
        probe.remove()
    source = pass_one_at_depth(model, batch, 1)
    mapped = pass_one(model, batch).masked_scatter(
        rows.unsqueeze(-1), source[rows] @ ridge[:-1] + ridge[-1]
    )
    expected = model.lm_head(reading(model, batch, mapped))
    torch.testing.assert_close(got, expected, atol=1e-5, rtol=1e-4)
    seen = []
    hidden(model, data, "d1", recorder=lambda s, t: seen.append((s, t)))
    ((source_rows, target_rows),) = seen
    torch.testing.assert_close(source_rows, source[rows].float())
    torch.testing.assert_close(target_rows, pass_one(model, batch)[rows].float())


def test_depth_refusals():
    model = arm("own_teacher")
    depth = len(model.model.layers)
    assert parse_condition("d14-ridge") == ("d14", "ridge")
    for bad in ("d", "d-1", "d01", "d1e", "de"):
        with pytest.raises(ValueError):
            parse_condition(bad)
    with pytest.raises(ValueError, match="exceeds"):
        ExtraPasses(model, f"d{depth + 1}")
