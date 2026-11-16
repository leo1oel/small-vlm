"""E1's prefix/suffix read cut (devtools/read_cut.py).

The cut must remove text-query -> image-key attention edges over its layer set and
nothing else: image rows keep the attention the checkpoint gives them, both endpoints
have two spellings that agree, the off path is the committed one bit for bit, and on a
two-pass checkpoint the cut lands in the reading pass with the encoding pass intact.
"""

import pytest
import torch
from attention_bridge_common import prepare_backbone_batch, run_prepared_backbone
from read_cut import ReadCut, install_from_args, parse_cut
from test_caption_structure import inputs, tiny_model
from test_route_selfdistill import native, self_distilled

from vlm.inference.eval import set_self_distill_eval_path

LAYERS = 4


def tower(**overrides):
    """X-dist's structure: image rows from outside, no per-layer cross-modal mask."""
    return tiny_model(
        cross_modal_mask_mode="none",
        attn_implementation="sdpa",
        source_routed_attention_mode="none",
        num_hidden_layers=LAYERS,
        layer_types=["full_attention"] * LAYERS,
        vision_distill_transplant_num_layers=LAYERS,
        cross_modal_mask_window=[1, LAYERS],
        **overrides,
    )


def batch_for(model, data):
    return prepare_backbone_batch(
        model,
        data["input_ids"],
        data["attention_mask"],
        data["labels"],
        {"images": data["images"], "image_position_ids": data["image_position_ids"]},
    )


def hidden(model, data, spec=None):
    """last_hidden_state by the scorers' route, with the cut armed or not."""
    cut = install_from_args(model, spec)
    try:
        with torch.no_grad():
            return run_prepared_backbone(model, batch_for(model, data)).last_hidden_state
    finally:
        if cut is not None:
            cut.remove()


def test_parse_cut_names_the_layer_sets_and_both_endpoints():
    assert parse_cut("none", 28) == ()
    assert parse_cut("prefix:0", 28) == ()
    assert parse_cut("suffix:28", 28) == ()
    assert parse_cut("prefix:14", 28) == tuple(range(14))
    assert parse_cut("suffix:14", 28) == tuple(range(14, 28))
    assert parse_cut("prefix:28", 28) == parse_cut("suffix:0", 28) == tuple(range(28))


@pytest.mark.parametrize("spec", ["", "middle:4", "prefix", "prefix:x", "prefix:29", "suffix:-1"])
def test_parse_cut_rejects_what_it_cannot_mean(spec):
    with pytest.raises(ValueError):
        parse_cut(spec, 28)


def test_off_path_installs_nothing():
    model = native().eval()
    assert install_from_args(model, None) is None
    assert install_from_args(model, "none") is None
    assert getattr(model, "_read_cut", None) is None


@pytest.mark.parametrize("build", [native, tower])
def test_endpoints_agree_and_the_committed_path_is_unchanged(build):
    model = build().eval()
    data = inputs()
    plain = hidden(model, data)
    for spec in ("none", "prefix:0", f"suffix:{LAYERS}"):
        torch.testing.assert_close(hidden(model, data, spec), plain, rtol=0, atol=0)
    full = hidden(model, data, f"prefix:{LAYERS}")
    torch.testing.assert_close(hidden(model, data, "suffix:0"), full, rtol=0, atol=0)
    assert not torch.equal(full, plain)


@pytest.mark.parametrize("build", [native, tower])
def test_cut_leaves_the_image_rows_alone(build):
    """Only text queries lose edges, so every image row's output is untouched."""
    model = build().eval()
    data = inputs()
    image = batch_for(model, data).image_mask
    plain = hidden(model, data)[image]
    for spec in ("prefix:2", "suffix:2", f"prefix:{LAYERS}"):
        torch.testing.assert_close(hidden(model, data, spec)[image], plain, rtol=0, atol=0)


@pytest.mark.parametrize("build", [native, tower])
def test_full_cut_makes_text_rows_independent_of_the_image(build):
    """E6's invariance: with every text -> image edge gone, changing the image rows'
    values cannot reach a text row that does not sit next to one."""
    model = build().eval()
    data = inputs()
    batch = batch_for(model, data)
    image = batch.image_mask
    cut = ReadCut(model, f"prefix:{LAYERS}").install()
    try:
        with torch.no_grad():
            before = run_prepared_backbone(model, batch).last_hidden_state
            changed = batch.inputs_embeds.clone()
            changed[image] = -changed[image] + 0.125
            after = run_prepared_backbone(
                model, type(batch)(**{**vars(batch), "inputs_embeds": changed})
            ).last_hidden_state
    finally:
        cut.remove()
    # The first row after the image block is predicted by the last image row, which no
    # cut here touches; every later text row must be identical.
    text = (~image[0]).nonzero().flatten()
    torch.testing.assert_close(after[0, text[1:]], before[0, text[1:]], rtol=1e-4, atol=1e-4)


def test_two_pass_cut_lands_on_the_reading_pass():
    model = self_distilled().eval()
    set_self_distill_eval_path(model, "two_pass")
    data = inputs()
    assert ReadCut(model, "prefix:2").describe()["pass"] == "reading"
    plain = hidden(model, data)
    for spec in ("none", "prefix:0", f"suffix:{LAYERS}"):
        torch.testing.assert_close(hidden(model, data, spec), plain, rtol=0, atol=0)
    assert not torch.equal(hidden(model, data, "prefix:2"), plain)
    torch.testing.assert_close(
        hidden(model, data, f"prefix:{LAYERS}"), hidden(model, data, "suffix:0"), rtol=0, atol=0
    )


def test_two_pass_cut_leaves_the_encoding_pass_alone():
    """The reading-pass cut must not reach pass 1: its image rows are what pass 2 reads,
    so a cut that touched them would change what is being read, not how it is read."""
    model = self_distilled().eval()
    data = inputs()
    set_self_distill_eval_path(model, "single")
    encoding = hidden(model, data)
    set_self_distill_eval_path(model, "two_pass")
    batch = batch_for(model, data)
    cut = ReadCut(model, f"prefix:{LAYERS}").install()
    try:
        with torch.no_grad():
            run_prepared_backbone(model, batch)
    finally:
        cut.remove()
    set_self_distill_eval_path(model, "single")
    torch.testing.assert_close(hidden(model, data), encoding, rtol=0, atol=0)


def test_a_second_cut_cannot_be_installed_on_top():
    model = native().eval()
    cut = ReadCut(model, "prefix:2").install()
    try:
        with pytest.raises(RuntimeError):
            ReadCut(model, "suffix:2").install()
    finally:
        cut.remove()
    assert getattr(model, "_read_cut", None) is None
