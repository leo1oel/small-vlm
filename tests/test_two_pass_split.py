"""C1's second-pass conditions of the two-pass path (devtools/two_pass_split.py).

Each condition must change only the second pass, and only in the way it names: a cut
removes text-query -> image-key edges below the boundary (the sink kept or not) and
leaves image rows untouched; b0 / b0.5 / b1 replace the non-sink image rows entering
layer b by the mapped first-pass rows; c gives the second pass's image rows the single
pass's handling. "full" and the default (nothing installed) are the committed path.
"""

from dataclasses import replace

import pytest
import torch
from attention_bridge_common import prepare_backbone_batch, run_prepared_backbone
from test_caption_structure import inputs
from test_route_selfdistill import own_teacher, self_distilled
from two_pass_split import SINK, SPLITS, SecondPassSplit, insert_rows, install_from_args, load_maps

from vlm.inference.eval import set_self_distill_eval_path
from vlm.models import xmodal_mask
from vlm.models.modeling_vlm import self_distill_two_pass_embeds

B = 2  # boundary in the 4-layer test stack
IMAGE_ROWS = 4  # inputs(): one image of 4 rows at positions 0..3, then 6 text rows


def arm(name):
    model = own_teacher()[1] if name == "own_teacher" else self_distilled()
    model.eval()
    set_self_distill_eval_path(model, "two_pass")
    return model


def batch_for(model, data):
    return prepare_backbone_batch(
        model,
        data["input_ids"],
        data["attention_mask"],
        data["labels"],
        {
            "images": data["images"],
            "image_position_ids": data["image_position_ids"],
        },
    )


def hidden(model, data, split=None, **kwargs):
    """Second-pass last_hidden_state by the COCO scorer's route (run_prepared_backbone)."""
    probe = None if split is None else SecondPassSplit(model, split, boundary=B, **kwargs).install()
    try:
        with torch.no_grad():
            return run_prepared_backbone(model, batch_for(model, data)).last_hidden_state
    finally:
        if probe is not None:
            probe.remove()


def logits(model, data, split=None, **kwargs):
    """Logits by the ReCap scorer's route (the model forward, SDPA causal by default)."""
    probe = None if split is None else SecondPassSplit(model, split, boundary=B, **kwargs).install()
    try:
        with torch.no_grad():
            return model(**data).logits
    finally:
        if probe is not None:
            probe.remove()


@pytest.fixture
def masks(monkeypatch):
    """Every attention call's (layer, mask) as SDPA receives it."""
    calls = []
    original = xmodal_mask.sdpa_attention_forward

    def spy(module, query, key, value, attention_mask, **kwargs):
        calls.append((module.layer_idx, attention_mask))
        return original(module, query, key, value, attention_mask, **kwargs)

    monkeypatch.setattr(xmodal_mask, "sdpa_attention_forward", spy)
    return calls


def second_pass_masks(calls, model):
    """The last pass's per-layer masks as [L, L] bools (None: SDPA causal)."""
    depth = len(model.model.layers)
    out = {}
    for layer, mask in calls[-depth:]:
        if mask is None:
            out[layer] = None
            continue
        if mask.dtype != torch.bool:
            mask = mask > torch.finfo(mask.dtype).min / 2
        out[layer] = mask[0, 0]
    return out


def causal(length):
    return torch.ones(length, length, dtype=torch.bool).tril()


@pytest.mark.parametrize("name", ["self_distill", "own_teacher"])
def test_full_and_unset_are_the_committed_path(name):
    model, data = arm(name), inputs()
    committed = hidden(model, data)
    torch.testing.assert_close(hidden(model, data, "full"), committed, atol=0, rtol=0)
    torch.testing.assert_close(logits(model, data, "full"), logits(model, data), atol=0, rtol=0)
    assert getattr(model, "_second_pass_intervention", None) is None
    assert install_from_args(model, None, B, None) is None
    assert getattr(model, "_second_pass_intervention", None) is None


@pytest.mark.parametrize("split", ["a", "a-sink-cut", "cut-all", "cut-all-sink-cut"])
def test_cuts_remove_only_text_to_image_edges_in_their_layers(split, masks):
    model, data = arm("own_teacher"), inputs()
    full = hidden(model, data)
    cut = hidden(model, data, split)
    got = second_pass_masks(masks, model)
    length = full.shape[1]
    text = torch.arange(length) >= IMAGE_ROWS
    image = ~text
    layers = range(B) if split.startswith("a") else range(len(model.model.layers))
    keep_sink = not split.endswith("sink-cut")
    for layer, mask in got.items():
        if layer not in layers:
            assert mask is None or torch.equal(mask, causal(length))
            continue
        expected = causal(length) & ~(text[:, None] & image[None, :])
        if keep_sink:
            expected[text, SINK] = True
        assert torch.equal(mask, expected), layer
    # Image rows never read text, so an edges-only cut leaves them bit-identical.
    torch.testing.assert_close(cut[:, :IMAGE_ROWS], full[:, :IMAGE_ROWS], atol=0, rtol=0)
    assert not torch.allclose(cut[:, IMAGE_ROWS:], full[:, IMAGE_ROWS:])


@pytest.mark.parametrize("split", ["a", "b1", "cut-all-sink-cut", "c"])
def test_the_model_forward_route_runs_the_same_condition(split, tmp_path):
    """The ReCap scorer's forward lets SDPA run causal (no mask): the cut must still hold."""
    model, data = arm("own_teacher"), inputs()
    kwargs = {}
    if split == "b1":
        kwargs["maps"] = load_maps(write_maps(tmp_path, model), torch.device("cpu"))
    via_backbone = model.lm_head(hidden(model, data, split, **kwargs))
    torch.testing.assert_close(
        logits(model, data, split, **kwargs), via_backbone, atol=1e-5, rtol=1e-4
    )
    assert not torch.allclose(via_backbone, logits(model, data), atol=1e-4)


def test_full_cut_without_the_sink_leaves_text_blind_to_the_image():
    model, data = arm("own_teacher"), inputs()
    other = {**data, "images": [torch.randn(4, 48)]}
    blind = hidden(model, data, "cut-all-sink-cut")
    blind_other = hidden(model, other, "cut-all-sink-cut")
    torch.testing.assert_close(
        blind[:, IMAGE_ROWS:], blind_other[:, IMAGE_ROWS:], atol=1e-6, rtol=0
    )
    # With the sink kept, the first image row still reaches the text.
    kept = hidden(model, data, "cut-all")
    kept_other = hidden(model, other, "cut-all")
    assert not torch.allclose(kept[:, IMAGE_ROWS:], kept_other[:, IMAGE_ROWS:])


def write_maps(tmp_path, model, identity=False):
    dim = model.config.hidden_size
    generator = torch.Generator().manual_seed(3)
    if identity:
        zero, one = torch.zeros(dim), torch.ones(dim)
        standardize = dict(source_mean=zero, source_std=one, target_mean=zero, target_std=one)
        ridge = torch.cat([torch.eye(dim), torch.zeros(1, dim)])
    else:
        standardize = dict(
            source_mean=torch.randn(dim, generator=generator),
            source_std=torch.rand(dim, generator=generator) + 0.5,
            target_mean=torch.randn(dim, generator=generator),
            target_std=torch.rand(dim, generator=generator) + 0.5,
        )
        ridge = 0.1 * torch.randn(dim + 1, dim, generator=generator)
    path = tmp_path / ("identity.pt" if identity else "maps.pt")
    torch.save({"boundary": B, "standardize": standardize, "ridge": ridge}, path)
    return path


class Entering:
    """The hidden state entering layer b's first norm on the last pass (after insertion)."""

    def __init__(self, model):
        self.value = None
        self.handle = model.model.layers[B].input_layernorm.register_forward_pre_hook(self)

    def __call__(self, _module, args):
        self.value = args[0].detach().clone()


@pytest.mark.parametrize("name", ["self_distill", "own_teacher"])
@pytest.mark.parametrize("split", ["b0", "b0.5", "b1"])
def test_b_replaces_non_sink_image_rows_at_the_boundary(name, split, tmp_path):
    model, data = arm(name), inputs()
    maps = load_maps(write_maps(tmp_path, model), torch.device("cpu"))
    # The first pass's final-norm rows, from the single path itself.
    set_self_distill_eval_path(model, "single")
    single = hidden(model, data)
    set_self_distill_eval_path(model, "two_pass")
    entering = Entering(model)
    seen = []
    a_rows = hidden(model, data, "a", recorder=lambda s, t: seen.append((s, t)))
    a_entering = entering.value
    b_rows = hidden(model, data, split, maps=maps)
    b_entering = entering.value
    entering.handle.remove()
    ((source, target),) = seen
    torch.testing.assert_close(source, single[0, 1:IMAGE_ROWS].float(), atol=0, rtol=0)
    torch.testing.assert_close(target, a_entering[0, 1:IMAGE_ROWS].float(), atol=0, rtol=0)
    kind = SPLITS[split].insert
    inserted = insert_rows(kind, source, target, maps).to(b_entering.dtype)
    torch.testing.assert_close(b_entering[0, 1:IMAGE_ROWS], inserted, atol=0, rtol=0)
    # The sink row and every text row enter layer b as in A.
    torch.testing.assert_close(b_entering[0, SINK], a_entering[0, SINK], atol=0, rtol=0)
    torch.testing.assert_close(
        b_entering[0, IMAGE_ROWS:], a_entering[0, IMAGE_ROWS:], atol=0, rtol=0
    )
    # Below the boundary B is A: the final rows differ only through the insertion.
    assert not torch.allclose(b_rows[:, IMAGE_ROWS:], a_rows[:, IMAGE_ROWS:])
    if kind == "scaled":
        torch.testing.assert_close(
            inserted.float().square().mean(-1), target.square().mean(-1), atol=1e-5, rtol=1e-4
        )


@pytest.mark.parametrize("split", ["b0.5", "b1"])
def test_identity_maps_insert_the_first_pass_rows_unchanged(split, tmp_path):
    model, data = arm("own_teacher"), inputs()
    maps = load_maps(write_maps(tmp_path, model, identity=True), torch.device("cpu"))
    seen = []
    entering = Entering(model)
    hidden(model, data, split, maps=maps, recorder=lambda s, t: seen.append(s))
    entering.handle.remove()
    torch.testing.assert_close(
        entering.value[0, 1:IMAGE_ROWS].float(), seen[0].to(entering.value.dtype).float()
    )


def test_c_is_the_single_pass_run_on_the_spliced_rows():
    """Without teacher norms, c's second pass is exactly the single pass (visual Q/K/V/O,
    bidirectional image rows, 2D image RoPE, the image_encoder mask) on the two-pass
    inputs; c-1d-rope moves only the image rows' positions."""
    model, data = arm("self_distill"), inputs()
    set_self_distill_eval_path(model, "single")
    batch = batch_for(model, data)
    with torch.no_grad():
        first = run_prepared_backbone(model, batch).last_hidden_state
        spliced = replace(
            batch,
            inputs_embeds=self_distill_two_pass_embeds(
                batch.inputs_embeds, first, batch.image_block_ids, None
            ),
        )
        expected = run_prepared_backbone(model, spliced).last_hidden_state
    set_self_distill_eval_path(model, "two_pass")
    got = hidden(model, data, "c")
    torch.testing.assert_close(got, expected, atol=1e-5, rtol=1e-4)
    assert not torch.allclose(got, hidden(model, data), atol=1e-4)
    one_d = hidden(model, data, "c-1d-rope")
    assert not torch.allclose(one_d[:, :IMAGE_ROWS], got[:, :IMAGE_ROWS], atol=1e-4)


@pytest.mark.parametrize("split", sorted(SPLITS))
def test_passes_without_image_rows_are_left_plain(split, tmp_path):
    model = arm("own_teacher")
    maps = load_maps(write_maps(tmp_path, model), torch.device("cpu"))
    ids = torch.tensor([[10, 11, 4, 20, 21]])
    with torch.no_grad():
        plain = model(input_ids=ids, use_cache=False).logits
    probe = SecondPassSplit(model, split, boundary=B, maps=maps).install()
    try:
        with torch.no_grad():
            got = model(input_ids=ids, use_cache=False).logits
    finally:
        probe.remove()
    torch.testing.assert_close(got, plain, atol=0, rtol=0)


def test_refusals():
    model = arm("own_teacher")
    with pytest.raises(ValueError, match="needs --two-pass-split-maps"):
        SecondPassSplit(model, "b1", boundary=B)
    with pytest.raises(ValueError, match="inside"):
        SecondPassSplit(model, "a", boundary=len(model.model.layers))
    set_self_distill_eval_path(model, "single")
    with pytest.raises(ValueError, match="two_pass"):
        install_from_args(model, "a", B, None)
    probe = SecondPassSplit(model, "a", boundary=B).install()
    with pytest.raises(RuntimeError, match="already installed"):
        SecondPassSplit(model, "full", boundary=B).install()
    probe.remove()
