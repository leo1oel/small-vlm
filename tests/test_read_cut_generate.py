"""E1's read cut armed on the model's own forward and on generate (ReadCut.model_forward).

Generation is the half the prepared-batch route never has: the prefill's mask is gone by
the first decode step, whose text query reads the prompt's image keys straight out of the
KV cache. The test that decides whether the cut survives that is the full cut's: with
every text-query -> image-key edge removed, two different images must produce the same
tokens, which only holds when the cut reaches the decode steps too.
"""

import pytest
import torch
from attention_bridge_common import prepare_backbone_batch, run_prepared_backbone
from read_cut import ReadCut
from test_caption_structure import inputs
from test_read_cut import tower
from test_route_selfdistill import native, self_distilled

from vlm.inference.eval import set_self_distill_eval_path

LAYERS = 4
NEW_TOKENS = 6


def prompt(seed: int) -> dict:
    """One generation prompt: the caption layout's image block, then text."""
    torch.manual_seed(seed)
    data = inputs()
    return dict(
        inputs=data["input_ids"],
        attention_mask=data["attention_mask"],
        images=data["images"],
        image_position_ids=data["image_position_ids"],
    )


def caption(model, call: dict, spec: str | None = None) -> torch.Tensor:
    """The greedy continuation, with the cut armed on generate or not."""
    kwargs = dict(
        max_new_tokens=NEW_TOKENS,
        # An untrained tiny model emits EOS at once; keep every run the same length so
        # the decode steps this is about actually run.
        min_new_tokens=NEW_TOKENS,
        do_sample=False,
        num_beams=1,
        use_cache=True,
        **call,
    )
    if spec is None:
        with torch.no_grad():
            return model.generate(**kwargs)
    cut = ReadCut(model, spec).install()
    try:
        with cut.model_forward(), torch.no_grad():
            return model.generate(**kwargs)
    finally:
        cut.remove()


def test_the_off_path_generates_the_committed_tokens():
    """An empty layer set must leave generate on the committed path, token for token."""
    model = native().eval()
    call = prompt(0)
    plain = caption(model, call)
    for spec in ("prefix:0", f"suffix:{LAYERS}"):
        torch.testing.assert_close(caption(model, call, spec), plain, rtol=0, atol=0)


def test_an_intact_model_generates_from_the_image():
    """The control the full-cut test needs: intact, the image changes the tokens."""
    model = native().eval()
    assert not torch.equal(caption(model, prompt(0)), caption(model, prompt(1)))


@pytest.mark.parametrize("build", [native, self_distilled])
def test_the_full_cut_makes_generation_independent_of_the_image(build):
    """Every text -> image edge gone, so no generated token can depend on the image.

    Unlike the teacher-forced scorers, nothing here is predicted by the last image row:
    the prompt ends in text, so a surviving dependence means the cut missed the decode
    steps, where the KV cache still holds the image keys.
    """
    model = build().eval()
    if build is self_distilled:
        set_self_distill_eval_path(model, "two_pass")
    spec = f"prefix:{LAYERS}"
    torch.testing.assert_close(
        caption(model, prompt(0), spec), caption(model, prompt(1), spec), rtol=0, atol=0
    )


@pytest.mark.parametrize("build", [native, self_distilled])
def test_a_partial_cut_changes_generation(build):
    """A cut no scorer can see is a cut that is not armed; prefix(2) must bite."""
    model = build().eval()
    if build is self_distilled:
        set_self_distill_eval_path(model, "two_pass")
    call = prompt(0)
    assert not torch.equal(caption(model, call, "prefix:2"), caption(model, call))


def test_the_prefill_agrees_with_the_scorers_cut():
    """The first generated token is the scored route's next-token argmax under the cut.

    It ties the generation cut to the one E1 measured: the prefill both arm is the same
    mask, so the token generation starts from is the token the scorer's logits name.
    """
    model = native().eval()
    data = inputs()
    spec = "prefix:2"
    cut = ReadCut(model, spec).install()
    try:
        batch = prepare_backbone_batch(
            model,
            data["input_ids"],
            data["attention_mask"],
            data["labels"],
            {"images": data["images"], "image_position_ids": data["image_position_ids"]},
        )
        with torch.no_grad():
            hidden = run_prepared_backbone(model, batch).last_hidden_state
            scored = int(model.lm_head(hidden[0, -1]).argmax())
    finally:
        cut.remove()
    cut = ReadCut(model, spec).install()
    try:
        # One token, with nothing suppressing the model's own first choice.
        with cut.model_forward(), torch.no_grad():
            generated = model.generate(
                max_new_tokens=1, do_sample=False, num_beams=1, use_cache=True, **prompt(0)
            )
    finally:
        cut.remove()
    assert int(generated[0, 0]) == scored


def test_a_prefix_cut_is_the_checkpoints_own_delayed_fusion():
    """prefix(d) must be the schedule the checkpoint itself can run.

    ``cross_modal_text_fusion_start_layer = d + 1`` makes layers 1..d delayed, and a
    delayed layer's mask is ``build_image_encoder_mask(text_reads_image=False)``: the
    fused mask minus every text-query -> image-key edge, the sink included. That is this
    cut's edge set, carried by the model's own code over prefill and decode, so the two
    must generate the same tokens. It is the independent check that the cut installed
    here is the cut the sweep reports.
    """
    model = native().eval()
    call = prompt(0)
    cut = caption(model, call, "prefix:2")
    model.config.cross_modal_text_fusion_start_layer = 3
    try:
        delayed = caption(model, call)
    finally:
        model.config.cross_modal_text_fusion_start_layer = 1
    torch.testing.assert_close(cut, delayed, rtol=0, atol=0)


def test_the_two_pass_generation_cut_leaves_the_encoding_pass_alone():
    """The reading-pass cut must not reach pass 1, whose rows are what pass 2 reads."""
    model = self_distilled().eval()
    data = inputs()
    set_self_distill_eval_path(model, "single")
    batch_for = lambda: prepare_backbone_batch(  # noqa: E731
        model,
        data["input_ids"],
        data["attention_mask"],
        data["labels"],
        {"images": data["images"], "image_position_ids": data["image_position_ids"]},
    )
    with torch.no_grad():
        encoding = run_prepared_backbone(model, batch_for()).last_hidden_state
    set_self_distill_eval_path(model, "two_pass")
    caption(model, prompt(0), f"prefix:{LAYERS}")
    set_self_distill_eval_path(model, "single")
    with torch.no_grad():
        after = run_prepared_backbone(model, batch_for()).last_hidden_state
    torch.testing.assert_close(after, encoding, rtol=0, atol=0)


def test_the_run_leaves_no_state_behind():
    """Every patch and hook is scoped to the run, so the next caller is committed."""
    model = native().eval()
    plain = caption(model, prompt(0))
    caption(model, prompt(0), "prefix:2")
    assert getattr(model, "_read_cut", None) is None
    assert "generate" not in vars(model) and "install_xmodal_masks" not in vars(model)
    assert not any(layer.self_attn._forward_pre_hooks for layer in model.model.layers)
    torch.testing.assert_close(caption(model, prompt(0)), plain, rtol=0, atol=0)


def test_arming_for_the_process_survives_a_dropped_reference():
    """The scripts' entry point must stay armed with no context manager held.

    This is a regression test for a run that was lost to
    ``contextlib.ExitStack().enter_context(cut.model_forward())``: the stack is a
    temporary, so it is collected immediately, the generator is finalised, its
    ``finally`` disarms the cut, and the captions come out uncut while the metadata
    still records the cut. ``arm_model_forward`` holds the scope on the instance.
    """
    import gc

    model = native().eval()
    call = prompt(0)
    plain = caption(model, call)
    cut = ReadCut(model, "prefix:2").install().arm_model_forward()
    try:
        gc.collect()  # the dropped-reference failure happened exactly here
        assert cut.armed_on_forward
        with torch.no_grad():
            armed = model.generate(
                max_new_tokens=NEW_TOKENS,
                min_new_tokens=NEW_TOKENS,
                do_sample=False,
                num_beams=1,
                use_cache=True,
                **call,
            )
        assert not torch.equal(armed, plain)
    finally:
        cut.remove()
    assert not cut.armed_on_forward
    torch.testing.assert_close(caption(model, call), plain, rtol=0, atol=0)


def test_an_external_tower_is_refused_rather_than_half_cut():
    """A `none`-mode checkpoint has no per-layer override to cut, so say so."""
    model = tower().eval()
    cut = ReadCut(model, "prefix:2").install()
    try:
        with pytest.raises(NotImplementedError, match="per-layer cross-modal masks"):
            with cut.model_forward():
                pass
    finally:
        cut.remove()
