"""Arm S's two-pass path in every evaluation route: scoring, text-only rows and generation.

The two-pass path reads the single pass's final image rows with a second pass through
the same LM (plus a teacher's own norms and connector). Under the image_encoder mask the
first pass's image rows do not depend on the text, so caching the second pass at the
prefill and decoding on it must give the teacher-forced two-pass logits of the same
sequence; the single path must not touch the second pass at all.
"""

import pytest
import torch
from test_caption_structure import inputs
from test_route_selfdistill import native, own_teacher, self_distilled

from vlm.inference.eval import set_self_distill_eval_path
from vlm.models import modeling_vlm
from vlm.models.modeling_vlm import plain_reader_pass

STEPS = 5


def arm(name):
    model = own_teacher()[1] if name == "own_teacher" else self_distilled()
    return model.eval()


def generate(model, data, path, **overrides):
    set_self_distill_eval_path(model, path)
    kwargs = dict(
        inputs=data["input_ids"][:, :1],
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


def teacher_forced(model, data, tokens, path):
    """Logits of every generated token's position, from one full forward."""
    set_self_distill_eval_path(model, path)
    ids = torch.cat([data["input_ids"][:, :1], tokens], dim=1)
    with torch.no_grad():
        logits = model(
            input_ids=ids,
            attention_mask=torch.ones_like(ids),
            images=data["images"],
            image_position_ids=data["image_position_ids"],
            use_cache=False,
        ).logits
    rows = data["images"][0].shape[0]
    # The last image row predicts the first new token.
    return logits[:, rows - 1 : rows - 1 + tokens.shape[1]]


@pytest.mark.parametrize("name", ["self_distill", "own_teacher"])
@pytest.mark.parametrize("path", ["single", "two_pass"])
def test_cached_generation_reproduces_the_teacher_forced_path(name, path):
    model, data = arm(name), inputs()
    out = generate(model, data, path)
    assert out.sequences.shape[1] == STEPS
    expected = teacher_forced(model, data, out.sequences, path)
    for step, logits in enumerate(out.logits):
        torch.testing.assert_close(logits, expected[:, step], atol=2e-5, rtol=2e-4)
    uncached = generate(model, data, path, use_cache=False)
    torch.testing.assert_close(uncached.sequences, out.sequences)
    # No generation state outlives the call.
    assert getattr(model, "_self_distill_gen_image_rows", None) is None


@pytest.mark.parametrize("name", ["self_distill", "own_teacher"])
def test_two_pass_generation_reads_the_second_pass(name):
    model, data = arm(name), inputs()
    single = generate(model, data, "single")
    two_pass = generate(model, data, "two_pass")
    assert not torch.allclose(single.logits[0], two_pass.logits[0])
    # Teacher-forcing the two-pass tokens through the single path does not reproduce them.
    wrong = teacher_forced(model, data, two_pass.sequences, "single")
    assert not torch.allclose(wrong[:, 0], two_pass.logits[0])


def test_single_path_never_enters_the_second_pass(monkeypatch):
    model, data = arm("own_teacher"), inputs()
    entered = []
    original = modeling_vlm.plain_reader_pass

    def spy(*args, **kwargs):
        entered.append(True)
        return original(*args, **kwargs)

    monkeypatch.setattr(modeling_vlm, "plain_reader_pass", spy)
    generate(model, data, "single")
    teacher_forced(model, data, torch.tensor([[10, 11]]), "single")
    with torch.no_grad():
        model(input_ids=torch.tensor([[10, 11, 4]]), use_cache=False)
    assert not entered
    generate(model, data, "two_pass")
    assert entered


@pytest.mark.parametrize("name", ["self_distill", "own_teacher"])
def test_text_only_rows_run_the_second_pass_alone(name):
    model = arm(name)
    ids = torch.tensor([[10, 11, 4, 20, 21]])
    with torch.no_grad():
        set_self_distill_eval_path(model, "single")
        single = model(input_ids=ids, use_cache=False).logits
        with plain_reader_pass(model):
            reader = model(input_ids=ids, use_cache=False).logits
        set_self_distill_eval_path(model, "two_pass")
        two_pass = model(input_ids=ids, use_cache=False).logits
    torch.testing.assert_close(two_pass, reader, atol=0, rtol=0)
    if name == "self_distill":
        # Shared weights: with no image, both paths are the same text forward.
        torch.testing.assert_close(two_pass, single, atol=0, rtol=0)
    else:
        # The teacher's own norms read text-only rows too, as in the training loss.
        assert not torch.allclose(two_pass, single)


def test_text_only_two_pass_generation_decodes_on_the_second_pass():
    model = arm("own_teacher")
    ids = torch.tensor([[10, 11, 4]])
    set_self_distill_eval_path(model, "two_pass")
    with torch.no_grad():
        out = model.generate(
            inputs=ids,
            attention_mask=torch.ones_like(ids),
            min_new_tokens=STEPS,
            max_new_tokens=STEPS,
            do_sample=False,
            return_dict_in_generate=True,
            output_logits=True,
        )
        full = torch.cat([ids, out.sequences], dim=1)
        with plain_reader_pass(model):
            set_self_distill_eval_path(model, "single")
            expected = model(input_ids=full, use_cache=False).logits
    for step, logits in enumerate(out.logits):
        torch.testing.assert_close(
            logits, expected[:, ids.shape[1] - 1 + step], atol=2e-5, rtol=2e-4
        )


def test_only_self_distilled_checkpoints_have_a_two_pass_path():
    model = native().eval()
    set_self_distill_eval_path(model, "single")
    with pytest.raises(ValueError, match="self-distilled"):
        set_self_distill_eval_path(model, "two_pass")
    with pytest.raises(ValueError, match="must be one of"):
        set_self_distill_eval_path(self_distilled(), "two-pass")
