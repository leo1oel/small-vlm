"""S-own stacked with SMA-60's separate-source readers (SMA-63: R-SEP and R-TKV).

The stacked arm is S-own (Arm S with its own teacher norms and connector) whose single
pass reads the image through the separate-source conditional reader. The second pass
clears the reader's image-row mask (``plain_reader_pass``), so the teacher is S-own's
unchanged and the reader acts on the single pass alone. Before any update the arm is
therefore R-SEP's single pass (text blind to the image until the zero-initialized W_O
moves) with S-own's teacher: its loss is R-SEP's CE + S-own's two-pass CE +
KL(S-own's teacher || R-SEP's student), which the experiment's step-1 anchors check.
"""

import os
import subprocess
import sys
import types
from pathlib import Path

import campaign
import pytest
import torch
from attention_bridge_common import prepare_backbone_batch, run_prepared_backbone
from omegaconf import OmegaConf
from test_campaign import _args, _compose
from test_caption_structure import inputs
from test_route_selfdistill import (
    LAYERS,
    batch,
    flex_levers_match_stock_attention_on_cuda,
    native,
    own_teacher,
    self_distilled,
)

from vlm.models.modeling_vlm import init_source_routed_attention
from vlm.train.optimizer import configure_optimizers
from vlm.train.set_trainable import set_trainable_params

SEPARATE = dict(
    source_routed_attention_mode="conditional_image_reader",
    source_conditional_separate_sources=True,
)
READERS = {
    "sep": SEPARATE,
    "text-kv": {**SEPARATE, "source_conditional_text_kv_image_read": True},
}
OWN = dict(self_distill_teacher_norms=True, self_distill_teacher_connector=True)
WRITER = "conditional_image_o_proj"
TEACHER = "model.self_distill_teacher."
# Each sample of batch() leads with one image of four rows; text rows follow.
IMAGE_ROWS = 4
TEXT = slice(IMAGE_ROWS, None)
PATHS = ("single", "two_pass")


def with_reader(model, source):
    """``model``, built with a reader, on ``source``'s weights; the reader's W_O at its
    fresh-build start (zero), as after the Stage-1 transplant in production."""
    missing, unexpected = model.load_state_dict(source.state_dict(), strict=False)
    assert missing and all(WRITER in key for key in missing), missing
    assert all(key.startswith(TEACHER) for key in unexpected), unexpected
    init_source_routed_attention(model.model)
    return model


def arms(reader, **overrides):
    """S-own, the stacked arm and the reader alone (R-SEP or R-TKV), on shared weights.

    S-own's LM norms and teacher parameters are moved off their start (``own_teacher``),
    so a stacked teacher that ran a different path could not match S-own's by chance.
    """
    _, s_own = own_teacher(**overrides)
    stack = with_reader(self_distilled(**OWN, **READERS[reader], **overrides), s_own)
    shape = {k: v for k, v in overrides.items() if not k.startswith("self_distill")}
    student = with_reader(native(loss_chunk_size=4, **READERS[reader], **shape), s_own)
    return s_own, stack, student


def logits(model, data, path):
    model.eval()
    model.config.self_distill_eval_path = path
    try:
        with torch.no_grad():
            return model(**data).logits
    finally:
        model.config.self_distill_eval_path = "single"


def train_parts(model, data):
    model.train()
    with torch.no_grad():
        loss = float(model(**data).loss)
    parts = model._last_ce_components
    count = float(parts["caption_valid_tokens"])
    return loss, {
        name: float(parts[f"caption_{name}_sum"]) / count
        for name in ("single_ce", "two_pass_ce", "self_distill_kl")
    }


def caption_kl(teacher, student, data):
    """Mean KL(teacher || student) over the caption tokens the training loss scores."""
    spliced = torch.cat([torch.full((2, IMAGE_ROWS), -100), data["labels"][:, 1:]], dim=1)
    valid = torch.nn.functional.pad(spliced, (0, 1), value=-100)[..., 1:].ne(-100)
    teacher = teacher.float()[valid].log_softmax(-1)
    student = student.float()[valid].log_softmax(-1)
    return float((teacher.exp() * (teacher - student)).sum(-1).mean())


def other_images(data):
    generator = torch.Generator().manual_seed(5)
    return dict(data, images=[torch.randn(4, 48, generator=generator) for _ in range(2)])


def writers(model):
    return [layer.self_attn.conditional_image_o_proj.weight for layer in model.model.layers]


@pytest.mark.parametrize("reader", READERS)
def test_stack_starts_at_the_reader_student_and_the_s_own_teacher(reader):
    s_own, stack, student = arms(reader)
    data = batch()
    single = logits(stack, data, "single")
    teacher = logits(stack, data, "two_pass")
    # The single pass is the reader arm's, the two-pass teacher S-own's.
    torch.testing.assert_close(single, logits(student, data, "single"), atol=0, rtol=0)
    reference = logits(s_own, data, "two_pass")
    # The image rows the teacher splices come from the reader's single pass, whose image
    # attention runs the reader's SDPA call instead of the xmodal one: rounding apart.
    torch.testing.assert_close(teacher, reference, atol=1e-5, rtol=1e-5)
    assert (teacher[:, TEXT] - single[:, TEXT]).abs().max() > 1e-3
    # The training loss is the reader arm's CE, S-own's two-pass CE and their KL.
    loss, parts = train_parts(stack, data)
    _, own_parts = train_parts(s_own, data)
    student.train()
    with torch.no_grad():
        student_ce = float(student(**data).loss)
    assert parts["single_ce"] == pytest.approx(student_ce, rel=1e-6)
    assert parts["two_pass_ce"] == pytest.approx(own_parts["two_pass_ce"], rel=1e-5)
    assert parts["self_distill_kl"] == pytest.approx(caption_kl(reference, single, data), rel=1e-4)
    assert parts["self_distill_kl"] > 1e-4
    assert loss == pytest.approx(sum(parts.values()), rel=1e-6)


@pytest.mark.parametrize("reader", READERS)
def test_the_reader_reads_in_the_single_pass_and_the_teacher_reads_natively(reader):
    _, stack, _ = arms(reader)
    data, other = batch(), other_images(batch())
    start = {path: logits(stack, data, path) for path in PATHS}
    swapped = {path: logits(stack, other, path) for path in PATHS}
    # At the zero W_O the reader's text does not see the image; the teacher's text reads
    # the spliced image rows by ordinary causal attention.
    torch.testing.assert_close(start["single"][:, TEXT], swapped["single"][:, TEXT], atol=0, rtol=0)
    assert (start["two_pass"][:, TEXT] - swapped["two_pass"][:, TEXT]).abs().max() > 1e-3
    with torch.no_grad():
        for weight in writers(stack):
            weight.normal_(std=0.05)
    moved = {path: logits(stack, data, path) for path in PATHS}
    # A moved W_O writes the image message into the single pass's text rows only ...
    assert (moved["single"][:, TEXT] - start["single"][:, TEXT]).abs().max() > 1e-3
    assert (moved["single"][:, TEXT] - logits(stack, other, "single")[:, TEXT]).abs().max() > 1e-3
    torch.testing.assert_close(
        moved["single"][:, :IMAGE_ROWS], start["single"][:, :IMAGE_ROWS], atol=0, rtol=0
    )
    # ... and never reaches the teacher, whose pass runs without the reader.
    torch.testing.assert_close(moved["two_pass"], start["two_pass"], atol=0, rtol=0)
    # The second pass restores the reader's image-row mask for the next single pass.
    stack.train()
    with torch.no_grad():
        stack(**data)
    for attention in stack.model._source_routed_attention_modules:
        assert attention._cross_modal_value_image_mask is not None
        assert bool(attention._cross_modal_value_image_mask.bool().any())
    torch.testing.assert_close(logits(stack, data, "single"), moved["single"], atol=0, rtol=0)


@pytest.mark.parametrize("reader", READERS)
def test_gradients_reach_the_reader_writers_and_the_teacher(reader):
    data = batch()
    s_own, stack, student = arms(reader)
    s_own.train()(**data).loss.backward()
    stack.train()(**data).loss.backward()
    trained = {name for name, p in stack.named_parameters() if p.grad is not None}
    own_trained = {name for name, p in s_own.named_parameters() if p.grad is not None}
    # Every tensor S-own trains still trains (DDP needs each in the graph), plus the writers.
    assert own_trained <= trained
    assert {name for name in trained - own_trained} == {
        f"model.layers.{index}.self_attn.{WRITER}.weight" for index in range(LAYERS)
    }
    assert all(weight.grad.abs().sum() > 0 for weight in writers(stack))
    for name, parameter in stack.model.self_distill_teacher.named_parameters():
        assert parameter.grad is not None and parameter.grad.abs().sum() > 0, name
    # Without the KL the writers get exactly the reader arm's CE gradient: the two-pass CE
    # never reaches them. With it they get more, so the teacher trains the reader.
    full = [weight.grad.clone() for weight in writers(stack)]
    stack.zero_grad()
    stack.config.self_distill_kl_weight = 0.0
    stack(**data).loss.backward()
    student.train()(**data).loss.backward()
    for with_kl, ce_only, alone in zip(full, writers(stack), writers(student), strict=True):
        torch.testing.assert_close(ce_only.grad, alone.grad, atol=1e-7, rtol=1e-5)
        assert not torch.allclose(with_kl, ce_only.grad)


@pytest.mark.parametrize("reader", READERS)
def test_writers_and_teacher_are_force_trained_at_the_lm_lr(reader):
    _, stack, _ = arms(reader)
    set_trainable_params(
        stack,
        types.SimpleNamespace(
            train_language_model=False, train_vision_model=False, train_connector=False
        ),
    )
    tensors = [*writers(stack), *stack.model.self_distill_teacher.parameters()]
    assert all(parameter.requires_grad for parameter in tensors)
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
    lr = {
        id(parameter): group["lr"]
        for group in configure_optimizers(stack, trainer_config)
        for parameter in group["params"]
    }
    assert all(lr.get(id(parameter)) == 2.0 for parameter in tensors)


@pytest.mark.parametrize("reader", READERS)
def test_stack_reloads_with_its_reader_and_its_teacher(reader, tmp_path):
    _, stack, _ = arms(reader)
    with torch.no_grad():
        for weight in writers(stack):
            weight.normal_(std=0.05)
    data = batch()
    expected = {path: logits(stack, data, path) for path in PATHS}
    stack.save_pretrained(tmp_path)
    restored = type(stack).from_pretrained(tmp_path)
    assert restored.config.source_conditional_separate_sources
    text_kv = getattr(restored.config, "source_conditional_text_kv_image_read", False)
    assert bool(text_kv) == (reader == "text-kv")
    assert restored.config.self_distill_teacher_norms
    assert restored.config.self_distill_teacher_connector
    for path in PATHS:
        torch.testing.assert_close(logits(restored, data, path), expected[path], atol=0, rtol=0)


@pytest.mark.parametrize("path", PATHS)
@pytest.mark.parametrize("reader", READERS)
def test_scorer_backbone_matches_the_model_forward(reader, path):
    # The held-out scorer (tier A, SELF_DISTILL_PATH=two_pass) runs its own backbone call.
    _, stack, _ = arms(reader)
    with torch.no_grad():
        for weight in writers(stack):
            weight.normal_(std=0.05)
    stack.eval()
    stack.config.self_distill_eval_path = path
    data = inputs()
    media = {"images": data["images"], "image_position_ids": data["image_position_ids"]}
    with torch.no_grad():
        direct = stack(**data).logits
        prepared = prepare_backbone_batch(
            stack, data["input_ids"], data["attention_mask"], data["labels"], media
        )
        hidden = run_prepared_backbone(stack, prepared).last_hidden_state
    torch.testing.assert_close(stack.lm_head(hidden), direct, atol=1e-5, rtol=1e-5)


def _flat(tree, prefix=""):
    if not isinstance(tree, dict):
        return {prefix: tree}
    flat = {}
    for key, value in tree.items():
        flat.update(_flat(value, f"{prefix}.{key}" if prefix else str(key)))
    return flat


def _recipe(arm):
    gpus = campaign.SIZES["0.6b"].gpus
    plan = campaign.make_plan(_args(arm, "0.6b"), gpus, gpus)
    container = OmegaConf.to_container(_compose(plan), resolve=True)
    # The run's name and directory and the model file's name follow the arm.
    container["model"].pop("name")
    container["trainer"].pop("run_name")
    container["trainer"].pop("output_dir")
    return _flat(container)


# SMA-60's R-SEP and R-TKV reader keys (exp-campaign-n-reader-sep / -text-kv over n-dist).
STACKED = {
    "n-selfdistill-own-sep": {
        "model.source_routed_attention.mode": "conditional_image_reader",
        "model.source_routed_attention.conditional_separate_sources": True,
    },
    "n-selfdistill-own-text-kv": {
        "model.source_routed_attention.mode": "conditional_image_reader",
        "model.source_routed_attention.conditional_separate_sources": True,
        "model.source_routed_attention.conditional_text_kv_image_read": True,
    },
}
S_OWN = {
    "model.self_distill.enabled": True,
    "model.self_distill.teacher_norms": True,
    "model.self_distill.teacher_connector": True,
}


@pytest.mark.parametrize("arm", STACKED)
def test_stacked_arms_are_s_own_plus_the_reader_and_n_dist_plus_both(arm, monkeypatch, tmp_path):
    # SMA-63 reuses SMA-59's S-own and SMA-60's R-SEP/R-TKV as comparators: each stacked
    # arm is S-own's recipe with only the reader's keys added, and N-dist's recipe with
    # only the reader's and S-own's keys added (same Stage-1 transplant, data and slice).
    # The cluster profile test_campaign.py's autouse fixture provides.
    monkeypatch.setenv("VLM_RUNS_ROOT", str(tmp_path / "runs"))
    monkeypatch.setenv("VLM_CHECKPOINTS", str(tmp_path / "checkpoints"))
    monkeypatch.setenv("VLM_EXPERIMENT", "2026-11-05-test")
    monkeypatch.setenv("VLM_CLUSTER", "testcluster")
    monkeypatch.delenv("VLM_RECAP558K_WDS", raising=False)
    assert campaign.ARMS[arm].experiment == "SMA-63"
    stacked, s_own, n_dist = _recipe(arm), _recipe("n-selfdistill-own"), _recipe("n-dist")
    assert set(stacked) == set(s_own) == set(n_dist)
    assert {k: v for k, v in stacked.items() if v != s_own[k]} == STACKED[arm]
    assert {k: v for k, v in stacked.items() if v != n_dist[k]} == {**STACKED[arm], **S_OWN}
    assert not stacked["model.vision_distill_transplant.continue_distillation"]


def stack_under_the_default_levers_matches_stock_on_cuda():
    # The default profile asks for FlexAttention, which the levers skip for source-routed
    # readers (they keep SDPA), and fuses the RMSNorms, which read the teacher's swapped
    # gains in the second pass; loss and gradients must match the levers-off arm.
    for reader in READERS:
        levered = flex_levers_match_stock_attention_on_cuda(
            lambda reader=reader: arms(reader, head_dim=16)[1],
            {"flex_attention": True, "fused_elementwise_kernels": True},
            applied={"fused_rms_norms"},
        )
        record = levered.config.training_throughput_levers
        assert "flex_attention" not in record["applied"], record
        assert any("source-routed" in skipped for skipped in record["skipped"]), record


@pytest.mark.skipif(not torch.cuda.is_available(), reason="the fused kernels need CUDA")
def test_stack_matches_stock_attention_under_the_default_levers_on_cuda():
    # torch.compile-dependent levers run in a fresh interpreter, as in test_route_selfdistill.
    subprocess.run(
        [
            sys.executable,
            "-c",
            "import test_selfdistill_reader_stack as t; "
            "t.stack_under_the_default_levers_matches_stock_on_cuda()",
        ],
        check=True,
        cwd=Path(__file__).parent,
        env={**os.environ, "PYTHONPATH": os.pathsep.join(sys.path)},
    )
