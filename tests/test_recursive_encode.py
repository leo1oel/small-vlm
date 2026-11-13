"""Arm L: the two-pass path's encoding pass looped with shared weights.

The loop must be Arm P's encoding pass composed with itself and nothing else, so
every test here pins it against pieces that already exist: ``iterations: 1`` against
P itself, one iteration step against the committed splice run by hand, and the
sampled depth against the geometric weights it is meant to be unbiased for.
"""

import types

import pytest
import torch
from test_route_selfdistill import batch, native

from vlm.inference.eval import set_recursive_encode_iterations, set_self_distill_eval_path
from vlm.models.modeling_vlm import (
    init_recursive_encoder,
    init_self_distill_teacher,
    recursive_encode_depth,
    recursive_encode_next_embeds,
    recursive_encode_weights,
)
from vlm.train.optimizer import configure_optimizers
from vlm.train.set_trainable import group_params_by_prefix

LAYERS = 4
FUSE = [2, 4]


def two_pass(**overrides):
    """Arm P's structure: the two-pass CE alone, with the teacher's own connector."""
    settings = dict(
        self_distill=True,
        self_distill_two_pass_ce_weight=1.0,
        self_distill_kl_weight=0.0,
        self_distill_single_pass_ce=False,
        self_distill_teacher_norms=True,
        self_distill_teacher_connector=True,
        loss_chunk_size=4,
    )
    settings.update(overrides)
    model = native(**settings)
    init_self_distill_teacher(model.model)
    return model


def looped(iterations=3, fuse_layers=None, perturb=True, **overrides):
    """Arm L on Arm P's weights; ``perturb`` moves the loop off its zero start."""
    base = two_pass(**overrides)
    model = two_pass(
        recursive_encode=True,
        recursive_encode_iterations=iterations,
        recursive_encode_fuse_layers=list(FUSE if fuse_layers is None else fuse_layers),
        recursive_encode_iteration_embedding=True,
        recursive_encode_loss_decay=0.6,
        recursive_encode_sample_depth=False,
        recursive_encode_eval_iterations=0,
        **overrides,
    )
    missing, unexpected = model.load_state_dict(base.state_dict(), strict=False)
    assert not unexpected and all(key.startswith("model.recursive_encoder.") for key in missing)
    init_recursive_encoder(model.model)
    if perturb:
        with torch.no_grad():
            for parameter in model.model.recursive_encoder.parameters():
                parameter.add_(0.1 * torch.randn_like(parameter))
    return base, model


def rms(rows):
    return rows.square().mean(-1, keepdim=True).clamp_min(1e-12).sqrt()


def test_one_iteration_is_bit_identical_to_the_two_pass_arm():
    """The whole point of the flag: K=1 reaches no connector and no embedding."""
    base, model = looped(iterations=1)
    data = batch()
    for mode in (True, False):
        first = base.train(mode)(**data)
        second = model.train(mode)(**data)
        torch.testing.assert_close(second.logits, first.logits, atol=0, rtol=0)
        torch.testing.assert_close(second.loss, first.loss, atol=0, rtol=0)


def test_a_fresh_loop_writes_nothing_so_every_depth_starts_at_the_two_pass_arm():
    base, model = looped(iterations=3, perturb=False)
    data = batch()
    expected = base.eval()(**data).logits
    for depth in (1, 2, 3, 5):
        set_recursive_encode_iterations(model, depth)
        torch.testing.assert_close(model.eval()(**data).logits, expected, atol=0, rtol=0)


def test_only_the_loop_adds_parameters_and_the_last_fuse_layer_adds_none():
    """The final layer's connector IS the teacher's, so no state-dict key moves."""
    base, model = looped(iterations=3)
    added = set(model.state_dict()) - set(base.state_dict())
    assert added == {
        f"model.recursive_encoder.connectors.0.{index}.{kind}"
        for index in (0, 2)
        for kind in ("weight", "bias")
    } | {f"model.recursive_encoder.iteration_embeddings.{index}" for index in range(2)}
    hidden = model.config.hidden_size
    extra = sum(parameter.numel() for parameter in model.model.recursive_encoder.parameters())
    # One connector for fuse layer 2 (the stack's last is the teacher's), and K-1
    # embeddings: the loop's whole parameter budget.
    assert extra == 2 * (hidden * hidden + hidden) + 2 * hidden


def test_the_next_input_is_the_stem_plus_every_fuse_layer_through_its_connector():
    """The write-back formula, against the same expression built by hand."""
    _, model = looped(iterations=3)
    encoder = model.model.recursive_encoder
    teacher = model.model.self_distill_teacher
    hidden = model.config.hidden_size
    stem = torch.randn(2, 6, hidden)
    rows = torch.zeros(2, 6, dtype=torch.bool)
    rows[:, 1:4] = True
    kept = {layer: torch.randn(2, 6, hidden) for layer in encoder.tapped_layers}
    final = torch.randn(2, 6, hidden)
    embeds, change = recursive_encode_next_embeds(
        model, inputs_embeds=stem, rows=rows, final_hidden=final, kept=kept, step=0
    )
    stem_rows = stem[rows].float()
    update = torch.zeros_like(stem_rows)
    for layer, connector in zip(encoder.tapped_layers, encoder.connectors, strict=True):
        mature = kept[layer][rows].float()
        update = update + connector(mature / rms(mature)).float()
    mature = final[rows].float()
    update = update + teacher.connector(mature / rms(mature)).float()
    update = update + encoder.iteration_embeddings[0].float()
    expected = stem_rows + rms(stem_rows) * update
    torch.testing.assert_close(embeds[rows].float(), expected, atol=1e-5, rtol=1e-5)
    # Text rows never enter the loop, so they are the stem untouched.
    torch.testing.assert_close(embeds[~rows], stem[~rows], atol=0, rtol=0)
    # The logged drift is the relative size of what the step wrote.
    written = (expected - stem_rows).norm() / stem_rows.norm()
    torch.testing.assert_close(change, written, atol=1e-5, rtol=1e-5)


def test_a_trained_loop_changes_the_rows_the_reading_pass_reads_at_every_depth():
    """Guards the zero-init test above from passing because nothing ever runs.

    Scored on the two-pass path, the one Arm L runs at inference: the loop writes only
    image rows, so the reading pass is where its work can show up.
    """
    base, model = looped(iterations=3)
    data = batch()
    set_self_distill_eval_path(base, "two_pass")
    set_self_distill_eval_path(model, "two_pass")
    with torch.no_grad():
        reference = base.eval()(**data).logits
        model.eval()
        scored = {}
        for depth in (1, 2, 3, 4):
            set_recursive_encode_iterations(model, depth)
            scored[depth] = model(**data).logits
    torch.testing.assert_close(scored[1], reference, atol=0, rtol=0)
    for depth in (2, 3, 4):
        assert not torch.allclose(scored[depth], reference, atol=1e-6)
    for shallower, deeper in ((2, 3), (3, 4)):
        assert not torch.allclose(scored[shallower], scored[deeper], atol=1e-6)


def test_the_scorers_shared_forward_runs_the_loop_at_the_depth_it_is_asked_for():
    """The route every committed scorer takes must loop, and at the depth set for it.

    ``attention_bridge_common.run_prepared_backbone`` runs the two-pass readout ITSELF
    rather than going through the model's forward, and COCO-1000
    (``paper_heldout_score.py``), the likelihood suite and the word-level probe all score
    through it. Without the loop there it reads the encoding pass at depth one however
    ``--recursive-iterations`` is set: the elasticity sweep would score the same at every
    K, the anchor would pass trivially, and the arm would be called a pipeline for a
    tooling reason. This is the same class of bug as audit 3, 3.13
    (``tests/test_devtools_shared_forward.py``): an analysis devtool that does not run the
    checkpoint's real forward.
    """
    from attention_bridge_common import prepare_backbone_batch, run_prepared_backbone

    base, model = looped(iterations=3)
    data = batch()
    scored = {}
    for name, candidate in (("base", base), ("loop", model)):
        set_self_distill_eval_path(candidate, "two_pass")
        prepared = prepare_backbone_batch(
            candidate, data["input_ids"], data["attention_mask"], data["labels"], data
        )
        with torch.no_grad():
            for depth in (1, 2, 3, 4):
                if name == "loop":
                    set_recursive_encode_iterations(candidate, depth)
                scored[name, depth] = run_prepared_backbone(
                    candidate.eval(), prepared
                ).last_hidden_state
    # Depth 1 is the arm without a loop at all, on this route as on the model's own.
    torch.testing.assert_close(scored["loop", 1], scored["base", 1], atol=0, rtol=0)
    for depth in (2, 3, 4):
        assert not torch.allclose(scored["loop", depth], scored["loop", 1], atol=1e-6), (
            f"the scorers' shared forward ignores the loop at depth {depth}"
        )
        # The base model has no loop, so its own rows cannot move with the depth.
        torch.testing.assert_close(scored["base", depth], scored["base", 1], atol=0, rtol=0)
    for shallower, deeper in ((2, 3), (3, 4)):
        assert not torch.allclose(scored["loop", shallower], scored["loop", deeper], atol=1e-6)


def test_the_loop_leaves_the_single_pass_text_rows_exactly_as_pass_one_left_them():
    """An inner iteration's text rows are discarded, so only image rows carry state."""
    base, model = looped(iterations=3)
    data = batch()
    with torch.no_grad():
        reference = base.eval()(**data).logits
        model.eval()
        for depth in (1, 2, 3, 5):
            set_recursive_encode_iterations(model, depth)
            torch.testing.assert_close(model(**data).logits, reference, atol=0, rtol=0)


def test_the_loop_survives_a_checkpoint_round_trip(tmp_path):
    """The checkpoint is self-describing: config.json rebuilds the loop and its weights."""
    _, model = looped(iterations=3)
    model.save_pretrained(tmp_path)
    restored = type(model).from_pretrained(tmp_path).eval()
    assert restored.config.recursive_encode
    assert restored.config.recursive_encode_iterations == 3
    assert list(restored.config.recursive_encode_fuse_layers) == FUSE
    assert restored.config.recursive_encode_iteration_embedding
    saved, loaded = model.state_dict(), restored.state_dict()
    assert set(saved) == set(loaded)
    for key, value in saved.items():
        torch.testing.assert_close(loaded[key], value, atol=0, rtol=0)


def test_geometric_weights_match_the_scheme_they_are_sampled_from():
    weights = recursive_encode_weights(3, 0.6)
    assert sum(weights) == pytest.approx(1.0)
    assert weights == pytest.approx([0.1837, 0.3061, 0.5102], abs=5e-4)
    # The expected sampled depth is what the GPU budget was priced on.
    assert sum((k + 1) * w for k, w in enumerate(weights)) == pytest.approx(2.33, abs=5e-3)


def test_the_sampled_depth_is_the_same_on_every_rank_and_follows_the_weights():
    _, model = looped(iterations=3)
    model.config.recursive_encode_sample_depth = True
    drawn = [recursive_encode_depth(model, step) for step in range(4000)]
    assert set(drawn) == {1, 2, 3}
    # A rank draws from the step alone, so every rank runs the same graph.
    assert [recursive_encode_depth(model, step) for step in range(4000)] == drawn
    weights = recursive_encode_weights(3, 0.6)
    for depth, weight in enumerate(weights, start=1):
        assert drawn.count(depth) / len(drawn) == pytest.approx(weight, abs=0.02)
    model.config.recursive_encode_sample_depth = False
    assert {recursive_encode_depth(model, step) for step in range(20)} == {3}


def test_depth_sampling_leaves_no_loop_parameter_without_a_gradient():
    """A drawn depth of 1 reaches no connector; DDP must still see every parameter."""
    _, model = looped(iterations=3)
    model.config.recursive_encode_sample_depth = True
    model.train()
    data = batch()
    for step in (0, 1, 2, 3, 4, 5):
        model._caption_dropout_step.fill_(step)
        model.zero_grad(set_to_none=True)
        model(**data).loss.backward()
        for name, parameter in model.model.recursive_encoder.named_parameters():
            assert parameter.grad is not None, f"{name} at step {step}"


def test_the_loop_trains_and_is_stepped_by_the_optimizer():
    """All three places AGENTS.md requires to stay aligned, on one model."""
    _, model = looped(iterations=3)
    grouped = group_params_by_prefix(model)
    names = {name for name, _ in grouped["recursive_encoder"]}
    assert names == {
        name for name, _ in model.named_parameters() if name.startswith("model.recursive_encoder.")
    }
    assert all(parameter.requires_grad for _, parameter in grouped["recursive_encoder"])
    groups = configure_optimizers(model, _training_args())
    owning = [
        group
        for group in groups
        if {id(p) for _, p in grouped["recursive_encoder"]} & {id(p) for p in group["params"]}
    ]
    # Mapped to the "model" config, so it moves at the LM learning rate.
    assert owning and all(group["lr"] == 2.0 for group in owning)
    stepped = {id(p) for group in groups for p in group["params"]}
    for name, parameter in grouped["recursive_encoder"]:
        assert id(parameter) in stepped, f"{name} is trainable but never stepped"


def test_the_two_pass_loss_refuses_a_single_pass_ce_beside_the_loop():
    with pytest.raises(ValueError, match="single_pass_ce"):
        _, model = looped(iterations=2, self_distill_single_pass_ce=True)
        model.train()(**batch())


def test_the_last_fuse_layer_needs_the_teacher_connector_it_shares():
    with pytest.raises(ValueError, match="teacher_connector"):
        two_pass(
            self_distill_teacher_connector=False,
            recursive_encode=True,
            recursive_encode_iterations=2,
            recursive_encode_fuse_layers=list(FUSE),
        )


def test_fuse_layers_must_lie_in_the_stack():
    with pytest.raises(ValueError, match="fuse_layers"):
        two_pass(
            recursive_encode=True,
            recursive_encode_iterations=2,
            recursive_encode_fuse_layers=[LAYERS + 1],
        )


def test_evaluation_depth_beyond_the_trained_one_repeats_the_last_embedding():
    _, model = looped(iterations=3)
    encoder = model.model.recursive_encoder
    assert len(encoder.iteration_embeddings) == 2
    assert encoder.embedding(0) is encoder.iteration_embeddings[0]
    assert encoder.embedding(1) is encoder.iteration_embeddings[1]
    for step in (2, 3, 7):
        assert encoder.embedding(step) is encoder.iteration_embeddings[1]


@pytest.mark.parametrize(
    ("overrides", "message"),
    [
        (
            # The loop without the two-pass path at all: every other self-distillation
            # option has to go with it, or its own guard fires first.
            [
                "model.self_distill.enabled=false",
                "model.self_distill.teacher_norms=false",
                "model.self_distill.teacher_connector=false",
                "model.self_distill.single_pass_ce=true",
                "model.recursive_encode.fuse_layers=[14,24]",
            ],
            "requires self_distill.enabled",
        ),
        (["model.recursive_encode.iterations=0"], "iterations must be at least 1"),
        (["model.recursive_encode.loss_decay=0"], "loss_decay must lie in"),
    ],
)
def test_load_model_refuses_a_loop_it_cannot_train(overrides, message):
    """The config-level contract, checked before a model is ever built.

    ``install_recursive_encoder`` cannot see ``self_distill`` (it is set on the config only
    after construction), so the arm's requirements live in ``load_model``'s early validation,
    where they cost nothing and fail before the run reads a checkpoint.
    """
    from hydra import compose, initialize_config_dir

    from vlm.vlm import CONFIG_PATH, load_model

    with initialize_config_dir(version_base=None, config_dir=str(CONFIG_PATH)):
        cfg = compose(config_name="exp-campaign-n-loop", overrides=overrides)
    assert cfg.model.recursive_encode.enabled
    with pytest.raises(ValueError, match=message):
        load_model(cfg.model, cfg.trainer)


def _training_args():
    """The optimizer fixture the sibling arm tests use, with a distinct LM lr."""
    return types.SimpleNamespace(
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
