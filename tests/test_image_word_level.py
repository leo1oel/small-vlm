"""The word-level readouts of devtools/image_word_level.py on synthetic features."""

import numpy as np
import pytest
from image_word_level import (
    ALPHAS,
    FOLDS,
    ClassRidge,
    apply_map,
    centred_scores,
    class_permutations,
    first_layer_at,
    layer_interval,
    nomap_readout,
    ridge_maps,
    seen_readout,
    shuffled_tables,
    stream_calls,
    unseen_readout,
)

CLASSES, DIM = 100, 16


def synthetic(noise, words=None, seed=0, per_class=(24, 6, 10)):
    """Image features = a fixed linear image of the class's word vector plus noise."""
    rng = np.random.default_rng(seed)
    words = rng.normal(size=(CLASSES, DIM)) if words is None else words
    width = words.shape[1]
    mix = rng.normal(size=(width, width))
    feats, labels = {}, {}
    for part, count in zip(("fit", "select", "val"), per_class, strict=True):
        label = np.repeat(np.arange(CLASSES), count)
        feats[part] = words[label] @ mix + noise * rng.normal(size=(len(label), width)) + 3.0
        labels[part] = label
    return feats, labels, words


def test_ridge_maps_match_the_closed_form_with_an_unpenalized_intercept():
    rng = np.random.default_rng(1)
    x, y = rng.normal(size=(50, 6)), rng.normal(size=(50, 4))
    (weight,) = ridge_maps(x, y, (0.1,))
    x1 = np.hstack([x, np.ones((50, 1))])
    reg = 0.1 * 50 * np.eye(7)
    reg[-1, -1] = 0.0
    expected = np.linalg.solve(x1.T @ x1 + reg, x1.T @ y)
    np.testing.assert_allclose(weight, expected, atol=1e-10)
    np.testing.assert_allclose(apply_map(x, weight), x1 @ expected, atol=1e-10)


def test_class_ridge_equals_the_ridge_on_class_constant_targets():
    rng = np.random.default_rng(5)
    x = rng.normal(size=(60, 8))
    labels = rng.integers(0, 5, size=60)
    table = rng.normal(size=(5, 3))
    query = rng.normal(size=(7, 8))
    ridge = ClassRidge(x, labels, 5)
    for coef, weight in zip(
        ridge.coefficients(query), ridge_maps(x, table[labels], ALPHAS), strict=True
    ):
        np.testing.assert_allclose(coef @ table, apply_map(query, weight), atol=1e-8)


def test_centred_scores_are_cosines_after_removing_the_target_mean():
    targets = np.array([[1.0, 0.0], [3.0, 0.0], [2.0, 1.0]])
    scores = centred_scores(np.array([[3.0, 0.0]]), targets)
    centre = targets.mean(0)
    expected = [(np.array([3.0, 0.0]) - centre) @ (t - centre) for t in targets]
    expected = np.array(expected) / (
        np.linalg.norm([3.0 - 2.0, -1 / 3]) * np.linalg.norm(targets - centre, axis=1)
    )
    np.testing.assert_allclose(scores[0], expected)


def test_seen_and_unseen_readouts_find_linearly_word_like_features():
    feats, labels, words = synthetic(noise=0.1)
    (seen,) = seen_readout(feats, labels, [words])
    (unseen,) = unseen_readout(feats, labels, [words])
    assert seen["hit"].mean() > 0.95 and seen["alpha"] in ALPHAS
    assert unseen["hit"].mean() > 0.9 and len(unseen["alpha"]) == FOLDS
    assert seen["cos"].mean() > 0.9


def test_shuffled_names_separate_word_geometry_from_class_identity():
    """Word-like features: unseen retrieval collapses to chance on shuffled names. The seen
    map, a class probe, retrieves shuffled names as well as real ones."""
    feats, labels, words = synthetic(noise=0.1)
    tables = shuffled_tables(words, class_permutations(CLASSES, 3, 7))
    seen = seen_readout(feats, labels, tables)
    unseen = unseen_readout(feats, labels, tables)
    assert unseen[0]["hit"].mean() > 0.9
    assert all(r["hit"].mean() < 0.15 for r in unseen[1:])
    # 16 feature dimensions cannot fit 100 arbitrary names, so only the real ones fit well.
    assert seen[0]["hit"].mean() > max(r["hit"].mean() for r in seen[1:])


def test_unseen_readout_is_at_chance_when_features_are_class_codes_not_words():
    """Features that identify the class but carry no word geometry: the seen map still
    retrieves (it is a class probe, given more feature dimensions than classes, as the
    1,024-wide image rows have over 100 classes), the class-held-out map does not transfer."""
    rng = np.random.default_rng(2)
    codes = rng.normal(size=(CLASSES, 2 * CLASSES))
    feats, labels, _ = synthetic(noise=0.1, words=codes, seed=3)
    words = rng.normal(size=(CLASSES, DIM))  # unrelated to the codes
    assert seen_readout(feats, labels, [words])[0]["hit"].mean() > 0.9
    assert unseen_readout(feats, labels, [words])[0]["hit"].mean() < 0.15


def test_nomap_readout_needs_the_same_space_and_zscores_both_sides():
    rng = np.random.default_rng(4)
    words = rng.normal(size=(CLASSES, DIM))
    scale = np.ones(DIM)
    scale[0] = 1e3  # a massive dimension shared by images and words, as residuals have
    feats = {}
    for part, count in (("fit", 24), ("val", 10)):
        label = np.repeat(np.arange(CLASSES), count)
        rows = words[label] + 0.1 * rng.normal(size=(len(label), DIM))
        rows[:, 0] = rng.normal(size=len(label))  # the massive dimension carries no class
        feats[part] = (rows + 5.0) * scale
    table = words * scale
    table[:, 0] = rng.normal(size=CLASSES) * scale[0]
    val_labels = np.repeat(np.arange(CLASSES), 10)
    (same,) = nomap_readout(feats, val_labels, [table])
    assert same["hit"].mean() > 0.9
    rotation = np.linalg.qr(rng.normal(size=(DIM, DIM)))[0]
    rotated = {part: v @ rotation for part, v in feats.items()}
    (other,) = nomap_readout(rotated, val_labels, [table])
    assert other["hit"].mean() < 0.1


def test_permutations_have_no_fixed_point_and_tables_keep_the_real_first():
    perms = class_permutations(CLASSES, 4, 0)
    assert perms.shape == (4, CLASSES)
    assert not np.any(perms == np.arange(CLASSES))
    table = np.arange(CLASSES)[:, None].astype(float)
    tables = shuffled_tables(table, perms)
    np.testing.assert_array_equal(tables[0], table)
    np.testing.assert_array_equal(tables[1][:, 0], perms[0])


def test_first_layer_at_per_draw():
    curve = np.array([[0.1, 0.5, 0.9, 0.8], [0.1, 0.2, 0.3, 0.4]])
    np.testing.assert_array_equal(first_layer_at(curve, np.array([0.45, 0.45])), [1, -1])


def test_layer_interval_is_whole_layers_and_marks_unreached_draws():
    assert layer_interval(np.array([3] * 50 + [4] * 50)) == [3, 4]
    assert layer_interval(np.array([2] * 90 + [-1] * 10)) == [2, None]


def test_stream_calls_take_the_last_encoding_iteration_and_the_reading_pass():
    # Arm L at depth K: K encoding calls, then the reading pass; pass 1 is the K-th.
    for k in (1, 2, 3, 5):
        calls = [f"encode-{i}" for i in range(1, k + 1)] + ["read"]
        assert stream_calls(calls, ("pass1", "pass2"), k) == [f"encode-{k}", "read"]


def test_stream_calls_still_refuse_any_other_count():
    with pytest.raises(RuntimeError, match="expected 2 backbone calls, saw 3"):
        stream_calls(["a", "b", "c"], ("pass1", "pass2"), 1)
    with pytest.raises(RuntimeError, match="expected 4 backbone calls, saw 3"):
        stream_calls(["a", "b", "c"], ("pass1", "pass2"), 3)
    with pytest.raises(RuntimeError, match="expected 1 backbone calls, saw 2"):
        stream_calls(["a", "b"], ("single",), 1)
    with pytest.raises(ValueError, match="only a two-pass forward"):
        stream_calls(["a", "b"], ("single",), 2)
    assert stream_calls(["s"], ("single",), 1) == ["s"]
