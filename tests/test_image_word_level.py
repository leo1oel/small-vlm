"""The word-level readouts of devtools/image_word_level.py on synthetic features."""

import numpy as np
from image_word_level import (
    ALPHAS,
    FOLDS,
    apply_map,
    centred_scores,
    first_layer_at,
    nomap_readout,
    ridge_maps,
    seen_readout,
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
    seen = seen_readout(feats, labels, words)
    unseen = unseen_readout(feats, labels, words)
    assert seen["hit"].mean() > 0.95 and seen["alpha"] in ALPHAS
    assert unseen["hit"].mean() > 0.9 and len(unseen["alpha"]) == FOLDS
    assert seen["cos"].mean() > 0.9


def test_unseen_readout_is_at_chance_when_features_are_class_codes_not_words():
    """Features that identify the class but carry no word geometry: the seen map still
    retrieves (it is a class probe, given more feature dimensions than classes, as the
    1,024-wide image rows have over 100 classes), the class-held-out map does not transfer."""
    rng = np.random.default_rng(2)
    codes = rng.normal(size=(CLASSES, 2 * CLASSES))
    feats, labels, _ = synthetic(noise=0.1, words=codes, seed=3)
    words = rng.normal(size=(CLASSES, DIM))  # unrelated to the codes
    assert seen_readout(feats, labels, words)["hit"].mean() > 0.9
    assert unseen_readout(feats, labels, words)["hit"].mean() < 0.15


def test_nomap_readout_needs_the_same_space():
    rng = np.random.default_rng(4)
    words = rng.normal(size=(CLASSES, DIM))
    label = np.repeat(np.arange(CLASSES), 10)
    same = words[label] + 0.1 * rng.normal(size=(len(label), DIM)) + 5.0
    assert nomap_readout(same, label, words)["hit"].mean() > 0.95
    rotated = same @ np.linalg.qr(rng.normal(size=(DIM, DIM)))[0]
    assert nomap_readout(rotated, label, words)["hit"].mean() < 0.1


def test_first_layer_at_per_draw():
    curve = np.array([[0.1, 0.5, 0.9, 0.8], [0.1, 0.2, 0.3, 0.4]])
    np.testing.assert_array_equal(first_layer_at(curve, np.array([0.45, 0.45])), [1, -1])
