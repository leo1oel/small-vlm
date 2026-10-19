"""Bootstrap statistics over geometry_eval.py's saved features (devtools/geometry_stats.py)."""

import json

import numpy as np
import pytest
import torch
from geometry_eval import dispersion, linear_cka, save_geometry_features
from geometry_stats import (
    draw_counts,
    half_counts,
    spearman,
    summarize,
    weighted_cka,
    weighted_kappa,
    weighted_omega,
)


def _resampled(counts: np.ndarray) -> np.ndarray:
    return np.repeat(np.arange(len(counts)), counts.astype(int))


def _debiased_hsic(k: np.ndarray, ell: np.ndarray) -> float:
    """Song et al.'s unbiased HSIC with the diagonal and the same-image entries zeroed."""
    n = len(k)
    one = np.ones(n)
    return float(
        (
            np.trace(k @ ell)
            + (one @ k @ one) * (one @ ell @ one) / ((n - 1) * (n - 2))
            - 2.0 * (one @ k @ ell @ one) / (n - 2)
        )
        / (n * (n - 3))
    )


def test_weighted_omega_never_pairs_two_copies_of_one_image():
    rng = np.random.default_rng(0)
    images, per = 12, 3
    owner = np.repeat(np.arange(images), per)
    tokens = (rng.normal(size=(images * per, 6)) + 0.5).astype(np.float32)
    counts = np.vstack([np.ones(images), rng.multinomial(images, np.ones(images) / images)])
    got = weighted_omega(tokens, owner, counts)
    assert got[0] == pytest.approx(dispersion(torch.from_numpy(tokens))["omega"], rel=1e-2)
    rows, copies = [], []
    for image, count in enumerate(counts[1].astype(int)):
        for copy in range(count):
            for row in np.flatnonzero(owner == image):
                rows.append(row)
                copies.append((image, copy))
    rows = np.asarray(rows)
    unit = tokens[rows] / np.linalg.norm(tokens[rows], axis=1, keepdims=True)
    cosine = unit @ unit.T
    image_of = np.asarray([c[0] for c in copies])
    copy_id = np.asarray([hash(c) for c in copies])
    allowed = (rows[:, None] != rows[None, :]) & (
        (image_of[:, None] != image_of[None, :]) | (copy_id[:, None] == copy_id[None, :])
    )
    assert got[1] == pytest.approx(cosine[allowed].std(), rel=1e-4)


def test_weighted_kappa_and_debiased_cka_match_the_explicit_subsets():
    rng = np.random.default_rng(1)
    norms = rng.uniform(1, 3, size=40)
    x, y = rng.normal(size=(40, 5)), rng.normal(size=(40, 4))
    y[:, :2] += x[:, :2]
    counts = draw_counts(40, 3, seed=7)
    kappa, mean = weighted_kappa(norms, counts)
    for row in range(4):
        pick = _resampled(counts[row])
        assert kappa[row] == pytest.approx(norms[pick].std() / norms[pick].mean())
        assert mean[row] == pytest.approx(norms[pick].mean())
    halves = half_counts(40, 3, seed=7)
    assert (halves[1:].sum(1) == 20).all()
    cka = weighted_cka(x, y, halves)
    for row in range(4):
        pick = np.flatnonzero(halves[row])
        k, ell = x[pick] @ x[pick].T, y[pick] @ y[pick].T
        np.fill_diagonal(k, 0.0)
        np.fill_diagonal(ell, 0.0)
        expected = _debiased_hsic(k, ell) / np.sqrt(_debiased_hsic(k, k) * _debiased_hsic(ell, ell))
        assert cka[row] == pytest.approx(expected)
    # Without duplicates the debiased CKA stays close to the biased one on related spaces.
    assert abs(cka[0] - linear_cka(x, y)) < 0.15


def test_spearman_ranks_arms_per_draw():
    xs = np.array([[1.0, 2.0, 3.0, 4.0], [4.0, 3.0, 2.0, 1.0]])
    ys = np.array([[10.0, 20.0, 30.0, 40.0], [10.0, 20.0, 30.0, 40.0]])
    assert spearman(xs, ys).tolist() == pytest.approx([1.0, -1.0])


def _write_arm(directory, rng, keys, shift):
    n, d, k = len(keys), 6, 4
    names = ["L00", "L01", "L02"]
    pooled = {name: rng.normal(size=(n, d)) for name in names}
    caption = {name: pooled[name] @ rng.normal(size=(d, d)) + shift for name in names}
    tokens = {
        kind: {name: rng.normal(size=(n * k, d)).astype(np.float16) + shift for name in names}
        for kind in ("image", "caption")
    }
    tokens["message"] = {name: rng.normal(size=(n * k, d)).astype(np.float16) for name in names[1:]}
    owner = np.repeat(np.arange(n), k).tolist()
    directory.mkdir()
    save_geometry_features(
        directory / "geometry_features.npz",
        keys=keys,
        names=names,
        pooled_image=pooled,
        pooled_caption=caption,
        tokens=tokens,
        token_owner={"image": owner, "caption": owner, "message": owner},
        intra={name: rng.uniform(size=n).tolist() for name in names},
        per_image={
            "write": rng.uniform(size=(n, 2)),
            "attention_image_mass": rng.uniform(size=(n, 2)),
            "image_output_over_residual": rng.uniform(size=(n, 2)),
        },
    )
    hits = {name: "".join(rng.choice(["0", "1"], size=20)) for name in names}
    (directory / "centroid_correct.json").write_text(json.dumps({"hit_by_layer": hits}))


def test_summarize_pairs_arms_on_the_same_image_draws(tmp_path):
    rng = np.random.default_rng(2)
    keys = [f"k{i}" for i in range(12)]
    arms = {}
    recaps = {}
    for index, name in enumerate(("a", "b", "c")):
        _write_arm(tmp_path / name, rng, keys, shift=float(index))
        arms[name] = tmp_path / name
        rows = [
            {"key": f"r{i}", "target_tokens": 10, "image": 20.0, "shuffled": 20.0 + i + index}
            for i in range(8)
        ]
        recaps[name] = tmp_path / f"{name}.jsonl"
        recaps[name].write_text("".join(json.dumps(r) + "\n" for r in rows))
    out = summarize(arms, {}, recaps, [("a", "b")], "L01-L02", draws=50, seed=3)
    entry = out["arms"]["a"]
    assert set(entry["reading"]) >= {"cka_matched", "omega_image", "write", "kappa_trimmed_image"}
    low, high = entry["reading"]["omega_image"]["ci95"]
    assert low <= entry["reading"]["omega_image"]["value"] <= high
    pair = out["pairs"]["b - a"]["recap_gap_shuffled"]
    # The two arms' per-image gaps differ by exactly one per image: zero-width interval.
    assert pair["difference"] == pytest.approx(0.1)
    assert pair["ci95"] == pytest.approx([0.1, 0.1])
    assert out["spearman_vs_recap_gap_shuffled"]["arms"] == ["a", "b", "c"]


def test_centroid_only_arms_get_per_layer_intervals_and_paired_differences(tmp_path):
    images = [f"val/{i}.JPEG" for i in range(8)]
    hits = {
        "step0": {"L00": "11110000", "T28": "11111111", "tower": "11111100"},
        "late": {"L00": "11100000", "T28": "11111110", "tower": "11111100"},
    }
    arms = {}
    for name, by_layer in hits.items():
        arms[name] = tmp_path / name
        arms[name].mkdir()
        (arms[name] / "centroid_correct.json").write_text(
            json.dumps({"val_images": images, "hit_by_layer": by_layer})
        )

    out = summarize(arms, {}, {}, [("step0", "late")], "L00-L00", draws=200, seed=0)

    assert out["arms"]["late"]["centroid_accuracy"]["T28"]["value"] == pytest.approx(7 / 8)
    assert out["arms"]["late"]["centroid_best"]["layer"] == "L00"
    pair = out["pairs"]["late - step0"]["centroid_accuracy"]
    assert pair["T28"]["difference"] == pytest.approx(-1 / 8)
    # Identical hits give an exactly zero paired difference on every draw.
    assert pair["tower"]["ci95"] == [0.0, 0.0]
    (arms["late"] / "centroid_correct.json").write_text(
        json.dumps({"val_images": images[::-1], "hit_by_layer": hits["late"]})
    )
    with pytest.raises(ValueError, match="different validation images"):
        summarize(arms, {}, {}, [], "L00-L00", draws=10, seed=0)
    (tmp_path / "empty").mkdir()
    with pytest.raises(FileNotFoundError, match="neither"):
        summarize({"empty": tmp_path / "empty"}, {}, {}, [], "L00-L00", draws=10, seed=0)
