"""The campaign evaluation statistics (devtools/eval_stats.py), on synthetic data."""

import json

import numpy as np
import pytest
from eval_stats import (
    auroc,
    capeval_paired_difference,
    capeval_summary,
    caption_stats,
    clustered_auroc,
    compare,
    is_looping,
    load_judge_passes,
    paired_mean_difference,
    paired_ratio_difference,
    summarize,
)


def test_auroc_matches_pairwise_counting_with_ties():
    rng = np.random.default_rng(0)
    scores = rng.integers(0, 5, size=200).astype(float)
    labels = rng.integers(0, 2, size=200)
    pos, neg = scores[labels == 1], scores[labels == 0]
    expected = np.mean([(p > n) + 0.5 * (p == n) for p in pos for n in neg])
    assert auroc(scores, labels) == pytest.approx(expected)
    assert auroc(np.arange(4.0), np.array([0, 0, 1, 1])) == 1.0


def test_clustered_auroc_reports_items_and_images():
    scores = np.array([0.1, 0.9, 0.2, 0.8])
    out = clustered_auroc(scores, np.array([0, 1, 0, 1]), ["a", "a", "b", "b"], draws=50)
    assert out["value"] == 1.0 and out["n_items"] == 4 and out["n_images"] == 2


def test_paired_bootstrap_cancels_shared_image_difficulty():
    rng = np.random.default_rng(1)
    difficulty = rng.normal(0, 5, size=500)
    a = difficulty + rng.normal(0, 0.1, size=500)
    b = difficulty + 0.3 + rng.normal(0, 0.1, size=500)
    out = paired_mean_difference(a, b, draws=2000)
    assert out["difference"] == pytest.approx(0.3, abs=0.03)
    assert out["excludes_zero"] and out["ci95"][1] - out["ci95"][0] < 0.05


def test_paired_ratio_difference_is_token_weighted():
    num_a, den_a = np.array([1.0, 3.0]), np.array([1.0, 3.0])
    num_b, den_b = np.array([2.0, 3.0]), np.array([1.0, 3.0])
    out = paired_ratio_difference(num_a, den_a, num_b, den_b, draws=100)
    assert out["difference"] == pytest.approx(5 / 4 - 4 / 4)


def _passes(yes_by_pass: list[list[int]], total: int = 10) -> dict[str, np.ndarray]:
    counts = [[[y, total - y - 2, total] for y in row] for row in yes_by_pass]
    return {
        "images": np.asarray([f"img{i}" for i in range(len(yes_by_pass[0]))]),
        "counts": np.asarray(counts, dtype=float),
    }


def test_capeval_two_level_bootstrap_widens_with_judge_noise():
    stable = _passes([[6] * 100, [6] * 100, [6] * 100])
    noisy = _passes([[4] * 100, [6] * 100, [8] * 100])
    s, n = capeval_summary(stable, draws=500), capeval_summary(noisy, draws=500)
    assert s["P"]["mean_over_passes"] == pytest.approx(75.0)
    assert s["C"]["mean_over_passes"] == pytest.approx(80.0)
    assert s["P"]["pass_spread"] == 0 and n["P"]["pass_spread"] > 0
    width = lambda d: d["P"]["ci95_two_level"][1] - d["P"]["ci95_two_level"][0]  # noqa: E731
    assert width(n) > width(s)
    diff = capeval_paired_difference(stable, noisy, draws=500)
    assert diff["P"]["difference"] == pytest.approx(0.0, abs=1e-9)
    assert not diff["P"]["excludes_zero"] and diff["passes"] == [3, 3]


def test_judge_passes_prefer_compact_verdicts_and_accept_the_old_layout(tmp_path):
    row = {"image_id": "a.jpg", "status": "ok", "yes1": 3, "no1": 1, "total1": 5}
    for k in (1, 2):
        (tmp_path / "new" / f"pass-{k}").mkdir(parents=True)
        (tmp_path / "new" / f"pass-{k}" / "verdicts.jsonl").write_text(json.dumps(row) + "\n")
    (tmp_path / "old").mkdir()
    (tmp_path / "old" / "evaluate.jsonl").write_text(json.dumps(row) + "\n")
    assert load_judge_passes(tmp_path / "new")["counts"].shape == (2, 1, 3)
    assert load_judge_passes(tmp_path / "old")["counts"].shape == (1, 1, 3)


def test_caption_stats_counts_caps_and_loops():
    looping = "the cat sat on the mat and " * 8
    captions = {"a": "A short caption.", "b": looping}
    out = caption_stats(captions, {"a": 4, "b": 2048}, 2048)
    assert out["at_cap"] == 1 and out["looping"] == 1
    assert is_looping(looping) and not is_looping("the cat sat on the mat and " * 4)


def _coco(path, shift: float):
    rows = [
        {
            "key": f"{i:03d}",
            "target_tokens": 11,
            "correct_nll_sum": 20.0 + i % 3,
            "shuffled_nll_sum": 25.0 + shift + i % 3,
            "blank_nll_sum": 24.0 + i % 3,
            "correct_eos_nll": 2.0,
            "shuffled_eos_nll": 2.0,
            "blank_eos_nll": 2.0,
        }
        for i in range(30)
    ]
    path.write_text(json.dumps({"rows": rows}))


def test_summarize_and_compare_read_the_tier_a_layout(tmp_path):
    a, b = tmp_path / "a", tmp_path / "b"
    for directory, shift in ((a, 0.0), (b, 1.0)):
        directory.mkdir()
        _coco(directory / "coco1000.json", shift)
    summary = summarize(a)
    assert summary["coco1000"]["primary"] == "caption_token"
    assert summary["coco1000"]["caption_token"]["gap_shuffled"] == pytest.approx(5.0 / 10)
    assert summary["coco1000"]["with_eos"]["gap_shuffled"] == pytest.approx(5.0 / 11)
    diff = compare(a, b, draws=200)
    assert diff["coco1000"]["caption_token"]["gap_shuffled"]["difference"] == pytest.approx(0.1)
    assert diff["coco1000"]["caption_token"]["nll_correct"]["difference"] == pytest.approx(0.0)


def test_decide_applies_the_seed_spread_rule(tmp_path):
    from eval_stats import decide

    def arm(name, shifts):
        dirs = []
        for seed, shift in enumerate(shifts):
            directory = tmp_path / f"{name}-{seed}"
            directory.mkdir()
            _coco(directory / "coco1000.json", shift)
            dirs.append(directory)
        return dirs

    a = arm("a", [0.0, 0.1])
    out = decide(a, arm("b", [3.0, 3.1]), draws=200)
    gap = out["metrics"]["coco1000.caption_token.gap_shuffled"]
    assert gap["difference"] == pytest.approx(0.3) and gap["seed_spread"] == pytest.approx(0.01)
    assert gap["verdict"] == "counts"
    close = decide(a, arm("c", [0.12, 0.2]), draws=200)
    assert close["metrics"]["coco1000.caption_token.gap_shuffled"]["verdict"] in (
        "noise",
        "add a seed",
    )


def _pope(path, shift, text_reference=True):
    rng = np.random.default_rng(0)
    rows = []
    for i in range(60):
        label = i % 2
        row = {
            "key": f"q{i}",
            "image_key": f"img{i // 6}",
            "label": label,
            "llr": float(rng.normal(label * shift)),
            "logp_image": float(rng.normal(label)),
        }
        if text_reference:
            row["llr_text"] = float(rng.normal(label * 2 * shift))
        rows.append(row)
    path.parent.mkdir(parents=True)
    path.write_text("".join(json.dumps(r) + "\n" for r in rows))


def test_compare_pairs_every_pope_score_both_dirs_hold(tmp_path):
    a, b, old = tmp_path / "a", tmp_path / "b", tmp_path / "old"
    _pope(a / "likelihood" / "pope.jsonl", 0.0)
    _pope(b / "likelihood" / "pope.jsonl", 1.0)
    _pope(old / "likelihood" / "pope.jsonl", 1.0, text_reference=False)
    diff = compare(a, b, draws=200)
    assert set(diff) >= {"pope", "pope_logp_image", "pope_llr_text"}
    assert diff["pope_logp_image"]["difference"] == pytest.approx(0.0)
    assert diff["pope_llr_text"]["difference"] > diff["pope"]["difference"] > 0
    # A pope.jsonl from before the text-only reference keeps its llr and logp_image.
    diff = compare(a, old, draws=200)
    assert "pope_llr_text" not in diff
    assert diff["pope"]["difference"] > 0 and "pope_logp_image" in diff
