"""The campaign evaluation statistics (devtools/eval_stats.py), on synthetic data."""

import json
from collections.abc import Iterator
from pathlib import Path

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


def _coco(path, shift: float, last: tuple[float, float, float] | None = None):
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
    if last is not None:  # the content split: the last non-EOS target's NLL per condition
        for row in rows:
            row["content_tokens"] = 9
            for c, value in zip(("correct", "shuffled", "blank"), last, strict=True):
                row[f"{c}_last_nll"] = value
                row[f"{c}_content_nll_sum"] = row[f"{c}_nll_sum"] - 2.0 - value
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


def test_content_token_summary_and_compare(tmp_path):
    a, b = tmp_path / "a", tmp_path / "b"
    for directory, shift in ((a, 0.0), (b, 1.0)):
        directory.mkdir()
        _coco(directory / "coco1000.json", shift, last=(1.0, 2.0 + shift, 1.5))
    summary = summarize(a)["coco1000"]
    assert summary["primary"] == "caption_token"
    # Content tokens: 11 targets minus EOS minus the last word, 9 per caption.
    assert summary["content_token"]["nll_correct"] == pytest.approx(18.0 / 9)
    assert summary["content_token"]["gap_shuffled"] == pytest.approx(4.0 / 9)
    assert summary["content_token"]["gap_blank"] == pytest.approx(3.5 / 9)
    assert summary["caption_token"]["gap_shuffled"] == pytest.approx(5.0 / 10)
    diff = compare(a, b, draws=200)["coco1000"]["content_token"]
    assert diff["gap_shuffled"]["difference"] == pytest.approx(0.0)
    assert diff["nll_correct"]["difference"] == pytest.approx(0.0)
    from eval_stats import HEADLINE, HEADLINE_COMPARE

    names = [name for name, _ in HEADLINE]
    assert names.index("coco1000.content_token.nll_correct") < names.index("recap256.nll_image")
    assert "coco1000.content_token.gap_shuffled" in HEADLINE_COMPARE


def test_summary_of_the_committed_tier_a_is_unchanged(tmp_path):
    """The committed tier_a.json's COCO-1000 section, from rows scored before the
    content split, comes out bit-for-bit; with the split added to those rows, every
    existing number is still identical and only content_token is new."""
    import gzip
    import shutil

    committed = (
        Path(__file__).resolve().parents[1]
        / "experiments/2026-10-14-p0-capeval-rejudge-2048/results/control-fp32-2048"
    )
    expected = json.loads((committed / "tier_a.json").read_text())["coco1000"]
    shutil.copy(committed / "coco1000.json.gz", tmp_path / "coco1000.json.gz")
    assert summarize(tmp_path)["coco1000"] == expected
    with gzip.open(committed / "coco1000.json.gz", "rt") as handle:
        data = json.load(handle)
    for row in data["rows"]:
        row["content_tokens"] = row["target_tokens"] - 2
        for c in ("correct", "shuffled", "blank"):
            rest = row[f"{c}_nll_sum"] - row[f"{c}_eos_nll"]
            row[f"{c}_last_nll"] = 0.25 * rest
            row[f"{c}_content_nll_sum"] = rest - 0.25 * rest
    split = tmp_path / "split"
    split.mkdir()
    (split / "coco1000.json").write_text(json.dumps(data))
    out = summarize(split)["coco1000"]
    assert {k: out[k] for k in expected} == expected
    assert set(out) - set(expected) == {"content_token"}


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


def _tier_a(directory, *, nll=0.0, gap=0.0, yes=6, flips=0, no_period=None, pope=0.0):
    """A synthetic tier-A dir: COCO-1000, ReCap-256, three judge passes, the likelihood
    suite (ImageNet-100 with an optional period-free field) and POPE."""
    directory.mkdir()
    _coco(directory / "coco1000.json", gap, last=(1.0, 2.0, 1.5))
    rows = json.loads((directory / "coco1000.json").read_text())["rows"]
    for i, row in enumerate(rows):
        for c in ("correct", "shuffled", "blank"):
            row[f"{c}_nll_sum"] += nll * (1 + i % 2)
            row[f"{c}_content_nll_sum"] += nll * (1 + i % 2)
    (directory / "coco1000.json").write_text(json.dumps({"rows": rows}))
    recap = [
        {"key": f"r{i}", "target_tokens": 20, "image": 30.0 + nll * i % 5, "shuffled": 35.0 + gap}
        for i in range(25)
    ]
    (directory / "recap256.jsonl").write_text("".join(json.dumps(r) + "\n" for r in recap))
    rng = np.random.default_rng(1)
    for k in (1, 2, 3):
        (directory / "judge" / f"pass-{k}").mkdir(parents=True)
        verdicts = [
            {
                "image_id": f"img{i}",
                "status": "ok",
                "yes1": int(yes + rng.integers(0, 2)),
                "no1": 2,
                "total1": 12,
            }
            for i in range(40)
        ]
        (directory / "judge" / f"pass-{k}" / "verdicts.jsonl").write_text(
            "".join(json.dumps(v) + "\n" for v in verdicts)
        )
    likelihood = directory / "likelihood"
    likelihood.mkdir()
    crepe = [{"key": f"s{i}", "correct": int(i % 3 != 0 or i < flips)} for i in range(90)]
    (likelihood / "sugarcrepe.jsonl").write_text("".join(json.dumps(r) + "\n" for r in crepe))
    imagenet = []
    for i in range(50):
        row = {"key": f"n{i}", "correct": int(i % 4 == 0 or i < flips)}
        if no_period is not None:
            row["correct_no_period"] = int(i % 3 == 0 or i < no_period)
        imagenet.append(row)
    (likelihood / "imagenet100_zeroshot.jsonl").write_text(
        "".join(json.dumps(r) + "\n" for r in imagenet)
    )
    pope_rows = [
        {
            "key": f"q{i}",
            "image_key": f"img{i // 6}",
            "label": i % 2,
            "llr": float((i % 2) * pope + np.sin(i)),
            "logp_image": float(np.cos(i) + (i % 2)),
            "llr_text": float(np.sin(2 * i) + (i % 2) * 2 * pope),
        }
        for i in range(60)
    ]
    (likelihood / "pope.jsonl").write_text("".join(json.dumps(r) + "\n" for r in pope_rows))
    return directory


def _entries(value, path: tuple[str, ...] = ()) -> Iterator[tuple[tuple[str, ...], dict]]:
    """Every {difference, ci95} entry of a compare-shaped output, by its key path."""
    if isinstance(value, dict):
        if "difference" in value and "ci95" in value:
            yield path, value
        for key, child in value.items():
            yield from _entries(child, (*path, key))


def test_contrast_with_weights_minus_one_plus_one_is_compare(tmp_path):
    from eval_stats import contrast

    a = _tier_a(tmp_path / "a", no_period=10)
    b = _tier_a(tmp_path / "b", nll=0.3, gap=1.0, yes=7, flips=8, no_period=20, pope=1.0)
    expected = dict(_entries(compare(a, b, draws=300)))
    actual = dict(_entries(contrast([a, b], [-1.0, 1.0], draws=300)))
    assert set(actual) == set(expected)
    assert ("imagenet100_zeroshot_no_period",) in actual
    for path, entry in expected.items():
        assert actual[path]["difference"] == entry["difference"], path
        assert actual[path]["ci95"] == entry["ci95"], path


def test_compare_skips_the_period_free_field_unless_both_dirs_hold_it(tmp_path):
    a = _tier_a(tmp_path / "a", no_period=10)
    b = _tier_a(tmp_path / "b", flips=8)
    diff = compare(a, b, draws=200)
    assert "imagenet100_zeroshot" in diff and "imagenet100_zeroshot_no_period" not in diff


def test_interaction_is_the_difference_of_the_two_rows_paired_differences(tmp_path):
    from eval_stats import interaction

    a = _tier_a(tmp_path / "a", no_period=5)
    b = _tier_a(tmp_path / "b", nll=0.2, gap=0.5, yes=7, flips=6, no_period=15, pope=0.5)
    c = _tier_a(tmp_path / "c", nll=0.1, gap=1.0, yes=6, flips=3, no_period=10, pope=1.0)
    d = _tier_a(tmp_path / "d", nll=0.6, gap=2.0, yes=8, flips=20, no_period=30, pope=2.0)
    out = interaction(a, b, c, d, draws=300)
    assert out["contrast"] == "(D - C) - (B - A)"
    first, second = (
        dict(_entries(compare(a, b, draws=300))),
        dict(_entries(compare(c, d, draws=300))),
    )
    entries = dict(_entries(out))
    assert set(entries) == set(first)
    for path, entry in entries.items():
        expected = second[path]["difference"] - first[path]["difference"]
        assert entry["difference"] == pytest.approx(expected, abs=1e-9), path
        low, high = entry["ci95"]
        assert low <= high, path
    # The same pair in both rows: the factors add exactly. Only CAPEval keeps an
    # interval, since each arm draws its own judge pass per sampled image.
    same = dict(_entries(interaction(a, b, a, b, draws=300)))
    for path, entry in same.items():
        assert entry["difference"] == pytest.approx(0.0, abs=1e-12), path
        if path[0] != "capeval":
            assert entry["ci95"] == pytest.approx([0.0, 0.0], abs=1e-12), path
