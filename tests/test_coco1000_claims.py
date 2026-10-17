import json

import numpy as np
import pytest

from devtools.coco1000_claims import load_rows, markdown, summarize


def scorer_rows(rng, eos_cost, shuffle_cost, with_eos=True):
    """paper_heldout_score.py rows: caption tokens cost 1 nat (+shuffle_cost when shuffled)."""
    rows = []
    for key in range(40):
        n = int(rng.integers(5, 15))
        row = {"key": str(key), "donor_key": "0", "target_tokens": n}
        for condition, extra in (("correct", 0.0), ("shuffled", shuffle_cost), ("blank", 0.5)):
            caption = (n - 1) * (1.0 + extra) + rng.normal(0, 0.01)
            eos = eos_cost[condition] if with_eos else 1.0 + extra
            row[f"{condition}_nll_sum"] = caption + eos
            if with_eos:
                row[f"{condition}_eos_nll"] = eos
        rows.append(row)
    return {"checkpoint": "ckpt", "rows": rows}


def test_eos_artifact_reverses_a_shuffle_gap_claim(tmp_path):
    rng = np.random.default_rng(0)
    # a: small caption-token shuffle gap but an EOS that costs much more when shuffled;
    # b: larger caption-token shuffle gap, flat EOS. With EOS a looks better.
    a = scorer_rows(rng, {"correct": 5.0, "shuffled": 30.0, "blank": 5.0}, 0.1)
    b = scorer_rows(rng, {"correct": 5.0, "shuffled": 5.0, "blank": 5.0}, 0.5)
    (tmp_path / "a.json").write_text(json.dumps(a))
    # b in eos_decomp.py format, to cover both readers
    b_decomp = {
        "checkpoint": "ckpt-b",
        "rows": [
            {
                "key": r["key"],
                "n": r["target_tokens"],
                "sum": [r[f"{c}_nll_sum"] for c in ("correct", "shuffled", "blank")],
                "eos": [r[f"{c}_eos_nll"] for c in ("correct", "shuffled", "blank")],
            }
            for r in reversed(b["rows"])
        ],
    }
    (tmp_path / "b.json").write_text(json.dumps(b_decomp))
    config = {
        "arms": {"a": {"path": "a.json"}, "b": {"path": "b.json"}},
        "claims": [
            {
                "id": "C1",
                "draft": "a beats b",
                "a": "b",
                "b": "a",
                "metric": "shuffle_gap",
                "draft_sign": 1,
            },
            {
                "id": "C2",
                "draft": "a reads blanks more",
                "a": "b",
                "b": "a",
                "metric": "blank_gap",
                "draft_sign": 1,
            },
            {
                "id": "C3",
                "draft": "blank gaps equal",
                "a": "b",
                "b": "a",
                "metric": "blank_gap",
                "draft_sign": 0,
            },
        ],
    }
    summary = summarize(config, tmp_path)
    shuffle, blank, equal = summary["claims"]
    assert shuffle["with_eos"]["difference"] > 0 and shuffle["with_eos"]["ci95"][0] > 0
    assert shuffle["caption_tokens"]["difference"] == pytest.approx(-0.4, abs=0.01)
    assert shuffle["status"] == "reversed"
    assert blank["status"] == "unsupported"
    assert equal["status"] == "holds"
    assert summary["arms"]["a"]["caption_tokens"]["shuffle_gap"]["value"] == pytest.approx(
        0.1, abs=0.01
    )
    assert "| C1 |" in markdown(summary)


def test_rows_without_eos_keep_all_tokens(tmp_path):
    data = scorer_rows(np.random.default_rng(1), {}, 0.2, with_eos=False)
    (tmp_path / "x.json").write_text(json.dumps(data))
    arm = load_rows(tmp_path / "x.json")
    assert not arm["has_eos"]
    summary = summarize({"arms": {"x": {"path": "x.json"}}, "claims": []}, tmp_path)
    row = summary["arms"]["x"]
    assert row["caption_tokens"]["nll"] == row["with_eos"]["nll"]


def test_different_image_sets_are_refused(tmp_path):
    rng = np.random.default_rng(2)
    a = scorer_rows(rng, {"correct": 1.0, "shuffled": 1.0, "blank": 1.0}, 0.1)
    b = scorer_rows(rng, {"correct": 1.0, "shuffled": 1.0, "blank": 1.0}, 0.1)
    b["rows"] = b["rows"][:-1]
    (tmp_path / "a.json").write_text(json.dumps(a))
    (tmp_path / "b.json").write_text(json.dumps(b))
    config = {"arms": {"a": {"path": "a.json"}, "b": {"path": "b.json"}}, "claims": []}
    with pytest.raises(ValueError, match="different image set"):
        summarize(config, tmp_path)
