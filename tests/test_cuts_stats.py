"""Attention-cut sets and their statistics (caption_attention_cuts.py, cuts_stats.py)."""

import json

import numpy as np
import pytest
from caption_attention_cuts import caption_and_eos, donor_indices, parse_cuts
from cuts_stats import depth, share_below, table


def test_parse_cuts_names_zero_based_layer_sets():
    cuts = parse_cuts(["prefix:2,4", "suffix:2", "window:2/2", "layer:3"], depth=4)
    assert cuts["none"] == ()
    assert cuts["prefix_4"] == (0, 1, 2, 3)
    assert cuts["suffix_2"] == (2, 3)
    assert cuts["window_0_2"] == (0, 1) and cuts["window_2_4"] == (2, 3)
    assert cuts["layer_3"] == (3,)
    assert cuts["prefix_2"] == (0, 1)
    with pytest.raises(ValueError):
        parse_cuts(["suffix:4"], depth=4)


def test_parse_cuts_rejects_a_prefix_past_the_depth():
    with pytest.raises(ValueError):
        parse_cuts(["prefix:5"], depth=4)


def test_donors_follow_the_manifest_or_the_next_sample():
    assert donor_indices([{"donor_index": 1}, {"donor_index": 0}]) == [1, 0]
    assert donor_indices([{}, {}, {}]) == [1, 2, 0]
    with pytest.raises(ValueError):
        donor_indices([{"donor_index": 0}, {"donor_index": 0}])


def test_caption_and_eos_splits_only_an_eos_terminal():
    import torch

    losses = torch.tensor([1.0, 2.0, 4.0, 0.5])
    assert caption_and_eos(losses, True) == (6.0, 0.5, 1.0)
    assert caption_and_eos(losses, False) == (6.5, 0.0, 1.0)


def _write(path, cuts, rows):
    header = {"header": {"cuts": cuts, "conditions": ["correct", "shuffled"], "depth": 4}}
    path.write_text("".join(json.dumps(x) + "\n" for x in [header, *rows]))


def _rows(n, effect, gap):
    rows = []
    for i in range(n):
        correct = {"none": [10.0, 0.1], **{k: [10.0 + v, 0.1] for k, v in effect.items()}}
        shuffled = {k: [v[0] + gap, 0.1] for k, v in correct.items()}
        rows.append(
            {"key": f"k{i:02d}", "caption_tokens": 5, "correct": correct, "shuffled": shuffled}
        )
    return rows


def test_table_reports_nll_increase_and_pairs_arms(tmp_path):
    cuts = {"none": [], "prefix_4": [0, 1, 2, 3]}
    _write(tmp_path / "a.jsonl", cuts, _rows(6, {"prefix_4": 1.0}, gap=2.0))
    _write(tmp_path / "b.jsonl", cuts, _rows(6, {"prefix_4": 3.0}, gap=2.0))
    out = table({"a": tmp_path / "a.jsonl", "b": tmp_path / "b.jsonl"}, [("a", "b")], 20, 0)
    increase = out["arms"]["a"]["cuts"]["prefix_4"]["nll_increase"]
    assert increase["value"] == pytest.approx(0.2)
    assert out["pairs"]["b - a"]["prefix_4"]["nll_increase"]["difference"] == pytest.approx(0.4)


def test_depth_puts_the_reading_effect_where_the_probe_is_low(tmp_path):
    windows = {"none": [], "window_0_2": [0, 1], "window_1_3": [1, 2], "window_2_4": [2, 3]}
    _write(
        tmp_path / "c.jsonl",
        windows,
        _rows(8, {"window_0_2": 2.0, "window_1_3": 0.0, "window_2_4": 0.0}, 1.0),
    )
    hits = {
        f"L{i:02d}": "".join("1" if j < 2 + 6 * (i >= 2) else "0" for j in range(10))
        for i in range(5)
    }
    (tmp_path / "c.json").write_text(json.dumps({"hit_by_layer": hits}))
    out = depth({"c": (tmp_path / "c.jsonl", tmp_path / "c.json")}, [], 0.9, 20, 0)
    arm = out["arms"]["c"]
    assert arm["layers_below"] == [0, 1]
    assert arm["share_below"]["value"] == pytest.approx(1.0)


def test_share_below_weights_layers_under_the_threshold():
    reading = np.array([[1.0, 1.0, 2.0]])
    probe = np.array([[0.1, 0.95, 1.0]])
    assert share_below(reading, probe, 0.9)[0] == pytest.approx(0.25)
