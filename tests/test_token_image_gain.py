"""N6 token alignment and deficit shares (devtools/token_image_gain.py)."""

import numpy as np
import pytest
from token_image_gain import aligned, summarize_gain


def test_aligned_keeps_the_shared_targets_without_the_terminal():
    teacher = {
        "a": {
            "ids": np.array([5, 6, 7, 99]),  # newline-merged terminal
            "nll_right": np.array([1.0, 1.0, 1.0, 1.0]),
            "nll_shuffled": np.array([3.0, 1.0, 2.0, 9.0]),
        },
        "b": {"ids": np.array([1]), "nll_right": np.array([1.0]), "nll_shuffled": np.array([1.0])},
    }
    native = {
        "a": {"ids": np.array([5, 6, 7, 8, 2]), "nll_right": np.array([2.0, 1.5, 1.0, 4.0, 9.0])},
        "b": {"ids": np.array([1, 2]), "nll_right": np.array([1.0, 1.0])},
    }
    keys, gains, deficits = aligned(teacher, native)
    assert keys == ["a"]
    assert gains[0].tolist() == [2.0, 0.0, 1.0]
    assert deficits[0].tolist() == [1.0, 0.5, 0.0]


def test_the_top_gain_share_counts_the_deficit_on_high_gain_tokens():
    rng = np.random.default_rng(0)
    gains = [rng.normal(size=50) for _ in range(40)]
    # The deficit sits only on tokens above the 80th gain percentile.
    threshold = np.quantile(np.concatenate(gains), 0.8)
    deficits = [np.where(g >= threshold, 1.0, 0.0) for g in gains]
    out = summarize_gain(gains, deficits, draws=50, seed=1)
    assert out["share_of_deficit_in_top20"]["value"] == pytest.approx(1.0)
    assert out["share_of_positive_deficit_in_top20"]["value"] == pytest.approx(1.0)
    assert out["top20_token_share"]["value"] == pytest.approx(0.2, abs=0.01)
    assert out["quintiles"][4]["deficit_share"]["value"] == pytest.approx(1.0)


def test_the_positive_share_stays_defined_when_the_native_model_is_better_overall():
    gains = [np.array([0.0, 0.1, 0.2, 0.3, 5.0])] * 10
    deficits = [np.array([-1.0, -1.0, -1.0, -1.0, 0.5])] * 10  # total deficit negative
    out = summarize_gain(gains, deficits, draws=20, seed=0)
    assert out["mean_deficit"]["value"] < 0
    assert out["share_of_positive_deficit_in_top20"]["value"] == pytest.approx(1.0)
