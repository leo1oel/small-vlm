import importlib.util
import sys
from pathlib import Path

import torch

DEVTOOLS = Path(__file__).parents[1] / "devtools"
sys.path.insert(0, str(DEVTOOLS))
_SPEC = importlib.util.spec_from_file_location(
    "mmvp_native_fusion_window", DEVTOOLS / "mmvp_native_fusion_window.py"
)
assert _SPEC and _SPEC.loader
fusion = importlib.util.module_from_spec(_SPEC)
sys.modules[_SPEC.name] = fusion
_SPEC.loader.exec_module(fusion)


def test_mmvp_prompt_matches_pinned_lmms_eval_format():
    row = {
        "Index": 1,
        "Question": "Open or closed?",
        "Options": "(a) Open (b) Closed",
        "Correct Answer": "(a)",
    }
    assert fusion.mmvp_prompt(row) == (
        "Open or closed?\nA. Open\nB. Closed\n"
        "Answer with the option's letter from the given choices directly."
    )
    assert fusion.mmvp_target(row) == "A"


def test_pair_validation_requires_adjacent_opposite_examples():
    rows = [
        {"Index": 1, "Question": "Q", "Options": "(a) x (b) y", "Correct Answer": "(a)"},
        {"Index": 2, "Question": "Q", "Options": "(a) x (b) y", "Correct Answer": "(b)"},
    ]
    fusion.validate_mmvp_pairs(rows)
    rows[1]["Question"] = "different"
    try:
        fusion.validate_mmvp_pairs(rows)
    except ValueError as error:
        assert "question/options" in str(error)
    else:
        raise AssertionError("mismatched pair was accepted")


def test_bool_mask_removes_only_text_query_to_image_key_edges():
    base = torch.ones(1, 1, 4, 4, dtype=torch.bool).tril()
    image = torch.tensor([[1, 1, 0, 0]], dtype=torch.bool)
    valid = torch.ones_like(image)
    changed, count, kind = fusion.remove_text_to_image_edges(base, image, valid)
    assert kind == "bool_true_is_allowed"
    assert count == 4
    assert not changed[0, 0, 2, 0] and not changed[0, 0, 2, 1]
    assert not changed[0, 0, 3, 0] and not changed[0, 0, 3, 1]
    difference = base ^ changed
    target = (~image)[:, None, :, None] & image[:, None, None, :]
    assert torch.all(difference <= target)
    assert changed[0, 0, 1, 0]  # image -> image preserved
    assert changed[0, 0, 3, 2]  # text -> text preserved


def test_additive_mask_supports_broadcast_batch_without_other_changes():
    base = torch.where(
        torch.ones(4, 4, dtype=torch.bool).tril()[None, None], 0.0, float("-inf")
    )
    image = torch.tensor([[1, 0, 0, 0], [1, 0, 0, 0]], dtype=torch.bool)
    valid = torch.ones_like(image)
    changed, count, kind = fusion.remove_text_to_image_edges(base, image, valid)
    assert changed.shape == (2, 1, 4, 4)
    assert kind == "additive_float"
    assert count == 6
    assert changed[0, 0, 3, 2] == 0
    assert torch.isneginf(changed[0, 0, 0, 3])


def test_prefix_and_suffix_layer_windows_have_complementary_endpoints():
    layers = 4
    assert [fusion.layer_is_active("prefix", 0, i, layers) for i in range(layers)] == [
        False,
        False,
        False,
        False,
    ]
    assert [fusion.layer_is_active("prefix", 2, i, layers) for i in range(layers)] == [
        True,
        True,
        False,
        False,
    ]
    assert [fusion.layer_is_active("suffix", 2, i, layers) for i in range(layers)] == [
        False,
        False,
        True,
        True,
    ]
    assert [fusion.layer_is_active("suffix", 4, i, layers) for i in range(layers)] == [
        False,
        False,
        False,
        False,
    ]


def test_candidate_plan_uses_shared_prefix_for_asymmetric_tokenization():
    class Tokenizer:
        def encode(self, value, add_special_tokens=False):
            assert not add_special_tokens
            return {"A": [8], "B": [3, 9], " A": [4, 10], " B": [4, 11]}[value]

    assert fusion.candidate_token_plan(Tokenizer()) == ((10, 11), (4,))


def test_pava_and_interpolated_threshold_crossing():
    fitted = fusion.pava([0.0, 0.6, 0.4, 1.0])
    assert fitted == [0.0, 0.5, 0.5, 1.0]
    crossing = fusion.threshold_crossing([0.0, 0.25, 0.5, 1.0], fitted, 0.8)
    assert abs(crossing - 0.8) < 1e-12


def test_aggregation_bootstraps_pairs_and_anchors_suffix_signal():
    records = []
    for regime in ("prefix", "suffix"):
        for depth in (0, 2):
            signal = float(depth if regime == "suffix" else 2 - depth)
            for source, sign in (("native", 1.0), ("paired_swap", -1.0)):
                for index, target in ((1, "A"), (2, "B")):
                    records.append(
                        {
                            "pair_index": 0,
                            "index": index,
                            "image_source": source,
                            "regime": regime,
                            "depth": depth,
                            "gold_margin": sign * signal,
                            "correct": source == "native" and signal > 0,
                            "target": target,
                        }
                    )
    summary, metrics = fusion.aggregate_predictions(records, bootstrap_samples=20, seed=3)
    suffix = [row for row in summary if row["regime"] == "suffix"]
    assert [row["retained_signal"] for row in suffix] == [0.0, 1.0]
    assert metrics["d50"] == 0.5
    assert metrics["d50_ci95"] == [0.5, 0.5]
    assert metrics["bootstrap_valid_crossings"] == {"d20": 20, "d50": 20, "d80": 20}
