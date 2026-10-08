import importlib.util
from pathlib import Path

spec = importlib.util.spec_from_file_location(
    "audit", Path(__file__).parents[1] / "devtools/caption_region_causal_audit.py"
)
audit = importlib.util.module_from_spec(spec)
spec.loader.exec_module(audit)


def test_masks_boxes_random_and_polygon():
    box = audit.bbox_mask((10, 8), [2, 1, 4, 3])
    assert box.sum() == 12
    poly, source = audit.region_mask(
        (10, 8), {"segmentation": [[1, 1, 5, 1, 5, 5, 1, 5]], "bbox": [0, 0, 1, 1]}
    )
    assert source == "instance_polygon" and poly.sum() > 1
    rnd = audit.matched_random_mask(box.shape, int(box.sum()), box, 7)
    assert rnd.sum() == box.sum() and not (rnd & box).any()
    assert sorted(rnd.sum(axis=0)) == sorted(box.sum(axis=0))
    assert sorted(rnd.sum(axis=1)) == sorted(box.sum(axis=1))


class Tok:
    def __call__(self, text, **kw):
        return {"input_ids": [10, 11, 12], "offset_mapping": [(0, 1), (2, 5), (5, 6)]}


def test_word_subtoken_spans():
    spans = audit.word_subtoken_spans(Tok(), "a dogs")
    assert spans[1]["word"] == "dogs" and spans[1]["token_ids"] == [11, 12]


def test_effect_aggregation_bootstraps_pairs():
    pairs = [
        {"delta_region": 1.0, "pointing_hit": True, "effect_mass": 0.75},
        {"delta_region": 3.0, "pointing_hit": False, "effect_mass": 0.25},
    ]
    out = audit.aggregate_effects(pairs, 100, 3)
    assert out["mean_delta_region"] == 2 and out["bootstrap_unit"] == "image-word pair"
    assert out["pointing_game"] == 0.5 and out["effect_mass"] == 0.5
