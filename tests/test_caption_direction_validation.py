import pytest
from caption_direction_validation import donor_prefix, experiments, verify_generation_control


def test_donor_does_not_use_answer_or_foil():
    fact = {"caption_prefix": "The rightmost owl is", "correct": "pink", "wrong": "brown"}
    assert donor_prefix(fact) == "In this image, the rightmost owl is"
    assert donor_prefix({**fact, "correct": "blue", "wrong": "green"}) == donor_prefix(fact)


def test_fixed_bands_include_sham_and_image_controls():
    arms = list(experiments())
    assert len(arms) == 13
    assert arms[0] == ("baseline", None, (), None)
    for start, end in ((15, 21), (22, 28)):
        selected = [a for a in arms if a[2] == tuple(range(start, end + 1))]
        assert {a[1] for a in selected} == {"self", "zero", "gain2", "correct", "gray", "wrong"}


def test_control_rejects_late_divergence_and_length_change():
    baseline = {"token_ids": [12, 24, 36]}
    verify_generation_control(baseline, {"token_ids": [12, 24, 36]})
    for tokens in ([12, 24, 37], [12, 24], [12, 24, 36, 48]):
        with pytest.raises(RuntimeError, match="beyond first token"):
            verify_generation_control(baseline, {"token_ids": tokens})
