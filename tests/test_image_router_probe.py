"""The routed-arm ceiling probe (devtools/image_router_probe.py): skip costs and comparison."""

import gzip
import json

import numpy as np
import pytest
import torch
from eval_stats import coco1000_rows
from image_router_probe import (
    anchor,
    attach_router,
    caption_nll,
    cheapest_first,
    compare_arm,
    main,
    probe_image,
    skipped,
    spearman,
    static_at,
    static_curve,
    static_excess_at,
    static_image,
    summarize,
)
from test_route_selfdistill import LAYERS, batch, reader, routed, set_bias


def caption_score(model, data):
    """The probe's ``score``: the batch's summed caption NLL and its token count."""
    count = int(data["labels"][:, 1:].ne(-100).sum())

    def score():
        with torch.no_grad():
            loss = model(**data).loss
        return float(loss) * count, count

    return score


def spread_router(model, bias):
    with torch.no_grad():
        model.model.image_depth_router.weight.normal_(
            std=0.5, generator=torch.Generator().manual_seed(0)
        )
    set_bias(model, bias)
    return model.model.image_depth_router


def test_pass_through_router_is_the_plain_reader_and_skips_layers_on_demand():
    plain = reader().eval()
    model = reader().eval()
    model.load_state_dict(plain.state_dict())
    router, added = attach_router(model)
    assert added and not router.training
    assert attach_router(model) == (router, False)
    data = batch()
    with torch.no_grad():
        expected, actual = plain(**data).logits, model(**data).logits
    torch.testing.assert_close(actual, expected, atol=1e-5, rtol=1e-5)
    router.start_recording()
    with torch.no_grad():
        model(**data)
    assert router.summary()["keep_fraction_per_layer"] == [1.0] * LAYERS
    # Every layer skipped: the caption no longer reads the image.
    changed = dict(data, images=[torch.randn(4, 48), torch.randn(4, 48)])
    with skipped(router, range(LAYERS)), torch.no_grad():
        first, second = model(**data).logits, model(**changed).logits
    torch.testing.assert_close(second[:, 4:], first[:, 4:], atol=1e-6, rtol=1e-6)
    torch.testing.assert_close(router.bias, torch.full((LAYERS,), 1e4), atol=0, rtol=0)


def test_probe_image_skips_each_layer_and_records_only_the_base():
    model = routed().eval()
    router = spread_router(model, [3.0, 0.5, -1e4, 3.0])
    data = batch()
    score = caption_score(model, data)
    saved = router.bias.detach().clone()
    router.start_recording()
    result = probe_image(score, router)
    record = {key: list(value) for key, value in router.record.items()}
    torch.testing.assert_close(router.bias, saved, atol=0, rtol=0)
    # Only the base forward counts toward the keep statistics.
    assert record["rows"] == [8] * LAYERS and record["kept"][2] == 0
    router.record = None
    base, tokens = score()
    assert result["tokens"] == tokens and result["base"] == pytest.approx(base, rel=1e-6)
    for layer in range(LAYERS):
        set_bias(model, [-1e4 if i == layer else float(b) for i, b in enumerate(saved)])
        assert result["skip"][layer] == pytest.approx(score()[0], rel=1e-6)
    set_bias(model, [-1e4] * LAYERS)
    assert result["skip_all"] == pytest.approx(score()[0], rel=1e-6)
    # Layer 3 is already skipped, so skipping it costs nothing.
    assert result["skip"][2] == pytest.approx(result["base"], rel=1e-6)
    assert result["skip"][0] != pytest.approx(result["base"], rel=1e-6)


def test_static_image_skips_the_first_layers_of_the_order_together():
    model = routed().eval()
    router = spread_router(model, [3.0, 3.0, 3.0, 3.0])
    score = caption_score(model, batch())
    order = [2, 0, 3, 1]
    sums = static_image(score, router, order)
    torch.testing.assert_close(router.bias, torch.full((LAYERS,), 3.0), atol=0, rtol=0)
    for count, value in enumerate(sums, start=1):
        with skipped(router, order[:count]):
            assert value == pytest.approx(score()[0], rel=1e-6)
    assert sums[-1] == pytest.approx(probe_image(score, router)["skip_all"], rel=1e-6)


def test_summaries_are_token_weighted_excess_nll():
    images = [
        {"tokens": 10, "base": 20.0, "skip": [21.0, 19.0], "skip_all": 25.0},
        {"tokens": 30, "base": 30.0, "skip": [33.0, 30.0], "skip_all": 40.0},
    ]
    out = summarize(images, 2)
    assert out["base_nll"] == pytest.approx(50 / 40)
    assert out["skip"] == pytest.approx([4 / 40, -1 / 40])
    assert out["skip_all"] == pytest.approx(15 / 40)
    order = cheapest_first(out["skip"])
    assert order == [1, 0] and cheapest_first([0.1, 0.1, -0.2]) == [2, 0, 1]
    curve = static_curve(images, [[19.0, 25.0], [30.0, 40.0]], order)
    assert curve[0] == {"skipped": 1, "layers": [2], "keep": 0.5, "delta": pytest.approx(-1 / 40)}
    assert curve[1] == {
        "skipped": 2,
        "layers": [1, 2],
        "keep": 0.0,
        "delta": pytest.approx(15 / 40),
    }
    assert static_at(curve, 1.0) == 0.0
    assert static_at(curve, 0.75) == pytest.approx(-0.5 / 40)
    assert static_at(curve, 0.25) == pytest.approx(7 / 40)
    eos = 2
    assert caption_nll([5, 6, eos], np.array([1.0, 2.0, 4.0]), eos) == (3.0, 2)
    assert caption_nll([5, 6], np.array([1.0, 2.0]), eos) == (3.0, 2)


def test_spearman_ranks_ties_at_their_mean():
    assert spearman([1, 2, 3, 4], [10, 20, 30, 45]) == pytest.approx(1.0)
    assert spearman([1, 2, 3, 4], [4, 3, 2, 1]) == pytest.approx(-1.0)
    expected = np.corrcoef([0.5, 0.5, 2.0], [0.0, 1.0, 2.0])[0, 1]
    assert spearman([1.0, 1.0, 2.0], [1.0, 2.0, 3.0]) == pytest.approx(expected)
    assert np.isnan(spearman([1.0, 1.0], [1.0, 2.0]))


def coco_file(path, caption_nll_per_token, router=None, gz=False):
    """A tier-A coco1000.json: ten images of ten caption tokens plus EOS."""
    rows = []
    for index in range(10):
        nll = caption_nll_per_token + 0.01 * index
        rows.append(
            {
                "key": f"k{index}",
                "target_tokens": 11,
                **{f"{c}_nll_sum": 10 * nll + 1.0 for c in ("correct", "shuffled", "blank")},
                **{f"{c}_eos_nll": 1.0 for c in ("correct", "shuffled", "blank")},
            }
        )
    text = json.dumps({"rows": rows, "image_depth_router": router})
    if gz:
        with gzip.open(path, "wt", encoding="utf-8") as handle:
            handle.write(text)
    else:
        path.write_text(text)
    return path


def test_compare_reads_an_arm_against_the_ceiling(tmp_path):
    skip = [0.5, -0.1, 0.02, 0.005]
    images = [
        {"key": f"k{index}", "tokens": 10, "base": 10 * (2.0 + 0.01 * index)} for index in range(10)
    ]
    curve = [
        {"skipped": 1, "layers": [2], "keep": 0.75, "delta": -0.1},
        {"skipped": 2, "layers": [2, 4], "keep": 0.5, "delta": 0.0},
        {"skipped": 3, "layers": [2, 3, 4], "keep": 0.25, "delta": 0.1},
        {"skipped": 4, "layers": [1, 2, 3, 4], "keep": 0.0, "delta": 1.0},
    ]
    ceiling = {"skip": skip, "per_image": images, "static_curve": curve}
    keep = [1.0, 0.0, 0.2, 0.9]
    router = {
        "keep_fraction_per_layer": keep,
        "mean_keep_fraction": 0.525,
        "image_kv_fraction": 0.525,
        "image_prefill_passes": 1.525,
    }
    reference_path = coco_file(tmp_path / "x.json.gz", 2.0, gz=True)
    arm_path = coco_file(tmp_path / "arm.json", 2.1, router)
    reference = coco1000_rows(reference_path)
    result = compare_arm(
        ceiling, reference, json.loads(arm_path.read_text()), coco1000_rows(arm_path)
    )
    assert result["nll_minus_reference"]["difference"] == pytest.approx(0.1)
    assert result["nll_minus_reference"]["excludes_zero"]
    assert result["mean_keep"] == 0.525 and result["image_prefill_passes"] == 1.525
    assert result["rho_keep_skip"] == pytest.approx(spearman(keep, skip))
    assert result["costly_layers"] == [1, 3] and result["layers_kept"] == [1, 4]
    assert result["costly_kept"] == 1
    assert result["static_ceiling_at_keep"] == pytest.approx(0.1 * -0.1)
    assert anchor(ceiling, reference)["max_abs_image_difference"] == pytest.approx(0.0, abs=1e-12)
    with pytest.raises(ValueError, match="image_depth_router"):
        compare_arm(ceiling, reference, {"rows": []}, reference)
    probe_path = tmp_path / "ceiling.json"
    probe_path.write_text(json.dumps({**ceiling, "images": 10, "base_nll": 2.045}))
    output = tmp_path / "compare.json"
    main(
        [
            "compare",
            "--ceiling",
            str(probe_path),
            "--reference",
            str(reference_path),
            "--arm",
            f"Q={arm_path}",
            "--output",
            str(output),
        ]
    )
    written = json.loads(output.read_text())
    assert written["arms"]["Q"]["costly_kept"] == 1
    assert written["anchor"]["images"] == 10
    assert written["ceiling"]["static_curve"] == curve


def test_compare_pairs_delta_minus_static_image_by_image(tmp_path):
    """With per-image static sums, Delta - S(k) gets a paired interval whose point is the
    unpaired contrast's, and each image's static excess averages to the curve's S(k)."""
    rng = np.random.default_rng(0)
    images = [
        {"key": f"k{index}", "tokens": 10, "base": 10 * (2.0 + 0.01 * index)} for index in range(10)
    ]
    # Skipping 1..4 layers costs each image its own, growing excess.
    static = [
        {"key": image["key"], "static": list(image["base"] + np.cumsum(rng.uniform(0, 2, 4)))}
        for image in images
    ]
    curve = static_curve(images, [entry["static"] for entry in static], [1, 3, 2, 0])
    ceiling = {
        "skip": [0.5, -0.1, 0.02, 0.005],
        "per_image": images,
        "static_curve": curve,
        "static_per_image": static,
    }
    for keep in (1.0, 0.8, 0.5, 0.3, 0.0):
        excess = static_excess_at(images, static, curve, keep)
        mean = sum(value for value, _ in excess.values()) / sum(t for _, t in excess.values())
        assert mean == pytest.approx(static_at(curve, keep))
    router = {
        "keep_fraction_per_layer": [1.0, 0.0, 0.2, 0.9],
        "mean_keep_fraction": 0.525,
        "image_kv_fraction": 0.525,
        "image_prefill_passes": 1.525,
    }
    reference = coco1000_rows(coco_file(tmp_path / "x.json", 2.0))
    arm_path = coco_file(tmp_path / "arm.json", 2.1, router)
    result = compare_arm(
        ceiling, reference, json.loads(arm_path.read_text()), coco1000_rows(arm_path)
    )
    paired = result["nll_minus_reference_minus_static_paired"]
    assert paired["difference"] == pytest.approx(result["nll_minus_reference_minus_static"])
    assert paired["n"] == 10 and paired["ci95"][0] <= paired["difference"] <= paired["ci95"][1]
    # Without per-image sums the outputs are the unpaired ones only.
    del ceiling["static_per_image"]
    plain = compare_arm(
        ceiling, reference, json.loads(arm_path.read_text()), coco1000_rows(arm_path)
    )
    assert "nll_minus_reference_minus_static_paired" not in plain
    assert plain == {
        k: v for k, v in result.items() if k != "nll_minus_reference_minus_static_paired"
    }
    # A ceiling whose token counts differ from the reference's cannot be paired.
    ceiling["static_per_image"] = static
    ceiling["per_image"] = [{**image, "tokens": 11} for image in images]
    with pytest.raises(ValueError, match="count caption tokens differently"):
        compare_arm(ceiling, reference, json.loads(arm_path.read_text()), coco1000_rows(arm_path))
