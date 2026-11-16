"""The position signature measures each model's real image read, and its committed table.

On tiny models of every structure the appendix compares (N-dist's routed experts under the
image_encoder mask, X-dist's plain causal LM, R-SEP's single-pass separate softmax, S-own's
two-pass path, and the second-pass reader with and without separate sources), the image and
text parts the capture records must sum to the module's actual attention output, so the
message it reports is the one the checkpoint writes. The aggregation is pinned on a fixture,
and the appendix's own numbers are pinned on the committed ReCap-256 table.
"""

import json

import numpy as np
import pytest
import torch
from attention_bridge_common import prepare_backbone_batch, run_prepared_backbone
from caption_image_message_dla import caption_queries
from caption_position_signature import (
    BINS,
    FIELDS,
    REFERENCE,
    PositionSignatureCapture,
    binned,
    compare,
    per_image_bins,
    read_kind,
    summarize_run,
    table,
    two_pass_path,
)
from test_caption_image_message_dla import separate
from test_caption_structure import inputs, tiny_model
from test_route_selfdistill import LAYERS, native, own_teacher, reader
from test_twopass_reader import plain_two_pass, with_reader

from vlm.inference.eval import set_self_distill_eval_path

F = {name: i for i, name in enumerate(FIELDS)}
RECAP = REFERENCE / "recap256-shard0.json"


def two_pass_reader(separate_sources: bool):
    """P+R and P+SEP: the second pass's image reader, its W_O moved off zero."""
    return with_reader(
        plain_two_pass(),
        perturb=True,
        **({"self_distill_second_pass_separate_sources": True} if separate_sources else {}),
    )


BUILDERS = {
    "n-dist": (native, "single", "shared"),
    "x-dist": (reader, "single", "shared"),
    "r-sep": (separate, "single", "separate"),
    "s-own": (lambda: own_teacher()[1], "two_pass", "shared"),
    "p": (plain_two_pass, "two_pass", "shared"),
    "p+r": (lambda: two_pass_reader(False), "two_pass", "reader"),
    "p+sep": (lambda: two_pass_reader(True), "two_pass", "reader_separate"),
}


def measure(model, path):
    """Run the capture on one tiny sample, on the pass the text reads."""
    model.eval()
    set_self_distill_eval_path(model, path)
    data = inputs()
    media = {"images": data["images"], "image_position_ids": data["image_position_ids"]}
    batch = prepare_backbone_batch(
        model, data["input_ids"], data["attention_mask"], data["labels"], media
    )
    queries, _, _ = caption_queries(batch, -100)
    capture = PositionSignatureCapture(model)
    capture.begin(batch.image_mask[0], queries, 2 if path == "two_pass" else 1)
    capture.active = True
    try:
        with torch.no_grad():
            run_prepared_backbone(model, batch)
    finally:
        capture.active = False
    records = capture.finish()
    capture.close()
    return records, capture, queries


@pytest.mark.parametrize("name", BUILDERS)
def test_the_image_and_text_parts_sum_to_the_actual_attention_output(name):
    build, path, kind = BUILDERS[name]
    model = build()
    records, capture, queries = measure(model, path)
    assert records.shape == (LAYERS, len(FIELDS), len(queries))
    assert set(capture.kinds.values()) == {kind}
    assert max(capture.errors.values()) < 1e-4
    # Every model reads its image, at a mass between zero and one.
    assert (records[:, F["msg"]] > 0).all()
    assert ((records[:, F["mass"]] > 0) & (records[:, F["mass"]] < 1)).all()
    assert np.isfinite(records).all()
    # A separate image softmax holds no sink of the text read, so nothing is taken out.
    if kind in ("separate", "reader_separate"):
        assert np.array_equal(records[:, F["msg_ns"]], records[:, F["msg"]])
        assert np.array_equal(records[:, F["undil"]], records[:, F["msg"]])
    else:
        # The sink sits in the same softmax as the rest of the read, so taking it out
        # moves the message (the first sequence position is an image row in every arm).
        assert not np.array_equal(records[:, F["msg_ns"]], records[:, F["msg"]])


@pytest.mark.parametrize("separate_sources", [False, True])
def test_the_second_pass_reader_writes_its_message_through_the_reader_o(separate_sources):
    model = with_reader(
        plain_two_pass(),
        perturb=False,  # the fresh zero W_O: the reader writes nothing
        **({"self_distill_second_pass_separate_sources": True} if separate_sources else {}),
    )
    records, _, _ = measure(model, "two_pass")
    # With the reader O at zero, P+SEP's text is blind to the image while P+R keeps the
    # plain read; the counterfactual joint softmax still reports the mass either way.
    if separate_sources:
        assert np.abs(records[:, F["msg"]]).max() == 0
    else:
        assert (records[:, F["msg"]] > 0).all()
    assert records[:, F["mass"]].max() > 0


def test_the_read_kind_follows_the_arm_and_the_pass():
    plain = plain_two_pass()
    assert read_kind(plain.model.layers[0].self_attn) == "shared"
    assert two_pass_path(plain.config, "auto") == "two_pass"
    assert two_pass_path(native().config, "auto") == "single"
    assert two_pass_path(plain.config, "single") == "single"
    with pytest.raises(NotImplementedError):
        read_kind(
            tiny_model(
                source_routed_attention_mode="conditional_image_reader",
                num_hidden_layers=LAYERS,
                layer_types=["full_attention"] * LAYERS,
            )
            .model.layers[0]
            .self_attn
        )


def test_bins_take_the_ratio_of_sums_over_every_query_and_image():
    # Two captions of 3 and 2 queries; positions 0, 1, 2 and 0, 1 with bins [0, 2), [2, 4).
    values = np.array([1.0, 2.0, 4.0, 10.0, 20.0])
    offsets = np.array([0, 3, 5])
    bins = ((0, 2), (2, 4))
    sums, counts = per_image_bins(values, offsets, bins)
    assert sums.tolist() == [[3.0, 4.0], [30.0, 0.0]]
    assert counts.tolist() == [[2.0, 1.0], [2.0, 0.0]]
    # The point is the sum over images divided by the count over images, not a mean of
    # per-caption means ((3 + 30) / 4 = 8.25, where per-caption means would give 8.75).
    assert binned(values, offsets, bins).tolist() == [8.25, 4.0]


def test_the_committed_recap_table_pins_the_appendix_ratios():
    summary = json.loads(RECAP.read_text())
    assert summary["bins"] == [list(b) for b in BINS]
    models = summary["models"]
    assert set(models) == {"N-dist", "R-SEP", "X-dist", "S", "S-own", "P", "P+R", "P+SEP"}
    for row in models.values():
        assert row["n_images"] == 64 and row["n_queries"] == 39758
    # The appendix's mechanism sentence: the native single pass's image message decays
    # 7.9x across caption position, the separate-softmax reader's only 1.5x.
    native_row = models["N-dist"]["msg_ns"]
    assert [round(x, 4) for x in native_row["by_pos"]] == [0.0553, 0.0203, 0.0104, 0.0070]
    assert round(native_row["decay"], 2) == 7.92
    rsep_row = models["R-SEP"]["msg_ns"]
    assert [round(x, 4) for x in rsep_row["by_pos"]] == [0.0456, 0.0401, 0.0354, 0.0313]
    assert round(rsep_row["decay"], 2) == 1.46
    for name, row in models.items():
        for field in ("msg_ns", "mass_ns"):
            point = row[field]["by_pos"]
            assert round(point[0] / point[-1], 6) == round(row[field]["decay"], 6), name
    assert compare(summary, summary)["N-dist"]["max_abs_difference"] == 0.0
    assert "| N-dist | msg_ns |" in table(summary)


def test_summarize_reads_back_what_score_wrote(tmp_path):
    rng = np.random.default_rng(0)
    records = rng.random((len(FIELDS), 40), dtype=np.float64).astype(np.float32)
    offsets = np.array([0, 20, 40])
    path = tmp_path / "run.npz"
    np.savez_compressed(
        path,
        keys=np.asarray(["a", "b"]),
        records=records,
        by_layer=np.zeros((LAYERS, len(FIELDS)), dtype=np.float32),
        offsets=offsets,
        nll=np.zeros(40, dtype=np.float32),
        fields=np.asarray(FIELDS),
        meta=np.asarray(json.dumps({"read_kind": "shared", "self_distill_path": "single"})),
    )
    out = summarize_run(path, BINS)
    assert out["n_images"] == 2 and out["n_queries"] == 40 and out["read_kind"] == "shared"
    expected = binned(records[F["msg_ns"]], offsets, BINS)
    assert out["msg_ns"]["by_pos"] == [float(x) for x in expected]
    # 40 queries per image: only the first two bins hold any query.
    assert out["msg_ns"]["by_pos"][2] == 0.0
