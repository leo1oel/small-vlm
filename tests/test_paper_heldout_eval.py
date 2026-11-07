import gzip
import json
from pathlib import Path

import numpy as np

from devtools.paper_heldout_eval import aggregate, fixed_donors


def test_donors_are_fixed_derangement():
    assert fixed_donors(1000, 20261002) == fixed_donors(1000, 20261002)
    assert all(i != donor for i, donor in enumerate(fixed_donors(1000, 20261002)))


def test_aggregates_keep_token_and_image_weighting_distinct():
    rows = [
        {
            "key": "a",
            "target_tokens": 1,
            "correct_nll_sum": 1,
            "shuffled_nll_sum": 2,
            "blank_nll_sum": 3,
        },
        {
            "key": "b",
            "target_tokens": 3,
            "correct_nll_sum": 6,
            "shuffled_nll_sum": 12,
            "blank_nll_sum": 15,
        },
    ]
    result = aggregate(rows, 100, 7)
    assert result["token_weighted_nll"] == [1.75, 3.5, 4.5]
    assert result["image_weighted_nll"] == [1.5, 3.0, 4.0]
    assert result["image_weighted_gaps_shuffle_blank"] == [1.5, 2.5]


def test_saved_gain_audit_uses_log_config_and_preserves_scalar_precision(tmp_path):
    import json

    import torch
    from safetensors.torch import save_file

    from devtools.paper_heldout_eval import checkpoint_reader_scalars

    raw = torch.tensor([-0.69314718, 0.0, 0.1234567])
    save_file(
        {
            "model.layers.0.self_attn.image_reader_head_gain": raw,
            "model.layers.0.self_attn.source_balance": torch.tensor([-2.1234567]),
            "model.layers.0.self_attn.q_proj.weight": torch.ones(2, 2),
        },
        str(tmp_path / "model.safetensors"),
    )
    config = tmp_path / "config.json"
    config.write_text(json.dumps({"separate_image_reader_gain_parameterization": "log"}))
    gain, bias = checkpoint_reader_scalars(tmp_path)
    assert gain["stored"] == raw.tolist()
    assert abs(gain["effective_gain"][0] - 0.5) < 1e-7
    assert gain["effective_gain"][1] == 1.0
    assert gain["stored_dtype"] == "torch.float32"
    assert "effective_gain" not in bias
    config.write_text("{}")
    gain = checkpoint_reader_scalars(tmp_path)[0]
    assert gain["effective_gain"] == raw.tolist()


def test_caption_token_fields_drop_exactly_the_scored_eos_target():
    """The reference's final EOS target is 18-23% of the COCO-1000 NLL (audit 3,
    section 3.2); the additional caption-token fields must equal the token mean over
    score_condition's non-EOS targets, and the primary metric must keep the EOS."""
    import numpy as np
    from caption_gradient_geometry import reference_inputs
    from caption_visual_credit_map import score_condition
    from PIL import Image
    from test_model_bugfixes_t3 import _TOKENIZER, VISION_DIALS, _build_tiny_model

    from devtools.paper_heldout_eval import scored_row
    from vlm.models import VLMProcessor
    from vlm.models.image_processing_raw import RawImageProcessor
    from vlm.utils import conversation as conversation_lib

    conversation_lib.default_conversation = conversation_lib.conv_templates["plain"]
    model = _build_tiny_model(
        native_image_rope=True,
        vision_distill_transplant_mrope_section=[2, 1, 1],
        plain_caption_terminal="eos",
    )
    processor = VLMProcessor(
        image_processor=RawImageProcessor(**VISION_DIALS), tokenizer=_TOKENIZER
    )
    images = [Image.new("RGB", (16, 12), color) for color in ((200, 30, 30), (20, 90, 160))]
    rows, losses = [], []
    for index, reference in enumerate(("a red bus on a street", "two dogs")):
        input_ids, labels, data_args = reference_inputs(model, processor, reference)
        scored = [
            score_condition(model, processor, image, input_ids, labels, data_args, 4)
            for image in (images[index], images[1 - index], Image.new("RGB", (16, 12), (128,) * 3))
        ]
        assert scored[0][0][-1] == _TOKENIZER.eos_token_id
        rows.append(scored_row(str(index), str(1 - index), scored, _TOKENIZER.eos_token_id))
        losses.append([condition[1] for condition in scored])
    result = aggregate(rows, 50, 3)
    for c in range(3):
        all_targets = np.concatenate([pair[c] for pair in losses])
        caption_targets = np.concatenate([pair[c][:-1] for pair in losses])
        assert np.isclose(result["token_weighted_nll"][c], all_targets.mean())
        assert np.isclose(result["caption_token_weighted_nll"][c], caption_targets.mean())
        assert np.isclose(result["mean_eos_nll"][c], np.mean([pair[c][-1] for pair in losses]))
        # Content tokens drop the last non-EOS target as well.
        content_targets = np.concatenate([pair[c][:-2] for pair in losses])
        assert np.isclose(result["content_token_weighted_nll"][c], content_targets.mean())
        assert np.isclose(result["mean_last_nll"][c], np.mean([pair[c][-2] for pair in losses]))
    assert result["n_content_tokens"] == sum(len(pair[0]) - 2 for pair in losses)
    for row in rows:
        assert row["content_tokens"] == row["target_tokens"] - 2
        for c in ("correct", "shuffled", "blank"):
            parts = row[f"{c}_content_nll_sum"] + row[f"{c}_last_nll"] + row[f"{c}_eos_nll"]
            assert np.isclose(parts, row[f"{c}_nll_sum"], rtol=0, atol=1e-5)
    caption = result["caption_token_weighted_nll"]
    assert np.allclose(
        result["caption_token_weighted_gaps_shuffle_blank"],
        [caption[1] - caption[0], caption[2] - caption[0]],
    )
    content = result["content_token_weighted_nll"]
    assert np.allclose(
        result["content_token_weighted_gaps_shuffle_blank"],
        [content[1] - content[0], content[2] - content[0]],
    )
    # A reference scored without a terminal EOS reports only the primary metric and
    # the content split, whose last target is then the final one.
    plain = scored_row("x", "y", [([5, 198], np.ones(2))] * 3, eos_token_id=_TOKENIZER.eos_token_id)
    assert "correct_eos_nll" not in plain
    assert plain["content_tokens"] == 1 and plain["correct_last_nll"] == 1.0
    assert "caption_token_weighted_nll" not in aggregate([plain], 10, 0)


def _old_scored_row(key, donor_key, scored, eos_token_id):
    """scored_row before the content-token split, verbatim."""
    targets = scored[0][0]
    row = {"key": key, "donor_key": donor_key, "target_tokens": len(targets)}
    for name, (_, losses) in zip(("correct", "shuffled", "blank"), scored, strict=True):
        row[f"{name}_nll_sum"] = float(np.sum(losses))
        if targets[-1] == eos_token_id:
            row[f"{name}_eos_nll"] = float(losses[-1])
    return row


def test_content_split_adds_fields_and_leaves_every_existing_one_bit_identical():
    from devtools.paper_heldout_eval import scored_row

    rng = np.random.default_rng(5)
    old_rows, new_rows = [], []
    for index in range(40):
        n = int(rng.integers(3, 20))
        targets = [*rng.integers(10, 100, size=n - 1).tolist(), 2]
        scored = [(targets, rng.gamma(2.0, 1.5, size=n).astype(np.float32)) for _ in range(3)]
        old_rows.append(_old_scored_row(str(index), str(index + 1), scored, 2))
        new_rows.append(scored_row(str(index), str(index + 1), scored, 2))
    for old, new in zip(old_rows, new_rows, strict=True):
        assert {k: new[k] for k in old} == old
        assert set(new) - set(old) == {
            "content_tokens",
            *(
                f"{c}_{f}"
                for c in ("correct", "shuffled", "blank")
                for f in ("last_nll", "content_nll_sum")
            ),
        }
    before, after = aggregate(old_rows, 2000, 11), aggregate(new_rows, 2000, 11)
    assert {k: after[k] for k in before} == before
    assert set(after) - set(before) == {
        "n_content_tokens",
        "content_token_weighted_nll",
        "content_token_weighted_gaps_shuffle_blank",
        "paired_image_bootstrap_content_token_gap_95ci",
        "mean_last_nll",
    }
    # The bootstrap interval is the same paired-image machinery as the caption-token one.
    indices = np.random.default_rng(11).integers(40, size=(2000, 40))
    content = np.asarray(
        [[r[f"{c}_content_nll_sum"] for c in ("correct", "shuffled", "blank")] for r in new_rows]
    )
    counts = np.asarray([r["content_tokens"] for r in new_rows], dtype=np.float64)
    sampled = content[indices].sum(axis=1) / counts[indices].sum(axis=1)[:, None]
    expected = np.quantile(sampled[:, 1:] - sampled[:, :1], [0.025, 0.975], axis=0).T
    assert np.allclose(after["paired_image_bootstrap_content_token_gap_95ci"], expected)


_COMMITTED = (
    Path(__file__).resolve().parents[1]
    / "experiments/2026-10-14-p0-capeval-rejudge-2048/results/control-fp32-2048"
)


def test_committed_coco1000_aggregate_reproduces_bit_for_bit():
    """A committed coco1000.json (scored before the split) re-aggregates to its stored
    numbers exactly, and gains no content fields."""
    with gzip.open(_COMMITTED / "coco1000.json.gz", "rt") as handle:
        data = json.load(handle)
    assert aggregate(data["rows"], 10000, 20261002) == data["aggregate"]
