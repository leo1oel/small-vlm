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
