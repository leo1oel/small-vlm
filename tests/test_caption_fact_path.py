import hashlib
import json
from types import SimpleNamespace

import numpy as np
import torch
from caption_fact_path import (
    SITES,
    balanced_accuracy,
    capture_path,
    parse_fact,
    report,
    ridge_predictions,
)


def test_labels_are_not_leaked_and_mixed_colors_are_rejected():
    assert parse_fact("Is the car described as dark red?") == ("the car", "red")
    assert parse_fact("Does the caption state that the walls are grey?") == ("the walls", "gray")
    assert parse_fact("Is the color of the mat described as black?") == ("the mat", "black")
    assert parse_fact("Is the car's color described as white?") == ("the car", "white")
    assert parse_fact("Is the white car described as red?") is None
    assert parse_fact("Is the wall described as blue and white?") is None
    assert parse_fact("Is one of the shirts described as red?") is None
    assert parse_fact("Is a component described as blue?") is None


def test_balanced_score_and_holdout_labels_do_not_select_regularization():
    y = np.array([0, 0, 0, 1])
    assert balanced_accuracy(y, np.zeros(4, dtype=int), 2) == 0.5
    x = np.array([-3.0, 2.0, -1.0, 4.0, -2.0, 3.0])[:, None]
    y = np.array([0, 1, 0, 1, 0, 1])
    train = np.array([True, True, False, False, False, False])
    val = np.array([False, False, True, True, False, False])
    a = ridge_predictions(x, y, train, val, 2)
    y[-2:] = 1 - y[-2:]
    b = ridge_predictions(x, y, train, val, 2)
    assert a[:2] == b[:2]
    assert np.array_equal(a[2], b[2])
    assert a[2].tolist() == [0, 1, 0, 1, 0, 1]
    # Zero padding forces the dual solver without changing the regression problem.
    padded = np.pad(x, ((0, 0), (0, 12)))
    dual = ridge_predictions(padded, y, train, val, 2)
    assert a[:2] == dual[:2]
    assert np.array_equal(a[2], dual[2])


def test_capture_uses_image_rows_and_actual_pre_post_projection():
    class Layer(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.self_attn = torch.nn.Module()
            self.self_attn._source_conditional_separate_sources = True
            self.self_attn.conditional_image_o_proj = torch.nn.Linear(2, 2, bias=False)
            with torch.no_grad():
                self.self_attn.conditional_image_o_proj.weight.copy_(
                    torch.tensor([[2.0, 0.0], [0.0, 3.0]])
                )

        def forward(self, hidden_states):
            return hidden_states + self.self_attn.conditional_image_o_proj(hidden_states)

    layer = Layer()
    model = SimpleNamespace(model=SimpleNamespace(layers=[layer]))
    h = torch.tensor([[[1.0, 4.0], [3.0, 8.0], [11.0, 13.0]]])
    with (
        torch.inference_mode(),
        capture_path(model, torch.tensor([[True, True, False]]), [1]) as bank,
    ):
        layer(hidden_states=h)
    assert torch.equal(bank[1]["image_mean"], torch.tensor([2.0, 6.0]))
    assert torch.equal(bank[1]["pre_o"], torch.tensor([11.0, 13.0]))
    assert torch.equal(bank[1]["post_o"], torch.tensor([22.0, 39.0]))
    assert torch.equal(bank[1]["text_out"], torch.tensor([33.0, 52.0]))
    assert not layer._forward_hooks and not layer._forward_pre_hooks
    assert not layer.self_attn.conditional_image_o_proj._forward_hooks


def test_report_keeps_image_clusters_and_uses_review_subset(tmp_path):
    manifest = tmp_path / "manifest.json"
    manifest.write_text("{}")
    digest = hashlib.sha256(manifest.read_bytes()).hexdigest()
    rows = [
        dict(image=f"image-{i // 2}", subject="object", color=["red", "blue"][i % 2], split="test")
        for i in range(8)
    ]
    data = dict(
        rows=rows, manifest=dict(colors=["red", "blue"], layers=[1]), manifest_sha256=digest
    )
    (tmp_path / "progress.json").write_text(json.dumps(data))
    correct = [i % 2 for i in range(8)]
    wrong = [1 - i % 2 for i in range(8)]
    probes = dict(
        manifest_sha256=digest,
        results={},
        lm={"real": dict(test_predictions=correct), "gray": dict(test_predictions=wrong)},
    )
    for site in SITES:
        for mode, pred in [("real", correct), ("gray", wrong)]:
            probes["results"][f"{mode}/{site}/1"] = [
                dict(seed=seed, test_predictions=pred, validation_balanced_accuracy=0.5)
                for seed in (17, 29, 43, None)
            ]
    (tmp_path / "probe.json").write_text(json.dumps(probes))
    review = tmp_path / "review.json"
    review.write_text(
        json.dumps(dict(manifest=str(manifest), uncertain={"0": "small"}, contradicted={}))
    )
    report(tmp_path, review)
    output = json.loads((tmp_path / "report.json").read_text())["subsets"]
    assert output["all_test"]["images"] == 4
    assert output["confirmed"]["facts"] == 7
    np.testing.assert_allclose(
        output["confirmed"]["lm_color_choice"]["paired_delta_95ci"],
        [1.0, 1.0],
        rtol=0,
        atol=1e-14,
    )
    assert output["confirmed"]["lm_color_choice"]["real_correct_gray_wrong"] == 7
