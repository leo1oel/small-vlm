import json

import numpy as np
import torch
from caption_fact_attentive import FactProbe, report, same_image_other_object, train_probe


def test_query_selects_patches_without_text_shortcut_or_padding_leak():
    probe = FactProbe(2, 2, width=2)
    with torch.no_grad():
        for module in (probe.q, probe.k, probe.v, probe.head):
            module.weight.copy_(torch.eye(2))
        probe.head.bias.zero_()
    patches = torch.tensor([[[4.0, 0.0], [0.0, 2.0], [100.0, 200.0]]]).expand(2, -1, -1)
    mask = torch.tensor([[True, True, False]]).expand(2, -1)
    queries = torch.tensor([[4.0, 0.0], [0.0, 4.0]])
    out = probe(queries, patches, mask)
    assert out.argmax(-1).tolist() == [0, 1]
    torch.testing.assert_close(out, probe(queries, patches[:, :2], mask[:, :2]))
    # With identical patch values, even opposing queries cannot write their own answer.
    constant = torch.tensor([[[1.0, 3.0], [1.0, 3.0]]]).expand(2, -1, -1)
    torch.testing.assert_close(
        probe(queries, constant, mask[:, :2]), torch.tensor([[1.0, 3.0], [1.0, 3.0]])
    )
    probe.mode = "mean"
    torch.testing.assert_close(
        probe(queries, patches, mask), torch.tensor([[2.0, 1.0], [2.0, 1.0]])
    )


def test_pairing_never_crosses_images_or_uses_same_color():
    rows = [
        dict(image=im, color=c)
        for im, c in [("a", "red"), ("b", "blue"), ("a", "red"), ("a", "green")]
    ]
    assert same_image_other_object(rows) == ([0, 2, 3], [3, 3, 0])


def test_training_learns_and_never_uses_test_labels():
    torch.set_num_threads(1)
    query = torch.tensor([[3.0, 0.0], [0.0, 3.0]] * 6)
    patches = torch.tensor([[[4.0, 0.0], [0.0, 2.0]]] * 12)
    mask = torch.ones(12, 2, dtype=torch.bool)
    labels = torch.tensor([0, 1] * 6)
    splits = np.array(["train"] * 6 + ["validation"] * 4 + ["test"] * 2)
    a, ra = train_probe(query, patches, mask, labels, splits, "attention", 17, 2)
    labels[-2:] = 1 - labels[-2:]
    b, rb = train_probe(query, patches, mask, labels, splits, "attention", 17, 2)
    assert ra == rb
    for k in a.state_dict():
        assert torch.equal(a.state_dict()[k], b.state_dict()[k])
    assert a(query, patches, mask).argmax(-1).tolist() == [0, 1] * 6


def test_report_selects_by_validation_and_preserves_image_clusters(tmp_path):
    rows = [dict(image=f"image-{i // 2}", color=["red", "blue"][i % 2]) for i in range(8)]
    (tmp_path / "metadata.json").write_text(
        json.dumps(
            dict(
                manifest_sha256="fixed",
                manifest=dict(rows=rows, colors=["red", "blue"], layers=[1, 2]),
            )
        )
    )
    correct = [i % 2 for i in range(8)]
    wrong = [1 - c for c in correct]
    for shard, layer in enumerate([1, 2]):
        fits = []
        for arm in ["real_attention", "gray_attention", "real_mean", "text_only"]:
            pred = wrong if arm == "real_attention" and layer == 1 else correct
            for seed in [17, 29, 43]:
                fits.append(
                    dict(
                        arm=arm,
                        layer=layer,
                        seed=seed,
                        validation_balanced_accuracy=0.8 if layer == 1 else 0.1,
                        train_balanced_accuracy=1.0,
                        test_predictions=pred,
                        zero_query_predictions=wrong,
                        swap_query_predictions=wrong,
                    )
                )
        (tmp_path / f"fit-{shard}.json").write_text(
            json.dumps(
                dict(
                    complete=True,
                    manifest_sha256="fixed",
                    test_indices=list(range(8)),
                    confirmed_indices=list(range(1, 8)),
                    paired_indices=list(range(8)),
                    donor_indices=[i ^ 1 for i in range(8)],
                    fits=fits,
                )
            )
        )
    report(tmp_path)
    result = json.loads((tmp_path / "report.json").read_text())
    assert result["validation_selected_layers"]["real_attention"] == 1
    assert result["subsets"]["confirmed"]["facts"] == 7
    assert result["subsets"]["confirmed"]["images"] == 4
    comparison = result["subsets"]["confirmed"]["selected_comparisons"]["gray_attention"]
    assert comparison["real"] == 0
    assert abs(comparison["control"] - 1) < 1e-12
    np.testing.assert_allclose(comparison["delta_95ci"], [-1, -1], atol=1e-12)
    assert result["binding"]["real_attention"]["both_correct"] == 0


def test_shape_control_labels_match_render_and_split_balance(tmp_path):
    from collections import Counter

    from build_fact_shape_control import COLORS, build
    from PIL import Image

    output = tmp_path / "control"
    build(output)
    manifest = json.loads((output / "manifest.json").read_text())
    rows = manifest["rows"]
    for split, images in [("train", 132), ("validation", 44), ("test", 64)]:
        selected = [r for r in rows if r["split"] == split]
        assert len(selected) == images * 2
        assert len({r["image"] for r in selected}) == images
        for subject in ["the circle", "the square"]:
            counts = Counter(r["color"] for r in selected if r["subject"] == subject)
            assert counts == {c: images // 4 for c in COLORS}
    for row in rows:
        with Image.open(output / "images" / row["image"]) as image:
            assert image.getpixel(tuple(row["geometry"]["center"])) == tuple(row["geometry"]["rgb"])
        rgb = np.array(row["geometry"]["rgb"])
        assert min(COLORS, key=lambda c: np.linalg.norm(rgb - COLORS[c])) == row["color"]
