import importlib.util
import io
import json
import tarfile
from pathlib import Path

import torch
from PIL import Image

_SPEC = importlib.util.spec_from_file_location(
    "coco_retrieval_probe",
    Path(__file__).parents[1] / "devtools" / "coco_karpathy_retrieval_probe.py",
)
assert _SPEC and _SPEC.loader
probe = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(probe)


def test_coco_tar_index_and_dataset(tmp_path):
    split = tmp_path / "test"
    split.mkdir()
    image = Image.new("RGB", (3, 2), color=(12, 34, 56))
    encoded = io.BytesIO()
    image.save(encoded, format="JPEG")
    metadata = json.dumps({"captions": [f"caption {i}" for i in range(6)], "cocoid": 7}).encode()
    with tarfile.open(split / "test-00000.tar", "w") as archive:
        for name, value in (("000.jpg", encoded.getvalue()), ("000.json", metadata)):
            info = tarfile.TarInfo(name)
            info.size = len(value)
            archive.addfile(info, io.BytesIO(value))
    rows = probe.coco_wds_index(tmp_path, "test", expected_size=1)
    dataset = probe.CocoTarDataset(rows)
    loaded, caption, captions, cocoid, index = dataset[0]
    assert loaded.size == (3, 2)
    assert caption == "caption 0" and len(captions) == 5
    assert "caption 5" not in captions
    assert (cocoid, index) == (7, 0)
    dataset.set_epoch(3)
    assert dataset[0][1] == "caption 3"


def test_retrieval_head_masks_padding_and_paired_initialization():
    heads = probe.PairedRetrievalHeads(4, seed=3)
    valid = torch.tensor([[True, True, False]])
    tokens = torch.randn(1, 3, 4)
    first = heads(tokens, tokens, valid)
    tokens[:, 2] = 10_000
    second = heads(tokens, tokens, valid)
    for name in first:
        torch.testing.assert_close(first[name], second[name])
    for pooling in ("mean", "attentive"):
        teacher = heads.heads[f"teacher_{pooling}"]
        student = heads.heads[f"student_{pooling}"]
        for left, right in zip(teacher.parameters(), student.parameters(), strict=True):
            torch.testing.assert_close(left, right)
            assert left is not right


def test_attentive_only_heads_exclude_mean():
    heads = probe.PairedRetrievalHeads(4, seed=3, poolings=("attentive",))
    assert tuple(heads.heads) == ("teacher_attentive", "student_attentive")


def test_student_only_heads_exclude_teacher():
    heads = probe.PairedRetrievalHeads(
        4,
        seed=3,
        poolings=("attentive",),
        representations=("student_projected",),
    )
    assert tuple(heads.heads) == ("student_attentive",)
    output = heads(None, torch.randn(2, 3, 4), torch.ones(2, 3, dtype=torch.bool))
    assert output["student_attentive"].shape == (2, 4)


def test_native_hidden_head_maps_qwen_width_to_siglip_text_width():
    heads = probe.PairedRetrievalHeads(
        6,
        seed=3,
        poolings=("attentive",),
        representations=("native_hidden",),
        representation_dims={"native_hidden": 4},
    )
    output = heads(None, torch.randn(2, 3, 4), torch.ones(2, 3, dtype=torch.bool))
    assert output["student_attentive"].shape == (2, 6)


def test_symmetric_contrastive_loss_prefers_matching_pairs():
    matching = torch.eye(3)
    wrong = matching.roll(1, 0)
    assert probe.symmetric_contrastive_loss(
        matching, matching, 10
    ) < probe.symmetric_contrastive_loss(wrong, matching, 10)


def test_multi_caption_retrieval_metrics_are_exact():
    images = torch.tensor([[1.0, 0.0], [0.0, 1.0]])
    texts = torch.tensor(
        [
            [1.0, 0.0],
            [0.9, 0.1],
            [1.0, 0.0],
            [0.8, 0.2],
            [1.0, 0.0],
            [0.0, 1.0],
            [0.1, 0.9],
            [0.0, 1.0],
            [0.2, 0.8],
            [0.0, 1.0],
        ]
    )
    mapping = torch.arange(2).repeat_interleave(5)
    metrics = probe.retrieval_metrics(images, texts, mapping, chunk_size=1)
    for direction in metrics.values():
        assert direction["r1"] == 1.0
        assert direction["r5"] == 1.0
        assert direction["median_rank"] == 1.0
