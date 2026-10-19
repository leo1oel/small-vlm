"""The staged ImageNet-100 subset (devtools/stage_imagenet100.py) selects what the full set does."""

import json
import shutil
import sys
from pathlib import Path

import pytest
import stage_imagenet100
from likelihood_suite import imagenet100_classes, imagenet100_train, imagenet100_val


def _fake_imagenet(root: Path, train_per_class: int = 4, val_per_class: int = 3) -> None:
    root.mkdir()
    wnids = [f"n{index:08d}" for index in range(1000)]
    (root / "LOC_synset_mapping.txt").write_text(
        "".join(f"{wnid} class {wnid}, other name\n" for wnid in wnids)
    )
    rows = ["ImageId,PredictionString"]
    for index, wnid in enumerate(wnids):
        if index % 10 == 0:  # only ImageNet-100's classes need images
            directory = root / "ILSVRC/Data/CLS-LOC/train" / wnid
            directory.mkdir(parents=True)
            for n in range(train_per_class):
                (directory / f"{wnid}_{n}.JPEG").write_bytes(f"{wnid} {n}".encode())
            for n in range(val_per_class):
                image_id = f"ILSVRC2012_val_{index:05d}{n:03d}"
                rows.append(f"{image_id},{wnid} 1 2 3 4")
                val = root / "ILSVRC/Data/CLS-LOC/val" / f"{image_id}.JPEG"
                val.parent.mkdir(parents=True, exist_ok=True)
                val.write_bytes(image_id.encode())
    (root / "LOC_val_solution.csv").write_text("\n".join(rows) + "\n")


def test_listed_subset_selects_the_same_images_and_refuses_more(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    source, out, restored = tmp_path / "imagenet", tmp_path / "out", tmp_path / "restored"
    _fake_imagenet(source)
    monkeypatch.setattr(stage_imagenet100, "PER_CLASS", 3)
    monkeypatch.setattr(sys, "argv", ["stage", "--imagenet", str(source), "--output-dir", str(out)])
    stage_imagenet100.main()

    # What fetch_azure_assets.py --only imagenet100 lands: every listed file at its name.
    files = json.loads((out / "files.json").read_text())
    for name, path in files.items():
        (restored / name).parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(path, restored / name)
    assert len(files) == 2 + 300 + 300 + 1
    classes = imagenet100_classes(restored)
    assert classes == imagenet100_classes(source) and len(classes) == 100
    for select in (imagenet100_train, imagenet100_val):
        assert select(restored, classes, 3) == select(source, classes, 3)
    manifest = json.loads((restored / stage_imagenet100.MANIFEST).read_text())
    assert manifest["train"] == imagenet100_train(source, classes, 3)
    assert manifest["val"] == imagenet100_val(source, classes, 3)
    # The subset has only the first three training images, so asking for four fails
    # loudly instead of returning fewer.
    with pytest.raises(ValueError, match="fewer than 4"):
        imagenet100_train(restored, classes, 4)
