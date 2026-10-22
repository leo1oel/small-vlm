"""Tests for devtools/fetch_azure_assets.py against an in-memory container (no network)."""

import hashlib
import importlib.util
import json
from pathlib import Path
from types import SimpleNamespace

import pytest

_SPEC = importlib.util.spec_from_file_location(
    "fetch_azure_assets", Path(__file__).resolve().parents[1] / "devtools" / "fetch_azure_assets.py"
)
assert _SPEC is not None and _SPEC.loader is not None
fetch_azure_assets = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(fetch_azure_assets)


def sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


class FakeDownload:
    def __init__(self, data: bytes):
        self.data = data

    def chunks(self):
        yield self.data[:3]
        yield self.data[3:]


class FakeBlob:
    def __init__(self, container: "FakeContainer", name: str):
        self.container, self.name = container, name

    def download_blob(self, max_concurrency: int = 1):
        assert max_concurrency == 1
        self.container.downloads.append(self.name)
        return FakeDownload(self.container.blobs[self.name])


class FakeContainer:
    def __init__(self, blobs: dict[str, bytes]):
        self.blobs = blobs
        self.downloads: list[str] = []

    def get_blob_client(self, blob: str) -> FakeBlob:
        return FakeBlob(self, blob)

    def list_blobs(self, name_starts_with: str):
        for name, data in self.blobs.items():
            if name.startswith(name_starts_with):
                yield SimpleNamespace(name=name, size=len(data))


def test_fetch_downloads_verifies_and_skips_a_present_copy(tmp_path: Path) -> None:
    container = FakeContainer({"a/b.bin": b"payload"})
    dest = tmp_path / "x" / "b.bin"

    assert fetch_azure_assets.fetch(container, "a/b.bin", dest, sha256(b"payload"))
    assert dest.read_bytes() == b"payload"
    assert not fetch_azure_assets.fetch(container, "a/b.bin", dest, sha256(b"payload"))
    assert container.downloads == ["a/b.bin"]


def test_fetch_rejects_a_hash_mismatch_without_leaving_a_file(tmp_path: Path) -> None:
    container = FakeContainer({"a/b.bin": b"corrupted"})
    dest = tmp_path / "b.bin"

    with pytest.raises(ValueError, match="does not match"):
        fetch_azure_assets.fetch(container, "a/b.bin", dest, sha256(b"payload"))
    assert list(tmp_path.iterdir()) == []


def test_fetch_replaces_a_partial_copy(tmp_path: Path) -> None:
    container = FakeContainer({"a/b.bin": b"payload"})
    dest = tmp_path / "b.bin"
    dest.write_bytes(b"pay")

    assert fetch_azure_assets.fetch(container, "a/b.bin", dest, sha256(b"payload"))
    assert dest.read_bytes() == b"payload"


def test_coco1000_checks_each_image_against_the_manifest(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    prefix = fetch_azure_assets.COCO1000_PREFIX
    manifest = json.dumps(
        {
            "samples": [
                {"image": "images/1.jpg", "image_sha256": sha256(b"one")},
                {"image": "images/2.jpg", "image_sha256": sha256(b"two")},
            ]
        }
    ).encode()
    monkeypatch.setattr(fetch_azure_assets, "COCO1000_MANIFEST_SHA256", sha256(manifest))
    blobs = {
        f"{prefix}/manifest.json": manifest,
        f"{prefix}/images/1.jpg": b"one",
        f"{prefix}/images/2.jpg": b"tampered",
    }

    with pytest.raises(ValueError, match="images/2.jpg"):
        fetch_azure_assets.fetch_coco1000(FakeContainer(blobs), tmp_path)
    assert (tmp_path / "images" / "1.jpg").read_bytes() == b"one"
    assert not (tmp_path / "images" / "2.jpg").exists()


def test_checkpoint_lands_under_the_profile_layout(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    name = fetch_azure_assets.ARM_E
    files = {"model.safetensors": b"weights", "vision_distill_config.json": b"{}"}
    monkeypatch.setitem(
        fetch_azure_assets.CHECKPOINTS, name, {file: sha256(data) for file, data in files.items()}
    )
    prefix = f"{fetch_azure_assets.CHECKPOINTS_PREFIX}/{name}"
    container = FakeContainer({f"{prefix}/{file}": data for file, data in files.items()})

    fetch_azure_assets.fetch_checkpoint(container, tmp_path, name)

    checkpoint = tmp_path / "campaign-siglip2-naflex-imagenet-10ep-arm-e-attn-copy/checkpoint-12520"
    assert sorted(path.name for path in checkpoint.iterdir()) == sorted(files)
    assert (checkpoint / "model.safetensors").read_bytes() == b"weights"


def test_sets_cover_every_pinned_checkpoint() -> None:
    sets = fetch_azure_assets.CHECKPOINT_SETS
    recipes = {
        "checkpoint",
        "visual-effect",
        "visual-credit",
        "reverse-native",
        "final-token-kd",
        "kv-interface",
    }
    assert set(sets["distill"]) == {name for key in recipes for name in sets[key]}
    assert set(sets["distill"]) | set(sets["phase0"]) | set(sets["checkpoint-1.7b"]) == set(
        fetch_azure_assets.CHECKPOINTS
    )
    assert all(name in fetch_azure_assets.CHECKPOINTS for names in sets.values() for name in names)


def test_every_campaign_stage1_default_is_fetchable() -> None:
    # Another cluster's N-dist and X-dist arms read campaign.py's Stage-1 default of
    # their size from VLM_CHECKPOINTS, so each one has a pinned copy and a set.
    import campaign

    sets = fetch_azure_assets.CHECKPOINT_SETS
    for size, name in campaign.STAGE1_DEFAULTS.items():
        assert {"model.safetensors", "vision_distill_config.json"} <= set(
            fetch_azure_assets.CHECKPOINTS[name]
        )
        assert name in sets["checkpoint" if size == "0.6b" else f"checkpoint-{size}"]


def test_pinned_weights_match_the_identities_load_model_checks() -> None:
    from vlm.utils import checkpoint_identity

    approved = [
        value
        for value in vars(checkpoint_identity).values()
        if isinstance(value, checkpoint_identity.ApprovedCheckpoint)
    ]
    assert approved
    for checkpoint in approved:
        files = fetch_azure_assets.CHECKPOINTS[checkpoint.name]
        assert files["model.safetensors"] == checkpoint.weights_sha256


def test_encoder_recap_checks_tars_against_their_shard_manifests(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    name, prefix, _ = fetch_azure_assets.WDS_DATASETS["encoder-recap"]
    state = json.dumps({"next_shard_index": 2}).encode()
    monkeypatch.setitem(
        fetch_azure_assets.WDS_DATASETS, "encoder-recap", (name, prefix, sha256(state))
    )
    blobs = {f"{prefix}/manifests/pipeline-state.json": state}
    for index, tar in enumerate([b"shard zero", b"shard one"]):
        name = f"encoder-recap-clean-v1-{index:06d}.tar"
        blobs[f"{prefix}/manifests/shards/{name}.manifest.json"] = json.dumps(
            {"archive_sha256": sha256(tar)}
        ).encode()
        blobs[f"{prefix}/shards/{name}"] = tar
        blobs[f"{prefix}/shards/{name}.idx"] = b"index"
    blobs[f"{prefix}/manifests/runs/ignored.json"] = b"not read by the loader"
    container = FakeContainer(blobs)

    fetch_azure_assets.fetch_dataset(container, tmp_path, "encoder-recap")

    root = tmp_path / "encoder-recap-clean-v1"
    assert (root / "shards/encoder-recap-clean-v1-000001.tar").read_bytes() == b"shard one"
    assert len(container.downloads) == 7
    assert not (root / "manifests/runs").exists()

    blobs[f"{prefix}/shards/encoder-recap-clean-v1-000001.tar"] = b"shard 1ne"
    (root / "shards/encoder-recap-clean-v1-000001.tar").unlink()
    with pytest.raises(ValueError, match="000001.tar: sha256"):
        fetch_azure_assets.fetch_dataset(container, tmp_path, "encoder-recap")


def test_fetch_by_size_rejects_a_truncated_download(tmp_path: Path) -> None:
    container = FakeContainer({"a/b.idx": b"trunc"})

    with pytest.raises(ValueError, match="size 5 does not match 8"):
        fetch_azure_assets.fetch(container, "a/b.idx", tmp_path / "b.idx", 8)
    assert list(tmp_path.iterdir()) == []


def test_prepared_dataset_checks_shards_and_indexes_by_size(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    prefix = "yiming/Prepared/train-wds"
    info = json.dumps({"shard_counts": {"00000.tar": 2, "00001.tar": 1}}).encode()
    monkeypatch.setitem(
        fetch_azure_assets.PREPARED_DATASETS,
        "prepared",
        ("Prepared/train-wds", prefix, sha256(info)),
    )
    blobs = {
        f"{prefix}/.nv-meta/.info.json": info,
        f"{prefix}/.nv-meta/dataset.yaml": b"__class__: CrudeWebdataset",
        f"{prefix}/.nv-meta/index.sqlite": b"sqlite",
        f"{prefix}/sizes.json": b"{}",
        f"{prefix}/00000.tar": b"shard zero",
        f"{prefix}/00000.tar.idx": b"\0" * 24,
        f"{prefix}/00001.tar": b"shard one",
        f"{prefix}/00001.tar.idx": b"\0" * 16,
    }
    container = FakeContainer(blobs)

    fetch_azure_assets.fetch_dataset(container, tmp_path, "prepared")

    root = tmp_path / "Prepared/train-wds"
    assert (root / "00001.tar").read_bytes() == b"shard one"
    assert (root / ".nv-meta/index.sqlite").read_bytes() == b"sqlite"
    assert container.downloads[0] == f"{prefix}/.nv-meta/.info.json"
    assert len(container.downloads) == 8

    blobs[f"{prefix}/00001.tar.idx"] = b"\0" * 8
    (root / "00001.tar.idx").unlink()
    with pytest.raises(ValueError, match="00001.tar.idx: size 8 does not match 16"):
        fetch_azure_assets.fetch_dataset(container, tmp_path, "prepared")


def test_eval_set_checks_every_file_against_its_pinned_sums(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    prefix = f"{fetch_azure_assets.ARTIFACTS_PREFIX}/evalset-test"
    files = {"manifest.json": b"{}", "00001-a.jpg": b"one", "00002-b.jpg": b"two"}
    sums = json.dumps({name: sha256(data) for name, data in files.items()}).encode()
    monkeypatch.setitem(fetch_azure_assets.EVAL_SETS, "test", ("evalset-test", sha256(sums)))
    blobs = {f"{prefix}/{name}": data for name, data in files.items()}
    blobs[f"{prefix}/sha256sums.json"] = sums
    blobs[f"{prefix}/00002-b.jpg"] = b"tampered"
    container = FakeContainer(blobs)

    with pytest.raises(ValueError, match="00002-b.jpg"):
        fetch_azure_assets.fetch_eval_set(container, tmp_path, "test")
    blobs[f"{prefix}/00002-b.jpg"] = b"two"
    fetch_azure_assets.fetch_eval_set(container, tmp_path, "test")
    assert (tmp_path / "evalset-test/00002-b.jpg").read_bytes() == b"two"
    assert "recap256" in fetch_azure_assets.EVAL_SETS


def test_imagenet100_lands_in_the_imagenet_layout_beside_a_named_listing(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    name = "imagenet100-test"
    prefix = f"{fetch_azure_assets.ARTIFACTS_PREFIX}/{name}"
    files = {
        "LOC_val_solution.csv": b"ImageId,PredictionString\n",
        "ILSVRC/Data/CLS-LOC/train/n01/n01_1.JPEG": b"train",
        "ILSVRC/Data/CLS-LOC/val/ILSVRC2012_val_00000001.JPEG": b"val",
    }
    sums = json.dumps({file: sha256(data) for file, data in files.items()}).encode()
    monkeypatch.setattr(fetch_azure_assets, "IMAGENET100", (name, sha256(sums)))
    blobs = {f"{prefix}/{file}": data for file, data in files.items()}
    blobs[f"{prefix}/sha256sums.json"] = sums
    container = FakeContainer(blobs)

    fetch_azure_assets.fetch_imagenet100(container, tmp_path)
    for file, data in files.items():
        assert (tmp_path / file).read_bytes() == data
    assert (tmp_path / f"{name}.sha256sums.json").read_bytes() == sums
    assert not (tmp_path / "sha256sums.json").exists()

    monkeypatch.setattr(fetch_azure_assets, "IMAGENET100", (name, sha256(b"other")))
    (tmp_path / f"{name}.sha256sums.json").unlink()
    with pytest.raises(ValueError, match="sha256sums.json"):
        fetch_azure_assets.fetch_imagenet100(container, tmp_path)
