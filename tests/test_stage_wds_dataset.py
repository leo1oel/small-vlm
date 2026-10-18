"""Tests for devtools/stage_wds_dataset.py on synthetic sources (no network)."""

import hashlib
import importlib.util
import io
import json
import shutil
import sys
import tarfile
from pathlib import Path
from types import SimpleNamespace

import pytest

pa = pytest.importorskip("pyarrow")
pq = pytest.importorskip("pyarrow.parquet")
PIL_Image = pytest.importorskip("PIL.Image")

_SPEC = importlib.util.spec_from_file_location(
    "stage_wds_dataset", Path(__file__).resolve().parents[1] / "devtools" / "stage_wds_dataset.py"
)
assert _SPEC is not None and _SPEC.loader is not None
stage = importlib.util.module_from_spec(_SPEC)
# Dataclasses look their module up in sys.modules while the class is created.
sys.modules["stage_wds_dataset"] = stage
_SPEC.loader.exec_module(stage)


def _jpeg(color: tuple[int, int, int]) -> bytes:
    buf = io.BytesIO()
    PIL_Image.new("RGB", (24, 16), color).save(buf, format="JPEG")
    return buf.getvalue()


class FakeBlob:
    def __init__(self, container: "FakeContainer", name: str):
        self.container, self.name = container, name

    def upload_blob(self, data, overwrite, max_concurrency, validate_content, metadata=None):
        assert overwrite and max_concurrency == 1 and validate_content
        self.container.blobs[self.name] = data if isinstance(data, bytes) else data.read()

    def get_blob_properties(self):
        return SimpleNamespace(size=len(self.container.blobs[self.name]))

    def download_blob(self, max_concurrency=1):
        return SimpleNamespace(readall=lambda: self.container.blobs[self.name])


class FakeContainer:
    def __init__(self):
        self.blobs: dict[str, bytes] = {}

    def get_blob_client(self, blob: str) -> FakeBlob:
        return FakeBlob(self, blob)

    def list_blobs(self, name_starts_with: str):
        for name, data in sorted(self.blobs.items()):
            if name.startswith(name_starts_with):
                yield SimpleNamespace(name=name, size=len(data))


def _llava_parquet(path: Path, rows: list[tuple[str, bytes, str]]) -> None:
    table = pa.table(
        {
            "id": [row[0] for row in rows],
            "image": [{"bytes": row[1], "path": None} for row in rows],
            "conversations": [
                [{"from": "human", "value": "<image>"}, {"from": "gpt", "value": row[2]}]
                for row in rows
            ],
            "data_source": ["test"] * len(rows),
        }
    )
    pq.write_table(table, path)


@pytest.fixture
def recap_source(tmp_path, monkeypatch):
    """Two parquet files of 5 and 4 rows: one empty caption, one unreadable image, one
    evaluation image; shards of 3 samples."""
    src = tmp_path / "hf"
    src.mkdir()
    eval_image = _jpeg((1, 2, 3))
    first = [(f"a{i}", _jpeg((10 * i, 0, 0)), f"caption a{i}") for i in range(5)]
    first[1] = ("a1", _jpeg((10, 0, 0)), "  ")
    second = [(f"b{i}", _jpeg((0, 10 * i, 0)), f"caption b{i}") for i in range(4)]
    second[0] = ("b0", b"not an image", "caption b0")
    second[2] = ("b2", eval_image, "caption b2")
    _llava_parquet(src / "f0.parquet", first)
    _llava_parquet(src / "f1.parquet", second)
    source = stage.Source(
        repo="test/recap",
        revision="0" * 40,
        layout="llava-parquet",
        files=("f0.parquet", "f1.parquet"),
        samples=9,
        terms="test terms",
    )
    monkeypatch.setitem(stage.SOURCES, "test-recap", source)
    monkeypatch.setattr(stage, "SHARD_SIZE", 3)

    def fetch(url: str, dest: Path) -> str:
        dest.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(src / url.rsplit("/", 1)[-1], dest)
        return stage.sha256_file(dest)

    return SimpleNamespace(fetch=fetch, excluded={hashlib.sha256(eval_image).hexdigest()})


def _read_samples(tar_path: Path, idx_path: Path) -> list[dict[str, bytes]]:
    """Read each sample at its index offset, as energon's itar reader does."""
    raw = idx_path.read_bytes()
    offsets = [int.from_bytes(raw[i : i + 8], "little") for i in range(0, len(raw), 8)]
    data = tar_path.read_bytes()
    samples = []
    for start, end in zip(offsets, offsets[1:], strict=False):
        members = {}
        with tarfile.open(fileobj=io.BytesIO(data[start:end] + b"\0" * 1024)) as tar:
            for member in tar:
                handle = tar.extractfile(member)
                members[member.name.split(".", 1)[1]] = handle.read() if handle else b""
        samples.append(members)
    return samples


def test_convert_writes_loader_layout_and_drops_bad_records(tmp_path, recap_source):
    container = FakeContainer()
    state = stage.convert(
        "test-recap",
        tmp_path / "work",
        container,
        excluded_images=recap_source.excluded,
        fetch=recap_source.fetch,
    )

    assert state["complete"] and state["published_sample_count"] == 6
    assert state["dropped"] == {"unreadable_image": 1, "empty_caption": 1, "eval_image": 1}
    assert state["input_records"] == 9
    prefix = "yiming/test-recap"
    pipeline = json.loads(container.blobs[f"{prefix}/manifests/pipeline-state.json"])
    assert pipeline["next_shard_index"] == 2 and pipeline["published_sample_count"] == 6
    assert set(pipeline["source_sha256"]) == {"f0.parquet", "f1.parquet"}
    # Uploaded tars are removed locally; the manifests stay.
    assert not list((tmp_path / "work" / "shards").glob("*.tar"))

    captions = []
    for index in range(2):
        archive = f"test-recap-{index:06d}.tar"
        tar = tmp_path / archive
        tar.write_bytes(container.blobs[f"{prefix}/shards/{archive}"])
        idx = tmp_path / f"{archive}.idx"
        idx.write_bytes(container.blobs[f"{prefix}/shards/{archive}.idx"])
        manifest = json.loads(container.blobs[f"{prefix}/manifests/shards/{archive}.manifest.json"])
        assert manifest["archive_sha256"] == stage.sha256_file(tar)
        assert manifest["archive_size_bytes"] == tar.stat().st_size
        samples = _read_samples(tar, idx)
        assert len(samples) == manifest["sample_count"] == 3
        for sample, entry in zip(samples, manifest["samples"], strict=True):
            record = json.loads(sample["json"])
            assert record["source"] == "test-recap"
            assert entry["image_sha256"] == hashlib.sha256(sample["jpg"]).hexdigest()
            captions.append(record["gpt_caption"])
    assert captions == [
        "caption a0",
        "caption a2",
        "caption a3",
        "caption a4",
        "caption b1",
        "caption b3",
    ]

    report = stage.verify_manifest_layout(container, prefix)
    assert report["problems"] == [] and report["samples"] == 6 and report["shards"] == 2


def test_convert_resumes_after_the_last_uploaded_shard(tmp_path, recap_source):
    reference = FakeContainer()
    stage.convert(
        "test-recap",
        tmp_path / "ref",
        reference,
        excluded_images=recap_source.excluded,
        fetch=recap_source.fetch,
    )

    container = FakeContainer()
    calls = {"uploads": 0}
    original = FakeBlob.upload_blob

    def crash_on_fourth(self, *args, **kwargs):
        calls["uploads"] += 1
        if calls["uploads"] == 4:  # the second shard's tar
            raise KeyboardInterrupt("simulated crash")
        return original(self, *args, **kwargs)

    FakeBlob.upload_blob = crash_on_fourth
    try:
        with pytest.raises(KeyboardInterrupt):
            stage.convert(
                "test-recap",
                tmp_path / "work",
                container,
                excluded_images=recap_source.excluded,
                fetch=recap_source.fetch,
            )
    finally:
        FakeBlob.upload_blob = original
    saved = json.loads((tmp_path / "work" / "state.json").read_text())
    assert saved["next_shard_index"] == 1 and not saved["complete"]

    state = stage.convert(
        "test-recap",
        tmp_path / "work",
        container,
        excluded_images=recap_source.excluded,
        fetch=recap_source.fetch,
    )
    assert state["published_sample_count"] == 6 and state["input_records"] == 9
    assert state["dropped"] == {"unreadable_image": 1, "empty_caption": 1, "eval_image": 1}

    # Byte-identical to an uninterrupted run, except the pipeline state's timestamp.
    def published(blobs):
        return {name: data for name, data in blobs.items() if "pipeline-state" not in name}

    assert published(container.blobs) == published(reference.blobs)


def test_converted_dataset_loads_through_the_manifest_loader(tmp_path, recap_source):
    pytest.importorskip("megatron.energon")
    from vlm.data.energon_wds import cook_mm_chat_wds, manifest_shard_layout

    stage.convert(
        "test-recap",
        tmp_path / "work",
        None,
        excluded_images=recap_source.excluded,
        fetch=recap_source.fetch,
    )
    root = tmp_path / "work"
    layout = manifest_shard_layout(str(root))
    assert layout is not None
    _, shards = layout
    assert [shard.count for shard in shards] == [3, 3]
    sample = _read_samples(
        root / "shards" / shards[0].name, root / "shards" / f"{shards[0].name}.idx"
    )[0]
    cooked = cook_mm_chat_wds(
        {"__key__": "s/0", "__restore_key__": (), "__subflavors__": {}, **sample}
    )
    assert cooked.source == "test-recap"
    assert cooked.messages[1]["content"] == "caption a0"
    assert len(cooked.image_bytes) == 1


def test_packed_captions_are_unpacked_one_record_per_image(tmp_path):
    path = tmp_path / "packed.tar"
    with tarfile.open(path, "w") as tar:
        for key, count in (("ps_1", 2), ("ps_2", 1)):
            meta = {
                "images": [f"/data/coyo/{key}-{i}.jpg" for i in range(count)],
                "captions": [f"{key} caption {i}" for i in range(count)],
                "prompts": ["<image>"] * count,
            }
            members = {f"{key}.img{i}.jpg": _jpeg((i, i, i)) for i in range(count)}
            members[f"{key}.json"] = json.dumps(meta).encode()
            for name, data in members.items():
                info = tarfile.TarInfo(name)
                info.size = len(data)
                tar.addfile(info, io.BytesIO(data))
    records = list(stage.packed_wds_records(path, "packed.tar"))
    assert [record.caption for record in records] == [
        "ps_1 caption 0",
        "ps_1 caption 1",
        "ps_2 caption 0",
    ]
    assert [record.provenance["source_row"] for record in records] == [0, 1, 2]
    assert records[1].provenance["data_source"] == "/data/coyo/ps_1-1.jpg"
    assert all(stage.image_extension(record.image) == "jpg" for record in records)


def test_verify_prepared_layout_reports_missing_and_stale_indexes():
    container = FakeContainer()
    prefix = "yiming/prepared"
    container.blobs[f"{prefix}/.nv-meta/.info.json"] = json.dumps(
        {"shard_counts": {"00000.tar": 2, "00001.tar": 1}}
    ).encode()
    container.blobs[f"{prefix}/00000.tar"] = b"x" * 10
    container.blobs[f"{prefix}/00000.tar.idx"] = b"\0" * 24
    container.blobs[f"{prefix}/00001.tar"] = b"x" * 5
    container.blobs[f"{prefix}/00001.tar.idx"] = b"\0" * 8
    report = stage.verify_prepared_layout(container, prefix)
    assert report["samples"] == 3 and report["shards"] == 2
    assert report["problems"] == ["00001.tar.idx: size 8"]
