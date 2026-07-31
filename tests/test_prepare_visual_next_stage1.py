import io
import json
import sys
import tarfile
from pathlib import Path

import pytest
import requests
from PIL import Image

sys.path.insert(0, str(Path(__file__).parents[1]))

import devtools.prepare_visual_next_stage1 as prepare
from devtools.prepare_visual_next_stage1 import (
    add_bytes,
    assigned_sources,
    checked_roots,
    encode_row,
    finalize,
    source_identity,
)


def test_roots_must_be_absolute_and_hf_cache_outside_home(tmp_path: Path):
    with pytest.raises(ValueError, match="absolute"):
        checked_roots("relative", str(tmp_path))
    with pytest.raises(ValueError, match="outside HOME"):
        checked_roots(str(Path.home() / "cache"), str(tmp_path))


def test_encode_preserves_pixels_and_caption_is_not_modified():
    source = Image.new("RGB", (3, 2), (12, 34, 56))
    buf = io.BytesIO()
    source.save(buf, "JPEG")
    caption = "  unchanged caption\n"
    encoded = encode_row({"id": "x", "image": {"bytes": buf.getvalue()}, "caption": caption})
    assert encoded is not None
    png, sample_id = encoded
    assert sample_id == "x"
    with Image.open(io.BytesIO(buf.getvalue())) as before, Image.open(io.BytesIO(png)) as after:
        assert list(before.getdata()) == list(after.getdata())
    assert caption == "  unchanged caption\n"


def test_structurally_unusable_rows_are_rejected():
    assert encode_row({"id": "x", "image": {"bytes": b"bad"}, "caption": "c"}) is None
    assert encode_row({"id": "x", "image": {"bytes": b"x"}, "caption": None}) is None


def test_tar_members_are_deterministic(tmp_path: Path):
    path = tmp_path / "x.tar"
    with tarfile.open(path, "w:") as archive:
        add_bytes(archive, "0000000000.json", json.dumps({"x": 1}).encode())
    with tarfile.open(path, "r:") as archive:
        member = archive.getmember("0000000000.json")
        assert member.mtime == 0
        assert member.mode == 0o644


def test_source_assignment_is_deterministic_and_disjoint():
    files = [{"path": f"p/{index:03d}.parquet"} for index in range(11)]
    assignments = [assigned_sources(files, task, 3) for task in range(3)]
    assert [[item["path"] for item in group] for group in assignments] == [
        ["p/000.parquet", "p/003.parquet", "p/006.parquet", "p/009.parquet"],
        ["p/001.parquet", "p/004.parquet", "p/007.parquet", "p/010.parquet"],
        ["p/002.parquet", "p/005.parquet", "p/008.parquet"],
    ]
    assert {item["path"] for group in assignments for item in group} == {
        item["path"] for item in files
    }


def test_resume_identity_binds_manifest_and_source():
    entry = {"path": "p/0.parquet", "size": 7, "sha256": "a" * 64}
    assert source_identity(entry, "b" * 64) == source_identity(dict(entry), "b" * 64)
    assert source_identity(entry, "b" * 64) != source_identity(entry, "c" * 64)
    assert source_identity(entry, "b" * 64) != source_identity({**entry, "size": 8}, "b" * 64)


def test_download_retries_interrupted_stream_from_scratch(tmp_path: Path, monkeypatch):
    payload = b"complete-payload"
    entry = {
        "path": "p/0.parquet",
        "size": len(payload),
        "sha256": prepare.hashlib.sha256(payload).hexdigest(),
    }
    calls = 0

    class Response:
        def __enter__(self):
            return self

        def __exit__(self, *args):
            return False

        def raise_for_status(self):
            return None

        def iter_content(self, _size):
            nonlocal calls
            calls += 1
            if calls == 1:
                yield b"partial"
                raise requests.exceptions.ChunkedEncodingError("interrupted")
            yield payload

    monkeypatch.setattr(prepare.requests, "get", lambda *args, **kwargs: Response())
    monkeypatch.setattr(prepare.time, "sleep", lambda _seconds: None)
    destination = tmp_path / "source.parquet"
    prepare.download_source(entry, destination)
    assert calls == 2
    assert destination.read_bytes() == payload
    assert not destination.with_suffix(".part").exists()


def _commit_segment(root: Path, entry: dict, manifest_sha: str, rows: list[str]) -> None:
    identity = source_identity(entry, manifest_sha)
    segments = root / "segments"
    segments.mkdir(exist_ok=True)
    segment = segments / f"{identity}.tar"
    with tarfile.open(segment, "w:") as archive:
        for index, value in enumerate(rows):
            local = f"{index:010d}"
            annotation = {
                "source_file": entry["path"],
                "source_row": index,
                "value": value,
                "messages": [{"content": [{"path": f"{local}.img0.png"}]}],
            }
            add_bytes(archive, f"{local}.img0.png", value.encode())
            add_bytes(archive, f"{local}.json", json.dumps(annotation).encode())
    marker = {
        "identity": identity,
        "valid_rows": len(rows),
        "segment_sha256": prepare.sha256_file(segment),
    }
    (segments / f"{identity}.json").write_text(json.dumps(marker))


def test_finalize_uses_global_lexical_order_and_exact_truncation(tmp_path: Path, monkeypatch):
    manifest_sha = "d" * 64
    files = [
        {"path": "p/a.parquet", "size": 1, "sha256": "a" * 64},
        {"path": "p/b.parquet", "size": 1, "sha256": "b" * 64},
        {"path": "p/c.parquet", "size": 1, "sha256": "c" * 64},
    ]
    # The first source is insufficient (one reject); finalization must continue.
    _commit_segment(tmp_path, files[0], manifest_sha, ["a0"])
    _commit_segment(tmp_path, files[1], manifest_sha, ["b0", "b1"])
    _commit_segment(tmp_path, files[2], manifest_sha, ["c0", "c1"])

    def fake_prepare(command, check):
        assert check
        assert command[command.index("--split-parts") + 1] == "train:{00000..00001}.tar"
        metadata = tmp_path / "train-wds/.nv-meta"
        metadata.mkdir()
        (metadata / ".info.json").write_text(
            json.dumps({"shard_counts": {"00000.tar": 2, "00001.tar": 2}})
        )

    monkeypatch.setattr(prepare.subprocess, "run", fake_prepare)
    finalize(tmp_path, {"files": files}, manifest_sha, "energon", target=4, shard_size=2)
    values = []
    for shard in sorted((tmp_path / "train-wds").glob("*.tar")):
        with tarfile.open(shard) as archive:
            for member in archive.getmembers():
                if member.name.endswith(".json"):
                    extracted = archive.extractfile(member)
                    assert extracted is not None
                    values.append(json.loads(extracted.read())["value"])
    assert values == ["a0", "b0", "b1", "c0"]
    assert json.loads((tmp_path / "COMPLETE.json").read_text())["examples"] == 4


def test_launcher_has_bounded_array_and_dependency_contract():
    launcher = (Path(__file__).parents[1] / "devtools/prepare_visual_next_stage1.slurm").read_text()
    assert "#SBATCH --time=23:45:00" in launcher
    assert "#SBATCH --array=0-7" in launcher
    assert "#SBATCH --requeue" not in launcher
    assert "SLURM_ARRAY_TASK_ID" in launcher and "SLURM_ARRAY_TASK_COUNT" in launcher
    assert '"${SOURCE_LIMIT:=371}"' in launcher
    assert '--source-limit "${SOURCE_LIMIT}"' in launcher
    assert "MODE=finalize" in launcher
    assert "afterok" in launcher
