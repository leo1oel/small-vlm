"""Tests for devtools/checkpoint_return.py against an in-memory container (no network)."""

import hashlib
import importlib.util
import json
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

DEVTOOLS = Path(__file__).resolve().parents[1] / "devtools"
sys.path.insert(0, str(DEVTOOLS))
_SPEC = importlib.util.spec_from_file_location(
    "checkpoint_return", DEVTOOLS / "checkpoint_return.py"
)
assert _SPEC is not None and _SPEC.loader is not None
checkpoint_return = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(checkpoint_return)

EXP = "2026-10-14-tiny"


class FakeBlob:
    def __init__(self, container, name):
        self.container, self.name = container, name

    def exists(self):
        return self.name in self.container.blobs

    def get_blob_properties(self):
        data = self.container.blobs[self.name]
        return SimpleNamespace(
            size=len(data), metadata=dict(self.container.meta.get(self.name, {}))
        )

    def upload_blob(self, handle, length, overwrite, max_concurrency, metadata):
        assert overwrite and max_concurrency == 1
        data = handle.read()
        assert len(data) == length
        self.container.uploads.append(self.name)
        self.container.blobs[self.name] = self.container.corrupt.get(self.name, data)
        self.container.meta[self.name] = dict(metadata)

    def set_blob_metadata(self, metadata):
        self.container.meta[self.name] = dict(metadata)

    def download_blob(self, max_concurrency=1):
        assert max_concurrency == 1
        data = self.container.blobs[self.name]
        return SimpleNamespace(chunks=lambda: iter([data[:2], data[2:]]))


class FakeContainer:
    def __init__(self):
        self.blobs, self.meta, self.corrupt = {}, {}, {}
        self.uploads = []

    def get_blob_client(self, name):
        return FakeBlob(self, name)

    def list_blobs(self, name_starts_with):
        return []


def _repo(tmp_path, return_checkpoints=""):
    root = tmp_path / "repo"
    spec = root / "experiments" / EXP / "README.md"
    spec.parent.mkdir(parents=True)
    spec.write_text(f"---\nid: {EXP}\n{return_checkpoints}\n---\n\n# Tiny\n")
    return root


def _run(tmp_path):
    run = tmp_path / "run"
    for step, complete in ((2, True), (4, True), (6, False)):
        ckpt = run / f"checkpoint-{step}"
        ckpt.mkdir(parents=True)
        (ckpt / "model.safetensors").write_bytes(f"weights-{step}".encode())
        (ckpt / "config.json").write_text("{}")
        (ckpt / "optimizer.pt").write_bytes(b"adam")
        (ckpt / "rng_state_0.pth").write_bytes(b"rng")
        (ckpt / "energon_state_rank0.pt").write_bytes(b"loader")
        if complete:
            (ckpt / "checkpoint_complete.json").write_text("{}")
    (run / "checkpoint-4" / "global_step4").mkdir()
    return run


def test_upload_sends_the_final_complete_checkpoint_without_optimizer_state(tmp_path):
    root, run, container = _repo(tmp_path), _run(tmp_path), FakeContainer()
    record_path = checkpoint_return.upload(container, root, EXP, "control", run, "delta")
    prefix = f"yiming/small-vlm/runs/delta/{EXP}/control/checkpoint-4"
    assert sorted(container.blobs) == [
        f"{prefix}/checkpoint_complete.json",
        f"{prefix}/config.json",
        f"{prefix}/model.safetensors",
    ]
    record = json.loads(record_path.read_text())
    assert record_path == root / "experiments" / EXP / "results/control/checkpoints.json"
    weights = record["checkpoints"]["checkpoint-4"]["files"]["model.safetensors"]
    assert weights == {
        "blob": f"{prefix}/model.safetensors",
        "bytes": len(b"weights-4"),
        "sha256": hashlib.sha256(b"weights-4").hexdigest(),
    }
    assert container.meta[weights["blob"]]["verified_sha256"] == weights["sha256"]
    # A rerun (an interrupted upload resumed) skips verified blobs.
    container.uploads.clear()
    checkpoint_return.upload(container, root, EXP, "control", run, "delta")
    assert container.uploads == []


def test_spec_steps_and_optimizer_state_are_added(tmp_path):
    root = _repo(tmp_path, "return_checkpoints: {steps: [2], optimizer: true}")
    run, container = _run(tmp_path), FakeContainer()
    record = json.loads(
        checkpoint_return.upload(container, root, EXP, "control", run, "delta").read_text()
    )
    assert sorted(record["checkpoints"]) == ["checkpoint-2", "checkpoint-4"]
    files = record["checkpoints"]["checkpoint-2"]["files"]
    assert {"optimizer.pt", "rng_state_0.pth", "energon_state_rank0.pt"} <= set(files)
    with pytest.raises(ValueError, match=r"no checkpoint for steps \[3\]"):
        checkpoint_return.upload(container, root, EXP, "control", run, "delta", steps=[3])


def test_a_corrupted_upload_is_caught_and_not_marked_verified(tmp_path):
    root, run, container = _repo(tmp_path), _run(tmp_path), FakeContainer()
    blob = f"yiming/small-vlm/runs/delta/{EXP}/control/checkpoint-4/model.safetensors"
    container.corrupt[blob] = b"weights-X"
    with pytest.raises(ValueError, match="sha256 read back"):
        checkpoint_return.upload(container, root, EXP, "control", run, "delta")
    assert "verified_sha256" not in container.meta[blob]


def test_fetch_lands_every_recorded_file_verified(tmp_path):
    root, run, container = _repo(tmp_path), _run(tmp_path), FakeContainer()
    checkpoint_return.upload(container, root, EXP, "control", run, "delta")
    dest = tmp_path / "returned"
    landed = checkpoint_return.fetch_returned(container, root, EXP, dest)
    target = dest / "delta" / EXP / "control" / "checkpoint-4"
    assert landed == [target]
    assert (target / "model.safetensors").read_bytes() == b"weights-4"
    only = tmp_path / "only"
    checkpoint_return.fetch_returned(container, root, EXP, only, only=["config.json"])
    assert [p.name for p in (only / "delta" / EXP / "control" / "checkpoint-4").iterdir()] == [
        "config.json"
    ]
    container.blobs[f"yiming/small-vlm/runs/delta/{EXP}/control/checkpoint-4/config.json"] = b"x"
    with pytest.raises(ValueError, match="does not match"):
        checkpoint_return.fetch_returned(container, root, EXP, tmp_path / "again")


def test_fetch_takes_only_the_requested_steps(tmp_path):
    """An analysis that needs one checkpoint does not pull every returned milestone."""
    root = _repo(tmp_path, "return_checkpoints: {steps: [2]}")
    run, container = _run(tmp_path), FakeContainer()
    checkpoint_return.upload(container, root, EXP, "control", run, "delta")
    dest = tmp_path / "returned"
    landed = checkpoint_return.fetch_returned(container, root, EXP, dest, steps=[4])
    assert landed == [dest / "delta" / EXP / "control" / "checkpoint-4"]
    assert not (dest / "delta" / EXP / "control" / "checkpoint-2").exists()
    with pytest.raises(ValueError, match=r"no returned checkpoint for steps \[3\]"):
        checkpoint_return.fetch_returned(container, root, EXP, tmp_path / "none", steps=[3])


def test_names_are_checked_and_sas_queries_redacted(tmp_path):
    root, run = _repo(tmp_path), _run(tmp_path)
    with pytest.raises(ValueError, match="lowercase"):
        checkpoint_return.upload(FakeContainer(), root, EXP, "Control", run, "delta")
    message = "403 for https://acct.blob.core.windows.net/data/x?sv=2024&sp=rw&sig=SECRET%3D end"
    assert "SECRET" not in checkpoint_return.redact(message)
    assert checkpoint_return.redact(message).endswith("/data/x?<sas> end")


def test_a_failure_prints_a_public_receipt_without_the_sdk_text(monkeypatch, capsys):
    class HttpResponseError(Exception):
        status_code = 403

    def refuse():
        raise HttpResponseError("AuthorizationFailure for https://a.blob/x?sv=1&sig=SECRET")

    monkeypatch.setattr(checkpoint_return, "container_from_env", refuse)
    assert checkpoint_return.main(["fetch", EXP, "--dest", "/nonexistent"]) == 1
    receipt = capsys.readouterr().err.splitlines()[-1]
    assert receipt == (
        'public-error: {"category": "http_error", "error_class": "HttpResponseError", '
        '"http_status": 403}'
    )
