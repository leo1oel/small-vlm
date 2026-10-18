"""Tests for the external-cluster validation kit: devtools/compare_replay_curves.py and
devtools/upload_azure_checkpoints.py (no GPU, no network)."""

import hashlib
import importlib.util
import json
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

_DEVTOOLS = Path(__file__).resolve().parents[1] / "devtools"
# upload_azure_checkpoints imports checkpoint_return and fetch_azure_assets as top-level modules.
sys.path.insert(0, str(_DEVTOOLS))


def _load(name: str):
    spec = importlib.util.spec_from_file_location(name, _DEVTOOLS / f"{name}.py")
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


compare_replay_curves = _load("compare_replay_curves")
upload_azure_checkpoints = _load("upload_azure_checkpoints")


def _curve(scale: float = 1.0, grad_scale: float = 1.0, tokens_offset: int = 0) -> dict:
    loss = [12.0 - 9.0 * step / 300 for step in range(300)]
    return {
        "loss": [value * scale for value in loss],
        "grad_norm": [(200.0 / (1 + step)) * grad_scale for step in range(300)],
        "num_input_tokens_seen": [35_000 * (step + 1) + tokens_offset for step in range(300)],
    }


def _log_line(step_loss: float, grad: float, tokens: int) -> str:
    return (
        f"  0%| | 1/22667 {{'loss': '{step_loss:.4g}', 'grad_norm': '{grad:.4g}', "
        f"'learning_rate': '0', 'num_input_tokens_seen': {tokens}}}\n"
    )


def test_read_curve_parses_trainer_console_records(tmp_path: Path) -> None:
    log = tmp_path / "train.log"
    log.write_text(
        "noise\n"
        + _log_line(12.16, 223.3, 60)
        + "{'train_runtime': '1'}\n"
        + _log_line(12.04, 208.1, 113)
    )
    curve = compare_replay_curves.read_curve(log)
    assert curve == {
        "loss": [12.16, 12.04],
        "grad_norm": [223.3, 208.1],
        "num_input_tokens_seen": [60, 113],
    }


def test_read_curve_reads_trainer_state_log_history(tmp_path: Path) -> None:
    state = tmp_path / "trainer_state.json"
    state.write_text(
        json.dumps(
            {
                "log_history": [
                    {"step": 1, "loss": 12.1, "grad_norm": 200.0, "num_input_tokens_seen": 60},
                    {"step": 1, "train_runtime": 3.0},
                ]
            }
        )
    )
    assert compare_replay_curves.read_curve(state)["loss"] == [12.1]


def test_band_is_the_largest_pairwise_difference_either_way() -> None:
    runs = {"a": _curve(), "b": _curve(scale=1.001), "c": _curve(scale=0.999)}
    limits = compare_replay_curves.band(runs, ["a", "b", "c"])
    # b vs c relative to c is the largest: 1.001 / 0.999 - 1.
    assert limits["loss_mean_abs_rel_diff"] == pytest.approx(1.001 / 0.999 - 1)
    with pytest.raises(ValueError):
        compare_replay_curves.band(runs, ["a"])


def test_verdict_passes_inside_the_band_and_names_each_failure() -> None:
    shape = {
        "reference": "a",
        "band": ["a", "b"],
        "runs": {"a": _curve(), "b": _curve(scale=1.002, grad_scale=1.02)},
    }
    assert compare_replay_curves.verdict(shape, _curve(scale=1.001, grad_scale=1.01))["passed"]

    report = compare_replay_curves.verdict(shape, _curve(scale=1.01, tokens_offset=1))
    assert not report["passed"]
    assert any("token stream" in failure for failure in report["failures"])
    assert any(failure.startswith("loss_mean_abs_rel_diff") for failure in report["failures"])

    nan = _curve()
    nan["loss"][100] = float("nan")
    assert any("non-finite" in f for f in compare_replay_curves.verdict(shape, nan)["failures"])


def test_recorded_tillicum_reference_reproduces_the_validation_band() -> None:
    data = json.loads(compare_replay_curves.REFERENCE.read_text())
    shape = data["shapes"]["4xgpu-ga2"]
    limits = compare_replay_curves.band(shape["runs"], shape["band"])
    # docs/training-throughput.md#validation: 0.068% / 0.40% / 0.014% / 2.2% among the
    # baselines, and the default-lever run within 0.026% on the moving average.
    assert limits["loss_mean_abs_rel_diff"] == pytest.approx(0.000685, abs=2e-6)
    assert limits["loss_max_rel_diff"] == pytest.approx(0.00399, abs=2e-5)
    assert limits["ma50_rel_diff_at_end"] == pytest.approx(0.000255, abs=2e-6)
    assert limits["grad_norm_mean_abs_rel_diff_after_50"] == pytest.approx(0.0217, abs=2e-4)
    for name, run in shape["runs"].items():
        assert len(run["loss"]) == 300, name
        assert compare_replay_curves.verdict(shape, run)["passed"], name


class _FakeBlob:
    def __init__(self, container: "_FakeContainer", name: str):
        self.container, self.name = container, name

    def exists(self) -> bool:
        return self.name in self.container.blobs

    def get_blob_properties(self):
        data = self.container.blobs[self.name]
        return SimpleNamespace(
            size=len(data), metadata=dict(self.container.meta.get(self.name, {}))
        )

    def upload_blob(self, handle, length, overwrite, max_concurrency, metadata):
        assert overwrite and max_concurrency == 1
        self.container.uploads.append(self.name)
        self.container.blobs[self.name] = handle.read()
        self.container.meta[self.name] = dict(metadata)

    def set_blob_metadata(self, metadata):
        self.container.meta[self.name] = dict(metadata)

    def download_blob(self, max_concurrency=1):
        data = self.container.blobs[self.name]
        return SimpleNamespace(chunks=lambda: iter([data[:2], data[2:]]))


class _FakeContainer:
    def __init__(self):
        self.blobs: dict[str, bytes] = {}
        self.meta: dict[str, dict] = {}
        self.uploads: list[str] = []

    def get_blob_client(self, name: str) -> _FakeBlob:
        return _FakeBlob(self, name)


def test_upload_checkpoint_copies_read_files_and_verifies(tmp_path: Path) -> None:
    name = "run/full/checkpoint-22667"
    source = tmp_path / name
    source.mkdir(parents=True)
    files = {"model.safetensors": b"weights", "config.json": b"{}", "optimizer.pt": b"state"}
    for file, data in files.items():
        (source / file).write_bytes(data)
    container = _FakeContainer()

    pins = upload_azure_checkpoints.upload_checkpoint(container, tmp_path, name)

    prefix = f"{upload_azure_checkpoints.CHECKPOINTS_PREFIX}/{name}"
    assert pins == {
        "model.safetensors": hashlib.sha256(b"weights").hexdigest(),
        "config.json": hashlib.sha256(b"{}").hexdigest(),
    }
    assert sorted(container.blobs) == [f"{prefix}/config.json", f"{prefix}/model.safetensors"]
    # A rerun finds verified copies and uploads nothing.
    uploads = list(container.uploads)
    upload_azure_checkpoints.upload_checkpoint(container, tmp_path, name)
    assert container.uploads == uploads
    with pytest.raises(FileNotFoundError):
        upload_azure_checkpoints.upload_checkpoint(container, tmp_path, "run/missing")


def test_a_deterministic_shape_borrows_another_shapes_band() -> None:
    data = json.loads(compare_replay_curves.REFERENCE.read_text())
    one_gpu = data["shapes"]["1xgpu-ga8"]
    assert one_gpu["band_from"] == "4xgpu-ga2"
    # Tillicum's 1-GPU replays are bitwise identical, so their own band would be zero.
    assert compare_replay_curves.band(one_gpu["runs"], one_gpu["band"])["loss_max_rel_diff"] == 0
    reference = one_gpu["runs"][one_gpu["reference"]]
    nudged = {**reference, "loss": [value * 1.0002 for value in reference["loss"]]}
    assert not compare_replay_curves.verdict(one_gpu, nudged)["passed"]
    assert compare_replay_curves.verdict(one_gpu, nudged, data["shapes"])["passed"]


def test_upload_artifact_adds_a_sums_file_the_fetcher_can_pin(tmp_path: Path) -> None:
    source = tmp_path / "evalset"
    source.mkdir()
    (source / "manifest.json").write_bytes(b"{}")
    (source / "00001.jpg").write_bytes(b"image")
    container = _FakeContainer()

    pins = upload_azure_checkpoints.upload_artifact(container, source, "evalset")

    prefix = f"{upload_azure_checkpoints.ARTIFACTS_PREFIX}/evalset"
    sums = container.blobs[f"{prefix}/sha256sums.json"]
    assert json.loads(sums) == {
        "00001.jpg": hashlib.sha256(b"image").hexdigest(),
        "manifest.json": hashlib.sha256(b"{}").hexdigest(),
    }
    assert pins["sha256sums.json"] == hashlib.sha256(sums).hexdigest()


def test_upload_files_keeps_the_listed_layout(tmp_path: Path) -> None:
    (tmp_path / "elsewhere").mkdir()
    image = tmp_path / "elsewhere/n01_1.JPEG"
    image.write_bytes(b"pixels")
    container = _FakeContainer()

    pins = upload_azure_checkpoints.upload_files(
        container, {"train/n01/n01_1.JPEG": image}, "subset", "listing.json"
    )

    prefix = f"{upload_azure_checkpoints.ARTIFACTS_PREFIX}/subset"
    assert container.blobs[f"{prefix}/train/n01/n01_1.JPEG"] == b"pixels"
    assert json.loads(container.blobs[f"{prefix}/sha256sums.json"]) == {
        "train/n01/n01_1.JPEG": hashlib.sha256(b"pixels").hexdigest()
    }
    assert pins["train/n01/n01_1.JPEG"] == hashlib.sha256(b"pixels").hexdigest()
