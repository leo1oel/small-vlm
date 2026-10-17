"""Cooldown branches start from another run's checkpoint, and a run longer than one
Slurm job saves and stops before the wall limit (docs/campaign-training.md)."""

import importlib
import json
from types import SimpleNamespace

import pytest
import torch
from test_caption_structure import tiny_model

from vlm.train.train import _validate_branch_checkpoint, train
from vlm.train.training_arguments import TrainingArguments
from vlm.train.vlm_trainer import (
    CHECKPOINT_COMPLETE_MARKER,
    WallClockStopCallback,
    parse_stop_at,
)

train_module = importlib.import_module("vlm.train.train")


def _checkpoint(root, step, *, optimizer=True, marker=True):
    path = root / f"checkpoint-{step}"
    path.mkdir(parents=True)
    if optimizer:
        (path / "optimizer.pt").write_bytes(b"")
    (path / "trainer_state.json").write_text(json.dumps({"global_step": step}))
    if marker:
        (path / CHECKPOINT_COMPLETE_MARKER).write_text("{}")
    return str(path)


def test_branch_source_must_be_a_complete_full_checkpoint(tmp_path):
    good = _checkpoint(tmp_path / "main", 680)
    assert _validate_branch_checkpoint(good, energon=False) == good
    with pytest.raises(FileNotFoundError):
        _validate_branch_checkpoint(str(tmp_path / "main/checkpoint-999"), energon=False)
    weights_only = _checkpoint(tmp_path / "main", 1000, optimizer=False)
    with pytest.raises(ValueError, match="no optimizer state"):
        _validate_branch_checkpoint(weights_only, energon=False)
    unfinished = _checkpoint(tmp_path / "main", 1360, marker=False)
    with pytest.raises(ValueError, match="incomplete"):
        _validate_branch_checkpoint(unfinished, energon=False)
    (tmp_path / "main/checkpoint-0").mkdir()
    with pytest.raises(ValueError, match="checkpoint-0"):
        _validate_branch_checkpoint(str(tmp_path / "main/checkpoint-0"), energon=False)


class _RecordingTrainer:
    instances: list["_RecordingTrainer"] = []

    def __init__(self, *args, **kwargs):
        self.trained_from = "not called"
        self.callbacks = []
        self.state = SimpleNamespace(global_step=0)
        _RecordingTrainer.instances.append(self)

    def add_callback(self, callback):
        self.callbacks.append(callback)

    def train(self, resume_from_checkpoint=None):
        self.trained_from = resume_from_checkpoint
        self.state = SimpleNamespace(global_step=1)

    def save_state(self):
        pass


def _args(output_dir, **kwargs):
    return TrainingArguments(
        output_dir=str(output_dir),
        max_steps=850,
        per_device_train_batch_size=1,
        report_to="none",
        version="plain",
        use_cpu=True,
        **kwargs,
    )


def _model():
    return tiny_model(
        cross_modal_mask_mode="none", source_routed_attention_mode="none", visual_expert=False
    ).to(torch.float32)


def test_a_branch_starts_from_its_source_then_resumes_its_own_saves(tmp_path, monkeypatch):
    source = _checkpoint(tmp_path / "main", 680)
    branch = tmp_path / "cooldown"
    monkeypatch.setattr(train_module, "VLMTrainer", _RecordingTrainer)
    monkeypatch.setattr(train_module, "safe_save_model_for_hf_trainer", lambda **_: None)
    args = _args(branch, branch_from_checkpoint=source)
    train(_model(), args, {"train_dataset": None}, processor=None)
    assert _RecordingTrainer.instances[-1].trained_from == source
    # A requeue after the branch saved continues from the branch, not the source.
    own = _checkpoint(branch, 700)
    train(_model(), args, {"train_dataset": None}, processor=None)
    assert _RecordingTrainer.instances[-1].trained_from == own


def test_a_branch_of_a_finished_horizon_does_not_train(tmp_path, monkeypatch):
    source = _checkpoint(tmp_path / "main", 900)
    monkeypatch.setattr(train_module, "VLMTrainer", _RecordingTrainer)
    train(
        _model(),
        _args(tmp_path / "b", branch_from_checkpoint=source),
        {"train_dataset": None},
        None,
    )
    assert _RecordingTrainer.instances[-1].trained_from == "not called"


def test_parse_stop_at():
    assert parse_stop_at(None) is None and parse_stop_at("") is None
    assert parse_stop_at("1792000000") == 1792000000.0
    for bad in ("soon", "-5", "inf"):
        with pytest.raises(ValueError):
            parse_stop_at(bad)


def test_wall_clock_stop_saves_and_stops_once_past_the_deadline():
    now = [100.0]
    callback = WallClockStopCallback(stop_at=150.0, clock=lambda: now[0])
    state = SimpleNamespace(global_step=10)
    control = SimpleNamespace(should_save=False, should_training_stop=False)
    callback.on_step_end(None, state, control)
    assert not control.should_save and not control.should_training_stop
    now[0] = 151.0
    callback.on_step_end(None, state, control)
    assert control.should_save and control.should_training_stop and callback.stopped


class _StoppedTrainer(_RecordingTrainer):
    saved_root = False

    def train(self, resume_from_checkpoint=None):
        for callback in self.callbacks:
            if isinstance(callback, WallClockStopCallback):
                callback.stopped = True
        self.state = SimpleNamespace(global_step=300)

    def save_state(self):
        _StoppedTrainer.saved_root = True


def test_a_deadline_stop_does_not_write_a_final_model(tmp_path, monkeypatch):
    monkeypatch.setenv("VLM_STOP_AT", "1")
    monkeypatch.setattr(train_module, "VLMTrainer", _StoppedTrainer)
    saved = []
    monkeypatch.setattr(
        train_module, "safe_save_model_for_hf_trainer", lambda **kw: saved.append(kw)
    )
    train(_model(), _args(tmp_path), {"train_dataset": None}, processor=None)
    assert any(
        isinstance(c, WallClockStopCallback) for c in _StoppedTrainer.instances[-1].callbacks
    )
    assert not _StoppedTrainer.saved_root and not saved
