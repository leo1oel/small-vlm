"""Resuming a finished run must not train past max_steps (audit 3, section 3.6).

A relaunch into a finished run directory auto-resumed checkpoint-<max_steps>,
took one extra update at learning rate 0, saved checkpoint-<max_steps + 1>
(rotating an older checkpoint away) and overwrote the run root's final model.
"""

import importlib
import json
from types import SimpleNamespace

import pytest
import torch
from test_caption_structure import tiny_model

from vlm.train.train import resume_reaches_max_steps, train
from vlm.train.training_arguments import TrainingArguments

# vlm.train re-exports train(), which shadows the submodule attribute.
train_module = importlib.import_module("vlm.train.train")


def _checkpoint(root, step):
    path = root / f"checkpoint-{step}"
    path.mkdir(parents=True)
    (path / "optimizer.pt").write_bytes(b"")
    (path / "trainer_state.json").write_text(json.dumps({"global_step": step}))
    return str(path)


def test_resume_reaches_max_steps(tmp_path):
    finished = _checkpoint(tmp_path, 100)
    assert resume_reaches_max_steps(finished, 100)
    assert resume_reaches_max_steps(finished, 99)
    assert not resume_reaches_max_steps(finished, 101)
    assert not resume_reaches_max_steps(finished, -1)  # epoch-based horizon
    assert not resume_reaches_max_steps(None, 100)
    assert not resume_reaches_max_steps(str(tmp_path / "missing"), 100)


class _RecordingTrainer:
    instances: list["_RecordingTrainer"] = []

    def __init__(self, *args, **kwargs):
        self.trained_from = "not called"
        _RecordingTrainer.instances.append(self)

    def add_callback(self, callback):
        pass

    def train(self, resume_from_checkpoint=None):
        self.trained_from = resume_from_checkpoint

    def save_state(self):
        raise AssertionError("a finished run must not save state again")


@pytest.mark.parametrize("max_steps,trains", [(4, False), (6, True)])
def test_train_returns_without_touching_a_finished_run(tmp_path, monkeypatch, max_steps, trains):
    _checkpoint(tmp_path, 2)
    newest = _checkpoint(tmp_path, 4)
    _RecordingTrainer.instances.clear()
    monkeypatch.setattr(train_module, "VLMTrainer", _RecordingTrainer)
    monkeypatch.setattr(train_module, "safe_save_model_for_hf_trainer", lambda **_: None)
    args = TrainingArguments(
        output_dir=str(tmp_path),
        max_steps=max_steps,
        per_device_train_batch_size=1,
        report_to="none",
        version="plain",
        use_cpu=True,
    )
    model = tiny_model(
        cross_modal_mask_mode="none", source_routed_attention_mode="none", visual_expert=False
    ).to(torch.float32)
    if trains:
        with pytest.raises(AssertionError, match="must not save state"):
            train(model, args, {"train_dataset": None}, processor=None)
        assert _RecordingTrainer.instances[-1].trained_from == newest
    else:
        train(model, args, {"train_dataset": None}, processor=None)
        assert _RecordingTrainer.instances[-1].trained_from == "not called"
    assert sorted(path.name for path in tmp_path.iterdir()) == ["checkpoint-2", "checkpoint-4"]


class _SegmentTrainer(_RecordingTrainer):
    stop_step = 0
    state = SimpleNamespace(global_step=0)
    saved_root = False

    def train(self, resume_from_checkpoint=None):
        self.state = SimpleNamespace(global_step=self.stop_step)

    def save_state(self):
        self.saved_root = True


@pytest.mark.parametrize("stop_step,saves_root", [(2, False), (6, True)])
def test_segment_stop_does_not_write_a_final_model_to_the_run_root(
    tmp_path, monkeypatch, stop_step, saves_root
):
    """A VLM_SEGMENT_STEPS stop saved model.safetensors and trainer_state.json to
    the run root as if training had finished (audit 3, section 3.13)."""
    _SegmentTrainer.stop_step = stop_step
    _SegmentTrainer.instances.clear()
    monkeypatch.setenv("VLM_SEGMENT_STEPS", "2")
    monkeypatch.setattr(train_module, "VLMTrainer", _SegmentTrainer)
    saved_models = []
    monkeypatch.setattr(
        train_module, "safe_save_model_for_hf_trainer", lambda **kw: saved_models.append(kw)
    )
    args = TrainingArguments(
        output_dir=str(tmp_path),
        max_steps=6,
        per_device_train_batch_size=1,
        report_to="none",
        version="plain",
        use_cpu=True,
    )
    model = tiny_model(
        cross_modal_mask_mode="none", source_routed_attention_mode="none", visual_expert=False
    ).to(torch.float32)
    train(model, args, {"train_dataset": None}, processor=None)
    trainer = _SegmentTrainer.instances[-1]
    assert trainer.saved_root is saves_root
    assert bool(saved_models) is saves_root
