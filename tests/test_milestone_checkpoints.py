import logging
import logging.config
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
import yaml
from torch import nn
from torch.utils.data import Dataset
from transformers import Trainer, TrainerCallback

import vlm
from vlm.train import vlm_trainer
from vlm.train.train import _resolve_auto_resume_checkpoint
from vlm.train.training_arguments import TrainingArguments
from vlm.train.vlm_trainer import MilestoneSaveCallback, VLMTrainer


class _TinyDataset(Dataset):
    def __len__(self):
        return 64

    def __getitem__(self, index):
        return {"x": torch.tensor([float(index)]), "labels": torch.tensor([0.0])}


class _TinyModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.config = SimpleNamespace()  # VLMTrainer.compute_loss reads model.config
        self.weight = nn.Parameter(torch.tensor(0.0))

    def forward(self, x, labels):
        return {"loss": ((x * self.weight - labels) ** 2).mean()}


class _TinyVLMTrainer(VLMTrainer):
    # The VLM parameter-group optimizer needs VLM module prefixes; this test
    # only exercises checkpoint saving and rotation.
    create_optimizer = Trainer.create_optimizer


def _checkpoint_steps(output_dir):
    return sorted(int(path.name.split("-")[1]) for path in output_dir.glob("checkpoint-*"))


def test_milestone_checkpoints_survive_rotation_and_resume_picks_newest(tmp_path):
    """Run HF's real save path: milestone saves used to go through the normal
    rotation and were deleted once save_total_limit newer checkpoints existed."""
    milestones = [0, 2, 5]
    args = TrainingArguments(
        output_dir=str(tmp_path),
        max_steps=12,
        per_device_train_batch_size=1,
        save_strategy="steps",
        save_steps=3,
        save_total_limit=2,
        milestone_save_steps=milestones,
        report_to="none",
        disable_tqdm=True,
    )
    trainer = _TinyVLMTrainer(model=_TinyModel(), args=args, train_dataset=_TinyDataset())
    trainer.add_callback(MilestoneSaveCallback(milestones))
    # train.py writes the evaluation-only initialization milestone before train().
    trainer.save_model(str(tmp_path / "checkpoint-0"))
    trainer.train()

    # Milestones 0/2/5 kept on top of the newest save_total_limit=2 periodic saves.
    assert _checkpoint_steps(tmp_path) == [0, 2, 5, 9, 12]
    assert args.save_total_limit == 2
    for step in (2, 5, 12):
        assert (tmp_path / f"checkpoint-{step}" / "optimizer.pt").is_file()
    assert _resolve_auto_resume_checkpoint(str(tmp_path), True) == str(tmp_path / "checkpoint-12")


def test_rotation_without_milestones_matches_hf(tmp_path):
    args = TrainingArguments(
        output_dir=str(tmp_path),
        max_steps=12,
        per_device_train_batch_size=1,
        save_strategy="steps",
        save_steps=3,
        save_total_limit=2,
        report_to="none",
        disable_tqdm=True,
    )
    _TinyVLMTrainer(model=_TinyModel(), args=args, train_dataset=_TinyDataset()).train()
    assert _checkpoint_steps(tmp_path) == [9, 12]


def test_rotation_logs_through_the_project_rich_handler(tmp_path, monkeypatch):
    """The deletion log line put the checkpoint path in square brackets, which
    the rich console handler parsed as a closing markup tag and raised
    MarkupError out of the save, killing training at the first rotation."""
    config_path = Path(vlm.__file__).parent / "config" / "hydra" / "job_logging" / "rich.yaml"
    config = yaml.safe_load(config_path.read_text())
    config["handlers"]["file"]["filename"] = str(tmp_path / "train.log")
    monkeypatch.delenv("LOCAL_RANK", raising=False)  # RankZeroFilter emits on rank 0
    root = logging.getLogger()
    saved_handlers, saved_level = root.handlers[:], root.level
    logging.config.dictConfig(config)
    try:
        output_dir = tmp_path / "out"
        args = TrainingArguments(
            output_dir=str(output_dir),
            max_steps=6,
            per_device_train_batch_size=1,
            save_strategy="steps",
            save_steps=2,
            save_total_limit=1,
            report_to="none",
            disable_tqdm=True,
        )
        _TinyVLMTrainer(model=_TinyModel(), args=args, train_dataset=_TinyDataset()).train()
    finally:
        for handler in root.handlers:
            handler.close()
        root.handlers[:] = saved_handlers
        root.setLevel(saved_level)

    assert _checkpoint_steps(output_dir) == [6]
    assert (output_dir / "checkpoint-6" / "optimizer.pt").is_file()
    log_text = (tmp_path / "train.log").read_text()
    assert f"Deleting older checkpoint {output_dir / 'checkpoint-4'}" in log_text


class _MarkerOnSave(TrainerCallback):
    """Stands in for EnergonStateCallback, which finishes each checkpoint in on_save."""

    def on_save(self, args, state, control, **kwargs):
        (Path(args.output_dir) / f"checkpoint-{state.global_step}" / "on_save.marker").touch()


def test_rotation_failure_leaves_newest_checkpoint_complete(tmp_path, monkeypatch):
    """Rotation ran inside _save_checkpoint, before the on_save callbacks, so a
    rotation error left the newest checkpoint without rank 0's energon state."""

    def failing_rotation(*args, **kwargs):
        raise RuntimeError("rotation failed")

    monkeypatch.setattr(vlm_trainer, "rotate_checkpoints_keeping_milestones", failing_rotation)
    args = TrainingArguments(
        output_dir=str(tmp_path),
        max_steps=4,
        per_device_train_batch_size=1,
        save_strategy="steps",
        save_steps=2,
        save_total_limit=1,
        report_to="none",
        disable_tqdm=True,
    )
    trainer = _TinyVLMTrainer(model=_TinyModel(), args=args, train_dataset=_TinyDataset())
    trainer.add_callback(_MarkerOnSave())
    with pytest.raises(RuntimeError, match="rotation failed"):
        trainer.train()
    assert (tmp_path / "checkpoint-2" / "on_save.marker").is_file()
    assert (tmp_path / "checkpoint-2" / "optimizer.pt").is_file()


class _DieInOnSave(TrainerCallback):
    """Simulates a job killed inside on_save (audit 3, section 3.5): HF has already
    written the model, optimizer and trainer_state.json, but the energon loader
    state and the completion marker never land."""

    def __init__(self, step):
        self.step = step

    def on_save(self, args, state, control, **kwargs):
        if state.global_step == self.step:
            raise SystemExit(f"killed inside on_save at step {self.step}")


def _segment_args(output_dir, **overrides):
    return TrainingArguments(
        output_dir=str(output_dir),
        max_steps=8,
        per_device_train_batch_size=2,
        learning_rate=0.05,
        save_strategy="steps",
        save_steps=2,
        save_total_limit=3,
        report_to="none",
        disable_tqdm=True,
        seed=11,
        data_seed=11,
        **overrides,
    )


def test_requeue_after_a_kill_inside_on_save_resumes_the_newest_complete_checkpoint(tmp_path):
    straight_dir, killed_dir = tmp_path / "straight", tmp_path / "killed"
    straight = _TinyVLMTrainer(
        model=_TinyModel(), args=_segment_args(straight_dir), train_dataset=_TinyDataset()
    )
    straight.train()
    for step in (4, 6, 8):
        assert (
            straight_dir / f"checkpoint-{step}" / vlm_trainer.CHECKPOINT_COMPLETE_MARKER
        ).is_file()

    killed = _TinyVLMTrainer(
        model=_TinyModel(), args=_segment_args(killed_dir), train_dataset=_TinyDataset()
    )
    killed.add_callback(_DieInOnSave(6))
    with pytest.raises(SystemExit):
        killed.train()
    partial = killed_dir / "checkpoint-6"
    assert (partial / "optimizer.pt").is_file() and (partial / "trainer_state.json").is_file()
    assert not (partial / vlm_trainer.CHECKPOINT_COMPLETE_MARKER).exists()

    resume = _resolve_auto_resume_checkpoint(str(killed_dir), True, energon=True)
    assert resume == str(killed_dir / "checkpoint-4")
    requeued = _TinyVLMTrainer(
        model=_TinyModel(), args=_segment_args(killed_dir), train_dataset=_TinyDataset()
    )
    requeued.train(resume_from_checkpoint=resume)
    assert torch.equal(requeued.model.weight, straight.model.weight)
    assert (partial / vlm_trainer.CHECKPOINT_COMPLETE_MARKER).is_file()  # re-saved in full


def _fake_checkpoint(root, step, *, marker=False, state=True, energon=True):
    path = root / f"checkpoint-{step}"
    path.mkdir(parents=True)
    (path / "optimizer.pt").touch()
    if state:
        (path / "trainer_state.json").write_text("{}")
    if energon:
        (path / "energon_state_rank0.pt").touch()
    if marker:
        vlm_trainer.mark_checkpoint_complete(str(path), step, 1)
    return str(path)


def test_legacy_checkpoints_without_markers_are_checked_by_their_last_files(tmp_path):
    """Checkpoints written before the marker existed stay resumable when HF's last
    file (trainer_state.json) and rank 0's energon state are present."""
    complete = _fake_checkpoint(tmp_path, 2)
    _fake_checkpoint(tmp_path, 4, energon=False)  # cut off before EnergonStateCallback
    assert _resolve_auto_resume_checkpoint(str(tmp_path), True, energon=True) == complete
    no_state = _fake_checkpoint(tmp_path, 6, state=False, energon=False)
    assert _resolve_auto_resume_checkpoint(str(tmp_path), True, energon=True) == complete
    # Without an energon loader only HF's own files matter.
    assert _resolve_auto_resume_checkpoint(str(tmp_path), True) == str(tmp_path / "checkpoint-4")
    assert no_state != _resolve_auto_resume_checkpoint(str(tmp_path), True)


def test_unmarked_checkpoint_after_a_marked_one_is_incomplete(tmp_path):
    _fake_checkpoint(tmp_path, 2)  # legacy, before markers existed
    marked = _fake_checkpoint(tmp_path, 4, marker=True)
    _fake_checkpoint(tmp_path, 6)  # every file present, but the marker never landed
    assert _resolve_auto_resume_checkpoint(str(tmp_path), True, energon=True) == marked
    assert _resolve_auto_resume_checkpoint(str(tmp_path), True) == marked
