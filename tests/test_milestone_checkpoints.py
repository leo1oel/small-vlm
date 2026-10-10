from types import SimpleNamespace

import torch
from torch import nn
from torch.utils.data import Dataset
from transformers import Trainer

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
