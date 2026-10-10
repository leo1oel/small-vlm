"""Stage-1 per-group learning rates log the rate each step applied (audit 3, 3.13).

VisionDistillTrainer.log read group["lr"] after lr_scheduler.step(), so
distill_<group>_lr at step s equalled HF's learning_rate at step s + 1.
"""

from types import SimpleNamespace

import torch
from torch import nn
from torch.utils.data import Dataset
from transformers import Trainer

from vlm.train import vision_distill_trainer
from vlm.train.training_arguments import TrainingArguments
from vlm.train.vision_distill_trainer import VisionDistillTrainer


class _Data(Dataset):
    def __len__(self):
        return 32

    def __getitem__(self, index):
        return {"x": torch.tensor([float(index)]), "labels": torch.tensor([0.0])}


class _Model(nn.Module):
    def __init__(self):
        super().__init__()
        self.config = SimpleNamespace()
        self.weight = nn.Parameter(torch.tensor(0.5))

    def forward(self, x, labels, **_):
        return {"loss": ((x * self.weight - labels) ** 2).mean()}


class _Trainer(VisionDistillTrainer):
    # Stage-1's loss and batch accounting need the real student; this test only
    # exercises the optimizer, scheduler and logging path.
    compute_loss = Trainer.compute_loss
    _get_num_items_in_batch = Trainer._get_num_items_in_batch


def test_group_lr_logs_match_the_lr_each_step_used(tmp_path, monkeypatch):
    def groups(model, args):
        return [{"params": [model.weight], "lr": 0.01, "group_name": "model_decay"}]

    monkeypatch.setattr(vision_distill_trainer, "vision_distill_optimizer_groups", groups)
    args = TrainingArguments(
        output_dir=str(tmp_path),
        max_steps=6,
        per_device_train_batch_size=1,
        learning_rate=0.01,
        lr_scheduler_type="linear",
        warmup_steps=2,
        logging_steps=1,
        save_strategy="no",
        report_to="none",
        disable_tqdm=True,
    )
    trainer = _Trainer(model=_Model(), args=args, train_dataset=_Data())
    trainer.train()
    logs = [entry for entry in trainer.state.log_history if "loss" in entry]
    assert len(logs) == 6
    for entry in logs:
        assert entry["distill_model_decay_lr"] == entry["learning_rate"], entry["step"]
    assert len({entry["learning_rate"] for entry in logs}) > 3  # the schedule really moves
