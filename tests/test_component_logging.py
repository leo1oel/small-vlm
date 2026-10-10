"""Logged loss components through the real VLMTrainer accumulation (audit 3, 3.13).

reduce_counted_components divided accumulated per-microbatch means only by the
world size, so grounding, visual_aux, behavior and language-anchor logs grew with
gradient accumulation x logging_steps; and a component stash was re-logged on
later steps whose forward emitted none.
"""

from types import SimpleNamespace

import torch
from torch import nn
from torch.utils.data import Dataset
from transformers import Trainer

from vlm.train.training_arguments import TrainingArguments
from vlm.train.vlm_trainer import VLMTrainer


class _Data(Dataset):
    def __len__(self):
        return 64

    def __getitem__(self, index):
        return {"x": torch.tensor([float(index)]), "labels": torch.tensor([0.0])}


class _Model(nn.Module):
    def __init__(self, emit_calls):
        super().__init__()
        self.config = SimpleNamespace()
        self.weight = nn.Parameter(torch.tensor(0.0))
        self.emit_calls = emit_calls
        self.calls = 0
        self._last_ce_components: dict[str, torch.Tensor] | None = None

    def forward(self, x, labels):
        self.calls += 1
        if self.emit_calls is None or self.calls in self.emit_calls:
            # A per-microbatch mean component, as grounding / visual_aux stash it.
            self._last_ce_components = {"grounding": torch.tensor(float(self.calls))}
        return {"loss": ((x * self.weight - labels) ** 2).mean()}


class _Trainer(VLMTrainer):
    create_optimizer = Trainer.create_optimizer


def _logs(tmp_path, emit_calls):
    args = TrainingArguments(
        output_dir=str(tmp_path),
        max_steps=4,
        per_device_train_batch_size=1,
        gradient_accumulation_steps=2,
        logging_steps=2,
        save_strategy="no",
        report_to="none",
        disable_tqdm=True,
    )
    trainer = _Trainer(model=_Model(emit_calls), args=args, train_dataset=_Data())
    trainer.train()
    return [entry for entry in trainer.state.log_history if "loss" in entry]


def test_mean_components_log_their_interval_mean(tmp_path):
    logs = _logs(tmp_path, emit_calls=None)
    # Steps 1-2 run microbatches 1-4 and steps 3-4 run 5-8 (GA 2 x logging_steps 2).
    assert [entry["grounding"] for entry in logs] == [2.5, 6.5]


def test_a_component_stash_is_not_relogged_on_later_steps(tmp_path):
    logs = _logs(tmp_path, emit_calls={1})
    assert logs[0]["grounding"] == 1.0
    assert "grounding" not in logs[1]
