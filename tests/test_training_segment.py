from types import SimpleNamespace

import torch
from torch import nn
from torch.utils.data import Dataset
from transformers import Trainer, TrainingArguments
from transformers.trainer_callback import TrainerControl, TrainerState

from vlm.train.vlm_trainer import TrainingSegmentCallback, parse_training_segment_steps


def _dispatch(callback, method: str, step: int, control: TrainerControl):
    state = TrainerState(global_step=step)
    return getattr(callback, method)(SimpleNamespace(), state, control)


def test_segment_boundary_is_relative_to_resumed_global_step():
    callback = TrainingSegmentCallback(7)
    control = _dispatch(callback, "on_train_begin", 41, TrainerControl())

    control = _dispatch(callback, "on_step_end", 47, control)
    assert not control.should_save
    assert not control.should_training_stop

    control = _dispatch(callback, "on_step_end", 48, control)
    assert control.should_save
    assert control.should_training_stop
    assert callback.start_step == 41


def test_segment_length_must_be_positive():
    for value in (0, -1):
        try:
            TrainingSegmentCallback(value)
        except ValueError as exc:
            assert "positive integer" in str(exc)
        else:
            raise AssertionError(f"accepted invalid segment length {value}")


def test_segment_environment_validation_and_default():
    assert parse_training_segment_steps(None, save_only_model=False) is None
    assert parse_training_segment_steps("12", save_only_model=False) == 12
    for value in ("", "abc", "0", "-3"):
        try:
            parse_training_segment_steps(value, save_only_model=False)
        except ValueError as exc:
            assert "positive integer" in str(exc)
        else:
            raise AssertionError(f"accepted invalid VLM_SEGMENT_STEPS={value!r}")

    try:
        parse_training_segment_steps("12", save_only_model=True)
    except ValueError as exc:
        assert "save_only_model=false" in str(exc)
    else:
        raise AssertionError("accepted segmented training with save_only_model=true")


class _TinyDataset(Dataset):
    def __len__(self):
        return 20

    def __getitem__(self, index):
        return {"x": torch.tensor([float(index)]), "labels": torch.tensor([0.0])}


class _TinyModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.weight = nn.Parameter(torch.tensor(0.0))

    def forward(self, x, labels):
        return {"loss": ((x * self.weight - labels) ** 2).mean()}


def test_hf_trainer_saves_before_honoring_segment_stop(tmp_path):
    """Exercise HF's real callback path, not just callback flags.

    This pins the required ordering: optimizer/scheduler step, on_step_end,
    forced checkpoint save, then termination. It also proves the segment does
    not shorten max_steps or the scheduler's configured horizon.
    """
    args = TrainingArguments(
        output_dir=str(tmp_path),
        max_steps=9,
        per_device_train_batch_size=1,
        save_strategy="no",
        report_to="none",
        disable_tqdm=True,
    )
    trainer = Trainer(model=_TinyModel(), args=args, train_dataset=_TinyDataset())
    trainer.add_callback(TrainingSegmentCallback(2))
    trainer.train()

    checkpoint = tmp_path / "checkpoint-2"
    assert trainer.state.global_step == 2
    assert trainer.state.max_steps == 9
    assert args.max_steps == 9
    assert (checkpoint / "trainer_state.json").is_file()
    assert (checkpoint / "optimizer.pt").is_file()
    assert (checkpoint / "scheduler.pt").is_file()
    scheduler_state = torch.load(checkpoint / "scheduler.pt", weights_only=True)
    assert scheduler_state["last_epoch"] == 2
