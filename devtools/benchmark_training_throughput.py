"""Time and profile real training steps through devtools/train_precision_control.py.

Runs the normal precision-control entry point (which logs ``step_time_s`` and
``peak_memory_allocated_gib`` every step) and optionally wraps a window of
optimizer steps in ``torch.profiler`` on rank 0.

Environment:
  BENCH_PROFILE=a:b   profile optimizer steps [a, b) on rank 0
  BENCH_OUT=<dir>     profiler output directory (default: trainer.output_dir)
  BENCH_ANNOTATE=1    add record_function ranges around the forward's phases and
                      the Trainer's per-step hooks, so idle gaps can be attributed

Profiler outputs: ``profile-device.txt`` / ``profile-cpu.txt`` / ``profile-shapes.txt``
(key averages), ``trace.json`` (chrome trace) and ``profile-summary.json`` (wall
time per step and the fraction of it the GPU was busy).
"""

import functools
import json
import os
import sys
import time
from pathlib import Path
from typing import Any

import torch
from transformers.trainer_callback import TrainerCallback

sys.path.insert(0, str(Path(__file__).resolve().parent))

import train_precision_control  # noqa: E402

from vlm.train.vlm_trainer import VLMTrainer  # noqa: E402


def device_busy_seconds(profiler: Any) -> float:
    """Union of device-kernel intervals, so overlapping streams count once."""
    intervals = sorted(
        (event.time_range.start, event.time_range.end)
        for event in profiler.events()
        if event.device_type == torch.autograd.DeviceType.CUDA
    )
    busy, start, end = 0.0, None, None
    for left, right in intervals:
        if end is None or left > end:
            if end is not None:
                busy += end - start
            start, end = left, right
        else:
            end = max(end, right)
    if end is not None:
        busy += end - start
    return busy / 1e6


class ProfileCallback(TrainerCallback):
    def __init__(self, start: int, stop: int, out: str):
        self.start, self.stop, self.out = start, stop, Path(out)
        self.profiler: Any = None
        self.started = 0.0

    def on_step_begin(self, args, state, control, **kwargs):
        if state.global_step == self.start and self.profiler is None and args.process_index == 0:
            torch.cuda.synchronize()
            self.profiler = torch.profiler.profile(
                activities=[
                    torch.profiler.ProfilerActivity.CPU,
                    torch.profiler.ProfilerActivity.CUDA,
                ],
                record_shapes=True,
            )
            self.profiler.__enter__()
            self.started = time.perf_counter()

    def on_step_end(self, args, state, control, **kwargs):
        if self.profiler is None or state.global_step < self.stop:
            return
        torch.cuda.synchronize()
        wall = time.perf_counter() - self.started
        self.profiler.__exit__(None, None, None)
        self.out.mkdir(parents=True, exist_ok=True)
        steps = self.stop - self.start
        averages = self.profiler.key_averages()
        (self.out / "profile-device.txt").write_text(
            f"steps={steps} wall={wall:.3f}s per_step={wall / steps:.3f}s\n"
            + averages.table(
                sort_by="self_device_time_total", row_limit=120, max_name_column_width=90
            )
        )
        (self.out / "profile-cpu.txt").write_text(
            averages.table(sort_by="self_cpu_time_total", row_limit=80, max_name_column_width=90)
        )
        (self.out / "profile-shapes.txt").write_text(
            self.profiler.key_averages(group_by_input_shape=True).table(
                sort_by="self_device_time_total", row_limit=80, max_name_column_width=70
            )
        )
        self.profiler.export_chrome_trace(str(self.out / "trace.json"))
        busy = device_busy_seconds(self.profiler)
        (self.out / "profile-summary.json").write_text(
            json.dumps(
                {
                    "steps": steps,
                    "wall_s": wall,
                    "device_busy_s": busy,
                    "busy_fraction": busy / wall,
                },
                indent=2,
            )
            + "\n"
        )
        self.profiler = None


def annotate(owner: Any, name: str, label: str) -> None:
    function = getattr(owner, name, None)
    if function is None or getattr(function, "_benchmark_annotated", False):
        return

    @functools.wraps(function)
    def wrapper(*args, **kwargs):
        with torch.profiler.record_function(label):
            return function(*args, **kwargs)

    wrapper._benchmark_annotated = True
    setattr(owner, name, wrapper)


def annotate_trainer(trainer: Any) -> None:
    for name in (
        "forward",
        "prepare_inputs_labels_for_multimodal",
        "install_xmodal_masks",
        "encode_raw_patches",
        "chunked_ce_forward",
        "model_forward_with_mrope",
        "compute_continued_distill_loss",
    ):
        annotate(type(trainer.model), name, f"vlm::{name}")
    for name in ("_track_num_input_tokens", "training_step", "compute_loss", "log"):
        annotate(type(trainer), name, f"trainer::{name}")


def main() -> None:
    window = os.environ.get("BENCH_PROFILE")
    if window:
        start, stop = (int(step) for step in window.split(":"))
        initialize = VLMTrainer.__init__

        def initialize_with_profiler(self, *args, **kwargs):
            initialize(self, *args, **kwargs)
            out = os.environ.get("BENCH_OUT") or self.args.output_dir
            self.add_callback(ProfileCallback(start, stop, out))
            if os.environ.get("BENCH_ANNOTATE") == "1":
                annotate_trainer(self)

        VLMTrainer.__init__ = initialize_with_profiler
    train_precision_control.main()


if __name__ == "__main__":
    main()
