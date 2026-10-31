import json
import logging
import math
import os
import shutil
import time
from pathlib import Path
from typing import Any, override

import datasets
import torch
from torch.utils.data import RandomSampler, SequentialSampler
from transformers.trainer import Trainer, has_length, is_datasets_available
from transformers.trainer_callback import TrainerCallback
from transformers.trainer_pt_utils import LengthGroupedSampler
from transformers.trainer_utils import PREFIX_CHECKPOINT_DIR, sort_checkpoints

from ..data import MultiModalLengthGroupedSampler
from .optimizer import configure_optimizers

# Experiment-only escape hatch for the matched precision control
# (devtools/train_precision_control.py --parameter-storage bf16_legacy).
ALLOW_LOW_PRECISION_MASTER_ENV = "VLM_ALLOW_LOW_PRECISION_MASTER"


def check_optimizer_parameter_precision(param_groups: list[dict[str, Any]], args: Any) -> None:
    """Refuse to step half-precision parameters without a backend-owned master.

    Plain DDP/single-process AMP keeps whatever storage the parameters have, so
    AdamW on bf16 weights silently rounds most small updates to zero.
    ``prepare_trainable_parameter_precision`` promotes them before the trainer is
    built; this guards every other entry point that builds a VLMTrainer.
    """
    if args.deepspeed or args.fsdp or os.environ.get(ALLOW_LOW_PRECISION_MASTER_ENV) == "1":
        return
    low = sum(
        p.numel()
        for group in param_groups
        for p in group["params"]
        if p.dtype in (torch.bfloat16, torch.float16)
    )
    if low:
        raise RuntimeError(
            f"{low} optimizer parameter elements are stored in half precision without a "
            "DeepSpeed/FSDP fp32 master copy; call "
            "vlm.train.train.prepare_trainable_parameter_precision before building the trainer"
        )


log = logging.getLogger(__name__)


def reverse_native_task(global_step: int) -> bool:
    """Odd optimizer steps are reverse; even steps retain caption CE."""
    if global_step < 0:
        raise ValueError("global_step must be non-negative")
    return global_step % 2 == 1


def alternating_update_counts(completed_steps: int) -> tuple[int, int]:
    """Return completed (caption CE, reverse) updates for a 0-based alternation."""
    if completed_steps < 0:
        raise ValueError("completed_steps must be non-negative")
    return (completed_steps + 1) // 2, completed_steps // 2


# Detached counts that components are normalized by; logged as cross-rank totals.
COUNT_COMPONENTS = (
    "caption_valid_tokens",
    "visual_valid_pairs",
    "distill_valid_tokens",
    "distill_valid_images",
    "distill_active_batches",
    "retention_amplitude_count",
    "retention_direction_count",
    "retention_valid_images",
    "self_retention_amplitude_count",
    "self_retention_direction_count",
    "self_retention_valid_images",
    "route_image_rows",
    "reverse_valid_samples",
    "visual_effect_valid_tokens",
    "final_token_valid_tokens",
    "pair_valid_samples",
)


def is_microbatch_mean_component(key: str) -> bool:
    """Components stashed as one per-microbatch mean (ce_final, grounding, ...).

    Every other key is a sum, a count, a finite flag or a visual-credit term.
    Means accumulate across gradient accumulation and logging steps, so they
    carry a ``<key>_microbatches`` counter and log as the interval mean.
    """
    return not (
        key.startswith("visual_credit_")
        or key.endswith(("_sum", "_finite", "_microbatches"))
        or key in COUNT_COMPONENTS
        or (key.startswith("kv_interface_") and key.endswith("_rows"))
        or (key.startswith("attention_routing_") and key.endswith("_queries"))
    )


def reduce_counted_components(
    components: dict[str, torch.Tensor], world_size: int
) -> dict[str, torch.Tensor]:
    """Reduce visual-next logs with count weighting; finite flags use MIN."""
    reduced = {key: value.detach().clone() for key, value in components.items()}
    sum_keys = [
        key for key in sorted(reduced) if not key.endswith("_finite") and key != "visual_credit_max"
    ]
    max_keys = [key for key in sorted(reduced) if key == "visual_credit_max"]
    finite_keys = [key for key in sorted(reduced) if key.endswith("_finite")]
    if torch.distributed.is_available() and torch.distributed.is_initialized():
        if sum_keys:
            values = torch.stack([reduced[key] for key in sum_keys])
            torch.distributed.all_reduce(values)
            reduced.update(zip(sum_keys, values, strict=True))
        if max_keys:
            values = torch.stack([reduced[key] for key in max_keys])
            torch.distributed.all_reduce(values, op=torch.distributed.ReduceOp.MAX)
            reduced.update(zip(max_keys, values, strict=True))
        if finite_keys:
            values = torch.stack([reduced[key] for key in finite_keys])
            torch.distributed.all_reduce(values, op=torch.distributed.ReduceOp.MIN)
            reduced.update(zip(finite_keys, values, strict=True))

    output: dict[str, torch.Tensor] = {}
    caption_count = reduced.get("caption_valid_tokens")
    visual_count = reduced.get("visual_valid_pairs")
    distill_count = reduced.get("distill_valid_tokens")
    distill_images = reduced.get("distill_valid_images")
    distill_batches = reduced.get("distill_active_batches")
    retention_amplitude_count = reduced.get("retention_amplitude_count")
    retention_direction_count = reduced.get("retention_direction_count")
    kv_interface_rows = reduced.get("kv_interface_rows")
    attention_routing_queries = reduced.get("attention_routing_queries")
    reverse_samples = reduced.get("reverse_valid_samples")
    visual_effect_tokens = reduced.get("visual_effect_valid_tokens")
    visual_credit_keys = {key for key in reduced if key.startswith("visual_credit_")}
    for key, value in reduced.items():
        if key in visual_credit_keys:
            continue
        if key.endswith("_microbatches"):
            continue
        if is_microbatch_mean_component(key):
            # Interval mean over every rank's microbatches; components stashed
            # without counters (the _last_ce_components fallback) are one step.
            count = reduced.get(f"{key}_microbatches")
            output[key] = value / count.clamp_min(1) if count is not None else value / world_size
        elif key.endswith("_sum"):
            if key.startswith("caption_"):
                count = caption_count
            elif key.startswith("pair_"):
                count = reduced.get("pair_valid_samples")
            elif key.startswith("reverse_"):
                count = reverse_samples
            elif key.startswith("visual_effect_"):
                count = visual_effect_tokens
            elif key.startswith("final_token_"):
                count = reduced.get("final_token_valid_tokens")
            elif key == "retention_amplitude_sum":
                count = retention_amplitude_count
            elif key == "retention_direction_sum":
                count = retention_direction_count
            elif key in ("self_retention_amplitude_sum", "self_retention_direction_sum"):
                count = reduced.get(key.removesuffix("_sum") + "_count")
            elif key.startswith("route_"):
                # Router keep counts and gate sums per image row (Arm R).
                count = reduced.get("route_image_rows")
            elif key.startswith("distill_"):
                if key in (
                    "distill_sum",
                    "distill_cos_sum",
                    "distill_mgd_sum",
                    "distill_student_rms_sum",
                    "distill_teacher_rms_sum",
                ):
                    count = distill_count
                elif key in (
                    "distill_pool_cos_sum",
                    "distill_student_spread_sum",
                    "distill_teacher_spread_sum",
                    "distill_student_diversity_sum",
                    "distill_teacher_diversity_sum",
                ):
                    count = distill_images
                else:
                    count = distill_batches
            elif key.startswith("kv_interface_"):
                parts = key.split("_")
                count = (
                    reduced.get(f"kv_interface_{parts[2]}_rows")
                    if len(parts) >= 5 and parts[2].startswith("l")
                    else kv_interface_rows
                )
            elif key.startswith("attention_routing_"):
                parts = key.split("_")
                count = (
                    reduced.get(f"attention_routing_{parts[2]}_queries")
                    if len(parts) >= 5 and parts[2].startswith("l") and parts[2][1:].isdigit()
                    else attention_routing_queries
                )
            else:
                count = visual_count
            output[key.removesuffix("_sum")] = (
                value / count.clamp_min(1.0) if count is not None else value / world_size
            )
        else:  # counts and finite flags
            output[key] = value
    if visual_credit_keys:
        tokens = reduced["visual_credit_tokens"]
        positive_tokens = reduced["visual_credit_positive_tokens"]
        weight_sum = reduced["visual_credit_weight_sum"]
        weight_sq_sum = reduced["visual_credit_weight_sq_sum"]
        output.update(
            {
                "visual_credit_weighted_ce": reduced["visual_credit_loss_weighted_sum"]
                / weight_sum.clamp_min(1e-12),
                "visual_credit_raw_mean": reduced["visual_credit_raw_sum"] / tokens.clamp_min(1.0),
                "visual_credit_positive_mean": reduced["visual_credit_positive_sum"]
                / positive_tokens.clamp_min(1.0),
                "visual_credit_positive_fraction": positive_tokens / tokens.clamp_min(1.0),
                "visual_credit_effective_tokens": weight_sum.square()
                / weight_sq_sum.clamp_min(1e-12),
                "visual_credit_weight_sum": weight_sum,
                "visual_credit_tokens": tokens,
                "visual_credit_max": reduced["visual_credit_max"],
                "visual_credit_finite": reduced["visual_credit_finite"],
            }
        )
    if "retention_direction" in output:
        output["retention_token_cosine"] = 1.0 - output["retention_direction"]
    if "self_retention_direction" in output:
        output["self_retention_token_cosine"] = 1.0 - output["self_retention_direction"]
    return output


class RouteBlindError(RuntimeError):
    """A routed run keeps no image row at any layer: the model is text-only."""


class RouteBlindAlarm:
    """Stop a routed run (Arm R) once its router keeps no image row anywhere.

    SMA-58's routed run logged keep 0 at all 28 layers from step 12,000 to the
    end without anything stopping it. From ``start_step`` (where the router
    penalty starts) every logged step with ``route_keep_lNN`` 0 at every layer
    extends a streak, which a kept row resets; at ``patience`` logged steps the
    alarm raises. Logs carry the streak as ``route_blind_logs``.
    """

    def __init__(self, patience: int, start_step: int) -> None:
        self.patience = int(patience)
        self.start_step = int(start_step)
        self.streak = 0

    def update(self, logs: dict[str, float], step: int) -> None:
        keep = [value for key, value in logs.items() if key.startswith("route_keep_l")]
        if self.patience <= 0 or not keep or step < self.start_step:
            return
        self.streak = self.streak + 1 if max(keep) <= 0.0 else 0
        logs["route_blind_logs"] = float(self.streak)

    def check(self, step: int) -> None:
        if self.patience > 0 and self.streak >= self.patience:
            raise RouteBlindError(
                f"image router blind at step {step}: no image row kept at any layer for "
                f"{self.streak} consecutive logged steps (model.image_depth_router."
                f"blind_alarm_logs={self.patience}); stopping the run"
            )


def route_blind_alarm(config: Any) -> RouteBlindAlarm | None:
    """The alarm a routed model's run config asks for, or None."""
    if not bool(getattr(config, "image_depth_router", False)):
        return None
    patience = int(getattr(config, "image_depth_router_blind_alarm_logs", 0) or 0)
    if patience <= 0:
        return None
    steps = int(getattr(config, "image_depth_router_schedule_steps", 0) or 0)
    start = float(getattr(config, "image_depth_router_penalty_start", 0.0) or 0.0)
    return RouteBlindAlarm(patience, math.ceil(start * steps))


def _energon_state_path(checkpoint_dir: str, process_index: int) -> str:
    return os.path.join(checkpoint_dir, f"energon_state_rank{process_index}.pt")


# Written by rank 0 once every rank has finished the checkpoint, including each
# rank's on_save callbacks (EnergonStateCallback writes the loader state there).
CHECKPOINT_COMPLETE_MARKER = "checkpoint_complete.json"


def mark_checkpoint_complete(checkpoint_dir: str, global_step: int, world_size: int) -> None:
    path = os.path.join(checkpoint_dir, CHECKPOINT_COMPLETE_MARKER)
    temporary = f"{path}.tmp"
    with open(temporary, "w") as handle:
        json.dump({"global_step": int(global_step), "world_size": int(world_size)}, handle)
    os.replace(temporary, path)


def checkpoint_incomplete_reason(
    checkpoint_dir: str, *, energon: bool, marker_required: bool
) -> str | None:
    """Why a checkpoint directory is not a finished save, or None if it is.

    A checkpoint with the completion marker is complete. Without it, a
    checkpoint saved after an older marked one was cut off before the marker
    (for example by a preemption between HF's save and the on_save callbacks).
    Checkpoints written before markers existed fall back to the files written
    last: HF writes trainer_state.json at the end of _save_checkpoint, and the
    energon loader state follows in on_save.
    """
    if os.path.isfile(os.path.join(checkpoint_dir, CHECKPOINT_COMPLETE_MARKER)):
        return None
    if marker_required:
        return f"no {CHECKPOINT_COMPLETE_MARKER}, although an older checkpoint of this run has one"
    if not os.path.isfile(os.path.join(checkpoint_dir, "trainer_state.json")):
        return "no trainer_state.json"
    if energon and not os.path.isfile(_energon_state_path(checkpoint_dir, 0)):
        return "no energon loader state for rank 0"
    return None


class EnergonStateCallback(TrainerCallback):
    """Persists the energon streaming loader's exact-resume state inside every
    HF checkpoint (one file per rank — energon state is rank-local). The
    symmetric restore happens in train.py before trainer.train()."""

    def __init__(self, loader: Any, num_workers: int, trainer: Any = None):
        self.loader: Any = loader
        self.num_workers: int = num_workers
        self.trainer: Any = trainer

    @override
    def on_save(self, args: Any, state: Any, control: Any, **kwargs: Any):
        checkpoint_dir = os.path.join(args.output_dir, f"checkpoint-{state.global_step}")
        os.makedirs(checkpoint_dir, exist_ok=True)  # rank0 may not have created it yet
        torch.save(
            {
                "loader_state": self.loader.save_state_rank(),
                # resume-topology invariants: energon state is only valid for
                # the same world_size and num_workers
                "world_size": args.world_size,
                "num_workers": self.num_workers,
                "cumulative_local_samples": int(
                    getattr(self.trainer, "_cumulative_local_samples", 0)
                ),
            },
            _energon_state_path(checkpoint_dir, args.process_index),
        )


class MilestoneSaveCallback(TrainerCallback):
    """Request normal Trainer checkpoints at configured non-periodic steps.

    VLMTrainer exempts these steps from save_total_limit rotation, so the
    milestones survive later periodic saves."""

    def __init__(self, steps: list[int]):
        self.steps = {int(step) for step in steps if int(step) > 0}

    @override
    def on_step_end(self, args: Any, state: Any, control: Any, **kwargs: Any):
        if int(state.global_step) in self.steps:
            control.should_save = True
        return control


def rotate_checkpoints_keeping_milestones(
    output_dir: str,
    save_total_limit: int | None,
    milestone_steps: set[int],
    best_model_checkpoint: str | None = None,
) -> None:
    """HF rotate_checkpoints, except milestone checkpoints are never deleted.

    save_total_limit counts only the regular (non-milestone) checkpoints; the
    newest checkpoint and the best checkpoint stay protected as in HF, so
    auto-resume still finds the newest save.
    """
    if save_total_limit is None or save_total_limit <= 0:
        return
    # Same ordering HF's _save_checkpoint uses (mtime with a step fallback).
    checkpoints = sort_checkpoints(output_dir, use_mtime=True)
    if not checkpoints:
        return
    protected = {checkpoints[-1]}
    if best_model_checkpoint is not None:
        protected.add(str(Path(best_model_checkpoint)))
    milestone_names = {f"{PREFIX_CHECKPOINT_DIR}-{step}" for step in milestone_steps}
    regular = [path for path in checkpoints if os.path.basename(path) not in milestone_names]
    num_to_keep = max(save_total_limit, len(protected.intersection(regular)))
    remaining = len(regular)
    for checkpoint in regular:
        if remaining <= num_to_keep:
            break
        if checkpoint not in protected:
            log.info("Deleting older checkpoint %s due to args.save_total_limit", checkpoint)
            shutil.rmtree(checkpoint, ignore_errors=True)
            remaining -= 1


def parse_training_segment_steps(value: str | None, save_only_model: bool) -> int | None:
    """Validate the optional per-invocation segment environment value."""
    if value is None:
        return None
    try:
        segment_steps = int(value)
    except ValueError as exc:
        raise ValueError("VLM_SEGMENT_STEPS must be a positive integer") from exc
    if segment_steps <= 0:
        raise ValueError("VLM_SEGMENT_STEPS must be a positive integer")
    if save_only_model:
        raise ValueError(
            "VLM_SEGMENT_STEPS requires trainer.save_only_model=false so the "
            "segment checkpoint can resume optimizer and scheduler state"
        )
    return segment_steps


class TrainingSegmentCallback(TrainerCallback):
    """Save and stop after a fixed number of optimizer steps in this invocation.

    The target is relative to the state loaded by Trainer, rather than to step
    zero, so every resumed Slurm invocation receives a complete segment while
    ``args.max_steps`` (and therefore the scheduler horizon) remains untouched.
    """

    def __init__(self, segment_steps: int | None = None, end_step: int | None = None):
        if segment_steps is None and end_step is None:
            raise ValueError("TrainingSegmentCallback needs segment_steps or end_step")
        if segment_steps is not None and segment_steps <= 0:
            raise ValueError("segment_steps must be a positive integer")
        if end_step is not None and end_step <= 0:
            raise ValueError("end_step must be a positive integer")
        self.segment_steps = None if segment_steps is None else int(segment_steps)
        # An absolute global step to stop at (VLM_SEGMENT_END_STEP), e.g. a pass boundary.
        self.end_step = None if end_step is None else int(end_step)
        self.start_step: int | None = None

    @override
    def on_train_begin(self, args: Any, state: Any, control: Any, **kwargs: Any):
        self.start_step = int(state.global_step)
        return control

    @override
    def on_step_end(self, args: Any, state: Any, control: Any, **kwargs: Any):
        if self.start_step is None:
            raise RuntimeError("TrainingSegmentCallback did not receive on_train_begin")
        step = int(state.global_step)
        relative = self.segment_steps is not None and step >= self.start_step + self.segment_steps
        absolute = self.end_step is not None and step >= self.end_step
        if relative or absolute:
            # Trainer calls _maybe_log_save_evaluate immediately after
            # on_step_end and before honoring should_training_stop. Thus this is
            # a normal full checkpoint, including EnergonStateCallback.on_save.
            control.should_save = True
            control.should_training_stop = True
        return control


def parse_stop_at(value: str | None) -> float | None:
    """Validate VLM_STOP_AT, a Unix time after which training saves and stops."""
    if value is None or value == "":
        return None
    try:
        stop_at = float(value)
    except ValueError as exc:
        raise ValueError("VLM_STOP_AT must be a Unix time in seconds") from exc
    if not math.isfinite(stop_at) or stop_at <= 0:
        raise ValueError("VLM_STOP_AT must be a Unix time in seconds")
    return stop_at


class WallClockStopCallback(TrainerCallback):
    """Save a full checkpoint and stop once the wall clock passes ``stop_at``.

    A launcher sets VLM_STOP_AT a margin before its Slurm time limit, so a run
    longer than one job ends each job on a fresh resumable checkpoint instead of
    losing the steps since the last periodic save. Every rank must take the
    same decision or the checkpoint barrier deadlocks, so the ranks agree on the
    largest clock (an all-reduce of one flag per optimizer step).
    """

    def __init__(self, stop_at: float, clock: Any = time.time):
        self.stop_at = float(stop_at)
        self.clock = clock
        self.stopped = False

    def _passed(self) -> bool:
        passed = self.clock() >= self.stop_at
        if torch.distributed.is_available() and torch.distributed.is_initialized():
            device = (
                torch.device("cuda", torch.cuda.current_device())
                if torch.cuda.is_available()
                else torch.device("cpu")
            )
            flag = torch.tensor([1.0 if passed else 0.0], device=device)
            torch.distributed.all_reduce(flag, op=torch.distributed.ReduceOp.MAX)
            passed = bool(flag.item() > 0)
        return passed

    @override
    def on_step_end(self, args: Any, state: Any, control: Any, **kwargs: Any):
        if not self.stopped and self._passed():
            log.warning(
                f"VLM_STOP_AT reached at step {state.global_step}: saving and stopping; "
                "the run continues on resume"
            )
            self.stopped = True
            control.should_save = True
            control.should_training_stop = True
        return control


def checkpoint_cumulative_local_samples(checkpoint_dir: str, args: Any) -> int:
    """Run-cumulative local sample count for a resume that skips the loader restore.

    The logged ``samples_seen`` is the cross-rank sum of these counters. When
    every rank can read its own saved count under an unchanged world size, each
    rank carries it; otherwise (a changed topology, or any rank's payload
    unreadable, often the reason for skipping) rank 0 alone carries the
    checkpoint's last logged global count so the sum continues. The decision is
    all-reduced, since a per-rank choice let rank 0 carry the global total while
    the other ranks added their local counts on top of it.
    """
    path = _energon_state_path(checkpoint_dir, args.process_index)
    own: int | None = None
    if os.path.isfile(path):
        try:
            payload = torch.load(path, weights_only=False)
        except Exception as error:  # noqa: BLE001 - unreadable state is why we skip
            log.warning(f"cannot read {path} for samples_seen ({error}); using trainer_state")
        else:
            if payload.get("world_size") == args.world_size:
                own = int(payload.get("cumulative_local_samples", 0))
    readable = torch.tensor(float(own is not None), device=getattr(args, "device", "cpu"))
    if torch.distributed.is_available() and torch.distributed.is_initialized():
        torch.distributed.all_reduce(readable, op=torch.distributed.ReduceOp.MIN)
    if own is not None and bool(readable.item()):
        return own
    if args.process_index != 0:
        return 0
    state_path = os.path.join(checkpoint_dir, "trainer_state.json")
    if not os.path.isfile(state_path):
        return 0
    with open(state_path) as handle:
        history = json.load(handle).get("log_history", [])
    logged = [entry["samples_seen"] for entry in history if "samples_seen" in entry]
    return int(logged[-1]) if logged else 0


def restore_energon_state(loader: Any, checkpoint_dir: str, args: Any, num_workers: int) -> int:
    """Restore the rank-local energon loader state saved by EnergonStateCallback,
    asserting the resume-topology invariants."""
    path = _energon_state_path(checkpoint_dir, args.process_index)
    if not os.path.isfile(path):
        raise FileNotFoundError(
            f"checkpoint {checkpoint_dir} has no energon state for rank "
            f"{args.process_index} ({path}) — was it saved with a different "
            "world_size or without the streaming dataset?"
        )
    payload = torch.load(path, weights_only=False)  # own checkpoint; holds dataclasses
    for key, current in (("world_size", args.world_size), ("num_workers", num_workers)):
        if payload[key] != current:
            raise RuntimeError(
                f"energon resume topology mismatch: checkpoint has {key}="
                f"{payload[key]} but the current run has {key}={current}; the "
                "loader state is only valid for an identical topology"
            )
    bucket_batch_size = getattr(loader, "vlm_bucket_batch_size", None)
    if bucket_batch_size is not None:
        from ..data.energon_dataset import migrate_bucket_batch_sizes

        changed = migrate_bucket_batch_sizes(payload["loader_state"], bucket_batch_size)
        for key, saved, current in sorted(set(changed)):
            log.warning(
                f"{path}: length bucket {key} was saved with batch size {saved}; "
                f"restoring it with the current criterion's {current}"
            )
    loader.restore_state_rank(payload["loader_state"])
    log.info(f"Restored energon loader state from {path}")
    return int(payload.get("cumulative_local_samples", 0))


class VLMTrainer(Trainer):
    def __init__(self, *args: Any, energon_train_loader: Any = None, **kwargs: Any):
        super().__init__(*args, **kwargs)
        self.energon_train_loader: Any = energon_train_loader
        # (wall-clock, total_flos) at the first training log — baseline for
        # the average-throughput metric in log() below.
        self._flops_baseline: tuple[float, float] | None = None
        # Rank-local sample counter (exact, fed by compute_loss); summed
        # across ranks at log time. Session-relative: resets on requeue
        # (num_input_tokens_seen is the run-cumulative ledger instead).
        self._local_samples: int = 0
        # Run-cumulative companion persisted with the rank-local energon state.
        self._cumulative_local_samples: int = 0
        # Detached component sums/counts accumulated across microbatches until
        # the next Trainer log, so grad accumulation does not log only its last micro.
        self._component_accumulator: dict[str, torch.Tensor] = {}
        # Output dir of a checkpoint saved this step, rotated after on_save.
        self._pending_rotation_dir: str | None = None
        # Checkpoint saved this step, marked complete after every rank's on_save.
        self._saved_checkpoint_dir: str | None = None
        self._route_blind_alarm = route_blind_alarm(
            self.accelerator.unwrap_model(self.model).config
        )

    @override
    def _save_checkpoint(self, model: torch.nn.Module, trial: Any) -> None:
        # HF's rotation keeps only the newest save_total_limit checkpoints and
        # would delete milestone saves (including checkpoint-0). Suspend it for
        # the save itself and rotate with milestones exempt once the save is
        # complete (see _maybe_log_save_evaluate).
        save_total_limit = self.args.save_total_limit
        self.args.save_total_limit = None
        try:
            super()._save_checkpoint(model, trial)
        finally:
            self.args.save_total_limit = save_total_limit
        run_dir = self._get_output_dir(trial=trial)
        self._saved_checkpoint_dir = os.path.join(
            run_dir, f"{PREFIX_CHECKPOINT_DIR}-{self.state.global_step}"
        )
        mixer = getattr(
            getattr(self.accelerator.unwrap_model(model), "model", None), "read_depth_mixer", None
        )
        if mixer is not None and self.args.should_save:
            # The logits are in the weights too; this is the readable copy (SMA-56).
            with open(
                os.path.join(self._saved_checkpoint_dir, "read_depth_weights.json"), "w"
            ) as f:
                json.dump({"step": int(self.state.global_step), **mixer.table()}, f)
        if self.args.should_save:
            self._pending_rotation_dir = run_dir

    @override
    def _maybe_log_save_evaluate(self, *args: Any, **kwargs: Any) -> None:
        # Mark and rotate only after the on_save callbacks (EnergonStateCallback
        # writes each rank's loader state there) have finished the new
        # checkpoint: a save cut off before then must not look resumable, and a
        # rotation failure inside _save_checkpoint used to leave the newest
        # checkpoint without rank 0's energon state.
        self._pending_rotation_dir = None
        self._saved_checkpoint_dir = None
        super()._maybe_log_save_evaluate(*args, **kwargs)
        if self._saved_checkpoint_dir is not None:
            # Every rank saves at the same step, so every rank reaches this barrier.
            self.accelerator.wait_for_everyone()
            if self.args.should_save:
                mark_checkpoint_complete(
                    self._saved_checkpoint_dir, self.state.global_step, self.args.world_size
                )
            self._saved_checkpoint_dir = None
        if self._pending_rotation_dir is not None:
            rotate_checkpoints_keeping_milestones(
                self._pending_rotation_dir,
                self.args.save_total_limit,
                {int(step) for step in getattr(self.args, "milestone_save_steps", ())},
                best_model_checkpoint=self.state.best_model_checkpoint,
            )
            self._pending_rotation_dir = None

    @override
    def compute_loss(
        self,
        model: torch.nn.Module,
        inputs: dict[str, Any],
        return_outputs: bool = False,
        num_items_in_batch: torch.Tensor | int | None = None,
    ):
        if model.training and isinstance(inputs.get("input_ids"), torch.Tensor):
            batch_samples = int(inputs["input_ids"].shape[0])
            self._local_samples += batch_samples
            self._cumulative_local_samples += batch_samples
        self._sync_distill_warmup_step(model)
        self._sync_caption_dropout_step(model)
        unwrapped = self.accelerator.unwrap_model(model)
        reverse_on = bool(getattr(unwrapped.config, "reverse_native_alignment", False))
        if reverse_on and reverse_native_task(int(self.state.global_step)):
            outputs = model(**inputs, reverse_native_alignment=True)
            if outputs.loss is None:
                raise RuntimeError("reverse-native forward returned no loss")
            result = (outputs.loss, outputs) if return_outputs else outputs.loss
        else:
            result = super().compute_loss(
                model,
                inputs,
                return_outputs=return_outputs,
                num_items_in_batch=num_items_in_batch,
            )
        comps = getattr(unwrapped, "_last_ce_components", None)
        # Consume the stash: the model sets it only on steps that emit
        # components, so a stale one was re-logged on later steps.
        unwrapped._last_ce_components = None
        if comps is not None:
            for key, value in comps.items():
                detached = value.detach()
                if is_microbatch_mean_component(key):
                    count_key = f"{key}_microbatches"
                    self._component_accumulator[count_key] = (
                        self._component_accumulator.get(count_key, torch.zeros_like(detached)) + 1
                    )
                if key.endswith("_finite") and key in self._component_accumulator:
                    self._component_accumulator[key] = torch.minimum(
                        self._component_accumulator[key], detached
                    )
                elif key == "visual_credit_max" and key in self._component_accumulator:
                    self._component_accumulator[key] = torch.maximum(
                        self._component_accumulator[key], detached
                    )
                else:
                    self._component_accumulator[key] = (
                        self._component_accumulator.get(key, torch.zeros_like(detached)) + detached
                    )
        return result

    def _sync_distill_warmup_step(self, model: torch.nn.Module) -> None:
        """Mirror the rank-identical optimizer-step counter (HF Trainer
        ``state.global_step``, +1 per ``optimizer.step()``) into the visual-distill
        head's ``_ac_step`` buffer, so the anti-collapse aux-weight warmup ramps
        once per OPTIMIZER step — rank-identical and gradient-accumulation-invariant
        — instead of once per image-bearing microbatch forward (which advances at
        ``grad_accum`` × the intended rate and diverges across ranks whose per-step
        image counts differ). Idempotent within a step: every micro-batch writes the
        same ``global_step``. No-op unless an anti-collapse warmup is configured —
        the ``_ac_step`` buffer is registered only when ``ac_warmup_steps`` > 0 or
        ``sigreg_warmup_steps`` > 0 (so shipped arms, all warmup 0, stay at full
        weight)."""
        head = getattr(self.accelerator.unwrap_model(model), "visual_distill_head", None)
        step_buf = getattr(head, "_ac_step", None) if head is not None else None
        if step_buf is not None:
            step_buf.fill_(int(self.state.global_step))

    def _sync_caption_dropout_step(self, model: torch.nn.Module) -> None:
        """Mirror the rank-identical optimizer-step counter (HF Trainer
        ``state.global_step``, +1 per ``optimizer.step()``) into the model's
        ``_caption_dropout_step`` buffer, so the Stage-1 caption-token dropout
        rate ramps once per OPTIMIZER step — rank-identical and
        gradient-accumulation-invariant — instead of once per image-bearing
        microbatch forward (which advances at ``grad_accum`` x the intended rate
        and diverges across ranks). Idempotent within a step: every micro-batch
        writes the same ``global_step``. Runs for EVERY arm, not just enabled
        ones — the ``_caption_dropout_step`` buffer is registered
        unconditionally in ``VLMForCausalLM.__init__``, so this always finds it
        and fills it. Disabled arms stay bit-identical anyway: the buffer is
        non-persistent (never in the state_dict) and the forward gates on
        ``caption_token_dropout_prob()``, which returns 0.0 when disabled, so
        writing an otherwise-unread scalar has no numerical effect."""
        step_buf = getattr(self.accelerator.unwrap_model(model), "_caption_dropout_step", None)
        if step_buf is not None:
            step_buf.fill_(int(self.state.global_step))

    @override
    def log(self, logs: dict[str, float], start_time: float | None = None) -> None:
        # Enrich every TRAINING log record (eval records carry eval_loss
        # instead) with cumulative-progress metrics; the wandb callback runs
        # on the handler after this and picks them up automatically.
        if "loss" in logs:
            # Fresh at log time: Trainer calls store_flos() (cross-rank sum)
            # right before log() in _maybe_log_save_evaluate.
            logs["total_flos"] = float(self.state.total_flos)
            # Exact samples consumed this session (cross-rank sum of the
            # compute_loss counter). log() runs on every rank at the same
            # step (should_log is step-deterministic), so the collective is
            # safe here. Resets on requeue — num_input_tokens_seen is the
            # run-cumulative ledger.
            samples = torch.tensor(float(self._local_samples), device=self.args.device)
            if torch.distributed.is_available() and torch.distributed.is_initialized():
                torch.distributed.all_reduce(samples)
            logs["samples_seen_session"] = float(samples.item())
            cumulative = torch.tensor(
                float(self._cumulative_local_samples), device=self.args.device
            )
            if torch.distributed.is_available() and torch.distributed.is_initialized():
                torch.distributed.all_reduce(cumulative)
            logs["samples_seen"] = float(cumulative.item())
            if bool(getattr(self.model.config, "reverse_native_alignment", False)):
                ce_updates, reverse_updates = alternating_update_counts(int(self.state.global_step))
                logs["alternating_ce_updates"] = float(ce_updates)
                logs["alternating_reverse_updates"] = float(reverse_updates)
            # Loss components (aux-exit and/or visual-aux, stashed by
            # chunked_ce_forward whenever either is active): accumulated local
            # sums/counts across every microbatch since the previous log. The
            # differentiable accum=3 objective is an equal mean of independently
            # global-normalized microbatch means; these diagnostics instead report
            # the deliberately token/pair-pooled interval mean.
            unwrapped = self.accelerator.unwrap_model(self.model)
            comps = self._component_accumulator or getattr(unwrapped, "_last_ce_components", None)
            if comps is not None:
                # Key set is config-determined (aux-exit and/or visual-aux),
                # identical on every rank and stashed every step (zeros on
                # degenerate batches) — sorted iteration keeps the collective
                # rank-deterministic.
                reduced = reduce_counted_components(
                    {key: value.to(self.args.device) for key, value in comps.items()},
                    self.args.world_size,
                )
                for key, value in reduced.items():
                    logs[key] = float(value)
                self._component_accumulator = {}
                if self._route_blind_alarm is not None:
                    self._route_blind_alarm.update(logs, int(self.state.global_step))
            mixer = getattr(getattr(unwrapped, "model", None), "read_depth_mixer", None)
            if mixer is not None:
                # Parameters are replicated, so every rank logs the same values.
                logs.update(mixer.summary())
            now = time.time()
            if self._flops_baseline is None:
                self._flops_baseline = (now, float(self.state.total_flos))
            else:
                t0, flos0 = self._flops_baseline
                if now > t0 and self.state.total_flos > flos0:
                    # Session-average model TFLOPs/s per GPU (resume restarts
                    # the baseline; total_flos itself is cumulative).
                    logs["tflops_per_gpu"] = (
                        (self.state.total_flos - flos0) / (now - t0) / self.args.world_size / 1e12
                    )
        super().log(logs, start_time)
        if self._route_blind_alarm is not None:
            # After the record is written, so the log shows the streak that stopped it.
            try:
                self._route_blind_alarm.check(int(self.state.global_step))
            except RouteBlindError as exc:
                log.error(str(exc))
                raise

    @override
    def get_train_dataloader(self):
        if self.energon_train_loader is not None:
            # Energon owns batching, workers and rank sharding (WorkerConfig
            # reads torch.distributed). Returning it directly bypasses the
            # whole HF DataLoader/accelerator.prepare path — which would
            # otherwise shard the already-sharded stream a second time.
            return self.energon_train_loader
        return super().get_train_dataloader()

    @override
    def _get_train_sampler(self, train_dataset: Any = None) -> torch.utils.data.Sampler | None:
        if train_dataset is None:
            train_dataset = self.train_dataset
        if train_dataset is None or not has_length(train_dataset):
            return None

        if self.args.group_by_modality_length:
            log.info("Using modality length grouped sampling")
            lengths: Any = self.train_dataset.modality_lengths
            return MultiModalLengthGroupedSampler(
                self.args.train_batch_size,
                world_size=self.args.world_size * self.args.gradient_accumulation_steps,
                lengths=lengths,
                group_by_modality=True,
            )
        elif self.args.group_by_length:
            log.info("Using length grouped sampling")
            if is_datasets_available() and isinstance(train_dataset, datasets.Dataset):
                lengths = (
                    train_dataset[self.args.length_column_name]
                    if self.args.length_column_name in train_dataset.column_names
                    else None
                )
            else:
                lengths = None
            model_input_name = (
                self.processing_class.model_input_names[0]
                if self.processing_class is not None
                else None
            )
            return LengthGroupedSampler(
                self.args.train_batch_size * self.args.gradient_accumulation_steps,
                dataset=train_dataset,
                lengths=lengths,
                model_input_name=model_input_name,
            )
        elif self.args.sequential_sampling:
            log.info("Using sequential sampling")
            return SequentialSampler(train_dataset)
        else:
            return RandomSampler(train_dataset)

    @override
    def create_optimizer(self, model: torch.nn.Module | None = None):
        # v5 Trainer calls create_optimizer(model) in the FSDP delay-creation path
        # (trainer.py: self.create_optimizer(model)); accept and honor the arg.
        opt_model = self.model if model is None else model

        if self.optimizer is None:
            optimizer_grouped_parameters = configure_optimizers(opt_model, self.args)
            check_optimizer_parameter_precision(optimizer_grouped_parameters, self.args)

            optimizer_cls, optimizer_kwargs = self.get_optimizer_cls_and_kwargs(
                self.args, opt_model
            )
            self.optimizer: Any = optimizer_cls(optimizer_grouped_parameters, **optimizer_kwargs)

        return self.optimizer
