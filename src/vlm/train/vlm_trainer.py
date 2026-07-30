import logging
import os
import time
from typing import Any, override

import datasets
import torch
from torch.utils.data import RandomSampler, SequentialSampler
from transformers.trainer import Trainer, has_length, is_datasets_available
from transformers.trainer_callback import TrainerCallback
from transformers.trainer_pt_utils import LengthGroupedSampler

from ..data import MultiModalLengthGroupedSampler
from .optimizer import configure_optimizers

log = logging.getLogger(__name__)


def reduce_counted_components(
    components: dict[str, torch.Tensor], world_size: int
) -> dict[str, torch.Tensor]:
    """Reduce visual-next logs with count weighting; finite flags use MIN."""
    reduced = {key: value.detach().clone() for key, value in components.items()}
    sum_keys = [key for key in sorted(reduced) if not key.endswith("_finite")]
    finite_keys = [key for key in sorted(reduced) if key.endswith("_finite")]
    if torch.distributed.is_available() and torch.distributed.is_initialized():
        if sum_keys:
            values = torch.stack([reduced[key] for key in sum_keys])
            torch.distributed.all_reduce(values)
            reduced.update(zip(sum_keys, values, strict=True))
        if finite_keys:
            values = torch.stack([reduced[key] for key in finite_keys])
            torch.distributed.all_reduce(values, op=torch.distributed.ReduceOp.MIN)
            reduced.update(zip(finite_keys, values, strict=True))

    output: dict[str, torch.Tensor] = {}
    caption_count = reduced.get("caption_valid_tokens")
    visual_count = reduced.get("visual_valid_pairs")
    for key, value in reduced.items():
        if key.endswith("_sum"):
            count = caption_count if key.startswith("caption_") else visual_count
            output[key.removesuffix("_sum")] = (
                value / count.clamp_min(1.0) if count is not None else value / world_size
            )
        elif key in ("caption_valid_tokens", "visual_valid_pairs") or key.endswith("_finite"):
            output[key] = value
        else:
            output[key] = value / world_size
    return output


def _energon_state_path(checkpoint_dir: str, process_index: int) -> str:
    return os.path.join(checkpoint_dir, f"energon_state_rank{process_index}.pt")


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
    """Request normal Trainer checkpoints at configured non-periodic steps."""

    def __init__(self, steps: list[int]):
        self.steps = {int(step) for step in steps if int(step) > 0}

    @override
    def on_step_end(self, args: Any, state: Any, control: Any, **kwargs: Any):
        if int(state.global_step) in self.steps:
            control.should_save = True
        return control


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
        result = super().compute_loss(
            model, inputs, return_outputs=return_outputs, num_items_in_batch=num_items_in_batch
        )
        comps = getattr(self.accelerator.unwrap_model(model), "_last_ce_components", None)
        if comps is not None:
            for key, value in comps.items():
                detached = value.detach()
                if key.endswith("_finite") and key in self._component_accumulator:
                    self._component_accumulator[key] = torch.minimum(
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

            optimizer_cls, optimizer_kwargs = self.get_optimizer_cls_and_kwargs(
                self.args, opt_model
            )
            self.optimizer: Any = optimizer_cls(optimizer_grouped_parameters, **optimizer_kwargs)

        return self.optimizer
