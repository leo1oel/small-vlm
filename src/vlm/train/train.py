import logging
import math
import os
from typing import Any

import torch
import torch.nn as nn
import transformers

from ..models import VLMProcessor
from ..utils import conversation as conversation_lib
from .set_trainable import set_trainable_params
from .training_arguments import TrainingArguments
from .vlm_trainer import (
    EnergonStateCallback,
    MilestoneSaveCallback,
    VLMTrainer,
    restore_energon_state,
)

log: logging.Logger = logging.getLogger(name=__name__)


def safe_save_model_for_hf_trainer(trainer: transformers.Trainer, output_dir: str):
    """Collects the state dict and dump to disk."""

    if trainer.deepspeed:
        torch.cuda.synchronize()
        trainer.save_model(output_dir)
        return

    if not trainer.args.should_save:
        return

    state_dict = trainer.model.state_dict()
    cpu_state_dict = {key: value.cpu() for key, value in state_dict.items()}
    del state_dict
    trainer._save(output_dir, state_dict=cpu_state_dict)  # pyright: ignore


def validate_aux_exit_config(
    aux_exit_layers: Any, num_hidden_layers: int, loss_chunk_size: int
) -> list[int]:
    """Validate + normalize the aux-exit deep-supervision layer list (spec:
    docs/superpowers/specs/2026-06-05-aux-exit-loss-design.md). k is the
    1-based index of the decoder layer whose output feeds the shared
    norm+lm_head exit; k == num_hidden_layers would duplicate the main loss.
    Returns plain sorted unique ints (no OmegaConf types — the result lands
    on model.config and must serialize into checkpoint config.json)."""
    layers = sorted({int(k) for k in (aux_exit_layers or [])})
    if not layers:
        return []
    bad = [k for k in layers if not 1 <= k <= num_hidden_layers - 1]
    if bad:
        raise ValueError(
            f"trainer.aux_exit_layers {bad} out of range [1, {num_hidden_layers - 1}] "
            f"for a {num_hidden_layers}-layer backbone"
        )
    if loss_chunk_size <= 0:
        raise ValueError(
            "trainer.aux_exit_layers requires trainer.loss_chunk_size > 0 — the aux "
            "loss is implemented only in the chunked-CE training path"
        )
    return layers


def validate_visual_aux_config(
    objective: Any,
    layer: Any,
    num_hidden_layers: int,
    loss_chunk_size: int,
    encoder_free: bool,
) -> tuple[str, int | None]:
    """Validate the visual-aux dials (spec:
    docs/superpowers/specs/2026-06-06-visual-aux-loss-design.md). Returns the
    normalized (objective, layer) as plain python types (config.json-safe)."""
    objective = str(objective or "none")
    if objective == "none":
        return "none", None
    if objective not in ("aim_pixel", "nepa", "next_nce", "nextlat"):
        raise ValueError(
            f"model.visual_aux.objective {objective!r} not in "
            "(none, aim_pixel, nepa, next_nce, nextlat)"
        )
    if loss_chunk_size <= 0:
        raise ValueError(
            "model.visual_aux.objective requires trainer.loss_chunk_size > 0 — the "
            "visual aux loss is implemented only in the chunked-CE training path"
        )
    if not encoder_free:
        raise ValueError(
            "visual_aux supports only the encoder-free (raw_patch) path: targets "
            "are raw patch rows / connector embedding rows, which the classic "
            "vision-tower path does not produce"
        )
    if layer is None:
        return objective, None
    k = int(layer)
    if not 1 <= k <= num_hidden_layers - 1:
        raise ValueError(
            f"trainer.visual_aux_layer {k} out of range [1, {num_hidden_layers - 1}] "
            f"for a {num_hidden_layers}-layer backbone"
        )
    return objective, k


def validate_cross_modal_mask_config(
    mode: Any,
    window: Any,
    bidirectional: Any,
    attn_implementation: Any,
    num_hidden_layers: int,
) -> tuple[str, list[int]]:
    """Validate the cross-modal 4D mask dials for the early-fusion access arms
    (plan docs/superpowers/plans/2026-06-10-early-fusion-access-arms.md).
    Returns the normalized (mode, window) as plain python types (config.json-
    safe; window is meaningful only for img2q_window but always returned so the
    checkpoint self-describes). "none" is the bit-identical baseline path.

    Adapts the sibling validators' call style: it reads the individual dials
    (model.cross_modal_mask.* + trainer.attn_implementation) rather than a full
    cfg, so it can run in train() against the real backbone layer count, with
    persistence flowing through model.config like visual_aux_objective."""
    mode = str(mode or "none")
    if mode == "none":
        return "none", [int(x) for x in (window or [1, 9])]
    if mode not in ("prefix_lm", "img2q_window"):
        raise ValueError(f"cross_modal_mask.mode must be none|prefix_lm|img2q_window, got {mode!r}")
    if bool(bidirectional):
        raise ValueError(
            "cross_modal_mask.bidirectional=true is not implemented in v1 "
            "(mutual windowing needs per-layer decode masking)"
        )
    attn = str(attn_implementation or "")
    if mode == "prefix_lm" and attn not in ("sdpa", "sdpa_xmodal"):
        raise ValueError("prefix_lm needs trainer.attn_implementation=sdpa (4D masks bypass FA2)")
    win = [int(x) for x in (window or [1, 9])]
    if mode == "img2q_window":
        if attn != "sdpa_xmodal":
            raise ValueError("img2q_window needs trainer.attn_implementation=sdpa_xmodal")
        lo, hi = int(win[0]), int(win[1])
        if not (1 <= lo <= hi <= num_hidden_layers):
            raise ValueError(f"cross_modal_mask.window {win} out of range 1..{num_hidden_layers}")
    return mode, win


def validate_energon_args(training_args: TrainingArguments) -> None:
    """The streaming loader has no epoch length and does its own sampling, so a
    few HF Trainer features are structurally unavailable — fail loud upfront.

    Called from vlm() before the (slow) model load so misconfigurations abort
    in seconds, and again from train() to guard direct callers."""
    if training_args.max_steps <= 0:
        raise ValueError(
            "dataset.type='energon' requires trainer.max_steps > 0: the streaming "
            "loader has no epoch length, so scheduling/stopping must be step-based"
        )
    for flag in ("group_by_length", "group_by_modality_length", "sequential_sampling"):
        if getattr(training_args, flag, False):
            raise ValueError(
                f"trainer.{flag} is incompatible with dataset.type='energon' "
                "(no map-style dataset to sample from); use energon blend "
                "weights / shuffle_buffer_size instead"
            )
    if training_args.dataloader_num_workers:
        log.info(
            "dataset.type='energon': trainer.dataloader_num_workers is ignored — "
            "workers belong to the energon loader (dataset.num_workers)"
        )
    if not training_args.ignore_data_skip:
        # On resume, HF would re-iterate the stream via skip_first_batches to
        # reach the previous position; the energon loader state restore already
        # does that exactly and for free.
        training_args.ignore_data_skip = True
        log.info("dataset.type='energon': forcing ignore_data_skip=True (exact loader resume)")


def _checkpoint_is_resumable(checkpoint_dir: str) -> bool:
    """True if the checkpoint carries optimizer/scheduler state (a full
    resumable checkpoint), False for a save_only_model weights snapshot.

    A save_only_model checkpoint (legacy pretrain configs) has the model and
    trainer_state.json but NO optimizer state, so resuming from it silently
    restarts the optimizer while advancing the step counter. Detect the
    optimizer artifacts across backends: HF single-process writes optimizer.pt;
    DeepSpeed shards it under global_step*/; FSDP/sharded under optimizer_*/."""
    import glob
    import os

    return (
        os.path.exists(os.path.join(checkpoint_dir, "optimizer.pt"))
        or bool(glob.glob(os.path.join(checkpoint_dir, "global_step*")))
        or bool(glob.glob(os.path.join(checkpoint_dir, "optimizer_*")))
    )


def _get_last_resumable_checkpoint(output_dir: str) -> str | None:
    """Return the newest checkpoint that has optimizer/scheduler resume state."""
    import os
    import re

    from transformers.trainer_utils import PREFIX_CHECKPOINT_DIR

    checkpoint_re = re.compile(rf"^{PREFIX_CHECKPOINT_DIR}-(\d+)$")
    checkpoints: list[tuple[int, str]] = []
    for name in os.listdir(output_dir):
        path = os.path.join(output_dir, name)
        if not os.path.isdir(path):
            continue
        match = checkpoint_re.match(name)
        if match is not None:
            checkpoints.append((int(match.group(1)), path))

    for _, checkpoint_dir in sorted(checkpoints, reverse=True):
        if _checkpoint_is_resumable(checkpoint_dir):
            return checkpoint_dir
    return None


def _resolve_auto_resume_checkpoint(
    output_dir: str, weights_only_resume_supported: bool
) -> str | None:
    """Pick the checkpoint to auto-resume from on a (re)queued job, or None to
    train from scratch.

    Model-only checkpoints (save_only_model=True, e.g. the active
    config/trainer/pretrain.yaml) carry no optimizer/scheduler/RNG state.
    Auto-resuming from one restarts the optimizer while advancing the step
    counter (LR-schedule jump, lost momentum). So:
      * mixed history -> prefer the newest OLDER full (resumable) checkpoint
        (unchanged for every backend);
      * latest already resumable -> resume normally;
      * all-weights-only history -> there is no resumable checkpoint, so the
        action depends on whether the backend can load a weights-only snapshot
        through trainer.train(resume_from_checkpoint=...):
          - weights_only_resume_supported (plain DDP / single process): resume
            WEIGHTS ONLY from the latest snapshot (loud warning) rather than
            silently restarting from base and discarding all prior training;
          - not supported (DeepSpeed / FSDP / sharded): their resume path
            (deepspeed_load_checkpoint / FSDP sharded load) needs an engine/
            optimizer state dir (global_step*/ or optimizer_*/) that a
            save_only_model snapshot lacks and would raise "Can't find a valid
            checkpoint" — so SAFE-SKIP (None, train from the loaded base) with a
            loud warning instead of crash-looping the requeue.
    """
    import os

    from transformers.trainer_utils import get_last_checkpoint

    if not os.path.isdir(output_dir):
        return None
    last_ckpt = get_last_checkpoint(output_dir)
    # checkpoint-0 is an evaluator-facing initialization snapshot written
    # before Trainer creates optimizer/state. It is never a resume candidate.
    if last_ckpt is not None and os.path.basename(last_ckpt) == "checkpoint-0":
        last_ckpt = None
    resume_ckpt = _get_last_resumable_checkpoint(output_dir)
    if last_ckpt is not None and resume_ckpt != last_ckpt:
        if resume_ckpt is not None:
            log.warning(
                f"Latest checkpoint {last_ckpt} has no optimizer state "
                "(save_only_model) — falling back to older resumable "
                f"checkpoint {resume_ckpt}."
            )
        elif weights_only_resume_supported:
            resume_ckpt = last_ckpt
            log.warning(
                f"Latest checkpoint {last_ckpt} has no optimizer state "
                "(save_only_model) and there is NO older resumable checkpoint "
                "— resuming WEIGHTS ONLY from it. Optimizer/scheduler/RNG state "
                "will be RESET (LR-schedule jump, lost momentum), but model-weight "
                "progress is preserved. Pass trainer.resume_from_checkpoint or set "
                "save_only_model=False to keep full optimizer state across requeues."
            )
        else:
            log.warning(
                f"Latest checkpoint {last_ckpt} has no optimizer state "
                "(save_only_model) and there is NO older resumable checkpoint. "
                "The DeepSpeed/FSDP resume path needs an engine/optimizer state "
                "dir (global_step*/ or optimizer_*/) that this weights-only "
                "snapshot lacks, so loading it would crash with 'Can't find a "
                "valid checkpoint' — SKIPPING auto-resume and training from the "
                "loaded base instead. To resume across requeues, pass "
                "trainer.resume_from_checkpoint with a full checkpoint or set "
                "save_only_model=False so full checkpoints are written."
            )
    return resume_ckpt


def _validate_explicit_resume_checkpoint(checkpoint: str) -> str:
    if os.path.basename(os.path.normpath(checkpoint)) == "checkpoint-0":
        raise ValueError(
            "checkpoint-0 is an evaluation-only initialization snapshot and "
            "has no trainer/optimizer/energon state; resume from a positive-step "
            "full checkpoint or leave resume_from_checkpoint unset"
        )
    return checkpoint


def train(
    model: Any,
    training_args: TrainingArguments,
    data_module: Any,
    processor: VLMProcessor,
    energon_loader: Any = None,
    energon_num_workers: int = 0,
):
    log.info("Using gradient checkpointing")
    if training_args.gradient_checkpointing:

        def make_inputs_require_grad(module: nn.Module, input: Any, output: Any) -> None:
            output.requires_grad_(True)

        model.get_input_embeddings().register_forward_hook(make_inputs_require_grad)

    conversation_lib.default_conversation = conversation_lib.conv_templates[training_args.version]
    # Record the template in the checkpoint config (serialized into config.json
    # by save_pretrained) so inference can rebuild the exact training-time
    # prompt format without guessing — vlm.inference.resolve_conv_mode reads it.
    model.config.conversation_version = training_args.version
    # Training-only chunked CE switch; the model's forward reads it (0 = off).
    model.config.loss_chunk_size = training_args.loss_chunk_size
    # Visual-distill (incl. breen) is computed ONLY on the chunked-CE path; with
    # loss_chunk_size<=0 forward() falls through to the plain path and the distill
    # objective is silently dropped (the learnable queries would train with no
    # CLIP signal). The dial lands on model.config at build time (load_model), so
    # validate it here — not in load_model, where direct callers (devtools/
    # breen_smoke.py) set loss_chunk_size on model.config only after load returns.
    if (
        bool(getattr(model.config, "visual_distill", False))
        and int(training_args.loss_chunk_size) <= 0
    ):
        raise ValueError(
            "model.visual_distill.enabled requires trainer.loss_chunk_size > 0 — the "
            "visual-distill loss (incl. breen) is implemented only in the chunked-CE "
            "training path and would otherwise be SILENTLY DROPPED"
        )
    # The image-grounding margin loss lives on the same chunked-CE path; with
    # loss_chunk_size<=0 forward() falls through to the plain path and grounding
    # is silently dropped (mirrors the visual-distill guard above).
    if (
        float(getattr(model.config, "grounding_weight", 0.0) or 0.0) > 0.0
        and int(training_args.loss_chunk_size) <= 0
    ):
        raise ValueError(
            "model.grounding.enabled (grounding_weight > 0) requires "
            "trainer.loss_chunk_size > 0 — the grounding margin loss is implemented "
            "only in the chunked-CE training path and would otherwise be SILENTLY DROPPED"
        )
    # BREEN query distillation has no target without the learnable queries: the
    # breen loss gathers the LLM hidden at query-token rows and 1-cos-matches them
    # to CLIP. With learnable_query off there are no query rows, the loss anchors
    # to zero every step, and the run silently trains as a plain baseline.
    if (
        bool(getattr(model.config, "visual_distill", False))
        and str(getattr(model.config, "visual_distill_method", "")) == "breen"
        and not bool(getattr(model.config, "learnable_query", False))
    ):
        raise ValueError(
            "visual_distill.method='breen' requires model.learnable_query.enabled — "
            "the breen loss matches the learnable-query rows to CLIP; without them it "
            "has no graph-connected target and would SILENTLY train as a plain baseline"
        )
    # Mirror the aux-exit / visual-aux weight guards: distill enabled but weight
    # <= 0 disables the loss, silently turning the run into a baseline duplicate.
    if (
        bool(getattr(model.config, "visual_distill", False))
        and float(getattr(model.config, "visual_distill_weight", 0.0) or 0.0) <= 0.0
    ):
        log.warning(
            "visual_distill.enabled but visual_distill_weight=%s: the distill loss "
            "(incl. breen) is DISABLED (weight must be > 0) — this run is an exact "
            "baseline duplicate",
            getattr(model.config, "visual_distill_weight", 0.0),
        )
    # Aux-exit deep supervision (early-fusion ablation): validated against the
    # real layer count, then copied next to loss_chunk_size for the model's
    # chunked-CE forward to read. Plain python types only (config.json-safe).
    model.config.aux_exit_layers = validate_aux_exit_config(
        training_args.aux_exit_layers,
        num_hidden_layers=len(model.model.layers),
        loss_chunk_size=int(training_args.loss_chunk_size),
    )
    model.config.aux_exit_weight = float(training_args.aux_exit_weight)
    model.config.aux_exit_detach = bool(training_args.aux_exit_detach)
    if model.config.aux_exit_layers and model.config.aux_exit_weight <= 0.0:
        # Loud, because this arm would silently train as a pure baseline
        # duplicate — almost certainly a typo in the run config.
        log.warning(
            "aux_exit_layers=%s but aux_exit_weight=%s: the aux loss is DISABLED "
            "(weight must be > 0) — this run is an exact baseline duplicate",
            model.config.aux_exit_layers,
            model.config.aux_exit_weight,
        )

    # Visual-aux (spec 2026-06-06): objective/head dials were placed on
    # model.config at build time (load_model); validate them against the real
    # backbone and copy the trainer-side dials next to them.
    va_objective, va_layer = validate_visual_aux_config(
        getattr(model.config, "visual_aux_objective", "none"),
        training_args.visual_aux_layer,
        num_hidden_layers=len(model.model.layers),
        loss_chunk_size=int(training_args.loss_chunk_size),
        encoder_free=model.model.vision_model is None,
    )
    model.config.visual_aux_weight = float(training_args.visual_aux_weight)
    model.config.visual_aux_layer = va_layer
    va_observation = str(getattr(model.config, "visual_aux_observation", "native"))
    if va_objective in ("next_nce", "nextlat") and va_observation not in ("native", "clip"):
        raise ValueError(
            f"model.visual_aux.observation must be native|clip, got {va_observation!r}"
        )
    if va_objective == "nextlat" and va_layer is not None:
        raise ValueError(
            "trainer.visual_aux_layer must be null for nextlat: the transition target "
            "is the stop-grad final post-norm hidden at position i+1"
        )
    if bool(getattr(model.config, "visual_aux_nextlat_stop_current", False)) and (
        va_objective != "nextlat"
        or not bool(getattr(model.config, "visual_aux_nextlat_delta", False))
    ):
        raise ValueError(
            "model.visual_aux.nextlat_stop_current requires objective=nextlat "
            "and nextlat_delta=true"
        )
    if va_objective == "next_nce":
        temperature = float(getattr(model.config, "visual_aux_temperature", 0.07))
        if not math.isfinite(temperature) or temperature <= 0.0:
            raise ValueError(
                f"model.visual_aux.temperature must be finite and > 0, got {temperature}"
            )
    if (
        va_objective in ("next_nce", "nextlat")
        and str(getattr(model.config, "cross_modal_mask_mode", "none")) == "prefix_lm"
    ):
        raise ValueError(
            "visual next objectives require a causal image block; "
            "cross_modal_mask.mode=prefix_lm leaks future image rows"
        )
    if va_objective != "none" and bool(getattr(model.config, "visual_distill", False)):
        raise ValueError(
            "visual_aux and visual_distill cannot be enabled together: each campaign arm "
            "must add exactly one visual objective to caption CE"
        )
    if va_objective != "none" and getattr(model, "visual_aux_head", None) is None:
        raise ValueError(
            "visual_aux objective is set but the model has no visual_aux_head — "
            "was the model loaded from an understanding-only checkpoint?"
        )
    if va_objective != "none" and model.config.visual_aux_weight <= 0.0:
        # Loud, mirroring the aux-exit guard: this arm would silently train
        # as a pure baseline duplicate — almost certainly a run-config typo.
        log.warning(
            "visual_aux_objective=%s but visual_aux_weight=%s: the visual aux loss "
            "is DISABLED (weight must be > 0) — this run is an exact baseline duplicate",
            va_objective,
            model.config.visual_aux_weight,
        )

    # Cross-modal 4D mask (early-fusion access arms, plan 2026-06-10): the mode/
    # window/bidirectional dials were placed on model.config at build time
    # (load_model, like visual_aux_objective). Validate against the real layer
    # count + the requested attn impl, then copy the normalized result back as
    # flat fields so the checkpoint config.json self-describes for inference.
    cmm_mode, cmm_window = validate_cross_modal_mask_config(
        getattr(model.config, "cross_modal_mask_mode", "none"),
        getattr(model.config, "cross_modal_mask_window", [1, 9]),
        getattr(model.config, "cross_modal_mask_bidirectional", False),
        # The live impl on the built model (vlm.py from_pretrained), NOT
        # training_args: HF TrainingArguments never carries this field.
        attn_implementation=str(getattr(model.config, "_attn_implementation", "") or ""),
        num_hidden_layers=len(model.model.layers),
    )
    model.config.cross_modal_mask_mode = cmm_mode
    model.config.cross_modal_mask_window = cmm_window

    # Generation 4D mask (spec 2026-06-20) also bypasses FA2: forward_generation
    # / sample_images pass a bidirectional prefix-LM bool mask straight to SDPA.
    # FA2 silently ignores/corrupts a 4D mask, so generation needs sdpa-family.
    if bool(getattr(model.config, "generation", False)):
        gen_attn = str(getattr(model.config, "_attn_implementation", "") or "")
        if gen_attn not in ("sdpa", "sdpa_xmodal"):
            raise ValueError(
                "model.generation requires trainer.attn_implementation=sdpa "
                f"(4D generation masks bypass FA2); got {gen_attn!r}"
            )

    # CapPa [MASK] parallel decoding (nepacap F3) installs a 4D non-causal caption
    # mask, which FA2 silently ignores/corrupts — require sdpa-family (like the
    # cross-modal / generation 4D-mask arms). fraction=0.0 is the baseline (no mask).
    if float(getattr(model.config, "cappa_parallel_fraction", 0.0) or 0.0) > 0.0:
        cappa_attn = str(getattr(model.config, "_attn_implementation", "") or "")
        if cappa_attn not in ("sdpa", "sdpa_xmodal"):
            raise ValueError(
                "model.cappa.parallel_fraction>0 requires trainer.attn_implementation=sdpa "
                f"(the 4D parallel caption mask bypasses FA2); got {cappa_attn!r}"
            )

    model.config.use_cache = False
    set_trainable_params(model, training_args)

    # End-to-end delta tuning: env-gated, off by default. Freezes pure-language
    # params (text FFN/embed/lm_head/norm), keeps visual pathway + attention
    # trainable — single-run cure for gradient starvation (Mono-InternVL EViP
    # equivalent without staging). Applied after set_trainable_params to override.
    import os as _os_dt

    if _os_dt.environ.get("DELTA_TUNING") in ("1", "2"):
        from .set_trainable import apply_delta_tuning

        apply_delta_tuning(model)
        log.info(f"DELTA_TUNING={_os_dt.environ.get('DELTA_TUNING')} enabled.")

    if energon_loader is not None:
        validate_energon_args(training_args)

    log.info("Creating trainer")
    trainer = VLMTrainer(
        model=model,
        processing_class=processor,
        args=training_args,
        energon_train_loader=energon_loader,
        **data_module,
    )
    if training_args.milestone_save_steps:
        trainer.add_callback(MilestoneSaveCallback(training_args.milestone_save_steps))
    if energon_loader is not None:
        trainer.add_callback(EnergonStateCallback(energon_loader, energon_num_workers, trainer))

    import os

    # Gradient-starvation probe: env-gated, off by default (zero effect on normal
    # runs). Single-GPU / no-ZeRO only — reads complete local p.grad pre-step.
    if os.environ.get("GRAD_PROBE") == "1":
        from .grad_probe import GradProbeCallback

        trainer.add_callback(
            GradProbeCallback(model, every=int(os.environ.get("GRAD_PROBE_EVERY", "5")))
        )
        log.info("GRAD_PROBE enabled: logging visual-vs-language gradient RMS per step.")

    if training_args.resume_from_checkpoint:
        resume_ckpt = _validate_explicit_resume_checkpoint(training_args.resume_from_checkpoint)
        log.info(f"Resuming from checkpoint: {resume_ckpt}")
    else:
        # A weights-only (save_only_model) snapshot can be resumed via
        # trainer.train(resume_from_checkpoint=...) only on plain DDP/single
        # process. DeepSpeed and FSDP/sharded need an engine/optimizer state dir
        # (global_step*/ or optimizer_*/) that the snapshot lacks, so feeding
        # them a weights-only checkpoint hard-crashes the resume path.
        is_deepspeed = training_args.deepspeed is not None
        is_sharded = bool(getattr(training_args, "fsdp", None))
        weights_only_resume_supported = not (is_deepspeed or is_sharded)
        resume_ckpt = _resolve_auto_resume_checkpoint(
            training_args.output_dir, weights_only_resume_supported
        )
        if resume_ckpt is not None:
            log.info(f"Auto-resuming from last checkpoint: {resume_ckpt} (requeued job?)")
        else:
            log.info("Training from scratch (no resumable checkpoint in output_dir)")

    if resume_ckpt is None and 0 in training_args.milestone_save_steps:
        # Evaluation-only initialization snapshot. Optimizer/scheduler state does
        # not exist until Trainer enters train(); positive milestones remain full
        # normal checkpoints through MilestoneSaveCallback.
        init_checkpoint = os.path.join(training_args.output_dir, "checkpoint-0")
        log.info(f"Saving initialization milestone: {init_checkpoint}")
        # DeepSpeed is configured but its engine does not exist until train().
        # Trainer.save_model() sees the configured plugin and incorrectly calls
        # save_checkpoint() on the still-unwrapped model at this point.
        safe_save_model_for_hf_trainer(trainer, init_checkpoint)
        if torch.distributed.is_available() and torch.distributed.is_initialized():
            torch.distributed.barrier()

    if energon_loader is not None and resume_ckpt:
        # One-shot escape hatch for checkpoints whose LOADER state is
        # unrestorable (e.g. buffer restore-keys written by older code):
        # `touch <output_dir>/.skip_energon_restore_once` before submitting.
        # Weights/optimizer/scheduler still resume; only the stream restarts.
        # The marker is consumed, so later preemption-requeues restore fully.
        skip_marker = os.path.join(training_args.output_dir, ".skip_energon_restore_once")
        skip_stream_restore = os.path.isfile(skip_marker)
        if torch.distributed.is_available() and torch.distributed.is_initialized():
            # Every rank must sample the marker before rank 0 consumes it.
            torch.distributed.barrier()
        if skip_stream_restore:
            if training_args.process_index == 0:
                try:
                    os.remove(skip_marker)
                except FileNotFoundError:
                    pass
            log.warning(
                "one-shot marker found: SKIPPING energon stream restore — the data "
                f"stream restarts fresh; model/optimizer still resume from {resume_ckpt}"
            )
        else:
            trainer._cumulative_local_samples = restore_energon_state(
                energon_loader, resume_ckpt, training_args, energon_num_workers
            )

    trainer.train(resume_from_checkpoint=resume_ckpt)

    log.info("Saving state")
    trainer.save_state()
    model.config.use_cache = True

    log.info("Saving model")
    safe_save_model_for_hf_trainer(trainer=trainer, output_dir=training_args.output_dir)
