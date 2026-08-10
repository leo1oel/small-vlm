"""Dedicated image-only Stage-1 trainer (no tokenizer, LM head, or caption loss)."""

from __future__ import annotations

import json
import os
from typing import Any, override

import torch
import torch.nn.functional as F
from transformers.models.qwen3.modeling_qwen3 import Qwen3RMSNorm
from transformers.pytorch_utils import ALL_LAYERNORM_LAYERS
from transformers.trainer_pt_utils import get_parameter_names

from .vlm_trainer import VLMTrainer

VISION_DISTILL_MANIFEST = "vision_distill_config.json"


def render_feature_visualizations(
    student: torch.Tensor,
    teacher: torch.Tensor,
    images: torch.Tensor,
    center: torch.Tensor,
    basis: torch.Tensor,
    scale: torch.Tensor,
) -> dict[str, torch.Tensor]:
    """Render fixed-probe 14x14 features as W&B-ready uint8 images.

    Student and teacher share the teacher-derived PCA center/basis/scale, so
    matching colors mean matching features; independently normalized maps would
    look deceptively similar even when the representations differ.
    """
    if student.shape != teacher.shape or student.ndim != 3 or student.shape[1] != 196:
        raise ValueError("student and teacher visualization features must match (N,196,D)")
    if images.shape[:2] != (student.shape[0], 3):
        raise ValueError("visualization images must be (N,3,H,W)")

    def enlarge(grid: torch.Tensor) -> torch.Tensor:
        return grid.repeat_interleave(16, dim=1).repeat_interleave(16, dim=2)

    def feature_rgb(features: torch.Tensor) -> torch.Tensor:
        projected = (features.float() - center) @ basis
        rgb = (0.5 + projected / (6.0 * scale)).clamp(0, 1).reshape(-1, 14, 14, 3)
        return enlarge(rgb).mul(255).round().to(torch.uint8)

    def signed_heatmap(value: torch.Tensor) -> torch.Tensor:
        x = value.reshape(-1, 14, 14).clamp(-1, 1).add(1).mul(0.5)
        rgb = torch.stack((x, 1.0 - (2.0 * x - 1.0).abs(), 1.0 - x), dim=-1)
        return enlarge(rgb).mul(255).round().to(torch.uint8)

    student_float = student.float()
    teacher_float = teacher.float()
    cosine = F.cosine_similarity(student_float, teacher_float, dim=-1, eps=1.0e-3)
    norm_log_ratio = torch.log(
        student_float.norm(dim=-1).clamp_min(1.0e-3) / teacher_float.norm(dim=-1).clamp_min(1.0e-3)
    ).tanh()
    relative_error = (student_float - teacher_float).norm(dim=-1) / teacher_float.norm(
        dim=-1
    ).clamp_min(1.0e-3)
    error_gray = relative_error.reshape(-1, 14, 14).div(2.0).clamp(0, 1)
    error_rgb = enlarge(torch.stack((error_gray, error_gray, error_gray), dim=-1)).mul(255)
    return {
        "input": images.float().clamp(0, 1).permute(0, 2, 3, 1).mul(255).round().to(torch.uint8),
        "student_rgb": feature_rgb(student_float),
        "teacher_rgb": feature_rgb(teacher_float),
        "patch_cosine": signed_heatmap(cosine),
        "norm_log_ratio": signed_heatmap(norm_log_ratio),
        "relative_error": error_rgb.round().to(torch.uint8),
        "cosine_values": cosine,
        "relative_error_values": relative_error,
    }


def validate_vision_distill_manifest(checkpoint: str, expected: dict[str, Any]) -> None:
    path = os.path.join(checkpoint, VISION_DISTILL_MANIFEST)
    if not os.path.isfile(path):
        raise FileNotFoundError(
            f"vision-distill resume checkpoint has no {VISION_DISTILL_MANIFEST}: {checkpoint}"
        )
    with open(path) as handle:
        saved = json.load(handle)
    if saved != expected:
        changed = sorted(
            key for key in set(saved) | set(expected) if saved.get(key) != expected.get(key)
        )
        raise ValueError(f"vision-distill resume configuration changed at: {changed}")


def globally_counted_loss(
    local_sum: torch.Tensor, local_count: torch.Tensor, world_size: int
) -> torch.Tensor:
    """Global counted mean with the world-size correction for DDP gradient averaging."""
    count = local_count.detach().clone()
    if torch.distributed.is_available() and torch.distributed.is_initialized():
        torch.distributed.all_reduce(count)
    return ddp_counted_loss(local_sum, count, world_size)


def ddp_counted_loss(
    local_sum: torch.Tensor, global_count: torch.Tensor, world_size: int
) -> torch.Tensor:
    """Pure arithmetic part, separated so unequal-rank normalization is unit-testable."""
    return local_sum * float(world_size) / global_count.clamp_min(1)


def vision_distill_optimizer_groups(model: torch.nn.Module, args: Any) -> list[dict[str, Any]]:
    decay = set(get_parameter_names(model, [*ALL_LAYERNORM_LAYERS, Qwen3RMSNorm]))
    groups: dict[tuple[str, bool], list[torch.nn.Parameter]] = {}
    seen: set[int] = set()
    for name, parameter in model.named_parameters():
        if not parameter.requires_grad:
            continue
        ident = id(parameter)
        if ident in seen:
            raise ValueError(f"duplicate trainable parameter: {name}")
        seen.add(ident)
        component = (
            "connector"
            if name.startswith(("patch_projection.", "distill_projection."))
            else "model"
        )
        use_decay = name in decay and not name.endswith("bias")
        groups.setdefault((component, use_decay), []).append(parameter)
    expected = {id(p) for p in model.parameters() if p.requires_grad}
    if seen != expected:
        raise ValueError("optimizer grouping omitted trainable parameters")
    result = []
    for (component, use_decay), params in groups.items():
        lr = args.connector_lr if component == "connector" else args.language_model_lr
        wd = args.connector_wd if component == "connector" else args.language_model_wd
        result.append(
            {
                "params": params,
                "lr": lr,
                "weight_decay": wd if use_decay else 0.0,
                "group_name": f"{component}_{'decay' if use_decay else 'no_decay'}",
            }
        )
    return result


class VisionDistillTrainer(VLMTrainer):
    """HF Trainer preserving standard checkpoints while saving student state only."""

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        super().__init__(*args, **kwargs)
        # The model accepts **kwargs, but make this dependency explicit: Trainer
        # must not divide an already window-normalized loss by grad_accum again.
        self.model_accepts_loss_kwargs = True
        self._feature_probe: dict[str, torch.Tensor] | None = None
        self._feature_snapshot: dict[str, Any] | None = None
        self._last_feature_step = -1

    def _maybe_capture_feature_snapshot(self, model, inputs, outputs) -> None:
        unwrapped = self.accelerator.unwrap_model(model)
        interval = int(getattr(unwrapped, "visualization_steps", 0))
        reports = (
            self.args.report_to if isinstance(self.args.report_to, list) else [self.args.report_to]
        )
        if (
            interval <= 0
            or "wandb" not in reports
            or not self.is_world_process_zero()
            or outputs.teacher_hidden_states is None
        ):
            return
        next_step = int(self.state.global_step) + 1

        if self._feature_probe is None:
            count = min(
                int(getattr(unwrapped, "visualization_images", 4)),
                int(outputs.hidden_states.shape[0]),
            )
            teacher = outputs.teacher_hidden_states[:count].detach().float()
            flattened = teacher.flatten(0, 1)
            center = flattened.mean(0)
            # This runs once on at most 4x196 teacher tokens. The fixed teacher
            # PCA frame makes colors comparable across every subsequent step.
            _, _, vh = torch.linalg.svd(flattened - center, full_matrices=False)
            basis = vh[:3].T.contiguous()
            projected = (flattened - center) @ basis
            scale = projected.std(0).clamp_min(1.0e-6)
            self._feature_probe = {
                "pixel_patches": inputs["pixel_patches"][:count].detach().cpu(),
                "image_position_ids": inputs["image_position_ids"][:count].detach().cpu(),
                "images": inputs["teacher_images"][:count].detach().cpu(),
                "teacher": teacher.cpu(),
                "center": center.cpu(),
                "basis": basis.cpu(),
                "scale": scale.cpu(),
            }
            student = outputs.hidden_states[:count].detach().float().cpu()
        elif next_step % interval == 0 and next_step != self._last_feature_step:
            probe = self._feature_probe
            was_training = unwrapped.training
            unwrapped.eval()
            with torch.inference_mode():
                probe_output = unwrapped(
                    pixel_patches=probe["pixel_patches"].to(self.args.device),
                    image_position_ids=probe["image_position_ids"].to(self.args.device),
                    teacher_targets=probe["teacher"].to(self.args.device),
                )
            unwrapped.train(was_training)
            student = probe_output.hidden_states.detach().float().cpu()
        else:
            return

        probe = self._feature_probe
        rendered = render_feature_visualizations(
            student,
            probe["teacher"],
            probe["images"],
            probe["center"],
            probe["basis"],
            probe["scale"],
        )
        pooled_student = F.normalize(student.mean(1), dim=-1)
        pooled_teacher = F.normalize(probe["teacher"].mean(1), dim=-1)
        retrieval = pooled_student @ pooled_teacher.T
        rendered.update(
            {
                "step": next_step,
                "student_values": student,
                "teacher_values": probe["teacher"],
                "pooled_cosine": (pooled_student * pooled_teacher).sum(-1).mean(),
                "retrieval_top1": (retrieval.argmax(-1) == torch.arange(len(retrieval)))
                .float()
                .mean(),
                "retrieval_matrix": retrieval,
            }
        )
        self._feature_snapshot = rendered
        self._last_feature_step = next_step

    def _log_feature_snapshot_to_wandb(self) -> None:
        snapshot = self._feature_snapshot
        if snapshot is None:
            return
        try:
            import numpy as np
            import wandb

            if wandb.run is None:
                return
            step = int(snapshot["step"])

            def images(key: str, caption: str) -> list[Any]:
                return [
                    wandb.Image(array.numpy(), caption=f"probe {i}: {caption}, step {step}")
                    for i, array in enumerate(snapshot[key])
                ]

            retrieval = snapshot["retrieval_matrix"].clamp(-1, 1)
            retrieval_rgb = (
                torch.stack(
                    ((retrieval + 1) / 2, torch.zeros_like(retrieval), (1 - retrieval) / 2), dim=-1
                )
                .repeat_interleave(32, 0)
                .repeat_interleave(32, 1)
                .mul(255)
                .to(torch.uint8)
            )
            student_values = snapshot["student_values"].numpy().ravel()
            teacher_values = snapshot["teacher_values"].numpy().ravel()
            # W&B's internal _step may be ahead of Trainer.global_step after a
            # resume from an older checkpoint (for example, the crashed run
            # reached 252 but resumed from checkpoint-200). Use a separate
            # logical axis instead of submitting an out-of-order W&B _step,
            # which the server silently drops along with all image payloads.
            wandb.define_metric("feature_probe/trainer_step")
            wandb.define_metric("feature_probe/*", step_metric="feature_probe/trainer_step")
            payload = {
                "feature_probe/trainer_step": step,
                "feature_probe/input": images("input", "fixed input"),
                "feature_probe/student_shared_pca": images(
                    "student_rgb", "student, teacher PCA frame"
                ),
                "feature_probe/teacher_shared_pca": images(
                    "teacher_rgb", "frozen teacher PCA frame"
                ),
                "feature_probe/patch_cosine": images("patch_cosine", "blue=-1, green=0, red=1"),
                "feature_probe/norm_log_ratio": images(
                    "norm_log_ratio", "blue=student smaller, red=larger"
                ),
                "feature_probe/relative_error": images(
                    "relative_error", "black=0, white>=2x teacher norm"
                ),
                "feature_probe/retrieval_matrix": wandb.Image(
                    retrieval_rgb.numpy(), caption=f"student rows x teacher columns, step {step}"
                ),
                "feature_probe/token_cosine_mean": float(snapshot["cosine_values"].mean()),
                "feature_probe/token_cosine_min": float(snapshot["cosine_values"].min()),
                "feature_probe/relative_error_mean": float(
                    snapshot["relative_error_values"].mean()
                ),
                "feature_probe/pooled_cosine": float(snapshot["pooled_cosine"]),
                "feature_probe/retrieval_top1": float(snapshot["retrieval_top1"]),
                "feature_probe/student_histogram": wandb.Histogram(
                    np_histogram=np.histogram(student_values, bins=64)
                ),
                "feature_probe/teacher_histogram": wandb.Histogram(
                    np_histogram=np.histogram(teacher_values, bins=64)
                ),
            }
            # HF's WandbCallback logs the scalar record immediately after this
            # and commits both payloads together at W&B's monotonic internal
            # step. feature_probe/trainer_step retains the real Trainer step.
            wandb.log(payload, commit=False)
        finally:
            self._feature_snapshot = None

    @override
    def _get_num_items_in_batch(
        self, batch_samples: list[dict[str, Any]], device: torch.device
    ) -> torch.Tensor:
        """Global image count over the complete gradient-accumulation window."""
        images = torch.tensor(
            sum(int(batch["pixel_patches"].shape[0]) for batch in batch_samples),
            dtype=torch.float32,
            device=device,
        )
        if torch.distributed.is_available() and torch.distributed.is_initialized():
            torch.distributed.all_reduce(images)
        return images

    @override
    def compute_loss(self, model, inputs, return_outputs=False, num_items_in_batch=None):
        outputs = model(**inputs)
        self._maybe_capture_feature_snapshot(model, inputs, outputs)
        metrics = outputs.metrics
        if metrics is None:
            raise RuntimeError("vision-distill model did not return loss components")
        world = int(self.args.world_size)
        unwrapped = self.accelerator.unwrap_model(model)
        if num_items_in_batch is None:
            # Direct compute_loss callers outside Trainer's prefetch loop.
            global_counts = torch.stack((metrics["amplitude_count"], metrics["direction_count"]))
            if torch.distributed.is_available() and torch.distributed.is_initialized():
                torch.distributed.all_reduce(global_counts)
        else:
            global_images = torch.as_tensor(
                num_items_in_batch, device=metrics["direction_sum"].device
            )
            tokens_per_image = int(inputs["pixel_patches"].shape[1])
            teacher_dim = int(unwrapped.distill_projection.out_features)
            global_counts = torch.stack(
                (
                    global_images * tokens_per_image * teacher_dim,
                    global_images * tokens_per_image,
                )
            )
        loss = unwrapped.amplitude_weight * ddp_counted_loss(
            metrics["amplitude_sum"], global_counts[0], world
        ) + unwrapped.direction_weight * ddp_counted_loss(
            metrics["direction_sum"], global_counts[1], world
        )
        if model.training:
            batch_images = int(inputs["pixel_patches"].shape[0])
            self._local_samples += batch_images
            self._cumulative_local_samples += batch_images
        for key, value in metrics.items():
            self._component_accumulator[key] = (
                self._component_accumulator.get(key, torch.zeros_like(value)) + value.detach()
            )
        return (loss, outputs) if return_outputs else loss

    @override
    def create_optimizer(self, model=None):
        if self.optimizer is None:
            target = self.model if model is None else model
            cls, kwargs = self.get_optimizer_cls_and_kwargs(self.args, target)
            self.optimizer = cls(vision_distill_optimizer_groups(target, self.args), **kwargs)
        return self.optimizer

    @override
    def _save(self, output_dir: str | None = None, state_dict: dict | None = None) -> None:
        super()._save(output_dir, state_dict)
        output_dir = output_dir or self.args.output_dir
        manifest = getattr(
            self.accelerator.unwrap_model(self.model), "vision_distill_manifest", None
        )
        if self.args.should_save and manifest is not None:
            with open(os.path.join(output_dir, VISION_DISTILL_MANIFEST), "w") as handle:
                json.dump(manifest, handle, indent=2, sort_keys=True)
                handle.write("\n")

    @override
    def log(self, logs: dict[str, float], start_time: float | None = None) -> None:
        if "loss" in logs and self.optimizer is not None:
            for group in self.optimizer.param_groups:
                name = group.get("group_name")
                if name is not None:
                    logs[f"distill_{name}_lr"] = float(group["lr"])
        if "loss" in logs and self._component_accumulator:
            keys = sorted(self._component_accumulator)
            packed = torch.stack(
                [self._component_accumulator[key].to(self.args.device) for key in keys]
            ).float()
            if torch.distributed.is_available() and torch.distributed.is_initialized():
                torch.distributed.all_reduce(packed)
            values = dict(zip(keys, packed, strict=True))

            def mean(stem: str, count_stem: str | None = None) -> float:
                count_stem = count_stem or stem
                return float(values[f"{stem}_sum"] / values[f"{count_stem}_count"].clamp_min(1))

            amplitude = mean("amplitude")
            direction = mean("direction")
            logs.update(
                {
                    "distill_amplitude": amplitude,
                    "distill_direction": direction,
                    "distill_total": self.accelerator.unwrap_model(self.model).amplitude_weight
                    * amplitude
                    + self.accelerator.unwrap_model(self.model).direction_weight * direction,
                    "distill_token_cosine": 1.0 - direction,
                    "distill_pooled_cosine": mean("pooled_cosine"),
                    "distill_student_rms": mean("student_square", "student_value") ** 0.5,
                    "distill_teacher_rms": mean("teacher_square", "teacher_value") ** 0.5,
                    "distill_student_spread": mean("student_spread"),
                    "distill_teacher_spread": mean("teacher_spread"),
                    "distill_student_diversity": mean("student_diversity"),
                    "distill_teacher_diversity": mean("teacher_diversity"),
                    "distill_valid_tokens": float(values["valid_tokens"]),
                    "distill_valid_images": float(values["valid_images"]),
                }
            )
            self._component_accumulator = {}
        self._log_feature_snapshot_to_wandb()
        # Skip VLMTrainer's caption-specific reducer; retain standard Trainer logging.
        super(VLMTrainer, self).log(logs, start_time)
