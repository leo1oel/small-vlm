"""Image-only native-Qwen stage-1 visual distillation model.

This deliberately is not a causal-LM: checkpoints contain the first Qwen
decoder blocks and final norm, plus two projections, but no vocabulary-sized
parameters.  The names under ``model`` are chosen to make transplanting the
trunk into a normal Qwen checkpoint mechanical.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import torch
import torch.nn.functional as F
import torch.utils.checkpoint
from torch import Tensor, nn
from transformers import AutoConfig, Qwen3Model
from transformers.models.qwen3.modeling_qwen3 import (
    Qwen3DecoderLayer,
    Qwen3RMSNorm,
    Qwen3RotaryEmbedding,
)
from transformers.utils import ModelOutput

from .gen_rope import Gen2DRotaryEmbedding, build_mrope_position_ids
from .visual_distill import VisualDistillTeacher

COSINE_EPS = 1.0e-3
TEACHER_MICROBATCH_SIZE = 128


@dataclass
class VisionDistillOutput(ModelOutput):
    loss: Tensor | None = None
    hidden_states: Tensor | None = None
    teacher_hidden_states: Tensor | None = None
    metrics: dict[str, Tensor] | None = None


class _ImageQwenTrunk(nn.Module):
    def __init__(self, config: Any, num_layers: int) -> None:
        super().__init__()
        self.layers = nn.ModuleList([Qwen3DecoderLayer(config, i) for i in range(num_layers)])
        self.norm = Qwen3RMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        self.rotary_emb = Gen2DRotaryEmbedding(Qwen3RotaryEmbedding(config), [24, 20, 20])


class VisionDistillStudent(nn.Module):
    """Twelve-layer, 196-token bidirectional Qwen image transformer."""

    def __init__(
        self,
        config: Any,
        teacher: VisualDistillTeacher | None = None,
        *,
        num_source_layers: int = 12,
        teacher_dim: int | None = None,
        amplitude_weight: float = 1.0,
        direction_weight: float = 1.0,
        smooth_l1_beta: float = 0.001,
        teacher_mean: Tensor | None = None,
        teacher_std: Tensor | None = None,
        visualization_steps: int = 0,
        visualization_images: int = 4,
    ) -> None:
        super().__init__()
        if num_source_layers > int(config.num_hidden_layers):
            raise ValueError("num_source_layers exceeds the Qwen configuration depth")
        if int(config.hidden_size) != 1024:
            raise ValueError(
                f"native Stage-1 requires Qwen hidden_size=1024, got {config.hidden_size}"
            )
        if int(config.head_dim) // 2 != 64:
            raise ValueError("native Stage-1 requires 128-dimensional attention heads")
        config.is_causal = False
        config.use_cache = False
        self.config = config
        self.model = _ImageQwenTrunk(config, num_source_layers)
        self.patch_projection = nn.Linear(16 * 16 * 3, config.hidden_size, bias=True)
        dim = teacher_dim if teacher_dim is not None else getattr(teacher, "feature_dim", None)
        if dim is None:
            raise ValueError("teacher_dim is required when constructing without a teacher")
        self.distill_projection = nn.Linear(config.hidden_size, int(dim), bias=True)
        # Match Qwen's initialization scale rather than nn.Linear's much wider
        # default Kaiming-uniform initialization. These are the only two modules
        # that do not come from the source checkpoint.
        init_std = float(getattr(config, "initializer_range", 0.02))
        nn.init.normal_(self.patch_projection.weight, mean=0.0, std=init_std)
        # A zero bias makes an all-black image an exact all-zero sequence. In a
        # bias-free pre-norm Qwen trunk that zero is preserved through all 12
        # blocks, placing both RMSNorm and cosine loss at their singular point.
        # Real WDS data contains such images; a larger DDP batch then produced
        # non-finite gradients on the first step. A normally initialized learned
        # bias is the minimal image-token baseline and leaves non-degenerate
        # patches on the same Qwen initialization scale.
        nn.init.normal_(self.patch_projection.bias, mean=0.0, std=init_std)
        nn.init.normal_(self.distill_projection.weight, mean=0.0, std=init_std)
        nn.init.zeros_(self.distill_projection.bias)
        self.amplitude_weight = float(amplitude_weight)
        self.direction_weight = float(direction_weight)
        self.smooth_l1_beta = float(smooth_l1_beta)
        if (teacher_mean is None) != (teacher_std is None):
            raise ValueError("teacher_mean and teacher_std must be provided together")
        if teacher_mean is None:
            teacher_mean = torch.empty(0)
            teacher_std = torch.empty(0)
        elif teacher_mean.shape != (int(dim),) or teacher_std.shape != (int(dim),):
            raise ValueError(f"teacher mean/std must both have shape ({int(dim)},)")
        if not torch.isfinite(teacher_mean).all() or not torch.isfinite(teacher_std).all():
            raise ValueError("teacher mean/std must be finite")
        if teacher_std.numel() and not torch.all(teacher_std > 0):
            raise ValueError("teacher std must be strictly positive")
        # Derived from the immutable stats artifact and deliberately omitted
        # from model.safetensors; its path+content hash live in the manifest.
        self.register_buffer("teacher_mean", teacher_mean.float(), persistent=False)
        self.register_buffer("teacher_std", teacher_std.float(), persistent=False)
        self.visualization_steps = int(visualization_steps)
        self.visualization_images = int(visualization_images)
        self.gradient_checkpointing = False
        # Keep the frozen teacher outside the module registry/checkpoint/optimizer.
        object.__setattr__(self, "_teacher", teacher)
        for layer in self.model.layers:
            layer.self_attn.is_causal = False
            layer.self_attn.config.is_causal = False

    @property
    def teacher(self) -> VisualDistillTeacher | None:
        return object.__getattribute__(self, "_teacher")

    def gradient_checkpointing_enable(self, **_: Any) -> None:
        self.gradient_checkpointing = True

    def gradient_checkpointing_disable(self) -> None:
        self.gradient_checkpointing = False

    @classmethod
    def from_qwen_pretrained(
        cls,
        source: str = "Qwen/Qwen3-0.6B",
        *,
        teacher: VisualDistillTeacher | None = None,
        teacher_dim: int | None = None,
        num_source_layers: int = 12,
        attn_implementation: str = "flash_attention_2",
        random_init: bool = False,
        **kwargs: Any,
    ) -> VisionDistillStudent:
        config = AutoConfig.from_pretrained(source)
        config._attn_implementation = attn_implementation
        result = cls(
            config, teacher, num_source_layers=num_source_layers, teacher_dim=teacher_dim, **kwargs
        )
        if random_init:
            std = float(getattr(config, "initializer_range", 0.02) or 0.02)
            with torch.no_grad():
                for module in result.model.modules():
                    if isinstance(module, nn.Linear):
                        nn.init.normal_(module.weight, mean=0.0, std=std)
                        if module.bias is not None:
                            nn.init.zeros_(module.bias)
                    elif isinstance(module, Qwen3RMSNorm):
                        nn.init.ones_(module.weight)
            result.config.vision_distill_source = source
            result.config.vision_distill_base_name = source
            result.config.vision_distill_num_source_layers = num_source_layers
            result.config.vision_distill_random_init = True
            return result

        source_model = Qwen3Model.from_pretrained(
            source, config=config, attn_implementation=attn_implementation
        )
        mapped = {
            k: v
            for k, v in source_model.state_dict().items()
            if (k.startswith("layers.") and int(k.split(".")[1]) < num_source_layers)
            or k.startswith("norm.")
        }
        load = result.model.load_state_dict(mapped, strict=False)
        expected_missing = {"rotary_emb.inv_freq"}
        missing = set(load.missing_keys) - expected_missing
        if missing or load.unexpected_keys:
            raise RuntimeError(
                f"invalid Qwen trunk mapping: missing={sorted(missing)}, "
                f"unexpected={sorted(load.unexpected_keys)}"
            )
        result.config.vision_distill_source = source
        result.config.vision_distill_base_name = getattr(config, "_name_or_path", source)
        result.config.vision_distill_num_source_layers = num_source_layers
        result.config.vision_distill_random_init = False
        del source_model
        return result

    @staticmethod
    def loss_sums(student: Tensor, teacher: Tensor, beta: float = 0.001) -> dict[str, Tensor]:
        """Unreduced objective components for globally counted DDP means."""
        student_float = student.float()
        teacher_float = teacher.float()
        # The default 1e-8 norm floor gives a 1e8 derivative at a zero student
        # vector. Use a floor far below normal feature norms (~10-100), but high
        # enough that dark/degenerate patches remain safe under mixed precision.
        cosine = F.cosine_similarity(student_float, teacher_float, dim=-1, eps=COSINE_EPS)
        return {
            "amplitude_sum": F.smooth_l1_loss(
                student_float, teacher_float, beta=beta, reduction="sum"
            ),
            "amplitude_count": student_float.new_tensor(student.numel()),
            "direction_sum": (1.0 - cosine).sum(),
            "direction_count": student_float.new_tensor(cosine.numel()),
        }

    def _encode(self, pixel_patches: Tensor, image_position_ids: Tensor | None) -> Tensor:
        if pixel_patches.ndim != 3 or pixel_patches.shape[1:] != (196, 768):
            raise ValueError(f"pixel_patches must be (B,196,768), got {tuple(pixel_patches.shape)}")
        hidden = self.patch_projection(pixel_patches)
        batch = hidden.shape[0]
        mrope = build_mrope_position_ids(0, 14, 14, batch, hidden.device)
        if image_position_ids is not None:
            if image_position_ids.shape != (batch, 196, 2):
                raise ValueError("image_position_ids must be (B,196,2)")
            mrope[1] = image_position_ids[..., 1]
            mrope[2] = image_position_ids[..., 0]
        self.model.rotary_emb._mrope_positions = mrope
        try:
            position_ids = torch.arange(196, device=hidden.device).expand(batch, -1)
            position_embeddings = self.model.rotary_emb(hidden, position_ids)
            for layer in self.model.layers:

                def layer_forward(x: Tensor, current_layer: nn.Module = layer) -> Tensor:
                    return current_layer(
                        x,
                        attention_mask=None,
                        position_ids=position_ids,
                        position_embeddings=position_embeddings,
                        use_cache=False,
                    )

                if self.gradient_checkpointing and self.training:
                    hidden = torch.utils.checkpoint.checkpoint(
                        layer_forward, hidden, use_reentrant=False
                    )
                else:
                    hidden = layer_forward(hidden)
            return self.model.norm(hidden)
        finally:
            self.model.rotary_emb._mrope_positions = None

    def forward(
        self,
        pixel_patches: Tensor,
        image_position_ids: Tensor | None = None,
        teacher_images: Tensor | None = None,
        teacher_targets: Tensor | None = None,
        **_: Any,
    ) -> VisionDistillOutput:
        if teacher_targets is None:
            if self.teacher is None or teacher_images is None:
                hidden = self._encode(pixel_patches, image_position_ids)
                pred = self.distill_projection(hidden)
                return VisionDistillOutput(hidden_states=pred)
            # Compute the frozen target before constructing the student's
            # autograd graph. Honey records may expand one source batch into a
            # much larger image batch; retaining all twelve student layers while
            # running an unbounded CLIP forward caused a late 140-GiB H200 OOM.
            # Chunking also bounds the teacher peak for unusually large records.
            self.teacher.align_to(pixel_patches.device, self.patch_projection.weight.dtype)
            with torch.no_grad():
                teacher_targets = torch.cat(
                    [
                        self.teacher.encode(chunk)["grid"].flatten(1, 2)
                        for chunk in teacher_images.split(TEACHER_MICROBATCH_SIZE)
                    ],
                    dim=0,
                )
        hidden = self._encode(pixel_patches, image_position_ids)
        pred = self.distill_projection(hidden)
        if teacher_targets.shape[:2] != (pred.shape[0], 196):
            raise ValueError(
                f"teacher must produce exactly a 14x14 grid (196 tokens), got {tuple(teacher_targets.shape)}"
            )
        teacher_targets = teacher_targets.to(device=pred.device).detach()
        if self.teacher_mean.numel():
            teacher_targets = (teacher_targets.float() - self.teacher_mean) / self.teacher_std
        teacher_targets = teacher_targets.to(dtype=pred.dtype)
        sums = self.loss_sums(pred, teacher_targets, self.smooth_l1_beta)
        amplitude = sums["amplitude_sum"] / sums["amplitude_count"]
        direction = sums["direction_sum"] / sums["direction_count"]
        loss = self.amplitude_weight * amplitude + self.direction_weight * direction
        pred_float = pred.float()
        teacher_float = teacher_targets.float()
        pooled_cos = F.cosine_similarity(pred_float.mean(1), teacher_float.mean(1))
        student_spread = pred_float.std(dim=1)
        teacher_spread = teacher_float.std(dim=1)
        student_diversity = 1.0 - F.cosine_similarity(pred_float[:, :-1], pred_float[:, 1:], dim=-1)
        teacher_diversity = 1.0 - F.cosine_similarity(
            teacher_float[:, :-1], teacher_float[:, 1:], dim=-1
        )
        metrics = {
            **sums,
            # Sufficient statistics, not rank-local means: the trainer can
            # aggregate these exactly across unequal image counts and gradient
            # accumulation without an extra teacher/student forward.
            "pooled_cosine_sum": pooled_cos.sum().detach(),
            "pooled_cosine_count": pooled_cos.new_tensor(pooled_cos.numel()),
            "student_square_sum": pred_float.square().sum().detach(),
            "student_value_count": pred_float.new_tensor(pred_float.numel()),
            "teacher_square_sum": teacher_float.square().sum().detach(),
            "teacher_value_count": teacher_float.new_tensor(teacher_float.numel()),
            "student_spread_sum": student_spread.sum().detach(),
            "student_spread_count": student_spread.new_tensor(student_spread.numel()),
            "teacher_spread_sum": teacher_spread.sum().detach(),
            "teacher_spread_count": teacher_spread.new_tensor(teacher_spread.numel()),
            "student_diversity_sum": student_diversity.sum().detach(),
            "student_diversity_count": student_diversity.new_tensor(student_diversity.numel()),
            "teacher_diversity_sum": teacher_diversity.sum().detach(),
            "teacher_diversity_count": teacher_diversity.new_tensor(teacher_diversity.numel()),
            "valid_tokens": pred_float.new_tensor(pred.shape[0] * pred.shape[1]),
            "valid_images": pred_float.new_tensor(pred.shape[0]),
        }
        return VisionDistillOutput(
            loss=loss,
            hidden_states=pred,
            teacher_hidden_states=teacher_targets,
            metrics=metrics,
        )


def load_vision_distill_checkpoint(model: VisionDistillStudent, state: dict[str, Tensor]) -> None:
    """Strict checkpoint loader with an actionable key-mapping diagnostic."""
    result = model.load_state_dict(state, strict=False)
    if result.missing_keys or result.unexpected_keys:
        raise RuntimeError(
            "invalid vision-distill checkpoint mapping: "
            f"missing={sorted(result.missing_keys)}, unexpected={sorted(result.unexpected_keys)}"
        )


def native_trunk_state_dict(model: VisionDistillStudent) -> dict[str, Tensor]:
    """Return only decoder tensors that can be transplanted into the shared LM.

    The Stage-1 ``model.norm`` is a feature readout after layer 12. It must not
    replace the native LM's final norm after layer 28, so this export excludes
    it together with both training-only projections.
    """
    return {
        key: value.detach().clone()
        for key, value in model.state_dict().items()
        if key.startswith("model.layers.")
    }
