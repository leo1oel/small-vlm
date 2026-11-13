import contextlib
import copy
import json
import logging
import math
import os
import sys
from pathlib import Path
from typing import Any, override

import torch
import torch.nn as nn
from torch import FloatTensor, LongTensor, Tensor
from torch.utils.checkpoint import checkpoint as activation_checkpoint
from transformers import AutoConfig, AutoModel, PreTrainedModel
from transformers.integrations.sdpa_attention import sdpa_attention_forward
from transformers.modeling_outputs import CausalLMOutputWithPast
from transformers.models.auto.modeling_auto import (
    MODEL_FOR_CAUSAL_LM_MAPPING,
    MODEL_MAPPING,
)
from transformers.models.qwen3.modeling_qwen3 import (
    ALL_ATTENTION_FUNCTIONS,
    apply_rotary_pos_emb,
    eager_attention_forward,
    repeat_kv,
)

from . import xmodal_mask as _xmodal_mask  # noqa: F401  (registers sdpa_xmodal)
from .configuration_vlm import create_dynamic_vlm_config_class
from .connectors import Connector, VisualPrefix, _RawPatchEmbedder, connector_map
from .gen_diffusion import (
    GenTimestepEmbedder,
    add_noise,
    euler_step,
    flow_matching_loss,
    sample_timesteps,
    to_velocity,
)
from .gen_image import (
    assemble_generation_inputs,
    grid_shape_from_position_ids,
    patches_to_pixels,
)
from .gen_rope import (
    Gen2DRotaryEmbedding,
    build_mixed_mrope_position_ids,
    build_mrope_position_ids,
)

log: logging.Logger = logging.getLogger(name=__name__)


def _rms_norm(hidden: Tensor, weight: Tensor, eps: float) -> Tensor:
    """Functional replica of Qwen3RMSNorm.forward (transformers 5.10.2,
    models/qwen3/modeling_qwen3.py): fp32 upcast -> x * rsqrt(mean-square +
    eps) -> downcast to the input dtype -> THEN scale by weight (the order
    matters for bit-parity). Exists so the aux-exit detach path can decode
    through `weight.detach()` without touching the shared module; pinned to
    the real module by devtools/test_aux_exit.py."""
    input_dtype = hidden.dtype
    h = hidden.to(torch.float32)
    h = h * torch.rsqrt(h.pow(2).mean(-1, keepdim=True) + eps)
    return weight * h.to(input_dtype)


def language_anchor_depth_indices(student_depth: int, teacher_depth: int) -> list[int]:
    """Map every student boundary to the same normalized teacher depth.

    Returned indices are 1-based because ``hidden_states[0]`` is the embedding
    output and ``hidden_states[k]`` is the output after teacher layer ``k``.
    This is identity when the depths match and scales without hand-defined
    lower/middle/upper layer groups when they do not.
    """
    if student_depth <= 0 or teacher_depth <= 0:
        raise ValueError("language-anchor depths must both be positive")
    return [
        max(1, min(teacher_depth, round(layer * teacher_depth / student_depth)))
        for layer in range(1, student_depth + 1)
    ]


def language_anchor_caption_tokens(
    labels: Tensor,
    *,
    ignore_index: int,
    vocab_size: int,
    excluded_token_ids: set[int],
    max_tokens: int,
) -> tuple[Tensor, Tensor]:
    """Extract compact assistant-caption token sequences from supervised labels."""
    if labels.ndim != 2:
        raise ValueError(f"language-anchor labels must be rank 2, got {labels.shape}")
    if max_tokens <= 0:
        raise ValueError("language-anchor max_tokens must be positive")
    rows: list[Tensor] = []
    for row in labels:
        keep = row.ne(ignore_index) & row.ge(0) & row.lt(vocab_size)
        for token_id in excluded_token_ids:
            keep &= row.ne(token_id)
        rows.append(row[keep][:max_tokens])
    width = max((int(row.numel()) for row in rows), default=0)
    width = max(width, 1)
    token_ids = labels.new_zeros((labels.shape[0], width))
    token_mask = torch.zeros_like(token_ids, dtype=torch.bool)
    for index, row in enumerate(rows):
        count = int(row.numel())
        if count:
            token_ids[index, :count] = row
            token_mask[index, :count] = True
    return token_ids, token_mask


def caption_only_eos_inputs(
    labels: Tensor,
    *,
    ignore_index: int,
    eos_token_id: int,
    pad_token_id: int,
) -> tuple[Tensor, Tensor, Tensor]:
    """Build strict caption-only rows ending at the supervised EOS token.

    Tokens are taken only from ``labels != ignore_index``; image/prompt tokens
    therefore cannot enter this sequence even if they are present in the
    original multimodal ``input_ids``. The plain-caption contract is a single
    contiguous supervised suffix whose final token is EOS.
    """
    if labels.ndim != 2:
        raise ValueError(f"reverse-native labels must be rank 2, got {labels.shape}")
    rows: list[Tensor] = []
    for index, row in enumerate(labels):
        positions = row.ne(ignore_index).nonzero(as_tuple=True)[0]
        if positions.numel() == 0:
            raise ValueError(f"reverse-native sample {index} has no supervised caption tokens")
        expected = torch.arange(
            int(positions[0]),
            int(positions[-1]) + 1,
            device=positions.device,
            dtype=positions.dtype,
        )
        if not torch.equal(positions, expected):
            raise ValueError(
                "reverse-native alignment requires one contiguous supervised caption suffix"
            )
        caption = row[positions]
        if int(caption[-1]) != int(eos_token_id):
            raise ValueError(
                f"reverse-native sample {index} must end in EOS {eos_token_id}, "
                f"got {int(caption[-1])}"
            )
        if bool((caption < 0).any()):
            raise ValueError("reverse-native caption-only inputs must contain vocabulary IDs only")
        rows.append(caption)

    width = max(int(row.numel()) for row in rows)
    token_ids = labels.new_full((len(rows), width), int(pad_token_id))
    attention_mask = torch.zeros_like(token_ids, dtype=torch.bool)
    eos_positions = labels.new_empty((len(rows),))
    for index, row in enumerate(rows):
        count = int(row.numel())
        token_ids[index, :count] = row
        attention_mask[index, :count] = True
        eos_positions[index] = count - 1
    return token_ids, attention_mask, eos_positions


def language_anchor_layer_objective(
    image_states: Tensor,
    image_mask: Tensor,
    text_states: Tensor,
    text_mask: Tensor,
    *,
    temperature: float,
) -> tuple[Tensor, dict[str, Tensor]]:
    """Parameter-free token-set alignment for one residual-layer boundary.

    Every caption token finds its best matching image token. The paired set
    similarity is optimized directly and also used in symmetric in-batch
    InfoNCE, preventing the trivial solution where every image maps to the same
    generic language direction.
    """
    if temperature <= 0:
        raise ValueError("language-anchor temperature must be positive")
    if image_states.ndim != 3 or text_states.ndim != 3:
        raise ValueError("language-anchor states must both be rank 3")
    if image_states.shape[0] != text_states.shape[0]:
        raise ValueError("language-anchor image/text batch sizes differ")
    valid = image_mask.any(dim=1) & text_mask.any(dim=1)
    image_states = image_states[valid]
    image_mask = image_mask[valid]
    text_states = text_states[valid]
    text_mask = text_mask[valid]
    if image_states.shape[0] == 0:
        zero = (image_states.sum() + text_states.sum()).float() * 0.0
        return zero, {
            "positive_cosine": zero.detach(),
            "negative_cosine": zero.detach(),
            "retrieval_accuracy": zero.detach(),
            "valid_images": zero.detach(),
        }
    image_norm = nn.functional.normalize(image_states.float(), dim=-1)
    text_norm = nn.functional.normalize(text_states.float(), dim=-1)
    # [image batch, caption batch, caption token, image token]. The batches in
    # this experiment are deliberately small; retaining token sets makes the
    # condition substantially stronger than merely matching their global means.
    token_cosine = torch.einsum("bid,ctd->bcti", image_norm, text_norm)
    token_cosine = token_cosine.masked_fill(~image_mask[:, None, None, :], -1.0)
    best_per_text_token = token_cosine.max(dim=-1).values
    text_weights = text_mask.float()
    pair_scores = (best_per_text_token * text_weights[None]).sum(dim=-1) / text_weights[None].sum(
        dim=-1
    ).clamp_min(1.0)
    count = pair_scores.shape[0]
    target = torch.arange(count, device=pair_scores.device)
    if count > 1:
        contrastive = 0.5 * (
            nn.functional.cross_entropy(pair_scores / temperature, target)
            + nn.functional.cross_entropy(pair_scores.T / temperature, target)
        )
        off_diagonal = ~torch.eye(count, dtype=torch.bool, device=pair_scores.device)
        negative = pair_scores[off_diagonal].mean()
    else:
        contrastive = pair_scores.sum() * 0.0
        negative = pair_scores.sum() * 0.0
    positive = pair_scores.diagonal().mean()
    # The direct term is important even when the per-device batch is one: it
    # explicitly puts visual states in a frozen-Qwen language direction rather
    # than relying solely on relative retrieval ordering.
    objective = contrastive + (1.0 - positive)
    retrieval = 0.5 * (
        pair_scores.argmax(dim=1).eq(target).float().mean()
        + pair_scores.argmax(dim=0).eq(target).float().mean()
    )
    return objective, {
        "positive_cosine": positive.detach(),
        "negative_cosine": negative.detach(),
        "retrieval_accuracy": retrieval.detach(),
        "valid_images": torch.tensor(float(count), device=pair_scores.device),
    }


class VisualResidualBridge(nn.Module):
    """Image-only residual basis change at one decoder-layer boundary.

    The bridge is deliberately the smallest possible learned interface:
    ``h_img <- h_img + W * RMSNorm(h_img)``.  RMSNorm has no affine parameter,
    and ``W`` is zero-initialized, so enabling the module is an exact step-zero
    no-op while still exposing a non-zero CE gradient to ``W``.  The image mask
    is transient forward state, not checkpoint state.
    """

    def __init__(self, hidden_size: int, eps: float):
        super().__init__()
        self.weight = nn.Parameter(torch.zeros(hidden_size, hidden_size))
        self.eps = float(eps)
        self._visual_mask: Tensor | None = None

    def forward(self, hidden: Tensor) -> Tensor:
        mask = self._visual_mask
        if mask is None:
            return hidden
        if mask.shape != (*hidden.shape[:2], 1):
            raise ValueError(
                f"visual residual bridge mask {tuple(mask.shape)} does not match "
                f"hidden states {tuple(hidden.shape)}"
            )
        input_dtype = hidden.dtype
        normalized = hidden.float()
        normalized = normalized * torch.rsqrt(normalized.pow(2).mean(-1, keepdim=True) + self.eps)
        delta = nn.functional.linear(normalized.to(input_dtype), self.weight)
        # torch.where returns the original tensor values on text rows, rather
        # than numerically touching them with ``hidden + 0 * delta``.
        return torch.where(mask.bool(), hidden + delta, hidden)


def _visual_residual_bridge_hook(_module: nn.Module, _args: Any, output: Any) -> Any:
    bridge = _module._visual_residual_bridge
    if isinstance(output, tuple):
        return (bridge(output[0]), *output[1:])
    return bridge(output)


def _delayed_vision_entry_hook(
    module: nn.Module,
    args: tuple[Any, ...],
    kwargs: dict[str, Any],
    output: Any,
) -> Any:
    """Identity-hold image rows while early text-only reader layers run."""
    mask = getattr(module, "_delayed_vision_entry_mask", None)
    if mask is None:
        return output
    hidden_in = args[0] if args else kwargs.get("hidden_states")
    if not isinstance(hidden_in, Tensor):
        raise ValueError("delayed vision entry requires decoder hidden_states")
    hidden_out = output[0] if isinstance(output, tuple) else output
    if mask.shape != (*hidden_in.shape[:2], 1):
        # Cached generation has one new text row while the prefill mask covers
        # the full prompt. There are no image rows to preserve on that step.
        return output
    preserved = torch.where(mask.bool(), hidden_in, hidden_out)
    if isinstance(output, tuple):
        return (preserved, *output[1:])
    return preserved


def install_delayed_vision_entry_hooks(model: Any) -> None:
    """Install checkpoint-safe, parameter-free image-row identity hooks."""
    for layer in model.model.layers:
        if getattr(layer, "_delayed_vision_entry_hook_handle", None) is not None:
            continue
        layer._delayed_vision_entry_mask = None
        layer._delayed_vision_entry_hook_handle = layer.register_forward_hook(
            _delayed_vision_entry_hook,
            with_kwargs=True,
        )


def install_visual_residual_bridge(model: Any, config: Any) -> None:
    """Persistently install the image-only bridge after its configured layer.

    The module lives on the causal-LM wrapper rather than inside the decoder
    layer so strict Stage-1 layer transplantation remains unchanged.  A
    persistent forward hook re-runs during gradient-checkpoint recomputation and
    is rebuilt from config on checkpoint reload.
    """
    if not bool(getattr(config, "visual_residual_bridge", False)):
        model.visual_residual_bridge = None
        return
    layer = int(getattr(config, "visual_residual_bridge_layer", 15))
    num_layers = len(model.model.layers)
    if not 1 <= layer <= num_layers:
        raise ValueError(f"visual_residual_bridge_layer must be in [1, {num_layers}], got {layer}")
    bridge = VisualResidualBridge(
        int(config.hidden_size), float(getattr(config, "rms_norm_eps", 1e-6))
    )
    model.visual_residual_bridge = bridge
    boundary = model.model.layers[layer - 1]
    # Bypass nn.Module.__setattr__: registering the same bridge under the layer
    # would duplicate its state-dict key and pollute strict Stage-1 layer
    # transplantation. The causal wrapper is its sole owning module.
    object.__setattr__(boundary, "_visual_residual_bridge", bridge)
    model._visual_residual_bridge_hook_handle = boundary.register_forward_hook(
        _visual_residual_bridge_hook
    )
    log.info(
        "Installed zero-init image-only residual bridge after decoder layer %d (%d parameters).",
        layer,
        bridge.weight.numel(),
    )


def init_visual_residual_bridge(model: Any) -> None:
    """Fresh-build only: materialize the bridge weight as exact zeros."""
    bridge = getattr(model, "visual_residual_bridge", None)
    if bridge is None:
        return
    device = next(
        (parameter.device for parameter in model.parameters() if parameter.device.type != "meta"),
        torch.device("cpu"),
    )
    bridge.weight = nn.Parameter(
        torch.zeros(tuple(bridge.weight.shape), dtype=bridge.weight.dtype, device=device)
    )
    log.info(
        "Initialized visual_residual_bridge.weight %s to exact zeros.",
        tuple(bridge.weight.shape),
    )


def build_visual_aux_pairs(
    image_block_ids: Tensor, num_target_rows: list[int]
) -> tuple[Tensor, list[tuple[int, int]]]:
    """Shift-by-one prediction pairs for the visual-aux loss, strictly within
    image blocks (spec: docs/superpowers/specs/2026-06-06-visual-aux-loss-design.md).

    image_block_ids: (B, L) long; -1 on text/audio/padding; the spliced patch
    positions of image k (flat batch-cursor index into the per-image lists)
    carry k. Splice truncation only ever removes a block's TAIL, so the
    surviving positions of block k are its first m patches and position i of
    the block predicts target row i+1 — valid while i+1 <= N_k - 1.

    Returns (flat_positions, segments): flat_positions indexes rows of the
    (B*L, D) flattened hidden states whose hidden state predicts the NEXT
    patch; segments is [(k, n_pairs)] in the same order — the matching
    targets are rows 1..n_pairs of image k (see prepare_visual_aux_targets).
    Blocks with < 2 patches (incl. zero-width dummy images, which never
    receive a block id) contribute nothing.
    """
    _, seq_len = image_block_ids.shape
    flat_positions: list[Tensor] = []
    segments: list[tuple[int, int]] = []
    for batch_idx in range(image_block_ids.shape[0]):
        row = image_block_ids[batch_idx]
        for k_t in torch.unique(row[row >= 0]).tolist():
            k = int(k_t)
            pos = (row == k).nonzero(as_tuple=True)[0]
            n_pairs = min(int(pos.numel()), num_target_rows[k] - 1)
            if n_pairs <= 0:
                continue
            flat_positions.append(batch_idx * seq_len + pos[:n_pairs])
            segments.append((k, n_pairs))
    if not flat_positions:
        return image_block_ids.new_zeros((0,)), []
    return torch.cat(flat_positions), segments


def prepare_visual_aux_targets(
    objective: str, targets_src: list[Tensor], segments: list[tuple[int, int]]
) -> Tensor:
    """Assemble the (n_pairs_total, dim) fp32 target matrix for the visual-aux
    loss. Per segment (k, n): rows 1..n of targets_src[k] (the shift-by-one
    "next patch" — row 0 is target-only, nothing predicts it).

    Precondition: `segments` is non-empty — callers gate on it (the no-pairs
    microbatch takes the zero-loss anchor path in chunked_ce_forward instead).

    aim_pixel: targets are REAL pixels (external ground truth — no stop-grad
    needed, no degenerate zero-loss solution exists); per-patch z-score with
    the MAE formula (mean/unbiased-var over the patch dim, eps 1e-6).
    nepa: targets are the connector outputs; detach() is the SimSiam-style
    stop-grad that prevents representational collapse (NEPA ablation: without
    it the cosine slides to 1 and training collapses), then L2-normalize.
    """
    rows = torch.cat([targets_src[k][1 : 1 + n] for k, n in segments])
    if objective == "aim_pixel":
        rows = rows.float()
        mean = rows.mean(dim=-1, keepdim=True)
        var = rows.var(dim=-1, keepdim=True)
        return (rows - mean) / (var + 1.0e-6).sqrt()
    if objective == "nepa":
        return nn.functional.normalize(rows.detach().float(), dim=-1)
    raise ValueError(f"unknown visual_aux objective: {objective!r}")


def build_visual_next_blocks(
    image_block_ids: Tensor, num_observation_rows: list[int]
) -> list[tuple[int, Tensor]]:
    """Return strict within-image blocks for next-observation objectives.

    Each tensor indexes all valid surviving positions for image ``k``. A
    tail-truncated image may retain a strict prefix of its observations, but a
    sequence block may never outgrow or lack its observation source. Blocks
    shorter than two rows are omitted.
    """
    _, seq_len = image_block_ids.shape
    blocks: list[tuple[int, Tensor]] = []
    for batch_idx in range(image_block_ids.shape[0]):
        row = image_block_ids[batch_idx]
        for k_t in torch.unique(row[row >= 0]).tolist():
            k = int(k_t)
            if k >= len(num_observation_rows):
                raise ValueError(
                    f"image block id {k} has no observation source "
                    f"(num images={len(num_observation_rows)})"
                )
            pos = (row == k).nonzero(as_tuple=True)[0]
            n = int(pos.numel())
            if n > int(num_observation_rows[k]):
                raise ValueError(
                    f"image block {k} has {n} surviving rows but only "
                    f"{num_observation_rows[k]} observation rows"
                )
            if n >= 2:
                blocks.append((k, batch_idx * seq_len + pos[:n]))
    return blocks


def expand_generation_stash(stash: Tensor, batch_size: int, batch_dim: int) -> Tensor:
    """Match a prefill stash built at the caller's batch to HF's expanded batch.

    ``generate()`` stashes per-row prefill state (MRoPE positions, 4D masks,
    routing masks) at the input batch B, but beam search and
    ``num_return_sequences`` repeat-interleave the prefill inputs to B * k
    before the forward that consumes the stash.
    """
    stash_batch = int(stash.shape[batch_dim])
    if stash_batch == batch_size:
        return stash
    if stash_batch == 0 or batch_size % stash_batch:
        raise ValueError(
            f"generation stash batch {stash_batch} cannot expand to forward batch {batch_size}"
        )
    return stash.repeat_interleave(batch_size // stash_batch, dim=batch_dim)


def distributed_counted_mean(local_sum: Tensor, local_count: int) -> tuple[Tensor, Tensor]:
    """DDP-correct global mean from a graph-connected local differentiable sum.

    DDP averages gradients across ranks, so each rank scales its local sum by
    ``world_size / global_count``. Counts are detached before all-reduce. With
    no valid rows, the caller's graph-connected zero sum remains an anchor.
    """
    count = torch.tensor(float(local_count), dtype=torch.float64, device=local_sum.device)
    world_size = 1
    if torch.distributed.is_available() and torch.distributed.is_initialized():
        torch.distributed.all_reduce(count)
        world_size = torch.distributed.get_world_size()
    if count.item() == 0.0:
        return local_sum * 0.0, count
    return local_sum * (world_size / count.to(local_sum.dtype)), count


def distributed_weighted_mean(
    local_weighted_sum: Tensor, local_weight_sum: Tensor
) -> tuple[Tensor, Tensor]:
    """DDP-correct global mean normalized by a detached floating weight sum."""
    weight_sum = local_weight_sum.detach().to(device=local_weighted_sum.device, dtype=torch.float64)
    world_size = 1
    if torch.distributed.is_available() and torch.distributed.is_initialized():
        torch.distributed.all_reduce(weight_sum)
        world_size = torch.distributed.get_world_size()
    if weight_sum.item() == 0.0:
        return local_weighted_sum * 0.0, weight_sum
    return (
        local_weighted_sum * (world_size / weight_sum.to(local_weighted_sum.dtype)),
        weight_sum,
    )


def distributed_counted_mean_from_mean(
    local_mean: Tensor, local_count: int
) -> tuple[Tensor, Tensor]:
    """DDP-correct global mean when a local objective already reduced by mean."""
    return distributed_counted_mean(local_mean * local_count, local_count)


def continued_distill_readout_states(
    final_hidden: Tensor,
    captured: dict[int, Tensor],
    final_norm: nn.Module,
    num_layers: int,
    *,
    all_layers: bool,
    exact_readout: bool = False,
) -> tuple[Tensor, ...]:
    """States decoded by the frozen Stage-1 readout during caption training.

    The historical path reuses the backbone's already-normalized final state
    and applies its final norm only to intermediate captures. Exact-readout mode
    instead receives the frozen Stage-1 norm and raw captures for every layer,
    including the final layer, so caption-time supervision reproduces the exact
    Stage-1 readout even when the live LM final norm changes. Final-only
    continuation returns the historical singleton unchanged.
    """
    if not all_layers:
        return (final_hidden,)
    if num_layers <= 0:
        raise ValueError("all-layer continued distillation requires a positive decoder depth")
    stop = num_layers + 1 if exact_readout else num_layers
    missing = [layer for layer in range(1, stop) if layer not in captured]
    if missing:
        raise RuntimeError(
            "all-layer continued distillation did not capture decoder layer(s): "
            + ", ".join(str(layer) for layer in missing)
        )
    if exact_readout:
        return tuple(final_norm(captured[layer]) for layer in range(1, num_layers + 1))
    return tuple(final_norm(captured[layer]) for layer in range(1, num_layers)) + (final_hidden,)


class _CounterfactualGradient(torch.autograd.Function):
    """Identity forward whose backward removes the null-image Jacobian.

    The returned logits are exactly ``real_logits``. On image-bearing rows the
    backward is ``d real_logits - weight * d null_logits``; text-only rows keep
    the ordinary gradient. This is the memory-efficient autograd equivalent of
    ``real + weight * (null.detach() - null)``.
    """

    @staticmethod
    def forward(
        ctx: Any,
        real_logits: Tensor,
        null_logits: Tensor,
        image_bearing: Tensor,
        weight: float,
    ) -> Tensor:
        if real_logits.shape != null_logits.shape:
            raise ValueError(
                "counterfactual logits must have identical shapes, got "
                f"real={tuple(real_logits.shape)}, null={tuple(null_logits.shape)}"
            )
        if image_bearing.shape != real_logits.shape[:-1]:
            raise ValueError(
                "counterfactual image mask must select logit rows, got "
                f"mask={tuple(image_bearing.shape)}, logits={tuple(real_logits.shape)}"
            )
        ctx.save_for_backward(image_bearing)
        ctx.weight = float(weight)
        return real_logits

    @staticmethod
    def backward(ctx: Any, grad_output: Tensor) -> tuple[Tensor, Tensor, None, None]:
        (image_bearing,) = ctx.saved_tensors
        null_grad = -ctx.weight * grad_output * image_bearing.unsqueeze(-1)
        return grad_output, null_grad, None, None


def counterfactual_gradient_logits(
    real_logits: Tensor,
    null_logits: Tensor,
    image_bearing: Tensor,
    weight: float,
) -> Tensor:
    """Keep real-image predictions but cancel image-independent gradients."""
    return _CounterfactualGradient.apply(
        real_logits, null_logits, image_bearing.to(dtype=torch.bool), float(weight)
    )


class _ChunkedLinearCrossEntropySum(torch.autograd.Function):
    """Summed CE of ``hidden @ weight.T`` with chunk-wise gradients formed in forward.

    Same arithmetic as the chunked lm_head + fp32 CE loop: low-precision logit
    and gradient GEMMs, fp32 log-softmax, fp32 weight-gradient accumulation. No
    logits survive a chunk and nothing is recomputed in backward, which only
    scales the stored gradients (Liger-style fused linear cross-entropy).
    """

    @staticmethod
    def forward(
        ctx: Any,
        hidden: Tensor,
        weight: Tensor,
        targets: Tensor,
        chunk_size: int,
        compute_dtype: torch.dtype,
    ) -> Tensor:
        device_type = hidden.device.type
        with torch.autocast(device_type, enabled=False):
            weight_c = weight.detach().to(compute_dtype)
            hidden_c = hidden.detach().to(compute_dtype)
            grad_hidden = torch.empty_like(hidden_c) if ctx.needs_input_grad[0] else None
            grad_weight = (
                torch.zeros(weight.shape, dtype=torch.float32, device=weight.device)
                if ctx.needs_input_grad[1]
                else None
            )
            total = torch.zeros((), dtype=torch.float32, device=hidden.device)
            for start in range(0, hidden_c.shape[0], chunk_size):
                hidden_chunk = hidden_c[start : start + chunk_size]
                target_chunk = targets[start : start + chunk_size]
                logits = (hidden_chunk @ weight_c.t()).float()
                log_norm = torch.logsumexp(logits, dim=-1)
                total += (log_norm - logits.gather(1, target_chunk[:, None]).squeeze(1)).sum()
                # d CE / d logits = softmax - onehot, built in place over the logits.
                logits.sub_(log_norm[:, None]).exp_()
                logits[torch.arange(logits.shape[0], device=logits.device), target_chunk] -= 1.0
                grad_logits = logits.to(compute_dtype)
                del logits
                if grad_hidden is not None:
                    torch.mm(grad_logits, weight_c, out=grad_hidden[start : start + chunk_size])
                if grad_weight is not None:
                    grad_weight += (grad_logits.t() @ hidden_chunk).float()
        ctx.hidden_dtype = hidden.dtype
        ctx.weight_dtype = weight.dtype
        ctx.save_for_backward(
            grad_hidden if grad_hidden is not None else torch.empty(0),
            grad_weight if grad_weight is not None else torch.empty(0),
        )
        return total

    @staticmethod
    def backward(
        ctx: Any, grad_total: Tensor
    ) -> tuple[Tensor | None, Tensor | None, None, None, None]:
        grad_hidden, grad_weight = ctx.saved_tensors
        scale = grad_total.float()
        return (
            (grad_hidden.float() * scale).to(ctx.hidden_dtype) if ctx.needs_input_grad[0] else None,
            (grad_weight * scale).to(ctx.weight_dtype) if ctx.needs_input_grad[1] else None,
            None,
            None,
            None,
        )


def chunked_linear_cross_entropy_sum(
    hidden: Tensor, weight: Tensor, targets: Tensor, chunk_size: int
) -> Tensor:
    """Summed CE over rows of ``hidden`` against a bias-free vocabulary head.

    Under autocast the GEMMs run in the autocast dtype (exactly the dtype the
    lm_head Linear would use); otherwise in the hidden-state dtype.
    """
    device_type = hidden.device.type
    compute_dtype = (
        torch.get_autocast_dtype(device_type)
        if torch.is_autocast_enabled(device_type)
        else hidden.dtype
    )
    return _ChunkedLinearCrossEntropySum.apply(
        hidden, weight, targets, int(chunk_size), compute_dtype
    )


def replace_image_embeddings(
    inputs_embeds: Tensor,
    image_block_ids: Tensor,
    replacement_features: list[Tensor],
) -> Tensor:
    """Replace only spliced image rows, preserving text/dropout inputs exactly."""
    if image_block_ids.shape != inputs_embeds.shape[:2]:
        raise ValueError(
            f"image block ids {tuple(image_block_ids.shape)} do not match "
            f"input embeddings {tuple(inputs_embeds.shape)}"
        )
    replaced = inputs_embeds.clone()
    for block_index, features in enumerate(replacement_features):
        block_mask = image_block_ids.eq(block_index)
        count = int(block_mask.sum())
        if count > int(features.shape[0]):
            raise ValueError(
                f"image block {block_index} has {count} spliced rows but only "
                f"{features.shape[0]} replacement rows"
            )
        if count:
            # Sequence truncation removes only the block tail, so surviving
            # rows always correspond to the replacement feature prefix.
            replaced[block_mask] = features[:count].to(device=replaced.device, dtype=replaced.dtype)
    return replaced


def normalized_interface_mse_sum(
    student: Tensor, target: Tensor, eps: float = 1e-6
) -> tuple[Tensor, int]:
    """Sum per-row MSE normalized by the frozen target's per-row energy."""
    if student.shape != target.shape:
        raise ValueError(
            "K/V interface tensor shape mismatch: "
            f"student={tuple(student.shape)}, teacher={tuple(target.shape)}"
        )
    if student.ndim < 2:
        raise ValueError("K/V interface tensors must have a leading row dimension")
    count = int(student.shape[0])
    if count == 0:
        return student.float().sum() * 0.0, 0
    student_rows = student.float().flatten(1)
    target_rows = target.detach().float().flatten(1)
    target_energy = target_rows.square().mean(dim=1).clamp_min(float(eps))
    return ((student_rows - target_rows).square().mean(dim=1) / target_energy).sum(), count


def normalized_depth_interpolation(
    student_depth: int, teacher_depth: int
) -> list[tuple[int, int, float]]:
    """Map every student layer to teacher depth without semantic layer buckets.

    Layer centers are placed at normalized depths ``(layer + .5) / depth``.
    Equal-depth models map exactly one-to-one; unequal depths linearly
    interpolate neighboring teacher layers.
    """
    if student_depth <= 0 or teacher_depth <= 0:
        raise ValueError("student and teacher depths must be positive")
    result = []
    for layer in range(student_depth):
        coordinate = (layer + 0.5) * teacher_depth / student_depth - 0.5
        coordinate = min(float(teacher_depth - 1), max(0.0, coordinate))
        lower = int(coordinate)
        upper = min(lower + 1, teacher_depth - 1)
        result.append((lower, upper, coordinate - lower))
    return result


def uniform_attention_routing_huber(
    student_margins: list[Tensor],
    teacher_margins: list[Tensor],
    valid: Tensor,
    delta: float,
) -> tuple[Tensor, int, list[Tensor], list[Tensor]]:
    """Apply one equally weighted routing objective to every student layer."""
    if not student_margins or not teacher_margins:
        raise ValueError("routing distillation requires non-empty layer margins")
    if delta <= 0:
        raise ValueError("routing Huber delta must be positive")
    layer_sums = []
    targets = []
    for student, (lower, upper, alpha) in zip(
        student_margins,
        normalized_depth_interpolation(len(student_margins), len(teacher_margins)),
        strict=True,
    ):
        target = teacher_margins[lower].lerp(teacher_margins[upper], alpha)
        if student.shape != target.shape or student.shape != valid.shape:
            raise ValueError("routing margin and validity shapes must match")
        if not bool((torch.isfinite(student) & torch.isfinite(target))[valid].all()):
            raise FloatingPointError("non-finite attention-routing margin")
        layer_sums.append(
            nn.functional.huber_loss(
                student[valid],
                target[valid],
                delta=delta,
                reduction="sum",
            )
        )
        targets.append(target)
    count = int(valid.sum().item()) * len(student_margins)
    return sum(layer_sums), count, layer_sums, targets  # pyright: ignore[reportReturnType]  # sum of a non-empty list[Tensor] is a Tensor


def uniform_attention_distribution_kl(
    student_log_probs: list[Tensor],
    teacher_log_probs: list[Tensor],
    valid: Tensor,
) -> tuple[Tensor, int, list[Tensor]]:
    """Match every head's conditional choice among image keys at every layer."""
    if not student_log_probs or not teacher_log_probs:
        raise ValueError("attention-distribution distillation requires non-empty layers")
    layer_sums = []
    for student, (lower, upper, alpha) in zip(
        student_log_probs,
        normalized_depth_interpolation(len(student_log_probs), len(teacher_log_probs)),
        strict=True,
    ):
        lower_probability = teacher_log_probs[lower].exp()
        target_probability = lower_probability.lerp(teacher_log_probs[upper].exp(), alpha)
        target_probability = target_probability / target_probability.sum(
            dim=-1, keepdim=True
        ).clamp_min(torch.finfo(target_probability.dtype).tiny)
        if (
            student.shape != target_probability.shape
            or student.shape[:1] + student.shape[2:3] != valid.shape
        ):
            raise ValueError(
                "attention-distribution tensors and validity mask have incompatible shapes"
            )
        per_head = nn.functional.kl_div(
            student.float(), target_probability.float(), reduction="none"
        ).sum(dim=-1)
        per_query = per_head.mean(dim=1)
        if not bool(torch.isfinite(per_query[valid]).all()):
            raise FloatingPointError("non-finite conditional image-attention KL")
        layer_sums.append(per_query[valid].sum())
    count = int(valid.sum().item()) * len(student_log_probs)
    return sum(layer_sums), count, layer_sums  # pyright: ignore[reportReturnType]  # sum of a non-empty list[Tensor] is a Tensor


def uniform_attention_message_loss(
    student_messages: list[Tensor],
    teacher_messages: list[Tensor],
    valid: Tensor,
    amplitude_weight: float,
    delta: float,
    amplitude_eps: float,
    cosine_eps: float,
    vector_weight: float = 0.0,
) -> tuple[Tensor, int, list[Tensor], list[Tensor], list[Tensor], list[Tensor]]:
    """Match every layer's image-only text-residual message with one rule.

    A bounded cosine term matches semantic direction. Huber on the log RMS
    ratio matches amplitude without a ``1 / teacher_rms`` gradient, so layers
    with tiny teacher messages cannot dominate the depth-independent objective.
    """
    if not student_messages or not teacher_messages:
        raise ValueError("attention-message distillation requires non-empty layer messages")
    if amplitude_weight < 0 or delta <= 0 or amplitude_eps <= 0 or cosine_eps <= 0:
        raise ValueError("attention-message weights, deltas, and epsilons are invalid")
    layer_sums = []
    direction_sums = []
    amplitude_sums = []
    targets = []
    for student, (lower, upper, alpha) in zip(
        student_messages,
        normalized_depth_interpolation(len(student_messages), len(teacher_messages)),
        strict=True,
    ):
        target = teacher_messages[lower].lerp(teacher_messages[upper], alpha).detach()
        if student.shape != target.shape or student.shape[:2] != valid.shape:
            raise ValueError("attention-message tensors and validity mask have incompatible shapes")
        student_rows = student[valid].float()
        target_rows = target[valid].float()
        if not bool((torch.isfinite(student_rows) & torch.isfinite(target_rows)).all()):
            raise FloatingPointError("non-finite image-only attention message")
        direction = 1.0 - nn.functional.cosine_similarity(
            student_rows, target_rows, dim=-1, eps=cosine_eps
        )
        # ``sqrt(mean(x**2))`` has an undefined derivative at an exactly-zero
        # attention message and PyTorch returns NaN there.  vector_norm uses
        # the finite zero subgradient while computing the identical RMS value.
        rms_denominator = student_rows.shape[-1] ** 0.5
        student_rms = torch.linalg.vector_norm(student_rows, dim=-1) / rms_denominator
        target_rms = torch.linalg.vector_norm(target_rows, dim=-1) / rms_denominator
        log_amplitude_error = (student_rms + amplitude_eps).log() - (
            target_rms + amplitude_eps
        ).log()
        amplitude = nn.functional.huber_loss(
            log_amplitude_error,
            torch.zeros_like(log_amplitude_error),
            delta=delta,
            reduction="none",
        )
        target_scale = (target_rms + amplitude_eps).unsqueeze(-1)
        relative_vector_error = (student_rows - target_rows) / target_scale
        vector = nn.functional.huber_loss(
            relative_vector_error,
            torch.zeros_like(relative_vector_error),
            delta=delta,
            reduction="none",
        ).mean(dim=-1)
        direction_sums.append(direction.sum())
        amplitude_sums.append(amplitude.sum())
        layer_sums.append(
            direction.sum() + amplitude_weight * amplitude.sum() + vector_weight * vector.sum()
        )
        targets.append(target)
    count = int(valid.sum().item()) * len(student_messages)
    return (
        sum(layer_sums),  # pyright: ignore[reportReturnType]  # sum of a non-empty list[Tensor] is a Tensor
        count,
        layer_sums,
        targets,
        direction_sums,
        amplitude_sums,
    )


def uniform_attention_content_message_loss(
    student_real_messages: list[Tensor],
    student_null_messages: list[Tensor],
    teacher_real_messages: list[Tensor],
    teacher_null_messages: list[Tensor],
    valid: Tensor,
    amplitude_weight: float,
    delta: float,
    amplitude_eps: float,
    cosine_eps: float,
    center_across_batch: bool = False,
    vector_weight: float = 0.0,
    target_scale: float = 1.0,
) -> tuple[Tensor, int, list[Tensor], list[Tensor], list[Tensor], list[Tensor]]:
    """Match real-minus-null visual messages uniformly across decoder depth."""
    if target_scale <= 0:
        raise ValueError("content-message target scale must be positive")
    if len(student_real_messages) != len(student_null_messages):
        raise ValueError("student real/null attention-message depths differ")
    if len(teacher_real_messages) != len(teacher_null_messages):
        raise ValueError("teacher real/null attention-message depths differ")
    student_deltas = [
        real - null for real, null in zip(student_real_messages, student_null_messages, strict=True)
    ]
    teacher_deltas = [
        (real - null) * target_scale
        for real, null in zip(teacher_real_messages, teacher_null_messages, strict=True)
    ]
    if center_across_batch:
        student_deltas, centered_valid = center_attention_messages(student_deltas, valid)
        teacher_deltas, teacher_valid = center_attention_messages(teacher_deltas, valid)
        if not torch.equal(centered_valid, teacher_valid):
            raise RuntimeError("student/teacher centered message validity differs")
        valid = centered_valid
    return uniform_attention_message_loss(
        student_deltas,
        teacher_deltas,
        valid,
        amplitude_weight,
        delta,
        amplitude_eps,
        cosine_eps,
        vector_weight,
    )


def uniform_attention_null_correction_loss(
    corrections: list[Tensor],
    content_targets: list[Tensor],
    valid: Tensor,
    delta: float,
    amplitude_eps: float,
) -> tuple[Tensor, int, list[Tensor], list[Tensor], list[Tensor]]:
    """Penalize correction drift on gray messages in target-message units."""
    if not corrections or len(corrections) != len(content_targets):
        raise ValueError("null correction and content-target depths must match")
    if delta <= 0 or amplitude_eps <= 0:
        raise ValueError("null correction delta and epsilon must be positive")
    layer_sums = []
    correction_rms_sums = []
    relative_norm_sums = []
    for correction, target in zip(corrections, content_targets, strict=True):
        if correction.shape != target.shape or correction.shape[:2] != valid.shape:
            raise ValueError("null correction, content target, and validity mask shapes differ")
        correction_rows = correction[valid].float()
        target_rows = target[valid].float()
        denominator = target_rows.shape[-1] ** 0.5
        correction_rms = torch.linalg.vector_norm(correction_rows, dim=-1) / denominator
        target_rms = torch.linalg.vector_norm(target_rows, dim=-1) / denominator
        relative_vector = correction_rows / (target_rms + amplitude_eps).unsqueeze(-1)
        loss = nn.functional.huber_loss(
            relative_vector,
            torch.zeros_like(relative_vector),
            delta=delta,
            reduction="none",
        ).mean(dim=-1)
        layer_sums.append(loss.sum())
        correction_rms_sums.append(correction_rms.detach().sum())
        relative_norm_sums.append(
            (
                torch.linalg.vector_norm(correction_rows, dim=-1)
                / torch.linalg.vector_norm(target_rows, dim=-1).clamp_min(amplitude_eps)
            )
            .detach()
            .sum()
        )
    count = int(valid.sum().item()) * len(corrections)
    return (
        sum(layer_sums),  # pyright: ignore[reportReturnType]  # sum of a non-empty list[Tensor] is a Tensor
        count,
        layer_sums,
        correction_rms_sums,
        relative_norm_sums,
    )


def center_attention_messages(messages: list[Tensor], valid: Tensor) -> tuple[list[Tensor], Tensor]:
    """Subtract each query ordinal's image-batch mean from layer messages."""
    if not messages or valid.ndim != 2:
        raise ValueError("message centering requires layers and a 2D validity mask")
    counts = valid.sum(dim=0)
    centered_valid = valid & counts.ge(2).unsqueeze(0)
    denominator = counts.clamp_min(1).to(messages[0].dtype).reshape(1, -1, 1)
    mask = valid.unsqueeze(-1)
    centered = []
    for message in messages:
        if message.shape[:2] != valid.shape:
            raise ValueError("message tensor and centering mask have incompatible shapes")
        mean = (message * mask).sum(dim=0, keepdim=True) / denominator
        centered.append(message - mean)
    return centered, centered_valid


def chunked_teacher_student_kl(
    student_hidden: Tensor,
    teacher_hidden: Tensor,
    student_head: nn.Module,
    teacher_head: nn.Module,
    *,
    chunk_size: int = 256,
) -> Tensor:
    """Sum tokenwise KL(teacher || student) without materializing all logits."""
    if student_hidden.shape != teacher_hidden.shape or student_hidden.ndim != 2:
        raise ValueError("teacher/student logit distillation hidden states must be matching 2D")
    if student_hidden.shape[0] == 0 or chunk_size <= 0:
        raise ValueError("logit distillation requires rows and a positive chunk size")
    loss_sum = student_hidden.reshape(-1)[:1].float().sum() * 0.0
    for start in range(0, student_hidden.shape[0], chunk_size):
        stop = min(start + chunk_size, student_hidden.shape[0])
        student_logp = student_head(student_hidden[start:stop]).float().log_softmax(dim=-1)
        with torch.no_grad():
            teacher_logp = teacher_head(teacher_hidden[start:stop]).float().log_softmax(dim=-1)
        if student_logp.shape != teacher_logp.shape:
            raise ValueError("teacher/student vocabulary logits differ in shape")
        token_kl = (teacher_logp.exp() * (teacher_logp - student_logp)).sum(dim=-1)
        if not bool(torch.isfinite(token_kl).all()):
            raise FloatingPointError("non-finite teacher/student token KL")
        loss_sum = loss_sum + token_kl.sum()
    return loss_sum


def chunked_visual_weighted_teacher_kl(
    student_real_hidden: Tensor,
    teacher_real_hidden: Tensor,
    teacher_null_hidden: Tensor,
    student_head: nn.Module,
    teacher_head: nn.Module,
    *,
    chunk_size: int = 64,
) -> tuple[Tensor, dict[str, Tensor]]:
    """Match teacher logits where the teacher is sensitive to the image.

    The per-token weight is KL(teacher real || teacher null). Normalizing the
    weights to unit mean keeps the objective on the same scale as an ordinary
    tokenwise teacher KL while preventing language-only caption positions from
    dominating it.
    """
    shapes = {
        tuple(value.shape)
        for value in (student_real_hidden, teacher_real_hidden, teacher_null_hidden)
    }
    if len(shapes) != 1 or student_real_hidden.ndim != 2:
        raise ValueError("visual-weighted KL hidden states must be matching 2D tensors")
    rows = student_real_hidden.shape[0]
    if rows == 0 or chunk_size <= 0:
        raise ValueError("visual-weighted KL requires rows and a positive chunk size")
    anchor = student_real_hidden.reshape(-1)[:1].float().sum() * 0.0
    weighted_numerator = anchor
    sensitivity_sum = anchor.detach()
    unweighted_kl_sum = anchor.detach()
    for start in range(0, rows, chunk_size):
        stop = min(start + chunk_size, rows)
        student_logp = student_head(student_real_hidden[start:stop]).float().log_softmax(dim=-1)
        with torch.no_grad():
            teacher_real_logp = (
                teacher_head(teacher_real_hidden[start:stop]).float().log_softmax(dim=-1)
            )
            teacher_null_logp = (
                teacher_head(teacher_null_hidden[start:stop]).float().log_softmax(dim=-1)
            )
            teacher_probability = teacher_real_logp.exp()
            sensitivity = (
                (teacher_probability * (teacher_real_logp - teacher_null_logp))
                .sum(dim=-1)
                .clamp_min(0.0)
            )
        if student_logp.shape != teacher_real_logp.shape:
            raise ValueError("teacher/student vocabulary logits differ in shape")
        token_kl = (teacher_probability * (teacher_real_logp - student_logp)).sum(dim=-1)
        if not bool(torch.isfinite(sensitivity).all() and torch.isfinite(token_kl).all()):
            raise FloatingPointError("non-finite visual-weighted teacher KL")
        weighted_numerator = weighted_numerator + (sensitivity * token_kl).sum()
        sensitivity_sum = sensitivity_sum + sensitivity.sum()
        unweighted_kl_sum = unweighted_kl_sum + token_kl.detach().sum()
    # Multiplying the sensitivity-weighted mean by the row count gives a sum
    # whose counted mean has stable scale regardless of teacher sensitivity.
    loss_sum = weighted_numerator * rows / sensitivity_sum.clamp_min(1e-12)
    if not bool(torch.isfinite(loss_sum).all()):
        raise FloatingPointError("non-finite visual-weighted teacher KL loss")
    return loss_sum, {
        "loss_sum": loss_sum,
        "sensitivity_sum": sensitivity_sum,
        "unweighted_kl_sum": unweighted_kl_sum,
    }


def chunked_visual_intervention_teacher_kl(
    student_real_hidden: Tensor,
    student_null_hidden: Tensor,
    teacher_real_hidden: Tensor,
    teacher_null_hidden: Tensor,
    student_head: nn.Module,
    teacher_head: nn.Module,
    *,
    chunk_size: int = 64,
) -> tuple[Tensor, dict[str, Tensor]]:
    """Match teacher distributions under both real and null-image interventions."""
    shapes = {
        tuple(value.shape)
        for value in (
            student_real_hidden,
            student_null_hidden,
            teacher_real_hidden,
            teacher_null_hidden,
        )
    }
    if len(shapes) != 1 or student_real_hidden.ndim != 2:
        raise ValueError("visual-intervention KL hidden states must be matching 2D tensors")
    rows = student_real_hidden.shape[0]
    if rows == 0 or chunk_size <= 0:
        raise ValueError("visual-intervention KL requires rows and a positive chunk size")
    anchor = student_real_hidden.reshape(-1)[:1].float().sum() * 0.0
    weighted_numerator = anchor
    sensitivity_sum = anchor.detach()
    real_kl_sum = anchor.detach()
    null_kl_sum = anchor.detach()
    for start in range(0, rows, chunk_size):
        stop = min(start + chunk_size, rows)
        student_real_logp = (
            student_head(student_real_hidden[start:stop]).float().log_softmax(dim=-1)
        )
        student_null_logp = (
            student_head(student_null_hidden[start:stop]).float().log_softmax(dim=-1)
        )
        with torch.no_grad():
            teacher_real_logp = (
                teacher_head(teacher_real_hidden[start:stop]).float().log_softmax(dim=-1)
            )
            teacher_null_logp = (
                teacher_head(teacher_null_hidden[start:stop]).float().log_softmax(dim=-1)
            )
            teacher_real_probability = teacher_real_logp.exp()
            teacher_null_probability = teacher_null_logp.exp()
            sensitivity = (
                (teacher_real_probability * (teacher_real_logp - teacher_null_logp))
                .sum(dim=-1)
                .clamp_min(0.0)
            )
        if (
            student_real_logp.shape != teacher_real_logp.shape
            or student_null_logp.shape != teacher_null_logp.shape
        ):
            raise ValueError("teacher/student intervention vocabulary logits differ in shape")
        real_kl = (teacher_real_probability * (teacher_real_logp - student_real_logp)).sum(dim=-1)
        null_kl = (teacher_null_probability * (teacher_null_logp - student_null_logp)).sum(dim=-1)
        if not bool(
            torch.isfinite(sensitivity).all()
            and torch.isfinite(real_kl).all()
            and torch.isfinite(null_kl).all()
        ):
            raise FloatingPointError("non-finite visual-intervention teacher KL")
        weighted_numerator = weighted_numerator + (sensitivity * 0.5 * (real_kl + null_kl)).sum()
        sensitivity_sum = sensitivity_sum + sensitivity.sum()
        real_kl_sum = real_kl_sum + real_kl.detach().sum()
        null_kl_sum = null_kl_sum + null_kl.detach().sum()
    loss_sum = weighted_numerator * rows / sensitivity_sum.clamp_min(1e-12)
    if not bool(torch.isfinite(loss_sum).all()):
        raise FloatingPointError("non-finite visual-intervention teacher KL loss")
    return loss_sum, {
        "loss_sum": loss_sum,
        "sensitivity_sum": sensitivity_sum,
        "real_kl_sum": real_kl_sum,
        "null_kl_sum": null_kl_sum,
    }


def chunked_visual_evidence_loss(
    student_real_hidden: Tensor,
    student_null_hidden: Tensor,
    teacher_real_hidden: Tensor,
    teacher_null_hidden: Tensor,
    student_head: nn.Module,
    teacher_head: nn.Module,
    *,
    target_token_ids: LongTensor | None = None,
    chunk_size: int = 64,
    checkpoint_chunks: bool = False,
) -> tuple[Tensor, dict[str, Tensor]]:
    """Match only the vocabulary evidence caused by the image.

    Subtracting each model's null-image log probabilities removes the caption
    prefix language prior. Teacher-mixture weighting keeps the comparison on
    vocabulary directions that affect the successful teacher's distribution,
    without a correct-vs-shuffled training negative.
    """
    shapes = {
        tuple(value.shape)
        for value in (
            student_real_hidden,
            student_null_hidden,
            teacher_real_hidden,
            teacher_null_hidden,
        )
    }
    if len(shapes) != 1 or student_real_hidden.ndim != 2:
        raise ValueError("visual-evidence hidden states must be matching 2D tensors")
    if student_real_hidden.shape[0] == 0 or chunk_size <= 0:
        raise ValueError("visual-evidence distillation requires rows and a positive chunk size")
    if target_token_ids is not None and target_token_ids.shape != student_real_hidden.shape[:1]:
        raise ValueError("visual-evidence target IDs must have one entry per hidden-state row")
    anchor = student_real_hidden.reshape(-1)[:1].float().sum() * 0.0
    result = {
        "loss_sum": anchor,
        "teacher_effect_sum": anchor.detach(),
        "student_effect_sum": anchor.detach(),
        "cosine_sum": anchor.detach(),
        "norm_ratio_sum": anchor.detach(),
        "relative_error_sum": anchor.detach(),
        "target_loss_sum": anchor,
        "teacher_target_delta_sum": anchor.detach(),
        "student_target_delta_sum": anchor.detach(),
    }
    if checkpoint_chunks:
        if target_token_ids is not None:
            raise ValueError(
                "checkpointed visual-evidence chunks do not support the separate target loss"
            )
        # Full-vocabulary log-probabilities dominate activation memory. Keep one
        # scalar per chunk and recompute its student projection during backward;
        # the same call returns detached diagnostics without retaining their
        # vocabulary tensors, preserving the direct centered-shift MSE exactly.
        for start in range(0, student_real_hidden.shape[0], chunk_size):
            stop = min(start + chunk_size, student_real_hidden.shape[0])
            student_null_chunk = student_null_hidden[start:stop]
            teacher_real_chunk = teacher_real_hidden[start:stop]
            teacher_null_chunk = teacher_null_hidden[start:stop]

            def checkpointed_chunk(
                real: Tensor,
                student_null: Tensor = student_null_chunk,
                teacher_real: Tensor = teacher_real_chunk,
                teacher_null: Tensor = teacher_null_chunk,
            ) -> tuple[Tensor, ...]:
                loss, metrics = chunked_visual_evidence_loss(
                    real,
                    student_null,
                    teacher_real,
                    teacher_null,
                    student_head,
                    teacher_head,
                    chunk_size=real.shape[0],
                )
                return (
                    loss,
                    metrics["teacher_effect_sum"],
                    metrics["student_effect_sum"],
                    metrics["cosine_sum"],
                    metrics["norm_ratio_sum"],
                    metrics["relative_error_sum"],
                )

            chunk_outputs = activation_checkpoint(
                checkpointed_chunk,
                student_real_hidden[start:stop],
                use_reentrant=False,
            )
            chunk_loss, *chunk_metrics = chunk_outputs
            result["loss_sum"] = result["loss_sum"] + chunk_loss
            for key, value in zip(
                (
                    "teacher_effect_sum",
                    "student_effect_sum",
                    "cosine_sum",
                    "norm_ratio_sum",
                    "relative_error_sum",
                ),
                chunk_metrics,
                strict=True,
            ):
                result[key] = result[key] + value
        if not bool(torch.isfinite(result["loss_sum"]).all()):
            raise FloatingPointError("non-finite checkpointed visual-evidence loss")
        return result["loss_sum"], result

    for start in range(0, student_real_hidden.shape[0], chunk_size):
        stop = min(start + chunk_size, student_real_hidden.shape[0])
        student_real = student_head(student_real_hidden[start:stop]).float().log_softmax(dim=-1)
        with torch.no_grad():
            student_null = student_head(student_null_hidden[start:stop]).float().log_softmax(dim=-1)
            teacher_real = teacher_head(teacher_real_hidden[start:stop]).float().log_softmax(dim=-1)
            teacher_null = teacher_head(teacher_null_hidden[start:stop]).float().log_softmax(dim=-1)
            teacher_probability = teacher_real.exp()
            weight = 0.5 * (teacher_probability + teacher_null.exp())
            teacher_evidence = teacher_real - teacher_null
            teacher_evidence = teacher_evidence - (
                (weight * teacher_evidence).sum(-1, keepdim=True)
                / weight.sum(-1, keepdim=True).clamp_min(1e-12)
            )
        student_evidence = student_real - student_null
        if target_token_ids is not None:
            target = target_token_ids[start:stop, None]
            teacher_target_delta = (teacher_real - teacher_null).gather(1, target).squeeze(1)
            student_target_delta = (student_real - student_null).gather(1, target).squeeze(1)
            result["target_loss_sum"] = (
                result["target_loss_sum"]
                + (student_target_delta - teacher_target_delta).square().sum()
            )
            result["teacher_target_delta_sum"] = (
                result["teacher_target_delta_sum"] + teacher_target_delta.sum()
            )
            result["student_target_delta_sum"] = (
                result["student_target_delta_sum"] + student_target_delta.detach().sum()
            )
        student_evidence = student_evidence - (
            (weight * student_evidence).sum(-1, keepdim=True)
            / weight.sum(-1, keepdim=True).clamp_min(1e-12)
        )
        error_sq = (weight * (student_evidence - teacher_evidence).square()).sum(-1)
        teacher_norm = (weight * teacher_evidence.square()).sum(-1).sqrt()
        student_norm = (weight * student_evidence.square()).sum(-1).sqrt()
        dot = (weight * student_evidence * teacher_evidence).sum(-1)
        cosine = dot / (student_norm * teacher_norm).clamp_min(1e-12)
        relative_error = error_sq.sqrt() / teacher_norm.clamp_min(1e-12)
        result["loss_sum"] = result["loss_sum"] + error_sq.sum()
        result["teacher_effect_sum"] = (
            result["teacher_effect_sum"]
            + (teacher_probability * (teacher_real - teacher_null)).sum(-1).sum()
        )
        result["student_effect_sum"] = (
            result["student_effect_sum"]
            + (student_real.detach().exp() * (student_real.detach() - student_null)).sum(-1).sum()
        )
        result["cosine_sum"] = result["cosine_sum"] + cosine.detach().sum()
        result["norm_ratio_sum"] = (
            result["norm_ratio_sum"] + (student_norm.detach() / teacher_norm.clamp_min(1e-12)).sum()
        )
        result["relative_error_sum"] = result["relative_error_sum"] + relative_error.detach().sum()
    if not bool(torch.isfinite(result["loss_sum"]).all()):
        raise FloatingPointError("non-finite visual-evidence distillation loss")
    return result["loss_sum"], result


def caption_routing_query_indices(
    labels: Tensor,
    image_block_ids: Tensor,
    *,
    ignore_index: int,
    max_queries_per_sample: int,
) -> tuple[Tensor, Tensor]:
    """Uniformly select text queries whose next token is supervised."""
    if labels.shape != image_block_ids.shape or labels.ndim != 2:
        raise ValueError("routing labels and image block IDs must be matching 2D tensors")
    predicts_supervised = nn.functional.pad(labels, (0, 1), value=ignore_index)[..., 1:].ne(
        ignore_index
    )
    has_image = image_block_ids.ge(0).any(dim=1, keepdim=True)
    candidates = predicts_supervised & image_block_ids.lt(0) & has_image
    selected: list[Tensor] = []
    for row in candidates:
        positions = row.nonzero(as_tuple=True)[0]
        if max_queries_per_sample > 0 and positions.numel() > max_queries_per_sample:
            offsets = (
                torch.linspace(
                    0,
                    positions.numel() - 1,
                    max_queries_per_sample,
                    device=positions.device,
                )
                .round()
                .long()
            )
            positions = positions[offsets]
        selected.append(positions)
    width = max((int(row.numel()) for row in selected), default=0)
    indices = labels.new_zeros((labels.shape[0], width))
    valid = torch.zeros((labels.shape[0], width), dtype=torch.bool, device=labels.device)
    for batch_index, positions in enumerate(selected):
        count = int(positions.numel())
        if count:
            indices[batch_index, :count] = positions
            valid[batch_index, :count] = True
    return indices, valid


def align_caption_effect_states(
    student_real_hidden: Tensor,
    student_null_hidden: Tensor,
    student_labels: LongTensor,
    teacher_real_hidden: Tensor,
    teacher_null_hidden: Tensor,
    teacher_labels: LongTensor,
    image_bearing_rows: Tensor,
    *,
    ignore_index: int,
) -> tuple[Tensor, Tensor, Tensor, Tensor, Tensor]:
    """Align next-token states by caption ordinal despite different image lengths."""
    if student_real_hidden.shape != student_null_hidden.shape:
        raise ValueError("student real/null visual-effect hidden geometries differ")
    if teacher_real_hidden.shape != teacher_null_hidden.shape:
        raise ValueError("teacher real/null visual-effect hidden geometries differ")
    if student_real_hidden.ndim != 3 or teacher_real_hidden.ndim != 3:
        raise ValueError("visual-effect hidden states must be 3D batch sequences")
    if student_labels.shape != student_real_hidden.shape[:2]:
        raise ValueError("student visual-effect labels do not match hidden geometry")
    if teacher_labels.shape != teacher_real_hidden.shape[:2]:
        raise ValueError("teacher visual-effect labels do not match hidden geometry")
    if (
        student_real_hidden.shape[0] != teacher_real_hidden.shape[0]
        or image_bearing_rows.shape != student_real_hidden.shape[:1]
    ):
        raise ValueError("visual-effect student/teacher batch geometry differs")

    student_targets = nn.functional.pad(student_labels, (0, 1), value=ignore_index)[..., 1:]
    teacher_targets = nn.functional.pad(teacher_labels, (0, 1), value=ignore_index)[..., 1:]
    aligned: tuple[list[Tensor], list[Tensor], list[Tensor], list[Tensor], list[Tensor]] = (
        [],
        [],
        [],
        [],
        [],
    )
    for row in image_bearing_rows.nonzero(as_tuple=True)[0].tolist():
        student_positions = student_targets[row].ne(ignore_index).nonzero(as_tuple=True)[0]
        teacher_positions = teacher_targets[row].ne(ignore_index).nonzero(as_tuple=True)[0]
        count = min(int(student_positions.numel()), int(teacher_positions.numel()))
        if count == 0:
            continue
        student_positions = student_positions[:count]
        teacher_positions = teacher_positions[:count]
        row_student_targets = student_targets[row, student_positions]
        row_teacher_targets = teacher_targets[row, teacher_positions]
        if not torch.equal(row_student_targets, row_teacher_targets):
            raise ValueError(
                f"visual-effect teacher/student caption token IDs differ in batch row {row}"
            )
        aligned[0].append(student_real_hidden[row, student_positions])
        aligned[1].append(student_null_hidden[row, student_positions])
        aligned[2].append(teacher_real_hidden[row, teacher_positions])
        aligned[3].append(teacher_null_hidden[row, teacher_positions])
        aligned[4].append(row_student_targets)
    if not aligned[0]:
        empty_student = student_real_hidden.new_zeros((0, student_real_hidden.shape[-1]))
        empty_teacher = teacher_real_hidden.new_zeros((0, teacher_real_hidden.shape[-1]))
        return (
            empty_student,
            empty_student,
            empty_teacher,
            empty_teacher,
            student_labels.new_zeros((0,)),
        )
    student_real, student_null, teacher_real, teacher_null, targets = (
        torch.cat(values, dim=0) for values in aligned
    )
    return student_real, student_null, teacher_real, teacher_null, targets


def align_caption_credit_states(
    student_hidden: Tensor,
    student_labels: LongTensor,
    teacher_real_hidden: Tensor,
    teacher_shuffled_hidden: Tensor,
    teacher_labels: LongTensor,
    image_bearing_rows: Tensor,
    *,
    ignore_index: int,
) -> tuple[Tensor, Tensor, Tensor, Tensor]:
    """Align student and teacher gold-token states by caption ordinal."""
    if teacher_real_hidden.shape != teacher_shuffled_hidden.shape:
        raise ValueError("visual-credit teacher real/shuffled geometries differ")
    if student_hidden.ndim != 3 or teacher_real_hidden.ndim != 3:
        raise ValueError("visual-credit hidden states must be 3D batch sequences")
    if student_labels.shape != student_hidden.shape[:2]:
        raise ValueError("visual-credit student labels do not match hidden geometry")
    if teacher_labels.shape != teacher_real_hidden.shape[:2]:
        raise ValueError("visual-credit teacher labels do not match hidden geometry")
    if (
        student_hidden.shape[0] != teacher_real_hidden.shape[0]
        or image_bearing_rows.shape != student_hidden.shape[:1]
    ):
        raise ValueError("visual-credit student/teacher batch geometry differs")

    student_targets = nn.functional.pad(student_labels, (0, 1), value=ignore_index)[..., 1:]
    teacher_targets = nn.functional.pad(teacher_labels, (0, 1), value=ignore_index)[..., 1:]
    aligned: tuple[list[Tensor], list[Tensor], list[Tensor], list[Tensor]] = ([], [], [], [])
    for row in image_bearing_rows.nonzero(as_tuple=True)[0].tolist():
        student_positions = student_targets[row].ne(ignore_index).nonzero(as_tuple=True)[0]
        teacher_positions = teacher_targets[row].ne(ignore_index).nonzero(as_tuple=True)[0]
        if int(student_positions.numel()) != int(teacher_positions.numel()):
            raise ValueError(
                "visual-credit teacher/student supervised-token counts differ in "
                f"batch row {row}: {student_positions.numel()} != {teacher_positions.numel()}"
            )
        if not int(student_positions.numel()):
            continue
        row_student_targets = student_targets[row, student_positions]
        row_teacher_targets = teacher_targets[row, teacher_positions]
        if not torch.equal(row_student_targets, row_teacher_targets):
            raise ValueError(
                f"visual-credit teacher/student caption token IDs differ in batch row {row}"
            )
        aligned[0].append(student_hidden[row, student_positions])
        aligned[1].append(teacher_real_hidden[row, teacher_positions])
        aligned[2].append(teacher_shuffled_hidden[row, teacher_positions])
        aligned[3].append(row_student_targets)
    if not aligned[0]:
        return (
            student_hidden.new_zeros((0, student_hidden.shape[-1])),
            teacher_real_hidden.new_zeros((0, teacher_real_hidden.shape[-1])),
            teacher_real_hidden.new_zeros((0, teacher_real_hidden.shape[-1])),
            student_labels.new_zeros((0,)),
        )
    student_states, teacher_real, teacher_shuffled, targets = (
        torch.cat(values, dim=0) for values in aligned
    )
    return student_states, teacher_real, teacher_shuffled, targets


def shape_matched_cyclic_raw_patches(
    raw_images: list[Tensor], raw_positions: list[Tensor]
) -> list[Tensor]:
    """Resize each cyclic-next donor into the recipient's exact raw-patch grid."""
    if len(raw_images) != len(raw_positions) or len(raw_images) < 2:
        raise ValueError("visual-credit CE requires at least two matched raw images")

    def grid_shape(patches: Tensor, positions: Tensor) -> tuple[int, int, int]:
        if patches.ndim != 2 or positions.shape != (patches.shape[0], 2):
            raise ValueError("visual-credit raw patches/XY coordinates have invalid shapes")
        patch_pixels = int(patches.shape[1]) // 3
        patch_edge = int(patch_pixels**0.5)
        if patch_edge * patch_edge * 3 != int(patches.shape[1]):
            raise ValueError("visual-credit raw patch width is not square RGB")
        height = int(positions[:, 1].max().item()) + 1
        width = int(positions[:, 0].max().item()) + 1
        if height * width != int(patches.shape[0]):
            raise ValueError("visual-credit requires a dense raw-patch grid")
        ys, xs = torch.meshgrid(
            torch.arange(height, device=positions.device),
            torch.arange(width, device=positions.device),
            indexing="ij",
        )
        expected = torch.stack((xs, ys), dim=-1).reshape(-1, 2).to(positions)
        if not torch.equal(positions, expected):
            raise ValueError("visual-credit raw patches must be XY row-major")
        return height, width, patch_edge

    geometries = [
        grid_shape(image, positions)
        for image, positions in zip(raw_images, raw_positions, strict=True)
    ]
    shuffled: list[Tensor] = []
    for recipient_index, (target_h, target_w, target_edge) in enumerate(geometries):
        donor_index = (recipient_index + 1) % len(raw_images)
        donor = raw_images[donor_index]
        donor_h, donor_w, donor_edge = geometries[donor_index]
        if donor_edge != target_edge:
            raise ValueError("visual-credit donor/recipient raw patch sizes differ")
        donor_canvas = (
            donor.reshape(donor_h, donor_w, donor_edge, donor_edge, 3)
            .permute(4, 0, 2, 1, 3)
            .reshape(1, 3, donor_h * donor_edge, donor_w * donor_edge)
            .float()
        )
        resized = nn.functional.interpolate(
            donor_canvas,
            size=(target_h * target_edge, target_w * target_edge),
            mode="bicubic",
            align_corners=False,
            antialias=True,
        )[0]
        repatched = (
            resized.reshape(3, target_h, target_edge, target_w, target_edge)
            .permute(1, 3, 2, 4, 0)
            .reshape(target_h * target_w, -1)
            .to(donor)
        )
        shuffled.append(repatched)
    return shuffled


def caption_pairwise_scores(
    hidden: Tensor, labels: Tensor, head: nn.Module, chunk_size: int, ignore_index: int
) -> Tensor:
    """One mean gold-token logp per caption, including its supervised EOS."""
    targets = nn.functional.pad(labels, (0, 1), value=ignore_index)[:, 1:]
    valid = targets.ne(ignore_index)
    counts = valid.sum(dim=1)
    if bool(counts.eq(0).any()):
        raise ValueError("pairwise captions must each contain supervised tokens")
    row_ids = torch.arange(labels.shape[0], device=hidden.device)[:, None].expand_as(labels)[valid]
    states, gold = hidden[valid], targets[valid]

    def token_logp(h: Tensor, t: Tensor) -> Tensor:
        return -nn.functional.cross_entropy(head(h).float(), t, reduction="none")

    pieces = []
    for h, t in zip(states.split(chunk_size), gold.split(chunk_size), strict=True):
        pieces.append(
            activation_checkpoint(token_logp, h, t, use_reentrant=False)
            if os.environ.get("VLM_CHECKPOINT_CHUNKED_CE") == "1"
            else token_logp(h, t)
        )
    scores = torch.zeros(labels.shape[0], device=hidden.device, dtype=torch.float32)
    return scores.index_add(0, row_ids, torch.cat(pieces)) / counts


def caption_pairwise_softplus(real_scores: Tensor, negative_scores: Tensor) -> Tensor:
    """Unreduced per-example binary image-choice loss; neither side is detached."""
    return nn.functional.softplus(negative_scores - real_scores)


def visual_credit_weighted_ce_sums(
    student_states: Tensor,
    teacher_real_states: Tensor,
    teacher_shuffled_states: Tensor,
    targets: LongTensor,
    student_head: nn.Module,
    teacher_head: nn.Module,
    *,
    chunk_size: int,
    checkpoint_chunks: bool = False,
) -> tuple[Tensor, dict[str, Tensor]]:
    """Return detached positive teacher credit and weighted student CE sums."""
    count = int(targets.numel())
    if chunk_size <= 0:
        raise ValueError("visual-credit CE chunk_size must be positive")
    if not (
        student_states.shape[0]
        == teacher_real_states.shape[0]
        == teacher_shuffled_states.shape[0]
        == count
    ):
        raise ValueError("visual-credit states and targets have different row counts")
    weighted_sum = student_states.reshape(-1)[:1].float().sum() * 0.0
    raw_credit_sum = weighted_sum.detach()
    positive_credit_sum = weighted_sum.detach()
    positive_tokens = weighted_sum.detach()
    weight_sq_sum = weighted_sum.detach()
    max_weight = weighted_sum.detach()
    for student, teacher_real, teacher_shuffled, target in zip(
        student_states.split(chunk_size),
        teacher_real_states.split(chunk_size),
        teacher_shuffled_states.split(chunk_size),
        targets.split(chunk_size),
        strict=True,
    ):
        with torch.no_grad():
            teacher_real_nll = nn.functional.cross_entropy(
                teacher_head(teacher_real).float(), target, reduction="none"
            )
            teacher_shuffled_nll = nn.functional.cross_entropy(
                teacher_head(teacher_shuffled).float(), target, reduction="none"
            )
            credit = teacher_shuffled_nll - teacher_real_nll
            weights = credit.clamp_min(0.0)
        if checkpoint_chunks:
            weighted_sum = weighted_sum + activation_checkpoint(
                lambda hidden, token, weight: (
                    nn.functional.cross_entropy(
                        student_head(hidden).float(), token, reduction="none"
                    )
                    * weight
                ).sum(),
                student,
                target,
                weights,
                use_reentrant=False,
            )
        else:
            student_nll = nn.functional.cross_entropy(
                student_head(student).float(), target, reduction="none"
            )
            weighted_sum = weighted_sum + (student_nll * weights).sum()
        raw_credit_sum = raw_credit_sum + credit.sum()
        positive_credit_sum = positive_credit_sum + weights.sum()
        positive_tokens = positive_tokens + weights.gt(0).sum()
        weight_sq_sum = weight_sq_sum + weights.square().sum()
        max_weight = torch.maximum(max_weight, weights.max())
    return weighted_sum, {
        "raw_credit_sum": raw_credit_sum,
        "positive_credit_sum": positive_credit_sum,
        "positive_tokens": positive_tokens,
        "weight_sum": positive_credit_sum,
        "weight_sq_sum": weight_sq_sum,
        "max_weight": max_weight,
        "tokens": weighted_sum.detach().new_tensor(float(count)),
    }


class AttentionRoutingCapture:
    """Capture each layer's exact attention inputs without keeping extra modules."""

    def __init__(self, layers: list[Any]) -> None:
        self.layers: list[dict[str, Any]] = [{} for _ in layers]
        self.handles = [
            layer.self_attn.register_forward_pre_hook(
                self._hook(index),
                with_kwargs=True,
            )
            for index, layer in enumerate(layers)
        ]

    def _hook(self, index: int):
        def hook(
            module: nn.Module,
            args: tuple[Any, ...],
            kwargs: dict[str, Any],
        ) -> None:
            hidden_states = kwargs.get("hidden_states", args[0] if args else None)
            position_embeddings = kwargs.get(
                "position_embeddings", args[1] if len(args) > 1 else None
            )
            attention_mask = kwargs.get("attention_mask", args[2] if len(args) > 2 else None)
            if hidden_states is None or position_embeddings is None:
                raise RuntimeError("attention-routing hook missed required inputs")
            override = getattr(module, "_xmodal_mask", None)
            if (
                override is not None
                and attention_mask is not None
                and override.shape[-2:] == attention_mask.shape[-2:]
            ):
                attention_mask = override
            self.layers[index] = {
                "hidden_states": hidden_states,
                "position_embeddings": position_embeddings,
                "attention_mask": attention_mask,
            }

        return hook

    def remove(self) -> None:
        for handle in self.handles:
            handle.remove()
        # A RemovableHandle keeps the hook registry that owns a bound closure;
        # retaining those handles here can form capture -> handle -> hook ->
        # capture cycles and keep an entire training graph alive until cyclic
        # GC runs. Null-image message training creates two captures per step,
        # so release the handles eagerly after unregistering them.
        self.handles.clear()

    def __enter__(self) -> "AttentionRoutingCapture":
        return self

    def __exit__(self, *_args: Any) -> None:
        self.remove()


def _attention_query_logits(
    capture: dict[str, Any],
    attention: nn.Module,
    query_indices: Tensor,
    image_block_ids: Tensor,
) -> tuple[Tensor, Tensor, Tensor]:
    """Rebuild exact selected-query logits and their allowed/image key sets."""
    q_pre = capture.get("q")
    k_pre = capture.get("k")
    hidden_states = capture.get("hidden_states")
    position_embeddings = capture.get("position_embeddings")
    if position_embeddings is None:
        raise RuntimeError("routing hook did not capture rotary embeddings")
    if isinstance(hidden_states, Tensor):
        batch_size, length, _ = hidden_states.shape
        hidden_shape = (batch_size, length, -1, int(attention.head_dim))
        q_pre = attention.q_norm(attention.q_proj(hidden_states).view(hidden_shape))
        k_pre = attention.k_norm(attention.k_proj(hidden_states).view(hidden_shape))
    if not isinstance(q_pre, Tensor) or not isinstance(k_pre, Tensor):
        raise RuntimeError("routing hooks did not capture attention inputs")
    batch_size, length, _, _ = k_pre.shape
    queries = query_indices.shape[1]
    length = k_pre.shape[1]
    if image_block_ids.shape != (batch_size, length):
        raise ValueError("routing image-token geometry does not match captured Q/K")

    def _gather_positions(value: Tensor) -> Tensor:
        if value.shape[0] == 1 and batch_size > 1:
            value = value.expand(batch_size, *value.shape[1:])
        if value.ndim != 3 or value.shape[:2] != (batch_size, length):
            raise ValueError(f"unexpected routing RoPE shape {tuple(value.shape)}")
        return value.gather(
            1, query_indices[..., None].expand(batch_size, queries, value.shape[-1])
        )

    cos, sin = position_embeddings
    q_pre = q_pre.gather(
        1,
        query_indices[..., None, None].expand(batch_size, queries, q_pre.shape[2], q_pre.shape[3]),
    )
    q = q_pre.transpose(1, 2)
    k = k_pre.transpose(1, 2)
    q_cos = _gather_positions(cos).to(q.device)
    q_sin = _gather_positions(sin).to(q.device)
    q, _ = apply_rotary_pos_emb(q, q, q_cos, q_sin)
    _, k = apply_rotary_pos_emb(k, k, cos.to(k.device), sin.to(k.device))
    k = repeat_kv(k, int(attention.num_key_value_groups))
    logits = torch.matmul(q.float(), k.float().transpose(2, 3)) * float(attention.scaling)

    mask = capture.get("attention_mask")
    if mask is None:
        positions = torch.arange(length, device=logits.device)
        allowed = positions.view(1, 1, 1, length) <= query_indices[:, None, :, None]
    elif mask.ndim == 2:
        key_valid = mask.to(logits.device).bool()[:, None, None, :]
        positions = torch.arange(length, device=logits.device)
        causal = positions.view(1, 1, 1, length) <= query_indices[:, None, :, None]
        allowed = key_valid & causal
    elif mask.ndim == 4:
        mask = mask.to(logits.device)
        if mask.shape[0] == 1 and batch_size > 1:
            mask = mask.expand(batch_size, -1, -1, -1)
        gather = query_indices[:, None, :, None].expand(batch_size, mask.shape[1], queries, length)
        selected = mask.gather(2, gather)
        allowed = selected if selected.dtype == torch.bool else selected > -1.0e4
        if selected.dtype != torch.bool:
            logits = logits + selected.float()
    else:
        raise ValueError(f"unexpected routing attention mask shape {tuple(mask.shape)}")
    if allowed.shape[1] == 1 and logits.shape[1] > 1:
        allowed = allowed.expand(-1, logits.shape[1], -1, -1)

    image = image_block_ids.to(logits.device).ge(0)[:, None, None, :]
    logit_delta = _cross_modal_logit_delta(
        attention,
        q,
        k,
        image_block_ids.to(logits.device).ge(0),
        torch.zeros(
            (batch_size, queries),
            dtype=torch.bool,
            device=logits.device,
        ),
        force=True,
    )
    if logit_delta is not None:
        logits = logits + logit_delta
    return logits, allowed, image


def attention_routing_margin_and_image_message(
    capture: dict[str, Any],
    attention: nn.Module,
    query_indices: Tensor,
    image_block_ids: Tensor,
) -> tuple[Tensor, Tensor]:
    """Return routing margin and exact image-only update written by attention.

    The message uses the full-attention softmax denominator, retains only image
    values, concatenates heads, and applies the linear part of ``o_proj``. The
    shared output bias is deliberately excluded because it cannot be attributed
    to image keys.
    """
    logits, allowed, image = _attention_query_logits(
        capture, attention, query_indices, image_block_ids
    )
    # Some batch rows have no selected caption query and therefore use a padded
    # query whose attention row can be entirely masked.  A literal -inf mask
    # makes softmax/logsumexp NaN on that unused row; batched linear backward can
    # then turn its zero upstream gradient into 0*NaN parameter gradients.  The
    # finite minimum is equivalent to -inf for every non-empty valid key set and
    # gives padded rows a finite, subsequently ignored value.
    masked_value = torch.finfo(logits.dtype).min
    image_logits = logits.masked_fill(~(allowed & image), masked_value)
    nonimage_logits = logits.masked_fill(~(allowed & ~image), masked_value)
    margin = image_logits.logsumexp(dim=-1) - nonimage_logits.logsumexp(dim=-1)
    margin = margin.mean(dim=1)

    hidden_states = capture.get("hidden_states")
    if not isinstance(hidden_states, Tensor):
        raise RuntimeError("attention-message hook did not capture hidden states")
    batch_size, length, _ = hidden_states.shape
    hidden_shape = (batch_size, length, -1, int(attention.head_dim))
    values = attention.v_proj(hidden_states).view(hidden_shape).transpose(1, 2)
    values = repeat_kv(values, int(attention.num_key_value_groups))
    dropout = float(getattr(attention, "attention_dropout", 0.0) or 0.0)
    if dropout != 0.0:
        raise ValueError("exact attention-message distillation requires attention_dropout=0")
    probabilities = torch.softmax(
        logits.masked_fill(~allowed, masked_value), dim=-1, dtype=torch.float32
    ).to(values.dtype)
    image_head_message = torch.matmul(probabilities * image, values)
    image_message_pre_o = (
        image_head_message.transpose(1, 2).contiguous().view(batch_size, query_indices.shape[1], -1)
    )
    output_weight = getattr(attention.o_proj, "weight", None)
    if not isinstance(output_weight, Tensor):
        raise RuntimeError("attention-message distillation requires a linear o_proj weight")
    image_message = nn.functional.linear(
        image_message_pre_o.to(output_weight.dtype), output_weight, bias=None
    )
    # The strict cross-modal value adapter is an additional readout of this exact
    # image-only pre-o_proj message. It is absent on the frozen external teacher.
    # Including it here is load-bearing: otherwise message distillation would not
    # be graph-connected to the only trainable parameters in the adapter-only arm.
    adapter_a = getattr(attention, "cross_modal_value_A", None)
    adapter_b = getattr(attention, "cross_modal_value_B", None)
    if adapter_a is not None and adapter_b is not None:
        image_message = image_message + adapter_b(adapter_a(image_message_pre_o)) * float(
            attention.cross_modal_value_scaling
        )
    log_gate = getattr(attention, "cross_modal_value_log_gate", None)
    if log_gate is not None:
        image_message = image_message * log_gate.float().exp().to(image_message.dtype)
    correction_a = getattr(attention, "cross_modal_correction_A", None)
    correction_b = getattr(attention, "cross_modal_correction_B", None)
    if correction_a is not None and correction_b is not None:
        image_message = image_message + correction_b(correction_a(image_message_pre_o)) * float(
            attention.cross_modal_correction_scaling
        )
    return margin, image_message


def attention_routing_correction_message(
    capture: dict[str, Any],
    attention: nn.Module,
    query_indices: Tensor,
    image_block_ids: Tensor,
) -> Tensor:
    """Return only the additive correction branch's image-only message."""
    correction_a = getattr(attention, "cross_modal_correction_A", None)
    correction_b = getattr(attention, "cross_modal_correction_B", None)
    if correction_a is None or correction_b is None:
        raise RuntimeError("null-message preservation requires a correction adapter")
    logits, allowed, image = _attention_query_logits(
        capture, attention, query_indices, image_block_ids
    )
    hidden_states = capture.get("hidden_states")
    if not isinstance(hidden_states, Tensor):
        raise RuntimeError("attention-message hook did not capture hidden states")
    batch_size, length, _ = hidden_states.shape
    values = attention.v_proj(hidden_states).view(batch_size, length, -1, int(attention.head_dim))
    values = repeat_kv(values.transpose(1, 2), int(attention.num_key_value_groups))
    probabilities = torch.softmax(
        logits.masked_fill(~allowed, torch.finfo(logits.dtype).min),
        dim=-1,
        dtype=torch.float32,
    ).to(values.dtype)
    image_head_message = torch.matmul(probabilities * image, values)
    image_message_pre_o = (
        image_head_message.transpose(1, 2).contiguous().view(batch_size, query_indices.shape[1], -1)
    )
    return correction_b(correction_a(image_message_pre_o)) * float(
        attention.cross_modal_correction_scaling
    )


def attention_routing_margin(
    capture: dict[str, Any],
    attention: nn.Module,
    query_indices: Tensor,
    image_block_ids: Tensor,
) -> Tensor:
    """Return head-averaged image-vs-nonimage log-sum-exp margin per query."""
    logits, allowed, image = _attention_query_logits(
        capture, attention, query_indices, image_block_ids
    )
    masked_value = torch.finfo(logits.dtype).min
    image_logits = logits.masked_fill(~(allowed & image), masked_value)
    nonimage_logits = logits.masked_fill(~(allowed & ~image), masked_value)
    return (image_logits.logsumexp(dim=-1) - nonimage_logits.logsumexp(dim=-1)).mean(dim=1)


def attention_routing_conditional_image_log_probs(
    capture: dict[str, Any],
    attention: nn.Module,
    query_indices: Tensor,
    image_block_ids: Tensor,
) -> Tensor:
    """Return per-head log probabilities conditioned on selecting an image key."""
    logits, allowed, image = _attention_query_logits(
        capture, attention, query_indices, image_block_ids
    )
    masked_value = torch.finfo(logits.dtype).min
    return torch.log_softmax(
        logits.masked_fill(~(allowed & image), masked_value), dim=-1, dtype=torch.float32
    )


def distributed_active_rank_mean(local_loss: Tensor, active: bool) -> tuple[Tensor, Tensor]:
    """Average a rank-local batch statistic over ranks that had valid data."""
    count = torch.tensor(float(active), dtype=torch.float64, device=local_loss.device)
    world_size = 1
    if torch.distributed.is_available() and torch.distributed.is_initialized():
        torch.distributed.all_reduce(count)
        world_size = torch.distributed.get_world_size()
    if count.item() == 0.0:
        return local_loss * 0.0, count
    return local_loss * (world_size / count.to(local_loss.dtype)), count


def visual_next_pair_metadata(blocks: list[tuple[int, Tensor]]) -> list[dict[str, Any]]:
    """Expose causal pair/candidate metadata for evaluator controls and rollout."""
    return [
        {
            "image_index": k,
            "candidate_positions": pos,
            "current_positions": pos[:-1],
            "target_positions": pos[1:],
            "candidate_labels": torch.arange(1, pos.numel(), device=pos.device),
        }
        for k, pos in blocks
    ]


def cross_image_observation_derangement(
    observations: list[Tensor], blocks: list[tuple[int, Tensor]]
) -> dict[int, int]:
    """Deterministic cyclic image shuffle within shape-compatible groups."""
    shape_groups: dict[tuple[int, ...], list[int]] = {}
    for k, flat_pos in blocks:
        shape = tuple(observations[k][: flat_pos.numel()].shape)
        shape_groups.setdefault(shape, []).append(k)
    return {
        k: group[(index + 1) % len(group)]
        for group in shape_groups.values()
        if len(group) >= 2
        for index, k in enumerate(group)
    }


class NextLatTransition(nn.Module):
    """Weak train-only d=1 residual state transition."""

    def __init__(self, hidden_dim: int, observation_dim: int, mlp_dim: int) -> None:
        super().__init__()
        self.mlp = nn.Sequential(
            nn.LayerNorm(hidden_dim + observation_dim),
            nn.Linear(hidden_dim + observation_dim, mlp_dim),
            nn.GELU(),
            nn.Linear(mlp_dim, mlp_dim),
            nn.GELU(),
            nn.Linear(mlp_dim, hidden_dim),
        )

    def forward(self, current_hidden: Tensor, next_observation: Tensor) -> Tensor:
        return current_hidden + self.raw_delta(current_hidden, next_observation)

    def raw_delta(self, current_hidden: Tensor, next_observation: Tensor) -> Tensor:
        """Predict the transition delta without the legacy residual addition."""
        return self.mlp(torch.cat((current_hidden, next_observation), dim=-1))

    def transition(self, current_hidden: Tensor, next_observation: Tensor) -> Tensor:
        """Reusable evaluator entrypoint; identical to the train-time call."""
        return self(current_hidden, next_observation)


def visual_next_representations(
    head: nn.Module, objective: str, current_hidden: Tensor, next_observation: Tensor
) -> tuple[Tensor, Tensor]:
    """Return evaluator-facing pre-head and post-head representations.

    This helper performs no detach, sampling, control, or loss construction, so
    sealed evaluators can choose their own hooks without changing train semantics.
    """
    if objective == "next_nce":
        return current_hidden, head(current_hidden)
    if objective == "nextlat":
        transition = getattr(head, "transition", head)
        return torch.cat((current_hidden, next_observation), dim=-1), transition(
            current_hidden, next_observation
        )
    raise ValueError(f"unknown visual next objective: {objective!r}")


def compute_visual_next_loss(
    head: nn.Module,
    objective: str,
    flat_hidden: Tensor,
    observations: list[Tensor],
    blocks: list[tuple[int, Tensor]],
    temperature: float = 0.07,
    nextlat_delta: bool = False,
    nextlat_stop_current: bool = False,
) -> tuple[Tensor, dict[str, Tensor]]:
    """Compute same-image InfoNCE or d=1 NextLat over strict causal blocks.

    NCE is a plain global valid-pair mean (not divided by log candidate count);
    this reduction is fixed across all four campaign arms.
    """
    if nextlat_stop_current and (objective != "nextlat" or not nextlat_delta):
        raise ValueError("nextlat_stop_current requires objective=nextlat and nextlat_delta=true")
    device = flat_hidden.device
    totals: dict[str, Tensor] = {
        key: torch.zeros((), dtype=torch.float32, device=device)
        for key in (
            "loss",
            "top1",
            "top5",
            "entropy",
            "margin",
            "state_delta",
            "prediction_error",
            "pred_target_cosine",
            "pred_delta",
            "delta_ratio",
            "true_relative_delta",
            "pred_relative_delta",
            "target_norm",
            "target_std",
            "pred_norm",
            "pred_std",
            "normalized_target_rms",
            "negative_cosine",
            "cosine_margin",
            "regression_loss",
        )
    }
    n_pairs = 0
    margin_pairs = 0
    shuffled: dict[int, int] = {}
    if objective == "nextlat" and nextlat_delta:
        if not isinstance(head, NextLatTransition):
            raise TypeError("nextlat_delta requires a NextLatTransition head")
        # Cyclically derange only blocks whose observations have identical shape.
        # The already-deterministic block order introduces no RNG or sample-stream
        # changes, and groups of one simply have no margin term.
        shuffled = cross_image_observation_derangement(observations, blocks)
    for k, flat_pos in blocks:
        hidden = flat_hidden[flat_pos]
        observation = observations[k][: flat_pos.numel()].to(device)
        current = hidden[:-1]
        count = int(current.shape[0])
        if objective == "next_nce":
            # Both positive targets and the same-image candidate vocabulary are
            # targets: stop gradient into native/CLIP observations.
            candidates = observation.detach().float()
            target_obs = candidates[1:]
            _, pred = visual_next_representations(head, objective, current, target_obs)
            pred = pred.float()
            logits = (
                nn.functional.normalize(pred, dim=-1)
                @ nn.functional.normalize(candidates, dim=-1).t()
            )
            logits = logits / temperature
            labels = torch.arange(1, candidates.shape[0], device=device)
            totals["loss"] += nn.functional.cross_entropy(logits, labels, reduction="sum")
            probs = logits.softmax(dim=-1)
            totals["top1"] += (logits.argmax(-1) == labels).float().sum()
            totals["top5"] += (
                (logits.topk(min(5, logits.shape[-1]), dim=-1).indices == labels[:, None])
                .any(-1)
                .float()
                .sum()
            )
            totals["entropy"] += (-(probs * probs.clamp_min(1e-12).log()).sum(-1)).sum()
            positive = logits.gather(1, labels[:, None]).squeeze(1)
            negative = (
                logits.masked_fill(
                    nn.functional.one_hot(labels, logits.shape[-1]).bool(), float("-inf")
                )
                .max(-1)
                .values
            )
            totals["margin"] += (positive - negative).sum()
            target_metric = target_obs
        elif objective == "nextlat":
            # z_{i+1} is a realized transition INPUT, not a regression target.
            # Native observations therefore remain graph-connected to the connector;
            # frozen CLIP observations arrive detached from the no-grad teacher.
            target_obs = observation[1:]
            next_hidden = hidden[1:]
            target_hidden = next_hidden.detach().float()
            raw_target_delta = target_hidden - current.detach().float()
            if nextlat_delta:
                target_rms = raw_target_delta.square().mean(-1, keepdim=True).sqrt().clamp_min(1e-6)
                target_hidden = raw_target_delta / target_rms
                positive_current = current.detach() if nextlat_stop_current else current
                pred = head.raw_delta(positive_current, target_obs.to(current.dtype)).float()
                totals["normalized_target_rms"] += target_hidden.square().mean(-1).sqrt().sum()
            else:
                _, pred = visual_next_representations(
                    head, objective, current, target_obs.to(current.dtype)
                )
                pred = pred.float()
            regression = (
                nn.functional.smooth_l1_loss(pred, target_hidden, reduction="none").mean(-1).sum()
            )
            totals["loss"] += regression
            totals["regression_loss"] += regression
            if nextlat_delta and k in shuffled:
                negative_obs = (
                    observations[shuffled[k]][1 : 1 + count].to(device).detach().to(current.dtype)
                )
                negative = head.raw_delta(current.detach(), negative_obs).float()
                pos_cos = nn.functional.cosine_similarity(pred, target_hidden, dim=-1)
                neg_cos = nn.functional.cosine_similarity(negative, target_hidden, dim=-1)
                margin = torch.relu(0.10 - pos_cos + neg_cos)
                totals["loss"] += margin.sum()
                totals["negative_cosine"] += neg_cos.sum()
                totals["cosine_margin"] += margin.sum()
                margin_pairs += count
            true_delta = raw_target_delta.norm(dim=-1)
            pred_delta = (
                pred.norm(dim=-1)
                if nextlat_delta
                else (pred - current.detach().float()).norm(dim=-1)
            )
            totals["state_delta"] += true_delta.sum()
            totals["pred_delta"] += pred_delta.sum()
            totals["delta_ratio"] += (pred_delta / true_delta.clamp_min(1e-12)).sum()
            current_norm = current.detach().float().norm(dim=-1).clamp_min(1e-12)
            totals["true_relative_delta"] += (true_delta / current_norm).sum()
            totals["pred_relative_delta"] += (pred_delta / current_norm).sum()
            totals["prediction_error"] += (pred - target_hidden).norm(dim=-1).sum()
            totals["pred_target_cosine"] += nn.functional.cosine_similarity(
                pred, target_hidden, dim=-1
            ).sum()
            target_metric = target_hidden
        else:
            raise ValueError(f"unknown visual next objective: {objective!r}")
        totals["target_norm"] += target_metric.norm(dim=-1).sum()
        totals["target_std"] += target_metric.std(dim=-1, unbiased=False).sum()
        totals["pred_norm"] += pred.norm(dim=-1).sum()
        totals["pred_std"] += pred.std(dim=-1, unbiased=False).sum()
        n_pairs += count
    local_loss_sum = totals.pop("loss")
    if n_pairs == 0:
        local_loss_sum = sum((p.float().sum() for p in head.parameters()), local_loss_sum) * 0.0
    loss, _ = distributed_counted_mean(local_loss_sum, n_pairs)
    metrics = {k: (v / n_pairs).detach() if n_pairs else v.detach() for k, v in totals.items()}
    metrics.update({f"{k}_sum": v.detach() for k, v in totals.items()})
    metrics["loss_sum"] = local_loss_sum.detach()
    metrics["valid_pairs"] = torch.tensor(float(n_pairs), device=device)
    metrics["margin_pairs"] = torch.tensor(float(margin_pairs), device=device)
    metrics["finite"] = torch.isfinite(loss.detach()).float()
    return loss, metrics


def build_text_image_read_pairs(
    hidden_states: Tensor,
    shift_targets: Tensor,
    image_block_ids: Tensor,
    ignore_index: int = -100,
) -> tuple[Tensor, Tensor]:
    """Pair first caption-text queries with their preceding pooled image state.

    The first supervised predictor row still predicts the first caption token.
    Its next row is the first genuine caption-text query and has seen only that
    usually generic first token. Each supervised run is paired with the nearest
    preceding unused image block, which also supports packed caption sequences.
    """
    if hidden_states.ndim != 3:
        raise ValueError("hidden_states must be (batch, sequence, hidden)")
    if shift_targets.shape != hidden_states.shape[:2]:
        raise ValueError("shift_targets must match hidden_states batch/sequence dimensions")
    if image_block_ids.shape != hidden_states.shape[:2]:
        raise ValueError("image_block_ids must match hidden_states batch/sequence dimensions")

    queries: list[Tensor] = []
    targets: list[Tensor] = []
    for hidden, labels, block_ids in zip(
        hidden_states, shift_targets, image_block_ids, strict=True
    ):
        supervised = labels.ne(ignore_index)
        previous = torch.cat((supervised.new_zeros(1), supervised[:-1]))
        starts = (supervised & ~previous).nonzero(as_tuple=True)[0]
        block_positions = {
            int(block_id): block_ids.eq(block_id).nonzero(as_tuple=True)[0]
            for block_id in block_ids.unique().tolist()
            if int(block_id) >= 0
        }
        unused = set(block_positions)
        for start_tensor in starts:
            start = int(start_tensor)
            eligible = [
                block_id for block_id in unused if int(block_positions[block_id][-1]) <= start
            ]
            if not eligible:
                continue
            block_id = max(eligible, key=lambda candidate: int(block_positions[candidate][-1]))
            unused.remove(block_id)
            query_position = start + 1
            if query_position >= labels.numel() or not bool(supervised[query_position]):
                continue
            if int(block_ids[query_position]) >= 0:
                raise RuntimeError("read-NCE query selection did not land on a text row")
            queries.append(hidden[query_position])
            targets.append(hidden[block_positions[block_id]].mean(0).detach())

    if not queries:
        empty = hidden_states.new_empty((0, hidden_states.shape[-1]))
        return empty, empty
    return torch.stack(queries), torch.stack(targets)


def compute_text_image_read_nce(
    head: nn.Module,
    hidden_states: Tensor,
    shift_targets: Tensor,
    image_block_ids: Tensor | None,
    temperature: float = 0.07,
    ignore_index: int = -100,
) -> tuple[Tensor, dict[str, Tensor]]:
    """Make genuine caption-text queries identify their own visual memory."""
    if temperature <= 0:
        raise ValueError("read-NCE temperature must be positive")
    if image_block_ids is None:
        queries = hidden_states.new_empty((0, hidden_states.shape[-1]))
        targets = queries
    else:
        queries, targets = build_text_image_read_pairs(
            hidden_states, shift_targets, image_block_ids, ignore_index
        )

    anchor = sum((parameter.float().sum() for parameter in head.parameters()), hidden_states.sum())
    zero = anchor * 0.0
    count = int(queries.shape[0])
    if count < 2:
        # Still join the counted all-reduce: a rank that skipped it desynchronized
        # every later collective (audit 3, section 3.10).
        zero, _ = distributed_counted_mean(zero, 0)
        return zero, {
            "loss_sum": zero.detach(),
            "top1_sum": zero.detach(),
            "positive_cosine_sum": zero.detach(),
            "valid_pairs": zero.detach(),
            "finite": zero.detach() + 1.0,
        }

    prediction = nn.functional.normalize(head(queries).float(), dim=-1)
    target = nn.functional.normalize(targets.float(), dim=-1)
    logits = prediction @ target.T / temperature
    labels = torch.arange(count, device=queries.device)
    losses = nn.functional.cross_entropy(logits, labels, reduction="none")
    positive_cosine = (prediction * target).sum(-1)
    loss, _ = distributed_counted_mean(losses.sum(), count)
    return loss, {
        "loss_sum": losses.detach().sum(),
        "top1_sum": (logits.argmax(-1) == labels).float().detach().sum(),
        "positive_cosine_sum": positive_cosine.detach().sum(),
        "valid_pairs": losses.detach().new_tensor(float(count)),
        "finite": torch.isfinite(loss.detach()).float(),
    }


def prepare_visual_aux_observations(
    model: Any,
    kind: str,
    image_features: list[Tensor] | None,
    images: list[Tensor] | None,
    positions: list[Tensor] | None,
    device: torch.device,
    dtype: torch.dtype,
) -> list[Tensor]:
    """Build native or frozen-CLIP observations in native patch-row order."""
    if kind == "native":
        return list(image_features or [])
    if kind != "clip":
        raise ValueError(f"unknown visual_aux observation {kind!r}")
    teacher_box = getattr(model, "_distill_teacher", None)
    if not teacher_box or images is None or positions is None:
        return []
    from .visual_distill import reconstruct_image_from_patches

    teacher = teacher_box[0]
    teacher.to(device=device, dtype=dtype)
    vc = model.config.vision_config
    vc_get = (
        vc.get if isinstance(vc, dict) else (lambda key, default=None: getattr(vc, key, default))
    )
    patch_px = int(vc_get("patch_size")) * int(vc_get("pooling_kernel_size"))
    imgs01 = torch.stack(
        [
            reconstruct_image_from_patches(
                patch.to(device),
                pos.to(device),
                patch_px,
                teacher.out_size,
                vc_get("image_mean", None),
                vc_get("image_std", None),
            )
            for patch, pos in zip(images, positions, strict=True)
        ]
    ).to(dtype)
    grids = teacher.encode(imgs01)["grid"]
    observations: list[Tensor] = []
    for grid, pos in zip(grids, positions, strict=True):
        pos = pos.to(device)
        gh = int(pos[:, 1].max().item()) + 1
        gw = int(pos[:, 0].max().item()) + 1
        resized = nn.functional.interpolate(
            grid.permute(2, 0, 1).unsqueeze(0).float(),
            size=(gh, gw),
            mode="bilinear",
            align_corners=False,
        ).squeeze(0)
        observations.append(resized[:, pos[:, 1], pos[:, 0]].t().detach())
    return observations


def centered_logit_gram(weight: Tensor) -> Tensor:
    """Float32 Gram for logits centered over the vocabulary dimension."""
    w = weight.detach().float()
    mean = w.mean(dim=0, keepdim=True)
    return w.t().matmul(w) - w.shape[0] * mean.t().matmul(mean)


def cyclic_image_donors(image_block_ids: Tensor) -> tuple[list[int], list[int], list[Tensor]]:
    """Return deterministic cyclic donors within equal surviving-row groups."""
    groups: dict[int, list[tuple[int, Tensor]]] = {}
    for row in range(image_block_ids.shape[0]):
        mask = image_block_ids[row].ge(0)
        blocks = image_block_ids[row, mask].unique()
        if blocks.numel() > 1:
            raise ValueError("behavior distill supports exactly one image block per sample")
        if blocks.numel() == 1:
            groups.setdefault(int(mask.sum()), []).append((row, mask))
    rows: list[int] = []
    donors: list[int] = []
    masks: list[Tensor] = []
    for group in groups.values():
        if len(group) < 2:
            continue
        group_rows = [row for row, _ in group]
        rows.extend(group_rows)
        donors.extend(group_rows[1:] + group_rows[:1])
        masks.extend(mask for _, mask in group)
    return rows, donors, masks


def distinct_visual_donors(
    rows: list[int], masks: list[Tensor], visual_rows: dict[int, Tensor]
) -> tuple[list[int], list[int], list[Tensor]]:
    """Choose the first cyclic same-shape donor with non-identical visual rows."""
    kept_rows: list[int] = []
    donors: list[int] = []
    kept_masks: list[Tensor] = []
    for index, (row, mask) in enumerate(zip(rows, masks, strict=True)):
        for offset in range(1, len(rows)):
            donor = rows[(index + offset) % len(rows)]
            if int(masks[(index + offset) % len(rows)].sum()) != int(mask.sum()):
                continue
            if not torch.equal(visual_rows[row], visual_rows[donor]):
                kept_rows.append(row)
                donors.append(donor)
                kept_masks.append(mask)
                break
    return kept_rows, donors, kept_masks


class _ReaderOnlyBatchCache:
    """Cache only the reader half of a batched writer/reader PREFILL."""

    def __init__(self, cache, batch):
        self.cache = cache
        self.batch = batch

    def update(self, keys, values, layer_idx, *args, **kwargs):
        self.cache.update(keys[self.batch :], values[self.batch :], layer_idx, *args, **kwargs)
        return keys, values


class DualImageStream(nn.Module):
    """Separate visual work states and LM image states; share block parameters.

    Both streams update from PREVIOUS-layer states in one doubled-batch block
    call. Reader image slots receive the previous visual increment, never the
    same-layer writer output. Only reader K/V persist for autoregressive decode.
    Mutable forward state requires backbone checkpointing to be disabled.
    """

    def __init__(self, model, mode):
        super().__init__()
        self._parent = [model]  # nonregistered reference; no duplicate parameters
        self.weight = (
            nn.Parameter(torch.eye(model.config.hidden_size)) if mode == "linear_delta" else None
        )
        self.clear()

    @torch.no_grad()
    def reset_parameters(self):
        if self.weight is not None:
            self.weight.copy_(
                torch.eye(self.weight.shape[0], device=self.weight.device, dtype=self.weight.dtype)
            )

    def clear(self):
        self.visual = None
        self.delta = None
        self.reader_rope = None

    def project(self, values, rows):
        result = torch.zeros_like(values)
        image = values[rows]
        result[rows] = (
            nn.functional.linear(image, self.weight) if self.weight is not None else image
        ).to(result.dtype)
        return result

    def run_layer(
        self,
        layer,
        hidden,
        attention_mask=None,
        position_ids=None,
        past_key_values=None,
        use_cache=False,
        position_embeddings=None,
        **kwargs,
    ):
        index = layer.self_attn.layer_idx
        base = layer._dual_image_base_forward
        mask = getattr(layer.self_attn.q_proj, "_visual_mask", None)
        if index == 0:
            self.clear()
        if mask is None or not bool(mask.any()):
            return base(
                layer,
                hidden,
                attention_mask=attention_mask,
                position_ids=position_ids,
                past_key_values=past_key_values,
                use_cache=use_cache,
                position_embeddings=position_embeddings,
                **kwargs,
            )
        parent = self._parent[0]
        if self.training and getattr(parent, "gradient_checkpointing", False):
            raise ValueError("dual image streams do not support backbone checkpoint replay")
        writer_mask = getattr(layer.self_attn, "_xmodal_mask", None)
        if attention_mask is None or attention_mask.ndim != 4 or writer_mask is None:
            raise ValueError("dual image streams require explicit image-encoder and causal masks")
        batch, length, _ = hidden.shape
        rows = mask.squeeze(-1).bool()
        if index == 0:
            if past_key_values is not None and past_key_values.get_seq_length() > 0:
                raise ValueError("dual image streams require all images in initial prefill")
            self.visual = hidden * mask
            reader_input = torch.where(rows[..., None], self.project(hidden, rows), hidden)
            rotary = parent.rotary_emb
            positions = (
                position_ids
                if position_ids is not None
                else torch.arange(length, device=hidden.device)[None].expand(batch, -1)
            )
            has_mrope = hasattr(rotary, "_mrope_positions")
            saved = getattr(rotary, "_mrope_positions", None)
            try:
                if has_mrope:
                    rotary._mrope_positions = None
                self.reader_rope = rotary(hidden, positions)
            finally:
                if has_mrope:
                    rotary._mrope_positions = saved
        else:
            reader_input = hidden + self.project(self.delta, rows)
        previous = self.visual
        writer_input = torch.where(rows[..., None], previous, hidden)
        packed = torch.cat([writer_input, reader_input], dim=0)
        # The outer model already computed spatial writer RoPE. The reader
        # uses ordinary scalar positions, including its image carrier slots.
        rope = tuple(
            torch.cat([w.expand(batch, -1, -1), r.expand(batch, -1, -1)], 0)
            for w, r in zip(position_embeddings, self.reader_rope, strict=True)
        )

        def allowed(value):
            return value if value.dtype == torch.bool else value.eq(0)

        combined_mask = torch.cat(
            [
                allowed(writer_mask).expand(batch, -1, -1, -1),
                allowed(attention_mask).expand(batch, -1, -1, -1),
            ],
            0,
        )
        routed = [m for m in layer.modules() if getattr(m, "_visual_expert_installed", False)]
        saved_masks = [m._visual_mask for m in routed]
        try:
            for module in routed:
                module._visual_mask = torch.cat([mask, torch.zeros_like(mask)], 0)
            layer.self_attn._xmodal_mask = combined_mask
            output = base(
                layer,
                packed,
                attention_mask=combined_mask,
                position_ids=position_ids,
                past_key_values=(
                    _ReaderOnlyBatchCache(past_key_values, batch)
                    if past_key_values is not None
                    else None
                ),
                use_cache=use_cache,
                position_embeddings=rope,
                **kwargs,
            )
        finally:
            layer.self_attn._xmodal_mask = writer_mask
            for module, old in zip(routed, saved_masks, strict=True):
                module._visual_mask = old
        self.visual = output[:batch] * mask
        self.delta = (self.visual - previous) * mask
        return output[batch:]


def _dual_image_layer_forward(self, hidden_states, **kwargs):
    return self._dual_image_stream[0].run_layer(self, hidden_states, **kwargs)


def install_dual_image_stream(model, config):
    mode = str(getattr(config, "native_dual_image_stream", "none"))
    if mode == "none":
        return
    if mode not in ("delta", "linear_delta"):
        raise ValueError(f"unknown dual image stream mode {mode}")
    if not getattr(config, "visual_expert_attention", False) or any(
        getattr(config, key, False)
        for key in (
            "visual_expert_ffn",
            "visual_expert_norm",
            "visual_expert_gate",
            "visual_expert_role_separated_attention",
            "visual_expert_serialized_write_read",
            "visual_expert_attention_shared_text_q",
            "shared_image_preparation",
            "vision_distill_continue_all_layers",
        )
    ):
        raise ValueError("dual image streams require ordinary all-layer ARM-E and final retention")
    if (
        getattr(config, "visual_expert_layers", None) is not None
        or getattr(config, "source_routed_attention_mode", "none") not in (None, "none")
        or getattr(config, "cross_modal_mask_mode", None) != "image_encoder"
        or getattr(config, "deepstack_layers", [])
    ):
        raise ValueError("dual image streams cannot stack with other reader/schedule mechanisms")
    model.dual_image_stream = DualImageStream(model, mode)
    for layer in model.layers:
        layer._dual_image_stream = [model.dual_image_stream]
        layer._dual_image_base_forward = type(layer).forward
        layer.forward = _dual_image_layer_forward.__get__(layer, type(layer))


class SharedFFNReference(nn.Module):
    """Delegate to the reader-owned FFN without duplicate checkpoint parameters."""

    def __init__(self, target: nn.Module):
        super().__init__()
        self.target = [target]

    def forward(self, hidden: Tensor) -> Tensor:
        return self.target[0](hidden)


def install_deepstack(model: Any, config: Any) -> None:
    """Official dummy_local residual addition, retaining the global input path."""
    layers = list(getattr(config, "deepstack_layers", []))
    if not layers:
        return
    if len(set(layers)) != len(layers) or any(
        not 0 <= index < len(model.model.layers) for index in layers
    ):
        raise ValueError("DeepStack layers must be unique valid zero-based decoder indices")
    if getattr(config, "source_routed_attention_mode", "none") not in (None, "none"):
        raise ValueError("DeepStack requires ordinary attention, not a separate reader")
    model._deepstack_source = None

    def inject(layer, args, kwargs):
        source = model._deepstack_source
        if source is None:
            return args, kwargs
        if model.training and getattr(model.model, "gradient_checkpointing", False):
            raise ValueError("DeepStack does not support mutable checkpoint replay")
        cache = kwargs.get("past_key_values")
        if cache is not None and cache.get_seq_length(layer.self_attn.layer_idx):
            return args, kwargs
        hidden = args[0] if args else kwargs["hidden_states"]
        if hidden.shape[0] != source.shape[0] or hidden.shape[1] < source.shape[1]:
            raise ValueError("DeepStack source does not match prefill sequence")
        delta = nn.functional.pad(source, (0, 0, 0, hidden.shape[1] - source.shape[1]))
        hidden = hidden + delta
        if args:
            return (hidden, *args[1:]), kwargs
        return args, {**kwargs, "hidden_states": hidden}

    for index in layers:
        model.model.layers[index].register_forward_pre_hook(inject, with_kwargs=True)


def get_dynamic_vlm_class(
    base_language_model_name_or_path: str,  # e.g., "google/gemma-3-4b-it"
):
    # Determine the base LLM's actual config class and model class
    try:
        base_language_model_actual_config = AutoConfig.from_pretrained(
            base_language_model_name_or_path, trust_remote_code=True
        )
        base_language_model_config_class = base_language_model_actual_config.__class__
    except Exception as _:
        config_file = Path(base_language_model_name_or_path) / "config.json"
        try:
            data = json.loads(config_file.read_text())
            base_language_model_name_or_path = data["hf_name"]
            base_language_model_actual_config = AutoConfig.from_pretrained(
                base_language_model_name_or_path, trust_remote_code=True
            )
            base_language_model_config_class = base_language_model_actual_config.__class__
        except Exception as e:
            raise e

    if base_language_model_config_class not in MODEL_FOR_CAUSAL_LM_MAPPING:
        raise ValueError(
            f"Config class {base_language_model_config_class.__name__} for LLM {base_language_model_name_or_path} "
            f"not in MODEL_FOR_CAUSAL_LM_MAPPING. Cannot determine parent CausalLM class."
        )
    ParentLLMClass = MODEL_MAPPING[base_language_model_config_class]
    ParentCausalLLMClass = MODEL_FOR_CAUSAL_LM_MAPPING[base_language_model_config_class]
    log.info(
        f"Determined ParentLLMClass and ParentCausalLLMClass for VLM: {ParentLLMClass.__name__} and {ParentCausalLLMClass.__name__} (from {base_language_model_name_or_path})"
    )
    return ParentLLMClass, ParentCausalLLMClass, base_language_model_name_or_path


def create_dynamic_vlm_class(
    base_language_model_name_or_path: str,  # e.g., "google/gemma-3-4b-it"
    config_class: Any,
    ParentLLMClass: Any,
):
    @override
    def __init__(self: Any, config):  # pyright: ignore
        super(self.__class__, self).__init__(config)
        # Visual FFN experts (spec 2026-06-14): attach the per-layer
        # modality-routed expert structure on BOTH paths (no-op unless
        # config.visual_expert), so checkpoint shards have a module to load
        # into; the text->visual weight copy is fresh-build-only (vlm.py).
        install_visual_experts(self, config)
        install_dual_visual_ffn(self, config)
        install_role_separated_attention(self, config)
        install_visual_write_before_read(self, config)
        install_serialized_visual_write_read(self, config)
        # nepacap F1: vision-pathway LoRA sibling (parameter-efficient alternative to
        # the MoT untie), same routing point, no-op unless config.visual_expert_lora.
        # The text-query adapter is an independent diagnostic route: it changes
        # only text-row Q while leaving image Q/K/V and the complete image state
        # evolution exact. Install it before the other LoRA variants so overlap
        # guards fail loudly rather than stacking instance-level forwards.
        install_text_query_lora(self, config)
        # Strict readout-only repair: an extra low-rank projection of the
        # image-value message is written only into text-query rows. Unlike a
        # v_proj LoRA, this cannot perturb image->image state evolution.
        install_cross_modal_value_adapters(self, config)
        # Native K/V remain the visual writer; only text-query -> image-K/V
        # edges receive a nonlinear read view. The installers reject stacking.
        install_edge_read_adapters(self, config)
        # Preserve the ordinary native path and add calibrated image-only
        # readers in the configured layer window. Their independent denominator
        # removes image/text softmax competition; zero-init O keeps the initial
        # model exact.
        install_separate_image_readers(self, config)
        # Single-pass MoT source routing. This reuses the native Arm-E Q/K/V/O
        # and KV cache; it never adds a second attention execution.
        install_source_routed_attention(self, config)
        install_visual_lora(self, config)
        # Ordinary globally-active LoRA for shared-reader adaptation. Unlike the
        # visual/audio siblings, this is never routed by a modality mask.
        install_global_lora(self, config)
        # Audio port of nepacap F1: the same routed LoRA on the AUDIO soft tokens,
        # no-op unless config.audio_expert_lora. Appends onto the shared
        # _visual_routed_modules list so the mask setter / init cover it too.
        install_audio_lora(self, config)
        install_dual_image_stream(self, config)
        # Learned image read depth (SMA-56): text K/V over every image depth.
        install_read_depth_mix(self, config)
        # Learned image-row routing in the LM pass (Arm R): per-layer keep gates.
        install_image_depth_router(self, config)
        # Arm S's two-pass teacher: its own norm gains and image-row connector.
        install_self_distill_teacher(self, config)
        # Arm L's looped encoding pass: the state it carries between iterations.
        install_recursive_encoder(self, config)
        if not config.lazy_load:
            self.vision_model = self._build_vision_model(config)
            self.connector = self._build_connector(config)
            self.audio_connector = self._build_audio_connector(config)
            self.visual_prefix = self._build_visual_prefix(config)
        log.info(f"DynamicVLM class {self.__class__.__name__} initialized.")

    def init_other_components(self: Any) -> None:
        self.vision_model = self._build_vision_model(self.config)
        self.connector = self._build_connector(self.config)
        self.audio_connector = self._build_audio_connector(self.config)
        self.visual_prefix = self._build_visual_prefix(self.config)

    def _build_vision_model(self: Any, config: Any) -> nn.Module | None:
        vision_config = config.vision_config
        if getattr(vision_config, "hf_name", None) is None:
            # Encoder-free path (gemma4_unified-style, connector type "raw_patch"):
            # there is no vision tower at all — raw patches from RawImageProcessor
            # go straight to the connector. Returning None here covers both the
            # fresh-build path (init_other_components) and the checkpoint-reload
            # path (__init__ under meta device), since both funnel through this
            # builder. Downstream, encode dispatch checks `vision_model is None`.
            return None
        # transformers v5 instantiates the model under a `torch.device("meta")`
        # context during `from_pretrained` (modeling_utils: `with torch.device("meta")`).
        # A nested `from_pretrained` inside that context is explicitly forbidden
        # (integrations/accelerate.check_and_set_device_map raises). This branch is
        # hit when RELOADING a saved VLM checkpoint (lazy_load=False -> vision tower
        # built in __init__): there the vision weights already live in the VLM
        # checkpoint, so we only need the module *structure* and let the outer
        # from_pretrained populate the weights. Build with `from_config` (no weight
        # download) under a meta context; use `from_pretrained` only on the
        # fresh-build path (init_other_components, run outside any meta context).
        under_meta = torch.tensor([]).device.type == "meta"
        armc_checkpoint = getattr(vision_config, "armc_checkpoint", None)
        armc_init = getattr(vision_config, "armc_init", None)
        if armc_checkpoint is not None or armc_init is not None:
            from .vision_distill_student import ArmCVisionEncoder

            if armc_init is not None:
                tower = ArmCVisionEncoder.from_qwen_init(
                    vision_config.armc_init_source,
                    load_weights=not under_meta,
                    num_layers=getattr(vision_config, "armc_num_layers", None),
                )
            else:
                tower = ArmCVisionEncoder.from_stage1_checkpoint(
                    armc_checkpoint,
                    load_weights=not under_meta,
                    num_layers=getattr(vision_config, "armc_num_layers", None),
                )
            if getattr(config, "arm_e_shared_ffn", False):
                if tower.student.arm != "E" or len(tower.student.model.layers) != len(self.layers):
                    raise ValueError("shared FFN requires full-depth ARM-E and matching LM")
                for visual, text in zip(tower.student.model.layers, self.layers, strict=True):
                    visual.mlp = SharedFFNReference(text.mlp)
            return tower
        if getattr(config, "arm_e_shared_ffn", False):
            raise ValueError("shared FFN requires an ARM-E checkpoint")
        hf_config = AutoConfig.from_pretrained(vision_config.hf_name, trust_remote_code=True)
        is_siglip2 = str(getattr(hf_config, "model_type", "")) == "siglip2"
        hf_vision_config = getattr(hf_config, "vision_config", hf_config)
        if is_siglip2:
            # Dense VLMs consume patch rows, not SigLIP2's 15M-parameter
            # contrastive pooling head. Build the vision-only checkpoint without
            # that unused head so every retained tower parameter is optimized.
            hf_vision_config.vision_use_head = bool(getattr(vision_config, "use_cls_token", False))
        if under_meta:
            hf_vision_config._attn_implementation = "sdpa"  # pyright: ignore
            visual_encoder: PreTrainedModel = AutoModel.from_config(
                hf_vision_config, trust_remote_code=True
            )
        elif is_siglip2:
            # Passing the nested vision config selects Siglip2VisionModel and
            # loads only the vision weights (not the discarded text tower).
            visual_encoder = AutoModel.from_pretrained(
                vision_config.hf_name,
                config=hf_vision_config,
                trust_remote_code=True,
                attn_implementation="sdpa",
            )
        else:
            visual_encoder = AutoModel.from_pretrained(
                vision_config.hf_name,
                trust_remote_code=True,
                # Pin the vision tower to sdpa explicitly (matches the current
                # transformers default for these encoders; guards against future
                # library default changes). Note: a VisionConfig field would NOT
                # work here — PretrainedConfig.__init__ pops 'attn_implementation'
                # into the private _attn_implementation, so a schema knob would be
                # silently dead.
                attn_implementation="sdpa",
            )
        if getattr(visual_encoder, "vision_model", None):
            visual_encoder = visual_encoder.vision_model  # pyright: ignore
        return visual_encoder

    def _build_connector(self: Any, config: Any) -> Connector | None:
        connector_config = config.connector_config
        # Vision pathway master switch (audio-only / text-only models): when the
        # connector is disabled, build NO image connector at all — the model then
        # carries zero vision params, so DeepSpeed/DDP never stall on unused
        # vision parameters. Paired with visual_encoder.hf_name: null (no tower)
        # this fully removes the vision pathway; get_data_args forces
        # is_multimodal False so no dummy image entries reach the absent connector.
        if not getattr(connector_config, "enabled", True):
            return None
        connector_class = connector_map.get(connector_config.type)
        if not connector_class:
            raise ValueError(f"Unsupported connector type: {connector_config.type}")
        return connector_class(
            connector_config,
            self.config.vision_config.hidden_size,
            config.hidden_size,
        )

    def _build_audio_connector(self: Any, config: Any) -> Connector | None:
        """Audio pathway (encoder-free, gemma4_unified-style): a connector that
        projects raw waveform frames into LM space. None when the config has no
        audio_config or it is disabled — vision-only models stay audio-free."""
        audio_config = getattr(config, "audio_config", None)
        if audio_config is None or not getattr(audio_config, "enabled", True):
            return None
        connector_class = connector_map.get(audio_config.type)
        if not connector_class:
            raise ValueError(f"Unsupported audio connector type: {audio_config.type}")
        # The "image_hidden_size" slot carries the connector's input feature dim,
        # derived from the audio config (never hand-set): the raw frame size
        # (samples_per_token) for raw_waveform, or the log-Mel band count
        # (n_mels) for mel_patch.
        if audio_config.type == "mel_patch":
            feature_dim = int(getattr(audio_config, "n_mels", 80))
        else:
            feature_dim = int(getattr(audio_config, "samples_per_token", 640))
        return connector_class(
            audio_config,
            feature_dim,
            config.hidden_size,
        )

    def _build_visual_prefix(self: Any, config: Any) -> VisualPrefix | None:
        """Dedicated internal visual-prefix stack (spec 2026-06-14): K
        bidirectional layers over each image's connector tokens before they
        enter the shared LLM. None unless config.visual_prefix — baseline models
        carry no extra module (audio-connector / visual_aux_head pattern), and
        old checkpoints (no visual_prefix_* keys) load unchanged."""
        if not getattr(config, "visual_prefix", False):
            return None
        depth = int(getattr(config, "visual_prefix_depth", 6) or 6)
        n_heads = int(getattr(config, "visual_prefix_heads", 0) or config.num_attention_heads)
        intermediate = int(
            getattr(config, "visual_prefix_intermediate", 0) or config.intermediate_size
        )
        return VisualPrefix(
            dim=config.hidden_size, depth=depth, n_heads=n_heads, intermediate=intermediate
        )

    DynamicVLMClass = type(
        "VLM",
        (ParentLLMClass,),  # Inherit from the specific LLM class
        {
            "config_class": config_class,
            "__init__": __init__,
            "init_other_components": init_other_components,
            "_build_connector": _build_connector,
            "_build_audio_connector": _build_audio_connector,
            "_build_vision_model": _build_vision_model,
            "_build_visual_prefix": _build_visual_prefix,
        },
    )
    return DynamicVLMClass


def install_xmodal_masks(
    self: Any,
    attn2d: Tensor,
    image_block_ids: Tensor | None,
    labels: Tensor | None,
    query_block_ids: Tensor | None = None,
) -> Tensor:
    """Build the cross-modal-arm 4D mask(s) (plan 2026-06-10). Returns the
    tensor to pass downstream as attention_mask; for img2q_window additionally
    stashes the windowed mask on the in-window layers' attention modules
    (consumed by sdpa_xmodal_forward; decode steps shape-guard it away) and
    clears the stash on out-of-window layers. Module-level (like forward) so
    tests can call it unbound with a SimpleNamespace self; attached to the
    dynamic class in the assembly dict below."""
    mode = str(getattr(self.config, "cross_modal_mask_mode", "none") or "none")
    ignore_index = int(getattr(self.config, "ignore_index", -100))
    # Chat-delimiter ids the conversation preprocessor unmasks into the labels
    # (Qwen ChatML im_start/im_end/newline). Excluded from the prefix-boundary
    # search so a leading delimiter at position 0 cannot collapse the prefix to
    # empty (xmodal_mask._prefix). Set at load time in vlm.py.
    skip_ids = getattr(self.config, "cross_modal_prefix_skip_ids", None)
    if mode == "prefix_lm":
        return _xmodal_mask.build_cross_modal_mask(
            attn2d, None, labels, mode, ignore_index=ignore_index, prefix_skip_ids=skip_ids
        )
    if mode == "image_bidir":
        return _xmodal_mask.build_cross_modal_mask(
            attn2d, image_block_ids, labels, mode, ignore_index=ignore_index
        )
    if mode == "internal_query":
        if image_block_ids is None or query_block_ids is None:
            raise ValueError("internal_query requires image and query block IDs")
        mask = _xmodal_mask.build_internal_query_mask(attn2d, image_block_ids, query_block_ids)
        for layer in self.model.layers:
            layer.self_attn._xmodal_mask = mask
            # Cached text may read query memory, never the original image keys.
            layer.self_attn._xmodal_blocked_image_keys = image_block_ids.ge(0)
        return _xmodal_mask.build_base_mask(attn2d)
    if mode == "image_encoder":
        fused = _xmodal_mask.build_cross_modal_mask(
            attn2d, image_block_ids, labels, mode, ignore_index=ignore_index
        )
        isolated = _xmodal_mask.build_image_encoder_mask(
            attn2d, image_block_ids, text_reads_image=False
        )
        base = _xmodal_mask.build_base_mask(attn2d)
        num_layers = int(getattr(self.config, "vision_distill_transplant_num_layers", 0) or 0)
        if bool(getattr(self.config, "native_image_rope", False)) and not bool(
            getattr(self.config, "vision_distill_transplant", False)
        ):
            num_layers = len(self.model.layers)
        window = [int(x) for x in getattr(self.config, "cross_modal_mask_window", [])]
        fusion_start = int(getattr(self.config, "cross_modal_text_fusion_start_layer", 1) or 1)
        if num_layers <= 0 or window != [1, num_layers]:
            raise ValueError(
                "image_encoder requires cross_modal_mask.window == [1, "
                f"vision_distill_transplant_num_layers], got {window} and {num_layers}"
            )
        # Optional scalar gate g on text-query -> image-key attention, applied as
        # log(g) on those logits (g scales the image keys' unnormalized weights).
        # g=1 is the ordinary fused mask, g=0 is text isolated from the image at
        # every layer. A training-schedule knob (devtools/train_read_shock_control.py
        # sets it per step); generate() decode ignores it.
        gate = float(getattr(self.config, "cross_modal_text_image_gate", 1.0))
        if not 0.0 <= gate <= 1.0:
            raise ValueError(f"cross_modal_text_image_gate must be in [0, 1], got {gate}")
        if gate == 0.0:
            fusion_start = num_layers + 1
        text_image_bias = None
        if 0.0 < gate < 1.0:
            is_image = image_block_ids.ge(0)
            edges = fused & ~is_image[:, None, :, None] & is_image[:, None, None, :]
            text_image_bias = (edges, math.log(gate))
        # Training-throughput route (trainer.flex_attention): sparse BlockMasks
        # paired with the dense masks they reproduce; sdpa_xmodal_forward uses
        # one only while its dense partner is the layer's live override.
        flex = bool(getattr(self, "training", False)) and bool(
            getattr(self.config, "flex_attention_training", False)
        )
        fused_flex = isolated_flex = None
        if flex:
            fused_flex = _xmodal_mask.build_image_encoder_block_mask(
                fused, attn2d, image_block_ids, text_reads_image=True
            )
            if fusion_start > 1:
                isolated_flex = _xmodal_mask.build_image_encoder_block_mask(
                    isolated, attn2d, image_block_ids, text_reads_image=False
                )
        for idx, layer in enumerate(self.model.layers):
            in_transplant = idx < num_layers
            delayed = in_transplant and idx < fusion_start - 1
            layer.self_attn._xmodal_mask = isolated if delayed else fused if in_transplant else None
            layer.self_attn._xmodal_blocked_image_keys = image_block_ids.ge(0) if delayed else None
            gated = text_image_bias if in_transplant and not delayed else None
            layer.self_attn._xmodal_text_image_bias = gated
            # A BlockMask cannot carry the additive gate, so gated layers stay dense.
            layer.self_attn._xmodal_block_mask = (
                isolated_flex
                if delayed
                else fused_flex
                if in_transplant and gated is None
                else None
            )
        return base
    if mode == "reader_bottleneck":
        if image_block_ids is None:
            raise ValueError("reader_bottleneck requires image block IDs")
        isolated = _xmodal_mask.build_image_encoder_mask(
            attn2d, image_block_ids, text_reads_image=False
        )
        base = _xmodal_mask.build_base_mask(attn2d)
        blocked_image_keys = image_block_ids.ge(0)
        for layer in self.model.layers:
            # Native self-attention remains modality-isolated at every depth.
            # The separate reader deliberately ignores this override and uses
            # the returned causal base mask, so its configured layer window is
            # the only text-query -> image-memory route.
            layer.self_attn._xmodal_mask = isolated
            layer.self_attn._xmodal_blocked_image_keys = blocked_image_keys
        return base
    if mode == "delayed_vision":
        if image_block_ids is None:
            raise ValueError("delayed_vision requires image block IDs")
        base = _xmodal_mask.build_base_mask(attn2d)
        isolated = _xmodal_mask.build_delayed_vision_mask(attn2d, image_block_ids)
        window = [int(x) for x in getattr(self.config, "cross_modal_mask_window", [])]
        expected_window = [1, len(self.model.layers)]
        fusion_start = int(getattr(self.config, "cross_modal_text_fusion_start_layer", 1) or 1)
        if window != expected_window:
            raise ValueError(
                f"delayed_vision requires cross_modal_mask.window == {expected_window}, got {window}"
            )
        install_delayed_vision_entry_hooks(self)
        entry_mask = image_block_ids.ge(0).unsqueeze(-1)
        for idx, layer in enumerate(self.model.layers):
            delayed = idx < fusion_start - 1
            layer.self_attn._xmodal_mask = isolated if delayed else None
            layer.self_attn._xmodal_blocked_image_keys = image_block_ids.ge(0) if delayed else None
            layer._delayed_vision_entry_mask = entry_mask if delayed else None
        return base
    win = _xmodal_mask.build_cross_modal_mask(
        attn2d,
        image_block_ids,
        labels,
        mode,
        ignore_index=ignore_index,
        query_block_ids=query_block_ids,
        prefix_skip_ids=skip_ids,
    )
    base = _xmodal_mask.build_base_mask(attn2d)
    lo, hi = (int(x) for x in getattr(self.config, "cross_modal_mask_window", [1, 9]))
    for idx, layer in enumerate(self.model.layers):
        layer.self_attn._xmodal_mask = win if (lo - 1) <= idx <= (hi - 1) else None
    return base


def model_forward_with_mrope(self: Any, mrope_positions: Tensor | None, **kwargs: Any) -> Any:
    """Run the shared backbone with a scoped mixed-MRoPE position override."""
    self._set_mrope_positions(mrope_positions)
    try:
        return self.model(**kwargs)
    finally:
        self._set_mrope_positions(None)


def is_visual_expert_param(name: str) -> bool:
    """True iff a parameter name belongs to a visual-expert sibling or its gate
    (FFN `mlp_visual` / norm `norm_visual` / attention `proj_visual`, plus the
    per-expert sigmoid gates `expert_gate_*`). Single source of truth shared by
    train/set_trainable.py + train/grad_probe.py so the three experts get
    identical trainability / probe treatment. The sibling markers carry
    surrounding dots so they match the `<dotted-parent>.<sibling>.<weight>`
    parameter path and never a prefix like `visual_aux`/`visual_distill`;
    `expert_gate` matches the gate Linears. (Markers are inlined, not a module
    constant, so the static hub-export mirror copies this helper self-contained.)"""
    markers = (
        ".mlp_visual.",
        ".norm_visual.",
        ".proj_visual.",
        ".pre_attention_visual_ffn.",
        ".pre_attention_visual_ffn_layernorm.",
        "expert_gate",
        # nepacap F1: vision-pathway LoRA adapters (routed like the MoT untie).
        ".lora_A.",
        ".lora_B.",
        # Single-pass native source routing parameters.
        ".source_router.",
        "source_balance",
        ".multimodal_text_o_proj.",
        ".conditional_image_o_proj.",
        ".conditional_image_gate.",
        ".conditional_image_q_down.",
        ".conditional_image_q_up.",
        ".conditional_image_q_proj.",
        ".conditional_image_log_temperature",
        ".conditional_image_output_scale",
    )
    return any(m in name for m in markers)


class _RoutingSelectCache:
    """The last stashed routing mask and its boolean view."""

    mask: Tensor | None = None
    select: Tensor | None = None


def routing_select_mask(mask: Tensor) -> Tensor:
    """Boolean view of a {0, 1} routing mask, converted once per stashed mask.

    Every routed sublayer of a forward shares the same stashed mask tensor, so
    caching on identity turns one conversion per projection into one per forward.
    A compiled region fuses the conversion instead of tracing the cache.
    """
    if torch.compiler.is_compiling():
        return mask.bool()
    if _RoutingSelectCache.mask is not mask or _RoutingSelectCache.select is None:
        _RoutingSelectCache.mask = mask
        _RoutingSelectCache.select = mask.bool()
    return _RoutingSelectCache.select


class _PermuteRows(torch.autograd.Function):
    """Rows of ``x`` in ``order``. The backward gathers the gradient by the inverse
    permutation, where ``index_select``'s would scatter-add into a zero-filled
    tensor."""

    @staticmethod
    def forward(ctx: Any, x: Tensor, order: Tensor, inverse: Tensor) -> Tensor:
        ctx.save_for_backward(inverse)
        return x.index_select(0, order)

    @staticmethod
    def backward(ctx: Any, grad: Tensor) -> tuple[Tensor, None, None]:
        (inverse,) = ctx.saved_tensors
        return grad.index_select(0, inverse), None, None


class _RowGroupCache:
    """The last regrouped input of the row route, keyed on (input, route) identity."""

    key: tuple[Tensor, tuple[Tensor, ...], bool] | None = None
    grouped: Tensor | None = None


def group_rows(hidden_states: Tensor, route: tuple[Tensor, Tensor, Tensor, Tensor]) -> Tensor:
    """``hidden_states`` flattened to rows, text rows first, in route order.

    q/k/v read one input, so caching on identity regroups it once per layer
    instead of once per projection: one gather in forward, one in backward, and
    one saved copy instead of three. A compiled layer deduplicates the gathers
    itself instead of tracing the cache.
    """
    _, order, inverse, _ = route
    if torch.compiler.is_compiling():
        return _PermuteRows.apply(
            hidden_states.reshape(-1, hidden_states.shape[-1]), order, inverse
        )
    key = (hidden_states, route, torch.is_grad_enabled())
    cached, grouped = _RowGroupCache.key, _RowGroupCache.grouped
    if (
        cached is None
        or grouped is None
        or any(a is not b for a, b in zip(cached, key, strict=True))
    ):
        grouped = _PermuteRows.apply(
            hidden_states.reshape(-1, hidden_states.shape[-1]), order, inverse
        )
        _RowGroupCache.key, _RowGroupCache.grouped = key, grouped
    return grouped


def visual_row_route(mask: Tensor) -> tuple[Tensor, Tensor, Tensor, Tensor]:
    """A {0, 1} routing mask as a row permutation (trainer.routed_expert_rows).

    Returns ``(mask, order, inverse, text_rows)``: ``order`` lists the flattened
    text rows, then the routed rows, each in their original order; ``inverse``
    undoes it; ``text_rows`` is the text part of ``order``, whose length a
    compiled layer reads as a dynamic size rather than a constant. Counting the
    rows synchronizes with the host once per mask, outside any compiled layer.
    """
    rows = mask.reshape(-1).bool()
    order = torch.argsort(rows.to(torch.int32), stable=True)
    text_count = rows.numel() - int(rows.sum())
    inverse = torch.empty_like(order)
    inverse[order] = torch.arange(order.numel(), device=order.device)
    return mask, order, inverse, order[:text_count].clone()


def unpad_image_rows(features: Tensor, masks: Tensor, *, by_slice: bool) -> list[Tensor]:
    """Each image's valid rows of a padded (B, N, D) feature batch.

    Boolean indexing synchronizes with the host once per image, and its backward
    synchronizes again, stalling the backward pass before the image tower. With
    ``by_slice`` (training-throughput route trainer.slice_image_padding) the
    counts are read in one host transfer and suffix-padded rows are sliced off,
    which gives the same values and gradients; any other mask layout keeps the
    boolean index.
    """
    if by_slice:
        counts = masks.sum(1)
        prefix = torch.arange(masks.shape[1], device=masks.device)[None] < counts[:, None]
        stats = torch.cat((counts, prefix.eq(masks).all(1).long())).tolist()
        sizes, suffix_padded = stats[: len(masks)], stats[len(masks) :]
        if all(suffix_padded):
            return [row[:size] for row, size in zip(features, sizes, strict=True)]
    return [row[mask] for row, mask in zip(features, masks, strict=True)]


def autocast_activation(tensor: Tensor) -> Tensor:
    """Cast a floating activation to the active CUDA/CPU autocast dtype.

    Outside autocast (plain bf16/fp32 inference) this is the identity, so it only
    changes training runs that opt into ``trainer.autocast_activations``.
    """
    device_type = tensor.device.type
    if not tensor.is_floating_point() or not torch.is_autocast_enabled(device_type):
        return tensor
    return tensor.to(torch.get_autocast_dtype(device_type))


def _routed_expert_forward(self: Any, hidden_states: Tensor) -> Tensor:
    """Instance-level forward for a sublayer carrying a vision-specific sibling
    (EVEv2 / Mono-InternVL arXiv:2410.08202 / BREEN). Routes each token through
    the shared (text) computation (`_text_cls_forward`, the original unbound class
    forward) or its visual sibling (`_visual_sibling_attr`), blended by the
    per-token image mask stashed on the module by the causal forward, with an
    optional BREEN per-expert sigmoid gate (F.sigmoid(gate(x)) * out) on each
    path. Used identically by all three experts — FFN (`mlp`), norm
    (`input_layernorm`/`post_attention_layernorm`) and attention (`{q,k,v,o}_proj`)
    — because each is token-wise, so the (B, N, 1) mask broadcasts over every
    output dim. Training always runs BOTH paths (the mask is all-zero for
    text-only batches) so the visual sibling keeps a gradient every step —
    required so DeepSpeed ZeRO does not assert on uneven param participation
    across ranks; with no mask set (cached decode / eval text-only) only the
    shared path runs (bit-identical to baseline when ungated). The mask is a
    non-grad (B, N, 1) tensor that persists on the module across the
    forward+backward of a step, so gradient-checkpoint recompute reproduces the
    same routing."""
    if getattr(self, "_visual_rows_only", False) and self._visual_mask is not None:
        # Training-throughput route (trainer.tower_visual_rows_only): a separate
        # ARM-E tower routes every valid row to the visual sibling, and its padding
        # rows never reach a valid row or the output, so the frozen text path
        # would only feed discarded rows.
        visual_out = getattr(self, self._visual_sibling_attr)(hidden_states)
        if self._expert_gate:
            visual_out = torch.sigmoid(self.expert_gate_visual(hidden_states)) * visual_out
        return visual_out.to(torch.promote_types(visual_out.dtype, self._visual_mask.dtype))
    route = getattr(self, "_visual_row_route", None)
    if route is not None and route[0] is self._visual_mask:
        return _row_routed_expert_forward(self, hidden_states, route)
    text_out = self._text_cls_forward(self, hidden_states)
    gated = self._expert_gate
    if gated:
        # BREEN per-expert sigmoid gate on the shared (text) path; the visual
        # path is gated below with its own gate.
        text_out = torch.sigmoid(self.expert_gate_text(hidden_states)) * text_out
    mask = self._visual_mask
    if mask is None:
        return text_out
    if bool(getattr(self, "_visual_write_before_read", False)):
        # The visual sibling already ran in the decoder-layer pre-hook, before
        # self-attention formed image K/V. Keep the ordinary post-attention MLP
        # only on text rows so each route still executes exactly one FFN.
        return text_out * (1.0 - mask)
    visual_out = getattr(self, self._visual_sibling_attr)(hidden_states)
    if gated:
        visual_out = torch.sigmoid(self.expert_gate_visual(hidden_states)) * visual_out
    if getattr(self, "_route_by_select", False):
        # Training-throughput route (trainer.routed_expert_select): the {0, 1}
        # routing mask picks one finite output per row, so a select returns the
        # blend's exact values in one kernel instead of three, at the blend's
        # promoted dtype.
        selected = torch.where(routing_select_mask(mask), visual_out, text_out)
        return selected.to(torch.promote_types(selected.dtype, mask.dtype))
    return text_out * (1.0 - mask) + visual_out * mask


def _row_routed_expert_forward(
    self: Any, hidden_states: Tensor, route: tuple[Tensor, Tensor, Tensor, Tensor]
) -> Tensor:
    """Training-throughput route (trainer.routed_expert_rows) of
    _routed_expert_forward: each row runs only its own expert, instead of both
    experts on every row followed by a select. Rows are grouped by the route
    that _set_visual_mask computed for the current mask, and the outputs are put
    back in place. Per row this is the select's value up to GEMM kernel choice,
    and each expert's weight gradient sums the same rows' terms without the
    other expert's zeros. An expert with no rows still runs a zero-row GEMM, so
    its parameters get a zero gradient every step, as DDP and ZeRO require.
    """
    mask, order, inverse, text_rows = route
    shape = hidden_states.shape
    grouped = group_rows(hidden_states, route)
    text_in, visual_in = grouped.split([text_rows.shape[0], grouped.shape[0] - text_rows.shape[0]])
    text_out = self._text_cls_forward(self, text_in)
    visual_out = getattr(self, self._visual_sibling_attr)(visual_in)
    if self._expert_gate:
        text_out = torch.sigmoid(self.expert_gate_text(text_in)) * text_out
        visual_out = torch.sigmoid(self.expert_gate_visual(visual_in)) * visual_out
    out = _PermuteRows.apply(torch.cat((text_out, visual_out)), inverse, order)
    out = out.view(*shape[:-1], out.shape[-1])
    return out.to(torch.promote_types(out.dtype, mask.dtype))


class SharedDownVisualFFN(nn.Module):
    """Vision-specific SwiGLU features decoded by the text FFN down projection.

    The owning text MLP keeps ``down_proj``. This sibling intentionally carries
    only ``gate_proj`` and ``up_proj`` so checkpoints cannot silently recreate
    an independent visual residual writer.
    """

    def __init__(self, text_mlp: nn.Module) -> None:
        super().__init__()
        self.gate_proj = copy.deepcopy(text_mlp.gate_proj)
        self.up_proj = copy.deepcopy(text_mlp.up_proj)
        self.act_fn = text_mlp.act_fn

    def forward(self, hidden_states: Tensor) -> Tensor:
        return self.act_fn(self.gate_proj(hidden_states)) * self.up_proj(hidden_states)


def _shared_down_visual_ffn_forward(self: Any, hidden_states: Tensor) -> Tensor:
    """Route image rows through visual gate/up and the shared text down_proj."""
    text_out = self._text_cls_forward(self, hidden_states)
    mask = self._visual_mask
    if mask is None:
        return text_out
    visual_features = self.mlp_visual(hidden_states)
    visual_out = self.down_proj(visual_features)
    return text_out * (1.0 - mask) + visual_out * mask


def _install_shared_down_visual_ffn(module: nn.Module, sibling: nn.Module) -> None:
    """Attach the all-depth shared-residual-writer FFN route."""
    module.mlp_visual = sibling
    module._visual_mask = None
    module._visual_sibling_attr = "mlp_visual"
    module._expert_gate = False
    module._text_cls_forward = type(module).forward
    module.forward = _shared_down_visual_ffn_forward.__get__(module, type(module))
    module._visual_expert_installed = True
    module._visual_shared_down_projection = True


def _install_routed_sibling(
    module: nn.Module, sibling_attr: str, sibling: nn.Module, config: Any
) -> None:
    """Attach `sibling` (a same-class, same-shape vision copy supplied by the
    caller) under `module.<sibling_attr>`, build the optional BREEN sigmoid gate
    pair, and override `module.forward` to route per token (see
    _routed_expert_forward). The shared (text) weights keep their original
    parameter names so the HF backbone and any checkpoint still load unchanged;
    the sibling (and gates) are new keys that the checkpoint carries on reload and
    `_init_weights` materializes on a fresh build (visual_aux pattern). Caller
    guards idempotency via `_visual_expert_installed`."""
    setattr(module, sibling_attr, sibling)
    module._visual_mask = None
    module._visual_sibling_attr = sibling_attr
    # Per-expert sigmoid gate (BREEN, optional). Built on BOTH paths so checkpoint
    # shards have a module to load into; near-identity init is a fresh-build-only
    # step (init_visual_expert_gates). The gate consumes the module's INPUT, whose
    # width is `in_features` for a projection (o_proj differs from hidden_size) and
    # hidden_size for the FFN / norm.
    if bool(getattr(config, "visual_expert_gate", False)):
        gate_in = module.in_features if isinstance(module, nn.Linear) else int(config.hidden_size)
        module.expert_gate_text = nn.Linear(gate_in, 1)
        module.expert_gate_visual = nn.Linear(gate_in, 1)
        module._expert_gate = True
    else:
        module._expert_gate = False
    # The ORIGINAL (text) computation as the unbound class forward: calling it on
    # `self` runs only the shared weights and never recurses into the sibling or
    # this override.
    module._text_cls_forward = type(module).forward
    module.forward = _routed_expert_forward.__get__(module, type(module))
    module._visual_expert_installed = True


def _visual_expert_layer_idxs(model: Any, config: Any) -> list[int]:
    """0-based decoder-layer indices the experts attach to: `visual_expert_layers`
    if set (clamped to range), else every layer."""
    layers_cfg = getattr(config, "visual_expert_layers", None)
    n = len(model.layers)
    return list(range(n)) if not layers_cfg else [int(i) for i in layers_cfg if 0 <= int(i) < n]


def install_visual_experts(model: Any, config: Any) -> None:
    """Attach the per-decoder-layer modality-routed visual experts (spec
    2026-06-14) to a built LM backbone: any combination of the FFN expert
    (Mono-InternVL `mlp.mlp_visual`), the norm expert (EVEv2 modality-specific
    `input_layernorm`/`post_attention_layernorm`) and the attention expert (EVEv2
    modality-specific `{q,k,v,o}_proj`), each routed per token by the image+query
    mask, with the optional shared BREEN sigmoid gate. Independently toggled by
    config.visual_expert_{ffn,norm,attention} under the master config.visual_expert;
    `visual_expert_layers` selects the layers. The original sublayers keep their
    parameter names (HF backbone / checkpoint still load unchanged); the visual
    copies are siblings. Called from __init__ on BOTH the fresh-build and
    checkpoint-reload paths so the structure exists when weights land; the
    text->visual weight copy is a separate fresh-build-only step
    (init_visual_experts_from_text). Idempotent."""
    if not getattr(config, "visual_expert", False):
        return
    # Back-compat: checkpoints predating the ffn/norm/attention split carry only
    # `visual_expert` (= the old FFN toggle); default ffn True there so they
    # rebuild exactly the FFN expert. norm/attention default off (baseline).
    want_ffn = bool(getattr(config, "visual_expert_ffn", True))
    want_norm = bool(getattr(config, "visual_expert_norm", False))
    want_attn = bool(getattr(config, "visual_expert_attention", False))
    shared_down = bool(getattr(config, "visual_expert_shared_down_projection", False))
    if shared_down and not want_ffn:
        raise ValueError("shared visual down projection requires the Visual FFN expert")
    if shared_down and (want_norm or want_attn):
        raise ValueError("shared visual down projection requires shared norms and attention")
    if shared_down and bool(getattr(config, "visual_expert_gate", False)):
        raise ValueError("shared visual down projection does not support expert gates")
    if shared_down and (
        bool(getattr(config, "visual_expert_dual_ffn", False))
        or bool(getattr(config, "visual_expert_write_before_read", False))
        or bool(getattr(config, "visual_expert_serialized_write_read", False))
    ):
        raise ValueError(
            "shared visual down projection cannot stack with dual-FFN or reordered FFN schedules"
        )
    idxs = _visual_expert_layer_idxs(model, config)
    n = len(model.layers)
    ffn_mlps: list[nn.Module] = []
    routed: list[nn.Module] = []
    n_norm = n_attn = 0
    for i in idxs:
        layer = model.layers[i]
        # (module, sibling_attr, fresh same-class sibling). Fresh siblings are
        # built under meta during from_pretrained and materialized by
        # _init_weights on a fresh build or by the checkpoint shards on reload
        # (exactly like visual_aux_head). deepcopy gives a same-class, same-shape,
        # meta-safe clone for norm/projection modules whose __init__ signature is
        # not `(config)`.
        targets: list[tuple[nn.Module, str, nn.Module]] = []
        if want_ffn:
            mlp = layer.mlp
            if shared_down:
                if not getattr(mlp, "_visual_expert_installed", False):
                    _install_shared_down_visual_ffn(mlp, SharedDownVisualFFN(mlp))
                routed.append(mlp)
            else:
                targets.append((mlp, "mlp_visual", type(mlp)(config)))
            ffn_mlps.append(mlp)
        if want_norm:
            # EVEv2 modality-specific norms.
            for norm_attr in ("input_layernorm", "post_attention_layernorm"):
                norm = getattr(layer, norm_attr, None)
                if norm is not None:
                    targets.append((norm, "norm_visual", copy.deepcopy(norm)))
                    n_norm += 1
        if want_attn:
            # EVEv2 modality-specific attention: split ONLY the q/k/v/o projection
            # weights per token. RoPE, q_norm/k_norm, the causal/cross-modal mask
            # and the KV-cache are untouched, so the attention pattern is unchanged
            # — vision tokens just use the vision projection weights.
            attn = layer.self_attn
            shared_text_q = bool(getattr(config, "visual_expert_attention_shared_text_q", False))
            shared_text_k = bool(getattr(config, "visual_expert_attention_shared_text_k", False))
            shared_text_o = bool(getattr(config, "visual_expert_attention_shared_text_o", False))
            if shared_text_q and (shared_text_k or shared_text_o):
                raise ValueError("shared text Q cannot be combined with shared K/O")
            if shared_text_k and shared_text_o:
                raise ValueError("visual attention cannot share both text K and text O")
            projection_names = tuple(
                name
                for name in ("q_proj", "k_proj", "v_proj", "o_proj")
                if not (shared_text_k and name == "k_proj")
                and not (shared_text_o and name == "o_proj")
                and not (shared_text_q and name == "q_proj")
            )
            for proj_attr in projection_names:
                proj = getattr(attn, proj_attr, None)
                if proj is not None:
                    targets.append((proj, "proj_visual", copy.deepcopy(proj)))
                    n_attn += 1
        for module, sibling_attr, sibling in targets:
            if not getattr(module, "_visual_expert_installed", False):
                _install_routed_sibling(module, sibling_attr, sibling, config)
            routed.append(module)
    # Keep the FFN-expert list under its historical name (any external reference /
    # FFN-specific logic still works); the mask setter / init use the unified list.
    model._visual_expert_mlps = ffn_mlps
    model._visual_routed_modules = routed
    log.info(
        f"Installed visual experts on up to {len(idxs)}/{n} decoder layers "
        f"(ffn={len(ffn_mlps) if want_ffn else 0}, norm={n_norm}, attn_proj={n_attn}, "
        f"shared_down={shared_down}, gate={bool(getattr(config, 'visual_expert_gate', False))})."
    )


def _dual_visual_ffn_pre_hook(
    layer: nn.Module, args: tuple[Any, ...], kwargs: dict[str, Any]
) -> tuple[tuple[Any, ...], dict[str, Any]] | None:
    """Run the dedicated image FFN before same-layer attention forms K/V."""
    mask = getattr(layer.mlp, "_visual_mask", None)
    if mask is None:
        return None
    if args:
        hidden_states = args[0]
    elif "hidden_states" in kwargs:
        hidden_states = kwargs["hidden_states"]
    else:
        raise ValueError("dual-Visual-FFN decoder hook received no hidden states")
    normalized = layer.pre_attention_visual_ffn_layernorm(hidden_states)
    visual_delta = layer.pre_attention_visual_ffn(normalized)
    hidden_states = hidden_states + visual_delta * mask.to(visual_delta.dtype)
    if args:
        return (hidden_states, *args[1:]), kwargs
    return args, {**kwargs, "hidden_states": hidden_states}


def install_dual_visual_ffn(model: Any, config: Any) -> None:
    """Install the Stage-1 dual visual-writer block on configured image layers.

    Image rows execute a dedicated FFN residual before shared self-attention and
    the ordinary routed Visual FFN after attention. Text rows retain Qwen's
    original Attention -> FFN block. The pre-attention modules use the exact
    Stage-1 checkpoint names so strict transplant and save/reload are lossless.
    """
    if not bool(getattr(config, "visual_expert_dual_ffn", False)):
        return
    if not bool(getattr(config, "visual_expert", False)) or not bool(
        getattr(config, "visual_expert_ffn", False)
    ):
        raise ValueError("dual Visual FFNs require enabled Visual FFN experts")
    if not bool(getattr(config, "visual_expert_norm", False)):
        raise ValueError("dual Visual FFNs require visual norm experts")
    if bool(getattr(config, "visual_expert_gate", False)):
        raise ValueError("dual Visual FFNs do not support expert gates")
    if bool(getattr(config, "visual_expert_write_before_read", False)) or bool(
        getattr(config, "visual_expert_message_only", False)
    ):
        raise ValueError("dual Visual FFNs cannot be stacked with Visual-FFN WBR")
    if bool(getattr(config, "visual_expert_serialized_write_read", False)):
        raise ValueError("dual Visual FFNs cannot be stacked with serialized write/read")

    installed_layers: list[nn.Module] = []
    for idx in _visual_expert_layer_idxs(model, config):
        layer = model.layers[idx]
        if getattr(layer, "_dual_visual_ffn_installed", False):
            installed_layers.append(layer)
            continue
        if not hasattr(layer.mlp, "mlp_visual") or not hasattr(
            layer.post_attention_layernorm, "norm_visual"
        ):
            raise ValueError(
                f"dual Visual FFN found incomplete post-attention route at layer {idx}"
            )
        layer.pre_attention_visual_ffn = type(layer.mlp)(config)
        layer.pre_attention_visual_ffn_layernorm = type(layer.post_attention_layernorm)(
            config.hidden_size, eps=config.rms_norm_eps
        )
        layer.register_forward_pre_hook(_dual_visual_ffn_pre_hook, with_kwargs=True)
        layer._dual_visual_ffn_installed = True
        installed_layers.append(layer)
    model._dual_visual_ffn_layers = installed_layers
    log.info("Installed dual Visual FFNs on %d decoder layers.", len(installed_layers))


def _visual_write_before_read_pre_hook(
    layer: nn.Module, args: tuple[Any, ...], kwargs: dict[str, Any]
) -> tuple[tuple[Any, ...], dict[str, Any]] | None:
    """Expose the image FFN delta before the same layer forms attention K/V."""
    mlp = layer.mlp
    mask = getattr(mlp, "_visual_mask", None)
    if mask is None:
        return None
    if args:
        hidden_states = args[0]
    elif "hidden_states" in kwargs:
        hidden_states = kwargs["hidden_states"]
    else:
        raise ValueError("write-before-read decoder hook received no hidden states")
    visual_norm = layer.post_attention_layernorm.norm_visual
    visual_delta = mlp.mlp_visual(visual_norm(hidden_states))
    masked_delta = visual_delta * mask.to(visual_delta.dtype)
    hidden_states = hidden_states + masked_delta
    if bool(getattr(layer, "_visual_message_only", False)):
        layer._visual_message_only_delta = masked_delta
    if args:
        return (hidden_states, *args[1:]), kwargs
    return args, {**kwargs, "hidden_states": hidden_states}


def _visual_message_only_post_hook(
    layer: nn.Module, _args: tuple[Any, ...], output: Tensor | tuple[Any, ...]
) -> Tensor | tuple[Any, ...]:
    """Remove the direct FFN residual while retaining its attention-mediated effect."""
    delta = getattr(layer, "_visual_message_only_delta", None)
    layer._visual_message_only_delta = None
    if delta is None:
        return output
    if isinstance(output, tuple):
        return (output[0] - delta, *output[1:])
    return output - delta


def install_visual_write_before_read(model: Any, config: Any) -> None:
    """Move routed visual FFNs before same-layer attention, uniformly by layer.

    Text tokens retain Qwen's attention-then-FFN schedule. Image tokens instead
    receive their visual FFN residual first, making the updated representation
    available to text-query attention immediately. In message-only mode the FFN
    delta is then removed from the direct residual, retaining only its effect
    through Attention. Both options are parameter-free and checkpointed.
    """
    write_before_read = bool(getattr(config, "visual_expert_write_before_read", False))
    message_only = bool(getattr(config, "visual_expert_message_only", False))
    if message_only and not write_before_read:
        raise ValueError("message-only visual FFN requires write-before-read")
    if not write_before_read:
        return
    if not bool(getattr(config, "visual_expert", False)):
        raise ValueError("write-before-read requires visual experts")
    if not bool(getattr(config, "visual_expert_ffn", False)) or not bool(
        getattr(config, "visual_expert_norm", False)
    ):
        raise ValueError("write-before-read requires visual FFN and norm experts")
    if bool(getattr(config, "visual_expert_gate", False)):
        raise ValueError("write-before-read does not support gated visual experts")

    installed = 0
    for layer in model.layers:
        mlp = layer.mlp
        post_norm = layer.post_attention_layernorm
        if not hasattr(mlp, "mlp_visual"):
            continue
        if not hasattr(post_norm, "norm_visual"):
            raise ValueError("write-before-read found a visual FFN without its visual norm")
        if getattr(layer, "_visual_write_before_read_installed", False):
            installed += 1
            continue
        mlp._visual_write_before_read = True
        layer._visual_message_only = message_only
        layer._visual_message_only_delta = None
        layer.register_forward_pre_hook(_visual_write_before_read_pre_hook, with_kwargs=True)
        if message_only:
            layer.register_forward_hook(_visual_message_only_post_hook)
        layer._visual_write_before_read_installed = True
        installed += 1
    expected = len(_visual_expert_layer_idxs(model, config))
    if installed != expected:
        raise ValueError(
            f"write-before-read installed on {installed}/{expected} configured visual layers"
        )
    log.info(
        "Installed parameter-free visual write-before-read schedule on %d layers "
        "(message_only=%s).",
        installed,
        message_only,
    )


def _serialized_visual_write_read_forward(
    self: nn.Module,
    hidden_states: Tensor,
    attention_mask: Tensor | None = None,
    position_ids: LongTensor | None = None,
    past_key_values: Any | None = None,
    use_cache: bool | None = False,
    position_embeddings: tuple[Tensor, Tensor] | None = None,
    **kwargs: Any,
) -> Tensor:
    """Complete one image block before same-layer text queries read it.

    The writer call uses the ordinary image route without touching the cache.
    ARM-E retains visual K/V and text O for reading; legacy ARM-C reads through
    text FFN/norm instead of its visual siblings. Only writer outputs survive
    on image rows; only reader outputs survive on text rows. The reader owns
    the real autoregressive cache. No new parameters are introduced.
    """
    mask_owner = self.self_attn.q_proj if self._serialized_attention_writer else self.mlp
    image_mask = getattr(mask_owner, "_visual_mask", None)
    base_forward = self._serialized_visual_write_read_base_forward
    if image_mask is None or not bool(image_mask.any()):
        return base_forward(
            self,
            hidden_states,
            attention_mask=attention_mask,
            position_ids=position_ids,
            past_key_values=past_key_values,
            use_cache=use_cache,
            position_embeddings=position_embeddings,
            **kwargs,
        )

    writer_hidden = base_forward(
        self,
        hidden_states,
        attention_mask=attention_mask,
        position_ids=position_ids,
        past_key_values=None,
        use_cache=False,
        position_embeddings=position_embeddings,
        **kwargs,
    )
    image_rows = image_mask.bool()
    reader_input = torch.where(image_rows, writer_hidden, hidden_states)

    # ARM-C switches to text sublayers as in its original experiment. ARM-E
    # leaves all routes unchanged (empty routed tuple), isolating state timing.
    routed: tuple[nn.Module, ...] = self._serialized_visual_write_read_routed_modules
    previous_masks = [getattr(module, "_visual_mask", None) for module in routed]
    try:
        for module in routed:
            module._visual_mask = None
        reader_hidden = base_forward(
            self,
            reader_input,
            attention_mask=attention_mask,
            position_ids=position_ids,
            past_key_values=past_key_values,
            use_cache=use_cache,
            position_embeddings=position_embeddings,
            **kwargs,
        )
    finally:
        for module, mask in zip(routed, previous_masks, strict=True):
            module._visual_mask = mask
    return torch.where(image_rows, writer_hidden, reader_hidden)


def install_serialized_visual_write_read(model: Any, config: Any) -> None:
    """Install an all-layer, parameter-shared image-write-then-text-read schedule."""
    if not bool(getattr(config, "visual_expert_serialized_write_read", False)):
        return
    if not bool(getattr(config, "visual_expert", False)):
        raise ValueError("serialized write/read requires visual experts")
    attention_writer = bool(getattr(config, "visual_expert_attention", False))
    if attention_writer:
        if bool(getattr(config, "visual_expert_ffn", False)) or bool(
            getattr(config, "visual_expert_norm", False)
        ):
            raise ValueError("serialized ARM-E requires shared FFN and norms")
        if getattr(config, "source_routed_attention_mode", "none") not in (None, "none"):
            raise ValueError("serialized ARM-E cannot stack with a separate reader")
    elif not bool(getattr(config, "visual_expert_ffn", False)) or not bool(
        getattr(config, "visual_expert_norm", False)
    ):
        raise ValueError("serialized write/read requires ARM-E or Visual FFN and norm experts")
    if bool(getattr(config, "visual_expert_role_separated_attention", False)):
        raise ValueError("serialized write/read cannot use role-separated attention")
    if bool(getattr(config, "visual_expert_write_before_read", False)) or bool(
        getattr(config, "visual_expert_message_only", False)
    ):
        raise ValueError("serialized write/read cannot be stacked with Visual-FFN WBR")
    if bool(getattr(config, "visual_expert_gate", False)):
        raise ValueError("serialized write/read does not support expert gates")
    if getattr(config, "visual_expert_layers", None):
        raise ValueError("serialized write/read is an all-layer schedule")

    for index, layer in enumerate(model.layers):
        if getattr(layer, "_serialized_visual_write_read_installed", False):
            continue
        # ARM-E retains its original visual K/V and text O in the reader call:
        # only the depth of the supplied image state changes. Legacy ARM-C
        # intentionally switches its Visual FFN/norm route to text sublayers.
        routed = (
            ()
            if attention_writer
            else (layer.input_layernorm, layer.post_attention_layernorm, layer.mlp)
        )
        if any(not getattr(module, "_visual_expert_installed", False) for module in routed):
            raise ValueError(
                f"serialized write/read found incomplete Visual FFN/norm routing at layer {index}"
            )
        layer._serialized_attention_writer = attention_writer
        layer._serialized_visual_write_read_base_forward = type(layer).forward
        layer._serialized_visual_write_read_routed_modules = routed
        layer.forward = _serialized_visual_write_read_forward.__get__(layer, type(layer))
        layer._serialized_visual_write_read_installed = True
    model._serialized_visual_write_read_layers = list(model.layers)
    log.info(
        "Installed parameter-shared serialized visual write/read in all %d layers.",
        len(model.layers),
    )


def init_visual_experts_from_text(model: Any) -> None:
    """Fresh-build only: copy each routed sublayer's shared (text) weights into
    its visual sibling so the sibling starts identical and diverges from there
    (Mono-InternVL init-from-LLM / EVEv2 modality-specific init). Makes enabling
    an expert a step-0 no-op (modulo the optional gate). No-op when no experts
    installed."""
    count = 0
    for module in getattr(model, "_visual_routed_modules", []):
        sibling_attr = getattr(module, "_visual_sibling_attr", None)
        if sibling_attr is None:
            # nepacap F1: a LoRA-routed module shares _visual_routed_modules but
            # carries no MoT sibling (its adapter is init'd by init_visual_lora).
            continue
        # Only the shared (text) sublayer weights — exclude the visual sibling
        # itself AND the per-expert sigmoid gates (expert_gate_*), which the plain
        # sibling does not have.
        sibling = getattr(module, sibling_attr)
        sibling_keys = set(sibling.state_dict())
        text_sd = {
            k: v
            for k, v in module.state_dict().items()
            if not k.startswith(f"{sibling_attr}.")
            and not k.startswith("expert_gate")
            and k in sibling_keys
        }
        sibling.load_state_dict(text_sd)
        count += 1
    for layer in getattr(model, "_dual_visual_ffn_layers", []):
        text_mlp = {
            key: value
            for key, value in layer.mlp.state_dict().items()
            if not key.startswith("mlp_visual.") and not key.startswith("expert_gate")
        }
        layer.pre_attention_visual_ffn.load_state_dict(text_mlp)
        with torch.no_grad():
            layer.pre_attention_visual_ffn_layernorm.weight.copy_(
                layer.post_attention_layernorm.weight
            )
        count += 2
    if count:
        log.info(f"Initialized {count} visual-expert siblings from their text weights.")


def _resolve_target_submodule(layer: nn.Module, attr: str) -> nn.Module | None:
    """Locate a LoRA target leaf (e.g. 'q_proj' under self_attn, 'gate_proj' under
    mlp) inside a decoder layer. Returns None if not found."""
    for parent_attr in ("self_attn", "mlp"):
        parent = getattr(layer, parent_attr, None)
        if parent is not None and hasattr(parent, attr):
            return getattr(parent, attr)
    return None


def _routed_lora_forward(self: Any, hidden_states: Tensor) -> Tensor:
    """Instance-level forward for a Linear carrying a vision-pathway LoRA adapter
    (nepacap F1). The SHARED (frozen) base projection runs for EVERY token via the
    original unbound class forward (`_lora_base_forward`); IMAGE tokens ALSO get the
    low-rank delta (alpha/rank)*B(A(x)) added, blended by the per-token image mask
    stashed on the module by the causal forward (`_visual_mask`, the SAME mask the
    MoT untie uses). Text tokens (mask 0) are bit-identical to the frozen base; with
    no mask set (eval / cached text-only decode) only the base runs. `lora_B` is
    zero-initialized so at step 0 the delta is 0 and the forward == frozen base. The
    mask persists on the module across forward+backward so gradient-checkpoint
    recompute reproduces the routing (identical guarantee to _routed_expert_forward)."""
    base_out = self._lora_base_forward(self, hidden_states)
    mask = self._visual_mask
    if mask is None:
        return base_out
    adapter_input = (
        self._visual_source
        if self._visual_lora_input_conditioned and self._visual_source is not None
        else hidden_states
    )
    delta = self.lora_B(self.lora_A(adapter_input)) * self.lora_scaling
    return base_out + delta * mask


def _install_routed_lora(
    module: nn.Module,
    rank: int,
    alpha: int,
    *,
    condition_on_input: bool = False,
    use_rslora: bool = False,
) -> None:
    """Attach a routed LoRA adapter (lora_A / lora_B, no bias) to a Linear `module`
    and override its forward to add the image-routed low-rank delta (see
    _routed_lora_forward). The base weight keeps its original parameter name so the
    HF backbone / checkpoint load unchanged; lora_A/lora_B are new keys the
    checkpoint carries on reload and init_visual_lora materializes on a fresh build.
    Idempotent via `_visual_lora_installed`."""
    if getattr(module, "_global_lora_installed", False):
        raise ValueError("routed visual/audio LoRA cannot overlap global LoRA")
    if getattr(module, "_text_query_lora_installed", False):
        raise ValueError("routed visual/audio LoRA cannot overlap text-query LoRA")
    in_f = int(module.in_features)
    out_f = int(module.out_features)
    module.lora_A = nn.Linear(in_f, rank, bias=False)
    module.lora_B = nn.Linear(rank, out_f, bias=False)
    module.lora_scaling = float(alpha) / (float(rank) ** 0.5 if use_rslora else float(rank))
    module.lora_use_rslora = bool(use_rslora)
    module._visual_mask = None
    module._visual_source = None
    module._visual_lora_input_conditioned = condition_on_input
    module._lora_base_forward = type(module).forward
    module.forward = _routed_lora_forward.__get__(module, type(module))
    module._visual_lora_installed = True


def _global_lora_forward(self: Any, hidden_states: Tensor) -> Tensor:
    """Apply one shared low-rank delta to every token without routing."""
    if hidden_states.dtype == torch.float32 and self.weight.dtype == torch.float32:
        # Gate/export parity path: evaluate the exact fp32 effective matrix the
        # fold writes. This avoids a purely operation-order discrepancy between
        # W(x)+B(A(x)) and (W+BA)(x) accumulating over the full decoder.
        effective = self.weight + self.lora_scaling * (self.lora_B.weight @ self.lora_A.weight)
        return nn.functional.linear(hidden_states, effective, self.bias)
    return self._lora_base_forward(self, hidden_states) + (
        self.lora_B(self.lora_A(hidden_states)) * self.lora_scaling
    )


def _install_global_lora(module: nn.Module, rank: int, alpha: int) -> None:
    if getattr(module, "_global_lora_installed", False):
        return
    if getattr(module, "_visual_lora_installed", False):
        raise ValueError("global LoRA cannot overlap a routed visual/audio LoRA")
    if getattr(module, "_text_query_lora_installed", False):
        raise ValueError("global LoRA cannot overlap text-query LoRA")
    module.lora_A = nn.Linear(int(module.in_features), rank, bias=False)
    module.lora_B = nn.Linear(rank, int(module.out_features), bias=False)
    module.lora_scaling = float(alpha) / float(rank)
    module._lora_base_forward = type(module).forward
    module.forward = _global_lora_forward.__get__(module, type(module))
    module._global_lora_installed = True


def install_global_lora(model: Any, config: Any) -> None:
    """Install ordinary LoRA on every selected projection in every decoder layer."""
    if not bool(getattr(config, "global_lora", False)):
        return
    rank = int(getattr(config, "global_lora_rank", 128) or 128)
    alpha = int(getattr(config, "global_lora_alpha", 128) or 128)
    targets = list(
        getattr(config, "global_lora_targets", None)
        or ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]
    )
    installed: list[nn.Module] = []
    for i, layer in enumerate(model.layers):
        for attr in targets:
            module = _resolve_target_submodule(layer, attr)
            if module is None or not isinstance(module, nn.Linear):
                raise ValueError(f"global LoRA target {attr!r} missing on decoder layer {i}")
            if getattr(module, "_visual_expert_installed", False):
                raise ValueError("global LoRA cannot overlap a routed visual expert")
            _install_global_lora(module, rank, alpha)
            installed.append(module)
    model._global_lora_modules = installed
    log.info(
        f"Installed global LoRA (rank={rank}, alpha={alpha}) on {len(installed)} "
        f"shared Linear sublayers across {len(model.layers)} decoder layers."
    )


def _text_query_lora_forward(self: Any, hidden_states: Tensor) -> Tensor:
    """Add a low-rank delta only to text-token query projections.

    During a multimodal prefill, ``_text_query_image_mask`` is one on image rows,
    so those rows remain bit-identical to the frozen base projection and every
    other row receives the adapter. During cached autoregressive decode the mask
    is ``None`` because the one new row is necessarily text; the adapter therefore
    remains active. Zero-initialized B makes installation an exact step-0 identity.
    """
    base_out = self._text_lora_base_forward(self, hidden_states)
    delta = self.text_lora_B(self.text_lora_A(hidden_states)) * self.text_lora_scaling
    image_mask = self._text_query_image_mask
    if image_mask is None:
        return base_out + delta
    return base_out + delta * (1.0 - image_mask)


def _install_text_query_lora(module: nn.Module, rank: int, alpha: int) -> None:
    """Attach one text-routed LoRA to a query projection without stacking adapters."""
    if getattr(module, "_text_query_lora_installed", False):
        return
    if getattr(module, "_visual_expert_installed", False):
        raise ValueError("text-query LoRA cannot overlap a routed visual attention expert")
    if getattr(module, "_visual_lora_installed", False):
        raise ValueError("text-query LoRA cannot overlap routed visual/audio LoRA")
    if getattr(module, "_global_lora_installed", False):
        raise ValueError("text-query LoRA cannot overlap global LoRA")
    module.text_lora_A = nn.Linear(int(module.in_features), rank, bias=False)
    module.text_lora_B = nn.Linear(rank, int(module.out_features), bias=False)
    module.text_lora_scaling = float(alpha) / float(rank)
    module._text_query_image_mask = None
    module._text_lora_base_forward = type(module).forward
    module.forward = _text_query_lora_forward.__get__(module, type(module))
    module._text_query_lora_installed = True


def install_text_query_lora(model: Any, config: Any) -> None:
    """Install the same Q-only text reader adapter in every decoder layer."""
    if not bool(getattr(config, "text_query_lora", False)):
        return
    rank = int(getattr(config, "text_query_lora_rank", 8) or 8)
    alpha = int(getattr(config, "text_query_lora_alpha", rank) or rank)
    if rank <= 0 or alpha <= 0:
        raise ValueError("text-query LoRA rank and alpha must be positive")
    modules: list[nn.Module] = []
    for i, layer in enumerate(model.layers):
        module = _resolve_target_submodule(layer, "q_proj")
        if module is None or not isinstance(module, nn.Linear):
            raise ValueError(f"text-query LoRA q_proj missing on decoder layer {i}")
        _install_text_query_lora(module, rank, alpha)
        modules.append(module)
    model._text_query_lora_modules = modules
    log.info(
        f"Installed text-query LoRA (rank={rank}, alpha={alpha}) on q_proj in all "
        f"{len(modules)} decoder layers."
    )


def init_text_query_lora(model: Any) -> None:
    """Materialize fresh text-query adapters with standard identity LoRA init."""
    import math

    count = 0
    for module in getattr(model, "_text_query_lora_modules", []):
        if not getattr(module, "_text_query_lora_installed", False):
            continue
        dev = next(
            (p.device for p in module.parameters() if p.device.type != "meta"),
            torch.device("cpu"),
        )
        a, b = module.text_lora_A, module.text_lora_B
        a.weight = nn.Parameter(torch.empty(a.weight.shape, dtype=a.weight.dtype, device=dev))
        nn.init.kaiming_uniform_(a.weight, a=math.sqrt(5))
        b.weight = nn.Parameter(torch.zeros(b.weight.shape, dtype=b.weight.dtype, device=dev))
        count += 1
    if count:
        log.info(f"Initialized {count} text-query LoRA adapters (Kaiming-A, zero-B).")


def _cross_modal_logit_factors(
    attention: nn.Module,
    query_states: Tensor,
    key_states: Tensor,
    key_image_mask: Tensor,
    query_image_mask: Tensor,
    *,
    force: bool = False,
) -> tuple[Tensor, Tensor] | None:
    q_weight = getattr(attention, "cross_modal_logit_q", None)
    k_weight = getattr(attention, "cross_modal_logit_k", None)
    if q_weight is None or k_weight is None:
        return None
    if (
        force
        and k_weight.requires_grad
        and not bool(getattr(attention, "_cross_modal_logit_activation_hook", False))
    ):

        def _activate_after_first_gradient(gradient: Tensor) -> Tensor:
            attention._cross_modal_logit_active = True
            return gradient

        k_weight.register_hook(_activate_after_first_gradient)
        attention._cross_modal_logit_activation_hook = True
    if not force and not bool(getattr(attention, "_cross_modal_logit_active", False)):
        initial_version = int(getattr(attention, "_cross_modal_logit_initial_version", -1))
        if int(k_weight._version) == initial_version:
            return None
        attention._cross_modal_logit_active = True

    if bool(getattr(attention, "cross_modal_logit_headwise", False)):
        if q_weight.ndim != 3 or k_weight.ndim != 3:
            raise ValueError("headwise cross-modal logit factors must be rank-3")
        if query_states.shape[1] != q_weight.shape[0]:
            raise ValueError("headwise query factor count does not match query heads")
        key_factor = k_weight
        if key_states.shape[1] != key_factor.shape[0]:
            if key_states.shape[1] % key_factor.shape[0] != 0:
                raise ValueError("headwise key factor count does not divide key heads")
            key_factor = key_factor.repeat_interleave(
                key_states.shape[1] // key_factor.shape[0], dim=0
            )
        query_low = torch.einsum("bhqd,hrd->bhqr", query_states.float(), q_weight.float())
        key_low = torch.einsum("bhkd,hrd->bhkr", key_states.float(), key_factor.float())
        query_low = query_low * (~query_image_mask)[:, None, :, None].to(query_low.dtype)
        key_low = key_low * key_image_mask[:, None, :, None].to(key_low.dtype)
        return query_low, key_low

    if key_states.shape[1] != query_states.shape[1]:
        key_states = repeat_kv(key_states, int(attention.num_key_value_groups))
    batch, heads, query_length, head_dim = query_states.shape
    key_length = int(key_states.shape[-2])
    query_flat = query_states.transpose(1, 2).reshape(batch, query_length, heads * head_dim)
    key_flat = key_states.transpose(1, 2).reshape(batch, key_length, heads * head_dim)
    query_low = nn.functional.linear(query_flat.float(), q_weight.float())
    key_low = nn.functional.linear(key_flat.float(), k_weight.float())
    query_low = query_low * (~query_image_mask).unsqueeze(-1).to(query_low.dtype)
    key_low = key_low * key_image_mask.unsqueeze(-1).to(key_low.dtype)
    return query_low, key_low


def _cross_modal_logit_delta(
    attention: nn.Module,
    query_states: Tensor,
    key_states: Tensor,
    key_image_mask: Tensor,
    query_image_mask: Tensor,
    *,
    force: bool = False,
) -> Tensor | None:
    """Low-rank bias restricted to text-query x image-key logits.

    Q and repeated K heads are flattened per token, so the learned content
    matcher emits one shared token-selection bias while every native head keeps
    its original QK score. The runtime path remains absent until the zero-init K
    factor receives its first optimizer update; ``force`` keeps the distillation
    objective graph-connected at initialization.
    """
    factors = _cross_modal_logit_factors(
        attention,
        query_states,
        key_states,
        key_image_mask,
        query_image_mask,
        force=force,
    )
    if factors is None:
        return None
    query_low, key_low = factors
    if query_low.ndim == 4:
        if key_low.shape[1] != query_low.shape[1]:
            key_low = repeat_kv(key_low, int(attention.num_key_value_groups))
        return torch.matmul(query_low, key_low.transpose(2, 3)) * float(
            attention.cross_modal_logit_scaling
        )
    delta = torch.matmul(query_low, key_low.transpose(1, 2))
    return (delta * float(attention.cross_modal_logit_scaling)).unsqueeze(1)


def _cross_modal_logit_augmented_qkv(
    attention: nn.Module,
    query_states: Tensor,
    key_states: Tensor,
    value_states: Tensor,
    key_image_mask: Tensor,
    query_image_mask: Tensor,
) -> tuple[Tensor, Tensor, Tensor]:
    """Encode the shared token-selection bias as extra Q/K dimensions.

    This is algebraically the same logit-only update as
    ``_cross_modal_logit_delta`` but avoids a differentiable broadcast attention
    mask, which CUDA's memory-efficient SDPA backward does not support. Repeating
    KV heads changes no native score; the appended factors add only the intended
    text-query x image-key scalar before softmax.
    """
    factors = _cross_modal_logit_factors(
        attention,
        query_states,
        key_states,
        key_image_mask,
        query_image_mask,
    )
    if factors is None:
        return query_states, key_states, value_states
    query_low, key_low = factors
    if query_low.ndim == 4:
        query_extra = query_low.to(query_states.dtype)
        key_extra = key_low * (
            float(attention.cross_modal_logit_scaling) / float(attention.scaling)
        )
        return (
            torch.cat((query_states, query_extra), dim=-1),
            torch.cat((key_states, key_extra.to(key_states.dtype)), dim=-1),
            value_states,
        )
    query_heads = int(query_states.shape[1])
    key_heads = int(key_states.shape[1])
    query_extra = query_low[:, None].expand(-1, query_heads, -1, -1).to(query_states.dtype)
    key_extra = key_low[:, None].expand(-1, key_heads, -1, -1)
    key_extra = key_extra * (float(attention.cross_modal_logit_scaling) / float(attention.scaling))
    key_extra = key_extra.to(key_states.dtype)
    return (
        torch.cat((query_states, query_extra), dim=-1),
        torch.cat((key_states, key_extra), dim=-1),
        value_states,
    )


def _cross_modal_value_masks(
    attention: nn.Module,
    *,
    batch_size: int,
    query_length: int,
    key_length: int,
    device: torch.device,
) -> tuple[Tensor | None, Tensor]:
    """Advance the image-key mask alongside the attention KV cache.

    ``_cross_modal_value_image_mask`` describes only the rows in the current
    call. During cached decoding those rows are newly generated text, while the
    image values live in the prefix cache. The detached cache here carries only
    booleans and mirrors that prefix length; it never stores or changes hidden
    states, K, or V.
    """
    current = attention._cross_modal_value_image_mask
    if current is not None:
        expected = (batch_size, query_length, 1)
        if tuple(current.shape) != expected:
            raise ValueError(
                f"cross-modal value image mask {tuple(current.shape)} does not match {expected}"
            )
        current = current.squeeze(-1).to(device=device, dtype=torch.bool)

    past_length = key_length - query_length
    if past_length < 0:
        raise ValueError("cross-modal value adapter saw fewer keys than queries")
    if past_length == 0:
        # New sequence (including generation prefill): discard any mask retained
        # by an earlier independent call on the same model instance.
        prefix = None
    else:
        prefix = attention._cross_modal_value_cached_key_mask
        if prefix is None:
            prefix = torch.zeros(batch_size, past_length, dtype=torch.bool, device=device)
        else:
            prefix = prefix.to(device=device)
            if prefix.shape[0] != batch_size:
                if batch_size % prefix.shape[0] != 0:
                    raise ValueError("cross-modal value cache-mask batch does not divide KV batch")
                prefix = prefix.repeat_interleave(batch_size // prefix.shape[0], dim=0)
            if prefix.shape[1] != past_length:
                raise ValueError(
                    "cross-modal value cache-mask length does not match the KV-cache prefix: "
                    f"{prefix.shape[1]} != {past_length}"
                )

    current_keys = (
        current
        if current is not None
        else torch.zeros(batch_size, query_length, dtype=torch.bool, device=device)
    )
    key_mask = current_keys if prefix is None else torch.cat((prefix, current_keys), dim=1)
    attention._cross_modal_value_cached_key_mask = key_mask.detach()
    query_image_mask = current_keys
    if not bool(key_mask.any()):
        return None, query_image_mask
    return key_mask, query_image_mask


def _source_routed_allowed_mask(
    attention: nn.Module,
    attention_mask: Tensor | None,
    *,
    batch_size: int,
    query_length: int,
    key_length: int,
    device: torch.device,
) -> tuple[Tensor, Tensor]:
    """Resolve the effective xmodal mask as allowed bool + additive mask."""
    override = getattr(attention, "_xmodal_mask", None)
    used_override = False
    if (
        override is not None
        and attention_mask is not None
        and override.shape[-2:] == (query_length, key_length)
    ):
        attention_mask = override
        used_override = True
    blocked = getattr(attention, "_xmodal_blocked_image_keys", None)
    internal_query = getattr(attention.config, "cross_modal_mask_mode", "none") == "internal_query"
    if blocked is not None and not internal_query:
        raise ValueError("source-routed attention does not support delayed-fusion masks")

    if attention_mask is None:
        past_length = key_length - query_length
        query_positions = torch.arange(query_length, device=device) + past_length
        key_positions = torch.arange(key_length, device=device)
        allowed = (key_positions[None, :] <= query_positions[:, None])[None, None]
        allowed = allowed.expand(batch_size, 1, query_length, key_length)
    elif attention_mask.dtype == torch.bool:
        allowed = attention_mask.to(device=device)
    else:
        attention_mask = attention_mask.to(device=device)
        allowed = attention_mask.float() > -1.0e4
    if blocked is not None and not used_override:
        if blocked.shape[0] != batch_size:
            if batch_size % blocked.shape[0]:
                raise ValueError("internal-query mask batch does not divide decode batch")
            blocked = blocked.repeat_interleave(batch_size // blocked.shape[0], dim=0)
        if blocked.shape[-1] > key_length:
            raise ValueError("internal-query mask exceeds cache length")
        blocked = nn.functional.pad(blocked, (0, key_length - blocked.shape[-1]))
        allowed = allowed & ~blocked[:, None, None, :]
    additive = torch.zeros(allowed.shape, dtype=torch.float32, device=device).masked_fill(
        ~allowed, torch.finfo(torch.float32).min
    )
    return allowed, additive


def _joint_mass_separate_sources(
    attention: Any,
    queries: Tensor,
    keys: Tensor,
    values: Tensor,
    allowed: Tensor,
    key_image_mask: Tensor,
    query_image_mask: Tensor,
    input_shape: Any,
    dropout: float,
) -> tuple[Tensor, None]:
    """R-SEP's two paths under the native joint softmax (the joint-mass control).

    The native mixed read's one softmax over every allowed key, applied to the values
    split by source: V on text keys (zero on image keys) gives the joint softmax's
    text part sum_T p_j v_j, and V on image keys gives its image part sum_I p_j v_j.
    Each runs as one ordinary-width SDPA over the same mask, so both use the same
    normalization, the joint one. Text queries write the text part through the
    native O and the image part through the reader W_O, which is alpha_T * R-SEP's
    text message and alpha_I * R-SEP's image message (alpha the joint softmax mass
    of each source), so it differs from R-SEP only in that normalization. Image rows
    write both parts through the native O: under the image_encoder mask their text
    part is exactly zero and the sum is N-dist's read. A zero W_O leaves text rows
    the joint softmax's text part alone.
    """
    image_keys = key_image_mask[:, None, :, None]
    text_part, image_part = (
        nn.functional.scaled_dot_product_attention(
            queries,
            keys,
            source,
            attn_mask=allowed,
            dropout_p=dropout,
            scale=attention.scaling,
            is_causal=False,
        )
        .transpose(1, 2)
        .contiguous()
        .reshape(*input_shape, -1)
        for source in (values.masked_fill(image_keys, 0.0), values.masked_fill(~image_keys, 0.0))
    )
    image_rows = query_image_mask.unsqueeze(-1)
    native_output = attention.o_proj(text_part + torch.where(image_rows, image_part, 0.0))
    image_delta = attention.conditional_image_o_proj(image_part)
    return native_output + torch.where(image_rows, 0.0, image_delta), None


def _source_routed_attention_forward(
    self: Any,
    hidden_states: Tensor,
    position_embeddings: tuple[Tensor, Tensor],
    attention_mask: Tensor | None,
    past_key_values: Any | None = None,
    **kwargs: Any,
) -> tuple[Tensor, Tensor | None]:
    """Native source routing over shared Q/K/V projections and cache.

    ``balanced`` learns a per-head coefficient on the exact image/text key-count
    correction. ``query_router`` uses a sparse top-k decision plus a continuous
    selected gate: routed text-query heads see image keys only while every other
    query/head keeps ordinary native attention. ``multimodal_text_o`` changes
    only the output basis used by image-conditioned text queries.
    ``conditional_image_reader`` augments V so the same softmax returns both the
    mixed message and its image contribution. It can either normalize away the
    native image mass or preserve that QK relevance signal. An optional dense
    query gate calibrates the normalized message without dropping heads.
    Separate-sources mode instead uses two ordinary-width SDPAs: text-only
    through native O and image-only through independent O, preserving image rows.
    Reuse-visual-O mode uses the existing image-construction O for reading too,
    without allocating another output projection.
    Its optional content-only image read removes RoPE only on text->image edges,
    keeping pre-RoPE image K and rotated text K in the same ordinary-size cache.
    """
    input_shape = hidden_states.shape[:-1]
    hidden_shape = (*input_shape, -1, self.head_dim)
    query_projection = self.q_proj(hidden_states)
    query_states = self.q_norm(query_projection.view(hidden_shape)).transpose(1, 2)
    key_states = self.k_norm(self.k_proj(hidden_states).view(hidden_shape)).transpose(1, 2)
    value_states = self.v_proj(hidden_states).view(hidden_shape).transpose(1, 2)
    content_queries, content_keys = query_states, key_states
    cos, sin = position_embeddings
    query_states, key_states = apply_rotary_pos_emb(query_states, key_states, cos, sin)
    reader_queries = None
    if self._source_conditional_reuse_visual_q:
        reader_queries = self.q_norm(
            self.q_proj.proj_visual(hidden_states).view(hidden_shape)
        ).transpose(1, 2)
        if not self._source_conditional_content_only_image_read:
            reader_queries, _ = apply_rotary_pos_emb(reader_queries, content_keys, cos, sin)
    elif hasattr(self, "conditional_image_q_proj"):
        reader_queries = self.q_norm(
            self.conditional_image_q_proj(hidden_states).view(hidden_shape)
        ).transpose(1, 2)
        if not self._source_conditional_content_only_image_read:
            reader_queries, _ = apply_rotary_pos_emb(reader_queries, content_keys, cos, sin)
    elif hasattr(self, "conditional_image_q_down"):
        delta = self.conditional_image_q_up(self.conditional_image_q_down(hidden_states))
        reader_queries = self.q_norm((query_projection + delta).view(hidden_shape)).transpose(1, 2)
        if not self._source_conditional_content_only_image_read:
            reader_queries, _ = apply_rotary_pos_emb(reader_queries, content_keys, cos, sin)
    image_read_values = value_states
    precomputed_read = (
        self._source_precomputed_mode != "none" and not self._source_precompute_running
    )
    alternate_read = (
        self._source_conditional_text_kv_image_read
        or self._source_cross_layer_read
        or precomputed_read
    )
    if alternate_read:
        past_length = (
            int(past_key_values.get_seq_length(self.layer_idx))
            if past_key_values is not None
            else 0
        )
        key_image_mask, query_image_mask = _cross_modal_value_masks(
            self,
            batch_size=int(hidden_states.shape[0]),
            query_length=int(hidden_states.shape[1]),
            key_length=past_length + int(key_states.shape[-2]),
            device=hidden_states.device,
        )
        has_image_rows = self._cross_modal_value_image_mask is not None and bool(
            query_image_mask.any()
        )
        if past_length and has_image_rows:
            raise ValueError("text-KV image read requires all image rows in initial prefill")
        image_read_keys = key_states
        if has_image_rows:
            # Keep construction KV transiently; the cache holds reader image KV
            # and normal text KV. Image queries occur only during prefill.
            if precomputed_read:
                source = self._source_precomputed_state
                if source is None or len(source) != int(query_image_mask.sum()):
                    raise RuntimeError("precomputed reader source missing or image rows mismatched")
                image_hidden = self._source_cross_layer_norm[0](source)
                if self._source_conditional_text_kv_image_read:
                    text_k = self.k_proj._text_cls_forward(self.k_proj, image_hidden)
                    text_v = self.v_proj._text_cls_forward(self.v_proj, image_hidden)
                else:
                    text_k = self.k_proj.proj_visual(image_hidden)
                    text_v = self.v_proj.proj_visual(image_hidden)
            elif self._source_cross_layer_read:
                source = self._source_cross_layer_state[0]
                if source is None:
                    raise RuntimeError("cross-layer reader source has not executed")
                image_hidden = self._source_cross_layer_norm[0](source)[query_image_mask]
                text_k = self.k_proj.proj_visual(image_hidden)
                text_v = self.v_proj.proj_visual(image_hidden)
            else:
                image_hidden = hidden_states[query_image_mask]
                text_k = self.k_proj._text_cls_forward(self.k_proj, image_hidden)
                text_v = self.v_proj._text_cls_forward(self.v_proj, image_hidden)
            raw_keys = content_keys.transpose(1, 2).clone()
            raw_values = value_states.transpose(1, 2).clone()
            raw_keys[query_image_mask] = self.k_norm(
                text_k.view(-1, raw_keys.shape[2], self.head_dim)
            ).to(raw_keys.dtype)
            raw_values[query_image_mask] = text_v.view(-1, raw_values.shape[2], self.head_dim).to(
                raw_values.dtype
            )
            _, image_read_keys = apply_rotary_pos_emb(
                content_queries, raw_keys.transpose(1, 2), cos, sin
            )
            image_read_values = raw_values.transpose(1, 2)
        if past_key_values is not None:
            image_read_keys, image_read_values = past_key_values.update(
                image_read_keys, image_read_values, self.layer_idx
            )
        if past_length:
            key_states, value_states = image_read_keys, image_read_values
    elif self._source_conditional_content_only_image_read:
        past_length = (
            int(past_key_values.get_seq_length(self.layer_idx))
            if past_key_values is not None
            else 0
        )
        key_image_mask, query_image_mask = _cross_modal_value_masks(
            self,
            batch_size=int(hidden_states.shape[0]),
            query_length=int(hidden_states.shape[1]),
            key_length=past_length + int(key_states.shape[-2]),
            device=hidden_states.device,
        )
        if (
            past_length
            and self._cross_modal_value_image_mask is not None
            and bool(query_image_mask.any())
        ):
            raise ValueError("content-only image read requires all image rows in initial prefill")
        # One cache: unrotated image K, rotated text K. Image queries only occur
        # in initial prefill, where the transient rotated K still serves their
        # unchanged image->image attention. Decode never re-rotates image keys.
        image_read_keys = torch.where(query_image_mask[:, None, :, None], content_keys, key_states)
        if past_key_values is not None:
            image_read_keys, value_states = past_key_values.update(
                image_read_keys, value_states, self.layer_idx
            )
        if past_length:
            key_states = image_read_keys
    else:
        if past_key_values is not None:
            key_states, value_states = past_key_values.update(
                key_states, value_states, self.layer_idx
            )
        key_image_mask, query_image_mask = _cross_modal_value_masks(
            self,
            batch_size=int(hidden_states.shape[0]),
            query_length=int(hidden_states.shape[1]),
            key_length=int(key_states.shape[-2]),
            device=hidden_states.device,
        )
        image_read_keys = key_states
    if not alternate_read:
        image_read_values = value_states
    attention_kwargs = {
        "dropout": 0.0 if not self.training else self.attention_dropout,
        "scaling": self.scaling,
        "sliding_window": self.sliding_window,
        **kwargs,
    }
    mode = self._source_routed_attention_mode
    if mode in {"multimodal_text_o", "conditional_image_reader"}:
        attention_interface = ALL_ATTENTION_FUNCTIONS.get_interface(
            self.config._attn_implementation, eager_attention_forward
        )
        if (
            getattr(self.config, "cross_modal_mask_mode", "none") == "internal_query"
            and past_key_values is not None
            and key_states.shape[-2] > hidden_states.shape[1]
        ):
            # Queries are prefix-only memory. Decode performs ordinary text
            # attention with image keys masked, and never executes a reader O.
            output, weights = attention_interface(
                self, query_states, key_states, value_states, attention_mask, **attention_kwargs
            )
            return self.o_proj(output.reshape(*input_shape, -1).contiguous()), weights
        if mode == "conditional_image_reader" and key_image_mask is not None:
            if self._source_conditional_separate_sources:
                allowed, _ = _source_routed_allowed_mask(
                    self,
                    attention_mask,
                    batch_size=int(hidden_states.shape[0]),
                    query_length=int(hidden_states.shape[1]),
                    key_length=int(key_states.shape[-2]),
                    device=hidden_states.device,
                )
                image_keys = key_image_mask[:, None, None, :]
                image_queries = query_image_mask[:, None, :, None]
                # Image rows keep their original Stage1 mask. Text rows read
                # only text in the native-O branch; no mixed image contribution.
                text_allowed = allowed & (image_queries | ~image_keys)
                image_allowed = allowed & image_keys
                keys = repeat_kv(key_states, self.num_key_value_groups)
                values = repeat_kv(value_states, self.num_key_value_groups)
                image_q = (
                    content_queries
                    if self._source_conditional_content_only_image_read
                    else query_states
                )
                if reader_queries is not None:
                    image_q = reader_queries
                if hasattr(self, "conditional_image_log_temperature"):
                    inverse_temperature = self.conditional_image_log_temperature.float().neg().exp()
                    image_q = image_q * inverse_temperature.to(image_q.dtype)[None, :, None, None]
                image_k = (
                    repeat_kv(image_read_keys, self.num_key_value_groups)
                    if image_read_keys is not key_states
                    else keys
                )
                if getattr(self, "_source_conditional_joint_mass", False):
                    return _joint_mass_separate_sources(
                        self,
                        query_states,
                        keys,
                        values,
                        allowed,
                        key_image_mask,
                        query_image_mask,
                        input_shape,
                        attention_kwargs["dropout"],
                    )
                messages = [
                    nn.functional.scaled_dot_product_attention(
                        queries,
                        source_keys,
                        source_values,
                        attn_mask=mask,
                        dropout_p=attention_kwargs["dropout"],
                        scale=self.scaling,
                        is_causal=False,
                    )
                    .transpose(1, 2)
                    .contiguous()
                    .reshape(*input_shape, -1)
                    for queries, source_keys, source_values, mask in (
                        (query_states, keys, values, text_allowed),
                        (
                            image_q,
                            image_k,
                            repeat_kv(image_read_values, self.num_key_value_groups)
                            if image_read_values is not value_states
                            else values,
                            image_allowed,
                        ),
                    )
                ]
                if self._source_conditional_reuse_text_o:
                    # One existing O call: visual O on unchanged image rows,
                    # text O on the sum of text-only and image-only messages.
                    combined = messages[0] + torch.where(
                        query_image_mask.unsqueeze(-1), 0.0, messages[1]
                    )
                    return self.o_proj(combined), None
                native_output = self.o_proj(messages[0])
                image_output_projection = (
                    self.o_proj.proj_visual
                    if self._source_conditional_reuse_visual_o
                    else self._source_shared_reader_o[0]
                    if self._source_shared_reader_o is not None
                    else self.conditional_image_o_proj
                )
                image_delta = image_output_projection(messages[1])
                if hasattr(self, "conditional_image_output_scale"):
                    image_delta = image_delta * self.conditional_image_output_scale.to(
                        image_delta.dtype
                    )
                return (
                    native_output + torch.where(query_image_mask.unsqueeze(-1), 0.0, image_delta),
                    None,
                )
            preserve_image_mass = bool(
                getattr(self, "_source_conditional_preserve_image_mass", False)
            )
            image_indicator = key_image_mask[:, None, :, None].to(value_states.dtype)
            image_indicator = image_indicator.expand(-1, value_states.shape[1], -1, -1)
            augmented_components = [value_states, value_states * image_indicator]
            if not preserve_image_mass:
                augmented_components.append(image_indicator)
            augmented_values = torch.cat(augmented_components, dim=-1)
            # Flash SDPA requires equal Q/K/V head widths, but the memory-efficient
            # backend supports a distinct V width when it is divisible by 8.
            # The normalized arm zero-pads 2d+1 to that alignment; the
            # mass-preserving arm needs only the already-aligned 2d accumulators.
            value_padding = (-int(augmented_values.shape[-1])) % 8
            if value_padding:
                augmented_values = nn.functional.pad(
                    augmented_values, (0, value_padding), value=0.0
                )
            augmented_output, weights = attention_interface(
                self,
                query_states,
                key_states,
                augmented_values,
                attention_mask,
                **attention_kwargs,
            )
            head_dim = int(self.head_dim)
            native_message = augmented_output[..., :head_dim]
            image_numerator = augmented_output[..., head_dim : 2 * head_dim]
            if preserve_image_mass:
                image_message = image_numerator
                positive_mass = None
                self._conditional_image_last_min_mass = None
            else:
                image_mass = augmented_output[..., 2 * head_dim : 2 * head_dim + 1]
                positive_mass = image_mass > 0
                image_message = image_numerator / image_mass.clamp_min(
                    torch.finfo(image_mass.dtype).tiny
                )
                self._conditional_image_last_min_mass = image_mass.detach().float().amin()
            if bool(getattr(self, "_source_conditional_query_gate", False)):
                # The conditional normalization deliberately removes source mass
                # dilution, but it also forces an equally strong image message for
                # every text query. This dense gate restores token/head relevance
                # without changing QK, sparsifying heads, or adding a routing loss.
                # Zero gate weights/bias yield 2*sigmoid(0) == 1 exactly.
                image_gate = 2.0 * torch.sigmoid(
                    self.conditional_image_gate(hidden_states).unsqueeze(-1)
                )
                image_message = image_message * image_gate.to(image_message.dtype)
                detached_gate = image_gate.detach().float()
                self._conditional_image_gate_last_mean = detached_gate.mean()
                self._conditional_image_gate_last_min = detached_gate.amin()
                self._conditional_image_gate_last_max = detached_gate.amax()
            native_output = self.o_proj(native_message.reshape(*input_shape, -1).contiguous())
            image_delta = self.conditional_image_o_proj(
                image_message.reshape(*input_shape, -1).contiguous()
            )
            write_mask = ~query_image_mask
            if positive_mass is not None:
                write_mask = write_mask & positive_mass.squeeze(-1).any(dim=-1)
            return (
                torch.where(write_mask.unsqueeze(-1), native_output + image_delta, native_output),
                weights,
            )

        output, weights = attention_interface(
            self,
            query_states,
            key_states,
            value_states,
            attention_mask,
            **attention_kwargs,
        )
        output = output.reshape(*input_shape, -1).contiguous()
        if key_image_mask is None:
            return self.o_proj(output), weights
        multimodal_output = self.multimodal_text_o_proj(output)
        visual_output = self.o_proj.proj_visual(output)
        return (
            torch.where(query_image_mask.unsqueeze(-1), visual_output, multimodal_output),
            weights,
        )

    if key_image_mask is None:
        attention_interface = ALL_ATTENTION_FUNCTIONS.get_interface(
            self.config._attn_implementation, eager_attention_forward
        )
        output, weights = attention_interface(
            self,
            query_states,
            key_states,
            value_states,
            attention_mask,
            **attention_kwargs,
        )
        output = output.reshape(*input_shape, -1).contiguous()
        return self.o_proj(output), weights

    batch_size = int(hidden_states.shape[0])
    query_length = int(query_states.shape[-2])
    key_length = int(key_states.shape[-2])
    allowed, additive_mask = _source_routed_allowed_mask(
        self,
        attention_mask,
        batch_size=batch_size,
        query_length=query_length,
        key_length=key_length,
        device=hidden_states.device,
    )
    image_group = key_image_mask[:, None, None, :]
    text_queries = (~query_image_mask)[:, None, :, None]
    selected_text_heads = None
    router_probabilities = None
    if mode in {"balanced", "image_bias"}:
        image_count = (allowed & image_group).sum(dim=-1, keepdim=True)
        text_count = (allowed & ~image_group).sum(dim=-1, keepdim=True)
        both_groups = image_count.gt(0) & text_count.gt(0)
        log_count_ratio = (
            text_count.clamp_min(1).float().log() - image_count.clamp_min(1).float().log()
        )
        # Materializing the broadcast correction, its sum with the additive
        # mask, and the dtype conversion at once keeps several full
        # [B,H,Q,K] tensors alive. Long packed batches can exceed even H200
        # memory. Build the same final mask one head at a time: the only full
        # head-major allocation is the mask consumed by SDPA.
        base_correction = (
            (image_group & text_queries & both_groups).float() * log_count_ratio
        ).squeeze(1)
        if mode == "image_bias":
            # One constant per query head, only on allowed text->image edges.
            # Do not count-correct or renormalize queries/keys after this bias.
            base_correction = (allowed & image_group & text_queries).float().squeeze(1)
        routed_mask: Tensor = (
            additive_mask.to(query_states.dtype).expand(-1, query_states.shape[1], -1, -1).clone()
        )
        for head_index, coefficient in enumerate(self.source_balance.float()):
            head_correction = (base_correction * coefficient).to(query_states.dtype)
            routed_mask[:, head_index].add_(head_correction)
        self._source_balance_last_coefficients = self.source_balance.detach().float()
    elif mode == "query_router":
        router_logits = nn.functional.linear(
            hidden_states.float(),
            self.source_router.weight.float(),
            self.source_router.bias.float(),
        )
        router_probabilities = router_logits.softmax(dim=-1)
        selected = torch.zeros_like(router_probabilities, dtype=torch.bool)
        top_indices = router_logits.topk(self._source_router_top_k, dim=-1).indices
        selected.scatter_(-1, top_indices, True)
        has_image = (allowed & image_group).any(dim=-1).transpose(1, 2)
        selected_text_heads = selected & (~query_image_mask).unsqueeze(-1) & has_image
        selected_bhqd = selected_text_heads.permute(0, 2, 1).unsqueeze(-1)
        routed_mask = allowed.expand(-1, query_states.shape[1], -1, -1) & ~(
            selected_bhqd & ~image_group
        )
        with torch.no_grad():
            valid_text = ((~query_image_mask).unsqueeze(-1) & has_image).float()
            denominator = valid_text.sum().clamp_min(1.0)
            self._source_router_last_usage = (
                (selected.float() * valid_text).sum(dim=(0, 1)) / denominator
            ).detach()
            self._source_router_last_entropy = (
                (
                    -(router_probabilities * router_probabilities.clamp_min(1e-12).log()).sum(-1)
                    * valid_text.squeeze(-1)
                )
                .sum()
                .div(denominator)
                .detach()
            )
    else:
        raise RuntimeError(f"unknown source-routed attention mode {mode!r}")

    output, weights = sdpa_attention_forward(
        self,
        query_states,
        key_states,
        value_states,
        routed_mask,
        **attention_kwargs,
    )
    if selected_text_heads is not None and router_probabilities is not None:
        selected_gain = router_probabilities * float(query_states.shape[1])
        gain = torch.where(selected_text_heads, selected_gain, torch.ones_like(selected_gain))
        output = output * gain.to(output.dtype).unsqueeze(-1)
    output = output.reshape(*input_shape, -1).contiguous()
    return self.o_proj(output), weights


def install_source_routed_attention(model: Any, config: Any) -> None:
    """Install one-QK native source routing or a conditional output reader."""
    mode = str(getattr(config, "source_routed_attention_mode", "none") or "none")
    if mode == "none":
        return
    if mode not in {
        "balanced",
        "image_bias",
        "query_router",
        "multimodal_text_o",
        "conditional_image_reader",
    }:
        raise ValueError(f"unknown source-routed attention mode {mode!r}")
    if not bool(getattr(config, "visual_expert_attention", False)) and not (
        mode == "conditional_image_reader"
        and bool(getattr(config, "visual_expert_ffn", False))
        and bool(getattr(config, "source_conditional_separate_sources", False))
    ):
        raise ValueError(
            "source routing requires visual attention or a Visual-FFN separate-source reader"
        )
    conflicts = (
        "cross_modal_value_adapter",
        "edge_read_adapter",
        "separate_image_reader",
        "visual_expert_role_separated_attention",
    )
    enabled_conflicts = [name for name in conflicts if bool(getattr(config, name, False))]
    if enabled_conflicts:
        raise ValueError(
            "source-routed attention cannot be stacked with " + ", ".join(enabled_conflicts)
        )
    top_k = int(getattr(config, "source_router_top_k", 4) or 4)
    conditional_query_gate = bool(getattr(config, "source_conditional_query_gate", False))
    preserve_image_mass = bool(getattr(config, "source_conditional_preserve_image_mass", False))
    separate_sources = bool(getattr(config, "source_conditional_separate_sources", False))
    content_only = bool(getattr(config, "source_conditional_content_only_image_read", False))
    reuse_visual_o = bool(getattr(config, "source_conditional_reuse_visual_o", False))
    zero_output_scale = bool(getattr(config, "source_conditional_zero_output_scale", False))
    o_init_from_visual = bool(getattr(config, "source_conditional_o_init_from_visual", False))
    if zero_output_scale and (not separate_sources or not reuse_visual_o):
        raise ValueError("zero output scale requires separate sources with shared visual O")
    if o_init_from_visual and (not separate_sources or reuse_visual_o):
        raise ValueError("visual O initialization requires a separate independent reader O")
    text_kv = bool(getattr(config, "source_conditional_text_kv_image_read", False))
    cross_layer = int(getattr(config, "source_conditional_cross_layer_source", 0))
    precomputed = str(getattr(config, "source_conditional_precomputed_source", "none"))
    if precomputed not in {"none", "same", "final", "double"}:
        raise ValueError("unknown precomputed visual source")
    if precomputed != "none" and (
        not separate_sources
        or cross_layer
        or content_only
        or not getattr(config, "visual_expert_attention", False)
        or getattr(config, "shared_image_preparation", False)
    ):
        raise ValueError("precomputed sources require exclusive visual positional separate sources")
    shared_reader_o = bool(getattr(config, "source_conditional_shared_reader_o", False))
    reuse_text_o = bool(getattr(config, "source_conditional_reuse_text_o", False))
    if reuse_text_o and (
        not separate_sources
        or reuse_visual_o
        or shared_reader_o
        or o_init_from_visual
        or zero_output_scale
    ):
        raise ValueError("text O reuse requires separate sources without another O variant")
    if cross_layer and (
        not 1 <= cross_layer < len(model.layers)
        or not separate_sources
        or text_kv
        or content_only
        or not getattr(config, "visual_expert_attention", False)
    ):
        raise ValueError("cross-layer source requires visual positional separate sources")
    if shared_reader_o and (not separate_sources or reuse_visual_o or o_init_from_visual):
        raise ValueError("shared reader O requires separate sources and independent zero O")
    source_state: list[Tensor | None] = [None]
    if cross_layer:

        def reset_source(module: Any, args: Any) -> None:
            if module.training and getattr(module, "gradient_checkpointing", False):
                raise ValueError("cross-layer reader does not support backbone checkpoint replay")
            source_state[0] = None

        def capture_source(module: Any, args: Any, output: Any) -> None:
            source_state[0] = output[0] if isinstance(output, tuple) else output

        model.register_forward_pre_hook(reset_source)
        model.layers[cross_layer - 1].register_forward_hook(capture_source)
    if text_kv and (
        not separate_sources
        or content_only
        or not getattr(config, "visual_expert_attention", False)
    ):
        raise ValueError(
            "text-KV image read requires visual attention and positional separate sources"
        )
    image_q_rank = int(getattr(config, "source_conditional_image_q_rank", 0))
    image_q_full = bool(getattr(config, "source_conditional_image_q_full", False))
    reuse_visual_q = bool(getattr(config, "source_conditional_reuse_visual_q", False))
    if reuse_visual_q and (not separate_sources or image_q_rank or image_q_full or text_kv):
        raise ValueError(
            "reuse visual Q requires separate sources without another reader Q or text KV"
        )
    if image_q_full and (not separate_sources or image_q_rank):
        raise ValueError("full reader Q requires separate sources and no low-rank Q")
    image_temperature = bool(getattr(config, "source_conditional_image_temperature", False))
    if image_q_rank < 0 or ((image_q_rank or image_temperature) and not separate_sources):
        raise ValueError("image Q/temperature require separate sources and nonnegative Q rank")
    if reuse_visual_o and not separate_sources:
        raise ValueError("reuse visual O requires separate sources")
    if content_only and not separate_sources:
        raise ValueError("content-only image read requires separate sources")
    if separate_sources and (
        mode != "conditional_image_reader" or preserve_image_mass or conditional_query_gate
    ):
        raise ValueError("separate sources requires ungated normalized conditional reader")
    joint_mass = bool(getattr(config, "source_conditional_joint_mass", False))
    if joint_mass and (
        not separate_sources
        or text_kv
        or cross_layer
        or precomputed != "none"
        or content_only
        or reuse_visual_o
        or reuse_text_o
        or shared_reader_o
        or o_init_from_visual
        or zero_output_scale
        or reuse_visual_q
        or image_q_rank
        or image_q_full
        or image_temperature
    ):
        raise ValueError(
            "joint-mass separate sources requires plain separate sources: one Q, the "
            "image rows' own K/V and an independent zero-initialized reader O"
        )
    if conditional_query_gate and mode != "conditional_image_reader":
        raise ValueError("conditional query gate requires conditional_image_reader mode")
    if preserve_image_mass and mode != "conditional_image_reader":
        raise ValueError("conditional preserve-image-mass requires conditional_image_reader mode")
    if preserve_image_mass and conditional_query_gate:
        raise ValueError("conditional preserve-image-mass cannot be stacked with query gate")
    modules: list[nn.Module] = []
    for layer_index, layer in enumerate(model.layers):
        attention = layer.self_attn
        attention._source_precomputed_mode = precomputed
        attention._source_precomputed_state = None
        attention._source_precompute_running = False
        attention._source_cross_layer_read = bool(cross_layer and layer_index >= cross_layer)
        attention._source_cross_layer_state = source_state
        # Nonregistered references: these modules already have one owner.
        attention._source_cross_layer_norm = [layer.input_layernorm]
        attention._source_shared_reader_o = None
        if reuse_visual_q and not hasattr(attention.q_proj, "proj_visual"):
            raise ValueError("reuse visual Q requires an existing Stage1 visual Q in every layer")
        if (reuse_visual_o or o_init_from_visual) and not hasattr(attention.o_proj, "proj_visual"):
            raise ValueError("reuse visual O requires an existing Stage1 visual O in every layer")
        num_heads = int(attention.q_proj.out_features) // int(attention.head_dim)
        if mode == "query_router" and not 1 <= top_k < num_heads:
            raise ValueError(
                f"source router top_k must satisfy 1 <= top_k < {num_heads}, got {top_k}"
            )
        attention._source_routed_attention_mode = mode
        attention._source_router_top_k = top_k
        attention._source_conditional_query_gate = conditional_query_gate
        attention._source_conditional_preserve_image_mass = preserve_image_mass
        attention._source_conditional_separate_sources = separate_sources
        attention._source_conditional_joint_mass = joint_mass
        attention._source_conditional_content_only_image_read = content_only
        attention._source_conditional_reuse_visual_o = reuse_visual_o
        attention._source_conditional_reuse_text_o = reuse_text_o
        attention._source_conditional_o_init_from_visual = o_init_from_visual
        if zero_output_scale:
            attention.conditional_image_output_scale = nn.Parameter(
                torch.zeros(
                    (), device=attention.q_proj.weight.device, dtype=attention.q_proj.weight.dtype
                )
            )
        attention._source_conditional_reuse_visual_q = reuse_visual_q
        attention._source_conditional_text_kv_image_read = text_kv
        attention._cross_modal_value_image_mask = None
        attention._cross_modal_value_cached_key_mask = None
        if image_q_full:
            attention.conditional_image_q_proj = nn.Linear(
                int(attention.q_proj.in_features),
                int(attention.q_proj.out_features),
                bias=attention.q_proj.bias is not None,
            )
        if image_q_rank:
            attention.conditional_image_q_down = nn.Linear(
                int(attention.q_proj.in_features), image_q_rank, bias=False
            )
            attention.conditional_image_q_up = nn.Linear(
                image_q_rank, int(attention.q_proj.out_features), bias=False
            )
        if image_temperature:
            attention.conditional_image_log_temperature = nn.Parameter(
                torch.zeros(
                    num_heads,
                    device=attention.q_proj.weight.device,
                    dtype=attention.q_proj.weight.dtype,
                )
            )
        if mode in {"balanced", "image_bias"}:
            attention.source_balance = nn.Parameter(
                torch.empty(
                    num_heads,
                    device=attention.q_proj.weight.device,
                    dtype=attention.q_proj.weight.dtype,
                )
            )
            attention._source_balance_last_coefficients = None
        elif mode == "query_router":
            attention.source_router = nn.Linear(
                int(attention.q_proj.in_features), num_heads, bias=True
            )
            attention._source_router_last_usage = None
            attention._source_router_last_entropy = None
        elif mode == "multimodal_text_o":
            attention.multimodal_text_o_proj = nn.Linear(
                int(attention.o_proj.in_features),
                int(attention.o_proj.out_features),
                bias=False,
            )
        else:
            if shared_reader_o and layer_index:
                attention._source_shared_reader_o = [modules[0].conditional_image_o_proj]
            elif not reuse_visual_o and not reuse_text_o:
                attention.conditional_image_o_proj = nn.Linear(
                    int(attention.o_proj.in_features),
                    int(attention.o_proj.out_features),
                    bias=False,
                )
            if conditional_query_gate:
                attention.conditional_image_gate = nn.Linear(
                    int(attention.q_proj.in_features), num_heads, bias=True
                )
                attention._conditional_image_gate_last_mean = None
                attention._conditional_image_gate_last_min = None
                attention._conditional_image_gate_last_max = None
            attention._conditional_image_last_min_mass = None
        attention.forward = _source_routed_attention_forward.__get__(attention, type(attention))
        attention._source_routed_attention_installed = True
        modules.append(attention)
    model._cross_modal_value_adapter_modules = modules
    model._source_routed_attention_modules = modules
    log.info(
        "Installed single-pass source-routed attention mode=%s in all %d layers "
        "(top_k=%d, conditional_query_gate=%s, preserve_image_mass=%s).",
        mode,
        len(modules),
        top_k,
        conditional_query_gate,
        preserve_image_mass,
    )


def init_source_routed_attention(model: Any) -> None:
    """Materialize stable fresh parameters for a source-routing retrofit."""
    modules = list(getattr(model, "_source_routed_attention_modules", []))
    if not modules:
        return
    mode = modules[0]._source_routed_attention_mode
    init_std = float(getattr(model.config, "source_router_init_std", 1e-4) or 1e-4)
    for attention in modules:
        device = attention.q_proj.weight.device
        dtype = attention.q_proj.weight.dtype
        if hasattr(attention, "conditional_image_output_scale"):
            attention.conditional_image_output_scale = nn.Parameter(
                torch.zeros((), device=device, dtype=dtype)
            )
        if hasattr(attention, "conditional_image_q_proj"):
            attention.conditional_image_q_proj.weight = nn.Parameter(
                attention.q_proj.weight.detach().clone()
            )
            if attention.q_proj.bias is not None:
                attention.conditional_image_q_proj.bias = nn.Parameter(
                    attention.q_proj.bias.detach().clone()
                )
        if hasattr(attention, "conditional_image_q_down"):
            down = torch.empty(
                attention.conditional_image_q_down.weight.shape, device=device, dtype=dtype
            )
            nn.init.normal_(down, std=1.0 / int(attention.q_proj.in_features) ** 0.5)
            attention.conditional_image_q_down.weight = nn.Parameter(down)
            attention.conditional_image_q_up.weight = nn.Parameter(
                torch.zeros(
                    attention.conditional_image_q_up.weight.shape, device=device, dtype=dtype
                )
            )
        if hasattr(attention, "conditional_image_log_temperature"):
            attention.conditional_image_log_temperature = nn.Parameter(
                torch.zeros(
                    attention.conditional_image_log_temperature.shape, device=device, dtype=dtype
                )
            )
        if mode in {"balanced", "image_bias"}:
            attention.source_balance = nn.Parameter(
                torch.full(
                    attention.source_balance.shape,
                    float(getattr(model.config, "source_image_bias_init", 0.0))
                    if mode == "image_bias"
                    else 0.0,
                    device=device,
                    dtype=dtype,
                )
            )
        elif mode == "query_router":
            weight = torch.empty(attention.source_router.weight.shape, device=device, dtype=dtype)
            nn.init.normal_(weight, mean=0.0, std=init_std)
            attention.source_router.weight = nn.Parameter(weight)
            attention.source_router.bias = nn.Parameter(
                torch.zeros(attention.source_router.bias.shape, device=device, dtype=dtype)
            )
        elif mode == "multimodal_text_o":
            attention.multimodal_text_o_proj.weight = nn.Parameter(
                attention.o_proj.weight.detach().to(device=device, dtype=dtype).clone()
            )
        elif mode == "conditional_image_reader":
            if (
                attention._source_conditional_reuse_visual_o
                or attention._source_conditional_reuse_text_o
                or attention._source_shared_reader_o is not None
            ):
                # Keep the loaded Stage1 visual O, including its initialization.
                # No module alias: save one weight and keep one optimizer entry.
                continue
            attention.conditional_image_o_proj.weight = nn.Parameter(
                attention.o_proj.proj_visual.weight.detach().to(device=device, dtype=dtype).clone()
                if attention._source_conditional_o_init_from_visual
                else torch.zeros(
                    attention.conditional_image_o_proj.weight.shape,
                    device=device,
                    dtype=dtype,
                )
            )
            if bool(getattr(attention, "_source_conditional_query_gate", False)):
                attention.conditional_image_gate.weight = nn.Parameter(
                    torch.zeros(
                        attention.conditional_image_gate.weight.shape,
                        device=device,
                        dtype=dtype,
                    )
                )
                attention.conditional_image_gate.bias = nn.Parameter(
                    torch.zeros(
                        attention.conditional_image_gate.bias.shape,
                        device=device,
                        dtype=dtype,
                    )
                )
        else:
            raise RuntimeError(f"unknown source-routed attention mode {mode!r}")
    log.info(
        "Initialized %d source-routed attention layers (mode=%s, router_init_std=%g).",
        len(modules),
        mode,
        init_std,
    )


def run_image_only_backbone(
    model: Any, features: list[Tensor], positions: list[Tensor], *, all_depths: bool
) -> tuple[Tensor, Tensor, list[int], Any]:
    """One image-only pass through the SAME stack, before normal splicing.

    Images are padded into rows of their own, each image attends only to
    itself (the image_encoder mask) with its mixed M-RoPE positions. Returns
    the padded input rows, the valid-row mask, the image sizes and either the
    final-norm output (``all_depths=False``) or the tuple of every depth: the
    stem rows, each layer's output, and the last layer's pre-norm output.
    No independent encoder/weights, no generation KV, no detach. Whole-pass
    checkpointing scopes mutable routes on BOTH executions; inner layer
    checkpoints would otherwise reread caption-pass masks.
    """
    sizes = [len(row) for row in features]
    packed = nn.utils.rnn.pad_sequence(features, batch_first=True)
    keep = (
        torch.arange(packed.shape[1], device=packed.device)[None]
        < torch.tensor(sizes, device=packed.device)[:, None]
    )
    blocks = torch.arange(len(features), device=packed.device)[:, None].expand_as(keep)
    blocks = blocks.masked_fill(~keep, -1)
    mask = _xmodal_mask.build_image_encoder_mask(keep, blocks, text_reads_image=True)
    scalar = torch.arange(packed.shape[1], device=packed.device)[None].expand_as(blocks)
    mrope = (
        build_mixed_mrope_position_ids(scalar, blocks, positions)
        if bool(
            getattr(model.config, "vision_distill_transplant", False)
            or getattr(model.config, "native_image_rope", False)
        )
        else None
    )

    def run(rows):
        # Only transient routing/checkpoint state; never copy parameters or
        # buffers. Snapshot on EACH invocation, including backward replay.
        def scoped(name):
            return name in (
                "_visual_mask",
                "_mrope_positions",
                "gradient_checkpointing",
            ) or name.startswith(
                (
                    "_xmodal_",
                    "_cross_modal_value_",
                    "_edge_read_cached_",
                    "_role_separated_writer_cached_",
                    "_separate_image_reader_cached_",
                    "_source_",
                )
            )

        saved = [
            (module, {k: v for k, v in vars(module).items() if scoped(k)})
            for module in model.model.modules()
        ]
        raw_final = []
        handle = (
            model.model.norm.register_forward_pre_hook(
                lambda _module, args: raw_final.append(args[0])
            )
            if all_depths
            else None
        )
        try:
            for module, _ in saved:
                if hasattr(module, "gradient_checkpointing"):
                    module.gradient_checkpointing = False
            for layer in model.model.layers:
                layer.self_attn._xmodal_mask = None
                layer.self_attn._xmodal_blocked_image_keys = None
                layer.self_attn._source_precompute_running = True
            model._set_visual_mask(keep[..., None].to(rows.dtype))
            model._set_cross_modal_value_image_mask(
                keep[..., None].to(rows.dtype), clear_cache=True
            )
            model._set_mrope_positions(mrope)
            output = model.model(
                inputs_embeds=rows,
                attention_mask=mask,
                position_ids=scalar,
                use_cache=False,
                output_hidden_states=all_depths,
                return_dict=True,
            )
            if all_depths:
                return (*output.hidden_states[:-1], raw_final[0])
            return output.last_hidden_state
        finally:
            if handle is not None:
                handle.remove()
            for module, state in saved:
                for name in list(vars(module)):
                    if scoped(name) and name not in state:
                        delattr(module, name)
                for name, value in state.items():
                    setattr(module, name, value)

    mature = (
        activation_checkpoint(run, packed, use_reentrant=False)
        if model.training
        and torch.is_grad_enabled()
        and bool(getattr(model.model, "gradient_checkpointing", False))
        else run(packed)
    )
    return packed, keep, sizes, mature


class ReadDepthMixer(nn.Module):
    """Static per-layer softmax weights over the image stream's depths (SMA-56).

    Row ``l`` of ``key_logits`` / ``value_logits`` scores the ``num_layers + 1``
    image depths (0 is the stem output, ``num_layers`` the last layer's output
    before the final norm) that text layer ``l + 1`` reads its image keys /
    values from; without ``separate_kv`` one vector serves both. ``set_sources``
    stores the image-only pass's depths for the current batch; ``mixed`` returns
    one layer's softmax-weighted mix of the per-depth RMS-normalized rows.
    """

    def __init__(
        self,
        num_layers: int,
        *,
        separate_kv: bool,
        temperature: float,
        init_bias: float,
        init_depth: str,
        stop_gradient: bool,
    ) -> None:
        super().__init__()
        if temperature <= 0:
            raise ValueError("read-depth temperature must be positive")
        if init_depth not in ("native", "final"):
            raise ValueError("read-depth init_depth must be native or final")
        self.num_layers = int(num_layers)
        self.temperature = float(temperature)
        self.init_bias = float(init_bias)
        self.init_depth = str(init_depth)
        self.stop_gradient = bool(stop_gradient)
        self.key_logits = nn.Parameter(self.initial_logits())
        self.value_logits: nn.Parameter | None = (
            nn.Parameter(self.initial_logits()) if separate_kv else None
        )
        self._sources: Tensor | None = None
        self._normed: Tensor | None = None
        self._rows_key: Tensor | None = None
        self._rows: Tensor | None = None
        # Flat (B * L) indices of ``_rows``, for scatter_image_rows.
        self._row_index: Tensor | None = None
        # Analysis hook: a list collects (layer index, mixed K state, mixed V state).
        self.capture: list[tuple[int, Tensor, Tensor]] | None = None

    def initial_logits(
        self, device: torch.device | None = None, dtype: torch.dtype | None = None
    ) -> Tensor:
        logits = torch.zeros(self.num_layers, self.num_layers + 1, device=device, dtype=dtype)
        layers = torch.arange(self.num_layers, device=logits.device)
        depths = layers if self.init_depth == "native" else torch.full_like(layers, self.num_layers)
        logits[layers, depths] = self.init_bias
        return logits

    def reset_parameters(self) -> None:
        device, dtype = self.key_logits.device, self.key_logits.dtype
        if device.type == "meta":
            device = None
        self.key_logits = nn.Parameter(self.initial_logits(device, dtype))
        if self.value_logits is not None:
            self.value_logits = nn.Parameter(self.initial_logits(device, dtype))

    def weights(self, kind: str = "key") -> Tensor:
        logits = (
            self.key_logits if kind == "key" or self.value_logits is None else self.value_logits
        )
        return torch.softmax(logits.float() / self.temperature, dim=-1)

    def set_sources(self, depths: Tensor) -> None:
        """Store (num_layers + 1, image rows, hidden) image-only pass states."""
        if depths.shape[0] != self.num_layers + 1:
            raise ValueError("read-depth sources need one state per image depth")
        self._sources = depths
        source = depths.detach() if self.stop_gradient else depths
        scale = torch.rsqrt(source.float().square().mean(-1, keepdim=True) + 1e-6)
        self._normed = (source.float() * scale).to(source.dtype)
        self._rows_key = None
        self._rows = None
        self._row_index = None

    def depth(self, index: int) -> Tensor:
        if self._sources is None:
            raise RuntimeError("read-depth sources have not been computed")
        return self._sources[index]

    def image_rows(self, projection: nn.Module, hidden_states: Tensor) -> Tensor | None:
        """Current call's image rows (B, L) from the ARM-E routing mask, or None."""
        mask = getattr(projection, "_visual_mask", None)
        if mask is None or tuple(mask.shape[:2]) != tuple(hidden_states.shape[:2]):
            return None
        if mask is not self._rows_key:
            rows = mask.squeeze(-1) > 0
            count = int(rows.sum())
            if count and (self._normed is None or count != int(self._normed.shape[1])):
                raise RuntimeError("read-depth sources missing or image rows mismatched")
            self._rows_key, self._rows = mask, rows if count else None
            self._row_index = rows.flatten().nonzero().squeeze(1) if count else None
        return self._rows

    def row_index(self) -> Tensor:
        """Flat (B * L) indices of the rows ``image_rows`` last returned."""
        if self._row_index is None:
            raise RuntimeError("read-depth image rows have not been computed")
        return self._row_index

    def mixed(self, index: int) -> tuple[Tensor, Tensor]:
        """Layer ``index``'s mixed K and V source states (image rows, hidden)."""
        normed = self._normed
        if normed is None:
            raise RuntimeError("read-depth sources have not been computed")
        flat = normed.flatten(1)
        key_weight = self.weights("key")[index].to(flat.dtype)
        key = (key_weight @ flat).view(normed.shape[1:])
        if self.value_logits is None:
            value = key
        else:
            value_weight = self.weights("value")[index].to(flat.dtype)
            value = (value_weight @ flat).view(normed.shape[1:])
        if self.capture is not None:
            self.capture.append((index, key.detach(), value.detach()))
        return key, value

    def summary(self) -> dict[str, float]:
        """Per-layer expected depth, native-depth weight, final-depth weight, entropy."""
        stats: dict[str, float] = {}
        layers = torch.arange(self.num_layers)
        depths = torch.arange(self.num_layers + 1, dtype=torch.float32)
        kinds = ("key", "value") if self.value_logits is not None else ("key",)
        with torch.no_grad():
            for kind in kinds:
                weight = self.weights(kind).detach().float().cpu()
                expected = weight @ depths
                native = weight[layers, layers]
                final = weight[:, -1]
                entropy = -(weight * weight.clamp_min(1e-12).log()).sum(-1)
                name = "k" if kind == "key" else "v"
                for index in range(self.num_layers):
                    prefix = f"read_depth/{name}/L{index + 1:02d}"
                    stats[f"{prefix}/expected_depth"] = float(expected[index])
                    stats[f"{prefix}/native_weight"] = float(native[index])
                    stats[f"{prefix}/final_weight"] = float(final[index])
                    stats[f"{prefix}/entropy"] = float(entropy[index])
                stats[f"read_depth/{name}/mean_depth_shift"] = float(
                    (expected - layers.float()).mean()
                )
                stats[f"read_depth/{name}/mean_native_weight"] = float(native.mean())
                stats[f"read_depth/{name}/mean_final_weight"] = float(final.mean())
        return stats

    def table(self) -> dict[str, Any]:
        """JSON-ready weights: rows are text layers 1..L, columns depths 0..L."""
        with torch.no_grad():
            return {
                "temperature": self.temperature,
                "init_bias": self.init_bias,
                "init_depth": self.init_depth,
                "key": self.weights("key").detach().float().cpu().tolist(),
                "value": self.weights("value").detach().float().cpu().tolist(),
            }


def scatter_image_rows(target: Tensor, index: Tensor, source: Tensor) -> Tensor:
    """``target`` (B, L, ...) with the rows at flat ``index`` replaced by ``source``.

    Equals ``target.masked_scatter(rows mask, source)`` in values and gradients,
    but its backward gathers the source gradient with ``index_select`` instead of
    ``masked_select``, which synchronizes with the host once per call; in the
    read-depth layers that was three host syncs per layer in every backward.
    """
    flat = target.flatten(0, 1)
    return flat.index_copy(0, index, source.reshape(-1, *flat.shape[1:])).view(target.shape)


def _read_depth_attention_forward(
    self: Any,
    hidden_states: Tensor,
    position_embeddings: tuple[Tensor, Tensor],
    attention_mask: Tensor | None,
    past_key_values: Any | None = None,
    **kwargs: Any,
) -> tuple[Tensor, Tensor | None]:
    """Native attention whose image keys/values come from the learned depth mix.

    Image-row K/V of this layer are replaced, before RoPE, by layer l's own input
    norm, visual K/V projections and K norm applied to the mixed image-only pass
    states; RoPE, the mask, the KV cache, text Q/K/V and O are unchanged. The
    image-only pass itself (``_source_precompute_running``) runs plain native.
    """
    input_shape = hidden_states.shape[:-1]
    hidden_shape = (*input_shape, -1, self.head_dim)
    query_states = self.q_norm(self.q_proj(hidden_states).view(hidden_shape)).transpose(1, 2)
    keys = self.k_norm(self.k_proj(hidden_states).view(hidden_shape))
    values = self.v_proj(hidden_states).view(hidden_shape)
    mixer = self._read_depth_mixer[0]
    rows = None if self._source_precompute_running else mixer.image_rows(self.k_proj, hidden_states)
    self._read_depth_last_rows = rows
    if rows is not None:
        norm = self._read_depth_input_norm[0]
        key_source, value_source = mixer.mixed(self._read_depth_index)
        key_hidden = norm(key_source)
        value_hidden = key_hidden if value_source is key_source else norm(value_source)
        image_keys = self.k_norm(self.k_proj.proj_visual(key_hidden).view(-1, *keys.shape[2:]))
        image_values = self.v_proj.proj_visual(value_hidden).view(-1, *values.shape[2:])
        index = mixer.row_index()
        keys = scatter_image_rows(keys, index, image_keys.to(keys.dtype))
        values = scatter_image_rows(values, index, image_values.to(values.dtype))
    key_states = keys.transpose(1, 2)
    value_states = values.transpose(1, 2)
    cos, sin = position_embeddings
    query_states, key_states = apply_rotary_pos_emb(query_states, key_states, cos, sin)
    if past_key_values is not None:
        key_states, value_states = past_key_values.update(key_states, value_states, self.layer_idx)
    attention_interface = ALL_ATTENTION_FUNCTIONS.get_interface(
        self.config._attn_implementation, eager_attention_forward
    )
    output, weights = attention_interface(
        self,
        query_states,
        key_states,
        value_states,
        attention_mask,
        dropout=0.0 if not self.training else self.attention_dropout,
        scaling=self.scaling,
        sliding_window=self.sliding_window,
        **kwargs,
    )
    return self.o_proj(output.reshape(*input_shape, -1).contiguous()), weights


def _read_depth_layer_output_hook(layer: nn.Module, _args: Any, output: Any) -> Any:
    """Keep main-pass image rows equal to the image-only pass at every depth.

    Main-pass image rows read mixed K/V, so their own outputs are not the image
    stream; overwrite them with the image-only pass's next depth, which is what
    native computes there. Downstream readers (final rows, probes, retention)
    then see the image stream, and its gradient flows to the image-only pass.
    """
    attention = layer.self_attn
    rows = attention._read_depth_last_rows
    if rows is None:
        return None
    attention._read_depth_last_rows = None
    hidden = output[0] if isinstance(output, tuple) else output
    mixer = attention._read_depth_mixer[0]
    source = mixer.depth(attention._read_depth_index + 1)
    replaced = scatter_image_rows(hidden, mixer.row_index(), source.to(hidden.dtype))
    return (replaced, *output[1:]) if isinstance(output, tuple) else replaced


def install_read_depth_mix(model: Any, config: Any) -> None:
    """Install the learned image read depth on every decoder layer (SMA-56)."""
    if not bool(getattr(config, "read_depth_mix", False)):
        return
    if str(getattr(config, "read_depth_mix_depth_norm", "rms")) != "rms":
        raise ValueError("read-depth mixing supports depth_norm=rms only")
    if str(getattr(config, "read_depth_mix_granularity", "layer")) != "layer":
        raise ValueError("read-depth mixing supports granularity=layer only")
    if not bool(getattr(config, "visual_expert_attention", False)) or any(
        bool(getattr(config, key, False))
        for key in (
            "visual_expert_norm",
            "visual_expert_lora",
            "visual_expert_role_separated_attention",
            "visual_expert_write_before_read",
            "visual_expert_serialized_write_read",
            "shared_image_preparation",
            "cross_modal_value_adapter",
            "edge_read_adapter",
            "separate_image_reader",
            "text_query_lora",
            "learnable_query",
        )
    ):
        raise ValueError(
            "read-depth mixing requires plain ARM-E visual attention without other readers"
        )
    if (
        str(getattr(config, "source_routed_attention_mode", "none") or "none") != "none"
        or str(getattr(config, "native_dual_image_stream", "none") or "none") != "none"
        or getattr(config, "deepstack_layers", [])
        or getattr(config, "cross_modal_mask_mode", None) != "image_encoder"
        or getattr(config, "visual_expert_layers", None) is not None
    ):
        raise ValueError(
            "read-depth mixing requires the all-layer image_encoder mask and no other "
            "source routing, dual stream or DeepStack"
        )
    mixer = ReadDepthMixer(
        len(model.layers),
        separate_kv=bool(getattr(config, "read_depth_mix_separate_kv", True)),
        temperature=float(getattr(config, "read_depth_mix_temperature", 0.6)),
        init_bias=float(getattr(config, "read_depth_mix_init_bias", 3.0)),
        init_depth=str(getattr(config, "read_depth_mix_init_depth", "native")),
        stop_gradient=bool(getattr(config, "read_depth_mix_stop_gradient", False)),
    )
    model.read_depth_mixer = mixer
    for index, layer in enumerate(model.layers):
        attention = layer.self_attn
        if "forward" in vars(attention) or "forward" in vars(layer):
            raise ValueError("read-depth mixing cannot stack with another attention forward")
        if not (
            hasattr(attention.k_proj, "proj_visual") and hasattr(attention.v_proj, "proj_visual")
        ):
            raise ValueError("read-depth mixing requires visual K/V projections in every layer")
        attention._read_depth_mixer = [mixer]
        attention._read_depth_index = index
        attention._read_depth_input_norm = [layer.input_layernorm]
        attention._read_depth_last_rows = None
        attention._source_precompute_running = False
        attention.forward = _read_depth_attention_forward.__get__(attention, type(attention))
        layer.register_forward_hook(_read_depth_layer_output_hook)
    log.info(
        "Installed learned image read depth in all %d layers (separate K/V=%s, T=%.3g, "
        "bias %.3g on the %s depth).",
        len(model.layers),
        mixer.value_logits is not None,
        mixer.temperature,
        mixer.init_bias,
        mixer.init_depth,
    )


def init_read_depth_mix(model: Any) -> None:
    """Fresh builds: replace the missing-key depth logits with their start."""
    mixer = getattr(model, "read_depth_mixer", None)
    if mixer is not None:
        mixer.reset_parameters()


def attach_image_self_retention_target(model: Any) -> int:
    """Snapshot the image path's parameters as the frozen step-0 target (SMA-56).

    The snapshot is a detached clone kept as a plain attribute, so it is absent
    from the state dict, checkpoints and the optimizer. Call it on the model as
    built for training, before any step or resume loads trained weights.
    """
    entries = []
    for name, parameter in model.model.named_parameters():
        if name.startswith(("embed_tokens.", "read_depth_mixer.", "vision_model.")):
            continue
        owner, _, leaf = name.rpartition(".")
        module = model.model.get_submodule(owner) if owner else model.model
        entries.append([module, leaf, parameter.detach().clone()])
    model._image_self_retention_target = entries
    return sum(int(tensor.numel()) for _, _, tensor in entries)


def image_self_retention_target_rows(
    model: Any, images: list[Tensor], positions: list[Tensor]
) -> list[Tensor]:
    """Final-norm image rows of the frozen step-0 model, one tensor per image."""
    entries = getattr(model, "_image_self_retention_target", None)
    if not entries:
        raise RuntimeError("image self-retention target was not attached")
    if getattr(model.model, "visual_prefix", None) is not None:
        raise ValueError("image self-retention does not support a visual prefix stack")
    saved = []
    try:
        with torch.no_grad():
            for entry in entries:
                module, leaf, tensor = entry
                live = module._parameters[leaf]
                if tensor.device != live.device:
                    # Snapshotted before the trainer moved the model; follow it once.
                    tensor = entry[2] = tensor.to(live.device)
                saved.append((module, leaf, live))
                module._parameters[leaf] = tensor
            sizes = [int(patches.shape[0]) for patches in images]
            packed = torch.cat([patches.to(model.device) for patches in images], dim=0)
            coords = torch.cat([pos.to(model.device) for pos in positions], dim=0)
            features = model.model.connector(packed, coords, sizes)
            features = features.to(model.model.embed_tokens.weight.dtype)
            _, keep, _, final = run_image_only_backbone(
                model, list(torch.split(features, sizes, dim=0)), positions, all_depths=False
            )
            return [final[index, :size] for index, size in enumerate(sizes)]
    finally:
        for module, leaf, parameter in reversed(saved):
            module._parameters[leaf] = parameter


def compute_image_self_retention_loss(
    model: Any,
    final_hidden: Tensor,
    image_block_ids: Tensor | None,
    images: list[Tensor] | Tensor | None,
    positions: list[Tensor] | Tensor | None,
) -> tuple[Tensor, dict[str, Tensor]]:
    """Retention-form loss between final-norm image rows and the step-0 model's."""
    from .visual_distill import siglip2_distill_loss_sums

    anchor = final_hidden.reshape(-1, final_hidden.shape[-1])[:1].float().sum() * 0.0
    zero = anchor.detach()
    if isinstance(images, Tensor):
        images = list(images) if images.ndim == 3 else [images]
    if isinstance(positions, Tensor):
        positions = list(positions) if positions.ndim == 3 else [positions]
    blocks: list[tuple[int, Tensor]] = []
    if image_block_ids is not None and images and positions is not None:
        ids = image_block_ids.to(final_hidden.device)
        seqlen = int(ids.shape[1])
        for batch_index, row in enumerate(ids):
            for value in torch.unique(row[row >= 0]).tolist():
                where = (row == int(value)).nonzero(as_tuple=True)[0]
                if where.numel():
                    blocks.append((int(value), batch_index * seqlen + where))
    if blocks:
        if len(images) != len(positions):
            raise ValueError("image self-retention received mismatched patch/position lists")
        targets = image_self_retention_target_rows(model, images, positions)
        flat = final_hidden.reshape(-1, final_hidden.shape[-1])
        predictions, references = [], []
        for image_index, where in blocks:
            if image_index >= len(targets) or int(where.numel()) > int(
                targets[image_index].shape[0]
            ):
                raise ValueError("image rows do not align with the self-retention targets")
            predictions.append(flat[where])
            references.append(targets[image_index][: int(where.numel())])
        prediction = torch.cat(predictions).unsqueeze(0)
        sums = siglip2_distill_loss_sums(
            prediction,
            torch.cat(references).to(prediction).detach().unsqueeze(0),
            beta=float(getattr(model.config, "image_self_retention_smooth_l1_beta", 0.001)),
            amplitude_loss="smooth_l1",
        )
    else:
        sums = {
            "amplitude_sum": anchor,
            "amplitude_count": zero,
            "direction_sum": anchor,
            "direction_count": zero,
        }
    amplitude, _ = distributed_counted_mean(
        sums["amplitude_sum"], int(sums["amplitude_count"].item())
    )
    direction, _ = distributed_counted_mean(
        sums["direction_sum"], int(sums["direction_count"].item())
    )
    loss = (
        float(getattr(model.config, "image_self_retention_amplitude_weight", 1.0)) * amplitude
        + float(getattr(model.config, "image_self_retention_direction_weight", 1.0)) * direction
    )
    return loss, {
        "self_retention_amplitude_sum": sums["amplitude_sum"].detach(),
        "self_retention_amplitude_count": sums["amplitude_count"].detach(),
        "self_retention_direction_sum": sums["direction_sum"].detach(),
        "self_retention_direction_count": sums["direction_count"].detach(),
        "self_retention_valid_images": torch.tensor(float(len(blocks)), device=final_hidden.device),
    }


class ImageDepthRouter(nn.Module):
    """Per-layer sigmoid routers over image rows in the LM pass (X-dist, Arm R).

    Row ``l`` of ``weight`` and ``bias`` scores each image row entering decoder
    layer ``l + 1`` from its RMS-normalized residual. ``begin`` names the current
    forward's image rows; the layer hooks then keep a row whose gate exceeds 0.5,
    scale its layer update by the gate, and leave every other image row on its
    residual and out of that layer's keys and values. Text rows are never routed.
    The gates of one forward are kept for the compute penalty, and a prefill's key
    masks are kept for the cached decode steps that follow it.

    ``soft`` gating changes training only where the hard rule has no gradient: in
    training every image row is processed, its update scaled by its gate and
    ``log(gate)`` added to its key's attention logits at that layer, so lowering a
    gate removes the row gradually and the caption loss sees each step of it. At
    inference the 0.5 rule still drops a row, and a kept row takes the same scale
    and key bias as in training. The sigmoid's ``temperature`` buffer, annealed
    during training and saved with the weights, pushes gates toward 0 or 1 so the
    two agree; the 0.5 threshold does not depend on it.

    Two training-only options (off by default) let a soft router's gradient keep
    reading a row's value once its gate saturates. ``straight_through`` makes the
    training forward the inference forward (only rows above 0.5 are processed or
    visible as keys), while a skipped row's gate still gets the gradient of its
    gate-scaled update, ``dL/dscale``, which the layer computes for every row.
    ``grad_floor`` floors ``d gate / d logit`` (the logit before the temperature)
    at that value, so a saturated gate, whose sigmoid derivative ``g(1 - g) / T``
    is about 0, still moves with the caption loss and the penalty. ``soft_keys``
    (with ``straight_through``) keeps every image row visible as a key in training
    with its ``log(gate)`` bias, as the soft forward does, so a skipped row's key
    still gets the caption gradient; updates keep the inference rule. The trainer
    sets all three on every training forward from the run config.
    """

    def __init__(
        self, num_layers: int, hidden_size: int, *, init_bias: float, soft: bool = False
    ) -> None:
        super().__init__()
        self.num_layers = int(num_layers)
        self.init_bias = float(init_bias)
        self.soft = bool(soft)
        self.weight = nn.Parameter(torch.zeros(self.num_layers, int(hidden_size)))
        self.bias = nn.Parameter(torch.full((self.num_layers,), self.init_bias))
        if self.soft:
            self.register_buffer("temperature", torch.ones(()))
        self.straight_through = False
        self.grad_floor = 0.0
        self.soft_keys = False
        self._price: Tensor | None = None
        self._price_key: tuple[float, ...] = ()
        self._rows: Tensor | None = None
        self._remember_keys = False
        self._key_keep: list[Tensor | None] = [None] * self.num_layers
        self._key_bias: list[Tensor | None] = [None] * self.num_layers
        self._gates: list[Tensor] = []
        self._kept: list[Tensor] = []
        # Analysis hook: a dict accumulates kept and total image rows per layer.
        self.record: dict[str, list[int]] | None = None

    def reset_parameters(self) -> None:
        device, dtype = self.weight.device, self.weight.dtype
        if device.type == "meta":
            device = None
        self.weight = nn.Parameter(
            torch.zeros(self.num_layers, self.weight.shape[1], device=device, dtype=dtype)
        )
        self.bias = nn.Parameter(
            torch.full((self.num_layers,), self.init_bias, device=device, dtype=dtype)
        )
        if self.soft:
            self.register_buffer("temperature", torch.ones((), device=device))

    def set_temperature(self, value: float) -> None:
        """Soft gating: the sigmoid temperature for this training step."""
        with torch.no_grad():
            self.temperature.fill_(float(value))

    def begin(self, rows: Tensor | None, *, remember_keys: bool = False) -> None:
        """Start a forward over image rows ``rows`` (B, L), or none."""
        self._rows = rows
        self._remember_keys = bool(remember_keys)
        self._key_keep = [None] * self.num_layers
        self._key_bias = [None] * self.num_layers
        self._gates = []
        self._kept = []

    def decode(self) -> None:
        """A cached decode step: no image rows, the prefill key masks stay."""
        self._rows = None
        self._gates = []
        self._kept = []

    def logits(self, index: int, rows: Tensor) -> Tensor:
        """Gate logits of image rows (N, hidden) at layer ``index``, in fp32."""
        x = rows.float()
        x = x * torch.rsqrt(x.square().mean(-1, keepdim=True) + 1e-6)
        # An elementwise product and sum stays in fp32 under autocast.
        logits = (x * self.weight[index].float()).sum(-1) + self.bias[index].float()
        if self.soft:
            logits = logits / self.temperature.float()
        return logits

    def gate(self, index: int, rows: Tensor) -> Tensor:
        """Gates of image rows (N, hidden) at layer ``index``, in fp32."""
        return torch.sigmoid(self.logits(index, rows))

    def gate_and_log(self, logits: Tensor) -> tuple[Tensor, Tensor]:
        """``sigmoid`` and ``logsigmoid`` of tempered gate logits; in training with a
        ``grad_floor``, their backward floors ``d gate / d logit`` (pre-temperature)."""
        if self.training and self.grad_floor > 0.0 and self.soft:
            # The logits are divided by the temperature, so the floor in their units is
            # grad_floor * T (a tensor, so the step needs no host sync).
            return _FlooredGate.apply(logits, self.grad_floor * self.temperature.float())
        return torch.sigmoid(logits), nn.functional.logsigmoid(logits)

    def note(self, index: int, gate: Tensor, kept: Tensor) -> None:
        self._gates.append(gate)
        self._kept.append(kept.sum().detach())
        if self.record is not None:
            self.record["kept"][index] += int(kept.sum())
            self.record["rows"][index] += int(kept.numel())

    def start_recording(self) -> None:
        self.record = {"kept": [0] * self.num_layers, "rows": [0] * self.num_layers}

    def penalty(self, layer_weights: list[float] | None = None) -> tuple[Tensor, dict[str, Tensor]]:
        """DDP-global mean gate over this forward's image rows and layers, and its logs.

        ``layer_weights`` (one per layer) prices each layer's gates; empty or None
        prices every layer 1. The logged gate and keep values stay unweighted."""
        anchor = (self.weight.sum() + self.bias.sum()).float() * 0.0
        rows = int(self._gates[0].numel()) if self._gates else 0
        if self._gates and len(self._gates) != self.num_layers:
            raise RuntimeError("image router saw a forward that skipped some layers")
        gates = torch.cat(self._gates) if self._gates else anchor.reshape(1)[:0]
        priced = gates
        if layer_weights:
            key = tuple(float(weight) for weight in layer_weights)
            if len(key) != self.num_layers:
                raise ValueError(
                    f"image router got {len(key)} penalty layer weights for {self.num_layers} layers"
                )
            if self._price is None or self._price_key != key or self._price.device != anchor.device:
                # Built once, so the step needs no host-to-device copy.
                self._price = torch.tensor(key, dtype=torch.float32, device=anchor.device)
                self._price_key = key
            if self._gates:
                priced = torch.cat(
                    [gate * self._price[index] for index, gate in enumerate(self._gates)]
                )
        mean, _ = distributed_counted_mean(anchor + priced.sum(), int(gates.numel()))
        device = anchor.device
        components = {
            "route_image_rows": torch.tensor(float(rows), device=device),
            "route_gate_sum": gates.detach().sum() / self.num_layers,
            "route_keep_sum": (
                torch.stack(self._kept).sum().float() / self.num_layers
                if self._kept
                else torch.zeros((), device=device)
            ),
        }
        for index in range(self.num_layers):
            kept = self._kept[index].float() if self._kept else torch.zeros((), device=device)
            components[f"route_keep_l{index + 1:02d}_sum"] = kept
        return mean, components

    def summary(self) -> dict[str, Any]:
        """Recorded keep fraction per layer, and the image KV and prefill cost it implies."""
        if self.record is None:
            raise RuntimeError("image router recording was not started")
        kept, rows = self.record["kept"], self.record["rows"]
        keep = [k / r if r else float("nan") for k, r in zip(kept, rows, strict=True)]
        mean_keep = sum(kept) / max(sum(rows), 1)
        return {
            "keep_fraction_per_layer": keep,
            "mean_keep_fraction": mean_keep,
            "image_rows_per_layer": rows,
            # LM-pass image KV relative to keeping every image row at every layer
            # (X-dist and N-dist cache one row per image token per layer).
            "image_kv_fraction": mean_keep,
            # Image prefill in units of one 28-layer pass over the image rows:
            # the tower's full pass plus the kept LM-pass layers (X-dist 2, N-dist 1).
            "image_prefill_passes": 1.0 + mean_keep,
        }


class _FlooredGate(torch.autograd.Function):
    """``(sigmoid(u), logsigmoid(u))`` whose backward uses ``max(g(1 - g), floor)`` as
    ``d g / d u``, so a saturated gate keeps a gradient; above the floor this is the
    plain sigmoid backward. On a floored row the log-gate path (the soft forward's key
    bias) uses ``max(1 - g, min(floor / g, 1))`` as ``d log g / d u``: the floored
    ``d g / d u`` divided by ``g`` for a gate saturated open, but never more than 1,
    the largest value of the true ``d log g / d u``. Uncapped, ``floor / g`` grows
    without bound as a closed gate goes to 0, and a closed key with a high attention
    score then gives the router a gradient orders of magnitude above the rest of the
    model's (svlm-route-value-gate run F's grad-norm spikes)."""

    @staticmethod
    def forward(ctx: Any, logits: Tensor, floor: Tensor) -> tuple[Tensor, Tensor]:
        gate = torch.sigmoid(logits)
        ctx.save_for_backward(logits, gate, floor)
        return gate, nn.functional.logsigmoid(logits)

    @staticmethod
    def backward(ctx: Any, grad_gate: Tensor, grad_log: Tensor) -> tuple[Tensor, None]:
        logits, gate, floor = ctx.saved_tensors
        closed = torch.sigmoid(-logits)
        slope = gate * closed
        floored = slope < floor
        # floor / g, capped at 1; a gate that underflowed to 0 takes the cap.
        safe = torch.where(gate > 0, gate, torch.ones_like(gate))
        lifted = torch.where(gate > 0, torch.clamp(floor / safe, max=1.0), torch.ones_like(gate))
        floored_grad = grad_gate * floor + grad_log * torch.maximum(closed, lifted)
        grad = torch.where(floored, floored_grad, grad_gate * slope + grad_log * closed)
        return grad, None


def image_router_penalty_weight(config: Any, step: int) -> float:
    """Router penalty weight at an optimizer step: 0 until ``penalty_start``, then a
    linear ramp over ``penalty_ramp`` (fractions of the schedule) to full."""
    weight = float(getattr(config, "image_depth_router_penalty_weight", 0.0) or 0.0)
    steps = int(getattr(config, "image_depth_router_schedule_steps", 0) or 0)
    if weight <= 0.0 or steps <= 0:
        return weight
    progress = step / steps - float(getattr(config, "image_depth_router_penalty_start", 0.0))
    ramp = float(getattr(config, "image_depth_router_penalty_ramp", 0.0))
    if ramp <= 0.0:
        return weight if progress >= 0.0 else 0.0
    return weight * min(max(progress / ramp, 0.0), 1.0)


def image_router_temperature(config: Any, step: int) -> float:
    """Soft router's sigmoid temperature at an optimizer step: 1 until
    ``anneal_start``, then log-linear to ``temperature_end`` at ``anneal_end``
    (fractions of the schedule; 1.0 is the schedule's end), held after it."""
    end = float(getattr(config, "image_depth_router_temperature_end", 1.0))
    steps = int(getattr(config, "image_depth_router_schedule_steps", 0) or 0)
    start = float(getattr(config, "image_depth_router_anneal_start", 0.0))
    stop = float(getattr(config, "image_depth_router_anneal_end", 1.0))
    if end == 1.0 or steps <= 0:
        return 1.0
    progress = min(max((step / steps - start) / (stop - start), 0.0), 1.0)
    return end**progress


def _image_router_attention_mask(
    mask: Tensor | None,
    key_keep: Tensor,
    query_len: int,
    past_len: int,
    key_bias: Tensor | None = None,
    dtype: torch.dtype | None = None,
) -> Tensor:
    """The layer's attention mask with the routed-out image keys removed.

    ``key_bias`` (B, K), the soft router's ``log(gate)`` per key, is added to the
    logits of every visible key, giving a ``dtype`` float mask.
    """
    batch, key_len = key_keep.shape
    device = key_keep.device
    if mask is None:
        # Stock SDPA elides the causal mask for unpadded inputs; rebuild it.
        query_pos = torch.arange(query_len, device=device) + past_len
        key_pos = torch.arange(key_len, device=device)
        mask = (key_pos[None, :] <= query_pos[:, None])[None, None].expand(
            batch, 1, query_len, key_len
        )
    if mask.shape[-1] != key_len or mask.shape[-2] != query_len:
        raise ValueError("image router key mask does not match the attention mask")
    keys = key_keep[:, None, None, :]
    if mask.dtype == torch.bool:
        routed = mask & keys
    else:
        routed = mask.masked_fill(~keys, torch.finfo(mask.dtype).min)
    if past_len == 0 and query_len == key_len:
        # A routed-out row still attends to itself, so no query row is empty;
        # its output is discarded by the layer's output hook.
        eye = torch.eye(key_len, dtype=torch.bool, device=device)[None, None]
        routed = routed | eye if routed.dtype == torch.bool else routed.masked_fill(eye, 0.0)
    if key_bias is not None:
        if dtype is None:
            raise ValueError("a biased image router mask needs a dtype")
        bias = key_bias[:, None, None, :].to(dtype)
        if routed.dtype == torch.bool:
            routed = torch.where(routed, bias, torch.finfo(dtype).min)
        else:
            routed = routed.to(dtype) + bias
    return routed


def _image_router_pre_hook(layer: Any, args: Any, kwargs: dict[str, Any]) -> Any:
    """Score this layer's image rows and drop the routed-out ones from its keys."""
    router = layer._image_depth_router[0]
    index = layer._image_router_index
    hidden = args[0] if args else kwargs["hidden_states"]
    rows = router._rows
    if rows is not None:
        if tuple(rows.shape) != tuple(hidden.shape[:2]):
            raise RuntimeError("image router rows do not match the layer input")
        logits = router.logits(index, hidden[rows])
        gate, log_gate = router.gate_and_log(logits)
        kept = gate > 0.5
        # Hard gating, soft gating at inference and straight-through training process
        # only kept rows; soft training processes every row.
        soft_train = router.soft and router.training and not router.straight_through
        active = torch.ones_like(kept) if soft_train else kept
        # Rows visible as keys: the processed rows, or with straight-through soft keys
        # in training, every row (its log(gate) bias then prices a skipped row's key).
        visible = active
        if router.soft and router.training and router.straight_through and router.soft_keys:
            visible = torch.ones_like(kept)
        skipped = rows.clone()
        skipped[rows] = ~visible
        key_keep = ~skipped
        key_bias = None
        if router.soft:
            # log(gate) on each visible image row's key; text keys and dropped
            # rows (hidden by key_keep) take 0.
            log_gate = torch.where(visible, log_gate, torch.zeros_like(logits))
            key_bias = torch.zeros(rows.shape, dtype=gate.dtype, device=gate.device)
            key_bias = key_bias.masked_scatter(rows, log_gate)
        layer._image_router_state = (hidden, rows, gate, active)
        router.note(index, gate, kept)
        if router._remember_keys:
            router._key_keep[index] = key_keep
            router._key_bias[index] = None if key_bias is None else key_bias.detach()
        mask = _image_router_attention_mask(
            kwargs.get("attention_mask"),
            key_keep,
            int(hidden.shape[1]),
            0,
            key_bias,
            hidden.dtype,
        )
    elif router._key_keep[index] is not None:
        # Cached decode: newly decoded text keys stay visible, routed-out
        # prefill image keys stay hidden.
        past = kwargs.get("past_key_values")
        if past is None:
            raise RuntimeError("image router decode masks need the KV cache")
        query_len = int(hidden.shape[1])
        past_len = int(past.get_seq_length(layer.self_attn.layer_idx))
        key_keep = router._key_keep[index]
        batch = int(hidden.shape[0])
        if key_keep.shape[0] != batch:
            if batch % key_keep.shape[0]:
                raise ValueError("image router key mask batch does not divide attention batch")
            key_keep = key_keep.repeat_interleave(batch // key_keep.shape[0], dim=0)
        key_len = past_len + query_len
        if key_keep.shape[1] > key_len:
            raise ValueError("image router key mask is longer than the KV cache")
        key_keep = nn.functional.pad(key_keep, (0, key_len - key_keep.shape[1]), value=True)
        key_bias = router._key_bias[index]
        if key_bias is not None:
            if key_bias.shape[0] != batch:
                key_bias = key_bias.repeat_interleave(batch // key_bias.shape[0], dim=0)
            key_bias = nn.functional.pad(key_bias, (0, key_len - key_bias.shape[1]), value=0.0)
        mask = _image_router_attention_mask(
            kwargs.get("attention_mask"), key_keep, query_len, past_len, key_bias, hidden.dtype
        )
    else:
        return None
    return args, {**kwargs, "attention_mask": mask}


def _image_router_output_hook(layer: Any, _args: Any, output: Any) -> Any:
    """Processed image rows take the gate-scaled layer update; skipped rows keep their input."""
    state = layer._image_router_state
    if state is None:
        return None
    layer._image_router_state = None
    hidden_in, rows, gate, active = state
    hidden = output[0] if isinstance(output, tuple) else output
    before = hidden_in[rows].float()
    router = layer._image_depth_router[0]
    if router.straight_through and router.training:
        # Forward: the inference scale (gate if kept, else 0, exactly). Backward: every
        # row's gate gets d loss / d scale, the value of its computed layer update.
        scale = (gate - torch.where(active, torch.zeros_like(gate), gate).detach())[:, None]
    else:
        scale = torch.where(active, gate, torch.zeros_like(gate))[:, None]
    routed = before + scale * (hidden[rows].float() - before)
    replaced = hidden.masked_scatter(rows.unsqueeze(-1), routed.to(hidden.dtype))
    return (replaced, *output[1:]) if isinstance(output, tuple) else replaced


def install_image_depth_router(model: Any, config: Any) -> None:
    """Install the learned image-row router on every decoder layer (Arm R)."""
    if not bool(getattr(config, "image_depth_router", False)):
        return
    if (
        bool(getattr(config, "visual_expert", False))
        or bool(getattr(config, "visual_expert_lora", False))
        or str(getattr(config, "cross_modal_mask_mode", "none") or "none") != "none"
        or str(getattr(config, "source_routed_attention_mode", "none") or "none") != "none"
        or bool(getattr(config, "read_depth_mix", False))
        or bool(getattr(config, "shared_image_preparation", False))
        or getattr(config, "deepstack_layers", [])
    ):
        raise ValueError(
            "the image router needs a plain causal reader: no visual experts, cross-modal "
            "mask, source routing, read depth, shared preparation or DeepStack"
        )
    gating = str(getattr(config, "image_depth_router_gating", "hard") or "hard")
    if gating not in ("hard", "soft"):
        raise ValueError(f"image router gating must be hard or soft, got {gating!r}")
    router = ImageDepthRouter(
        len(model.layers),
        int(config.hidden_size),
        init_bias=float(getattr(config, "image_depth_router_init_bias", 3.0)),
        soft=gating == "soft",
    )
    model.image_depth_router = router
    for index, layer in enumerate(model.layers):
        if "forward" in vars(layer) or "forward" in vars(layer.self_attn):
            raise ValueError("the image router cannot stack with another layer forward")
        layer._image_depth_router = [router]
        layer._image_router_index = index
        layer._image_router_state = None
        layer.register_forward_pre_hook(_image_router_pre_hook, with_kwargs=True)
        layer.register_forward_hook(_image_router_output_hook)
    log.info(
        "Installed the image-row router in all %d layers (bias %.3g, %s gating).",
        len(model.layers),
        router.init_bias,
        gating,
    )


def init_image_depth_router(model: Any) -> None:
    """Fresh builds: replace the missing-key router parameters with their start."""
    router = getattr(model, "image_depth_router", None)
    if router is not None:
        router.reset_parameters()


class SelfDistillTeacher(nn.Module):
    """Parameters of Arm S's two-pass path that the single pass never uses.

    ``norms``: the second pass's own RMSNorm gains, one per decoder layer for the
    input, post-attention, query and key norms, plus the final norm.
    ``plain_reader_pass`` swaps them in for the LM's gains, which the single pass
    keeps. ``connector``: a residual two-layer GELU MLP on the spliced image rows,
    applied in RMS-normalized units (``self_distill_two_pass_embeds``). At a fresh
    build the gains copy the LM's and the connector's output layer is zero, so the
    teacher starts exactly at the shared-weight path; the KL teacher is detached,
    so these parameters train only through the two-pass CE.

    ``reader``: the second pass's image reader, SMA-60 R-SEP's separate image
    softmax moved into the second pass. Each layer's text queries also read the
    second pass's image rows (the re-encoded rows, on their own K/V there, the text
    projections) in a softmax over image keys alone, written through a per-layer
    W_O (``reader_o``) that starts at zero, on top of the plain causal read; see
    ``_self_distill_reader_attention_forward``. ``plain_reader_pass`` arms it, so
    the single pass never runs it, and a fresh reader leaves the two-pass path
    exactly as it was. With ``self_distill_second_pass_separate_sources`` the
    reader is R-SEP proper instead: the text queries' plain read drops the image
    keys, so text reads text and image in two separate softmaxes, and a fresh
    reader starts the second pass's text blind to the image.
    """

    # The norms of one decoder layer that the teacher owns: attribute, module path.
    LAYER_NORMS = (
        ("input_norms", "input_layernorm"),
        ("post_attention_norms", "post_attention_layernorm"),
        ("q_norms", "self_attn.q_norm"),
        ("k_norms", "self_attn.k_norm"),
    )

    def __init__(
        self,
        num_layers: int,
        hidden_size: int,
        head_dim: int,
        *,
        norms: bool,
        connector: bool,
        reader_width: int = 0,
    ) -> None:
        super().__init__()
        self.norms = bool(norms)
        if self.norms:
            widths = {"q_norms": head_dim, "k_norms": head_dim}
            for name, _ in self.LAYER_NORMS:
                width = int(widths.get(name, hidden_size))
                setattr(
                    self,
                    name,
                    nn.ParameterList(
                        nn.Parameter(torch.ones(width)) for _ in range(int(num_layers))
                    ),
                )
            self.final_norm = nn.Parameter(torch.ones(int(hidden_size)))
        self.connector = (
            nn.Sequential(
                nn.Linear(hidden_size, hidden_size),
                nn.GELU(),
                nn.Linear(hidden_size, hidden_size),
            )
            if connector
            else None
        )
        # The second-pass image reader's W_O, one per layer: attention width (all
        # query heads) to the hidden size, bias-free like the LM's O.
        self.reader_o = (
            nn.ModuleList(
                nn.Linear(int(reader_width), hidden_size, bias=False)
                for _ in range(int(num_layers))
            )
            if reader_width
            else None
        )

    def reset_parameters(self, backbone: Any) -> None:
        """Gains from the backbone's current norms; a fresh, zero-output connector
        and zero reader W_O."""
        if self.norms:
            for name, path in self.LAYER_NORMS:
                gains = nn.ParameterList(
                    nn.Parameter(layer.get_submodule(path).weight.detach().clone())
                    for layer in backbone.layers
                )
                setattr(self, name, gains)
            self.final_norm = nn.Parameter(backbone.norm.weight.detach().clone())
        if self.connector is not None:
            self.connector[0].reset_parameters()
            nn.init.zeros_(self.connector[2].weight)
            nn.init.zeros_(self.connector[2].bias)
        if self.reader_o is not None:
            for writer in self.reader_o:
                nn.init.zeros_(writer.weight)

    def norm_swaps(self, backbone: Any) -> list[tuple[Any, nn.Parameter]]:
        """(norm module, teacher gain) pairs of the second pass; none without norms."""
        if not self.norms:
            return []
        swaps = [
            (layer.get_submodule(path), getattr(self, name)[index])
            for name, path in self.LAYER_NORMS
            for index, layer in enumerate(backbone.layers)
        ]
        return [*swaps, (backbone.norm, self.final_norm)]


def install_self_distill_teacher(model: Any, config: Any) -> None:
    """Build the two-pass path's own parameters (Arm S follow-ups), when configured."""
    norms = bool(getattr(config, "self_distill_teacher_norms", False))
    connector = bool(getattr(config, "self_distill_teacher_connector", False))
    reader = bool(getattr(config, "self_distill_second_pass_image_reader", False))
    separate = bool(getattr(config, "self_distill_second_pass_separate_sources", False))
    if separate and not reader:
        raise ValueError("second-pass separate sources require the second-pass image reader")
    if not (norms or connector or reader):
        return
    hidden = int(config.hidden_size)
    head_dim = int(getattr(config, "head_dim", None) or hidden // config.num_attention_heads)
    teacher = SelfDistillTeacher(
        len(model.layers),
        hidden,
        head_dim,
        norms=norms,
        connector=connector,
        reader_width=int(config.num_attention_heads) * head_dim if reader else 0,
    )
    model.self_distill_teacher = teacher
    if teacher.reader_o is None:
        return
    for layer, writer in zip(model.layers, teacher.reader_o, strict=True):
        attention = layer.self_attn
        if "forward" in vars(attention):
            raise ValueError(
                "the second-pass image reader wraps the attention class forward, which "
                "another option already replaced"
            )
        # A nonregistered reference: the teacher owns the writer.
        attention._self_distill_reader_o = [writer]
        # R-SEP proper: the text queries' plain read drops the image keys.
        attention._self_distill_reader_separate = separate
        attention._self_distill_reader_armed = False
        attention._self_distill_reader_rows = None
        attention._self_distill_reader_cached_keys = None
        attention.forward = _self_distill_reader_attention_forward.__get__(
            attention, type(attention)
        )


def init_self_distill_teacher(model: Any) -> None:
    """Fresh builds: copy the LM's norm gains and zero the connector's output and the
    reader's W_O."""
    teacher = getattr(model, "self_distill_teacher", None)
    if teacher is not None:
        teacher.reset_parameters(model)


class RecursiveEncoder(nn.Module):
    """The state Arm L's looped encoding pass carries between its iterations.

    One residual GELU MLP connector per fuse layer below the stack's last, and one
    zero-initialized embedding per inter-iteration step. The LAST layer's connector
    is not here: it is ``SelfDistillTeacher.connector``, the one the committed
    two-pass splice already applies, so listing the final layer in ``fuse_layers``
    adds no parameters and no state-dict key moves. Every connector's output layer
    starts at zero and every embedding at zero, so a fresh loop writes nothing and
    iteration 1 is exactly Arm P's encoding pass.

    ``embedding(step)`` is the vector added when building iteration ``step + 2``'s
    input; past the trained depth it repeats the last one, LoopViT's identity
    extrapolation, which is what scoring a trained checkpoint at K > K_train needs.
    """

    def __init__(
        self,
        hidden_size: int,
        *,
        fuse_layers: list[int],
        depth: int,
        iterations: int,
        iteration_embedding: bool,
    ) -> None:
        super().__init__()
        self.depth = int(depth)
        self.fuse_layers = sorted({int(layer) for layer in fuse_layers})
        if not self.fuse_layers:
            raise ValueError("recursive_encode.fuse_layers must name at least one layer")
        if self.fuse_layers[0] < 1 or self.fuse_layers[-1] > self.depth:
            raise ValueError(
                f"recursive_encode.fuse_layers {self.fuse_layers} must lie in [1, {self.depth}]"
            )
        # The layers whose output a forward hook must keep; the last layer's output
        # is the backbone's own final hidden state, which needs no tap.
        self.tapped_layers = [layer for layer in self.fuse_layers if layer != self.depth]
        self.connectors = nn.ModuleList(
            nn.Sequential(
                nn.Linear(hidden_size, hidden_size),
                nn.GELU(),
                nn.Linear(hidden_size, hidden_size),
            )
            for _ in self.tapped_layers
        )
        self.iteration_embeddings = (
            nn.ParameterList(
                nn.Parameter(torch.zeros(int(hidden_size)))
                for _ in range(max(int(iterations) - 1, 0))
            )
            if iteration_embedding
            else None
        )

    def reset_parameters(self) -> None:
        """Fresh connectors with a zero output layer and zero iteration embeddings."""
        for connector in self.connectors:
            connector[0].reset_parameters()
            nn.init.zeros_(connector[2].weight)
            nn.init.zeros_(connector[2].bias)
        if self.iteration_embeddings is not None:
            for embedding in self.iteration_embeddings:
                nn.init.zeros_(embedding)

    def embedding(self, step: int) -> Tensor | None:
        """The embedding of inter-iteration ``step`` (0-based), repeating the last."""
        embeddings = self.iteration_embeddings
        if not embeddings:
            return None
        return embeddings[min(int(step), len(embeddings) - 1)]


def install_recursive_encoder(model: Any, config: Any) -> None:
    """Build Arm L's inter-iteration state, when configured (structural).

    Only the structural fields are readable here: ``self_distill`` itself is set on the
    config AFTER construction (vlm.load_model), so the loop's requirement that the two-pass
    path be on is checked there instead, beside the structure check of a reload.
    """
    if not bool(getattr(config, "recursive_encode", False)):
        return
    depth = len(model.layers)
    fuse_layers = [int(layer) for layer in getattr(config, "recursive_encode_fuse_layers", [depth])]
    if depth in fuse_layers and not bool(getattr(config, "self_distill_teacher_connector", False)):
        raise ValueError(
            f"recursive_encode.fuse_layers names the last layer ({depth}), whose connector is "
            "self_distill.teacher_connector; enable it or drop the layer"
        )
    model.recursive_encoder = RecursiveEncoder(
        int(config.hidden_size),
        fuse_layers=fuse_layers,
        depth=depth,
        iterations=int(getattr(config, "recursive_encode_iterations", 1)),
        iteration_embedding=bool(getattr(config, "recursive_encode_iteration_embedding", True)),
    )


def init_recursive_encoder(model: Any) -> None:
    """Fresh builds: zero the loop's connector outputs and iteration embeddings."""
    encoder = getattr(model, "recursive_encoder", None)
    if encoder is not None:
        encoder.reset_parameters()


def recursive_encode_weights(iterations: int, decay: float) -> list[float]:
    """Geometric per-iteration loss weights ``w_k ∝ decay^(K-k)``, summing to one.

    K=3, decay=0.6 gives (0.184, 0.306, 0.510) and an expected sampled depth of 2.33.
    """
    raw = [float(decay) ** (int(iterations) - k) for k in range(1, int(iterations) + 1)]
    total = sum(raw)
    if total <= 0.0:
        raise ValueError(f"recursive_encode.loss_decay {decay} gives no positive weight")
    return [value / total for value in raw]


def recursive_encode_depth(model: Any, step: int) -> int:
    """The number of encoding iterations this optimizer step runs.

    ``sample_depth`` draws k ~ Categorical(w) from a generator seeded by the step, so
    every data-parallel rank draws the SAME depth and runs the same graph; without it
    every step runs the full depth.
    """
    iterations = int(getattr(model.config, "recursive_encode_iterations", 1))
    if iterations <= 1 or not bool(getattr(model.config, "recursive_encode_sample_depth", True)):
        return max(iterations, 1)
    weights = recursive_encode_weights(
        iterations, float(getattr(model.config, "recursive_encode_loss_decay", 0.6))
    )
    generator = torch.Generator().manual_seed(
        (int(getattr(model.config, "seed", 0) or 0) * 1_000_003 + int(step)) % (2**63 - 1)
    )
    drawn = torch.multinomial(torch.tensor(weights), 1, generator=generator)
    return int(drawn.item()) + 1


def recursive_encode_eval_depth(model: Any) -> int:
    """The depth a scorer runs: ``eval_iterations`` when set, else the trained one."""
    trained = max(int(getattr(model.config, "recursive_encode_iterations", 1)), 1)
    override = int(getattr(model.config, "recursive_encode_eval_iterations", 0) or 0)
    return max(override, 1) if override else trained


def recursive_encode_taps(model: Any, kept: dict[int, Tensor]) -> list[Any]:
    """Forward hooks keeping each tapped fuse layer's output of the pass they scope.

    The caller removes them before backward ever runs, as the distillation captures
    do, so gradient-checkpointing recomputation can never re-fire them. Each call
    overwrites ``kept``, so it always holds the latest iteration's rows.
    """
    encoder = getattr(model.model, "recursive_encoder", None)
    if encoder is None:
        return []

    def keep(layer: int) -> Any:
        def hook(_module: Any, _args: Any, output: Any) -> None:
            kept[layer] = output[0] if isinstance(output, tuple) else output

        return hook

    return [
        model.model.layers[layer - 1].register_forward_hook(keep(layer))
        for layer in encoder.tapped_layers
    ]


def recursive_encode_next_embeds(
    model: Any,
    *,
    inputs_embeds: Tensor,
    rows: Tensor,
    final_hidden: Tensor,
    kept: dict[int, Tensor],
    step: int,
) -> tuple[Tensor, Tensor]:
    """The next iteration's inputs, and the relative size of the change it makes.

    ``V^(k+1) = V^(1) + scale * (sum_l MLP_l(H_l^(k)/rms) + e_k)`` on the image rows,
    ``scale`` the RMS of each row's OWN stem embedding, as the two-pass splice scales
    its connector. Writing the residual onto the stem rather than replacing them is
    what keeps a late iteration from drifting off the embedding manifold. The
    embedding rides at the same scale, so no row is swamped by an absolute vector.
    """
    encoder = model.model.recursive_encoder
    stem_rows = inputs_embeds[rows].float()
    scale = stem_rows.square().mean(-1, keepdim=True).clamp_min(1e-12).sqrt()
    update = torch.zeros_like(stem_rows)
    sources = [(layer, kept[layer]) for layer in encoder.tapped_layers]
    connectors = list(encoder.connectors)
    if encoder.depth in encoder.fuse_layers:
        sources.append((encoder.depth, final_hidden))
        connectors.append(model.model.self_distill_teacher.connector)
    for (_layer, hidden), connector in zip(sources, connectors, strict=True):
        mature = hidden[rows].float()
        rms = mature.square().mean(-1, keepdim=True).clamp_min(1e-12).sqrt()
        weight = connector[0].weight
        update = update + connector((mature / rms).to(weight.dtype)).float()
    embedding = encoder.embedding(step)
    if embedding is not None:
        update = update + embedding.float()
    delta = scale * update
    next_rows = stem_rows + delta
    change = (
        delta.norm() / stem_rows.norm().clamp_min(1e-12)
        if stem_rows.numel()
        else stem_rows.new_zeros(())
    )
    embeds = inputs_embeds.masked_scatter(rows.unsqueeze(-1), next_rows.to(inputs_embeds.dtype))
    return embeds, change.detach()


def recursive_encode_image_rows(
    model: Any,
    *,
    mrope_positions: Tensor | None,
    inputs_embeds: Tensor,
    attention_mask: Tensor | None,
    position_ids: Tensor | None,
    image_block_ids: Tensor,
    first_hidden: Tensor,
    kept: dict[int, Tensor],
    iterations: int,
) -> tuple[list[Tensor], Tensor]:
    """Arm L's looped encoding pass: every iteration's final hidden, and its drift.

    Iteration 1 is the pass the caller already ran (``first_hidden``, with ``kept``
    holding its tapped fuse layers). Each further iteration reruns the SAME backbone
    with pass 1's own arguments and live state -- the cross-modal masks, the
    visual-expert routing that puts image rows on the image weights, and the 2D image
    MRoPE -- over ``recursive_encode_next_embeds``'s inputs, so it is pass 1 with new
    image rows and nothing else. Only the image rows carry state: an inner iteration's
    TEXT rows are discarded and pass 1's kept, as devtools/extra_passes.py does, so the
    single pass stays a well-defined read-out and the splice (which reads image rows
    alone) is the only place the loop's output can enter. ``iterations <= 1`` runs
    nothing and returns pass 1.

    The second return is the mean over the steps taken of ``‖δ_k‖ / ‖V^(1)‖`` (zero
    when none), ``δ_k = V^(k+1) − V^(1)`` being step k's write onto the stem image
    rows (``recursive_encode_next_embeds``): the size of each iteration's residual
    relative to the stem rows, not the contraction ``‖V^(k+1) − V^(k)‖ / ‖V^(k)‖``.
    """
    iterates = [first_hidden]
    changes: list[Tensor] = []
    if iterations <= 1:
        return iterates, first_hidden.new_zeros(())
    rows = image_block_ids.ge(0).to(first_hidden.device)
    embeds = inputs_embeds
    for step in range(iterations - 1):
        embeds, change = recursive_encode_next_embeds(
            model,
            inputs_embeds=inputs_embeds,
            rows=rows,
            final_hidden=iterates[-1],
            kept=kept,
            step=step,
        )
        changes.append(change)
        kept.clear()
        handles = recursive_encode_taps(model, kept)
        try:
            hidden = model.model_forward_with_mrope(
                mrope_positions,
                inputs_embeds=embeds,
                attention_mask=attention_mask,
                position_ids=position_ids,
                use_cache=False,
            ).last_hidden_state
        finally:
            for handle in handles:
                handle.remove()
        iterates.append(torch.where(rows.unsqueeze(-1), hidden, first_hidden))
    return iterates, torch.stack(changes).mean()


def self_distill_reader_attentions(model: Any) -> list[nn.Module]:
    """The attention modules carrying the second-pass image reader (empty without it)."""
    layers = getattr(getattr(model, "model", model), "layers", None) or []
    return [
        layer.self_attn
        for layer in layers
        if getattr(layer.self_attn, "_self_distill_reader_o", None) is not None
    ]


def _self_distill_reader_keys(
    attention: Any,
    *,
    batch_size: int,
    query_length: int,
    key_length: int,
    device: torch.device,
) -> tuple[Tensor, Tensor]:
    """Image keys and image queries of one second-pass attention call.

    ``_self_distill_reader_rows`` holds the call's image rows (``plain_reader_pass``
    sets them; None means all rows are text). The keys of a cached call are the
    prefix's, kept from the call that filled it, followed by the new rows, so the
    decode steps of two-pass generation still find the prompt's image rows; a call
    with no prefix starts the record afresh.
    """
    rows = attention._self_distill_reader_rows
    current = (
        torch.zeros(batch_size, query_length, dtype=torch.bool, device=device)
        if rows is None
        else rows.to(device=device, dtype=torch.bool)
    )
    if current.shape[0] != batch_size and batch_size % current.shape[0] == 0:
        current = current.repeat_interleave(batch_size // current.shape[0], dim=0)
    if tuple(current.shape) != (batch_size, query_length):
        raise ValueError(
            f"second-pass reader rows {tuple(current.shape)} do not match the attention "
            f"call {(batch_size, query_length)}"
        )
    past_length = key_length - query_length
    if past_length < 0:
        raise ValueError("second-pass reader saw fewer keys than queries")
    if past_length == 0:
        keys = current
    else:
        prefix = attention._self_distill_reader_cached_keys
        if prefix is None:
            prefix = torch.zeros(batch_size, past_length, dtype=torch.bool, device=device)
        prefix = prefix.to(device=device)
        if prefix.shape[0] != batch_size and batch_size % prefix.shape[0] == 0:
            prefix = prefix.repeat_interleave(batch_size // prefix.shape[0], dim=0)
        if tuple(prefix.shape) != (batch_size, past_length):
            raise ValueError(
                "second-pass reader key record does not match the KV-cache prefix: "
                f"{tuple(prefix.shape)} != {(batch_size, past_length)}"
            )
        keys = torch.cat((prefix, current), dim=1)
    attention._self_distill_reader_cached_keys = keys.detach()
    return keys, current


def _self_distill_reader_allowed(
    attention_mask: Tensor | None, *, query_length: int, key_length: int, device: torch.device
) -> Tensor:
    """The plain read's allowed (query, key) edges as a boolean [B or 1, 1, Lq, Lk] mask."""
    if attention_mask is None:
        # The class forward's SDPA runs is_causal: key j is visible to query i up to
        # the query's own position after the cached prefix.
        query_positions = torch.arange(query_length, device=device) + (key_length - query_length)
        key_positions = torch.arange(key_length, device=device)
        return (key_positions[None, :] <= query_positions[:, None])[None, None]
    mask = attention_mask[..., :key_length].to(device=device)
    if mask.dtype == torch.bool:
        return mask
    return mask > torch.finfo(mask.dtype).min / 2


def _self_distill_reader_attention_forward(
    self: Any,
    hidden_states: Tensor,
    position_embeddings: tuple[Tensor, Tensor],
    attention_mask: Tensor | None,
    past_key_values: Any | None = None,
    **kwargs: Any,
) -> tuple[Tensor, Tensor | None]:
    """Qwen3 attention, plus the second-pass image reader of the text queries.

    Unarmed (the single pass, and any call outside ``plain_reader_pass``) this is
    the class forward. Armed, it computes the class forward's plain causal read
    with the same operations, and every text query also reads the image keys
    alone: a second softmax over the same Q, K and V restricted to the call's
    image rows (in the second pass these are the re-encoded image rows on their
    own K/V, the text projections), whose message enters the residual stream
    through the layer's reader W_O. Image-row queries keep the plain read, and a
    text query with no image key before it gets no message. A zero W_O leaves the
    output exactly the plain read.

    With ``_self_distill_reader_separate`` (R-SEP proper) the text queries' plain
    read also loses the image keys, so text reads text over text keys alone and the
    image only through the separate softmax and W_O; image-row queries and text
    queries before the first image key keep the plain read, and a zero W_O leaves
    the second pass's text blind to the image.
    """
    if not self._self_distill_reader_armed:
        return type(self).forward(
            self,
            hidden_states,
            position_embeddings,
            attention_mask,
            past_key_values=past_key_values,
            **kwargs,
        )
    input_shape = hidden_states.shape[:-1]
    hidden_shape = (*input_shape, -1, self.head_dim)
    query_states = self.q_norm(self.q_proj(hidden_states).view(hidden_shape)).transpose(1, 2)
    key_states = self.k_norm(self.k_proj(hidden_states).view(hidden_shape)).transpose(1, 2)
    value_states = self.v_proj(hidden_states).view(hidden_shape).transpose(1, 2)
    cos, sin = position_embeddings
    # Resolved as the class forward resolves it, a module global at call time, so the
    # fused-rotary throughput lever applies here too.
    rotary = sys.modules[type(self).__module__].apply_rotary_pos_emb
    query_states, key_states = rotary(query_states, key_states, cos, sin)
    if past_key_values is not None:
        key_states, value_states = past_key_values.update(key_states, value_states, self.layer_idx)
    attention_interface = ALL_ATTENTION_FUNCTIONS.get_interface(
        self.config._attn_implementation, eager_attention_forward
    )
    dropout = 0.0 if not self.training else self.attention_dropout
    key_length = int(key_states.shape[-2])
    image_keys, image_queries = _self_distill_reader_keys(
        self,
        batch_size=int(hidden_states.shape[0]),
        query_length=int(hidden_states.shape[1]),
        key_length=key_length,
        device=hidden_states.device,
    )
    causal = _self_distill_reader_allowed(
        attention_mask,
        query_length=int(hidden_states.shape[1]),
        key_length=key_length,
        device=hidden_states.device,
    )
    plain_mask = attention_mask
    if getattr(self, "_self_distill_reader_separate", False):
        # R-SEP proper: text queries read text keys alone in the plain softmax; image
        # rows keep their plain read. Every text query keeps its own key, so no row
        # of the mask is empty.
        plain_mask = causal & (image_queries[:, None, :, None] | ~image_keys[:, None, None, :])
    attn_output, attn_weights = attention_interface(
        self,
        query_states,
        key_states,
        value_states,
        plain_mask,
        dropout=dropout,
        scaling=self.scaling,
        sliding_window=self.sliding_window,
        **kwargs,
    )
    native = self.o_proj(attn_output.reshape(*input_shape, -1).contiguous())
    allowed = causal & image_keys[:, None, None, :]
    reads = allowed.any(dim=-1, keepdim=True)
    # A query with no image key before it reads every key instead, so its softmax
    # stays finite in both directions; its message is zeroed right after.
    message = nn.functional.scaled_dot_product_attention(
        query_states,
        repeat_kv(key_states, self.num_key_value_groups),
        repeat_kv(value_states, self.num_key_value_groups),
        attn_mask=allowed | ~reads,
        dropout_p=dropout,
        scale=self.scaling,
    ).masked_fill(~reads, 0.0)
    image_delta = self._self_distill_reader_o[0](
        message.transpose(1, 2).reshape(*input_shape, -1).contiguous()
    )
    return (
        torch.where(image_queries.unsqueeze(-1), native, native + image_delta),
        attn_weights,
    )


def self_distill_two_pass_embeds(
    inputs_embeds: Tensor,
    single_hidden: Tensor,
    image_block_ids: Tensor,
    teacher: SelfDistillTeacher | None = None,
) -> Tensor:
    """Second-pass inputs of the shared-weight two-pass path (Arm S).

    Image rows become the single pass's final-norm image rows, which equal an
    image-only pass under the image_encoder mask, each scaled back to the RMS of
    its own stem row (as shared image preparation does) so final-layer amplitude
    does not enter at layer 1. A teacher connector adds its residual MLP of the
    RMS-normalized row at that same scale. Text rows keep their embeddings.
    """
    rows = image_block_ids.ge(0).to(inputs_embeds.device)
    stem = inputs_embeds[rows].float()
    mature = single_hidden[rows].float()
    scale = stem.square().mean(-1, keepdim=True).clamp_min(1e-12).sqrt()
    rms = mature.square().mean(-1, keepdim=True).clamp_min(1e-12).sqrt()
    spliced = mature * (scale / rms)
    connector = None if teacher is None else teacher.connector
    if connector is not None:
        weight = connector[0].weight
        update = connector((mature / rms).to(weight.dtype)).float()
        spliced = spliced + scale * update
    return inputs_embeds.masked_scatter(rows.unsqueeze(-1), spliced.to(inputs_embeds.dtype))


def self_distill_early_read_layers(config: Any) -> tuple[int, int]:
    """The second pass's (text->image cut depth, image insertion layer); (0, 0) is off.

    ``self_distill_second_pass_text_image_cut_layers`` = n: in the second pass's
    first n layers, text queries read no image key but each sample's first image
    row, which holds the attention sink (Arm A at n = 14). The image rows still run
    every layer. ``self_distill_second_pass_image_insert_layer`` = n (requires the
    cut at the same n): the second pass's image rows but that first one skip its
    first n layers, entering layer n + 1 as their second-pass inputs rescaled to the
    RMS of the rows they replace (Arm M at n = 14). Both are behavior, no parameters.
    """
    cut = int(getattr(config, "self_distill_second_pass_text_image_cut_layers", 0) or 0)
    insert = int(getattr(config, "self_distill_second_pass_image_insert_layer", 0) or 0)
    return cut, insert


def _second_pass_sink(image: Tensor) -> Tensor:
    """Each sample's first image row, as a [B, L] bool (none for a sample without one).

    Under the caption template the image opens the sequence, so its first row is the
    sequence's first token, the attention sink C1 kept readable (cutting it is a
    second change: the sink stops working). Taking the first image row rather than
    position 0 keeps that row under left padding, as in batched generation.
    """
    first = image.int().argmax(dim=1)
    rows = torch.arange(image.shape[0], device=image.device)
    sink = torch.zeros_like(image)
    sink[rows, first] = image[rows, first]
    return sink


def _batch_expand(mask: Tensor, batch: int, what: str) -> Tensor:
    """Repeat a per-prompt record to a beam or num_return_sequences batch."""
    if mask.shape[0] == batch:
        return mask
    if batch % mask.shape[0]:
        raise ValueError(f"{what} batch {mask.shape[0]} does not divide the call's {batch}")
    return mask.repeat_interleave(batch // mask.shape[0], dim=0)


def _second_pass_cut_hook(model: Any, image: Tensor | None) -> Any:
    """Attention pre-hook of one cut layer: remove text-query -> cut-image-key edges.

    ``image`` is the pass's image rows ([B, L] bool), or None for a pass without
    any (text-only rows and two-pass decode steps). A call with image rows cuts the
    edges from its text rows to ``model._self_distill_cut_record``, the image rows
    but each sample's first, which the scope sets at entry; a cached decode call has
    text queries only and cuts the same prompt keys, the record padded with the
    decoded text keys; a text-only call without a cache is left alone. The mask the
    call receives (the base 4D mask, or None where SDPA runs causal) becomes a 4D
    bool mask with those edges removed.
    """

    def hook(module: Any, args: tuple, kwargs: dict) -> tuple[tuple, dict] | None:
        hidden = kwargs.get("hidden_states", args[0] if args else None)
        if hidden is None:
            raise RuntimeError("second-pass cut hook saw an attention call without hidden states")
        batch, query_length = int(hidden.shape[0]), int(hidden.shape[1])
        cache = kwargs.get("past_key_values")
        past = 0 if cache is None else int(cache.get_seq_length(module.layer_idx))
        key_length = past + query_length
        record = getattr(model, "_self_distill_cut_record", None)
        if image is not None:
            if past:
                raise RuntimeError("second-pass image rows on a call with a filled KV cache")
            text_queries = ~_batch_expand(image, batch, "second-pass image rows")
            cut_keys = _batch_expand(record, batch, "second-pass cut record")
        elif past and record is not None:
            if record.shape[1] > key_length:
                raise ValueError("second-pass cut record is longer than the KV cache")
            text_queries = torch.ones(batch, query_length, dtype=torch.bool, device=hidden.device)
            cut_keys = nn.functional.pad(
                _batch_expand(record, batch, "second-pass cut record"),
                (0, key_length - record.shape[1]),
            )
        else:
            return None
        if "attention_mask" in kwargs or len(args) < 3:
            mask = kwargs.get("attention_mask")
        else:
            mask = args[2]
        allowed = _self_distill_reader_allowed(
            mask, query_length=query_length, key_length=key_length, device=hidden.device
        )
        edges = (
            text_queries.to(hidden.device)[:, None, :, None]
            & cut_keys.to(hidden.device)[:, None, None, :]
        )
        cut = allowed & ~edges
        if "attention_mask" in kwargs or len(args) < 3:
            kwargs["attention_mask"] = cut
        else:
            args = (*args[:2], cut, *args[3:])
        return args, kwargs

    return hook


def _second_pass_rms(rows: Tensor) -> Tensor:
    return rows.square().mean(-1, keepdim=True).clamp_min(1e-12).sqrt()


def _second_pass_source_hook(store: dict[str, Tensor], replace: Tensor) -> Any:
    """Decoder-layer-1 pre-hook: keep the inserted rows' second-pass inputs."""

    def hook(_module: Any, args: tuple, kwargs: dict) -> None:
        hidden = args[0] if args else kwargs["hidden_states"]
        store["source"] = hidden[replace.to(hidden.device)]

    return hook


def _second_pass_insert_hook(store: dict[str, Tensor], replace: Tensor) -> Any:
    """Insertion-layer pre-hook: the replaced rows become their second-pass inputs,
    each rescaled to the RMS of the row it replaces. That RMS is detached, so no
    gradient reaches the skipped layers' processing of these rows, whose outputs no
    later row reads."""

    def hook(_module: Any, args: tuple, kwargs: dict) -> tuple[tuple, dict]:
        hidden = args[0] if args else kwargs["hidden_states"]
        rows = replace.to(hidden.device)
        source = store.pop("source").float()
        target = hidden[rows].detach().float()
        inserted = source * (_second_pass_rms(target) / _second_pass_rms(source))
        hidden = hidden.masked_scatter(rows.unsqueeze(-1), inserted.to(hidden.dtype))
        if args:
            return (hidden, *args[1:]), kwargs
        kwargs["hidden_states"] = hidden
        return args, kwargs

    return hook


@contextlib.contextmanager
def second_pass_early_read(model: Any, image_block_ids: Tensor | None) -> Any:
    """Arms A and M of the P early-read split, inside ``plain_reader_pass``; off is a no-op.

    With a cut depth n (``self_distill_early_read_layers``), layers 1..n of the
    second pass get an attention pre-hook that removes every text-query edge to an
    image key but each sample's first image row (``_second_pass_cut_hook``), so text
    reads the image from layer n + 1 on, as in C1's A, and the pass's cut keys are
    kept on the model for the decode steps of two-pass generation (cleared by
    ``generate``). With the insertion layer n as well, the cut image rows' inputs to
    layer 1 are kept and put in place of those rows entering layer n + 1, each
    rescaled to the RMS of the row it replaces (C1's B0 with the spliced rows, the
    second pass's own inputs, as the source), so no layer below n + 1 processes them
    for any later row: text cannot read them there, later image rows that did are
    replaced too, and the first image row is the sink A keeps.
    """
    cut, insert = self_distill_early_read_layers(model.config)
    if cut <= 0 and insert <= 0:
        yield
        return
    layers = model.model.layers
    if not 0 < cut < len(layers):
        raise ValueError(
            f"second-pass cut depth {cut} must lie inside the {len(layers)}-layer stack"
        )
    if insert not in (0, cut):
        raise ValueError(f"second-pass image insertion at layer {insert} needs the cut at {insert}")
    if self_distill_reader_attentions(model):
        raise ValueError("the second-pass early-read split does not stack with the image reader")
    image = None if image_block_ids is None else image_block_ids.ge(0)
    if image is not None and not bool(image.any()):
        image = None
    replace = None
    if image is not None:
        replace = image & ~_second_pass_sink(image)
        model._self_distill_cut_record = replace.detach()
    handles = []
    try:
        for layer in layers[:cut]:
            handles.append(
                layer.self_attn.register_forward_pre_hook(
                    _second_pass_cut_hook(model, image), with_kwargs=True, prepend=True
                )
            )
        if insert and replace is not None:
            store: dict[str, Tensor] = {}
            handles.append(
                layers[0].register_forward_pre_hook(
                    _second_pass_source_hook(store, replace), with_kwargs=True, prepend=True
                )
            )
            handles.append(
                layers[insert].register_forward_pre_hook(
                    _second_pass_insert_hook(store, replace), with_kwargs=True, prepend=True
                )
            )
        yield
    finally:
        for handle in handles:
            handle.remove()


@contextlib.contextmanager
def plain_reader_pass(model: Any, image_block_ids: Tensor | None = None) -> Any:
    """Scope a backbone pass to the plain causal text path (Arm S's second pass).

    Clears the per-layer cross-modal masks (the caller passes the base causal
    mask), the visual-expert routing mask, so image rows run on the text weights,
    and the mixed MRoPE positions, so every row gets 1D RoPE, then restores them.
    A ``SelfDistillTeacher`` with norms swaps its gains in for the LM's meanwhile,
    and one with the second-pass image reader arms it, its image rows the pass's
    ``image_block_ids >= 0`` (None: every row of the pass is text, as in text-only
    rows and two-pass decode steps, which read the image rows their cache holds).

    A model trained with the early-read split (Arms A and M,
    ``self_distill_early_read_layers``) runs it here, in training, scoring and
    generation alike (``second_pass_early_read``); off, nothing changes.

    Evaluation probes can set ``model._second_pass_intervention``, a context-manager
    factory called with ``(model, image_block_ids)`` and entered once this scope is
    set up, to act on the second pass alone (devtools/two_pass_split.py); unset, as
    in training and every committed scorer, the pass is exactly the plain one.
    """
    names = (
        "_xmodal_mask",
        "_xmodal_blocked_image_keys",
        "_xmodal_block_mask",
        "_xmodal_text_image_bias",
    )
    saved_layers = [
        {name: getattr(layer.self_attn, name, None) for name in names}
        for layer in model.model.layers
    ]
    modules = getattr(model.model, "_visual_routed_modules", None) or []
    saved_masks = [getattr(module, "_visual_mask", None) for module in modules]
    rotary = getattr(model.model, "rotary_emb", None)
    saved_mrope = getattr(rotary, "_mrope_positions", None)
    teacher = getattr(model.model, "self_distill_teacher", None)
    swaps = [] if teacher is None else teacher.norm_swaps(model.model)
    saved_gains = [norm._parameters["weight"] for norm, _ in swaps]
    readers = self_distill_reader_attentions(model)
    reader_names = ("_self_distill_reader_armed", "_self_distill_reader_rows")
    saved_readers = [{name: getattr(reader, name) for name in reader_names} for reader in readers]
    reader_rows = None if image_block_ids is None else image_block_ids.ge(0)
    try:
        for layer in model.model.layers:
            for name in names:
                setattr(layer.self_attn, name, None)
        model._set_visual_mask(None)
        model._set_mrope_positions(None)
        for norm, gain in swaps:
            norm._parameters["weight"] = gain
        for reader in readers:
            reader._self_distill_reader_armed = True
            reader._self_distill_reader_rows = reader_rows
        intervention = getattr(model, "_second_pass_intervention", None)
        with second_pass_early_read(model, image_block_ids):
            if intervention is None:
                yield
            else:
                with intervention(model, image_block_ids):
                    yield
    finally:
        for reader, state in zip(readers, saved_readers, strict=True):
            for name, value in state.items():
                setattr(reader, name, value)
        for (norm, _), gain in zip(swaps, saved_gains, strict=True):
            norm._parameters["weight"] = gain
        for layer, state in zip(model.model.layers, saved_layers, strict=True):
            for name, value in state.items():
                setattr(layer.self_attn, name, value)
        for module, mask in zip(modules, saved_masks, strict=True):
            module._visual_mask = mask
        model._set_mrope_positions(saved_mrope)


def caption_ce_sum(model: Any, hidden: Tensor, targets: Tensor, chunk_size: int) -> Tensor:
    """Summed caption CE of supervised rows, by the main loss's fused or chunked route."""
    fused = int(getattr(model.config, "fused_linear_ce_chunk_size", 0) or 0)
    if fused > 0 and getattr(model.lm_head, "bias", None) is None:
        return chunked_linear_cross_entropy_sum(hidden, model.lm_head.weight, targets, fused)
    total = hidden.reshape(-1)[:1].float().sum() * 0.0
    for hidden_chunk, target_chunk in zip(
        hidden.split(chunk_size), targets.split(chunk_size), strict=True
    ):
        total = total + nn.functional.cross_entropy(
            model.lm_head(hidden_chunk).float(), target_chunk, reduction="sum"
        )
    return total


def _self_distill_kl_chunk(head: nn.Module, student: Tensor, teacher: Tensor) -> Tensor:
    student_logp = head(student).float().log_softmax(dim=-1)
    with torch.no_grad():
        teacher_logp = head(teacher).float().log_softmax(dim=-1)
    return (teacher_logp.exp() * (teacher_logp - student_logp)).sum()


def _recursive_encode_loss(
    model: Any,
    encoder: Any,
    *,
    loss: Tensor,
    components: dict[str, Tensor],
    read: Any,
    ce_sum_of: Any,
    last_ce: Tensor,
    iterates: list[Tensor] | None,
    state_change: Tensor | None,
    n_valid: int,
    device: Any,
) -> tuple[Tensor, dict[str, Tensor]]:
    """Arm L's per-iteration weighting of the two-pass loss, and its logs.

    Under depth sampling the caller's loss is already the drawn iteration's CE, the
    unbiased estimate of ``sum_k w_k CE_k``, and there is nothing to add. With
    sampling off every earlier iteration gets a reading pass of its own and the CEs
    combine at the geometric weights, the deepest one reusing the reading pass the
    caller ran. Both branches call the counted all-reduce the same number of times on
    every rank, because the depth is drawn identically everywhere.

    ``caption_two_pass_ce`` stays the DEEPEST iteration's CE either way, so the log
    compares with P's on the same quantity. ``recursive_depth`` is the iterations run
    and ``recursive_state_change`` their mean relative write onto the stem rows.
    """
    depth = 1 if iterates is None else len(iterates)
    if (
        iterates is not None
        and depth > 1
        and not bool(getattr(model.config, "recursive_encode_sample_depth", True))
    ):
        weights = recursive_encode_weights(
            depth, float(getattr(model.config, "recursive_encode_loss_decay", 0.6))
        )
        total = weights[-1] * last_ce
        for weight, encoded in zip(weights[:-1], iterates[:-1], strict=True):
            hidden = read(encoded)
            earlier, _ = distributed_counted_mean(
                ce_sum_of(hidden.reshape(-1, hidden.shape[-1])), n_valid
            )
            total = total + weight * earlier
        loss = float(getattr(model.config, "self_distill_two_pass_ce_weight", 1.0)) * total
    components["recursive_depth"] = torch.tensor(float(depth), device=device)
    if state_change is not None:
        components["recursive_state_change"] = state_change.detach().to(
            device=device, dtype=torch.float32
        )
    parameters = list(encoder.parameters())
    if model.training and parameters:
        # A drawn depth of 1 reaches no connector and no iteration embedding. Add
        # them at exactly zero so every rank's graph still reaches every parameter
        # and the gradient all-reduce never finds one unused.
        touch = parameters[0].float().sum() * 0.0
        for parameter in parameters[1:]:
            touch = touch + parameter.float().sum() * 0.0
        loss = loss + touch
    return loss, components


def compute_self_distill_loss(
    model: Any,
    *,
    inputs_embeds: Tensor | None,
    attention_mask: Tensor | None,
    position_ids: Tensor | None,
    single_hidden: Tensor,
    image_block_ids: Tensor | None,
    valid: Tensor,
    targets: Tensor,
    single_ce_sum: Tensor,
    chunk_size: int,
    iterates: list[Tensor] | None = None,
    state_change: Tensor | None = None,
) -> tuple[Tensor, dict[str, Tensor]]:
    """Arm S: the two-pass path's caption CE plus KL(two-pass || single) on caption tokens.

    The second pass runs the same backbone on the text weights with the base
    causal mask (``plain_reader_pass``), plus any ``SelfDistillTeacher``
    parameters. Its caption CE trains every weight it touches, including the image
    stream through the single pass's final image rows; the KL teacher is
    detached, so the KL trains only the single pass. Each KL chunk is
    checkpointed, so no full-vocabulary state outlives its chunk.

    Without the single pass's own CE (``self_distill_single_pass_ce`` false, which
    requires a zero KL weight) the loss is the two-pass CE alone: the KL is not
    computed, and the single pass trains only through the image rows it hands to
    the second pass.

    Arm L passes ``iterates``, the looped encoding pass's per-iteration final hidden
    states. Under depth sampling that list ends at the one iteration this step drew,
    whose CE is an unbiased estimate of ``sum_k w_k CE_k``, so the reading pass runs
    once exactly as it does for P; with sampling off every iteration gets its own
    reading pass and the CEs combine at the geometric weights.
    """
    if inputs_embeds is None:
        raise ValueError("self-distillation needs the spliced input embeddings")
    single_pass_ce = bool(getattr(model.config, "self_distill_single_pass_ce", True))
    recursive = getattr(model.model, "recursive_encoder", None)
    if recursive is not None and single_pass_ce:
        raise ValueError(
            "recursive_encode supervises the two-pass caption CE alone (the per-iteration "
            "weights are deep supervision along one trajectory, which a single-pass CE on a "
            "different read-out would turn back into Arm S-own's two tasks); set "
            "model.self_distill.single_pass_ce false"
        )

    def read(encoded: Tensor) -> Tensor:
        """The reading pass's hidden states over ``encoded``'s final image rows."""
        embeds = (
            inputs_embeds
            if image_block_ids is None
            else self_distill_two_pass_embeds(
                inputs_embeds,
                encoded,
                image_block_ids,
                getattr(model.model, "self_distill_teacher", None),
            )
        )
        with plain_reader_pass(model, image_block_ids):
            return model.model(
                inputs_embeds=embeds,
                attention_mask=attention_mask,
                position_ids=position_ids,
                use_cache=False,
            ).last_hidden_state

    two_pass = read(single_hidden)
    flat_single = single_hidden.reshape(-1, single_hidden.shape[-1])
    flat_two = two_pass.reshape(-1, two_pass.shape[-1])
    n_valid = int(valid.sum())

    def ce_sum_of(flat: Tensor) -> Tensor:
        return (
            caption_ce_sum(model, flat[valid], targets, chunk_size)
            if n_valid
            else model.lm_head(flat[:1]).float().sum() * 0.0
        )

    if not single_pass_ce:
        # The two-pass objective: the KL trains only the single pass, so it is off.
        two_ce_sum = ce_sum_of(flat_two)
        components = {
            "caption_valid_tokens": torch.tensor(float(n_valid), device=flat_two.device),
            "caption_two_pass_ce_sum": two_ce_sum.detach(),
        }
        two_ce, _ = distributed_counted_mean(two_ce_sum, n_valid)
        loss = float(getattr(model.config, "self_distill_two_pass_ce_weight", 1.0)) * two_ce
        if recursive is not None:
            loss, components = _recursive_encode_loss(
                model,
                recursive,
                loss=loss,
                components=components,
                read=read,
                ce_sum_of=ce_sum_of,
                last_ce=two_ce,
                iterates=iterates,
                state_change=state_change,
                n_valid=n_valid,
                device=flat_two.device,
            )
        return loss, components
    if n_valid:
        two_valid = flat_two[valid]
        single_valid = flat_single[valid]
        two_ce_sum = caption_ce_sum(model, two_valid, targets, chunk_size)
        kl_sum = flat_single[:1].float().sum() * 0.0
        for student, teacher in zip(
            single_valid.split(chunk_size), two_valid.detach().split(chunk_size), strict=True
        ):
            kl_sum = kl_sum + activation_checkpoint(
                _self_distill_kl_chunk, model.lm_head, student, teacher, use_reentrant=False
            )
    else:
        two_ce_sum = model.lm_head(flat_two[:1]).float().sum() * 0.0
        kl_sum = flat_single[:1].float().sum() * 0.0
    two_ce, _ = distributed_counted_mean(two_ce_sum, n_valid)
    kl, _ = distributed_counted_mean(kl_sum, n_valid)
    loss = (
        float(getattr(model.config, "self_distill_two_pass_ce_weight", 1.0)) * two_ce
        + float(getattr(model.config, "self_distill_kl_weight", 1.0)) * kl
    )
    return loss, {
        "caption_valid_tokens": torch.tensor(float(n_valid), device=flat_single.device),
        "caption_single_ce_sum": single_ce_sum.detach(),
        "caption_two_pass_ce_sum": two_ce_sum.detach(),
        "caption_self_distill_kl_sum": kl_sum.detach(),
    }


def _edge_read_adapter_active(attention: nn.Module) -> bool:
    """Return whether a no-op edge reader has received a parameter update."""
    if attention.training or bool(getattr(attention, "_edge_read_active", False)):
        return True
    parameters = (
        attention.edge_read_A.weight,
        attention.edge_read_A.bias,
        attention.edge_read_B.weight,
        attention.edge_read_B.bias,
    )
    versions = tuple(int(parameter._version) for parameter in parameters)
    if versions != tuple(getattr(attention, "_edge_read_initial_versions", ())):
        attention._edge_read_active = True
        return True
    return False


def _edge_read_mixed_kv(
    attention: nn.Module,
    *,
    current_read_keys: Tensor,
    current_read_values: Tensor,
    native_keys: Tensor,
    native_values: Tensor,
    key_image_mask: Tensor,
    current_image_mask: Tensor,
) -> tuple[Tensor, Tensor]:
    """Replace only image K/V rows and retain their read view across decode."""
    query_length = int(current_read_keys.shape[-2])
    key_length = int(native_keys.shape[-2])
    past_length = key_length - query_length
    current_mask = current_image_mask[:, None, :, None]
    current_edge_keys = torch.where(
        current_mask, current_read_keys, torch.zeros_like(current_read_keys)
    )
    current_edge_values = torch.where(
        current_mask, current_read_values, torch.zeros_like(current_read_values)
    )
    if past_length == 0:
        edge_keys = current_edge_keys
        edge_values = current_edge_values
    else:
        prefix_keys = getattr(attention, "_edge_read_cached_keys", None)
        prefix_values = getattr(attention, "_edge_read_cached_values", None)
        if prefix_keys is None or prefix_values is None:
            raise RuntimeError(
                "edge-read decode found image keys in the native cache but no read-view cache"
            )
        if prefix_keys.shape[0] != native_keys.shape[0]:
            if native_keys.shape[0] % prefix_keys.shape[0] != 0:
                raise ValueError("edge-read cache batch does not divide the native KV batch")
            repeats = native_keys.shape[0] // prefix_keys.shape[0]
            prefix_keys = prefix_keys.repeat_interleave(repeats, dim=0)
            prefix_values = prefix_values.repeat_interleave(repeats, dim=0)
        if prefix_keys.shape[-2] != past_length or prefix_values.shape[-2] != past_length:
            raise ValueError(
                "edge-read cache length does not match the native KV-cache prefix: "
                f"{prefix_keys.shape[-2]}/{prefix_values.shape[-2]} != {past_length}"
            )
        edge_keys = torch.cat((prefix_keys, current_edge_keys), dim=-2)
        edge_values = torch.cat((prefix_values, current_edge_values), dim=-2)

    # Generation needs only a static inference-time copy of the transformed
    # image prefix. The graph-connected tensors above remain in the current call,
    # so branch-only caption training still receives the exact CE gradient.
    attention._edge_read_cached_keys = edge_keys.detach()
    attention._edge_read_cached_values = edge_values.detach()
    edge_mask = key_image_mask[:, None, :, None]
    return (
        torch.where(edge_mask, edge_keys, native_keys),
        torch.where(edge_mask, edge_values, native_values),
    )


def _edge_read_attention_forward(
    self: Any,
    hidden_states: Tensor,
    position_embeddings: tuple[Tensor, Tensor],
    attention_mask: Tensor | None,
    past_key_values: Any | None = None,
    **kwargs: Any,
) -> tuple[Tensor, Tensor | None]:
    """Separate visual writer K/V from the view exposed to text queries.

    Native Q/K/V produce the complete writer branch. A second attention call
    replaces only image K/V with ``h + B(SiLU(A(h)))`` projected through the
    original K/V matrices, and its output is selected only for text query rows.
    Consequently image queries and all image states remain bit-exact while the
    language reader receives a content-dependent visual protocol.
    """
    input_shape = hidden_states.shape[:-1]
    hidden_shape = (*input_shape, -1, self.head_dim)

    query_states = self.q_norm(self.q_proj(hidden_states).view(hidden_shape)).transpose(1, 2)
    current_native_keys = self.k_norm(self.k_proj(hidden_states).view(hidden_shape)).transpose(1, 2)
    current_native_values = self.v_proj(hidden_states).view(hidden_shape).transpose(1, 2)
    cos, sin = position_embeddings
    query_states, current_native_keys = apply_rotary_pos_emb(
        query_states, current_native_keys, cos, sin
    )
    key_states = current_native_keys
    value_states = current_native_values
    if past_key_values is not None:
        key_states, value_states = past_key_values.update(key_states, value_states, self.layer_idx)

    key_mask, query_image_mask = _cross_modal_value_masks(
        self,
        batch_size=int(hidden_states.shape[0]),
        query_length=int(hidden_states.shape[1]),
        key_length=int(key_states.shape[-2]),
        device=hidden_states.device,
    )
    attention_interface = ALL_ATTENTION_FUNCTIONS.get_interface(
        self.config._attn_implementation, eager_attention_forward
    )
    attention_kwargs = {
        "dropout": 0.0 if not self.training else self.attention_dropout,
        "scaling": self.scaling,
        "sliding_window": self.sliding_window,
        **kwargs,
    }
    native_output, native_weights = attention_interface(
        self,
        query_states,
        key_states,
        value_states,
        attention_mask,
        **attention_kwargs,
    )
    if key_mask is None or not _edge_read_adapter_active(self):
        native_output = native_output.reshape(*input_shape, -1).contiguous()
        return self.o_proj(native_output), native_weights
    if self.training and float(self.attention_dropout) != 0.0:
        raise ValueError("edge-read adapter requires attention_dropout=0")

    adapter_dtype = self.edge_read_A.weight.dtype
    read_delta = self.edge_read_B(
        nn.functional.silu(self.edge_read_A(hidden_states.to(adapter_dtype)))
    ).to(hidden_states.dtype)
    read_hidden = torch.where(
        query_image_mask.unsqueeze(-1), hidden_states + read_delta, hidden_states
    )
    current_read_keys = self.k_norm(self.k_proj(read_hidden).view(hidden_shape)).transpose(1, 2)
    current_read_values = self.v_proj(read_hidden).view(hidden_shape).transpose(1, 2)
    _, current_read_keys = apply_rotary_pos_emb(query_states, current_read_keys, cos, sin)
    read_keys, read_values = _edge_read_mixed_kv(
        self,
        current_read_keys=current_read_keys,
        current_read_values=current_read_values,
        native_keys=key_states,
        native_values=value_states,
        key_image_mask=key_mask,
        current_image_mask=query_image_mask,
    )
    read_output, read_weights = attention_interface(
        self,
        query_states,
        read_keys,
        read_values,
        attention_mask,
        **attention_kwargs,
    )
    output_text_queries = (~query_image_mask)[:, :, None, None]
    attn_output = torch.where(output_text_queries, read_output, native_output)
    if native_weights is not None and read_weights is not None:
        weight_text_queries = (~query_image_mask)[:, None, :, None]
        attn_weights = torch.where(weight_text_queries, read_weights, native_weights)
    else:
        attn_weights = read_weights
    attn_output = attn_output.reshape(*input_shape, -1).contiguous()
    return self.o_proj(attn_output), attn_weights


def install_edge_read_adapters(model: Any, config: Any) -> None:
    """Install the same rank-r nonlinear read protocol in every decoder layer."""
    if not bool(getattr(config, "edge_read_adapter", False)):
        return
    if bool(getattr(config, "cross_modal_value_adapter", False)):
        raise ValueError("edge-read and cross-modal value adapters cannot be stacked")
    rank = int(getattr(config, "edge_read_adapter_rank", 64) or 64)
    if rank <= 0:
        raise ValueError("edge-read adapter rank must be positive")
    modules: list[nn.Module] = []
    for index, layer in enumerate(model.layers):
        attention = layer.self_attn
        if getattr(attention, "_edge_read_adapter_installed", False):
            modules.append(attention)
            continue
        required = ("q_proj", "k_proj", "v_proj", "o_proj", "q_norm", "k_norm")
        if any(not hasattr(attention, name) for name in required):
            raise ValueError(f"edge-read adapter requires Qwen3-style attention at layer {index}")
        hidden_size = int(attention.q_proj.in_features)
        attention.edge_read_A = nn.Linear(hidden_size, rank, bias=True)
        attention.edge_read_B = nn.Linear(rank, hidden_size, bias=True)
        attention._cross_modal_value_image_mask = None
        attention._cross_modal_value_cached_key_mask = None
        attention._edge_read_cached_keys = None
        attention._edge_read_cached_values = None
        attention._edge_read_active = False
        attention._edge_read_initial_versions = ()
        attention.forward = _edge_read_attention_forward.__get__(attention, type(attention))
        attention._edge_read_adapter_installed = True
        modules.append(attention)
    # Reuse the already-audited image-mask/cache plumbing. The two adapter
    # families are mutually exclusive, so this collection has one clear owner.
    model._cross_modal_value_adapter_modules = modules
    model._edge_read_adapter_modules = modules
    log.info(
        "Installed rank-%d edge-separated nonlinear K/V readers in all %d decoder layers.",
        rank,
        len(modules),
    )


def init_edge_read_adapters(model: Any) -> None:
    """Initialize edge readers to exact no-ops (normal A, zero B and biases)."""
    import math

    count = 0
    for attention in getattr(model, "_edge_read_adapter_modules", []):
        device = next(
            (
                parameter.device
                for parameter in attention.parameters()
                if parameter.device.type != "meta"
            ),
            torch.device("cpu"),
        )
        a, b = attention.edge_read_A, attention.edge_read_B
        a.weight = nn.Parameter(torch.empty(a.weight.shape, dtype=a.weight.dtype, device=device))
        a.bias = nn.Parameter(torch.zeros(a.bias.shape, dtype=a.bias.dtype, device=device))
        nn.init.normal_(a.weight, mean=0.0, std=1.0 / math.sqrt(a.in_features))
        b.weight = nn.Parameter(torch.zeros(b.weight.shape, dtype=b.weight.dtype, device=device))
        b.bias = nn.Parameter(torch.zeros(b.bias.shape, dtype=b.bias.dtype, device=device))
        parameters = (a.weight, a.bias, b.weight, b.bias)
        attention._edge_read_initial_versions = tuple(
            int(parameter._version) for parameter in parameters
        )
        attention._edge_read_active = False
        attention._edge_read_cached_keys = None
        attention._edge_read_cached_values = None
        count += 1
    if count:
        log.info(f"Initialized {count} edge-read adapters (normal-A, zero-B/bias).")


def _separate_image_reader_allowed_mask(
    attention: nn.Module,
    attention_mask: Tensor | None,
    image_key_mask: Tensor,
    *,
    query_length: int,
    native_key_length: int,
    reader_key_length: int,
) -> tuple[Tensor, Tensor]:
    """Build a safe image-only mask and report which query rows see an image."""
    override = getattr(attention, "_xmodal_mask", None)
    if (
        str(getattr(attention.config, "cross_modal_mask_mode", "none") or "none")
        != "reader_bottleneck"
        and override is not None
        and override.shape[-2] == query_length
        and override.shape[-1] == native_key_length
    ):
        attention_mask = override

    if attention_mask is None:
        past_length = native_key_length - query_length
        query_positions = torch.arange(query_length, device=image_key_mask.device) + past_length
        key_positions = torch.arange(reader_key_length, device=image_key_mask.device)
        allowed = key_positions[None, :] <= query_positions[:, None]
        allowed = allowed[None, None].expand(image_key_mask.shape[0], 1, -1, -1)
    elif attention_mask.ndim == 2:
        allowed = attention_mask[:, None, None, :reader_key_length].bool()
        allowed = allowed.expand(-1, 1, query_length, -1)
    else:
        allowed = attention_mask[..., :reader_key_length]
        allowed = allowed if allowed.dtype == torch.bool else allowed.float() > -1.0e4

    allowed = allowed & image_key_mask[:, None, None, :reader_key_length]
    has_image = allowed.any(dim=-1, keepdim=True)
    # SDPA does not define all-masked rows consistently across backends. These
    # rows are zeroed after attention, so give them one harmless finite key.
    fallback = torch.zeros_like(allowed)
    fallback[..., 0] = True
    return torch.where(has_image, allowed, fallback), has_image


def _separate_image_reader_projection_reuse(config: Any) -> tuple[bool, bool]:
    """Resolve independent K/V and O sharing with legacy checkpoint fallback."""
    legacy = bool(getattr(config, "separate_image_reader_reuse_native_projections", False))
    reuse_kv = getattr(config, "separate_image_reader_reuse_native_kv", None)
    reuse_o = getattr(config, "separate_image_reader_reuse_native_o", None)
    return (
        legacy if reuse_kv is None else bool(reuse_kv),
        legacy if reuse_o is None else bool(reuse_o),
    )


def _separate_image_reader_layer_range(config: Any, num_layers: int) -> tuple[int, int]:
    """Resolve and validate the inclusive one-based reader layer window."""
    start = int(getattr(config, "separate_image_reader_start_layer", 1) or 1)
    configured_end = getattr(config, "separate_image_reader_end_layer", None)
    end = num_layers if configured_end is None else int(configured_end)
    if not 1 <= start <= end <= num_layers:
        raise ValueError(
            "separate image-reader layer window must satisfy "
            f"1 <= start <= end <= {num_layers}, got {start}..{end}"
        )
    return start, end


def _separate_image_reader_attention_forward(
    self: Any,
    hidden_states: Tensor,
    position_embeddings: tuple[Tensor, Tensor],
    attention_mask: Tensor | None,
    past_key_values: Any | None = None,
    **kwargs: Any,
) -> tuple[Tensor, Tensor | None]:
    """Native self-attention plus a learned image-only cross-attention residual."""
    native_output, native_weights = self._separate_image_reader_base_forward(
        self,
        hidden_states,
        position_embeddings,
        attention_mask,
        past_key_values=past_key_values,
        **kwargs,
    )

    query_length = int(hidden_states.shape[1])
    native_key_length = query_length
    if past_key_values is not None:
        native_key_length = int(past_key_values.get_seq_length(self.layer_idx))
    image_key_mask, query_image_mask = _cross_modal_value_masks(
        self,
        batch_size=int(hidden_states.shape[0]),
        query_length=query_length,
        key_length=native_key_length,
        device=hidden_states.device,
    )
    if image_key_mask is None:
        return native_output, native_weights

    input_shape = hidden_states.shape[:-1]
    hidden_shape = (*input_shape, -1, self.head_dim)
    query_states = self.q_norm(self.q_proj(hidden_states).view(hidden_shape)).transpose(1, 2)
    cos, sin = position_embeddings
    query_states, _ = apply_rotary_pos_emb(query_states, query_states, cos, sin)

    past_length = native_key_length - query_length
    if past_length == 0:
        reader_hidden = self.image_reader_norm(hidden_states)
        reader_keys = self.image_reader_k_norm(
            self.image_reader_k_proj(reader_hidden).view(hidden_shape)
        ).transpose(1, 2)
        reader_values = self.image_reader_v_proj(reader_hidden).view(hidden_shape).transpose(1, 2)
        _, reader_keys = apply_rotary_pos_emb(query_states, reader_keys, cos, sin)
        self._separate_image_reader_cached_keys = reader_keys.detach()
        self._separate_image_reader_cached_values = reader_values.detach()
    else:
        if bool(query_image_mask.any()):
            raise RuntimeError("separate image reader does not support chunked image prefill")
        reader_keys = self._separate_image_reader_cached_keys
        reader_values = self._separate_image_reader_cached_values
        if reader_keys is None or reader_values is None:
            raise RuntimeError("separate image reader decode found no prefetched image memory")
        if reader_keys.shape[0] != hidden_states.shape[0]:
            if hidden_states.shape[0] % reader_keys.shape[0] != 0:
                raise ValueError("separate image-reader cache batch does not divide query batch")
            repeats = hidden_states.shape[0] // reader_keys.shape[0]
            reader_keys = reader_keys.repeat_interleave(repeats, dim=0)
            reader_values = reader_values.repeat_interleave(repeats, dim=0)

    reader_key_length = int(reader_keys.shape[-2])
    safe_mask, has_image = _separate_image_reader_allowed_mask(
        self,
        attention_mask,
        image_key_mask,
        query_length=query_length,
        native_key_length=native_key_length,
        reader_key_length=reader_key_length,
    )
    reader_output, _ = sdpa_attention_forward(
        self,
        query_states,
        reader_keys,
        reader_values,
        safe_mask,
        dropout=0.0 if not self.training else self.attention_dropout,
        scaling=self.scaling,
        is_causal=False,
    )
    if self._separate_image_reader_reuse_native_o:
        gain = _image_reader_gain(self).to(reader_output.dtype).view(1, 1, -1, 1)
        reader_output = gain * reader_output
        delta = self.o_proj(reader_output.reshape(*input_shape, -1).contiguous())
    else:
        reader_output = reader_output.reshape(*input_shape, -1).contiguous()
        delta = self.image_reader_o_proj(reader_output)
    write_mask = (~query_image_mask) & has_image[:, 0, :, 0]
    output = torch.where(write_mask.unsqueeze(-1), native_output + delta, native_output)
    return output, native_weights


def _shared_projection_image_reader_attention_forward(
    self: Any,
    hidden_states: Tensor,
    position_embeddings: tuple[Tensor, Tensor],
    attention_mask: Tensor | None,
    past_key_values: Any | None = None,
    **kwargs: Any,
) -> tuple[Tensor, Tensor | None]:
    """Native attention plus an image-only read using the same Q/K/V.

    Arm-E's routed projections already provide text Q/O and visual image K/V.
    This path reuses those exact Q/K/V activations and applies one additional
    image-only softmax. The resulting message either uses a zero-gained shared O
    or a zero-initialized independent O, preserving an exact step-0 no-op.
    """
    input_shape = hidden_states.shape[:-1]
    hidden_shape = (*input_shape, -1, self.head_dim)
    query_states = self.q_norm(self.q_proj(hidden_states).view(hidden_shape)).transpose(1, 2)
    key_states = self.k_norm(self.k_proj(hidden_states).view(hidden_shape)).transpose(1, 2)
    value_states = self.v_proj(hidden_states).view(hidden_shape).transpose(1, 2)
    cos, sin = position_embeddings
    query_states, key_states = apply_rotary_pos_emb(query_states, key_states, cos, sin)
    if past_key_values is not None:
        key_states, value_states = past_key_values.update(key_states, value_states, self.layer_idx)

    key_image_mask, query_image_mask = _cross_modal_value_masks(
        self,
        batch_size=int(hidden_states.shape[0]),
        query_length=int(hidden_states.shape[1]),
        key_length=int(key_states.shape[-2]),
        device=hidden_states.device,
    )
    attention_interface = ALL_ATTENTION_FUNCTIONS.get_interface(
        self.config._attn_implementation, eager_attention_forward
    )
    attention_kwargs = {
        "dropout": 0.0 if not self.training else self.attention_dropout,
        "scaling": self.scaling,
        "sliding_window": self.sliding_window,
        **kwargs,
    }
    native_output, native_weights = attention_interface(
        self,
        query_states,
        key_states,
        value_states,
        attention_mask,
        **attention_kwargs,
    )
    reader_delta = None
    write_mask = None  # set together with reader_delta below
    if key_image_mask is not None:
        safe_mask, has_image = _separate_image_reader_allowed_mask(
            self,
            attention_mask,
            key_image_mask,
            query_length=int(hidden_states.shape[1]),
            native_key_length=int(key_states.shape[-2]),
            reader_key_length=int(key_states.shape[-2]),
        )
        image_output, _ = sdpa_attention_forward(
            self,
            query_states,
            key_states,
            value_states,
            safe_mask,
            dropout=0.0 if not self.training else self.attention_dropout,
            scaling=self.scaling,
            is_causal=False,
        )
        write_mask = (~query_image_mask) & has_image[:, 0, :, 0]
        if self._separate_image_reader_reuse_native_o:
            gain = _image_reader_gain(self).to(image_output.dtype).view(1, 1, -1, 1)
            native_output = torch.where(
                write_mask[:, :, None, None],
                native_output + gain * image_output,
                native_output,
            )
        else:
            image_output = image_output.reshape(*input_shape, -1).contiguous()
            reader_delta = self.image_reader_o_proj(image_output)

    native_output = native_output.reshape(*input_shape, -1).contiguous()
    native_output = self.o_proj(native_output)
    if reader_delta is not None:
        native_output = torch.where(
            write_mask.unsqueeze(-1), native_output + reader_delta, native_output
        )
    return native_output, native_weights


def _image_reader_gain(attention: Any) -> Tensor:
    raw = attention.image_reader_head_gain
    if getattr(attention.config, "separate_image_reader_gain_parameterization", "linear") == "log":
        return raw.float().exp()
    return raw


def install_separate_image_readers(model: Any, config: Any) -> None:
    """Install image-only readers in one inclusive decoder-layer window."""
    if not bool(getattr(config, "separate_image_reader", False)):
        return
    if bool(getattr(config, "cross_modal_value_adapter", False)) or bool(
        getattr(config, "edge_read_adapter", False)
    ):
        raise ValueError("separate image reader cannot be stacked with another read adapter")
    if bool(getattr(config, "visual_expert_role_separated_attention", False)):
        raise ValueError("separate image reader cannot be stacked with role-separated attention")

    reuse_native_kv, reuse_native_o = _separate_image_reader_projection_reuse(config)
    gain_mode = getattr(config, "separate_image_reader_gain_parameterization", "linear")
    gain_init = float(getattr(config, "separate_image_reader_gain_init", 0.0))
    if gain_mode not in {"linear", "log"}:
        raise ValueError("reader gain parameterization must be linear or log")
    if gain_mode == "log" and (not reuse_native_o or gain_init <= 0):
        raise ValueError("log gain requires shared O and a positive gain_init")
    start_layer, end_layer = _separate_image_reader_layer_range(config, len(model.layers))
    modules: list[nn.Module] = []
    for index, layer in enumerate(model.layers):
        layer_number = index + 1
        if not start_layer <= layer_number <= end_layer:
            continue
        attention = layer.self_attn
        required = ("q_proj", "k_proj", "v_proj", "o_proj", "q_norm", "k_norm")
        if any(not hasattr(attention, name) for name in required):
            raise ValueError(f"separate image reader requires Qwen3 attention at layer {index}")
        attention._cross_modal_value_image_mask = None
        attention._cross_modal_value_cached_key_mask = None
        attention._separate_image_reader_reuse_native_kv = reuse_native_kv
        attention._separate_image_reader_reuse_native_o = reuse_native_o
        # Retain the old marker for old analysis scripts and checkpoint readers.
        attention._separate_image_reader_reuse_native_projections = (
            reuse_native_kv and reuse_native_o
        )
        if reuse_native_kv:
            if reuse_native_o:
                num_heads = int(attention.q_proj.out_features) // int(attention.head_dim)
                attention.image_reader_head_gain = nn.Parameter(
                    torch.empty(
                        num_heads,
                        device=attention.q_proj.weight.device,
                        dtype=attention.q_proj.weight.dtype,
                    )
                )
            else:
                attention.image_reader_o_proj = nn.Linear(
                    int(attention.o_proj.in_features),
                    int(attention.o_proj.out_features),
                    bias=False,
                )
            attention.forward = _shared_projection_image_reader_attention_forward.__get__(
                attention, type(attention)
            )
        else:
            hidden_size = int(attention.q_proj.in_features)
            attention.image_reader_norm = type(layer.input_layernorm)(
                hidden_size, eps=float(config.rms_norm_eps)
            )
            attention.image_reader_k_proj = nn.Linear(
                hidden_size, int(attention.k_proj.out_features), bias=False
            )
            attention.image_reader_v_proj = nn.Linear(
                hidden_size, int(attention.v_proj.out_features), bias=False
            )
            attention.image_reader_k_norm = type(attention.k_norm)(
                int(attention.head_dim), eps=float(config.rms_norm_eps)
            )
            if reuse_native_o:
                num_heads = int(attention.q_proj.out_features) // int(attention.head_dim)
                attention.image_reader_head_gain = nn.Parameter(
                    torch.empty(
                        num_heads,
                        device=attention.q_proj.weight.device,
                        dtype=attention.q_proj.weight.dtype,
                    )
                )
            else:
                attention.image_reader_o_proj = nn.Linear(
                    int(attention.o_proj.in_features),
                    int(attention.o_proj.out_features),
                    bias=False,
                )
            attention._separate_image_reader_cached_keys = None
            attention._separate_image_reader_cached_values = None
            attention._separate_image_reader_base_forward = type(attention).forward
            attention.forward = _separate_image_reader_attention_forward.__get__(
                attention, type(attention)
            )
        attention._separate_image_reader_installed = True
        modules.append(attention)
    # Reuse the common, generation-audited image-row mask plumbing. Read-adapter
    # families are mutually exclusive, so this list still has one owner.
    model._cross_modal_value_adapter_modules = modules
    model._separate_image_reader_modules = modules
    model._separate_image_reader_layer_range = (start_layer, end_layer)
    log.info(
        "Installed %d image-only readers in layers %d-%d (reuse_kv=%s, reuse_o=%s).",
        len(modules),
        start_layer,
        end_layer,
        reuse_native_kv,
        reuse_native_o,
    )


def init_separate_image_readers(model: Any) -> None:
    """Copy text K/V conventions; initialize the requested output/gain control."""
    o_init = getattr(model.config, "separate_image_reader_o_init", "zero")
    if o_init not in {"zero", "text_copy"}:
        raise ValueError(f"unsupported separate image-reader O initialization: {o_init}")
    count = 0
    for attention in getattr(model, "_separate_image_reader_modules", []):
        device = attention.q_proj.weight.device
        dtype = attention.q_proj.weight.dtype
        reuse_native_kv = bool(attention._separate_image_reader_reuse_native_kv)
        reuse_native_o = bool(attention._separate_image_reader_reuse_native_o)
        if reuse_native_o:
            initial = float(getattr(model.config, "separate_image_reader_gain_init", 0.0))
            if (
                getattr(model.config, "separate_image_reader_gain_parameterization", "linear")
                == "log"
            ):
                initial = torch.tensor(initial, dtype=torch.float64).log().item()
            attention.image_reader_head_gain = nn.Parameter(
                torch.full(
                    attention.image_reader_head_gain.shape,
                    initial,
                    device=device,
                    dtype=dtype,
                )
            )
        else:
            attention.image_reader_o_proj.weight = nn.Parameter(
                attention.o_proj.weight.detach().to(device=device, dtype=dtype).clone()
                if o_init == "text_copy"
                else torch.zeros(
                    attention.image_reader_o_proj.weight.shape, device=device, dtype=dtype
                )
            )
        if not reuse_native_kv:
            for target, source in (
                (attention.image_reader_k_proj, attention.k_proj),
                (attention.image_reader_v_proj, attention.v_proj),
            ):
                target.weight = nn.Parameter(
                    source.weight.detach().to(device=device, dtype=dtype).clone()
                )
            attention.image_reader_norm.weight = nn.Parameter(
                torch.ones(attention.image_reader_norm.weight.shape, device=device, dtype=dtype)
            )
            attention.image_reader_k_norm.weight = nn.Parameter(
                attention.k_norm.weight.detach().to(device=device, dtype=dtype).clone()
            )
            attention._separate_image_reader_cached_keys = None
            attention._separate_image_reader_cached_values = None
        count += 1
    if count:
        reuse_native_kv, reuse_native_o = _separate_image_reader_projection_reuse(
            getattr(model, "config", None)
        )
        log.info(
            "Initialized %d separate image readers (reuse_kv=%s, reuse_o=%s).",
            count,
            reuse_native_kv,
            reuse_native_o,
        )


def _role_separated_attention_forward(
    self: Any,
    hidden_states: Tensor,
    position_embeddings: tuple[Tensor, Tensor],
    attention_mask: Tensor | None,
    past_key_values: Any | None = None,
    **kwargs: Any,
) -> tuple[Tensor, Tensor | None]:
    """One native attention layer with separate writer and reader views.

    Image queries use the visual q/k/v/o siblings (the visual writer). Text
    queries use the original q/o projections and project *every* key/value,
    including image rows, with the original k/v weights (the language reader).
    The two views share hidden states, RoPE, masks and the residual stream; no
    adapter, gate, learned mixture, or extra decoder pass is introduced.

    The ordinary Hugging Face KV cache stores the reader view because cached
    decoding contains only text queries. A detached writer cache is retained
    only to support an image prefix split across prefill chunks; the common
    one-shot prefill path computes both views directly from graph-connected
    tensors.
    """
    input_shape = hidden_states.shape[:-1]
    hidden_shape = (*input_shape, -1, self.head_dim)

    def text_projection(projection: nn.Module, inputs: Tensor) -> Tensor:
        return projection._text_cls_forward(projection, inputs)

    reader_queries = self.q_norm(
        text_projection(self.q_proj, hidden_states).view(hidden_shape)
    ).transpose(1, 2)
    current_reader_keys = self.k_norm(
        text_projection(self.k_proj, hidden_states).view(hidden_shape)
    ).transpose(1, 2)
    current_reader_values = (
        text_projection(self.v_proj, hidden_states).view(hidden_shape).transpose(1, 2)
    )
    cos, sin = position_embeddings
    reader_queries, current_reader_keys = apply_rotary_pos_emb(
        reader_queries, current_reader_keys, cos, sin
    )
    reader_keys = current_reader_keys
    reader_values = current_reader_values
    if past_key_values is not None:
        reader_keys, reader_values = past_key_values.update(
            reader_keys, reader_values, self.layer_idx
        )

    key_image_mask, query_image_mask = _cross_modal_value_masks(
        self,
        batch_size=int(hidden_states.shape[0]),
        query_length=int(hidden_states.shape[1]),
        key_length=int(reader_keys.shape[-2]),
        device=hidden_states.device,
    )
    attention_interface = ALL_ATTENTION_FUNCTIONS.get_interface(
        self.config._attn_implementation, eager_attention_forward
    )
    attention_kwargs = {
        "dropout": 0.0 if not self.training else self.attention_dropout,
        "scaling": self.scaling,
        "sliding_window": self.sliding_window,
        **kwargs,
    }
    reader_output, reader_weights = attention_interface(
        self,
        reader_queries,
        reader_keys,
        reader_values,
        attention_mask,
        **attention_kwargs,
    )
    reader_output = reader_output.reshape(*input_shape, -1).contiguous()
    reader_output = text_projection(self.o_proj, reader_output)

    # Text-only calls and cached text decoding need only the reader view. This
    # keeps autoregressive decode at one attention call per layer.
    if key_image_mask is None or not bool(query_image_mask.any()):
        return reader_output, reader_weights

    writer_queries = self.q_norm(
        self.q_proj.proj_visual(hidden_states).view(hidden_shape)
    ).transpose(1, 2)
    current_writer_keys = self.k_norm(
        self.k_proj.proj_visual(hidden_states).view(hidden_shape)
    ).transpose(1, 2)
    current_writer_values = (
        self.v_proj.proj_visual(hidden_states).view(hidden_shape).transpose(1, 2)
    )
    writer_queries, current_writer_keys = apply_rotary_pos_emb(
        writer_queries, current_writer_keys, cos, sin
    )

    query_length = int(hidden_states.shape[1])
    past_length = int(reader_keys.shape[-2]) - query_length
    if past_length:
        prefix_keys = self._role_separated_writer_cached_keys
        prefix_values = self._role_separated_writer_cached_values
        if prefix_keys is None or prefix_values is None:
            raise RuntimeError(
                "role-separated attention received chunked image prefill without a writer cache"
            )
        if prefix_keys.shape[0] != current_writer_keys.shape[0]:
            if current_writer_keys.shape[0] % prefix_keys.shape[0] != 0:
                raise ValueError("role-separated writer-cache batch does not divide query batch")
            repeats = current_writer_keys.shape[0] // prefix_keys.shape[0]
            prefix_keys = prefix_keys.repeat_interleave(repeats, dim=0)
            prefix_values = prefix_values.repeat_interleave(repeats, dim=0)
        if prefix_keys.shape[-2] != past_length or prefix_values.shape[-2] != past_length:
            raise ValueError(
                "role-separated writer cache length does not match the reader cache: "
                f"{prefix_keys.shape[-2]}/{prefix_values.shape[-2]} != {past_length}"
            )
        writer_keys = torch.cat((prefix_keys, current_writer_keys), dim=-2)
        writer_values = torch.cat((prefix_values, current_writer_values), dim=-2)
    else:
        writer_keys = current_writer_keys
        writer_values = current_writer_values
    if past_key_values is not None:
        self._role_separated_writer_cached_keys = writer_keys.detach()
        self._role_separated_writer_cached_values = writer_values.detach()

    writer_output, writer_weights = attention_interface(
        self,
        writer_queries,
        writer_keys,
        writer_values,
        attention_mask,
        **attention_kwargs,
    )
    writer_output = writer_output.reshape(*input_shape, -1).contiguous()
    writer_output = self.o_proj.proj_visual(writer_output)
    output = torch.where(query_image_mask.unsqueeze(-1), writer_output, reader_output)
    if reader_weights is not None and writer_weights is not None:
        weights = torch.where(query_image_mask[:, None, :, None], writer_weights, reader_weights)
    else:
        weights = reader_weights
    return output, weights


def install_role_separated_attention(model: Any, config: Any) -> None:
    """Turn visual attention siblings into image-writer/text-reader views."""
    if not bool(getattr(config, "visual_expert_role_separated_attention", False)):
        return
    if not bool(getattr(config, "visual_expert_attention", False)):
        raise ValueError("role-separated attention requires visual_expert_attention")
    if bool(getattr(config, "visual_expert_gate", False)):
        raise ValueError("role-separated attention does not support expert gates")
    if bool(getattr(config, "cross_modal_value_adapter", False)) or bool(
        getattr(config, "edge_read_adapter", False)
    ):
        raise ValueError("role-separated attention cannot be stacked with read adapters")

    modules: list[nn.Module] = []
    for index, layer in enumerate(model.layers):
        attention = layer.self_attn
        if getattr(attention, "_role_separated_attention_installed", False):
            modules.append(attention)
            continue
        projections = (attention.q_proj, attention.k_proj, attention.v_proj, attention.o_proj)
        if any(not hasattr(projection, "proj_visual") for projection in projections):
            raise ValueError(
                f"role-separated attention requires visual q/k/v/o siblings at layer {index}"
            )
        attention._cross_modal_value_image_mask = None
        attention._cross_modal_value_cached_key_mask = None
        attention._role_separated_writer_cached_keys = None
        attention._role_separated_writer_cached_values = None
        attention.forward = _role_separated_attention_forward.__get__(attention, type(attention))
        attention._role_separated_attention_installed = True
        modules.append(attention)
    model._cross_modal_value_adapter_modules = modules
    model._role_separated_attention_modules = modules
    log.info(
        "Installed adapter-free writer/reader routing over full attention siblings in all %d layers.",
        len(modules),
    )


def load_edge_read_adapter_payload(model: Any, payload: dict[str, Any]) -> None:
    """Load an offline ``PerLayerResidualMLP`` into the native edge readers."""
    if payload.get("kind") != "per_layer_residual_mlp" or payload.get("version") != 1:
        raise ValueError("edge-read initialization requires a residual-MLP v1 checkpoint")
    if str(payload.get("route")) != "kv":
        raise ValueError("edge-read initialization requires a joint K/V transform")
    modules = list(getattr(model, "_edge_read_adapter_modules", []))
    if int(payload.get("num_layers", -1)) != len(modules):
        raise ValueError("offline read-transform depth does not match the native model")
    state = payload.get("state_dict")
    if not isinstance(state, dict):
        raise ValueError("offline read-transform checkpoint has no state_dict")
    required = ("down_weight", "down_bias", "up_weight", "up_bias")
    if any(name not in state for name in required):
        raise ValueError("offline read-transform checkpoint is missing MLP tensors")
    for layer_index, attention in enumerate(modules):
        a, b = attention.edge_read_A, attention.edge_read_B
        tensors = (
            (a.weight, state["down_weight"][layer_index].T),
            (a.bias, state["down_bias"][layer_index]),
            (b.weight, state["up_weight"][layer_index].T),
            (b.bias, state["up_bias"][layer_index]),
        )
        with torch.no_grad():
            for target, source in tensors:
                if tuple(target.shape) != tuple(source.shape):
                    raise ValueError(
                        f"offline edge-read tensor shape mismatch at layer {layer_index + 1}: "
                        f"{tuple(source.shape)} != {tuple(target.shape)}"
                    )
                target.copy_(source.to(device=target.device, dtype=target.dtype))
        attention._edge_read_active = True
    log.info("Loaded offline nonlinear K/V read transform into %d native layers.", len(modules))


def _cross_modal_value_attention_forward(
    self: Any,
    hidden_states: Tensor,
    position_embeddings: tuple[Tensor, Tensor],
    attention_mask: Tensor | None,
    past_key_values: Any | None = None,
    **kwargs: Any,
) -> tuple[Tensor, Tensor | None]:
    """Qwen3 attention plus a strictly text-query <- image-value readout.

    The stock attention is evaluated unchanged. A second attention call uses
    the same Q/K/softmax denominator but zeros every non-image V row, yielding
    the exact image-only contribution before ``o_proj``. A zero-initialized
    low-rank A/B readout of that contribution is added only to text query rows.
    Thus trained adapters cannot alter image queries, image hidden states,
    text-only sequences, the base Q/K/V/O parameters, or the KV cache.
    """
    input_shape = hidden_states.shape[:-1]
    hidden_shape = (*input_shape, -1, self.head_dim)

    query_states = self.q_norm(self.q_proj(hidden_states).view(hidden_shape)).transpose(1, 2)
    key_states = self.k_norm(self.k_proj(hidden_states).view(hidden_shape)).transpose(1, 2)
    value_states = self.v_proj(hidden_states).view(hidden_shape).transpose(1, 2)
    cos, sin = position_embeddings
    query_states, key_states = apply_rotary_pos_emb(query_states, key_states, cos, sin)
    if past_key_values is not None:
        key_states, value_states = past_key_values.update(key_states, value_states, self.layer_idx)

    key_mask, query_image_mask = _cross_modal_value_masks(
        self,
        batch_size=int(hidden_states.shape[0]),
        query_length=int(hidden_states.shape[1]),
        key_length=int(key_states.shape[-2]),
        device=hidden_states.device,
    )
    attention_query_states = query_states
    attention_key_states = key_states
    attention_value_states = value_states
    if key_mask is not None:
        (
            attention_query_states,
            attention_key_states,
            attention_value_states,
        ) = _cross_modal_logit_augmented_qkv(
            self,
            query_states,
            key_states,
            value_states,
            key_mask,
            query_image_mask,
        )

    attention_interface = ALL_ATTENTION_FUNCTIONS.get_interface(
        self.config._attn_implementation, eager_attention_forward
    )
    attention_kwargs = {
        "dropout": 0.0 if not self.training else self.attention_dropout,
        "scaling": self.scaling,
        "sliding_window": self.sliding_window,
        **kwargs,
    }
    native_output, native_weights = attention_interface(
        self,
        query_states,
        key_states,
        value_states,
        attention_mask,
        **attention_kwargs,
    )
    logit_active = attention_query_states is not query_states
    if logit_active:
        logit_output, logit_weights = attention_interface(
            self,
            attention_query_states,
            attention_key_states,
            attention_value_states,
            attention_mask,
            **attention_kwargs,
        )
        output_text_queries = (~query_image_mask)[:, :, None, None]
        attn_output = torch.where(output_text_queries, logit_output, native_output)
        if native_weights is not None and logit_weights is not None:
            weight_text_queries = (~query_image_mask)[:, None, :, None]
            attn_weights = torch.where(weight_text_queries, logit_weights, native_weights)
        else:
            attn_weights = logit_weights
    else:
        attn_output, attn_weights = native_output, native_weights
    attn_output = attn_output.reshape(*input_shape, -1).contiguous()
    attn_output = self.o_proj(attn_output)

    if key_mask is None:
        return attn_output, attn_weights
    if self.training and float(self.attention_dropout) != 0.0:
        raise ValueError("cross-modal value adapter requires attention_dropout=0")

    image_values = attention_value_states * key_mask[:, None, :, None].to(
        attention_value_states.dtype
    )
    image_output, _ = attention_interface(
        self,
        attention_query_states,
        attention_key_states,
        image_values,
        attention_mask,
        **attention_kwargs,
    )
    image_output = image_output.reshape(*input_shape, -1).contiguous()
    low_rank_message = self.cross_modal_value_A(image_output)
    query_decoder = getattr(self, "cross_modal_value_query", None)
    if query_decoder is not None:
        # A scalable bilinear read protocol: expose the image-only attention
        # message in rank-r coordinates, then let the current text query
        # select/sign those coordinates before projecting them back to the
        # residual stream. There is deliberately no query-independent bypass.
        low_rank_message = nn.functional.silu(low_rank_message) * torch.tanh(
            query_decoder(hidden_states)
        )
    delta = self.cross_modal_value_B(low_rank_message) * float(self.cross_modal_value_scaling)
    log_gate = getattr(self, "cross_modal_value_log_gate", None)
    if log_gate is not None:
        base_image_output = nn.functional.linear(
            image_output.to(self.o_proj.weight.dtype), self.o_proj.weight, bias=None
        )
        gate_delta = log_gate.float().expm1().to(base_image_output.dtype)
        # The stock full-attention output already contains base_image_output.
        # Add (gate - 1) * message to replace only that isolated contribution
        # by gate * (base + adapter). expm1(0)=0 makes checkpoint retrofit
        # bit-exact while retaining a nonzero gradient into the scalar gate.
        delta = delta + gate_delta * (base_image_output + delta)
    correction_a = getattr(self, "cross_modal_correction_A", None)
    correction_b = getattr(self, "cross_modal_correction_B", None)
    if correction_a is not None and correction_b is not None:
        # A separate zero-initialized branch learns only the residual correction
        # demonstrated by the causal message intervention. It is deliberately
        # outside the fitted gate so retrofit cannot rescale the preserved base.
        delta = delta + correction_b(correction_a(image_output)) * float(
            self.cross_modal_correction_scaling
        )
    # Select, rather than multiply, so image rows return the exact stock tensor
    # even after A/B have trained to large non-zero values.
    attn_output = torch.where(query_image_mask.unsqueeze(-1), attn_output, attn_output + delta)
    return attn_output, attn_weights


def install_cross_modal_value_adapters(model: Any, config: Any) -> None:
    """Install one uniform low-rank image-message readout in every layer."""
    if not bool(getattr(config, "cross_modal_value_adapter", False)):
        return
    rank = int(getattr(config, "cross_modal_value_adapter_rank", 8) or 8)
    alpha = int(getattr(config, "cross_modal_value_adapter_alpha", rank) or rank)
    gated = bool(getattr(config, "cross_modal_value_gate", False))
    query_conditioned = bool(getattr(config, "cross_modal_value_query_conditioned", False))
    logit_enabled = bool(getattr(config, "cross_modal_logit_adapter", False))
    logit_rank = int(getattr(config, "cross_modal_logit_rank", 4) or 4)
    logit_alpha = int(getattr(config, "cross_modal_logit_alpha", logit_rank) or logit_rank)
    logit_headwise = bool(getattr(config, "cross_modal_logit_headwise", False))
    correction_enabled = bool(getattr(config, "cross_modal_correction_adapter", False))
    correction_rank = int(getattr(config, "cross_modal_correction_rank", 8) or 8)
    correction_alpha = int(
        getattr(config, "cross_modal_correction_alpha", correction_rank) or correction_rank
    )
    if rank <= 0 or alpha <= 0:
        raise ValueError("cross-modal value adapter rank and alpha must be positive")
    if logit_enabled and (logit_rank <= 0 or logit_alpha <= 0):
        raise ValueError("cross-modal logit adapter rank and alpha must be positive")
    if correction_enabled and (correction_rank <= 0 or correction_alpha <= 0):
        raise ValueError("cross-modal correction rank and alpha must be positive")
    modules: list[nn.Module] = []
    for index, layer in enumerate(model.layers):
        attention = layer.self_attn
        if getattr(attention, "_cross_modal_value_adapter_installed", False):
            modules.append(attention)
            continue
        required = ("q_proj", "k_proj", "v_proj", "o_proj", "q_norm", "k_norm")
        if any(not hasattr(attention, name) for name in required):
            raise ValueError(
                f"cross-modal value adapter requires Qwen3-style attention at layer {index}"
            )
        attention.cross_modal_value_A = nn.Linear(
            int(attention.o_proj.in_features), rank, bias=False
        )
        attention.cross_modal_value_B = nn.Linear(
            rank, int(attention.o_proj.out_features), bias=False
        )
        if query_conditioned:
            attention.cross_modal_value_query = nn.Linear(
                int(attention.q_proj.in_features), rank, bias=False
            )
        if gated:
            attention.cross_modal_value_log_gate = nn.Parameter(torch.empty(()))
        if correction_enabled:
            attention.cross_modal_correction_A = nn.Linear(
                int(attention.o_proj.in_features), correction_rank, bias=False
            )
            attention.cross_modal_correction_B = nn.Linear(
                correction_rank, int(attention.o_proj.out_features), bias=False
            )
            attention.cross_modal_correction_scaling = float(correction_alpha) / float(
                correction_rank
            )
        if logit_enabled:
            head_dim = int(attention.head_dim)
            if logit_headwise:
                query_heads = int(attention.q_proj.out_features) // head_dim
                key_value_heads = int(attention.k_proj.out_features) // head_dim
                attention.cross_modal_logit_q = nn.Parameter(
                    torch.empty((query_heads, logit_rank, head_dim))
                )
                attention.cross_modal_logit_k = nn.Parameter(
                    torch.empty((key_value_heads, logit_rank, head_dim))
                )
            else:
                combined_head_dim = int(attention.q_proj.out_features)
                attention.cross_modal_logit_q = nn.Parameter(
                    torch.empty((logit_rank, combined_head_dim))
                )
                attention.cross_modal_logit_k = nn.Parameter(
                    torch.empty((logit_rank, combined_head_dim))
                )
            attention.cross_modal_logit_scaling = float(logit_alpha) / float(logit_rank)
            attention.cross_modal_logit_headwise = logit_headwise
            attention._cross_modal_logit_active = True
            attention._cross_modal_logit_initial_version = -1
            attention._cross_modal_logit_activation_hook = False
        attention.cross_modal_value_scaling = float(alpha) / float(rank)
        attention._cross_modal_value_image_mask = None
        attention._cross_modal_value_cached_key_mask = None
        attention._cross_modal_value_base_forward = type(attention).forward
        attention.forward = _cross_modal_value_attention_forward.__get__(attention, type(attention))
        attention._cross_modal_value_adapter_installed = True
        modules.append(attention)
    model._cross_modal_value_adapter_modules = modules
    log.info(
        f"Installed cross-modal value adapters (rank={rank}, alpha={alpha}) in all "
        f"{len(modules)} decoder layers (query_conditioned={query_conditioned}, "
        f"logit_adapter={logit_enabled}, "
        f"logit_rank={logit_rank}, logit_headwise={logit_headwise}, "
        f"correction={correction_enabled}, correction_rank={correction_rank})."
    )


def init_cross_modal_value_adapters(model: Any) -> None:
    """Materialize fresh adapters as an exact identity (Kaiming-A, zero-B)."""
    import math

    count = 0
    for attention in getattr(model, "_cross_modal_value_adapter_modules", []):
        if not getattr(attention, "_cross_modal_value_adapter_installed", False):
            continue
        device = next(
            (p.device for p in attention.parameters() if p.device.type != "meta"),
            torch.device("cpu"),
        )
        a, b = attention.cross_modal_value_A, attention.cross_modal_value_B
        a.weight = nn.Parameter(torch.empty(a.weight.shape, dtype=a.weight.dtype, device=device))
        nn.init.kaiming_uniform_(a.weight, a=math.sqrt(5))
        query = getattr(attention, "cross_modal_value_query", None)
        if query is not None:
            query.weight = nn.Parameter(
                torch.empty(query.weight.shape, dtype=query.weight.dtype, device=device)
            )
            nn.init.kaiming_uniform_(query.weight, a=math.sqrt(5))
        b.weight = nn.Parameter(torch.zeros(b.weight.shape, dtype=b.weight.dtype, device=device))
        count += 1
    if count:
        log.info(f"Initialized {count} cross-modal value adapters (Kaiming-A, zero-B).")


def init_cross_modal_value_gates(model: Any) -> None:
    """Initialize fresh message gates to one without touching trained adapters."""
    count = 0
    for attention in getattr(model, "_cross_modal_value_adapter_modules", []):
        gate = getattr(attention, "cross_modal_value_log_gate", None)
        if gate is None:
            continue
        device = next(
            (p.device for p in attention.parameters() if p.device.type != "meta"),
            torch.device("cpu"),
        )
        attention.cross_modal_value_log_gate = nn.Parameter(
            torch.zeros((), dtype=gate.dtype, device=device)
        )
        count += 1
    if count:
        log.info(f"Initialized {count} cross-modal value message gates to one.")


def init_cross_modal_correction_adapters(model: Any) -> None:
    """Materialize fresh correction branches as exact identities (zero-B)."""
    import math

    count = 0
    for attention in getattr(model, "_cross_modal_value_adapter_modules", []):
        a = getattr(attention, "cross_modal_correction_A", None)
        b = getattr(attention, "cross_modal_correction_B", None)
        if a is None or b is None:
            continue
        device = next(
            (p.device for p in attention.parameters() if p.device.type != "meta"),
            torch.device("cpu"),
        )
        a.weight = nn.Parameter(torch.empty(a.weight.shape, dtype=a.weight.dtype, device=device))
        nn.init.kaiming_uniform_(a.weight, a=math.sqrt(5))
        b.weight = nn.Parameter(torch.zeros(b.weight.shape, dtype=b.weight.dtype, device=device))
        count += 1
    if count:
        log.info(f"Initialized {count} cross-modal correction adapters (Kaiming-A, zero-B).")


def init_cross_modal_logit_adapters(model: Any) -> None:
    """Kaiming-Q/zero-K init: exact runtime identity with distill gradients."""
    import math

    count = 0
    for attention in getattr(model, "_cross_modal_value_adapter_modules", []):
        q_weight = getattr(attention, "cross_modal_logit_q", None)
        k_weight = getattr(attention, "cross_modal_logit_k", None)
        if q_weight is None or k_weight is None:
            continue
        device = next(
            (p.device for p in attention.parameters() if p.device.type != "meta"),
            torch.device("cpu"),
        )
        attention.cross_modal_logit_q = nn.Parameter(
            torch.empty(q_weight.shape, dtype=q_weight.dtype, device=device)
        )
        attention.cross_modal_logit_k = nn.Parameter(
            torch.zeros(k_weight.shape, dtype=k_weight.dtype, device=device)
        )
        nn.init.kaiming_uniform_(attention.cross_modal_logit_q, a=math.sqrt(5))
        attention._cross_modal_logit_active = False
        attention._cross_modal_logit_activation_hook = False
        attention._cross_modal_logit_initial_version = int(attention.cross_modal_logit_k._version)
        count += 1
    if count:
        log.info(f"Initialized {count} cross-modal logit adapters (Kaiming-Q, zero-K).")


def fold_global_lora_fp32(model: Any) -> int:
    """Fold globally-active LoRA deltas into fp32 base weights and remove adapters.

    The resulting leaves use the original plain Linear forward and state-dict
    structure. Routed adapters are rejected because a token-dependent delta cannot
    be represented by one folded shared matrix.
    """
    modules = list(getattr(model, "_global_lora_modules", []))
    for module in modules:
        if not getattr(module, "_global_lora_installed", False):
            raise ValueError("global LoRA module list contains a non-global adapter")
        with torch.no_grad():
            delta = module.lora_B.weight.float() @ module.lora_A.weight.float()
            folded = module.weight.float() + float(module.lora_scaling) * delta
        module.weight = nn.Parameter(folded, requires_grad=module.weight.requires_grad)
        module.forward = module._lora_base_forward.__get__(module, type(module))
        del module.lora_A
        del module.lora_B
        del module.lora_scaling
        del module._lora_base_forward
        del module._global_lora_installed
    model._global_lora_modules = []
    config = getattr(model, "config", None)
    if config is not None:
        for key in (
            "global_lora",
            "global_lora_rank",
            "global_lora_alpha",
            "global_lora_targets",
        ):
            if hasattr(config, key):
                delattr(config, key)
    return len(modules)


def install_visual_lora(model: Any, config: Any) -> None:
    """Attach vision-pathway LoRA adapters (nepacap F1) to the selected Linear
    sublayers of every decoder layer, routed per token by the image mask — the same
    routing point as install_visual_experts, but a low-rank W+(a/r)BA delta on the
    SHARED weight instead of a full-untie sibling. Targets config.visual_lora_targets
    (default q/k/v/o + gate/up/down, mirroring the MoT untie). Called from the
    backbone __init__ on BOTH fresh-build and reload paths so the structure exists
    when weights land; the A/B init is fresh-build-only (init_visual_lora). No-op
    unless config.visual_expert_lora. Idempotent."""
    if not bool(getattr(config, "visual_expert_lora", False)):
        return
    rank = int(getattr(config, "visual_lora_rank", 32) or 32)
    alpha = int(getattr(config, "visual_lora_alpha", 64) or 64)
    use_rslora = bool(getattr(config, "visual_lora_use_rslora", False))
    condition_on_input = bool(getattr(config, "visual_lora_condition_on_input", False))
    targets = list(
        getattr(config, "visual_lora_targets", None)
        or ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]
    )
    layers_cfg = getattr(config, "visual_lora_layers", None)
    if layers_cfg is None:
        idxs = list(range(len(model.layers)))
    else:
        idxs = [int(i) for i in layers_cfg]
        if not idxs:
            raise ValueError("visual_lora_layers must be null or a non-empty list")
        if len(set(idxs)) != len(idxs):
            raise ValueError(f"visual_lora_layers contains duplicates: {idxs}")
        invalid = [i for i in idxs if not 0 <= i < len(model.layers)]
        if invalid:
            raise ValueError(
                f"visual_lora_layers must be 0-based indices in [0, {len(model.layers) - 1}]; "
                f"got invalid indices {invalid}"
            )
    routed: list[nn.Module] = []
    for i in idxs:
        layer = model.layers[i]
        for attr in targets:
            module = _resolve_target_submodule(layer, attr)
            if module is None or not isinstance(module, nn.Linear):
                continue
            ffn_expert_owns_module = (
                getattr(layer.mlp, "_visual_expert_installed", False)
                and getattr(layer.mlp, attr, None) is module
            )
            if getattr(module, "_visual_expert_installed", False) or ffn_expert_owns_module:
                raise ValueError(
                    f"visual_expert_lora target {attr!r} on decoder layer {i} overlaps "
                    "a MoT visual-expert route; installing the LoRA adapter would either "
                    "replace that routed forward or put the adapter on a branch discarded "
                    "for image tokens (no useful gradient, uneven ZeRO participation). "
                    "The full-untie MoT expert and the vision-pathway LoRA are mutually "
                    "exclusive on a projection — enable only one, or drop the overlapping "
                    "leaf from visual_lora.targets."
                )
            if not getattr(module, "_visual_lora_installed", False):
                _install_routed_lora(
                    module,
                    rank,
                    alpha,
                    condition_on_input=condition_on_input,
                    use_rslora=use_rslora,
                )
            routed.append(module)
    # Share the routed-modules list with the mask setter (_set_visual_mask reads
    # model._visual_routed_modules) so each LoRA leaf receives the per-token image
    # mask. Dedup by id (defensive; LoRA and MoT are mutually exclusive per arm).
    existing = getattr(model, "_visual_routed_modules", [])
    seen = {id(m) for m in existing}
    model._visual_routed_modules = list(existing) + [m for m in routed if id(m) not in seen]
    log.info(
        f"Installed vision-pathway LoRA (rank={rank}, alpha={alpha}, "
        f"scaling={'alpha/sqrt(rank)' if use_rslora else 'alpha/rank'}) on {len(routed)} "
        f"Linear sublayers across {len(idxs)}/{len(model.layers)} decoder layers "
        f"(targets={targets})."
    )


def install_audio_lora(model: Any, config: Any) -> None:
    """Attach audio-pathway routed LoRA adapters (audio port of nepacap F1) to the
    selected Linear sublayers of every decoder layer, routed per token by the AUDIO
    mask — the audio analog of install_visual_lora. Structurally identical: it reuses
    the SAME low-rank W+(a/r)BA delta and the SAME instance-level _routed_lora_forward
    (which reads module._visual_mask), so the mask setter (_set_visual_mask) and the
    fresh-build init (init_visual_lora) both cover these adapters via the shared
    model._visual_routed_modules list — the only difference from the vision LoRA is
    the source of the routing mask (audio_block_ids >= 0, wired in the causal forward
    / generate). Targets config.audio_lora_targets; layers config.audio_lora_layers
    (None = all). Called from the backbone __init__ on BOTH fresh-build and reload
    paths so the structure exists when weights land. No-op unless config.audio_expert_
    lora. Idempotent.

    In the audio-only model the vision pathway is disabled, so there is no MoT visual
    expert to overlap; the guard below is kept only for symmetry (it fires solely if
    a module already carries a full-untie sibling, which never happens here)."""
    if not bool(getattr(config, "audio_expert_lora", False)):
        return
    rank = int(getattr(config, "audio_lora_rank", 32) or 32)
    alpha = int(getattr(config, "audio_lora_alpha", 64) or 64)
    targets = list(
        getattr(config, "audio_lora_targets", None)
        or ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]
    )
    layers_cfg = getattr(config, "audio_lora_layers", None)
    n = len(model.layers)
    idxs = list(range(n)) if not layers_cfg else [int(i) for i in layers_cfg if 0 <= int(i) < n]
    routed: list[nn.Module] = []
    for i in idxs:
        layer = model.layers[i]
        for attr in targets:
            module = _resolve_target_submodule(layer, attr)
            if module is None or not isinstance(module, nn.Linear):
                continue
            ffn_expert_owns_module = (
                getattr(layer.mlp, "_visual_expert_installed", False)
                and getattr(layer.mlp, attr, None) is module
            )
            if getattr(module, "_visual_expert_installed", False) or ffn_expert_owns_module:
                raise ValueError(
                    f"audio_expert_lora target {attr!r} on decoder layer {i} overlaps a "
                    "full-untie MoT visual-expert route; the routed LoRA and the MoT "
                    "expert are mutually exclusive on a projection. Enable only one, or "
                    "drop the overlapping leaf from audio_lora.targets."
                )
            if not getattr(module, "_visual_lora_installed", False):
                _install_routed_lora(module, rank, alpha)
            routed.append(module)
    # Share the routed-modules list with the mask setter (_set_visual_mask reads
    # model._visual_routed_modules) so each audio-LoRA leaf receives the per-token
    # audio mask, exactly like the vision LoRA. Dedup by id.
    existing = getattr(model, "_visual_routed_modules", [])
    seen = {id(m) for m in existing}
    model._visual_routed_modules = list(existing) + [m for m in routed if id(m) not in seen]
    log.info(
        f"Installed audio-pathway LoRA (rank={rank}, alpha={alpha}) on {len(routed)} "
        f"Linear sublayers across {len(idxs)}/{len(model.layers)} decoder layers "
        f"(targets={targets})."
    )


def init_visual_lora(model: Any) -> None:
    """Fresh-build only: Kaiming-uniform init lora_A, ZERO init lora_B (standard
    LoRA init) so at step 0 the delta B(A(x)) == 0 and the routed forward equals the
    frozen base (near-identity). Materializes the adapters on a real device (they are
    MISSING KEYS in the base-LM checkpoint -> to_empty garbage otherwise, same trap
    as init_learnable_query). Reloads carry trained A/B and skip this."""
    import math

    count = 0
    for module in getattr(model, "_visual_routed_modules", []):
        if not getattr(module, "_visual_lora_installed", False):
            continue
        dev = next(
            (p.device for p in module.parameters() if p.device.type != "meta"),
            torch.device("cpu"),
        )
        a, b = module.lora_A, module.lora_B
        a.weight = nn.Parameter(
            torch.empty(tuple(a.weight.shape), dtype=a.weight.dtype, device=dev)
        )
        nn.init.kaiming_uniform_(a.weight, a=math.sqrt(5))
        b.weight = nn.Parameter(
            torch.zeros(tuple(b.weight.shape), dtype=b.weight.dtype, device=dev)
        )
        count += 1
    if count:
        log.info(f"Initialized {count} vision-pathway LoRA adapters (Kaiming-A, zero-B).")


def init_global_lora(model: Any) -> None:
    """Fresh-build initialization for globally-active adapters."""
    import math

    count = 0
    for module in getattr(model, "_global_lora_modules", []):
        dev = next(
            (p.device for p in module.parameters() if p.device.type != "meta"),
            torch.device("cpu"),
        )
        a, b = module.lora_A, module.lora_B
        a.weight = nn.Parameter(torch.empty(a.weight.shape, dtype=a.weight.dtype, device=dev))
        nn.init.kaiming_uniform_(a.weight, a=math.sqrt(5))
        b.weight = nn.Parameter(torch.zeros(b.weight.shape, dtype=b.weight.dtype, device=dev))
        count += 1
    if count:
        log.info(f"Initialized {count} globally-active LoRA adapters.")


def init_cappa_mask_token(model: Any) -> None:
    """Fresh-build only: initialize the CapPa [MASK] token embedding (nepacap F3) to
    the MEAN of the input embedding matrix. A bare Parameter on the ForCausalLM is a
    MISSING KEY in the base-LM checkpoint and post_init's _init_weights never touches
    a top-level Parameter (same trap as init_learnable_query), so materialize it on a
    real device here. Reloads carry the trained token. No-op when CapPa is off."""
    tok = getattr(model, "cappa_mask_token", None)
    if tok is None:
        return
    emb = model.get_input_embeddings().weight
    dev = next(
        (p.device for p in model.parameters() if p.device.type != "meta"),
        torch.device("cpu"),
    )
    mean_emb = emb.detach().to(dev).float().mean(dim=0).to(tok.dtype)
    model.cappa_mask_token = nn.Parameter(mean_emb)
    log.info(f"Initialized CapPa [MASK] token {tuple(mean_emb.shape)} (mean input embedding).")


def init_learnable_query(model: Any) -> None:
    """Fresh-build only: initialize the learnable query Parameter (BREEN port).

    A bare nn.Parameter added to a `from_pretrained` model is a MISSING KEY in
    the base-LM checkpoint, and the backbone's `_init_weights` only initializes
    recognized module types (Linear/Embedding/RMSNorm) — it never touches a
    top-level Parameter. So the query is left as `to_empty` (uninitialized)
    memory → garbage/NaN → a NaN forward from step 0. Materialize it on a real
    device and randn-init at the LM's init scale. Reloads carry the trained
    queries (this is fresh-build only). No-op when absent."""
    q = getattr(model, "learnable_query", None)
    if q is None:
        return
    std = float(getattr(model.config, "initializer_range", 0.02) or 0.02)
    dev = next(
        (p.device for p in model.parameters() if p.device.type != "meta"),
        torch.device("cpu"),
    )
    new = torch.empty(tuple(q.shape), dtype=q.dtype, device=dev).normal_(mean=0.0, std=std)
    model.learnable_query = nn.Parameter(new)
    log.info(f"Initialized learnable_query {tuple(new.shape)} (randn x {std:.3g}).")


def init_visual_distill_buffers(model: Any) -> None:
    """Fresh-build only: re-materialize the visual-distill head's anti-collapse
    EMA / step buffers (debias_mean, debias_var, debias_inited, _ac_step).

    SAME trap as init_learnable_query, for BUFFERS: a `from_pretrained` build
    leaves these as `to_empty` garbage — they are MISSING KEYS in the base-LM
    checkpoint, and the backbone `_init_weights` only initializes recognized
    module TYPES (Linear/Embedding/RMSNorm), never a registered buffer. A
    garbage-truthy `debias_inited` makes the EMA skip its lazy init and subtract
    an uninitialized (often Inf) running mean from the target -> NaN per-patch
    cosine -> the microbatch is skipped EVERY step. It is NON-DETERMINISTIC per
    run: it fires only when the uninitialized `debias_inited` byte happens to be
    truthy (which is why sibling arms with identical loss code die or survive at
    random). Reset the buffers to their definitions (mean 0, var 1, inited False,
    step 0); the EMA re-warms within a step. Reloads carry the trained buffers
    (persistent) and skip this fresh-build path. No-op when the head is absent."""
    head = getattr(model, "visual_distill_head", None)
    if head is None:
        return
    dev = next(
        (p.device for p in model.parameters() if p.device.type != "meta"),
        torch.device("cpu"),
    )
    reset = []
    if hasattr(head, "init_interface_stats"):
        head.init_interface_stats(dev)
        reset.extend(["interface_mean", "interface_whitener"])
    for name, fill, dtype in (
        ("debias_mean", 0.0, None),
        ("debias_var", 1.0, None),
        ("debias_inited", 0.0, torch.bool),
        ("_ac_step", 0.0, torch.long),
    ):
        b = getattr(head, name, None)
        if b is None:
            continue
        dt = b.dtype if dtype is None else dtype
        head.register_buffer(
            name, torch.full(tuple(b.shape), fill, dtype=dt, device=dev), persistent=True
        )
        reset.append(name)
    if reset:
        log.info(f"Re-initialized visual-distill anti-collapse buffers: {reset}.")


def init_visual_expert_gates(model: Any) -> None:
    """Fresh-build only: initialize each per-expert sigmoid gate (on EVERY routed
    sublayer — FFN/norm/attention) to near-identity (zero weight, bias 4.0 ->
    sigmoid(4)≈0.982) so training starts from a nearly ungated routed sublayer,
    then learns to attenuate. Near-identity, NOT a literal t=0 no-op: it scales
    each sublayer by ~0.982 (≈1.8% attenuation) from step 0 (raise the bias toward
    6-8 for a closer-to-identity start). Reloads skip this — the checkpoint carries
    trained gates. No-op when gates are off (no expert_gate_* modules)."""
    count = 0
    for module in getattr(model, "_visual_routed_modules", []):
        for name in ("expert_gate_text", "expert_gate_visual"):
            g = getattr(module, name, None)
            if g is None:
                continue
            nn.init.zeros_(g.weight)
            nn.init.constant_(g.bias, 4.0)
            count += 1
    if count:
        log.info(f"Initialized {count} visual-expert sigmoid gates to near-identity.")


def caption_token_dropout_rate(step: int, max_steps: int, p_start: float, p_end: float) -> float:
    """Linear ramp p_start -> p_end over the optimizer-step budget (exp10 S1
    caption-token dropout). ``step`` is the rank-identical HF Trainer
    ``state.global_step`` (mirrored into the model buffer by
    ``VLMTrainer._sync_caption_dropout_step``), NOT a per-microbatch forward
    counter — a microbatch counter advances at grad_accum x the rate and
    diverges across DDP ranks whose per-step batch counts differ. The fraction
    is clamped to [0, 1]; max_steps <= 0 -> full ramp (frac = 1)."""
    frac = min(1.0, max(0.0, step / max_steps)) if max_steps > 0 else 1.0
    return p_start + (p_end - p_start) * frac


def retention_weight_factor(schedule: str, step: int, max_steps: int, fraction: float) -> float:
    """Factor on the continued-distillation (retention) weight at optimizer ``step``.

    ``constant`` keeps 1; ``cosine`` decays 1 -> 0 along a half cosine over
    ``max_steps``; ``first_fraction`` is 1 before ``fraction * max_steps`` and 0 after.
    """
    if schedule == "constant" or max_steps <= 0:
        return 1.0
    progress = min(1.0, max(0.0, step / max_steps))
    if schedule == "cosine":
        return 0.5 * (1.0 + math.cos(math.pi * progress))
    if schedule == "first_fraction":
        return 1.0 if progress < fraction else 0.0
    raise ValueError(f"unknown retention weight schedule {schedule!r}")


def caption_token_dropout_prob(config: Any, step: int) -> float:
    """Resolve the current drop probability from the (flattened) model config +
    the mirrored optimizer step. Returns 0.0 when disabled, so
    ``apply_caption_token_dropout`` no-ops and the forward is bit-identical to
    the baseline."""
    if not bool(getattr(config, "caption_token_dropout_enabled", False)):
        return 0.0
    return caption_token_dropout_rate(
        int(step),
        int(getattr(config, "caption_token_dropout_max_steps", 0) or 0),
        float(getattr(config, "caption_token_dropout_p_start", 0.0)),
        float(getattr(config, "caption_token_dropout_p_end", 0.0)),
    )


def apply_caption_token_dropout(
    inputs_embeds: Tensor,
    labels: Tensor,
    *,
    p: float,
    ignore_index: int,
    generator: "torch.Generator | None" = None,
) -> Tensor:
    """Blank (zero) a Bernoulli(p) fraction of the INPUT caption-content
    embeddings — the supervised positions where ``labels != ignore_index`` —
    leaving ``labels`` untouched, so every position stays supervised while the
    model is blinded to a fraction of its own preceding caption words (exp10).

    INPUT side only and out-of-place: kept positions retain their autograd
    graph, dropped positions become zero constants (zero gradient) — the repo's
    "blank" idiom, identical to the grounding ``corruption="blank"`` ablation,
    so there are no new parameters and no tokenizer dependency. Image / audio /
    query / BOS / prompt tokens carry ``ignore_index`` labels, so they are never
    eligible to drop. p <= 0 -> returns ``inputs_embeds`` unchanged."""
    if p <= 0.0:
        return inputs_embeds
    supervised = labels != ignore_index
    rand = torch.rand(labels.shape, device=inputs_embeds.device, generator=generator)
    drop = supervised & (rand < p)
    return inputs_embeds.masked_fill(drop.unsqueeze(-1), 0.0)


def create_dynamic_causal_vlm_class(
    base_language_model_name_or_path: str,  # e.g., "google/gemma-3-4b-it"
    pretrain_class: Any,
    config_class: Any,
    ParentCausalLLMClass: Any,
):
    @override
    def __init__(self: Any, config):  # pyright: ignore
        super(self.__class__, self).__init__(config)
        self.model = pretrain_class(config)
        # Optional image-only basis adapter at a decoder-layer boundary.  It is
        # installed on both fresh-build and reload paths before checkpoint
        # weights land; fresh builds explicitly zero it after from_pretrained.
        install_visual_residual_bridge(self, config)
        install_deepstack(self, config)
        if bool(
            getattr(config, "vision_distill_transplant", False)
            or getattr(config, "native_image_rope", False)
        ):
            base_rotary = getattr(self.model, "rotary_emb", None)
            if base_rotary is None:
                raise ValueError("vision distill transplant requires a backbone rotary_emb")
            if not isinstance(base_rotary, Gen2DRotaryEmbedding):
                self.model.rotary_emb = Gen2DRotaryEmbedding(
                    base_rotary,
                    list(getattr(config, "vision_distill_transplant_mrope_section", [24, 20, 20])),
                )
        self.lm_head = nn.Linear(config.hidden_size, config.vocab_size, bias=False)
        # Visual-aux head (spec 2026-06-06): None unless the config carries an
        # objective — fresh HF-backbone loads leave it randomly initialized
        # ("newly initialized" warning is expected; the head is always fresh).
        self.visual_aux_head = self._build_visual_aux_head(config)
        # Visual-distill head (spec 2026-06-21): None unless the config carries
        # visual_distill — fresh builds leave it randomly initialized (it is the
        # module the distill loss trains). The frozen teacher is attached
        # separately by vlm.attach_distill_teacher (off the module tree).
        self.visual_distill_head = self._build_visual_distill_head(config)
        # Exact Stage-1 retention readout. Unlike the generic visual-distill
        # head above, this Linear is loaded from the transplanted Stage-1
        # checkpoint and kept frozen: caption-time loss must constrain the
        # representation, not let a trainable readout absorb its drift.
        self.continued_distill_projection = self._build_continued_distill_projection(config)
        self.continued_distill_norm = self._build_continued_distill_norm(config)
        # Learnable CLIP-distillation queries (BREEN port, spec 2026-06-24): a
        # trainable Parameter spliced in at "<query>" placeholders (the distill
        # site). None unless config.learnable_query — baseline models carry no
        # extra param, and old checkpoints (no learnable_query_* keys) load
        # unchanged. A bare Parameter on the top module is NOT touched by
        # post_init's _init_weights (which only re-inits known nn.Module types),
        # so this randn init survives; reloads overwrite it from the checkpoint.
        self.learnable_query = self._build_learnable_query(config)
        # CapPa [MASK] parallel decoding (nepacap F3): a learned mask-token embedding
        # spliced over the caption INPUT positions for the parallel fraction. None
        # unless config.cappa_parallel_fraction > 0 — baseline carries no extra param,
        # old checkpoints (no cappa_mask_token key) load unchanged. A bare Parameter is
        # not touched by post_init's _init_weights, so init_cappa_mask_token (mean
        # embedding) materializes it on the fresh-build path; reloads overwrite it.
        self.cappa_mask_token = self._build_cappa_mask_token(config)
        self._build_generation_modules(config)
        # S1 caption-token dropout (exp10): rank-identical optimizer-step mirror
        # for the input-word-dropout ramp, re-synced every step by
        # VLMTrainer._sync_caption_dropout_step. Registered UNCONDITIONALLY: it is
        # a NON-PERSISTENT transient mirror of state.global_step (never trained
        # state), so it stays out of the state_dict / checkpoints and the
        # disabled-arm baseline is bit-identical regardless. The forward gates on
        # caption_token_dropout_prob(), which returns 0.0 when disabled, so the
        # buffer is inert unless an arm opts in. Gating registration on the
        # enabled flag would be unsound: vlm.vlm() flattens that flag onto
        # model.config AFTER load_model() has already run __init__, so on a fresh
        # build the gate would never fire and the mirrored step would be stuck at 0
        # (the ramp pinned at p_start) while a resume — which reads the flag from
        # checkpoint config.json at construction — would register it and diverge.
        self.register_buffer(
            "_caption_dropout_step", torch.zeros((), dtype=torch.long), persistent=False
        )
        self.post_init()
        log.info(f"DynamicCausalVLM class {self.__class__.__name__} initialized.")

    def _build_continued_distill_projection(self: Any, config: Any) -> nn.Module | None:
        if not bool(getattr(config, "vision_distill_continue", False)):
            return None
        teacher_dim = int(getattr(config, "vision_distill_continue_teacher_dim", 0) or 0)
        if teacher_dim <= 0:
            raise ValueError("continued distillation requires a positive teacher feature width")
        return nn.Linear(int(config.hidden_size), teacher_dim, bias=True)

    def _build_continued_distill_norm(self: Any, config: Any) -> nn.Module | None:
        if not bool(getattr(config, "vision_distill_continue_exact_readout", False)):
            return None
        if not bool(getattr(config, "vision_distill_continue", False)):
            raise ValueError("exact continued-distillation readout requires continuation")
        return copy.deepcopy(self.model.norm)

    def _build_visual_distill_head(self: Any, config: Any) -> nn.Module | None:
        """Projection head for visual-encoder distillation (spec 2026-06-21).
        None when disabled — baseline models carry no extra module (audio /
        visual_aux pattern), and old checkpoints (no visual_distill_* keys) load
        unchanged. The frozen teacher is NOT built here."""
        if not bool(getattr(config, "visual_distill", False)):
            return None
        from .visual_distill import (
            DISTILL_METHODS,
            VisualDistillHead,
            resolve_distill_layers,
        )

        method = str(getattr(config, "visual_distill_method", "repa"))
        if method not in DISTILL_METHODS:
            raise ValueError(f"visual_distill_method {method!r} not in {DISTILL_METHODS}")
        teacher_dim = int(getattr(config, "visual_distill_teacher_dim", 0) or 0)
        if teacher_dim <= 0:
            raise ValueError(
                "visual_distill_teacher_dim is unset/zero on the config — it must "
                "be resolved (vlm.load_model) before the head is built"
            )
        num_layers = int(config.num_hidden_layers)
        layers = resolve_distill_layers(
            method, getattr(config, "visual_distill_layers", None), num_layers
        )
        teacher_kind = str(getattr(config, "visual_distill_teacher_kind", "clip"))
        loss_type = str(getattr(config, "visual_distill_loss", "") or "")
        if not loss_type:
            loss_type = "smoothl1" if teacher_kind == "vae" else "cosine"
        head = VisualDistillHead(
            method=method,
            llm_dim=int(config.hidden_size),
            teacher_dim=teacher_dim,
            layers=layers,
            head_hidden=int(getattr(config, "visual_distill_head_hidden", 0) or 0),
            loss_type=loss_type,
            num_query=int(getattr(config, "learnable_query_num_query", 64)),
            debias_target=bool(getattr(config, "visual_distill_debias_target", False)),
            debias_momentum=float(getattr(config, "visual_distill_debias_momentum", 0.9)),
            debias_std=bool(getattr(config, "visual_distill_debias_std", False)),
            rkd_dist_weight=float(getattr(config, "visual_distill_rkd_dist_weight", 0.0)),
            rkd_angle_weight=float(getattr(config, "visual_distill_rkd_angle_weight", 0.0)),
            rkd_angle_triplets=int(getattr(config, "visual_distill_rkd_angle_triplets", 512)),
            vicreg_var_weight=float(getattr(config, "visual_distill_vicreg_var_weight", 0.0)),
            vicreg_cov_weight=float(getattr(config, "visual_distill_vicreg_cov_weight", 0.0)),
            vicreg_gamma=float(getattr(config, "visual_distill_vicreg_gamma", 1.0)),
            ac_warmup_steps=int(getattr(config, "visual_distill_ac_warmup_steps", 0)),
            mgd_weight=float(getattr(config, "visual_distill_mgd_weight", 0.0)),
            mgd_beta=float(getattr(config, "visual_distill_mgd_beta", 0.5)),
            sigreg_weight=float(getattr(config, "visual_distill_sigreg_weight", 0.0)),
            sigreg_dirs=int(getattr(config, "visual_distill_sigreg_dirs", 256)),
            sigreg_knots=int(getattr(config, "visual_distill_sigreg_knots", 17)),
            sigreg_warmup_steps=int(getattr(config, "visual_distill_sigreg_warmup_steps", 0)),
            interface_stats=getattr(config, "visual_distill_interface_stats", None),
        )
        if bool(getattr(config, "visual_distill_native_stage1_recipe", False)):
            from transformers.models.qwen3.modeling_qwen3 import Qwen3RMSNorm

            if method != "siglip2_final" or num_layers != 28:
                raise ValueError("native Stage1 recipe requires 28-layer siglip2_final")
            # Final-only matched controls use the same .9/.1 loss without an
            # unused intermediate head or retaining all 27 activation tensors.
            if float(getattr(config, "visual_distill_native_layerwise_weight", 0.0)) > 0:
                head.layers = list(range(1, 28))
                head.layerwise_projection = nn.Sequential(
                    Qwen3RMSNorm(int(config.hidden_size), eps=config.rms_norm_eps),
                    nn.Linear(int(config.hidden_size), teacher_dim),
                )
        return head

    def _build_learnable_query(self: Any, config: Any) -> "nn.Parameter | None":
        """Learnable query Parameter for BREEN distillation (spec 2026-06-24;
        single-pool ST-3). randn(num_query, hidden); None when disabled. It is the
        distillation SITE: spliced in at "<query>" placeholders, routed to the
        visual FFN expert, label-masked (no CE), and aligned to the single
        adaptive-pooled CLIP grid by the simplified breen distill method."""
        if not bool(getattr(config, "learnable_query", False)):
            return None
        n = int(getattr(config, "learnable_query_num_query", 64))
        # randn at the LM's init scale, NOT unit randn. BREEN's raw
        # randn(0,1) queries have magnitude ~sqrt(hidden) (≈32 at 1024) — ~30x
        # the token-embedding scale a PRETRAINED backbone expects; fed into the
        # residual stream they overflow bf16 to NaN over the decoder stack
        # (BREEN trains a less-stable-input-tolerant from-scratch setup). Scaling
        # by initializer_range keeps the queries random + in-distribution.
        std = float(getattr(config, "initializer_range", 0.02) or 0.02)
        return nn.Parameter(torch.randn(n, int(config.hidden_size)) * std)

    def _build_visual_aux_head(self: Any, config: Any) -> nn.Module | None:
        """Training-only visual-aux prediction head.

        Patch objectives decode image-position states. read_nce instead decodes
        the first genuine caption-text query into integrated image-memory space.
        None when the objective is off, so baseline checkpoints stay unchanged.
        """
        objective = str(getattr(config, "visual_aux_objective", "none") or "none")
        if objective == "none":
            return None
        if objective == "aim_pixel":
            # Encoder-free single source of truth: (model patch px)^2 * 3,
            # set by load_model. train.py rejects encoder-present configs.
            out_dim = int(config.vision_config.hidden_size)
        elif objective == "nepa":
            out_dim = int(config.hidden_size)
        elif objective in ("next_nce", "nextlat"):
            out_dim = int(getattr(config, "visual_aux_observation_dim", config.hidden_size))
        elif objective == "read_nce":
            out_dim = int(config.hidden_size)
        else:
            raise ValueError(
                "unknown visual_aux_objective "
                f"{objective!r} (none|aim_pixel|nepa|next_nce|nextlat|read_nce)"
            )
        depth = int(getattr(config, "visual_aux_head_depth", 2) or 2)
        hidden = int(getattr(config, "visual_aux_head_hidden", 0) or config.hidden_size)
        if objective == "nextlat":
            return NextLatTransition(int(config.hidden_size), out_dim, hidden)
        layers: list[nn.Module] = []
        in_dim = int(config.hidden_size)
        for _ in range(depth - 1):
            layers.extend([nn.Linear(in_dim, hidden), nn.GELU()])
            in_dim = hidden
        layers.append(nn.Linear(in_dim, out_dim))
        return nn.Sequential(*layers)

    def _continued_distill_weight(self: Any) -> float:
        """The retention weight at the current optimizer step: the configured weight
        times its schedule's factor (``retention_weight_factor``). A constant schedule
        reads no step, so the default path is unchanged."""
        weight = float(getattr(self.config, "vision_distill_continue_weight", 0.0) or 0.0)
        schedule = str(
            getattr(self.config, "vision_distill_continue_weight_schedule", "constant")
            or "constant"
        )
        if weight <= 0.0 or schedule == "constant":
            return weight
        return weight * retention_weight_factor(
            schedule,
            int(self._caption_dropout_step),
            int(getattr(self.config, "vision_distill_continue_schedule_steps", 0) or 0),
            float(getattr(self.config, "vision_distill_continue_weight_fraction", 0.5)),
        )

    def _apply_caption_token_dropout(
        self: Any, inputs_embeds: Tensor | None, labels: Tensor | None
    ) -> Tensor | None:
        """Stage-1 caption-token (input word) dropout (exp10). Applies only on
        the training-loss path (``self.training`` and ``labels`` present), after
        the multimodal splice, so it sees the FINAL teacher-forcing inputs +
        labels. Blanks a Bernoulli(p) fraction of the supervised caption INPUT
        embeddings (labels != ignore_index) at the rate ramped from the
        rank-identical mirrored optimizer step; labels are untouched. Disabled /
        non-training / p<=0 -> returns ``inputs_embeds`` unchanged (bit-identical
        baseline). The enabled gate is checked BEFORE reading the step buffer so
        disabled arms short-circuit on a cheap CPU config read and never incur the
        ``int(self._caption_dropout_step)`` GPU->CPU device sync."""
        if not (self.training and inputs_embeds is not None and labels is not None):
            return inputs_embeds
        if not bool(getattr(self.config, "caption_token_dropout_enabled", False)):
            return inputs_embeds
        step = int(self._caption_dropout_step)
        p = caption_token_dropout_prob(self.config, step)
        return apply_caption_token_dropout(
            inputs_embeds,
            labels,
            p=p,
            ignore_index=int(getattr(self.config, "ignore_index", -100)),
        )

    def _apply_caption_blocks(self, inputs_embeds, labels, attention_mask):
        fraction = float(getattr(self.config, "caption_block_fraction", 0.0))
        if not (
            self.training and fraction > 0 and labels is not None and inputs_embeds is not None
        ):
            return inputs_embeds, attention_mask
        if attention_mask is None:
            raise ValueError("caption blocks require an explicit attention mask")
        selected = torch.rand(labels.shape[0], device=labels.device) < fraction
        groups, starts = _xmodal_mask.caption_block_layout(
            labels,
            self.config.caption_block_end_token_ids,
            selected,
            int(getattr(self.config, "ignore_index", -100)),
        )
        restart = self.model.embed_tokens.weight[int(self.config.caption_block_start_token_id)]
        inputs_embeds = torch.where(
            starts[..., None], restart.to(inputs_embeds.dtype), inputs_embeds
        )
        for layer in self.model.layers:
            mask = getattr(layer.self_attn, "_xmodal_mask", None)
            if mask is not None:
                layer.self_attn._xmodal_mask = _xmodal_mask.build_caption_block_mask(
                    mask, groups, selected
                )
        return inputs_embeds, _xmodal_mask.build_caption_block_mask(
            attention_mask, groups, selected
        )

    def _build_cappa_mask_token(self: Any, config: Any) -> "nn.Parameter | None":
        """CapPa [MASK] token embedding (nepacap F3). None unless
        cappa_parallel_fraction > 0 (baseline carries no extra param; old checkpoints
        load unchanged). Built as a zero Parameter here; init_cappa_mask_token sets it
        to the mean input embedding on the fresh-build path (reloads overwrite it)."""
        if float(getattr(config, "cappa_parallel_fraction", 0.0) or 0.0) <= 0.0:
            return None
        return nn.Parameter(torch.zeros(int(config.hidden_size)))

    def _apply_cappa_parallel(
        self: Any,
        inputs_embeds: Tensor | None,
        labels: Tensor | None,
        attention_mask: Tensor | None,
    ) -> "tuple[Tensor | None, Tensor | None]":
        """CapPa parallel decoding (nepacap F3, arXiv:2306.07915). TRAIN-ONLY. For a
        paper-style `cappa_full_attention` run, replace shifted predictor inputs
        (including the initial text read token) and allow masked predictors to
        attend each other. The description below is the preserved legacy mode.

        per-example random `cappa_parallel_fraction` of samples each step: (a) replace
        the supervised caption INPUT embeddings (labels != ignore_index) with the
        learned [MASK] token, and (b) install a 4D mask making the caption region
        NON-causal (each caption token attends image+prompt context + itself, NOT other
        caption tokens) so ALL caption tokens are predicted in parallel from the image.
        The remaining (1-fraction) samples keep normal AR causal. Returns possibly
        modified (inputs_embeds, attention_mask). Bit-identical no-op when disabled /
        not training / no 2D padding mask to compose with. On a training step whose
        random draw selects NO example the [MASK] token still enters the graph
        (torch.where keeps it, contributing zero gradient) and the 4D mask reduces to
        the plain causal+padding mask, so the token participates every step — the
        DeepSpeed ZeRO uneven-participation guard the visual-expert routing also keeps.

        Reproducible under gradient-checkpoint recompute WITHOUT stashing: the choice
        is applied to inputs_embeds/attention_mask HERE (in the outer forward, before
        the checkpointed backbone), so recompute reuses the same tensors — the RNG is
        never re-drawn inside the checkpointed region."""
        if not (self.training and inputs_embeds is not None and labels is not None):
            return inputs_embeds, attention_mask
        frac = float(getattr(self.config, "cappa_parallel_fraction", 0.0) or 0.0)
        if frac <= 0.0 or getattr(self, "cappa_mask_token", None) is None:
            return inputs_embeds, attention_mask
        if attention_mask is None or attention_mask.dim() not in (2, 4):
            return inputs_embeds, attention_mask
        ignore_index = int(getattr(self.config, "ignore_index", -100))
        bsz = inputs_embeds.shape[0]
        parallel_ex = torch.rand(bsz, device=inputs_embeds.device) < frac  # (B,)
        supervised = labels.ne(ignore_index)  # (B, L)
        full_attention = bool(getattr(self.config, "cappa_full_attention", False))
        if full_attention:
            # Replace SHIFTED inputs, including the text read token that
            # predicts the first word. Never replace the last image patch.
            if not bool(getattr(self.config, "plain_caption_read_token", False)):
                raise ValueError("paper-style CapPa needs a text read token before captions")
            supervised = _xmodal_mask.cappa_predictor_mask(labels, ignore_index)
        replace = supervised & parallel_ex.unsqueeze(1)  # (B, L)
        mask_emb = self.cappa_mask_token.to(inputs_embeds.dtype)
        inputs_embeds = torch.where(replace.unsqueeze(-1), mask_emb, inputs_embeds)
        mask4d = _xmodal_mask.build_cappa_parallel_mask(
            attention_mask,
            labels,
            parallel_ex,
            ignore_index=ignore_index,
            full_attention=full_attention,
        )
        # image_encoder / img2q_window keep layer-specific masks on the attention
        # modules; composing only the returned base mask would be ignored by
        # sdpa_xmodal_forward. Apply the SAME sample draw to every stashed layer mask
        # so CapPa preserves each layer's original image/text access policy.
        if attention_mask.dim() == 4:
            for layer in self.model.layers:
                layer_mask = getattr(layer.self_attn, "_xmodal_mask", None)
                if layer_mask is not None:
                    layer.self_attn._xmodal_mask = _xmodal_mask.build_cappa_parallel_mask(
                        layer_mask,
                        labels,
                        parallel_ex,
                        ignore_index=ignore_index,
                        full_attention=full_attention,
                    )
        return inputs_embeds, mask4d

    def encode_caption_only_eos(self: Any, labels: Tensor) -> Tensor:
        """Encode a caption without any image/prompt rows and return EOS state."""
        eos_token_id = getattr(self.config, "eos_token_id", None)
        if eos_token_id is None:
            raise ValueError("reverse-native alignment requires config.eos_token_id")
        pad_token_id = getattr(self.config, "pad_token_id", None)
        if pad_token_id is None:
            pad_token_id = eos_token_id
        token_ids, attention_mask, eos_positions = caption_only_eos_inputs(
            labels,
            ignore_index=int(getattr(self.config, "ignore_index", -100)),
            eos_token_id=int(eos_token_id),
            pad_token_id=int(pad_token_id),
        )

        # The preceding CE step installs per-layer image-encoder masks and
        # routed expert state. This text-only pass must not inherit either.
        for layer in self.model.layers:
            layer.self_attn._xmodal_mask = None
            layer.self_attn._xmodal_blocked_image_keys = None
        self._set_visual_mask(None)
        self._set_delayed_vision_entry_mask(None)
        self._set_visual_bridge_mask(None)
        self._set_cross_modal_value_image_mask(None, clear_cache=True)
        self._set_mrope_positions(None)

        outputs = self.model(
            input_ids=token_ids,
            attention_mask=attention_mask,
            use_cache=False,
            return_dict=True,
        )
        batch = torch.arange(token_ids.shape[0], device=token_ids.device)
        return outputs.last_hidden_state[batch, eos_positions.to(token_ids.device)].float()

    def reverse_native_alignment_forward(
        self: Any,
        input_ids: Tensor | None,
        labels: Tensor | None,
        images: list[Tensor] | Tensor | None,
        image_position_ids: list[Tensor] | Tensor | None,
    ) -> CausalLMOutputWithPast:
        """Caption-only EOS -> frozen Stage-1 native pooled cosine objective."""
        if not self.training:
            raise ValueError("reverse-native alignment is training-only")
        if input_ids is None or labels is None or images is None or image_position_ids is None:
            raise ValueError(
                "reverse-native alignment requires input_ids, labels, raw images, and positions"
            )
        if not bool(getattr(self.config, "reverse_native_alignment", False)):
            raise ValueError("reverse-native forward requested while the objective is disabled")
        image_counts = input_ids.eq(int(getattr(self.config, "image_token_index", -200))).sum(1)
        if not bool(image_counts.eq(1).all()):
            raise ValueError(
                "reverse-native alignment requires exactly one image placeholder per caption"
            )
        image_list = [images] if isinstance(images, Tensor) else images
        position_list = (
            [image_position_ids] if isinstance(image_position_ids, Tensor) else image_position_ids
        )
        if len(image_list) != input_ids.shape[0] or len(position_list) != input_ids.shape[0]:
            raise ValueError(
                "reverse-native alignment requires exactly one raw-patch image per caption row"
            )

        student = nn.functional.normalize(self.encode_caption_only_eos(labels), dim=-1)
        teacher_box = getattr(self, "_reverse_native_teacher", None)
        if not teacher_box or len(teacher_box) != 1:
            raise RuntimeError("reverse-native alignment has no attached frozen Stage-1 teacher")
        teacher = teacher_box[0]
        teacher.to(device=student.device, dtype=self.model.embed_tokens.weight.dtype)
        teacher.eval()
        with torch.no_grad():
            target = teacher.encode_raw_native_pooled(image_list, position_list).to(student.device)
        if target.shape != student.shape:
            raise ValueError(
                f"reverse-native student/teacher shape mismatch: {student.shape} vs {target.shape}"
            )

        cosine = (student * target).sum(-1)
        local_sum = (1.0 - cosine).sum()
        loss, _ = distributed_counted_mean(local_sum, int(cosine.numel()))
        # DDP sees all trainable parameters on every alternating step. Parameters
        # outside the caption-only text path receive exact-zero gradients, not a
        # third objective or update.
        anchor = local_sum.new_zeros(())
        for parameter in self.parameters():
            if parameter.requires_grad and parameter.numel():
                anchor = anchor + parameter.reshape(-1)[0].float() * 0.0
        loss = loss + anchor

        shuffled = (student * target.roll(1, dims=0)).sum(-1) if target.shape[0] > 1 else cosine
        count = cosine.detach().new_tensor(float(cosine.numel()))
        self._last_ce_components = {
            "reverse_loss_sum": (1.0 - cosine.detach()).sum(),
            "reverse_cosine_sum": cosine.detach().sum(),
            "reverse_shuffled_cosine_sum": shuffled.detach().sum(),
            "reverse_valid_samples": count,
            "reverse_finite": torch.isfinite(loss.detach()).float(),
        }
        self._last_reverse_native_debug = {
            "student_eos": student.detach(),
            "teacher_native": target.detach(),
        }
        return CausalLMOutputWithPast(loss=loss, logits=None)

    @override
    def forward(
        self: Any,
        input_ids: Tensor | None = None,
        inputs_embeds: Tensor | None = None,
        attention_mask: Tensor | None = None,
        position_ids: LongTensor | None = None,
        past_key_values: list[FloatTensor] | None = None,
        labels: LongTensor | None = None,
        use_cache: bool | None = None,
        output_attentions: bool | None = None,
        output_hidden_states: bool | None = None,
        images: FloatTensor | None = None,
        image_sizes: list[list[int]] | None = None,
        image_position_ids: list[Tensor] | None = None,
        pixel_attention_mask: list[Tensor] | Tensor | None = None,
        spatial_shapes: list[Tensor] | Tensor | None = None,
        audios: list[Tensor] | None = None,
        target_patches: Tensor | None = None,
        reverse_native_alignment: bool = False,
        return_dict: bool | None = None,
    ) -> CausalLMOutputWithPast:
        if past_key_values is None and not getattr(self, "_deepstack_generating", False):
            # install_xmodal_masks stashes per-layer masks that outlive the
            # forward. A later forward that installs none (no image, no 2D mask)
            # would otherwise apply them whenever the lengths match (a
            # future-token leak) or crash on the delayed-fusion key guard.
            # generate() installs its prefill masks before calling forward and
            # clears them itself, so its forwards keep the stash.
            for layer in self.model.layers:
                layer.self_attn._xmodal_mask = None
                layer.self_attn._xmodal_blocked_image_keys = None
                layer.self_attn._xmodal_block_mask = None
                layer.self_attn._xmodal_text_image_bias = None
        # Text->image generation path (spec 2026-06-20): a generation batch
        # carries clean target image patches. Route to the flow-matching
        # forward (no text CE, no autoregressive image->text splice).
        if target_patches is not None:
            return self.forward_generation(
                input_ids, attention_mask, target_patches, image_position_ids
            )
        if reverse_native_alignment:
            return self.reverse_native_alignment_forward(
                input_ids, labels, images, image_position_ids
            )
        # Same default as generate(): the splice keeps a None mask None, and the
        # cross-modal install below is gated on a real 2D mask, so a direct
        # call without attention_mask would silently run the arm's image rows
        # plain causal while still applying image RoPE and routing.
        if attention_mask is None and input_ids is not None and past_key_values is None:
            attention_mask = torch.ones_like(input_ids, dtype=torch.long)
        kv_interface_on = (
            self.training
            and labels is not None
            and bool(getattr(self.config, "kv_interface_distill", False))
            and float(getattr(self.config, "kv_interface_weight", 0.0) or 0.0) > 0.0
        )
        attention_routing_on = (
            self.training
            and labels is not None
            and bool(getattr(self.config, "attention_routing_distill", False))
            and float(getattr(self.config, "attention_routing_distill_weight", 0.0) or 0.0) > 0.0
        )
        visual_effect_on = (
            self.training
            and labels is not None
            and bool(getattr(self.config, "visual_effect_distill", False))
            and float(getattr(self.config, "visual_effect_weight", 0.0) or 0.0) > 0.0
        )
        visual_credit_on = (
            self.training
            and labels is not None
            and bool(getattr(self.config, "visual_credit_ce", False))
        )
        final_token_on = (
            self.training
            and labels is not None
            and bool(getattr(self.config, "final_token_distill", False))
        )
        final_token_inputs = None
        if final_token_on:
            final_token_inputs = dict(
                input_ids=input_ids,
                attention_mask=attention_mask,
                position_ids=position_ids,
                labels=labels,
                images=images,
                image_position_ids=image_position_ids,
            )
        counterfactual_gradient_on = (
            self.training
            and labels is not None
            and float(getattr(self.config, "counterfactual_gradient_weight", 0.0) or 0.0) > 0.0
        )
        # The student's multimodal splice consumes input_ids and replaces the
        # 2D mask. Keep the unspliced tensors so the frozen encoder-backed
        # teacher can independently build the exact same token geometry.
        kv_teacher_input_ids = input_ids if kv_interface_on else None
        kv_teacher_attention_mask = attention_mask if kv_interface_on else None
        kv_teacher_position_ids = position_ids if kv_interface_on else None
        kv_teacher_labels = labels if kv_interface_on else None
        routing_teacher_input_ids = input_ids if attention_routing_on else None
        routing_teacher_attention_mask = attention_mask if attention_routing_on else None
        routing_teacher_position_ids = position_ids if attention_routing_on else None
        routing_teacher_labels = labels if attention_routing_on else None
        visual_effect_teacher_input_ids = input_ids if visual_effect_on else None
        visual_effect_teacher_attention_mask = attention_mask if visual_effect_on else None
        visual_effect_teacher_position_ids = position_ids if visual_effect_on else None
        visual_effect_teacher_labels = labels if visual_effect_on else None
        visual_credit_teacher_input_ids = input_ids if visual_credit_on else None
        visual_credit_teacher_attention_mask = attention_mask if visual_credit_on else None
        visual_credit_teacher_position_ids = position_ids if visual_credit_on else None
        visual_credit_teacher_labels = labels if visual_credit_on else None
        # Early modality encoding - encode all image/audio inputs at the beginning
        if not getattr(self, "_deepstack_generating", False):
            self._deepstack_source = None
        image_features = None
        audio_features = None
        if images is not None:
            if self.model.vision_model is None:
                # Encoder-free path: images are per-image raw patch tensors.
                image_features = self.encode_raw_patches(images, image_position_ids)
            else:
                image_features, _ = self.encode_images(images, pixel_attention_mask, spatial_shapes)
        if audios is not None:
            audio_features = self.encode_raw_audio(audios)
        # Visual-aux gating (spec 2026-06-06): block ids are built only when
        # the head exists, λ > 0, and we are on the training-loss path.
        visual_aux_on = (
            self.training
            and labels is not None
            and getattr(self, "visual_aux_head", None) is not None
            and float(getattr(self.config, "visual_aux_weight", 0.0) or 0.0) > 0.0
        )
        xmodal_mode = str(getattr(self.config, "cross_modal_mask_mode", "none") or "none")
        # Image-grounding margin loss (spec 2026-06-18): needs image_block_ids to
        # locate the image span (zero it for the blank null) and to restrict the
        # margin to answer tokens of image-bearing samples. Training-loss only.
        grounding_on = (
            self.training
            and labels is not None
            and float(getattr(self.config, "grounding_weight", 0.0) or 0.0) > 0.0
        )
        # Visual-distill loss (spec 2026-06-21): needs image_block_ids to locate
        # each image's patch positions (to gather the LLM hidden states there and
        # match them to the teacher's per-patch features). Training-loss only.
        distill_on = (
            self.training
            and labels is not None
            and getattr(self, "visual_distill_head", None) is not None
            and float(getattr(self.config, "visual_distill_weight", 0.0) or 0.0) > 0.0
        )
        continued_distill_on = (
            self.training
            and labels is not None
            and getattr(self, "continued_distill_projection", None) is not None
            and self._continued_distill_weight() > 0.0
        )
        self_retention_on = (
            self.training
            and labels is not None
            and bool(getattr(self.config, "image_self_retention", False))
            and float(getattr(self.config, "image_self_retention_weight", 0.0) or 0.0) > 0.0
        )
        behavior_on = (
            self.training
            and labels is not None
            and bool(getattr(self.config, "behavior_distill", False))
            and float(getattr(self.config, "behavior_distill_weight", 0.0) or 0.0) > 0.0
        )
        language_anchor_on = (
            self.training
            and labels is not None
            and bool(getattr(self.config, "language_anchor", False))
            and float(getattr(self.config, "language_anchor_weight", 0.0) or 0.0) > 0.0
        )
        # Visual FFN experts (spec 2026-06-14) need the per-token image mask, so
        # request image_block_ids whenever they are enabled (same source the
        # visual-aux / img2q_window paths use). Learnable queries (BREEN port)
        # need the parallel query_block_ids built in the same splice pass.
        # nepacap F1: the LoRA sibling routes on the SAME per-token image mask, so it
        # needs image_block_ids + the visual-mask stash exactly like the MoT untie.
        has_ve = bool(getattr(self.config, "visual_expert", False)) or bool(
            getattr(self.config, "visual_expert_lora", False)
        )
        has_text_query_lora = bool(getattr(self.config, "text_query_lora", False))
        has_cross_modal_value_adapter = (
            bool(getattr(self.config, "cross_modal_value_adapter", False))
            or bool(getattr(self.config, "edge_read_adapter", False))
            or bool(getattr(self.config, "separate_image_reader", False))
            or bool(getattr(self.config, "visual_expert_role_separated_attention", False))
            or str(getattr(self.config, "source_routed_attention_mode", "none")) != "none"
        )
        has_bridge = getattr(self, "visual_residual_bridge", None) is not None
        # Audio port of nepacap F1: the routed audio LoRA needs the per-token AUDIO
        # mask, so request audio_block_ids (built in the same splice pass) whenever it
        # is on and stash the mask exactly like the vision LoRA (below).
        has_ae = bool(getattr(self.config, "audio_expert_lora", False))
        has_lq = getattr(self, "learnable_query", None) is not None
        image_block_ids = None
        query_block_ids = None
        audio_block_ids = None
        if inputs_embeds is None:
            (
                input_ids,
                position_ids,
                attention_mask,
                past_key_values,
                inputs_embeds,
                labels,
                image_block_ids,
                query_block_ids,
                audio_block_ids,
            ) = self.prepare_inputs_labels_for_multimodal(
                input_ids,
                position_ids,
                attention_mask,
                past_key_values,
                labels,
                image_features,
                audio_features,
                with_image_block_ids=visual_aux_on
                or xmodal_mode
                in (
                    "img2q_window",
                    "image_bidir",
                    "image_encoder",
                    "delayed_vision",
                    "reader_bottleneck",
                )
                or has_ve
                or has_text_query_lora
                or has_cross_modal_value_adapter
                or has_bridge
                or has_ae
                or has_lq
                or grounding_on
                or distill_on
                or continued_distill_on
                or kv_interface_on
                or attention_routing_on
                or visual_effect_on
                or visual_credit_on
                or final_token_on
                or behavior_on
                or language_anchor_on
                or counterfactual_gradient_on
                or bool(getattr(self.config, "native_image_rope", False))
                or bool(getattr(self.config, "vision_distill_transplant", False))
                or bool(getattr(self.config, "deepstack_layers", []))
                or getattr(self.model, "image_depth_router", None) is not None,
            )
        if inputs_embeds is not None and bool(getattr(self.config, "autocast_activations", False)):
            # fp32 master storage would otherwise promote the whole residual
            # stream (and every routing mask derived from it) to fp32 under
            # autocast; keep activations in the autocast dtype instead.
            inputs_embeds = autocast_activation(inputs_embeds)
        mrope_scalar_position_ids = position_ids
        if (
            mrope_scalar_position_ids is None
            and attention_mask is not None
            and attention_mask.dim() == 2
        ):
            mrope_scalar_position_ids = attention_mask.long().cumsum(-1).sub(1).clamp_min(0)
        # Cross-modal mask arms (plan 2026-06-10): swap the 2D padding mask
        # for the arm's 4D mask on the loss path; generation prefill installs
        # its mask via the one-shot _xmodal_gen_mask stash set in generate().
        if (
            xmodal_mode != "none"
            and attention_mask is not None
            and attention_mask.dim() == 2
            and past_key_values is None
            and (image_block_ids is not None or xmodal_mode == "prefix_lm")
        ):
            attention_mask = self.install_xmodal_masks(
                attention_mask, image_block_ids, labels, query_block_ids
            )
        gen_mask = getattr(self, "_xmodal_gen_mask", None)
        if (
            gen_mask is not None
            and inputs_embeds is not None
            and inputs_embeds.shape[1] == gen_mask.shape[-2]
        ):
            attention_mask = expand_generation_stash(gen_mask, inputs_embeds.shape[0], 0)
            self._xmodal_gen_mask = None
        if xmodal_mode == "delayed_vision":
            entry_gen_mask = getattr(self, "_delayed_vision_entry_gen_mask", None)
            if (
                entry_gen_mask is not None
                and inputs_embeds is not None
                and inputs_embeds.shape[1] == entry_gen_mask.shape[1]
            ):
                entry_mask = expand_generation_stash(
                    entry_gen_mask.to(inputs_embeds.device), inputs_embeds.shape[0], 0
                )
                self._delayed_vision_entry_gen_mask = None
            elif image_block_ids is not None:
                entry_mask = image_block_ids.ge(0).unsqueeze(-1)
            else:
                entry_mask = None
            self._set_delayed_vision_entry_mask(entry_mask)
        mrope_positions = None
        if bool(
            getattr(self.config, "vision_distill_transplant", False)
            or getattr(self.config, "native_image_rope", False)
        ):
            gen_mrope = getattr(self, "_vision_mrope_gen_positions", None)
            if (
                gen_mrope is not None
                and inputs_embeds is not None
                and inputs_embeds.shape[1] == gen_mrope.shape[-1]
            ):
                mrope_positions = expand_generation_stash(gen_mrope, inputs_embeds.shape[0], 1)
                self._vision_mrope_gen_positions = None
            elif image_block_ids is not None:
                if image_position_ids is None:
                    raise ValueError(
                        "vision distill transplant requires image_position_ids for mixed 2D MRoPE"
                    )
                mrope_positions = build_mixed_mrope_position_ids(
                    mrope_scalar_position_ids, image_block_ids, image_position_ids
                )
        # Routed-modality expert / LoRA routing (spec 2026-06-14; audio port
        # 2026-07-15): stash the per-token routing mask on each routed sublayer
        # before the backbone runs. Training always provides a mask (all-zero for
        # modality-absent batches) so the routed capacity gets a gradient every step
        # (DeepSpeed ZeRO uneven-participation guard); eval / cached-decode with no
        # modality token leaves it None -> shared (text) path only. The vision arms
        # route on image_block_ids (+ learnable-query positions); the audio LoRA
        # routes on audio_block_ids. With only one of has_ve / has_ae on (the audio
        # model has vision disabled), this reduces to that modality alone — the
        # vision path stays bit-identical to before the audio port.
        if has_ve or has_ae:
            ve_gen = getattr(self, "_ve_gen_mask", None)
            if (
                ve_gen is not None
                and inputs_embeds is not None
                and inputs_embeds.shape[1] == ve_gen.shape[1]
            ):
                # Generation prefill: consume the one-shot mask stashed by
                # generate() (block_ids are unavailable here because inputs_embeds is
                # already spliced). Decode steps don't match the prefill length ->
                # fall through to text-only (mask=None).
                vmask = expand_generation_stash(
                    ve_gen.to(inputs_embeds.dtype), inputs_embeds.shape[0], 0
                )
                self._ve_gen_mask = None
            elif image_block_ids is not None or audio_block_ids is not None:
                # Route the active modality's positions: image patches (+ learnable-
                # query positions; query_block_ids is None unless learnable_query is
                # on) for the vision arms, and/or audio soft tokens for the audio LoRA.
                ref = image_block_ids if image_block_ids is not None else audio_block_ids
                routed = torch.zeros_like(ref, dtype=torch.bool)
                if has_ve and image_block_ids is not None:
                    routed = routed | (image_block_ids >= 0)
                    if query_block_ids is not None and xmodal_mode != "internal_query":
                        routed = routed | (query_block_ids >= 0)
                if has_ae and audio_block_ids is not None:
                    routed = routed | (audio_block_ids >= 0)
                vmask = routed.unsqueeze(-1).to(
                    inputs_embeds.dtype if inputs_embeds is not None else self.dtype
                )
            elif self.training and inputs_embeds is not None:
                vmask = inputs_embeds.new_zeros((inputs_embeds.shape[0], inputs_embeds.shape[1], 1))
            elif self.training and input_ids is not None:
                vmask = torch.zeros(
                    (input_ids.shape[0], input_ids.shape[1], 1),
                    dtype=self.dtype,
                    device=input_ids.device,
                )
            else:
                vmask = None
            self._set_visual_mask(vmask)
            self._set_visual_source(
                inputs_embeds
                if bool(getattr(self.config, "visual_lora_condition_on_input", False))
                else None
            )
        # Q-only reader diagnostic: the adapter runs on every non-image row at
        # prefill, while image queries remain exactly frozen. Cached decode has
        # no image rows, so mask=None intentionally means "all rows are text".
        if has_text_query_lora:
            text_query_gen_mask = getattr(self, "_text_query_gen_image_mask", None)
            if (
                text_query_gen_mask is not None
                and inputs_embeds is not None
                and inputs_embeds.shape[1] == text_query_gen_mask.shape[1]
            ):
                text_query_image_mask = expand_generation_stash(
                    text_query_gen_mask.to(inputs_embeds.dtype), inputs_embeds.shape[0], 0
                )
                self._text_query_gen_image_mask = None
            elif image_block_ids is not None:
                text_query_image_mask = (
                    (image_block_ids >= 0)
                    .unsqueeze(-1)
                    .to(inputs_embeds.dtype if inputs_embeds is not None else self.dtype)
                )
            elif self.training and inputs_embeds is not None:
                text_query_image_mask = inputs_embeds.new_zeros(
                    (inputs_embeds.shape[0], inputs_embeds.shape[1], 1)
                )
            elif self.training and input_ids is not None:
                text_query_image_mask = torch.zeros(
                    (input_ids.shape[0], input_ids.shape[1], 1),
                    dtype=self.dtype,
                    device=input_ids.device,
                )
            else:
                text_query_image_mask = None
            self._set_text_query_image_mask(text_query_image_mask)
        # Strict image-message readout uses the same exact image rows as keys
        # and as the query rows that must remain untouched. During cached decode
        # the per-layer adapter retains only the boolean prefix mask; the current
        # row mask is None because every newly decoded row is text.
        if has_cross_modal_value_adapter:
            value_adapter_gen_mask = getattr(self, "_cross_modal_value_gen_image_mask", None)
            if (
                value_adapter_gen_mask is not None
                and inputs_embeds is not None
                and inputs_embeds.shape[1] == value_adapter_gen_mask.shape[1]
            ):
                value_adapter_image_mask = expand_generation_stash(
                    value_adapter_gen_mask.to(inputs_embeds.dtype), inputs_embeds.shape[0], 0
                )
                self._cross_modal_value_gen_image_mask = None
            elif image_block_ids is not None:
                value_adapter_image_mask = (
                    (image_block_ids >= 0)
                    .unsqueeze(-1)
                    .to(inputs_embeds.dtype if inputs_embeds is not None else self.dtype)
                )
            elif self.training and inputs_embeds is not None:
                value_adapter_image_mask = inputs_embeds.new_zeros(
                    (inputs_embeds.shape[0], inputs_embeds.shape[1], 1)
                )
            elif self.training and input_ids is not None:
                value_adapter_image_mask = torch.zeros(
                    (input_ids.shape[0], input_ids.shape[1], 1),
                    dtype=self.dtype,
                    device=input_ids.device,
                )
            else:
                value_adapter_image_mask = None
            self._set_cross_modal_value_image_mask(value_adapter_image_mask)
        # The layer-boundary bridge is stricter than the routed experts: only
        # real image rows are adapted (never BREEN query or audio rows).  Keep a
        # separate generation stash so this invariant also holds at prefill.
        if has_bridge:
            bridge_gen = getattr(self, "_visual_bridge_gen_mask", None)
            if (
                bridge_gen is not None
                and inputs_embeds is not None
                and inputs_embeds.shape[1] == bridge_gen.shape[1]
            ):
                bridge_mask = expand_generation_stash(
                    bridge_gen.to(inputs_embeds.dtype), inputs_embeds.shape[0], 0
                )
                self._visual_bridge_gen_mask = None
            elif image_block_ids is not None:
                bridge_mask = (
                    (image_block_ids >= 0)
                    .unsqueeze(-1)
                    .to(inputs_embeds.dtype if inputs_embeds is not None else self.dtype)
                )
            elif self.training and inputs_embeds is not None:
                bridge_mask = inputs_embeds.new_zeros(
                    (inputs_embeds.shape[0], inputs_embeds.shape[1], 1)
                )
            elif self.training and input_ids is not None:
                bridge_mask = torch.zeros(
                    (input_ids.shape[0], input_ids.shape[1], 1),
                    dtype=self.dtype,
                    device=input_ids.device,
                )
            else:
                bridge_mask = None
            self._set_visual_bridge_mask(bridge_mask)
        # Image-row router (Arm R): name this forward's image rows. Generation
        # prefill consumes generate()'s one-shot stash and keeps its key masks for
        # the cached decode steps, which carry no image rows.
        image_router = getattr(self.model, "image_depth_router", None)
        if image_router is not None:
            if image_router.soft and self.training:
                image_router.set_temperature(
                    image_router_temperature(self.config, int(self._caption_dropout_step))
                )
                image_router.straight_through = bool(
                    getattr(self.config, "image_depth_router_straight_through", False)
                )
                image_router.grad_floor = float(
                    getattr(self.config, "image_depth_router_grad_floor", 0.0) or 0.0
                )
                image_router.soft_keys = bool(
                    getattr(self.config, "image_depth_router_soft_keys", False)
                )
            router_gen = getattr(self, "_image_router_gen_rows", None)
            if (
                router_gen is not None
                and inputs_embeds is not None
                and inputs_embeds.shape[1] == router_gen.shape[1]
            ):
                image_router.begin(
                    expand_generation_stash(router_gen, inputs_embeds.shape[0], 0),
                    remember_keys=True,
                )
                self._image_router_gen_rows = None
            elif past_key_values is not None and image_block_ids is None:
                image_router.decode()
            else:
                image_router.begin(image_block_ids.ge(0) if image_block_ids is not None else None)
        # S1 caption-token (input word) dropout (exp10): blank a ramped fraction
        # of the model's own supervised caption INPUT embeddings (labels intact)
        # so it must read the image. Applied at the single chokepoint AFTER the
        # splice / mask / expert-routing setup and BEFORE both loss-path
        # dispatches (chunked-CE and the parent forward), and a no-op outside
        # training / when disabled (bit-identical baseline).
        inputs_embeds = self._apply_caption_token_dropout(inputs_embeds, labels)
        # CapPa [MASK] parallel decoding (nepacap F3): for the parallel fraction,
        # replace caption input embeds with [MASK] and swap in the 4D non-causal
        # caption mask. Applied at the same chokepoint as caption-token dropout —
        # AFTER splice/mask/expert-routing setup, BEFORE both loss dispatches — so
        # inputs_embeds + attention_mask carry the change into chunked_ce_forward and
        # the parent forward alike. No-op / bit-identical when disabled.
        inputs_embeds, attention_mask = self._apply_cappa_parallel(
            inputs_embeds, labels, attention_mask
        )
        inputs_embeds, attention_mask = self._apply_caption_blocks(
            inputs_embeds, labels, attention_mask
        )
        loss_chunk_size = getattr(self.config, "loss_chunk_size", 0) or 0
        if final_token_on and (loss_chunk_size <= 0 or output_attentions or output_hidden_states):
            raise ValueError("final-token KD requires the chunked training loss path")
        if (
            loss_chunk_size > 0
            and labels is not None
            and self.training
            and not output_attentions
            and not output_hidden_states
        ):
            va_objective = str(getattr(self.config, "visual_aux_objective", "none") or "none")
            return self.chunked_ce_forward(
                input_ids=input_ids,
                inputs_embeds=inputs_embeds,
                attention_mask=attention_mask,
                position_ids=position_ids,
                past_key_values=past_key_values,
                labels=labels,
                use_cache=use_cache,
                chunk_size=loss_chunk_size,
                final_token_inputs=final_token_inputs,
                mrope_positions=mrope_positions,
                images=images
                if (
                    behavior_on
                    or visual_aux_on
                    and (
                        va_objective == "aim_pixel"
                        or str(getattr(self.config, "visual_aux_observation", "native")) == "clip"
                    )
                )
                else None,
                image_features=image_features
                if (
                    (
                        visual_aux_on
                        and (
                            va_objective == "nepa"
                            or str(getattr(self.config, "visual_aux_observation", "native"))
                            == "native"
                        )
                    )
                    or (
                        distill_on
                        and getattr(self.visual_distill_head, "method", "") == "interface"
                    )
                )
                else None,
                visual_aux_positions=image_position_ids if (visual_aux_on or behavior_on) else None,
                image_block_ids=image_block_ids,
                distill_images=images
                if (
                    distill_on
                    or continued_distill_on
                    or self_retention_on
                    or getattr(self.config, "grounding_pairwise_softplus", False)
                )
                else None,
                distill_positions=(
                    image_position_ids
                    if (
                        distill_on
                        or continued_distill_on
                        or self_retention_on
                        or getattr(self.config, "grounding_pairwise_softplus", False)
                    )
                    else None
                ),
                query_block_ids=query_block_ids if distill_on else None,
                behavior_inputs_embeds=inputs_embeds if behavior_on else None,
                kv_teacher_input_ids=kv_teacher_input_ids,
                kv_teacher_attention_mask=kv_teacher_attention_mask,
                kv_teacher_position_ids=kv_teacher_position_ids,
                kv_teacher_labels=kv_teacher_labels,
                kv_teacher_images=images if kv_interface_on else None,
                kv_teacher_image_positions=image_position_ids if kv_interface_on else None,
                routing_teacher_input_ids=routing_teacher_input_ids,
                routing_teacher_attention_mask=routing_teacher_attention_mask,
                routing_teacher_position_ids=routing_teacher_position_ids,
                routing_teacher_labels=routing_teacher_labels,
                routing_teacher_images=images if attention_routing_on else None,
                routing_teacher_image_positions=(
                    image_position_ids if attention_routing_on else None
                ),
                visual_effect_teacher_input_ids=visual_effect_teacher_input_ids,
                visual_effect_teacher_attention_mask=visual_effect_teacher_attention_mask,
                visual_effect_teacher_position_ids=visual_effect_teacher_position_ids,
                visual_effect_teacher_labels=visual_effect_teacher_labels,
                visual_effect_teacher_images=images if visual_effect_on else None,
                visual_effect_teacher_image_positions=(
                    image_position_ids if visual_effect_on else None
                ),
                visual_credit_teacher_input_ids=visual_credit_teacher_input_ids,
                visual_credit_teacher_attention_mask=visual_credit_teacher_attention_mask,
                visual_credit_teacher_position_ids=visual_credit_teacher_position_ids,
                visual_credit_teacher_labels=visual_credit_teacher_labels,
                visual_credit_teacher_images=images if visual_credit_on else None,
                visual_credit_teacher_image_positions=(
                    image_position_ids if visual_credit_on else None
                ),
                counterfactual_images=images if counterfactual_gradient_on else None,
                counterfactual_image_positions=(
                    image_position_ids if counterfactual_gradient_on else None
                ),
            )
        two_pass_eval = (
            not self.training
            and str(getattr(self.config, "self_distill_eval_path", "single")) == "two_pass"
        )
        two_pass_prefill = False
        if two_pass_eval:
            # Two-pass generation (generate() stashes the prompt's image rows): the
            # prefill forward is the one whose length matches the stash.
            gen_rows = getattr(self, "_self_distill_gen_image_rows", None)
            if gen_rows is not None:
                if inputs_embeds is None or inputs_embeds.shape[1] != gen_rows.shape[1]:
                    raise RuntimeError("two-pass generation prefill does not match its prompt")
                image_block_ids = expand_generation_stash(gen_rows, inputs_embeds.shape[0], 0)
                self._self_distill_gen_image_rows = None
                two_pass_prefill = True
        if (
            two_pass_eval
            and inputs_embeds is not None
            and image_block_ids is not None
            and (past_key_values is None or two_pass_prefill)
        ):
            # Arm S readout: score the shared-weight two-pass path instead of the
            # single pass the model runs at inference. At a generation prefill the
            # second pass fills the KV cache the decode steps read. Arm L loops the
            # encoding pass first (``recursive_encode_eval_depth`` iterations, which
            # the elasticity sweep turns); without it the loop runs once, as P does.
            kept: dict[int, Tensor] = {}
            handles = recursive_encode_taps(self, kept)
            try:
                single = self.model_forward_with_mrope(
                    mrope_positions,
                    inputs_embeds=inputs_embeds,
                    attention_mask=attention_mask,
                    position_ids=position_ids,
                    use_cache=False,
                ).last_hidden_state
            finally:
                for handle in handles:
                    handle.remove()
            if getattr(self.model, "recursive_encoder", None) is not None:
                single = recursive_encode_image_rows(
                    self,
                    mrope_positions=mrope_positions,
                    inputs_embeds=inputs_embeds,
                    attention_mask=attention_mask,
                    position_ids=position_ids,
                    image_block_ids=image_block_ids,
                    first_hidden=single,
                    kept=kept,
                    iterations=recursive_encode_eval_depth(self),
                )[0][-1]
            with plain_reader_pass(self, image_block_ids):
                return super(self.__class__, self).forward(
                    inputs_embeds=self_distill_two_pass_embeds(
                        inputs_embeds,
                        single,
                        image_block_ids,
                        getattr(self.model, "self_distill_teacher", None),
                    ),
                    attention_mask=attention_mask,
                    position_ids=position_ids,
                    past_key_values=past_key_values if two_pass_prefill else None,
                    labels=labels,
                    use_cache=use_cache if two_pass_prefill else False,
                    output_attentions=output_attentions,
                    output_hidden_states=output_hidden_states,
                    return_dict=return_dict,
                    ignore_index=int(getattr(self.config, "ignore_index", -100)),
                )
        if two_pass_eval and image_block_ids is None and images is None:
            # Rows with no image to encode (text-only inputs, two-pass decode steps)
            # run the second pass alone, as the training loss's text-only rows do:
            # the plain path plus any teacher norms, and any second-pass image reader,
            # which in decode steps reads the prompt's image rows the cache holds.
            with plain_reader_pass(self):
                return super(self.__class__, self).forward(
                    input_ids=input_ids,
                    inputs_embeds=inputs_embeds,
                    attention_mask=attention_mask,
                    position_ids=position_ids,
                    past_key_values=past_key_values,
                    labels=labels,
                    use_cache=use_cache,
                    output_attentions=output_attentions,
                    output_hidden_states=output_hidden_states,
                    return_dict=return_dict,
                    ignore_index=int(getattr(self.config, "ignore_index", -100)),
                )
        self._set_mrope_positions(mrope_positions)
        try:
            outputs = super(self.__class__, self).forward(
                input_ids=input_ids,
                inputs_embeds=inputs_embeds,
                attention_mask=attention_mask,
                position_ids=position_ids,
                past_key_values=past_key_values,
                labels=labels,
                use_cache=use_cache,
                output_attentions=output_attentions,
                output_hidden_states=output_hidden_states,
                return_dict=return_dict,
                # Honor the configurable ignore_index in the HF loss too: the parent
                # forward threads this kwarg into ForCausalLMLoss (TransformersKwargs)
                # so both loss paths drop the same ignored/media positions the splice
                # fills. At the -100 default this is a no-op; the backbone's permissive
                # **kwargs absorbs the extra arg.
                ignore_index=int(getattr(self.config, "ignore_index", -100)),
            )
            if self.training and labels is not None and outputs.loss is not None:
                # HF's full-logit path reduces to a rank-local token mean.
                # DDP would then average those means, overweighting ranks with
                # fewer supervised caption tokens. Recover the differentiable
                # local sum and normalize by the cross-rank token count instead.
                ignore_index = int(getattr(self.config, "ignore_index", -100))
                local_count = int(labels[..., 1:].ne(ignore_index).sum())
                if local_count:
                    local_sum = outputs.loss * local_count
                else:
                    if outputs.logits is None:
                        raise RuntimeError("full caption CE returned neither loss nor logits")
                    local_sum = outputs.logits.reshape(-1)[:1].float().sum() * 0.0
                outputs.loss, _ = distributed_counted_mean(local_sum, local_count)
            return outputs
        finally:
            self._set_mrope_positions(None)

    def chunked_ce_forward(
        self: Any,
        input_ids: Tensor | None,
        inputs_embeds: Tensor | None,
        attention_mask: Tensor | None,
        position_ids: LongTensor | None,
        past_key_values: list[FloatTensor] | None,
        labels: LongTensor,
        use_cache: bool | None,
        chunk_size: int,
        mrope_positions: Tensor | None = None,
        final_token_inputs: dict[str, Any] | None = None,
        # consumed by the visual-aux loss (wired in the loss body below)
        images: list[Tensor] | None = None,
        image_features: list[Tensor] | None = None,
        visual_aux_positions: list[Tensor] | None = None,
        image_block_ids: LongTensor | None = None,
        # consumed by the visual-distill loss (raw patches + grid coords to
        # reconstruct the teacher's view and locate per-image patch positions)
        distill_images: list[Tensor] | None = None,
        distill_positions: list[Tensor] | None = None,
        # consumed by the breen distill loss (locates the learnable-query rows)
        query_block_ids: LongTensor | None = None,
        behavior_inputs_embeds: Tensor | None = None,
        # Unspliced inputs for the frozen encoder-backed K/V teacher.
        kv_teacher_input_ids: LongTensor | None = None,
        kv_teacher_attention_mask: Tensor | None = None,
        kv_teacher_position_ids: LongTensor | None = None,
        kv_teacher_labels: LongTensor | None = None,
        kv_teacher_images: list[Tensor] | Tensor | None = None,
        kv_teacher_image_positions: list[Tensor] | Tensor | None = None,
        # Unspliced inputs for the all-layer frozen routing teacher.
        routing_teacher_input_ids: LongTensor | None = None,
        routing_teacher_attention_mask: Tensor | None = None,
        routing_teacher_position_ids: LongTensor | None = None,
        routing_teacher_labels: LongTensor | None = None,
        routing_teacher_images: list[Tensor] | Tensor | None = None,
        routing_teacher_image_positions: list[Tensor] | Tensor | None = None,
        # Unspliced inputs for the encoder-backed visual-effect teacher.
        visual_effect_teacher_input_ids: LongTensor | None = None,
        visual_effect_teacher_attention_mask: Tensor | None = None,
        visual_effect_teacher_position_ids: LongTensor | None = None,
        visual_effect_teacher_labels: LongTensor | None = None,
        visual_effect_teacher_images: list[Tensor] | Tensor | None = None,
        visual_effect_teacher_image_positions: list[Tensor] | Tensor | None = None,
        # Unspliced inputs for positive external-teacher gold-token credit.
        visual_credit_teacher_input_ids: LongTensor | None = None,
        visual_credit_teacher_attention_mask: Tensor | None = None,
        visual_credit_teacher_position_ids: LongTensor | None = None,
        visual_credit_teacher_labels: LongTensor | None = None,
        visual_credit_teacher_images: list[Tensor] | Tensor | None = None,
        visual_credit_teacher_image_positions: list[Tensor] | Tensor | None = None,
        # Raw encoder-free patches used to rebuild a same-geometry gray-image
        # branch for backward-only counterfactual gradient cancellation.
        counterfactual_images: list[Tensor] | Tensor | None = None,
        counterfactual_image_positions: list[Tensor] | Tensor | None = None,
    ) -> CausalLMOutputWithPast:
        """Training-only loss path that never materializes the full
        (batch*seq, vocab) fp32 logits: ignore_index positions are dropped
        BEFORE the lm_head matmul (the image splice and user turns are
        ignore_index — often most of the row), and the survivors go through
        lm_head + fp32 CE in `chunk_size`-token chunks.

        Numerically replicates transformers 5.x ForCausalLMLoss before its
        reduction (loss/loss_utils.py): identical shift (the
        hidden state at i predicts labels[i+1]; the last position's target is
        padded to ignore_index), identical matmul-in-model-dtype -> fp32
        upcast order, and summed CE over valid targets. The final mean uses the
        global valid-token count under DDP, not a mean of rank-local means.
        Pinned by tests in devtools/test_chunked_ce.py and the real two-rank
        audit in devtools/audit_caption_ddp_token_normalization.py.

        Returns logits=None; the HF Trainer never reads logits while
        training, and the eval/generation paths keep the full-logits
        super().forward (this method is gated on self.training).
        """
        # Aux-exit deep supervision (early-fusion ablation; spec:
        # docs/superpowers/specs/2026-06-05-aux-exit-loss-design.md). Layer-k
        # outputs are captured with scoped forward hooks rather than
        # output_hidden_states: the 5.x capture machinery resolves
        # _CAN_RECORD_REGISTRY by str(self.__class__), which is not guaranteed
        # for this dynamically generated backbone class, and a scoped hook
        # also only keeps the layers we need.
        aux_layers = sorted({int(k) for k in (getattr(self.config, "aux_exit_layers", None) or [])})
        aux_weight = float(getattr(self.config, "aux_exit_weight", 0.0) or 0.0)
        aux_active = bool(aux_layers) and aux_weight > 0.0
        spectral_decoupling_weight = float(
            getattr(self.config, "spectral_decoupling_weight", 0.0) or 0.0
        )
        spectral_decoupling_active = spectral_decoupling_weight > 0.0
        counterfactual_gradient_weight = float(
            getattr(self.config, "counterfactual_gradient_weight", 0.0) or 0.0
        )
        counterfactual_gradient_active = counterfactual_gradient_weight > 0.0
        checkpoint_chunked_ce = os.environ.get("VLM_CHECKPOINT_CHUNKED_CE") == "1"
        if checkpoint_chunked_ce and (
            counterfactual_gradient_active or spectral_decoupling_active or aux_active
        ):
            raise ValueError(
                "VLM_CHECKPOINT_CHUNKED_CE=1 currently supports plain chunked caption CE only"
            )
        # Visual-aux loss (spec 2026-06-06): forward only passes
        # image_block_ids when the head exists, λ > 0 and we're training,
        # so its presence is the single activation signal here.
        va_objective = str(getattr(self.config, "visual_aux_objective", "none") or "none")
        va_weight = float(getattr(self.config, "visual_aux_weight", 0.0) or 0.0)
        va_layer = getattr(self.config, "visual_aux_layer", None)
        # Config-gated rather than image-gated: image-free microbatches still
        # anchor the train-only head and emit the same metric key set on every rank.
        va_active = (
            getattr(self, "visual_aux_head", None) is not None
            and va_objective != "none"
            and va_weight > 0.0
        )
        # Visual-distill loss (spec 2026-06-21): align LLM hidden at image
        # positions to a frozen vision encoder. Active when the head exists, λ>0,
        # and the raw patches were threaded in. Its layers need capture hooks too
        # (eve uses the final post-norm hidden, so its layer list is empty).
        distill_weight = float(getattr(self.config, "visual_distill_weight", 0.0) or 0.0)
        distill_head = getattr(self, "visual_distill_head", None)
        # Gate on config ONLY (head + weight), NOT on whether this microbatch
        # carries images: compute_distill_loss anchors when there are no images,
        # so the "distill" component is stashed on EVERY step regardless. This is
        # what keeps the trainer's cross-rank sorted(components) all-reduce
        # deadlock-free when one rank's microbatch is image-free (same reason the
        # grounding loss is gated on its weight, not on image presence).
        distill_active = distill_head is not None and distill_weight > 0.0
        continued_distill_weight = self._continued_distill_weight()
        continued_distill_active = (
            getattr(self, "continued_distill_projection", None) is not None
            and continued_distill_weight > 0.0
        )
        continued_distill_all_layers = continued_distill_active and bool(
            getattr(self.config, "vision_distill_continue_all_layers", False)
        )
        continued_distill_exact_readout = continued_distill_all_layers and bool(
            getattr(self.config, "vision_distill_continue_exact_readout", False)
        )
        self_retention_weight = float(
            getattr(self.config, "image_self_retention_weight", 0.0) or 0.0
        )
        self_retention_active = (
            bool(getattr(self.config, "image_self_retention", False))
            and self_retention_weight > 0.0
        )
        self_distill_active = bool(getattr(self.config, "self_distill", False))
        behavior_weight = float(getattr(self.config, "behavior_distill_weight", 0.0) or 0.0)
        behavior_active = (
            bool(getattr(self.config, "behavior_distill", False)) and behavior_weight > 0
        )
        kv_interface_weight = float(getattr(self.config, "kv_interface_weight", 0.0) or 0.0)
        kv_interface_active = (
            bool(getattr(self.config, "kv_interface_distill", False)) and kv_interface_weight > 0.0
        )
        attention_routing_weight = float(
            getattr(self.config, "attention_routing_distill_weight", 0.0) or 0.0
        )
        attention_routing_active = (
            bool(getattr(self.config, "attention_routing_distill", False))
            and attention_routing_weight > 0.0
        )
        visual_effect_weight = float(getattr(self.config, "visual_effect_weight", 0.0) or 0.0)
        visual_effect_active = (
            bool(getattr(self.config, "visual_effect_distill", False))
            and visual_effect_weight > 0.0
        )
        visual_credit_active = bool(getattr(self.config, "visual_credit_ce", False))
        language_anchor_weight = float(getattr(self.config, "language_anchor_weight", 0.0) or 0.0)
        language_anchor_active = (
            bool(getattr(self.config, "language_anchor", False)) and language_anchor_weight > 0.0
        )
        kv_interface_layers = sorted(
            {int(layer) for layer in getattr(self.config, "kv_interface_layers", [])}
        )
        distill_layers = list(distill_head.layers) if distill_active else []
        captured: dict[int, Tensor] = {}
        captured_k: dict[int, Tensor] = {}
        captured_v: dict[int, Tensor] = {}
        routing_capture = (
            AttentionRoutingCapture(list(self.model.layers)) if attention_routing_active else None
        )
        handles = []
        if aux_active:
            num_layers = len(self.model.layers)
            bad = [k for k in aux_layers if not 1 <= k <= num_layers - 1]
            if bad:
                raise ValueError(
                    f"aux_exit_layers {bad} out of range [1, {num_layers - 1}]: k is "
                    f"the 1-based decoder layer whose output feeds the exit, and "
                    f"k == {num_layers} would duplicate the main loss"
                )

        def _make_capture(k: int):
            def _capture(_mod: Any, _args: Any, out: Any) -> None:
                captured[k] = out[0] if isinstance(out, tuple) else out

            return _capture

        def _make_interface_capture(store: dict[int, Tensor], k: int):
            def _capture(_mod: Any, _args: Any, out: Any) -> None:
                if not isinstance(out, Tensor):
                    raise RuntimeError(f"K/V interface layer {k} did not produce a tensor")
                store[k] = out

            return _capture

        capture_layers = sorted(
            set(aux_layers if aux_active else [])
            | ({int(va_layer)} if (va_active and va_layer) else set())
            | set(distill_layers)
            | (set(range(1, len(self.model.layers) + 1)) if language_anchor_active else set())
            | (
                set(
                    range(
                        1,
                        len(self.model.layers) + (1 if continued_distill_exact_readout else 0),
                    )
                )
                if continued_distill_all_layers
                else set()
            )
        )
        for k in capture_layers:
            handles.append(self.model.layers[k - 1].register_forward_hook(_make_capture(k)))
        if kv_interface_active:
            num_layers = len(self.model.layers)
            bad = [layer for layer in kv_interface_layers if not 1 <= layer <= num_layers]
            if not kv_interface_layers or bad:
                raise ValueError(
                    "kv_interface_layers must be non-empty and within "
                    f"[1, {num_layers}], got {kv_interface_layers}"
                )
            for k in kv_interface_layers:
                attention = self.model.layers[k - 1].self_attn
                handles.append(
                    attention.k_norm.register_forward_hook(_make_interface_capture(captured_k, k))
                )
                handles.append(
                    attention.v_proj.register_forward_hook(_make_interface_capture(captured_v, k))
                )
        # Arm L: keep pass 1's fuse-layer rows, the input of the next encoding
        # iteration. Empty, and no hook registered, unless the loop is installed.
        recursive_kept: dict[int, Tensor] = {}
        handles.extend(recursive_encode_taps(self, recursive_kept))
        try:
            outputs = self.model_forward_with_mrope(
                mrope_positions,
                input_ids=input_ids,
                attention_mask=attention_mask,
                position_ids=position_ids,
                past_key_values=past_key_values,
                inputs_embeds=inputs_embeds,
                use_cache=use_cache,
            )
        finally:
            # Removed before backward ever runs, so gradient-checkpointing
            # recomputation (which re-executes layer __call__ during backward)
            # can never re-fire these hooks.
            for h in handles:
                h.remove()
            if routing_capture is not None:
                routing_capture.remove()
        hidden_states = outputs.last_hidden_state
        # Arm L: the encoding pass is the loop, so the model's final image rows are
        # the last iteration's. Iteration 1 is the pass just run; the rest rerun the
        # same backbone on pass 1's live state. Training draws this step's depth
        # (identically on every rank); evaluation uses the trained or swept depth.
        recursive_iterates: list[Tensor] | None = None
        recursive_change: Tensor | None = None
        if (
            getattr(self.model, "recursive_encoder", None) is not None
            and image_block_ids is not None
        ):
            recursive_iterates, recursive_change = recursive_encode_image_rows(
                self,
                mrope_positions=mrope_positions,
                inputs_embeds=inputs_embeds,
                attention_mask=attention_mask,
                position_ids=position_ids,
                image_block_ids=image_block_ids,
                first_hidden=hidden_states,
                kept=recursive_kept,
                iterations=(
                    recursive_encode_depth(self, int(self._caption_dropout_step))
                    if self.training
                    else recursive_encode_eval_depth(self)
                ),
            )
            hidden_states = recursive_iterates[-1]
        null_hidden_states = None
        if counterfactual_gradient_active:
            if self.model.vision_model is not None:
                raise ValueError(
                    "counterfactual gradient cancellation currently requires the "
                    "encoder-free raw-patch path"
                )
            if (
                inputs_embeds is None
                or image_block_ids is None
                or counterfactual_images is None
                or counterfactual_image_positions is None
            ):
                raise ValueError(
                    "counterfactual gradient cancellation requires spliced embeddings, "
                    "image block ids, raw patches, and image positions"
                )
            if isinstance(counterfactual_images, Tensor):
                gray_images: list[Tensor] | Tensor = torch.full_like(
                    counterfactual_images, 127.0 / 255.0
                )
            else:
                gray_images = [
                    torch.full_like(image, 127.0 / 255.0) for image in counterfactual_images
                ]
            # encode_raw_patches records real-image features for the independent
            # retention objective. Preserve those transient references while
            # still retaining the null connector's autograd graph.
            transient_names = (
                "_last_preconnector_features",
                "_last_preconnector_step_features",
            )
            transient = {
                name: (hasattr(self, name), getattr(self, name, None)) for name in transient_names
            }
            try:
                null_features = self.encode_raw_patches(gray_images, counterfactual_image_positions)
            finally:
                for name, (existed, value) in transient.items():
                    if existed:
                        setattr(self, name, value)
                    elif hasattr(self, name):
                        delattr(self, name)
            null_inputs_embeds = replace_image_embeddings(
                inputs_embeds, image_block_ids, null_features
            )
            null_outputs = self.model_forward_with_mrope(
                mrope_positions,
                inputs_embeds=null_inputs_embeds,
                attention_mask=attention_mask,
                position_ids=position_ids,
                past_key_values=None,
                use_cache=False,
            )
            null_hidden_states = null_outputs.last_hidden_state
            if null_hidden_states.shape != hidden_states.shape:
                raise RuntimeError(
                    "counterfactual branch changed hidden-state geometry: "
                    f"real={tuple(hidden_states.shape)}, "
                    f"null={tuple(null_hidden_states.shape)}"
                )
        # ForCausalLMLoss's shift: pad labels right with ignore_index, drop
        # the first -> target[i] = labels[i+1], last target ignored. Honor the
        # configurable ignore_index (the splice fills ignored/media labels with
        # self.config.ignore_index, so the loss MUST drop the same value or a
        # non-default ignore_index silently trains on padded/media positions).
        ignore_index = int(getattr(self.config, "ignore_index", -100))
        shift_targets = nn.functional.pad(labels, (0, 1), value=ignore_index)[..., 1:]
        flat_hidden = hidden_states.reshape(-1, hidden_states.shape[-1])
        flat_targets = shift_targets.reshape(-1).to(flat_hidden.device)
        valid = flat_targets != ignore_index
        if counterfactual_gradient_active:
            if null_hidden_states is None or image_block_ids is None:
                raise RuntimeError("counterfactual branch was not constructed")
            null_hidden_valid = null_hidden_states.reshape(-1, null_hidden_states.shape[-1])[valid]
            image_bearing_valid = (
                image_block_ids.ge(0)
                .any(dim=1, keepdim=True)
                .expand_as(shift_targets)
                .reshape(-1)[valid]
            )
        else:
            null_hidden_valid = None
            image_bearing_valid = None
        n_valid = int(valid.sum())
        components: dict[str, Tensor] = {}
        zero = torch.zeros((), dtype=torch.float32, device=flat_hidden.device)
        total = zero
        aux_sum = zero
        logit_l2_sum = zero
        if visual_credit_active:
            if n_valid == 0:
                raise ValueError("visual-credit CE received no supervised caption tokens")
            loss, credit_components = self.compute_visual_credit_ce_loss(
                student_hidden=hidden_states,
                student_labels=labels,
                image_block_ids=image_block_ids,
                teacher_input_ids=visual_credit_teacher_input_ids,
                teacher_attention_mask=visual_credit_teacher_attention_mask,
                teacher_position_ids=visual_credit_teacher_position_ids,
                teacher_labels=visual_credit_teacher_labels,
                teacher_images=visual_credit_teacher_images,
                teacher_image_positions=visual_credit_teacher_image_positions,
            )
            components.update(credit_components)
        elif self_distill_active and not bool(
            getattr(self.config, "self_distill_single_pass_ce", True)
        ):
            # The two-pass objective: the single pass has no caption CE of its own
            # and trains only through the image rows its second pass reads, so no
            # vocabulary projection runs here (compute_self_distill_loss adds the loss).
            loss = zero
        elif n_valid == 0:
            # Degenerate batch with every target ignored (the reference path
            # would produce NaN): emit an exact-zero loss that still touches
            # lm_head so all trainable params keep grads under deepspeed.
            local_ce_sum = self.lm_head(flat_hidden[:1]).float().sum() * 0.0
            loss, _ = distributed_counted_mean(local_ce_sum, 0)
            if va_active:
                components["caption_ce_sum"] = zero
                components["caption_valid_tokens"] = zero
                components["caption_finite"] = zero + 1.0
            if aux_active:
                # Join each exit's counted all-reduce below with a zero count.
                for _ in aux_layers:
                    distributed_counted_mean(local_ce_sum, 0)
                # Keep the log-time component stash rank-symmetric even on
                # all-ignored batches (VLMTrainer.log all-reduces it).
                components["ce_final"] = zero
                components["ce_aux"] = zero
        else:
            hidden_valid = flat_hidden[valid]
            targets_valid = flat_targets[valid]
            total = torch.zeros((), dtype=torch.float32, device=flat_hidden.device)
            # Training-throughput route (trainer.fused_linear_ce_chunk_size):
            # one fused pass per chunk forms the CE and its gradients, with no
            # retained logits and no backward recomputation.
            fused_ce_chunk = int(getattr(self.config, "fused_linear_ce_chunk_size", 0) or 0)
            fused_ce = (
                fused_ce_chunk > 0
                and null_hidden_valid is None
                and not spectral_decoupling_active
                and getattr(self.lm_head, "bias", None) is None
            )
            null_chunks = (
                null_hidden_valid.split(chunk_size)
                if null_hidden_valid is not None
                else [None] * len(hidden_valid.split(chunk_size))
            )
            image_bearing_chunks = (
                image_bearing_valid.split(chunk_size)
                if image_bearing_valid is not None
                else [None] * len(hidden_valid.split(chunk_size))
            )
            chunks = zip(
                hidden_valid.split(chunk_size),
                targets_valid.split(chunk_size),
                null_chunks,
                image_bearing_chunks,
                strict=True,
            )
            if fused_ce:
                total = chunked_linear_cross_entropy_sum(
                    hidden_valid, self.lm_head.weight, targets_valid, fused_ce_chunk
                )
                chunks = iter(())
            for hidden_chunk, target_chunk, null_chunk, image_bearing_chunk in chunks:
                if checkpoint_chunked_ce:
                    # Checkpoint the vocabulary projection together with CE so
                    # autograd retains only each hidden/target chunk, not one
                    # full-vocabulary softmax state per chunk until backward.
                    # This is objective-identical recomputation for long packed
                    # batches; the environment gate keeps existing runs exact.
                    total = total + activation_checkpoint(
                        lambda hidden, target: nn.functional.cross_entropy(
                            self.lm_head(hidden).float(), target, reduction="sum"
                        ),
                        hidden_chunk,
                        target_chunk,
                        use_reentrant=False,
                    )
                    continue
                real_chunk_logits = self.lm_head(hidden_chunk).float()
                if null_chunk is not None and image_bearing_chunk is not None:
                    null_chunk_logits = self.lm_head(null_chunk).float()
                    chunk_logits = counterfactual_gradient_logits(
                        real_chunk_logits,
                        null_chunk_logits,
                        image_bearing_chunk,
                        counterfactual_gradient_weight,
                    )
                else:
                    chunk_logits = real_chunk_logits
                total = total + nn.functional.cross_entropy(
                    chunk_logits, target_chunk, reduction="sum"
                )
                if spectral_decoupling_active:
                    # Match the authors' released SD convention: raw (not
                    # centered) pre-softmax logits, mean over output elements.
                    # The norm reduction avoids materializing another
                    # token-by-vocabulary tensor beside chunk_logits.
                    logit_l2_sum = (
                        logit_l2_sum
                        + (
                            torch.linalg.vector_norm(real_chunk_logits, dim=-1).square()
                            / real_chunk_logits.shape[-1]
                        ).sum()
                    )
            # DDP averages gradients across ranks. Scale the local
            # differentiable sum by world_size/global_count so the resulting
            # gradient equals one concatenated global-token CE mean.
            loss, _ = distributed_counted_mean(total, n_valid)
            if va_active:
                components["caption_ce_sum"] = total.detach()
                components["caption_valid_tokens"] = torch.tensor(
                    float(n_valid), device=flat_hidden.device
                )
            if aux_active:
                detach = bool(getattr(self.config, "aux_exit_detach", False))
                final_norm = self.model.norm
                if detach and not hasattr(final_norm, "variance_epsilon"):
                    raise ValueError(
                        "aux_exit_detach=True needs an RMSNorm-style final norm "
                        f"with .variance_epsilon (got {type(final_norm).__name__})"
                    )
                head_weight = self.lm_head.weight.detach() if detach else self.lm_head.weight
                aux_sum = torch.zeros((), dtype=torch.float32, device=flat_hidden.device)
                for k in aux_layers:
                    h_k = captured.get(k)
                    if h_k is None:
                        raise RuntimeError(f"aux exit layer {k}: forward hook captured nothing")
                    if torch.is_grad_enabled() and not h_k.requires_grad:
                        raise RuntimeError(
                            f"aux exit layer {k}: captured hidden states are not "
                            "graph-connected (reentrant gradient checkpointing?) — "
                            "the aux loss would silently train nothing"
                        )
                    h_k_valid = h_k.reshape(-1, h_k.shape[-1])[valid]
                    # Same recipe as LayerSkip's forward_early: shared final
                    # norm, then the shared lm_head (h_final is already normed
                    # inside the backbone; raw layer outputs are not).
                    if detach:
                        normed = _rms_norm(
                            h_k_valid, final_norm.weight.detach(), final_norm.variance_epsilon
                        )
                    else:
                        normed = final_norm(h_k_valid)
                    total_k = torch.zeros((), dtype=torch.float32, device=flat_hidden.device)
                    for hidden_chunk, target_chunk in zip(
                        normed.split(chunk_size), targets_valid.split(chunk_size), strict=True
                    ):
                        chunk_logits = nn.functional.linear(hidden_chunk, head_weight).float()
                        total_k = total_k + nn.functional.cross_entropy(
                            chunk_logits, target_chunk, reduction="sum"
                        )
                    # DDP-global token mean, like the final CE (audit 3, 3.11).
                    aux_k, _ = distributed_counted_mean(total_k, n_valid)
                    aux_sum = aux_sum + aux_k
                # ce_aux = unweighted sum of per-exit mean CEs (λ-independent);
                # VLMTrainer.log all-reduces and emits both components.
                components["ce_final"] = loss.detach()
                components["ce_aux"] = aux_sum.detach()
                loss = loss + aux_weight * aux_sum

        if va_active:
            # Replace the rank-local caption mean with a true DDP-global valid-
            # token mean. DDP later averages gradients, hence world/global_count.
            local_ce_sum = loss if n_valid == 0 else total
            loss, _ = distributed_counted_mean(local_ce_sum, n_valid)
            components["caption_finite"] = torch.isfinite(loss.detach()).float()
            if aux_active and n_valid > 0:
                loss = loss + aux_weight * aux_sum

        if spectral_decoupling_active:
            logit_l2, _ = distributed_counted_mean(logit_l2_sum, n_valid)
            loss = loss + spectral_decoupling_weight * logit_l2
            components["caption_logit_l2_sum"] = logit_l2_sum.detach()
            components["caption_valid_tokens"] = torch.tensor(
                float(n_valid), device=flat_hidden.device
            )

        if attention_routing_active:
            # Interface-only experiments must be able to establish the teacher
            # condition without caption CE pulling the same tiny adapter toward
            # a different optimum. The default of one preserves all prior runs.
            loss = loss * float(getattr(self.config, "attention_routing_caption_ce_weight", 1.0))

        if va_active:
            # Visual-aux loss. Patch objectives predict the NEXT patch of each
            # image block; read_nce makes the first caption-text query identify
            # its own pooled image state among local in-batch images.
            # aim_pixel: z-scored pixel MSE (mean over patch dims — sum would
            # silently re-weight CE:visual whenever patch geometry changes).
            # nepa: bidirectional L2-norm negative cosine vs the DETACHED
            # connector embedding (SimSiam stop-grad collapse guard).
            h_for_va = hidden_states
            if va_layer:
                h_k = captured.get(int(va_layer))
                if h_k is None:
                    raise RuntimeError(
                        f"visual_aux_layer {va_layer}: forward hook captured nothing"
                    )
                if torch.is_grad_enabled() and not h_k.requires_grad:
                    raise RuntimeError(
                        f"visual_aux_layer {va_layer}: captured hidden states are "
                        "not graph-connected — the visual aux loss would silently "
                        "train nothing"
                    )
                # Raw layer outputs are unnormed; decode through the shared
                # final norm exactly like the aux-exit branch above.
                h_for_va = self.model.norm(h_k)
            if va_objective == "read_nce":
                va_loss, va_comps = compute_text_image_read_nce(
                    self.visual_aux_head,
                    h_for_va,
                    shift_targets,
                    image_block_ids,
                    float(getattr(self.config, "visual_aux_temperature", 0.07)),
                    ignore_index,
                )
                loss = loss + va_weight * va_loss
                components["visual_loss_sum"] = va_comps["loss_sum"]
                components["visual_loss_weighted_sum"] = va_weight * va_comps["loss_sum"]
                components["visual_valid_pairs"] = va_comps["valid_pairs"]
                components["visual_finite"] = va_comps["finite"]
                components["read_nce_top1_sum"] = va_comps["top1_sum"]
                components["read_nce_positive_cosine_sum"] = va_comps["positive_cosine_sum"]
            observation_kind = str(getattr(self.config, "visual_aux_observation", "native"))
            if va_objective == "read_nce":
                targets_src = None
            elif va_objective in ("next_nce", "nextlat"):
                targets_src = prepare_visual_aux_observations(
                    self,
                    observation_kind,
                    image_features,
                    images,
                    visual_aux_positions,
                    flat_hidden.device,
                    hidden_states.dtype,
                )
            else:
                targets_src = images if va_objective == "aim_pixel" else image_features
            num_rows = [int(t.shape[0]) for t in (targets_src or [])]
            flat_pos = flat_hidden.new_zeros((0,), dtype=torch.long)
            segments: list[tuple[int, int]] = []
            if va_objective in ("next_nce", "nextlat"):
                blocks = (
                    build_visual_next_blocks(image_block_ids.to(flat_hidden.device), num_rows)
                    if image_block_ids is not None
                    else []
                )
                va_loss, va_comps = compute_visual_next_loss(
                    self.visual_aux_head,
                    va_objective,
                    h_for_va.reshape(-1, h_for_va.shape[-1]),
                    targets_src or [],
                    blocks,
                    float(getattr(self.config, "visual_aux_temperature", 0.07)),
                    bool(getattr(self.config, "visual_aux_nextlat_delta", False)),
                    bool(getattr(self.config, "visual_aux_nextlat_stop_current", False)),
                )
                loss = loss + va_weight * va_loss
                components["visual_loss_sum"] = va_comps["loss_sum"]
                components["visual_loss_weighted_sum"] = va_weight * va_comps["loss_sum"]
                components["visual_valid_pairs"] = va_comps["valid_pairs"]
                components["visual_finite"] = va_comps["finite"]
                prefix = "nce" if va_objective == "next_nce" else "nextlat"
                wanted = (
                    ("top1", "top5", "entropy", "margin")
                    if va_objective == "next_nce"
                    else (
                        "state_delta",
                        "prediction_error",
                        "pred_target_cosine",
                        "pred_delta",
                        "delta_ratio",
                        "true_relative_delta",
                        "pred_relative_delta",
                        "normalized_target_rms",
                        "negative_cosine",
                        "cosine_margin",
                    )
                )
                for key in wanted:
                    components[f"{prefix}_{key}_sum"] = va_comps[f"{key}_sum"]
                if va_objective == "nextlat":
                    components["nextlat_smoothl1_sum"] = va_comps["regression_loss_sum"]
                    components["nextlat_margin_pairs"] = va_comps["margin_pairs"]
                for key in ("target_norm", "target_std", "pred_norm", "pred_std"):
                    components[f"visual_{key}_sum"] = va_comps[f"{key}_sum"]
                # The new family is complete here; do not also run legacy NEPA/AIM.
                targets_src = None
            if va_objective not in ("next_nce", "nextlat", "read_nce"):
                if image_block_ids is None:
                    pass
                else:
                    flat_pos, segments = build_visual_aux_pairs(
                        image_block_ids.to(flat_hidden.device), num_rows
                    )
            if va_objective not in ("next_nce", "nextlat", "read_nce") and not segments:
                # No prediction pairs in this microbatch (text-only / 1-patch
                # images): exact-zero anchor keeps the head's params in the
                # graph every step (deepspeed pattern, same as the n_valid==0
                # lm_head anchor above).
                va_anchor = self.visual_aux_head(flat_hidden[:1]).float().sum() * 0.0
                loss = loss + distributed_counted_mean(va_anchor, 0)[0]
                components["visual_aux"] = zero
                if va_objective == "nepa":
                    components["visual_aux_cos"] = zero
                    components["visual_aux_tgt_std"] = zero
            elif va_objective not in ("next_nce", "nextlat", "read_nce"):
                flat_va_hidden = h_for_va.reshape(-1, h_for_va.shape[-1])
                preds_in = flat_va_hidden[flat_pos]
                targets = prepare_visual_aux_targets(va_objective, targets_src, segments).to(
                    preds_in.device
                )
                n_pairs = preds_in.shape[0]
                va_total = torch.zeros((), dtype=torch.float32, device=flat_hidden.device)
                cos_total = torch.zeros((), dtype=torch.float32, device=flat_hidden.device)
                for pred_chunk, target_chunk in zip(
                    preds_in.split(chunk_size), targets.split(chunk_size), strict=True
                ):
                    pred = self.visual_aux_head(pred_chunk).float()
                    if va_objective == "aim_pixel":
                        va_total = va_total + (pred - target_chunk).pow(2).mean(dim=-1).sum()
                    else:
                        pred = nn.functional.normalize(pred, dim=-1)
                        cos = (pred * target_chunk).sum(dim=-1)
                        cos_total = cos_total + cos.sum()
                        va_total = va_total - cos.sum()
                va_loss, _ = distributed_counted_mean(va_total, n_pairs)
                loss = loss + va_weight * va_loss
                # Unweighted (λ-independent) component + nepa collapse alarms:
                # cos → 1 with tgt_std → 0 is the collapse signature.
                components["visual_aux"] = va_loss.detach()
                if va_objective == "nepa":
                    components["visual_aux_cos"] = (cos_total / n_pairs).detach()
                    components["visual_aux_tgt_std"] = targets.std(dim=0).mean().detach()

        # Image-grounding margin loss (spec 2026-06-18): the gold answer must be
        # more likely WITH the real image than with a blanked image. Re-run the
        # backbone once with the image-position embeddings zeroed (no_grad null),
        # then a per-answer-token hinge relu(margin + logp_blank - logp_real)
        # pulls logp_real up — directly optimizing the R0 (intact - swap) signal
        # the FDI probe measures, pushing the model out of the language-prior
        # basin. Only the negative pass is detached, so no gradient teaches the
        # blank path to be worse; we only reward USING the image. Fires only when
        # the microbatch carries image tokens (text-only -> graph-symmetric zero).
        g_weight = float(getattr(self.config, "grounding_weight", 0.0) or 0.0)
        pairwise_grounding = bool(getattr(self.config, "grounding_pairwise_softplus", False))
        if g_weight > 0.0 and pairwise_grounding:
            if (
                self.model.vision_model is not None
                or inputs_embeds is None
                or image_block_ids is None
            ):
                raise ValueError("pairwise grounding requires native spliced image captions")
            if distill_images is None or distill_positions is None:
                raise ValueError("pairwise grounding requires raw images and XY positions")
            raw_images = (
                list(distill_images) if isinstance(distill_images, Tensor) else distill_images
            )
            raw_positions = (
                list(distill_positions)
                if isinstance(distill_positions, Tensor)
                else distill_positions
            )
            if len(raw_images) != labels.shape[0] or any(
                row[row.ge(0)].unique().numel() != 1 for row in image_block_ids
            ):
                raise ValueError("pairwise grounding requires exactly one image per caption row")
            shuffled = shape_matched_cyclic_raw_patches(raw_images, raw_positions)
            transient_names = ("_last_preconnector_features", "_last_preconnector_step_features")
            transient = {
                name: (hasattr(self, name), getattr(self, name, None)) for name in transient_names
            }
            try:
                negative_features = self.encode_raw_patches(shuffled, raw_positions)
            finally:
                for name, (existed, value) in transient.items():
                    if existed:
                        setattr(self, name, value)
                    elif hasattr(self, name):
                        delattr(self, name)
            negative_embeds = replace_image_embeddings(
                inputs_embeds, image_block_ids, negative_features
            )
            negative_hidden = self.model_forward_with_mrope(
                mrope_positions,
                inputs_embeds=negative_embeds,
                attention_mask=attention_mask,
                position_ids=position_ids,
                use_cache=False,
            ).last_hidden_state
            real_scores = caption_pairwise_scores(
                hidden_states, labels, self.lm_head, chunk_size, ignore_index
            )
            negative_scores = caption_pairwise_scores(
                negative_hidden, labels, self.lm_head, chunk_size, ignore_index
            )
            pair_losses = caption_pairwise_softplus(real_scores, negative_scores)
            pair_loss, _ = distributed_counted_mean(pair_losses.sum(), pair_losses.numel())
            loss = loss + g_weight * pair_loss
            components["pair_valid_samples"] = pair_losses.new_tensor(pair_losses.numel())
            components["pair_loss_sum"] = pair_losses.detach().sum()
            components["pair_real_nll_sum"] = -real_scores.detach().sum()
            components["pair_negative_nll_sum"] = -negative_scores.detach().sum()
            components["pair_gap_sum"] = (real_scores - negative_scores).detach().sum()
            components["pair_correct_fraction_sum"] = (
                (real_scores > negative_scores).float().sum().detach()
            )
        elif g_weight > 0.0:
            # image_block_ids is None when the microbatch carried NO image at all
            # (prepare_inputs_labels early return, independent of
            # with_image_block_ids). The "grounding" component MUST be stashed on
            # every training step regardless: vlm_trainer.log all-reduces
            # sorted(components), and a key missing on one rank (e.g. an all-text
            # microbatch) while present on another deadlocks the collective.
            img_pos = (
                (image_block_ids.to(flat_hidden.device) >= 0)
                if image_block_ids is not None
                else None
            )
            g_valid = None
            if img_pos is not None and inputs_embeds is not None:
                B, T = img_pos.shape
                has_img_row = img_pos.any(dim=1)  # [B]
                row_of_pos = torch.arange(B * T, device=flat_hidden.device) // T
                g_valid = valid & has_img_row[row_of_pos]  # answer tokens of image rows
            if g_valid is None or n_valid == 0 or not bool(g_valid.any()):
                # No image-bearing answer token (no-image microbatch, all targets
                # ignored, or no image rows): anchor on lm_head so the path is
                # graph-symmetric across ranks (deepspeed uneven-participation)
                # and the component key is present every step.
                g_anchor = self.lm_head(flat_hidden[:1]).float().sum() * 0.0
                loss = loss + distributed_counted_mean(g_anchor, 0)[0]
                components["grounding"] = zero
            else:
                margin = float(getattr(self.config, "grounding_margin", 1.0) or 1.0)
                tgt_g = flat_targets[g_valid]
                # Build the counterfactual sequence. Phase-6 shuffle replaces
                # each image block with another row's equal-geometry block; the
                # legacy blank control zeroes image embeddings. Both negatives
                # are detached and use the exact same shared reader/mask.
                corruption = str(getattr(self.config, "grounding_corruption", "blank"))
                negative_embeds = inputs_embeds.detach().clone()
                if corruption == "shuffle":
                    image_rows = [
                        img_pos[row].nonzero(as_tuple=True)[0] for row in range(len(img_pos))
                    ]
                    active = [row for row, pos in enumerate(image_rows) if pos.numel() > 0]
                    if len(active) < 2:
                        raise ValueError(
                            "grounding corruption='shuffle' needs at least two image-bearing "
                            "examples in each microbatch"
                        )
                    counts = {int(image_rows[row].numel()) for row in active}
                    if len(counts) != 1:
                        raise ValueError(
                            "grounding corruption='shuffle' needs equal image-token geometry; "
                            f"got per-row counts {sorted(counts)}"
                        )
                    donors = active[1:] + active[:1]
                    source = inputs_embeds.detach().clone()
                    for row, donor in zip(active, donors, strict=True):
                        negative_embeds[row, image_rows[row]] = source[donor, image_rows[donor]]
                elif corruption == "blank":
                    negative_embeds[img_pos] = 0.0
                else:
                    raise ValueError(
                        f"grounding corruption must be blank|shuffle, got {corruption!r}"
                    )
                with torch.no_grad():
                    negative_out = self.model_forward_with_mrope(
                        mrope_positions,
                        attention_mask=attention_mask,
                        position_ids=position_ids,
                        inputs_embeds=negative_embeds,
                        use_cache=False,
                    )
                    flat_negative = negative_out.last_hidden_state.reshape(
                        -1, hidden_states.shape[-1]
                    )[g_valid]
                    lp_negative = torch.cat(
                        [
                            self.lm_head(hb)
                            .float()
                            .log_softmax(-1)
                            .gather(1, tc[:, None])
                            .squeeze(1)
                            for hb, tc in zip(
                                flat_negative.split(chunk_size),
                                tgt_g.split(chunk_size),
                                strict=True,
                            )
                        ]
                    )
                # Real (graph-connected) gold-token logp at the same positions.
                hidden_g = flat_hidden[g_valid]
                n_g = int(g_valid.sum())
                g_total = torch.zeros((), dtype=torch.float32, device=flat_hidden.device)
                real_logps: list[Tensor] = []
                for hr, tc in zip(
                    hidden_g.split(chunk_size),
                    tgt_g.split(chunk_size),
                    strict=True,
                ):
                    lp_real = (
                        self.lm_head(hr).float().log_softmax(-1).gather(1, tc[:, None]).squeeze(1)
                    )
                    real_logps.append(lp_real)
                lp_real_all = torch.cat(real_logps)
                if corruption == "shuffle":
                    # One token-normalized caption NLL hinge, exactly:
                    # max(0, m + NLL_true - NLL_shuffled).
                    # One hinge per microbatch, averaged over the ranks that have one.
                    hinge = torch.clamp(margin + lp_negative.mean() - lp_real_all.mean(), min=0.0)
                    g_loss, _ = distributed_counted_mean(hinge, 1)
                else:
                    g_total = torch.clamp(margin + lp_negative - lp_real_all, min=0.0).sum()
                    g_loss, _ = distributed_counted_mean(g_total, n_g)
                loss = loss + g_weight * g_loss
                components["grounding"] = g_loss.detach()

        if language_anchor_active:
            # Prealignment is intentionally separable from ordinary caption CE:
            # first prove that the visual states entered frozen Qwen's residual
            # basis, then test whether caption continuation can exploit it.
            caption_ce_weight = float(
                getattr(self.config, "language_anchor_caption_ce_weight", 0.0) or 0.0
            )
            loss = caption_ce_weight * loss
            anchor_loss, anchor_components = self.compute_language_anchor_loss(
                captured=captured,
                final_hidden=hidden_states,
                image_block_ids=image_block_ids,
                labels=labels,
            )
            loss = loss + language_anchor_weight * anchor_loss
            components.update(anchor_components)

        # Visual-distill loss (spec 2026-06-21): align LLM hidden at image
        # positions to the frozen teacher's per-patch features. Returns a
        # rank-symmetric component set every step (anchor on no-image batches).
        if distill_active:
            if distill_head.method == "breen":
                d_loss, d_comps = self.compute_breen_distill_loss(
                    final_hidden=hidden_states,
                    query_block_ids=query_block_ids,
                    distill_images=distill_images,
                    distill_positions=distill_positions,
                    image_block_ids=image_block_ids,
                )
            else:
                d_loss, d_comps = self.compute_distill_loss(
                    captured=captured,
                    final_hidden=hidden_states,
                    image_block_ids=image_block_ids,
                    distill_images=distill_images,
                    distill_positions=distill_positions,
                    distill_features=(
                        getattr(self, "_last_preconnector_features", None)
                        if distill_head.method in ("preinterface", "preinterface_blocks")
                        else image_features
                    ),
                )
            loss = loss + distill_weight * d_loss
            components.update(d_comps)

        if continued_distill_active:
            retention_loss, retention_components = self.compute_continued_distill_loss(
                captured=captured,
                final_hidden=hidden_states,
                image_block_ids=image_block_ids,
                distill_images=distill_images,
                distill_positions=distill_positions,
            )
            loss = loss + continued_distill_weight * retention_loss
            components.update(retention_components)

        if self_retention_active:
            self_retention_loss, self_retention_components = compute_image_self_retention_loss(
                self,
                final_hidden=hidden_states,
                image_block_ids=image_block_ids,
                images=distill_images,
                positions=distill_positions,
            )
            loss = loss + self_retention_weight * self_retention_loss
            components.update(self_retention_components)

        if self_distill_active:
            self_distill_loss, self_distill_components = compute_self_distill_loss(
                self,
                inputs_embeds=inputs_embeds,
                attention_mask=attention_mask,
                position_ids=position_ids,
                single_hidden=hidden_states,
                image_block_ids=image_block_ids,
                valid=valid,
                targets=flat_targets[valid],
                single_ce_sum=total,
                chunk_size=chunk_size,
                iterates=recursive_iterates,
                state_change=recursive_change,
            )
            loss = loss + self_distill_loss
            components.update(self_distill_components)

        image_router = getattr(self.model, "image_depth_router", None)
        if image_router is not None:
            route_mean, route_components = image_router.penalty(
                getattr(self.config, "image_depth_router_penalty_layer_weights", None)
            )
            route_weight = image_router_penalty_weight(self.config, int(self._caption_dropout_step))
            loss = loss + route_weight * route_mean
            components.update(route_components)
            components["route_penalty_weight"] = torch.tensor(
                route_weight, device=flat_hidden.device
            )

        if kv_interface_active:
            interface_loss, interface_components = self.compute_kv_interface_distill_loss(
                captured_k=captured_k,
                captured_v=captured_v,
                image_block_ids=image_block_ids,
                teacher_input_ids=kv_teacher_input_ids,
                teacher_attention_mask=kv_teacher_attention_mask,
                teacher_position_ids=kv_teacher_position_ids,
                teacher_labels=kv_teacher_labels,
                teacher_images=kv_teacher_images,
                teacher_image_positions=kv_teacher_image_positions,
            )
            loss = loss + kv_interface_weight * interface_loss
            components.update(interface_components)

        if attention_routing_active:
            if routing_capture is None:
                raise RuntimeError("attention-routing capture was not installed")
            routing_loss, routing_components = self.compute_attention_routing_distill_loss(
                student_captures=routing_capture.layers,
                student_final_hidden=hidden_states,
                student_inputs_embeds=inputs_embeds,
                student_attention_mask=attention_mask,
                student_position_ids=position_ids,
                student_mrope_positions=mrope_positions,
                image_block_ids=image_block_ids,
                labels=labels,
                teacher_input_ids=routing_teacher_input_ids,
                teacher_attention_mask=routing_teacher_attention_mask,
                teacher_position_ids=routing_teacher_position_ids,
                teacher_labels=routing_teacher_labels,
                teacher_images=routing_teacher_images,
                teacher_image_positions=routing_teacher_image_positions,
            )
            loss = loss + attention_routing_weight * routing_loss
            components.update(routing_components)

        if visual_effect_active:
            effect_loss, effect_components = self.compute_visual_effect_distill_loss(
                student_real_hidden=hidden_states,
                student_inputs_embeds=inputs_embeds,
                student_attention_mask=attention_mask,
                student_position_ids=position_ids,
                student_mrope_positions=mrope_positions,
                student_labels=labels,
                image_block_ids=image_block_ids,
                teacher_input_ids=visual_effect_teacher_input_ids,
                teacher_attention_mask=visual_effect_teacher_attention_mask,
                teacher_position_ids=visual_effect_teacher_position_ids,
                teacher_labels=visual_effect_teacher_labels,
                teacher_images=visual_effect_teacher_images,
                teacher_image_positions=visual_effect_teacher_image_positions,
            )
            loss = loss + visual_effect_weight * effect_loss
            components.update(effect_components)

        if final_token_inputs is not None:
            from .final_token_distill import compute_final_token_distill

            token_loss, token_components = compute_final_token_distill(
                self, hidden_states, labels, image_block_ids, final_token_inputs
            )
            loss = loss + float(self.config.final_token_distill_weight) * token_loss
            components.update(token_components)

        if behavior_active:
            # Diagnostic behavior is the sole objective; retain a connected CE graph.
            loss = loss * 0.0
            anchor = flat_hidden[:1].sum().float() * 0.0
            b_sum, b_count = anchor, 0
            b_cos = zero
            b_tokens = zero
            if image_block_ids is None or behavior_inputs_embeds is None:
                pass
            else:
                rows, donors, masks = cyclic_image_donors(image_block_ids.to(flat_hidden.device))
                if len(rows) >= 2:
                    teacher_rows = prepare_visual_aux_observations(
                        self,
                        "clip",
                        None,
                        images,
                        visual_aux_positions,
                        flat_hidden.device,
                        torch.float32,
                    )
                    block_indices = [
                        int(image_block_ids[r, m][0]) for r, m in zip(rows, masks, strict=True)
                    ]
                    if not teacher_rows or max(block_indices) >= len(teacher_rows):
                        raise ValueError("behavior teacher rows do not align with image block ids")
                    true_teacher = [
                        teacher_rows[i][: int(mask.sum())]
                        for i, mask in zip(block_indices, masks, strict=True)
                    ]
                    teacher_at = {row: t for row, t in zip(rows, true_teacher, strict=True)}
                    rows, donors, masks = distinct_visual_donors(rows, masks, teacher_at)
                    donor_at = {row: donor for row, donor in zip(rows, donors, strict=True)}
                    mask_at = {row: mask for row, mask in zip(rows, masks, strict=True)}
                    student_shuffle = behavior_inputs_embeds.detach().clone()
                    teacher_true = behavior_inputs_embeds.detach().clone()
                    teacher_shuffle = behavior_inputs_embeds.detach().clone()
                    for row in rows:
                        donor = donor_at[row]
                        student_shuffle[row, mask_at[row]] = behavior_inputs_embeds[
                            donor, mask_at[donor]
                        ].detach()
                        teacher_true[row, mask_at[row]] = teacher_at[row].to(teacher_true)
                        teacher_shuffle[row, mask_at[row]] = teacher_at[donor].to(teacher_shuffle)
                    with torch.no_grad():
                        self._set_visual_source(student_shuffle)
                        hs = self.model_forward_with_mrope(
                            mrope_positions,
                            inputs_embeds=student_shuffle,
                            attention_mask=attention_mask,
                            position_ids=position_ids,
                            use_cache=False,
                        ).last_hidden_state
                        # The teacher is the immutable checkpoint-250 CLIP
                        # system, not the student's routed visual adapters. The
                        # adapters share this reader instance, so explicitly
                        # disable their image route for both teacher calls and
                        # restore it for gradient-checkpoint recomputation of
                        # the graph-connected student true-image pass.
                        routed = getattr(self.model, "_visual_routed_modules", [])
                        routed_masks = [getattr(module, "_visual_mask", None) for module in routed]
                        try:
                            for module in routed:
                                module._visual_mask = None
                            ht = self.model_forward_with_mrope(
                                mrope_positions,
                                inputs_embeds=teacher_true,
                                attention_mask=attention_mask,
                                position_ids=position_ids,
                                use_cache=False,
                            ).last_hidden_state
                            hts = self.model_forward_with_mrope(
                                mrope_positions,
                                inputs_embeds=teacher_shuffle,
                                attention_mask=attention_mask,
                                position_ids=position_ids,
                                use_cache=False,
                            ).last_hidden_state
                        finally:
                            for module, module_mask in zip(routed, routed_masks, strict=True):
                                module._visual_mask = module_mask
                            self._set_visual_source(behavior_inputs_embeds)
                    supervised = shift_targets.ne(ignore_index).to(hidden_states.device)
                    row_mask = torch.zeros_like(supervised)
                    row_mask[rows] = supervised[rows]
                    ds = (hidden_states - hs.detach())[row_mask]
                    dt = (ht - hts).detach()[row_mask]
                    if ds.numel():
                        gram_box = getattr(self, "_behavior_logit_gram", None)
                        if not gram_box or gram_box[0].device != ds.device:
                            # Plain list: deliberately off-module/non-persistent and
                            # built only after pretrained weights have loaded.
                            gram_box = [centered_logit_gram(self.lm_head.weight).to(ds.device)]
                            self._behavior_logit_gram = gram_box
                        gram = gram_box[0]
                        dsf, dtf = ds.float(), dt.float()
                        num = ((dsf @ gram) * dtf).sum(-1)
                        aa = ((dsf @ gram) * dsf).sum(-1).clamp_min(0)
                        bb = ((dtf @ gram) * dtf).sum(-1).clamp_min(0)
                        eps = float(getattr(self.config, "behavior_distill_eps", 1e-6))
                        cos = num / (aa * bb).clamp_min(eps * eps).sqrt()
                        b_sum, b_count = (1.0 - cos).sum(), int(cos.numel())
                        b_cos = cos.mean().detach()
                        b_tokens = torch.tensor(float(ds.shape[0]), device=ds.device)
            # DDP-global token mean on every rank, including empty ones (audit 3, 3.11).
            b_loss, _ = distributed_counted_mean(b_sum, b_count)
            loss = loss + behavior_weight * b_loss
            components["behavior_distill"] = b_loss.detach()
            components["behavior_cos"] = b_cos
            components["behavior_tokens"] = b_tokens

        if components:
            self._last_ce_components = components
        return CausalLMOutputWithPast(
            loss=loss,
            logits=None,
            past_key_values=outputs.past_key_values,
        )

    def compute_language_anchor_loss(
        self: Any,
        captured: dict[int, Tensor],
        final_hidden: Tensor,
        image_block_ids: LongTensor | None,
        labels: LongTensor,
    ) -> tuple[Tensor, dict[str, Tensor]]:
        """Align every image-layer boundary to the same-depth frozen-Qwen text basis."""
        student_depth = len(self.model.layers)
        missing = [layer for layer in range(1, student_depth + 1) if layer not in captured]
        if missing:
            raise RuntimeError(f"language-anchor hooks missed student layers: {missing}")
        anchor = sum(
            captured[layer].reshape(-1)[:1].float().sum() * 0.0
            for layer in range(1, student_depth + 1)
        )
        zero = anchor.detach()

        def _empty_components() -> dict[str, Tensor]:
            values: dict[str, Tensor] = {
                "language_anchor": zero,
                "language_anchor_positive_cosine": zero,
                "language_anchor_negative_cosine": zero,
                "language_anchor_margin": zero,
                "language_anchor_retrieval_accuracy": zero,
                "language_anchor_valid_images": zero,
                "language_anchor_finite": zero + 1.0,
            }
            for layer in range(1, student_depth + 1):
                values[f"language_anchor_l{layer}_positive_cosine"] = zero
                values[f"language_anchor_l{layer}_negative_cosine"] = zero
                values[f"language_anchor_l{layer}_margin"] = zero
                values[f"language_anchor_l{layer}_retrieval_accuracy"] = zero
            return values

        components = _empty_components()
        if image_block_ids is None or not bool(image_block_ids.ge(0).any()):
            # Join the counted all-reduce below with a zero count (audit 3, 3.11).
            return distributed_counted_mean(anchor, 0)[0], components
        teacher_box = getattr(self, "_language_anchor_teacher", None)
        if not teacher_box:
            raise RuntimeError("language-anchor is active but its frozen teacher is not attached")
        teacher = teacher_box[0]
        device = final_hidden.device
        teacher_device = next(teacher.parameters()).device
        if teacher_device != device:
            teacher.to(device)
        excluded_ids = {
            int(token) for token in getattr(self.config, "language_anchor_excluded_token_ids", [])
        }
        token_ids, text_mask = language_anchor_caption_tokens(
            labels.to(device),
            ignore_index=int(getattr(self.config, "ignore_index", -100)),
            vocab_size=int(teacher.config.vocab_size),
            excluded_token_ids=excluded_ids,
            max_tokens=int(getattr(self.config, "language_anchor_max_tokens", 64)),
        )
        image_mask = image_block_ids.to(device).ge(0)
        valid = image_mask.any(dim=1) & text_mask.any(dim=1)
        if not bool(valid.any()):
            return distributed_counted_mean(anchor, 0)[0], components
        with torch.no_grad():
            teacher_outputs = teacher(
                input_ids=token_ids,
                attention_mask=text_mask,
                use_cache=False,
                output_hidden_states=True,
                return_dict=True,
            )
        teacher_states = teacher_outputs.hidden_states
        if teacher_states is None:
            raise RuntimeError("language-anchor teacher returned no hidden states")
        teacher_depth = len(teacher_states) - 1
        depth_indices = language_anchor_depth_indices(student_depth, teacher_depth)
        temperature = float(getattr(self.config, "language_anchor_temperature", 0.07))
        objectives: list[Tensor] = []
        positive: list[Tensor] = []
        negative: list[Tensor] = []
        retrieval: list[Tensor] = []
        for student_layer, teacher_layer in enumerate(depth_indices, start=1):
            # The model output has already passed final RMSNorm; use it at the
            # final boundary because the teacher's final hidden state is likewise
            # normalized. Intermediate hook outputs are pre-final-norm on both.
            image_states = (
                final_hidden if student_layer == student_depth else captured[student_layer]
            )
            if torch.is_grad_enabled() and not image_states.requires_grad:
                raise RuntimeError(
                    f"language-anchor layer {student_layer} is not graph-connected; "
                    "use non-reentrant gradient checkpointing"
                )
            layer_objective, layer_metrics = language_anchor_layer_objective(
                image_states,
                image_mask,
                teacher_states[teacher_layer],
                text_mask,
                temperature=temperature,
            )
            objectives.append(layer_objective)
            positive.append(layer_metrics["positive_cosine"])
            negative.append(layer_metrics["negative_cosine"])
            retrieval.append(layer_metrics["retrieval_accuracy"])
            prefix = f"language_anchor_l{student_layer}"
            components[f"{prefix}_positive_cosine"] = layer_metrics["positive_cosine"]
            components[f"{prefix}_negative_cosine"] = layer_metrics["negative_cosine"]
            components[f"{prefix}_margin"] = (
                layer_metrics["positive_cosine"] - layer_metrics["negative_cosine"]
            )
            components[f"{prefix}_retrieval_accuracy"] = layer_metrics["retrieval_accuracy"]
        # Weight each rank's image mean by its valid images: a DDP-global mean.
        valid_images = int(valid.sum())
        loss, _ = distributed_counted_mean(
            torch.stack(objectives).mean() * valid_images, valid_images
        )
        mean_positive = torch.stack(positive).mean()
        mean_negative = torch.stack(negative).mean()
        components["language_anchor"] = loss.detach()
        components["language_anchor_positive_cosine"] = mean_positive
        components["language_anchor_negative_cosine"] = mean_negative
        components["language_anchor_margin"] = mean_positive - mean_negative
        components["language_anchor_retrieval_accuracy"] = torch.stack(retrieval).mean()
        components["language_anchor_valid_images"] = valid.float().sum()
        components["language_anchor_finite"] = torch.isfinite(loss.detach()).float()
        return loss, components

    def compute_visual_effect_distill_loss(
        self: Any,
        student_real_hidden: Tensor,
        student_inputs_embeds: Tensor | None,
        student_attention_mask: Tensor | None,
        student_position_ids: LongTensor | None,
        student_mrope_positions: Tensor | None,
        student_labels: LongTensor,
        image_block_ids: LongTensor | None,
        teacher_input_ids: LongTensor | None,
        teacher_attention_mask: Tensor | None,
        teacher_position_ids: LongTensor | None,
        teacher_labels: LongTensor | None,
        teacher_images: list[Tensor] | Tensor | None,
        teacher_image_positions: list[Tensor] | Tensor | None,
    ) -> tuple[Tensor, dict[str, Tensor]]:
        """Match the external teacher's real-minus-gray next-token effect."""
        anchor = student_real_hidden.reshape(-1)[:1].float().sum() * 0.0
        zero = anchor.detach()
        components = {
            "visual_effect_loss_sum": zero,
            "visual_effect_teacher_effect_sum": zero,
            "visual_effect_student_effect_sum": zero,
            "visual_effect_cosine_sum": zero,
            "visual_effect_norm_ratio_sum": zero,
            "visual_effect_relative_error_sum": zero,
            "visual_effect_valid_tokens": zero,
            "visual_effect_finite": zero + 1.0,
        }
        if image_block_ids is None or not bool(image_block_ids.ge(0).any()):
            # Every rank must join the counted all-reduce below (audit 3, 3.10).
            return distributed_counted_mean(anchor, 0)[0], components
        if (
            student_inputs_embeds is None
            or teacher_input_ids is None
            or teacher_labels is None
            or teacher_images is None
            or teacher_image_positions is None
        ):
            raise ValueError(
                "visual-effect distillation requires student embeddings plus unspliced "
                "tokens, labels, raw patches, and image positions"
            )
        teacher_box = getattr(self, "_visual_effect_teacher", None)
        if not teacher_box:
            raise RuntimeError("visual-effect teacher was not attached")
        teacher = teacher_box[0]
        if teacher.training or any(parameter.requires_grad for parameter in teacher.parameters()):
            raise RuntimeError("visual-effect teacher must remain frozen in eval mode")

        if isinstance(teacher_images, Tensor):
            teacher_images = list(teacher_images) if teacher_images.ndim == 3 else [teacher_images]
        if isinstance(teacher_image_positions, Tensor):
            teacher_image_positions = (
                list(teacher_image_positions)
                if teacher_image_positions.ndim == 3
                else [teacher_image_positions]
            )
        if len(teacher_images) != len(teacher_image_positions) or not teacher_images:
            raise ValueError("visual-effect teacher received mismatched or empty image lists")

        device = student_real_hidden.device
        dtype = student_real_hidden.dtype
        teacher_parameter = next(teacher.parameters())
        if teacher_parameter.device != device or teacher_parameter.dtype != dtype:
            teacher.to(device=device, dtype=dtype)
        teacher.eval()
        null_value = float(getattr(self.config, "visual_effect_null_pixel_value", 127 / 255))
        raw_images = [image.to(device=device, dtype=dtype) for image in teacher_images]
        raw_positions = [
            positions.to(device=device, dtype=torch.long) for positions in teacher_image_positions
        ]

        with torch.no_grad():
            null_raw_images = [torch.full_like(image, null_value) for image in raw_images]
            # Encoding the null image updates transient retention references on
            # some transplant variants. Preserve the real-image references even
            # though this experiment does not add a retention objective.
            transient_names = ("_last_preconnector_features", "_last_preconnector_step_features")
            transient = {
                name: (hasattr(self, name), getattr(self, name, None)) for name in transient_names
            }
            try:
                null_student_features = self.encode_raw_patches(null_raw_images, raw_positions)
            finally:
                for name, (existed, value) in transient.items():
                    if existed:
                        setattr(self, name, value)
                    elif hasattr(self, name):
                        delattr(self, name)
            null_student_embeds = replace_image_embeddings(
                student_inputs_embeds.detach(), image_block_ids.to(device), null_student_features
            )
            null_student_outputs = self.model_forward_with_mrope(
                student_mrope_positions,
                inputs_embeds=null_student_embeds,
                attention_mask=student_attention_mask,
                position_ids=student_position_ids,
                use_cache=False,
                return_dict=True,
            )
            student_null_hidden = null_student_outputs.last_hidden_state.detach()

            patch_dims = {int(image.shape[-1]) for image in raw_images}
            if len(patch_dims) != 1:
                raise ValueError(f"visual-effect raw patch widths differ: {sorted(patch_dims)}")
            max_rows = max(int(image.shape[0]) for image in raw_images)
            packed_images = torch.zeros(
                len(raw_images), max_rows, patch_dims.pop(), device=device, dtype=dtype
            )
            packed_null_images = torch.full_like(packed_images, 2.0 * null_value - 1.0)
            packed_mask = torch.zeros(len(raw_images), max_rows, device=device, dtype=torch.bool)
            packed_shapes = torch.zeros(len(raw_images), 2, device=device, dtype=torch.long)
            for index, (image, positions) in enumerate(zip(raw_images, raw_positions, strict=True)):
                rows = int(image.shape[0])
                if positions.shape != (rows, 2) or rows == 0:
                    raise ValueError(
                        "visual-effect teacher requires non-empty raw patches and XY coordinates"
                    )
                height = int(positions[:, 1].max().item()) + 1
                width = int(positions[:, 0].max().item()) + 1
                if height * width != rows:
                    raise ValueError("visual-effect teacher requires a dense NaFlex patch grid")
                packed_images[index, :rows] = image.mul(2.0).sub(1.0)
                packed_mask[index, :rows] = True
                packed_shapes[index] = torch.tensor((height, width), device=device)

            def teacher_caption_pass(packed: Tensor) -> tuple[Tensor, LongTensor]:
                features, _ = teacher.encode_images(packed, packed_mask, packed_shapes)
                (
                    _,
                    prepared_position_ids,
                    prepared_attention_mask,
                    _,
                    prepared_embeds,
                    prepared_labels,
                    prepared_image_block_ids,
                    _,
                    _,
                ) = teacher.prepare_inputs_labels_for_multimodal(
                    teacher_input_ids.to(device),
                    teacher_position_ids.to(device) if teacher_position_ids is not None else None,
                    teacher_attention_mask.to(device)
                    if teacher_attention_mask is not None
                    else None,
                    None,
                    teacher_labels.to(device),
                    features,
                    None,
                    with_image_block_ids=True,
                )
                if (
                    prepared_embeds is None
                    or prepared_attention_mask is None
                    or prepared_labels is None
                    or prepared_image_block_ids is None
                ):
                    raise RuntimeError("visual-effect teacher splice returned incomplete tensors")
                prepared_mask = prepared_attention_mask
                teacher_mode = str(
                    getattr(teacher.config, "cross_modal_mask_mode", "none") or "none"
                )
                if teacher_mode != "none" and prepared_mask.dim() == 2:
                    prepared_mask = teacher.install_xmodal_masks(
                        prepared_mask,
                        prepared_image_block_ids,
                        prepared_labels,
                        None,
                    )
                outputs = teacher.model(
                    inputs_embeds=prepared_embeds,
                    attention_mask=prepared_mask,
                    position_ids=prepared_position_ids,
                    use_cache=False,
                    return_dict=True,
                )
                return outputs.last_hidden_state.detach(), prepared_labels

            teacher_real_hidden, teacher_real_labels = teacher_caption_pass(packed_images)
            teacher_null_hidden, teacher_null_labels = teacher_caption_pass(packed_null_images)
            if not torch.equal(teacher_real_labels, teacher_null_labels):
                raise RuntimeError("visual-effect teacher null intervention changed labels")

        image_bearing_rows = image_block_ids.to(device).ge(0).any(dim=1)
        (
            student_real_states,
            student_null_states,
            teacher_real_states,
            teacher_null_states,
            _,
        ) = align_caption_effect_states(
            student_real_hidden,
            student_null_hidden,
            student_labels.to(device),
            teacher_real_hidden,
            teacher_null_hidden,
            teacher_real_labels,
            image_bearing_rows,
            ignore_index=int(getattr(self.config, "ignore_index", -100)),
        )
        local_count = int(student_real_states.shape[0])
        if local_count == 0:
            return distributed_counted_mean(anchor, 0)[0], components
        loss_sum, metrics = chunked_visual_evidence_loss(
            student_real_states,
            student_null_states,
            teacher_real_states,
            teacher_null_states,
            self.lm_head,
            teacher.lm_head,
            chunk_size=int(getattr(self.config, "visual_effect_loss_chunk_size", 64)),
            checkpoint_chunks=True,
        )
        loss, _ = distributed_counted_mean(loss_sum, local_count)
        count = zero.new_tensor(float(local_count))
        components.update(
            {
                "visual_effect_loss_sum": metrics["loss_sum"].detach(),
                "visual_effect_teacher_effect_sum": metrics["teacher_effect_sum"].detach(),
                "visual_effect_student_effect_sum": metrics["student_effect_sum"].detach(),
                "visual_effect_cosine_sum": metrics["cosine_sum"].detach(),
                "visual_effect_norm_ratio_sum": metrics["norm_ratio_sum"].detach(),
                "visual_effect_relative_error_sum": metrics["relative_error_sum"].detach(),
                "visual_effect_valid_tokens": count,
                "visual_effect_finite": torch.isfinite(loss.detach()).float(),
            }
        )
        return loss, components

    def compute_visual_credit_ce_loss(
        self: Any,
        student_hidden: Tensor,
        student_labels: LongTensor,
        image_block_ids: LongTensor | None,
        teacher_input_ids: LongTensor | None,
        teacher_attention_mask: Tensor | None,
        teacher_position_ids: LongTensor | None,
        teacher_labels: LongTensor | None,
        teacher_images: list[Tensor] | Tensor | None,
        teacher_image_positions: list[Tensor] | Tensor | None,
    ) -> tuple[Tensor, dict[str, Tensor]]:
        """Replace ordinary CE by positive external-teacher visual-credit CE."""
        anchor = student_hidden.reshape(-1)[:1].float().sum() * 0.0
        zero = anchor.detach()
        components = {
            "visual_credit_loss_weighted_sum": zero,
            "visual_credit_raw_sum": zero,
            "visual_credit_positive_sum": zero,
            "visual_credit_positive_tokens": zero,
            "visual_credit_weight_sum": zero,
            "visual_credit_weight_sq_sum": zero,
            "visual_credit_tokens": zero,
            "visual_credit_max": zero,
            "visual_credit_finite": zero + 1.0,
        }
        if image_block_ids is None or not bool(image_block_ids.ge(0).any()):
            raise ValueError("visual-credit CE requires image-bearing caption rows")
        if (
            teacher_input_ids is None
            or teacher_labels is None
            or teacher_images is None
            or teacher_image_positions is None
        ):
            raise ValueError(
                "visual-credit CE requires unspliced tokens, labels, raw patches, and positions"
            )
        teacher_box = getattr(self, "_visual_credit_teacher", None)
        if not teacher_box:
            raise RuntimeError("visual-credit teacher was not attached")
        teacher = teacher_box[0]
        if teacher.training or any(parameter.requires_grad for parameter in teacher.parameters()):
            raise RuntimeError("visual-credit teacher must remain frozen in eval mode")

        if isinstance(teacher_images, Tensor):
            teacher_images = list(teacher_images) if teacher_images.ndim == 3 else [teacher_images]
        if isinstance(teacher_image_positions, Tensor):
            teacher_image_positions = (
                list(teacher_image_positions)
                if teacher_image_positions.ndim == 3
                else [teacher_image_positions]
            )
        if len(teacher_images) != len(teacher_image_positions):
            raise ValueError("visual-credit teacher received mismatched image/position lists")

        device = student_hidden.device
        dtype = student_hidden.dtype
        teacher_parameter = next(teacher.parameters())
        if teacher_parameter.device != device or teacher_parameter.dtype != dtype:
            teacher.to(device=device, dtype=dtype)
        teacher.eval()
        raw_images = [image.to(device=device, dtype=dtype) for image in teacher_images]
        raw_positions = [
            positions.to(device=device, dtype=torch.long) for positions in teacher_image_positions
        ]
        shuffled_images = shape_matched_cyclic_raw_patches(raw_images, raw_positions)

        max_rows = max(int(image.shape[0]) for image in raw_images)
        patch_dims = {int(image.shape[1]) for image in raw_images}
        if len(patch_dims) != 1:
            raise ValueError(f"visual-credit raw patch widths differ: {sorted(patch_dims)}")
        patch_dim = patch_dims.pop()
        packed_real = torch.zeros(len(raw_images), max_rows, patch_dim, device=device, dtype=dtype)
        packed_shuffled = torch.zeros_like(packed_real)
        packed_mask = torch.zeros(len(raw_images), max_rows, device=device, dtype=torch.bool)
        packed_shapes = torch.zeros(len(raw_images), 2, device=device, dtype=torch.long)
        for index, (real, shuffled, positions) in enumerate(
            zip(raw_images, shuffled_images, raw_positions, strict=True)
        ):
            rows = int(real.shape[0])
            height = int(positions[:, 1].max().item()) + 1
            width = int(positions[:, 0].max().item()) + 1
            if shuffled.shape != real.shape or height * width != rows:
                raise ValueError("visual-credit shuffled image changed recipient geometry")
            packed_real[index, :rows] = real.mul(2.0).sub(1.0)
            packed_shuffled[index, :rows] = shuffled.mul(2.0).sub(1.0)
            packed_mask[index, :rows] = True
            packed_shapes[index] = torch.tensor((height, width), device=device)

        def teacher_caption_pass(packed: Tensor) -> tuple[Tensor, LongTensor]:
            features, _ = teacher.encode_images(packed, packed_mask, packed_shapes)
            (
                _,
                prepared_position_ids,
                prepared_attention_mask,
                _,
                prepared_embeds,
                prepared_labels,
                prepared_image_block_ids,
                _,
                _,
            ) = teacher.prepare_inputs_labels_for_multimodal(
                teacher_input_ids.to(device),
                teacher_position_ids.to(device) if teacher_position_ids is not None else None,
                teacher_attention_mask.to(device) if teacher_attention_mask is not None else None,
                None,
                teacher_labels.to(device),
                features,
                None,
                with_image_block_ids=True,
            )
            if (
                prepared_embeds is None
                or prepared_attention_mask is None
                or prepared_labels is None
                or prepared_image_block_ids is None
            ):
                raise RuntimeError("visual-credit teacher splice returned incomplete tensors")
            prepared_mask = prepared_attention_mask
            teacher_mode = str(getattr(teacher.config, "cross_modal_mask_mode", "none") or "none")
            if teacher_mode != "none" and prepared_mask.dim() == 2:
                prepared_mask = teacher.install_xmodal_masks(
                    prepared_mask,
                    prepared_image_block_ids,
                    prepared_labels,
                    None,
                )
            outputs = teacher.model(
                inputs_embeds=prepared_embeds,
                attention_mask=prepared_mask,
                position_ids=prepared_position_ids,
                use_cache=False,
                return_dict=True,
            )
            return outputs.last_hidden_state.detach(), prepared_labels

        with torch.no_grad():
            teacher_real_hidden, teacher_real_labels = teacher_caption_pass(packed_real)
            teacher_shuffled_hidden, teacher_shuffled_labels = teacher_caption_pass(packed_shuffled)
        if not torch.equal(teacher_real_labels, teacher_shuffled_labels):
            raise RuntimeError("visual-credit shuffled intervention changed teacher labels")

        image_bearing_rows = image_block_ids.to(device).ge(0).any(dim=1)
        student_states, teacher_real_states, teacher_shuffled_states, targets = (
            align_caption_credit_states(
                student_hidden,
                student_labels.to(device),
                teacher_real_hidden,
                teacher_shuffled_hidden,
                teacher_real_labels,
                image_bearing_rows,
                ignore_index=int(getattr(self.config, "ignore_index", -100)),
            )
        )
        expected = int(
            nn.functional.pad(
                student_labels.to(device),
                (0, 1),
                value=int(getattr(self.config, "ignore_index", -100)),
            )[..., 1:]
            .ne(int(getattr(self.config, "ignore_index", -100)))
            .sum()
        )
        if int(targets.numel()) != expected:
            raise ValueError(
                "visual-credit CE requires every supervised caption token to belong "
                f"to an image-bearing row: aligned={targets.numel()} expected={expected}"
            )
        weighted_sum, metrics = visual_credit_weighted_ce_sums(
            student_states,
            teacher_real_states,
            teacher_shuffled_states,
            targets,
            self.lm_head,
            teacher.lm_head,
            chunk_size=int(getattr(self.config, "visual_credit_loss_chunk_size", 64)),
            checkpoint_chunks=os.environ.get("VLM_CHECKPOINT_CHUNKED_CE") == "1",
        )
        loss, _ = distributed_weighted_mean(weighted_sum, metrics["weight_sum"])
        components.update(
            {
                "visual_credit_loss_weighted_sum": weighted_sum.detach(),
                "visual_credit_raw_sum": metrics["raw_credit_sum"],
                "visual_credit_positive_sum": metrics["positive_credit_sum"],
                "visual_credit_positive_tokens": metrics["positive_tokens"],
                "visual_credit_weight_sum": metrics["weight_sum"],
                "visual_credit_weight_sq_sum": metrics["weight_sq_sum"],
                "visual_credit_tokens": metrics["tokens"],
                "visual_credit_max": metrics["max_weight"],
                "visual_credit_finite": torch.isfinite(loss.detach()).float(),
            }
        )
        return loss, components

    def compute_attention_routing_distill_loss(
        self: Any,
        student_captures: list[dict[str, Any]],
        student_final_hidden: Tensor,
        student_inputs_embeds: Tensor | None,
        student_attention_mask: Tensor | None,
        student_position_ids: LongTensor | None,
        student_mrope_positions: Tensor | None,
        image_block_ids: LongTensor | None,
        labels: LongTensor,
        teacher_input_ids: LongTensor | None,
        teacher_attention_mask: Tensor | None,
        teacher_position_ids: LongTensor | None,
        teacher_labels: LongTensor | None,
        teacher_images: list[Tensor] | Tensor | None,
        teacher_image_positions: list[Tensor] | Tensor | None,
    ) -> tuple[Tensor, dict[str, Tensor]]:
        """Distill the text-to-image attention interface at every layer."""
        student_depth = len(self.model.layers)
        if len(student_captures) != student_depth or any(
            "hidden_states" not in capture for capture in student_captures
        ):
            raise RuntimeError("attention-routing hooks did not capture every student layer")
        anchor = sum(
            capture["hidden_states"].reshape(-1)[:1].float().sum() * 0.0
            for capture in student_captures
        )
        zero = anchor.detach()
        message_weight = float(getattr(self.config, "attention_routing_message_weight", 0.0) or 0.0)
        message_active = message_weight > 0.0
        margin_weight = float(getattr(self.config, "attention_routing_margin_weight", 1.0) or 0.0)
        message_content_weight = float(
            getattr(self.config, "attention_routing_message_content_weight", 0.0) or 0.0
        )
        message_content_active = message_content_weight > 0.0
        message_content_centered = bool(
            getattr(self.config, "attention_routing_message_content_centered", False)
        )
        message_content_vector_weight = float(
            getattr(
                self.config,
                "attention_routing_message_content_vector_weight",
                0.0,
            )
            or 0.0
        )
        message_content_target_scale = float(
            getattr(
                self.config,
                "attention_routing_message_content_target_scale",
                1.0,
            )
            or 1.0
        )
        message_null_preservation_weight = float(
            getattr(
                self.config,
                "attention_routing_message_null_preservation_weight",
                0.0,
            )
            or 0.0
        )
        message_null_preservation_active = message_null_preservation_weight > 0.0
        if message_null_preservation_active and (
            not message_content_active or message_content_centered
        ):
            raise ValueError(
                "null-message preservation requires uncentered content-message distillation"
            )
        message_null_reference_weight = float(
            getattr(
                self.config,
                "attention_routing_message_null_reference_weight",
                0.0,
            )
            or 0.0
        )
        message_null_reference_active = message_null_reference_weight > 0.0
        distribution_weight = float(
            getattr(self.config, "attention_routing_distribution_weight", 0.0) or 0.0
        )
        distribution_active = distribution_weight > 0.0
        logit_weight = float(getattr(self.config, "attention_routing_logit_weight", 0.0) or 0.0)
        logit_active = logit_weight > 0.0
        visual_evidence_weight = float(
            getattr(self.config, "attention_routing_visual_evidence_weight", 0.0) or 0.0
        )
        visual_evidence_active = visual_evidence_weight > 0.0
        visual_target_weight = float(
            getattr(self.config, "attention_routing_visual_target_weight", 0.0) or 0.0
        )
        visual_weighted_kl_weight = float(
            getattr(self.config, "attention_routing_visual_weighted_kl_weight", 0.0) or 0.0
        )
        visual_weighted_kl_active = visual_weighted_kl_weight > 0.0
        visual_intervention_kl_weight = float(
            getattr(
                self.config,
                "attention_routing_visual_intervention_kl_weight",
                0.0,
            )
            or 0.0
        )
        visual_intervention_kl_active = visual_intervention_kl_weight > 0.0

        def _empty_components() -> dict[str, Tensor]:
            components = {
                "attention_routing_loss_sum": zero,
                "attention_routing_objective_sum": zero,
                "attention_routing_student_margin_sum": zero,
                "attention_routing_teacher_margin_sum": zero,
                "attention_routing_student_image_probability_sum": zero,
                "attention_routing_teacher_image_probability_sum": zero,
                "attention_routing_queries": zero,
                "attention_routing_finite": zero + 1.0,
            }
            for layer in range(1, student_depth + 1):
                components[f"attention_routing_l{layer}_loss_sum"] = zero
                components[f"attention_routing_l{layer}_margin_sum"] = zero
                components[f"attention_routing_l{layer}_queries"] = zero
                if message_active:
                    components[f"attention_routing_l{layer}_message_loss_sum"] = zero
                    components[f"attention_routing_l{layer}_message_direction_sum"] = zero
                    components[f"attention_routing_l{layer}_message_amplitude_sum"] = zero
                    components[f"attention_routing_l{layer}_message_cosine_sum"] = zero
                    components[f"attention_routing_l{layer}_message_student_rms_sum"] = zero
                    components[f"attention_routing_l{layer}_message_teacher_rms_sum"] = zero
                if message_content_active:
                    prefix = f"attention_routing_l{layer}_message_content"
                    components[f"{prefix}_loss_sum"] = zero
                    components[f"{prefix}_direction_sum"] = zero
                    components[f"{prefix}_amplitude_sum"] = zero
                    components[f"{prefix}_cosine_sum"] = zero
                    components[f"{prefix}_student_rms_sum"] = zero
                    components[f"{prefix}_teacher_rms_sum"] = zero
                if message_null_reference_active:
                    prefix = f"attention_routing_l{layer}_message_null_reference"
                    components[f"{prefix}_loss_sum"] = zero
                    components[f"{prefix}_direction_sum"] = zero
                    components[f"{prefix}_amplitude_sum"] = zero
                if distribution_active:
                    components[f"attention_routing_l{layer}_distribution_kl_sum"] = zero
            if message_active:
                components["attention_routing_message_loss_sum"] = zero
                components["attention_routing_message_direction_sum"] = zero
                components["attention_routing_message_amplitude_sum"] = zero
                components["attention_routing_message_cosine_sum"] = zero
                components["attention_routing_message_student_rms_sum"] = zero
                components["attention_routing_message_teacher_rms_sum"] = zero
            if message_content_active:
                components["attention_routing_message_content_loss_sum"] = zero
                components["attention_routing_message_content_direction_sum"] = zero
                components["attention_routing_message_content_amplitude_sum"] = zero
                components["attention_routing_message_content_cosine_sum"] = zero
                components["attention_routing_message_content_student_rms_sum"] = zero
                components["attention_routing_message_content_teacher_rms_sum"] = zero
            if message_null_reference_active:
                components["attention_routing_message_null_reference_loss_sum"] = zero
                components["attention_routing_message_null_reference_direction_sum"] = zero
                components["attention_routing_message_null_reference_amplitude_sum"] = zero
            if distribution_active:
                components["attention_routing_distribution_kl_sum"] = zero
            if logit_active:
                components["attention_routing_logit_kl_sum"] = zero
            if visual_evidence_active:
                components["attention_routing_visual_evidence_loss_sum"] = zero
                components["attention_routing_visual_evidence_teacher_effect_sum"] = zero
                components["attention_routing_visual_evidence_student_effect_sum"] = zero
                components["attention_routing_visual_evidence_cosine_sum"] = zero
                components["attention_routing_visual_evidence_norm_ratio_sum"] = zero
                components["attention_routing_visual_evidence_relative_error_sum"] = zero
                components["attention_routing_visual_target_loss_sum"] = zero
                components["attention_routing_visual_teacher_target_delta_sum"] = zero
                components["attention_routing_visual_student_target_delta_sum"] = zero
            if visual_weighted_kl_active:
                components["attention_routing_visual_weighted_kl_sum"] = zero
                components["attention_routing_visual_sensitivity_sum"] = zero
                components["attention_routing_visual_unweighted_kl_sum"] = zero
            if visual_intervention_kl_active:
                components["attention_routing_visual_intervention_kl_sum"] = zero
                components["attention_routing_visual_intervention_sensitivity_sum"] = zero
                components["attention_routing_visual_intervention_real_kl_sum"] = zero
                components["attention_routing_visual_intervention_null_kl_sum"] = zero
            return components

        components = _empty_components()
        if image_block_ids is None or not bool(image_block_ids.ge(0).any()):
            # Every rank must join the counted all-reduce below (audit 3, 3.10).
            return distributed_counted_mean(anchor, 0)[0], components
        query_indices, query_valid = caption_routing_query_indices(
            labels,
            image_block_ids,
            ignore_index=int(getattr(self.config, "ignore_index", -100)),
            max_queries_per_sample=int(
                getattr(self.config, "attention_routing_distill_max_queries", 64)
            ),
        )
        queries_per_layer = int(query_valid.sum().item())
        if queries_per_layer == 0:
            return distributed_counted_mean(anchor, 0)[0], components
        if (
            teacher_input_ids is None
            or teacher_labels is None
            or teacher_images is None
            or teacher_image_positions is None
        ):
            raise ValueError(
                "image-bearing routing-distillation batches require unspliced token, label, "
                "raw-patch, and image-position inputs"
            )
        teacher_box = getattr(self, "_attention_routing_teacher", None)
        if not teacher_box:
            raise RuntimeError("attention-routing teacher was not attached")
        teacher = teacher_box[0]
        if teacher.training or any(parameter.requires_grad for parameter in teacher.parameters()):
            raise RuntimeError("attention-routing teacher must remain frozen in eval mode")

        if isinstance(teacher_images, Tensor):
            teacher_images = list(teacher_images) if teacher_images.ndim == 3 else [teacher_images]
        if isinstance(teacher_image_positions, Tensor):
            teacher_image_positions = (
                list(teacher_image_positions)
                if teacher_image_positions.ndim == 3
                else [teacher_image_positions]
            )
        if len(teacher_images) != len(teacher_image_positions) or not teacher_images:
            raise ValueError("routing teacher received mismatched or empty image/position lists")

        device = student_captures[0]["hidden_states"].device
        dtype = student_captures[0]["hidden_states"].dtype
        teacher_parameter = next(teacher.parameters())
        if teacher_parameter.device != device or teacher_parameter.dtype != dtype:
            teacher.to(device=device, dtype=dtype)
        teacher.eval()

        max_rows = max(int(image.shape[0]) for image in teacher_images)
        packed_images = torch.zeros(len(teacher_images), max_rows, 768, device=device, dtype=dtype)
        packed_null_images = torch.zeros_like(packed_images)
        packed_mask = torch.zeros(len(teacher_images), max_rows, device=device, dtype=torch.bool)
        packed_shapes = torch.zeros(len(teacher_images), 2, device=device, dtype=torch.long)
        raw_images: list[Tensor] = []
        raw_positions: list[Tensor] = []
        for index, (image, positions) in enumerate(
            zip(teacher_images, teacher_image_positions, strict=True)
        ):
            image = image.to(device=device, dtype=dtype)
            positions = positions.to(device=device, dtype=torch.long)
            rows = int(image.shape[0])
            if image.shape != (rows, 768) or positions.shape != (rows, 2):
                raise ValueError("routing teacher requires raw patches (N,768) and XY coords (N,2)")
            height = int(positions[:, 1].max().item()) + 1
            width = int(positions[:, 0].max().item()) + 1
            if height * width != rows:
                raise ValueError("routing teacher requires a dense NaFlex patch grid")
            packed_images[index, :rows] = image.mul(2.0).sub(1.0)
            packed_null_images[index, :rows] = 2.0 * (127.0 / 255.0) - 1.0
            packed_mask[index, :rows] = True
            packed_shapes[index] = torch.tensor((height, width), device=device)
            raw_images.append(image)
            raw_positions.append(positions)

        with torch.no_grad():
            teacher_features, _ = teacher.encode_images(packed_images, packed_mask, packed_shapes)
            (
                _,
                prepared_position_ids,
                prepared_attention_mask,
                _,
                prepared_embeds,
                prepared_labels,
                teacher_image_block_ids,
                _,
                _,
            ) = teacher.prepare_inputs_labels_for_multimodal(
                teacher_input_ids.to(device),
                teacher_position_ids.to(device) if teacher_position_ids is not None else None,
                teacher_attention_mask.to(device) if teacher_attention_mask is not None else None,
                None,
                teacher_labels.to(device),
                teacher_features,
                None,
                with_image_block_ids=True,
            )
            if (
                prepared_embeds is None
                or prepared_attention_mask is None
                or prepared_labels is None
                or teacher_image_block_ids is None
            ):
                raise RuntimeError("routing teacher multimodal splice returned incomplete tensors")
            student_ids = image_block_ids.to(device)
            teacher_ids = teacher_image_block_ids.to(device)
            if student_ids.shape != teacher_ids.shape or not torch.equal(student_ids, teacher_ids):
                raise ValueError(
                    "routing teacher/student image-token geometry differs: "
                    f"student={tuple(student_ids.shape)}, teacher={tuple(teacher_ids.shape)}"
                )
            teacher_mask = prepared_attention_mask
            teacher_mode = str(getattr(teacher.config, "cross_modal_mask_mode", "none") or "none")
            if teacher_mode != "none" and teacher_mask.dim() == 2:
                teacher_mask = teacher.install_xmodal_masks(
                    teacher_mask, teacher_ids, prepared_labels, None
                )
            with AttentionRoutingCapture(list(teacher.model.layers)) as teacher_capture:
                teacher_outputs = teacher.model(
                    inputs_embeds=prepared_embeds,
                    attention_mask=teacher_mask,
                    position_ids=prepared_position_ids,
                    use_cache=False,
                    return_dict=True,
                )

            if (
                logit_active
                or visual_evidence_active
                or visual_weighted_kl_active
                or visual_intervention_kl_active
            ):
                if teacher_outputs.last_hidden_state.shape != student_final_hidden.shape:
                    raise ValueError("routing teacher/student final hidden geometry differs")
                gather_index = (
                    query_indices.to(device)
                    .unsqueeze(-1)
                    .expand(-1, -1, teacher_outputs.last_hidden_state.shape[-1])
                )
                teacher_logit_hidden = teacher_outputs.last_hidden_state.gather(1, gather_index)[
                    query_valid.to(device)
                ].detach()
            else:
                teacher_logit_hidden = None
                gather_index = None

            if (
                visual_evidence_active
                or visual_weighted_kl_active
                or visual_intervention_kl_active
                or message_content_active
            ):
                null_teacher_features, _ = teacher.encode_images(
                    packed_null_images, packed_mask, packed_shapes
                )
                (
                    _,
                    null_teacher_position_ids,
                    null_teacher_attention_mask,
                    _,
                    null_teacher_embeds,
                    null_teacher_labels,
                    null_teacher_image_block_ids,
                    _,
                    _,
                ) = teacher.prepare_inputs_labels_for_multimodal(
                    teacher_input_ids.to(device),
                    teacher_position_ids.to(device) if teacher_position_ids is not None else None,
                    teacher_attention_mask.to(device)
                    if teacher_attention_mask is not None
                    else None,
                    None,
                    teacher_labels.to(device),
                    null_teacher_features,
                    None,
                    with_image_block_ids=True,
                )
                if (
                    null_teacher_embeds is None
                    or null_teacher_attention_mask is None
                    or null_teacher_labels is None
                    or null_teacher_image_block_ids is None
                    or not torch.equal(null_teacher_image_block_ids.to(device), teacher_ids)
                ):
                    raise RuntimeError("routing teacher null-image splice changed token geometry")
                null_teacher_mask = null_teacher_attention_mask
                if teacher_mode != "none" and null_teacher_mask.dim() == 2:
                    null_teacher_mask = teacher.install_xmodal_masks(
                        null_teacher_mask,
                        teacher_ids,
                        null_teacher_labels,
                        None,
                    )
                if message_content_active:
                    with AttentionRoutingCapture(
                        list(teacher.model.layers)
                    ) as teacher_null_capture:
                        teacher_null_outputs = teacher.model(
                            inputs_embeds=null_teacher_embeds,
                            attention_mask=null_teacher_mask,
                            position_ids=null_teacher_position_ids,
                            use_cache=False,
                            return_dict=True,
                        )
                else:
                    teacher_null_capture = None
                    teacher_null_outputs = teacher.model(
                        inputs_embeds=null_teacher_embeds,
                        attention_mask=null_teacher_mask,
                        position_ids=null_teacher_position_ids,
                        use_cache=False,
                        return_dict=True,
                    )
                if (
                    visual_evidence_active
                    or visual_weighted_kl_active
                    or visual_intervention_kl_active
                ):
                    teacher_null_logit_hidden = teacher_null_outputs.last_hidden_state.gather(
                        1, gather_index
                    )[query_valid.to(device)].detach()
                else:
                    teacher_null_logit_hidden = None
            else:
                teacher_null_capture = None
                teacher_null_logit_hidden = None

            if message_active or message_content_active:
                teacher_interfaces = [
                    attention_routing_margin_and_image_message(
                        capture,
                        teacher.model.layers[layer].self_attn,
                        query_indices.to(device),
                        teacher_ids,
                    )
                    for layer, capture in enumerate(teacher_capture.layers)
                ]
                teacher_margins = [margin.detach() for margin, _ in teacher_interfaces]
                teacher_messages = [message.detach() for _, message in teacher_interfaces]
            else:
                teacher_margins = [
                    attention_routing_margin(
                        capture,
                        teacher.model.layers[layer].self_attn,
                        query_indices.to(device),
                        teacher_ids,
                    ).detach()
                    for layer, capture in enumerate(teacher_capture.layers)
                ]
                teacher_messages = []
            if message_content_active:
                if teacher_null_capture is None:
                    raise RuntimeError("routing teacher did not capture null-image messages")
                teacher_null_messages = [
                    attention_routing_margin_and_image_message(
                        capture,
                        teacher.model.layers[layer].self_attn,
                        query_indices.to(device),
                        teacher_ids,
                    )[1].detach()
                    for layer, capture in enumerate(teacher_null_capture.layers)
                ]
            else:
                teacher_null_messages = []
            if distribution_active:
                teacher_distributions = [
                    attention_routing_conditional_image_log_probs(
                        capture,
                        teacher.model.layers[layer].self_attn,
                        query_indices.to(device),
                        teacher_ids,
                    ).detach()
                    for layer, capture in enumerate(teacher_capture.layers)
                ]
            else:
                teacher_distributions = []

        delta = float(getattr(self.config, "attention_routing_distill_huber_delta", 1.0))
        valid = query_valid.to(device)
        if message_active or message_content_active:
            student_interfaces = [
                attention_routing_margin_and_image_message(
                    student_captures[layer],
                    self.model.layers[layer].self_attn,
                    query_indices.to(device),
                    student_ids,
                )
                for layer in range(student_depth)
            ]
            student_margins = [margin for margin, _ in student_interfaces]
            student_messages = [message for _, message in student_interfaces]
        else:
            student_margins = [
                attention_routing_margin(
                    student_captures[layer],
                    self.model.layers[layer].self_attn,
                    query_indices.to(device),
                    student_ids,
                )
                for layer in range(student_depth)
            ]
            student_messages = []
        if distribution_active:
            student_distributions = [
                attention_routing_conditional_image_log_probs(
                    student_captures[layer],
                    self.model.layers[layer].self_attn,
                    query_indices.to(device),
                    student_ids,
                )
                for layer in range(student_depth)
            ]
        else:
            student_distributions = []
        if (
            visual_evidence_active
            or visual_intervention_kl_active
            or message_content_active
            or message_null_reference_active
        ):
            if student_inputs_embeds is None:
                raise ValueError("visual intervention distillation requires spliced embeddings")
            with torch.no_grad():
                null_raw_images = [torch.full_like(image, 127.0 / 255.0) for image in raw_images]
                null_student_features = self.encode_raw_patches(null_raw_images, raw_positions)
                (
                    _,
                    _,
                    null_student_attention_mask,
                    _,
                    null_student_embeds,
                    null_student_labels,
                    null_student_image_block_ids,
                    _,
                    _,
                ) = self.prepare_inputs_labels_for_multimodal(
                    teacher_input_ids.to(device),
                    teacher_position_ids.to(device) if teacher_position_ids is not None else None,
                    teacher_attention_mask.to(device)
                    if teacher_attention_mask is not None
                    else None,
                    None,
                    teacher_labels.to(device),
                    null_student_features,
                    None,
                    with_image_block_ids=True,
                )
                if (
                    null_student_embeds is None
                    or null_student_attention_mask is None
                    or null_student_labels is None
                    or null_student_image_block_ids is None
                    or not torch.equal(null_student_image_block_ids.to(device), student_ids)
                ):
                    raise RuntimeError("student null-image splice changed token geometry")
                null_student_mask = null_student_attention_mask
                student_mode = str(getattr(self.config, "cross_modal_mask_mode", "none") or "none")
                if student_mode != "none" and null_student_mask.dim() == 2:
                    null_student_mask = self.install_xmodal_masks(
                        null_student_mask,
                        student_ids,
                        null_student_labels,
                        None,
                    )
            null_forward_context = (
                torch.enable_grad()
                if (
                    visual_intervention_kl_active
                    or message_content_active
                    or message_null_reference_active
                )
                else torch.no_grad()
            )
            with null_forward_context:
                if message_content_active or message_null_reference_active:
                    with AttentionRoutingCapture(list(self.model.layers)) as student_null_capture:
                        student_null_outputs = self.model_forward_with_mrope(
                            student_mrope_positions,
                            inputs_embeds=null_student_embeds,
                            attention_mask=null_student_mask,
                            position_ids=student_position_ids,
                            use_cache=False,
                            return_dict=True,
                        )
                else:
                    student_null_capture = None
                    student_null_outputs = self.model_forward_with_mrope(
                        student_mrope_positions,
                        inputs_embeds=null_student_embeds,
                        attention_mask=null_student_mask,
                        position_ids=student_position_ids,
                        use_cache=False,
                        return_dict=True,
                    )
                if visual_evidence_active or visual_intervention_kl_active:
                    student_null_logit_hidden = student_null_outputs.last_hidden_state.gather(
                        1, gather_index
                    )[query_valid.to(device)]
                    if not visual_intervention_kl_active:
                        student_null_logit_hidden = student_null_logit_hidden.detach()
                else:
                    student_null_logit_hidden = None
        else:
            student_null_capture = None
            student_null_logit_hidden = None
            null_student_embeds = null_student_mask = None
        if message_content_active or message_null_reference_active:
            if student_null_capture is None:
                raise RuntimeError("routing student did not capture null-image messages")
            student_null_messages = [
                attention_routing_margin_and_image_message(
                    capture,
                    self.model.layers[layer].self_attn,
                    query_indices.to(device),
                    student_ids,
                )[1]
                for layer, capture in enumerate(student_null_capture.layers)
            ]
            if message_null_preservation_active:
                student_null_corrections = [
                    attention_routing_correction_message(
                        capture,
                        self.model.layers[layer].self_attn,
                        query_indices.to(device),
                        student_ids,
                    )
                    for layer, capture in enumerate(student_null_capture.layers)
                ]
            else:
                student_null_corrections = []
        else:
            student_null_messages = []
            student_null_corrections = []
        reference_null_messages: list[Tensor] = []
        if message_null_reference_active:
            reference_box = getattr(self, "_attention_routing_null_reference", None)
            if not reference_box:
                raise RuntimeError("attention-routing null-message reference was not attached")
            reference = reference_box[0]
            if reference.training or any(
                parameter.requires_grad for parameter in reference.parameters()
            ):
                raise RuntimeError("null-message reference must remain frozen in eval mode")
            reference_parameter = next(reference.parameters())
            if reference_parameter.device != device or reference_parameter.dtype != dtype:
                reference.to(device=device, dtype=dtype)
            reference.eval()
            reference_image_mask = student_ids.ge(0).unsqueeze(-1).to(dtype)
            reference._set_visual_mask(reference_image_mask)
            try:
                with (
                    torch.no_grad(),
                    AttentionRoutingCapture(list(reference.model.layers)) as reference_null_capture,
                ):
                    reference.model_forward_with_mrope(
                        student_mrope_positions,
                        inputs_embeds=null_student_embeds.detach(),
                        attention_mask=null_student_mask,
                        position_ids=student_position_ids,
                        use_cache=False,
                        return_dict=True,
                    )
            finally:
                reference._set_visual_mask(None)
            reference_null_messages = [
                attention_routing_margin_and_image_message(
                    capture,
                    reference.model.layers[layer].self_attn,
                    query_indices.to(device),
                    student_ids,
                )[1].detach()
                for layer, capture in enumerate(reference_null_capture.layers)
            ]
        for layer, margin in enumerate(student_margins):
            # A strict value-readout adapter deliberately cannot change Q/K or
            # the resulting routing margin. The route term is then a constant
            # diagnostic while the message (and optionally logit) term carries
            # the optimization graph. Other arms still fail loudly when no
            # graph-connected objective exists.
            if (
                torch.is_grad_enabled()
                and not margin[valid].requires_grad
                and not (
                    message_active
                    or message_content_active
                    or logit_active
                    or visual_evidence_active
                    or visual_weighted_kl_active
                    or visual_intervention_kl_active
                )
            ):
                raise RuntimeError(f"attention-routing layer {layer + 1} is not graph-connected")
        for layer, message in enumerate(student_messages):
            if torch.is_grad_enabled() and not message[valid].requires_grad:
                raise RuntimeError(f"attention-message layer {layer + 1} is not graph-connected")
        for layer, message in enumerate(student_null_messages):
            if torch.is_grad_enabled() and not message[valid].requires_grad:
                raise RuntimeError(
                    f"null attention-message layer {layer + 1} is not graph-connected"
                )
        for layer, distribution in enumerate(student_distributions):
            if torch.is_grad_enabled() and not distribution.requires_grad:
                raise RuntimeError(
                    f"attention-distribution layer {layer + 1} is not graph-connected"
                )
        route_sum, local_count, layer_sums, target_margins = uniform_attention_routing_huber(
            student_margins,
            teacher_margins,
            valid,
            delta,
        )
        message_sum = zero
        message_layer_sums: list[Tensor] = []
        target_messages: list[Tensor] = []
        message_direction_sums: list[Tensor] = []
        message_amplitude_sums: list[Tensor] = []
        if message_active:
            (
                message_sum,
                message_count,
                message_layer_sums,
                target_messages,
                message_direction_sums,
                message_amplitude_sums,
            ) = uniform_attention_message_loss(
                student_messages,
                teacher_messages,
                valid,
                amplitude_weight=float(
                    getattr(
                        self.config,
                        "attention_routing_message_amplitude_weight",
                        0.25,
                    )
                ),
                delta=float(
                    getattr(
                        self.config,
                        "attention_routing_message_huber_delta",
                        1.0,
                    )
                ),
                amplitude_eps=float(
                    getattr(
                        self.config,
                        "attention_routing_message_amplitude_eps",
                        1e-3,
                    )
                ),
                cosine_eps=float(
                    getattr(
                        self.config,
                        "attention_routing_message_cosine_eps",
                        1e-6,
                    )
                ),
            )
            if message_count != local_count:
                raise RuntimeError("routing and message objectives selected different queries")
        message_content_sum = zero
        message_content_layer_sums: list[Tensor] = []
        target_content_messages: list[Tensor] = []
        message_content_direction_sums: list[Tensor] = []
        message_content_amplitude_sums: list[Tensor] = []
        if message_content_active:
            (
                message_content_sum,
                message_content_count,
                message_content_layer_sums,
                target_content_messages,
                message_content_direction_sums,
                message_content_amplitude_sums,
            ) = uniform_attention_content_message_loss(
                student_messages,
                student_null_messages,
                teacher_messages,
                teacher_null_messages,
                valid,
                amplitude_weight=float(
                    getattr(
                        self.config,
                        "attention_routing_message_amplitude_weight",
                        0.25,
                    )
                ),
                delta=float(
                    getattr(
                        self.config,
                        "attention_routing_message_huber_delta",
                        1.0,
                    )
                ),
                amplitude_eps=float(
                    getattr(
                        self.config,
                        "attention_routing_message_amplitude_eps",
                        1e-3,
                    )
                ),
                cosine_eps=float(
                    getattr(
                        self.config,
                        "attention_routing_message_cosine_eps",
                        1e-6,
                    )
                ),
                center_across_batch=message_content_centered,
                vector_weight=message_content_vector_weight,
                target_scale=message_content_target_scale,
            )
            if message_content_count != local_count:
                raise RuntimeError(
                    "routing and content-message objectives selected different queries"
                )
        message_null_sum = zero
        message_null_layer_sums: list[Tensor] = []
        message_null_correction_rms_sums: list[Tensor] = []
        message_null_relative_norm_sums: list[Tensor] = []
        if message_null_preservation_active:
            (
                message_null_sum,
                message_null_count,
                message_null_layer_sums,
                message_null_correction_rms_sums,
                message_null_relative_norm_sums,
            ) = uniform_attention_null_correction_loss(
                student_null_corrections,
                target_content_messages,
                valid,
                delta=float(
                    getattr(
                        self.config,
                        "attention_routing_message_huber_delta",
                        1.0,
                    )
                ),
                amplitude_eps=float(
                    getattr(
                        self.config,
                        "attention_routing_message_amplitude_eps",
                        1e-3,
                    )
                ),
            )
            if message_null_count != local_count:
                raise RuntimeError("routing and null-message objectives selected different queries")
        message_null_reference_sum = zero
        message_null_reference_layer_sums: list[Tensor] = []
        message_null_reference_direction_sums: list[Tensor] = []
        message_null_reference_amplitude_sums: list[Tensor] = []
        if message_null_reference_active:
            (
                message_null_reference_sum,
                message_null_reference_count,
                message_null_reference_layer_sums,
                _,
                message_null_reference_direction_sums,
                message_null_reference_amplitude_sums,
            ) = uniform_attention_message_loss(
                student_null_messages,
                reference_null_messages,
                valid,
                amplitude_weight=float(
                    getattr(
                        self.config,
                        "attention_routing_message_amplitude_weight",
                        0.25,
                    )
                ),
                delta=float(
                    getattr(
                        self.config,
                        "attention_routing_message_huber_delta",
                        1.0,
                    )
                ),
                amplitude_eps=float(
                    getattr(
                        self.config,
                        "attention_routing_message_amplitude_eps",
                        1e-3,
                    )
                ),
                cosine_eps=float(
                    getattr(
                        self.config,
                        "attention_routing_message_cosine_eps",
                        1e-6,
                    )
                ),
                vector_weight=max(message_content_vector_weight, 1.0),
            )
            if message_null_reference_count != local_count:
                raise RuntimeError(
                    "routing and null-reference objectives selected different queries"
                )
        distribution_sum = zero
        distribution_layer_sums: list[Tensor] = []
        if distribution_active:
            distribution_sum, distribution_count, distribution_layer_sums = (
                uniform_attention_distribution_kl(
                    student_distributions,
                    teacher_distributions,
                    valid,
                )
            )
            if distribution_count != local_count:
                raise RuntimeError(
                    "routing and attention-distribution objectives selected different queries"
                )
        logit_sum = zero
        if logit_active:
            if teacher_logit_hidden is None:
                raise RuntimeError("routing teacher did not produce logit-distillation states")
            gather_index = (
                query_indices.to(device)
                .unsqueeze(-1)
                .expand(-1, -1, student_final_hidden.shape[-1])
            )
            student_logit_hidden = student_final_hidden.gather(1, gather_index)[valid]
            logit_sum = chunked_teacher_student_kl(
                student_logit_hidden,
                teacher_logit_hidden,
                self.lm_head,
                teacher.lm_head,
            )
            if torch.is_grad_enabled() and not logit_sum.requires_grad:
                raise RuntimeError("attention logit distillation is not graph-connected")
        visual_evidence_sum = zero
        visual_evidence_components: dict[str, Tensor] = {}
        if visual_evidence_active:
            if teacher_logit_hidden is None or teacher_null_logit_hidden is None:
                raise RuntimeError("routing teacher did not produce visual-evidence states")
            if student_null_logit_hidden is None:
                raise RuntimeError("student did not produce null-image visual-evidence states")
            student_logit_hidden = student_final_hidden.gather(1, gather_index)[valid]
            shifted_targets = nn.functional.pad(
                labels.to(device),
                (0, 1),
                value=int(getattr(self.config, "ignore_index", -100)),
            )[..., 1:]
            target_token_ids = shifted_targets.gather(1, query_indices.to(device))[valid]
            if bool(target_token_ids.lt(0).any()):
                raise RuntimeError("visual-evidence queries selected ignored target tokens")
            visual_evidence_sum, visual_evidence_components = chunked_visual_evidence_loss(
                student_logit_hidden,
                student_null_logit_hidden,
                teacher_logit_hidden,
                teacher_null_logit_hidden,
                self.lm_head,
                teacher.lm_head,
                target_token_ids=target_token_ids,
            )
            if torch.is_grad_enabled() and not visual_evidence_sum.requires_grad:
                raise RuntimeError("attention visual-evidence distillation is not graph-connected")
        visual_weighted_kl_sum = zero
        visual_weighted_kl_components: dict[str, Tensor] = {}
        if visual_weighted_kl_active:
            if teacher_logit_hidden is None or teacher_null_logit_hidden is None:
                raise RuntimeError("routing teacher did not produce visual-weighted KL states")
            student_logit_hidden = student_final_hidden.gather(1, gather_index)[valid]
            visual_weighted_kl_sum, visual_weighted_kl_components = (
                chunked_visual_weighted_teacher_kl(
                    student_logit_hidden,
                    teacher_logit_hidden,
                    teacher_null_logit_hidden,
                    self.lm_head,
                    teacher.lm_head,
                )
            )
            if torch.is_grad_enabled() and not visual_weighted_kl_sum.requires_grad:
                raise RuntimeError("visual-weighted teacher KL is not graph-connected")
        visual_intervention_kl_sum = zero
        visual_intervention_kl_components: dict[str, Tensor] = {}
        if visual_intervention_kl_active:
            if teacher_logit_hidden is None or teacher_null_logit_hidden is None:
                raise RuntimeError("routing teacher did not produce intervention KL states")
            if student_null_logit_hidden is None:
                raise RuntimeError("student did not produce null-image intervention KL states")
            student_logit_hidden = student_final_hidden.gather(1, gather_index)[valid]
            (
                visual_intervention_kl_sum,
                visual_intervention_kl_components,
            ) = chunked_visual_intervention_teacher_kl(
                student_logit_hidden,
                student_null_logit_hidden,
                teacher_logit_hidden,
                teacher_null_logit_hidden,
                self.lm_head,
                teacher.lm_head,
            )
            if torch.is_grad_enabled() and not visual_intervention_kl_sum.requires_grad:
                raise RuntimeError("visual-intervention teacher KL is not graph-connected")
        # Routing/message count every selected query once per layer. Scale the
        # token-level KL by depth so the final counted mean is its mean per token,
        # independent of decoder depth.
        total_sum = (
            anchor
            + margin_weight * route_sum
            + message_weight * message_sum
            + message_content_weight * message_content_sum
            + message_null_preservation_weight * message_null_sum
            + message_null_reference_weight * message_null_reference_sum
            + distribution_weight * distribution_sum
            + logit_weight * student_depth * logit_sum
            + visual_evidence_weight * student_depth * visual_evidence_sum
            + visual_target_weight
            * student_depth
            * visual_evidence_components.get("target_loss_sum", zero)
            + visual_weighted_kl_weight * student_depth * visual_weighted_kl_sum
            + visual_intervention_kl_weight * student_depth * visual_intervention_kl_sum
        )
        student_margin_sum = zero
        teacher_margin_sum = zero
        student_probability_sum = zero
        teacher_probability_sum = zero
        for layer, (student_margin, target_margin, layer_sum) in enumerate(
            zip(student_margins, target_margins, layer_sums, strict=True)
        ):
            student_values = student_margin[valid]
            target_values = target_margin[valid]
            student_margin_sum = student_margin_sum + student_values.detach().sum()
            teacher_margin_sum = teacher_margin_sum + target_values.detach().sum()
            student_probability_sum = (
                student_probability_sum + student_values.detach().sigmoid().sum()
            )
            teacher_probability_sum = (
                teacher_probability_sum + target_values.detach().sigmoid().sum()
            )
            components[f"attention_routing_l{layer + 1}_loss_sum"] = layer_sum.detach()
            components[f"attention_routing_l{layer + 1}_margin_sum"] = student_values.detach().sum()
            components[f"attention_routing_l{layer + 1}_queries"] = zero + queries_per_layer

        if message_active:
            message_cosine_sum = zero
            message_student_rms_sum = zero
            message_teacher_rms_sum = zero
            for layer, (
                student_message,
                target_message,
                layer_sum,
                direction_sum,
                amplitude_sum,
            ) in enumerate(
                zip(
                    student_messages,
                    target_messages,
                    message_layer_sums,
                    message_direction_sums,
                    message_amplitude_sums,
                    strict=True,
                )
            ):
                student_rows = student_message[valid].detach().float()
                target_rows = target_message[valid].detach().float()
                cosine_sum = nn.functional.cosine_similarity(
                    student_rows, target_rows, dim=-1, eps=1e-6
                ).sum()
                student_rms_sum = student_rows.square().mean(dim=-1).sqrt().sum()
                teacher_rms_sum = target_rows.square().mean(dim=-1).sqrt().sum()
                message_cosine_sum = message_cosine_sum + cosine_sum
                message_student_rms_sum = message_student_rms_sum + student_rms_sum
                message_teacher_rms_sum = message_teacher_rms_sum + teacher_rms_sum
                prefix = f"attention_routing_l{layer + 1}_message"
                components[f"{prefix}_loss_sum"] = layer_sum.detach()
                components[f"{prefix}_direction_sum"] = direction_sum.detach()
                components[f"{prefix}_amplitude_sum"] = amplitude_sum.detach()
                components[f"{prefix}_cosine_sum"] = cosine_sum
                components[f"{prefix}_student_rms_sum"] = student_rms_sum
                components[f"{prefix}_teacher_rms_sum"] = teacher_rms_sum
            components["attention_routing_message_loss_sum"] = message_sum.detach()
            components["attention_routing_message_direction_sum"] = sum(
                message_direction_sums
            ).detach()
            components["attention_routing_message_amplitude_sum"] = sum(
                message_amplitude_sums
            ).detach()
            components["attention_routing_message_cosine_sum"] = message_cosine_sum
            components["attention_routing_message_student_rms_sum"] = message_student_rms_sum
            components["attention_routing_message_teacher_rms_sum"] = message_teacher_rms_sum
        if message_content_active:
            content_cosine_sum = zero
            content_student_rms_sum = zero
            content_teacher_rms_sum = zero
            student_content_messages = [
                real - null
                for real, null in zip(student_messages, student_null_messages, strict=True)
            ]
            content_valid = valid
            if message_content_centered:
                student_content_messages, content_valid = center_attention_messages(
                    student_content_messages, valid
                )
            for layer, (
                student_content,
                target_content,
                layer_sum,
                direction_sum,
                amplitude_sum,
            ) in enumerate(
                zip(
                    student_content_messages,
                    target_content_messages,
                    message_content_layer_sums,
                    message_content_direction_sums,
                    message_content_amplitude_sums,
                    strict=True,
                )
            ):
                student_rows = student_content[content_valid].detach().float()
                target_rows = target_content[content_valid].detach().float()
                cosine_sum = nn.functional.cosine_similarity(
                    student_rows, target_rows, dim=-1, eps=1e-6
                ).sum()
                student_rms_sum = student_rows.square().mean(dim=-1).sqrt().sum()
                teacher_rms_sum = target_rows.square().mean(dim=-1).sqrt().sum()
                content_cosine_sum = content_cosine_sum + cosine_sum
                content_student_rms_sum = content_student_rms_sum + student_rms_sum
                content_teacher_rms_sum = content_teacher_rms_sum + teacher_rms_sum
                prefix = f"attention_routing_l{layer + 1}_message_content"
                components[f"{prefix}_loss_sum"] = layer_sum.detach()
                components[f"{prefix}_direction_sum"] = direction_sum.detach()
                components[f"{prefix}_amplitude_sum"] = amplitude_sum.detach()
                components[f"{prefix}_cosine_sum"] = cosine_sum
                components[f"{prefix}_student_rms_sum"] = student_rms_sum
                components[f"{prefix}_teacher_rms_sum"] = teacher_rms_sum
            components["attention_routing_message_content_loss_sum"] = message_content_sum.detach()
            components["attention_routing_message_content_direction_sum"] = sum(
                message_content_direction_sums
            ).detach()
            components["attention_routing_message_content_amplitude_sum"] = sum(
                message_content_amplitude_sums
            ).detach()
            components["attention_routing_message_content_cosine_sum"] = content_cosine_sum
            components["attention_routing_message_content_student_rms_sum"] = (
                content_student_rms_sum
            )
            components["attention_routing_message_content_teacher_rms_sum"] = (
                content_teacher_rms_sum
            )
        if message_null_preservation_active:
            for layer, (
                layer_sum,
                correction_rms_sum,
                relative_norm_sum,
            ) in enumerate(
                zip(
                    message_null_layer_sums,
                    message_null_correction_rms_sums,
                    message_null_relative_norm_sums,
                    strict=True,
                ),
                start=1,
            ):
                prefix = f"attention_routing_l{layer}_message_null"
                components[f"{prefix}_loss_sum"] = layer_sum.detach()
                components[f"{prefix}_correction_rms_sum"] = correction_rms_sum
                components[f"{prefix}_relative_norm_sum"] = relative_norm_sum
            components["attention_routing_message_null_loss_sum"] = message_null_sum.detach()
            components["attention_routing_message_null_correction_rms_sum"] = sum(
                message_null_correction_rms_sums
            )
            components["attention_routing_message_null_relative_norm_sum"] = sum(
                message_null_relative_norm_sums
            )
        if message_null_reference_active:
            for layer, (layer_sum, direction_sum, amplitude_sum) in enumerate(
                zip(
                    message_null_reference_layer_sums,
                    message_null_reference_direction_sums,
                    message_null_reference_amplitude_sums,
                    strict=True,
                ),
                start=1,
            ):
                prefix = f"attention_routing_l{layer}_message_null_reference"
                components[f"{prefix}_loss_sum"] = layer_sum.detach()
                components[f"{prefix}_direction_sum"] = direction_sum.detach()
                components[f"{prefix}_amplitude_sum"] = amplitude_sum.detach()
            components["attention_routing_message_null_reference_loss_sum"] = (
                message_null_reference_sum.detach()
            )
            components["attention_routing_message_null_reference_direction_sum"] = sum(
                message_null_reference_direction_sums
            ).detach()
            components["attention_routing_message_null_reference_amplitude_sum"] = sum(
                message_null_reference_amplitude_sums
            ).detach()
        if distribution_active:
            components["attention_routing_distribution_kl_sum"] = distribution_sum.detach()
            for layer, layer_sum in enumerate(distribution_layer_sums, start=1):
                components[f"attention_routing_l{layer}_distribution_kl_sum"] = layer_sum.detach()
        if logit_active:
            components["attention_routing_logit_kl_sum"] = student_depth * logit_sum.detach()
        if visual_evidence_active:
            components["attention_routing_visual_evidence_loss_sum"] = (
                student_depth * visual_evidence_components["loss_sum"].detach()
            )
            for key in (
                "teacher_effect_sum",
                "student_effect_sum",
                "cosine_sum",
                "norm_ratio_sum",
                "relative_error_sum",
            ):
                components[f"attention_routing_visual_evidence_{key}"] = (
                    student_depth * visual_evidence_components[key].detach()
                )
            components["attention_routing_visual_target_loss_sum"] = (
                student_depth * visual_evidence_components["target_loss_sum"].detach()
            )
            components["attention_routing_visual_teacher_target_delta_sum"] = (
                student_depth * visual_evidence_components["teacher_target_delta_sum"].detach()
            )
            components["attention_routing_visual_student_target_delta_sum"] = (
                student_depth * visual_evidence_components["student_target_delta_sum"].detach()
            )
        if visual_weighted_kl_active:
            components["attention_routing_visual_weighted_kl_sum"] = (
                student_depth * visual_weighted_kl_components["loss_sum"].detach()
            )
            components["attention_routing_visual_sensitivity_sum"] = (
                student_depth * visual_weighted_kl_components["sensitivity_sum"].detach()
            )
            components["attention_routing_visual_unweighted_kl_sum"] = (
                student_depth * visual_weighted_kl_components["unweighted_kl_sum"].detach()
            )
        if visual_intervention_kl_active:
            components["attention_routing_visual_intervention_kl_sum"] = (
                student_depth * visual_intervention_kl_components["loss_sum"].detach()
            )
            components["attention_routing_visual_intervention_sensitivity_sum"] = (
                student_depth * visual_intervention_kl_components["sensitivity_sum"].detach()
            )
            components["attention_routing_visual_intervention_real_kl_sum"] = (
                student_depth * visual_intervention_kl_components["real_kl_sum"].detach()
            )
            components["attention_routing_visual_intervention_null_kl_sum"] = (
                student_depth * visual_intervention_kl_components["null_kl_sum"].detach()
            )

        routing_loss, _ = distributed_counted_mean(total_sum, local_count)
        components["attention_routing_loss_sum"] = route_sum.detach()
        components["attention_routing_objective_sum"] = total_sum.detach()
        components["attention_routing_student_margin_sum"] = student_margin_sum
        components["attention_routing_teacher_margin_sum"] = teacher_margin_sum
        components["attention_routing_student_image_probability_sum"] = student_probability_sum
        components["attention_routing_teacher_image_probability_sum"] = teacher_probability_sum
        components["attention_routing_queries"] = zero + local_count
        components["attention_routing_finite"] = torch.isfinite(routing_loss.detach()).float()
        return routing_loss, components

    def compute_kv_interface_distill_loss(
        self: Any,
        captured_k: dict[int, Tensor],
        captured_v: dict[int, Tensor],
        image_block_ids: LongTensor | None,
        teacher_input_ids: LongTensor | None,
        teacher_attention_mask: Tensor | None,
        teacher_position_ids: LongTensor | None,
        teacher_labels: LongTensor | None,
        teacher_images: list[Tensor] | Tensor | None,
        teacher_image_positions: list[Tensor] | Tensor | None,
    ) -> tuple[Tensor, dict[str, Tensor]]:
        """Match image-row pre-RoPE K/V to a frozen successful captioning VLM.

        K is captured after Qwen's ``k_norm`` and before rotary embedding; V is
        captured after ``v_proj``. The frozen teacher independently performs its
        conventional vision-encoder splice from the same raw patches and token
        sequence. No teacher tensor or module is serialized with the student.
        """
        layers = sorted({int(layer) for layer in self.config.kv_interface_layers})
        missing = [layer for layer in layers if layer not in captured_k or layer not in captured_v]
        if missing:
            raise RuntimeError(f"K/V interface hooks captured nothing at layers {missing}")
        anchor = sum(
            (
                captured_k[layer].reshape(-1)[:1].float().sum()
                + captured_v[layer].reshape(-1)[:1].float().sum()
            )
            * 0.0
            for layer in layers
        )
        zero = anchor.detach()

        def _empty_components() -> dict[str, Tensor]:
            components = {
                "kv_interface_loss_sum": zero,
                "kv_interface_k_sum": zero,
                "kv_interface_v_sum": zero,
                "kv_interface_k_student_rms_sum": zero,
                "kv_interface_k_teacher_rms_sum": zero,
                "kv_interface_v_student_rms_sum": zero,
                "kv_interface_v_teacher_rms_sum": zero,
                "kv_interface_rows": zero,
                "kv_interface_finite": zero + 1.0,
            }
            for layer in layers:
                components[f"kv_interface_l{layer}_k_sum"] = zero
                components[f"kv_interface_l{layer}_v_sum"] = zero
                components[f"kv_interface_l{layer}_rows"] = zero
            return components

        if image_block_ids is None or not bool((image_block_ids >= 0).any()):
            # Join both counted all-reduces below (K, then V; audit 3, 3.10).
            distributed_counted_mean(anchor, 0)
            return distributed_counted_mean(anchor, 0)[0], _empty_components()
        if (
            teacher_input_ids is None
            or teacher_labels is None
            or teacher_images is None
            or teacher_image_positions is None
        ):
            raise ValueError(
                "image-bearing K/V distillation batches require unspliced token, label, "
                "raw-patch, and image-position inputs"
            )
        teacher_box = getattr(self, "_kv_interface_teacher", None)
        if not teacher_box:
            raise RuntimeError("K/V interface teacher was not attached")
        teacher = teacher_box[0]
        if teacher.training or any(parameter.requires_grad for parameter in teacher.parameters()):
            raise RuntimeError("K/V interface teacher must remain frozen in eval mode")

        if isinstance(teacher_images, Tensor):
            teacher_images = list(teacher_images) if teacher_images.ndim == 3 else [teacher_images]
        if isinstance(teacher_image_positions, Tensor):
            teacher_image_positions = (
                list(teacher_image_positions)
                if teacher_image_positions.ndim == 3
                else [teacher_image_positions]
            )
        if len(teacher_images) != len(teacher_image_positions) or not teacher_images:
            raise ValueError("K/V teacher received mismatched or empty image/position lists")

        device = captured_k[layers[0]].device
        dtype = captured_k[layers[0]].dtype
        teacher_parameter = next(teacher.parameters())
        if teacher_parameter.device != device or teacher_parameter.dtype != dtype:
            teacher.to(device=device, dtype=dtype)
        teacher.eval()

        max_rows = max(int(image.shape[0]) for image in teacher_images)
        packed_images = torch.zeros(len(teacher_images), max_rows, 768, device=device, dtype=dtype)
        packed_mask = torch.zeros(len(teacher_images), max_rows, device=device, dtype=torch.bool)
        packed_shapes = torch.zeros(len(teacher_images), 2, device=device, dtype=torch.long)
        for index, (image, positions) in enumerate(
            zip(teacher_images, teacher_image_positions, strict=True)
        ):
            image = image.to(device=device, dtype=dtype)
            positions = positions.to(device=device, dtype=torch.long)
            rows = int(image.shape[0])
            if image.shape != (rows, 768) or positions.shape != (rows, 2):
                raise ValueError("K/V teacher requires raw patches (N,768) and XY coords (N,2)")
            height = int(positions[:, 1].max().item()) + 1
            width = int(positions[:, 0].max().item()) + 1
            if height * width != rows:
                raise ValueError("K/V teacher requires a dense NaFlex patch grid")
            # The Stage-1 standalone encoder receives the SigLIP2-normalized patch contract
            # and exactly inverts x -> x*.5+.5 before its Stage-1 patch projection.
            packed_images[index, :rows] = image.mul(2.0).sub(1.0)
            packed_mask[index, :rows] = True
            packed_shapes[index] = torch.tensor((height, width), device=device)

        teacher_k: dict[int, Tensor] = {}
        teacher_v: dict[int, Tensor] = {}
        teacher_handles = []

        def _capture_teacher(store: dict[int, Tensor], layer: int):
            def _capture(_module: Any, _args: Any, output: Any) -> None:
                if not isinstance(output, Tensor):
                    raise RuntimeError(f"K/V teacher layer {layer} did not produce a tensor")
                store[layer] = output.detach()

            return _capture

        with torch.no_grad():
            teacher_features, _ = teacher.encode_images(packed_images, packed_mask, packed_shapes)
            (
                _,
                prepared_position_ids,
                prepared_attention_mask,
                _,
                prepared_embeds,
                _,
                teacher_image_block_ids,
                _,
                _,
            ) = teacher.prepare_inputs_labels_for_multimodal(
                teacher_input_ids.to(device),
                teacher_position_ids.to(device) if teacher_position_ids is not None else None,
                teacher_attention_mask.to(device) if teacher_attention_mask is not None else None,
                None,
                teacher_labels.to(device),
                teacher_features,
                None,
                with_image_block_ids=True,
            )
            if (
                prepared_embeds is None
                or prepared_attention_mask is None
                or teacher_image_block_ids is None
            ):
                raise RuntimeError("K/V teacher multimodal splice returned incomplete tensors")
            student_ids = image_block_ids.to(device)
            teacher_ids = teacher_image_block_ids.to(device)
            if student_ids.shape != teacher_ids.shape or not torch.equal(student_ids, teacher_ids):
                raise ValueError(
                    "K/V teacher/student image-token geometry differs: "
                    f"student={tuple(student_ids.shape)}, teacher={tuple(teacher_ids.shape)}"
                )
            teacher_mask = prepared_attention_mask
            teacher_mode = str(getattr(teacher.config, "cross_modal_mask_mode", "none") or "none")
            if teacher_mode != "none" and teacher_mask.dim() == 2:
                teacher_mask = teacher.install_xmodal_masks(
                    teacher_mask, teacher_ids, teacher_labels.to(device), None
                )
            teacher_image_mask = teacher_ids >= 0
            if teacher_mode == "none" and teacher_mask.dim() == 2:
                # A causal external decoder's image rows cannot depend on later
                # caption tokens. Keep the prefix through the last image row,
                # including original padding/positions and any preceding text.
                # Do not compact rows or change the writer's spatial geometry.
                end = int(teacher_image_mask.nonzero()[:, 1].max().item()) + 1
                prepared_embeds = prepared_embeds[:, :end]
                teacher_mask = teacher_mask[:, :end]
                teacher_image_mask = teacher_image_mask[:, :end]
                if prepared_position_ids is not None:
                    prepared_position_ids = prepared_position_ids[..., :end]
            try:
                for layer in layers:
                    attention = teacher.model.layers[layer - 1].self_attn
                    teacher_handles.append(
                        attention.k_norm.register_forward_hook(_capture_teacher(teacher_k, layer))
                    )
                    teacher_handles.append(
                        attention.v_proj.register_forward_hook(_capture_teacher(teacher_v, layer))
                    )
                teacher.model(
                    inputs_embeds=prepared_embeds,
                    attention_mask=teacher_mask,
                    position_ids=prepared_position_ids,
                    use_cache=False,
                    return_dict=True,
                )
            finally:
                for handle in teacher_handles:
                    handle.remove()

        image_mask = image_block_ids.to(device) >= 0
        eps = float(getattr(self.config, "kv_interface_eps", 1e-6))
        k_sum = anchor
        v_sum = anchor
        k_student_rms_sum = zero
        k_teacher_rms_sum = zero
        v_student_rms_sum = zero
        v_teacher_rms_sum = zero
        local_count = 0
        components = _empty_components()
        for layer in layers:
            if layer not in teacher_k or layer not in teacher_v:
                raise RuntimeError(f"K/V teacher hooks captured nothing at layer {layer}")
            student_k = captured_k[layer][image_mask]
            student_v = captured_v[layer][image_mask]
            target_k = teacher_k[layer][teacher_image_mask].to(student_k)
            target_v = teacher_v[layer][teacher_image_mask].to(student_v)
            if torch.is_grad_enabled() and (
                not student_k.requires_grad or not student_v.requires_grad
            ):
                raise RuntimeError(f"K/V interface layer {layer} captures are not graph-connected")
            layer_k_sum, layer_count = normalized_interface_mse_sum(student_k, target_k, eps)
            layer_v_sum, v_count = normalized_interface_mse_sum(student_v, target_v, eps)
            if layer_count != v_count:
                raise RuntimeError("K and V interface row counts differ")
            k_sum = k_sum + layer_k_sum
            v_sum = v_sum + layer_v_sum
            local_count += layer_count
            components[f"kv_interface_l{layer}_k_sum"] = layer_k_sum.detach()
            components[f"kv_interface_l{layer}_v_sum"] = layer_v_sum.detach()
            components[f"kv_interface_l{layer}_rows"] = torch.tensor(
                float(layer_count), device=device
            )

            def _rms_sum(value: Tensor) -> Tensor:
                return value.detach().float().flatten(1).square().mean(1).sqrt().sum()

            k_student_rms_sum = k_student_rms_sum + _rms_sum(student_k)
            k_teacher_rms_sum = k_teacher_rms_sum + _rms_sum(target_k)
            v_student_rms_sum = v_student_rms_sum + _rms_sum(student_v)
            v_teacher_rms_sum = v_teacher_rms_sum + _rms_sum(target_v)

        k_loss, _ = distributed_counted_mean(k_sum, local_count)
        v_loss, _ = distributed_counted_mean(v_sum, local_count)
        k_weight = float(getattr(self.config, "kv_interface_k_weight", 1.0))
        v_weight = float(getattr(self.config, "kv_interface_v_weight", 1.0))
        interface_loss = k_weight * k_loss + v_weight * v_loss
        components.update(
            {
                "kv_interface_loss_sum": (k_weight * k_sum + v_weight * v_sum).detach(),
                "kv_interface_k_sum": k_sum.detach(),
                "kv_interface_v_sum": v_sum.detach(),
                "kv_interface_k_student_rms_sum": k_student_rms_sum,
                "kv_interface_k_teacher_rms_sum": k_teacher_rms_sum,
                "kv_interface_v_student_rms_sum": v_student_rms_sum,
                "kv_interface_v_teacher_rms_sum": v_teacher_rms_sum,
                "kv_interface_rows": torch.tensor(float(local_count), device=device),
                "kv_interface_finite": torch.isfinite(interface_loss.detach()).float(),
            }
        )
        return interface_loss, components

    def compute_continued_distill_loss(
        self: Any,
        captured: dict[int, Tensor],
        final_hidden: Tensor,
        image_block_ids: LongTensor | None,
        distill_images: list[Tensor] | Tensor | None,
        distill_positions: list[Tensor] | Tensor | None,
        *,
        direct: bool = False,
    ) -> tuple[Tensor, dict[str, Tensor]]:
        """Continue the exact Stage-1 SigLIP2 objective beside caption CE.

        Caption preprocessing already uses SigLIP2's NaFlex geometry. Re-pad
        those same raw [0,1] patch rows to the original 256-row teacher contract,
        apply the exact `.5/.5` normalization algebraically, and compare the
        teacher targets with the integrated VLM's normalized image rows through
        the frozen Stage-1 projection. With all-layer continuation enabled, the
        same final norm, projection, and target supervise every post-block state
        as one uniform layer-token mean; no auxiliary coefficient is introduced.
        """
        from .visual_distill import siglip2_distill_loss_sums

        # Direct caption distillation reuses the exact patch geometry/objective,
        # but learns a fresh projection and never loads a Stage1 checkpoint.
        projection = self.visual_distill_head.proj if direct else self.continued_distill_projection
        native_recipe = direct and bool(
            getattr(self.config, "visual_distill_native_stage1_recipe", False)
        )
        layerwise_weight = (
            float(getattr(self.config, "visual_distill_native_layerwise_weight", 0.0))
            if native_recipe
            else 0.0
        )
        layerwise_sums = None
        device = final_hidden.device
        anchor = final_hidden.reshape(-1, final_hidden.shape[-1])[:1].float().sum() * 0.0
        if direct:
            anchor = anchor + sum(p.float().sum() * 0.0 for p in projection.parameters())
        zero = anchor.detach()
        image_count = 0

        if isinstance(distill_images, Tensor):
            distill_images = list(distill_images) if distill_images.ndim == 3 else [distill_images]
        if isinstance(distill_positions, Tensor):
            distill_positions = (
                list(distill_positions) if distill_positions.ndim == 3 else [distill_positions]
            )
        blocks: list[tuple[int, Tensor]] = []
        if (
            image_block_ids is not None
            and distill_images is not None
            and distill_positions is not None
        ):
            ibid = image_block_ids.to(device)
            _, seqlen = ibid.shape
            for batch_idx, row in enumerate(ibid):
                for image_idx_value in torch.unique(row[row >= 0]).tolist():
                    image_idx = int(image_idx_value)
                    positions = (row == image_idx).nonzero(as_tuple=True)[0]
                    if positions.numel():
                        blocks.append((image_idx, batch_idx * seqlen + positions))

        if blocks:
            if len(distill_images) != len(distill_positions):
                raise ValueError("continued distillation received mismatched patch/position lists")
            unique_images = sorted({image_idx for image_idx, _ in blocks})
            if unique_images[-1] >= len(distill_images):
                raise ValueError("image block id exceeds the continued-distillation inputs")
            max_patches = int(getattr(self.config, "vision_distill_continue_max_patches", 0))
            if direct:
                vc = self.config.vision_config
                max_patches = int(
                    vc["max_soft_tokens"] if isinstance(vc, dict) else vc.max_soft_tokens
                )
            if max_patches <= 0:
                raise ValueError("continued distillation has no valid NaFlex patch budget")
            teacher_patches = torch.zeros(
                len(unique_images),
                max_patches,
                768,
                device=device,
                dtype=projection.weight.dtype,
            )
            teacher_mask = torch.zeros(
                len(unique_images), max_patches, device=device, dtype=torch.bool
            )
            spatial_shapes = torch.zeros(len(unique_images), 2, device=device, dtype=torch.long)
            image_to_row = {image_idx: row for row, image_idx in enumerate(unique_images)}
            for image_idx in unique_images:
                raw = distill_images[image_idx].to(device=device, dtype=projection.weight.dtype)
                coords = distill_positions[image_idx].to(device=device, dtype=torch.long)
                count = int(raw.shape[0])
                if raw.shape != (count, 768) or coords.shape != (count, 2):
                    raise ValueError(
                        "continued distillation requires raw patches (N,768) and XY coords (N,2)"
                    )
                if count <= 0 or count > max_patches:
                    raise ValueError(
                        f"continued-distillation image has {count} patches; budget={max_patches}"
                    )
                height = int(coords[:, 1].max().item()) + 1
                width = int(coords[:, 0].max().item()) + 1
                if height * width != count:
                    raise ValueError("continued distillation requires a dense NaFlex patch grid")
                row = image_to_row[image_idx]
                teacher_patches[row, :count] = raw.mul(2.0).sub(1.0)
                teacher_mask[row, :count] = True
                spatial_shapes[row] = torch.tensor((height, width), device=device)

            teacher_box = getattr(
                self, "_distill_teacher" if direct else "_continued_distill_teacher", None
            )
            if not teacher_box:
                raise RuntimeError("continued-distillation teacher was not attached")
            teacher = teacher_box[0]
            teacher.align_to(
                device, getattr(teacher, "compute_dtype", None) or projection.weight.dtype
            )
            teacher_chunks = list(
                zip(
                    teacher_patches.split(128),
                    teacher_mask.split(128),
                    spatial_shapes.split(128),
                    strict=True,
                )
            )
            if layerwise_weight > 0:
                encoded = [teacher.encode_naflex_with_blocks(*chunk) for chunk in teacher_chunks]
                targets = torch.cat([part[0] for part in encoded])
                teacher_blocks = tuple(
                    torch.cat([part[1][k] for part in encoded]) for k in range(27)
                )
                for layer, teacher_block in enumerate(teacher_blocks, 1):
                    hidden = captured[layer].reshape(-1, final_hidden.shape[-1])
                    preds, refs = [], []
                    for image_idx, positions in blocks:
                        preds.append(hidden[positions])
                        refs.append(teacher_block[image_to_row[image_idx], : positions.numel()])
                    prediction = self.visual_distill_head.layerwise_projection(torch.cat(preds))
                    current = siglip2_distill_loss_sums(
                        prediction.unsqueeze(0),
                        torch.cat(refs).to(prediction).detach().unsqueeze(0),
                        beta=0.001,
                        amplitude_loss="smooth_l1",
                    )
                    layerwise_sums = (
                        current
                        if layerwise_sums is None
                        else {k: layerwise_sums[k] + v for k, v in current.items()}
                    )
            else:
                targets = torch.cat([teacher.encode_naflex(*chunk) for chunk in teacher_chunks])
            exact_readout = not direct and bool(
                getattr(self.config, "vision_distill_continue_exact_readout", False)
            )
            readout_norm = (
                getattr(self, "continued_distill_norm", None) if exact_readout else self.model.norm
            )
            if readout_norm is None:
                raise RuntimeError("exact continued-distillation readout norm was not built")
            readout_states = continued_distill_readout_states(
                final_hidden,
                captured,
                readout_norm,
                len(self.model.layers),
                all_layers=not direct
                and bool(getattr(self.config, "vision_distill_continue_all_layers", False)),
                exact_readout=exact_readout,
            )
            dual = getattr(self.model, "dual_image_stream", None)
            if dual is not None:
                if dual.visual is None:
                    raise RuntimeError("dual-stream retention has no visual writer state")
                readout_states = [readout_norm(dual.visual)]
            predictions = []
            selected_targets = []
            for readout_state in readout_states:
                flat_hidden = readout_state.reshape(-1, readout_state.shape[-1])
                for image_idx, flat_positions in blocks:
                    count = int(flat_positions.numel())
                    source_count = int(distill_images[image_idx].shape[0])
                    if count > source_count:
                        raise ValueError(
                            "surviving image rows exceed the source NaFlex patch count"
                        )
                    predictions.append(projection(flat_hidden[flat_positions]))
                    selected_targets.append(targets[image_to_row[image_idx], :count])
            prediction = torch.cat(predictions).unsqueeze(0)
            target = torch.cat(selected_targets).to(prediction).detach().unsqueeze(0)
            sums = siglip2_distill_loss_sums(
                prediction,
                target,
                beta=float(getattr(self.config, "vision_distill_continue_smooth_l1_beta", 0.001)),
                amplitude_loss=str(
                    getattr(self.config, "vision_distill_continue_amplitude_loss", "smooth_l1")
                ),
            )
            image_count = len(blocks)
        else:
            sums = {
                "amplitude_sum": anchor,
                "amplitude_count": zero,
                "direction_sum": anchor,
                "direction_count": zero,
            }

        amplitude, _ = distributed_counted_mean(
            sums["amplitude_sum"], int(sums["amplitude_count"].item())
        )
        direction, _ = distributed_counted_mean(
            sums["direction_sum"], int(sums["direction_count"].item())
        )
        amplitude_weight = float(
            getattr(self.config, "vision_distill_continue_amplitude_weight", 0.0)
        )
        direction_weight = float(
            getattr(self.config, "vision_distill_continue_direction_weight", 0.0)
        )
        if direct:
            amplitude_weight = direction_weight = 1.0
        if native_recipe:
            amplitude_weight, direction_weight = 0.1, 0.9
        continued_loss = amplitude_weight * amplitude + direction_weight * direction
        components = {
            "retention_amplitude_sum": sums["amplitude_sum"].detach(),
            "retention_amplitude_count": sums["amplitude_count"].detach(),
            "retention_direction_sum": sums["direction_sum"].detach(),
            "retention_direction_count": sums["direction_count"].detach(),
            "retention_valid_images": torch.tensor(
                float(image_count), device=device, dtype=torch.float32
            ),
            "retention_finite": torch.isfinite(continued_loss.detach()).float(),
        }
        if layerwise_weight > 0:
            if layerwise_sums is None:
                zero_layer = sum(
                    p.float().sum() * 0.0
                    for p in self.visual_distill_head.layerwise_projection.parameters()
                )
                layerwise_sums = {
                    "amplitude_sum": anchor + zero_layer,
                    "direction_sum": anchor + zero_layer,
                    "amplitude_count": zero,
                    "direction_count": zero,
                }
            la, _ = distributed_counted_mean(
                layerwise_sums["amplitude_sum"], int(layerwise_sums["amplitude_count"].item())
            )
            ld, _ = distributed_counted_mean(
                layerwise_sums["direction_sum"], int(layerwise_sums["direction_count"].item())
            )
            continued_loss = continued_loss + layerwise_weight * (0.1 * la + 0.9 * ld)
            components["native_layerwise_amplitude"] = la.detach()
            components["native_layerwise_direction"] = ld.detach()
        return continued_loss, components

    def compute_distill_loss(
        self: Any,
        captured: dict[int, Tensor],
        final_hidden: Tensor,
        image_block_ids: LongTensor | None,
        distill_images: list[Tensor] | None,
        distill_positions: list[Tensor] | None,
        distill_features: list[Tensor] | None = None,
    ) -> tuple[Tensor, dict[str, Tensor]]:
        """Visual-encoder distillation (spec 2026-06-21).

        For each image block: reconstruct its RGB from the raw patches (lossless
        inverse of RawImageProcessor), run the frozen teacher to get a per-patch
        feature grid, bilinearly resize that grid to this image's native patch
        grid, and gather the LLM hidden states at the image's surviving patch
        positions. The head (REPA/EVE/VoRA/softdepth/relational/VAE) aligns the
        two. Truncation-safe: the surviving sequence positions are an image's
        FIRST m patches, so their (x, y) coords are positions[:m].

        Always returns the same component keys (zeros via an anchor that still
        touches the head params on no-image microbatches) so the trainer's
        cross-rank all-reduce of sorted(components) never deadlocks.
        """
        from .visual_distill import reconstruct_image_from_patches

        head = self.visual_distill_head
        if head.method == "siglip2_final":
            return self.compute_continued_distill_loss(
                captured,
                final_hidden,
                image_block_ids,
                distill_images,
                distill_positions,
                direct=True,
            )
        device = final_hidden.device
        keys = ["distill", "distill_cos"]
        keys += head.feature_monitor_keys()
        if head.method == "softdepth":
            keys += ["distill_sel_depth", "distill_sel_max"]
        # Mirror the EXACT weight-gated key set _compute_anticollapse emits on an
        # image-bearing microbatch (same dispatch condition as head.compute), so an
        # image-free anchor and an image-bearing forward produce identical keys —
        # the trainer reduces _last_ce_components cross-rank via
        # all_reduce(stack(sorted(comps))), which size-mismatches if ranks differ.
        if head._anticollapse_on() and head.method in ("eve", "repa", "softdepth", "vae"):
            keys += head.anticollapse_keys()

        def _finish(
            local_token_loss: Tensor,
            local_batch_aux: Tensor,
            local_components: dict[str, Tensor],
            local_count: int,
            local_image_count: int,
        ) -> tuple[Tensor, dict[str, Tensor]]:
            # Head losses are rank-local token means. Convert them back to sums
            # before applying the DDP-correct global count scaling; otherwise a
            # rank with one surviving patch has the same weight as a rank with
            # hundreds, and an image-free rank dilutes the useful gradient.
            token_loss, _ = distributed_counted_mean_from_mean(local_token_loss, local_count)
            batch_aux, _ = distributed_active_rank_mean(local_batch_aux, local_count > 0)

            # Preserve local numerators/counts through gradient accumulation;
            # VLMTrainer performs the cross-rank reduction at log time. Token
            # metrics and rank-local batch statistics intentionally use separate
            # denominators.
            z = torch.zeros((), dtype=torch.float32, device=local_token_loss.device)
            logged: dict[str, Tensor] = {
                "distill_valid_tokens": torch.tensor(
                    float(local_count), dtype=torch.float32, device=z.device
                ),
                "distill_valid_images": torch.tensor(
                    float(local_image_count), dtype=torch.float32, device=z.device
                ),
                "distill_active_batches": torch.tensor(
                    float(local_count > 0), dtype=torch.float32, device=z.device
                ),
            }
            token_keys = {
                "distill",
                "distill_cos",
                "distill_mgd",
                "distill_student_rms",
                "distill_teacher_rms",
            }
            image_keys = {
                "distill_pool_cos",
                "distill_student_spread",
                "distill_teacher_spread",
                "distill_student_diversity",
                "distill_teacher_diversity",
            }
            for key, value in local_components.items():
                if key in token_keys:
                    logged[f"{key}_sum"] = value * local_count
                elif key in image_keys:
                    logged[f"{key}_sum"] = value * local_image_count
                else:
                    logged[f"{key}_sum"] = value if local_count > 0 else z
            return token_loss + batch_aux, logged

        def _anchor() -> tuple[Tensor, dict[str, Tensor]]:
            z = torch.zeros((), dtype=torch.float32, device=device)
            anchor = z
            for prm in head.parameters():
                anchor = anchor + prm.float().sum()
            # Image-bearing peers update debias EMA from global sufficient
            # statistics. Empty ranks must enter that collective too.
            if (
                self.training
                and bool(getattr(head, "debias_target", False))
                and head.method in ("eve", "repa", "softdepth", "vae")
            ):
                head._apply_debias([])
            return _finish(anchor * 0.0, anchor * 0.0, {k: z for k in keys}, 0, 0)

        teacher_box = getattr(self, "_distill_teacher", None)
        if image_block_ids is None or not teacher_box or distill_images is None:
            return _anchor()
        teacher = teacher_box[0]
        mdtype = final_hidden.dtype
        teacher_dtype = (
            torch.float32
            if head.method in ("interface", "preinterface", "preinterface_blocks")
            else mdtype
        )
        teacher.to(device=device, dtype=teacher_dtype)

        vc = self.config.vision_config
        vc_get = vc.get if isinstance(vc, dict) else (lambda k_, d=None: getattr(vc, k_, d))
        patch_px = int(vc_get("patch_size")) * int(vc_get("pooling_kernel_size"))
        src_mean = vc_get("image_mean", None)
        src_std = vc_get("image_std", None)
        num_layers = int(self.config.num_hidden_layers)

        ibid = image_block_ids.to(device)
        bsz, seqlen = ibid.shape
        # (k, batch_idx, flat_positions, surviving_coords, full_grid_h, full_grid_w)
        # per real image block. grid_h/grid_w are the FULL native grid (from all
        # of image k's positions); the teacher grid is resized to THAT and then
        # gathered at the surviving patch coords, so a tail-truncated block keeps
        # correct spatial correspondence (teacher saw the full image).
        blocks: list[tuple[int, int, Tensor, Tensor, int, int]] = []
        for b in range(bsz):
            row = ibid[b]
            for k_t in torch.unique(row[row >= 0]).tolist():
                k = int(k_t)
                pos = (row == k).nonzero(as_tuple=True)[0]
                m = int(pos.numel())
                coords_full = distill_positions[k].to(device)
                grid_h = int(coords_full[:, 1].max().item()) + 1
                grid_w = int(coords_full[:, 0].max().item()) + 1
                if grid_h * grid_w < 2 or m < 1:  # dummy (1x1 black) / empty
                    continue
                blocks.append((k, b, b * seqlen + pos, coords_full[:m], grid_h, grid_w))
        if not blocks:
            return _anchor()

        # One teacher pass over the unique images present this microbatch.
        uniq_k = sorted({blk[0] for blk in blocks})
        k_to_j = {k: j for j, k in enumerate(uniq_k)}
        imgs01 = torch.stack(
            [
                reconstruct_image_from_patches(
                    distill_images[k].to(device),
                    distill_positions[k].to(device),
                    patch_px,
                    teacher.out_size,
                    src_mean,
                    src_std,
                    tuple(teacher.norm_mean.flatten().tolist())
                    if head.method in ("interface", "preinterface", "preinterface_blocks")
                    else None,
                )
                for k in uniq_k
            ]
        ).to(teacher_dtype)
        want_blocks = head.method in ("vora", "preinterface_blocks")
        tout = teacher.encode(imgs01, want_blocks=want_blocks)

        def _resize_to(grid_thwc: Tensor, gh: int, gw: int, coords: Tensor) -> Tensor:
            # grid (Ht, Wt, C) -> (C, gh, gw) -> gather at (y, x) -> (m, C)
            g = nn.functional.interpolate(
                grid_thwc.permute(2, 0, 1).unsqueeze(0).float(),
                size=(gh, gw),
                mode="bilinear",
                align_corners=False,
            ).squeeze(0)
            return g[:, coords[:, 1], coords[:, 0]].t()

        samples: list[dict[str, Any]] = []
        for k, _b, flat_pos, coords, gh, gw in blocks:
            j = k_to_j[k]
            target = _resize_to(tout["grid"][j], gh, gw, coords).to(mdtype)
            native: dict[int, Tensor] = {}
            if head.method in ("interface", "preinterface"):
                if distill_features is None:
                    raise ValueError(
                        f"{head.method} distillation requires native connector features"
                    )
                native[0] = distill_features[k][: flat_pos.numel()]
            elif head.method == "preinterface_blocks":
                if distill_features is None:
                    raise ValueError("preinterface_blocks requires native connector features")
            elif head.method == "eve":
                native[0] = final_hidden.reshape(-1, final_hidden.shape[-1])[flat_pos]
            else:
                for lyr in head.layers:
                    hk = captured[lyr]
                    if torch.is_grad_enabled() and not hk.requires_grad:
                        raise RuntimeError(
                            f"visual_distill layer {lyr}: captured hidden states are "
                            "not graph-connected (reentrant gradient checkpointing?) — "
                            "the distill loss would silently train nothing"
                        )
                    native[lyr] = hk.reshape(-1, hk.shape[-1])[flat_pos]
            s: dict[str, Any] = {"native": native, "target": target}
            if head.method == "preinterface_blocks":
                native_steps = getattr(self, "_last_preconnector_step_features", None)
                if native_steps is None:
                    raise ValueError("preinterface_blocks requires contextualizer step features")
                teacher_steps = tout["blocks"]
                count = min(len(native_steps), len(teacher_steps) - 1)
                s["native_blocks"] = [step[k][: flat_pos.numel()] for step in native_steps[:count]]
                s["target_blocks"] = [
                    _resize_to(teacher_steps[index][j], gh, gw, coords).to(mdtype)
                    for index in range(count)
                ]
            if head.method == "vora":
                blk_list = tout["blocks"]
                nb = len(blk_list)
                tb: dict[int, Tensor] = {}
                for lyr in head.layers:
                    ci = min(nb - 1, max(0, round(lyr / num_layers * nb) - 1))
                    tb[lyr] = _resize_to(blk_list[ci][j], gh, gw, coords).to(mdtype)
                s["target_blocks"] = tb
            samples.append(s)

        local_token_loss, local_batch_aux, local_components = head.compute(
            samples, return_parts=True
        )
        local_count = sum(int(sample["target"].shape[0]) for sample in samples)
        return _finish(
            local_token_loss,
            local_batch_aux,
            local_components,
            local_count,
            len(samples),
        )

    def compute_breen_distill_loss(
        self: Any,
        final_hidden: Tensor,
        query_block_ids: LongTensor | None,
        distill_images: list[Tensor] | None,
        distill_positions: list[Tensor] | None,
        image_block_ids: LongTensor | None = None,
    ) -> tuple[Tensor, dict[str, Tensor]]:
        """BREEN query distillation (spec 2026-06-24; SINGLE-POOL, ST-3 audit §5).

        Gather the LLM final post-norm hidden at each image's learnable-query
        positions (in row order, tagged by query_block_ids), and align ALL
        num_query rows to ONE adaptive avg-pool of the frozen CLIP grid down to a
        √num_query × √num_query grid (no fine/coarse two-pool split; the head's
        norm_layer projects the CLIP target up to LLM-hidden and 1-cos is taken
        there, with anti-collapse A — EMA per-channel debias — applied to the
        target inside compute_breen when enabled). Each query block is paired with
        its image by nearest-preceding image block in
        the SAME row (via image_block_ids) — robust to multi-image rows where a
        query block's id need not equal the image's index into distill_images;
        a query block with no preceding image in its row is skipped. When
        image_block_ids is absent we fall back to the cursor-lockstep identity
        (query block id == image index), which holds for single-image rows.
        Always returns the same component keys via an anchor that still touches
        the head + query params on no-query microbatches, so the trainer's
        cross-rank all-reduce of sorted(components) never deadlocks.
        """
        from .visual_distill import reconstruct_image_from_patches

        head = self.visual_distill_head
        device = final_hidden.device

        def _finish(
            local_loss: Tensor, local_components: dict[str, Tensor], local_count: int
        ) -> tuple[Tensor, dict[str, Tensor]]:
            loss, _ = distributed_counted_mean_from_mean(local_loss, local_count)
            logged = {
                "distill_sum": local_components["distill"] * local_count,
                "distill_cos_sum": local_components["distill_cos"] * local_count,
                "distill_valid_tokens": torch.tensor(
                    float(local_count), dtype=torch.float32, device=local_loss.device
                ),
            }
            return loss, logged

        def _anchor() -> tuple[Tensor, dict[str, Tensor]]:
            z = torch.zeros((), dtype=torch.float32, device=device)
            anchor = z
            for prm in head.parameters():
                anchor = anchor + prm.float().sum()
            if self.learnable_query is not None:
                anchor = anchor + self.learnable_query.float().sum()
            if self.training and bool(getattr(head, "debias_target", False)):
                head._apply_debias([])
            return _finish(anchor * 0.0, {"distill": z, "distill_cos": z}, 0)

        teacher_box = getattr(self, "_distill_teacher", None)
        if query_block_ids is None or not teacher_box or distill_images is None:
            return _anchor()
        teacher = teacher_box[0]
        mdtype = final_hidden.dtype
        # Run the (frozen, detached) teacher in fp32. CLIP-L/14-336 — the BREEN
        # teacher — is numerically unstable in bf16 (its ViT attention overflows
        # to inf/NaN), which would poison the distill target. The teacher is off
        # the module tree and its output is detached, so fp32 here is free of
        # any effect on the trained graph (only the target features change dtype).
        teacher.to(device=device, dtype=torch.float32)

        vc = self.config.vision_config
        vc_get = vc.get if isinstance(vc, dict) else (lambda k_, d=None: getattr(vc, k_, d))
        patch_px = int(vc_get("patch_size")) * int(vc_get("pooling_kernel_size"))
        src_mean = vc_get("image_mean", None)
        src_std = vc_get("image_std", None)

        nq = head.num_query
        qbid = query_block_ids.to(device)
        bsz, seqlen = qbid.shape
        ibid = image_block_ids.to(device) if image_block_ids is not None else None
        ar = torch.arange(seqlen, device=device)
        n_imgs = len(distill_positions) if distill_positions is not None else 0
        blocks: list[tuple[int, Tensor]] = []  # (image index, flat query positions)
        for b in range(bsz):
            row = qbid[b]
            for k_t in torch.unique(row[row >= 0]).tolist():
                k = int(k_t)
                pos = (row == k).nonzero(as_tuple=True)[0]
                # Skip a query block whose rows were tail-truncated (< nq present)
                # or whose paired image is the 1x1 dummy — can't align cleanly.
                if int(pos.numel()) != nq:
                    continue
                # Pair this query block with its image by nearest-preceding
                # image block in the SAME row b: among image positions p < the
                # query block's first position, take the largest p and use
                # image_block_ids[b, p] as the index into distill_images /
                # distill_positions (NOT the query block id k — those differ on
                # multi-image rows). No preceding image in the row -> skip.
                if ibid is not None:
                    first = int(pos[0].item())
                    cand = ((ibid[b] >= 0) & (ar < first)).nonzero(as_tuple=True)[0]
                    if int(cand.numel()) == 0:
                        continue
                    img_idx = int(ibid[b, int(cand.max().item())].item())
                else:
                    img_idx = k  # cursor-lockstep fallback (single-image rows)
                if img_idx < 0 or img_idx >= n_imgs:
                    continue
                coords_full = distill_positions[img_idx].to(device)
                grid_h = int(coords_full[:, 1].max().item()) + 1
                grid_w = int(coords_full[:, 0].max().item()) + 1
                if grid_h * grid_w < 2:
                    continue
                blocks.append((img_idx, b * seqlen + pos))
        if not blocks:
            return _anchor()

        uniq_k = sorted({k for k, _ in blocks})
        k_to_j = {k: j for j, k in enumerate(uniq_k)}
        imgs01 = torch.stack(
            [
                reconstruct_image_from_patches(
                    distill_images[k].to(device),
                    distill_positions[k].to(device),
                    patch_px,
                    teacher.out_size,
                    src_mean,
                    src_std,
                )
                for k in uniq_k
            ]
        ).to(mdtype)
        grids = teacher.encode(imgs01)["grid"]  # (J, side, side, C)
        # SINGLE-POOL (ST-3 audit §5): one adaptive avg-pool of the CLIP grid down
        # to a √num_query × √num_query grid = num_query target rows. num_query must
        # be a perfect square (the queries align to a square pooled grid). Unlike
        # the old (side//3)/(side//4) two-pool assertion, adaptive_avg_pool2d
        # handles ANY teacher grid side (e.g. CLIP-B/16-224 -> 14x14 -> 8x8), so
        # the arm-9 CLIP-base teacher no longer needs CLIP-L/14-336's 24x24 grid.
        side = int(grids.shape[1])
        side_q = int(round(head.num_query**0.5))
        if side_q * side_q != head.num_query:
            raise ValueError(
                f"breen single-pool distill expects a perfect-square num_query, "
                f"got learnable_query.num_query={head.num_query}; set it to k*k "
                "(e.g. 64 = 8x8) so the queries align to a square pooled CLIP grid."
            )
        if side_q > side:
            # Guard against UPSAMPLING: adaptive_avg_pool2d to a grid LARGER than the
            # teacher's silently replicates cells, so distinct query rows would get
            # identical (degenerate) targets. Single-pool only ever DOWN-pools (8x8
            # from 14x14, 10x10 from 24x24); a larger num_query is a misconfig.
            raise ValueError(
                f"breen single-pool distill would UPSAMPLE: num_query={head.num_query} "
                f"-> {side_q}x{side_q} target grid exceeds the {side}x{side} teacher "
                f"grid ({side * side} cells). Lower num_query to <= {side * side} (a "
                "perfect square) or use a higher-resolution teacher_out_size."
            )

        flat_hidden = final_hidden.reshape(-1, final_hidden.shape[-1])
        samples: list[dict[str, Any]] = []
        for k, flat_pos in blocks:
            g = grids[k_to_j[k]].permute(2, 0, 1).unsqueeze(0).float()  # (1, C, side, side)
            c = g.shape[1]
            pooled = nn.functional.adaptive_avg_pool2d(g, (side_q, side_q))  # (1, C, sq, sq)
            samples.append(
                {
                    "query_hidden": flat_hidden[flat_pos],
                    "target": pooled.reshape(c, -1).t().to(mdtype),  # (num_query, C)
                }
            )
        local_loss, local_components = head.compute_breen(samples)
        local_count = sum(int(sample["query_hidden"].shape[0]) for sample in samples)
        return _finish(local_loss, local_components, local_count)

    @override
    def generate(
        self: Any,
        inputs: Tensor | None = None,
        images: FloatTensor | None = None,
        image_sizes: list[list[int]] | None = None,
        image_position_ids: list[Tensor] | None = None,
        pixel_attention_mask: list[Tensor] | Tensor | None = None,
        spatial_shapes: list[Tensor] | Tensor | None = None,
        audios: list[Tensor] | None = None,
        **kwargs: Any,
    ) -> Any:
        self._deepstack_source = None
        position_ids = kwargs.pop("position_ids", None)
        attention_mask = kwargs.pop("attention_mask", None)
        if "inputs_embeds" in kwargs:
            raise NotImplementedError("`inputs_embeds` is not supported")
        # A direct `model.generate(inputs, images=...)` caller may omit
        # attention_mask. The multimodal splice restores it to None at the end,
        # so the xmodal generation-mask install below (gated on
        # `attention_mask is not None`) would be silently skipped and an
        # img2q_window / prefix_lm checkpoint would generate WITHOUT its
        # cross-modal mask. Materialize a default all-ones mask (no padding) so
        # the splice keeps a real 2D mask and the install runs.
        if attention_mask is None and inputs is not None:
            attention_mask = torch.ones_like(inputs, dtype=torch.long)

        if images is not None or audios is not None:
            image_features = None
            audio_features = None
            if images is not None:
                if self.model.vision_model is None:
                    image_features = self.encode_raw_patches(images, image_position_ids)
                else:
                    image_features, _ = self.encode_images(
                        images, pixel_attention_mask, spatial_shapes
                    )
            if audios is not None:
                audio_features = self.encode_raw_audio(audios)
            xmodal_mode = str(getattr(self.config, "cross_modal_mask_mode", "none") or "none")
            (
                _,
                position_ids,
                attention_mask,
                _,
                inputs_embeds,
                _,
                image_block_ids,
                query_block_ids,
                audio_block_ids,
            ) = self.prepare_inputs_labels_for_multimodal(
                inputs,
                position_ids,
                attention_mask,
                None,
                None,
                image_features,
                audio_features,
                with_image_block_ids=(
                    xmodal_mode
                    in (
                        "img2q_window",
                        "image_bidir",
                        "image_encoder",
                        "delayed_vision",
                        "reader_bottleneck",
                    )
                )
                or bool(getattr(self.config, "visual_expert", False))
                or bool(getattr(self.config, "visual_expert_lora", False))
                or bool(getattr(self.config, "text_query_lora", False))
                or bool(getattr(self.config, "cross_modal_value_adapter", False))
                or bool(getattr(self.config, "edge_read_adapter", False))
                or bool(getattr(self.config, "visual_expert_role_separated_attention", False))
                or str(getattr(self.config, "source_routed_attention_mode", "none")) != "none"
                or getattr(self, "visual_residual_bridge", None) is not None
                or bool(getattr(self.config, "audio_expert_lora", False))
                or getattr(self, "learnable_query", None) is not None
                or bool(getattr(self.config, "native_image_rope", False))
                or bool(getattr(self.config, "vision_distill_transplant", False))
                or bool(getattr(self.config, "deepstack_layers", []))
                or getattr(self.model, "image_depth_router", None) is not None,
            )
            mrope_scalar_position_ids = position_ids
            if mrope_scalar_position_ids is None and attention_mask is not None:
                mrope_scalar_position_ids = attention_mask.long().cumsum(-1).sub(1).clamp_min(0)
            if xmodal_mode != "none" and attention_mask is not None:
                # Prefill-only custom mask; whole prompt = prefix (labels=None).
                # forward() swaps it in via the shape-matched one-shot stash;
                # decode steps are plain causal text rows in both arms. v1
                # installs the custom mask only on the IMAGE path (this branch):
                # the experiment is about image arms, lmms-eval vision tasks
                # always carry an image, and text-only prompts keep stock causal.
                self._xmodal_gen_mask = self.install_xmodal_masks(
                    attention_mask, image_block_ids, None, query_block_ids
                )
            if xmodal_mode == "delayed_vision":
                if image_block_ids is None:
                    raise ValueError("delayed vision entry generation requires image block IDs")
                self._delayed_vision_entry_gen_mask = image_block_ids.ge(0).unsqueeze(-1)
            if bool(
                getattr(self.config, "vision_distill_transplant", False)
                or getattr(self.config, "native_image_rope", False)
            ):
                if image_block_ids is None or image_position_ids is None:
                    raise ValueError(
                        "vision distill transplant generation requires image block IDs "
                        "and image_position_ids"
                    )
                self._vision_mrope_gen_positions = build_mixed_mrope_position_ids(
                    mrope_scalar_position_ids, image_block_ids, image_position_ids
                )
            # Routed expert / LoRA (spec 2026-06-14; audio port 2026-07-15): stash a
            # one-shot prefill routing mask so generation routes the modality tokens
            # through the routed capacity (forward consumes it by shape-match, like
            # _xmodal_gen_mask). Decode steps emit text tokens -> shared path, correct
            # by construction.
            route_img = bool(getattr(self.config, "visual_expert", False)) or bool(
                getattr(self.config, "visual_expert_lora", False)
            )
            route_aud = bool(getattr(self.config, "audio_expert_lora", False))
            if (route_img and image_block_ids is not None) or (
                route_aud and audio_block_ids is not None
            ):
                # Route the active modality's positions at prefill: image patches (+
                # learnable-query positions; query_block_ids is None unless
                # learnable_query is on) and/or audio soft tokens. NOTE: applying the
                # routed LoRA at generation is load-bearing — without this mask the
                # routed forward sees _visual_mask=None and runs the FROZEN BASE LM, so
                # captions look degenerate (the nepacap 2026-07-13 vision fix; the audio
                # LoRA is wired here from the start so it never hits that trap).
                ref = image_block_ids if image_block_ids is not None else audio_block_ids
                routed = torch.zeros_like(ref, dtype=torch.bool)
                if route_img and image_block_ids is not None:
                    routed = routed | (image_block_ids >= 0)
                    if query_block_ids is not None and xmodal_mode != "internal_query":
                        routed = routed | (query_block_ids >= 0)
                if route_aud and audio_block_ids is not None:
                    routed = routed | (audio_block_ids >= 0)
                self._ve_gen_mask = routed.unsqueeze(-1).to(inputs_embeds.dtype)
            if getattr(self.model, "image_depth_router", None) is not None:
                if image_block_ids is None:
                    raise ValueError("image router generation requires image block IDs")
                self._image_router_gen_rows = image_block_ids.ge(0)
            if bool(getattr(self.config, "text_query_lora", False)):
                if image_block_ids is None:
                    raise ValueError("text-query LoRA generation requires image block IDs")
                self._text_query_gen_image_mask = (
                    (image_block_ids >= 0).unsqueeze(-1).to(inputs_embeds.dtype)
                )
            if (
                bool(getattr(self.config, "cross_modal_value_adapter", False))
                or bool(getattr(self.config, "edge_read_adapter", False))
                or bool(getattr(self.config, "separate_image_reader", False))
                or bool(getattr(self.config, "visual_expert_role_separated_attention", False))
                or str(getattr(self.config, "source_routed_attention_mode", "none")) != "none"
            ):
                if image_block_ids is None:
                    raise ValueError("cross-modal read adapter generation requires image block IDs")
                self._cross_modal_value_gen_image_mask = (
                    (image_block_ids >= 0).unsqueeze(-1).to(inputs_embeds.dtype)
                )
            if getattr(self, "visual_residual_bridge", None) is not None:
                if image_block_ids is None:
                    raise ValueError("visual residual bridge generation requires image block IDs")
                self._visual_bridge_gen_mask = (
                    (image_block_ids >= 0).unsqueeze(-1).to(inputs_embeds.dtype)
                )
            if (
                not self.training
                and str(getattr(self.config, "self_distill_eval_path", "single")) == "two_pass"
                and images is not None
            ):
                # Arm S's two-pass path: forward() runs the single pass and the second
                # pass at the prefill, and the decode steps on the second pass alone.
                if image_block_ids is None:
                    raise ValueError("two-pass generation requires image block IDs")
                self._self_distill_gen_image_rows = image_block_ids
        else:
            inputs_embeds = self.get_input_embeddings()(inputs)

        self._deepstack_generating = True
        try:
            return super(self.__class__, self).generate(
                inputs_embeds=inputs_embeds,
                attention_mask=attention_mask,
                position_ids=position_ids,
                **kwargs,
            )
        finally:
            self._deepstack_generating = False
            self._deepstack_source = None
            dual = getattr(self.model, "dual_image_stream", None)
            if dual is not None:
                dual.clear()
            # img2q_window stashes a per-layer 4D mask on each in-window
            # attention module (install_xmodal_masks). It persists on the module
            # after generate() returns; a later generation whose prompt matches
            # the stale length could re-trigger sdpa_xmodal_forward's shape guard
            # and reuse it. Clear all per-layer + one-shot xmodal / visual-expert
            # state so nothing leaks across generations.
            for layer in self.model.layers:
                if getattr(layer.self_attn, "_xmodal_mask", None) is not None:
                    layer.self_attn._xmodal_mask = None
                layer.self_attn._xmodal_blocked_image_keys = None
                layer.self_attn._xmodal_text_image_bias = None
            self._xmodal_gen_mask = None
            self._ve_gen_mask = None
            self._set_visual_mask(None)
            self._set_visual_source(None)
            self._delayed_vision_entry_gen_mask = None
            self._set_delayed_vision_entry_mask(None)
            self._text_query_gen_image_mask = None
            self._cross_modal_value_gen_image_mask = None
            self._visual_bridge_gen_mask = None
            self._set_visual_bridge_mask(None)
            self._set_cross_modal_value_image_mask(None, clear_cache=True)
            self._vision_mrope_gen_positions = None
            self._set_mrope_positions(None)
            self._image_router_gen_rows = None
            self._self_distill_gen_image_rows = None
            for reader in self_distill_reader_attentions(self):
                reader._self_distill_reader_cached_keys = None
            self._self_distill_cut_record = None
            image_router = getattr(self.model, "image_depth_router", None)
            if image_router is not None:
                image_router.begin(None)

    @override
    def prepare_inputs_for_generation(
        self: Any,
        input_ids: Tensor,
        past_key_values: list[FloatTensor] | None = None,
        inputs_embeds: Tensor | None = None,
        **kwargs: Any,
    ):
        images = kwargs.pop("images", None)
        image_sizes = kwargs.pop("image_sizes", None)
        image_position_ids = kwargs.pop("image_position_ids", None)
        pixel_attention_mask = kwargs.pop("pixel_attention_mask", None)
        spatial_shapes = kwargs.pop("spatial_shapes", None)
        audios = kwargs.pop("audios", None)
        inputs = super(self.__class__, self).prepare_inputs_for_generation(
            input_ids,
            past_key_values=past_key_values,
            inputs_embeds=inputs_embeds,
            **kwargs,
        )
        # v5: the base prepare_inputs_for_generation only injects `cache_position`
        # for remote-code models, so it may be absent here. Pop with a default to
        # avoid KeyError; the VLM forward generates from inputs_embeds and does not
        # consume cache_position. Audit point #5.
        inputs.pop("cache_position", None)
        # v5: generate(..., stop_strings=..., tokenizer=...) leaks the tokenizer
        # into model_kwargs (generation/utils._sample has no explicit tokenizer
        # param, so it rides **model_kwargs into forward). Stock models absorb
        # it via forward(**kwargs); our explicit-signature forward must drop it.
        inputs.pop("tokenizer", None)
        inputs.pop("assistant_tokenizer", None)
        if images is not None:
            inputs["images"] = images
        if image_sizes is not None:
            inputs["image_sizes"] = image_sizes
        if image_position_ids is not None:
            inputs["image_position_ids"] = image_position_ids
        if pixel_attention_mask is not None:
            inputs["pixel_attention_mask"] = pixel_attention_mask
        if spatial_shapes is not None:
            inputs["spatial_shapes"] = spatial_shapes
        if audios is not None:
            inputs["audios"] = audios
        return inputs

    def encode_raw_patches(
        self: Any,
        images: list[Tensor] | Tensor,
        image_position_ids: list[Tensor] | Tensor | None,
    ) -> list[Tensor]:
        """Encoder-free image path (gemma4_unified-style; vision_model is None).

        `images` are per-image raw patch tensors (N_i, patch_dim) produced by
        RawImageProcessor — N_i varies with aspect ratio — with matching
        (N_i, 2) integer XY coordinates in `image_position_ids` (the spatial
        information lives ONLY in these coordinates; the LM uses plain 1D RoPE).
        All images are packed into one connector call and split back, so the
        cost is a single matmul regardless of batch composition.

        Returns a list of per-image features (N_i, text_hidden) — the same
        per-image layout that prepare_inputs_labels_for_multimodal consumes.
        """
        if isinstance(images, Tensor):
            images = [images]
        if isinstance(image_position_ids, Tensor):
            image_position_ids = [image_position_ids]
        if image_position_ids is None or len(image_position_ids) != len(images):
            raise ValueError(
                "encode_raw_patches: the encoder-free path requires one image_position_ids "
                f"tensor per image, got {0 if image_position_ids is None else len(image_position_ids)} "
                f"for {len(images)} image(s). RawImageProcessor produces them together; make sure "
                "the dataset/collator forwards both lists."
            )
        split_sizes = [patches.shape[0] for patches in images]
        packed = torch.cat([patches.to(self.device) for patches in images], dim=0)
        positions = torch.cat([pos.to(self.device) for pos in image_position_ids], dim=0)
        features = self.model.connector(packed, positions, split_sizes)
        # Fresh builds attach the connector after HF has cast the pretrained LM,
        # so its parameters can remain fp32 while the token embeddings are bf16.
        # Autocast normally hides that storage-dtype difference during training,
        # but plain inference would splice fp32 image rows into bf16 text rows and
        # promote the whole sequence to fp32, which the bf16 decoder rejects.
        features = features.to(self.model.embed_tokens.weight.dtype)
        pre_rows = getattr(self.model.connector.projection_layer, "_last_pre_context_rows", None)
        if pre_rows is not None:
            self._last_preconnector_features = list(torch.split(pre_rows, split_sizes, dim=0))
        pre_steps = getattr(self.model.connector.projection_layer, "_last_pre_context_steps", None)
        if pre_steps is not None:
            self._last_preconnector_step_features = [
                list(torch.split(step, split_sizes, dim=0)) for step in pre_steps
            ]
        features_list = list(torch.split(features, split_sizes, dim=0))
        # Visual-prefix stack (spec 2026-06-14): grow features with K dedicated
        # bidirectional layers per image before they enter the shared LLM.
        prefix = getattr(self.model, "visual_prefix", None)
        if prefix is not None:
            features_list = prefix(features_list)
        if (
            bool(getattr(self.config, "shared_image_preparation", False))
            or str(getattr(self.config, "source_conditional_precomputed_source", "none")) != "none"
            or getattr(self.model, "read_depth_mixer", None) is not None
        ):
            features_list = self.prepare_images_with_shared_backbone(
                features_list, image_position_ids
            )
        return features_list

    def prepare_images_with_shared_backbone(self, features, positions):
        """One image-only pass through the SAME stack, before normal splicing.

        Normalize each mature row back to its connector-input RMS to avoid
        injecting final-layer amplitude at layer 1. Caption-pass retention is
        unchanged. Precomputed sources (N4) and the learned read depth (SMA-56)
        instead keep every depth for the caption pass's image reads.
        """
        source_mode = str(getattr(self.config, "source_conditional_precomputed_source", "none"))
        read_depth = getattr(self.model, "read_depth_mixer", None)
        precompute = source_mode != "none" or read_depth is not None
        if precompute and self.training and getattr(self.model, "gradient_checkpointing", False):
            raise ValueError("precomputed sources do not support backbone checkpoint replay")
        packed, keep, sizes, mature = run_image_only_backbone(
            self, features, positions, all_depths=precompute
        )
        if read_depth is not None:
            read_depth.set_sources(torch.stack(mature)[:, keep])
            return features
        if precompute:
            for index, layer in enumerate(self.model.layers):
                depth = (
                    index
                    if source_mode == "same"
                    else len(self.model.layers)
                    if source_mode == "final"
                    else min(2 * (index + 1), len(self.model.layers))
                )
                layer.self_attn._source_precomputed_state = mature[depth][keep]
            return features
        scale = packed.float().square().mean(-1, keepdim=True).clamp_min(1e-12).sqrt()
        rms = mature.float().square().mean(-1, keepdim=True).clamp_min(1e-12).sqrt()
        mature = (mature.float() * (scale / rms)).to(packed.dtype)
        return [mature[index, :size] for index, size in enumerate(sizes)]

    def encode_raw_audio(
        self: Any,
        audios: list[Tensor] | Tensor,
    ) -> list[Tensor]:
        """Encoder-free audio path (gemma4_unified-style).

        `audios` are per-audio raw waveform-frame tensors (T_i, samples_per_token)
        from Gemma4UnifiedAudioFeatureExtractor — T_i varies with duration
        (1 frame = 40ms @ 16kHz for the default 640). No position ids: audio is
        a 1D sequence, frame order in the text sequence is all the position
        information there is (gemma4_unified gives audio no positional embedding
        either). Packed into one connector call and split back, symmetric with
        encode_raw_patches.

        Returns a list of per-audio features (T_i, text_hidden).
        """
        if self.model.audio_connector is None:
            raise ValueError(
                "encode_raw_audio: audios were provided but this model has no audio "
                "pathway. Enable it via the model yaml audio section (audio.enabled: true) "
                "so load_model builds the audio connector."
            )
        if isinstance(audios, Tensor):
            audios = [audios]
        # mel_patch declares per_audio: the conv time-reduction must see one
        # clip's frames at a time (a conv window must never straddle two clips),
        # and each clip's reduced token count is ceil(T/r), so packing +
        # splitting by pre-reduction sizes would not line up. Call the connector
        # once per clip. Every clip — including the zero-frame dummy — flows
        # through the connector, so its params stay in the autograd graph each
        # step (the dummy's output is later spliced zero-width -> exact-zero
        # gradient, the DeepSpeed/DDP unused-parameter guard).
        if getattr(self.model.audio_connector, "per_audio", False):
            return [self.model.audio_connector(frames.to(self.device)) for frames in audios]
        # raw_waveform: pure per-frame linear, so pack all clips into one matmul
        # and split back (one output row per input frame).
        split_sizes = [frames.shape[0] for frames in audios]
        packed = torch.cat([frames.to(self.device) for frames in audios], dim=0)
        features = self.model.audio_connector(packed)
        return list(torch.split(features, split_sizes, dim=0))

    def encode_images_raw(
        self: Any,
        images: Tensor,
        pixel_attention_mask: Tensor | None = None,
        spatial_shapes: Tensor | None = None,
    ) -> tuple[list[Tensor] | Tensor, Any]:
        """Encode images using vision model only, without connector."""
        if (pixel_attention_mask is None) != (spatial_shapes is None):
            raise ValueError("pixel_attention_mask and spatial_shapes must be provided together")
        output_layer = int(self.config.vision_config.output_layer)
        vision_kwargs: dict[str, Any] = {
            "output_hidden_states": not (pixel_attention_mask is not None and output_layer == -1)
        }
        if pixel_attention_mask is not None:
            vision_kwargs["pixel_attention_mask"] = pixel_attention_mask
            vision_kwargs["spatial_shapes"] = spatial_shapes
        outputs = self.model.vision_model(images, **vision_kwargs)
        if pixel_attention_mask is not None and output_layer == -1:
            # SigLIP2's last_hidden_state includes its trained post-layernorm;
            # requesting every intermediate state here would also retain 27
            # unnecessary outputs through the caption forward.
            hidden_states = outputs.last_hidden_state.to(images.dtype)
        else:
            hidden_states = outputs.hidden_states[output_layer].to(images.dtype)
        if pixel_attention_mask is not None or self.config.vision_config.use_all_tokens:
            image_features = hidden_states
        elif self.config.vision_config.use_cls_token:
            if "siglip" in self.config.vision_config.hf_name:
                image_features = outputs.pooler_output.unsqueeze(1)
            else:
                image_features = hidden_states[:, 0:1]
        else:
            image_features = hidden_states[:, 1:]
        image_features = self.model.connector(image_features)
        return image_features, outputs

    def encode_images(
        self: Any,
        images: list[Tensor] | Tensor,
        pixel_attention_mask: list[Tensor] | Tensor | None = None,
        spatial_shapes: list[Tensor] | Tensor | None = None,
    ):
        if images is None:  # pyright: ignore[reportUnnecessaryComparison]
            image_features = None
            outputs = None
            print("Images are None in this batch, training on text only.")
        elif pixel_attention_mask is not None or spatial_shapes is not None:
            if pixel_attention_mask is None or spatial_shapes is None:
                raise ValueError(
                    "SigLIP2 packed images require both pixel_attention_mask and spatial_shapes"
                )
            packed_images = torch.stack(images) if isinstance(images, list) else images
            packed_masks = (
                torch.stack(pixel_attention_mask)
                if isinstance(pixel_attention_mask, list)
                else pixel_attention_mask
            )
            packed_shapes = (
                torch.stack(spatial_shapes) if isinstance(spatial_shapes, list) else spatial_shapes
            )
            if packed_images.ndim == 2:
                packed_images = packed_images.unsqueeze(0)
            if packed_masks.ndim == 1:
                packed_masks = packed_masks.unsqueeze(0)
            if packed_shapes.ndim == 1:
                packed_shapes = packed_shapes.unsqueeze(0)
            if not (
                packed_images.shape[:2] == packed_masks.shape
                and packed_images.shape[0] == packed_shapes.shape[0]
                and packed_shapes.shape[1:] == (2,)
            ):
                raise ValueError(
                    "invalid SigLIP2 packed batch: images="
                    f"{tuple(packed_images.shape)}, mask={tuple(packed_masks.shape)}, "
                    f"spatial_shapes={tuple(packed_shapes.shape)}"
                )
            image_features, outputs = self.encode_images_raw(
                packed_images, packed_masks.bool(), packed_shapes.long()
            )
            # Never splice NaFlex's right-padding rows into the language model.
            image_features = unpad_image_rows(
                image_features,
                packed_masks.bool(),
                by_slice=bool(getattr(self.config, "slice_image_padding", False)),
            )
        elif isinstance(images, list) or images.ndim == 5:
            if isinstance(images, list):
                images = [x.unsqueeze(0) if x.ndim == 3 else x for x in images]  # pyright: ignore
            concat_images = torch.cat([image for image in images], dim=0)  # pyright: ignore
            image_features, outputs = self.encode_images_raw(concat_images)
            split_sizes = [image.shape[0] for image in images]  # pyright: ignore
            image_features: tuple[Tensor, ...] = torch.split(image_features, split_sizes, dim=0)  # pyright: ignore
            image_features = [x.flatten(0, 1) for x in image_features]  # pyright: ignore
        else:
            image_features, outputs = self.encode_images_raw(images)

        return image_features, outputs

    def unpad_image(self: Any, tensor: Tensor, original_size: tuple[int, int]) -> Tensor:
        """
        Unpads a PyTorch tensor of a padded and resized image.

        Args:
        tensor (torch.Tensor): The image tensor, assumed to be in CxHxW format.
        original_size (tuple): The original size of PIL image (width, height).

        Returns:
        torch.Tensor: The unpadded image tensor.
        """
        original_width, original_height = original_size
        current_height, current_width = tensor.shape[1:]

        original_aspect_ratio = original_width / original_height
        current_aspect_ratio = current_width / current_height

        if original_aspect_ratio > current_aspect_ratio:
            scale_factor = current_width / original_width
            new_height = int(original_height * scale_factor)
            padding = (current_height - new_height) // 2
            unpadded_tensor = tensor[:, padding : current_height - padding, :]
        else:
            scale_factor = current_height / original_height
            new_width = int(original_width * scale_factor)
            padding = (current_width - new_width) // 2
            unpadded_tensor = tensor[:, :, padding : current_width - padding]

        return unpadded_tensor

    def prepare_inputs_labels_for_multimodal(
        self: Any,
        input_ids: Tensor | None = None,
        position_ids: LongTensor | None = None,
        attention_mask: Tensor | None = None,
        past_key_values: list[FloatTensor] | None = None,
        labels: LongTensor | None = None,
        image_features: Tensor | None = None,
        audio_features: list[Tensor] | None = None,
        with_image_block_ids: bool = False,
    ) -> tuple[
        Tensor | None,
        LongTensor | None,
        Tensor | None,
        list[FloatTensor] | None,
        Tensor | None,
        LongTensor | None,
        LongTensor | None,
        LongTensor | None,
        LongTensor | None,
    ]:
        # The `past_key_values is not None` guard is load-bearing: a bare-<image>
        # prefill is [[-200]] (shape[1]==1) with past_key_values None, so without
        # the guard this branch fires at prefill too and drops the image, making
        # generate() run blind. Only genuine cached decode steps (shape[1]==1 AND
        # past_key_values present) should skip the re-splice — do NOT simplify
        # back to `or input_ids.shape[1] == 1`. The 9th return value is
        # audio_block_ids (audio analog of image_block_ids; None here / when not
        # requested), routing the audio LoRA to the spliced audio soft tokens.
        if (image_features is None and audio_features is None) or (
            input_ids.shape[1] == 1 and past_key_values is not None
        ):  # pyright: ignore
            return (
                input_ids,
                position_ids,
                attention_mask,
                past_key_values,
                None,
                labels,
                None,
                None,
                None,
            )

        # Let's just add dummy tensors if they do not exist,
        # it is a headache to deal with None all the time.
        # But it is not ideal, and if you have a better idea,
        # please open an issue / submit a PR, thanks.
        _labels = labels
        _position_ids = position_ids
        _attention_mask = attention_mask
        if attention_mask is None:
            attention_mask = torch.ones_like(input_ids, dtype=torch.bool)
        else:
            attention_mask = attention_mask.bool()
        if position_ids is None:
            position_ids = torch.arange(
                0,
                input_ids.shape[1],  # pyright: ignore
                dtype=torch.long,
                device=input_ids.device,  # pyright: ignore
            )
        if labels is None:
            labels = torch.full_like(input_ids, self.config.ignore_index)  # pyright: ignore

        # remove the padding using attention_mask -- FIXME
        _input_ids = input_ids
        input_ids = [
            cur_input_ids[cur_attention_mask]
            for cur_input_ids, cur_attention_mask in zip(input_ids, attention_mask, strict=False)
        ]  # pyright: ignore
        labels = [
            cur_labels[cur_attention_mask]
            for cur_labels, cur_attention_mask in zip(labels, attention_mask, strict=False)
        ]  # pyright: ignore

        # Modality registry: placeholder token id -> (feature list, cursor).
        # Cursors are shared across the batch loop: features are ordered exactly
        # as their placeholders appear across the batch, plus one dummy entry per
        # sample that lacks the modality (consumed zero-width below — the LLaVA
        # deepspeed trick: the connector already ran on the dummy during the
        # encode phase, so its parameters stay in the graph every step).
        modality_features: dict[int, tuple[Any, list[int]]] = {}
        if image_features is not None:
            modality_features[self.config.image_token_index] = (image_features, [0])
        if audio_features is not None:
            modality_features[getattr(self.config, "audio_token_index", -201)] = (
                audio_features,
                [0],
            )
        # Learnable queries (BREEN port, spec 2026-06-24): register the query
        # Parameter as a modality so the existing splice inserts one query block
        # per "<query>" placeholder, tags it (query_block_ids below), and
        # label-masks it (excluded from CE) for free. The SAME Parameter is reused
        # for every block (broadcast); the list only needs enough references to
        # cover one per placeholder plus one zero-width dummy per query-free row.
        # The query cursor walks in lockstep with the image cursor (one query per
        # image, query-free rows consume an image dummy too), so a query block's
        # feature_index equals its image's index into distill_images.
        query_token_index = int(getattr(self.config, "query_token_index", -202))
        learnable_query = getattr(self, "learnable_query", None)
        if learnable_query is not None:
            n_q = sum(int((row == query_token_index).sum()) for row in input_ids)
            modality_features[query_token_index] = (
                [learnable_query] * (n_q + len(input_ids)),
                [0],
            )

        new_input_embeds = []
        new_labels = []
        # Visual-aux block-id tracking (spec 2026-06-06 §3.2): which spliced
        # positions belong to which image (flat batch-cursor index). Built only
        # on request so the baseline assembly loop stays byte-identical.
        new_image_block_ids: list[Tensor] | None = [] if with_image_block_ids else None
        # Query block-id tracking (BREEN port): which spliced positions are query
        # rows of which block (the query cursor index, == its image index). Same
        # request gate; -1 everywhere that is not a query. Routed to the visual
        # expert and gathered by the breen distill loss.
        new_query_block_ids: list[Tensor] | None = [] if with_image_block_ids else None
        # Audio block-id tracking (audio port of nepacap F1): which spliced positions
        # are AUDIO soft tokens (feature-cursor index; -1 elsewhere), the audio analog
        # of new_image_block_ids. Same request gate; routes the audio LoRA in the
        # causal forward / generate (audio_block_ids >= 0). All -1 for vision-only rows.
        new_audio_block_ids: list[Tensor] | None = [] if with_image_block_ids else None
        for batch_idx, cur_input_ids in enumerate(input_ids):
            is_mm_token = torch.zeros_like(cur_input_ids, dtype=torch.bool)
            for token_index in modality_features:
                is_mm_token |= cur_input_ids == token_index
            mm_positions: list[int] = torch.where(is_mm_token)[0].tolist()

            # Zero-width dummy consumption for modalities absent from this row.
            absent_dummies = []
            for token_index, (features, cursor) in modality_features.items():
                if not bool((cur_input_ids == token_index).any()):
                    absent_dummies.append(features[cursor[0]][0:0])
                    cursor[0] += 1

            if len(mm_positions) == 0:
                cur_input_embeds_1 = self.get_input_embeddings()(cur_input_ids)
                cur_input_embeds = torch.cat([cur_input_embeds_1, *absent_dummies], dim=0)
                new_input_embeds.append(cur_input_embeds)
                new_labels.append(labels[batch_idx])  # pyright: ignore
                if new_image_block_ids is not None:
                    new_image_block_ids.append(
                        torch.full_like(labels[batch_idx], -1)  # pyright: ignore
                    )
                if new_query_block_ids is not None:
                    new_query_block_ids.append(
                        torch.full_like(labels[batch_idx], -1)  # pyright: ignore
                    )
                if new_audio_block_ids is not None:
                    new_audio_block_ids.append(
                        torch.full_like(labels[batch_idx], -1)  # pyright: ignore
                    )
                continue

            # Split the row into text segments around the (interleaved) modality
            # placeholders, embed all text in one lookup, then re-assemble with
            # each placeholder replaced by its modality's next feature block.
            boundaries = [-1] + mm_positions + [cur_input_ids.shape[0]]
            cur_input_ids_segments = []
            cur_labels = labels[batch_idx]  # pyright: ignore
            cur_labels_segments = []
            for i in range(len(boundaries) - 1):
                cur_input_ids_segments.append(cur_input_ids[boundaries[i] + 1 : boundaries[i + 1]])
                cur_labels_segments.append(cur_labels[boundaries[i] + 1 : boundaries[i + 1]])
            split_sizes = [x.shape[0] for x in cur_labels_segments]
            cur_input_embeds = self.get_input_embeddings()(torch.cat(cur_input_ids_segments))
            text_segment_embeds = torch.split(cur_input_embeds, split_sizes, dim=0)
            cur_new_input_embeds = []
            cur_new_labels = []
            cur_new_block_ids: list[Tensor] = []
            cur_new_query_ids: list[Tensor] = []
            cur_new_audio_ids: list[Tensor] = []

            for i in range(len(mm_positions) + 1):
                cur_new_input_embeds.append(text_segment_embeds[i])
                cur_new_labels.append(cur_labels_segments[i])
                if new_image_block_ids is not None:
                    cur_new_block_ids.append(torch.full_like(cur_labels_segments[i], -1))
                if new_query_block_ids is not None:
                    cur_new_query_ids.append(torch.full_like(cur_labels_segments[i], -1))
                if new_audio_block_ids is not None:
                    cur_new_audio_ids.append(torch.full_like(cur_labels_segments[i], -1))
                if i < len(mm_positions):
                    token_index = int(cur_input_ids[mm_positions[i]].item())
                    features, cursor = modality_features[token_index]
                    feature_index = cursor[0]
                    cur_features = features[feature_index]
                    cursor[0] += 1
                    cur_new_input_embeds.append(cur_features)
                    cur_new_labels.append(
                        torch.full(
                            (cur_features.shape[0],),
                            self.config.ignore_index,
                            device=cur_labels.device,
                            dtype=cur_labels.dtype,
                        )
                    )
                    if new_image_block_ids is not None:
                        cur_new_block_ids.append(
                            torch.full(
                                (cur_features.shape[0],),
                                feature_index
                                if token_index == self.config.image_token_index
                                else -1,
                                device=cur_labels.device,
                                dtype=cur_labels.dtype,
                            )
                        )
                    if new_query_block_ids is not None:
                        cur_new_query_ids.append(
                            torch.full(
                                (cur_features.shape[0],),
                                feature_index if token_index == query_token_index else -1,
                                device=cur_labels.device,
                                dtype=cur_labels.dtype,
                            )
                        )
                    if new_audio_block_ids is not None:
                        audio_token_index = int(getattr(self.config, "audio_token_index", -201))
                        cur_new_audio_ids.append(
                            torch.full(
                                (cur_features.shape[0],),
                                feature_index if token_index == audio_token_index else -1,
                                device=cur_labels.device,
                                dtype=cur_labels.dtype,
                            )
                        )

            cur_new_input_embeds = [x.to(self.device) for x in cur_new_input_embeds]
            cur_new_input_embeds.extend(absent_dummies)

            cur_new_input_embeds = torch.cat(cur_new_input_embeds)
            cur_new_labels = torch.cat(cur_new_labels)

            new_input_embeds.append(cur_new_input_embeds)
            new_labels.append(cur_new_labels)
            if new_image_block_ids is not None:
                new_image_block_ids.append(torch.cat(cur_new_block_ids))
            if new_query_block_ids is not None:
                new_query_block_ids.append(torch.cat(cur_new_query_ids))
            if new_audio_block_ids is not None:
                new_audio_block_ids.append(torch.cat(cur_new_audio_ids))

        # Truncate sequences to max length as image embeddings can make the sequence longer
        tokenizer_model_max_length = self.config.max_seq_length
        if tokenizer_model_max_length is not None:
            new_input_embeds = [x[:tokenizer_model_max_length] for x in new_input_embeds]
            new_labels = [x[:tokenizer_model_max_length] for x in new_labels]
            if new_image_block_ids is not None:
                new_image_block_ids = [x[:tokenizer_model_max_length] for x in new_image_block_ids]
            if new_query_block_ids is not None:
                new_query_block_ids = [x[:tokenizer_model_max_length] for x in new_query_block_ids]
            if new_audio_block_ids is not None:
                new_audio_block_ids = [x[:tokenizer_model_max_length] for x in new_audio_block_ids]

        # Combine them
        max_len = max(x.shape[0] for x in new_input_embeds)
        batch_size = len(new_input_embeds)

        new_input_embeds_padded = []
        new_labels_padded = torch.full(
            (batch_size, max_len),
            self.config.ignore_index,
            dtype=new_labels[0].dtype,
            device=new_labels[0].device,
        )
        image_block_ids_padded = (
            torch.full(
                (batch_size, max_len),
                -1,
                dtype=new_labels[0].dtype,
                device=new_labels[0].device,
            )
            if new_image_block_ids is not None
            else None
        )
        query_block_ids_padded = (
            torch.full(
                (batch_size, max_len),
                -1,
                dtype=new_labels[0].dtype,
                device=new_labels[0].device,
            )
            if new_query_block_ids is not None
            else None
        )
        audio_block_ids_padded = (
            torch.full(
                (batch_size, max_len),
                -1,
                dtype=new_labels[0].dtype,
                device=new_labels[0].device,
            )
            if new_audio_block_ids is not None
            else None
        )
        attention_mask = torch.zeros(
            (batch_size, max_len), dtype=attention_mask.dtype, device=attention_mask.device
        )
        position_ids = torch.zeros(
            (batch_size, max_len),
            dtype=position_ids.dtype,  # pyright: ignore
            device=position_ids.device,  # pyright: ignore
        )  # pyright: ignore

        for i, (cur_new_embed, cur_new_labels) in enumerate(
            zip(new_input_embeds, new_labels, strict=False)
        ):
            cur_len = cur_new_embed.shape[0]
            if self.config.padding_side == "left":
                new_input_embeds_padded.append(
                    torch.cat(
                        (
                            torch.zeros(
                                (max_len - cur_len, cur_new_embed.shape[1]),
                                dtype=cur_new_embed.dtype,
                                device=cur_new_embed.device,
                            ),
                            cur_new_embed,
                        ),
                        dim=0,
                    )
                )
                if cur_len > 0:
                    new_labels_padded[i, -cur_len:] = cur_new_labels
                    if image_block_ids_padded is not None:
                        image_block_ids_padded[i, -cur_len:] = new_image_block_ids[i]
                    if query_block_ids_padded is not None:
                        query_block_ids_padded[i, -cur_len:] = new_query_block_ids[i]
                    if audio_block_ids_padded is not None:
                        audio_block_ids_padded[i, -cur_len:] = new_audio_block_ids[i]
                    attention_mask[i, -cur_len:] = True
                    position_ids[i, -cur_len:] = torch.arange(  # pyright: ignore
                        0,
                        cur_len,
                        dtype=position_ids.dtype,  # pyright: ignore
                        device=position_ids.device,  # pyright: ignore
                    )
            else:
                new_input_embeds_padded.append(
                    torch.cat(
                        (
                            cur_new_embed,
                            torch.zeros(
                                (max_len - cur_len, cur_new_embed.shape[1]),
                                dtype=cur_new_embed.dtype,
                                device=cur_new_embed.device,
                            ),
                        ),
                        dim=0,
                    )
                )
                if cur_len > 0:
                    new_labels_padded[i, :cur_len] = cur_new_labels
                    if image_block_ids_padded is not None:
                        image_block_ids_padded[i, :cur_len] = new_image_block_ids[i]
                    if query_block_ids_padded is not None:
                        query_block_ids_padded[i, :cur_len] = new_query_block_ids[i]
                    if audio_block_ids_padded is not None:
                        audio_block_ids_padded[i, :cur_len] = new_audio_block_ids[i]
                    attention_mask[i, :cur_len] = True
                    position_ids[i, :cur_len] = torch.arange(  # pyright: ignore
                        0,
                        cur_len,
                        dtype=position_ids.dtype,  # pyright: ignore
                        device=position_ids.device,  # pyright: ignore
                    )

        new_input_embeds = torch.stack(new_input_embeds_padded, dim=0)

        if _labels is None:
            new_labels = None
        else:
            new_labels = new_labels_padded

        if _attention_mask is None:
            attention_mask = None
        else:
            attention_mask = attention_mask.to(dtype=_attention_mask.dtype)

        if _position_ids is None:
            position_ids = None

        if getattr(self.config, "deepstack_layers", []):
            if image_block_ids_padded is None:
                raise ValueError("DeepStack requires image block IDs")
            self._deepstack_source = new_input_embeds * image_block_ids_padded.ge(0).unsqueeze(-1)

        return (  # pyright: ignore
            None,
            position_ids,
            attention_mask,
            past_key_values,
            new_input_embeds,
            new_labels,
            image_block_ids_padded,
            query_block_ids_padded,
            audio_block_ids_padded,
        )

    def _set_visual_mask(self: Any, mask: Tensor | None) -> None:
        """Stash the per-token image mask (B, N, 1) on every routed visual-expert
        sublayer (FFN mlp + norm + attention projections) so _routed_expert_forward
        can blend text/visual outputs. No-op unless experts are installed
        (install_visual_experts populated the list). Sublayers that route by rows
        (trainer.routed_expert_rows) also get the mask's row permutation,
        computed once here, outside any compiled layer; a mask stashed any other
        way does not match it, so those sublayers fall back to running both
        experts on every row."""
        modules = getattr(self.model, "_visual_routed_modules", None)
        if modules:
            route = None
            for module in modules:
                module._visual_mask = mask
                if getattr(module, "_route_by_rows", False):
                    if route is None and mask is not None:
                        route = visual_row_route(mask)
                    module._visual_row_route = route

    def _set_delayed_vision_entry_mask(self: Any, mask: Tensor | None) -> None:
        """Identity-hold external image rows before their configured entry layer."""
        if str(getattr(self.config, "cross_modal_mask_mode", "none")) != "delayed_vision":
            return
        install_delayed_vision_entry_hooks(self)
        fusion_start = int(getattr(self.config, "cross_modal_text_fusion_start_layer", 1) or 1)
        for idx, layer in enumerate(self.model.layers):
            layer._delayed_vision_entry_mask = mask if idx < fusion_start - 1 else None

    def _set_text_query_image_mask(self: Any, mask: Tensor | None) -> None:
        """Stash image rows on every Q-only text adapter.

        The adapter forward takes the complement at prefill. A ``None`` mask is
        reserved for text-only and cached-decode calls, where every row is text.
        """
        modules = getattr(self.model, "_text_query_lora_modules", None)
        if modules:
            for module in modules:
                module._text_query_image_mask = mask

    def _set_cross_modal_value_image_mask(
        self: Any, mask: Tensor | None, *, clear_cache: bool = False
    ) -> None:
        """Stash current image rows and optionally clear generation mask caches."""
        modules = getattr(self.model, "_cross_modal_value_adapter_modules", None)
        if modules:
            for module in modules:
                module._cross_modal_value_image_mask = mask
                if clear_cache:
                    module._cross_modal_value_cached_key_mask = None
                    module._edge_read_cached_keys = None
                    module._edge_read_cached_values = None
                    module._role_separated_writer_cached_keys = None
                    module._role_separated_writer_cached_values = None
                    module._separate_image_reader_cached_keys = None
                    module._separate_image_reader_cached_values = None

    def _set_visual_bridge_mask(self: Any, mask: Tensor | None) -> None:
        """Stash the exact image-row mask on the layer-boundary bridge."""
        bridge = getattr(self, "visual_residual_bridge", None)
        if bridge is not None:
            bridge._visual_mask = mask

    def _set_visual_source(self: Any, source: Tensor | None) -> None:
        """Stash the original spliced native sequence for input-conditioned LoRA.

        This turns per-layer K/V adapters into compact deep visual memories:
        every layer projects the same native interface rows rather than requiring
        the rows to survive the frozen reader's evolving hidden geometry.
        """
        modules = getattr(self.model, "_visual_routed_modules", None)
        if modules:
            for module in modules:
                if getattr(module, "_visual_lora_input_conditioned", False):
                    module._visual_source = source

    def _build_generation_modules(self: Any, config: Any) -> None:
        """Text->image generation modules (spec 2026-06-20): an x-prediction
        head (hidden_size -> patch_dim) and an in-context timestep embedder.
        None unless config.generation (understanding-only carries no extra
        module; old checkpoints load unchanged). patch_dim reuses the connector
        patch space (vision_config.hidden_size). The x-head is zero-initialized
        on the fresh-build path by init_generation_modules (DiT zero final
        layer) — post_init/from_pretrained would otherwise random-init it."""
        if not getattr(config, "generation", False):
            self.gen_x_head = None
            self.gen_t_embed = None
            self.gen_patch_embed = None
            self.gen_patch_stats = None
            return
        hidden = int(config.hidden_size)
        self.gen_t_embed = GenTimestepEmbedder(hidden)
        # The embedder's first op is a per-patch LayerNorm, so the denoiser could
        # not see each noised patch's mean or contrast (half the target energy is
        # in per-patch means). This projection re-injects mean and log-std.
        # Checkpoints saved before it existed load without it (audit 3, 3.12 G1).
        self.gen_patch_stats = (
            nn.Linear(2, hidden) if bool(getattr(config, "generation_patch_stats", False)) else None
        )
        if bool(getattr(config, "generation_independent_embed", False)):
            # Generation owns its embedder + head at embed_patch_size (e.g. 16px:
            # 768-dim target, finer grid). Decoupled from the 48px understanding
            # connector — they share only the LLM backbone + visual-FFN expert.
            psz = int(getattr(config, "generation_embed_patch_size", 16))
            patch_dim = psz * psz * 3
            posemb = int(getattr(config, "generation_embed_posemb_size", 64))
            bottleneck = int(getattr(config, "generation_embed_bottleneck_dim", 0) or 0)
            self.gen_patch_embed = _RawPatchEmbedder(
                patch_dim=patch_dim,
                mm_embed_dim=hidden,
                posemb_size=posemb,
                text_hidden_size=hidden,
                bottleneck_dim=bottleneck if bottleneck > 0 else None,
            )
        else:
            # Legacy: reuse the connector's 48px patch space (vision hidden_size).
            patch_dim = int(config.vision_config.hidden_size)
            self.gen_patch_embed = None
        self.gen_x_head = nn.Linear(hidden, patch_dim)
        # Monotonic training-forward counter (persistent so resume keeps it past
        # the perceptual warmup). Counts micro-batch forwards == optimizer steps
        # at grad_accum=1.
        self.register_buffer("_gen_fwd_count", torch.zeros((), dtype=torch.long), persistent=True)
        # 2D (axial MRoPE) rotary for image tokens — replace the stock 1D RoPE.
        # Bit-identical for text/understanding (equal-axis MRoPE == 1D); image
        # tokens get true 2D positions via the stash in forward_generation.
        if bool(getattr(config, "generation_rope_2d", True)):
            base_rotary = getattr(getattr(self, "model", None), "rotary_emb", None)
            if base_rotary is not None and not isinstance(base_rotary, Gen2DRotaryEmbedding):
                self.model.rotary_emb = Gen2DRotaryEmbedding(base_rotary)

    def init_generation_modules(self: Any) -> None:
        """Fresh-build only: zero the x-prediction head (DiT zero final layer)
        so the model starts predicting a constant image and the early velocity
        field is well-behaved. No-op when generation is off."""
        head = getattr(self, "gen_x_head", None)
        if head is not None:
            nn.init.zeros_(head.weight)
            nn.init.zeros_(head.bias)
        stats = getattr(self, "gen_patch_stats", None)
        if stats is not None:
            # Starts as the plain embedder and learns how much statistics to add.
            nn.init.zeros_(stats.weight)
            nn.init.zeros_(stats.bias)

    def _set_mrope_positions(self: Any, pos: Tensor | None) -> None:
        """Stash (3,B,L) MRoPE positions on the 2D rotary so the next model
        forward rotates image tokens by their (h,w) grid coords. No-op unless
        the 2D rotary is installed (rope_2d). Cleared after the forward."""
        rot = getattr(getattr(self, "model", None), "rotary_emb", None)
        if isinstance(rot, Gen2DRotaryEmbedding):
            rot._mrope_positions = pos

    def _gen_patch_dim(self: Any) -> int:
        """Per-patch target dimension of the generation pathway: the independent
        embedder's embed_patch_size^2*3 when decoupled, else the connector's
        48px patch space (vision_config.hidden_size)."""
        cfg = self.config
        if bool(getattr(cfg, "generation_independent_embed", False)):
            psz = int(getattr(cfg, "generation_embed_patch_size", 16))
            return psz * psz * 3
        return int(cfg.vision_config.hidden_size)

    def _gen_embed(self: Any, flat_patches: Tensor, flat_pos: Tensor) -> Tensor:
        """Embed (noised) raw patches -> LM hidden via the generation embedder
        (independent 16px) or, legacy, the understanding connector (48px)."""
        embedder = getattr(self, "gen_patch_embed", None)
        if embedder is not None:
            hidden = embedder(flat_patches, flat_pos)
        else:
            hidden = self.model.connector(flat_patches, flat_pos)
        stats = getattr(self, "gen_patch_stats", None)
        if stats is not None:
            patches = flat_patches.float()
            mean = patches.mean(-1, keepdim=True)
            log_std = patches.var(-1, unbiased=False, keepdim=True).add(1e-5).sqrt().log()
            features = torch.cat([mean, log_std], dim=-1).to(stats.weight.dtype)
            hidden = hidden + stats(features).to(hidden.dtype)
        return hidden

    def _generation_rng(self: Any, device: torch.device) -> torch.Generator:
        """Per-rank, per-microbatch generator for timesteps, noise and label drop.

        Every rank seeds the global RNG identically, so drawing from it gave all
        data-parallel ranks the same t, noise and drop mask (a 64-sample global
        batch held 8 distinct draws). Seeding from (seed, rank, persistent forward
        counter) keeps the draws distinct across ranks and exact across resumes
        (audit 3, section 3.12 G2).
        """
        rank = (
            torch.distributed.get_rank()
            if torch.distributed.is_available() and torch.distributed.is_initialized()
            else 0
        )
        seed = int(getattr(self.config, "generation_seed", 0) or 0)
        step = int(getattr(self, "_gen_fwd_count", 0))
        generator = torch.Generator(device=device)
        generator.manual_seed(((seed * 1_000_003 + rank) * 1_000_003 + step) % (2**63))
        return generator

    def forward_generation(
        self: Any,
        input_ids: Tensor,
        attention_mask: Tensor | None,
        target_patches: Tensor,
        image_position_ids: Tensor,
    ) -> CausalLMOutputWithPast:
        """Flow-matching (x-prediction + v-loss) forward for text->image
        generation. Sequence = [text | timestep token | noised image patches];
        bidirectional prefix-LM mask; image tokens route through the visual FFN
        expert; loss is v-space MSE at the image positions (the trailing N
        tokens). No text CE, no autoregressive splice."""
        cfg = self.config
        image_routed = bool(getattr(cfg, "visual_expert", False)) or bool(
            getattr(cfg, "visual_expert_lora", False)
        )
        if image_routed and bool(getattr(self.model, "gradient_checkpointing", False)):
            raise ValueError(
                "text-to-image generation with visual experts or visual LoRA does not "
                "support backbone checkpoint replay; disable gradient checkpointing for "
                "this configuration"
            )
        device = self.device
        model_dtype = self.dtype
        bsz, n_patch, patch_dim = target_patches.shape
        # 1. timestep + noise + interpolation (math in fp32)
        rng = self._generation_rng(device) if self.training else None
        t = sample_timesteps(
            bsz, float(cfg.generation_t_mu), float(cfg.generation_t_sigma), device, generator=rng
        )
        x1 = target_patches.to(device=device, dtype=torch.float32)
        noise = (
            torch.randn(x1.shape, device=device, generator=rng) * float(cfg.generation_noise_scale)
            if rng is not None
            else None
        )
        x_t, _ = add_noise(x1, t, float(cfg.generation_noise_scale), noise=noise)
        # 2. text condition embeddings
        text_embeds = self.get_input_embeddings()(input_ids.to(device))
        # 3. noised patches -> generation embedder -> image token embeddings
        flat_patches = x_t.reshape(bsz * n_patch, patch_dim).to(model_dtype)
        flat_pos = image_position_ids.reshape(bsz * n_patch, 2).to(device)
        img_embeds = self._gen_embed(flat_patches, flat_pos).reshape(bsz, n_patch, -1)
        # 4. in-context timestep token
        t_token = self.gen_t_embed(t).to(model_dtype).unsqueeze(1)
        # 5. assemble [text | t | image]
        if attention_mask is None:
            attention_mask = torch.ones(bsz, input_ids.shape[1], device=device)
        attention_mask = attention_mask.to(device)
        # CFG training: drop the WHOLE text condition for a fraction of samples
        # (the timestep token is kept) so the model also learns the
        # unconditional velocity field that the sampler's guidance extrapolates
        # from. Mirrors minit2i's null-mask dropout (diffusion.py:24-26).
        drop_p = float(getattr(cfg, "generation_label_drop", 0.0) or 0.0)
        if self.training and drop_p > 0.0:
            drop = torch.rand(bsz, device=device, generator=rng) < drop_p
            if bool(drop.any()):
                attention_mask = attention_mask.clone()
                attention_mask[drop] = 0
        inputs_embeds, prefix_mask, image_mask, position_ids = assemble_generation_inputs(
            text_embeds, attention_mask, t_token, img_embeds
        )
        # 6. bidirectional generation mask + route image tokens -> visual FFN +
        # 2D MRoPE positions for the image block (h,w grid; prefix stays 1D).
        attn4d = _xmodal_mask.build_generation_mask(prefix_mask, image_mask)
        grid_h, grid_w = grid_shape_from_position_ids(image_position_ids)
        if grid_h * grid_w != n_patch:
            raise ValueError(
                f"generation position ids span {grid_h}x{grid_w} but targets have {n_patch} patches"
            )
        mrope_pos = None
        if bool(getattr(cfg, "generation_rope_2d", True)):
            prefix_len = inputs_embeds.shape[1] - n_patch
            mrope_pos = build_mrope_position_ids(prefix_len, grid_h, grid_w, bsz, device)
        self._set_visual_mask(image_mask.unsqueeze(-1).to(model_dtype))
        self._set_mrope_positions(mrope_pos)
        try:
            outputs = self.model(
                input_ids=None,
                attention_mask=attn4d,
                position_ids=position_ids,
                past_key_values=None,
                inputs_embeds=inputs_embeds,
                use_cache=False,
            )
        finally:
            self._set_visual_mask(None)
            self._set_mrope_positions(None)
        # 7. x-prediction at the image positions, v-space loss
        img_hidden = outputs.last_hidden_state[:, -n_patch:, :]
        pred_x0 = self.gen_x_head(img_hidden).float()
        loss = flow_matching_loss(pred_x0, x_t, x1, t)
        comps = {"flow_v": loss.detach()}
        # advance the persistent training-forward counter (for perceptual warmup)
        if self.training and hasattr(self, "_gen_fwd_count"):
            self._gen_fwd_count += 1
        # 8. perceptual supervision on the unpatchified x0 (PRX / HiDream-O1 /
        # PixelGen pixel-space recipe): unpatchify pred_x0 + clean target to
        # images and add LPIPS + P-DINO — the sharpness lever (pure flow MSE is
        # low-frequency-biased). Gated by: (a) warmup (skip until the zero-init
        # x-head produces a non-constant x0, else the LPIPS/DINO gradient is
        # singular and overflows bf16), and (b) per-sample noise gating (t>gate).
        warmup = int(getattr(cfg, "generation_perceptual_warmup_steps", 0) or 0)
        past_warmup = (not self.training) or int(getattr(self, "_gen_fwd_count", 0)) > warmup
        if bool(getattr(cfg, "generation_perceptual_enabled", False)) and past_warmup:
            from .gen_perceptual import perceptual_loss

            psz = int(round((patch_dim // 3) ** 0.5))
            pred_img = patches_to_pixels(pred_x0, grid_h, grid_w, psz)
            gt_img = patches_to_pixels(x1, grid_h, grid_w, psz)
            pcomp = perceptual_loss(
                pred_img,
                gt_img,
                lpips_weight=float(getattr(cfg, "generation_perceptual_lpips_weight", 0.0)),
                dino_weight=float(getattr(cfg, "generation_perceptual_dino_weight", 0.0)),
                lpips_net=str(getattr(cfg, "generation_perceptual_lpips_net", "vgg")),
                dino_model=str(
                    getattr(cfg, "generation_perceptual_dino_model", "dinov2_vitb14_reg")
                ),
                resize=int(getattr(cfg, "generation_perceptual_resize", 256)),
                t=t,
                t_gate=float(getattr(cfg, "generation_perceptual_t_gate", 0.0)),
            )
            # Finite guard: a single non-finite perceptual term must never poison
            # the optimizer (DeepSpeed bf16 loss-scaler collapse). Drop it for
            # that step; flow MSE still trains. Logged values are sanitized too.
            weighted = pcomp["weighted"]
            if torch.isfinite(weighted):
                loss = loss + weighted
            comps["lpips"] = torch.nan_to_num(pcomp["lpips"])
            comps["dino"] = torch.nan_to_num(pcomp["dino"])
        self._last_ce_components = comps
        return CausalLMOutputWithPast(loss=loss, logits=None, past_key_values=None)

    @torch.no_grad()
    def sample_images(
        self: Any,
        input_ids: Tensor,
        attention_mask: Tensor | None,
        image_position_ids: Tensor,
        num_patches: int,
        steps: int = 100,
        cfg_scale: float = 1.0,
    ) -> Tensor:
        """Euler flow-matching sampler. Returns clean patches
        (B, num_patches, patch_dim) ~[-1, 1]; the caller unpatchifies. CFG: the
        unconditional branch drops the text prefix (zeroed text mask), matching
        minit2i's null-mask CFG (x-prediction + velocity Euler step)."""
        cfg = self.config
        if steps <= 0:
            raise ValueError(f"sample steps must be positive, got {steps}")
        grid_h, grid_w = grid_shape_from_position_ids(image_position_ids)
        if grid_h * grid_w != num_patches:
            raise ValueError(
                f"generation position ids span {grid_h}x{grid_w} but num_patches={num_patches}"
            )
        device = self.device
        model_dtype = self.dtype
        bsz = input_ids.shape[0]
        patch_dim = self._gen_patch_dim()
        noise_scale = float(cfg.generation_noise_scale)
        x = torch.randn(bsz, num_patches, patch_dim, device=device) * noise_scale
        text_embeds = self.get_input_embeddings()(input_ids.to(device))
        if attention_mask is None:
            attention_mask = torch.ones(bsz, input_ids.shape[1], device=device)
        text_mask = attention_mask.to(device)
        null_mask = torch.zeros_like(text_mask)
        flat_pos = image_position_ids.reshape(bsz * num_patches, 2).to(device)
        ts = torch.linspace(0.0, 1.0, steps + 1, device=device)

        def predict(t_vec: Tensor, tmask: Tensor) -> Tensor:
            img_embeds = self._gen_embed(
                x.reshape(bsz * num_patches, patch_dim).to(model_dtype), flat_pos
            ).reshape(bsz, num_patches, -1)
            t_token = self.gen_t_embed(t_vec).to(model_dtype).unsqueeze(1)
            embeds, prefix_mask, image_mask, position_ids = assemble_generation_inputs(
                text_embeds, tmask, t_token, img_embeds
            )
            attn4d = _xmodal_mask.build_generation_mask(prefix_mask, image_mask)
            mrope_pos = None
            if bool(getattr(cfg, "generation_rope_2d", True)):
                prefix_len = embeds.shape[1] - num_patches
                mrope_pos = build_mrope_position_ids(prefix_len, grid_h, grid_w, bsz, device)
            self._set_visual_mask(image_mask.unsqueeze(-1).to(model_dtype))
            self._set_mrope_positions(mrope_pos)
            try:
                out = self.model(
                    input_ids=None,
                    attention_mask=attn4d,
                    position_ids=position_ids,
                    past_key_values=None,
                    inputs_embeds=embeds,
                    use_cache=False,
                )
            finally:
                self._set_visual_mask(None)
                self._set_mrope_positions(None)
            return self.gen_x_head(out.last_hidden_state[:, -num_patches:, :]).float()

        for i in range(steps):
            t_vec = torch.full((bsz,), float(ts[i]), device=device)
            if cfg_scale != 1.0:
                pred_cond = predict(t_vec, text_mask)
                pred_uncond = predict(t_vec, null_mask)
                pred_x0 = pred_uncond + (pred_cond - pred_uncond) * cfg_scale
            else:
                pred_x0 = predict(t_vec, text_mask)
            # The training velocity clamp deliberately limits the last Euler
            # updates. Finish with the last clean prediction instead, without
            # an extra model call at the untrained endpoint t=1.
            if i == steps - 1:
                return pred_x0
            v = to_velocity(pred_x0, x, t_vec)
            x = euler_step(x, v, float(ts[i + 1] - ts[i]))
        raise AssertionError("unreachable: steps > 0 is validated above")

    def floating_point_ops(
        self: Any, input_dict: dict[str, Any], exclude_embeddings: bool = True
    ) -> int:
        """Trainer-side FLOPs estimate (6 * params * tokens), accumulated into
        trainer_state.total_flos. Overridden because the default counts
        input_ids tokens, where each image is a single sentinel — the spliced
        sequence the model actually runs has up to max_soft_tokens (280) per
        image. Swap every media sentinel for its true expansion: soft-token
        counts come from image_position_ids lengths / audio frame counts."""
        input_ids = input_dict.get("input_ids")
        if input_ids is None:
            return 0
        mask = input_dict.get("attention_mask")
        tokens = int(mask.sum().item()) if mask is not None else input_ids.numel()
        image_position_ids = input_dict.get("image_position_ids")
        # `image_position_ids` is a LIST of (N_i, 2) tensors on the understanding
        # splice path, but generation batching stacks it into a single (B, N, 2)
        # tensor — `if tensor:` raises ("ambiguous truth value"), so test for
        # None/emptiness explicitly. Iterating either form yields per-image
        # position tensors, so the patch-row sum below works for both.
        if image_position_ids is not None and len(image_position_ids) > 0:
            tokens += sum(int(p.shape[0]) for p in image_position_ids)
            if input_dict.get("target_patches") is None:
                # Understanding path: each image replaces one <image> sentinel in
                # input_ids; rows missing the modality carry a 1-row dummy that
                # splices in zero-width and has no sentinel — don't count those.
                image_token_index = getattr(self.config, "image_token_index", -200)
                n_sentinels = int((input_ids == image_token_index).sum().item())
                tokens -= n_sentinels  # each sentinel is replaced by its expansion
                tokens -= max(0, len(image_position_ids) - n_sentinels)
            # Generation path (target_patches present): image patches are appended
            # to the text prompt rather than replacing a sentinel, so the added
            # patch rows above are the whole contribution.
        elif input_dict.get("images") is not None:
            # Classic encoder path (CLIP/SigLIP/DINO): no per-image position
            # ids; every real image (one sentinel each) splices a fixed
            # soft-token count derived from the tower config — keep total_flos
            # comparable with the encoder-free arm.
            image_token_index = getattr(self.config, "image_token_index", -200)
            n_sentinels = int((input_ids == image_token_index).sum().item())
            vision_config = getattr(self.config, "vision_config", None)
            if n_sentinels and vision_config is not None:
                get = (
                    vision_config.get
                    if isinstance(vision_config, dict)
                    else lambda k: getattr(vision_config, k, None)
                )
                image_size, patch_size = get("image_size"), get("patch_size")
                if image_size and patch_size:
                    soft = (image_size // patch_size) ** 2
                    if getattr(self.config, "use_cls_token", False):
                        soft += 1
                    tokens += n_sentinels * (soft - 1)  # sentinel itself already counted
                elif get("num_patches"):
                    # SigLIP2 NaFlex upper bound. Actual rows vary by aspect
                    # ratio; FLOPs accounting stays conservative at the packed
                    # width while the loader buckets on the valid mask count.
                    tokens += n_sentinels * (int(get("num_patches")) - 1)
        audios = input_dict.get("audios")
        if audios:
            # mel_patch splices ceil(T/r) reduced tokens per clip, not T raw
            # frames — mirror the connector's time-reduction so total_flos
            # reflects the real spliced length (raw_waveform: r=1, unchanged).
            audio_config = getattr(self.config, "audio_config", None)
            r = 1
            if audio_config is not None and getattr(audio_config, "type", None) == "mel_patch":
                r = int(getattr(audio_config, "time_reduction", 1) or 1)
            tokens += sum((int(a.shape[0]) + r - 1) // r for a in audios)
            audio_token_index = getattr(self.config, "audio_token_index", -201)
            n_sentinels = int((input_ids == audio_token_index).sum().item())
            tokens -= n_sentinels
            tokens -= max(0, len(audios) - n_sentinels)  # zero-width dummies
        # BREEN learnable queries: each "<query>" sentinel expands at splice time
        # into num_query learnable-query rows. The sentinel itself is already
        # counted in `tokens`; add the remaining rows so total_flos reflects the
        # real spliced length.
        if bool(getattr(self.config, "learnable_query", False)):
            query_token_index = getattr(self.config, "query_token_index", -202)
            n_q = int((input_ids == query_token_index).sum().item())
            if n_q:
                rows = int(getattr(self.config, "learnable_query_num_query", 64))
                tokens += n_q * (rows - 1)  # sentinel itself already counted
        return 6 * tokens * self.num_parameters(exclude_embeddings=exclude_embeddings)

    DynamicCausalVLMClass = type(
        "VLMForCausalLM",
        (ParentCausalLLMClass,),  # Inherit from the specific LLM class
        {
            "config_class": config_class,
            "__init__": __init__,
            "_build_visual_aux_head": _build_visual_aux_head,
            "_build_visual_distill_head": _build_visual_distill_head,
            "_build_continued_distill_projection": _build_continued_distill_projection,
            "_build_continued_distill_norm": _build_continued_distill_norm,
            "_build_learnable_query": _build_learnable_query,
            "compute_distill_loss": compute_distill_loss,
            "compute_continued_distill_loss": compute_continued_distill_loss,
            "compute_language_anchor_loss": compute_language_anchor_loss,
            "compute_kv_interface_distill_loss": compute_kv_interface_distill_loss,
            "compute_visual_effect_distill_loss": compute_visual_effect_distill_loss,
            "compute_visual_credit_ce_loss": compute_visual_credit_ce_loss,
            "compute_attention_routing_distill_loss": compute_attention_routing_distill_loss,
            "compute_breen_distill_loss": compute_breen_distill_loss,
            "_build_generation_modules": _build_generation_modules,
            "init_generation_modules": init_generation_modules,
            "_set_mrope_positions": _set_mrope_positions,
            "model_forward_with_mrope": model_forward_with_mrope,
            "_apply_caption_blocks": _apply_caption_blocks,
            "prepare_images_with_shared_backbone": prepare_images_with_shared_backbone,
            "_gen_patch_dim": _gen_patch_dim,
            "_gen_embed": _gen_embed,
            "_generation_rng": _generation_rng,
            "forward_generation": forward_generation,
            "sample_images": sample_images,
            "_set_visual_mask": _set_visual_mask,
            "_set_delayed_vision_entry_mask": _set_delayed_vision_entry_mask,
            "_set_text_query_image_mask": _set_text_query_image_mask,
            "_set_cross_modal_value_image_mask": _set_cross_modal_value_image_mask,
            "_set_visual_bridge_mask": _set_visual_bridge_mask,
            "_set_visual_source": _set_visual_source,
            "_continued_distill_weight": _continued_distill_weight,
            "_apply_caption_token_dropout": _apply_caption_token_dropout,
            "_build_cappa_mask_token": _build_cappa_mask_token,
            "_apply_cappa_parallel": _apply_cappa_parallel,
            "encode_caption_only_eos": encode_caption_only_eos,
            "reverse_native_alignment_forward": reverse_native_alignment_forward,
            "forward": forward,
            "install_xmodal_masks": install_xmodal_masks,
            "chunked_ce_forward": chunked_ce_forward,
            "floating_point_ops": floating_point_ops,
            "generate": generate,
            "prepare_inputs_for_generation": prepare_inputs_for_generation,
            "encode_raw_patches": encode_raw_patches,
            "encode_raw_audio": encode_raw_audio,
            "encode_images_raw": encode_images_raw,
            "encode_images": encode_images,
            "unpad_image": unpad_image,
            "prepare_inputs_labels_for_multimodal": prepare_inputs_labels_for_multimodal,
        },
    )

    return DynamicCausalVLMClass


def get_dynamic_vlm(
    base_language_model_name_or_path: str,
):
    ParentLLMClass, ParentCausalLLMClass, base_language_model_name_or_path = get_dynamic_vlm_class(
        base_language_model_name_or_path
    )
    VLMConfig = create_dynamic_vlm_config_class(base_language_model_name_or_path)
    VLM = create_dynamic_vlm_class(base_language_model_name_or_path, VLMConfig, ParentLLMClass)
    VLMForCausalLM = create_dynamic_causal_vlm_class(
        base_language_model_name_or_path,
        VLM,
        VLMConfig,
        ParentCausalLLMClass,
    )
    return VLMForCausalLM, VLMConfig
