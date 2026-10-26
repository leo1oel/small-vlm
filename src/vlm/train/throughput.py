"""Opt-in training-throughput levers, each behind a ``TrainerConfig`` flag.

Every lever here changes how a step is computed, never what is optimized: the
trainable parameters, their fp32 gradients, the DDP reduction and the AdamW state
are untouched. ``configure_training_throughput`` is called once from ``train()``
after the model is fully assembled and before the trainer wraps it.
"""

import importlib
import json
import logging
import sys
import types
from collections.abc import Callable
from pathlib import Path
from typing import Any, cast

import torch
from torch import Tensor, nn

log = logging.getLogger(__name__)

# HF RMSNorm classes whose forward is exactly
# ``weight * normalize(x.float()).to(input_dtype)`` (no ``1 + weight`` offset).
_PLAIN_RMS_NORM_CLASSES = frozenset({"Qwen3RMSNorm", "Qwen2RMSNorm", "LlamaRMSNorm"})
# HF gated MLPs computing ``down(act(gate(x)) * up(x))``.
_GATED_MLP_CLASSES = frozenset({"Qwen3MLP", "Qwen2MLP", "LlamaMLP"})

_COMPILED: dict[str, Callable[..., Any]] = {}


def _compiled(fn: Callable[..., Any]) -> Callable[..., Any]:
    """One dynamic-shape compilation per pure elementwise function, shared by all layers.

    Inside an already compiled region (compiled decoder layers) the plain function
    is returned so it is inlined into the enclosing graph.
    """
    if torch.compiler.is_compiling():
        return fn
    if fn.__name__ not in _COMPILED:
        # Dynamo's trace recursion can exceed the default limit deep in a stack.
        sys.setrecursionlimit(max(sys.getrecursionlimit(), 10000))
        _COMPILED[fn.__name__] = torch.compile(fn, dynamic=True)
    return _COMPILED[fn.__name__]


def rms_norm(hidden_states: Tensor, weight: Tensor, eps: float) -> Tensor:
    """HF RMSNorm with its gain applied in the activation dtype.

    Identical to the stock forward whenever the gain and the activation share a
    dtype. With an fp32 master gain under bf16 autocast it returns bf16, exactly
    what bf16 parameter storage computes, instead of promoting to fp32.
    """
    input_dtype = hidden_states.dtype
    hidden_states = hidden_states.to(torch.float32)
    variance = hidden_states.pow(2).mean(-1, keepdim=True)
    hidden_states = hidden_states * torch.rsqrt(variance + eps)
    return weight.to(input_dtype) * hidden_states.to(input_dtype)


def silu_mul(gate: Tensor, up: Tensor) -> Tensor:
    return nn.functional.silu(gate) * up


def rotate_half(x: Tensor) -> Tensor:
    half = x.shape[-1] // 2
    return torch.cat((-x[..., half:], x[..., :half]), dim=-1)


def apply_rotary_pos_emb(
    q: Tensor, k: Tensor, cos: Tensor, sin: Tensor, unsqueeze_dim: int = 1
) -> tuple[Tensor, Tensor]:
    """The ``transformers`` Qwen3/Llama ``apply_rotary_pos_emb`` formula."""
    cos = cos.unsqueeze(unsqueeze_dim)
    sin = sin.unsqueeze(unsqueeze_dim)
    return (q * cos) + (rotate_half(q) * sin), (k * cos) + (rotate_half(k) * sin)


def autocast_rms_norm_forward(self: Any, hidden_states: Tensor) -> Tensor:
    return rms_norm(hidden_states, self.weight, self.variance_epsilon)


def fused_rms_norm_forward(self: Any, hidden_states: Tensor) -> Tensor:
    return _compiled(rms_norm)(hidden_states, self.weight, self.variance_epsilon)


def fused_gated_mlp_forward(self: Any, x: Tensor) -> Tensor:
    return self.down_proj(_compiled(silu_mul)(self.gate_proj(x), self.up_proj(x)))


def fused_apply_rotary_pos_emb(
    q: Tensor, k: Tensor, cos: Tensor, sin: Tensor, unsqueeze_dim: int = 1
) -> tuple[Tensor, Tensor]:
    return _compiled(apply_rotary_pos_emb)(q, k, cos, sin, unsqueeze_dim)


def _install_forward(module: nn.Module, forward: Callable[..., Any]) -> None:
    """Replace a module's computation, including routed modules' shared path.

    Routed experts call their class forward through ``_text_cls_forward``; that
    hook is redirected so the text path matches the visual sibling.
    """
    if getattr(module, "_text_cls_forward", None) is not None:
        module._text_cls_forward = forward
    else:
        module.forward = types.MethodType(forward, module)


def install_rms_norms(model: nn.Module, forward: Callable[..., Any]) -> int:
    """Route every plain HF RMSNorm of ``model`` through ``forward``."""
    installed = 0
    for module in model.modules():
        if type(module).__name__ in _PLAIN_RMS_NORM_CLASSES:
            _install_forward(module, forward)
            installed += 1
    return installed


def install_autocast_rms_norms(model: nn.Module) -> int:
    return install_rms_norms(model, autocast_rms_norm_forward)


def install_fused_gated_mlps(model: nn.Module) -> int:
    installed = 0
    for module in model.modules():
        if type(module).__name__ in _GATED_MLP_CLASSES and type(module.act_fn).__name__ in (
            "SiLU",
            "SiLUActivation",
        ):
            _install_forward(module, fused_gated_mlp_forward)
            installed += 1
    return installed


def install_fused_rotary(model: nn.Module) -> int:
    """Point the backbone module's ``apply_rotary_pos_emb`` at the fused kernel.

    HF attention resolves the function as a module global at call time, so this
    is process-wide for that architecture; the formula is the stock one.
    """
    # The VLM backbone is generated dynamically; its HF base class names the module.
    for cls in type(model.model).__mro__:
        if cls.__module__.startswith("transformers.models."):
            backbone = importlib.import_module(cls.__module__)
            if hasattr(backbone, "apply_rotary_pos_emb"):
                backbone.apply_rotary_pos_emb = fused_apply_rotary_pos_emb
                return 1
    return 0


def compile_decoder_layers(model: nn.Module) -> int:
    """Compile every decoder layer in place (dynamic shapes, one shared graph).

    ``nn.Module.compile`` keeps module identity and state-dict keys, so
    checkpoints and DDP see the same parameters.
    """
    # One cache entry per (layer, shape regime) at worst; keep them all.
    torch._dynamo.config.cache_size_limit = max(torch._dynamo.config.cache_size_limit, 64)
    torch._dynamo.config.accumulated_cache_size_limit = max(
        torch._dynamo.config.accumulated_cache_size_limit, 512
    )
    # Per-forward routing/mask tensors live on submodules as plain attributes,
    # which dynamo otherwise traces with static shapes, pinning every
    # microbatch's (batch, length) and recompiling per shape.
    torch._dynamo.config.force_nn_module_property_static_shapes = False
    sys.setrecursionlimit(max(sys.getrecursionlimit(), 10000))
    layers = cast(nn.ModuleList, model.model.layers)
    for layer in layers:
        layer.compile(dynamic=True)
    return len(layers)


def compile_tower_layers(model: nn.Module) -> int:
    """Compile every layer of each separate ARM-E image tower in place.

    The tower runs a few thousand image rows through the full decoder depth, so
    eager per-op dispatch, not arithmetic, bounds it; compiling removes most of
    that host overhead. Same dynamo settings as compile_decoder_layers.
    """
    towers = [
        module
        for module in model.modules()
        if hasattr(module, "visual_rows_only")
        and getattr(getattr(module, "student", None), "arm", None) == "E"
    ]
    if not towers:
        return 0
    torch._dynamo.config.cache_size_limit = max(torch._dynamo.config.cache_size_limit, 64)
    torch._dynamo.config.accumulated_cache_size_limit = max(
        torch._dynamo.config.accumulated_cache_size_limit, 512
    )
    torch._dynamo.config.force_nn_module_property_static_shapes = False
    sys.setrecursionlimit(max(sys.getrecursionlimit(), 10000))
    compiled = 0
    for tower in towers:
        for layer in cast(nn.ModuleList, tower.student.model.layers):
            layer.compile(dynamic=True)
            compiled += 1
    return compiled


def install_routed_expert_select(model: nn.Module) -> int:
    """Select routed visual-expert outputs with ``torch.where`` (exact for {0,1} masks)."""
    installed = 0
    for module in model.modules():
        if getattr(module, "_visual_expert_installed", False) and hasattr(
            module, "_visual_sibling_attr"
        ):
            module._route_by_select = True
            installed += 1
    return installed


def install_routed_expert_rows(model: nn.Module) -> int:
    """Run each routed visual-expert projection and FFN only on its own rows.

    Covers the language model's routed sublayers (``_visual_routed_modules``),
    whose mask ``_set_visual_mask`` stashes with its row permutation. Norm
    experts keep the select (an elementwise op costs less than the regrouping),
    and so do the shared-down FFN, the write-before-read FFN and LoRA adapters,
    which route differently. A separate image tower has its own route
    (``tower_visual_rows_only``).
    """
    installed = 0
    for module in getattr(model.model, "_visual_routed_modules", None) or []:
        if (
            getattr(module, "_visual_expert_installed", False)
            and hasattr(module, "_visual_sibling_attr")
            and not getattr(module, "_visual_shared_down_projection", False)
            and not getattr(module, "_visual_write_before_read", False)
            and (isinstance(module, nn.Linear) or type(module).__name__ in _GATED_MLP_CLASSES)
        ):
            module._route_by_rows = True
            installed += 1
    return installed


def install_flex_causal_attention(model: nn.Module) -> int:
    """Route the language model's padded causal SDPA masks through FlexAttention.

    Registers sdpa_flex_dense_mask_forward over sdpa; it falls through to
    stock SDPA for every module not flagged here (image towers, teachers).
    """
    from transformers.modeling_utils import ALL_ATTENTION_FUNCTIONS

    from vlm.models.xmodal_mask import sdpa_flex_dense_mask_forward

    ALL_ATTENTION_FUNCTIONS["sdpa"] = sdpa_flex_dense_mask_forward
    layers = cast(nn.ModuleList, model.model.layers)
    for layer in layers:
        layer.self_attn._flex_dense_mask_training = True
    return len(layers)


def install_tower_visual_rows_only(model: nn.Module) -> int:
    """Run only the visual projections inside each separate ARM-E image tower."""
    installed = 0
    for module in model.modules():
        student = getattr(module, "student", None)
        if hasattr(module, "visual_rows_only") and getattr(student, "arm", None) == "E":
            module.visual_rows_only = True
            installed += 1
    return installed


def configure_training_throughput(model: nn.Module, args: Any) -> dict[str, Any]:
    """Apply the enabled throughput levers to an assembled model.

    ``trainer.throughput_levers=false`` turns every lever off, which leaves the
    computation exactly as it was before the levers existed. A lever whose
    preconditions do not hold for this run (no AMP, another attention
    implementation or mask mode, no chunked CE) is skipped and logged, so the
    flags can stay on across configurations. Returns the provenance record, which
    is also stored as ``model.config.training_throughput_levers`` so every
    checkpoint's config.json says which levers trained it.
    """
    master = bool(getattr(args, "throughput_levers", True))

    def enabled(name: str) -> Any:
        return getattr(args, name, False) if master else False

    applied: dict[str, int] = {}
    skipped: list[str] = []
    amp = bool(getattr(args, "bf16", False) or getattr(args, "fp16", False))
    autocast_activations = bool(enabled("autocast_activations"))
    if autocast_activations and not amp:
        skipped.append("autocast_activations (no bf16/fp16 autocast)")
        autocast_activations = False
    # Model dials are always written, so a run never inherits one from a
    # resumed config.json.
    model.config.autocast_activations = autocast_activations
    if enabled("fused_elementwise_kernels"):
        # The fused norm also applies the gain in the activation dtype, which is
        # the stock result whenever autocast_activations is off (fp32 stream).
        applied["fused_rms_norms"] = install_rms_norms(model, fused_rms_norm_forward)
        applied["fused_gated_mlps"] = install_fused_gated_mlps(model)
        applied["fused_rotary"] = install_fused_rotary(model)
    elif autocast_activations:
        applied["autocast_rms_norms"] = install_autocast_rms_norms(model)
    if enabled("routed_expert_select"):
        applied["routed_expert_select"] = install_routed_expert_select(model)
    if enabled("routed_expert_rows"):
        routed = install_routed_expert_rows(model)
        if routed:
            applied["routed_expert_rows"] = routed
    if enabled("tower_visual_rows_only"):
        towers = install_tower_visual_rows_only(model)
        if towers:
            applied["tower_visual_rows_only"] = towers
    if enabled("compile_tower_layers"):
        towers = compile_tower_layers(model)
        if towers:
            applied["compiled_tower_layers"] = towers
    if enabled("compile_decoder_layers"):
        applied["compiled_decoder_layers"] = compile_decoder_layers(model)
    flex = bool(enabled("flex_attention"))
    if flex and (
        str(getattr(model.config, "_attn_implementation", "")) != "sdpa_xmodal"
        or str(getattr(model.config, "cross_modal_mask_mode", "none")) != "image_encoder"
    ):
        skipped.append(
            "flex_attention (needs sdpa_xmodal with cross_modal_mask.mode=image_encoder)"
        )
        flex = False
    if flex and str(getattr(model.config, "source_routed_attention_mode", "none")) != "none":
        # Source-routed readers widen each head's values ([V, I*V, I] for the
        # conditional reader); the compiled backward then needs more shared memory
        # than an H200 has (240 KB vs 227 KB), so they keep SDPA.
        skipped.append("flex_attention (source-routed attention readers keep SDPA)")
        flex = False
    model.config.flex_attention_training = flex
    if flex:
        applied["flex_attention"] = 1
    flex_causal = bool(enabled("flex_causal_attention"))
    if flex_causal and (
        str(getattr(model.config, "_attn_implementation", "")) != "sdpa"
        or str(getattr(model.config, "cross_modal_mask_mode", "none") or "none") != "none"
    ):
        skipped.append(
            "flex_causal_attention (needs attn_implementation=sdpa without a cross-modal mask)"
        )
        flex_causal = False
    if flex_causal:
        applied["flex_causal_attention"] = install_flex_causal_attention(model)
    slice_padding = bool(enabled("slice_image_padding"))
    model.config.slice_image_padding = slice_padding
    if slice_padding:
        applied["slice_image_padding"] = 1
    fused_ce_chunk = int(enabled("fused_linear_ce_chunk_size") or 0)
    if fused_ce_chunk < 0:
        raise ValueError("trainer.fused_linear_ce_chunk_size must be >= 0")
    if fused_ce_chunk and int(getattr(args, "loss_chunk_size", 0) or 0) <= 0:
        skipped.append("fused_linear_ce_chunk_size (needs trainer.loss_chunk_size > 0)")
        fused_ce_chunk = 0
    model.config.fused_linear_ce_chunk_size = fused_ce_chunk
    if fused_ce_chunk:
        applied["fused_linear_ce_chunk_size"] = fused_ce_chunk
    if master:
        log.info("Training throughput levers applied: %s; skipped: %s", applied, skipped or "none")
    else:
        log.info("Training throughput levers off (trainer.throughput_levers=false)")
    record = {"throughput_levers": master, "applied": applied, "skipped": skipped}
    model.config.training_throughput_levers = record
    return record


def warn_if_levers_change_a_resumed_run(checkpoint: str, record: dict[str, Any]) -> None:
    """Flag a resume whose checkpoint was trained with different levers.

    Checkpoints written before the levers existed carry no record and were
    trained with every lever off.
    """
    config_path = Path(checkpoint) / "config.json"
    if not config_path.is_file():
        return
    saved = json.loads(config_path.read_text()).get("training_throughput_levers")
    trained_with = saved["applied"] if saved else {}
    if trained_with != record["applied"]:
        log.warning(
            "Resuming %s, trained with throughput levers %s, with levers %s: numerics change "
            "at the resume point. Set trainer.throughput_levers=false (or the individual "
            "flags) to continue a run that started with the levers off.",
            checkpoint,
            trained_with or "off",
            record["applied"] or "off",
        )
