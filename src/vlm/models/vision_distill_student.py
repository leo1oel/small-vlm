"""Image-only native-Qwen stage-1 visual distillation model.

This deliberately is not a causal-LM: checkpoints contain the first Qwen
decoder blocks and final norm, plus two projections, but no vocabulary-sized
parameters.  The names under ``model`` are chosen to make transplanting the
trunk into a normal Qwen checkpoint mechanical.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import torch
import torch.nn.functional as F
import torch.utils.checkpoint
from safetensors import safe_open
from safetensors.torch import load_file
from torch import Tensor, nn
from transformers import AutoConfig, Qwen3Model
from transformers.modeling_outputs import BaseModelOutput
from transformers.models.qwen3.modeling_qwen3 import (
    Qwen3DecoderLayer,
    Qwen3RMSNorm,
    Qwen3RotaryEmbedding,
    apply_rotary_pos_emb,
    repeat_kv,
)
from transformers.utils import ModelOutput

from .gen_rope import Gen2DRotaryEmbedding, build_mrope_position_ids
from .modeling_vlm import (
    SharedDownVisualFFN,
    init_visual_experts_from_text,
    init_visual_lora,
    install_visual_experts,
    install_visual_lora,
)
from .visual_distill import VisualDistillTeacher, siglip2_distill_loss_sums

COSINE_EPS = 1.0e-3
TEACHER_MICROBATCH_SIZE = 128
# Qwen3 sizes a Stage-1 student, transplant or Stage-1 tower may come from. All share
# the 128-wide heads and 8 KV heads; 0.6B and 1.7B have 28 decoder layers, 4B and 8B 36.
QWEN3_STAGE1_SOURCES = ("Qwen/Qwen3-0.6B", "Qwen/Qwen3-1.7B", "Qwen/Qwen3-4B", "Qwen/Qwen3-8B")


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(8 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _load_preserving_precision(parameter: nn.Parameter, source: Tensor) -> None:
    """Copy ``source`` into ``parameter`` without rounding it to lower precision.

    The Stage-2 VLM is built in bf16 and only later promotes trainable tensors
    to fp32. Copying fp32 Stage-1 weights straight into bf16 storage would round
    them first, so a lower-precision floating parameter adopts the source's
    precision instead; every other parameter is copied in place as before.
    """
    if (
        source.is_floating_point()
        and parameter.is_floating_point()
        and torch.finfo(source.dtype).bits > torch.finfo(parameter.dtype).bits
    ):
        parameter.data = source.to(device=parameter.device)
    else:
        parameter.data.copy_(source.to(parameter))


def restore_stored_precision(model: nn.Module, checkpoint_dir: str | Path) -> int:
    """Re-adopt every tensor the checkpoint stores above its loaded precision.

    ``from_pretrained`` loads a saved VLM in the AMP load dtype (bf16), which
    rounds an fp32-trained checkpoint before the trainables are promoted back to
    fp32, and leaves frozen fp32 tensors such as the retention head in bf16.
    Returns the number of re-adopted elements.
    """
    from safetensors import safe_open

    parameters = dict(model.named_parameters())
    restored = 0
    for path in sorted(Path(checkpoint_dir).glob("*.safetensors")):
        with safe_open(str(path), framework="pt", device="cpu") as handle:
            for key in handle.keys():
                parameter = parameters.get(key)
                if parameter is None:
                    continue
                stored = handle.get_slice(key).get_dtype()
                if stored in ("F32", "F64") and parameter.dtype in (torch.bfloat16, torch.float16):
                    _load_preserving_precision(parameter, handle.get_tensor(key))
                    restored += parameter.numel()
    return restored


def _canonical_visual_expert_key(key: str) -> str:
    """Map pre-integration C/D keys to the normal VLM visual-expert schema."""
    if ".visual_mlp." in key:
        key = key.replace(".visual_mlp.", ".mlp.mlp_visual.")
    if ".visual_input_layernorm." in key:
        key = key.replace(".visual_input_layernorm.", ".input_layernorm.norm_visual.")
    if ".visual_post_attention_layernorm." in key:
        key = key.replace(
            ".visual_post_attention_layernorm.", ".post_attention_layernorm.norm_visual."
        )
    return key


def _canonicalize_visual_expert_state(state: dict[str, Tensor]) -> dict[str, Tensor]:
    result = {_canonical_visual_expert_key(key): value for key, value in state.items()}
    if len(result) != len(state):
        raise RuntimeError("legacy visual-expert key mapping produced duplicate keys")
    return result


def transplant_vision_distill_checkpoint(
    vlm: nn.Module,
    checkpoint: str | Path,
    *,
    num_layers: int,
    expected_source: str,
) -> dict[str, Any]:
    """Strictly transplant a Stage-1 patch stem and Qwen prefix layers.

    This is fresh-build initialization only. The Stage-1 final norm and
    distillation head are validated as present but deliberately not loaded.
    """
    checkpoint = Path(checkpoint).expanduser().resolve()
    weights_path = checkpoint / "model.safetensors"
    manifest_path = checkpoint / "vision_distill_config.json"
    if not weights_path.is_file() or not manifest_path.is_file():
        raise FileNotFoundError(
            f"vision distill checkpoint must contain model.safetensors and "
            f"vision_distill_config.json: {checkpoint}"
        )
    manifest = json.loads(manifest_path.read_text())
    if manifest.get("source") != expected_source:
        raise ValueError(
            f"Stage-1 source {manifest.get('source')!r} does not match full LM "
            f"source {expected_source!r}"
        )
    if int(manifest.get("num_source_layers", -1)) != int(num_layers):
        raise ValueError(
            f"Stage-1 num_source_layers={manifest.get('num_source_layers')} does not "
            f"match requested transplant depth {num_layers}"
        )
    if list(manifest.get("mrope_section", [])) != list(
        getattr(vlm.config, "vision_distill_transplant_mrope_section", [])
    ):
        raise ValueError("Stage-1 and integrated-model mrope_section values do not match")
    if num_layers <= 0 or num_layers > len(vlm.model.layers):
        raise ValueError(
            f"transplant depth must be within the full-LM depth, got "
            f"{num_layers}/{len(vlm.model.layers)}"
        )
    arm = str(manifest.get("arm", "A")).upper()
    source_write_before_read = bool(manifest.get("visual_expert_write_before_read", False))
    target_write_before_read = bool(getattr(vlm.config, "visual_expert_write_before_read", False))
    if source_write_before_read != target_write_before_read:
        raise ValueError(
            "Stage-1 and integrated-model visual write/read schedules do not match: "
            f"checkpoint={source_write_before_read}, requested={target_write_before_read}"
        )
    source_dual_ffn = bool(manifest.get("dual_visual_ffn", False))
    target_dual_ffn = bool(getattr(vlm.config, "visual_expert_dual_ffn", False))
    if source_dual_ffn != target_dual_ffn:
        raise ValueError(
            "Stage-1 and integrated-model dual-Visual-FFN structures do not match: "
            f"checkpoint={source_dual_ffn}, requested={target_dual_ffn}"
        )
    source_shared_down = bool(manifest.get("visual_expert_shared_down_projection", False))
    target_shared_down = bool(getattr(vlm.config, "visual_expert_shared_down_projection", False))
    if source_shared_down != target_shared_down:
        raise ValueError(
            "Stage-1 and integrated-model Visual FFN down-projection contracts do not match: "
            f"checkpoint={source_shared_down}, requested={target_shared_down}"
        )
    source_message_only = bool(manifest.get("visual_expert_message_only", False))
    target_message_only = bool(getattr(vlm.config, "visual_expert_message_only", False))
    if source_message_only != target_message_only:
        raise ValueError(
            "Stage-1 and integrated-model visual residual contracts do not match: "
            f"checkpoint={source_message_only}, requested={target_message_only}"
        )
    state_dict_schema = manifest.get("visual_expert_state_dict_schema")
    if state_dict_schema not in {None, "canonical_vlm_v1"}:
        raise ValueError(f"unsupported visual-expert state-dict schema: {state_dict_schema!r}")
    want_ffn = arm in {"C", "C_COPY", "C_COPY_LORA", "D"}
    want_norm = (arm in {"C", "C_COPY", "C_COPY_LORA"} and not source_shared_down) or (
        arm == "E" and bool(manifest.get("visual_attention_train_norms", False))
    )
    want_attention = arm == "E"
    want_lora = arm in {"LORA", "C_COPY_LORA"}
    has_lora = bool(getattr(vlm.config, "visual_expert_lora", False))
    configured_expert_layers = getattr(vlm.config, "visual_expert_layers", None)
    target_expert_layers = (
        set(range(num_layers))
        if not configured_expert_layers
        else {int(index) for index in configured_expert_layers}
    )
    invalid_expert_layers = sorted(
        index for index in target_expert_layers if index < 0 or index >= num_layers
    )
    if invalid_expert_layers:
        raise ValueError(
            "visual_expert_layers must lie within the transplanted decoder depth, got "
            f"{invalid_expert_layers} for {num_layers} layers"
        )
    if bool(getattr(vlm.config, "visual_expert", False)) != (want_ffn or want_attention):
        raise ValueError(f"Stage-1 arm {arm} visual-expert structure does not match the VLM")
    if bool(getattr(vlm.config, "visual_expert_ffn", False)) != want_ffn:
        raise ValueError(f"Stage-1 arm {arm} visual_expert_ffn does not match the VLM")
    if bool(getattr(vlm.config, "visual_expert_norm", False)) != want_norm:
        raise ValueError(f"Stage-1 arm {arm} visual_expert_norm does not match the VLM")
    if bool(getattr(vlm.config, "visual_expert_attention", False)) != want_attention:
        raise ValueError(f"Stage-1 arm {arm} visual_expert_attention does not match the VLM")
    if bool(manifest.get("visual_attention_shared_text_q", False)) != bool(
        getattr(vlm.config, "visual_expert_attention_shared_text_q", False)
    ):
        raise ValueError("Stage-1 and integrated-model attention Q sharing do not match")
    source_shared_text_k = bool(manifest.get("visual_attention_shared_text_k", False))
    target_shared_text_k = bool(getattr(vlm.config, "visual_expert_attention_shared_text_k", False))
    if source_shared_text_k != target_shared_text_k:
        raise ValueError(
            "Stage-1 and integrated-model attention K sharing do not match: "
            f"checkpoint={source_shared_text_k}, requested={target_shared_text_k}"
        )
    source_shared_text_o = bool(manifest.get("visual_attention_shared_text_o", False))
    target_shared_text_o = bool(getattr(vlm.config, "visual_expert_attention_shared_text_o", False))
    if source_shared_text_o != target_shared_text_o:
        raise ValueError(
            "Stage-1 and integrated-model attention O sharing do not match: "
            f"checkpoint={source_shared_text_o}, requested={target_shared_text_o}"
        )
    # A Stage-1 LoRA arm must reload its exact trained adapter contract. Other
    # Stage-1 arms may add a freshly initialized routed LoRA for caption training;
    # those A/B tensors have no Stage-1 source and are deliberately skipped below.
    if want_lora and not has_lora:
        raise ValueError(f"Stage-1 arm {arm} visual_expert_lora does not match the VLM")
    if want_lora:
        contract = manifest.get("visual_lora")
        if not isinstance(contract, dict):
            raise ValueError("Stage-1 LoRA checkpoint has no visual_lora contract")
        requested = {
            "rank": int(getattr(vlm.config, "visual_lora_rank", 0)),
            "alpha": int(getattr(vlm.config, "visual_lora_alpha", 0)),
            "use_rslora": bool(getattr(vlm.config, "visual_lora_use_rslora", False)),
            "targets": list(getattr(vlm.config, "visual_lora_targets", [])),
        }
        if requested != {key: contract.get(key) for key in requested}:
            raise ValueError(
                f"Stage-1 visual_lora contract does not match the VLM: "
                f"checkpoint={contract}, requested={requested}"
            )
    connector = getattr(vlm.model, "connector", None)
    patch_projection = getattr(connector, "projection_layer", None)
    if not isinstance(patch_projection, nn.Linear):
        raise TypeError("vision distill transplant requires a linear connector projection_layer")
    if tuple(patch_projection.weight.shape) != (int(vlm.config.hidden_size), 16 * 16 * 3):
        raise ValueError(
            "vision distill patch projection must have shape "
            f"({vlm.config.hidden_size}, 768), got {tuple(patch_projection.weight.shape)}"
        )

    destinations: dict[str, Tensor] = {
        "patch_projection.weight": patch_projection.weight,
        "patch_projection.bias": patch_projection.bias,
    }
    for layer_idx in range(num_layers):
        layer_parameters = dict(vlm.model.layers[layer_idx].named_parameters())
        for local_name, tensor in vlm.model.layers[layer_idx].state_dict().items():
            if not want_lora and (".lora_A." in local_name or ".lora_B." in local_name):
                continue
            if (
                ".source_router." in local_name
                or local_name.endswith("source_balance")
                or ".multimodal_text_o_proj." in local_name
                or ".conditional_image_o_proj." in local_name
                or ".conditional_image_gate." in local_name
                or ".conditional_image_q_down." in local_name
                or ".conditional_image_q_up." in local_name
                or ".conditional_image_q_proj." in local_name
                or local_name.endswith(".conditional_image_log_temperature")
                or local_name.endswith(".conditional_image_output_scale")
            ):
                # Source routing is caption-stage reader capacity. It has no
                # image-only Stage-1 source and receives its own audited fresh
                # initialization after this strict writer transplant.
                continue
            if bool(getattr(vlm.config, "separate_image_reader", False)) and (
                ".image_reader_" in local_name
            ):
                # The all-layer reader is caption-stage capacity. It has no
                # Stage-1 source and is initialized only after the strict
                # transplant has copied every shared/writer tensor.
                continue
            # Parameters are written through their Parameter object so a bf16
            # destination can take the fp32 Stage-1 value; buffers copy in place.
            destinations[f"model.layers.{layer_idx}.{local_name}"] = layer_parameters.get(
                local_name, tensor
            )
    excluded = {
        "model.norm.weight",
        "distill_projection.weight",
        "distill_projection.bias",
    }
    with safe_open(weights_path, framework="pt", device="cpu") as handle:
        source_keys = {_canonical_visual_expert_key(key): key for key in handle.keys()}
        if len(source_keys) != len(handle.keys()):
            raise RuntimeError("legacy visual-expert key mapping produced duplicate keys")
        actual = set(source_keys)
        excluded |= actual & {
            "layerwise_alignment_logits",
            "layerwise_projection.0.weight",
            "layerwise_projection.1.weight",
            "layerwise_projection.1.bias",
            "teacher_mean",
            "teacher_std",
            "teacher_second_moment",
            "teacher_stats_updates",
        }
        excluded |= {
            key for key in actual if key.startswith(("unic_lp_projectors.", "dune_tp_projector."))
        }
        expected = set(destinations) | excluded
        # A one-time handoff may retain the Stage-1 visual builder only below
        # its reader-entry depth. Shared Qwen tensors are still transplanted at
        # every layer; only source visual-expert tensors for deliberately plain
        # upper reader layers are excluded from the strict state contract.
        if target_expert_layers != set(range(num_layers)):
            expert_key_parts = (
                ".mlp.mlp_visual.",
                ".input_layernorm.norm_visual.",
                ".post_attention_layernorm.norm_visual.",
                ".pre_attention_visual_ffn.",
                ".pre_attention_visual_ffn_layernorm.",
                ".proj_visual.",
            )
            for key in actual:
                parts = key.split(".", 3)
                if (
                    len(parts) == 4
                    and parts[:2] == ["model", "layers"]
                    and int(parts[2]) not in target_expert_layers
                    and any(part in key for part in expert_key_parts)
                ):
                    excluded.add(key)
            expected = set(destinations) | excluded
        # New checkpoints persist the custom RoPE frequencies so they are
        # self-contained. Older Stage-1 checkpoints predate that state key; the
        # transplant does not copy it because the full VLM reconstructs the same
        # frequencies from its Qwen config.
        expected |= actual & {"model.rotary_emb.inv_freq"}
        if actual != expected:
            raise RuntimeError(
                "invalid Stage-1 state dict: "
                f"missing={sorted(expected - actual)}, unexpected={sorted(actual - expected)}"
            )
        for source_name, destination in destinations.items():
            source = handle.get_tensor(source_keys[source_name])
            if tuple(source.shape) != tuple(destination.shape):
                raise ValueError(
                    f"shape mismatch for {source_name}: source={tuple(source.shape)}, "
                    f"destination={tuple(destination.shape)}"
                )
        # Mutate only after every key and shape has passed validation.
        with torch.no_grad():
            for source_name, destination in destinations.items():
                source = handle.get_tensor(source_keys[source_name])
                if isinstance(destination, nn.Parameter):
                    _load_preserving_precision(destination, source)
                else:
                    destination.copy_(source.to(destination))

    provenance = {
        "checkpoint": str(checkpoint),
        "weights_sha256": _sha256(weights_path),
        "manifest_sha256": _sha256(manifest_path),
        "source": manifest["source"],
        "arm": arm,
        "dual_visual_ffn": source_dual_ffn,
        "visual_expert_shared_down_projection": source_shared_down,
        "visual_expert_state_dict_schema": state_dict_schema or "legacy_stage1_v0",
        "visual_expert_layers": sorted(target_expert_layers),
        "num_layers": int(num_layers),
        "mrope_section": list(manifest["mrope_section"]),
    }
    vlm.config.vision_distill_transplant_applied = True
    vlm.config.vision_distill_transplant_checkpoint = provenance["checkpoint"]
    vlm.config.vision_distill_transplant_weights_sha256 = provenance["weights_sha256"]
    vlm.config.vision_distill_transplant_manifest_sha256 = provenance["manifest_sha256"]
    vlm.config.vision_distill_transplant_arm = arm
    vlm.config.vision_distill_transplant_dual_visual_ffn = source_dual_ffn
    vlm.config.vision_distill_transplant_shared_down_projection = source_shared_down
    vlm.config.vision_distill_transplant_visual_expert_layers = sorted(target_expert_layers)
    vlm.config.vision_distill_transplant_write_before_read = source_write_before_read
    vlm.config.vision_distill_transplant_message_only = source_message_only
    return provenance


def stage1_preprocessing_errors(checkpoint: str | Path, visual_encoder: Any) -> list[str]:
    """Compare caption preprocessing with the geometry the Stage-1 stem was trained on.

    Schema-2+ manifests record the SigLIP2 NaFlex geometry and the student's raw
    [0,1] input range; a transplant must feed the copied stem the same rows.
    Older manifests record neither and are left to the coarse config checks.
    A missing manifest is reported by the transplant loader itself.
    """
    manifest_path = Path(checkpoint).expanduser().resolve() / "vision_distill_config.json"
    if not manifest_path.is_file():
        return []
    manifest = json.loads(manifest_path.read_text())
    errors = []
    geometry = manifest.get("geometry")
    if geometry is not None:
        max_patches = int(manifest.get("max_num_patches", 0))
        naflex = (
            geometry == "transformers.Siglip2ImageProcessor"
            and int(manifest.get("patch_size", 0)) == 16
            and int(visual_encoder.patch_size) == 16
            and int(visual_encoder.pooling_kernel_size) == 1
            and visual_encoder.fixed_grid_size is None
            and not bool(visual_encoder.pad_to_square)
            and not bool(visual_encoder.crop_to_square)
            and int(visual_encoder.max_soft_tokens) == max_patches
        )
        if not naflex:
            errors.append(
                f"Stage-1 stem was trained on {geometry} max{max_patches} rows; visual "
                "preprocessing must be dynamic patch16/pool1 SigLIP2 NaFlex with "
                f"max_soft_tokens={max_patches}"
            )
    normalization = manifest.get("student_input_normalization")
    if normalization is not None:
        raw = visual_encoder.image_mean is None and visual_encoder.image_std is None
        if normalization != "raw_rgb_[0,1]" or not raw:
            errors.append(
                f"Stage-1 stem was trained on {normalization} inputs; image_mean and "
                "image_std must be unset"
            )
    return errors


def load_continued_distill_contract(checkpoint: str | Path) -> dict[str, Any]:
    """Read and validate the exact Stage-1 objective reused during captioning."""
    checkpoint = Path(checkpoint).expanduser().resolve()
    manifest_path = checkpoint / "vision_distill_config.json"
    weights_path = checkpoint / "model.safetensors"
    if not manifest_path.is_file() or not weights_path.is_file():
        raise FileNotFoundError(
            "continued distillation requires the original Stage-1 manifest and weights: "
            f"{checkpoint}"
        )
    manifest = json.loads(manifest_path.read_text())
    schema = manifest.get("schema")
    if schema not in {2, 3}:
        raise ValueError(
            "Stage-1 checkpoint is incompatible with continued distillation: "
            f"unsupported schema {schema!r}"
        )
    if schema == 3:
        arm = str(manifest.get("arm", "")).upper()
        visual_lora = manifest.get("visual_lora")
        if (
            arm not in {"LORA", "C_COPY_LORA"}
            or manifest.get("adapter_state_dict_schema") != "routed_lora_v1"
            or not isinstance(visual_lora, dict)
            or int(visual_lora.get("rank", 0)) <= 0
            or int(visual_lora.get("alpha", 0)) <= 0
            or not isinstance(visual_lora.get("targets"), list)
            or not visual_lora["targets"]
        ):
            raise ValueError(
                "continued distillation schema 3 requires a complete routed-LoRA Stage-1 contract"
            )
    expected = {
        "objective": "distillation_only",
        "teacher_kind": "siglip2",
        "teacher_target": "last_hidden_state",
        "teacher_output_layer": -1,
        "geometry": "transformers.Siglip2ImageProcessor",
        "patch_size": 16,
        "max_num_patches": 256,
        "student_input_normalization": "raw_rgb_[0,1]",
        "teacher_input_normalization": "siglip2_mean_std_0.5",
    }
    mismatches = {
        key: (manifest.get(key), value)
        for key, value in expected.items()
        if manifest.get(key) != value
    }
    if mismatches:
        raise ValueError(
            f"Stage-1 checkpoint is incompatible with continued distillation: {mismatches}"
        )
    if "unic_ladder_of_projectors" in manifest or "dune_transformer_projector" in manifest:
        raise ValueError(
            "continued distillation does not support expendable UNIC/DUNE Stage-1 projectors"
        )
    if int(manifest.get("teacher_dim", 0)) <= 0:
        raise ValueError("Stage-1 manifest has no valid teacher_dim")
    if not manifest.get("teacher_name") or not manifest.get("teacher_revision"):
        raise ValueError("Stage-1 manifest must pin the teacher name and revision")
    if manifest.get("amplitude_loss") not in {"smooth_l1", "mse"}:
        raise ValueError("Stage-1 manifest has an unsupported amplitude_loss")
    for name in ("amplitude_weight", "direction_weight"):
        if float(manifest.get(name, -1.0)) < 0:
            raise ValueError(f"Stage-1 manifest has an invalid {name}")
    with safe_open(weights_path, framework="pt", device="cpu") as handle:
        required = {"distill_projection.weight", "distill_projection.bias"}
        missing = required - set(handle.keys())
        if missing:
            raise ValueError(f"Stage-1 checkpoint lacks its trained readout: {sorted(missing)}")
        weight = handle.get_tensor("distill_projection.weight")
        bias = handle.get_tensor("distill_projection.bias")
        student_hidden_size = int(manifest.get("student_hidden_size", 1024))
        expected_shape = (int(manifest["teacher_dim"]), student_hidden_size)
        if tuple(weight.shape) != expected_shape or tuple(bias.shape) != expected_shape[:1]:
            raise ValueError(
                "Stage-1 distill projection shape disagrees with its manifest: "
                f"weight={tuple(weight.shape)}, bias={tuple(bias.shape)}, "
                f"expected={expected_shape}"
            )
    return {
        "checkpoint": str(checkpoint),
        "source": str(manifest["source"]),
        "arm": str(manifest["arm"]),
        "shared_readout_deep_supervision": bool(manifest.get("shared_readout_deep_supervision")),
        "num_source_layers": int(manifest["num_source_layers"]),
        "student_hidden_size": student_hidden_size,
        "mrope_section": [int(value) for value in manifest["mrope_section"]],
        "teacher_kind": str(manifest["teacher_kind"]),
        "teacher_name": str(manifest["teacher_name"]),
        "teacher_revision": str(manifest["teacher_revision"]),
        "teacher_dim": int(manifest["teacher_dim"]),
        "teacher_output_layer": int(manifest["teacher_output_layer"]),
        "max_num_patches": int(manifest["max_num_patches"]),
        "amplitude_weight": float(manifest["amplitude_weight"]),
        "direction_weight": float(manifest["direction_weight"]),
        "amplitude_loss": str(manifest["amplitude_loss"]),
        "smooth_l1_beta": float(manifest["smooth_l1_beta"]),
        "weights_sha256": _sha256(weights_path),
        "manifest_sha256": _sha256(manifest_path),
    }


def initialize_continued_distill_projection(vlm: nn.Module, checkpoint: str | Path) -> None:
    """Load and freeze the Stage-1 readout used by the retention objective.

    Exact-readout runs also carry the Stage-1 final RMSNorm as a training-only
    module. Existing continuation runs build no such module and retain their
    historical projection-only behavior.
    """
    projection = getattr(vlm, "continued_distill_projection", None)
    if not isinstance(projection, nn.Linear):
        raise TypeError("continued distillation is enabled but its projection was not built")
    weights_path = Path(checkpoint).expanduser().resolve() / "model.safetensors"
    exact_norm = getattr(vlm, "continued_distill_norm", None)
    with safe_open(weights_path, framework="pt", device="cpu") as handle:
        weight = handle.get_tensor("distill_projection.weight")
        bias = handle.get_tensor("distill_projection.bias")
        norm_weight = handle.get_tensor("model.norm.weight") if exact_norm is not None else None
    if tuple(projection.weight.shape) != tuple(weight.shape) or tuple(
        projection.bias.shape
    ) != tuple(bias.shape):
        raise ValueError(
            "continued-distill projection does not match Stage-1: "
            f"module={tuple(projection.weight.shape)}, checkpoint={tuple(weight.shape)}"
        )
    # The frozen readout is never promoted by the AMP master-weight pass, so keep
    # the Stage-1 fp32 values rather than rounding them to the bf16 build dtype.
    with torch.no_grad():
        _load_preserving_precision(projection.weight, weight)
        _load_preserving_precision(projection.bias, bias)
    projection.requires_grad_(False)
    if exact_norm is not None:
        if not isinstance(getattr(exact_norm, "weight", None), nn.Parameter):
            raise TypeError("continued-distill exact readout norm has no weight parameter")
        if norm_weight is None or tuple(exact_norm.weight.shape) != tuple(norm_weight.shape):
            raise ValueError(
                "continued-distill norm does not match Stage-1: "
                f"module={tuple(exact_norm.weight.shape)}, "
                f"checkpoint={None if norm_weight is None else tuple(norm_weight.shape)}"
            )
        with torch.no_grad():
            _load_preserving_precision(exact_norm.weight, norm_weight)
        exact_norm.requires_grad_(False)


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


class _UnicProjector(nn.Module):
    """Official UNIC AdaptMLP default: Linear-GELU-Linear, no normalization."""

    def __init__(self, input_dim: int, hidden_dim: int, output_dim: int) -> None:
        super().__init__()
        self.fc1 = nn.Linear(input_dim, hidden_dim)
        self.activation = nn.GELU()
        self.fc2 = nn.Linear(hidden_dim, output_dim)
        nn.init.trunc_normal_(self.fc1.weight, std=0.02)
        nn.init.zeros_(self.fc1.bias)
        nn.init.trunc_normal_(self.fc2.weight, std=0.02)
        nn.init.zeros_(self.fc2.bias)

    def forward(self, hidden: Tensor) -> Tensor:
        return self.fc2(self.activation(self.fc1(hidden)))


class _DuneTransformerProjector(nn.Module):
    """One expendable pre-LN transformer block followed by a teacher readout."""

    def __init__(self, input_dim: int, output_dim: int, num_heads: int) -> None:
        super().__init__()
        self.norm1 = nn.LayerNorm(input_dim, eps=1.0e-6)
        self.attention = nn.MultiheadAttention(input_dim, num_heads, dropout=0.0, batch_first=True)
        self.layer_scale1 = nn.Parameter(torch.full((input_dim,), 1.0e-4))
        self.norm2 = nn.LayerNorm(input_dim, eps=1.0e-6)
        self.mlp = nn.Sequential(
            nn.Linear(input_dim, 4 * input_dim),
            nn.GELU(),
            nn.Linear(4 * input_dim, input_dim),
        )
        self.layer_scale2 = nn.Parameter(torch.full((input_dim,), 1.0e-4))
        self.output = nn.Linear(input_dim, output_dim)

    def forward(self, hidden: Tensor, valid: Tensor) -> Tensor:
        normalized = self.norm1(hidden)
        attended = self.attention(
            normalized,
            normalized,
            normalized,
            key_padding_mask=~valid,
            need_weights=False,
        )[0]
        hidden = hidden + self.layer_scale1 * attended
        hidden = hidden + self.layer_scale2 * self.mlp(self.norm2(hidden))
        return self.output(hidden)


class VisionDistillStudent(nn.Module):
    """Dynamic-patch bidirectional Qwen image transformer for Stage-1."""

    def __init__(
        self,
        config: Any,
        teacher: VisualDistillTeacher | None = None,
        *,
        num_source_layers: int = 12,
        arm: str = "A",
        visual_attention_initialization: str = "copy",
        visual_attention_train_norms: bool = False,
        visual_attention_shared_text_q: bool = False,
        visual_attention_shared_text_k: bool = False,
        visual_attention_shared_text_o: bool = False,
        shared_down_projection: bool = False,
        train_support_projections: bool = False,
        write_before_read: bool = False,
        message_only: bool = False,
        teacher_dim: int | None = None,
        amplitude_weight: float = 1.0,
        direction_weight: float = 1.0,
        amplitude_loss: str = "smooth_l1",
        smooth_l1_beta: float = 0.001,
        teacher_mean: Tensor | None = None,
        teacher_std: Tensor | None = None,
        teacher_stats_mode: str = "none",
        teacher_stats_momentum: float = 0.99,
        teacher_stats_eps: float = 1e-6,
        visualization_steps: int = 0,
        visualization_images: int = 4,
        lora_rank: int = 64,
        lora_alpha: int = 8,
        lora_use_rslora: bool = True,
        lora_targets: list[str] | None = None,
        layerwise_weight: float = 0.0,
        final_loss_weight: float = 1.0,
        layerwise_target: str = "matched_blocks",
        layerwise_warmup_steps: int = 0,
        layerwise_alignment: str = "fixed",
        shared_readout_deep_supervision: bool = False,
        stage1_projector: str = "linear",
        attention_distill_weight: float = 0.0,
        value_relation_distill_weight: float = 0.0,
        patch_relation_weight: float = 0.0,
        isolated_stem_init: bool = False,
    ) -> None:
        super().__init__()
        if num_source_layers > int(config.num_hidden_layers):
            raise ValueError("num_source_layers exceeds the Qwen configuration depth")
        if str(getattr(config, "model_type", "")) != "qwen3":
            raise ValueError("native Stage-1 currently requires a Qwen3 configuration")
        if int(config.head_dim) // 2 != 64:
            raise ValueError("native Stage-1 requires 128-dimensional attention heads")
        arm = arm.upper()
        if arm not in {"A", "B", "C", "C_COPY", "C_COPY_LORA", "D", "E", "LORA"}:
            raise ValueError(
                "vision-distill arm must be A, B, C, C_COPY, C_COPY_LORA, D, E, "
                f"or LORA, got {arm!r}"
            )
        visual_attention_initialization = visual_attention_initialization.lower()
        if visual_attention_initialization not in {"copy", "random"}:
            raise ValueError(
                "visual_attention_initialization must be copy or random, got "
                f"{visual_attention_initialization!r}"
            )
        if arm != "E" and visual_attention_initialization != "copy":
            raise ValueError("random visual attention initialization requires ARM E")
        if arm != "E" and visual_attention_train_norms:
            raise ValueError("visual attention norms require ARM E")
        if visual_attention_shared_text_q and (
            arm != "E" or visual_attention_shared_text_k or visual_attention_shared_text_o
        ):
            raise ValueError("shared text Q requires ARM E without shared K/O")
        if arm != "E" and visual_attention_shared_text_k:
            raise ValueError("shared text K requires ARM E")
        if arm != "E" and visual_attention_shared_text_o:
            raise ValueError("shared text O requires ARM E")
        if visual_attention_shared_text_k and visual_attention_shared_text_o:
            raise ValueError("visual attention cannot share both text K and text O")
        if write_before_read and arm not in {"C", "C_COPY", "C_COPY_LORA"}:
            raise ValueError("write-before-read requires ARM C/C_COPY/C_COPY_LORA")
        if message_only and not write_before_read:
            raise ValueError("message-only visual FFN requires write-before-read")
        if shared_down_projection and arm != "C_COPY":
            raise ValueError("shared down projection requires ARM C_COPY")
        if shared_down_projection and (write_before_read or message_only):
            raise ValueError("shared down projection uses the ordinary attention-then-FFN schedule")
        stage1_projector = str(stage1_projector).lower()
        if stage1_projector not in {"linear", "unic_lp", "dune_tp"}:
            raise ValueError("stage1_projector must be linear, unic_lp, or dune_tp")
        attention_distill_weight = float(attention_distill_weight)
        value_relation_distill_weight = float(value_relation_distill_weight)
        if attention_distill_weight < 0 or value_relation_distill_weight < 0:
            raise ValueError("attention distillation weights must be nonnegative")
        if value_relation_distill_weight > 0 and attention_distill_weight == 0:
            raise ValueError("value-relation distillation requires attention distillation")
        if (attention_distill_weight > 0 or value_relation_distill_weight > 0) and (
            arm != "E" or visual_attention_initialization != "copy"
        ):
            raise ValueError("attention distillation requires copied ARM E visual attention")
        if attention_distill_weight > 0 and num_source_layers < 27:
            raise ValueError("attention distillation requires at least 27 student layers")
        config.is_causal = False
        config.use_cache = False
        self.config = config
        self.arm = arm
        self.visual_attention_initialization = visual_attention_initialization
        self.visual_attention_train_norms = bool(visual_attention_train_norms)
        self.visual_attention_shared_text_q = bool(visual_attention_shared_text_q)
        self.visual_attention_shared_text_k = bool(visual_attention_shared_text_k)
        self.visual_attention_shared_text_o = bool(visual_attention_shared_text_o)
        self.shared_down_projection = bool(shared_down_projection)
        self.train_support_projections = bool(train_support_projections)
        self.write_before_read = bool(write_before_read)
        self.message_only = bool(message_only)
        self.stage1_projector = stage1_projector
        self.attention_distill_weight = attention_distill_weight
        self.value_relation_distill_weight = value_relation_distill_weight
        self.config.visual_expert_write_before_read = self.write_before_read
        self.config.visual_expert_message_only = self.message_only
        self.config.visual_expert_shared_down_projection = self.shared_down_projection
        self.model = _ImageQwenTrunk(config, num_source_layers)
        if arm in {"C", "C_COPY", "C_COPY_LORA", "D"}:
            self._install_visual_branches(
                with_visual_norms=(
                    arm in {"C", "C_COPY", "C_COPY_LORA"} and not self.shared_down_projection
                )
            )
        if arm == "E":
            # Independent image-token q/k/v/o projections. The original Qwen
            # attention projections remain the frozen text path; the visual
            # siblings are copied from them after pretrained weights are loaded.
            config.visual_expert = True
            config.visual_expert_ffn = False
            config.visual_expert_norm = self.visual_attention_train_norms
            config.visual_expert_attention = True
            config.visual_expert_attention_shared_text_q = self.visual_attention_shared_text_q
            config.visual_expert_attention_shared_text_k = self.visual_attention_shared_text_k
            config.visual_expert_attention_shared_text_o = self.visual_attention_shared_text_o
            config.visual_expert_layers = None
            config.visual_expert_gate = False
            install_visual_experts(self.model, config)
        elif arm in {"LORA", "C_COPY_LORA"}:
            targets = lora_targets or [
                "q_proj",
                "k_proj",
                "v_proj",
                "o_proj",
                "gate_proj",
                "up_proj",
                "down_proj",
            ]
            if lora_rank <= 0 or lora_alpha <= 0 or len(targets) != len(set(targets)):
                raise ValueError("LoRA rank/alpha must be positive and targets must be unique")
            config.visual_expert = arm == "C_COPY_LORA"
            config.visual_expert_ffn = arm == "C_COPY_LORA"
            config.visual_expert_norm = arm == "C_COPY_LORA"
            config.visual_expert_attention = False
            config.visual_expert_lora = True
            config.visual_expert_layers = None
            config.visual_lora_rank = int(lora_rank)
            config.visual_lora_alpha = int(lora_alpha)
            config.visual_lora_use_rslora = bool(lora_use_rslora)
            config.visual_lora_condition_on_input = False
            config.visual_lora_targets = list(targets)
            install_visual_lora(self.model, config)
            routed = getattr(self.model, "_visual_routed_modules", [])
            if len(routed) != num_source_layers * len(targets):
                raise ValueError(
                    f"LoRA targets are incomplete: installed {len(routed)}, "
                    f"expected {num_source_layers * len(targets)}"
                )
            init_visual_lora(self.model)
        self.patch_projection = nn.Linear(16 * 16 * 3, config.hidden_size, bias=True)
        dim = teacher_dim if teacher_dim is not None else getattr(teacher, "feature_dim", None)
        if dim is None:
            raise ValueError("teacher_dim is required when constructing without a teacher")
        self.teacher_dim = int(dim)
        self.distill_projection = nn.Linear(config.hidden_size, int(dim), bias=True)
        # Match Qwen's initialization scale rather than nn.Linear's much wider
        # default Kaiming-uniform initialization. These are the only two modules
        # that do not come from the source checkpoint.
        init_std = float(getattr(config, "initializer_range", 0.02))
        # Optional objective modules below draw from the global RNG when built.
        # Drawing the stem/head here keeps their initialization identical across
        # arms; the legacy order (after those modules) reproduces old runs.
        self.isolated_stem_init = bool(isolated_stem_init)
        if self.isolated_stem_init:
            self._init_stem_and_head(init_std)
        self.unic_lp_projectors = (
            nn.ModuleList(
                [
                    _UnicProjector(
                        int(config.hidden_size),
                        4 * int(config.hidden_size)
                        if index + 1 == num_source_layers
                        else int(config.hidden_size),
                        int(dim),
                    )
                    for index in range(num_source_layers)
                ]
            )
            if self.stage1_projector == "unic_lp"
            else None
        )
        self.dune_tp_projector = (
            _DuneTransformerProjector(
                int(config.hidden_size), int(dim), int(config.num_attention_heads)
            )
            if self.stage1_projector == "dune_tp"
            else None
        )
        self.layerwise_weight = float(layerwise_weight)
        if self.layerwise_weight < 0:
            raise ValueError("layerwise_weight must be nonnegative")
        self.final_loss_weight = float(final_loss_weight)
        self.layerwise_target = str(layerwise_target)
        if self.final_loss_weight < 0:
            raise ValueError("final_loss_weight must be nonnegative")
        if self.layerwise_target not in {"matched_blocks", "final"}:
            raise ValueError("layerwise_target must be matched_blocks or final")
        if self.layerwise_target == "final" and (
            self.layerwise_weight <= 0 or layerwise_alignment != "fixed"
        ):
            raise ValueError("final layerwise targets require positive fixed layerwise supervision")
        if self.final_loss_weight == 0 and (
            self.layerwise_weight <= 0 or layerwise_alignment != "fixed" or self.arm != "E"
        ):
            raise ValueError(
                "intermediate-only supervision requires ARM-E with fixed layerwise loss"
            )
        self.layerwise_warmup_steps = int(layerwise_warmup_steps)
        if self.layerwise_warmup_steps < 0:
            raise ValueError("layerwise_warmup_steps must be nonnegative")
        if self.layerwise_warmup_steps > 0 and self.layerwise_weight == 0:
            raise ValueError("layerwise_warmup_steps requires positive layerwise_weight")
        self._layerwise_step = 0
        self.patch_relation_weight = float(patch_relation_weight)
        if self.patch_relation_weight < 0:
            raise ValueError("patch_relation_weight must be nonnegative")
        self.layerwise_num_layers = 27 if self.layerwise_weight > 0 else 0
        if self.layerwise_num_layers > num_source_layers:
            raise ValueError("layerwise distillation requires at least 27 student layers")
        self.layerwise_alignment = str(layerwise_alignment).lower()
        if self.layerwise_alignment not in {"fixed", "monotone_latent"}:
            raise ValueError("layerwise_alignment must be fixed or monotone_latent")
        if self.layerwise_alignment != "fixed" and self.layerwise_weight == 0:
            raise ValueError("learned layerwise alignment requires positive layerwise_weight")
        self.shared_readout_deep_supervision = bool(shared_readout_deep_supervision)
        if self.shared_readout_deep_supervision and self.layerwise_weight > 0:
            raise ValueError(
                "shared-readout deep supervision and teacher-block layerwise distillation "
                "are mutually exclusive"
            )
        auxiliary_objectives = sum(
            (
                self.layerwise_weight > 0,
                self.shared_readout_deep_supervision,
                self.stage1_projector != "linear",
                self.attention_distill_weight > 0,
            )
        )
        if auxiliary_objectives > 1:
            raise ValueError(
                "layerwise, shared-readout, UNIC/DUNE projector, and attention "
                "distillation objectives are mutually exclusive"
            )
        if self.layerwise_alignment == "monotone_latent" and (
            num_source_layers != self.layerwise_num_layers + 1
        ):
            raise ValueError(
                "the monotone_latent pilot requires exactly one more student layer "
                "than teacher blocks"
            )
        self.layerwise_alignment_logits = (
            nn.Parameter(torch.zeros(num_source_layers))
            if self.layerwise_alignment == "monotone_latent"
            else None
        )
        self.layerwise_projection = (
            nn.Sequential(
                Qwen3RMSNorm(config.hidden_size, eps=config.rms_norm_eps),
                nn.Linear(config.hidden_size, int(dim), bias=True),
            )
            if self.layerwise_weight > 0
            else None
        )
        if not self.isolated_stem_init:
            self._init_stem_and_head(init_std)
        # True only when the optional modules actually moved the legacy draws.
        self.stem_init_differs_from_legacy = self.isolated_stem_init and (
            self.unic_lp_projectors is not None
            or self.dune_tp_projector is not None
            or self.layerwise_projection is not None
        )
        if self.stage1_projector != "linear":
            self.distill_projection.requires_grad_(False)
        if self.layerwise_projection is not None:
            nn.init.ones_(self.layerwise_projection[0].weight)
            nn.init.normal_(self.layerwise_projection[1].weight, mean=0.0, std=init_std)
            nn.init.zeros_(self.layerwise_projection[1].bias)
        self.amplitude_weight = float(amplitude_weight)
        self.direction_weight = float(direction_weight)
        if amplitude_loss not in ("smooth_l1", "mse"):
            raise ValueError("amplitude_loss must be smooth_l1 or mse")
        self.amplitude_loss = amplitude_loss
        self.smooth_l1_beta = float(smooth_l1_beta)
        if teacher_stats_mode == "none" and teacher_mean is not None:
            # Backward-compatible fixed-stats constructor contract.
            teacher_stats_mode = "fixed_target"
        if teacher_stats_mode not in {"none", "fixed_target", "online_symmetric"}:
            raise ValueError("teacher_stats_mode must be none, fixed_target, or online_symmetric")
        if not 0 <= teacher_stats_momentum < 1:
            raise ValueError("teacher_stats_momentum must be in [0, 1)")
        if teacher_stats_eps <= 0:
            raise ValueError("teacher_stats_eps must be positive")
        if (teacher_mean is None) != (teacher_std is None):
            raise ValueError("teacher_mean and teacher_std must be provided together")
        if teacher_stats_mode == "online_symmetric" and teacher_mean is not None:
            raise ValueError("online teacher statistics cannot take fixed mean/std")
        if teacher_stats_mode == "fixed_target" and teacher_mean is None:
            raise ValueError("fixed_target teacher statistics require mean/std")
        if teacher_stats_mode == "online_symmetric":
            teacher_mean = torch.zeros(int(dim))
            teacher_std = torch.ones(int(dim))
        elif teacher_mean is None or teacher_std is None:  # both None (checked above)
            teacher_mean = torch.empty(0)
            teacher_std = torch.empty(0)
        elif teacher_mean.shape != (int(dim),) or teacher_std.shape != (int(dim),):
            raise ValueError(f"teacher mean/std must both have shape ({int(dim)},)")
        # A saved encoder-backed VLM rebuilds this nested tower under HF's meta
        # device before the outer checkpoint materializes it. Shape validation
        # still applies there, but scalar-value reads are invalid on meta tensors.
        if teacher_mean.device.type != "meta":
            if not torch.isfinite(teacher_mean).all() or not torch.isfinite(teacher_std).all():
                raise ValueError("teacher mean/std must be finite")
            if teacher_std.numel() and not torch.all(teacher_std > 0):
                raise ValueError("teacher std must be strictly positive")
        # Derived from the immutable stats artifact and deliberately omitted
        # from model.safetensors; its path+content hash live in the manifest.
        self.teacher_stats_mode = teacher_stats_mode
        self.teacher_stats_momentum = float(teacher_stats_momentum)
        self.teacher_stats_eps = float(teacher_stats_eps)
        online_stats = teacher_stats_mode == "online_symmetric"
        self.register_buffer("teacher_mean", teacher_mean.float(), persistent=online_stats)
        self.register_buffer("teacher_std", teacher_std.float(), persistent=online_stats)
        self.register_buffer(
            "teacher_second_moment", torch.zeros(int(dim)), persistent=online_stats
        )
        self.register_buffer(
            "teacher_stats_updates", torch.zeros((), dtype=torch.long), persistent=online_stats
        )
        layerwise_online_stats = online_stats and self.layerwise_weight > 0
        layerwise_stats_shape = (
            (self.layerwise_num_layers, int(dim)) if layerwise_online_stats else (0, int(dim))
        )
        self.register_buffer(
            "layerwise_teacher_mean",
            torch.zeros(layerwise_stats_shape),
            persistent=layerwise_online_stats,
        )
        self.register_buffer(
            "layerwise_teacher_std",
            torch.ones(layerwise_stats_shape),
            persistent=layerwise_online_stats,
        )
        self.register_buffer(
            "layerwise_teacher_second_moment",
            torch.zeros(layerwise_stats_shape),
            persistent=layerwise_online_stats,
        )
        self.register_buffer(
            "layerwise_teacher_stats_updates",
            torch.zeros((), dtype=torch.long),
            persistent=layerwise_online_stats,
        )
        self.visualization_steps = int(visualization_steps)
        self.visualization_images = int(visualization_images)
        self.gradient_checkpointing = False
        # Keep the frozen teacher outside the module registry/checkpoint/optimizer.
        object.__setattr__(self, "_teacher", teacher)
        for layer in self.model.layers:
            layer.self_attn.is_causal = False
            layer.self_attn.config.is_causal = False
        self._set_arm_trainability()

    def _install_visual_branches(self, *, with_visual_norms: bool) -> None:
        """Add C/D branches under the normal VLM visual-expert state-dict paths."""
        std = float(getattr(self.config, "initializer_range", 0.02) or 0.02)
        for layer in self.model.layers:
            layer.mlp.mlp_visual = (
                SharedDownVisualFFN(layer.mlp)
                if self.shared_down_projection
                else type(layer.mlp)(self.config)
            )
            for module in layer.mlp.mlp_visual.modules():
                if isinstance(module, nn.Linear):
                    nn.init.normal_(module.weight, mean=0.0, std=std)
                    if module.bias is not None:
                        nn.init.zeros_(module.bias)
            if with_visual_norms:
                layer.input_layernorm.norm_visual = Qwen3RMSNorm(
                    self.config.hidden_size, eps=self.config.rms_norm_eps
                )
                layer.post_attention_layernorm.norm_visual = Qwen3RMSNorm(
                    self.config.hidden_size, eps=self.config.rms_norm_eps
                )
                nn.init.ones_(layer.input_layernorm.norm_visual.weight)
                nn.init.ones_(layer.post_attention_layernorm.norm_visual.weight)

    def _set_arm_trainability(self) -> None:
        """Apply the exact Stage-1 arm trainable boundary."""
        for parameter in self.parameters():
            parameter.requires_grad_(self.arm in {"A", "B"})
        if self.arm in {"C", "C_COPY", "C_COPY_LORA", "D"}:
            for layer in self.model.layers:
                layer.mlp.mlp_visual.requires_grad_(True)
                if self.arm in {"C", "C_COPY", "C_COPY_LORA"} and not self.shared_down_projection:
                    layer.input_layernorm.norm_visual.requires_grad_(True)
                    layer.post_attention_layernorm.norm_visual.requires_grad_(True)
        elif self.arm == "E":
            for module in getattr(self.model, "_visual_routed_modules", []):
                getattr(module, module._visual_sibling_attr).requires_grad_(True)
        if self.arm in {"LORA", "C_COPY_LORA"}:
            for module in getattr(self.model, "_visual_routed_modules", []):
                module.lora_A.requires_grad_(True)
                module.lora_B.requires_grad_(True)
        train_support = not self.shared_down_projection or self.train_support_projections
        if self.layerwise_alignment_logits is not None and train_support:
            self.layerwise_alignment_logits.requires_grad_(True)
        if self.layerwise_projection is not None and train_support:
            self.layerwise_projection.requires_grad_(True)
        if train_support:
            self.patch_projection.requires_grad_(True)
            if self.stage1_projector == "linear":
                self.distill_projection.requires_grad_(True)
            elif self.stage1_projector == "unic_lp":
                if self.unic_lp_projectors is None:
                    raise RuntimeError("UNIC LP projector was not constructed")
                self.unic_lp_projectors.requires_grad_(True)
            else:
                if self.dune_tp_projector is None:
                    raise RuntimeError("DUNE TP projector was not constructed")
                self.dune_tp_projector.requires_grad_(True)
        if self.final_loss_weight == 0:
            # These parameters have no loss path from student blocks 1..27.
            # Freeze explicitly so DDP and AdamW do not update them via zero grads.
            self.distill_projection.requires_grad_(False)
            for layer in self.model.layers[self.layerwise_num_layers :]:
                layer.requires_grad_(False)

    def trainable_contract(self) -> dict[str, Any]:
        names = sorted(
            name for name, parameter in self.named_parameters() if parameter.requires_grad
        )
        return {
            "arm": self.arm,
            "trainable_parameter_names": names,
            "trainable_parameter_count": sum(
                parameter.numel() for parameter in self.parameters() if parameter.requires_grad
            ),
        }

    @property
    def teacher(self) -> VisualDistillTeacher | None:
        return object.__getattribute__(self, "_teacher")

    def gradient_checkpointing_enable(self, **_: Any) -> None:
        self.gradient_checkpointing = True

    def gradient_checkpointing_disable(self) -> None:
        self.gradient_checkpointing = False

    def effective_layerwise_weight(self) -> float:
        if self.layerwise_warmup_steps == 0:
            return self.layerwise_weight
        progress = min(self._layerwise_step / self.layerwise_warmup_steps, 1.0)
        return self.layerwise_weight * progress

    def _init_stem_and_head(self, init_std: float) -> None:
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

    @classmethod
    def from_qwen_pretrained(
        cls,
        source: str = "Qwen/Qwen3-0.6B",
        *,
        teacher: VisualDistillTeacher | None = None,
        teacher_dim: int | None = None,
        num_source_layers: int = 12,
        arm: str = "A",
        attn_implementation: str = "flash_attention_2",
        random_init: bool = False,
        random_init_ffn: bool = False,
        **kwargs: Any,
    ) -> VisionDistillStudent:
        arm = arm.upper()
        random_init = arm == "B"
        random_init_ffn = False
        if random_init and random_init_ffn:
            raise ValueError("random_init and random_init_ffn are mutually exclusive")
        config = AutoConfig.from_pretrained(source)
        config._attn_implementation = attn_implementation
        result = cls(
            config,
            teacher,
            num_source_layers=num_source_layers,
            arm=arm,
            teacher_dim=teacher_dim,
            **kwargs,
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
            result.config.vision_distill_random_init_ffn = False
            result.config.vision_distill_arm = arm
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
        expected_missing = {"rotary_emb.inv_freq"} | {
            key
            for key in result.model.state_dict()
            if ".mlp_visual." in key
            or ".norm_visual." in key
            or ".proj_visual." in key
            or ".lora_A." in key
            or ".lora_B." in key
        }
        missing = set(load.missing_keys) - expected_missing
        if missing or load.unexpected_keys:
            raise RuntimeError(
                f"invalid Qwen trunk mapping: missing={sorted(missing)}, "
                f"unexpected={sorted(load.unexpected_keys)}"
            )
        if random_init_ffn:
            std = float(getattr(config, "initializer_range", 0.02) or 0.02)
            with torch.no_grad():
                for layer in result.model.layers:
                    for module in layer.mlp.modules():
                        if isinstance(module, nn.Linear):
                            nn.init.normal_(module.weight, mean=0.0, std=std)
                            if module.bias is not None:
                                nn.init.zeros_(module.bias)
        if arm in {"C_COPY", "C_COPY_LORA"}:
            with torch.no_grad():
                for layer in result.model.layers:
                    text_mlp = {
                        key: value
                        for key, value in layer.mlp.state_dict().items()
                        if not key.startswith("mlp_visual.")
                    }
                    visual_keys = set(layer.mlp.mlp_visual.state_dict())
                    layer.mlp.mlp_visual.load_state_dict(
                        {key: value for key, value in text_mlp.items() if key in visual_keys}
                    )
                    if not result.shared_down_projection:
                        layer.input_layernorm.norm_visual.weight.copy_(layer.input_layernorm.weight)
                        layer.post_attention_layernorm.norm_visual.weight.copy_(
                            layer.post_attention_layernorm.weight
                        )
        elif arm == "E":
            # Text-copy initialization is also the invariant initialization for
            # optional visual norms. Random attention changes only q/k/v/o.
            init_visual_experts_from_text(result.model)
            if result.visual_attention_initialization == "random":
                std = float(getattr(config, "initializer_range", 0.02) or 0.02)
                with torch.no_grad():
                    for layer in result.model.layers:
                        projection_names = tuple(
                            name
                            for name in ("q_proj", "k_proj", "v_proj", "o_proj")
                            if not (result.visual_attention_shared_text_k and name == "k_proj")
                            and not (result.visual_attention_shared_text_o and name == "o_proj")
                            and not (result.visual_attention_shared_text_q and name == "q_proj")
                        )
                        for name in projection_names:
                            module = getattr(layer.self_attn, name).proj_visual
                            nn.init.normal_(module.weight, mean=0.0, std=std)
                            if module.bias is not None:
                                nn.init.zeros_(module.bias)
        result.config.vision_distill_source = source
        result.config.vision_distill_base_name = getattr(config, "_name_or_path", source)
        result.config.vision_distill_num_source_layers = num_source_layers
        result.config.vision_distill_random_init = False
        result.config.vision_distill_random_init_ffn = random_init_ffn
        result.config.vision_distill_arm = arm
        result.config.vision_distill_visual_attention_initialization = (
            result.visual_attention_initialization
        )
        result.config.vision_distill_visual_attention_train_norms = (
            result.visual_attention_train_norms
        )
        result.config.vision_distill_visual_attention_shared_text_q = (
            result.visual_attention_shared_text_q
        )
        result.config.vision_distill_visual_attention_shared_text_k = (
            result.visual_attention_shared_text_k
        )
        result.config.vision_distill_visual_attention_shared_text_o = (
            result.visual_attention_shared_text_o
        )
        result._set_arm_trainability()
        del source_model
        return result

    @staticmethod
    def loss_sums(
        student: Tensor,
        teacher: Tensor,
        beta: float = 0.001,
        amplitude_loss: str = "smooth_l1",
        valid_mask: Tensor | None = None,
    ) -> dict[str, Tensor]:
        """Unreduced objective components for globally counted DDP means."""
        # The default 1e-8 norm floor gives a 1e8 derivative at a zero student
        # vector. Stage-1 and caption-time continuation share the safer exact
        # implementation so their objectives cannot drift apart.
        return siglip2_distill_loss_sums(
            student,
            teacher,
            beta=beta,
            amplitude_loss=amplitude_loss,
            valid_mask=valid_mask,
            cosine_eps=COSINE_EPS,
        )

    @staticmethod
    def patch_relation_loss_sums(
        student: Tensor, teacher: Tensor, valid_mask: Tensor
    ) -> dict[str, Tensor]:
        """Per-image cosine-Gram MSE over valid patches.

        Each image is normalized by its own valid pair count before images are
        summed. This keeps portrait/landscape grids equally weighted and makes
        right padding invisible to both the value and gradient.
        """
        if student.shape != teacher.shape or student.shape[:2] != valid_mask.shape:
            raise ValueError("patch-relation student, teacher, and mask shapes must match")
        mask = valid_mask.bool()
        valid_images = mask.any(dim=1)
        student_unit = F.normalize(student.float(), dim=-1, eps=COSINE_EPS)
        teacher_unit = F.normalize(teacher.float(), dim=-1, eps=COSINE_EPS)
        student_gram = torch.bmm(student_unit, student_unit.transpose(1, 2))
        teacher_gram = torch.bmm(teacher_unit, teacher_unit.transpose(1, 2))
        pair_mask = mask[:, :, None] & mask[:, None, :]
        pair_count = pair_mask.sum(dim=(1, 2)).clamp_min(1)
        per_image = (student_gram - teacher_gram).square().masked_fill(~pair_mask, 0).sum(
            dim=(1, 2)
        ) / pair_count
        return {
            "patch_relation_sum": per_image[valid_images].sum(),
            "patch_relation_count": valid_images.sum().to(per_image),
        }

    @staticmethod
    def _head_averaged_relation(
        left: Tensor,
        right: Tensor,
        valid_mask: Tensor,
        scale: float,
    ) -> Tensor:
        scores = torch.matmul(left, right.transpose(-2, -1)) * scale
        scores = scores.masked_fill(~valid_mask[:, None, None, :], torch.finfo(scores.dtype).min)
        relation = scores.float().softmax(dim=-1).mean(dim=1)
        return relation.masked_fill(~valid_mask[..., None], 0)

    @staticmethod
    def _relation_kl_sum(student: Tensor, teacher: Tensor, valid_mask: Tensor) -> Tensor:
        if student.shape != teacher.shape or student.shape[:2] != valid_mask.shape:
            raise ValueError("attention-relation student, teacher, and mask shapes must match")
        target = teacher.float()
        log_student = student.float().clamp_min(1.0e-12).log()
        per_key = torch.special.xlogy(target, target) - target * log_student
        pair_mask = valid_mask[..., None] & valid_mask[:, None, :]
        return per_key.masked_fill(~pair_mask, 0).sum()

    def _student_relation_loss_sums(
        self,
        layer: nn.Module,
        hidden: Tensor,
        position_embeddings: tuple[Tensor, Tensor],
        valid_mask: Tensor,
        teacher_attention: Tensor,
        teacher_values: Tensor | None,
    ) -> tuple[Tensor, Tensor]:
        attention = layer.self_attn
        normalized = layer.input_layernorm(hidden)
        shape = (*normalized.shape[:2], -1, int(attention.head_dim))
        queries = attention.q_norm(attention.q_proj(normalized).view(shape)).transpose(1, 2)
        keys = attention.k_norm(attention.k_proj(normalized).view(shape)).transpose(1, 2)
        values = attention.v_proj(normalized).view(shape).transpose(1, 2)
        cos, sin = position_embeddings
        queries, keys = apply_rotary_pos_emb(queries, keys, cos, sin)
        keys = repeat_kv(keys, int(attention.num_key_value_groups))
        student_attention = self._head_averaged_relation(
            queries, keys, valid_mask, float(attention.scaling)
        )
        attention_sum = self._relation_kl_sum(student_attention, teacher_attention, valid_mask)
        value_sum = attention_sum.new_zeros(())
        if teacher_values is not None:
            student_values = self._head_averaged_relation(
                values, values, valid_mask, float(attention.head_dim) ** -0.5
            )
            value_sum = self._relation_kl_sum(student_values, teacher_values, valid_mask)
        return attention_sum, value_sum

    def _project_training_features(
        self,
        hidden: Tensor,
        student_blocks: tuple[Tensor, ...],
        valid_mask: Tensor,
    ) -> Tensor:
        if self.stage1_projector == "linear":
            projected = self.distill_projection(hidden)
        elif self.stage1_projector == "unic_lp":
            if self.unic_lp_projectors is None or len(student_blocks) != len(
                self.unic_lp_projectors
            ):
                raise RuntimeError("UNIC LP requires every student post-block state")
            projected = sum(
                projector(block)
                for projector, block in zip(self.unic_lp_projectors, student_blocks, strict=True)
            )
        else:
            if self.dune_tp_projector is None:
                raise RuntimeError("DUNE TP projector was not constructed")
            projected = self.dune_tp_projector(hidden, valid_mask)
        return projected.masked_fill(~valid_mask[..., None], 0)

    @torch.no_grad()
    def _update_online_teacher_stats(self, teacher: Tensor, valid_mask: Tensor) -> None:
        """Update DDP-consistent per-channel moments from valid teacher patches."""
        if self.teacher_stats_mode != "online_symmetric" or not self.training:
            return
        valid = teacher.float()[valid_mask]
        if valid.numel() == 0:
            raise ValueError("online teacher statistics require at least one valid patch")
        total = valid.sum(0)
        square_total = valid.square().sum(0)
        count = valid.new_tensor(float(valid.shape[0]))
        if torch.distributed.is_available() and torch.distributed.is_initialized():
            torch.distributed.all_reduce(total)
            torch.distributed.all_reduce(square_total)
            torch.distributed.all_reduce(count)
        batch_mean = total / count
        batch_second = square_total / count
        if int(self.teacher_stats_updates.item()) == 0:
            self.teacher_mean.copy_(batch_mean)
            self.teacher_second_moment.copy_(batch_second)
        else:
            momentum = self.teacher_stats_momentum
            self.teacher_mean.mul_(momentum).add_(batch_mean, alpha=1 - momentum)
            self.teacher_second_moment.mul_(momentum).add_(batch_second, alpha=1 - momentum)
        variance = self.teacher_second_moment - self.teacher_mean.square()
        self.teacher_std.copy_(variance.clamp_min(self.teacher_stats_eps).sqrt())
        self.teacher_stats_updates.add_(1)

    @torch.no_grad()
    def _update_online_layerwise_teacher_stats(
        self, teacher_blocks: tuple[Tensor, ...] | list[Tensor], valid_mask: Tensor
    ) -> None:
        """Update one independent DDP-synchronized distribution per teacher block."""
        if self.teacher_stats_mode != "online_symmetric" or not self.training:
            return
        if len(teacher_blocks) != self.layerwise_num_layers:
            raise ValueError("layerwise online statistics require every mapped teacher block")
        count = valid_mask.sum().to(device=teacher_blocks[0].device, dtype=torch.float32)
        totals = []
        square_totals = []
        for block in teacher_blocks:
            valid = block.detach().float()[valid_mask]
            totals.append(valid.sum(0))
            square_totals.append(valid.square().sum(0))
        total = torch.stack(totals)
        square_total = torch.stack(square_totals)
        if torch.distributed.is_available() and torch.distributed.is_initialized():
            torch.distributed.all_reduce(total)
            torch.distributed.all_reduce(square_total)
            torch.distributed.all_reduce(count)
        if not bool(count > 0):
            raise ValueError("layerwise online statistics require at least one valid patch")
        batch_mean = total / count
        batch_second = square_total / count
        if int(self.layerwise_teacher_stats_updates.item()) == 0:
            self.layerwise_teacher_mean.copy_(batch_mean)
            self.layerwise_teacher_second_moment.copy_(batch_second)
        else:
            momentum = self.teacher_stats_momentum
            self.layerwise_teacher_mean.mul_(momentum).add_(batch_mean, alpha=1 - momentum)
            self.layerwise_teacher_second_moment.mul_(momentum).add_(
                batch_second, alpha=1 - momentum
            )
        variance = self.layerwise_teacher_second_moment - self.layerwise_teacher_mean.square()
        self.layerwise_teacher_std.copy_(variance.clamp_min(self.teacher_stats_eps).sqrt())
        self.layerwise_teacher_stats_updates.add_(1)

    @staticmethod
    def _route_tokenwise(
        text_module: nn.Module,
        visual_module: nn.Module,
        hidden_states: Tensor,
        visual_token_mask: Tensor,
    ) -> Tensor:
        """Route image tokens while retaining the frozen text path for integration."""
        if bool(visual_token_mask.all()):
            return visual_module(hidden_states)
        if not bool(visual_token_mask.any()):
            return text_module(hidden_states)
        text = text_module(hidden_states)
        visual = visual_module(hidden_states)
        return torch.where(visual_token_mask[..., None], visual, text)

    def _visual_layer_forward(
        self,
        layer: nn.Module,
        hidden_states: Tensor,
        *,
        visual_token_mask: Tensor,
        attention_mask: Tensor,
        position_ids: Tensor,
        position_embeddings: tuple[Tensor, Tensor],
    ) -> Tensor:
        if self.write_before_read:
            visual_normalized = layer.post_attention_layernorm.norm_visual(hidden_states)
            visual_delta = layer.mlp.mlp_visual(visual_normalized)
            message_hidden_states = hidden_states + visual_delta * visual_token_mask[..., None].to(
                visual_delta.dtype
            )
            residual = hidden_states if self.message_only else message_hidden_states
            hidden_states = message_hidden_states
        else:
            residual = hidden_states
        if self.arm in {"C", "C_COPY", "C_COPY_LORA"} and not self.shared_down_projection:
            normalized = self._route_tokenwise(
                layer.input_layernorm,
                layer.input_layernorm.norm_visual,
                hidden_states,
                visual_token_mask,
            )
        else:
            normalized = layer.input_layernorm(hidden_states)
        lora_modules = [
            module
            for module in layer.self_attn.modules()
            if getattr(module, "_visual_lora_installed", False)
        ]
        for module in lora_modules:
            module._visual_mask = visual_token_mask[..., None].to(dtype=normalized.dtype)
        try:
            attended, _ = layer.self_attn(
                hidden_states=normalized,
                attention_mask=attention_mask,
                position_ids=position_ids,
                position_embeddings=position_embeddings,
                use_cache=False,
            )
        finally:
            for module in lora_modules:
                module._visual_mask = None
        hidden_states = residual + attended
        if self.write_before_read:
            return hidden_states
        residual = hidden_states
        if self.arm in {"C", "C_COPY", "C_COPY_LORA"} and not self.shared_down_projection:
            normalized = self._route_tokenwise(
                layer.post_attention_layernorm,
                layer.post_attention_layernorm.norm_visual,
                hidden_states,
                visual_token_mask,
            )
        else:
            normalized = layer.post_attention_layernorm(hidden_states)
        if self.shared_down_projection:
            text = layer.mlp(normalized)
            visual = layer.mlp.down_proj(layer.mlp.mlp_visual(normalized))
            if bool(visual_token_mask.all()):
                routed = visual
            elif not bool(visual_token_mask.any()):
                routed = text
            else:
                routed = torch.where(visual_token_mask[..., None], visual, text)
        else:
            routed = self._route_tokenwise(
                layer.mlp, layer.mlp.mlp_visual, normalized, visual_token_mask
            )
        return residual + routed

    def _encode(
        self,
        pixel_patches: Tensor,
        mrope_coords: Tensor | None,
        valid_mask: Tensor | None = None,
        visual_token_mask: Tensor | None = None,
        return_intermediates: bool = False,
        teacher_attention_relations: tuple[Tensor, ...] | None = None,
        teacher_value_relations: tuple[Tensor, ...] | None = None,
        visual_rows_only: bool = False,
    ) -> (
        Tensor
        | tuple[Tensor, tuple[Tensor, ...]]
        | tuple[Tensor, tuple[Tensor, ...], dict[str, Tensor]]
    ):
        """Run the image trunk.

        ``visual_rows_only`` (ARM E, ``visual_token_mask`` equal to the valid
        mask) runs only the visual sibling of each routed projection. Padding rows
        are excluded as keys and zeroed at the end, so the valid rows and every
        gradient are those of the routed computation.
        """
        if pixel_patches.ndim != 3 or pixel_patches.shape[-1] != 768:
            raise ValueError(f"pixel_patches must be (B,N,768), got {tuple(pixel_patches.shape)}")
        hidden = self.patch_projection(pixel_patches)
        batch, length = hidden.shape[:2]
        if valid_mask is None:
            valid_mask = torch.ones((batch, length), dtype=torch.bool, device=hidden.device)
        if visual_token_mask is None:
            visual_token_mask = valid_mask
        if visual_token_mask.shape != valid_mask.shape:
            raise ValueError("visual_token_mask must match pixel_attention_mask")
        if visual_rows_only and (self.arm != "E" or visual_token_mask is not valid_mask):
            raise ValueError("visual_rows_only requires ARM E with every valid row visual")
        if teacher_attention_relations is not None:
            if len(teacher_attention_relations) != 27:
                raise ValueError("attention distillation requires 27 teacher relations")
            if len(self.model.layers) < 27:
                raise ValueError("attention distillation requires at least 27 student layers")
            if teacher_value_relations is not None and len(teacher_value_relations) != 27:
                raise ValueError("value-relation distillation requires 27 teacher relations")
        if mrope_coords is not None and mrope_coords.shape[-1] == 2:
            xy = mrope_coords
            mrope_coords = torch.cat((torch.zeros_like(xy[..., :1]), xy[..., 1:], xy[..., :1]), -1)
        if mrope_coords is None:
            side = int(length**0.5)
            if side * side != length:
                raise ValueError("mrope_coords are required for a non-square NaFlex sequence")
            mrope = build_mrope_position_ids(0, side, side, batch, hidden.device)
        else:
            if mrope_coords.shape != (batch, length, 3):
                raise ValueError("mrope_coords must be (B,N,3)")
            mrope = mrope_coords.permute(2, 0, 1)
        self.model.rotary_emb._mrope_positions = mrope
        routed_modules = getattr(self.model, "_visual_routed_modules", [])
        if self.arm == "E":
            route_mask = visual_token_mask[..., None].to(dtype=hidden.dtype)
            for module in routed_modules:
                module._visual_mask = route_mask
                if visual_rows_only:
                    module._visual_rows_only = True
        try:
            position_ids = torch.arange(length, device=hidden.device).expand(batch, -1)
            position_embeddings = self.model.rotary_emb(hidden, position_ids)
            attention_mask = torch.zeros(
                (batch, 1, length, length), device=hidden.device, dtype=hidden.dtype
            ).masked_fill(~valid_mask[:, None, None, :], torch.finfo(hidden.dtype).min)
            intermediates = []
            attention_kl_sum = hidden.new_zeros((), dtype=torch.float32)
            value_relation_kl_sum = hidden.new_zeros((), dtype=torch.float32)
            for layer_index, layer in enumerate(self.model.layers):
                if teacher_attention_relations is not None and layer_index < 27:
                    teacher_attention = teacher_attention_relations[layer_index].to(
                        device=hidden.device
                    )
                    teacher_values = (
                        teacher_value_relations[layer_index].to(device=hidden.device)
                        if teacher_value_relations is not None
                        else None
                    )

                    def relation_forward(
                        x: Tensor,
                        current_layer: nn.Module = layer,
                        current_attention: Tensor = teacher_attention,
                        current_values: Tensor | None = teacher_values,
                    ) -> tuple[Tensor, Tensor]:
                        return self._student_relation_loss_sums(
                            current_layer,
                            x,
                            position_embeddings,
                            valid_mask,
                            current_attention,
                            current_values,
                        )

                    if self.gradient_checkpointing and self.training:
                        current_attention_sum, current_value_sum = (
                            torch.utils.checkpoint.checkpoint(
                                relation_forward, hidden, use_reentrant=False
                            )
                        )
                    else:
                        current_attention_sum, current_value_sum = relation_forward(hidden)
                    attention_kl_sum = attention_kl_sum + current_attention_sum
                    value_relation_kl_sum = value_relation_kl_sum + current_value_sum

                def layer_forward(x: Tensor, current_layer: nn.Module = layer) -> Tensor:
                    if self.arm in {"C", "C_COPY", "C_COPY_LORA", "D"}:
                        return self._visual_layer_forward(
                            current_layer,
                            x,
                            visual_token_mask=visual_token_mask,
                            attention_mask=attention_mask,
                            position_ids=position_ids,
                            position_embeddings=position_embeddings,
                        )
                    lora_modules = (
                        [
                            module
                            for module in current_layer.modules()
                            if getattr(module, "_visual_lora_installed", False)
                        ]
                        if self.arm == "LORA"
                        else []
                    )
                    for module in lora_modules:
                        module._visual_mask = visual_token_mask[..., None].to(dtype=x.dtype)
                    try:
                        return current_layer(
                            x,
                            attention_mask=attention_mask,
                            position_ids=position_ids,
                            position_embeddings=position_embeddings,
                            use_cache=False,
                        )
                    finally:
                        for module in lora_modules:
                            module._visual_mask = None

                if self.gradient_checkpointing and self.training:
                    hidden = torch.utils.checkpoint.checkpoint(
                        layer_forward, hidden, use_reentrant=False
                    )
                else:
                    hidden = layer_forward(hidden)
                if return_intermediates:
                    intermediates.append(hidden)
            final = self.model.norm(hidden).masked_fill(~valid_mask[..., None], 0)
            if teacher_attention_relations is not None:
                relation_count = valid_mask.sum().to(dtype=torch.float32) * 27
                return (
                    final,
                    tuple(intermediates),
                    {
                        "attention_kl_sum": attention_kl_sum,
                        "attention_kl_count": relation_count,
                        "value_relation_kl_sum": value_relation_kl_sum,
                        "value_relation_kl_count": relation_count,
                    },
                )
            if return_intermediates:
                return final, tuple(intermediates)
            return final
        finally:
            for module in routed_modules:
                module._visual_mask = None
                module._visual_rows_only = False
            self.model.rotary_emb._mrope_positions = None

    def forward(
        self,
        pixel_patches: Tensor,
        image_position_ids: Tensor | None = None,
        teacher_images: Tensor | None = None,
        teacher_targets: Tensor | None = None,
        teacher_block_targets: tuple[Tensor, ...] | list[Tensor] | None = None,
        teacher_attention_relations: tuple[Tensor, ...] | None = None,
        teacher_value_relations: tuple[Tensor, ...] | None = None,
        teacher_patches: Tensor | None = None,
        pixel_attention_mask: Tensor | None = None,
        spatial_shapes: Tensor | None = None,
        mrope_coords: Tensor | None = None,
        visual_token_mask: Tensor | None = None,
        **_: Any,
    ) -> VisionDistillOutput:
        if mrope_coords is None and image_position_ids is not None:
            mrope_coords = image_position_ids
        if teacher_targets is None:
            if self.teacher is None or (teacher_images is None and teacher_patches is None):
                mask = (
                    pixel_attention_mask.bool()
                    if pixel_attention_mask is not None
                    else torch.ones(
                        pixel_patches.shape[:2], dtype=torch.bool, device=pixel_patches.device
                    )
                )
                encoded = self._encode(
                    pixel_patches,
                    mrope_coords,
                    mask,
                    visual_token_mask,
                    return_intermediates=self.stage1_projector == "unic_lp",
                )
                if isinstance(encoded, Tensor):
                    hidden, student_blocks = encoded, ()
                elif len(encoded) == 2:
                    hidden, student_blocks = encoded
                else:
                    raise RuntimeError("inference unexpectedly returned relation losses")
                pred = self._project_training_features(hidden, student_blocks, mask)
                return VisionDistillOutput(hidden_states=pred)
            # Compute the frozen target before constructing the student's
            # autograd graph. Honey records may expand one source batch into a
            # much larger image batch; retaining all twelve student layers while
            # running an unbounded CLIP forward caused a late 140-GiB H200 OOM.
            # Chunking also bounds the teacher peak for unusually large records.
            self.teacher.align_to(pixel_patches.device, self.patch_projection.weight.dtype)
            with torch.no_grad():
                if (
                    teacher_patches is not None
                    and spatial_shapes is not None
                    and pixel_attention_mask is not None
                ):
                    chunks = list(
                        zip(
                            teacher_patches.split(TEACHER_MICROBATCH_SIZE),
                            pixel_attention_mask.split(TEACHER_MICROBATCH_SIZE),
                            spatial_shapes.split(TEACHER_MICROBATCH_SIZE),
                            strict=True,
                        )
                    )
                    if self.attention_distill_weight > 0:
                        encoded = [
                            self.teacher.encode_naflex_with_relations(
                                *chunk,
                                include_values=self.value_relation_distill_weight > 0,
                            )
                            for chunk in chunks
                        ]
                        teacher_targets = torch.cat([final for final, _, _ in encoded])
                        teacher_attention_relations = tuple(
                            torch.cat([relations[index] for _, relations, _ in encoded])
                            for index in range(27)
                        )
                        if self.value_relation_distill_weight > 0:
                            if any(values is None for _, _, values in encoded):
                                raise RuntimeError("teacher omitted requested value relations")
                            teacher_value_relations = tuple(
                                torch.cat(
                                    [
                                        values[index]
                                        for _, _, values in encoded
                                        if values is not None
                                    ]
                                )
                                for index in range(27)
                            )
                    elif self.layerwise_weight > 0 and self.layerwise_target == "matched_blocks":
                        encoded = [
                            self.teacher.encode_naflex_with_blocks(*chunk) for chunk in chunks
                        ]
                        teacher_targets = torch.cat([final for final, _ in encoded])
                        teacher_block_targets = tuple(
                            torch.cat([blocks[index] for _, blocks in encoded])
                            for index in range(self.layerwise_num_layers)
                        )
                    else:
                        teacher_targets = torch.cat(
                            [self.teacher.encode_naflex(*chunk) for chunk in chunks]
                        )
                else:
                    teacher_targets = torch.cat(
                        [
                            self.teacher.encode(chunk)["grid"].flatten(1, 2)
                            for chunk in teacher_images.split(TEACHER_MICROBATCH_SIZE)
                        ]
                    )
        mask = (
            pixel_attention_mask.bool()
            if pixel_attention_mask is not None
            else torch.ones(pixel_patches.shape[:2], dtype=torch.bool, device=pixel_patches.device)
        )
        needs_intermediates = (
            self.layerwise_weight > 0
            or self.shared_readout_deep_supervision
            or self.stage1_projector == "unic_lp"
        )
        if self.attention_distill_weight > 0 and teacher_attention_relations is None:
            raise ValueError("attention distillation requires teacher attention relations")
        if self.value_relation_distill_weight > 0 and teacher_value_relations is None:
            raise ValueError("value-relation distillation requires teacher value relations")
        relation_metrics: dict[str, Tensor] | None = None
        if needs_intermediates or self.attention_distill_weight > 0:
            encode_kwargs: dict[str, Any] = {"return_intermediates": needs_intermediates}
            if self.attention_distill_weight > 0:
                encode_kwargs.update(
                    teacher_attention_relations=teacher_attention_relations,
                    teacher_value_relations=teacher_value_relations,
                )
            encoded_student = self._encode(
                pixel_patches,
                mrope_coords,
                mask,
                visual_token_mask,
                **encode_kwargs,
            )
            if not isinstance(encoded_student, tuple):
                raise RuntimeError("auxiliary distillation did not capture its outputs")
            if len(encoded_student) == 3:
                hidden, student_blocks, relation_metrics = encoded_student
            else:
                hidden, student_blocks = encoded_student
        else:
            # Keep the final-only call path identical to existing checkpoints.
            encoded_student = self._encode(pixel_patches, mrope_coords, mask, visual_token_mask)
            if not isinstance(encoded_student, Tensor):
                raise RuntimeError("final-only distillation unexpectedly captured student blocks")
            hidden, student_blocks = encoded_student, ()
        pred = self._project_training_features(hidden, student_blocks, mask)
        if teacher_targets.shape[:2] != pred.shape[:2]:
            raise ValueError(
                f"teacher token shape must match student, got {tuple(teacher_targets.shape)}"
            )
        teacher_targets = teacher_targets.to(device=pred.device).detach()
        teacher_targets = teacher_targets.to(dtype=pred.dtype).masked_fill(~mask[..., None], 0)
        pred_for_loss = pred
        teacher_for_loss = teacher_targets
        if self.teacher_stats_mode == "fixed_target":
            teacher_for_loss = (
                (teacher_targets.float() - self.teacher_mean) / self.teacher_std
            ).to(pred.dtype)
            teacher_for_loss = teacher_for_loss.masked_fill(~mask[..., None], 0)
        elif self.teacher_stats_mode == "online_symmetric":
            self._update_online_teacher_stats(teacher_targets, mask)
            pred_for_loss = ((pred.float() - self.teacher_mean) / self.teacher_std).to(pred.dtype)
            teacher_for_loss = (
                (teacher_targets.float() - self.teacher_mean) / self.teacher_std
            ).to(pred.dtype)
            pred_for_loss = pred_for_loss.masked_fill(~mask[..., None], 0)
            teacher_for_loss = teacher_for_loss.masked_fill(~mask[..., None], 0)
        sums = self.loss_sums(
            pred_for_loss,
            teacher_for_loss,
            self.smooth_l1_beta,
            amplitude_loss=self.amplitude_loss,
            valid_mask=mask,
        )
        if self.shared_readout_deep_supervision:
            if len(student_blocks) != len(self.model.layers):
                raise ValueError("shared-readout deep supervision requires every student block")
            deep_sums: dict[str, Tensor] | None = None
            for layer_index, student_block in enumerate(student_blocks):
                if layer_index + 1 == len(student_blocks):
                    projected_for_loss = pred_for_loss
                else:
                    projected = self.distill_projection(self.model.norm(student_block)).masked_fill(
                        ~mask[..., None], 0
                    )
                    projected_for_loss = projected
                    if self.teacher_stats_mode == "online_symmetric":
                        projected_for_loss = (
                            (projected.float() - self.teacher_mean) / self.teacher_std
                        ).to(projected.dtype)
                        projected_for_loss = projected_for_loss.masked_fill(~mask[..., None], 0)
                current = self.loss_sums(
                    projected_for_loss,
                    teacher_for_loss,
                    self.smooth_l1_beta,
                    amplitude_loss=self.amplitude_loss,
                    valid_mask=mask,
                )
                if deep_sums is None:
                    deep_sums = current
                else:
                    deep_sums = {key: deep_sums[key] + current[key] for key in deep_sums}
            if deep_sums is None:
                raise RuntimeError("shared-readout deep supervision captured no student blocks")
            sums = deep_sums
        relation_sums = (
            self.patch_relation_loss_sums(pred_for_loss, teacher_for_loss, mask)
            if self.patch_relation_weight > 0
            else None
        )
        layerwise_sums: dict[str, Tensor] | None = None
        if self.layerwise_weight > 0:
            if self.layerwise_target == "final":
                teacher_block_targets = (teacher_targets,) * self.layerwise_num_layers
            if self.layerwise_projection is None or teacher_block_targets is None:
                raise ValueError("layerwise distillation requires teacher block targets")
            if (
                len(student_blocks) < self.layerwise_num_layers
                or len(teacher_block_targets) != self.layerwise_num_layers
            ):
                raise ValueError("student/teacher block counts do not match the 27-layer contract")
            self._update_online_layerwise_teacher_stats(teacher_block_targets, mask)
            projected_blocks = [
                self.layerwise_projection(student_block).masked_fill(~mask[..., None], 0)
                for student_block in (
                    student_blocks
                    if self.layerwise_alignment == "monotone_latent"
                    else student_blocks[: self.layerwise_num_layers]
                )
            ]

            def pair_sums(projected: Tensor, teacher_block: Tensor, layer_index: int):
                target = teacher_block.to(device=projected.device, dtype=projected.dtype).detach()
                target = target.masked_fill(~mask[..., None], 0)
                projected_for_loss = projected
                target_for_loss = target
                if self.teacher_stats_mode == "online_symmetric":
                    mean = self.layerwise_teacher_mean[layer_index]
                    std = self.layerwise_teacher_std[layer_index]
                    projected_for_loss = ((projected.float() - mean) / std).to(projected.dtype)
                    target_for_loss = ((target.float() - mean) / std).to(target.dtype)
                    projected_for_loss = projected_for_loss.masked_fill(~mask[..., None], 0)
                    target_for_loss = target_for_loss.masked_fill(~mask[..., None], 0)
                return self.loss_sums(
                    projected_for_loss,
                    target_for_loss,
                    self.smooth_l1_beta,
                    amplitude_loss=self.amplitude_loss,
                    valid_mask=mask,
                )

            if self.layerwise_alignment == "fixed":
                for layer_index, (projected, teacher_block) in enumerate(
                    zip(projected_blocks, teacher_block_targets, strict=True)
                ):
                    current = pair_sums(projected, teacher_block, layer_index)
                    if layerwise_sums is None:
                        layerwise_sums = current
                    else:
                        layerwise_sums = {
                            key: layerwise_sums[key] + current[key] for key in layerwise_sums
                        }
            else:
                direct_pairs = []
                shifted_pairs = []
                for layer_index, teacher_block in enumerate(teacher_block_targets):
                    direct_pairs.append(
                        pair_sums(projected_blocks[layer_index], teacher_block, layer_index)
                    )
                    shifted_pairs.append(
                        pair_sums(projected_blocks[layer_index + 1], teacher_block, layer_index)
                    )

                def candidate_path_sums(key: str) -> Tensor:
                    direct = torch.stack([pair[key] for pair in direct_pairs])
                    shifted = torch.stack([pair[key] for pair in shifted_pairs])
                    prefix = torch.cat((direct.new_zeros(1), direct.cumsum(0)))
                    suffix = torch.cat((shifted.flip(0).cumsum(0).flip(0), shifted.new_zeros(1)))
                    return prefix + suffix

                layerwise_sums = {
                    "candidate_amplitude_sum": candidate_path_sums("amplitude_sum"),
                    "candidate_direction_sum": candidate_path_sums("direction_sum"),
                    "amplitude_count": torch.stack(
                        [pair["amplitude_count"] for pair in direct_pairs]
                    ).sum(),
                    "direction_count": torch.stack(
                        [pair["direction_count"] for pair in direct_pairs]
                    ).sum(),
                }
        amplitude = sums["amplitude_sum"] / sums["amplitude_count"]
        direction = sums["direction_sum"] / sums["direction_count"]
        loss = (
            self.final_loss_weight
            * (self.amplitude_weight * amplitude + self.direction_weight * direction)
            if self.final_loss_weight > 0
            else amplitude.new_zeros(())
        )
        if relation_metrics is not None:
            loss = loss + self.attention_distill_weight * (
                relation_metrics["attention_kl_sum"]
                / relation_metrics["attention_kl_count"].clamp_min(1)
            )
            if self.value_relation_distill_weight > 0:
                loss = loss + self.value_relation_distill_weight * (
                    relation_metrics["value_relation_kl_sum"]
                    / relation_metrics["value_relation_kl_count"].clamp_min(1)
                )
        if relation_sums is not None:
            loss = loss + self.patch_relation_weight * (
                relation_sums["patch_relation_sum"]
                / relation_sums["patch_relation_count"].clamp_min(1)
            )
        if layerwise_sums is not None:
            if self.layerwise_alignment_logits is None:
                layerwise_amplitude_sum = layerwise_sums["amplitude_sum"]
                layerwise_direction_sum = layerwise_sums["direction_sum"]
            else:
                alignment = self.layerwise_alignment_logits.softmax(0)
                layerwise_amplitude_sum = torch.dot(
                    alignment, layerwise_sums["candidate_amplitude_sum"]
                )
                layerwise_direction_sum = torch.dot(
                    alignment, layerwise_sums["candidate_direction_sum"]
                )
            layerwise_amplitude = layerwise_amplitude_sum / layerwise_sums["amplitude_count"]
            layerwise_direction = layerwise_direction_sum / layerwise_sums["direction_count"]
            loss = loss + self.effective_layerwise_weight() * (
                self.amplitude_weight * layerwise_amplitude
                + self.direction_weight * layerwise_direction
            )
        pred_float = pred.float()
        metric_teacher_targets = (
            teacher_for_loss if self.teacher_stats_mode == "fixed_target" else teacher_targets
        )
        teacher_float = metric_teacher_targets.float()
        valid_preds = [row[row_mask] for row, row_mask in zip(pred_float, mask, strict=True)]
        valid_teachers = [row[row_mask] for row, row_mask in zip(teacher_float, mask, strict=True)]
        pooled_cos = torch.stack(
            [
                F.cosine_similarity(student.mean(0), target.mean(0), dim=0)
                for student, target in zip(valid_preds, valid_teachers, strict=True)
            ]
        )
        student_spread = torch.cat([student.std(dim=0, unbiased=False) for student in valid_preds])
        teacher_spread = torch.cat([target.std(dim=0, unbiased=False) for target in valid_teachers])
        student_diversity = torch.cat(
            [
                1.0 - F.cosine_similarity(student[:-1], student[1:], dim=-1)
                for student in valid_preds
                if student.shape[0] > 1
            ]
        )
        teacher_diversity = torch.cat(
            [
                1.0 - F.cosine_similarity(target[:-1], target[1:], dim=-1)
                for target in valid_teachers
                if target.shape[0] > 1
            ]
        )
        valid_values = int(mask.sum()) * pred.shape[-1]
        metrics = {
            **sums,
            # Sufficient statistics, not rank-local means: the trainer can
            # aggregate these exactly across unequal image counts and gradient
            # accumulation without an extra teacher/student forward.
            "pooled_cosine_sum": pooled_cos.sum().detach(),
            "pooled_cosine_count": pooled_cos.new_tensor(pooled_cos.numel()),
            "student_square_sum": pred_float.square().sum().detach(),
            "student_value_count": pred_float.new_tensor(valid_values),
            "teacher_square_sum": teacher_float.square().sum().detach(),
            "teacher_value_count": teacher_float.new_tensor(valid_values),
            "student_spread_sum": student_spread.sum().detach(),
            "student_spread_count": student_spread.new_tensor(student_spread.numel()),
            "teacher_spread_sum": teacher_spread.sum().detach(),
            "teacher_spread_count": teacher_spread.new_tensor(teacher_spread.numel()),
            "student_diversity_sum": student_diversity.sum().detach(),
            "student_diversity_count": student_diversity.new_tensor(student_diversity.numel()),
            "teacher_diversity_sum": teacher_diversity.sum().detach(),
            "teacher_diversity_count": teacher_diversity.new_tensor(teacher_diversity.numel()),
            "valid_tokens": mask.sum().detach().to(pred_float),
            "valid_images": pred_float.new_tensor(pred.shape[0]),
        }
        if relation_sums is not None:
            # Keep the sum's graph for the Trainer's globally counted DDP loss.
            metrics.update(relation_sums)
        if relation_metrics is not None:
            metrics.update(
                {
                    "attention_kl_sum": relation_metrics["attention_kl_sum"],
                    "attention_kl_count": relation_metrics["attention_kl_count"],
                }
            )
            if self.value_relation_distill_weight > 0:
                metrics.update(
                    {
                        "value_relation_kl_sum": relation_metrics["value_relation_kl_sum"],
                        "value_relation_kl_count": relation_metrics["value_relation_kl_count"],
                    }
                )
        if layerwise_sums is not None:
            # The Trainer reconstructs the globally counted DDP loss from these
            # sums. Keep their autograd graph here; its logging accumulator
            # performs the detach after compute_loss has consumed them.
            metrics.update({f"layerwise_{key}": value for key, value in layerwise_sums.items()})
        return VisionDistillOutput(
            loss=loss,
            hidden_states=pred,
            teacher_hidden_states=metric_teacher_targets,
            metrics=metrics,
        )


def stage1_objective_kwargs(manifest: dict[str, Any]) -> dict[str, Any]:
    """Reconstruct training-only projector/relation modules from a manifest."""
    stage1_projector = (
        "unic_lp"
        if "unic_ladder_of_projectors" in manifest
        else "dune_tp"
        if "dune_transformer_projector" in manifest
        else "linear"
    )
    attention = manifest.get("attention_distillation") or {}
    value_relation = attention.get("value_relation") or {}
    return {
        "stage1_projector": stage1_projector,
        "attention_distill_weight": float(attention.get("weight", 0.0)),
        "value_relation_distill_weight": float(value_relation.get("weight", 0.0)),
    }


def encode_stage1_features(
    student: VisionDistillStudent,
    pixel_patches: Tensor,
    mrope_coords: Tensor | None,
    valid_mask: Tensor,
) -> tuple[Tensor, Tensor]:
    """Return native final tokens and the checkpoint's trained Stage-1 readout."""
    encoded = student._encode(
        pixel_patches,
        mrope_coords,
        valid_mask,
        return_intermediates=student.stage1_projector == "unic_lp",
    )
    if isinstance(encoded, Tensor):
        native, blocks = encoded, ()
    elif len(encoded) == 2:
        native, blocks = encoded
    else:
        raise RuntimeError("Stage-1 feature encoding unexpectedly returned relation losses")
    return native, student._project_training_features(native, blocks, valid_mask)


class ArmCVisionEncoder(nn.Module):
    """Use a supported Stage-1 student as a standalone vision tower.

    SigLIP2's processor supplies normalized NaFlex patch rows. The Stage-1
    student was trained on the exact inverse-normalized rows, runs bidirectional
    2D M-RoPE internally, and projects its final active-layer 1024-wide state
    into the 1152-wide SigLIP2 teacher space consumed by the ordinary VLM
    connector. A prefix-depth control retains this exact interface while
    removing later student blocks.
    """

    def __init__(self, student: VisionDistillStudent, checkpoint: str | Path | None = None):
        super().__init__()
        if student.arm not in {"C", "C_COPY", "E"}:
            raise ValueError(
                "Stage-1 vision encoder requires arm in {'C', 'C_COPY', 'E'}, "
                f"got {student.arm!r}"
            )
        self.student = student
        self.checkpoint = str(Path(checkpoint).resolve()) if checkpoint is not None else None
        self.num_layers = len(student.model.layers)
        # Training-throughput route (trainer.tower_visual_rows_only), set by
        # vlm.train.throughput: ARM-E routed projections run only the visual
        # sibling, since every valid tower row is an image row.
        self.visual_rows_only = False

    @classmethod
    def from_stage1_checkpoint(
        cls,
        checkpoint: str | Path,
        *,
        load_weights: bool = True,
        num_layers: int | None = None,
    ) -> ArmCVisionEncoder:
        from ..utils.checkpoint_identity import relocate_recorded_checkpoint

        # A saved VLM's config records its encoder's Tillicum path; read the profile's copy.
        checkpoint = Path(relocate_recorded_checkpoint(str(checkpoint))).expanduser().resolve()
        manifest_path = checkpoint / "vision_distill_config.json"
        weights_path = checkpoint / "model.safetensors"
        # Without load_weights (an encoder rebuilt inside a saved VLM, whose own
        # checkpoint holds the weights) only the manifest is read.
        if not manifest_path.is_file() or (load_weights and not weights_path.is_file()):
            raise FileNotFoundError(
                "Stage-1 encoder checkpoint must contain vision_distill_config.json"
                + (" and model.safetensors" if load_weights else "")
                + f": {checkpoint}"
            )
        manifest = json.loads(manifest_path.read_text())
        arm = str(manifest.get("arm", "")).upper()
        if arm not in {"C", "C_COPY", "E"}:
            raise ValueError(f"unsupported Stage-1 encoder arm: {arm!r}")
        source = manifest.get("source")
        if source not in QWEN3_STAGE1_SOURCES:
            raise ValueError(f"unsupported Stage-1 encoder source: {source!r}")
        expected = {
            "teacher_kind": "siglip2",
            "teacher_dim": 1152,
            "max_num_patches": 256,
            "mrope_section": [24, 20, 20],
        }
        mismatches = {
            name: (manifest.get(name), value)
            for name, value in expected.items()
            if manifest.get(name) != value
        }
        # Every decoder layer of the source is an encoder layer: 28 for Qwen3-0.6B and
        # 1.7B, 36 for 4B and 8B.
        if manifest.get("num_source_layers") not in (28, 36):
            mismatches["num_source_layers"] = (manifest.get("num_source_layers"), "28 or 36")
        if mismatches:
            raise ValueError(f"unsupported Stage-1 encoder checkpoint contract: {mismatches}")
        standardization = manifest.get("teacher_feature_standardization", {})
        if standardization.get("mode", "none") != "none":
            raise ValueError("Stage-1 encoder currently requires unstandardized teacher features")
        source_layers = int(manifest["num_source_layers"])
        active_layers = source_layers if num_layers is None else int(num_layers)
        if not 1 <= active_layers <= source_layers:
            raise ValueError(
                f"Stage-1 encoder num_layers must be in [1, {source_layers}], got {active_layers}"
            )
        stage1_projector = (
            "unic_lp"
            if "unic_ladder_of_projectors" in manifest
            else "dune_tp"
            if "dune_transformer_projector" in manifest
            else "linear"
        )
        if active_layers != source_layers and stage1_projector != "linear":
            raise ValueError("prefix-depth probing is unsupported for expendable projectors")
        attention_contract = manifest.get("attention_distillation", {})
        attention_distill_weight = float(attention_contract.get("weight", 0.0))
        value_relation_distill_weight = float(
            attention_contract.get("value_relation", {}).get("weight", 0.0)
        )
        config = AutoConfig.from_pretrained(
            manifest["source"], revision=manifest.get("source_revision")
        )
        config._attn_implementation = manifest["attention"]
        layerwise_contract = manifest.get("layerwise_distillation")
        layerwise_weight = (
            float(layerwise_contract.get("weight", 0.0))
            if isinstance(layerwise_contract, dict) and active_layers == source_layers
            else 0.0
        )
        student = VisionDistillStudent(
            config,
            teacher_dim=int(manifest["teacher_dim"]),
            num_source_layers=active_layers,
            arm=arm,
            visual_attention_initialization=str(
                manifest.get("visual_attention_initialization", "copy")
            ),
            visual_attention_train_norms=bool(manifest.get("visual_attention_train_norms", False)),
            visual_attention_shared_text_q=bool(
                manifest.get("visual_attention_shared_text_q", False)
            ),
            visual_attention_shared_text_k=bool(
                manifest.get("visual_attention_shared_text_k", False)
            ),
            visual_attention_shared_text_o=bool(
                manifest.get("visual_attention_shared_text_o", False)
            ),
            shared_down_projection=bool(
                manifest.get("visual_expert_shared_down_projection", False)
            ),
            train_support_projections=bool(manifest.get("train_support_projections", False)),
            write_before_read=bool(manifest.get("visual_expert_write_before_read", False)),
            message_only=bool(manifest.get("visual_expert_message_only", False)),
            amplitude_weight=float(manifest.get("amplitude_weight", 0.1)),
            direction_weight=float(manifest.get("direction_weight", 0.9)),
            amplitude_loss=str(manifest.get("amplitude_loss", "smooth_l1")),
            smooth_l1_beta=float(manifest.get("smooth_l1_beta", 0.001)),
            layerwise_weight=layerwise_weight,
            final_loss_weight=(
                float(manifest.get("final_loss_weight", 1.0))
                if active_layers == source_layers
                else 1.0
            ),
            layerwise_target=(
                str((layerwise_contract or {}).get("target", "matched_blocks"))
                if layerwise_weight > 0
                else "matched_blocks"
            ),
            shared_readout_deep_supervision=bool(
                manifest.get("shared_readout_deep_supervision", False)
            ),
            stage1_projector=stage1_projector,
            attention_distill_weight=attention_distill_weight,
            value_relation_distill_weight=value_relation_distill_weight,
            patch_relation_weight=float(manifest.get("patch_relation_weight", 0.0)),
        )
        if load_weights:
            state = load_file(weights_path)
            if active_layers < source_layers:
                state = {
                    name: value
                    for name, value in state.items()
                    if not (
                        name.startswith("model.layers.")
                        and int(name.split(".", 3)[2]) >= active_layers
                    )
                    and not name.startswith("layerwise_projection.")
                    and name != "layerwise_alignment_logits"
                }
            load_vision_distill_checkpoint(student, state)
        return cls(student, checkpoint)

    @classmethod
    def from_qwen_init(
        cls,
        source: str,
        *,
        load_weights: bool = True,
        num_layers: int | None = None,
        teacher_dim: int = 1152,
    ) -> ArmCVisionEncoder:
        """The ARM-E tower as Stage-1 starts it, with no Stage-1 training.

        The first ``num_layers`` (default all) decoder layers and the final norm of
        ``source`` are copied, each text Q/K/V/O is copied into its visual sibling,
        and the patch stem and ``teacher_dim``-wide readout are freshly drawn, which
        is exactly the student a Stage-1 run of arm E would begin from. Without
        ``load_weights`` (a tower rebuilt inside a saved VLM, whose own checkpoint
        holds the weights) only the structure is built.
        """
        config = AutoConfig.from_pretrained(source)
        layers = int(config.num_hidden_layers) if num_layers is None else int(num_layers)
        if not 1 <= layers <= int(config.num_hidden_layers):
            raise ValueError(
                f"ARM-E tower num_layers must be in [1, {config.num_hidden_layers}], got {layers}"
            )
        if load_weights:
            student = VisionDistillStudent.from_qwen_pretrained(
                source,
                teacher_dim=teacher_dim,
                num_source_layers=layers,
                arm="E",
                attn_implementation="sdpa",
            )
        else:
            config._attn_implementation = "sdpa"
            student = VisionDistillStudent(
                config, teacher_dim=teacher_dim, num_source_layers=layers, arm="E"
            )
        return cls(student, None)

    def freeze_unused_text_parameters(self) -> None:
        """Exclude only the arm-specific dormant text path from fine-tuning."""
        for name, parameter in self.student.model.named_parameters():
            if self.student.arm == "E":
                # Every valid image row uses the routed visual Q/K/V/O sibling.
                # Shared norms, Q/K norms, FFN, and final norm remain active.
                dormant_text_attention = (
                    any(
                        f".self_attn.{projection}.weight" in name
                        for projection in ("q_proj", "k_proj", "v_proj", "o_proj")
                    )
                    and ".proj_visual." not in name
                )
                if dormant_text_attention:
                    parameter.requires_grad_(False)
                continue
            text_mlp = (
                ".mlp." in name
                and ".mlp.mlp_visual." not in name
                and not (
                    self.student.shared_down_projection and name.endswith(".mlp.down_proj.weight")
                )
            )
            text_norm = not self.student.shared_down_projection and name.endswith(
                (".input_layernorm.weight", ".post_attention_layernorm.weight")
            )
            if text_mlp or text_norm:
                parameter.requires_grad_(False)

    @torch.no_grad()
    def encode_raw_native_pooled(
        self,
        pixel_patches: list[Tensor] | Tensor,
        image_position_ids: list[Tensor] | Tensor,
    ) -> Tensor:
        """Return the frozen Stage-1 final-native mean for each raw-patch image.

        Unlike ``forward``, this deliberately stops before the SigLIP-space
        ``distill_projection``. Variable-length NaFlex rows are padded only for
        the batched teacher call; padding is excluded from attention and pooling.
        """
        patches = [pixel_patches] if isinstance(pixel_patches, Tensor) else pixel_patches
        positions = (
            [image_position_ids] if isinstance(image_position_ids, Tensor) else image_position_ids
        )
        if not patches or len(patches) != len(positions):
            raise ValueError(
                "native teacher requires one image_position_ids tensor per raw-patch image"
            )
        if any(p.ndim != 2 or p.shape[-1] != 768 for p in patches):
            raise ValueError("native teacher raw patches must each have shape (N, 768)")
        if any(pos.ndim != 2 or pos.shape[-1] != 2 for pos in positions):
            raise ValueError("native teacher image positions must each have shape (N, 2)")
        if any(p.shape[0] != pos.shape[0] for p, pos in zip(patches, positions, strict=True)):
            raise ValueError("native teacher patch and position row counts must match")

        device = self.student.patch_projection.weight.device
        dtype = self.student.patch_projection.weight.dtype
        width = max(int(p.shape[0]) for p in patches)
        batch_patches = torch.zeros((len(patches), width, 768), device=device, dtype=dtype)
        batch_positions = torch.zeros((len(patches), width, 2), device=device, dtype=torch.long)
        valid = torch.zeros((len(patches), width), device=device, dtype=torch.bool)
        for index, (patch, position) in enumerate(zip(patches, positions, strict=True)):
            count = int(patch.shape[0])
            if count == 0:
                raise ValueError("native teacher images must contain at least one valid patch")
            batch_patches[index, :count] = patch.to(device=device, dtype=dtype)
            batch_positions[index, :count] = position.to(device=device, dtype=torch.long)
            valid[index, :count] = True

        hidden = self.student._encode(batch_patches, batch_positions, valid)
        if not isinstance(hidden, Tensor):
            raise RuntimeError("native teacher unexpectedly returned intermediate states")
        pooled = hidden.float().sum(dim=1) / valid.sum(dim=1, keepdim=True)
        return F.normalize(pooled, dim=-1)

    def forward(
        self,
        pixel_values: Tensor,
        pixel_attention_mask: Tensor | None = None,
        spatial_shapes: Tensor | None = None,
        output_hidden_states: bool = False,
        **_: Any,
    ) -> BaseModelOutput:
        if pixel_values.ndim != 3 or pixel_values.shape[-1] != 768:
            raise ValueError(
                f"Stage-1 pixel_values must be normalized patch rows (B,N,768), got "
                f"{tuple(pixel_values.shape)}"
            )
        batch, length = pixel_values.shape[:2]
        if pixel_attention_mask is None:
            valid = torch.ones((batch, length), dtype=torch.bool, device=pixel_values.device)
        else:
            if pixel_attention_mask.shape != (batch, length):
                raise ValueError("Stage-1 pixel_attention_mask must match pixel_values")
            valid = pixel_attention_mask.bool()
        if spatial_shapes is None:
            side = int(length**0.5)
            if side * side != length:
                raise ValueError("ARM C non-square NaFlex inputs require spatial_shapes")
            widths = torch.full((batch, 1), side, dtype=torch.long, device=pixel_values.device)
        else:
            if spatial_shapes.shape != (batch, 2) or not bool((spatial_shapes > 0).all()):
                raise ValueError("Stage-1 spatial_shapes must be positive (B,2) rows")
            widths = spatial_shapes[:, 1, None].to(device=pixel_values.device, dtype=torch.long)
        index = torch.arange(length, device=pixel_values.device).expand(batch, -1)
        coords = torch.stack((torch.zeros_like(index), index // widths, index % widths), dim=-1)
        coords.masked_fill_(~valid[..., None], 0)

        # SigLIP2 normalization is (x - .5) / .5; invert it exactly to the raw
        # [0,1] patch rows used for Stage-1 distillation.
        dtype = self.student.patch_projection.weight.dtype
        raw = pixel_values.to(dtype=dtype).mul(0.5).add(0.5)
        raw.masked_fill_(~valid[..., None], 0)
        encoded = self.student._encode(
            raw,
            coords,
            valid,
            return_intermediates=self.student.stage1_projector == "unic_lp",
            visual_rows_only=self.visual_rows_only and self.student.arm == "E",
        )
        if isinstance(encoded, Tensor):
            hidden, blocks = encoded, ()
        elif len(encoded) == 2:
            hidden, blocks = encoded
        else:
            raise RuntimeError("Stage-1 encoder unexpectedly returned relation losses")
        projected = self.student._project_training_features(hidden, blocks, valid)
        return BaseModelOutput(
            last_hidden_state=projected,
            hidden_states=(projected,) if output_hidden_states else None,
        )


def load_vision_distill_checkpoint(model: VisionDistillStudent, state: dict[str, Tensor]) -> None:
    """Strict loader; old C/D checkpoints are canonicalized at this one boundary."""
    result = model.load_state_dict(_canonicalize_visual_expert_state(state), strict=False)
    # Pre-fix checkpoints omitted this buffer. A directly constructed Stage-1
    # model already has the deterministic Qwen value, so only this exact legacy
    # missing key is accepted.
    missing = set(result.missing_keys) - {"model.rotary_emb.inv_freq"}
    if missing or result.unexpected_keys:
        raise RuntimeError(
            "invalid vision-distill checkpoint mapping: "
            f"missing={sorted(missing)}, unexpected={sorted(result.unexpected_keys)}"
        )


def initialize_shared_down_from_stage1(
    model: VisionDistillStudent, checkpoint: str | Path
) -> dict[str, Any]:
    """Warm-start shared-down C_COPY from a full independent-FFN checkpoint.

    The target is restored exhaustively by name. The only source tensors that
    may be discarded are the structures this experiment intentionally removes:
    Visual FFN down projections and visual RMSNorms. Optimizer state is never
    loaded, so this remains an architecture initialization rather than a resume.
    """
    if model.arm != "C_COPY" or not model.shared_down_projection:
        raise ValueError("shared-down initialization requires a shared-down ARM C_COPY target")
    checkpoint = Path(checkpoint).expanduser().resolve()
    weights_path = checkpoint / "model.safetensors"
    manifest_path = checkpoint / "vision_distill_config.json"
    if not weights_path.is_file() or not manifest_path.is_file():
        raise FileNotFoundError(
            "shared-down initialization requires model.safetensors and "
            f"vision_distill_config.json: {checkpoint}"
        )
    manifest = json.loads(manifest_path.read_text())
    expected_contract = {
        "source": getattr(model.config, "vision_distill_source", None),
        "arm": "C_COPY",
        "num_source_layers": len(model.model.layers),
        "visual_expert_shared_down_projection": False,
    }
    mismatches = {
        key: (manifest.get(key, False), value)
        for key, value in expected_contract.items()
        if manifest.get(key, False) != value
    }
    source_layerwise_weight = float(manifest.get("layerwise_distillation", {}).get("weight", 0))
    if source_layerwise_weight != model.layerwise_weight:
        mismatches["layerwise_weight"] = (source_layerwise_weight, model.layerwise_weight)
    if mismatches:
        raise ValueError(f"shared-down initialization checkpoint mismatch: {mismatches}")

    target_state = model.state_dict()
    with safe_open(weights_path, framework="pt", device="cpu") as handle:
        source_keys = set(handle.keys())
        target_keys = set(target_state)
        missing = target_keys - source_keys
        discarded = source_keys - target_keys
        allowed_discarded = {
            key
            for key in discarded
            if ".mlp.mlp_visual.down_proj." in key or ".norm_visual." in key
        }
        if missing or discarded != allowed_discarded:
            raise RuntimeError(
                "invalid shared-down initialization state dict: "
                f"missing={sorted(missing)}, unexpected={sorted(discarded - allowed_discarded)}"
            )
        for name, destination in target_state.items():
            source = handle.get_tensor(name)
            if tuple(source.shape) != tuple(destination.shape):
                raise ValueError(
                    f"shape mismatch for {name}: source={tuple(source.shape)}, "
                    f"destination={tuple(destination.shape)}"
                )
        with torch.no_grad():
            for name, destination in target_state.items():
                destination.copy_(handle.get_tensor(name).to(destination))

    return {
        "checkpoint": str(checkpoint),
        "weights_sha256": _sha256(weights_path),
        "manifest_sha256": _sha256(manifest_path),
        "discarded_source_tensors": sorted(discarded),
        "loaded_tensor_count": len(target_state),
    }


def load_vision_distill_vlm_checkpoint(
    model: VisionDistillStudent, checkpoint: str | Path
) -> dict[str, Any]:
    """Load the native visual path from a caption-trained integrated VLM.

    The Stage-1 distillation projection has no integrated-VLM counterpart and is
    deliberately left untouched. Every tensor used by ``_encode`` is loaded and
    checked strictly: patch projection, all decoder-layer paths (including ARM
    visual experts), the final norm, and the persisted rotary frequencies.
    """
    checkpoint = Path(checkpoint).expanduser().resolve()
    weights_path = checkpoint / "model.safetensors"
    config_path = checkpoint / "config.json"
    if not weights_path.is_file() or not config_path.is_file():
        raise FileNotFoundError(
            f"integrated VLM checkpoint must contain model.safetensors and config.json: "
            f"{checkpoint}"
        )
    vlm_config = json.loads(config_path.read_text())
    if not bool(vlm_config.get("vision_distill_transplant_applied")):
        raise ValueError("integrated VLM config does not record an applied Stage-1 transplant")
    if str(vlm_config.get("vision_distill_transplant_arm", "")).upper() != model.arm:
        raise ValueError(
            "integrated VLM ARM does not match probe backbone: "
            f"checkpoint={vlm_config.get('vision_distill_transplant_arm')!r}, model={model.arm!r}"
        )
    num_layers = len(model.model.layers)
    if int(vlm_config.get("vision_distill_transplant_num_layers", -1)) != num_layers:
        raise ValueError("integrated VLM transplant depth does not match probe backbone")
    if list(vlm_config.get("vision_distill_transplant_mrope_section", [])) != [24, 20, 20]:
        raise ValueError("integrated VLM M-RoPE sections do not match the Stage-1 visual path")

    expected_flags = {
        "visual_expert": model.arm in {"C", "C_COPY", "D", "E"},
        "visual_expert_ffn": model.arm in {"C", "C_COPY", "D"},
        "visual_expert_shared_down_projection": model.shared_down_projection,
        "visual_expert_norm": (model.arm in {"C", "C_COPY"} and not model.shared_down_projection)
        or (model.arm == "E" and model.visual_attention_train_norms),
        "visual_expert_attention": model.arm == "E",
        "visual_expert_attention_shared_text_q": model.visual_attention_shared_text_q,
        "visual_expert_attention_shared_text_k": model.visual_attention_shared_text_k,
        "visual_expert_attention_shared_text_o": model.visual_attention_shared_text_o,
        "visual_expert_lora": model.arm == "LORA",
        "visual_expert_write_before_read": model.write_before_read,
        "visual_expert_message_only": model.message_only,
    }
    mismatched_flags = {
        name: (bool(vlm_config.get(name, False)), expected)
        for name, expected in expected_flags.items()
        if bool(vlm_config.get(name, False)) != expected
    }
    if mismatched_flags:
        raise ValueError(
            f"integrated VLM visual routing does not match Stage-1: {mismatched_flags}"
        )

    destinations: dict[str, Tensor] = {}
    target_to_source: dict[str, str] = {}
    for target_name, destination in model.state_dict().items():
        if target_name.startswith("distill_projection."):
            continue
        if target_name.startswith("patch_projection."):
            source_name = target_name.replace(
                "patch_projection.", "model.connector.projection_layer.", 1
            )
        elif target_name.startswith("model."):
            source_name = target_name
        else:
            raise RuntimeError(f"unclassified Stage-1 state key: {target_name}")
        destinations[target_name] = destination
        target_to_source[target_name] = source_name

    relevant_prefixes = (
        "model.connector.projection_layer.",
        "model.layers.",
        "model.norm.",
        "model.rotary_emb.",
    )
    with safe_open(weights_path, framework="pt", device="cpu") as handle:
        actual_relevant = {
            key
            for key in handle.keys()
            if any(key.startswith(prefix) for prefix in relevant_prefixes)
        }
        expected_sources = set(target_to_source.values())
        if actual_relevant != expected_sources:
            raise RuntimeError(
                "invalid integrated-VLM native visual mapping: "
                f"missing={sorted(expected_sources - actual_relevant)}, "
                f"unexpected={sorted(actual_relevant - expected_sources)}"
            )
        for target_name, destination in destinations.items():
            source_name = target_to_source[target_name]
            source = handle.get_tensor(source_name)
            if tuple(source.shape) != tuple(destination.shape):
                raise ValueError(
                    f"shape mismatch for {source_name}: source={tuple(source.shape)}, "
                    f"destination={tuple(destination.shape)}"
                )
        with torch.no_grad():
            for target_name, destination in destinations.items():
                source = handle.get_tensor(target_to_source[target_name])
                destination.copy_(source.to(device=destination.device, dtype=destination.dtype))

    return {
        "checkpoint": str(checkpoint),
        "weights_size_bytes": weights_path.stat().st_size,
        "config_sha256": _sha256(config_path),
        "loaded_tensor_count": len(destinations),
        "excluded_targets": sorted(
            key for key in model.state_dict() if key.startswith("distill_projection.")
        ),
    }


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
