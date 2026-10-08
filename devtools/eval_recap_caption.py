"""Evaluate grounded captioning on a fixed Azure encoder-recap sample set.

This is a functionality check, not a benchmark: encoder-recap-clean-v1 has no
official validation split. The fixed examples come from its final shard and
may overlap training because the training stream shuffled over all shards.
For every reference caption, compare the correct image with a deterministically
shuffled image and a same-size gray image. Grounding should make both generated
text and reference-caption NLL sensitive to those controls.
"""

from __future__ import annotations

import argparse
import html
import json
import math
import shutil
import textwrap
from pathlib import Path
from types import MethodType
from typing import Any

import torch
import torch.nn.functional as F
from PIL import Image, ImageDraw, ImageFont, ImageOps
from safetensors import safe_open
from transformers.integrations.sdpa_attention import sdpa_attention_forward
from transformers.modeling_utils import ALL_ATTENTION_FUNCTIONS

# Importing the streaming module bootstraps MSC from AZURE_SAS_TOKEN before
# EPath resolves the `azure` profile. The token itself is never logged/saved.
from vlm.data import energon_dataset as _energon_dataset  # noqa: F401
from vlm.data.dataset import preprocess
from vlm.inference.eval import (
    _data_args_from_config,
    generate_response,
    load_model,
    prepare_media_inputs,
    resolve_conv_mode,
)
from vlm.utils import conversation as conversation_lib

DEFAULT_SHARD = "encoder-recap-clean-v1-000704.tar"
DEFAULT_OFFSETS = (17, 331, 702, 1229, 1804, 2477, 3188, 3901, 4544, 5260, 5893, 6301)
REMOTE_SHARD_ROOT = "msc://azure/data/yiming/encoder-recap-clean-v1/shards"
IMAGE_FIELDS = ("jpg", "jpeg", "png", "webp")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("--eval-set-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--shard", default=DEFAULT_SHARD)
    parser.add_argument("--offsets", type=int, nargs="+", default=list(DEFAULT_OFFSETS))
    parser.add_argument("--max-new-tokens", type=int, default=96)
    parser.add_argument("--wandb-entity", default="leonardo666-tsinghua-university")
    parser.add_argument("--wandb-project", default="small-vlm")
    parser.add_argument("--wandb-group", default="vd-transplant-caption-functionality")
    parser.add_argument("--wandb-name")
    parser.add_argument("--wandb-run-id")
    parser.add_argument(
        "--disable-cross-modal-logit",
        action="store_true",
        help="Ablate a checkpoint's learned text-query x image-key logit factors.",
    )
    parser.add_argument(
        "--visual-text-ffn-mix",
        type=float,
        help=(
            "Diagnostic intervention: on image rows, blend this fraction of the "
            "existing text FFN output into the Visual-FFN output at every layer."
        ),
    )
    parser.add_argument(
        "--plain-caption-read-token",
        action="store_true",
        help=(
            "Diagnostic/config-compatible override: insert one masked newline "
            "text row between the image block and caption."
        ),
    )
    parser.add_argument(
        "--text-fusion-start-layer",
        type=int,
        help=(
            "Evaluation-only causal intervention: under image_encoder masking, "
            "block text-query -> image-key edges before this 1-based layer."
        ),
    )
    parser.add_argument(
        "--image-logit-bias",
        type=float,
        help=(
            "Diagnostic intervention: add one shared scalar to every allowed "
            "text-query x image-key attention logit in every layer."
        ),
    )
    parser.add_argument(
        "--balanced-mot-softmax",
        action="store_true",
        help=(
            "Diagnostic intervention: remove image/text key-count priors from "
            "each text-query attention softmax by adding log(N_text/N_image) "
            "to allowed image-key logits."
        ),
    )
    parser.add_argument(
        "--equal-group-mot-softmax",
        action="store_true",
        help=(
            "Diagnostic intervention: normalize image and text keys separately, "
            "then average their messages for text queries."
        ),
    )
    parser.add_argument(
        "--preserve-conditional-image-mass",
        action="store_true",
        help=(
            "Evaluation-only causal intervention: replace a normalized Conditional "
            "Reader message with its native mixed-softmax image contribution."
        ),
    )
    parser.add_argument(
        "--conditional-image-o-scale",
        type=float,
        default=1.0,
        help=(
            "Diagnostic-only compensation for an already-trained normalized reader's "
            "O scale after --preserve-conditional-image-mass (default: 1)."
        ),
    )
    parser.add_argument(
        "--edge-read-transform",
        type=Path,
        help=(
            "Retrofit an offline per-layer nonlinear K/V transform as a native "
            "text-query -> image-K/V edge reader before evaluation."
        ),
    )
    parser.add_argument(
        "--reader-oracle-source",
        type=Path,
        help=(
            "Evaluation-only causal oracle: source the text reader from an external "
            "ARM-C-encoder caption checkpoint while retaining this checkpoint's "
            "integrated image writer. Requires --reader-oracle-components."
        ),
    )
    parser.add_argument(
        "--reader-oracle-components",
        choices=("kv", "qkvo", "qkvo_text", "whole_text"),
        help=(
            "Reader weights copied from --reader-oracle-source. Attention is role-"
            "separated at evaluation so the integrated image writer remains fixed."
        ),
    )
    parser.add_argument(
        "--reset-stage1-writer-source",
        type=Path,
        help=(
            "Evaluation-only load-bearing control: reset selected external ARM-C "
            "vision-trunk tensors to their Stage-1 checkpoint values."
        ),
    )
    parser.add_argument(
        "--reset-stage1-writer-components",
        choices=("attention", "attention_proj", "qk_norm", "visual_ffn_norm", "both"),
        help="Vision-trunk component set reset by --reset-stage1-writer-source.",
    )
    parser.add_argument(
        "--role-writer-oracle-source",
        type=Path,
        help=(
            "Evaluation-only horizon test: copy the trained image-writer trunk from an "
            "external ARM-C caption checkpoint into a role-separated native checkpoint."
        ),
    )
    parser.add_argument(
        "--role-writer-oracle-components",
        choices=("attention_proj", "visual_ffn_norm", "both"),
        help="Writer branches copied by --role-writer-oracle-source.",
    )
    return parser.parse_args()


def _checkpoint_tensors(checkpoint: Path, keys: set[str]) -> dict[str, torch.Tensor]:
    """Read a strict tensor subset from a single- or multi-shard checkpoint."""
    tensors: dict[str, torch.Tensor] = {}
    for shard in sorted(checkpoint.glob("*.safetensors")):
        with safe_open(shard, framework="pt", device="cpu") as handle:
            for key in keys.intersection(handle.keys()):
                if key in tensors:
                    raise ValueError(f"duplicate tensor {key!r} in {checkpoint}")
                tensors[key] = handle.get_tensor(key)
    missing = keys.difference(tensors)
    if missing:
        preview = ", ".join(sorted(missing)[:8])
        raise KeyError(f"reader source is missing {len(missing)} tensor(s): {preview}")
    return tensors


def reset_external_writer_to_stage1(
    model: Any,
    source_checkpoint: Path,
    components: str,
) -> dict[str, Any]:
    """Reset selected external vision-writer branches without touching its reader.

    This is a destructive in-memory evaluation intervention only. The external
    checkpoint's LM, connector, patch projection, final visual norm, and
    distillation projection remain unchanged, isolating caption-time updates to
    the 28-block visual trunk.
    """
    if not source_checkpoint.is_dir():
        raise FileNotFoundError(source_checkpoint)
    if components not in {
        "attention",
        "attention_proj",
        "qk_norm",
        "visual_ffn_norm",
        "both",
    }:
        raise ValueError(f"unsupported Stage-1 writer reset: {components!r}")
    vision_model = getattr(getattr(model, "model", None), "vision_model", None)
    student = getattr(vision_model, "student", None)
    if student is None:
        raise ValueError("Stage-1 writer reset requires an external ARM-C vision encoder")
    layers = len(student.model.layers)
    source_to_target: dict[str, str] = {}
    if components in {"attention", "attention_proj", "both"}:
        for layer in range(layers):
            for name in ("q_proj", "k_proj", "v_proj", "o_proj"):
                key = f"model.layers.{layer}.self_attn.{name}.weight"
                source_to_target[key] = key
    if components in {"attention", "qk_norm", "both"}:
        for layer in range(layers):
            for name in ("q_norm", "k_norm"):
                key = f"model.layers.{layer}.self_attn.{name}.weight"
                source_to_target[key] = key
    if components in {"visual_ffn_norm", "both"}:
        for layer in range(layers):
            for projection in ("gate_proj", "up_proj", "down_proj"):
                source_to_target[f"model.layers.{layer}.visual_mlp.{projection}.weight"] = (
                    f"model.layers.{layer}.mlp.mlp_visual.{projection}.weight"
                )
            source_to_target[f"model.layers.{layer}.visual_input_layernorm.weight"] = (
                f"model.layers.{layer}.input_layernorm.norm_visual.weight"
            )
            source_to_target[f"model.layers.{layer}.visual_post_attention_layernorm.weight"] = (
                f"model.layers.{layer}.post_attention_layernorm.norm_visual.weight"
            )

    source = _checkpoint_tensors(source_checkpoint, set(source_to_target))
    recipient = dict(student.named_parameters())
    missing_recipient = set(source_to_target.values()).difference(recipient)
    if missing_recipient:
        preview = ", ".join(sorted(missing_recipient)[:8])
        raise KeyError(f"external writer is missing {len(missing_recipient)} tensor(s): {preview}")
    squared_delta = 0.0
    max_absolute_delta = 0.0
    with torch.no_grad():
        for source_key, target_key in source_to_target.items():
            target = recipient[target_key]
            value = source[source_key]
            if target.shape != value.shape:
                raise ValueError(
                    f"Stage-1 writer tensor shape mismatch for {source_key} -> {target_key}: "
                    f"{tuple(value.shape)} != {tuple(target.shape)}"
                )
            converted = value.to(device=target.device, dtype=target.dtype)
            delta = target.float() - converted.float()
            squared_delta += float(delta.square().sum())
            max_absolute_delta = max(max_absolute_delta, float(delta.abs().max()))
            target.copy_(converted)
            if not torch.equal(target, converted):
                raise RuntimeError(f"Stage-1 writer reset replay failed for {target_key}")
    if squared_delta == 0.0:
        raise ValueError("selected external writer tensors already equal Stage-1 exactly")
    return {
        "source": str(source_checkpoint.resolve()),
        "components": components,
        "layers": layers,
        "copied_tensors": len(source_to_target),
        "pre_reset_l2": math.sqrt(squared_delta),
        "pre_reset_max_absolute_delta": max_absolute_delta,
        "unchanged_external_components": [
            "language_reader",
            "vision_connector",
            "patch_projection",
            "final_visual_norm",
            "distill_projection",
        ],
    }


def install_role_writer_oracle(
    model: Any,
    source_checkpoint: Path,
    components: str,
) -> dict[str, Any]:
    """Copy a successful external writer into a native visual-expert stack.

    The native reader, patch projection, connector, shared Q/K norms, and final
    visual norm remain fixed. This isolates whether correct external writer
    updates are sufficient when the text reader consumes progressively written
    image states rather than a completed encoder output. An ARM-E source uses
    its routed ``proj_visual`` attention branch; older ARM-C sources use their
    shared attention projections.
    """
    if not source_checkpoint.is_dir():
        raise FileNotFoundError(source_checkpoint)
    if components not in {"attention_proj", "visual_ffn_norm", "both"}:
        raise ValueError(f"unsupported role-writer oracle: {components!r}")
    if not bool(getattr(model.config, "visual_expert_attention", False)):
        raise ValueError("role-writer oracle requires native visual attention experts")

    layers = len(model.model.layers)
    source_to_target: dict[str, str] = {}
    source_prefix = "model.vision_model.student."
    source_attention_branch = None
    if components in {"attention_proj", "both"}:
        available_source_keys: set[str] = set()
        for shard in sorted(source_checkpoint.glob("*.safetensors")):
            with safe_open(shard, framework="pt", device="cpu") as handle:
                available_source_keys.update(handle.keys())
        visual_source_keys = {
            f"{source_prefix}model.layers.{layer}.self_attn.{name}.proj_visual.weight"
            for layer in range(layers)
            for name in ("q_proj", "k_proj", "v_proj", "o_proj")
        }
        shared_source_keys = {
            f"{source_prefix}model.layers.{layer}.self_attn.{name}.weight"
            for layer in range(layers)
            for name in ("q_proj", "k_proj", "v_proj", "o_proj")
        }
        if visual_source_keys.issubset(available_source_keys):
            source_attention_branch = "proj_visual"
        elif shared_source_keys.issubset(available_source_keys):
            source_attention_branch = "shared"
        else:
            raise KeyError(
                "external writer has neither a complete visual nor shared attention branch"
            )
        for layer in range(layers):
            for name in ("q_proj", "k_proj", "v_proj", "o_proj"):
                base = f"model.layers.{layer}.self_attn.{name}"
                source_suffix = (
                    ".proj_visual.weight" if source_attention_branch == "proj_visual" else ".weight"
                )
                source_to_target[f"{source_prefix}{base}{source_suffix}"] = (
                    f"{base}.proj_visual.weight"
                )
    if components in {"visual_ffn_norm", "both"}:
        for layer in range(layers):
            for projection in ("gate_proj", "up_proj", "down_proj"):
                key = f"model.layers.{layer}.mlp.mlp_visual.{projection}.weight"
                source_to_target[f"{source_prefix}{key}"] = key
            for norm in ("input_layernorm", "post_attention_layernorm"):
                key = f"model.layers.{layer}.{norm}.norm_visual.weight"
                source_to_target[f"{source_prefix}{key}"] = key

    source = _checkpoint_tensors(source_checkpoint, set(source_to_target))
    recipient = dict(model.named_parameters())
    missing_recipient = set(source_to_target.values()).difference(recipient)
    if missing_recipient:
        preview = ", ".join(sorted(missing_recipient)[:8])
        raise KeyError(f"role writer is missing {len(missing_recipient)} tensor(s): {preview}")
    squared_delta = 0.0
    max_absolute_delta = 0.0
    with torch.no_grad():
        for source_key, target_key in source_to_target.items():
            target = recipient[target_key]
            value = source[source_key]
            if target.shape != value.shape:
                raise ValueError(
                    f"role-writer tensor shape mismatch for {source_key} -> {target_key}: "
                    f"{tuple(value.shape)} != {tuple(target.shape)}"
                )
            converted = value.to(device=target.device, dtype=target.dtype)
            delta = target.float() - converted.float()
            squared_delta += float(delta.square().sum())
            max_absolute_delta = max(max_absolute_delta, float(delta.abs().max()))
            target.copy_(converted)
            if not torch.equal(target, converted):
                raise RuntimeError(f"role-writer oracle replay failed for {target_key}")
    if squared_delta == 0.0:
        raise ValueError("selected role-writer tensors already equal the external source")
    return {
        "source": str(source_checkpoint.resolve()),
        "components": components,
        "layers": layers,
        "copied_tensors": len(source_to_target),
        "source_attention_branch": source_attention_branch,
        "pre_copy_l2": math.sqrt(squared_delta),
        "pre_copy_max_absolute_delta": max_absolute_delta,
        "unchanged_native_components": [
            "language_reader",
            "patch_projection",
            "connector",
            "shared_qk_norm",
            "final_visual_norm",
        ],
    }


def install_external_reader_oracle(
    model: Any,
    source_checkpoint: Path,
    components: str,
) -> dict[str, Any]:
    """Keep integrated image writing fixed while replacing its text reader.

    The integrated baseline ordinarily shares Q/K/V/O between image and text
    queries, so naively copying external-reader attention would also overwrite
    the image writer and make the intervention ambiguous. This evaluation-only
    oracle first clones the current Q/K/V/O projections into visual siblings.
    Image-query rows then use those frozen clones, while text-query rows and all
    K/V presented to them use the selected external-reader weights. No adapter,
    training, gate, mixture, or second decoder pass is involved.

    ``qkvo_text`` additionally replaces only the text branches of each routed
    FFN and layer norm. ``whole_text`` also replaces Q/K norms (which remain
    shared by the role-separated implementation), final norm, token embeddings,
    and LM head; it is an upper bound rather than a perfectly writer-isolated
    intervention for that reason.
    """
    from vlm.models.modeling_vlm import (
        install_role_separated_attention,
        install_visual_experts,
    )

    if not source_checkpoint.is_dir():
        raise FileNotFoundError(source_checkpoint)
    if components not in {"kv", "qkvo", "qkvo_text", "whole_text"}:
        raise ValueError(f"unsupported reader-oracle component set: {components!r}")
    if not bool(getattr(model.config, "visual_expert", False)):
        raise ValueError("reader oracle requires an integrated visual-expert recipient")
    if bool(getattr(model.config, "visual_expert_attention", False)):
        raise ValueError("reader oracle expects a recipient without trained attention experts")

    # Runtime deepcopy preserves the loaded integrated Q/K/V/O exactly. Once
    # role routing is installed, subsequent source-weight copies touch only the
    # original (reader) projection, never its visual writer sibling.
    model.config.visual_expert_attention = True
    model.config.visual_expert_role_separated_attention = True
    install_visual_experts(model.model, model.config)
    install_role_separated_attention(model.model, model.config)

    projections = (
        ("k_proj", "v_proj")
        if components == "kv"
        else (
            "q_proj",
            "k_proj",
            "v_proj",
            "o_proj",
        )
    )
    keys = {
        f"model.layers.{layer}.self_attn.{projection}.weight"
        for layer in range(len(model.model.layers))
        for projection in projections
    }
    if components in {"qkvo_text", "whole_text"}:
        keys.update(
            f"model.layers.{layer}.mlp.{projection}.weight"
            for layer in range(len(model.model.layers))
            for projection in ("gate_proj", "up_proj", "down_proj")
        )
        keys.update(
            f"model.layers.{layer}.{norm}.weight"
            for layer in range(len(model.model.layers))
            for norm in ("input_layernorm", "post_attention_layernorm")
        )
    shared_writer_keys: set[str] = set()
    if components == "whole_text":
        shared_writer_keys.update(
            f"model.layers.{layer}.self_attn.{norm}.weight"
            for layer in range(len(model.model.layers))
            for norm in ("q_norm", "k_norm")
        )
        keys.update(shared_writer_keys)
        keys.update(("model.embed_tokens.weight", "model.norm.weight", "lm_head.weight"))

    source = _checkpoint_tensors(source_checkpoint, keys)
    recipient = dict(model.named_parameters())
    missing_recipient = keys.difference(recipient)
    if missing_recipient:
        preview = ", ".join(sorted(missing_recipient)[:8])
        raise KeyError(f"reader recipient is missing {len(missing_recipient)} tensor(s): {preview}")
    with torch.no_grad():
        for key, value in source.items():
            target = recipient[key]
            if target.shape != value.shape:
                raise ValueError(
                    f"reader tensor shape mismatch for {key}: "
                    f"{tuple(value.shape)} != {tuple(target.shape)}"
                )
            target.copy_(value.to(device=target.device, dtype=target.dtype))

    return {
        "source": str(source_checkpoint.resolve()),
        "components": components,
        "copied_tensors": len(source),
        "writer_isolated_attention": True,
        "shared_writer_tensors": sorted(shared_writer_keys),
    }


def disable_cross_modal_logit(model: Any) -> int:
    """Remove only the optional low-rank logit factors from a loaded model."""
    count = 0
    for layer in model.model.layers:
        attention = layer.self_attn
        if getattr(attention, "cross_modal_logit_q", None) is None:
            continue
        attention.cross_modal_logit_q = None
        attention.cross_modal_logit_k = None
        count += 1
    model.config.cross_modal_logit_adapter = False
    return count


def preserve_conditional_image_mass(model: Any, *, output_scale: float = 1.0) -> int:
    """Restore QK relevance on an already-trained normalized Conditional Reader."""
    if not math.isfinite(output_scale) or output_scale <= 0.0:
        raise ValueError(
            f"conditional image-O scale must be finite and positive, got {output_scale}"
        )
    if str(getattr(model.config, "source_routed_attention_mode", "none")) != (
        "conditional_image_reader"
    ):
        raise ValueError("preserve-image-mass intervention requires a Conditional Reader")
    if bool(getattr(model.config, "source_conditional_query_gate", False)):
        raise ValueError("preserve-image-mass intervention does not stack with the query gate")
    modules = list(getattr(model.model, "_source_routed_attention_modules", []))
    if not modules:
        raise ValueError("Conditional Reader modules are missing")
    with torch.no_grad():
        for module in modules:
            module._source_conditional_preserve_image_mass = True
            module.conditional_image_o_proj.weight.mul_(output_scale)
    model.config.source_conditional_preserve_image_mass = True
    return len(modules)


def install_edge_read_transform(model: Any, path: Path) -> int:
    """Load the offline replay transform into the deployable native branch."""
    from vlm.models.modeling_vlm import (
        init_edge_read_adapters,
        install_edge_read_adapters,
        load_edge_read_adapter_payload,
    )

    if not path.is_file():
        raise FileNotFoundError(path)
    if bool(getattr(model.config, "cross_modal_value_adapter", False)):
        raise ValueError("edge-read transform cannot be stacked on a cross-modal value adapter")
    if bool(getattr(model.config, "edge_read_adapter", False)):
        raise ValueError("checkpoint already contains a native edge-read adapter")
    payload = torch.load(path, map_location="cpu", weights_only=True)
    rank = int(payload.get("bottleneck_size", 0)) if isinstance(payload, dict) else 0
    if rank <= 0:
        raise ValueError(f"invalid edge-read bottleneck in {path}")
    model.config.edge_read_adapter = True
    model.config.edge_read_adapter_rank = rank
    model.config.edge_read_adapter_source = str(path.resolve())
    install_edge_read_adapters(model.model, model.config)
    init_edge_read_adapters(model.model)
    load_edge_read_adapter_payload(model.model, payload)
    return len(model.model._edge_read_adapter_modules)


def install_visual_text_ffn_mix(model: Any, mix: float) -> int:
    """Blend existing text/visual FFN outputs on image rows, uniformly by layer.

    This is an evaluation-only causal intervention with no learned parameters.
    Text rows and every attention/norm projection remain unchanged.
    """
    if not 0.0 <= mix <= 1.0:
        raise ValueError(f"visual text-FFN mix must be in [0, 1], got {mix}")

    count = 0
    for layer in model.model.layers:
        mlp = layer.mlp
        if not bool(getattr(mlp, "_visual_expert_installed", False)):
            continue

        def mixed_forward(self: Any, hidden_states: torch.Tensor, *, _mix: float = mix):
            text_out = self._text_cls_forward(self, hidden_states)
            if self._expert_gate:
                text_out = torch.sigmoid(self.expert_gate_text(hidden_states)) * text_out
            mask = self._visual_mask
            if mask is None:
                return text_out
            visual_out = self.mlp_visual(hidden_states)
            if self._expert_gate:
                visual_out = torch.sigmoid(self.expert_gate_visual(hidden_states)) * visual_out
            image_out = visual_out * (1.0 - _mix) + text_out * _mix
            return text_out * (1.0 - mask) + image_out * mask

        mlp.forward = MethodType(mixed_forward, mlp)
        count += 1
    if count == 0:
        raise ValueError("checkpoint has no routed Visual FFNs to mix")
    return count


def install_shared_image_logit_bias(model: Any, bias: float) -> int:
    """Apply a parameter-free, all-layer text->image attention-mass shift."""
    if not math.isfinite(bias):
        raise ValueError(f"image logit bias must be finite, got {bias}")
    if str(getattr(model.config, "_attn_implementation", "")) != "sdpa_xmodal":
        raise ValueError("image logit bias diagnostic requires sdpa_xmodal attention")
    if int(getattr(model.config, "cross_modal_text_fusion_start_layer", 1) or 1) != 1:
        raise ValueError("image logit bias diagnostic requires all-layer text fusion")

    def biased_sdpa_xmodal_forward(
        module: Any,
        query: torch.Tensor,
        key: torch.Tensor,
        value: torch.Tensor,
        attention_mask: torch.Tensor | None,
        **kwargs: Any,
    ):
        override = getattr(module, "_xmodal_mask", None)
        if (
            override is not None
            and attention_mask is not None
            and override.shape[-2] == query.shape[-2]
            and override.shape[-1] == attention_mask.shape[-1]
        ):
            attention_mask = override
        if getattr(module, "_xmodal_blocked_image_keys", None) is not None:
            raise ValueError("shared image logit bias does not support delayed fusion")

        image_keys = getattr(module, "_diagnostic_image_logit_key_mask", None)
        if image_keys is None:
            return sdpa_attention_forward(module, query, key, value, attention_mask, **kwargs)
        batch = int(query.shape[0])
        if image_keys.shape[0] != batch:
            if batch % image_keys.shape[0] != 0:
                raise ValueError("image-key mask batch does not divide attention batch")
            image_keys = image_keys.repeat_interleave(batch // image_keys.shape[0], dim=0)
        key_length = int(key.shape[-2])
        query_length = int(query.shape[-2])
        if image_keys.shape[-1] > key_length:
            raise ValueError("image-key mask is longer than the KV sequence")
        image_keys = torch.nn.functional.pad(image_keys, (0, key_length - image_keys.shape[-1]))
        if query_length == image_keys.shape[-1] == key_length:
            image_queries = image_keys
        else:
            image_queries = torch.zeros(batch, query_length, dtype=torch.bool, device=query.device)
        cross_modal = (~image_queries)[:, None, :, None] & image_keys[:, None, None, :]

        if attention_mask is None:
            past_length = key_length - query_length
            query_positions = torch.arange(query_length, device=query.device) + past_length
            key_positions = torch.arange(key_length, device=query.device)
            attention_mask = (key_positions[None, :] <= query_positions[:, None])[
                None, None
            ].expand(batch, 1, query_length, key_length)
        if attention_mask.dtype == torch.bool:
            additive = torch.zeros(attention_mask.shape, dtype=query.dtype, device=query.device)
            attention_mask = additive.masked_fill(~attention_mask, torch.finfo(query.dtype).min)
        else:
            attention_mask = attention_mask.to(device=query.device, dtype=query.dtype)
        attention_mask = attention_mask + cross_modal.to(query.dtype) * float(bias)
        return sdpa_attention_forward(module, query, key, value, attention_mask, **kwargs)

    ALL_ATTENTION_FUNCTIONS["sdpa_xmodal"] = biased_sdpa_xmodal_forward
    base_install = model.install_xmodal_masks

    def install_with_image_keys(
        self: Any,
        attn2d: torch.Tensor,
        image_block_ids: torch.Tensor | None,
        labels: torch.Tensor | None,
        query_block_ids: torch.Tensor | None = None,
    ) -> torch.Tensor:
        result = base_install(attn2d, image_block_ids, labels, query_block_ids)
        if image_block_ids is None:
            raise ValueError("image logit bias requires image block IDs")
        image_keys = image_block_ids.ge(0)
        for layer in self.model.layers:
            layer.self_attn._diagnostic_image_logit_key_mask = image_keys
        return result

    model.install_xmodal_masks = MethodType(install_with_image_keys, model)
    return len(model.model.layers)


def install_balanced_mot_softmax(model: Any) -> int:
    """Remove the per-query image/text key-count prior without learned scales.

    For a text query with ``N_image`` and ``N_text`` allowed keys, adding
    ``log(N_text / N_image)`` to every image-key logit is equivalent, up to a
    softmax-invariant shared constant, to subtracting ``log(N_modality)`` from
    both modality groups. The resulting group competition compares average
    unnormalized evidence rather than sums whose prior grows with key count.
    Image-query rows and masked keys remain exact.
    """
    if str(getattr(model.config, "_attn_implementation", "")) != "sdpa_xmodal":
        raise ValueError("Balanced MoT diagnostic requires sdpa_xmodal attention")
    if int(getattr(model.config, "cross_modal_text_fusion_start_layer", 1) or 1) != 1:
        raise ValueError("Balanced MoT diagnostic requires all-layer text fusion")

    def balanced_sdpa_xmodal_forward(
        module: Any,
        query: torch.Tensor,
        key: torch.Tensor,
        value: torch.Tensor,
        attention_mask: torch.Tensor | None,
        **kwargs: Any,
    ):
        override = getattr(module, "_xmodal_mask", None)
        if (
            override is not None
            and attention_mask is not None
            and override.shape[-2] == query.shape[-2]
            and override.shape[-1] == attention_mask.shape[-1]
        ):
            attention_mask = override
        if getattr(module, "_xmodal_blocked_image_keys", None) is not None:
            raise ValueError("Balanced MoT diagnostic does not support delayed fusion")

        image_keys = getattr(module, "_diagnostic_image_logit_key_mask", None)
        if image_keys is None:
            return sdpa_attention_forward(module, query, key, value, attention_mask, **kwargs)
        batch = int(query.shape[0])
        if image_keys.shape[0] != batch:
            if batch % image_keys.shape[0] != 0:
                raise ValueError("image-key mask batch does not divide attention batch")
            image_keys = image_keys.repeat_interleave(batch // image_keys.shape[0], dim=0)
        key_length = int(key.shape[-2])
        query_length = int(query.shape[-2])
        if image_keys.shape[-1] > key_length:
            raise ValueError("image-key mask is longer than the KV sequence")
        image_keys = torch.nn.functional.pad(image_keys, (0, key_length - image_keys.shape[-1]))
        image_queries = (
            image_keys
            if query_length == image_keys.shape[-1] == key_length
            else torch.zeros(batch, query_length, dtype=torch.bool, device=query.device)
        )

        if attention_mask is None:
            past_length = key_length - query_length
            query_positions = torch.arange(query_length, device=query.device) + past_length
            key_positions = torch.arange(key_length, device=query.device)
            allowed = (key_positions[None, :] <= query_positions[:, None])[None, None].expand(
                batch, 1, query_length, key_length
            )
            additive_mask = torch.zeros(
                allowed.shape, dtype=query.dtype, device=query.device
            ).masked_fill(~allowed, torch.finfo(query.dtype).min)
        elif attention_mask.dtype == torch.bool:
            allowed = attention_mask
            additive_mask = torch.zeros(
                allowed.shape, dtype=query.dtype, device=query.device
            ).masked_fill(~allowed, torch.finfo(query.dtype).min)
        else:
            additive_mask = attention_mask.to(device=query.device, dtype=query.dtype)
            allowed = additive_mask.float() > -1.0e4

        image_group = image_keys[:, None, None, :]
        image_count = (allowed & image_group).sum(dim=-1, keepdim=True)
        text_count = (allowed & ~image_group).sum(dim=-1, keepdim=True)
        both_groups = image_count.gt(0) & text_count.gt(0)
        relative_log_prior = (
            text_count.clamp_min(1).float().log() - image_count.clamp_min(1).float().log()
        )
        relative_log_prior = relative_log_prior.to(query.dtype)
        text_queries = (~image_queries)[:, None, :, None]
        correction = (image_group & text_queries & both_groups).to(query.dtype) * relative_log_prior
        return sdpa_attention_forward(
            module,
            query,
            key,
            value,
            additive_mask + correction,
            **kwargs,
        )

    ALL_ATTENTION_FUNCTIONS["sdpa_xmodal"] = balanced_sdpa_xmodal_forward
    base_install = model.install_xmodal_masks

    def install_with_image_keys(
        self: Any,
        attn2d: torch.Tensor,
        image_block_ids: torch.Tensor | None,
        labels: torch.Tensor | None,
        query_block_ids: torch.Tensor | None = None,
    ) -> torch.Tensor:
        result = base_install(attn2d, image_block_ids, labels, query_block_ids)
        if image_block_ids is None:
            raise ValueError("Balanced MoT requires image block IDs")
        image_keys = image_block_ids.ge(0)
        for layer in self.model.layers:
            layer.self_attn._diagnostic_image_logit_key_mask = image_keys
        return result

    model.install_xmodal_masks = MethodType(install_with_image_keys, model)
    return len(model.model.layers)


def install_equal_group_mot_softmax(model: Any) -> int:
    """Give image and text key groups separate softmax denominators.

    Rows with both groups receive the equal-prior convex mixture of their two
    independently normalized messages. Rows with only one allowed modality are
    unchanged. This is an evaluation-only sufficiency test of denominator
    separation, not the proposed trainable fusion rule.
    """
    if str(getattr(model.config, "_attn_implementation", "")) != "sdpa_xmodal":
        raise ValueError("equal-group MoT diagnostic requires sdpa_xmodal attention")
    if int(getattr(model.config, "cross_modal_text_fusion_start_layer", 1) or 1) != 1:
        raise ValueError("equal-group MoT diagnostic requires all-layer text fusion")

    def equal_group_sdpa_xmodal_forward(
        module: Any,
        query: torch.Tensor,
        key: torch.Tensor,
        value: torch.Tensor,
        attention_mask: torch.Tensor | None,
        **kwargs: Any,
    ):
        override = getattr(module, "_xmodal_mask", None)
        if (
            override is not None
            and attention_mask is not None
            and override.shape[-2] == query.shape[-2]
            and override.shape[-1] == attention_mask.shape[-1]
        ):
            attention_mask = override
        if getattr(module, "_xmodal_blocked_image_keys", None) is not None:
            raise ValueError("equal-group MoT diagnostic does not support delayed fusion")

        image_keys = getattr(module, "_diagnostic_image_logit_key_mask", None)
        if image_keys is None:
            return sdpa_attention_forward(module, query, key, value, attention_mask, **kwargs)
        batch = int(query.shape[0])
        if image_keys.shape[0] != batch:
            if batch % image_keys.shape[0] != 0:
                raise ValueError("image-key mask batch does not divide attention batch")
            image_keys = image_keys.repeat_interleave(batch // image_keys.shape[0], dim=0)
        key_length = int(key.shape[-2])
        query_length = int(query.shape[-2])
        if image_keys.shape[-1] > key_length:
            raise ValueError("image-key mask is longer than the KV sequence")
        image_keys = torch.nn.functional.pad(image_keys, (0, key_length - image_keys.shape[-1]))

        if attention_mask is None:
            past_length = key_length - query_length
            query_positions = torch.arange(query_length, device=query.device) + past_length
            key_positions = torch.arange(key_length, device=query.device)
            allowed = (key_positions[None, :] <= query_positions[:, None])[None, None].expand(
                batch, 1, query_length, key_length
            )
        elif attention_mask.dtype == torch.bool:
            allowed = attention_mask
        else:
            allowed = attention_mask.float() > -1.0e4

        image_group = image_keys[:, None, None, :]
        image_allowed = allowed & image_group
        text_allowed = allowed & ~image_group
        has_image = image_allowed.any(dim=-1, keepdim=True)
        has_text = text_allowed.any(dim=-1, keepdim=True)
        # Avoid all-masked SDPA rows. The substituted native allowed row is
        # ignored below whenever that modality is absent.
        safe_image_mask = torch.where(has_image, image_allowed, allowed)
        safe_text_mask = torch.where(has_text, text_allowed, allowed)
        image_output, _ = sdpa_attention_forward(
            module, query, key, value, safe_image_mask, **kwargs
        )
        text_output, _ = sdpa_attention_forward(module, query, key, value, safe_text_mask, **kwargs)
        # SDPA integration returns (B, Q, H, D), while the selectors above are
        # (B, 1, Q, 1).
        has_image = has_image.permute(0, 2, 1, 3)
        has_text = has_text.permute(0, 2, 1, 3)
        both = has_image & has_text
        output = torch.where(
            both,
            0.5 * (image_output + text_output),
            torch.where(has_image, image_output, text_output),
        )
        return output, None

    ALL_ATTENTION_FUNCTIONS["sdpa_xmodal"] = equal_group_sdpa_xmodal_forward
    base_install = model.install_xmodal_masks

    def install_with_image_keys(
        self: Any,
        attn2d: torch.Tensor,
        image_block_ids: torch.Tensor | None,
        labels: torch.Tensor | None,
        query_block_ids: torch.Tensor | None = None,
    ) -> torch.Tensor:
        result = base_install(attn2d, image_block_ids, labels, query_block_ids)
        if image_block_ids is None:
            raise ValueError("equal-group MoT requires image block IDs")
        image_keys = image_block_ids.ge(0)
        for layer in self.model.layers:
            layer.self_attn._diagnostic_image_logit_key_mask = image_keys
        return result

    model.install_xmodal_masks = MethodType(install_with_image_keys, model)
    return len(model.model.layers)


def prepare_eval_set(root: Path, shard: str, offsets: list[int]) -> list[dict[str, Any]]:
    """Materialize fixed remote tar samples once for reproducible evaluations."""
    manifest_path = root / "manifest.json"
    if manifest_path.exists():
        manifest = json.loads(manifest_path.read_text())
        if manifest["shard"] != shard or manifest["offsets"] != offsets:
            raise ValueError(
                f"existing eval-set manifest at {manifest_path} does not match "
                f"requested shard/offsets"
            )
        for sample in manifest["samples"]:
            if not (root / sample["image"]).is_file():
                raise FileNotFoundError(root / sample["image"])
        return manifest["samples"]

    from megatron.energon.epathlib import EPath
    from megatron.energon.flavors.webdataset.itar_reader import ShardInfosITarReader
    from megatron.energon.flavors.webdataset.structs import ShardInfo

    root.mkdir(parents=True, exist_ok=True)
    remote_root = EPath(REMOTE_SHARD_ROOT)
    tar_path = remote_root / shard
    num_samples = tar_path.with_suffix(".tar.idx").size() // 8 - 1
    if len(offsets) != len(set(offsets)) or any(
        not 0 <= offset < num_samples for offset in offsets
    ):
        raise ValueError(f"offsets must be unique and in [0, {num_samples}): {offsets}")

    reader = ShardInfosITarReader(
        remote_root,
        [ShardInfo(name=shard, path=tar_path, count=num_samples)],
    )
    samples: list[dict[str, Any]] = []
    try:
        for display_index, offset in enumerate(offsets, start=1):
            raw = reader[offset]
            if raw is None:
                raise ValueError(f"remote sample {shard}:{offset} was filtered out")
            record = json.loads(raw["json"])
            reference = record.get("gpt_caption")
            if not isinstance(reference, str) or not reference.strip():
                raise ValueError(f"remote sample {shard}:{offset} has no usable gpt_caption")
            image_field = next((field for field in IMAGE_FIELDS if field in raw), None)
            if image_field is None:
                raise ValueError(f"remote sample {shard}:{offset} has no supported image field")

            image_name = f"{display_index:02d}-{raw['__key__']}.{image_field}"
            image_path = root / image_name
            image_path.write_bytes(raw[image_field])
            with Image.open(image_path) as image:
                image.load()
                width, height = image.size
            samples.append(
                {
                    "display_index": display_index,
                    "key": raw["__key__"],
                    "shard": shard,
                    "offset": offset,
                    "image": image_name,
                    "width": width,
                    "height": height,
                    "source_caption": record.get("caption"),
                    "reference": reference.strip(),
                }
            )
    finally:
        reader.close()

    manifest = {
        "dataset": "msc://azure/data/yiming/encoder-recap-clean-v1",
        "selection_kind": "fixed functionality set; not guaranteed held out",
        "shard": shard,
        "offsets": offsets,
        "samples": samples,
    }
    manifest_path.write_text(json.dumps(manifest, indent=2, ensure_ascii=False) + "\n")
    return samples


def reference_nll(
    model: Any,
    processor: Any,
    image: Image.Image,
    reference: str,
) -> dict[str, float | int]:
    """Teacher-force the exact plain-template training target for one image."""
    data_args = _data_args_from_config(model.config)
    sources = [
        [
            {"from": "human", "value": data_args.image_token},
            {"from": "gpt", "value": reference},
        ]
    ]
    encoded = preprocess(sources, processor.tokenizer, data_args, has_image=True)
    input_ids = encoded["input_ids"][0].unsqueeze(0).to(model.device)
    labels = encoded["labels"][0].unsqueeze(0).to(model.device)
    target_tokens = int((labels != data_args.ignore_index).sum().item())
    media = prepare_media_inputs(model, processor, [image], [], data_args)
    with torch.inference_mode():
        outputs = model(
            input_ids=input_ids,
            attention_mask=torch.ones_like(input_ids),
            labels=labels,
            use_cache=False,
            **media,
        )
    if outputs.loss is None or not torch.isfinite(outputs.loss):
        raise ValueError(f"non-finite reference loss: {outputs.loss}")

    # The multimodal splice replaces the single image sentinel with all patch
    # rows. Rebuild the expanded labels so early-token NLL is measured on the
    # exact logits whose scalar mean produced the training loss.
    patch_count = (
        int(media["pixel_attention_mask"][0].sum())
        if "pixel_attention_mask" in media
        else int(media["images"][0].shape[0])
    )
    expanded_labels = torch.cat(
        (
            labels.new_full((1, patch_count), data_args.ignore_index),
            labels[:, 1:],
        ),
        dim=1,
    )
    shifted_labels = expanded_labels[:, 1:]
    shifted_logits = outputs.logits[:, :-1]
    if shifted_logits.shape[:2] != shifted_labels.shape:
        raise ValueError(
            "valid-patch-expanded caption labels do not match model logits: "
            f"logits={tuple(shifted_logits.shape[:2])}, labels={tuple(shifted_labels.shape)}"
        )
    valid = shifted_labels.ne(data_args.ignore_index)
    token_targets = shifted_labels[valid]
    token_nll = F.cross_entropy(shifted_logits[valid].float(), token_targets, reduction="none")
    if token_nll.numel() != target_tokens:
        raise ValueError(
            f"target-token count changed after multimodal expansion: "
            f"before={target_tokens}, after={token_nll.numel()}"
        )
    first8_count = min(8, token_nll.numel())
    return {
        "all": float(outputs.loss),
        "first8": float(token_nll[:first8_count].mean()),
        "target_tokens": target_tokens,
        "first8_tokens": first8_count,
    }


def normalized(text: str) -> str:
    return " ".join(text.casefold().split())


def generation_quality(text: str) -> dict[str, float | int]:
    """Deterministic surface-form length/repetition/degeneracy diagnostics."""
    tokens = normalized(text).split()
    fourgrams = [tuple(tokens[index : index + 4]) for index in range(max(0, len(tokens) - 3))]
    repeated_fourgram_fraction = (
        (len(fourgrams) - len(set(fourgrams))) / len(fourgrams) if fourgrams else 0.0
    )
    max_token_run = 0
    current_run = 0
    previous = None
    for token in tokens:
        current_run = current_run + 1 if token == previous else 1
        max_token_run = max(max_token_run, current_run)
        previous = token
    degenerate = len(tokens) < 3 or repeated_fourgram_fraction > 0.5 or max_token_run >= 4
    return {
        "words": len(tokens),
        "characters": len(text),
        "repeated_fourgram_fraction": repeated_fourgram_fraction,
        "max_token_run": max_token_run,
        "degenerate": int(degenerate),
    }


def mean(values: list[float]) -> float:
    return sum(values) / len(values)


def paired_bootstrap_ci(
    values: list[float], *, samples: int = 10_000, seed: int = 0
) -> tuple[float, float]:
    """Deterministic image-bootstrap interval for a paired metric."""
    if not values:
        raise ValueError("paired bootstrap requires at least one value")
    tensor = torch.tensor(values, dtype=torch.float64)
    generator = torch.Generator().manual_seed(seed)
    indices = torch.randint(len(values), (samples, len(values)), generator=generator)
    bootstrap_means = tensor[indices].mean(dim=1)
    low, high = torch.quantile(bootstrap_means, torch.tensor([0.025, 0.975], dtype=torch.float64))
    return float(low), float(high)


def summarize(rows: list[dict[str, Any]]) -> dict[str, float | int]:
    metrics: dict[str, float | int] = {"num_samples": len(rows)}
    for condition in ("correct", "shuffled", "blank"):
        nlls = [float(row[f"nll_{condition}"]) for row in rows]
        first8_nlls = [float(row[f"first8_nll_{condition}"]) for row in rows]
        metrics[f"reference_nll/{condition}"] = mean(nlls)
        metrics[f"reference_perplexity/{condition}"] = math.exp(min(20.0, mean(nlls)))
        metrics[f"reference_nll_first8/{condition}"] = mean(first8_nlls)
    for control in ("shuffled", "blank"):
        gap = [float(row[f"nll_{control}"]) - float(row["nll_correct"]) for row in rows]
        first8_gap = [
            float(row[f"first8_nll_{control}"]) - float(row["first8_nll_correct"]) for row in rows
        ]
        gap_ci = paired_bootstrap_ci(gap)
        first8_gap_ci = paired_bootstrap_ci(first8_gap)
        metrics[f"reference_nll_gap/{control}_minus_correct"] = mean(gap)
        metrics[f"reference_nll_gap/{control}_minus_correct_ci95_low"] = gap_ci[0]
        metrics[f"reference_nll_gap/{control}_minus_correct_ci95_high"] = gap_ci[1]
        metrics[f"reference_nll_gap/{control}_minus_correct_positive_fraction"] = mean(
            [float(value > 0) for value in gap]
        )
        metrics[f"reference_nll_first8_gap/{control}_minus_correct"] = mean(first8_gap)
        metrics[f"reference_nll_first8_gap/{control}_minus_correct_ci95_low"] = first8_gap_ci[0]
        metrics[f"reference_nll_first8_gap/{control}_minus_correct_ci95_high"] = first8_gap_ci[1]
        metrics[f"reference_nll_first8_gap/{control}_minus_correct_positive_fraction"] = mean(
            [float(value > 0) for value in first8_gap]
        )
        metrics[f"generation_change/correct_vs_{control}"] = mean(
            [
                float(
                    normalized(row["generated_correct"]) != normalized(row[f"generated_{control}"])
                )
                for row in rows
            ]
        )
    metrics["generation/empty_fraction"] = mean(
        [float(not normalized(row["generated_correct"])) for row in rows]
    )
    metrics["generation/unique_fraction"] = len(
        {normalized(row["generated_correct"]) for row in rows}
    ) / len(rows)
    for condition in ("correct", "shuffled", "blank"):
        quality = [generation_quality(row[f"generated_{condition}"]) for row in rows]
        for key in ("words", "characters", "repeated_fourgram_fraction", "max_token_run"):
            metrics[f"generation/{condition}_{key}_mean"] = mean(
                [float(item[key]) for item in quality]
            )
        metrics[f"generation/{condition}_degenerate_fraction"] = mean(
            [float(item["degenerate"]) for item in quality]
        )
    for control in ("shuffled", "blank"):
        jaccard_distances = []
        for row in rows:
            correct_tokens = set(normalized(row["generated_correct"]).split())
            control_tokens = set(normalized(row[f"generated_{control}"]).split())
            union = correct_tokens | control_tokens
            jaccard_distances.append(
                1.0 - len(correct_tokens & control_tokens) / len(union) if union else 0.0
            )
        metrics[f"generation_change/correct_vs_{control}_token_jaccard_distance"] = mean(
            jaccard_distances
        )
    return metrics


def render_montage(rows: list[dict[str, Any]], output_path: Path) -> None:
    """Make a compact image+generated-caption contact sheet for quick review."""
    font_path = Path("/usr/share/fonts/dejavu/DejaVuSans.ttf")
    title_font = (
        ImageFont.truetype(str(font_path), 18) if font_path.exists() else ImageFont.load_default()
    )
    body_font = (
        ImageFont.truetype(str(font_path), 15) if font_path.exists() else ImageFont.load_default()
    )
    columns, cell_w, image_h, text_h = 2, 600, 360, 235
    canvas = Image.new(
        "RGB",
        (columns * cell_w, math.ceil(len(rows) / columns) * (image_h + text_h)),
        "white",
    )
    draw = ImageDraw.Draw(canvas)
    for index, row in enumerate(rows):
        x = index % columns * cell_w
        y = index // columns * (image_h + text_h)
        with Image.open(row["image_path"]) as image:
            tile = ImageOps.contain(image.convert("RGB"), (cell_w, image_h))
        image_x = x + (cell_w - tile.width) // 2
        image_y = y + (image_h - tile.height) // 2
        canvas.paste(tile, (image_x, image_y))
        draw.rectangle((x, y, x + cell_w - 1, y + image_h + text_h - 1), outline="#aaaaaa")
        draw.text(
            (x + 10, y + image_h + 8),
            f"{row['display_index']:02d} · {row['key']}",
            fill="black",
            font=title_font,
        )
        caption = row["generated_correct"] or "<EMPTY>"
        lines = textwrap.wrap(f"Generated: {caption}", width=70)[:9]
        draw.multiline_text(
            (x + 10, y + image_h + 40),
            "\n".join(lines),
            fill="black",
            font=body_font,
            spacing=5,
        )
    canvas.save(output_path, quality=92)


def write_html(rows: list[dict[str, Any]], metrics: dict[str, Any], output_path: Path) -> None:
    cards = []
    for row in rows:
        cards.append(
            f"""
<article>
  <h2>{row["display_index"]:02d} · {html.escape(row["key"])}</h2>
  <img src="images/{html.escape(Path(row["image_path"]).name)}" loading="lazy">
  <p><b>Generated (correct):</b> {html.escape(row["generated_correct"] or "<EMPTY>")}</p>
  <p><b>Generated (shuffled):</b> {html.escape(row["generated_shuffled"] or "<EMPTY>")}</p>
  <p><b>Generated (blank):</b> {html.escape(row["generated_blank"] or "<EMPTY>")}</p>
  <p><b>Reference:</b> {html.escape(row["reference"])}</p>
  <p><b>NLL correct / shuffled / blank:</b>
     {row["nll_correct"]:.4f} / {row["nll_shuffled"]:.4f} / {row["nll_blank"]:.4f}</p>
  <p><b>First-8 NLL correct / shuffled / blank:</b>
     {row["first8_nll_correct"]:.4f} / {row["first8_nll_shuffled"]:.4f} / {row["first8_nll_blank"]:.4f}</p>
</article>"""
        )
    output_path.write_text(
        """<!doctype html><meta charset="utf-8"><title>Azure caption functionality eval</title>
<style>body{font:15px system-ui;max-width:1200px;margin:auto;padding:24px}article{border-top:1px solid #aaa;padding:20px 0}img{max-width:600px;max-height:450px}p{white-space:pre-wrap;line-height:1.45}pre{background:#eee;padding:12px}</style>
<h1>Azure encoder-recap caption functionality eval</h1>
<p>This fixed set is not guaranteed held out; encoder-recap-clean-v1 has no official validation split.</p>
<pre>"""
        + html.escape(json.dumps(metrics, indent=2))
        + "</pre>\n"
        + "\n".join(cards)
        + "\n",
        encoding="utf-8",
    )


def log_wandb(
    args: argparse.Namespace,
    rows: list[dict[str, Any]],
    metrics: dict[str, Any],
    montage_path: Path,
) -> str:
    import wandb

    step = args.checkpoint.name.removeprefix("checkpoint-")
    run = wandb.init(
        entity=args.wandb_entity,
        project=args.wandb_project,
        group=args.wandb_group,
        job_type="eval",
        name=args.wandb_name or f"pretrained/caption-eval-ckpt{step}",
        id=args.wandb_run_id,
        resume="allow" if args.wandb_run_id else None,
        tags=[
            "vision-distill",
            "transplant",
            "caption-sft",
            "azure",
            f"checkpoint-{step}",
            "eval",
        ],
        config={
            "checkpoint": str(args.checkpoint),
            "dataset": "msc://azure/data/yiming/encoder-recap-clean-v1",
            "selection_kind": "fixed functionality set; not guaranteed held out",
            "shard": args.shard,
            "offsets": args.offsets,
            "controls": ["correct", "shuffled", "blank"],
            "decoding": "greedy, no repetition penalty",
            "max_new_tokens": args.max_new_tokens,
            "reset_stage1_writer_source": (
                str(args.reset_stage1_writer_source)
                if args.reset_stage1_writer_source is not None
                else None
            ),
            "reset_stage1_writer_components": args.reset_stage1_writer_components,
        },
    )
    columns = [
        "checkpoint",
        "key",
        "shard",
        "offset",
        "image",
        "reference",
        "generated_correct",
        "generated_shuffled",
        "generated_blank",
        "nll_correct",
        "nll_shuffled",
        "nll_blank",
        "first8_nll_correct",
        "first8_nll_shuffled",
        "first8_nll_blank",
        "nll_gap_shuffled_minus_correct",
        "nll_gap_blank_minus_correct",
        "first8_nll_gap_shuffled_minus_correct",
        "first8_nll_gap_blank_minus_correct",
    ]
    table_rows = []
    for row in rows:
        table_rows.append(
            [
                args.checkpoint.name,
                row["key"],
                row["shard"],
                row["offset"],
                wandb.Image(row["image_path"], caption=row["key"]),
                row["reference"],
                row["generated_correct"],
                row["generated_shuffled"],
                row["generated_blank"],
                row["nll_correct"],
                row["nll_shuffled"],
                row["nll_blank"],
                row["first8_nll_correct"],
                row["first8_nll_shuffled"],
                row["first8_nll_blank"],
                row["nll_shuffled"] - row["nll_correct"],
                row["nll_blank"] - row["nll_correct"],
                row["first8_nll_shuffled"] - row["first8_nll_correct"],
                row["first8_nll_blank"] - row["first8_nll_correct"],
            ]
        )
    run.log(
        {
            **{f"eval/{key}": value for key, value in metrics.items()},
            "eval/captions": wandb.Table(columns=columns, data=table_rows),
            "eval/montage": wandb.Image(str(montage_path)),
        }
    )
    for key, value in metrics.items():
        run.summary[f"eval/{key}"] = value
    run.summary["eval/results_path"] = str(args.output_dir / "results.json")
    url = run.url
    run.finish()
    return url


def main() -> None:
    args = parse_args()
    if not args.checkpoint.is_dir():
        raise FileNotFoundError(args.checkpoint)
    if (args.reader_oracle_source is None) != (args.reader_oracle_components is None):
        raise ValueError(
            "--reader-oracle-source and --reader-oracle-components must be provided together"
        )
    if (args.reset_stage1_writer_source is None) != (args.reset_stage1_writer_components is None):
        raise ValueError(
            "--reset-stage1-writer-source and --reset-stage1-writer-components "
            "must be provided together"
        )
    if (args.role_writer_oracle_source is None) != (args.role_writer_oracle_components is None):
        raise ValueError(
            "--role-writer-oracle-source and --role-writer-oracle-components "
            "must be provided together"
        )
    if args.reader_oracle_source is not None and any(
        (
            args.edge_read_transform is not None,
            args.disable_cross_modal_logit,
            args.visual_text_ffn_mix is not None,
            args.plain_caption_read_token,
            args.image_logit_bias is not None,
            args.reset_stage1_writer_source is not None,
            args.role_writer_oracle_source is not None,
        )
    ):
        raise ValueError("reader oracle cannot be stacked with another evaluation intervention")
    if args.reset_stage1_writer_source is not None and any(
        (
            args.edge_read_transform is not None,
            args.disable_cross_modal_logit,
            args.visual_text_ffn_mix is not None,
            args.plain_caption_read_token,
            args.image_logit_bias is not None,
            args.role_writer_oracle_source is not None,
        )
    ):
        raise ValueError("Stage-1 writer reset cannot be stacked with another intervention")
    if args.role_writer_oracle_source is not None and any(
        (
            args.edge_read_transform is not None,
            args.disable_cross_modal_logit,
            args.visual_text_ffn_mix is not None,
            args.plain_caption_read_token,
            args.image_logit_bias is not None,
        )
    ):
        raise ValueError("role-writer oracle cannot be stacked with another intervention")
    if args.preserve_conditional_image_mass and any(
        (
            args.edge_read_transform is not None,
            args.disable_cross_modal_logit,
            args.visual_text_ffn_mix is not None,
            args.plain_caption_read_token,
            args.text_fusion_start_layer is not None,
            args.image_logit_bias is not None,
            args.balanced_mot_softmax,
            args.equal_group_mot_softmax,
            args.reader_oracle_source is not None,
            args.reset_stage1_writer_source is not None,
            args.role_writer_oracle_source is not None,
        )
    ):
        raise ValueError("preserve-image-mass cannot be stacked with another intervention")
    if not args.preserve_conditional_image_mass and args.conditional_image_o_scale != 1.0:
        raise ValueError("--conditional-image-o-scale requires --preserve-conditional-image-mass")
    args.output_dir.mkdir(parents=True, exist_ok=True)
    samples = prepare_eval_set(args.eval_set_dir, args.shard, args.offsets)

    # Use the checkpoint's self-described mask contract: load_model upgrades
    # sdpa to sdpa_xmodal only for legacy image-encoder/window-mask runs, while
    # an ordinary encoder-backed baseline stays on its training implementation.
    model, processor, model_info = load_model(str(args.checkpoint), bf16=True)
    if args.preserve_conditional_image_mass:
        preserved_layers = preserve_conditional_image_mass(
            model, output_scale=args.conditional_image_o_scale
        )
        print(
            f"preserved native image mass in {preserved_layers} Conditional Reader layers "
            f"with diagnostic O scale {args.conditional_image_o_scale}",
            flush=True,
        )
    if args.text_fusion_start_layer is not None:
        num_layers = int(getattr(model.config, "vision_distill_transplant_num_layers", 0) or 0)
        if str(getattr(model.config, "cross_modal_mask_mode", "none")) != "image_encoder":
            raise ValueError("delayed text fusion requires cross_modal_mask_mode='image_encoder'")
        if not 1 <= args.text_fusion_start_layer <= num_layers:
            raise ValueError(
                "text fusion start layer must be in the transplanted stack range "
                f"[1, {num_layers}], got {args.text_fusion_start_layer}"
            )
        model.config.cross_modal_text_fusion_start_layer = args.text_fusion_start_layer
        print(
            f"delayed text-to-image fusion until layer {args.text_fusion_start_layer}",
            flush=True,
        )
    reader_oracle = None
    writer_reset = None
    role_writer_oracle = None
    if args.reader_oracle_source is not None:
        reader_oracle = install_external_reader_oracle(
            model,
            args.reader_oracle_source,
            args.reader_oracle_components,
        )
        print(f"installed external-reader oracle: {reader_oracle}", flush=True)
    if args.reset_stage1_writer_source is not None:
        writer_reset = reset_external_writer_to_stage1(
            model,
            args.reset_stage1_writer_source,
            args.reset_stage1_writer_components,
        )
        print(f"reset external writer to Stage-1: {writer_reset}", flush=True)
    if args.role_writer_oracle_source is not None:
        role_writer_oracle = install_role_writer_oracle(
            model,
            args.role_writer_oracle_source,
            args.role_writer_oracle_components,
        )
        print(f"installed role-writer oracle: {role_writer_oracle}", flush=True)
    if args.edge_read_transform is not None:
        edge_layers = install_edge_read_transform(model, args.edge_read_transform)
        print(
            f"loaded native edge-read transform {args.edge_read_transform} in {edge_layers} layers",
            flush=True,
        )
    if args.disable_cross_modal_logit:
        disabled_layers = disable_cross_modal_logit(model)
        if disabled_layers == 0:
            raise ValueError("checkpoint has no cross-modal logit adapter to disable")
        print(f"disabled cross-modal logit adapter in {disabled_layers} layers", flush=True)
    if args.visual_text_ffn_mix is not None:
        mixed_layers = install_visual_text_ffn_mix(model, args.visual_text_ffn_mix)
        print(
            f"mixed text FFN into image rows at fraction {args.visual_text_ffn_mix} "
            f"in {mixed_layers} layers",
            flush=True,
        )
    if args.plain_caption_read_token:
        model.config.plain_caption_read_token = True
        print("enabled masked plain-caption newline read token", flush=True)
    if args.image_logit_bias is not None:
        biased_layers = install_shared_image_logit_bias(model, args.image_logit_bias)
        print(
            f"added shared text-to-image logit bias {args.image_logit_bias} "
            f"in {biased_layers} layers",
            flush=True,
        )
    if args.balanced_mot_softmax:
        if args.image_logit_bias is not None or args.equal_group_mot_softmax:
            raise ValueError("Balanced MoT cannot be combined with another softmax intervention")
        balanced_layers = install_balanced_mot_softmax(model)
        print(
            f"enabled count-corrected Balanced MoT softmax in {balanced_layers} layers",
            flush=True,
        )
    if args.equal_group_mot_softmax:
        if args.image_logit_bias is not None:
            raise ValueError("equal-group MoT cannot be combined with a fixed image-logit bias")
        grouped_layers = install_equal_group_mot_softmax(model)
        print(
            f"enabled separately normalized equal-group MoT in {grouped_layers} layers",
            flush=True,
        )
    conv_mode = resolve_conv_mode(model.config, pretrained=str(args.checkpoint))
    if conv_mode != "plain":
        raise ValueError(
            f"caption checkpoint must record conversation_version='plain', got {conv_mode!r}"
        )
    conversation_lib.default_conversation = conversation_lib.conv_templates[conv_mode]
    # Ensure teacher-forced calls return the ordinary scalar CE path.
    model.config.loss_chunk_size = 0

    image_output_dir = args.output_dir / "images"
    image_output_dir.mkdir(exist_ok=True)
    pil_images = []
    for sample in samples:
        source = args.eval_set_dir / sample["image"]
        destination = image_output_dir / Path(sample["image"]).name
        shutil.copy2(source, destination)
        with Image.open(source) as image:
            pil_images.append(image.convert("RGB"))

    rows: list[dict[str, Any]] = []
    for index, (sample, correct_image) in enumerate(zip(samples, pil_images, strict=True)):
        shuffled_image = pil_images[(index + 1) % len(pil_images)]
        blank_image = Image.new("RGB", correct_image.size, color=(127, 127, 127))
        conditions = {
            "correct": correct_image,
            "shuffled": shuffled_image,
            "blank": blank_image,
        }
        row = {
            **sample,
            "checkpoint": str(args.checkpoint),
            "image_path": str(image_output_dir / Path(sample["image"]).name),
            "shuffled_donor_key": samples[(index + 1) % len(samples)]["key"],
        }
        for condition, image in conditions.items():
            row[f"generated_{condition}"] = generate_response(
                model,
                processor,
                query="<image>",
                images=image,
                conv_mode=conv_mode,
                temperature=0.0,
                max_new_tokens=args.max_new_tokens,
            )
            nll = reference_nll(model, processor, image, sample["reference"])
            row[f"nll_{condition}"] = nll["all"]
            row[f"first8_nll_{condition}"] = nll["first8"]
            row[f"target_tokens_{condition}"] = nll["target_tokens"]
            row[f"first8_tokens_{condition}"] = nll["first8_tokens"]
        print(
            f"[{index + 1:02d}/{len(samples)}] {sample['key']} "
            f"nll={row['nll_correct']:.4f}/{row['nll_shuffled']:.4f}/{row['nll_blank']:.4f} "
            f"first8={row['first8_nll_correct']:.4f}/"
            f"{row['first8_nll_shuffled']:.4f}/{row['first8_nll_blank']:.4f} "
            f"caption={row['generated_correct'][:160]!r}",
            flush=True,
        )
        rows.append(row)

    metrics = summarize(rows)
    montage_path = args.output_dir / "caption-montage.jpg"
    render_montage(rows, montage_path)
    write_html(rows, metrics, args.output_dir / "report.html")
    result_path = args.output_dir / "results.json"
    result = {
        "checkpoint": str(args.checkpoint),
        "model_info": model_info,
        "conversation_version": conv_mode,
        "dataset": "msc://azure/data/yiming/encoder-recap-clean-v1",
        "selection_kind": "fixed functionality set; not guaranteed held out",
        "uncertainty": (
            "paired 95% image-bootstrap intervals over the fixed sample set; "
            "not intervals over training seeds"
        ),
        "reader_oracle": reader_oracle,
        "stage1_writer_reset": writer_reset,
        "role_writer_oracle": role_writer_oracle,
        "visual_text_ffn_mix": args.visual_text_ffn_mix,
        "plain_caption_read_token": bool(getattr(model.config, "plain_caption_read_token", False)),
        "text_fusion_start_layer": int(
            getattr(model.config, "cross_modal_text_fusion_start_layer", 1) or 1
        ),
        "image_logit_bias": args.image_logit_bias,
        "balanced_mot_softmax": args.balanced_mot_softmax,
        "equal_group_mot_softmax": args.equal_group_mot_softmax,
        "preserve_conditional_image_mass": args.preserve_conditional_image_mass,
        "conditional_image_o_scale": args.conditional_image_o_scale,
        "edge_read_transform": (
            str(args.edge_read_transform.resolve())
            if args.edge_read_transform is not None
            else None
        ),
        "metrics": metrics,
        "rows": rows,
        "max_cuda_memory_gb": torch.cuda.max_memory_allocated() / 2**30,
    }
    result_path.write_text(json.dumps(result, indent=2, ensure_ascii=False) + "\n")
    print(json.dumps(metrics, indent=2), flush=True)

    wandb_url = log_wandb(args, rows, metrics, montage_path)
    result["wandb_url"] = wandb_url
    result_path.write_text(json.dumps(result, indent=2, ensure_ascii=False) + "\n")
    print(f"results={result_path}\nwandb={wandb_url}", flush=True)


if __name__ == "__main__":
    main()
