import logging
from typing import Any

import torch.nn as nn
from torch.nn.parameter import Parameter
from transformers import PreTrainedModel
from transformers.pytorch_utils import ALL_LAYERNORM_LAYERS
from transformers.trainer_pt_utils import get_parameter_names

from .set_trainable import group_params_by_prefix
from .training_arguments import TrainingArguments

log = logging.getLogger(__name__)


def no_weight_decay_parameter_ids(model: nn.Module) -> set[int]:
    """Ids of parameters that never take weight decay.

    Only Linear and convolution weight matrices decay, including the Q/K/V
    projection matrices of nn.MultiheadAttention. Everything else is
    exempt: biases, every norm gain (nn.LayerNorm, nn.RMSNorm, Qwen3RMSNorm and
    the repo's own RMSNorms), embedding tables (including an embedding tied to
    the LM head), and bare Parameters such as positional tables, learnable
    queries, mask tokens, gates and layer scales.
    """
    embeddings = {
        id(module.weight) for module in model.modules() if isinstance(module, nn.Embedding)
    }
    matrices = {
        id(module.weight)
        for module in model.modules()
        if isinstance(module, nn.Linear | nn.modules.conv._ConvNd)
        and isinstance(module.weight, nn.Parameter)
    }
    # nn.MultiheadAttention keeps its Q/K/V projection as bare Parameters (its
    # out_proj is an ordinary Linear); they are Linear weight matrices too.
    matrices |= {
        id(parameter)
        for module in model.modules()
        if isinstance(module, nn.MultiheadAttention)
        for name in ("in_proj_weight", "q_proj_weight", "k_proj_weight", "v_proj_weight")
        if isinstance(parameter := getattr(module, name, None), nn.Parameter)
    }
    return {
        id(parameter)
        for parameter in model.parameters()
        if id(parameter) not in matrices or id(parameter) in embeddings
    }


def configure_optimizers(model: PreTrainedModel | nn.Module, trainer_config: TrainingArguments):
    log.info("configure_optimizers")
    decay_parameters = get_parameter_names(model, ALL_LAYERNORM_LAYERS)
    decay_parameters = [name for name in decay_parameters if "bias" not in name]

    grouped_params = group_params_by_prefix(model)

    param_groups: dict[str, dict[str, list[Parameter]]] = {}

    component_to_config = {
        "language_model": "model",
        "vision_model": "vision_model",
        "connector": "connector",
        "lm_head": "model",
        "visual_aux_head": "visual_aux_head",
        # Generation x-pred head + timestep embedder train with the LM lr/wd
        # ("model" config) — a single LR is fine for v1 (a dedicated higher gen
        # lr can be added as generation_lr later). Mapping it here ensures the
        # group is NOT silently dropped (configure_optimizers skips unmapped
        # groups).
        "generation": "model",
        # BREEN port (spec 2026-06-24): the learnable queries and the CLIP->LLM
        # distill head (+ norm_layer) are fresh visual-interface adapters — train
        # them with the connector/projector lr/wd (BREEN's higher "proj" LR in
        # S0; identical to the LM lr in the single-LR SFT configs, so no
        # regression for the existing eve/repa distill arms). MUST be mapped here
        # or configure_optimizers silently drops them (trainable but never
        # stepped).
        "learnable_query": "connector",
        "visual_distill_head": "connector",
        # Dedicated image-token contextual layers are in-stack visual capacity;
        # use the LM schedule, matching the routed visual experts. Without this
        # explicit mapping they are trainable but silently omitted here.
        "visual_prefix": "model",
        "visual_residual_bridge": "model",
        # The 28 scalar image-message gates need to traverse O(1) log-scale in
        # a short mechanistic run, while the rank-8 direction adapters retain
        # their ordinary LM learning rate.
        "cross_modal_value_gate": "cross_modal_value_gate",
        # Read-depth logits move O(1) logit units; at the LM LR Adam could move
        # them by under half a unit over a whole run (SMA-56).
        "read_depth_mixer": "read_depth_mixer",
        # The image-row router's linear weight moves every row's logit at the LM
        # LR fast enough (Adam steps each of its 1,024 inputs at once), so it
        # needs no LR of its own (Arm R).
        "image_depth_router": "model",
        # Arm S's two-pass teacher (own norm gains, image-row connector) starts at
        # the shared-weight path and adapts at the LM LR, like the weights it shadows.
        "self_distill_teacher": "model",
        # Arm L's looped encoder: zero-init inter-iteration connectors and iteration
        # embeddings that start the loop at Arm P's single encoding pass and adapt at
        # the LM LR, like the teacher connector one of the fuse layers shares. MUST be
        # mapped here or configure_optimizers silently drops them (trainable but never
        # stepped), which would train Arm P under Arm L's compute.
        "recursive_encoder": "model",
        "cross_modal_logit": "cross_modal_logit",
        "edge_read_adapter": "model",
        "separate_image_reader": "model",
        # nepacap F3: the CapPa [MASK] token is a fresh top-level visual-interface
        # Parameter (caption input-embedding space), trained at the connector lr like
        # learnable_query. MUST be mapped or it is trainable-but-never-stepped and the
        # parallel-decoding objective never learns the mask token. No-op when CapPa is
        # off (the group is empty).
        "cappa_mask_token": "connector",
        # The per-layer visual experts (mlp_visual / norm_visual / proj_visual +
        # gates) AND the vision-pathway LoRA adapters (lora_A/lora_B, nepacap F1) are
        # in-stack capacity trained at the LM lr/wd ("model" config). They used to
        # fall through into the "language_model" group (which also maps to "model");
        # set_trainable.group_params_by_prefix now gives them their own truthful
        # "visual_expert" group (is_visual_expert_param matches the LoRA adapters too),
        # so map it to the SAME "model" config to keep the optimizer byte-identical.
        # MUST be mapped here or configure_optimizers silently drops them (trainable
        # but never stepped).
        "visual_expert": "model",
    }

    config = getattr(model, "config", None)
    if bool(getattr(config, "visual_distill_native_stage1_recipe", False)) and not bool(
        getattr(config, "visual_distill_freeze_head", False)
    ):
        component_to_config["visual_expert"] = "vision_model"
        component_to_config["visual_distill_head"] = "vision_model"
        # Reader learns caption consumption at LM LR; writer retains Stage1 LR.
        experts = grouped_params.get("visual_expert", [])
        readers = [(n, p) for n, p in experts if ".conditional_image_o_proj." in n]
        grouped_params["visual_expert"] = [
            (n, p) for n, p in experts if ".conditional_image_o_proj." not in n
        ]
        grouped_params["language_model"].extend(readers)

    for component, params_list in grouped_params.items():
        if not params_list:
            continue

        config_name = component_to_config.get(component)
        if not config_name:
            continue

        if config_name not in param_groups:
            param_groups[config_name] = {"decay": [], "no_decay": []}

        for name, param in params_list:
            if not param.requires_grad:
                continue

            if name in decay_parameters:
                param_groups[config_name]["decay"].append(param)
            else:
                param_groups[config_name]["no_decay"].append(param)

    filtered_param_groups = {}
    for group_name, group in param_groups.items():
        has_params = len(group["decay"]) > 0 or len(group["no_decay"]) > 0
        if has_params:
            filtered_param_groups[group_name] = group
            decay_count = sum(p.numel() for p in group["decay"])
            no_decay_count = sum(p.numel() for p in group["no_decay"])
            if decay_count or no_decay_count:
                log.info(
                    f"{group_name}: decay params: {decay_count:,}, no_decay params: {no_decay_count:,} (trainable)"
                )
        else:
            log.info(f"{group_name}: No trainable parameters found for this group, skipping")

    groups = build_optimizer_params(
        trainer_config,
        filtered_param_groups,
        read_depth_lr=float(getattr(config, "read_depth_mix_lr", 0.0) or 0.0),
    )
    if trainer_config.weight_decay_matrices_only:
        # The HF name rule above only exempts biases and nn.LayerNorm. Move every
        # other non-matrix parameter (norm gains, embeddings, bare Parameters) to
        # a zero-decay group. Zero-decay groups are left untouched, so their
        # membership and order (and optimizer resume) stay byte-for-byte stable.
        no_decay_ids = no_weight_decay_parameter_ids(model)
        matrix_groups = []
        for group in groups:
            if not group["weight_decay"] or not any(id(p) in no_decay_ids for p in group["params"]):
                matrix_groups.append(group)
                continue
            regular = [p for p in group["params"] if id(p) not in no_decay_ids]
            exempt = [p for p in group["params"] if id(p) in no_decay_ids]
            if regular:
                matrix_groups.append({**group, "params": regular})
            matrix_groups.append({**group, "params": exempt, "weight_decay": 0.0})
        groups = matrix_groups
    reader_scale = float(getattr(config, "separate_image_reader_lr_multiplier", 1.0))
    visual_scale = float(getattr(config, "visual_parameter_lr_multiplier", 1.0))
    bias_scale = float(getattr(config, "source_image_bias_lr_multiplier", 1.0))
    if min(reader_scale, visual_scale, bias_scale) <= 0:
        raise ValueError("visual/reader learning-rate multipliers must be positive")
    if (reader_scale, visual_scale, bias_scale) == (1.0, 1.0, 1.0):
        return groups
    from ..models.modeling_vlm import is_visual_expert_param

    scales = {}
    for name, parameter in model.named_parameters():
        if (
            name.endswith(".source_balance")
            and getattr(config, "source_routed_attention_mode", "none") == "image_bias"
        ):
            scale = bias_scale
        elif ".image_reader_" in name:
            scale = reader_scale
        elif is_visual_expert_param(name):
            scale = visual_scale
        else:
            scale = 1.0
        scales[id(parameter)] = scale
    split_groups = []
    for group in groups:
        for scale in sorted({scales[id(p)] for p in group["params"]}):
            split_groups.append(
                {
                    **group,
                    "params": [p for p in group["params"] if scales[id(p)] == scale],
                    "lr": group["lr"] * scale,
                }
            )
    return split_groups


def build_optimizer_params(
    trainer_config: TrainingArguments,
    param_groups: dict[str, dict[str, list[Parameter]]],
    *,
    read_depth_lr: float = 0.0,
) -> list[dict[str, Any]]:
    optimizer_params: list[dict[str, Any]] = []

    component_configs = {
        "vision_model": {
            "weight_decay": trainer_config.visual_encoder_wd,
            "learning_rate": trainer_config.visual_encoder_lr,
        },
        "model": {
            "weight_decay": trainer_config.language_model_wd,
            "learning_rate": trainer_config.language_model_lr,
        },
        "connector": {
            "weight_decay": trainer_config.connector_wd,
            "learning_rate": trainer_config.connector_lr,
        },
        "visual_aux_head": {
            # None falls back to the run's default lr / the LM weight decay —
            # the head is fresh, so a higher dedicated lr is a legitimate dial.
            "weight_decay": trainer_config.visual_aux_head_wd
            if trainer_config.visual_aux_head_wd is not None
            else trainer_config.language_model_wd,
            "learning_rate": trainer_config.visual_aux_head_lr
            if trainer_config.visual_aux_head_lr is not None
            else trainer_config.learning_rate,
        },
        "cross_modal_value_gate": {
            "weight_decay": 0.0,
            "learning_rate": getattr(trainer_config, "cross_modal_value_gate_lr", None)
            or trainer_config.language_model_lr,
        },
        "cross_modal_logit": {
            "weight_decay": 0.0,
            "learning_rate": getattr(trainer_config, "cross_modal_logit_lr", None)
            or trainer_config.language_model_lr,
        },
    }
    if "read_depth_mixer" in param_groups:
        if read_depth_lr <= 0:
            raise ValueError("read-depth logits need a positive model.read_depth_mix.lr")
        component_configs["read_depth_mixer"] = {
            "weight_decay": 0.0,
            "learning_rate": read_depth_lr,
        }

    for module_name, config in component_configs.items():
        if module_name in param_groups:
            optimizer_params.extend(
                get_module_param_groups(
                    module_name=module_name,
                    param_groups=param_groups,
                    weight_decay=config["weight_decay"],
                    learning_rate=config["learning_rate"],
                )
            )

    if not optimizer_params:
        log.warning(
            "No parameter groups found for optimization. Check if any parameters are set to trainable."
        )

    return optimizer_params


def get_module_param_groups(
    module_name: str,
    param_groups: dict[str, dict[str, list[Parameter]]],
    weight_decay: float,
    learning_rate: float,
) -> list[dict[str, Any]]:
    log.info(f"{module_name} lr: {learning_rate}, weight_decay: {weight_decay}")

    groups = []

    if param_groups[module_name]["decay"]:
        groups.append(
            {
                "params": param_groups[module_name]["decay"],
                "weight_decay": weight_decay,
                "lr": learning_rate,
            }
        )

    if param_groups[module_name]["no_decay"]:
        groups.append(
            {
                "params": param_groups[module_name]["no_decay"],
                "weight_decay": 0.0,
                "lr": learning_rate,
            }
        )

    return groups
