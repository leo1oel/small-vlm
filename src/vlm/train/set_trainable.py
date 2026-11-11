import logging
from collections import defaultdict
from typing import Any

import torch

from vlm.models.modeling_vlm import is_visual_expert_param

log = logging.getLogger(__name__)


def format_param_count(count: int) -> str:
    """Format parameter count with M/B units"""
    if count >= 1_000_000_000:
        return f"{count / 1_000_000_000:.1f}B"
    elif count >= 1_000_000:
        return f"{count / 1_000_000:.1f}M"
    elif count >= 1_000:
        return f"{count / 1_000:.1f}K"
    else:
        return str(count)


def format_param_stats(trainable: int, total: int) -> str:
    if total == 0:
        return f"{trainable:,} (0.00% of 0)"

    trainable_str = format_param_count(trainable)
    total_str = format_param_count(total)
    percentage = trainable / total * 100

    return f"{trainable_str} ({percentage:.1f}% of {total_str})"


def count_params(params_list: list):
    trainable = sum(p.numel() for _, p in params_list if p.requires_grad)
    total = sum(p.numel() for _, p in params_list)
    return trainable, total


def group_params_by_prefix(model: Any):
    component_prefixes = {
        "vision_model": ["model.vision_model", "model.vision_tower", "vision_tower"],
        "language_model": [],
        # The audio connector deliberately shares the "connector" group: both
        # embedders are trained together (same freeze flag, LR, weight decay) in
        # the gemma4_unified-style stage-1 recipe. Split into its own group here
        # (plus optimizer/schema dials) if they ever need separate treatment.
        "connector": ["model.connector", "model.audio_connector", "connector"],
        "lm_head": ["lm_head"],
        # Visual-aux head (spec 2026-06-06): its own group — without this the
        # params would fall through to "language_model" (the unassigned-prefix
        # default below) and silently take the LM lr / freeze flag.
        "visual_aux_head": ["visual_aux_head"],
        # Generation pathway (spec 2026-06-20): x-prediction head + in-context
        # timestep embedder (named gen_x_head.* / gen_t_embed.*, directly on the
        # ForCausalLM). Own group so they never fall through to "language_model"
        # and silently inherit its freeze flag / LR — they are always trained
        # when present (see set_trainable_params).
        "generation": ["gen_x_head", "gen_t_embed", "gen_patch_embed"],
        # BREEN port (spec 2026-06-24): the learnable queries and the CLIP->LLM
        # distill head (incl. its norm_layer) are directly on the ForCausalLM.
        # Own groups so a frozen-LLM S0 trains them instead of freezing them
        # (without this they fall through to "language_model" — the silent
        # no-op the build-item-8 fix exists to prevent). Always trained when
        # present (see set_trainable_params). The per-layer visual experts (FFN
        # mlp_visual / norm norm_visual / attention proj_visual + their sigmoid
        # gates) are substring-named inside the decoder layers, so they can't be
        # prefix-grouped — the is_visual_expert_param special-case in the loop
        # below assigns them to their own "visual_expert" group; they too are
        # force-enabled in set_trainable_params.
        "learnable_query": ["learnable_query"],
        "visual_distill_head": ["visual_distill_head"],
        # Frozen readout copied from the original Stage-1 checkpoint. It is a
        # measurement constraint, never an adaptive caption-time head.
        "continued_distill_readout": [
            "continued_distill_projection",
            "continued_distill_norm",
        ],
        # Zero-init image-only residual-basis adapter at a decoder boundary.
        "visual_residual_bridge": ["visual_residual_bridge"],
        # Dedicated native image-token contextual stack. Like visual experts,
        # this is fresh visual capacity rather than part of the text trunk, so a
        # connector-only Stage-1 must train it even while the LM stays frozen.
        "visual_prefix": ["model.visual_prefix"],
        # nepacap F3: CapPa [MASK] token embedding (top-level Parameter on the
        # ForCausalLM). Own group so a frozen-LM S1 trains it instead of freezing it
        # (learnable_query pattern). Always trained when present.
        "cappa_mask_token": ["cappa_mask_token"],
    }

    all_params = list(model.named_parameters())

    grouped_params = defaultdict(list)

    for name, param in all_params:
        # Learned image read-depth logits (SMA-56): own group, own LR, no decay.
        if name.startswith("model.read_depth_mixer."):
            grouped_params["read_depth_mixer"].append((name, param))
            continue
        # Image-row router of the LM pass (Arm R): fresh, trained at the LM LR.
        if name.startswith("model.image_depth_router."):
            grouped_params["image_depth_router"].append((name, param))
            continue
        # Arm S's two-pass teacher norms and connector: fresh, trained at the LM LR.
        if name.startswith("model.self_distill_teacher."):
            grouped_params["self_distill_teacher"].append((name, param))
            continue
        # Arm L's looped encoder (the inter-iteration connectors and iteration
        # embeddings): fresh, trained at the LM LR like the teacher beside it.
        if name.startswith("model.recursive_encoder."):
            grouped_params["recursive_encoder"].append((name, param))
            continue
        if name.endswith(".cross_modal_value_log_gate"):
            grouped_params["cross_modal_value_gate"].append((name, param))
            continue
        if name.endswith((".cross_modal_logit_q", ".cross_modal_logit_k")):
            grouped_params["cross_modal_logit"].append((name, param))
            continue
        if ".edge_read_A." in name or ".edge_read_B." in name:
            grouped_params["edge_read_adapter"].append((name, param))
            continue
        if ".image_reader_" in name:
            grouped_params["separate_image_reader"].append((name, param))
            continue
        # The per-layer visual experts (FFN mlp_visual / norm norm_visual /
        # attention proj_visual + their sigmoid gates) are substring-named INSIDE
        # the decoder layers (e.g. model.layers.7.mlp.mlp_visual.gate_proj.weight),
        # so they cannot be prefix-matched by the table above and would otherwise
        # fall through to "language_model" (the unassigned-prefix default below).
        # That made a frozen-LM S1 (train_language_model=false) log
        # "language_model: 1.1B trainable" when the text trunk is in fact frozen
        # and that 1.1B is the force-trained visual capacity. Count them under
        # their own truthful "visual_expert" group instead. Standalone ARM-C
        # towers are the exception: every active tower parameter, including its
        # nested visual experts, must stay in the vision_model optimizer bucket
        # so visual_encoder_lr controls the whole tower rather than only its
        # stem/attention. (Trainability is enforced separately below.)
        is_standalone_tower = name.startswith(
            ("model.vision_model.", "model.vision_tower.", "vision_tower.")
        )
        if is_visual_expert_param(name) and not is_standalone_tower:
            grouped_params["visual_expert"].append((name, param))
            continue

        assigned = False
        for component, prefixes in component_prefixes.items():
            if any(name.startswith(prefix) for prefix in prefixes):
                grouped_params[component].append((name, param))
                assigned = True
                break

        if not assigned and not any(
            name.startswith(prefix)
            for prefixes in [component_prefixes["vision_model"], component_prefixes["connector"]]
            for prefix in prefixes
        ):
            grouped_params["language_model"].append((name, param))

    return grouped_params


def log_trainable_params_detailed(model: Any):
    grouped_params = group_params_by_prefix(model)

    all_params = list(model.named_parameters())
    total_trainable, total_params = count_params(all_params)

    param_stats = {"total": {"": (total_trainable, total_params)}, "components": {}}

    for component, params_list in grouped_params.items():
        trainable, total = count_params(params_list)
        param_stats["components"][component] = {"": (trainable, total)}

    if total_params > 0:
        log.info("Training parameters overview:")
        log.info(f"  Total parameters: {format_param_count(total_params)}")
        log.info(f"  Trainable: {format_param_stats(total_trainable, total_params)}")

        log.info("Component breakdown:")
        for component_name, stats in param_stats["components"].items():
            main_stat = stats[""]
            trainable, total = main_stat
            if total > 0:
                status = "trainable" if trainable > 0 else "frozen"
                log.info(f"  • {component_name}: {format_param_stats(*main_stat)} [{status}]")

                for subname, substats in stats.items():
                    if subname != "" and substats[1] > 0:
                        sub_status = "trainable" if substats[0] > 0 else "frozen"
                        log.info(f"    - {subname}: {format_param_stats(*substats)} [{sub_status}]")

    return param_stats


def set_trainable_params(model: Any, config: dict[str, bool]):
    for param in model.parameters():
        param.requires_grad = False

    grouped_params = group_params_by_prefix(model)

    if config.train_language_model:
        for _, param in grouped_params["language_model"]:
            param.requires_grad = True

        for _, param in grouped_params.get("lm_head", []):
            param.requires_grad = True

    if config.train_vision_model:
        for _, param in grouped_params["vision_model"]:
            param.requires_grad = True
        # A standalone Stage-1 tower can carry an arm-specific dormant text
        # branch only to preserve the checkpoint schema. Keep it out of the
        # optimizer while every active image path remains trainable.
        for module in model.modules():
            freeze_unused = getattr(module, "freeze_unused_text_parameters", None)
            if callable(freeze_unused):
                freeze_unused()

    if config.train_connector:
        for _, param in grouped_params["connector"]:
            param.requires_grad = True

    # A recurrent transplanted core may be an immutable representation contract:
    # train its small depth codes/adapters while preserving the exact CLIP blocks.
    # Apply after connector-wide enable so this cannot silently be overridden.
    for module in model.modules():
        if bool(getattr(module, "pre_context_core_freeze", False)):
            for param in module.projection_layer.pre_context.layers.parameters():
                param.requires_grad = False

    # The visual-aux head exists only when the objective is active and is
    # always trainable — it is the fresh module the aux loss exists to train,
    # in every recipe (incl. frozen-trunk retrofits later).
    for _, param in grouped_params.get("visual_aux_head", []):
        param.requires_grad = True

    # Generation modules (x-pred head + timestep embedder) are always trainable
    # when present — the fresh modules the flow-matching loss exists to train,
    # in every recipe (incl. a frozen-trunk generation adapter later). Without
    # this they would inherit train_language_model; a frozen LM would then leave
    # the zero-initialized x-head identically zero -> pred_x0==0 -> loss never
    # moves (silent no-op).
    for _, param in grouped_params.get("generation", []):
        param.requires_grad = True

    # BREEN port (spec 2026-06-24): the learnable queries, the CLIP->LLM distill
    # head (+ norm_layer), the per-layer visual experts (FFN mlp_visual, norm
    # norm_visual, attention proj_visual) and their sigmoid gates are the fresh
    # visual capacity every BREEN recipe trains — including a frozen-LLM S0
    # (train_language_model=false). Force them on so they never inherit the frozen
    # LM flag (the build-item-8 silent-no-op trap). No-op when the modules are
    # absent (baseline / non-BREEN runs).
    for _, param in grouped_params.get("learnable_query", []):
        param.requires_grad = True
    for _, param in grouped_params.get("visual_distill_head", []):
        param.requires_grad = not bool(getattr(model.config, "visual_distill_freeze_head", False))
    for _, param in grouped_params.get("visual_prefix", []):
        param.requires_grad = True
    for _, param in grouped_params.get("visual_residual_bridge", []):
        param.requires_grad = True
    for _, param in grouped_params.get("separate_image_reader", []):
        param.requires_grad = True
    # The read-depth logits are the fresh module the arm exists to learn.
    for _, param in grouped_params.get("read_depth_mixer", []):
        param.requires_grad = True
    # The image-row router is the fresh module Arm R exists to learn.
    for _, param in grouped_params.get("image_depth_router", []):
        param.requires_grad = True
    # The two-pass teacher's own parameters are what the Arm S variant learns.
    for _, param in grouped_params.get("self_distill_teacher", []):
        param.requires_grad = True
    # The looped encoder's own parameters are what Arm L exists to learn.
    for _, param in grouped_params.get("recursive_encoder", []):
        param.requires_grad = True
    # nepacap F3: the CapPa [MASK] token is the fresh param the parallel-decoding
    # objective trains; force it on so a frozen-LM S1 never inherits the frozen flag.
    for _, param in grouped_params.get("cappa_mask_token", []):
        param.requires_grad = True
    for name, param in model.named_parameters():
        if is_visual_expert_param(name):
            param.requires_grad = True
    # The force-on rule above targets visual experts embedded in the shared LM.
    # A standalone ARM-C encoder contains the same names under model.vision_model;
    # those parameters belong to the external tower and must obey
    # train_vision_model just like its stem and attention. Re-apply the explicit
    # tower freeze after the substring-based expert rule.
    if not config.train_vision_model:
        for name, param in model.named_parameters():
            if name.startswith(("model.vision_model.", "model.vision_tower.", "vision_tower.")):
                param.requires_grad = False

    # Two explicit retention-arm boundaries, applied after the visual experts'
    # default force-enable behavior. The continued-distillation readout must stay
    # fixed so it cannot hide trunk drift; the freeze ablation targets only ARM
    # C's routed visual FFNs (visual norms remain trainable by design).
    for _, param in grouped_params.get("continued_distill_readout", []):
        param.requires_grad = False
    if bool(getattr(model.config, "vision_distill_freeze_visual_ffn", False)):
        for name, param in model.named_parameters():
            if ".mlp_visual." in name:
                param.requires_grad = False

    # The multimodal text-O expert replaces (rather than augments) the language
    # O on every image-conditioned text row. Preserve the original language-only
    # O exactly instead of letting AdamW decay an unused parameter; the copied
    # multimodal O remains trainable through the visual-expert force-on rule.
    if str(getattr(model.config, "source_routed_attention_mode", "none")) == ("multimodal_text_o"):
        for attention in getattr(model.model, "_source_routed_attention_modules", []):
            attention.o_proj.weight.requires_grad_(False)

    # Adding image start/end tokens grows the input embedding (and, when untied,
    # the lm_head) with fresh rows that MUST train even if the LM trunk stays
    # frozen. group_params_by_prefix folds token embeddings into "language_model"
    # and never creates an "embeddings" group, so the old grouped_params.get(
    # "embeddings", []) was always empty (a silent no-op). Unfreeze the embedding
    # modules directly.
    if getattr(model.config, "use_start_end_tokens", False):
        in_emb = model.get_input_embeddings()
        if in_emb is not None and getattr(in_emb, "weight", None) is not None:
            in_emb.weight.requires_grad = True
        out_emb = model.get_output_embeddings()
        if out_emb is not None and getattr(out_emb, "weight", None) is not None:
            out_emb.weight.requires_grad = True

    return log_trainable_params_detailed(model)


def apply_visual_alignment_only(model: Any, preserve_layers: int = 0):
    """Train ARM-C's visual states against an immutable language interface.

    Caption CE and the optional fixed continued-distillation readout update the
    complete existing visual writer: patch connector plus routed visual FFNs and
    visual norms. The pretrained shared Q/K/V/O, text path, embeddings, LM head,
    and fixed distillation readout remain immutable, so the visual writer must
    become readable by the existing language interface. No adapter or
    inference-time module is introduced.
    """
    layers = model.model.layers
    preserve_layers = int(preserve_layers)
    if not 0 <= preserve_layers < len(layers):
        raise ValueError(
            f"visual_alignment_preserve_layers must be in [0, {len(layers) - 1}], "
            f"got {preserve_layers}"
        )

    grouped_params = group_params_by_prefix(model)
    for param in model.parameters():
        param.requires_grad = False

    if preserve_layers == 0:
        for _, param in grouped_params.get("connector", []):
            param.requires_grad = True
    for layer in layers[preserve_layers:]:
        visual_mlp = getattr(layer.mlp, "mlp_visual", None)
        if visual_mlp is not None:
            visual_mlp.requires_grad_(True)
        for norm_name in ("input_layernorm", "post_attention_layernorm"):
            visual_norm = getattr(getattr(layer, norm_name, None), "norm_visual", None)
            if visual_norm is not None:
                visual_norm.requires_grad_(True)

    connector_count = sum(
        param.numel() for _, param in grouped_params.get("connector", []) if param.requires_grad
    )
    visual_ffn_count = sum(
        param.numel()
        for name, param in model.named_parameters()
        if ".mlp_visual." in name and param.requires_grad
    )
    visual_norm_count = sum(
        param.numel()
        for name, param in model.named_parameters()
        if ".norm_visual." in name and param.requires_grad
    )
    if (
        (preserve_layers == 0 and connector_count == 0)
        or visual_ffn_count == 0
        or visual_norm_count == 0
    ):
        raise ValueError(
            "visual_alignment_only found an invalid trainable set: "
            f"preserve_layers={preserve_layers}, connector={connector_count}, "
            f"visual_ffn={visual_ffn_count}, visual_norm={visual_norm_count} parameters"
        )

    log.info(
        "[visual-alignment-only] preserve_layers=%d trainable connector=%s visual_ffn=%s "
        "visual_norm=%s; complete language interface frozen",
        preserve_layers,
        format_param_count(connector_count),
        format_param_count(visual_ffn_count),
        format_param_count(visual_norm_count),
    )
    return log_trainable_params_detailed(model)


def apply_text_reader_only(model: Any):
    """Adapt all text FFNs while preserving the aligned image pathway exactly."""
    for parameter in model.parameters():
        parameter.requires_grad = False

    trainable = 0
    for layer in model.model.layers:
        for name, parameter in layer.mlp.named_parameters():
            if not name.startswith("mlp_visual."):
                parameter.requires_grad = True
                trainable += parameter.numel()

    if trainable == 0:
        raise ValueError("text_reader_only found no text FFN parameters")
    if any(
        parameter.requires_grad
        for name, parameter in model.named_parameters()
        if ".mlp_visual." in name
    ):
        raise ValueError("text_reader_only unexpectedly enabled a visual FFN parameter")

    log.info(
        "[text-reader-only] trainable text_ffn=%s across all %d layers; image pathway, "
        "shared attention, norms, embeddings, and LM head frozen",
        format_param_count(trainable),
        len(model.model.layers),
    )
    return log_trainable_params_detailed(model)


def apply_attention_interface_only(model: Any, *, train_visual_ffn: bool = False):
    """Train only the existing shared Q/K/V/O projections at every layer.

    Both modality FFNs, their norms, embeddings, connector, and LM head remain
    fixed. This Stage-1b recipe therefore adds no inference-time parameters.
    """
    for parameter in model.parameters():
        parameter.requires_grad_(False)

    layers = getattr(getattr(model, "model", None), "layers", None)
    if layers is None:
        raise ValueError("attention_interface_only requires model.model.layers")
    projection_names = ("q_proj", "k_proj", "v_proj", "o_proj")
    for layer in layers:
        attention = layer.self_attn
        for projection_name in projection_names:
            projection = getattr(attention, projection_name, None)
            if projection is None:
                raise ValueError(
                    "attention_interface_only requires every self-attention layer to expose "
                    f"{projection_name}"
                )
            projection.requires_grad_(True)
        if train_visual_ffn:
            visual_mlp = getattr(layer.mlp, "mlp_visual", None)
            if visual_mlp is None:
                raise ValueError(
                    "attention_interface_train_visual_ffn requires a Visual FFN at every layer"
                )
            visual_mlp.requires_grad_(True)

    return log_trainable_params_detailed(model)


def apply_freeze_shared_attention(model: Any):
    """Keep Stage-1's shared attention channel fixed during full caption adaptation.

    This is an override of the ordinary full-VLM trainable set, not an
    adapter-only mode: text/visual FFNs, their norms, the patch connector,
    embeddings, final norm, and LM head retain their baseline trainability.
    """
    layers = getattr(getattr(model, "model", None), "layers", None)
    if layers is None:
        raise ValueError("freeze_shared_attention requires model.model.layers")

    frozen = 0
    for layer in layers:
        attention = getattr(layer, "self_attn", None)
        if attention is None:
            raise ValueError("freeze_shared_attention requires self_attn at every layer")
        for parameter in attention.parameters():
            if parameter.requires_grad:
                frozen += parameter.numel()
            parameter.requires_grad_(False)

    if frozen == 0:
        raise ValueError(
            "freeze_shared_attention found no trainable shared-attention parameters in the "
            "baseline trainable set"
        )
    remaining = sum(
        parameter.numel() for parameter in model.parameters() if parameter.requires_grad
    )
    if remaining == 0:
        raise ValueError("freeze_shared_attention unexpectedly froze the complete model")
    log.info(
        "[freeze-shared-attention] frozen shared Q/K/V/O=%s; remaining existing "
        "caption parameters trainable=%s",
        format_param_count(frozen),
        format_param_count(remaining),
    )
    return log_trainable_params_detailed(model)


def apply_visual_residual_bridge_only(model: Any):
    """Freeze the complete VLM and train only the image residual bridge."""
    bridge = getattr(model, "visual_residual_bridge", None)
    if bridge is None:
        raise ValueError("visual_residual_bridge_only requires an installed bridge")
    for parameter in model.parameters():
        parameter.requires_grad = False
    bridge.requires_grad_(True)
    trainable = sum(parameter.numel() for parameter in bridge.parameters())
    expected = int(model.config.hidden_size) ** 2
    if trainable != expected:
        raise ValueError(
            f"visual residual bridge has {trainable} trainable parameters; expected {expected}"
        )
    log.info(
        "[visual-residual-bridge-only] layer=%d trainable=%s; complete ARM-C and "
        "language model frozen",
        int(getattr(model.config, "visual_residual_bridge_layer", 15)),
        format_param_count(trainable),
    )
    return log_trainable_params_detailed(model)


def apply_visual_lora_only(model: Any):
    """Freeze the complete VLM and train only installed image-routed LoRA A/B.

    Adapter modules are selected by their structural marker rather than parameter
    names. This keeps the boundary auditable and cannot accidentally unfreeze the
    base K/V projections, visual experts, connector, or language path.
    """
    config = model.config
    if not bool(getattr(config, "visual_expert_lora", False)):
        raise ValueError("visual_lora_only requires model.visual_lora.enabled=true")
    if bool(getattr(config, "audio_expert_lora", False)):
        raise ValueError("visual_lora_only does not support simultaneous audio LoRA")
    if bool(getattr(config, "global_lora", False)):
        raise ValueError("visual_lora_only does not support simultaneous global LoRA")

    backbone = model.model
    adapters = [
        module
        for module in backbone.modules()
        if bool(getattr(module, "_visual_lora_installed", False))
    ]
    if not adapters:
        raise ValueError("visual_lora_only found no installed image-routed LoRA adapters")

    for parameter in model.parameters():
        parameter.requires_grad = False
    intended: set[int] = set()
    for module in adapters:
        module.lora_A.requires_grad_(True)
        module.lora_B.requires_grad_(True)
        intended.update(id(parameter) for parameter in module.lora_A.parameters())
        intended.update(id(parameter) for parameter in module.lora_B.parameters())

    actual = {id(parameter) for parameter in model.parameters() if parameter.requires_grad}
    if actual != intended:
        raise ValueError(
            "visual_lora_only trainability boundary mismatch: "
            f"expected {len(intended)} tensors, found {len(actual)}"
        )

    layers = getattr(config, "visual_lora_layers", None)
    selected_layers = (
        list(range(len(backbone.layers))) if layers is None else [int(i) for i in layers]
    )
    targets = list(getattr(config, "visual_lora_targets", []))
    expected_adapters = len(selected_layers) * len(targets)
    if len(adapters) != expected_adapters:
        raise ValueError(
            "visual_lora_only adapter-count mismatch: "
            f"expected {expected_adapters} ({len(selected_layers)} layers x "
            f"{len(targets)} targets), found {len(adapters)}"
        )

    trainable = sum(
        parameter.numel() for parameter in model.parameters() if parameter.requires_grad
    )
    expected_trainable = sum(
        module.lora_A.weight.numel() + module.lora_B.weight.numel() for module in adapters
    )
    if trainable != expected_trainable:
        raise ValueError(
            f"visual_lora_only has {trainable} trainable parameters; expected {expected_trainable}"
        )
    log.info(
        "[visual-lora-only] layers=%s targets=%s adapters=%d trainable=%s; "
        "connector, ARM-C, base attention, and language path frozen",
        selected_layers,
        targets,
        len(adapters),
        format_param_count(trainable),
    )
    return log_trainable_params_detailed(model)


def apply_text_query_lora_only(model: Any):
    """Freeze the VLM and train only the all-layer text-routed query adapters."""
    config = model.config
    if not bool(getattr(config, "text_query_lora", False)):
        raise ValueError("text_query_lora_only requires model.text_query_lora.enabled=true")
    if bool(getattr(config, "visual_expert_lora", False)) or bool(
        getattr(config, "global_lora", False)
    ):
        raise ValueError("text_query_lora_only cannot be combined with another LoRA route")

    adapters = list(getattr(model.model, "_text_query_lora_modules", []))
    if len(adapters) != len(model.model.layers):
        raise ValueError(
            "text_query_lora_only requires exactly one q_proj adapter per decoder layer; "
            f"found {len(adapters)} adapters for {len(model.model.layers)} layers"
        )

    for parameter in model.parameters():
        parameter.requires_grad = False
    intended: set[int] = set()
    for module in adapters:
        module.text_lora_A.requires_grad_(True)
        module.text_lora_B.requires_grad_(True)
        intended.update(id(parameter) for parameter in module.text_lora_A.parameters())
        intended.update(id(parameter) for parameter in module.text_lora_B.parameters())

    actual = {id(parameter) for parameter in model.parameters() if parameter.requires_grad}
    if actual != intended:
        raise ValueError(
            "text_query_lora_only trainability boundary mismatch: "
            f"expected {len(intended)} tensors, found {len(actual)}"
        )
    trainable = sum(
        parameter.numel() for parameter in model.parameters() if parameter.requires_grad
    )
    log.info(
        "[text-query-lora-only] all_layers=%d rank=%d trainable=%s; image states, "
        "K/V/O, Visual FFN/norm, connector, text FFN, embeddings, and head frozen",
        len(adapters),
        int(getattr(config, "text_query_lora_rank", 8)),
        format_param_count(trainable),
    )
    return log_trainable_params_detailed(model)


def apply_cross_modal_value_adapter_only(
    model: Any,
    *,
    logit_only: bool = False,
    value_map_only: bool = False,
    correction_only: bool = False,
):
    """Freeze the VLM and train strict image-message or selector adapters."""
    if sum((logit_only, value_map_only, correction_only)) > 1:
        raise ValueError("logit_only, value_map_only, and correction_only are mutually exclusive")
    config = model.config
    if not bool(getattr(config, "cross_modal_value_adapter", False)):
        raise ValueError(
            "cross_modal_value_adapter_only requires model.cross_modal_value_adapter.enabled=true"
        )
    adapters = list(getattr(model.model, "_cross_modal_value_adapter_modules", []))
    if len(adapters) != len(model.model.layers):
        raise ValueError(
            "cross_modal_value_adapter_only requires exactly one adapter per decoder layer; "
            f"found {len(adapters)} adapters for {len(model.model.layers)} layers"
        )

    for parameter in model.parameters():
        parameter.requires_grad = False
    intended: set[int] = set()
    for attention in adapters:
        if correction_only:
            for name in ("cross_modal_correction_A", "cross_modal_correction_B"):
                module = getattr(attention, name, None)
                if module is None:
                    raise ValueError(
                        "cross_modal_correction_only requires "
                        "model.cross_modal_value_adapter.correction=true"
                    )
                module.requires_grad_(True)
                intended.update(id(parameter) for parameter in module.parameters())
        elif not logit_only:
            attention.cross_modal_value_A.requires_grad_(True)
            attention.cross_modal_value_B.requires_grad_(True)
            intended.update(
                id(parameter) for parameter in attention.cross_modal_value_A.parameters()
            )
            intended.update(
                id(parameter) for parameter in attention.cross_modal_value_B.parameters()
            )
            query = getattr(attention, "cross_modal_value_query", None)
            if query is not None:
                query.requires_grad_(True)
                intended.update(id(parameter) for parameter in query.parameters())
            gate = getattr(attention, "cross_modal_value_log_gate", None)
            if gate is not None:
                gate.requires_grad_(True)
                intended.add(id(gate))
        if not correction_only and not value_map_only:
            for name in ("cross_modal_logit_q", "cross_modal_logit_k"):
                parameter = getattr(attention, name, None)
                if parameter is not None:
                    parameter.requires_grad_(True)
                    intended.add(id(parameter))

    if logit_only and not intended:
        raise ValueError("cross_modal_logit_adapter_only requires logit_adapter=true")

    actual = {id(parameter) for parameter in model.parameters() if parameter.requires_grad}
    if actual != intended:
        raise ValueError(
            "cross-modal value adapter trainability boundary mismatch: "
            f"expected {len(intended)} tensors, found {len(actual)}"
        )
    trainable = sum(
        parameter.numel() for parameter in model.parameters() if parameter.requires_grad
    )
    log.info(
        "[cross-modal-%s-adapter-only] all_layers=%d rank=%d trainable=%s; "
        "gated=%s query_conditioned=%s logit_adapter=%s; image states, image->image and "
        "text->text attention, base Q/K/V/O, "
        "Visual FFN/norm, connector, language path, embeddings, and head frozen",
        "correction"
        if correction_only
        else "logit"
        if logit_only
        else "value-map"
        if value_map_only
        else "value",
        len(adapters),
        int(getattr(config, "cross_modal_value_adapter_rank", 8)),
        format_param_count(trainable),
        bool(getattr(config, "cross_modal_value_gate", False)),
        bool(getattr(config, "cross_modal_value_query_conditioned", False)),
        bool(getattr(config, "cross_modal_logit_adapter", False)),
    )
    return log_trainable_params_detailed(model)


def apply_edge_read_adapter_only(model: Any):
    """Freeze the VLM and train only the role-separated nonlinear K/V views."""
    config = model.config
    if not bool(getattr(config, "edge_read_adapter", False)):
        raise ValueError("edge_read_adapter_only requires model.edge_read_adapter.enabled=true")
    adapters = list(getattr(model.model, "_edge_read_adapter_modules", []))
    if len(adapters) != len(model.model.layers):
        raise ValueError(
            "edge_read_adapter_only requires exactly one reader per decoder layer; "
            f"found {len(adapters)} readers for {len(model.model.layers)} layers"
        )

    for parameter in model.parameters():
        parameter.requires_grad = False
    intended: set[int] = set()
    for attention in adapters:
        for projection in (attention.edge_read_A, attention.edge_read_B):
            projection.requires_grad_(True)
            intended.update(id(parameter) for parameter in projection.parameters())
    actual = {id(parameter) for parameter in model.parameters() if parameter.requires_grad}
    if actual != intended:
        raise ValueError(
            "edge-read trainability boundary mismatch: "
            f"expected {len(intended)} tensors, found {len(actual)}"
        )
    hidden_size = int(config.hidden_size)
    rank = int(getattr(config, "edge_read_adapter_rank", 64))
    expected = len(adapters) * (2 * hidden_size * rank + hidden_size + rank)
    trainable = sum(
        parameter.numel() for parameter in model.parameters() if parameter.requires_grad
    )
    if trainable != expected:
        raise ValueError(f"edge-read adapter has {trainable} parameters; expected {expected}")
    log.info(
        "[edge-read-adapter-only] all_layers=%d rank=%d trainable=%s; native image K/V, "
        "image states, base Q/K/V/O, connector, visual FFN/norm, text path, and head frozen",
        len(adapters),
        rank,
        format_param_count(trainable),
    )
    return log_trainable_params_detailed(model)


def apply_separate_image_reader_only(model: Any):
    """Freeze the VLM and train only the all-layer image-only reader branches."""
    if not bool(getattr(model.config, "separate_image_reader", False)):
        raise ValueError(
            "separate_image_reader_only requires model.separate_image_reader.enabled=true"
        )
    readers = list(getattr(model.model, "_separate_image_reader_modules", []))
    if len(readers) != len(model.model.layers):
        raise ValueError(
            "separate_image_reader_only requires one reader per decoder layer; "
            f"found {len(readers)} for {len(model.model.layers)} layers"
        )

    for parameter in model.parameters():
        parameter.requires_grad = False
    intended: set[int] = set()
    # Factorized readers own only part of this set: reused native K/V drops the
    # reader norm/K/V, and reused native O swaps the reader O for a head gain.
    reader_tensors = (
        "image_reader_head_gain",
        "image_reader_norm",
        "image_reader_k_proj",
        "image_reader_v_proj",
        "image_reader_k_norm",
        "image_reader_o_proj",
    )
    for attention in readers:
        owned = [getattr(attention, name) for name in reader_tensors if hasattr(attention, name)]
        if not owned:
            raise ValueError("separate image reader layer owns no trainable reader tensors")
        for item in owned:
            item.requires_grad_(True)
            parameters = [item] if isinstance(item, torch.nn.Parameter) else item.parameters()
            intended.update(id(parameter) for parameter in parameters)
    actual = {id(parameter) for parameter in model.parameters() if parameter.requires_grad}
    if actual != intended:
        raise ValueError(
            "separate image-reader trainability boundary mismatch: "
            f"expected {len(intended)} tensors, found {len(actual)}"
        )
    trainable = sum(
        parameter.numel() for parameter in model.parameters() if parameter.requires_grad
    )
    log.info(
        "[separate-image-reader-only] all_layers=%d trainable=%s; native writer, "
        "self-attention, connector, FFNs, embeddings, and head frozen",
        len(readers),
        format_param_count(trainable),
    )
    return log_trainable_params_detailed(model)


def apply_delta_tuning(model: Any):
    """End-to-end (single-run, no staging) delta tuning to defeat gradient
    starvation (see devtools/grad_probe.py + memory visual-pathway-diagnosis).

    Overrides requires_grad AFTER set_trainable_params: keeps ONLY the visual
    pathway (connector + per-layer visual experts — FFN `mlp_visual`, norm
    `norm_visual`, attention `proj_visual` — and their gates) and the shared
    self-attention trainable; FREEZES the pure-language params (text FFN
    gate/up/down, token embeddings, lm_head, all shared norms). This is the
    end-to-end equivalent of Mono-InternVL EViP's frozen-LLM concept stage: by
    freezing the text FFN the language shortcut can't update, so gradient flows to
    the visual pathway instead of starving it — without multi-stage training.
    Attention is left trainable for vision-language alignment (Mono S1.3).
    visual_aux_head, if present, stays trainable."""
    import os as _os

    # DELTA_TUNING=2: also freeze the SHARED attention (Mono-InternVL S1.1/S1.2 —
    # entire shared LLM frozen, only the visual pathway trains). v1 (=1) left
    # attention trainable, which is itself a language shortcut and failed to stop
    # starvation (measured). The visual attention expert (`proj_visual`) is part of
    # the visual pathway and stays trainable in BOTH modes (is_visual_expert_param).
    freeze_attn = _os.environ.get("DELTA_TUNING") == "2"
    trainable = frozen = 0
    for name, p in model.named_parameters():
        keep = (
            "connector" in name
            # Visual experts (FFN/norm/attention) + their gates — the visual pathway.
            or is_visual_expert_param(name)
            or "visual_aux_head" in name
            or "gen_x_head" in name
            or "gen_t_embed" in name
            or "gen_patch_embed" in name
            # BREEN port: queries / distill head are visual pathway.
            or "learnable_query" in name
            or "visual_distill_head" in name
            # nepacap F3: CapPa [MASK] token is the fresh visual-pathway param.
            or "cappa_mask_token" in name
            or (not freeze_attn and ".self_attn." in name)
        )
        p.requires_grad = keep
        if keep:
            trainable += p.numel()
        else:
            frozen += p.numel()
    log.info(
        f"[delta-tuning] trainable={format_param_count(trainable)} "
        f"frozen={format_param_count(frozen)} "
        f"(visual pathway + attention trainable; text FFN/embed/lm_head/norm frozen)"
    )
    return log_trainable_params_detailed(model)
