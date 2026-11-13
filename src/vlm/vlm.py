import copy
import functools
import json
import logging
import math
import os
import sys
from pathlib import Path
from typing import Any, cast

import hydra
import torch
from omegaconf import OmegaConf
from transformers import AutoConfig, AutoModel, AutoTokenizer, PreTrainedTokenizer, set_seed

from vlm.config.config_schema import LanguageModelConfig

from .config import (
    AppConfig,
    ModelConfig,
    TrainerConfig,
    register_configs,
    validate_dataset_config,
)
from .data import get_data_args, make_supervised_data_module
from .models import VLMProcessor, get_dynamic_vlm
from .models.image_processing_raw import RawImageProcessor
from .models.vision_distill_student import QWEN3_STAGE1_SOURCES
from .train import get_training_args, train, validate_energon_args
from .utils import conversation as conversation_lib
from .utils.checkpoint_identity import (
    ARM_C_COPY_LAYERWISE,
    ARM_C_ENCODER_CAPTION_TEACHER,
    ARM_E_ATTN_COPY,
    SIGLIP2_CAPTION_TEACHER,
    ApprovedCheckpoint,
    checkpoint_identity_error,
)
from .utils.precision import resolve_precision

log: logging.Logger = logging.getLogger(name=__name__)
CONFIG_PATH: Path = Path(__file__).resolve().parent / "config"


def _cross_modal_prefix_skip_ids(version: str, tokenizer: Any) -> list[int] | None:
    """Chat-delimiter token ids the conversation preprocessor unmasks into the
    labels. The xmodal prefix detector must skip them, else the leading delimiter
    at position 0 makes the first "supervised" label position 0 and collapses the
    prefix to empty (xmodal_mask._prefix). Both the Qwen ChatML template
    (<|im_start|>/<|im_end|>/newline) and the llama3 template
    (<|begin_of_text|>/<|start_header_id|>/<|end_header_id|>/<|eot_id|>/\\n\\n)
    blanket-unmask their delimiters everywhere; gemma and the rest supervise
    answer tokens only, so return None there (prefix-from-labels is already
    correct). Key off the ACTIVE conversation template (resolved the same way the
    preprocess dispatch does in train.py) so the skip set always matches the
    preprocessor, not the raw version string. Drops unk/negative/non-int ids and
    collapses an empty result to None."""
    template = conversation_lib.conv_templates.get(version)
    template_version = template.version if template is not None else None
    unk = tokenizer.unk_token_id
    cand: list[int] = []
    if template_version == "qwen":
        cand = [
            tokenizer.convert_tokens_to_ids("<|im_start|>"),
            tokenizer.convert_tokens_to_ids("<|im_end|>"),
            *tokenizer.encode("\n", add_special_tokens=False),
        ]
    elif template_version == "llama_v3":
        cand = [
            tokenizer.convert_tokens_to_ids("<|begin_of_text|>"),
            tokenizer.convert_tokens_to_ids("<|start_header_id|>"),
            tokenizer.convert_tokens_to_ids("<|end_header_id|>"),
            tokenizer.convert_tokens_to_ids("<|eot_id|>"),
            *tokenizer.encode("\n\n", add_special_tokens=False),
        ]
    return [int(t) for t in cand if isinstance(t, int) and t >= 0 and t != unk] or None


def add_special_tokens(tokenizer: PreTrainedTokenizer, config: LanguageModelConfig) -> None:
    """Adds special tokens to the tokenizer if they don't exist."""
    # Create a mapping of tokens to their attribute names

    token_mapping = []
    if config.use_image_patch_token:
        token_mapping.append(config.image_patch_token)
    if config.use_start_end_tokens:
        token_mapping.append(config.image_start_token)
        token_mapping.append(config.image_end_token)

    # Identify which tokens need to be added
    tokens_to_add: list[str] = []
    for token in token_mapping:
        if token is None:
            continue
        if tokenizer.convert_tokens_to_ids(token) == tokenizer.unk_token_id:
            tokens_to_add.append(token)
            log.info(f"Token '{token}' does not exist in tokenizer, will be added")
        else:
            token_id = tokenizer.convert_tokens_to_ids(token)
            log.info(f"Token '{token}' exists in tokenizer, ID: {token_id}")

    # Add all new tokens at once if any
    log.info(f"Tokens to add: {tokens_to_add}")
    if tokens_to_add:
        log.info(f"Adding tokens: {tokens_to_add}")
        tokenizer.add_tokens(tokens_to_add, special_tokens=True)


def _resize_token_embeddings(model: Any, tokenizer: PreTrainedTokenizer) -> None:
    """Grow both the input embeddings and the outer causal LM output head."""
    target_size = len(tokenizer)
    if int(model.config.vocab_size) >= target_size:
        return
    model.resize_token_embeddings(target_size)
    input_size = int(model.get_input_embeddings().num_embeddings)
    output_size = int(model.get_output_embeddings().out_features)
    if input_size != target_size or output_size != target_size:
        raise RuntimeError(
            "token resize did not update both causal-LM vocabulary boundaries: "
            f"target={target_size}, input={input_size}, output={output_size}"
        )


def attach_audio_feature_extractor(processor: VLMProcessor, audio_config: Any) -> None:
    """Attach (or null out) the audio feature extractor on the processor.

    The extractor is fully derivable from the model's audio_config (it is just
    "chunk 16kHz waveform into samples_per_token frames"), so it is rebuilt
    here on every load instead of being persisted with the processor — this
    also keeps it out of ProcessorMixin's attribute machinery. We reuse
    transformers' Gemma4UnifiedAudioFeatureExtractor verbatim (zero code:
    feature_size == audio_samples_per_token frames + bool validity mask).
    Accepts either the yaml dict (fresh build) or the AudioConfig object from a
    checkpoint's model config (reload path).
    """

    def get(key: str, default: Any) -> Any:
        if isinstance(audio_config, dict):
            return audio_config.get(key, default)
        return getattr(audio_config, key, default)

    samples_per_token, sampling_rate = 640, 16000
    enabled = False
    if audio_config is not None:
        enabled = bool(get("enabled", False))
        samples_per_token = int(get("samples_per_token", samples_per_token))
        sampling_rate = int(get("sampling_rate", sampling_rate))
    if not enabled:
        processor.feature_extractor = None
        return
    from transformers.models.gemma4_unified.feature_extraction_gemma4_unified import (
        Gemma4UnifiedAudioFeatureExtractor,
    )

    processor.feature_extractor = Gemma4UnifiedAudioFeatureExtractor(
        feature_size=samples_per_token,
        sampling_rate=sampling_rate,
        padding_value=0.0,
        audio_samples_per_token=samples_per_token,
    )


def attach_distill_teacher(model: Any) -> None:
    """Build and attach the frozen distillation teacher (spec 2026-06-21).

    Stored list-wrapped (`model._distill_teacher = [teacher]`) so it is NOT a
    registered submodule: invisible to .parameters()/optimizer/state_dict — it
    must never be trained (set_trainable would otherwise sweep it into the
    language_model group) nor bloat checkpoints. Covers both the fresh-build and
    from_pretrained reload paths; the projection head itself is built by the
    causal __init__ from the (serialized) config fields. No-op when disabled.
    """
    distill_on = bool(getattr(model.config, "visual_distill", False))
    behavior_on = bool(getattr(model.config, "behavior_distill", False))
    aux_clip_on = (
        str(getattr(model.config, "visual_aux_objective", "none")) in ("next_nce", "nextlat")
        and str(getattr(model.config, "visual_aux_observation", "native")) == "clip"
    )
    if not distill_on and not aux_clip_on and not behavior_on:
        return
    if distill_on and getattr(model, "visual_distill_head", None) is None:
        raise ValueError(
            "model.visual_distill.enabled is set but the loaded checkpoint has no "
            "visual_distill_head — retrofit from a non-distill checkpoint is not "
            "supported; train from scratch or load a checkpoint trained with it"
        )
    from .models.visual_distill import VisualDistillTeacher

    kind = (
        str(getattr(model.config, "visual_distill_teacher_kind", "clip")) if distill_on else "clip"
    )
    if behavior_on and not distill_on:
        kind = str(getattr(model.config, "behavior_distill_teacher_kind", "clip"))
    name = str(
        getattr(model.config, "visual_distill_teacher_name", "openai/clip-vit-base-patch16")
        if distill_on
        else getattr(model.config, "visual_aux_teacher_name", "openai/clip-vit-base-patch16")
    )
    out_size = int(
        getattr(model.config, "visual_distill_teacher_out_size", 224)
        if distill_on
        else getattr(model.config, "visual_aux_teacher_out_size", 224)
    )
    if behavior_on and not distill_on:
        name = str(model.config.behavior_distill_teacher_name)
        out_size = int(model.config.behavior_distill_teacher_out_size)
    distill_method = str(getattr(model.config, "visual_distill_method", ""))
    if distill_on and distill_method == "siglip2_final":
        vc = model.config.vision_config
        vc = vc if isinstance(vc, dict) else vc.to_dict()
        if (
            kind != "siglip2"
            or vc.get("patch_size") != 16
            or vc.get("pooling_kernel_size") != 1
            or vc.get("fixed_grid_size") is not None
            or vc.get("pad_to_square", False)
            or vc.get("crop_to_square", False)
            or vc.get("image_mean") is not None
            or vc.get("image_std") is not None
            or (
                model.visual_distill_head.layers
                and not bool(getattr(model.config, "visual_distill_native_stage1_recipe", False))
            )
        ):
            raise ValueError("siglip2_final requires final-only rescale-only NaFlex patch16/pool1")
    teacher = VisualDistillTeacher(
        kind=kind,
        name=name,
        out_size=out_size,
        interface_checkpoint=(
            getattr(model.config, "visual_distill_interface_checkpoint", None)
            if distill_on and distill_method != "preinterface"
            else getattr(model.config, "behavior_distill_interface_checkpoint", None)
            if behavior_on
            else None
        ),
        output_layer=int(
            getattr(model.config, "behavior_distill_teacher_output_layer", -2)
            if behavior_on and not distill_on
            else getattr(model.config, "visual_distill_teacher_output_layer", -1)
        ),
        revision=getattr(model.config, "visual_distill_teacher_revision", None)
        if distill_on
        else None,
    )
    want_dim = int(
        getattr(model.config, "visual_distill_teacher_dim", 0)
        if distill_on
        else getattr(model.config, "visual_aux_observation_dim", 0)
    )
    if want_dim and teacher.feature_dim != want_dim:
        raise ValueError(
            f"distill teacher feature_dim {teacher.feature_dim} != head output width "
            f"{want_dim} on config — teacher changed since the head was built"
        )
    model._distill_teacher = [teacher]
    log.info(
        f"Attached frozen distill teacher: {teacher.kind}:{teacher.name} "
        f"(feature_dim={teacher.feature_dim}, off the module tree)"
    )


def attach_continued_distill_teacher(model: Any, compute_dtype: torch.dtype) -> None:
    """Attach the immutable SigLIP2 teacher from the transplanted Stage-1 run.

    The teacher runs in the model's load dtype. It used to follow the frozen
    retention head, which shared that dtype until the head was kept in fp32.
    """
    if not bool(getattr(model.config, "vision_distill_continue", False)):
        return
    if getattr(model, "continued_distill_projection", None) is None:
        raise ValueError("continued distillation is enabled but its Stage-1 readout is absent")
    from .models.visual_distill import VisualDistillTeacher

    teacher = VisualDistillTeacher(
        kind=str(model.config.vision_distill_continue_teacher_kind),
        name=str(model.config.vision_distill_continue_teacher_name),
        output_layer=int(model.config.vision_distill_continue_teacher_output_layer),
        revision=str(model.config.vision_distill_continue_teacher_revision),
    )
    expected_dim = int(model.config.vision_distill_continue_teacher_dim)
    if teacher.feature_dim != expected_dim:
        raise ValueError(
            f"continued-distillation teacher width changed: {teacher.feature_dim} != {expected_dim}"
        )
    teacher.compute_dtype = compute_dtype
    model._continued_distill_teacher = [teacher]
    log.info(
        "Attached frozen continued-distillation teacher: %s:%s@%s "
        "(feature_dim=%d, off the module tree)",
        teacher.kind,
        teacher.name,
        model.config.vision_distill_continue_teacher_revision,
        teacher.feature_dim,
    )


def attach_reverse_native_teacher(model: Any) -> None:
    """Attach the frozen Stage-1 native-L28 target model for alternating steps."""
    if not bool(getattr(model.config, "reverse_native_alignment", False)):
        return
    checkpoint = getattr(model.config, "reverse_native_teacher_checkpoint", None)
    if not checkpoint:
        raise ValueError("reverse-native alignment requires a Stage-1 teacher checkpoint")
    from .models.vision_distill_student import ArmCVisionEncoder

    teacher = ArmCVisionEncoder.from_stage1_checkpoint(str(checkpoint))
    if int(teacher.student.config.hidden_size) != int(model.config.hidden_size):
        raise ValueError(
            "reverse-native teacher/student hidden sizes differ: "
            f"{teacher.student.config.hidden_size} != {model.config.hidden_size}"
        )
    for parameter in teacher.parameters():
        parameter.requires_grad_(False)
    teacher.eval()
    model._reverse_native_teacher = [teacher]
    log.info(
        "Attached frozen Stage-1 native teacher: %s (depth=%d, off the module tree)",
        checkpoint,
        len(teacher.student.model.layers),
    )


def attach_visual_effect_teacher(model: Any, processor: Any) -> None:
    """Attach the successful encoder VLM used only for visual-effect targets."""
    if not bool(getattr(model.config, "visual_effect_distill", False)):
        return
    checkpoint = getattr(model.config, "visual_effect_teacher_checkpoint", None)
    if not checkpoint:
        raise ValueError("visual-effect distillation requires a teacher checkpoint")

    from .inference.eval import load_model as load_inference_model

    model_dtype = next(model.parameters()).dtype
    teacher, teacher_processor, _ = load_inference_model(
        str(checkpoint),
        bf16=model_dtype == torch.bfloat16,
        fp16=model_dtype == torch.float16,
        attn_implementation="sdpa",
        device="cpu",
    )
    student_vocab = processor.tokenizer.get_vocab()
    teacher_vocab = teacher_processor.tokenizer.get_vocab()
    if student_vocab != teacher_vocab:
        raise ValueError(
            "visual-effect teacher/student tokenizers differ; vocabulary-coordinate "
            "effects require identical token IDs"
        )
    if int(teacher.lm_head.out_features) != int(model.lm_head.out_features):
        raise ValueError(
            "visual-effect teacher/student vocabulary heads differ: "
            f"{teacher.lm_head.out_features} != {model.lm_head.out_features}"
        )
    if str(getattr(teacher.config, "conversation_version", "")) != "plain":
        raise ValueError("visual-effect teacher must use the same plain-caption protocol")
    if getattr(teacher.model, "vision_model", None) is None:
        raise ValueError("visual-effect teacher must be an encoder-backed positive reference")
    for parameter in teacher.parameters():
        parameter.requires_grad_(False)
    teacher.eval()
    # The list wrapper keeps the teacher outside the inference module tree,
    # optimizer, DDP wrapper, and student checkpoint.
    model._visual_effect_teacher = [teacher]
    log.info(
        "Attached frozen visual-effect teacher: %s (encoder-backed, off the module tree)",
        checkpoint,
    )


def attach_final_token_teacher(model: Any, processor: Any) -> None:
    """Attach the frozen external SigLIP2 caption teacher outside the model tree."""
    if not bool(getattr(model.config, "final_token_distill", False)):
        return
    from .inference.eval import load_model as load_inference_model

    config = model.config
    weight = float(config.final_token_distill_weight)
    if not config.final_token_teacher_checkpoint or not math.isfinite(weight) or weight <= 0:
        raise ValueError("final-token KD requires a teacher and positive finite weight")
    if config.final_token_loss_chunk_size <= 0 or config.loss_chunk_size <= 0:
        raise ValueError("final-token KD requires positive KL and CE chunk sizes")
    if getattr(model.model, "vision_model", None) is not None:
        raise ValueError("final-token KD student must be native")
    if getattr(config, "conversation_version", None) != "plain":
        raise ValueError("final-token KD requires plain captions")
    if getattr(config, "caption_token_dropout_enabled", False) or getattr(
        config, "cappa_parallel_fraction", 0
    ):
        raise ValueError("final-token KD requires identical uncorrupted caption prefixes")
    for field in ("visual_effect_distill", "visual_credit_ce", "behavior_distill"):
        if getattr(config, field, False):
            raise ValueError(f"final-token KD cannot be combined with {field}")
    dtype = next(model.parameters()).dtype
    teacher, teacher_processor, _ = load_inference_model(
        config.final_token_teacher_checkpoint,
        bf16=dtype == torch.bfloat16,
        fp16=dtype == torch.float16,
        attn_implementation="sdpa",
        device="cpu",
    )
    if processor.tokenizer.get_vocab() != teacher_processor.tokenizer.get_vocab():
        raise ValueError("final-token teacher/student token IDs differ")
    if model.lm_head.out_features != teacher.lm_head.out_features:
        raise ValueError("final-token teacher/student vocabulary heads differ")
    for field in ("conversation_version", "ignore_index"):
        if getattr(config, field, None) != getattr(teacher.config, field, None):
            raise ValueError(f"final-token teacher/student {field} differs")
    if getattr(teacher.model, "vision_model", None) is None:
        raise ValueError("final-token teacher must have an external encoder")
    if (
        getattr(teacher.config.vision_config, "hf_name", None)
        != "google/siglip2-so400m-patch16-naflex"
    ):
        raise ValueError("final-token KD expects the SigLIP2 NaFlex external teacher")
    teacher.requires_grad_(False)
    teacher.eval()
    model._final_token_teacher = [teacher]
    log.info("Attached frozen final-token teacher: %s", config.final_token_teacher_checkpoint)


def attach_visual_credit_teacher(model: Any, processor: Any) -> None:
    """Attach the frozen encoder VLM that supplies gold-token visual credit."""
    if not bool(getattr(model.config, "visual_credit_ce", False)):
        return
    checkpoint = getattr(model.config, "visual_credit_teacher_checkpoint", None)
    if not checkpoint:
        raise ValueError("visual-credit CE requires a teacher checkpoint")

    from .inference.eval import load_model as load_inference_model

    model_dtype = next(model.parameters()).dtype
    teacher, teacher_processor, _ = load_inference_model(
        str(checkpoint),
        bf16=model_dtype == torch.bfloat16,
        fp16=model_dtype == torch.float16,
        attn_implementation="sdpa",
        device="cpu",
    )
    if processor.tokenizer.get_vocab() != teacher_processor.tokenizer.get_vocab():
        raise ValueError(
            "visual-credit teacher/student tokenizers differ; gold-token credit "
            "requires identical token IDs"
        )
    if int(teacher.lm_head.out_features) != int(model.lm_head.out_features):
        raise ValueError(
            "visual-credit teacher/student vocabulary heads differ: "
            f"{teacher.lm_head.out_features} != {model.lm_head.out_features}"
        )
    if str(getattr(teacher.config, "conversation_version", "")) != "plain":
        raise ValueError("visual-credit teacher must be a plain-caption checkpoint")
    if getattr(teacher.model, "vision_model", None) is None:
        raise ValueError("visual-credit teacher must be encoder-backed")
    for parameter in teacher.parameters():
        parameter.requires_grad_(False)
    teacher.eval()
    model._visual_credit_teacher = [teacher]
    log.info(
        "Attached frozen visual-credit teacher: %s (encoder-backed, off the module tree)",
        checkpoint,
    )


def attach_language_anchor_teacher(model: Any) -> None:
    """Attach the frozen Qwen residual-space teacher used only during training."""
    if not bool(getattr(model.config, "language_anchor", False)):
        return
    name = str(model.config.language_anchor_teacher_name)
    teacher = AutoModel.from_pretrained(
        name,
        dtype=model.dtype,
        attn_implementation="sdpa",
        low_cpu_mem_usage=True,
    )
    if int(teacher.config.hidden_size) != int(model.config.hidden_size):
        raise ValueError(
            "language-anchor teacher/student hidden sizes differ: "
            f"{teacher.config.hidden_size} != {model.config.hidden_size}; direct residual "
            "alignment requires a shared width"
        )
    for parameter in teacher.parameters():
        parameter.requires_grad_(False)
    teacher.eval()
    # Keep it outside the module tree: no optimizer entry, DDP wrapping, or
    # checkpoint bytes. It is moved to the active device lazily by the loss.
    model._language_anchor_teacher = [teacher]
    log.info(
        "Attached frozen language-anchor teacher: %s (depth=%d, off the module tree)",
        name,
        int(teacher.config.num_hidden_layers),
    )


def attach_kv_interface_teacher(model: Any) -> None:
    """Attach a frozen captioning VLM solely for training-time image K/V targets.

    The list wrapper deliberately keeps the teacher outside the module tree, so
    it is absent from the optimizer, DDP wrapping, and student checkpoints.
    """
    if not bool(getattr(model.config, "kv_interface_distill", False)):
        return
    checkpoint = getattr(model.config, "kv_interface_teacher_checkpoint", None)
    if not checkpoint:
        raise ValueError("K/V interface distillation requires a teacher checkpoint")

    from .inference.eval import load_model as load_inference_model

    teacher, _, _ = load_inference_model(
        str(checkpoint),
        bf16=model.dtype == torch.bfloat16,
        fp16=model.dtype == torch.float16,
        attn_implementation="sdpa",
        device="cpu",
    )
    if len(teacher.model.layers) != len(model.model.layers):
        raise ValueError(
            "K/V interface teacher/student decoder depths differ: "
            f"{len(teacher.model.layers)} != {len(model.model.layers)}"
        )
    for parameter in teacher.parameters():
        parameter.requires_grad_(False)
    teacher.eval()
    model._kv_interface_teacher = [teacher]
    log.info(
        "Attached frozen K/V interface teacher: %s (off the module tree)",
        checkpoint,
    )


def attach_attention_routing_teacher(model: Any) -> None:
    """Attach the frozen caption VLM that supplies all-layer routing targets."""
    if not bool(getattr(model.config, "attention_routing_distill", False)):
        return
    checkpoint = getattr(model.config, "attention_routing_teacher_checkpoint", None)
    if not checkpoint:
        raise ValueError("attention routing distillation requires a teacher checkpoint")

    from .inference.eval import load_model as load_inference_model

    teacher, _, _ = load_inference_model(
        str(checkpoint),
        bf16=model.dtype == torch.bfloat16,
        fp16=model.dtype == torch.float16,
        attn_implementation="sdpa",
        device="cpu",
    )
    if int(teacher.config.hidden_size) != int(model.config.hidden_size):
        raise ValueError(
            "attention-interface teacher/student hidden sizes differ: "
            f"{teacher.config.hidden_size} != {model.config.hidden_size}; direct message "
            "matching requires a shared residual basis"
        )
    for parameter in teacher.parameters():
        parameter.requires_grad_(False)
    teacher.eval()
    model._attention_routing_teacher = [teacher]
    log.info(
        "Attached frozen all-layer attention-routing teacher: %s "
        "(student_depth=%d, teacher_depth=%d, off the module tree)",
        checkpoint,
        len(model.model.layers),
        len(teacher.model.layers),
    )


def attach_attention_routing_null_reference(model: Any) -> None:
    """Attach the frozen initial ARM-C model used to preserve gray messages."""
    weight = float(
        getattr(model.config, "attention_routing_message_null_reference_weight", 0.0) or 0.0
    )
    if weight <= 0.0:
        return
    checkpoint = getattr(
        model.config,
        "attention_routing_message_null_reference_checkpoint",
        None,
    )
    if checkpoint:
        from .inference.eval import load_model as load_inference_model

        reference, _, _ = load_inference_model(
            str(checkpoint),
            bf16=model.dtype == torch.bfloat16,
            fp16=model.dtype == torch.float16,
            attn_implementation="sdpa",
            device="cpu",
        )
    else:
        # Capture the exact post-transplant, pre-optimization student. Keeping
        # this off the module tree avoids checkpoint/inference parameters while
        # making the Stage-1b gray/common condition exact at step zero.
        reference = copy.deepcopy(model)
    if int(reference.config.hidden_size) != int(model.config.hidden_size) or len(
        reference.model.layers
    ) != len(model.model.layers):
        raise ValueError(
            "null-message reference must have the same hidden size and decoder depth as student"
        )
    for parameter in reference.parameters():
        parameter.requires_grad_(False)
    reference.eval()
    model._attention_routing_null_reference = [reference]
    log.info(
        "Attached frozen ARM-C null-message reference: %s (off the module tree)",
        checkpoint or "initial student snapshot",
    )


def init_patch_stem_from_encoder(model: Any, model_cfg: ModelConfig) -> None:
    """Transplant a pretrained ViT conv patch-embed into the connector's warm
    tokenizer stem (spec 2026-06-22). Fresh-build only — the conv is a registered
    submodule that trains and serializes normally, so reloads carry the trained
    stem and must NOT be re-transplanted. No-op unless connector.patch_stem is set.

    The stem stays encoder-free: it is a per-16px-sub-patch linear (Conv2d with
    kernel==stride) applied independently to each raw model-patch, with no
    attention across sub-patches or the image — it only seeds the from-scratch
    tokenizer with pretrained low-level visual features instead of random init.
    """
    kind = str(getattr(model_cfg.connector, "patch_stem", None) or "") or None
    if not kind:
        return
    embedder = getattr(getattr(model.model, "connector", None), "projection_layer", None)
    stem = getattr(embedder, "patch_stem", None)
    if stem is None:
        raise ValueError(
            "connector.patch_stem is set but the connector has no patch_stem conv — "
            "the warm tokenizer is only built by RawPatchConnector (encoder-free)."
        )
    name = str(getattr(model_cfg.connector, "patch_stem_name", "google/siglip-base-patch16-224"))
    # Rescale-only inputs are assumed by the stem's [-1,1] renorm; a non-default
    # image_mean/std would feed the transplanted conv a distribution it never saw.
    if (
        model_cfg.visual_encoder.image_mean is not None
        or model_cfg.visual_encoder.image_std is not None
    ):
        raise ValueError(
            "connector.patch_stem assumes rescale-only patches ([0,1] -> [-1,1] "
            "renorm inside the stem); set visual_encoder.image_mean/std to null."
        )
    if kind == "siglip":
        from transformers import SiglipVisionModel

        vit = SiglipVisionModel.from_pretrained(name)
    elif kind == "clip":
        from transformers import CLIPVisionModel

        vit = CLIPVisionModel.from_pretrained(name)
    else:
        raise ValueError(f"connector.patch_stem must be 'siglip'|'clip'|null, got {kind!r}")
    # The conv patch-embed is the single Conv2d in either vision model; locate it
    # by type so the transplant is robust to module-path differences across
    # transformers versions (e.g. the .vision_model wrapper was flattened in 5.x).
    convs = [m for m in vit.modules() if isinstance(m, torch.nn.Conv2d)]
    if len(convs) != 1:
        raise ValueError(
            f"expected exactly one Conv2d patch-embed in {kind} {name}, found {len(convs)}"
        )
    src = convs[0]
    if tuple(src.weight.shape) != tuple(stem.weight.shape):
        raise ValueError(
            f"patch_stem conv shape mismatch: teacher {tuple(src.weight.shape)} vs "
            f"stem {tuple(stem.weight.shape)} — teacher hidden/patch must match the "
            f"model patch geometry (out_ch == patch_dim/subgrid^2, kernel == "
            f"patch_stem_kernel)."
        )
    with torch.no_grad():
        stem.weight.copy_(src.weight.to(stem.weight.dtype))
        if stem.bias is not None:
            if src.bias is not None:
                stem.bias.copy_(src.bias.to(stem.bias.dtype))
            else:  # CLIP conv has no bias; leave the stem's at zero-init
                stem.bias.zero_()
        # Set the input-normalization stats to the ones the teacher conv was
        # trained with, so its pretrained features are evaluated on-distribution.
        # SigLIP uses ImageNet-standard 0.5/0.5 (== the embedder's default);
        # CLIP uses the OpenAI stats. Buffers live on the embedder (stem_mean/std).
        if kind == "clip":
            from transformers.image_utils import OPENAI_CLIP_MEAN, OPENAI_CLIP_STD

            dev = embedder.stem_mean.device
            embedder.stem_mean.copy_(torch.tensor(OPENAI_CLIP_MEAN, device=dev).view(1, 3, 1, 1))
            embedder.stem_std.copy_(torch.tensor(OPENAI_CLIP_STD, device=dev).view(1, 3, 1, 1))
        if int(getattr(embedder, "pre_context_depth", 0)) > 0:
            if kind != "clip":
                raise ValueError("pre_context currently requires a CLIP patch-stem transplant")
            vision = getattr(vit, "vision_model", vit)
            source_embeddings = vision.embeddings
            expected_positions = embedder.pre_context_position.weight.shape
            if tuple(source_embeddings.position_embedding.weight.shape) != tuple(
                expected_positions
            ):
                raise ValueError(
                    "pre_context CLIP position contract mismatch: "
                    f"teacher={tuple(source_embeddings.position_embedding.weight.shape)} "
                    f"native={tuple(expected_positions)}"
                )
            embedder.pre_context_class.copy_(
                source_embeddings.class_embedding.to(embedder.pre_context_class.dtype)
            )
            embedder.pre_context_position.weight.copy_(
                source_embeddings.position_embedding.weight.to(
                    embedder.pre_context_position.weight.dtype
                )
            )
            embedder.pre_context_norm.load_state_dict(vision.pre_layrnorm.state_dict())
            if bool(getattr(embedder, "pre_context_clip_init", False)):
                if len(embedder.pre_context.layers) > len(vision.encoder.layers):
                    raise ValueError("pre_context requests more CLIP blocks than the source tower")
                average_layers = int(
                    getattr(model_cfg.connector, "pre_context_clip_average_layers", 0) or 0
                )
                source_indices = getattr(model_cfg.connector, "pre_context_clip_layers", None)
                if average_layers:
                    if source_indices is not None or not (
                        len(embedder.pre_context.layers)
                        <= average_layers
                        <= len(vision.encoder.layers)
                    ):
                        raise ValueError(
                            "pre_context_clip_average_layers must be between retained and "
                            "source depth and cannot be combined with pre_context_clip_layers"
                        )
                    for offset, target in enumerate(embedder.pre_context.layers):
                        sources = vision.encoder.layers[
                            offset : average_layers : len(embedder.pre_context.layers)
                        ]
                        states = [source.state_dict() for source in sources]
                        target.load_state_dict(
                            {
                                key: torch.stack([state[key] for state in states]).mean(dim=0)
                                for key in states[0]
                            }
                        )
                else:
                    if source_indices is None:
                        source_indices = list(range(len(embedder.pre_context.layers)))
                    source_indices = [int(index) for index in source_indices]
                    if len(source_indices) != len(embedder.pre_context.layers) or any(
                        index < 0 or index >= len(vision.encoder.layers) for index in source_indices
                    ):
                        raise ValueError(
                            "pre_context_clip_layers must contain one valid source index per block"
                        )
                    for target, source in zip(
                        embedder.pre_context.layers,
                        (vision.encoder.layers[index] for index in source_indices),
                        strict=True,
                    ):
                        target.load_state_dict(source.state_dict())
            checkpoint = getattr(model_cfg.connector, "pre_context_interface_checkpoint", None)
            if checkpoint is None:
                raise ValueError("pre_context requires connector.pre_context_interface_checkpoint")
            from safetensors import safe_open

            weights = Path(str(checkpoint)) / "model.safetensors"
            prefix = "model.connector.projection_layer."
            with safe_open(weights, framework="pt", device="cpu") as handle:
                state = {
                    key.removeprefix(prefix): handle.get_tensor(key)
                    for key in handle.keys()
                    if key.startswith(prefix)
                }
            expected = {"0.weight", "0.bias", "2.weight", "2.bias"}
            if set(state) != expected:
                raise ValueError(f"pre_context interface connector keys mismatch: {sorted(state)}")
            embedder.projection.load_state_dict(state)
    if bool(getattr(model_cfg.connector, "patch_stem_freeze", False)):
        stem.weight.requires_grad_(False)
        if stem.bias is not None:
            stem.bias.requires_grad_(False)
        # Robust freeze (set_trainable / delta-tuning re-enable connector grads
        # after this): the embedder also detaches the conv weight in forward.
        embedder._stem_frozen.fill_(True)
    log.info(
        f"Transplanted {kind} conv patch-embed ({name}) into connector warm "
        f"tokenizer stem {tuple(stem.weight.shape)}"
        + (" [FROZEN]" if bool(getattr(model_cfg.connector, "patch_stem_freeze", False)) else "")
    )


def _init_fresh_visual_lora(model: Any) -> None:
    """Initialize caption-added LoRA without erasing transplanted Stage-1 adapters."""
    transplanted_arm = str(getattr(model.config, "vision_distill_transplant_arm", "")).upper()
    if bool(getattr(model.config, "vision_distill_transplant_applied", False)) and (
        transplanted_arm in {"LORA", "C_COPY_LORA"}
    ):
        log.info(
            "Preserved Stage-1 %s visual LoRA adapters; skipping fresh LoRA initialization.",
            transplanted_arm,
        )
        return

    from .models.modeling_vlm import init_visual_lora

    init_visual_lora(model.model)


def require_generation_modules(model: Any, requested: bool) -> None:
    """Load-time guard (spec 2026-06-20): enabling generation training on a
    reloaded understanding-only checkpoint (which carries no gen_x_head /
    gen_t_embed) would route any target_patches batch into forward_generation
    and call those None modules. Fail loud here instead, mirroring the
    visual-aux retrofit guard."""
    if requested and getattr(model, "gen_x_head", None) is None:
        raise ValueError(
            "model.generation.enabled is set but the loaded checkpoint has no "
            "generation modules (gen_x_head/gen_t_embed) — enabling generation "
            "on an understanding-only checkpoint is not supported; train from "
            "scratch with generation enabled or load a generation checkpoint"
        )


def validate_visual_aux_reload(model_cfg: ModelConfig, loaded_config: Any) -> None:
    """Fail loud when a run config and checkpoint describe different aux arms."""
    requested = model_cfg.visual_aux
    objective = str(requested.objective)
    loaded_objective = str(getattr(loaded_config, "visual_aux_objective", "none"))
    mismatches: list[str] = []
    if objective != loaded_objective:
        mismatches.append(f"objective requested={objective!r} checkpoint={loaded_objective!r}")
    if objective != "none" and objective == loaded_objective:
        structural = {
            "head_depth": (
                int(requested.head_depth),
                int(getattr(loaded_config, "visual_aux_head_depth", 2)),
            ),
            "head_hidden": (
                int(requested.head_hidden),
                int(getattr(loaded_config, "visual_aux_head_hidden", 2048)),
            ),
        }
        if objective in ("next_nce", "nextlat"):
            structural["observation"] = (
                str(requested.observation),
                str(getattr(loaded_config, "visual_aux_observation", "native")),
            )
        if objective == "nextlat":
            structural["nextlat_delta"] = (
                bool(requested.nextlat_delta),
                bool(getattr(loaded_config, "visual_aux_nextlat_delta", False)),
            )
            structural["nextlat_stop_current"] = (
                bool(requested.nextlat_stop_current),
                bool(getattr(loaded_config, "visual_aux_nextlat_stop_current", False)),
            )
        for name, (want, got) in structural.items():
            if want != got:
                mismatches.append(f"{name} requested={want!r} checkpoint={got!r}")
        if objective in ("next_nce", "read_nce"):
            want_temp = float(requested.temperature)
            got_temp = float(getattr(loaded_config, "visual_aux_temperature", 0.07))
            if want_temp != got_temp:
                mismatches.append(f"temperature requested={want_temp!r} checkpoint={got_temp!r}")
        if objective in ("next_nce", "nextlat") and str(requested.observation) == "clip":
            for name, want, got in (
                (
                    "teacher_name",
                    str(requested.teacher_name),
                    str(getattr(loaded_config, "visual_aux_teacher_name", "")),
                ),
                (
                    "teacher_out_size",
                    int(requested.teacher_out_size),
                    int(getattr(loaded_config, "visual_aux_teacher_out_size", 0)),
                ),
            ):
                if want != got:
                    mismatches.append(f"{name} requested={want!r} checkpoint={got!r}")
    if mismatches:
        raise ValueError(
            "visual-aux checkpoint/run-config mismatch; refusing to change campaign arm: "
            + "; ".join(mismatches)
        )


# Source-routing fields that change which modules exist or how attention is
# wired; init values and LR multipliers are excluded (inert on reload).
_SOURCE_ROUTING_STRUCTURE: tuple[tuple[str, str, Any], ...] = (
    ("mode", "source_routed_attention_mode", "none"),
    ("top_k", "source_router_top_k", 4),
    ("conditional_query_gate", "source_conditional_query_gate", False),
    ("conditional_preserve_image_mass", "source_conditional_preserve_image_mass", False),
    ("conditional_separate_sources", "source_conditional_separate_sources", False),
    ("conditional_joint_mass", "source_conditional_joint_mass", False),
    ("conditional_text_kv_image_read", "source_conditional_text_kv_image_read", False),
    ("conditional_cross_layer_source", "source_conditional_cross_layer_source", 0),
    ("conditional_precomputed_source", "source_conditional_precomputed_source", "none"),
    ("conditional_shared_reader_o", "source_conditional_shared_reader_o", False),
    ("conditional_reuse_text_o", "source_conditional_reuse_text_o", False),
    ("conditional_content_only_image_read", "source_conditional_content_only_image_read", False),
    ("conditional_reuse_visual_o", "source_conditional_reuse_visual_o", False),
    ("conditional_reuse_visual_q", "source_conditional_reuse_visual_q", False),
    ("conditional_image_q_rank", "source_conditional_image_q_rank", 0),
    ("conditional_image_q_full", "source_conditional_image_q_full", False),
    ("conditional_image_temperature", "source_conditional_image_temperature", False),
)


def _source_routing_structure_mismatch(requested: Any, loaded_config: Any) -> dict[str, Any]:
    """Requested-vs-checkpoint differences in source-routed attention structure.

    A reload rebuilds from the checkpoint config, so a requested reader the
    checkpoint lacks would otherwise silently not exist (and vice versa).
    """
    requested_mode = str(getattr(requested, "mode", None) or "none")
    loaded_mode = str(getattr(loaded_config, "source_routed_attention_mode", None) or "none")
    if requested_mode == "none" and loaded_mode == "none":
        return {}
    mismatches = {}
    for field, attr, default in _SOURCE_ROUTING_STRUCTURE:
        want = getattr(requested, field, default)
        have = getattr(loaded_config, attr, default)
        if field == "mode":
            want, have = requested_mode, loaded_mode
        if want != have:
            mismatches[field] = {"requested": want, "checkpoint": have}
    return mismatches


def _separate_reader_projection_reuse(config: Any) -> tuple[bool, bool]:
    """Resolve factorized reader sharing with the legacy all-shared switch."""
    legacy = bool(getattr(config, "reuse_native_projections", False))
    reuse_kv = getattr(config, "reuse_native_kv", None)
    reuse_o = getattr(config, "reuse_native_o", None)
    return (
        legacy if reuse_kv is None else bool(reuse_kv),
        legacy if reuse_o is None else bool(reuse_o),
    )


def _loaded_separate_reader_projection_reuse(config: Any) -> tuple[bool, bool]:
    """Resolve the same contract from flattened checkpoint config fields."""
    legacy = bool(getattr(config, "separate_image_reader_reuse_native_projections", False))
    reuse_kv = getattr(config, "separate_image_reader_reuse_native_kv", None)
    reuse_o = getattr(config, "separate_image_reader_reuse_native_o", None)
    return (
        legacy if reuse_kv is None else bool(reuse_kv),
        legacy if reuse_o is None else bool(reuse_o),
    )


def _separate_reader_layer_range(
    config: Any,
    num_layers: int,
    *,
    flattened: bool,
) -> tuple[int, int]:
    """Resolve an inclusive one-based reader window from run or checkpoint config."""
    prefix = "separate_image_reader_" if flattened else ""
    start = int(getattr(config, f"{prefix}start_layer", 1) or 1)
    configured_end = getattr(config, f"{prefix}end_layer", None)
    end = num_layers if configured_end is None else int(configured_end)
    if not 1 <= start <= end <= num_layers:
        raise ValueError(
            "separate image-reader layer window must satisfy "
            f"1 <= start <= end <= {num_layers}, got {start}..{end}"
        )
    return start, end


@functools.lru_cache(maxsize=8)
def _qwen_depth(source: str) -> int:
    """Number of decoder layers of a Qwen3 checkpoint, read from its config."""
    return int(AutoConfig.from_pretrained(source).num_hidden_layers)


def load_model(model_cfg: ModelConfig, trainer_cfg: TrainerConfig):
    log.info(
        f"Loading model: [bold red][link=file://{CONFIG_PATH / 'model' / f'{model_cfg.name}.yaml'}]{model_cfg.name}[/link][/bold red]"
    )

    transplant = model_cfg.vision_distill_transplant
    kv_distill = model_cfg.kv_interface_distill
    routing_distill = model_cfg.attention_routing_distill
    reverse_native = model_cfg.reverse_native_alignment
    visual_effect = model_cfg.visual_effect_distill
    visual_credit = model_cfg.visual_credit_ce
    source_routing = model_cfg.source_routed_attention
    source_routing_mode = str(source_routing.mode or "none")
    if source_routing.conditional_image_q_full and (
        not source_routing.conditional_separate_sources or source_routing.conditional_image_q_rank
    ):
        raise ValueError("full reader Q requires separate sources and no low-rank Q")
    if source_routing.conditional_image_q_rank < 0 or (
        (source_routing.conditional_image_q_rank or source_routing.conditional_image_temperature)
        and not source_routing.conditional_separate_sources
    ):
        raise ValueError("image Q/temperature require separate sources and nonnegative Q rank")
    if (
        source_routing.conditional_reuse_visual_o
        and not source_routing.conditional_separate_sources
    ):
        raise ValueError("reuse visual O requires separate sources")
    if (
        source_routing.conditional_content_only_image_read
        and not source_routing.conditional_separate_sources
    ):
        raise ValueError("content-only image read requires separate sources")
    if source_routing.conditional_separate_sources and (
        source_routing_mode != "conditional_image_reader"
        or source_routing.conditional_preserve_image_mass
        or source_routing.conditional_query_gate
    ):
        raise ValueError("separate sources requires ungated normalized conditional reader")
    if source_routing.conditional_joint_mass and not source_routing.conditional_separate_sources:
        raise ValueError("joint-mass separate sources requires conditional_separate_sources")
    if source_routing_mode not in {
        "none",
        "balanced",
        "image_bias",
        "query_router",
        "multimodal_text_o",
        "conditional_image_reader",
    }:
        raise ValueError(f"unknown source-routed attention mode {source_routing_mode!r}")
    if source_routing_mode != "none":
        source_routing_errors = []
        if not (
            model_cfg.visual_expert.enabled
            and (
                model_cfg.visual_expert.attention
                or (
                    model_cfg.visual_expert.ffn
                    and source_routing_mode == "conditional_image_reader"
                    and source_routing.conditional_separate_sources
                )
            )
            and not model_cfg.visual_expert.role_separated_attention
        ):
            source_routing_errors.append(
                "requires visual attention or a Visual-FFN separate-source reader"
            )
        if any(
            (
                model_cfg.cross_modal_value_adapter.enabled,
                model_cfg.edge_read_adapter.enabled,
                model_cfg.separate_image_reader.enabled,
            )
        ):
            source_routing_errors.append("cannot be stacked with another native reader")
        if str(model_cfg.cross_modal_mask.mode) not in {"image_encoder", "internal_query"}:
            source_routing_errors.append(
                "requires all-layer image_encoder or internal_query masking"
            )
        if trainer_cfg.attn_implementation != "sdpa_xmodal":
            source_routing_errors.append("requires trainer.attn_implementation=sdpa_xmodal")
        if source_routing_mode == "query_router" and int(source_routing.top_k) <= 0:
            source_routing_errors.append("query_router top_k must be positive")
        if source_routing_mode == "query_router" and float(source_routing.router_init_std) <= 0.0:
            source_routing_errors.append("router_init_std must be positive")
        if bool(source_routing.conditional_query_gate) and source_routing_mode != (
            "conditional_image_reader"
        ):
            source_routing_errors.append(
                "conditional_query_gate requires mode=conditional_image_reader"
            )
        if bool(source_routing.conditional_preserve_image_mass) and source_routing_mode != (
            "conditional_image_reader"
        ):
            source_routing_errors.append(
                "conditional_preserve_image_mass requires mode=conditional_image_reader"
            )
        if bool(source_routing.conditional_query_gate) and bool(
            source_routing.conditional_preserve_image_mass
        ):
            source_routing_errors.append(
                "conditional_preserve_image_mass cannot be stacked with conditional_query_gate"
            )
        if source_routing_errors:
            raise ValueError(
                "invalid source-routed attention config: " + "; ".join(source_routing_errors)
            )
    read_depth = model_cfg.read_depth_mix
    self_retention = model_cfg.image_self_retention
    if read_depth.enabled:
        read_depth_errors = []
        if not (model_cfg.visual_expert.enabled and model_cfg.visual_expert.attention):
            read_depth_errors.append("requires ARM-E visual attention experts")
        if model_cfg.visual_expert.norm:
            read_depth_errors.append("requires the shared input norm (visual_expert.norm=false)")
        if str(model_cfg.cross_modal_mask.mode) != "image_encoder":
            read_depth_errors.append("requires cross_modal_mask.mode=image_encoder")
        if trainer_cfg.attn_implementation != "sdpa_xmodal":
            read_depth_errors.append("requires trainer.attn_implementation=sdpa_xmodal")
        if trainer_cfg.gradient_checkpointing:
            read_depth_errors.append("does not support gradient checkpointing")
        if source_routing_mode != "none" or model_cfg.shared_image_preparation:
            read_depth_errors.append("cannot stack with source routing or shared preparation")
        if read_depth.init_depth not in ("native", "final"):
            read_depth_errors.append("init_depth must be native or final")
        if read_depth.depth_norm != "rms" or read_depth.granularity != "layer":
            read_depth_errors.append("supports depth_norm=rms and granularity=layer only")
        if read_depth.temperature <= 0 or read_depth.lr <= 0:
            read_depth_errors.append("temperature and lr must be positive")
        if read_depth_errors:
            raise ValueError("invalid read_depth_mix config: " + "; ".join(read_depth_errors))
    if self_retention.enabled:
        self_retention_errors = []
        if self_retention.target != "step0" or self_retention.layer != "final":
            self_retention_errors.append("supports target=step0 and layer=final only")
        if model_cfg.visual_encoder.hf_name is not None or model_cfg.connector.type not in {
            "raw_patch",
            "vision_distill_patch",
        }:
            self_retention_errors.append("requires the encoder-free raw-patch path")
        if int(trainer_cfg.loss_chunk_size) <= 0:
            self_retention_errors.append("requires the chunked training loss (loss_chunk_size > 0)")
        if self_retention.weight <= 0:
            self_retention_errors.append("weight must be positive")
        if self_retention_errors:
            raise ValueError(
                "invalid image_self_retention config: " + "; ".join(self_retention_errors)
            )
    image_router = model_cfg.image_depth_router
    self_distill = model_cfg.self_distill
    if image_router.enabled:
        image_router_errors = []
        if model_cfg.visual_expert.enabled or model_cfg.visual_lora.enabled:
            image_router_errors.append("requires a plain reader without visual experts")
        if str(model_cfg.cross_modal_mask.mode) != "none":
            image_router_errors.append("requires cross_modal_mask.mode=none (a causal reader)")
        if trainer_cfg.attn_implementation != "sdpa":
            image_router_errors.append("requires trainer.attn_implementation=sdpa")
        if trainer_cfg.gradient_checkpointing:
            image_router_errors.append("does not support gradient checkpointing")
        if int(trainer_cfg.loss_chunk_size) <= 0:
            image_router_errors.append("requires the chunked training loss (loss_chunk_size > 0)")
        if (
            source_routing_mode != "none"
            or model_cfg.shared_image_preparation
            or read_depth.enabled
            or model_cfg.deepstack_layers
        ):
            image_router_errors.append(
                "cannot stack with source routing, shared preparation, read depth or DeepStack"
            )
        if image_router.penalty_weight < 0 or image_router.penalty_ramp < 0:
            image_router_errors.append("penalty_weight and penalty_ramp must be non-negative")
        if not 0.0 <= image_router.penalty_start < 1.0:
            image_router_errors.append("penalty_start must be in [0, 1)")
        if image_router.gating not in ("hard", "soft"):
            image_router_errors.append("gating must be hard or soft")
        if not 0.0 < image_router.temperature_end <= 1.0:
            image_router_errors.append("temperature_end must be in (0, 1]")
        if not 0.0 <= image_router.anneal_start < 1.0:
            image_router_errors.append("anneal_start must be in [0, 1)")
        if not image_router.anneal_start < image_router.anneal_end <= 1.0:
            image_router_errors.append("anneal_end must be in (anneal_start, 1]")
        if image_router.grad_floor < 0:
            image_router_errors.append("grad_floor must be non-negative")
        if image_router.gating != "soft" and (
            image_router.straight_through or image_router.grad_floor > 0
        ):
            image_router_errors.append("straight_through and grad_floor need gating=soft")
        if image_router.soft_keys and not image_router.straight_through:
            image_router_errors.append("soft_keys needs straight_through")
        if not all(
            math.isfinite(float(weight)) and float(weight) >= 0
            for weight in image_router.penalty_layer_weights
        ):
            image_router_errors.append("penalty_layer_weights must be finite and non-negative")
        if image_router.blind_alarm_logs < 0:
            image_router_errors.append("blind_alarm_logs must be non-negative")
        if image_router_errors:
            raise ValueError("invalid image_depth_router config: " + "; ".join(image_router_errors))
    if self_distill.enabled:
        self_distill_errors = []
        if not (model_cfg.visual_expert.enabled and model_cfg.visual_expert.attention):
            self_distill_errors.append("requires ARM-E visual attention experts")
        if str(model_cfg.cross_modal_mask.mode) != "image_encoder":
            # Only then are the single pass's image rows an image-only pass.
            self_distill_errors.append("requires cross_modal_mask.mode=image_encoder")
        if trainer_cfg.attn_implementation != "sdpa_xmodal":
            self_distill_errors.append("requires trainer.attn_implementation=sdpa_xmodal")
        if trainer_cfg.gradient_checkpointing:
            self_distill_errors.append("does not support gradient checkpointing")
        if int(trainer_cfg.loss_chunk_size) <= 0:
            self_distill_errors.append("requires the chunked training loss (loss_chunk_size > 0)")
        if (
            source_routing_mode != "none"
            or model_cfg.shared_image_preparation
            or read_depth.enabled
            or image_router.enabled
            or model_cfg.deepstack_layers
        ):
            self_distill_errors.append(
                "cannot stack with source routing, shared preparation, read depth, the image "
                "router or DeepStack"
            )
        if self_distill.two_pass_ce_weight < 0 or self_distill.kl_weight < 0:
            self_distill_errors.append("weights must be non-negative")
        if not self_distill.single_pass_ce:
            # The KL trains only the single pass; aux exits read the single pass too.
            if self_distill.kl_weight != 0:
                self_distill_errors.append("single_pass_ce=false requires kl_weight=0")
            if trainer_cfg.aux_exit_layers:
                self_distill_errors.append("single_pass_ce=false cannot stack with aux exits")
        cut = int(self_distill.second_pass_text_image_cut_layers)
        insert = int(self_distill.second_pass_image_insert_layer)
        if cut < 0 or insert < 0:
            self_distill_errors.append("the second-pass cut and insertion layers must be >= 0")
        if insert and insert != cut:
            self_distill_errors.append(
                "second_pass_image_insert_layer needs second_pass_text_image_cut_layers at the "
                "same layer"
            )
        if cut and self_distill.second_pass_image_reader:
            self_distill_errors.append(
                "the second-pass early-read split cannot stack with second_pass_image_reader"
            )
        if self_distill.second_pass_separate_sources and not self_distill.second_pass_image_reader:
            self_distill_errors.append(
                "second_pass_separate_sources requires second_pass_image_reader=true"
            )
        if self_distill_errors:
            raise ValueError("invalid self_distill config: " + "; ".join(self_distill_errors))
    elif self_distill.teacher_norms or self_distill.teacher_connector:
        raise ValueError("invalid self_distill config: teacher options require enabled=true")
    elif (
        self_distill.second_pass_image_reader
        or self_distill.second_pass_separate_sources
        or not self_distill.single_pass_ce
        or self_distill.second_pass_text_image_cut_layers
        or self_distill.second_pass_image_insert_layer
    ):
        raise ValueError(
            "invalid self_distill config: second_pass_image_reader, second_pass_separate_sources, "
            "single_pass_ce=false and the second-pass cut and insertion require enabled=true"
        )
    if model_cfg.recursive_encode.enabled:
        # Arm L: the loop IS the two-pass path's encoding pass, and its last fuse layer's
        # connector is the teacher's own, so it is meaningless without self-distillation.
        # Checked on the config here, not in install_recursive_encoder: that runs during
        # construction, where only the structural fields of the config are set yet.
        recursive_errors = []
        if not self_distill.enabled:
            recursive_errors.append("requires self_distill.enabled")
        if int(model_cfg.recursive_encode.iterations) < 1:
            recursive_errors.append("iterations must be at least 1")
        if not 0.0 < float(model_cfg.recursive_encode.loss_decay) <= 1.0:
            recursive_errors.append("loss_decay must lie in (0, 1]")
        if recursive_errors:
            raise ValueError("invalid recursive_encode config: " + "; ".join(recursive_errors))
    if reverse_native.enabled:
        reverse_errors = []
        # The approved single-Visual-FFN layerwise Stage-1 checkpoint, by content.
        if error := checkpoint_identity_error(
            reverse_native.teacher_checkpoint, [ARM_C_COPY_LAYERWISE], "teacher_checkpoint"
        ):
            reverse_errors.append(error)
        if model_cfg.visual_encoder.hf_name is not None or model_cfg.connector.type not in {
            "raw_patch",
            "vision_distill_patch",
        }:
            reverse_errors.append("student must use the encoder-free raw-patch path")
        if not transplant.enabled or int(transplant.num_layers) != 28:
            reverse_errors.append("student must use a full 28-layer Stage-1 transplant")
        if trainer_cfg.version != "plain":
            reverse_errors.append("trainer.version must be plain")
        if model_cfg.language_model.plain_caption_terminal != "eos":
            reverse_errors.append("plain_caption_terminal must be eos")
        competing = {
            "continued_distillation": bool(transplant.continue_distillation),
            "visual_aux": str(model_cfg.visual_aux.objective) != "none",
            "visual_distill": bool(model_cfg.visual_distill.enabled),
            "grounding": bool(model_cfg.grounding.enabled),
            "behavior_distill": bool(model_cfg.behavior_distill.enabled),
            "kv_interface_distill": bool(model_cfg.kv_interface_distill.enabled),
            "attention_routing_distill": bool(model_cfg.attention_routing_distill.enabled),
            "language_anchor": bool(model_cfg.language_anchor.enabled),
            "visual_effect_distill": bool(visual_effect.enabled),
            "caption_token_dropout": bool(model_cfg.caption_token_dropout.enabled),
            "cappa": float(model_cfg.cappa.parallel_fraction) > 0.0,
        }
        active = [name for name, enabled in competing.items() if enabled]
        if active:
            reverse_errors.append(
                "no third objective/regularizer may be active: " + ", ".join(active)
            )
        if reverse_errors:
            raise ValueError(
                "invalid reverse-native alignment config: " + "; ".join(reverse_errors)
            )
    if visual_effect.enabled:
        effect_errors = []
        # The approved single-Visual-FFN layerwise Stage-1 student and the successful
        # external SigLIP2 reference teacher, by content.
        for checkpoint, approved, role in (
            (transplant.checkpoint, [ARM_C_COPY_LAYERWISE], "student transplant"),
            (visual_effect.teacher_checkpoint, [SIGLIP2_CAPTION_TEACHER], "teacher_checkpoint"),
        ):
            if error := checkpoint_identity_error(checkpoint, approved, role):
                effect_errors.append(error)
        if model_cfg.visual_encoder.hf_name is not None or model_cfg.connector.type not in {
            "raw_patch",
            "vision_distill_patch",
        }:
            effect_errors.append("student must use the encoder-free raw-patch path")
        if not transplant.enabled or int(transplant.num_layers) != 28:
            effect_errors.append("student must use a full 28-layer Stage-1 transplant")
        if trainer_cfg.version != "plain":
            effect_errors.append("trainer.version must be plain")
        if int(trainer_cfg.loss_chunk_size) <= 0:
            effect_errors.append("trainer.loss_chunk_size must be positive")
        if not math.isfinite(float(visual_effect.weight)) or float(visual_effect.weight) <= 0:
            effect_errors.append("weight must be finite and positive")
        if not 0.0 <= float(visual_effect.null_pixel_value) <= 1.0:
            effect_errors.append("null_pixel_value must lie in [0, 1]")
        if int(visual_effect.loss_chunk_size) <= 0:
            effect_errors.append("loss_chunk_size must be positive")
        competing = {
            "continued_distillation": bool(transplant.continue_distillation),
            "visual_aux": str(model_cfg.visual_aux.objective) != "none",
            "visual_distill": bool(model_cfg.visual_distill.enabled),
            "grounding": bool(model_cfg.grounding.enabled),
            "behavior_distill": bool(model_cfg.behavior_distill.enabled),
            "kv_interface_distill": bool(model_cfg.kv_interface_distill.enabled),
            "attention_routing_distill": bool(model_cfg.attention_routing_distill.enabled),
            "language_anchor": bool(model_cfg.language_anchor.enabled),
            "reverse_native_alignment": bool(reverse_native.enabled),
            "caption_token_dropout": bool(model_cfg.caption_token_dropout.enabled),
            "cappa": float(model_cfg.cappa.parallel_fraction) > 0.0,
            "generation": bool(model_cfg.generation.enabled),
        }
        active = [name for name, enabled in competing.items() if enabled]
        if active:
            effect_errors.append(
                "CE + visual-effect must be the only two objectives: " + ", ".join(active)
            )
        if effect_errors:
            raise ValueError(
                "invalid visual-effect distillation config: " + "; ".join(effect_errors)
            )
    if visual_credit.enabled:
        credit_errors = []
        # An approved Visual-FFN or ARM-E Stage-1 student and the encoder reference
        # used by the visual-credit audit, by content.
        for checkpoint, approved, role in (
            (
                transplant.checkpoint,
                [ARM_C_COPY_LAYERWISE, ARM_E_ATTN_COPY],
                "student transplant",
            ),
            (
                visual_credit.teacher_checkpoint,
                [ARM_C_ENCODER_CAPTION_TEACHER]
                + (
                    [
                        ApprovedCheckpoint(
                            str(visual_credit.teacher_checkpoint), visual_credit.teacher_sha256
                        )
                    ]
                    if visual_credit.teacher_sha256
                    else []
                ),
                "teacher_checkpoint",
            ),
        ):
            if error := checkpoint_identity_error(checkpoint, approved, role):
                credit_errors.append(error)
        if model_cfg.visual_encoder.hf_name is not None or model_cfg.connector.type not in {
            "raw_patch",
            "vision_distill_patch",
        }:
            credit_errors.append("student must use the encoder-free raw-patch path")
        if not transplant.enabled or int(transplant.num_layers) != 28:
            credit_errors.append("student must use a full 28-layer Stage-1 transplant")
        if not transplant.continue_distillation or transplant.continue_distillation_all_layers:
            credit_errors.append(
                "the matched recipe requires final-layer continued Stage-1 retention"
            )
        if trainer_cfg.version != "plain":
            credit_errors.append("trainer.version must be plain")
        if model_cfg.language_model.plain_caption_terminal != "eos":
            credit_errors.append("plain_caption_terminal must be eos")
        if int(trainer_cfg.loss_chunk_size) <= 0:
            credit_errors.append("trainer.loss_chunk_size must be positive")
        if int(visual_credit.loss_chunk_size) <= 0:
            credit_errors.append("loss_chunk_size must be positive")
        competing = {
            "visual_aux": str(model_cfg.visual_aux.objective) != "none",
            "visual_distill": bool(model_cfg.visual_distill.enabled),
            "grounding": bool(model_cfg.grounding.enabled),
            "behavior_distill": bool(model_cfg.behavior_distill.enabled),
            "kv_interface_distill": bool(model_cfg.kv_interface_distill.enabled),
            "attention_routing_distill": bool(model_cfg.attention_routing_distill.enabled),
            "language_anchor": bool(model_cfg.language_anchor.enabled),
            "reverse_native_alignment": bool(reverse_native.enabled),
            "visual_effect_distill": bool(visual_effect.enabled),
            "caption_token_dropout": bool(model_cfg.caption_token_dropout.enabled),
            "cappa": float(model_cfg.cappa.parallel_fraction) > 0.0,
            "generation": bool(model_cfg.generation.enabled),
        }
        active = [name for name, enabled in competing.items() if enabled]
        if active:
            credit_errors.append(
                "credit-weighted CE + final-layer retention must be the only two "
                "objectives: " + ", ".join(active)
            )
        if credit_errors:
            raise ValueError("invalid visual-credit CE config: " + "; ".join(credit_errors))
    if kv_distill.enabled:
        kv_errors = []
        layers = [int(layer) for layer in kv_distill.layers]
        if not kv_distill.teacher_checkpoint:
            kv_errors.append("teacher_checkpoint is required")
        if not layers or len(layers) != len(set(layers)) or any(layer < 1 for layer in layers):
            kv_errors.append("layers must be a non-empty list of unique positive integers")
        if float(kv_distill.weight) <= 0:
            kv_errors.append("weight must be positive")
        if float(kv_distill.k_weight) < 0 or float(kv_distill.v_weight) < 0:
            kv_errors.append("k_weight and v_weight must be non-negative")
        if float(kv_distill.k_weight) + float(kv_distill.v_weight) <= 0:
            kv_errors.append("at least one of k_weight and v_weight must be positive")
        if float(kv_distill.eps) <= 0:
            kv_errors.append("eps must be positive")
        if model_cfg.visual_encoder.hf_name is not None:
            kv_errors.append("the student must use the encoder-free/raw-patch image path")
        if kv_errors:
            raise ValueError("invalid K/V interface distillation config: " + "; ".join(kv_errors))
    if routing_distill.enabled:
        routing_errors = []
        if not routing_distill.teacher_checkpoint:
            routing_errors.append("teacher_checkpoint is required")
        if float(routing_distill.weight) <= 0:
            routing_errors.append("weight must be positive")
        if float(routing_distill.margin_weight) < 0:
            routing_errors.append("margin_weight must be non-negative")
        if int(routing_distill.max_queries_per_sample) < 1:
            routing_errors.append("max_queries_per_sample must be at least 1")
        if float(routing_distill.huber_delta) <= 0:
            routing_errors.append("huber_delta must be positive")
        if float(routing_distill.message_weight) < 0:
            routing_errors.append("message_weight must be non-negative")
        if float(routing_distill.message_content_weight) < 0:
            routing_errors.append("message_content_weight must be non-negative")
        if float(routing_distill.message_content_vector_weight) < 0:
            routing_errors.append("message_content_vector_weight must be non-negative")
        if (
            not math.isfinite(float(routing_distill.message_content_target_scale))
            or float(routing_distill.message_content_target_scale) <= 0
        ):
            routing_errors.append("message_content_target_scale must be finite and positive")
        if float(routing_distill.message_null_preservation_weight) < 0:
            routing_errors.append("message_null_preservation_weight must be non-negative")
        if routing_distill.message_null_preservation_weight > 0 and (
            routing_distill.message_content_weight <= 0 or routing_distill.message_content_centered
        ):
            routing_errors.append(
                "message_null_preservation_weight requires uncentered message_content_weight"
            )
        if float(routing_distill.message_null_reference_weight) < 0:
            routing_errors.append("message_null_reference_weight must be non-negative")
        if float(routing_distill.distribution_weight) < 0:
            routing_errors.append("distribution_weight must be non-negative")
        if float(routing_distill.logit_weight) < 0:
            routing_errors.append("logit_weight must be non-negative")
        if float(routing_distill.visual_evidence_weight) < 0:
            routing_errors.append("visual_evidence_weight must be non-negative")
        if float(routing_distill.visual_target_weight) < 0:
            routing_errors.append("visual_target_weight must be non-negative")
        if float(routing_distill.visual_weighted_kl_weight) < 0:
            routing_errors.append("visual_weighted_kl_weight must be non-negative")
        if float(routing_distill.visual_intervention_kl_weight) < 0:
            routing_errors.append("visual_intervention_kl_weight must be non-negative")
        if float(routing_distill.caption_ce_weight) < 0:
            routing_errors.append("caption_ce_weight must be non-negative")
        if float(routing_distill.message_amplitude_weight) < 0:
            routing_errors.append("message_amplitude_weight must be non-negative")
        if float(routing_distill.message_huber_delta) <= 0:
            routing_errors.append("message_huber_delta must be positive")
        if float(routing_distill.message_amplitude_eps) <= 0:
            routing_errors.append("message_amplitude_eps must be positive")
        if float(routing_distill.message_cosine_eps) <= 0:
            routing_errors.append("message_cosine_eps must be positive")
        if model_cfg.visual_encoder.hf_name is not None:
            routing_errors.append("the student must use the encoder-free/raw-patch image path")
        if routing_errors:
            raise ValueError(
                "invalid attention-routing distillation config: " + "; ".join(routing_errors)
            )
    continued_distill_contract: dict[str, Any] | None = None
    if transplant.continue_distillation_all_layers and not transplant.continue_distillation:
        raise ValueError(
            "vision_distill_transplant.continue_distillation_all_layers requires "
            "continue_distillation=true"
        )
    if (
        transplant.continue_distillation_exact_readout
        and not transplant.continue_distillation_all_layers
    ):
        raise ValueError(
            "vision_distill_transplant.continue_distillation_exact_readout requires "
            "continue_distillation_all_layers=true"
        )
    if transplant.continue_distillation:
        if not transplant.enabled or transplant.checkpoint is None:
            raise ValueError(
                "vision_distill_transplant.continue_distillation requires an enabled "
                "transplant with its original Stage-1 checkpoint"
            )
        if float(transplant.distillation_weight) <= 0.0 and not (
            trainer_cfg.text_reader_only
            or trainer_cfg.attention_interface_only
            or trainer_cfg.text_query_lora_only
            or trainer_cfg.cross_modal_value_adapter_only
            or trainer_cfg.cross_modal_logit_adapter_only
            or trainer_cfg.cross_modal_value_map_only
            or trainer_cfg.cross_modal_correction_only
            or trainer_cfg.edge_read_adapter_only
            or trainer_cfg.separate_image_reader_only
        ):
            raise ValueError("continued distillation requires distillation_weight > 0")
        from .models.vision_distill_student import load_continued_distill_contract

        continued_distill_contract = load_continued_distill_contract(transplant.checkpoint)
        if (
            transplant.continue_distillation_exact_readout
            and not continued_distill_contract["shared_readout_deep_supervision"]
        ):
            raise ValueError(
                "exact continued-distillation readout requires a Stage-1 checkpoint "
                "trained with shared_readout_deep_supervision"
            )
        # All-depth retention reads every layer through the shared final readout
        # (model.norm + distill_projection). A final-only Stage-1 checkpoint never
        # trained intermediate layers for that readout (cosine ~0.03-0.36 vs 0.69
        # at the last layer), so the extra terms would pull every depth toward the
        # final SigLIP output instead of retaining what Stage 1 learned.
        if (
            transplant.continue_distillation_all_layers
            and not continued_distill_contract["shared_readout_deep_supervision"]
        ):
            raise ValueError(
                "continue_distillation_all_layers requires a Stage-1 checkpoint trained "
                "with shared_readout_deep_supervision; this checkpoint only supervised "
                "the final layer"
            )
    if transplant.enabled:
        incompatible: list[str] = []
        if model_cfg.language_model.hf_name not in QWEN3_STAGE1_SOURCES:
            incompatible.append("language_model.hf_name must be a supported Qwen3 Stage-1 source")
        if model_cfg.language_model.random_init or model_cfg.language_model.random_init_ffn:
            incompatible.append("language_model random initialization must be disabled")
        if model_cfg.visual_encoder.hf_name is not None:
            incompatible.append("visual_encoder.hf_name must be null")
        fixed224 = (
            int(model_cfg.visual_encoder.fixed_grid_size or 0) == 14
            and int(model_cfg.visual_encoder.max_soft_tokens) == 196
            and bool(model_cfg.visual_encoder.crop_to_square)
        )
        naflex256 = (
            model_cfg.visual_encoder.fixed_grid_size is None
            and int(model_cfg.visual_encoder.max_soft_tokens) == 256
            and not bool(model_cfg.visual_encoder.crop_to_square)
        )
        if (
            int(model_cfg.visual_encoder.patch_size) != 16
            or int(model_cfg.visual_encoder.pooling_kernel_size) != 1
            or bool(model_cfg.visual_encoder.pad_to_square)
            or not (fixed224 or naflex256)
        ):
            incompatible.append(
                "visual preprocessing must be fixed 224/14x14 or dynamic SigLIP2 NaFlex max256"
            )
        if transplant.checkpoint is not None:
            from .models.vision_distill_student import stage1_preprocessing_errors

            incompatible.extend(
                stage1_preprocessing_errors(transplant.checkpoint, model_cfg.visual_encoder)
            )
        if model_cfg.connector.type != "vision_distill_patch":
            incompatible.append("connector.type must be vision_distill_patch")
        if model_cfg.audio.enabled:
            incompatible.append("audio must be disabled")
        if model_cfg.visual_prefix.enabled:
            incompatible.append("visual_prefix must be disabled")
        if model_cfg.global_lora.enabled:
            incompatible.append("global LoRA adapters must be disabled")
        if model_cfg.visual_expert.gate:
            incompatible.append("transplant does not support gated visual experts")
        if (
            model_cfg.visual_expert.role_separated_attention
            and not model_cfg.visual_expert.attention
        ):
            incompatible.append("role-separated attention requires visual_expert.attention=true")
        if (
            model_cfg.visual_expert.attention_shared_text_k
            and not model_cfg.visual_expert.attention
        ):
            incompatible.append("shared text K requires visual_expert.attention=true")
        if (
            model_cfg.visual_expert.attention_shared_text_o
            and not model_cfg.visual_expert.attention
        ):
            incompatible.append("shared text O requires visual_expert.attention=true")
        if (
            model_cfg.visual_expert.attention_shared_text_k
            and model_cfg.visual_expert.role_separated_attention
        ):
            incompatible.append("shared text K cannot use role-separated attention")
        if (
            model_cfg.visual_expert.attention_shared_text_o
            and model_cfg.visual_expert.role_separated_attention
        ):
            incompatible.append("shared text O cannot use role-separated attention")
        if (
            model_cfg.visual_expert.attention_shared_text_k
            and model_cfg.visual_expert.attention_shared_text_o
        ):
            incompatible.append("visual attention cannot share both text K and text O")
        if model_cfg.visual_expert.serialized_write_read:
            if not (
                model_cfg.visual_expert.enabled
                and (
                    (
                        model_cfg.visual_expert.ffn
                        and model_cfg.visual_expert.norm
                        and not model_cfg.visual_expert.attention
                    )
                    or (
                        model_cfg.visual_expert.attention
                        and not model_cfg.visual_expert.ffn
                        and not model_cfg.visual_expert.norm
                    )
                )
            ):
                incompatible.append(
                    "serialized write/read requires all-layer ARM-C or ARM-E experts"
                )
            if (
                model_cfg.visual_expert.role_separated_attention
                or model_cfg.visual_expert.gate
                or model_cfg.visual_expert.write_before_read
                or model_cfg.visual_expert.message_only
                or model_cfg.visual_expert.layers is not None
            ):
                incompatible.append(
                    "serialized write/read cannot use role-separated attention, gates, FFN-WBR, "
                    "message-only, or a layer subset"
                )
        if model_cfg.visual_distill.enabled or model_cfg.behavior_distill.enabled:
            incompatible.append("additional visual/behavior distillation must be disabled")
        if model_cfg.generation.enabled:
            incompatible.append("text-to-image generation modules must be disabled")
        mask_mode = str(model_cfg.cross_modal_mask.mode)
        mask_window = [int(x) for x in model_cfg.cross_modal_mask.window]
        if mask_mode == "image_encoder":
            expected_window = [1, int(transplant.num_layers)]
            if mask_window != expected_window:
                incompatible.append(f"cross_modal_mask.window must be {expected_window}")
        elif mask_mode == "internal_query":
            if (
                not model_cfg.learnable_query.enabled
                or model_cfg.learnable_query.placement != "after_image"
                or mask_window != [1, int(transplant.num_layers)]
            ):
                incompatible.append(
                    "internal_query requires after-image queries and all-layer mask"
                )
            routing = model_cfg.source_routed_attention
            if (
                routing.mode != "conditional_image_reader"
                or not routing.conditional_separate_sources
                or routing.conditional_reuse_visual_o
                or routing.conditional_shared_reader_o
            ):
                incompatible.append(
                    "internal_query requires separate sources with text or reader O"
                )
        elif mask_mode == "reader_bottleneck":
            reader = model_cfg.separate_image_reader
            reader_end = (
                int(transplant.num_layers) if reader.end_layer is None else int(reader.end_layer)
            )
            expected_window = [int(reader.start_layer), reader_end]
            reuse_kv, reuse_o = _separate_reader_projection_reuse(reader)
            if not reader.enabled:
                incompatible.append("reader_bottleneck requires separate_image_reader.enabled=true")
            if (reuse_kv, reuse_o) != (True, False):
                incompatible.append(
                    "reader_bottleneck requires reuse_native_kv=true and reuse_native_o=false"
                )
            if mask_window != expected_window:
                incompatible.append(
                    "reader_bottleneck cross_modal_mask.window must match the reader window "
                    f"{expected_window}"
                )
        else:
            incompatible.append(
                "cross_modal_mask.mode must be image_encoder, internal_query or reader_bottleneck"
            )
        if trainer_cfg.attn_implementation != "sdpa_xmodal":
            incompatible.append("trainer.attn_implementation must be sdpa_xmodal")
        if continued_distill_contract is not None:
            if not naflex256:
                incompatible.append(
                    "continued distillation requires dynamic SigLIP2 NaFlex max256 preprocessing"
                )
            if (
                model_cfg.visual_encoder.image_mean is not None
                or model_cfg.visual_encoder.image_std is not None
            ):
                incompatible.append("continued distillation requires raw [0,1] patch inputs")
            if int(transplant.num_layers) != _qwen_depth(model_cfg.language_model.hf_name):
                incompatible.append(
                    "continued distillation requires every decoder layer to be transplanted"
                )
            if continued_distill_contract["source"] != model_cfg.language_model.hf_name:
                incompatible.append("continued-distillation Stage-1 source differs from the LM")
            if int(continued_distill_contract["num_source_layers"]) != int(transplant.num_layers):
                incompatible.append("continued-distillation Stage-1 depth differs from transplant")
            if continued_distill_contract["mrope_section"] != [
                int(value) for value in transplant.mrope_section
            ]:
                incompatible.append("continued-distillation Stage-1 M-RoPE differs from transplant")
        if incompatible:
            raise ValueError(
                "invalid vision-distill transplant configuration: " + "; ".join(incompatible)
            )

    if trainer_cfg.from_pretrained and model_cfg.init_state is not None:
        raise ValueError(
            "model.init_state initializes a fresh build; trainer.from_pretrained loads every weight"
        )
    if trainer_cfg.from_pretrained:
        log.info(f"Loading processor from pretrained: {trainer_cfg.from_pretrained}")
        processor = VLMProcessor.from_pretrained(
            trainer_cfg.from_pretrained,
        )
        log.info(f"Loading model from pretrained: {trainer_cfg.from_pretrained}")
        add_special_tokens(processor.tokenizer, model_cfg.language_model)
        VLMForCausalLM, VLMConfig = get_dynamic_vlm(model_cfg.language_model.hf_name)
        # The Q-only reader experiment intentionally retrofits a tiny structural
        # adapter onto the already-proven language-anchor checkpoint. Build the
        # adapter before loading weights, then explicitly initialize only its
        # missing A/B tensors after load; all checkpoint tensors remain untouched.
        checkpoint_config = VLMConfig.from_pretrained(trainer_cfg.from_pretrained)
        requested_text_query_lora = bool(model_cfg.text_query_lora.enabled)
        loaded_text_query_lora = bool(getattr(checkpoint_config, "text_query_lora", False))
        retrofit_text_query_lora = requested_text_query_lora and not loaded_text_query_lora
        if retrofit_text_query_lora:
            checkpoint_config.text_query_lora = True
            checkpoint_config.text_query_lora_rank = int(model_cfg.text_query_lora.rank)
            checkpoint_config.text_query_lora_alpha = int(model_cfg.text_query_lora.alpha)
        elif requested_text_query_lora and (
            int(getattr(checkpoint_config, "text_query_lora_rank", 8))
            != int(model_cfg.text_query_lora.rank)
            or int(getattr(checkpoint_config, "text_query_lora_alpha", 8))
            != int(model_cfg.text_query_lora.alpha)
        ):
            raise ValueError("text-query LoRA rank/alpha differ from the loaded checkpoint")
        requested_value_adapter = bool(model_cfg.cross_modal_value_adapter.enabled)
        loaded_value_adapter = bool(getattr(checkpoint_config, "cross_modal_value_adapter", False))
        requested_query_conditioned = requested_value_adapter and bool(
            model_cfg.cross_modal_value_adapter.query_conditioned
        )
        loaded_query_conditioned = bool(
            getattr(checkpoint_config, "cross_modal_value_query_conditioned", False)
        )
        requested_value_gate = requested_value_adapter and bool(
            model_cfg.cross_modal_value_adapter.gated
        )
        loaded_value_gate = bool(getattr(checkpoint_config, "cross_modal_value_gate", False))
        requested_logit_adapter = requested_value_adapter and bool(
            model_cfg.cross_modal_value_adapter.logit_adapter
        )
        requested_logit_headwise = requested_logit_adapter and bool(
            model_cfg.cross_modal_value_adapter.logit_headwise
        )
        loaded_logit_adapter = bool(getattr(checkpoint_config, "cross_modal_logit_adapter", False))
        loaded_logit_headwise = bool(
            getattr(checkpoint_config, "cross_modal_logit_headwise", False)
        )
        requested_correction = requested_value_adapter and bool(
            model_cfg.cross_modal_value_adapter.correction
        )
        loaded_correction = bool(
            getattr(checkpoint_config, "cross_modal_correction_adapter", False)
        )
        requested_edge_read = bool(model_cfg.edge_read_adapter.enabled)
        loaded_edge_read = bool(getattr(checkpoint_config, "edge_read_adapter", False))
        requested_separate_reader = bool(model_cfg.separate_image_reader.enabled)
        loaded_separate_reader = bool(getattr(checkpoint_config, "separate_image_reader", False))
        requested_reader_projection_reuse = _separate_reader_projection_reuse(
            model_cfg.separate_image_reader
        )
        loaded_reader_projection_reuse = _loaded_separate_reader_projection_reuse(checkpoint_config)
        reader_depth = int(checkpoint_config.num_hidden_layers)
        requested_reader_layer_range = _separate_reader_layer_range(
            model_cfg.separate_image_reader,
            reader_depth,
            flattened=False,
        )
        loaded_reader_layer_range = _separate_reader_layer_range(
            checkpoint_config,
            reader_depth,
            flattened=True,
        )
        requested_cappa_fraction = float(model_cfg.cappa.parallel_fraction)
        loaded_cappa_fraction = float(
            getattr(checkpoint_config, "cappa_parallel_fraction", 0.0) or 0.0
        )
        effective_read_routes = sum(
            (
                requested_edge_read or loaded_edge_read,
                requested_value_adapter or loaded_value_adapter,
                requested_separate_reader or loaded_separate_reader,
            )
        )
        if effective_read_routes > 1:
            raise ValueError("native read-adapter routes cannot be stacked")
        retrofit_value_adapter = requested_value_adapter and not loaded_value_adapter
        retrofit_value_gate = requested_value_gate and not loaded_value_gate
        retrofit_logit_adapter = requested_logit_adapter and not loaded_logit_adapter
        retrofit_correction = requested_correction and not loaded_correction
        retrofit_edge_read = requested_edge_read and not loaded_edge_read
        retrofit_separate_reader = requested_separate_reader and not loaded_separate_reader
        retrofit_cappa = requested_cappa_fraction > 0.0 and loaded_cappa_fraction <= 0.0
        if retrofit_cappa:
            # CapPa's mask token is structural even though its sampling fraction
            # is a runtime dial. Build the missing token before loading a normal
            # autoregressive checkpoint, then initialize only that missing key.
            checkpoint_config.cappa_parallel_fraction = requested_cappa_fraction
        if retrofit_value_adapter:
            checkpoint_config.cross_modal_value_adapter = True
            checkpoint_config.cross_modal_value_adapter_rank = int(
                model_cfg.cross_modal_value_adapter.rank
            )
            checkpoint_config.cross_modal_value_adapter_alpha = int(
                model_cfg.cross_modal_value_adapter.alpha
            )
            checkpoint_config.cross_modal_value_query_conditioned = requested_query_conditioned
        elif requested_value_adapter and (
            int(getattr(checkpoint_config, "cross_modal_value_adapter_rank", 8))
            != int(model_cfg.cross_modal_value_adapter.rank)
            or int(getattr(checkpoint_config, "cross_modal_value_adapter_alpha", 8))
            != int(model_cfg.cross_modal_value_adapter.alpha)
            or loaded_query_conditioned != requested_query_conditioned
        ):
            raise ValueError(
                "cross-modal value adapter rank/alpha/query-conditioned mode differ "
                "from the loaded checkpoint"
            )
        if requested_value_gate:
            checkpoint_config.cross_modal_value_gate = True
        if retrofit_logit_adapter:
            checkpoint_config.cross_modal_logit_adapter = True
            checkpoint_config.cross_modal_logit_rank = int(
                model_cfg.cross_modal_value_adapter.logit_rank
            )
            checkpoint_config.cross_modal_logit_alpha = int(
                model_cfg.cross_modal_value_adapter.logit_alpha
            )
            checkpoint_config.cross_modal_logit_headwise = requested_logit_headwise
        elif requested_logit_adapter and (
            int(getattr(checkpoint_config, "cross_modal_logit_rank", 4))
            != int(model_cfg.cross_modal_value_adapter.logit_rank)
            or int(getattr(checkpoint_config, "cross_modal_logit_alpha", 4))
            != int(model_cfg.cross_modal_value_adapter.logit_alpha)
            or loaded_logit_headwise != requested_logit_headwise
        ):
            raise ValueError(
                "cross-modal logit adapter rank/alpha/headwise mode differ from the loaded checkpoint"
            )
        if retrofit_correction:
            checkpoint_config.cross_modal_correction_adapter = True
            checkpoint_config.cross_modal_correction_rank = int(
                model_cfg.cross_modal_value_adapter.correction_rank
            )
            checkpoint_config.cross_modal_correction_alpha = int(
                model_cfg.cross_modal_value_adapter.correction_alpha
            )
        elif requested_correction and (
            int(getattr(checkpoint_config, "cross_modal_correction_rank", 8))
            != int(model_cfg.cross_modal_value_adapter.correction_rank)
            or int(getattr(checkpoint_config, "cross_modal_correction_alpha", 8))
            != int(model_cfg.cross_modal_value_adapter.correction_alpha)
        ):
            raise ValueError(
                "cross-modal correction adapter rank/alpha differ from the loaded checkpoint"
            )
        if retrofit_edge_read:
            checkpoint_config.edge_read_adapter = True
            checkpoint_config.edge_read_adapter_rank = int(model_cfg.edge_read_adapter.rank)
        elif requested_edge_read and (
            int(getattr(checkpoint_config, "edge_read_adapter_rank", 64))
            != int(model_cfg.edge_read_adapter.rank)
        ):
            raise ValueError("edge-read adapter rank differs from the loaded checkpoint")
        if retrofit_separate_reader:
            checkpoint_config.separate_image_reader = True
            checkpoint_config.separate_image_reader_reuse_native_projections = (
                requested_reader_projection_reuse == (True, True)
            )
            checkpoint_config.separate_image_reader_reuse_native_kv = (
                requested_reader_projection_reuse[0]
            )
            checkpoint_config.separate_image_reader_reuse_native_o = (
                requested_reader_projection_reuse[1]
            )
            checkpoint_config.separate_image_reader_start_layer = requested_reader_layer_range[0]
            checkpoint_config.separate_image_reader_end_layer = requested_reader_layer_range[1]
            checkpoint_config.separate_image_reader_gain_parameterization = (
                model_cfg.separate_image_reader.gain_parameterization
            )
            checkpoint_config.separate_image_reader_gain_init = (
                model_cfg.separate_image_reader.gain_init
            )
            checkpoint_config.separate_image_reader_o_init = model_cfg.separate_image_reader.o_init
        elif requested_separate_reader and (
            requested_reader_projection_reuse != loaded_reader_projection_reuse
            or requested_reader_layer_range != loaded_reader_layer_range
            or model_cfg.separate_image_reader.gain_parameterization
            != getattr(checkpoint_config, "separate_image_reader_gain_parameterization", "linear")
        ):
            raise ValueError(
                "separate image-reader projection-sharing mode or layer window differs "
                "from loaded checkpoint"
            )
        source_routing_mismatch = _source_routing_structure_mismatch(
            model_cfg.source_routed_attention, checkpoint_config
        )
        if source_routing_mismatch:
            raise ValueError(
                "source_routed_attention structure differs from loaded checkpoint: "
                f"{source_routing_mismatch}"
            )
        model: VLMForCausalLM = VLMForCausalLM.from_pretrained(
            trainer_cfg.from_pretrained,
            config=checkpoint_config,
            dtype=torch.bfloat16
            if trainer_cfg.bf16
            else torch.float16
            if trainer_cfg.fp16
            else torch.float32,
            attn_implementation=trainer_cfg.attn_implementation,
        )
        from .models.vision_distill_student import restore_stored_precision

        restored = restore_stored_precision(model, trainer_cfg.from_pretrained)
        if restored:
            log.info(f"Kept {restored} elements stored above the load dtype at their precision")
        if retrofit_text_query_lora:
            from .models.modeling_vlm import init_text_query_lora

            init_text_query_lora(model.model)
        if retrofit_value_adapter:
            from .models.modeling_vlm import init_cross_modal_value_adapters

            init_cross_modal_value_adapters(model.model)
        if retrofit_value_gate:
            from .models.modeling_vlm import init_cross_modal_value_gates

            init_cross_modal_value_gates(model.model)
        if retrofit_logit_adapter:
            from .models.modeling_vlm import init_cross_modal_logit_adapters

            init_cross_modal_logit_adapters(model.model)
        if retrofit_correction:
            from .models.modeling_vlm import init_cross_modal_correction_adapters

            init_cross_modal_correction_adapters(model.model)
        if retrofit_edge_read:
            from .models.modeling_vlm import init_edge_read_adapters

            init_edge_read_adapters(model.model)
        if retrofit_separate_reader:
            from .models.modeling_vlm import init_separate_image_readers

            init_separate_image_readers(model.model)
        if retrofit_cappa:
            from .models.modeling_vlm import init_cappa_mask_token

            init_cappa_mask_token(model)
        edge_read_initial_checkpoint = model_cfg.edge_read_adapter.initial_checkpoint
        if edge_read_initial_checkpoint is not None:
            if loaded_edge_read:
                raise ValueError(
                    "edge_read_adapter.initial_checkpoint cannot overwrite a native edge-read checkpoint"
                )
            from .models.modeling_vlm import load_edge_read_adapter_payload

            payload = torch.load(
                edge_read_initial_checkpoint, map_location="cpu", weights_only=True
            )
            load_edge_read_adapter_payload(model.model, payload)
            model.config.edge_read_adapter_source = str(edge_read_initial_checkpoint)
        if model_cfg.language_model.max_seq_length is not None:
            processor.tokenizer.model_max_length = model_cfg.language_model.max_seq_length
            model.config.max_seq_length = model_cfg.language_model.max_seq_length
        _resize_token_embeddings(model, processor.tokenizer)
        # Audio pathway follows the checkpoint's model config on reload.
        attach_audio_feature_extractor(processor, getattr(model.config, "audio_config", None))
        validate_visual_aux_reload(model_cfg, model.config)
        loaded_transplant = bool(getattr(model.config, "vision_distill_transplant", False))
        if loaded_transplant != bool(transplant.enabled):
            raise ValueError(
                "vision_distill_transplant structural mismatch between the run config "
                f"({bool(transplant.enabled)}) and loaded checkpoint ({loaded_transplant})"
            )
        if transplant.enabled:
            if not bool(getattr(model.config, "vision_distill_transplant_applied", False)):
                raise ValueError("loaded transplant checkpoint lacks applied provenance")
            if int(getattr(model.config, "vision_distill_transplant_num_layers", 0)) != int(
                transplant.num_layers
            ):
                raise ValueError("loaded checkpoint transplant depth differs from the run config")
            loaded_dual_ffn = bool(getattr(model.config, "visual_expert_dual_ffn", False))
            if loaded_dual_ffn != bool(model_cfg.visual_expert.dual_ffn):
                raise ValueError(
                    "loaded checkpoint dual-Visual-FFN structure differs from the run config"
                )
        loaded_continuation = bool(getattr(model.config, "vision_distill_continue", False))
        if loaded_continuation != bool(transplant.continue_distillation):
            raise ValueError(
                "continued-distillation structure differs between checkpoint and run config"
            )
        loaded_bridge = bool(getattr(model.config, "visual_residual_bridge", False))
        requested_bridge = bool(model_cfg.visual_residual_bridge.enabled)
        if loaded_bridge != requested_bridge:
            raise ValueError(
                "visual_residual_bridge structural mismatch between the run config "
                f"({requested_bridge}) and loaded checkpoint ({loaded_bridge})"
            )
        if loaded_bridge and int(getattr(model.config, "visual_residual_bridge_layer", 0)) != int(
            model_cfg.visual_residual_bridge.layer
        ):
            raise ValueError("visual_residual_bridge layer differs from the loaded checkpoint")
        # Visual-aux retrofit guard: enabling the head on an understanding-only
        # checkpoint needs post-hoc init wiring that is deliberately out of v1
        # scope (spec §7) — fail loud instead of silently training without it.
        if (
            str(model_cfg.visual_aux.objective) != "none"
            and getattr(model, "visual_aux_head", None) is None
        ):
            raise ValueError(
                "model.visual_aux.objective is set but the loaded checkpoint has "
                "no visual_aux_head — retrofit from understanding-only checkpoints "
                "is not supported yet; train from scratch (sft-unified-aimpixel / "
                "sft-unified-nepa) or load a checkpoint trained with the head"
            )
        # Generation retrofit guard (spec 2026-06-20): a composed config can turn
        # on generation training, but a reload rebuilds the x-prediction head /
        # in-context timestep embedder ONLY when the checkpoint config already had
        # generation enabled. Without them, a batch carrying target_patches routes
        # to forward_generation and calls gen_t_embed(...)/gen_x_head(...) on None.
        # Mirror the visual-aux guard: fail loud at load instead of crashing.
        require_generation_modules(model, bool(model_cfg.generation.enabled))
        # BREEN learnable-query placement (eval-config-fix, ST-3 Part D): the
        # reload path inherits the checkpoint config's SERIALIZED placement, which
        # can be stale — a stage-chained query checkpoint (S2 from_pretrained an S1
        # checkpoint) keeps the base/S1 config's placement even when it trained
        # with a different one. Inference (eval.py reads config.learnable_query_
        # placement) would then inject the query block at the wrong position,
        # mismatching how the run trained and corrupting the image pathway. Re-
        # apply the run-config placement here (non-structural — it does NOT change
        # the query Parameter shape, so overriding it on reload is safe), mirroring
        # how vlm() refreshes it from data_args at train time. Only bites the query
        # (BREEN) arm; no-op when learnable_query is off.
        if bool(getattr(model.config, "learnable_query", False)):
            model.config.learnable_query_placement = str(model_cfg.learnable_query.placement)
    else:
        if model_cfg.visual_encoder.hf_name is None:
            # Encoder-free (gemma4_unified-style raw-patch) path: no vision tower,
            # so there is no HF vision config to inherit — vision_config is just
            # the yaml dials plus one derived field.
            vision_config = cast(dict[str, Any], OmegaConf.to_container(model_cfg.visual_encoder))
            # Single source of truth for the connector input dim:
            # (patch_size * pooling_kernel_size)^2 * 3. Derived, never hand-set.
            model_patch = (
                model_cfg.visual_encoder.patch_size * model_cfg.visual_encoder.pooling_kernel_size
            )
            vision_config["hidden_size"] = model_patch**2 * 3
        else:
            hf_config = AutoConfig.from_pretrained(model_cfg.visual_encoder.hf_name)
            if getattr(hf_config, "vision_config", None):
                hf_config = hf_config.vision_config
            vision_config_dict = hf_config if isinstance(hf_config, dict) else hf_config.to_dict()
            vision_config = vision_config_dict | OmegaConf.to_container(model_cfg.visual_encoder)
            # OmegaConf.to_container intentionally preserves interpolations by
            # default. The nested VLM config must serialize the resolved Stage-1
            # path, otherwise the dynamic vision builder resolves the literal
            # `${oc.env:...}` relative to Hydra's run directory.
            if model_cfg.visual_encoder.armc_checkpoint is not None:
                vision_config["armc_checkpoint"] = str(model_cfg.visual_encoder.armc_checkpoint)
            if model_cfg.visual_encoder.armc_init is not None:
                if model_cfg.visual_encoder.armc_checkpoint is not None:
                    raise ValueError(
                        "model.visual_encoder.armc_init builds an untrained tower; "
                        "set armc_checkpoint to null"
                    )
                if model_cfg.visual_encoder.armc_init != "qwen":
                    raise ValueError(
                        "model.visual_encoder.armc_init must be null or 'qwen', got "
                        f"{model_cfg.visual_encoder.armc_init!r}"
                    )
                vision_config["armc_init_source"] = str(
                    model_cfg.visual_encoder.armc_init_source or model_cfg.language_model.hf_name
                )
            if "siglip2" in str(model_cfg.visual_encoder.hf_name).lower():
                # Dense patch-token VLMs do not retain the contrastive pooling
                # head. Persist this structural choice so checkpoint reloads
                # instantiate the same vision tower.
                vision_config["vision_use_head"] = bool(model_cfg.visual_encoder.use_cls_token)
        connector_config = cast(dict[str, Any], OmegaConf.to_container(model_cfg.connector))
        if connector_config.get("type") == "raw_patch" and not connector_config.get(
            "mm_posemb_size"
        ):
            # The factorized position table must cover the worst-case grid side
            # (a budget-long single-row strip), so default to the token budget.
            connector_config["mm_posemb_size"] = model_cfg.visual_encoder.max_soft_tokens
        # Audio pathway: only materialize an audio_config when enabled, so
        # vision-only models keep audio_config=None (no audio_connector built).
        audio_config = OmegaConf.to_container(model_cfg.audio) if model_cfg.audio.enabled else None
        hf_config = AutoConfig.from_pretrained(model_cfg.language_model.hf_name)
        if model_cfg.language_model.max_seq_length is None:
            model_cfg.language_model.max_seq_length = hf_config.max_position_embeddings
        language_config = hf_config.to_dict() | OmegaConf.to_container(model_cfg.language_model)
        tokenizer_name = (
            model_cfg.language_model.tokenizer_hf_name or model_cfg.language_model.hf_name
        )
        if model_cfg.visual_encoder.hf_name is None:
            # Encoder-free path: our own RawImageProcessor (variable resolution,
            # raw patches) + the LM's tokenizer. No AutoImageProcessor involved.
            image_processor = RawImageProcessor(
                patch_size=model_cfg.visual_encoder.patch_size,
                pooling_kernel_size=model_cfg.visual_encoder.pooling_kernel_size,
                max_soft_tokens=model_cfg.visual_encoder.max_soft_tokens,
                fixed_grid_size=model_cfg.visual_encoder.fixed_grid_size,
                pad_to_square=model_cfg.visual_encoder.pad_to_square,
                crop_to_square=model_cfg.visual_encoder.crop_to_square,
                square_pad_value=OmegaConf.to_container(model_cfg.visual_encoder.square_pad_value)
                if model_cfg.visual_encoder.square_pad_value is not None
                else None,
                image_mean=OmegaConf.to_container(model_cfg.visual_encoder.image_mean)
                if model_cfg.visual_encoder.image_mean is not None
                else None,
                image_std=OmegaConf.to_container(model_cfg.visual_encoder.image_std)
                if model_cfg.visual_encoder.image_std is not None
                else None,
            )
            tokenizer = AutoTokenizer.from_pretrained(
                tokenizer_name,
                trust_remote_code=True,
                use_fast=True,
                model_max_length=model_cfg.language_model.max_seq_length,
                padding_side=model_cfg.language_model.padding_side,
            )
            processor = VLMProcessor(image_processor=image_processor, tokenizer=tokenizer)
        else:
            processor = VLMProcessor.from_names(
                model_cfg.visual_encoder.hf_name,
                tokenizer_name,
                trust_remote_code=True,
                use_fast=True,
                model_max_length=model_cfg.language_model.max_seq_length,
                padding_side=model_cfg.language_model.padding_side,
            )
        attach_audio_feature_extractor(processor, audio_config)
        add_special_tokens(processor.tokenizer, model_cfg.language_model)
        VLMForCausalLM, VLMConfig = get_dynamic_vlm(model_cfg.language_model.hf_name)
        config = VLMConfig(
            vision_config=vision_config,
            connector_config=connector_config,
            audio_config=audio_config,
            lazy_load=True,
            **language_config,
        )
        # Structural Stage-1 integration fields must precede construction: the
        # causal model wraps Qwen rotary_emb with mixed 2D MRoPE in __init__.
        config.vision_distill_transplant = bool(transplant.enabled)
        config.native_image_rope = bool(model_cfg.native_image_rope)
        config.vision_distill_transplant_num_layers = int(transplant.num_layers)
        config.vision_distill_transplant_mrope_section = [int(x) for x in transplant.mrope_section]
        config.vision_distill_transplant_source = str(model_cfg.language_model.hf_name)
        config.vision_distill_transplant_applied = False
        config.vision_distill_continue = continued_distill_contract is not None
        config.vision_distill_continue_all_layers = bool(
            transplant.continue_distillation_all_layers
        )
        config.vision_distill_continue_exact_readout = bool(
            transplant.continue_distillation_exact_readout
        )
        config.vision_distill_freeze_visual_ffn = bool(transplant.freeze_visual_ffn)
        config.vision_distill_continue_weight = (
            float(transplant.distillation_weight) if continued_distill_contract is not None else 0.0
        )
        if continued_distill_contract is not None:
            config.vision_distill_continue_teacher_kind = continued_distill_contract["teacher_kind"]
            config.vision_distill_continue_teacher_name = continued_distill_contract["teacher_name"]
            config.vision_distill_continue_teacher_revision = continued_distill_contract[
                "teacher_revision"
            ]
            config.vision_distill_continue_teacher_dim = continued_distill_contract["teacher_dim"]
            config.vision_distill_continue_teacher_output_layer = continued_distill_contract[
                "teacher_output_layer"
            ]
            config.vision_distill_continue_max_patches = continued_distill_contract[
                "max_num_patches"
            ]
            config.vision_distill_continue_amplitude_weight = continued_distill_contract[
                "amplitude_weight"
            ]
            config.vision_distill_continue_direction_weight = continued_distill_contract[
                "direction_weight"
            ]
            config.vision_distill_continue_amplitude_loss = continued_distill_contract[
                "amplitude_loss"
            ]
            config.vision_distill_continue_smooth_l1_beta = continued_distill_contract[
                "smooth_l1_beta"
            ]
            config.vision_distill_continue_source_weights_sha256 = continued_distill_contract[
                "weights_sha256"
            ]
            config.vision_distill_continue_source_manifest_sha256 = continued_distill_contract[
                "manifest_sha256"
            ]
        # Visual-aux structural fields (spec 2026-06-06) must be on the config
        # BEFORE model construction — the causal __init__ builds the head from
        # them. Plain python types; they serialize into checkpoint config.json
        # (conversation_version pattern) so reloads rebuild the head.
        config.visual_aux_objective = str(model_cfg.visual_aux.objective)
        config.visual_aux_observation = str(model_cfg.visual_aux.observation)
        config.visual_aux_nextlat_delta = bool(model_cfg.visual_aux.nextlat_delta)
        config.visual_aux_nextlat_stop_current = bool(model_cfg.visual_aux.nextlat_stop_current)
        config.visual_aux_temperature = float(model_cfg.visual_aux.temperature)
        config.visual_aux_teacher_name = str(model_cfg.visual_aux.teacher_name)
        config.visual_aux_teacher_out_size = int(model_cfg.visual_aux.teacher_out_size)
        config.visual_aux_head_depth = int(model_cfg.visual_aux.head_depth)
        config.visual_aux_head_hidden = int(model_cfg.visual_aux.head_hidden)
        if (
            str(model_cfg.visual_aux.objective) in ("next_nce", "nextlat")
            and str(model_cfg.visual_aux.observation) == "clip"
        ):
            tcfg = AutoConfig.from_pretrained(model_cfg.visual_aux.teacher_name)
            tcfg = getattr(tcfg, "vision_config", tcfg)
            config.visual_aux_observation_dim = int(tcfg.hidden_size)
        else:
            config.visual_aux_observation_dim = int(config.hidden_size)
        # Visual-expert structural fields (spec 2026-06-14) must be on the config
        # BEFORE construction — the inner __init__ attaches the per-layer experts
        # from them. Plain types; they serialize into checkpoint config.json so
        # reloads rebuild the structure (visual_aux pattern). `visual_expert` is
        # the master switch; ffn/norm/attention toggle the three EVEv2-style
        # experts independently (ffn defaults True for back-compat with configs
        # that only set `enabled`).
        config.visual_expert = bool(model_cfg.visual_expert.enabled)
        config.visual_expert_ffn = bool(model_cfg.visual_expert.ffn)
        config.visual_expert_shared_down_projection = bool(
            model_cfg.visual_expert.shared_down_projection
        )
        config.visual_expert_dual_ffn = bool(model_cfg.visual_expert.dual_ffn)
        config.visual_expert_norm = bool(model_cfg.visual_expert.norm)
        role_separated_attention = bool(model_cfg.visual_expert.role_separated_attention)
        # A fresh Stage-1 C transplant must land before its caption-only writer
        # copy exists, otherwise the strict Stage-1 state-dict contract would
        # correctly reject those extra tensors. Install and initialize the copy
        # from the transplanted shared attention immediately after transplant.
        config.visual_expert_attention = bool(
            model_cfg.visual_expert.attention and not role_separated_attention
        )
        config.visual_expert_attention_shared_text_q = bool(
            model_cfg.visual_expert.attention_shared_text_q
        )
        config.visual_expert_attention_shared_text_k = bool(
            model_cfg.visual_expert.attention_shared_text_k
        )
        config.visual_expert_attention_shared_text_o = bool(
            model_cfg.visual_expert.attention_shared_text_o
        )
        config.visual_expert_role_separated_attention = False
        config.visual_expert_layers = (
            [int(x) for x in model_cfg.visual_expert.layers]
            if model_cfg.visual_expert.layers is not None
            else None
        )
        config.visual_expert_init_from_text = bool(model_cfg.visual_expert.init_from_text)
        config.visual_expert_write_before_read = bool(model_cfg.visual_expert.write_before_read)
        config.visual_expert_serialized_write_read = bool(
            model_cfg.visual_expert.serialized_write_read
        )
        config.visual_expert_message_only = bool(model_cfg.visual_expert.message_only)
        # Minimal image-only residual-basis bridge. Structural fields must be on
        # config before construction so the module + persistent layer hook are
        # rebuilt from saved checkpoints at inference.
        config.visual_residual_bridge = bool(model_cfg.visual_residual_bridge.enabled)
        config.visual_residual_bridge_layer = int(model_cfg.visual_residual_bridge.layer)
        # nepacap F1: vision-pathway routed LoRA — structural (the inner __init__
        # installs the adapters), on the config BEFORE construction so reloads rebuild
        # them. Image-token-routed low-rank delta on the SHARED weight (text pathway
        # untouched); the clean parameter-efficient comparison to the full-untie MoT.
        config.visual_expert_lora = bool(model_cfg.visual_lora.enabled)
        config.visual_lora_rank = int(model_cfg.visual_lora.rank)
        config.visual_lora_alpha = int(model_cfg.visual_lora.alpha)
        config.visual_lora_use_rslora = bool(model_cfg.visual_lora.use_rslora)
        config.visual_lora_condition_on_input = bool(model_cfg.visual_lora.condition_on_input)
        config.visual_lora_layers = (
            [int(x) for x in model_cfg.visual_lora.layers]
            if model_cfg.visual_lora.layers is not None
            else None
        )
        config.visual_lora_targets = [str(t) for t in model_cfg.visual_lora.targets]
        # All-layer text-row q_proj adapter used to isolate the causal read
        # interface. There are deliberately no target/layer selectors: every
        # decoder layer receives the same mechanism.
        config.text_query_lora = bool(model_cfg.text_query_lora.enabled)
        config.text_query_lora_rank = int(model_cfg.text_query_lora.rank)
        config.text_query_lora_alpha = int(model_cfg.text_query_lora.alpha)
        # Strict all-layer text-query <- image-value readout. This is structural
        # and must be installed before loading checkpoint shards.
        config.cross_modal_value_adapter = bool(model_cfg.cross_modal_value_adapter.enabled)
        config.cross_modal_value_adapter_rank = int(model_cfg.cross_modal_value_adapter.rank)
        config.cross_modal_value_adapter_alpha = int(model_cfg.cross_modal_value_adapter.alpha)
        config.cross_modal_value_query_conditioned = bool(
            model_cfg.cross_modal_value_adapter.query_conditioned
        )
        config.cross_modal_value_gate = bool(model_cfg.cross_modal_value_adapter.gated)
        config.cross_modal_logit_adapter = bool(model_cfg.cross_modal_value_adapter.logit_adapter)
        config.cross_modal_logit_rank = int(model_cfg.cross_modal_value_adapter.logit_rank)
        config.cross_modal_logit_alpha = int(model_cfg.cross_modal_value_adapter.logit_alpha)
        config.cross_modal_logit_headwise = bool(model_cfg.cross_modal_value_adapter.logit_headwise)
        config.cross_modal_correction_adapter = bool(model_cfg.cross_modal_value_adapter.correction)
        config.cross_modal_correction_rank = int(
            model_cfg.cross_modal_value_adapter.correction_rank
        )
        config.cross_modal_correction_alpha = int(
            model_cfg.cross_modal_value_adapter.correction_alpha
        )
        # Role-separated native reader: only text-query -> image-K/V edges see
        # the nonlinear view; image queries retain the exact Stage-1 protocol.
        config.edge_read_adapter = bool(model_cfg.edge_read_adapter.enabled)
        config.edge_read_adapter_rank = int(model_cfg.edge_read_adapter.rank)
        # Text-query reader with an independent image-only softmax and a
        # zero-init residual projection in one inclusive decoder-layer window.
        config.separate_image_reader = bool(model_cfg.separate_image_reader.enabled)
        reader_reuse_kv, reader_reuse_o = _separate_reader_projection_reuse(
            model_cfg.separate_image_reader
        )
        reader_start, reader_end = _separate_reader_layer_range(
            model_cfg.separate_image_reader,
            int(config.num_hidden_layers),
            flattened=False,
        )
        config.separate_image_reader_reuse_native_projections = reader_reuse_kv and reader_reuse_o
        config.separate_image_reader_reuse_native_kv = reader_reuse_kv
        config.separate_image_reader_reuse_native_o = reader_reuse_o
        config.separate_image_reader_start_layer = reader_start
        config.separate_image_reader_end_layer = reader_end
        config.separate_image_reader_gain_parameterization = (
            model_cfg.separate_image_reader.gain_parameterization
        )
        config.separate_image_reader_gain_init = model_cfg.separate_image_reader.gain_init
        config.separate_image_reader_o_init = model_cfg.separate_image_reader.o_init
        config.separate_image_reader_lr_multiplier = (
            model_cfg.separate_image_reader.reader_lr_multiplier
        )
        config.visual_parameter_lr_multiplier = model_cfg.separate_image_reader.visual_lr_multiplier
        # One-pass source routing over the existing Arm-E attention. The mode,
        # sparse top-k and initialization contract serialize with checkpoints.
        config.source_routed_attention_mode = source_routing_mode
        config.source_image_bias_init = source_routing.image_bias_init
        config.source_image_bias_lr_multiplier = source_routing.image_bias_lr_multiplier
        config.source_router_top_k = int(source_routing.top_k)
        config.source_router_init_std = float(source_routing.router_init_std)
        config.source_conditional_query_gate = bool(source_routing.conditional_query_gate)
        config.source_conditional_preserve_image_mass = bool(
            source_routing.conditional_preserve_image_mass
        )
        config.source_conditional_separate_sources = bool(
            source_routing.conditional_separate_sources
        )
        config.source_conditional_joint_mass = bool(source_routing.conditional_joint_mass)
        config.source_conditional_text_kv_image_read = bool(
            source_routing.conditional_text_kv_image_read
        )
        config.source_conditional_cross_layer_source = int(
            source_routing.conditional_cross_layer_source
        )
        config.source_conditional_precomputed_source = str(
            source_routing.conditional_precomputed_source
        )
        config.source_conditional_shared_reader_o = bool(source_routing.conditional_shared_reader_o)
        config.source_conditional_reuse_text_o = bool(source_routing.conditional_reuse_text_o)
        config.source_conditional_content_only_image_read = bool(
            source_routing.conditional_content_only_image_read
        )
        config.source_conditional_reuse_visual_o = bool(source_routing.conditional_reuse_visual_o)
        config.source_conditional_reuse_visual_q = bool(source_routing.conditional_reuse_visual_q)
        config.source_conditional_zero_output_scale = bool(
            source_routing.conditional_zero_output_scale
        )
        config.source_conditional_o_init_from_visual = bool(
            source_routing.conditional_o_init_from_visual
        )
        config.source_conditional_image_q_rank = int(source_routing.conditional_image_q_rank)
        config.source_conditional_image_q_full = bool(source_routing.conditional_image_q_full)
        config.source_conditional_image_temperature = bool(
            source_routing.conditional_image_temperature
        )
        # Learned image read depth (SMA-56): structural, serialized with checkpoints.
        config.read_depth_mix = bool(read_depth.enabled)
        config.read_depth_mix_separate_kv = bool(read_depth.separate_kv)
        config.read_depth_mix_init_bias = float(read_depth.init_bias)
        config.read_depth_mix_temperature = float(read_depth.temperature)
        config.read_depth_mix_init_depth = str(read_depth.init_depth)
        config.read_depth_mix_depth_norm = str(read_depth.depth_norm)
        config.read_depth_mix_stop_gradient = bool(read_depth.stop_gradient)
        config.read_depth_mix_granularity = str(read_depth.granularity)
        # Image-row router (Arm R): structural, serialized with checkpoints.
        config.image_depth_router = bool(image_router.enabled)
        config.image_depth_router_init_bias = float(image_router.init_bias)
        config.image_depth_router_gating = str(image_router.gating)
        # The self-distillation teacher's own parameters: structural, serialized.
        config.self_distill_teacher_norms = bool(model_cfg.self_distill.teacher_norms)
        config.self_distill_teacher_connector = bool(model_cfg.self_distill.teacher_connector)
        config.self_distill_second_pass_image_reader = bool(
            model_cfg.self_distill.second_pass_image_reader
        )
        config.self_distill_second_pass_separate_sources = bool(
            model_cfg.self_distill.second_pass_separate_sources
        )
        # Arm L's looped encoding pass: structural, serialized with checkpoints.
        # The loop's parameter set depends on iterations and fuse_layers, so both
        # must precede construction; loss_decay, sample_depth and eval_iterations
        # are set after it with the rest of the self-distillation dials.
        config.recursive_encode = bool(model_cfg.recursive_encode.enabled)
        config.recursive_encode_iterations = int(model_cfg.recursive_encode.iterations)
        config.recursive_encode_fuse_layers = [
            int(layer) for layer in model_cfg.recursive_encode.fuse_layers
        ]
        config.recursive_encode_iteration_embedding = bool(
            model_cfg.recursive_encode.iteration_embedding
        )
        # Ordinary globally-active LoRA. Structural fields must precede model
        # construction so checkpoints can reload their temporary training form.
        config.global_lora = bool(model_cfg.global_lora.enabled)
        config.global_lora_rank = int(model_cfg.global_lora.rank)
        config.global_lora_alpha = int(model_cfg.global_lora.alpha)
        config.global_lora_targets = [str(t) for t in model_cfg.global_lora.targets]
        # Audio port of nepacap F1: routed LoRA on the AUDIO soft tokens. Same
        # structural pattern (installed in the causal __init__, on the config BEFORE
        # construction so reloads rebuild it), routed by the per-token audio mask via
        # the shared _routed_lora_forward. No-op unless audio_lora.enabled.
        config.audio_expert_lora = bool(model_cfg.audio_lora.enabled)
        config.audio_lora_rank = int(model_cfg.audio_lora.rank)
        config.audio_lora_alpha = int(model_cfg.audio_lora.alpha)
        config.audio_lora_targets = [str(t) for t in model_cfg.audio_lora.targets]
        config.audio_lora_layers = (
            [int(x) for x in model_cfg.audio_lora.layers]
            if model_cfg.audio_lora.layers is not None
            else None
        )
        # nepacap F3: CapPa [MASK] token is a structural Parameter built in the causal
        # __init__ from cappa_parallel_fraction; on the config BEFORE construction so a
        # reload rebuilds it (learnable_query pattern). Serializes into config.json.
        config.cappa_parallel_fraction = float(model_cfg.cappa.parallel_fraction)
        config.deepstack_layers = list(model_cfg.deepstack_layers)
        config.arm_e_shared_ffn = bool(model_cfg.arm_e_shared_ffn)
        config.native_dual_image_stream = str(model_cfg.native_dual_image_stream)
        # Dual-stream construction validates this before vlm() refreshes the
        # runtime mask settings. Fresh HF backbone configs do not carry it.
        config.cross_modal_mask_mode = str(model_cfg.cross_modal_mask.mode)
        # Visual-prefix structural fields (spec 2026-06-14): on the config BEFORE
        # construction so the inner __init__/init_other_components build the stack
        # from them; serialized into checkpoint config.json so reloads rebuild it.
        config.visual_prefix = bool(model_cfg.visual_prefix.enabled)
        config.visual_prefix_depth = int(model_cfg.visual_prefix.depth)
        config.visual_prefix_heads = int(model_cfg.visual_prefix.heads)
        config.visual_prefix_intermediate = int(model_cfg.visual_prefix.intermediate)
        # Generation pathway structural fields (spec 2026-06-20): on the config
        # BEFORE construction so the causal __init__ builds the x-prediction head
        # + in-context timestep embedder from them; serialized into checkpoint
        # config.json so reloads rebuild them (visual_aux pattern).
        config.generation = bool(model_cfg.generation.enabled)
        config.generation_resolution = int(model_cfg.generation.resolution)
        config.generation_patch_size = int(model_cfg.generation.patch_size)
        config.generation_noise_scale = float(model_cfg.generation.noise_scale)
        config.generation_t_mu = float(model_cfg.generation.t_mu)
        config.generation_t_sigma = float(model_cfg.generation.t_sigma)
        config.generation_sample_steps = int(model_cfg.generation.sample_steps)
        config.generation_cfg_scale = float(model_cfg.generation.cfg_scale)
        config.generation_label_drop = float(model_cfg.generation.label_drop)
        config.generation_independent_embed = bool(model_cfg.generation.independent_embed)
        config.generation_embed_patch_size = int(model_cfg.generation.embed_patch_size)
        config.generation_embed_posemb_size = int(model_cfg.generation.embed_posemb_size)
        config.generation_embed_bottleneck_dim = int(model_cfg.generation.embed_bottleneck_dim)
        config.generation_perceptual_enabled = bool(model_cfg.generation.perceptual_enabled)
        config.generation_perceptual_lpips_weight = float(
            model_cfg.generation.perceptual_lpips_weight
        )
        config.generation_perceptual_dino_weight = float(
            model_cfg.generation.perceptual_dino_weight
        )
        config.generation_perceptual_lpips_net = str(model_cfg.generation.perceptual_lpips_net)
        config.generation_perceptual_dino_model = str(model_cfg.generation.perceptual_dino_model)
        config.generation_perceptual_resize = int(model_cfg.generation.perceptual_resize)
        config.generation_perceptual_t_gate = float(model_cfg.generation.perceptual_t_gate)
        config.generation_perceptual_warmup_steps = int(
            model_cfg.generation.perceptual_warmup_steps
        )
        config.generation_rope_2d = bool(model_cfg.generation.rope_2d)
        config.generation_patch_stats = bool(model_cfg.generation.patch_stats)
        # Seeds the per-rank generation draws (VLM._generation_rng).
        config.generation_seed = int(trainer_cfg.seed)
        # Visual-distill structural fields (spec 2026-06-21) must be on the
        # config BEFORE construction — the causal __init__ builds the projection
        # head from them. Plain types; they serialize into checkpoint config.json
        # (visual_aux pattern) so reloads rebuild the head. The frozen teacher is
        # attached AFTER construction (it is not a checkpoint-persisted module).
        config.visual_distill = bool(model_cfg.visual_distill.enabled)
        config.visual_distill_method = str(model_cfg.visual_distill.method)
        config.visual_distill_native_stage1_recipe = bool(
            model_cfg.visual_distill.native_stage1_recipe
        )
        config.visual_distill_native_layerwise_weight = float(
            model_cfg.visual_distill.layerwise_weight
        )
        config.visual_distill_teacher_kind = str(model_cfg.visual_distill.teacher_kind)
        config.visual_distill_teacher_name = str(model_cfg.visual_distill.teacher_name)
        config.visual_distill_teacher_revision = model_cfg.visual_distill.teacher_revision
        config.visual_distill_interface_checkpoint = model_cfg.visual_distill.interface_checkpoint
        config.visual_distill_interface_stats = model_cfg.visual_distill.interface_stats
        config.visual_distill_teacher_output_layer = int(
            model_cfg.visual_distill.teacher_output_layer
        )
        config.visual_distill_layers = (
            [int(x) for x in model_cfg.visual_distill.layers]
            if model_cfg.visual_distill.layers is not None
            else None
        )
        config.visual_distill_head_hidden = int(model_cfg.visual_distill.head_hidden)
        config.visual_distill_loss = str(model_cfg.visual_distill.loss)
        config.visual_distill_teacher_out_size = int(model_cfg.visual_distill.teacher_out_size)
        config.behavior_distill = bool(model_cfg.behavior_distill.enabled)
        config.behavior_distill_teacher_kind = str(model_cfg.behavior_distill.teacher_kind)
        config.behavior_distill_teacher_name = str(model_cfg.behavior_distill.teacher_name)
        config.behavior_distill_teacher_out_size = int(model_cfg.behavior_distill.teacher_out_size)
        config.behavior_distill_teacher_output_layer = int(
            model_cfg.behavior_distill.teacher_output_layer
        )
        config.behavior_distill_interface_checkpoint = (
            model_cfg.behavior_distill.interface_checkpoint
        )
        config.behavior_distill_corruption = str(model_cfg.behavior_distill.corruption)
        config.behavior_distill_eps = float(model_cfg.behavior_distill.eps)
        config.visual_effect_distill = bool(visual_effect.enabled)
        config.visual_effect_teacher_checkpoint = visual_effect.teacher_checkpoint
        config.visual_effect_weight = float(visual_effect.weight)
        config.visual_effect_null_pixel_value = float(visual_effect.null_pixel_value)
        config.visual_effect_loss_chunk_size = int(visual_effect.loss_chunk_size)
        config.visual_credit_ce = bool(visual_credit.enabled)
        config.visual_credit_teacher_checkpoint = visual_credit.teacher_checkpoint
        config.visual_credit_loss_chunk_size = int(visual_credit.loss_chunk_size)
        config.kv_interface_distill = bool(kv_distill.enabled)
        config.kv_interface_teacher_checkpoint = kv_distill.teacher_checkpoint
        config.kv_interface_layers = [int(layer) for layer in kv_distill.layers]
        config.kv_interface_weight = float(kv_distill.weight)
        config.kv_interface_k_weight = float(kv_distill.k_weight)
        config.kv_interface_v_weight = float(kv_distill.v_weight)
        config.kv_interface_eps = float(kv_distill.eps)
        config.attention_routing_distill = bool(routing_distill.enabled)
        config.attention_routing_teacher_checkpoint = routing_distill.teacher_checkpoint
        config.attention_routing_distill_weight = float(routing_distill.weight)
        config.attention_routing_margin_weight = float(routing_distill.margin_weight)
        config.attention_routing_distill_max_queries = int(routing_distill.max_queries_per_sample)
        config.attention_routing_distill_huber_delta = float(routing_distill.huber_delta)
        config.attention_routing_message_weight = float(routing_distill.message_weight)
        config.attention_routing_message_content_weight = float(
            routing_distill.message_content_weight
        )
        config.attention_routing_message_content_centered = bool(
            routing_distill.message_content_centered
        )
        config.attention_routing_message_content_vector_weight = float(
            routing_distill.message_content_vector_weight
        )
        config.attention_routing_message_content_target_scale = float(
            routing_distill.message_content_target_scale
        )
        config.attention_routing_message_null_preservation_weight = float(
            routing_distill.message_null_preservation_weight
        )
        config.attention_routing_message_null_reference_checkpoint = (
            routing_distill.message_null_reference_checkpoint
        )
        config.attention_routing_message_null_reference_weight = float(
            routing_distill.message_null_reference_weight
        )
        config.attention_routing_distribution_weight = float(routing_distill.distribution_weight)
        config.attention_routing_logit_weight = float(routing_distill.logit_weight)
        config.attention_routing_visual_evidence_weight = float(
            routing_distill.visual_evidence_weight
        )
        config.attention_routing_visual_target_weight = float(routing_distill.visual_target_weight)
        config.attention_routing_visual_weighted_kl_weight = float(
            routing_distill.visual_weighted_kl_weight
        )
        config.attention_routing_visual_intervention_kl_weight = float(
            routing_distill.visual_intervention_kl_weight
        )
        config.attention_routing_caption_ce_weight = float(routing_distill.caption_ce_weight)
        config.attention_routing_message_amplitude_weight = float(
            routing_distill.message_amplitude_weight
        )
        config.attention_routing_message_huber_delta = float(routing_distill.message_huber_delta)
        config.attention_routing_message_amplitude_eps = float(
            routing_distill.message_amplitude_eps
        )
        config.attention_routing_message_cosine_eps = float(routing_distill.message_cosine_eps)
        if model_cfg.behavior_distill.enabled:
            if model_cfg.behavior_distill.interface_checkpoint is None:
                raise ValueError("behavior_distill.enabled requires interface_checkpoint")
            if model_cfg.behavior_distill.corruption != "shuffle":
                raise ValueError("behavior_distill currently supports corruption='shuffle' only")
        # Anti-collapse dials (see docs/model-invariants.md "Anti-collapse distillation"): flattened onto the
        # config so the head reads them via getattr at build (visual_aux pattern).
        # All default OFF -> bit-identical to the plain per-patch cosine distill.
        config.visual_distill_debias_target = bool(model_cfg.visual_distill.debias_target)
        config.visual_distill_debias_momentum = float(model_cfg.visual_distill.debias_momentum)
        config.visual_distill_debias_std = bool(model_cfg.visual_distill.debias_std)
        config.visual_distill_rkd_dist_weight = float(model_cfg.visual_distill.rkd_dist_weight)
        config.visual_distill_rkd_angle_weight = float(model_cfg.visual_distill.rkd_angle_weight)
        config.visual_distill_rkd_angle_triplets = int(model_cfg.visual_distill.rkd_angle_triplets)
        config.visual_distill_vicreg_var_weight = float(model_cfg.visual_distill.vicreg_var_weight)
        config.visual_distill_vicreg_cov_weight = float(model_cfg.visual_distill.vicreg_cov_weight)
        config.visual_distill_vicreg_gamma = float(model_cfg.visual_distill.vicreg_gamma)
        config.visual_distill_ac_warmup_steps = int(model_cfg.visual_distill.ac_warmup_steps)
        config.visual_distill_mgd_weight = float(model_cfg.visual_distill.mgd_weight)
        config.visual_distill_mgd_beta = float(model_cfg.visual_distill.mgd_beta)
        config.visual_distill_sigreg_weight = float(model_cfg.visual_distill.sigreg_weight)
        config.visual_distill_sigreg_dirs = int(model_cfg.visual_distill.sigreg_dirs)
        config.visual_distill_sigreg_knots = int(model_cfg.visual_distill.sigreg_knots)
        config.visual_distill_sigreg_warmup_steps = int(
            model_cfg.visual_distill.sigreg_warmup_steps
        )
        # Learnable-query structural fields (BREEN port, spec 2026-06-24): on the
        # config BEFORE construction so the causal __init__ builds the query
        # Parameter from them; serialized into checkpoint config.json (visual_aux
        # pattern) so reloads rebuild it with the right shape. enabled=False ->
        # no Parameter (bit-identical baseline).
        config.learnable_query = bool(model_cfg.learnable_query.enabled)
        config.learnable_query_num_query = int(model_cfg.learnable_query.num_query)
        config.learnable_query_placement = str(model_cfg.learnable_query.placement)
        # Per-expert sigmoid gate flag (BREEN). On the config before construction
        # so install_visual_experts builds the gate Linears (serialized).
        config.visual_expert_gate = bool(model_cfg.visual_expert.gate)
        # Teacher feature dim must be known BEFORE construction (the head's
        # output width) — read it from the teacher's config (tiny JSON; the full
        # weights load once later in attach_distill_teacher). Serialized so
        # reloads rebuild the head with the right width without the teacher.
        if model_cfg.visual_distill.enabled:
            if str(model_cfg.visual_distill.method) == "preinterface":
                tcfg = AutoConfig.from_pretrained(model_cfg.visual_distill.teacher_name)
                tcfg = getattr(tcfg, "vision_config", tcfg)
                config.visual_distill_teacher_dim = int(tcfg.hidden_size)
            elif model_cfg.visual_distill.interface_checkpoint is not None:
                config.visual_distill_teacher_dim = int(config.hidden_size)
            elif str(model_cfg.visual_distill.teacher_kind) in ("clip", "siglip", "siglip2"):
                tcfg = AutoConfig.from_pretrained(
                    model_cfg.visual_distill.teacher_name,
                    revision=model_cfg.visual_distill.teacher_revision,
                )
                tcfg = getattr(tcfg, "vision_config", tcfg)
                config.visual_distill_teacher_dim = int(tcfg.hidden_size)
            else:  # vae
                from diffusers import AutoencoderKL  # pyright: ignore[reportMissingImports]

                config.visual_distill_teacher_dim = int(
                    AutoencoderKL.load_config(model_cfg.visual_distill.teacher_name)[
                        "latent_channels"
                    ]
                )
        else:
            config.visual_distill_teacher_dim = 0
        model = VLMForCausalLM.from_pretrained(
            model_cfg.language_model.hf_name,
            config=config,
            trust_remote_code=True,
            dtype=torch.bfloat16
            if trainer_cfg.bf16
            else torch.float16
            if trainer_cfg.fp16
            else torch.float32,
            attn_implementation=trainer_cfg.attn_implementation,
        )
        _resize_token_embeddings(model, processor.tokenizer)
        if model_cfg.native_image_rope and not transplant.enabled:
            # A train-only distill head must not change the matched raw-patch
            # stem initialization by consuming the global CPU RNG first.
            with torch.random.fork_rng(devices=[]):
                torch.random.default_generator.manual_seed(int(trainer_cfg.seed))
                model.model.init_other_components()
        else:
            model.model.init_other_components()
        if transplant.enabled:
            if transplant.checkpoint is None:
                raise ValueError(
                    "vision_distill_transplant.checkpoint is required for a fresh base-LM build"
                )
            from .models.vision_distill_student import transplant_vision_distill_checkpoint

            provenance = transplant_vision_distill_checkpoint(
                model,
                transplant.checkpoint,
                num_layers=int(transplant.num_layers),
                expected_source=str(model_cfg.language_model.hf_name),
            )
            if continued_distill_contract is not None:
                from .models.vision_distill_student import (
                    initialize_continued_distill_projection,
                )

                initialize_continued_distill_projection(model, transplant.checkpoint)
            log.info(
                "Transplanted Stage-1 patch projection + Qwen layers 0..%d from %s (sha256=%s).",
                int(transplant.num_layers) - 1,
                provenance["checkpoint"],
                provenance["weights_sha256"],
            )
        if role_separated_attention:
            from .models.modeling_vlm import (
                install_role_separated_attention,
                install_visual_experts,
            )

            # ``from_pretrained`` may copy the supplied config, so mutating only
            # the local ``config`` object leaves the live/saved model config at
            # the construction-time false values. Then the writer modules exist
            # but forward() never installs their image-row mask, silently making
            # the role-separated path a no-op. Flip both objects before install;
            # model.config is the runtime and checkpoint source of truth.
            for installed_config in (config, model.config):
                installed_config.visual_expert_attention = True
                installed_config.visual_expert_role_separated_attention = True
            # The model is materialized here, so deepcopy initializes every
            # image-writer projection exactly from the post-transplant reader.
            install_visual_experts(model.model, model.config)
            install_role_separated_attention(model.model, model.config)
        if getattr(config, "visual_residual_bridge", False):
            from .models.modeling_vlm import init_visual_residual_bridge

            init_visual_residual_bridge(model)
        # Exact-interface native arm: initialize the caption reader from the
        # known-working CLIP control, not from the untouched base LM. The CLIP
        # tower/connector remain teacher-only; only matching language-model
        # tensors cross this boundary. Otherwise the same target rows are fed to
        # a different jointly-adapted LM and are not caption-readable.
        interface_checkpoint = getattr(config, "visual_distill_interface_checkpoint", None)
        if interface_checkpoint is None:
            interface_checkpoint = getattr(config, "behavior_distill_interface_checkpoint", None)
        if interface_checkpoint is not None:
            from pathlib import Path

            from safetensors import safe_open

            weights = Path(interface_checkpoint) / "model.safetensors"
            prefixes = ("model.embed_tokens.", "model.layers.", "model.norm.", "lm_head.")
            with safe_open(weights, framework="pt", device="cpu") as handle:
                state = {
                    key: handle.get_tensor(key) for key in handle.keys() if key.startswith(prefixes)
                }
            expected = {
                key
                for key in model.state_dict()
                if key.startswith(prefixes) and ".lora_" not in key
            }
            if set(state) != expected:
                raise ValueError(
                    "interface checkpoint language-model contract mismatch: "
                    f"missing={sorted(expected - set(state))[:8]}, "
                    f"unexpected={sorted(set(state) - expected)[:8]}"
                )
            result = model.load_state_dict(state, strict=False)
            if result.unexpected_keys:
                raise ValueError(
                    f"unexpected interface language-model keys: {result.unexpected_keys[:8]}"
                )
            log.info(
                "Initialized native LM trunk from known-working interface checkpoint %s (%d tensors).",
                interface_checkpoint,
                len(state),
            )
        # Missing interface parameters on fresh HF loads must not retain meta
        # materialization garbage. Reloads preserve the learned map instead.
        dual = getattr(model.model, "dual_image_stream", None)
        if dual is not None:
            dual.reset_parameters()
        # Fresh-build only: copy each text FFN's weights into its visual expert
        # AFTER the HF backbone weights are loaded (Mono-InternVL init-from-LLM).
        # Reloads skip this — the checkpoint already carries trained experts.
        if (
            getattr(config, "visual_expert", False)
            and config.visual_expert_init_from_text
            and not transplant.enabled
        ):
            from .models.modeling_vlm import init_visual_experts_from_text

            init_visual_experts_from_text(model.model)
        # Fresh-build only: near-identity init for the per-expert sigmoid gates
        # (BREEN). Reloads carry trained gates. No-op when gates are off.
        if getattr(config, "visual_expert", False) and getattr(config, "visual_expert_gate", False):
            from .models.modeling_vlm import init_visual_expert_gates

            init_visual_expert_gates(model.model)
        # Fresh-build only: materialize + randn-init the learnable query Parameter
        # (BREEN). from_pretrained leaves this missing key uninitialized (NaN);
        # reloads carry the trained queries. No-op when learnable_query is off.
        if getattr(config, "learnable_query", False):
            from .models.modeling_vlm import init_learnable_query

            init_learnable_query(model)
        # nepacap F1 (+ audio port): fresh-build only — Kaiming-A / zero-B init the
        # routed LoRA adapters (missing keys in the base checkpoint; to_empty garbage
        # otherwise). Reloads carry trained A/B and skip this. init_visual_lora walks
        # model._visual_routed_modules, which install_audio_lora appends its audio
        # adapters onto too, so the SAME init covers both the vision and audio LoRA.
        # No-op when neither routed LoRA is on.
        if (
            getattr(config, "visual_expert_lora", False)
            or getattr(config, "audio_expert_lora", False)
            or getattr(config, "global_lora", False)
            or getattr(config, "text_query_lora", False)
            or getattr(config, "cross_modal_value_adapter", False)
            or getattr(config, "edge_read_adapter", False)
            or getattr(config, "separate_image_reader", False)
            or str(getattr(config, "source_routed_attention_mode", "none")) != "none"
        ):
            from .models.modeling_vlm import (
                init_cross_modal_correction_adapters,
                init_cross_modal_logit_adapters,
                init_cross_modal_value_adapters,
                init_cross_modal_value_gates,
                init_edge_read_adapters,
                init_global_lora,
                init_separate_image_readers,
                init_source_routed_attention,
                init_text_query_lora,
            )

            _init_fresh_visual_lora(model)
            init_global_lora(model.model)
            init_text_query_lora(model.model)
            init_cross_modal_value_adapters(model.model)
            init_cross_modal_value_gates(model.model)
            init_cross_modal_logit_adapters(model.model)
            init_cross_modal_correction_adapters(model.model)
            init_edge_read_adapters(model.model)
            init_separate_image_readers(model.model)
            init_source_routed_attention(model.model)
            edge_read_initial_checkpoint = model_cfg.edge_read_adapter.initial_checkpoint
            if edge_read_initial_checkpoint is not None:
                from .models.modeling_vlm import load_edge_read_adapter_payload

                payload = torch.load(
                    edge_read_initial_checkpoint, map_location="cpu", weights_only=True
                )
                load_edge_read_adapter_payload(model.model, payload)
                model.config.edge_read_adapter_source = str(edge_read_initial_checkpoint)
        # Fresh-build only: the read-depth logits are missing keys; start them at
        # their configured identity-like bias. Reloads carry the learned weights.
        if getattr(config, "read_depth_mix", False):
            from .models.modeling_vlm import init_read_depth_mix

            init_read_depth_mix(model.model)
        if getattr(config, "image_depth_router", False):
            from .models.modeling_vlm import init_image_depth_router

            init_image_depth_router(model.model)
        # Fresh-build only: the teacher norms start as the (transplanted) LM's gains
        # and the connector and the second-pass reader's W_O as zero; reloads carry
        # the trained values.
        if (
            getattr(config, "self_distill_teacher_norms", False)
            or getattr(config, "self_distill_teacher_connector", False)
            or getattr(config, "self_distill_second_pass_image_reader", False)
        ):
            from .models.modeling_vlm import init_self_distill_teacher

            init_self_distill_teacher(model.model)
        # Fresh-build only: Arm L's loop starts writing nothing (zero connector
        # outputs, zero iteration embeddings), so iteration 1 is exactly Arm P's
        # encoding pass; reloads carry the trained values.
        if getattr(config, "recursive_encode", False):
            from .models.modeling_vlm import init_recursive_encoder

            init_recursive_encoder(model.model)
        # nepacap F3: fresh-build only — set the CapPa [MASK] token to the mean input
        # embedding (missing key otherwise). Reloads carry the trained token. No-op off.
        if float(getattr(config, "cappa_parallel_fraction", 0.0) or 0.0) > 0.0:
            from .models.modeling_vlm import init_cappa_mask_token

            init_cappa_mask_token(model)
        # Fresh-build only: re-init the visual-distill head's anti-collapse EMA
        # buffers (debias_mean/var/inited, _ac_step). from_pretrained leaves these
        # buffers as `to_empty` garbage (missing keys; _init_weights never touches
        # buffers) — a garbage-truthy `debias_inited` makes the EMA subtract an
        # uninitialized (Inf) mean -> NaN cosine -> every microbatch skipped.
        # Reloads carry the trained buffers and skip this. No-op when off.
        if getattr(config, "visual_distill", False):
            from .models.modeling_vlm import init_visual_distill_buffers

            init_visual_distill_buffers(model)
        # Fresh-build only: transplant a pretrained ViT conv patch-embed into the
        # connector's "warm tokenizer" stem (spec 2026-06-22, encoder-free
        # catch-up). Reloads skip this — the checkpoint carries the trained stem.
        init_patch_stem_from_encoder(model, model_cfg)
        # Fresh-build only: zero the generation x-prediction head (DiT zero
        # final layer) AFTER weights load — reloads carry the trained head.
        if getattr(config, "generation", False):
            model.init_generation_modules()
        # E1 causal control (spec 2026-06-18): destroy the pretrained text prior
        # by re-initializing ONLY the LM backbone (embeddings, decoder layers,
        # final norm, untied lm_head) to the config initializer — connector and
        # vision params keep their fresh init. Tests whether, with no cheap prior
        # to ride, the native model is forced to condition on the image.
        if bool(getattr(model_cfg.language_model, "random_init", False)):
            inner = model.model
            lm_mods = [inner.embed_tokens, inner.norm, *list(inner.layers)]

            # transformers 5.x init.normal_/ones_/zeros_ SKIP any tensor flagged
            # _is_hf_initialized=True (which every from_pretrained param carries),
            # so a bare .apply(_init_weights) is a silent no-op. Clear the flag on
            # the targeted LM tensors first so the re-init actually overwrites them.
            def _reinit(mod: Any) -> None:
                for t in (*mod.parameters(recurse=True), *mod.buffers(recurse=True)):
                    t._is_hf_initialized = False
                mod.apply(model._init_weights)

            for mod in lm_mods:
                _reinit(mod)
            if not bool(getattr(model.config, "tie_word_embeddings", False)):
                _reinit(model.lm_head)
            log.warning(
                "random_init=True: LM backbone re-initialized — pretrained text "
                "prior DESTROYED (connector/vision preserved). E1 causal control."
            )
        # Prepared initial weights (PORTAL inits, cross-wired N2 models) go in last,
        # over every other initialization.
        if model_cfg.init_state is not None:
            from .utils.init_state import apply_init_state

            applied = apply_init_state(model, model_cfg.init_state)
            model.config.init_state = str(model_cfg.init_state)
            model.config.init_state_sha256 = applied["sha256"]
        model.config.lazy_load = False

    # Behavior distillation is non-structural but must self-describe both fresh
    # builds and reloads before the off-tree teacher is attached.
    behavior_cfg = model_cfg.behavior_distill
    if behavior_cfg.enabled:
        if behavior_cfg.interface_checkpoint is None:
            raise ValueError("behavior_distill.enabled requires interface_checkpoint")
        if behavior_cfg.corruption != "shuffle":
            raise ValueError("behavior_distill currently supports corruption='shuffle' only")
        if model_cfg.visual_encoder.hf_name is not None or model_cfg.connector.type != "raw_patch":
            raise ValueError("behavior_distill requires the native/raw-patch model path")
        if trainer_cfg.unfreeze.train_language_model:
            raise ValueError("behavior_distill requires the checkpoint reader to remain frozen")
    model.config.behavior_distill = bool(behavior_cfg.enabled)
    model.config.behavior_distill_teacher_kind = str(behavior_cfg.teacher_kind)
    model.config.behavior_distill_teacher_name = str(behavior_cfg.teacher_name)
    model.config.behavior_distill_teacher_out_size = int(behavior_cfg.teacher_out_size)
    model.config.behavior_distill_teacher_output_layer = int(behavior_cfg.teacher_output_layer)
    model.config.behavior_distill_interface_checkpoint = behavior_cfg.interface_checkpoint
    model.config.behavior_distill_corruption = str(behavior_cfg.corruption)
    model.config.behavior_distill_eps = float(behavior_cfg.eps)
    language_anchor_cfg = model_cfg.language_anchor
    if language_anchor_cfg.enabled:
        if model_cfg.visual_encoder.hf_name is not None:
            raise ValueError("language_anchor requires the encoder-free model path")
        if not trainer_cfg.visual_alignment_only:
            raise ValueError(
                "language_anchor requires trainer.visual_alignment_only=true so the "
                "shared Qwen reader remains immutable"
            )
        if int(trainer_cfg.visual_alignment_preserve_layers) != 0:
            raise ValueError(
                "language_anchor uses the same objective at every layer and requires "
                "trainer.visual_alignment_preserve_layers=0"
            )
        if language_anchor_cfg.weight <= 0 or language_anchor_cfg.temperature <= 0:
            raise ValueError("language_anchor weight and temperature must be positive")
        if language_anchor_cfg.caption_ce_weight < 0 or language_anchor_cfg.max_tokens <= 0:
            raise ValueError("language_anchor caption_ce_weight must be >= 0 and max_tokens > 0")
    model.config.language_anchor = bool(language_anchor_cfg.enabled)
    model.config.language_anchor_weight = float(language_anchor_cfg.weight)
    model.config.language_anchor_temperature = float(language_anchor_cfg.temperature)
    model.config.language_anchor_caption_ce_weight = float(language_anchor_cfg.caption_ce_weight)
    model.config.language_anchor_max_tokens = int(language_anchor_cfg.max_tokens)
    model.config.language_anchor_teacher_name = str(language_anchor_cfg.teacher_name)
    model.config.language_anchor_excluded_token_ids = sorted(
        {int(token) for token in getattr(processor.tokenizer, "all_special_ids", [])}
    )
    model.config.reverse_native_alignment = bool(reverse_native.enabled)
    model.config.reverse_native_teacher_checkpoint = reverse_native.teacher_checkpoint
    model.config.visual_effect_distill = bool(visual_effect.enabled)
    model.config.visual_effect_teacher_checkpoint = visual_effect.teacher_checkpoint
    model.config.visual_effect_weight = float(visual_effect.weight)
    model.config.visual_effect_null_pixel_value = float(visual_effect.null_pixel_value)
    model.config.visual_effect_loss_chunk_size = int(visual_effect.loss_chunk_size)
    model.config.visual_credit_ce = bool(visual_credit.enabled)
    model.config.visual_credit_teacher_checkpoint = visual_credit.teacher_checkpoint
    model.config.visual_credit_loss_chunk_size = int(visual_credit.loss_chunk_size)
    final_token = model_cfg.final_token_distill
    model.config.final_token_distill = bool(final_token.enabled)
    model.config.final_token_teacher_checkpoint = final_token.teacher_checkpoint
    model.config.final_token_distill_weight = float(final_token.weight)
    model.config.final_token_loss_chunk_size = int(final_token.loss_chunk_size)
    model.config.kv_interface_distill = bool(kv_distill.enabled)
    model.config.kv_interface_teacher_checkpoint = kv_distill.teacher_checkpoint
    model.config.kv_interface_layers = [int(layer) for layer in kv_distill.layers]
    model.config.kv_interface_weight = float(kv_distill.weight)
    model.config.kv_interface_k_weight = float(kv_distill.k_weight)
    model.config.kv_interface_v_weight = float(kv_distill.v_weight)
    model.config.kv_interface_eps = float(kv_distill.eps)
    model.config.attention_routing_distill = bool(routing_distill.enabled)
    model.config.attention_routing_teacher_checkpoint = routing_distill.teacher_checkpoint
    model.config.attention_routing_distill_weight = float(routing_distill.weight)
    model.config.attention_routing_margin_weight = float(routing_distill.margin_weight)
    model.config.attention_routing_distill_max_queries = int(routing_distill.max_queries_per_sample)
    model.config.attention_routing_distill_huber_delta = float(routing_distill.huber_delta)
    model.config.attention_routing_message_weight = float(routing_distill.message_weight)
    model.config.attention_routing_message_content_weight = float(
        routing_distill.message_content_weight
    )
    model.config.attention_routing_message_content_centered = bool(
        routing_distill.message_content_centered
    )
    model.config.attention_routing_message_content_vector_weight = float(
        routing_distill.message_content_vector_weight
    )
    model.config.attention_routing_message_content_target_scale = float(
        routing_distill.message_content_target_scale
    )
    model.config.attention_routing_message_null_preservation_weight = float(
        routing_distill.message_null_preservation_weight
    )
    model.config.attention_routing_message_null_reference_checkpoint = (
        routing_distill.message_null_reference_checkpoint
    )
    model.config.attention_routing_message_null_reference_weight = float(
        routing_distill.message_null_reference_weight
    )
    model.config.attention_routing_distribution_weight = float(routing_distill.distribution_weight)
    model.config.attention_routing_logit_weight = float(routing_distill.logit_weight)
    model.config.attention_routing_visual_evidence_weight = float(
        routing_distill.visual_evidence_weight
    )
    model.config.attention_routing_visual_target_weight = float(
        routing_distill.visual_target_weight
    )
    model.config.attention_routing_visual_weighted_kl_weight = float(
        routing_distill.visual_weighted_kl_weight
    )
    model.config.attention_routing_visual_intervention_kl_weight = float(
        routing_distill.visual_intervention_kl_weight
    )
    model.config.attention_routing_caption_ce_weight = float(routing_distill.caption_ce_weight)
    model.config.attention_routing_message_amplitude_weight = float(
        routing_distill.message_amplitude_weight
    )
    model.config.attention_routing_message_huber_delta = float(routing_distill.message_huber_delta)
    model.config.attention_routing_message_amplitude_eps = float(
        routing_distill.message_amplitude_eps
    )
    model.config.attention_routing_message_cosine_eps = float(routing_distill.message_cosine_eps)
    if kv_distill.enabled:
        bad_layers = [
            layer for layer in model.config.kv_interface_layers if layer > len(model.model.layers)
        ]
        if bad_layers:
            raise ValueError(
                f"K/V interface layers {bad_layers} exceed decoder depth {len(model.model.layers)}"
            )

    # Visual distillation is native (encoder-free / raw-patch) ONLY: the loss
    # reconstructs each image from its raw patches and indexes per-image
    # image_position_ids (compute_distill_loss -> distill_positions[k]). A
    # classic encoder-backed model provides images + image_sizes but NO
    # image_position_ids, so distill_positions is None and the loss crashes the
    # moment an image block appears. Fail loud at load (both build paths) — the
    # head is structurally present whenever visual_distill is enabled.
    if (
        bool(getattr(model.config, "visual_distill", False))
        or bool(getattr(model.config, "behavior_distill", False))
    ) and (getattr(model.model, "vision_model", None) is not None):
        raise ValueError(
            "model.visual_distill.enabled requires the encoder-free / raw-patch "
            "path (visual_encoder.hf_name=null), but this checkpoint is "
            "encoder-backed (has a vision_model) — classic encoders don't carry "
            "the per-patch image_position_ids the distill loss indexes. Use a "
            "native (encoder-free) model or disable visual_distill"
        )

    # Custom 2D RoPE wraps a stock Qwen buffer while the model is constructed on
    # the meta device. Materialize it deterministically after from_pretrained;
    # cloning the meta buffer and relying on to_empty would leave random memory.
    from .models.gen_rope import initialize_mrope_frequencies

    initialized_ropes = initialize_mrope_frequencies(model)
    if initialized_ropes:
        log.info(f"Initialized {initialized_ropes} deterministic 2D RoPE buffer(s).")

    # Frozen distill teacher (spec 2026-06-21): attach on both build paths,
    # AFTER the head exists. Off the module tree -> not in .parameters() below.
    model.config.visual_distill_freeze_head = bool(model_cfg.visual_distill.freeze_head)
    model.config.visual_distill_native_layerwise_weight = float(
        model_cfg.visual_distill.layerwise_weight
    )
    # Snapshot before attaching any other off-tree teacher so deepcopy does not
    # recursively duplicate those training-only models.
    attach_attention_routing_null_reference(model)
    attach_distill_teacher(model)
    attach_continued_distill_teacher(
        model,
        torch.bfloat16
        if trainer_cfg.bf16
        else torch.float16
        if trainer_cfg.fp16
        else torch.float32,
    )
    if model_cfg.generation.enabled and model_cfg.generation.perceptual_enabled:
        # Build the perceptual nets now: they used to load only after the
        # perceptual warmup, so a missing lpips or DINOv2 cache killed the run
        # at step 1001 instead of at load.
        from .models.gen_perceptual import preload_perceptual_nets

        preload_perceptual_nets(
            str(model_cfg.generation.perceptual_lpips_net),
            str(model_cfg.generation.perceptual_dino_model),
            float(model_cfg.generation.perceptual_dino_weight),
        )
    # Self-describing: the precision the frozen teacher targets were computed in.
    model.config.teacher_compute = str(trainer_cfg.teacher_compute)
    for box in ("_distill_teacher", "_continued_distill_teacher"):
        for teacher in getattr(model, box, None) or ():
            teacher.set_compute(model.config.teacher_compute)
    # The template and CE chunk size train() copies onto the config, known here
    # already so the teacher checks below also hold on a fresh build (not only on
    # reloads of a checkpoint whose config carries them).
    model.config.conversation_version = str(trainer_cfg.version)
    model.config.loss_chunk_size = int(trainer_cfg.loss_chunk_size)
    attach_reverse_native_teacher(model)
    attach_visual_effect_teacher(model, processor)
    attach_visual_credit_teacher(model, processor)
    attach_final_token_teacher(model, processor)
    attach_language_anchor_teacher(model)
    attach_kv_interface_teacher(model)
    attach_attention_routing_teacher(model)

    # Optimization controls are refreshed for both fresh builds and resumes;
    # inference semantics (gain parameterization and bias mode) stay checkpoint-owned.
    model.config.separate_image_reader_lr_multiplier = (
        model_cfg.separate_image_reader.reader_lr_multiplier
    )
    model.config.visual_parameter_lr_multiplier = (
        model_cfg.separate_image_reader.visual_lr_multiplier
    )
    model.config.source_image_bias_lr_multiplier = source_routing.image_bias_lr_multiplier
    if bool(getattr(model.config, "read_depth_mix", False)) != bool(read_depth.enabled):
        raise ValueError(
            "model.read_depth_mix.enabled differs from the checkpoint's read-depth structure"
        )
    model.config.read_depth_mix_lr = float(read_depth.lr)
    # Image self-retention is a training loss; its settings follow the run config.
    model.config.image_self_retention = bool(self_retention.enabled)
    model.config.image_self_retention_target = str(self_retention.target)
    model.config.image_self_retention_layer = str(self_retention.layer)
    model.config.image_self_retention_weight = float(self_retention.weight)
    model.config.image_self_retention_amplitude_weight = float(self_retention.amplitude_weight)
    model.config.image_self_retention_direction_weight = float(self_retention.direction_weight)
    model.config.image_self_retention_smooth_l1_beta = float(self_retention.smooth_l1_beta)
    if bool(getattr(model.config, "image_depth_router", False)) != bool(image_router.enabled):
        raise ValueError(
            "model.image_depth_router.enabled differs from the checkpoint's router structure"
        )
    if image_router.enabled and str(
        getattr(model.config, "image_depth_router_gating", "hard") or "hard"
    ) != str(image_router.gating):
        raise ValueError(
            "model.image_depth_router.gating differs from the checkpoint's router structure"
        )
    # The router penalty and self-distillation are training losses; their
    # settings follow the run config.
    model.config.image_depth_router_penalty_weight = float(image_router.penalty_weight)
    model.config.image_depth_router_penalty_start = float(image_router.penalty_start)
    model.config.image_depth_router_penalty_ramp = float(image_router.penalty_ramp)
    model.config.image_depth_router_schedule_steps = int(trainer_cfg.max_steps)
    model.config.image_depth_router_temperature_end = float(image_router.temperature_end)
    model.config.image_depth_router_anneal_start = float(image_router.anneal_start)
    model.config.image_depth_router_anneal_end = float(image_router.anneal_end)
    model.config.image_depth_router_straight_through = bool(image_router.straight_through)
    model.config.image_depth_router_grad_floor = float(image_router.grad_floor)
    model.config.image_depth_router_soft_keys = bool(image_router.soft_keys)
    layer_weights = [float(weight) for weight in image_router.penalty_layer_weights]
    router = getattr(model.model, "image_depth_router", None)
    if layer_weights and router is not None and len(layer_weights) != router.num_layers:
        raise ValueError(
            f"model.image_depth_router.penalty_layer_weights lists {len(layer_weights)} "
            f"weights for {router.num_layers} routed layers"
        )
    model.config.image_depth_router_penalty_layer_weights = layer_weights
    model.config.image_depth_router_blind_alarm_logs = int(image_router.blind_alarm_logs)
    for option in (
        "teacher_norms",
        "teacher_connector",
        "second_pass_image_reader",
        "second_pass_separate_sources",
    ):
        if bool(getattr(model.config, f"self_distill_{option}", False)) != bool(
            getattr(self_distill, option)
        ):
            raise ValueError(
                f"model.self_distill.{option} differs from the checkpoint's teacher structure"
            )
    model.config.self_distill = bool(self_distill.enabled)
    model.config.self_distill_two_pass_ce_weight = float(self_distill.two_pass_ce_weight)
    model.config.self_distill_kl_weight = float(self_distill.kl_weight)
    model.config.self_distill_single_pass_ce = bool(self_distill.single_pass_ce)
    # The P early-read split changes what the second pass computes, at inference too,
    # so a checkpoint carries it (config.json) and a run cannot change it on reload.
    for option in ("second_pass_text_image_cut_layers", "second_pass_image_insert_layer"):
        field = f"self_distill_{option}"
        wanted = int(getattr(self_distill, option))
        held = getattr(model.config, field, None)
        if held is not None and int(held) != wanted:
            raise ValueError(f"model.self_distill.{option} differs from the checkpoint's {held}")
        setattr(model.config, field, wanted)
    if self_distill.enabled:
        from .models.modeling_vlm import self_distill_early_read_layers

        cut, _ = self_distill_early_read_layers(model.config)
        if cut >= len(model.model.layers):
            raise ValueError(
                f"model.self_distill.second_pass_text_image_cut_layers={cut} must lie inside "
                f"the {len(model.model.layers)}-layer stack"
            )
    recursive_encode = model_cfg.recursive_encode
    # A checkpoint older than Arm L carries none of these keys, so every comparison
    # falls back to the dataclass default and an off loop stays off.
    if bool(getattr(model.config, "recursive_encode", False)) != bool(recursive_encode.enabled):
        raise ValueError(
            "model.recursive_encode.enabled differs from the checkpoint's loop structure"
        )
    if bool(recursive_encode.enabled):
        structure = {
            "iterations": int(getattr(model.config, "recursive_encode_iterations", 1)),
            "iteration_embedding": bool(
                getattr(model.config, "recursive_encode_iteration_embedding", True)
            ),
            "fuse_layers": [
                int(layer) for layer in getattr(model.config, "recursive_encode_fuse_layers", [])
            ],
        }
        wanted = {
            "iterations": int(recursive_encode.iterations),
            "iteration_embedding": bool(recursive_encode.iteration_embedding),
            "fuse_layers": [int(layer) for layer in recursive_encode.fuse_layers],
        }
        for option, value in wanted.items():
            if structure[option] != value:
                raise ValueError(
                    f"model.recursive_encode.{option} differs from the checkpoint's loop structure"
                )
    model.config.recursive_encode_loss_decay = float(recursive_encode.loss_decay)
    model.config.recursive_encode_sample_depth = bool(recursive_encode.sample_depth)
    model.config.recursive_encode_eval_iterations = int(recursive_encode.eval_iterations)
    log.info(model.config)

    total_params = sum(p.numel() for p in model.parameters())
    from .train.set_trainable import format_param_count

    log.info(f"Model loaded: {model_cfg.name} ({format_param_count(total_params)} parameters)")
    log.info("Model loaded successfully")
    return model, processor


def _checkpoint_global_step(checkpoint: str) -> int:
    """Optimizer step recorded in an HF checkpoint's trainer_state.json."""
    state_path = Path(checkpoint) / "trainer_state.json"
    if not state_path.is_file():
        raise FileNotFoundError(f"resume checkpoint has no trainer_state.json: {checkpoint}")
    return int(json.loads(state_path.read_text())["global_step"])


def _train_vision_distill(cfg: AppConfig, training_args: Any) -> None:
    """Build the isolated Stage-1 graph before any tokenizer/full-VLM loading."""
    vd = cfg.model.visual_distill
    source = str(cfg.model.language_model.hf_name)
    errors = []
    if not vd.enabled:
        errors.append("model.visual_distill.enabled must be true")
    if vd.teacher_kind != "siglip2":
        errors.append("teacher_kind must be siglip2")
    if str(vd.teacher_name) != "google/siglip2-so400m-patch16-naflex":
        errors.append("teacher_name must be google/siglip2-so400m-patch16-naflex")
    if str(vd.teacher_revision) != "cc24074f717b612951c2dead130904ab9b65a81e":
        errors.append("teacher_revision must be the approved immutable SigLIP2 revision")
    if int(vd.teacher_output_layer) != -1:
        errors.append("teacher_output_layer must be -1 (last_hidden_state)")
    arm = str(vd.arm).upper()
    if arm not in {"A", "B", "C", "C_COPY", "C_COPY_LORA", "D", "E", "LORA"}:
        errors.append("visual_distill.arm must be A, B, C, C_COPY, C_COPY_LORA, D, E, or LORA")
    visual_attention_initialization = str(vd.visual_attention_initialization).lower()
    if visual_attention_initialization not in {"copy", "random"}:
        errors.append("visual_distill.visual_attention_initialization must be copy or random")
    if arm != "E" and visual_attention_initialization != "copy":
        errors.append("random visual attention initialization requires visual_distill.arm=E")
    if arm != "E" and bool(vd.visual_attention_train_norms):
        errors.append("visual_distill.visual_attention_train_norms requires visual_distill.arm=E")
    if arm != "E" and bool(vd.visual_attention_shared_text_k):
        errors.append("visual_distill.visual_attention_shared_text_k requires visual_distill.arm=E")
    if arm != "E" and bool(vd.visual_attention_shared_text_o):
        errors.append("visual_distill.visual_attention_shared_text_o requires visual_distill.arm=E")
    if bool(vd.visual_attention_shared_text_k) and bool(vd.visual_attention_shared_text_o):
        errors.append("visual attention cannot share both text K and text O")
    if bool(vd.write_before_read) and arm not in {"C", "C_COPY", "C_COPY_LORA"}:
        errors.append("visual_distill.write_before_read requires ARM C/C_COPY/C_COPY_LORA")
    if bool(vd.message_only) and not bool(vd.write_before_read):
        errors.append("visual_distill.message_only requires write_before_read")
    if bool(vd.shared_down_projection) and arm != "C_COPY":
        errors.append("visual_distill.shared_down_projection requires ARM C_COPY")
    if bool(vd.shared_down_projection) and (bool(vd.write_before_read) or bool(vd.message_only)):
        errors.append("visual_distill.shared_down_projection requires the ordinary block schedule")
    if vd.initialization_checkpoint and not bool(vd.shared_down_projection):
        errors.append("visual_distill.initialization_checkpoint is only for shared_down_projection")
    if source not in QWEN3_STAGE1_SOURCES:
        errors.append(f"language_model.hf_name must be one of {', '.join(QWEN3_STAGE1_SOURCES)}")
    elif int(vd.num_source_layers) != _qwen_depth(source):
        errors.append(
            f"visual_distill.num_source_layers must be {_qwen_depth(source)}, the depth of {source}"
        )
    elif float(vd.layerwise_weight) > 0 and _qwen_depth(source) != 28:
        # Layerwise targets pair student blocks 1..27 with SigLIP2's 27 blocks; a
        # deeper student needs a depth mapping that has not been chosen yet.
        errors.append("visual_distill.layerwise_weight > 0 is defined only for 28-layer students")
    if int(training_args.max_steps) <= 0:
        errors.append("trainer.max_steps must be > 0")
    if cfg.dataset.type not in (
        "dcvlm_wds",
        "energon",
        "imagenet",
        "vision_distill_mix",
        "hf_stream_mix",
    ):
        errors.append(
            "dataset.type must be dcvlm_wds, energon, imagenet, vision_distill_mix, or hf_stream_mix"
        )
    if cfg.dataset.type == "hf_stream_mix":
        if not cfg.dataset.stream_sources:
            errors.append("dataset.stream_sources must configure at least one image source")
        if int(training_args.dataloader_num_workers) != 0:
            errors.append("hf_stream_mix sets workers per source; trainer.dataloader_num_workers=0")
    if cfg.dataset.type == "energon" and str(cfg.dataset.wds_path or "").strip("/") not in {
        "yiming/encoder-recap-clean-v1",
        "msc://azure/data/yiming/encoder-recap-clean-v1",
    }:
        errors.append("dataset.wds_path must be the approved encoder-recap-clean-v1 prefix")
    if cfg.dataset.type == "imagenet" and not cfg.dataset.path:
        errors.append("dataset.path must point to the ImageNet root")
    if cfg.dataset.type == "dcvlm_wds" and not cfg.dataset.wds_path:
        errors.append("dataset.wds_path must point to the local DCVLM shard subset")
    if cfg.dataset.type == "vision_distill_mix":
        sources = dict(cfg.dataset.sources or {})
        if not sources:
            errors.append("dataset.sources must configure at least one image source")
        unknown_sources = sorted(set(sources) - {"imagenet", "dcvlm", "cc12m"})
        if unknown_sources:
            errors.append(f"dataset.sources has unsupported keys: {unknown_sources}")
        if any(not str(path).strip() for path in sources.values()):
            errors.append("dataset.sources paths must be nonempty")
    if vd.amplitude_loss not in ("smooth_l1", "mse"):
        errors.append("visual_distill.amplitude_loss must be smooth_l1 or mse")
    teacher_stats_mode = str(vd.teacher_stats_mode)
    if teacher_stats_mode not in {"none", "fixed_target", "online_symmetric"}:
        errors.append("teacher_stats_mode must be none, fixed_target, or online_symmetric")
    if teacher_stats_mode == "fixed_target" and vd.teacher_stats is None:
        errors.append("fixed_target teacher statistics require teacher_stats")
    if teacher_stats_mode != "fixed_target" and vd.teacher_stats is not None:
        errors.append("teacher_stats require teacher_stats_mode=fixed_target")
    if not 0 <= float(vd.teacher_stats_momentum) < 1:
        errors.append("teacher_stats_momentum must be in [0, 1)")
    if float(vd.teacher_stats_eps) <= 0:
        errors.append("teacher_stats_eps must be positive")
    if str(vd.layerwise_alignment) not in {"fixed", "monotone_latent"}:
        errors.append("visual_distill.layerwise_alignment must be fixed or monotone_latent")
    if bool(vd.shared_readout_deep_supervision) and float(vd.layerwise_weight) > 0:
        errors.append(
            "visual_distill shared-readout deep supervision and layerwise_weight are "
            "mutually exclusive"
        )
    stage1_projector = str(vd.stage1_projector).lower()
    if stage1_projector not in {"linear", "unic_lp", "dune_tp"}:
        errors.append("visual_distill.stage1_projector must be linear, unic_lp, or dune_tp")
    attention_distill_weight = float(vd.attention_distill_weight)
    value_relation_distill_weight = float(vd.value_relation_distill_weight)
    if attention_distill_weight < 0 or value_relation_distill_weight < 0:
        errors.append("visual_distill attention weights must be nonnegative")
    if value_relation_distill_weight > 0 and attention_distill_weight == 0:
        errors.append("value_relation_distill_weight requires attention_distill_weight")
    if attention_distill_weight > 0 and (arm != "E" or visual_attention_initialization != "copy"):
        errors.append("attention distillation requires copied ARM-E visual attention")
    auxiliary_objectives = sum(
        (
            float(vd.layerwise_weight) > 0,
            bool(vd.shared_readout_deep_supervision),
            stage1_projector != "linear",
            attention_distill_weight > 0,
        )
    )
    if auxiliary_objectives > 1:
        errors.append(
            "layerwise, shared-readout, UNIC/DUNE projector, and attention "
            "distillation objectives are mutually exclusive"
        )
    if cfg.model.language_model.random_init and cfg.model.language_model.random_init_ffn:
        errors.append("language_model.random_init and random_init_ffn are mutually exclusive")
    if arm in {"LORA", "C_COPY_LORA"}:
        allowed_lora_targets = {
            "q_proj",
            "k_proj",
            "v_proj",
            "o_proj",
            "gate_proj",
            "up_proj",
            "down_proj",
        }
        if int(vd.lora_rank) <= 0 or int(vd.lora_alpha) <= 0:
            errors.append("visual_distill LoRA rank and alpha must be positive")
        targets = [str(target) for target in vd.lora_targets]
        if arm == "LORA" and (set(targets) != allowed_lora_targets or len(targets) != 7):
            errors.append("visual_distill LoRA must target q/k/v/o and gate/up/down exactly once")
        if arm == "C_COPY_LORA" and targets != ["q_proj", "k_proj"]:
            errors.append("visual_distill C_COPY_LORA must target q_proj and k_proj exactly once")
    if (
        cfg.model.behavior_distill.enabled
        or cfg.model.generation.enabled
        or cfg.model.visual_aux.objective != "none"
    ):
        errors.append("text/behavior/generation objectives are incompatible")
    if errors:
        raise ValueError("invalid vision_distill configuration: " + "; ".join(errors))

    from .data.dcvlm_distill import (
        DCVLM_RESUME_POLICY,
        MIXTURE_RESUME_POLICY,
        build_dcvlm_vision_distill_loader,
        dcvlm_dataset_provenance,
        resumed_stream_seed,
    )
    from .data.energon_dataset import build_energon_train_loader
    from .data.energon_wds import wds_dataset_provenance
    from .data.imagenet_distill import ImageNetVisionDistillDataset
    from .data.vision_distill_mixture import build_balanced_vision_distill_loader
    from .models.vision_distill_student import VisionDistillStudent
    from .models.visual_distill import VisualDistillTeacher
    from .train.run_metadata import RunMetadataCallback
    from .train.train import _resolve_auto_resume_checkpoint, resume_reaches_max_steps
    from .train.vision_distill_trainer import (
        VisionDistillTrainer,
        validate_vision_distill_manifest,
    )
    from .train.vlm_trainer import (
        EnergonStateCallback,
        MilestoneSaveCallback,
        TrainingSegmentCallback,
        parse_training_segment_steps,
        restore_energon_state,
    )

    # The student, its trainable set and its image source come from
    # model.vision_distill and dataset.*; vision_distill_config.json records them.
    log.warning(
        "Stage-1 vision distillation ignores model.visual_encoder, model.connector and "
        "trainer.unfreeze; the student and its trainable set come from model.vision_distill"
    )

    teacher = VisualDistillTeacher(
        kind=str(vd.teacher_kind),
        name=str(vd.teacher_name),
        out_size=int(vd.teacher_out_size),
        output_layer=int(vd.teacher_output_layer),
        revision=vd.teacher_revision,
    )
    teacher.set_compute(str(cfg.trainer.teacher_compute))
    teacher_config = teacher.model.config
    if int(teacher_config.patch_size) != 16 or int(teacher.feature_dim) != 1152:
        raise ValueError(
            "vision_distill requires SigLIP2 patch16/hidden1152, got "
            f"patch_size={teacher_config.patch_size}, hidden={teacher.feature_dim}"
        )
    teacher_side = 0  # NaFlex grids are carried per image in spatial_shapes.
    teacher_mean = teacher_std = None
    teacher_stats_sha256 = None
    teacher_stats_path = str(vd.teacher_stats) if vd.teacher_stats else None
    if teacher_stats_path is not None:
        import hashlib
        import json

        stats = torch.load(teacher_stats_path, map_location="cpu", weights_only=True)
        if not isinstance(stats, dict) or not {"mean", "std", "metadata"} <= set(stats):
            raise ValueError("teacher_stats must contain mean, std, and metadata")
        teacher_mean, teacher_std = stats["mean"], stats["std"]
        metadata = stats["metadata"]
        expected_metadata = {
            "teacher_kind": str(vd.teacher_kind),
            "teacher_name": str(vd.teacher_name),
            "teacher_output_layer": int(vd.teacher_output_layer),
            "teacher_out_size": int(vd.teacher_out_size),
            "drop_cls": str(vd.teacher_kind) == "clip",
            "patch_grid": [teacher_side, teacher_side],
            "feature_dim": int(teacher.feature_dim),
        }
        changed = sorted(
            key for key, value in expected_metadata.items() if metadata.get(key) != value
        )
        if changed:
            raise ValueError(f"teacher_stats metadata mismatch at: {changed}")
        if teacher_mean.shape != (teacher.feature_dim,) or teacher_std.shape != (
            teacher.feature_dim,
        ):
            raise ValueError(f"teacher_stats mean/std must have shape ({teacher.feature_dim},)")
        digest = hashlib.sha256()
        digest.update(teacher_mean.float().contiguous().numpy().tobytes())
        digest.update(teacher_std.float().contiguous().numpy().tobytes())
        digest.update(json.dumps(metadata, sort_keys=True).encode())
        teacher_stats_sha256 = digest.hexdigest()
        log.info(
            "Using fixed teacher feature normalization from %s (sha256=%s)",
            teacher_stats_path,
            teacher_stats_sha256,
        )
    attn = str(cfg.trainer.attn_implementation or "flash_attention_2")
    if attn not in ("sdpa", "eager"):
        raise ValueError(
            f"vision_distill dynamic padding requires sdpa|eager attention, got {attn}"
        )
    model = VisionDistillStudent.from_qwen_pretrained(
        source,
        teacher=teacher,
        num_source_layers=int(vd.num_source_layers),
        arm=str(vd.arm),
        visual_attention_initialization=visual_attention_initialization,
        visual_attention_train_norms=bool(vd.visual_attention_train_norms),
        visual_attention_shared_text_q=bool(vd.visual_attention_shared_text_q),
        visual_attention_shared_text_k=bool(vd.visual_attention_shared_text_k),
        visual_attention_shared_text_o=bool(vd.visual_attention_shared_text_o),
        shared_down_projection=bool(vd.shared_down_projection),
        train_support_projections=bool(
            vd.shared_down_projection and not vd.initialization_checkpoint
        ),
        write_before_read=bool(vd.write_before_read),
        message_only=bool(vd.message_only),
        random_init=bool(cfg.model.language_model.random_init),
        random_init_ffn=bool(cfg.model.language_model.random_init_ffn),
        amplitude_weight=float(vd.amplitude_weight),
        direction_weight=float(vd.direction_weight),
        amplitude_loss=str(vd.amplitude_loss),
        smooth_l1_beta=float(vd.smooth_l1_beta),
        teacher_mean=teacher_mean,
        teacher_std=teacher_std,
        teacher_stats_mode=teacher_stats_mode,
        teacher_stats_momentum=float(vd.teacher_stats_momentum),
        teacher_stats_eps=float(vd.teacher_stats_eps),
        visualization_steps=int(vd.visualization_steps),
        visualization_images=int(vd.visualization_images),
        lora_rank=int(vd.lora_rank),
        lora_alpha=int(vd.lora_alpha),
        lora_use_rslora=bool(vd.lora_use_rslora),
        lora_targets=[str(target) for target in vd.lora_targets],
        layerwise_weight=float(vd.layerwise_weight),
        final_loss_weight=float(vd.final_loss_weight),
        layerwise_target=str(vd.layerwise_target),
        layerwise_warmup_steps=int(vd.layerwise_warmup_steps),
        layerwise_alignment=str(vd.layerwise_alignment),
        shared_readout_deep_supervision=bool(vd.shared_readout_deep_supervision),
        stage1_projector=stage1_projector,
        attention_distill_weight=attention_distill_weight,
        value_relation_distill_weight=value_relation_distill_weight,
        patch_relation_weight=float(vd.patch_relation_weight),
        isolated_stem_init=bool(vd.isolated_stem_init),
        attn_implementation=attn,
    )
    shared_down_initialization = None
    if vd.initialization_checkpoint:
        from .models.vision_distill_student import initialize_shared_down_from_stage1

        shared_down_initialization = initialize_shared_down_from_stage1(
            model, vd.initialization_checkpoint
        )
    import hashlib
    import json

    trainable = model.trainable_contract()
    trainable_names_sha256 = hashlib.sha256(
        json.dumps(trainable["trainable_parameter_names"], separators=(",", ":")).encode()
    ).hexdigest()
    is_energon = cfg.dataset.type == "energon"
    is_dcvlm = cfg.dataset.type == "dcvlm_wds"
    is_mixture = cfg.dataset.type == "vision_distill_mix"
    is_hf_mix = cfg.dataset.type == "hf_stream_mix"
    train_dataset = (
        None
        if is_energon or is_dcvlm or is_mixture or is_hf_mix
        else ImageNetVisionDistillDataset(cfg.dataset.path)
    )
    mixture_loader = None
    mixture_contract = None
    stream_topology = None
    stream_sources: list[Any] = []

    def validate_dcvlm_subset(provenance: dict[str, Any]) -> None:
        expected_subset = {
            "declared_name": "dcvlm_baseline_flat_shuffled",
            "declared_shard_count": 10_752,
            "declared_sample_count": 103_985_276,
            "declared_globally_shuffled": True,
            "available_shard_count": 1_000,
            "available_first_shard": 0,
            "available_last_shard": 999,
        }
        changed = sorted(
            key for key, value in expected_subset.items() if provenance.get(key) != value
        )
        if changed:
            raise ValueError(f"DCVLM local subset changed at: {changed}")

    # Same resolver as Stage-2: a requeue skips half-written saves and the
    # evaluation-only checkpoint-0.
    resume = training_args.resume_from_checkpoint or _resolve_auto_resume_checkpoint(
        training_args.output_dir,
        weights_only_resume_supported=not (training_args.deepspeed or training_args.fsdp),
        energon=is_energon,
    )
    if resume_reaches_max_steps(resume, int(training_args.max_steps)):
        log.warning(
            f"{resume} already reached max_steps={training_args.max_steps}; the run is "
            "finished, so there is nothing to train and nothing is saved"
        )
        return
    # Streaming sources keep no data cursor: reseed them from the resumed step so
    # a requeue draws a fresh shuffle instead of replaying the stream head.
    resume_step = _checkpoint_global_step(resume) if resume else 0
    stream_seed = resumed_stream_seed(int(training_args.seed), resume_step)
    if (is_dcvlm or is_mixture) and resume_step:
        log.info(
            "Resuming streaming vision-distill at step %d with stream seed %d",
            resume_step,
            stream_seed,
        )
    if is_energon:
        dataset_provenance = wds_dataset_provenance(str(cfg.dataset.wds_path))
        if (
            dataset_provenance["shard_count"] != 705
            or dataset_provenance["published_sample_count"] != 7_046_382
        ):
            raise ValueError(
                "encoder-recap publication changed from the approved 705 shards / 7,046,382 samples"
            )
        dataset_name = "msc://azure/data/yiming/encoder-recap-clean-v1"
        caption_field = "gpt_caption"
    elif is_dcvlm:
        dataset_provenance = dcvlm_dataset_provenance(str(cfg.dataset.wds_path))
        validate_dcvlm_subset(dataset_provenance)
        dataset_name = str(Path(str(cfg.dataset.wds_path)).resolve())
        caption_field = None
    elif is_mixture:
        mixture_loader, dataset_provenance, mixture_contract = build_balanced_vision_distill_loader(
            {str(name): str(path) for name, path in dict(cfg.dataset.sources or {}).items()},
            batch_size=int(training_args.per_device_train_batch_size),
            num_workers=int(cfg.dataset.num_workers),
            shard_shuffle_size=int(cfg.dataset.shuffle_buffer_size),
            seed=stream_seed,
            total_micro_batches_per_rank=int(training_args.max_steps)
            * int(training_args.gradient_accumulation_steps),
            world_size=int(training_args.world_size),
            start_micro_batch=resume_step * int(training_args.gradient_accumulation_steps),
        )
        if "dcvlm" in dataset_provenance["sources"]:
            validate_dcvlm_subset(dataset_provenance["sources"]["dcvlm"])
        dataset_name = "equal-image:" + "+".join(mixture_contract["source_order"])
        caption_field = None
    elif is_hf_mix:
        from .data.hf_stream_distill import (
            build_stream_mix_loader,
            load_stream_state,
            stream_sources_from_config,
        )

        stream_sources = stream_sources_from_config(
            dict(cfg.dataset.stream_sources or {}), int(cfg.dataset.shuffle_buffer_size)
        )
        # The stream state in the checkpoint resumes every source where it stopped,
        # so the base seed is kept instead of reseeding from the resumed step.
        stream_payload = (
            load_stream_state(resume, int(training_args.process_index)) if resume else None
        )
        mixture_loader, dataset_provenance, mixture_contract, stream_topology = (
            build_stream_mix_loader(
                stream_sources,
                batch_size=int(training_args.per_device_train_batch_size),
                seed=int(training_args.seed),
                total_micro_batches_per_rank=int(training_args.max_steps)
                * int(training_args.gradient_accumulation_steps),
                exclusion_hashes=cfg.dataset.exclusion_hashes,
                exclusion_hashes_sha256=cfg.dataset.exclusion_hashes_sha256,
                max_connections_per_rank=int(cfg.dataset.max_stream_connections_per_rank),
                exclusion_radius=int(cfg.dataset.exclusion_hamming_radius),
                start_state=stream_payload["loader_state"] if stream_payload else None,
            )
        )
        if stream_payload is not None:
            if stream_payload["topology"] != stream_topology:
                raise RuntimeError(
                    f"stream resume topology changed: checkpoint {stream_payload['topology']}, "
                    f"run {stream_topology}"
                )
            expected = resume_step * int(training_args.gradient_accumulation_steps)
            if int(stream_payload["loader_state"]["micro_batches"]) != expected:
                raise RuntimeError(
                    f"{resume} stream state is at microbatch "
                    f"{stream_payload['loader_state']['micro_batches']}, expected {expected}"
                )
        dataset_name = "hf-stream:" + "+".join(mixture_contract["source_order"])
        caption_field = None
    else:
        assert train_dataset is not None
        dataset_root = Path(str(cfg.dataset.path)).resolve()
        dataset_provenance = {
            "kind": "imagenet-1k-train",
            "root": str(dataset_root),
            "class_count": 1_000,
            "sample_count": len(train_dataset),
        }
        dataset_name = str(dataset_root)
        caption_field = None
    if not (is_energon or is_dcvlm or is_mixture or is_hf_mix):
        log.warning(
            f"dataset.num_workers={cfg.dataset.num_workers} is unused for the map-style "
            "ImageNet source; trainer.dataloader_num_workers="
            f"{training_args.dataloader_num_workers} sets its loader workers"
        )
    training_contract = {
        "optim": str(training_args.optim),
        "language_model_lr": float(training_args.language_model_lr),
        "connector_lr": float(training_args.connector_lr),
        "language_model_wd": float(training_args.language_model_wd),
        "connector_wd": float(training_args.connector_wd),
        "max_steps": int(training_args.max_steps),
        "warmup_steps": int(training_args.get_warmup_steps(training_args.max_steps)),
        "lr_scheduler_type": str(training_args.lr_scheduler_type),
        "per_device_train_batch_size": int(training_args.per_device_train_batch_size),
        "gradient_accumulation_steps": int(training_args.gradient_accumulation_steps),
        "bf16": bool(training_args.bf16),
        "fp16": bool(training_args.fp16),
        "tf32": training_args.tf32,
        "seed": int(training_args.seed),
        "world_size": int(training_args.world_size),
        "dataset_num_workers": (
            sum(source.workers for source in stream_sources)
            if is_hf_mix
            else int(cfg.dataset.num_workers)
            if is_energon or is_dcvlm or is_mixture
            else int(training_args.dataloader_num_workers)
        ),
        "shuffle_buffer_size": int(cfg.dataset.shuffle_buffer_size),
        "max_samples_per_sequence": cfg.dataset.max_samples_per_sequence,
    }
    model.vision_distill_manifest = {
        "source": source,
        "source_revision": getattr(model.config, "_commit_hash", None),
        "random_init": model.arm == "B",
        "random_init_ffn": False,
        "schema": 3 if model.arm in {"LORA", "C_COPY_LORA"} else 2,
        "arm": model.arm,
        "visual_attention_initialization": model.visual_attention_initialization,
        "visual_attention_train_norms": model.visual_attention_train_norms,
        "visual_attention_shared_text_q": model.visual_attention_shared_text_q,
        "visual_attention_shared_text_k": model.visual_attention_shared_text_k,
        "visual_attention_shared_text_o": model.visual_attention_shared_text_o,
        "visual_expert_write_before_read": bool(model.write_before_read),
        "visual_expert_message_only": bool(model.message_only),
        "visual_expert_shared_down_projection": bool(model.shared_down_projection),
        "train_support_projections": bool(model.train_support_projections),
        "shared_down_initialization": shared_down_initialization,
        "visual_expert_state_dict_schema": (
            "canonical_vlm_v1" if model.arm in {"C", "C_COPY", "C_COPY_LORA", "D", "E"} else None
        ),
        "adapter_state_dict_schema": (
            "routed_lora_v1" if model.arm in {"LORA", "C_COPY_LORA"} else None
        ),
        "visual_lora": (
            {
                "rank": int(vd.lora_rank),
                "alpha": int(vd.lora_alpha),
                "use_rslora": bool(vd.lora_use_rslora),
                "scaling": "alpha/sqrt(rank)" if vd.lora_use_rslora else "alpha/rank",
                "targets": [str(target) for target in vd.lora_targets],
                "layers": list(range(int(vd.num_source_layers))),
                "routing": "tokenwise_visual_mask",
                "zero_b_init": True,
                "base_weights_frozen": True,
            }
            if model.arm in {"LORA", "C_COPY_LORA"}
            else None
        ),
        "num_source_layers": int(vd.num_source_layers),
        "teacher_kind": str(vd.teacher_kind),
        "teacher_name": str(vd.teacher_name),
        "teacher_revision": vd.teacher_revision,
        "teacher_target": "last_hidden_state",
        "teacher_output_layer": int(vd.teacher_output_layer),
        "teacher_out_size": int(vd.teacher_out_size),
        "teacher_dim": int(teacher.feature_dim),
        "amplitude_weight": float(vd.amplitude_weight),
        "direction_weight": float(vd.direction_weight),
        "amplitude_loss": str(vd.amplitude_loss),
        "smooth_l1_beta": float(vd.smooth_l1_beta),
        "attention": attn,
        "mrope_section": [24, 20, 20],
        "geometry": "transformers.Siglip2ImageProcessor",
        "patch_size": 16,
        "max_num_patches": 256,
        "normalization": {"mean": [0.5, 0.5, 0.5], "std": [0.5, 0.5, 0.5]},
        "student_input_normalization": "raw_rgb_[0,1]",
        "teacher_input_normalization": "siglip2_mean_std_0.5",
        "padding_policy": "right_pad_to_256_excluded_from_attention_loss_metrics",
        "dataset": dataset_name,
        "caption_field": caption_field,
        "objective": "distillation_only",
        "trainable_parameter_count": trainable["trainable_parameter_count"],
        "trainable_parameter_names_sha256": trainable_names_sha256,
        "dataset_provenance": dataset_provenance,
        "training_contract": training_contract,
    }
    if mixture_contract is not None:
        model.vision_distill_manifest["dataset_mixture"] = mixture_contract
    if model.stem_init_differs_from_legacy:
        # Recorded only when it changes the stem/head draw, so manifests of runs
        # whose initialization is unchanged still match on resume.
        model.vision_distill_manifest["stem_head_init"] = "drawn_before_optional_modules"
    if int(model.config.hidden_size) != 1024:
        # Omitted for legacy-width runs so an in-flight 0.6B job can still
        # resume from a manifest written before width scaling was supported.
        model.vision_distill_manifest["student_hidden_size"] = int(model.config.hidden_size)
    if teacher.compute != "autocast":
        # Recorded only when the targets differ from every earlier run's
        # (bf16-autocast) targets, so existing manifests still match on resume.
        model.vision_distill_manifest["teacher_compute"] = teacher.compute
    if float(vd.final_loss_weight) != 1.0:
        model.vision_distill_manifest["final_loss_weight"] = float(vd.final_loss_weight)
    if float(vd.patch_relation_weight) > 0:
        model.vision_distill_manifest["patch_relation_distillation"] = {
            "weight": float(vd.patch_relation_weight),
            "relation": "intra_image_cosine_gram_mse",
            "support": "valid_pixel_attention_mask_pairs",
            "reduction": "mean_valid_pairs_per_image_then_mean_images_across_ddp",
            "coordinates": "same_as_primary_loss",
        }
    if float(vd.layerwise_weight) > 0:
        model.vision_distill_manifest["layerwise_distillation"] = {
            "weight": float(vd.layerwise_weight),
            "warmup_steps": int(vd.layerwise_warmup_steps),
            "weight_schedule": (
                "linear_zero_to_weight" if int(vd.layerwise_warmup_steps) > 0 else "constant"
            ),
            "mapping": "student_blocks_1_27_to_teacher_blocks_1_27",
            "teacher_intermediate_semantics": "block_output_pre_final_post_layernorm",
            "projector": (
                f"shared_qwen3_rmsnorm_linear_{int(model.config.hidden_size)}_to_"
                f"{int(teacher.feature_dim)}"
            ),
            "loss": {
                "direction_weight": float(vd.direction_weight),
                "amplitude_weight": float(vd.amplitude_weight),
                "amplitude_type": str(vd.amplitude_loss),
                "smooth_l1_beta": float(vd.smooth_l1_beta),
            },
        }
        if str(vd.layerwise_alignment) == "monotone_latent":
            model.vision_distill_manifest["layerwise_distillation"].update(
                {
                    "alignment": "monotone_latent",
                    "mapping": "learned_distribution_over_strictly_monotone_subsequence_paths",
                }
            )
        if str(vd.layerwise_target) == "final":
            model.vision_distill_manifest["layerwise_distillation"].update(
                {
                    "target": "final",
                    "mapping": "student_blocks_1_27_to_same_teacher_final",
                    "teacher_intermediate_semantics": "final_last_hidden_state_post_layernorm",
                }
            )
        if teacher_stats_mode == "online_symmetric":
            model.vision_distill_manifest["layerwise_distillation"]["standardization"] = {
                "mode": "online_symmetric",
                "statistics": "independent_per_teacher_block",
                "shape": [27, int(teacher.feature_dim)],
                "momentum": float(vd.teacher_stats_momentum),
                "eps": float(vd.teacher_stats_eps),
                "token_support": "valid_pixel_attention_mask_across_ddp_ranks",
                "projector_output_coordinates": "raw_teacher_space",
            }
    if bool(vd.shared_readout_deep_supervision):
        model.vision_distill_manifest["shared_readout_deep_supervision"] = {
            "student_states": "post_block_1_through_28",
            "readout": "shared_final_qwen_rmsnorm_and_distill_projection",
            "target": "same_siglip2_final_last_hidden_state_at_every_depth",
            "reduction": "uniform_mean_over_valid_layer_patch_rows",
            "additional_trainable_parameters": 0,
            "inference_graph_change": False,
        }
    if stage1_projector == "unic_lp":
        model.vision_distill_manifest["unic_ladder_of_projectors"] = {
            "student_states": "post_block_1_through_28_pre_final_norm",
            "projectors": "independent_linear_gelu_linear_without_norm",
            "intermediate_hidden_dim": int(model.config.hidden_size),
            "final_hidden_dim": 4 * int(model.config.hidden_size),
            "aggregation": "unnormalized_sum",
            "target": "siglip2_final_last_hidden_state",
            "initialization": "truncated_normal_std_0.02_zero_bias",
            "training_only": True,
        }
    elif stage1_projector == "dune_tp":
        model.vision_distill_manifest["dune_transformer_projector"] = {
            "student_state": "final_post_qwen_rmsnorm",
            "blocks": 1,
            "heads": int(model.config.num_attention_heads),
            "pre_layernorm_eps": 1.0e-6,
            "mlp_ratio": 4,
            "layer_scale_init": 1.0e-4,
            "attention": "bidirectional_valid_naflex_patches",
            "target": "siglip2_final_last_hidden_state",
            "training_only": True,
        }
    if attention_distill_weight > 0:
        model.vision_distill_manifest["attention_distillation"] = {
            "weight": attention_distill_weight,
            "mapping": "student_blocks_1_27_to_teacher_blocks_1_27",
            "relation": "head_mean_softmax_scaled_qk",
            "loss": "teacher_to_student_kl",
            "query_key_support": "valid_pixel_attention_mask",
            "final_feature_anchor": "siglip2_final_last_hidden_state",
        }
        if value_relation_distill_weight > 0:
            model.vision_distill_manifest["attention_distillation"]["value_relation"] = {
                "weight": value_relation_distill_weight,
                "relation": "head_mean_softmax_scaled_vv",
                "loss": "teacher_to_student_kl",
            }
    if teacher_stats_mode != "none":
        model.vision_distill_manifest["teacher_feature_standardization"] = {
            "mode": teacher_stats_mode,
            "momentum": float(vd.teacher_stats_momentum),
            "eps": float(vd.teacher_stats_eps),
            "token_support": "valid_pixel_attention_mask_across_ddp_ranks",
            "loss_coordinates": (
                "teacher_target_only"
                if teacher_stats_mode == "fixed_target"
                else "symmetric_student_and_teacher"
            ),
            "projector_output_coordinates": (
                "standardized_teacher_space"
                if teacher_stats_mode == "fixed_target"
                else "raw_teacher_space"
            ),
        }
    if teacher_stats_path is not None:
        model.vision_distill_manifest.update(
            teacher_stats=teacher_stats_path,
            teacher_stats_sha256=teacher_stats_sha256,
        )
    model.to(training_args.device)
    if training_args.gradient_checkpointing:
        model.gradient_checkpointing_enable()
    if is_energon:
        loader = build_energon_train_loader(
            cfg.dataset, None, None, batch_size=cfg.trainer.per_device_train_batch_size
        )
    elif is_dcvlm:
        # The raw publication has no random-access indexes. Resume restores the
        # model/optimizer exactly and reseeds this image stream from the resumed
        # step; avoid HF's prohibitively expensive replay through multi-GB tars.
        training_args.ignore_data_skip = True
        model.vision_distill_manifest["dataset_resume_policy"] = DCVLM_RESUME_POLICY
        loader = build_dcvlm_vision_distill_loader(
            str(cfg.dataset.wds_path),
            batch_size=int(cfg.trainer.per_device_train_batch_size),
            num_workers=int(cfg.dataset.num_workers),
            shard_shuffle_size=int(cfg.dataset.shuffle_buffer_size),
            seed=stream_seed,
        )
    elif is_mixture:
        # Every streaming source is reseeded from the resumed step; no WebDataset
        # or ImageNet sampler cursor is claimed to be checkpointed.
        training_args.ignore_data_skip = True
        model.vision_distill_manifest["dataset_resume_policy"] = MIXTURE_RESUME_POLICY
        if mixture_loader is None:
            raise RuntimeError("vision-distill mixture loader was not built")
        loader = mixture_loader
    elif is_hf_mix:
        from .data.hf_stream_distill import HF_STREAM_RESUME_POLICY

        training_args.ignore_data_skip = True
        model.vision_distill_manifest["dataset_resume_policy"] = HF_STREAM_RESUME_POLICY
        loader = mixture_loader
    else:
        loader = None
    trainer = VisionDistillTrainer(
        model=model,
        args=training_args,
        train_dataset=train_dataset,
        processing_class=None,
        energon_train_loader=loader,
    )
    if "wandb" in training_args.report_to:
        trainer.add_callback(RunMetadataCallback())
    if is_energon:
        trainer.add_callback(EnergonStateCallback(loader, cfg.dataset.num_workers, trainer))
    if is_hf_mix:
        from .data.hf_stream_distill import HFStreamStateCallback

        assert stream_topology is not None
        trainer.add_callback(HFStreamStateCallback(loader, stream_topology))
    if training_args.milestone_save_steps:
        trainer.add_callback(MilestoneSaveCallback(training_args.milestone_save_steps))
    if resume:
        validate_vision_distill_manifest(resume, model.vision_distill_manifest)
        if is_energon:
            trainer._cumulative_local_samples = restore_energon_state(
                loader, resume, training_args, cfg.dataset.num_workers
            )
    segment_steps = parse_training_segment_steps(
        os.environ.get("VLM_SEGMENT_STEPS"), training_args.save_only_model
    )
    if segment_steps is not None:
        # Same per-invocation segments as Stage-2; the variable used to be ignored.
        trainer.add_callback(TrainingSegmentCallback(segment_steps))
        log.info(f"VLM_SEGMENT_STEPS={segment_steps}: this invocation saves and stops then")
    trainer.train(resume_from_checkpoint=resume)
    if segment_steps is not None and trainer.state.global_step < trainer.state.max_steps:
        log.info(f"Segment stop at step {trainer.state.global_step}; the run continues on resume")
        return
    trainer.save_model(training_args.output_dir)


def vlm(cfg: AppConfig) -> None:
    set_seed(cfg.trainer.seed)
    if cfg.is_training:
        log.info("Training mode")
        # Resolve precision: user-provided overrides win; otherwise auto-detect.
        resolved_bf16, resolved_tf32 = resolve_precision(cfg.trainer.bf16, cfg.trainer.tf32)
        cfg.trainer.bf16 = resolved_bf16
        cfg.trainer.tf32 = resolved_tf32
        training_args = get_training_args(cfg.trainer)
        if cfg.dataset.type == "energon":
            # Fail fast (seconds, not minutes): these checks would otherwise
            # only fire in train(), after the slow model load.
            validate_energon_args(training_args)
        if cfg.dataset.task == "vision_distill":
            _train_vision_distill(cfg, training_args)
            return
        model, processor = load_model(cfg.model, cfg.trainer)
        model.to(training_args.device)
        data_args = get_data_args(cfg.dataset, cfg.model)
        # Record the classic-path image policy in the checkpoint config (like
        # conversation_version in train.py) so inference reproduces training
        # preprocessing without guessing. Encoder-free checkpoints ignore it.
        model.config.image_aspect_ratio = data_args.image_aspect_ratio
        # Self-describing checkpoints: inference must rebuild prompts with the
        # SAME image layout the model was trained on (plan 2026-06-10).
        model.config.image_position = str(data_args.image_position)
        # The optional masked read row is part of the plain-caption sequence
        # layout, not merely a loss-time setting. Refresh it on continuation
        # runs so saved checkpoints reproduce the training prefix at inference.
        model.config.plain_caption_read_token = bool(data_args.plain_caption_read_token)
        # Plain-caption termination is likewise part of the serialized training
        # contract. Refresh it on continuation runs so a checkpoint newly
        # trained with EOS does not inherit the old implicit newline protocol.
        model.config.plain_caption_terminal = str(data_args.plain_caption_terminal)
        # BREEN learnable-query placement is the same kind of self-describing,
        # branch-agnostic field as image_position: an S2 SFT can override it
        # (e.g. after_image -> after_text) while loading from an S1 checkpoint
        # whose config.json still says after_image. The fresh-build branch sets
        # it once from model_cfg, but a reload would keep the stale checkpoint
        # value and inference (eval.py reads config.learnable_query_placement)
        # would silently disagree with how S2 actually trained. Refresh it here
        # from the SAME source training uses (data_args.query_placement) so
        # train == saved config == inference on both build paths.
        model.config.learnable_query_placement = str(data_args.query_placement)
        # Cross-modal 4D mask dials (early-fusion access arms, plan 2026-06-10):
        # place the model-config dials onto model.config (applies on both fresh
        # and from_pretrained paths) BEFORE train() validates them against the
        # real layer count and re-copies the normalized result. Flat names mirror
        # visual_aux_objective so they serialize into checkpoint config.json and
        # inference self-describes the mask mode/window.
        model.config.cross_modal_mask_mode = str(cfg.model.cross_modal_mask.mode)
        model.config.cross_modal_mask_window = [int(x) for x in cfg.model.cross_modal_mask.window]
        model.config.cross_modal_mask_bidirectional = bool(cfg.model.cross_modal_mask.bidirectional)
        model.config.cross_modal_text_fusion_start_layer = int(
            cfg.model.cross_modal_mask.text_fusion_start_layer
        )
        if bool(cfg.model.vision_distill_transplant.enabled):
            if not bool(getattr(model.config, "vision_distill_transplant_applied", False)):
                raise ValueError("vision distill transplant was not applied before training")
            model.config.vision_distill_transplant = True
            model.config.vision_distill_transplant_num_layers = int(
                cfg.model.vision_distill_transplant.num_layers
            )
            model.config.vision_distill_transplant_mrope_section = [
                int(x) for x in cfg.model.vision_distill_transplant.mrope_section
            ]
            model.config.vision_distill_continue_weight = (
                float(cfg.model.vision_distill_transplant.distillation_weight)
                if bool(cfg.model.vision_distill_transplant.continue_distillation)
                else 0.0
            )
            schedule = str(cfg.model.vision_distill_transplant.distillation_weight_schedule)
            fraction = float(cfg.model.vision_distill_transplant.distillation_weight_fraction)
            if schedule not in {"constant", "cosine", "first_fraction"}:
                raise ValueError(
                    "vision_distill_transplant.distillation_weight_schedule must be constant, "
                    f"cosine or first_fraction, got {schedule!r}"
                )
            if schedule == "first_fraction" and not 0.0 < fraction < 1.0:
                raise ValueError("distillation_weight_fraction must be in (0, 1)")
            model.config.vision_distill_continue_weight_schedule = schedule
            model.config.vision_distill_continue_weight_fraction = fraction
            model.config.vision_distill_continue_schedule_steps = int(cfg.trainer.max_steps)
            model.config.vision_distill_continue_all_layers = bool(
                cfg.model.vision_distill_transplant.continue_distillation_all_layers
            )
            model.config.vision_distill_freeze_visual_ffn = bool(
                cfg.model.vision_distill_transplant.freeze_visual_ffn
            )
        # Chat-delimiter token ids the conversation preprocessor unmasks into the
        # labels (see _cross_modal_prefix_skip_ids). Only emit them when the
        # cross-modal arm is active. Serialized (flat name) so a resume re-reads
        # the same skip set.
        skip_ids: list[int] | None = None
        if str(cfg.model.cross_modal_mask.mode) != "none":
            skip_ids = _cross_modal_prefix_skip_ids(str(cfg.trainer.version), processor.tokenizer)
        model.config.cross_modal_prefix_skip_ids = skip_ids
        # Image-grounding margin loss dials (spec 2026-06-18). Pure training
        # loss, no module to build -> set here on model.config like the
        # cross_modal dials (branch-agnostic, before train()); flat names so
        # they serialize into checkpoint config.json (visual_aux pattern) and a
        # resume re-reads the same loss. weight=0.0 -> bit-identical baseline.
        model.config.grounding_weight = (
            float(cfg.model.grounding.weight) if bool(cfg.model.grounding.enabled) else 0.0
        )
        model.config.grounding_margin = float(cfg.model.grounding.margin)
        model.config.grounding_corruption = str(cfg.model.grounding.corruption)
        model.config.grounding_pairwise_softplus = bool(cfg.model.grounding.pairwise_softplus)
        if cfg.model.grounding.enabled and cfg.model.grounding.pairwise_softplus:
            if cfg.model.grounding.corruption != "shuffle" or cfg.trainer.loss_chunk_size <= 0:
                raise ValueError("pairwise grounding requires shuffle and chunked CE")
        # Visual-distill loss weight (spec 2026-06-21): trainer dial set on
        # model.config like grounding_weight (branch-agnostic, before train());
        # flat name serializes into checkpoint config.json. 0.0 when disabled ->
        # the loss is never built (bit-identical baseline).
        model.config.visual_distill_weight = (
            float(cfg.trainer.visual_distill_weight)
            if bool(cfg.model.visual_distill.enabled)
            else 0.0
        )
        model.config.behavior_distill = bool(cfg.model.behavior_distill.enabled)
        model.config.behavior_distill_teacher_kind = str(cfg.model.behavior_distill.teacher_kind)
        model.config.behavior_distill_teacher_name = str(cfg.model.behavior_distill.teacher_name)
        model.config.behavior_distill_teacher_out_size = int(
            cfg.model.behavior_distill.teacher_out_size
        )
        model.config.behavior_distill_teacher_output_layer = int(
            cfg.model.behavior_distill.teacher_output_layer
        )
        model.config.behavior_distill_interface_checkpoint = (
            cfg.model.behavior_distill.interface_checkpoint
        )
        model.config.behavior_distill_corruption = str(cfg.model.behavior_distill.corruption)
        model.config.behavior_distill_eps = float(cfg.model.behavior_distill.eps)
        model.config.behavior_distill_weight = (
            float(cfg.trainer.behavior_distill_weight)
            if bool(cfg.model.behavior_distill.enabled)
            else 0.0
        )
        # nepacap F3: CapPa parallel-decoding fraction — a training-behavior dial
        # (read each step in _apply_cappa_parallel), refreshed here on both build
        # paths like visual_distill_weight so a resume self-describes it. The
        # mask-token Parameter itself is structural (built in __init__ from the
        # load_model-set value); this only sets the per-step parallel rate.
        model.config.cappa_parallel_fraction = float(cfg.model.cappa.parallel_fraction)
        model.config.cappa_full_attention = bool(cfg.model.cappa.full_attention)
        if model.config.cappa_full_attention:
            if (
                str(cfg.trainer.version) != "plain"
                or not cfg.model.language_model.plain_caption_read_token
            ):
                raise ValueError("paper-style CapPa requires plain captions with a text read token")
            if cfg.model.caption_token_dropout.enabled or cfg.model.caption_block_fraction:
                raise ValueError("paper-style CapPa cannot compose with caption dropout/blocks")
        model.config.caption_block_fraction = float(cfg.model.caption_block_fraction)
        model.config.shared_image_preparation = bool(cfg.model.shared_image_preparation)
        if not 0.0 <= model.config.caption_block_fraction <= 1.0:
            raise ValueError("caption_block_fraction must be in [0, 1]")
        if model.config.caption_block_fraction > 0 or model.config.shared_image_preparation:
            if str(cfg.trainer.version) != "plain" or model.model.vision_model is not None:
                raise ValueError("caption block/preparation pilots require plain native captions")
            if str(getattr(model.config, "cross_modal_mask_mode", "none")) != "image_encoder":
                raise ValueError("caption block/preparation pilots require image_encoder masking")
            if cfg.model.cappa.parallel_fraction or cfg.model.caption_token_dropout.enabled:
                raise ValueError(
                    "caption block/preparation pilots cannot compose with CapPa/dropout"
                )
        if model.config.caption_block_fraction > 0:
            tokenizer = processor.tokenizer
            # Deterministic punctuation/newline heuristic, not human annotations
            # or a claim of exact linguistic sentence segmentation (abbreviations
            # and decimal points may split). Serialize the tokenizer-derived IDs.
            special = set(tokenizer.all_special_ids)
            model.config.caption_block_end_token_ids = [
                token_id
                for token, token_id in tokenizer.get_vocab().items()
                if token_id not in special
                and (
                    (text := tokenizer.convert_tokens_to_string([token]))
                    .rstrip()
                    .endswith((".", "!", "?"))
                    or "\n" in text
                )
            ]
            start_ids = tokenizer.encode("\n", add_special_tokens=False)
            if len(start_ids) != 1:
                raise ValueError("caption blocks require a single-token newline restart")
            model.config.caption_block_start_token_id = start_ids[0]
        # S1 caption-token (input word) dropout (exp10). A forward-time
        # regularizer with no module to build, so its dials flatten onto
        # model.config (grounding/cross_modal pattern) and serialize into
        # checkpoint config.json so a resume / inference self-describes the ramp.
        # The ramp denominator is the trainer's step budget (max_steps) — the
        # SAME schedule the LR warmup ramps over — and the rate is recomputed
        # each step from the rank-identical optimizer step mirrored by
        # VLMTrainer._sync_caption_dropout_step (never a microbatch counter).
        # enabled=False -> the forward never touches inputs_embeds (bit-identical).
        ctd = cfg.model.caption_token_dropout
        model.config.caption_token_dropout_enabled = bool(ctd.enabled)
        model.config.caption_token_dropout_p_start = float(ctd.p_start)
        model.config.caption_token_dropout_p_end = float(ctd.p_end)
        model.config.caption_token_dropout_max_steps = int(cfg.trainer.max_steps)
        if bool(ctd.enabled) and int(cfg.trainer.max_steps) <= 0:
            log.warning(
                "caption_token_dropout is enabled but trainer.max_steps=%d (<= 0, e.g. "
                "epoch-based training): the rate-ramp denominator is unresolved, so the "
                "dropout rate is held CONSTANT at p_end (%.3f) from step 0 instead of "
                "ramping p_start (%.3f) -> p_end. Set trainer.max_steps explicitly to get "
                "the intended ramp.",
                int(cfg.trainer.max_steps),
                float(ctd.p_end),
                float(ctd.p_start),
            )
        log.info("Creating data module")
        if cfg.dataset.type == "energon":
            # lazy import: needs megatron-energon + multistorageclient, which
            # local-json training environments may not have installed
            from .data.energon_dataset import build_energon_train_loader

            energon_loader = build_energon_train_loader(
                cfg.dataset,
                processor,
                data_args,
                batch_size=cfg.trainer.per_device_train_batch_size,
            )
            if cfg.dataset.batch_token_budget is not None:
                log.warning(
                    f"dataset.batch_token_budget={cfg.dataset.batch_token_budget} sizes every "
                    "microbatch, so trainer.per_device_train_batch_size="
                    f"{cfg.trainer.per_device_train_batch_size} is unused and the Trainer's "
                    "logged total batch size and samples per second are not real; "
                    "samples_seen and num_input_tokens_seen are exact"
                )
            if cfg.dataset.joint_imagenet_root is not None:
                from .data.joint_caption_distill import JointCaptionDistillLoader

                if (
                    cfg.dataset.batch_token_budget is not None
                    or cfg.trainer.gradient_accumulation_steps != 2
                ):
                    raise ValueError("joint Stage1 requires fixed caption batches and GA2")
                energon_loader = JointCaptionDistillLoader(
                    energon_loader,
                    cfg.dataset.joint_imagenet_root,
                    cfg.dataset.joint_imagenet_batch_size,
                    cfg.dataset.num_workers,
                    cfg.trainer.seed,
                    data_args.image_token_index,
                )
            data_module = dict(train_dataset=None, eval_dataset=None, data_collator=None)
            train(
                model,
                training_args,
                data_module,
                processor,
                energon_loader=energon_loader,
                energon_num_workers=cfg.dataset.num_workers,
            )
        else:
            data_module = make_supervised_data_module(processor=processor, data_args=data_args)
            train(model, training_args, data_module, processor)


def validate_config(cfg: AppConfig) -> None:
    OmegaConf.to_container(cfg, throw_on_missing=True)
    # Cross-section config invariants that are otherwise silently mis-trained:
    #   #27 batch_token_budget without length_buckets,
    #   #14 generation data/model patch-size mismatch,
    #   #5  plain (2-turn caption) template composed with instruct data.
    # Fails fast here in main() (seconds), before the slow model load.
    validate_dataset_config(cfg.dataset, cfg.model, cfg.trainer)


@hydra.main(version_base=None, config_path=str(CONFIG_PATH), config_name="config")  # pyright: ignore
def main(cfg: AppConfig) -> None:
    validate_config(cfg)

    if cfg.trainer.run_name == "small-vlm":
        cfg.trainer.run_name = f"{cfg.model.name}-{cfg.trainer.name}-{cfg.dataset.name}"
        log.info(f"Setting run_name to: {cfg.trainer.run_name}")

    vlm(cfg)


register_configs()


def main_cli():
    i = 0
    while i < len(sys.argv):
        if sys.argv[i].startswith("--local_rank="):
            sys.argv.pop(i)
        else:
            i += 1
    main()


def push_to_hub():
    from .utils import push_vlm_to_hub

    push_vlm_to_hub()


if __name__ == "__main__":
    main_cli()
