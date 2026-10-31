from dataclasses import dataclass, field
from pathlib import Path

import transformers

# from typing import Any
# from transformers.debug_utils import DebugOption
# from transformers.trainer_utils import FSDPOption, HubStrategy, IntervalStrategy, SchedulerType
# from transformers.training_args import OptimizerNames
from ..config import TrainerConfig


@dataclass
class TrainingArguments(transformers.TrainingArguments):
    """
    Training arguments for the VLM model.
    Inherits from HuggingFace's TrainingArguments.
    """

    # # Output
    # output_dir: str | None = None
    # overwrite_output_dir: bool = False

    # # Training modes
    # do_train: bool = True
    # do_eval: bool = False
    # do_predict: bool = False

    # # Evaluation
    # eval_strategy: IntervalStrategy | str = "no"
    # prediction_loss_only: bool = False

    # # Batch sizes
    # per_device_train_batch_size: int = 8
    # per_device_eval_batch_size: int = 8
    # per_gpu_train_batch_size: int | None = None
    # per_gpu_eval_batch_size: int | None = None

    # # Gradient and evaluation
    # gradient_accumulation_steps: int = 1
    # eval_accumulation_steps: int | None = None
    # eval_delay: float | None = 0
    # torch_empty_cache_steps: int | None = None

    # # Optimizer parameters
    # learning_rate: float = 5e-05
    # weight_decay: float = 0.0
    # adam_beta1: float = 0.9
    # adam_beta2: float = 0.999
    # adam_epsilon: float = 1e-08
    # max_grad_norm: float = 1.0

    # # Training length
    # num_train_epochs: float = 3.0
    # max_steps: int = -1

    # # Learning rate scheduler
    # lr_scheduler_type: SchedulerType | str = "linear"
    # lr_scheduler_kwargs: dict[str, Any] | str | None = None
    # warmup_ratio: float = 0.0
    # warmup_steps: int = 0

    # # Logging
    # log_level: str | None = "passive"
    # log_level_replica: str | None = "warning"
    # log_on_each_node: bool = True
    # logging_dir: str | None = None
    # logging_strategy: IntervalStrategy | str = "steps"
    # logging_first_step: bool = False
    # logging_steps: float = 500
    # logging_nan_inf_filter: bool = True

    # # Saving
    # save_strategy: str | str = "steps"
    # save_steps: float = 500
    # save_total_limit: int | None = None
    # save_safetensors: bool | None = True
    # save_on_each_node: bool = False
    # save_only_model: bool = False
    # restore_callback_states_from_checkpoint: bool = False

    # # Hardware
    # no_cuda: bool = False
    # use_cpu: bool = False
    # use_mps_device: bool = False

    # # Reproducibility
    # seed: int = 42
    # data_seed: int | None = None

    # # Precision and performance
    # jit_mode_eval: bool = False
    # use_ipex: bool = False
    # bf16: bool = False
    # fp16: bool = False
    # fp16_opt_level: str = "O1"
    # half_precision_backend: str = "auto"
    # bf16_full_eval: bool = False
    # fp16_full_eval: bool = False
    # tf32: bool | None = None

    # # Distributed training
    # local_rank: int = -1
    # ddp_backend: str | None = None
    # tpu_num_cores: int | None = None
    # tpu_metrics_debug: bool = False
    # debug: str | list[DebugOption] = ""

    # # Dataloader
    # dataloader_drop_last: bool = False
    # eval_steps: float | None = None
    # dataloader_num_workers: int = 0
    # dataloader_prefetch_factor: int | None = None
    # past_index: int = -1

    # # Misc training arguments
    # run_name: str | None = None
    # disable_tqdm: bool | None = None
    # remove_unused_columns: bool | None = True
    # label_names: list[str] | None = None
    # load_best_model_at_end: bool | None = False
    # metric_for_best_model: str | None = None
    # greater_is_better: bool | None = None
    # ignore_data_skip: bool = False

    # # FSDP
    # fsdp: list[FSDPOption] | str | None = ""
    # fsdp_min_num_params: int = 0
    # fsdp_config: dict[str, Any] | str | None = None
    # tp_size: int | None = 0
    # fsdp_transformer_layer_cls_to_wrap: str | None = None

    # # Accelerator
    # accelerator_config: dict[str, Any] | str | None = None
    # deepspeed: dict[str, Any] | str | None = None

    # # Optimizer
    # label_smoothing_factor: float = 0.0
    # optim: OptimizerNames | str = "adamw_torch"
    # optim_args: str | None = None
    # adafactor: bool = False

    # # Grouping
    # group_by_length: bool = False
    # length_column_name: str | None = "length"

    # # Reporting
    # report_to: None | str | list[str] = None

    # # DDP
    # ddp_find_unused_parameters: bool | None = None
    # ddp_bucket_cap_mb: int | None = None
    # ddp_broadcast_buffers: bool | None = None

    # # Dataloader options
    # dataloader_pin_memory: bool = True
    # dataloader_persistent_workers: bool = False

    # # Memory metrics
    # skip_memory_metrics: bool = True
    # use_legacy_prediction_loop: bool = False

    # # Hugging Face Hub
    # push_to_hub: bool = False
    # resume_from_checkpoint: str | None = None
    # hub_model_id: str | None = None
    # hub_strategy: HubStrategy | str = "every_save"
    # hub_token: str | None = None
    # hub_private_repo: bool | None = None
    # hub_always_push: bool = False

    # # Gradient checkpointing
    # gradient_checkpointing: bool = False
    # gradient_checkpointing_kwargs: dict[str, Any] | str | None = None

    # # Metrics
    # include_inputs_for_metrics: bool = False
    # include_for_metrics: list[str] = []
    # eval_do_concat_batches: bool = True

    # # FP16
    # fp16_backend: str = "auto"

    # # Hub legacy
    # push_to_hub_model_id: str | None = None
    # push_to_hub_organization: str | None = None
    # push_to_hub_token: str | None = None

    # # Mixed precision
    # mp_parameters: str = ""

    # # Batch size finding
    # auto_find_batch_size: bool = False
    # full_determinism: bool = False

    # # TorchDynamo
    # torchdynamo: str | None = None
    # ray_scope: str | None = "last"

    # # DDP timeout
    # ddp_timeout: int | None = 1800

    # # Torch compile
    # torch_compile: bool = False
    # torch_compile_backend: str | None = None
    # torch_compile_mode: str | None = None

    # # Tokens
    # include_tokens_per_second: bool | None = False
    # include_num_input_tokens_seen: bool | None = False

    # # NEFTune
    # neftune_noise_alpha: float | None = None

    # # Target modules
    # optim_target_modules: None | str | list[str] = None

    # # Evaluation
    # batch_eval_metrics: bool = False
    # eval_on_start: bool = False

    # # Kernel
    # use_liger_kernel: bool | None = False
    # eval_use_gather_object: bool | None = False
    # average_tokens_across_devices: bool | None = False

    # VLM specific
    train_language_model: bool = False
    train_connector: bool = False
    train_vision_model: bool = False
    visual_alignment_only: bool = False
    visual_alignment_preserve_layers: int = 0
    text_reader_only: bool = False
    attention_interface_only: bool = False
    attention_interface_train_visual_ffn: bool = False
    freeze_shared_attention: bool = False
    visual_residual_bridge_only: bool = False
    visual_lora_only: bool = False
    text_query_lora_only: bool = False
    cross_modal_value_adapter_only: bool = False
    cross_modal_logit_adapter_only: bool = False
    cross_modal_value_map_only: bool = False
    cross_modal_correction_only: bool = False
    edge_read_adapter_only: bool = False
    separate_image_reader_only: bool = False
    language_model_lr: float | None = None
    connector_lr: float | None = None
    visual_encoder_lr: float | None = None
    cross_modal_value_gate_lr: float | None = None
    cross_modal_logit_lr: float | None = None
    group_by_length: bool = False
    group_by_modality_length: bool = False
    sequential_sampling: bool = False
    language_model_wd: float | None = None
    connector_wd: float | None = None
    visual_encoder_wd: float | None = None
    weight_decay_matrices_only: bool = True
    version: str = "v0"
    # 0 = full-logits loss; >0 = chunked CE (train.py copies this onto
    # model.config.loss_chunk_size, which the model's forward reads).
    loss_chunk_size: int = 0
    spectral_decoupling_weight: float = 0.0
    counterfactual_gradient_weight: float = 0.0
    # Aux-exit deep supervision (early-fusion ablation): CE through the
    # shared final norm + lm_head at these decoder layers (1-based output
    # index), weighted by aux_exit_weight. Empty = off. train.py validates
    # (validate_aux_exit_config) and copies onto model.config.
    aux_exit_layers: list[int] = field(default_factory=list)
    aux_exit_weight: float = 0.25
    aux_exit_detach: bool = False
    # Visual-aux loss (spec 2026-06-06): weight/layer are copied onto
    # model.config by train.py; lr/wd are consumed by optimizer.py only.
    visual_aux_weight: float = 0.5
    visual_aux_layer: int | None = None
    visual_aux_head_lr: float | None = None
    visual_aux_head_wd: float | None = None
    milestone_save_steps: list[int] = field(default_factory=list)
    # A full checkpoint of another run to start from while output_dir has none.
    branch_from_checkpoint: str | None = None
    # Training-throughput levers, applied by vlm.train.throughput. The Hydra
    # schema (TrainerConfig) turns the validated ones on; constructing these
    # arguments directly keeps every lever off unless asked for.
    throughput_levers: bool = True
    autocast_activations: bool = False
    routed_expert_select: bool = False
    routed_expert_rows: bool = False
    flex_attention: bool = False
    flex_causal_attention: bool = False
    fused_linear_ce_chunk_size: int = 0
    fused_elementwise_kernels: bool = False
    compile_decoder_layers: bool = False
    tower_visual_rows_only: bool = False
    compile_tower_layers: bool = False
    slice_image_padding: bool = False


_CONFIG_DIR = Path(__file__).resolve().parent.parent / "config"


def _resolve_deepspeed(ds: str | None) -> str | None:
    """Resolve a deepspeed config: absolute path as-is; bare filename relative to the
    packaged config/deepspeed/ directory. Keeps yaml configs host-independent."""
    if ds is None:
        return None
    p = Path(ds)
    if p.is_file():
        return str(p)
    candidate = _CONFIG_DIR / "deepspeed" / p.name
    if candidate.is_file():
        return str(candidate)
    raise FileNotFoundError(f"DeepSpeed config not found: {ds} (also tried {candidate})")


def get_training_args(config: TrainerConfig) -> TrainingArguments:
    return TrainingArguments(
        remove_unused_columns=False,
        output_dir=config.output_dir,
        num_train_epochs=config.num_train_epochs,
        max_steps=config.max_steps,
        deepspeed=_resolve_deepspeed(config.deepspeed),
        save_strategy=config.save_strategy,
        save_steps=config.save_steps,
        save_total_limit=config.save_total_limit,
        save_only_model=config.save_only_model,
        learning_rate=config.learning_rate.default_lr,
        weight_decay=config.weight_decay.default_wd,
        # v5: warmup_steps accepts a float < 1 (treated as a ratio of total steps);
        # warmup_ratio is deprecated. Audit point #1.
        warmup_steps=config.warmup_steps,
        lr_scheduler_type=config.lr_scheduler_type,
        lr_scheduler_kwargs=dict(config.lr_scheduler_kwargs or {}),
        adam_beta1=config.adam_beta1,
        adam_beta2=config.adam_beta2,
        adam_epsilon=config.adam_epsilon,
        max_grad_norm=config.max_grad_norm,
        logging_steps=config.logging_steps,
        tf32=config.tf32,
        bf16=config.bf16,
        fp16=config.fp16,
        dataloader_num_workers=config.dataloader_num_workers,
        dataloader_prefetch_factor=config.dataloader_prefetch_factor,
        report_to=config.report_to,
        per_device_train_batch_size=config.per_device_train_batch_size,
        per_device_eval_batch_size=config.per_device_eval_batch_size,
        gradient_accumulation_steps=config.gradient_accumulation_steps,
        train_language_model=config.unfreeze.train_language_model,
        train_connector=config.unfreeze.train_connector,
        train_vision_model=config.unfreeze.train_vision_model,
        visual_alignment_only=config.visual_alignment_only,
        visual_alignment_preserve_layers=config.visual_alignment_preserve_layers,
        text_reader_only=config.text_reader_only,
        attention_interface_only=config.attention_interface_only,
        attention_interface_train_visual_ffn=config.attention_interface_train_visual_ffn,
        freeze_shared_attention=config.freeze_shared_attention,
        visual_residual_bridge_only=config.visual_residual_bridge_only,
        visual_lora_only=config.visual_lora_only,
        text_query_lora_only=config.text_query_lora_only,
        cross_modal_value_adapter_only=config.cross_modal_value_adapter_only,
        cross_modal_logit_adapter_only=config.cross_modal_logit_adapter_only,
        cross_modal_value_map_only=config.cross_modal_value_map_only,
        cross_modal_correction_only=config.cross_modal_correction_only,
        edge_read_adapter_only=config.edge_read_adapter_only,
        separate_image_reader_only=config.separate_image_reader_only,
        language_model_lr=config.learning_rate.language_model_learning_rate,
        connector_lr=config.learning_rate.connector_learning_rate,
        visual_encoder_lr=config.learning_rate.visual_encoder_learning_rate,
        cross_modal_value_gate_lr=(config.learning_rate.cross_modal_value_gate_learning_rate),
        cross_modal_logit_lr=config.learning_rate.cross_modal_logit_learning_rate,
        group_by_modality_length=config.group_by_modality_length,
        group_by_length=config.group_by_length,
        sequential_sampling=config.sequential_sampling,
        language_model_wd=config.weight_decay.language_model_weight_decay,
        connector_wd=config.weight_decay.connector_weight_decay,
        visual_encoder_wd=config.weight_decay.visual_encoder_weight_decay,
        weight_decay_matrices_only=config.weight_decay_matrices_only,
        version=config.version,
        loss_chunk_size=config.loss_chunk_size,
        spectral_decoupling_weight=config.spectral_decoupling_weight,
        counterfactual_gradient_weight=config.counterfactual_gradient_weight,
        aux_exit_layers=list(config.aux_exit_layers),
        aux_exit_weight=config.aux_exit_weight,
        aux_exit_detach=config.aux_exit_detach,
        visual_aux_weight=config.visual_aux_weight,
        visual_aux_layer=config.visual_aux_layer,
        visual_aux_head_lr=config.visual_aux_head_lr,
        visual_aux_head_wd=config.visual_aux_head_wd,
        milestone_save_steps=list(config.milestone_save_steps),
        include_num_input_tokens_seen=config.include_num_input_tokens_seen,
        torch_compile=config.torch_compile,
        throughput_levers=config.throughput_levers,
        autocast_activations=config.autocast_activations,
        routed_expert_select=config.routed_expert_select,
        routed_expert_rows=config.routed_expert_rows,
        flex_attention=config.flex_attention,
        flex_causal_attention=config.flex_causal_attention,
        fused_linear_ce_chunk_size=config.fused_linear_ce_chunk_size,
        fused_elementwise_kernels=config.fused_elementwise_kernels,
        compile_decoder_layers=config.compile_decoder_layers,
        tower_visual_rows_only=config.tower_visual_rows_only,
        compile_tower_layers=config.compile_tower_layers,
        slice_image_padding=config.slice_image_padding,
        ddp_find_unused_parameters=config.ddp_find_unused_parameters,
        ddp_bucket_cap_mb=config.ddp_bucket_cap_mb,
        ddp_static_graph=config.ddp_static_graph,
        gradient_checkpointing=config.gradient_checkpointing,
        run_name=config.run_name,
        resume_from_checkpoint=config.resume_from_checkpoint,
        branch_from_checkpoint=config.branch_from_checkpoint,
        seed=config.seed,
        data_seed=config.seed,
        ddp_timeout=config.ddp_timeout,
        optim=config.optim,
    )
