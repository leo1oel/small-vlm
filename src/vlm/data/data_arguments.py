from dataclasses import dataclass, field

from transformers import AutoConfig

from ..config import DatasetConfig, ModelConfig


@dataclass
class DataArguments:
    data_path: str | None = field(default=None, metadata={"help": "Path to the training data."})
    lazy_preprocess: bool = True
    is_multimodal: bool = True
    early_mix_text: bool = False
    image_folder: str | None = field(default=None)
    use_start_end_tokens: bool = False
    use_image_patch_token: bool = False
    image_token: str = "<image>"
    image_start_token: str = "<im_start>"
    image_end_token: str = "<im_end>"
    image_patch_token: str = "<im_patch>"
    ignore_index: int = -100
    image_token_index: int = -200
    plain_caption_read_token: bool = False
    plain_caption_terminal: str = "eos"
    image_aspect_ratio: str = "square"
    # Drop the empty `<think>...</think>` prefix from assistant turns
    # (energon path; see dataset config strip_empty_think).
    strip_empty_think: bool = False
    caption_text_mode: str = "full"
    caption_max_words: int = 32
    # Offline student-generated target tokens keyed by the original target.
    # Energon-only; null preserves the historical data path exactly.
    caption_token_override_path: str | None = None
    caption_token_override_required: bool = False
    # Image-placeholder layout inside human turns (see DatasetConfig.image_position).
    image_position: str = "keep"
    # Learnable-query injection (BREEN port, spec 2026-06-24): when enabled, one
    # "<query>" placeholder is emitted per image — "after_image" (pretrain: image
    # then query) or "after_text" (SFT: query after the question). The model
    # splice expands each "<query>" into the learnable query block.
    learnable_query_enabled: bool = False
    query_token: str = "<query>"
    query_token_index: int = -202
    query_placement: str = "after_image"
    # Rows each "<query>" sentinel expands to at the model splice (= num_query,
    # the single-pool query count). Used by length bucketing's
    # effective_sample_length to count the BREEN query block correctly (#4) — a
    # query sentinel is 1 input_ids token but expands to this many GPU rows.
    learnable_query_num_query: int = 64
    # Soft tokens each image splices into (encoder path only: a fixed
    # (image_size/patch_size)^2 per tower; None on the encoder-free path,
    # where the per-image patch count is variable and read off the entry).
    # Used by length bucketing's effective_sample_length.
    image_soft_tokens: int | None = None
    # --- audio (encoder-free; mirrors the image fields) ---
    audio_token: str = "<audio>"
    audio_token_index: int = -201
    audio_folder: str | None = None
    audio_enabled: bool = False
    audio_sampling_rate: int = 16000
    audio_samples_per_token: int = 640
    max_audio_tokens: int | None = 750
    # Front-end selector, mirrors the model connector_map key: "raw_waveform"
    # (raw 16kHz frames) or "mel_patch" (fixed log-Mel + MVN -> reduced frames).
    # load_audio_frames branches on this so both arms stay available.
    audio_type: str = "raw_waveform"
    # --- mel_patch log-Mel dials (ignored when audio_type == "raw_waveform") ---
    audio_n_mels: int = 80
    audio_win_length: int = 400
    audio_hop_length: int = 160
    audio_n_fft: int | None = None
    audio_f_min: float = 0.0
    audio_f_max: float | None = None
    audio_mel_log_eps: float = 1e-6
    audio_time_reduction: int = 4


def _image_soft_tokens(model_config: ModelConfig) -> int | None:
    """Fixed per-image splice width for encoder towers (CLIP/SigLIP/DINO).
    Reads the tower's HF config (already in the local cache by the time data
    args are built — load_model runs first). None for the encoder-free path."""
    hf_name = model_config.visual_encoder.hf_name
    if hf_name is None:
        return None
    config = AutoConfig.from_pretrained(hf_name)
    config = getattr(config, "vision_config", None) or config
    if getattr(config, "image_size", None) is not None:
        tokens = (config.image_size // config.patch_size) ** 2
    elif getattr(config, "num_patches", None) is not None:
        # SigLIP2 NaFlex: this is the padded upper bound. The energon length
        # estimator reads each image's actual valid count from its 5-tuple.
        tokens = int(config.num_patches)
    else:
        raise ValueError(
            f"cannot infer image token count from vision config for {hf_name}: "
            "expected image_size/patch_size or num_patches"
        )
    if model_config.visual_encoder.use_cls_token:
        tokens += 1
    return tokens


def get_data_args(data_config: DatasetConfig, trainer_config: ModelConfig) -> DataArguments:
    # Vision pathway master switch: when the model's image connector is disabled
    # (audio-only / text-only), force is_multimodal off so the loader never
    # creates dummy image entries — they would otherwise flow to the absent
    # connector and crash. A single source of truth keeps the two configs from
    # drifting out of sync (a disabled connector + is_multimodal=true footgun).
    connector_enabled = bool(getattr(trainer_config.connector, "enabled", True))
    is_multimodal = bool(data_config.is_multimodal) and connector_enabled
    return DataArguments(
        image_soft_tokens=_image_soft_tokens(trainer_config),
        data_path=data_config.path,
        lazy_preprocess=data_config.lazy_preprocess,
        is_multimodal=is_multimodal,
        image_folder=data_config.image_folder,
        image_token=trainer_config.language_model.image_token,
        early_mix_text=data_config.early_mix_text,
        use_start_end_tokens=trainer_config.language_model.use_start_end_tokens,
        use_image_patch_token=trainer_config.language_model.use_image_patch_token,
        image_start_token=trainer_config.language_model.image_start_token,
        image_end_token=trainer_config.language_model.image_end_token,
        image_patch_token=trainer_config.language_model.image_patch_token,
        ignore_index=trainer_config.language_model.ignore_index,
        image_token_index=trainer_config.language_model.image_token_index,
        plain_caption_read_token=trainer_config.language_model.plain_caption_read_token,
        plain_caption_terminal=trainer_config.language_model.plain_caption_terminal,
        image_aspect_ratio=data_config.image_aspect_ratio,
        strip_empty_think=data_config.strip_empty_think,
        caption_text_mode=data_config.caption_text_mode,
        caption_max_words=data_config.caption_max_words,
        caption_token_override_path=data_config.caption_token_override_path,
        caption_token_override_required=data_config.caption_token_override_required,
        image_position=data_config.image_position,
        learnable_query_enabled=bool(trainer_config.learnable_query.enabled),
        query_token=trainer_config.language_model.query_token,
        query_token_index=trainer_config.language_model.query_token_index,
        query_placement=str(trainer_config.learnable_query.placement),
        learnable_query_num_query=int(trainer_config.learnable_query.num_query),
        audio_token=trainer_config.language_model.audio_token,
        audio_token_index=trainer_config.language_model.audio_token_index,
        audio_folder=data_config.audio_folder,
        audio_enabled=trainer_config.audio.enabled,
        audio_sampling_rate=trainer_config.audio.sampling_rate,
        audio_samples_per_token=trainer_config.audio.samples_per_token,
        max_audio_tokens=trainer_config.audio.max_audio_tokens,
        audio_type=trainer_config.audio.type,
        audio_n_mels=trainer_config.audio.n_mels,
        audio_win_length=trainer_config.audio.win_length,
        audio_hop_length=trainer_config.audio.hop_length,
        audio_n_fft=trainer_config.audio.n_fft,
        audio_f_min=trainer_config.audio.f_min,
        audio_f_max=trainer_config.audio.f_max,
        audio_mel_log_eps=trainer_config.audio.mel_log_eps,
        audio_time_reduction=trainer_config.audio.time_reduction,
    )
