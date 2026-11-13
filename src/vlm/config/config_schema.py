from dataclasses import dataclass, field
from typing import Any

from hydra.core.config_store import ConfigStore
from omegaconf import MISSING  # pyright: ignore


@dataclass
class VisualEncoderConfig:
    # `hf_name: null` in the model yaml selects the encoder-free
    # (gemma4_unified-style) raw-patch path: no vision tower at all; the dials
    # below configure RawImageProcessor. When hf_name is set, the dials are
    # ignored and the classic HF-vision-tower path is used unchanged.
    hf_name: str | None = MISSING
    # Optional supported Stage-1 tower. ``hf_name`` remains SigLIP2 so its exact
    # NaFlex image processor owns geometry; the normalized patches are inverted
    # to raw RGB inside the Stage-1 tower before its learned patch projection.
    # The historical field name is retained for checkpoint/config compatibility.
    armc_checkpoint: str | None = None
    # Optional prefix depth of the Stage-1 tower. None retains the complete
    # checkpoint stack; e.g. 16 constructs blocks 0..15 while keeping the same
    # final norm, distillation projection, and ordinary VLM connector.
    armc_num_layers: int | None = None
    # Build the same ARM-E tower without any Stage-1 training: "qwen" copies the
    # first armc_num_layers (default all) decoder layers of armc_init_source
    # (default: language_model.hf_name) into the tower, copies each text Q/K/V/O
    # into its visual sibling, and draws a fresh patch stem and 1152-wide readout,
    # the state a Stage-1 run of arm E starts from. It is the external "no visual
    # prior" arm, so armc_checkpoint must be null. None keeps the checkpoint tower.
    armc_init: str | None = None
    armc_init_source: str | None = None
    output_layer: int | None = None
    use_cls_token: bool = False
    use_all_tokens: bool = False
    # --- encoder-free (raw_patch) dials ---
    patch_size: int = 16  # teacher patch edge, px (gemma4 default)
    pooling_kernel_size: int = 3  # k; model patch = patch_size * k px (gemma4: 48px)
    max_soft_tokens: int = 280  # per-image token budget, any positive int
    # Force an exact square model-patch grid after square crop/pad. None keeps
    # the historical aspect-budget resize. Phase 6 uses 14 -> exactly 224px and
    # 196 rows for 16px model patches, avoiding floating-point budget rounding.
    fixed_grid_size: int | None = None
    # Optional fixed square contract for exact patch-token correspondence with
    # square-padded CLIP controls. False preserves variable-resolution behavior.
    pad_to_square: bool = False
    crop_to_square: bool = False
    square_pad_value: list[float] | None = None
    image_mean: list[float] | None = (
        None  # post-rescale normalize; None = rescale-only (gemma4-style)
    )
    image_std: list[float] | None = None


@dataclass
class LanguageModelConfig:
    hf_name: str = MISSING
    # Optional tokenizer-only source. Qwen3 model sizes share one vocabulary,
    # so a complete sibling tokenizer can be used when a weight-only local
    # snapshot intentionally omits tokenizer assets. The model/source contract
    # remains owned by hf_name.
    tokenizer_hf_name: str | None = None
    max_seq_length: int | None = None
    # Causal control for the text-prior hypothesis (E1, spec 2026-06-18): after
    # building the model, re-initialize ONLY the LM backbone (embeddings/layers/
    # norm/untied lm_head) to the config initializer, destroying the pretrained
    # language prior while keeping the connector + vision params. Tests whether,
    # with no cheap prior to ride, the native model is forced to use the image.
    # Fresh-build only; False = normal pretrained load (bit-identical baseline).
    random_init: bool = False
    # Vision-distillation ablation: retain pretrained attention and norms while
    # re-initializing only each Qwen decoder layer's gated MLP projections.
    random_init_ffn: bool = False
    use_start_end_tokens: bool = False
    use_image_patch_token: bool = False
    image_start_token: str = "<im_start>"
    image_end_token: str = "<im_end>"
    image_patch_token: str = "<im_patch>"
    image_token: str = "<image>"
    ignore_index: int = -100
    image_token_index: int = -200
    # Plain caption pretraining normally emits [image rows][caption] directly,
    # making the final image row predict the first caption token. When enabled,
    # insert one existing newline token after all media placeholders and mask it
    # from CE. It is a text-path read row (zero new parameters) from which the
    # first caption token is predicted.
    plain_caption_read_token: bool = False
    # Terminal supervision for the two-turn plain caption recipe. New training
    # uses the tokenizer's real EOS so multiline captions remain one target and
    # generation learns when to stop. "newline" is retained only for explicitly
    # reproducing checkpoints trained with the historical separator behavior.
    plain_caption_terminal: str = "eos"
    # Audio placeholder, symmetric with the image one: "<audio>" in the sample
    # text is tokenized then replaced by the (non-vocab) sentinel index, which
    # the splice swaps for audio features.
    audio_token: str = "<audio>"
    audio_token_index: int = -201
    # Learnable-query placeholder (BREEN arXiv:2503.12446 port, spec 2026-06-24):
    # "<query>" in the text is tokenized then replaced by this (non-vocab) sentinel
    # index, which the splice swaps for the model's learnable query Parameter (the
    # CLIP-distillation site). -202 is the next free id after image (-200) /
    # audio (-201). Inert unless model.learnable_query.enabled.
    query_token: str = "<query>"
    query_token_index: int = -202
    padding_side: str = "left"


@dataclass
class ConnectorConfig:
    name: str = MISSING
    type: str = MISSING
    # Vision pathway master switch. False = the image connector is NOT built
    # (modeling_vlm._build_connector returns None) — an audio-only / text-only
    # model that carries no vision params at all. Paired with
    # visual_encoder.hf_name: null (no tower) it fully removes the vision
    # pathway, and get_data_args forces is_multimodal False so no dummy image
    # entries are created (which would otherwise call the absent connector).
    # True (default) preserves every existing vision/unified config byte-for-byte.
    enabled: bool = True
    # --- raw_patch dials (ignored by other connector types) ---
    mm_embed_dim: int | None = None  # embedder internal width; None = LM hidden_size
    mm_posemb_size: int | None = None  # per-axis posemb rows; None = max_soft_tokens
    # Low-rank bottleneck inside the shared patch embedding (minit2i/PRX/
    # HiDream-O1): patch_dim -> bottleneck -> mm_embed_dim. 0 = off (single
    # Linear, bit-identical). Shared by understanding + generation.
    bottleneck_dim: int = 0
    # Pretrained-conv "warm tokenizer" (spec 2026-06-22, encoder-free catch-up):
    # re-encode each raw model-patch with a transplanted ViT conv patch-embed
    # (the conv is a per-16px-sub-patch linear; NO cross-patch attention, so the
    # model stays encoder-free) BEFORE the learned projection — swapping
    # random-init pixel features for pretrained low-level visual features so the
    # from-scratch tokenizer isn't from scratch. null = off (bit-identical).
    # "siglip"|"clip" select the source family; weights are transplanted in
    # vlm.load_model on fresh build only (reloads carry the trained stem).
    patch_stem: str | None = None
    patch_stem_name: str = "google/siglip-base-patch16-224"
    patch_stem_kernel: int = 16  # teacher patch edge px; must divide model patch side
    patch_stem_freeze: bool = False  # keep the transplanted conv frozen (preserve features)
    # 2-layer GELU MLP patch head (LLaVA-1.5): patch_dim -> hidden -> GELU ->
    # mm_embed_dim. 0 = off (single Linear). Gives the connector nonlinear
    # capacity to combine the transplanted sub-patch features. Takes precedence
    # over bottleneck_dim when both are set.
    patch_mlp_hidden: int = 0
    # Native pre-connector contextualization experiment: preserve 768-wide
    # native/CLIP patch features through a small bidirectional stack BEFORE the
    # frozen, known-readable CLIP-control connector. Zero keeps the historical
    # raw-patch connector byte-identical. This is intentionally not a vision
    # tower: the model retains only the transplanted patch conv/position seed,
    # these K newly trained blocks, and the frozen connector at inference.
    pre_context_depth: int = 0
    # Number of recurrent passes over the K retained blocks. Values >1 add
    # contextual compute depth without adding or transplanting encoder params.
    pre_context_repeats: int = 1
    # Add a learned native-width depth code before each recurrent pass so shared
    # blocks can implement depth-dependent transformations. Off preserves old
    # recurrent checkpoints exactly.
    pre_context_step_embedding: bool = False
    # Optional zero-init low-rank residual after every recurrent block
    # application. Gives shared blocks a small depth-specific correction without
    # retaining a unique full transformer block at each depth.
    pre_context_step_adapter_rank: int = 0
    # Keep transplanted recurrent core blocks exact while training only depth
    # codes/adapters. Prevents late-pass gradients from destroying early CLIP
    # states that are already correct.
    pre_context_core_freeze: bool = False
    pre_context_heads: int = 12
    pre_context_intermediate: int = 3072
    pre_context_grid_size: int = 14
    pre_context_interface_checkpoint: str | None = None
    # Use exact CLIP encoder-layer structure and initialize the K retained
    # blocks from CLIP's first K blocks. This remains a deliberately partial
    # transplant; K=12/full-tower reproduction is outside the native candidate.
    pre_context_clip_init: bool = False
    # Optional source-layer indices for a compressed K-block transplant. None
    # uses the first K blocks. Length must equal pre_context_depth.
    pre_context_clip_layers: list[int] | None = None
    # Merge the first N CLIP blocks into K retained blocks by averaging source
    # layers modulo K. This is a weight-compressed initialization, not K selected
    # blocks; the source tower is discarded after model construction.
    pre_context_clip_average_layers: int = 0


@dataclass
class AudioConfig:
    """Encoder-free audio pathway (gemma4_unified-style). Disabled by default —
    vision-only configs need not mention this section at all.

    Two front-ends select on `type` (the connector_map key):
      * "raw_waveform" — raw 16kHz frames -> RMSNorm -> Linear (gemma4-style);
        the `samples_per_token` frame is the audio soft token.
      * "mel_patch" — Mel-LLM-style fixed log-Mel front-end (arXiv 2606.10231):
        waveform -> STFT+mel filterbank+log -> per-utterance MVN (data side) ->
        light strided conv time-reduction (r) -> Linear to the LM hidden size.
        The mel transform is fixed/zero-parameter (an input parameterization,
        NOT an encoder); only the conv + linear are learned. The `n_mels`/
        `mel_*`/`time_reduction` dials below configure it; `samples_per_token` is
        unused on this path (the soft-token is a reduced mel frame, not a raw
        waveform chunk)."""

    enabled: bool = False
    # Connector (connector_map key + display name): "raw_waveform" | "mel_patch"
    name: str = "raw_waveform"
    type: str = "raw_waveform"
    # Frame size: samples per audio soft token. 640 @ 16kHz = 40ms/token,
    # gemma4-compatible. Changing either requires retraining the audio connector.
    # (raw_waveform only; ignored by mel_patch.)
    samples_per_token: int = 640
    sampling_rate: int = 16000
    # Per-audio token cap for the dataset side. raw_waveform: 750 = 30s @ 640.
    # mel_patch: max REDUCED mel tokens/clip (the waveform is head-truncated to
    # ~max_audio_tokens * time_reduction * hop_length samples). None = no cap.
    max_audio_tokens: int | None = 750
    # --- mel_patch log-Mel front-end dials (ignored by raw_waveform) ---
    # Mel filterbank size = the log-Mel feature dim fed to the connector's conv.
    n_mels: int = 80
    # STFT analysis window / hop, in samples @ sampling_rate. Defaults are the
    # standard ASR 25ms window / 10ms hop @ 16kHz (400 / 160 samples).
    win_length: int = 400
    hop_length: int = 160
    # FFT size; None -> win_length (next-pow2 is not required by torchaudio).
    n_fft: int | None = None
    # Mel band edges (Hz). f_max None -> Nyquist (sampling_rate / 2).
    f_min: float = 0.0
    f_max: float | None = None
    # log(mel + eps) floor, so silent bins map to a finite log value.
    mel_log_eps: float = 1e-6
    # Light conv time-reduction factor r: one audio soft token per r mel frames.
    # r=4 over a 10ms hop -> 40ms/token (matches the raw path's token rate).
    # 1 -> no conv (a plain per-frame linear on the mel features).
    time_reduction: int = 4
    # Conv output channels (the time-reducing Conv1d maps n_mels -> this, then a
    # Linear maps it to the LM hidden size). 0 -> default 2 * n_mels.
    mel_conv_channels: int = 0


@dataclass
class VisualAuxConfig:
    """Training-only visual auxiliary prediction loss (spec:
    docs/superpowers/specs/2026-06-06-visual-aux-loss-design.md). Structural
    dials only — they size the head module, so they live on the model config
    (the loss weight/layer are trainer dials). "none" = no head built,
    bit-identical baseline path."""

    # none | aim_pixel (next-patch z-scored pixel MSE, AIM/AIMv2-style)
    #      | nepa (next-patch connector-embedding cosine, stop-grad target)
    #      | next_nce (same-image all-patch next-observation InfoNCE)
    #      | nextlat (d=1 next-hidden residual transition, SmoothL1)
    #      | read_nce (first caption text query predicts its pooled image state)
    objective: str = "none"
    # Observation stream for next_nce / nextlat. "native" uses the raw-patch
    # connector output; "clip" uses a frozen off-tree CLIP patch teacher.
    # read_nce requires native because it targets the integrated image memory.
    observation: str = "native"
    # Opt-in corrected NextLat objective: regress a unit-RMS full hidden-state
    # delta and add a deterministic cross-image observation-shuffle margin.
    # False preserves the legacy residual-state SmoothL1 objective exactly.
    nextlat_delta: bool = False
    # Diagnostic for corrected NextLat only: stop the positive current-hidden
    # predictor input while retaining the graph-connected positive observation.
    nextlat_stop_current: bool = False
    temperature: float = 0.07
    teacher_name: str = "openai/clip-vit-base-patch16"
    teacher_out_size: int = 224
    # Head MLP: depth 1 = single Linear; depth d = (d-1) x [Linear, GELU] + Linear.
    head_depth: int = 2
    # Internal width of the head MLP (input is always the LM hidden size).
    # Default matches the Qwen3-1.7B hidden size — set explicitly for other
    # backbone sizes (the head does not auto-scale).
    head_hidden: int = 2048


@dataclass
class VisualExpertConfig:
    """Per-decoder-layer modality-routed visual experts (EVEv2 "divide-and-conquer"
    / Mono-InternVL arXiv:2410.08202 / BREEN arXiv:2503.12446 style; spec:
    docs/superpowers/specs/2026-06-14-native-vlm-capacity-readiness-design.md).
    Image (and BREEN <query>) tokens flow through vision-specific copies of the
    selected transformer sublayers, while text tokens use the shared ones, routed
    per-token by the same image+query mask. Three independently-toggleable experts
    share one routing / `layers` / `init_from_text` / `gate` mechanism:
      - ffn:       sibling `mlp.mlp_visual` per layer (Mono-InternVL FFN expert).
      - norm:      sibling RMSNorms `input_layernorm.norm_visual` /
                   `post_attention_layernorm.norm_visual` (EVEv2 modality norms).
      - attention: sibling q/k/v/o projections
                   `self_attn.{q,k,v,o}_proj.proj_visual` (EVEv2 modality
                   attention) — only the projection WEIGHTS are split per-token;
                   RoPE, q_norm/k_norm, the causal / cross-modal mask and the
                   KV-cache are untouched, so the attention pattern is unchanged.
    Structural — the modules attach at build time and serialize into checkpoint
    config.json (visual_aux pattern), so inference rebuilds the same experts
    (train/infer parity). enabled=False = bit-identical baseline (nothing
    attached, no routing); with enabled=True each expert is on/off independently."""

    # Master switch. False = bit-identical baseline (no experts, no routing).
    # Back-compat: this was the FFN-expert toggle and `ffn` defaults True, so an
    # existing `enabled: true` config (no ffn/norm/attention keys) still builds
    # exactly the FFN expert and nothing else.
    enabled: bool = False
    # FFN expert (Mono-InternVL): sibling `mlp.mlp_visual` per selected layer.
    ffn: bool = True
    # Share the text FFN's down projection on image rows while retaining
    # vision-specific gate/up projections. This gives both modalities one
    # residual-stream write dictionary at every depth without selecting a
    # handoff layer. The visual sibling therefore serializes only gate_proj and
    # up_proj; false preserves the full independent Visual FFN checkpoint
    # contract.
    shared_down_projection: bool = False
    # A second visual FFN before self-attention, paired with the ordinary routed
    # post-attention Visual FFN. Image rows therefore follow
    # pre-Visual-FFN -> shared Attention -> post-Visual-FFN, while text rows keep
    # the original Qwen Attention -> FFN block. This is the exact Stage-1
    # dual-FFN checkpoint contract; false preserves the one-FFN visual expert.
    dual_ffn: bool = False
    # Norm expert (EVEv2): sibling input/post-attention RMSNorms per selected layer.
    norm: bool = False
    # Attention expert (EVEv2): sibling q/k/v/o projections per selected layer.
    attention: bool = False
    # Move the independent Q budget to the image reader instead of image construction.
    attention_shared_text_q: bool = False
    # Attention-expert variant with independent visual Q/V/O but no visual K
    # sibling. Image keys therefore use the frozen/shared text K projection.
    attention_shared_text_k: bool = False
    # Write-compatible attention variant with independent visual Q/K/V but no
    # visual O sibling. Image attention messages therefore enter the residual
    # stream through the same frozen text output projection from Stage 1 onward.
    attention_shared_text_o: bool = False
    # Use the attention siblings as a complete image-writer view while the
    # original q/k/v/o projections form the text-reader view.  Unlike ordinary
    # tokenwise attention routing, text queries project image keys/values with
    # the reader weights; image queries use the writer weights.  This separates
    # the two roles inside one native attention layer without adapters, gates,
    # scalar mixing coefficients, or another decoder stack.  Requires
    # ``attention`` and is initialized as an exact no-op copy of it.
    role_separated_attention: bool = False
    # null = every decoder layer; else explicit 0-based layer indices. Shared by
    # all enabled experts.
    layers: list[int] | None = None
    # Fresh-build only: initialize each visual sibling by copying the matching
    # text weights (so training starts identical, then diverges). Shared by all
    # enabled experts; makes enabling an expert on a pretrained ckpt a step-0 no-op
    # (modulo the gate below).
    init_from_text: bool = True
    # Per-expert sigmoid gate (BREEN arXiv:2503.12446: F.sigmoid(gate(x))*expert(x)
    # on both the text and visual paths). A localized fidelity upgrade over the
    # hard 0/1 mask, applied UNIFORMLY to every enabled expert (FFN/norm/attention):
    # each routed sublayer gets its own Linear(in_dim, 1) gate pair initialized
    # near-identity (zero weight, bias 4 -> sigmoid(4)≈0.982) — close to identity
    # but NOT a literal t=0 no-op: it attenuates each sublayer by ~1.8% from step 0.
    # False = bit-identical to the hard-mask routing.
    gate: bool = False
    # Parameter-free causal schedule for native ARM-C. Image rows execute their
    # visual FFN before same-layer self-attention, so text queries read the newly
    # written visual state immediately; text rows keep Qwen's original
    # attention-then-FFN order. False preserves every existing checkpoint.
    write_before_read: bool = False
    # Parameter-shared causal schedule: each layer first completes the ordinary
    # Stage-1 image block (Attention + Visual FFN), then text queries read those
    # updated image rows through the original Qwen block. No new parameters,
    # gate, scalar, or decoder stack; requires all-layer Visual FFN + norm.
    # Also supports ARM-E (visual attention, shared FFN/norm): its reader keeps
    # the native visual K/V and text O, changing only image-state timing.
    serialized_write_read: bool = False
    # Causal test of state/message role conflation. Requires write_before_read:
    # the Visual FFN delta is visible to same-layer Attention but is removed from
    # the direct residual path, so learned visual updates persist only through
    # the existing Qwen Attention message. No new parameters or extra FFN call.
    message_only: bool = False


@dataclass
class VisualResidualBridgeConfig:
    """Minimal image-to-language residual-basis adapter.

    At the selected 1-based decoder boundary, image rows receive
    ``h + W*RMSNorm(h)`` while text rows remain unchanged. ``W`` is zero-init;
    disabled adds no module or behavior.
    """

    enabled: bool = False
    layer: int = 15


@dataclass
class VisualPrefixConfig:
    """Dedicated internal "visual prefix" stack (spec 2026-06-14, early-capacity
    arm; NEO pre-Buffer style). K bidirectional layers process each image's
    connector tokens BEFORE they enter the shared LLM — a data-grown visual
    encoder with its own params, no imported ViT. Structural: built next to the
    connector and serialized into checkpoint config.json. enabled=False = no
    module (bit-identical baseline)."""

    enabled: bool = False
    # Number of bidirectional prefix layers (NEO 2B uses ~0.3*depth).
    depth: int = 6
    # 0 -> inherit the LM's num_attention_heads / intermediate_size.
    heads: int = 0
    intermediate: int = 0


@dataclass
class GroundingConfig:
    """Image-grounding margin loss (spec 2026-06-18): the gold answer must be
    more likely WITH the real image than with a blanked image. A pure training
    loss (no module/head), so all dials live on the model config and are read in
    chunked_ce_forward; weight=0.0 = bit-identical baseline (loss never built).
    Directly optimizes the R0 (intact - swap) quantity the FDI probe measures —
    pushes the model out of the language-prior basin so it conditions on pixels."""

    enabled: bool = False
    # Loss weight λ_g: L = L_CE + λ_g · L_ground. 0.0 -> off.
    weight: float = 0.0
    # Hinge margin m (nats): the gold-token logp with the real image must beat
    # the blanked-image logp by at least m, else a per-token penalty applies.
    margin: float = 1.0
    # How to build the negative ("no usable image") pass. "blank": zero the
    # image-position embeddings (shape-preserving ablation; the robust default).
    corruption: str = "blank"
    # Per-caption softplus(shuffled score - real score), gradients on both sides.
    # Uses cyclic raw-image donors resized to recipient geometry; ignores margin.
    pairwise_softplus: bool = False


@dataclass
class VisualDistillConfig:
    """Visual-encoder distillation for the native VLM (spec 2026-06-21): align
    the LLM's hidden states at image positions to a frozen vision encoder's
    per-patch features, so the visual pathway is supervised directly instead of
    discovered through next-token loss alone. Structural dials (they size the
    projection head + select the teacher, and serialize into checkpoint
    config.json — visual_aux pattern) live here; the loss WEIGHT is a trainer
    dial. enabled=False = no head built, bit-identical baseline."""

    enabled: bool = False
    # Preserve a jointly pretrained final readout during Stage2 retention.
    freeze_head: bool = False
    # Full-native counterpart of ARM-E final .1/.9 + fixed layerwise .2.
    native_stage1_recipe: bool = False
    # Dedicated image-only Stage-1 settings. ``model.norm`` is retained only as
    # the feature readout; transplant exports map decoder layers separately.
    num_source_layers: int = 28
    # A=pretrained/full, B=random/full, C=frozen shared trunk + trainable visual
    # FFN/norms, D=C with the original frozen norms used for image tokens,
    # LORA=frozen shared trunk + token-routed low-rank attention/FFN adapters,
    # C_COPY_LORA=C_COPY plus token-routed low-rank attention adapters.
    arm: str = "A"
    # ARM-E only: initialize each image-token q/k/v/o projection either from
    # its frozen pretrained text counterpart or with Qwen's normal initializer.
    visual_attention_initialization: str = "copy"
    # ARM-E only: route image tokens through independent trainable input and
    # post-attention norms, initialized from their frozen text counterparts.
    visual_attention_train_norms: bool = False
    visual_attention_shared_text_q: bool = False
    # ARM-E only: keep image Q/V/O as independent trainable copies, but project
    # image keys with the original frozen text K. This preserves the text
    # query/key addressing interface while visual values remain specialized.
    visual_attention_shared_text_k: bool = False
    # ARM-E only: keep image Q/K/V as independent trainable copies, but write
    # image attention messages through the original frozen text O projection.
    # This fixes the value-to-residual gauge during Stage 1.
    visual_attention_shared_text_o: bool = False
    # Stage-1 counterpart of visual_expert.shared_down_projection. ARM-COPY
    # image rows use vision-specific gate/up projections followed by the frozen
    # text FFN down projection, so visual specialization is learned through the
    # same residual writer that the LM uses. Structural and checkpointed.
    shared_down_projection: bool = False
    # Optional full Stage-1 checkpoint used only to initialize a structurally
    # changed shared-down run. Every target tensor is restored by exact name;
    # source-only visual down projections and visual norms are deliberately
    # discarded. This is initialization, never an optimizer/trainer resume.
    initialization_checkpoint: str | None = None
    # Match the integrated causal schedule above during image-only Stage-1.
    # Structural and checkpointed because changing block order changes the model
    # function even though it adds no parameters.
    write_before_read: bool = False
    # Match the integrated message-only residual contract above. Requires
    # write_before_read and adds no parameters or extra sublayer execution.
    message_only: bool = False
    lora_rank: int = 64
    lora_alpha: int = 8
    lora_use_rslora: bool = True
    lora_targets: list[str] = field(
        default_factory=lambda: [
            "q_proj",
            "k_proj",
            "v_proj",
            "o_proj",
            "gate_proj",
            "up_proj",
            "down_proj",
        ]
    )
    # VoRA-style blockwise auxiliary supervision. Zero preserves final-only
    # Stage-1 exactly; positive values align student blocks 1..27 to SigLIP2
    # blocks 1..27 through one shared RMSNorm+Linear projector.
    layerwise_weight: float = 0.0
    # Matched Stage-1 ablations: retain the intermediate projector/reduction.
    final_loss_weight: float = 1.0
    layerwise_target: str = "matched_blocks"  # matched_blocks | final
    # Optional linear ramp, measured in optimizer steps, from zero to
    # layerwise_weight. Zero preserves the fixed-weight objective exactly.
    layerwise_warmup_steps: int = 0
    # fixed | monotone_latent. The latter learns a distribution over legal
    # strictly monotone layer paths instead of choosing anchor layers manually.
    layerwise_alignment: str = "fixed"
    # Apply the existing final RMSNorm+projection and final SigLIP target at
    # every student post-block state, reduced as one uniform layer-token mean.
    # This adds no module or inference-time work and is mutually exclusive with
    # the separate teacher-block layerwise objective above.
    shared_readout_deep_supervision: bool = False
    # Draw the patch stem and distill head before optional objective modules
    # (layerwise / UNIC / DUNE projectors) consume the global RNG, so every arm
    # starts from the same stem/head. False reproduces runs from before
    # 2026-10-10; final-only arms are identical either way.
    isolated_stem_init: bool = True
    # Training-only Stage-1 readout: linear | unic_lp | dune_tp. ``unic_lp``
    # sums independent two-layer MLP readouts from all 28 student blocks;
    # ``dune_tp`` applies one expendable transformer block to the final state.
    stage1_projector: str = "linear"
    # Layerwise routing objectives for ARM-E. They retain the final feature
    # objective and replace teacher-block feature supervision. Attention KL
    # matches head-averaged QK distributions; value-relation KL additionally
    # matches head-averaged pairwise value-token distributions.
    attention_distill_weight: float = 0.0
    value_relation_distill_weight: float = 0.0
    # Intra-image patch-relation auxiliary. Each image contributes the mean
    # squared error between student/teacher cosine Gram matrices over valid
    # NaFlex patches, so grid size does not change its weight.
    patch_relation_weight: float = 0.0
    teacher_revision: str | None = None
    amplitude_weight: float = 1.0
    direction_weight: float = 1.0
    amplitude_loss: str = "smooth_l1"
    smooth_l1_beta: float = 0.001
    # Optional fixed per-channel teacher feature statistics. When set, the
    # dedicated image-only Stage-1 predicts (teacher - mean) / std. The file is
    # produced by devtools/estimate_vision_teacher_stats.py; null preserves the
    # original raw-feature objective exactly.
    teacher_stats: str | None = None
    # none | fixed_target | online_symmetric. online_symmetric estimates
    # per-channel teacher moments from valid patches across DDP ranks and
    # standardizes both prediction and target only inside the loss, preserving
    # the projector's raw teacher-space output coordinates.
    teacher_stats_mode: str = "none"
    teacher_stats_momentum: float = 0.99
    teacher_stats_eps: float = 1e-6
    # Dedicated Stage-1 W&B diagnostics. Rank 0 keeps the first N images as a
    # fixed probe set and periodically logs student/teacher feature maps.
    # 0 disables visualization without changing the training graph.
    visualization_steps: int = 0
    visualization_images: int = 4
    # repa | eve | vora | softdepth | relational | vae | breen | interface
    # (see models/visual_distill.py). "breen" distills the learnable queries
    # (not image patches) to a dual-granularity avg-pooled CLIP grid.
    method: str = "repa"
    # Teacher: "clip" loads a CLIPVisionModel, "vae" a diffusers AutoencoderKL.
    teacher_kind: str = "clip"
    teacher_name: str = "openai/clip-vit-base-patch16"
    # Optional known-working CLIP-VLM checkpoint. ``interface`` loads only its
    # frozen connector and matches native connector rows directly in LM space.
    interface_checkpoint: str | None = None
    interface_stats: str | None = None
    teacher_output_layer: int = -1
    # Square edge (px) the reconstructed RGB is resized to before the teacher.
    # 224 (default) -> a 16x16 CLIP-B/16 grid; BREEN uses 336 with
    # clip-vit-large-patch14-336 -> a 24x24 grid (= 8x8 fine + 6x6 coarse pools).
    teacher_out_size: int = 224
    # 1-based decoder-output layer index/indices to align. null = method default
    # (repa/relational/vae: ~0.3 depth; vora: first half block-wise; softdepth:
    # all intermediate layers as the selection pool; eve: ignored, uses final).
    layers: list[int] | None = None
    # Internal width of the MLP projection head (input = LM hidden). 0 = LM hidden.
    head_hidden: int = 0
    # Per-token alignment: "cosine" (neg cosine, CLIP) or "smoothl1" (huber, vae).
    # "" = method default (cosine for clip, smoothl1 for vae).
    loss: str = ""
    # --- Anti-collapse recipe (see docs/model-invariants.md "Anti-collapse distillation") ---
    # All default OFF -> bit-identical to the plain per-patch cosine distill.
    # Applied (eve/repa/softdepth/vae single-projector path) in compute().
    # (A) debias_target: subtract a running EMA per-CHANNEL mean (across the
    # batch's images x patches) from the frozen TEACHER target before the cosine,
    # removing the shared "mean-image" constant the plain cosine collapses onto.
    # debias_std also divides by the EMA per-channel std (standardize). This is
    # ACROSS-SAMPLE per-channel centering (an EMA over training), NOT the within-
    # vector centering cosine already does.
    debias_target: bool = False
    debias_momentum: float = 0.9
    debias_std: bool = False
    # (B) RKD relational (1904.05068) on per-image POOLED features over the batch:
    # distance-wise (rkd_dist) + angle-wise (rkd_angle) structure match. Shift/
    # scale-invariant -> a mean-collapsed student structurally cannot satisfy it.
    # 0 = off; paper's RKD-only weights are dist=1, angle=2.
    rkd_dist_weight: float = 0.0
    rkd_angle_weight: float = 0.0
    rkd_angle_triplets: int = 512
    # (C) VICReg variance+covariance floor on the STUDENT projected per-patch
    # features (over the patch axis). Backstop against dimensional collapse. 0=off.
    vicreg_var_weight: float = 0.0
    vicreg_cov_weight: float = 0.0
    vicreg_gamma: float = 1.0
    # Linear warmup (in optimizer steps) for the RKD + VICReg weights, ramped
    # 0 -> full. The relational/variance terms are ill-conditioned on the
    # untrained connector (random pooled features -> huge early gradients that
    # diverge the connector in a few steps at the connector LR); the warmup lets
    # the cosine+debias establish a sane connector first. 0 = no warmup.
    ac_warmup_steps: int = 0
    # --- Round-2 anti-collapse levers (see docs/model-invariants.md "Anti-collapse distillation"), each on TOP of
    # A+B (debias + RKD). All default OFF. ---
    # MGD (masked generative distillation): per-patch channel-mask the projected
    # student, regenerate the DEBIASED teacher target through a tiny train-only
    # decoder (Linear->GELU->Linear, no output bias -> denies mean-coasting),
    # cosine to the target. Forces the student to encode enough to reconstruct.
    # mgd_weight = lambda on L_mgd (target ~0.1-0.3x the A-cosine); 0 = off.
    mgd_weight: float = 0.0

    mgd_beta: float = 0.5  # channel drop prob (keep = 1 - beta)
    # SIGReg (sliced isotropy regularizer, "C done right"): a sliced Epps-Pulley
    # characteristic-function test pushing the student per-patch features toward
    # N(0, I) over M random unit directions (resampled each step), bounded
    # gradient. Small weight + long warmup so it does NOT starve alignment the
    # way VICReg (round-1 arm C) did. 0 = off.
    sigreg_weight: float = 0.0
    sigreg_dirs: int = 256  # M random projection directions per step
    sigreg_knots: int = 17  # quadrature knots on [-5, 5]
    sigreg_warmup_steps: int = 0  # linear 0->full ramp (separate from ac_warmup)


@dataclass
class BehaviorDistillConfig:
    """Counterfactual caption behavior distillation (training only)."""

    enabled: bool = False
    teacher_kind: str = "clip"
    teacher_name: str = "openai/clip-vit-base-patch16"
    teacher_out_size: int = 224
    teacher_output_layer: int = -2
    interface_checkpoint: str | None = None
    corruption: str = "shuffle"
    eps: float = 1e-6


@dataclass
class KVInterfaceDistillConfig:
    """Training-only image K/V interface distillation from a captioning VLM."""

    enabled: bool = False
    teacher_checkpoint: str | None = None
    # One-based decoder layers. K is captured after k_norm and before RoPE;
    # V is captured directly after v_proj.
    layers: list[int] = field(default_factory=lambda: [16, 20, 24, 28])
    weight: float = 1.0
    k_weight: float = 1.0
    v_weight: float = 1.0
    eps: float = 1e-6


@dataclass
class AttentionRoutingDistillConfig:
    """All-layer text-to-image attention-interface distillation.

    The routing margin is always matched. ``message_weight > 0`` additionally
    matches the image-only attention output after head mixing and ``o_proj``;
    ``logit_weight > 0`` matches the successful encoder VLM's next-token
    distribution on the same caption prefixes. ``visual_evidence_weight > 0``
    instead matches only the image-caused vocabulary evidence after subtracting
    each model's shape-matched null-image prediction. ``visual_weighted_kl_weight``
    matches the full teacher distribution but emphasizes positions where the
    teacher changes under that null image. ``visual_intervention_kl_weight``
    matches both real and null distributions so the student cannot satisfy the
    objective with an image-independent shortcut. These add no inference-time parameters.
    """

    enabled: bool = False
    teacher_checkpoint: str | None = None
    weight: float = 1.0
    # The original teacher routing-margin objective remains the default. Set to
    # zero for message-only causal interface alignment where matching the
    # external encoder's total image attention mass is not a required condition.
    margin_weight: float = 1.0
    # Uniformly subsample long captions to bound the diagnostic QK recompute.
    # Every decoder layer still participates and receives equal weight.
    max_queries_per_sample: int = 64
    huber_delta: float = 1.0
    message_weight: float = 0.0
    # Match only the image-caused message increment at every decoder layer:
    # message(real) - message(shape-matched gray). This preserves each model's
    # language/common component instead of forcing incompatible absolute states.
    message_content_weight: float = 0.0
    # Remove the per-query batch mean before matching content increments. This
    # discards the generic natural-image-vs-gray direction and retains only the
    # cross-image semantic variation needed for grounding.
    message_content_centered: bool = False
    # Robust relative vector error on the centered content increment. Direction
    # plus log-RMS can tolerate a large orthogonal residual because both terms
    # are bounded; this term directly penalizes that residual in teacher-RMS
    # units without adding inference parameters.
    message_content_vector_weight: float = 0.0
    # Scale the paired teacher real-minus-gray target. The causal intervention
    # sweep found that the integrated LM consumes a fractional external-encoder
    # message best; 1.0 preserves the historical objective.
    message_content_target_scale: float = 1.0
    # Keep the zero-initialized correction branch from changing the student's
    # gray/common image message while it learns the real-minus-gray increment.
    # This enforces the other half of the successful causal intervention:
    # student_gray + target_scale * teacher_content_delta.
    message_null_preservation_weight: float = 0.0
    # Keep the complete gray/common image message fixed to the pre-alignment
    # ARM-C checkpoint while shared Q/K/V/O learns the teacher's semantic
    # real-minus-gray increment. Unlike correction-only preservation, this also
    # constrains edits to the native attention projections themselves.
    message_null_reference_checkpoint: str | None = None
    message_null_reference_weight: float = 0.0
    # Teacher->student KL over each head's conditional distribution among image
    # keys. The routing-margin term separately supervises total image mass.
    distribution_weight: float = 0.0
    logit_weight: float = 0.0
    visual_evidence_weight: float = 0.0
    # Match the real-vs-null log-probability delta of each supervised next
    # token directly. Unlike the full-vocabulary evidence metric, this cannot
    # score well while assigning the reference token an image effect of the
    # wrong sign.
    visual_target_weight: float = 0.0
    # Full-vocabulary teacher KL, weighted by how much replacing the image
    # with gray changes the teacher distribution at each caption position.
    visual_weighted_kl_weight: float = 0.0
    # Match the full teacher vocabulary distribution under both the real-image
    # and gray-image interventions, with gradients through both student paths.
    visual_intervention_kl_weight: float = 0.0
    # Scale ordinary caption CE independently so a strict interface-fit phase
    # can prove that its teacher condition was met without a competing target.
    caption_ce_weight: float = 1.0
    message_amplitude_weight: float = 0.25
    message_huber_delta: float = 1.0
    message_amplitude_eps: float = 1e-3
    message_cosine_eps: float = 1e-6


@dataclass
class LearnableQueryConfig:
    """Learnable CLIP-distillation queries (BREEN arXiv:2503.12446 port, spec
    2026-06-24; SIMPLIFIED to single-pool in ST-3, audit §5). A trainable
    nn.Parameter(num_query, hidden) on the ForCausalLM, spliced in at each
    "<query>" placeholder (one block per image), routed to the visual FFN expert,
    and label-masked (excluded from CE). The simplified breen distill method
    aligns ALL num_query query rows to ONE adaptive avg-pool of the CLIP grid to
    a √num_query × √num_query grid (no fine/coarse two-pool split). Structural —
    it sizes the Parameter, so it lives on the model config and serializes into
    checkpoint config.json (visual_aux pattern).
    enabled=False = no Parameter built, bit-identical baseline."""

    enabled: bool = False
    # Number of learnable query rows = the breen single-pool target row count.
    # Must be a perfect square (the CLIP grid is adaptive-pooled to a
    # √num_query × √num_query grid): 64 = 8×8 (default, arm 9). The pre-ST-3
    # two-pool BREEN split this into num_fine(64, 8×8) + num_coarse(36, 6×6) = 100.
    num_query: int = 64
    # Where the data path emits the "<query>" placeholder relative to the image
    # and the user text: "after_image" (BREEN pretrain: image then queries) |
    # "after_text" (BREEN SFT: queries attend the question, placed after it).
    placement: str = "after_image"


@dataclass
class CrossModalMaskConfig:
    # "none" (default, bit-identical baseline) | "prefix_lm" | "img2q_window" |
    # "image_bidir" | "image_encoder" | "delayed_vision" |
    # "reader_bottleneck" | "internal_query". The latter uses text-routed
    # persistent query tokens: image->own image, query->own image/query block,
    # text->causal query/text only. No caption feedback into query memory.
    # image_bidir adds non-causal edges only between patch
    # rows carrying the same image-block id; text and cross-image behavior stay
    # causal. delayed_vision is for an external encoder: image rows are
    # identity-held and unreadable before the configured fusion layer, then
    # follow the ordinary causal decoder contract. reader_bottleneck keeps native
    # self-attention modality-isolated through the complete stack and reserves
    # window for the separate image-reader layers that provide the sole
    # text-query -> image-memory path.
    # prefix_lm: bidirectional attention over [system+image+question], causal
    # suffix, loss unchanged (PaliGemma masking). img2q_window: image-query
    # rows attend question keys in decoder layers window[0]..window[1] only
    # (1-based, inclusive) — the forced-early-fusion arm.
    mode: str = "none"
    window: list[int] = field(default_factory=lambda: [1, 9])
    # First 1-based decoder layer where ordinary text query rows may attend
    # image keys under image_encoder or delayed_vision mode. 1 preserves the
    # original early-fusion behavior; e.g. 16 isolates text from image in layers
    # 1..15, then lets the clean text read image features in layers 16..28. Under
    # delayed_vision those image rows are also identity-held through layer 15.
    # No new parameters.
    text_fusion_start_layer: int = 1
    # Reserved for a future symmetric-window variant. Delayed fusion above does
    # implement its required per-layer decode masking, but not this separate
    # mode; True remains rejected.
    bidirectional: bool = False


@dataclass
class VisionDistillTransplantConfig:
    """Stage-1 native-Qwen checkpoint transplanted into the full causal LM.

    ``continue_distillation`` keeps the original frozen SigLIP2 teacher and the
    trained Stage-1 readout active beside caption CE.  The readout itself stays
    frozen, so the auxiliary objective constrains the visual representation
    rather than letting a fresh/adaptive head hide representation drift.
    ``continue_distillation_all_layers`` applies that same frozen readout and
    final SigLIP2 target uniformly to every post-block image state. It adds no
    parameter or inference-time operation; false preserves final-only retention.
    ``continue_distillation_exact_readout`` also copies the Stage-1 final
    RMSNorm into the frozen training-only readout. This is required when Stage-1
    trained the shared Qwen trunk (ARM A/B), because its final norm is no longer
    necessarily equal to the base LM norm that the transplant deliberately
    leaves untouched. The copied norm is never called by caption inference.
    ``freeze_visual_ffn`` is the cheaper mechanistic ablation: caption CE still
    trains the patch projection and shared attention, but not ARM C's routed
    visual FFNs.
    """

    enabled: bool = False
    checkpoint: str | None = None
    num_layers: int = 12
    mrope_section: list[int] = field(default_factory=lambda: [24, 20, 20])
    continue_distillation: bool = False
    continue_distillation_all_layers: bool = False
    continue_distillation_exact_readout: bool = False
    distillation_weight: float = 1.0
    # Per-step factor on distillation_weight over trainer.max_steps: "constant"
    # (always 1), "cosine" (1 -> 0 along a half cosine) or "first_fraction" (1 for the
    # first distillation_weight_fraction of training, then 0, when the teacher and
    # readout stop running).
    distillation_weight_schedule: str = "constant"
    distillation_weight_fraction: float = 0.5
    freeze_visual_ffn: bool = False


@dataclass
class CaptionTokenDropoutConfig:
    """S1 caption-token (input word) dropout regularizer (exp10). During Stage-1
    caption pretraining the model can lower the loss by predicting the next
    caption word from the previous words and ignoring the image (the
    language-prior trap). This blanks a random fraction of the model's OWN
    teacher-forcing caption INPUT tokens — the supervised caption positions
    (labels != ignore_index; in the `plain` recipe the whole caption is
    supervised) — so it cannot lean on its own preceding words and must read the
    image. INPUT side only: the dropped positions' input embeddings are zeroed
    (the repo's "blank" idiom, == grounding corruption — no new params, no
    tokenizer dependency, trivially bit-identical when off); `labels` are NEVER
    touched, so every position stays supervised. Image / audio / query / BOS /
    prompt tokens are all ignore_index already, so they are never dropped. The
    rate ramps linearly p_start -> p_end across the optimizer-step budget
    (max_steps), computed from the rank-identical HF Trainer global_step (NOT a
    per-microbatch counter, which would diverge under grad-accum/DDP). Pure
    forward-time loss with no module to build, so the dials flatten onto
    VLMConfig in vlm.vlm (grounding/cross_modal pattern). enabled=False =
    bit-identical baseline (the forward never touches the embeddings)."""

    enabled: bool = False
    # Drop probability at step 0.
    p_start: float = 0.10
    # Drop probability at/after the final optimizer step (max_steps).
    p_end: float = 0.30


@dataclass
class LanguageAnchorConfig:
    """Training-only visual-to-language residual-space alignment.

    A frozen base Qwen text tower encodes each supervised concise caption. The
    image rows after every decoder layer are mean-pooled and contrastively
    aligned to that caption representation with one depth-normalized objective.
    No module or parameter is added to the inference graph. ``enabled=False``
    leaves the baseline path bit-identical.
    """

    enabled: bool = False
    weight: float = 1.0
    temperature: float = 0.07
    caption_ce_weight: float = 0.0
    max_tokens: int = 64
    teacher_name: str = "Qwen/Qwen3-0.6B"


@dataclass
class ReverseNativeAlignmentConfig:
    """Alternating caption-only text-to-native-manifold alignment.

    Even optimizer steps use ordinary image-to-caption CE. Odd optimizer steps
    feed only the supervised caption tokens to the shared language stack and
    align its final EOS hidden state directly to the frozen Stage-1 native L28
    pooled image state with ``1 - cosine``. The teacher is training-only and no
    predictor, adapter, or inference-time module is created.
    """

    enabled: bool = False
    teacher_checkpoint: str | None = None


@dataclass
class FinalTokenDistillConfig:
    """Frozen external VLM final-token KL on real caption prefixes only."""

    enabled: bool = False
    teacher_checkpoint: str | None = None
    weight: float = 1.0
    loss_chunk_size: int = 64


@dataclass
class VisualEffectDistillConfig:
    """Training-only autoregressive visual-effect distillation.

    On the same real caption prefixes, a successful encoder-backed teacher and
    the strict-native student are each evaluated with the real image and a
    shape-matched gray image. The auxiliary matches their centered vocabulary
    log-probability shifts, so the language prior cancels and gradients enter
    the student's actual image-to-next-token path. It adds no inference module.
    """

    enabled: bool = False
    teacher_checkpoint: str | None = None
    weight: float = 1.0
    null_pixel_value: float = 127.0 / 255.0
    loss_chunk_size: int = 64


@dataclass
class VisualCreditCEConfig:
    """External-teacher visual credit used to reweight caption CE.

    The frozen encoder-backed teacher compares each gold caption token under
    the correct image and a shape-matched cyclic donor. Only the positive
    gold-token log-probability gain becomes a detached CE weight. This replaces
    ordinary caption CE rather than adding a third loss, and creates no
    inference-time module.
    """

    enabled: bool = False
    teacher_checkpoint: str | None = None
    # Accept a teacher outside the audited allow-list when its model.safetensors has
    # exactly this sha256 (a new external VLM such as a campaign X-sig run, pinned by
    # content); null accepts only the allow-listed ARM-C encoder teacher.
    teacher_sha256: str | None = None
    loss_chunk_size: int = 64


@dataclass
class GenerationConfig:
    """Text->image generation pathway: continuous flow matching in patch space
    (Transfusion / minit2i MM-JiT style; spec 2026-06-20). Structural dials size
    the x-prediction head + in-context timestep token and set the noise
    schedule; they serialize into checkpoint config.json (visual_aux pattern) so
    the sampler self-describes. enabled=False = understanding-only (no module
    built, no generation forward — bit-identical baseline)."""

    enabled: bool = False
    # Square target canvas edge (px). Patch grid = (resolution // patch_size)^2.
    resolution: int = 384
    # Generation patch edge (px). Generation REUSES the encoder-free connector's
    # patch space, so this MUST equal the connector model patch
    # (visual_encoder.patch_size * pooling_kernel_size, default 16*3 = 48).
    # resolution % patch_size must be 0.
    patch_size: int = 48
    # Flow-matching noise scale (minit2i: 2.0) and logit-normal timestep
    # sampling t = sigmoid(N(t_mu, t_sigma))  (t=1 clean, t=0 pure noise).
    noise_scale: float = 2.0
    t_mu: float = -0.8
    t_sigma: float = 0.8
    # Sampler defaults (inference only): Euler steps + classifier-free guidance.
    sample_steps: int = 100
    cfg_scale: float = 1.0
    # Train-time probability of dropping the text condition (CFG training).
    label_drop: float = 0.1
    # Independent generation embedder (decouples generation from the 48px
    # understanding connector). When True, generation builds its own raw-patch
    # embedder + x-head at embed_patch_size (e.g. 16px -> finer grid, smaller
    # per-patch target -> sharper images; minit2i 32px/256-token mechanism).
    # When False, generation reuses the connector at patch_size (48px, legacy).
    independent_embed: bool = False
    embed_patch_size: int = 16
    # Per-axis position-table size for the independent embedder (>= grid side =
    # resolution // embed_patch_size).
    embed_posemb_size: int = 64
    # Low-rank bottleneck in the generation patch embedder (minit2i/PRX/
    # HiDream-O1 "BottleneckPatchEmbed"): patch_dim -> bottleneck -> hidden. 0 =
    # off (single Linear). HiDream-O1 uses hidden//4 (=512 at hidden 2048).
    embed_bottleneck_dim: int = 0
    # Perceptual losses on the unpatchified x0 prediction vs the clean image
    # (PRX/HiDream-O1 pixel-space recipe; weights from PRX configs). Off by
    # default — pure flow-matching MSE baseline is bit-identical.
    perceptual_enabled: bool = False
    perceptual_lpips_weight: float = 0.1
    perceptual_dino_weight: float = 0.01
    perceptual_lpips_net: str = "vgg"
    perceptual_dino_model: str = "dinov2_vitb14_reg"
    # Resize the x0/gt images to this square edge before the perceptual nets
    # (memory; PRX uses 256 for DINO).
    perceptual_resize: int = 256
    # Noise gating (PixelGen sec 3.4): only apply perceptual losses to LOW-noise
    # samples (t > gate; our convention t=1 clean). PixelGen disables the first
    # 30% high-noise steps -> 0.3. 0 = apply to all samples (PRX behaviour).
    perceptual_t_gate: float = 0.3
    # Warmup: train flow-MSE ONLY for the first N steps, then add perceptual.
    # The zero-init x-head makes step-0 predictions a constant (grey) image; the
    # LPIPS/DINO feature-normalization gradient is singular there and overflows
    # DeepSpeed's bf16 loss scaler (collapses -> training stalls). Warming up
    # lets the flow loss produce a non-degenerate x0 first (PixelGen-style staged
    # training). Counted in micro-batch forwards (== optimizer steps at
    # grad_accum=1); 0 = no warmup.
    perceptual_warmup_steps: int = 1000
    # 2D (axial/interleaved-MRoPE) rotary for the image tokens (FLUX/minit2i/
    # HiDream-O1 via Qwen3-VL): vertically-adjacent patches become close in
    # rotary space. Bit-identical for text/understanding (replaces model.
    # rotary_emb with an MRoPE that reduces to 1D on equal-axis positions).
    rope_2d: bool = True
    # Add each noised patch's mean and log-std to its embedding through a
    # zero-initialized projection: the embedder's per-patch LayerNorm otherwise
    # hides them from the denoiser, which must still predict them (audit 3, 3.12).
    patch_stats: bool = True


@dataclass
class VisualLoraConfig:
    """Vision-pathway LoRA sibling (nepacap F1, 2026-07-12). A parameter-efficient
    alternative to the full-untie MoT visual expert: for IMAGE tokens the routed
    projection is W + (alpha/rank)*B(A(x)) with W the SHARED (frozen) base weight
    and only the low-rank A/B trainable; TEXT tokens use W unchanged (bit-identical
    to baseline). Routed at the SAME per-token image mask as the MoT untie
    (_routed_lora_forward). Structural — the adapters attach at build time (both
    fresh + reload) and serialize into checkpoint config.json; the fresh-build init
    is Kaiming-A / zero-B, so at init (B=0) the forward == frozen base.
    enabled=False = bit-identical baseline. This is the clean single-variable
    comparison to the full-untie MoT visual_expert."""

    enabled: bool = False
    rank: int = 32
    alpha: int = 64
    # Rank-stabilized LoRA uses alpha/sqrt(rank), avoiding the high-rank
    # gradient collapse caused by conventional alpha/rank scaling.
    use_rslora: bool = False
    # Generate each decoder layer's routed delta from the original native visual
    # input rather than that layer's evolving hidden state (deep K/V memory).
    condition_on_input: bool = False
    # null = every decoder layer; else explicit 0-based layer indices. This is
    # independent of visual_expert.layers so a caption-time reader adapter can be
    # restricted to upper layers without changing the transplanted visual FFNs.
    layers: list[int] | None = None
    # LoRA target sublayer leaf names (mirror the MoT untie q/k/v/o + mlp set).
    targets: list[str] = field(
        default_factory=lambda: [
            "q_proj",
            "k_proj",
            "v_proj",
            "o_proj",
            "gate_proj",
            "up_proj",
            "down_proj",
        ]
    )


@dataclass
class TextQueryLoraConfig:
    """All-layer Q-only adapter routed to text tokens.

    This is a mechanistic reader-interface probe, not a general PEFT recipe:
    image-row Q/K/V and every visual-path parameter remain frozen while the same
    low-rank query update is available to text rows in every decoder layer.
    """

    enabled: bool = False
    rank: int = 8
    alpha: int = 8


@dataclass
class CrossModalValueAdapterConfig:
    """Strict low-rank readout for text-query <- image-value messages.

    The adapter is applied uniformly in every decoder layer after isolating the
    image-only attention contribution. It cannot alter image query rows or any
    base projection, so the Stage-1 visual representation stays exact.
    """

    enabled: bool = False
    rank: int = 8
    alpha: int = 8
    # One positive scalar per layer rescales the complete image-only message
    # after the low-rank direction correction. Its log is zero-initialized, so
    # enabling it on an existing adapter checkpoint is initially exact.
    gated: bool = False
    # Replace the static low-rank image-message map by a query-conditioned
    # multiplicative decoder. The branch remains a zero-B exact no-op, but any
    # learned delta must depend jointly on the image message and text query.
    query_conditioned: bool = False
    # Low-rank content matcher added only to text-query x image-key attention
    # logits. Unlike Q-LoRA, it cannot perturb text-to-text attention or image
    # states. One zero-initialized factor makes checkpoint retrofit exact.
    logit_adapter: bool = False
    logit_rank: int = 4
    logit_alpha: int = 4
    # Give each query/KV head its own factors instead of broadcasting one bias
    # to all heads. Under GQA this uses fewer parameters at the same rank.
    logit_headwise: bool = False
    # Zero-initialized additive correction after the fitted value readout and
    # gate. This leaves the existing message bit-exact at retrofit time and gives
    # interface distillation a separate residual branch instead of overwriting
    # the language-compatible base message.
    correction: bool = False
    correction_rank: int = 8
    correction_alpha: int = 8


@dataclass
class EdgeReadAdapterConfig:
    """Nonlinear visual K/V view used only by language query rows.

    Each decoder layer applies ``h + B(SiLU(A(h)))`` to image rows before the
    frozen K/V projections. Image queries continue to use native K/V, separating
    the visual writer from its language reader without a second model pass.
    """

    enabled: bool = False
    rank: int = 64
    # Optional offline PerLayerResidualMLP v1 checkpoint. This is used only to
    # initialize a retrofit; native checkpoints subsequently carry the weights.
    initial_checkpoint: str | None = None


@dataclass
class SeparateImageReaderConfig:
    """Native cross-attention from text rows to native image rows.

    The ordinary self-attention path remains unchanged. A second image-only
    softmax uses its own RMSNorm and K/V projections, then writes through a
    zero-initialized full-rank output projection. This removes image/text
    denominator competition without forcing an uncalibrated visual message into
    the language residual stream.
    """

    enabled: bool = False
    # Parameter-free projection-sharing variant: reuse the native routed Q/K/V/O
    # and add only one zero-init scalar per query head. The second image-only
    # softmax remains, but its head message is mixed before the existing O
    # projection, eliminating all reader K/V/O matrices and their matmuls.
    reuse_native_projections: bool = False
    # Factorized attribution controls. None preserves the legacy all-or-nothing
    # switch above; explicit values independently share the image-memory K/V
    # side and the text-residual O side.
    reuse_native_kv: bool | None = None
    reuse_native_o: bool | None = None
    # Inclusive, one-based decoder-layer window. ``end_layer=None`` preserves
    # the historical all-layer reader, while explicit bounds support matched
    # depth-localization controls without allocating dormant reader weights.
    start_layer: int = 1
    end_layer: int | None = None
    # Optimization controls: identity exp gain starts at one, unlike the
    # historical zero-initialized additive gain. Keep that distinction explicit.
    gain_parameterization: str = "linear"
    gain_init: float = 0.0
    o_init: str = "zero"
    reader_lr_multiplier: float = 1.0
    visual_lr_multiplier: float = 1.0


@dataclass
class SourceRoutedAttentionConfig:
    """Single-pass source routing inside native self-attention.

    ``balanced`` learns one image-vs-text key-count correction per query head.
    ``query_router`` routes exactly ``top_k`` heads of each text query to image
    keys only and supplies a differentiable top-k gate. ``multimodal_text_o``
    gives image-conditioned text queries their own output basis without changing
    Q/K/V or attention. ``conditional_image_reader`` derives the exactly
    image message from the same mixed softmax and writes it through an independent
    output projection. By default every mode keeps one QK/softmax execution.
    ``conditional_separate_sources`` replaces that with two ordinary-width
    attention calls; all variants retain the existing KV cache.
    """

    mode: str = "none"
    top_k: int = 4
    router_init_std: float = 1e-4
    # Constant per-head text->image additive bias, after QK norm/RoPE.
    # Calibrate on training prefixes, never on held-out evaluation images.
    image_bias_init: float = 0.0
    image_bias_lr_multiplier: float = 1.0
    # Dense per-query/per-head calibration of the normalized conditional image
    # message. The gate is initialized to exactly one, so enabling it preserves
    # the ordinary conditional reader before caption training.
    conditional_query_gate: bool = False
    # Keep the native mixed-softmax image mass instead of normalizing it away.
    # QK then retains responsibility for whether/how strongly each text query
    # reads the image; the independent O learns only the visual-to-LM basis.
    conditional_preserve_image_mass: bool = False
    # Replace mixed+image compensation with text-only + image-only messages.
    # Reuses Q/K/V and the conditional O, but executes two ordinary-width SDPAs.
    conditional_separate_sources: bool = False
    # With separate sources: keep the native joint softmax mass instead (R-SEP's
    # joint-mass control). One softmax over every key, its text part through the
    # native O and its image part through the zero-initialized reader O, so it
    # differs from separate sources only in how each source's message is weighted.
    conditional_joint_mass: bool = False
    # Read image states through existing text K/V; preserve visual construction.
    conditional_text_kv_image_read: bool = False
    # Later readers use post-block states from this 1-based layer; 0 disables.
    conditional_cross_layer_source: int = 0
    # Image-only shared-stack sources: none, same (pre-layer), final, double.
    # Diagnostic precomputation; main-pass image construction remains intact.
    conditional_precomputed_source: str = "none"
    # One independent reader O owned by layer 1 and used by every reader.
    conditional_shared_reader_o: bool = False
    # Sum the separately normalized text/image messages before the existing O.
    # Image construction keeps visual O; text rows use text O with no reader O.
    conditional_reuse_text_o: bool = False
    # Only text->image lookup uses pre-RoPE Q/K. Intra-image/text attention
    # retains positions; requires separate_sources and adds no parameters.
    conditional_content_only_image_read: bool = False
    # Share the existing Stage1 visual O between image construction and text
    # reading. Do not allocate/zero-init a conditional reader O.
    conditional_reuse_visual_o: bool = False
    # Reuse the Stage1 visual Q for text->image queries; no new projection.
    conditional_reuse_visual_q: bool = False
    # One zero-initialized learned scalar per layer on the shared-O read branch.
    conditional_zero_output_scale: bool = False
    # Fresh builds only: clone the loaded visual O into an independent reader O.
    conditional_o_init_from_visual: bool = False
    # Zero-init low-rank delta to text Q, used only for image reading, before
    # the existing Q norm/RoPE. No alpha scaling or additional cache.
    conditional_image_q_rank: int = 0
    # Full replacement query for text->image lookup, initialized from text Q.
    conditional_image_q_full: bool = False
    # Per-head log temperature of image-only softmax, initialized at zero.
    conditional_image_temperature: bool = False


@dataclass
class ReadDepthMixConfig:
    """Learned text-to-image read depth inside one native backbone (SMA-56 idea 1).

    An image-only pass through the same stack first yields the image rows at all
    ``num_layers + 1`` depths. Text layer l then reads image keys and values made
    by its own input norm and visual K/V projections from a softmax-weighted mix
    of the per-depth RMS-normalized rows, with one static weight vector per layer
    for K and one for V. The main pass keeps image rows equal to the image-only
    pass, so a one-hot weight on the native depth reproduces native reading.
    """

    enabled: bool = False
    # Separate depth weights for K and V; false shares one vector per layer.
    separate_kv: bool = True
    # Logit bias on the start depth, divided by ``temperature`` in the softmax.
    init_bias: float = 3.0
    temperature: float = 0.6
    # Start depth: native (layer l reads depth l-1) or final (every layer reads
    # the last depth, the encoder reading).
    init_depth: str = "native"
    # Per-depth normalization before mixing; rms is parameter-free.
    depth_norm: str = "rms"
    # Peak LR of the depth logits (same warmup and schedule shape, no decay).
    lr: float = 1e-3
    # Mix detached image rows: weights learn, caption gradient does not reach
    # the image stream through the cross-depth read.
    stop_gradient: bool = False
    # One weight vector per layer; per-head weights are not implemented.
    granularity: str = "layer"


@dataclass
class ImageSelfRetentionConfig:
    """Hold final-layer image rows to the frozen step-0 model's (SMA-56 idea 2).

    The target is the training run's own model at step 0, rebuilt with the run
    (never from resumed weights) and kept outside the state dict and optimizer.
    The loss form is retention's: smooth-L1 amplitude plus cosine direction on
    the final-norm image rows, added to caption CE with ``weight``.
    """

    enabled: bool = False
    target: str = "step0"
    layer: str = "final"
    weight: float = 1.0
    amplitude_weight: float = 1.0
    direction_weight: float = 1.0
    smooth_l1_beta: float = 0.001


@dataclass
class ImageDepthRouterConfig:
    """Learned per-layer routing of image rows in the LM pass (X-dist, Arm R).

    At every decoder layer a linear sigmoid router scores each image row from its
    RMS-normalized residual. A row with gate above 0.5 is processed and its layer
    update scaled by the gate (Mixture-of-Depths); any other row carries its
    residual unchanged and is removed from that layer's keys and values, so it
    costs neither compute nor KV cache there. Text rows are never routed. The loss
    adds ``penalty_weight * mean(gate)`` over image rows and layers, ramped from 0
    at ``penalty_start`` to full at ``penalty_start + penalty_ramp`` (fractions of
    the schedule's steps).

    ``gating`` sets how training applies the gate. ``hard`` (SMA-58's router)
    skips a row with gate at most 0.5 in training as at inference; the caption
    loss then never sees the cost of a skip, and the routed run collapsed to no
    kept rows. ``soft`` processes every image row in training, scales its update
    by the gate and adds ``log(gate)`` to its key's attention logits at that
    layer. Inference keeps the 0.5 rule, and a kept row takes the same scale and
    key bias as in training. The sigmoid temperature falls log-linearly from 1 at
    ``anneal_start`` to ``temperature_end`` at ``anneal_end`` and stays there,
    pushing gates toward 0 or 1 so training approaches the hard rule.

    Two soft-gating training options let the gradient keep reading a row's value
    once the anneal saturates its gate; both are off by default.
    ``straight_through`` trains on the inference forward (the 0.5 rule), and a
    skipped row's gate still gets the gradient of its gate-scaled layer update.
    ``grad_floor`` is the least ``d gate / d logit`` (before the temperature) the
    backward uses, so a saturated gate still moves.
    ``soft_keys`` (with ``straight_through``) keeps every image row visible as a
    key in training with its ``log(gate)`` bias, the soft forward's key path, while
    each row's update still follows the inference rule; off, a skipped row leaves
    the keys in training as at inference and its key gets no gradient.

    ``penalty_layer_weights`` prices each layer's gates separately: the penalty
    is the mean over image rows and layers of ``weight[l] * gate``, so a layer
    with weight 0 can keep its rows for free. Empty (the default) weights every
    layer 1; otherwise it lists one non-negative weight per LM layer.
    """

    enabled: bool = False
    # Router bias at step 0; sigmoid(3) = 0.95 keeps every row.
    init_bias: float = 3.0
    # Price of keeping every image row at every layer, in caption nats per token.
    penalty_weight: float = 0.03
    penalty_start: float = 0.03
    penalty_ramp: float = 0.07
    # Per-layer multipliers of the penalty (one per LM layer); empty prices every layer 1.
    penalty_layer_weights: list[float] = field(default_factory=list)
    # "hard" or "soft"; structural, saved with the checkpoint.
    gating: str = "hard"
    # Soft gating's temperature schedule (fractions of the schedule; 1.0 disables).
    temperature_end: float = 0.05
    anneal_start: float = 0.5
    # Fraction of the schedule where the anneal reaches temperature_end; 1.0 is its end.
    anneal_end: float = 1.0
    # Soft gating's training gradient (off: the soft forward and the sigmoid derivative).
    straight_through: bool = False
    grad_floor: float = 0.0
    # Straight-through only: every row stays a key in training, with its log(gate) bias.
    soft_keys: bool = False
    # Stop the run after this many consecutive logged steps with no image row kept
    # at any layer, counted from penalty_start; 0 disables.
    blind_alarm_logs: int = 20


@dataclass
class SelfDistillConfig:
    """Shared-weight two-pass self-distillation of a native model (Arm S).

    Each sample runs the native single pass and a two-pass path with the same
    weights: the single pass's final image rows (the image-only pass, since the
    image_encoder mask keeps image rows on their own image) are scaled back to
    their stem RMS and enter a second pass with the text as plain causal tokens
    on the text weights, as X-dist's reader reads its tower. Both paths train on
    caption CE; the single pass also matches the two-pass caption-token
    distribution with ``kl_weight * KL(two-pass || single)``, the teacher detached.
    Inference uses the single pass only.

    The two teacher options give the second pass parameters of its own, which the
    single pass never uses, so they train only through the two-pass CE; off keeps
    Arm S bit-identical. ``teacher_norms``: the second pass runs on its own RMSNorm
    gains (input, post-attention, query and key norms of every layer, and the final
    norm), copied from the LM's at a fresh build. ``teacher_connector``: a residual
    two-layer GELU MLP on the spliced image rows, its output layer zero-initialized,
    the analog of X-dist's connector. Both start the teacher at the shared-weight path.

    Two options serve a model meant to run its two-pass path at inference.
    ``single_pass_ce: false`` drops the single pass's own caption CE (and requires
    ``kl_weight: 0``, since the KL trains only the single pass), so the loss is the
    two-pass CE alone, X-dist's objective; the single pass then trains only through
    the image rows it hands to the second pass. ``second_pass_image_reader``: in the
    second pass, each layer's text queries also read the image rows alone, SMA-60
    R-SEP's separate image softmax over the same Q, K and V, written through a
    per-layer W_O that starts at zero, so a fresh reader leaves the two-pass path
    exactly as it was; the single pass never runs it. Both default off.
    ``second_pass_separate_sources`` (requires the reader) makes it R-SEP proper:
    the text queries' plain read in the second pass drops the image keys, so text
    reads text and image in two separate softmaxes and a fresh reader starts the
    second pass's text blind to the image. Default off.

    Two more split why the two-pass path reads the image well (the P early-read
    arms), acting on the second pass only, in training and at inference alike, with
    no parameters. ``second_pass_text_image_cut_layers`` = n (Arm A at 14): in the
    second pass's first n layers, text queries read no image key but each sample's
    first image row, which holds the attention sink; the image rows still run every
    layer, so text reads the encoded image from layer n + 1 on. ``second_pass_image_insert_layer``
    = n (Arm M at 14, with the cut at the same n): the image rows but that first one
    also skip the second pass's first n layers, entering layer n + 1 as their
    second-pass inputs (the spliced rows through the connector) rescaled to the RMS
    of the rows they replace, so no layer below n + 1 processes them. 0 is off for both.
    """

    enabled: bool = False
    two_pass_ce_weight: float = 1.0
    kl_weight: float = 1.0
    teacher_norms: bool = False
    teacher_connector: bool = False
    single_pass_ce: bool = True
    second_pass_image_reader: bool = False
    second_pass_separate_sources: bool = False
    second_pass_text_image_cut_layers: int = 0
    second_pass_image_insert_layer: int = 0


@dataclass
class RecursiveEncodeConfig:
    """Arm L: the two-pass path's encoding pass looped with shared weights.

    The encoding pass (the native single pass, whose image_encoder mask keeps image
    rows on their own image) runs ``iterations`` times instead of once, on the same
    weights, over the image rows alone; the reading pass is unchanged and still runs
    once. Between iterations the state is a residual written back onto the ORIGINAL
    stem rows, never a replacement: ``V^(k+1) = V^(1) + sum_l A_l(H_l^(k)) + e_k``,
    where ``A_l`` is a zero-initialized residual GELU MLP of the RMS-normalized row
    at layer ``l`` (``fuse_layers``, 1-based, scaled by the row's own stem RMS, as
    the two-pass splice scales its connector) and ``e_k`` is a zero-initialized
    per-iteration embedding at that same scale. The final decoder layer's connector
    IS ``self_distill.teacher_connector``, so listing it adds no parameters; the
    other fuse layers get their own connector under ``model.recursive_encoder``.

    The loss is the two-pass caption CE alone, as Arm P's is, with geometric
    per-iteration weights ``w_k ∝ loss_decay^(K-k)`` summing to one. With
    ``sample_depth`` (AdaLoop's unbiased depth sampling) each optimizer step draws
    one ``k ~ Categorical(w)``, unrolls to iteration k and takes that CE, an
    unbiased estimate of ``sum_k w_k CE_k`` at the cost of ``E[k]`` iterations; the
    draw is identical on every rank, so every rank runs the same graph. Off, every
    iteration is unrolled and supervised, which costs K encoding and K reading
    passes. Because iteration k's compute is a strict prefix of iteration k+1's and
    the reader is the same function throughout, this is deep supervision along one
    trajectory rather than the single-pass/two-pass conflict of ``single_pass_ce``.

    ``eval_iterations`` scores a trained checkpoint at another depth (0: the trained
    ``iterations``); beyond the trained depth the last iteration embedding repeats,
    LoopViT's identity extrapolation. ``iterations: 1`` runs no inter-iteration step
    at all -- no connector of this module and no embedding is reached -- so the path
    is bit-identical to Arm P's.
    """

    enabled: bool = False
    # K, the encoding iterations; 1 is Arm P's single encoding pass.
    iterations: int = 1
    # 1-based decoder layers whose output feeds the next iteration's input.
    fuse_layers: list[int] = field(default_factory=lambda: [28])
    iteration_embedding: bool = True
    # r of the geometric per-iteration loss weights w_k ∝ r^(K-k).
    loss_decay: float = 0.6
    sample_depth: bool = True
    # Evaluation-only depth override; 0 uses the trained ``iterations``.
    eval_iterations: int = 0


@dataclass
class GlobalLoraConfig:
    """Ordinary modality-agnostic LoRA on the shared decoder projections.

    Unlike ``VisualLoraConfig``, this delta is active for every image and text
    token. It can therefore be folded exactly into the shared base matrices and
    removed before inference/export.
    """

    enabled: bool = False
    rank: int = 128
    alpha: int = 128
    targets: list[str] = field(
        default_factory=lambda: [
            "q_proj",
            "k_proj",
            "v_proj",
            "o_proj",
            "gate_proj",
            "up_proj",
            "down_proj",
        ]
    )


@dataclass
class AudioLoraConfig:
    """Audio-pathway routed LoRA (audio port of nepacap F1, 2026-07-15). The audio
    analog of VisualLoraConfig: for AUDIO soft-token positions the routed projection
    is ``W + (alpha/rank)*B(A(x))`` with W the SHARED (frozen) base weight and only
    the low-rank A/B trainable; every other token (text prompt + answer) uses ``W``
    unchanged (bit-identical to baseline). Routed at the per-token AUDIO mask (the
    spliced ``audio_token_index`` frames) via the SAME instance-level
    ``_routed_lora_forward`` the vision LoRA uses, so the adapters attach at build
    time (both fresh + reload), serialize into checkpoint config.json, fire on BOTH
    the training forward and generate(), and are Kaiming-A / zero-B initialized (at
    init B=0, forward == frozen base). enabled=False = bit-identical baseline. Use
    on the audio-only model (vision disabled); mutually exclusive with the vision
    LoRA per projection is a non-issue there (no vision pathway to overlap)."""

    enabled: bool = False
    rank: int = 32
    alpha: int = 64
    # Decoder layers to attach to (0-based). None = every layer.
    layers: list[int] | None = None
    # LoRA target sublayer leaf names (mirror the vision LoRA q/k/v/o + mlp set).
    targets: list[str] = field(
        default_factory=lambda: [
            "q_proj",
            "k_proj",
            "v_proj",
            "o_proj",
            "gate_proj",
            "up_proj",
            "down_proj",
        ]
    )


@dataclass
class CappaConfig:
    """CapPa [MASK] parallel decoding (nepacap F3, arXiv:2306.07915, 2026-07-12).
    Suppress the language prior by predicting the caption from the image ALONE:
    for a per-example random FRACTION of training samples each step, (a) replace
    the supervised caption INPUT embeddings (labels != ignore_index) with a single
    learned [MASK] token embedding, and (b) make attention over that caption region
    NON-causal (parallel) — caption tokens attend to image + prompt context but NOT
    autoregressively to each other. The remaining (1-fraction) run normal
    autoregressive teacher-forced causal. NEPA aux + caption CE losses are
    UNCHANGED; only the caption input embeddings + attention mask change for the
    parallel fraction. TRAIN-ONLY (self.training gated); inference stays AR.
    Requires trainer.attn_implementation=sdpa (the 4D parallel mask bypasses FA2).
    parallel_fraction=0.0 = bit-identical baseline (mask token inert, no 4D mask)."""

    parallel_fraction: float = 0.0
    # Paper-style full masked-text attention and shifted predictor inputs.
    # False preserves historical self-only CapPa-inspired checkpoints.
    full_attention: bool = False


@dataclass
class ModelConfig:
    name: str = MISSING
    # Same mixed image XY/text 1D RoPE without requiring Stage1 transplantation.
    native_image_rope: bool = False
    # Optional safetensors of initial weights, named by this model's state-dict keys,
    # copied over a fresh build after every other initialization (vlm.utils.init_state):
    # PORTAL closed-form inits and cross-wired models. Null builds as before.
    init_state: str | None = None
    visual_encoder: VisualEncoderConfig = field(default_factory=VisualEncoderConfig)
    language_model: LanguageModelConfig = field(default_factory=LanguageModelConfig)
    connector: ConnectorConfig = field(default_factory=ConnectorConfig)
    audio: AudioConfig = field(default_factory=AudioConfig)
    visual_aux: VisualAuxConfig = field(default_factory=VisualAuxConfig)
    visual_expert: VisualExpertConfig = field(default_factory=VisualExpertConfig)
    visual_residual_bridge: VisualResidualBridgeConfig = field(
        default_factory=VisualResidualBridgeConfig
    )
    visual_lora: VisualLoraConfig = field(default_factory=VisualLoraConfig)
    text_query_lora: TextQueryLoraConfig = field(default_factory=TextQueryLoraConfig)
    cross_modal_value_adapter: CrossModalValueAdapterConfig = field(
        default_factory=CrossModalValueAdapterConfig
    )
    edge_read_adapter: EdgeReadAdapterConfig = field(default_factory=EdgeReadAdapterConfig)
    separate_image_reader: SeparateImageReaderConfig = field(
        default_factory=SeparateImageReaderConfig
    )
    source_routed_attention: SourceRoutedAttentionConfig = field(
        default_factory=SourceRoutedAttentionConfig
    )
    read_depth_mix: ReadDepthMixConfig = field(default_factory=ReadDepthMixConfig)
    image_self_retention: ImageSelfRetentionConfig = field(default_factory=ImageSelfRetentionConfig)
    image_depth_router: ImageDepthRouterConfig = field(default_factory=ImageDepthRouterConfig)
    self_distill: SelfDistillConfig = field(default_factory=SelfDistillConfig)
    recursive_encode: RecursiveEncodeConfig = field(default_factory=RecursiveEncodeConfig)
    global_lora: GlobalLoraConfig = field(default_factory=GlobalLoraConfig)
    # Audio port of the vision LoRA (nepacap F1): routed to the audio soft tokens.
    audio_lora: AudioLoraConfig = field(default_factory=AudioLoraConfig)
    cappa: CappaConfig = field(default_factory=CappaConfig)
    learnable_query: LearnableQueryConfig = field(default_factory=LearnableQueryConfig)
    visual_prefix: VisualPrefixConfig = field(default_factory=VisualPrefixConfig)
    cross_modal_mask: CrossModalMaskConfig = field(default_factory=CrossModalMaskConfig)
    vision_distill_transplant: VisionDistillTransplantConfig = field(
        default_factory=VisionDistillTransplantConfig
    )
    grounding: GroundingConfig = field(default_factory=GroundingConfig)
    visual_distill: VisualDistillConfig = field(default_factory=VisualDistillConfig)
    behavior_distill: BehaviorDistillConfig = field(default_factory=BehaviorDistillConfig)
    kv_interface_distill: KVInterfaceDistillConfig = field(default_factory=KVInterfaceDistillConfig)
    attention_routing_distill: AttentionRoutingDistillConfig = field(
        default_factory=AttentionRoutingDistillConfig
    )
    generation: GenerationConfig = field(default_factory=GenerationConfig)
    caption_token_dropout: CaptionTokenDropoutConfig = field(
        default_factory=CaptionTokenDropoutConfig
    )
    # Parameter-free caption pilot dials; both default to the existing route.
    caption_block_fraction: float = 0.0
    shared_image_preparation: bool = False
    # Official DeepStack dummy_local: add projected input image rows before
    # these zero-based decoder layers; retain the ordinary input visual path.
    deepstack_layers: list[int] = field(default_factory=list)
    # Two-pass ARM-E diagnostic: visual tower delegates FFN to the reader.
    arm_e_shared_ffn: bool = False
    # Co-evolving visual work and language image states, with previous-layer
    # increments; delta adds no parameters, linear_delta learns one shared map.
    native_dual_image_stream: str = "none"
    language_anchor: LanguageAnchorConfig = field(default_factory=LanguageAnchorConfig)
    reverse_native_alignment: ReverseNativeAlignmentConfig = field(
        default_factory=ReverseNativeAlignmentConfig
    )
    visual_effect_distill: VisualEffectDistillConfig = field(
        default_factory=VisualEffectDistillConfig
    )
    visual_credit_ce: VisualCreditCEConfig = field(default_factory=VisualCreditCEConfig)
    final_token_distill: FinalTokenDistillConfig = field(default_factory=FinalTokenDistillConfig)


@dataclass
class StreamSourceConfig:
    # One image source of dataset.type "hf_stream_mix" (vlm.data.hf_stream_distill).
    # Its share of every microbatch's image rows is weight / (sum of weights).
    weight: float = 1.0
    # Loader workers of this source per rank; a streaming worker holds one HTTP
    # connection, and dataset.max_stream_connections_per_rank bounds their sum.
    workers: int = 1
    # Hugging Face dataset repository and the revision (commit sha) it is pinned to.
    repo: str | None = None
    revision: str | None = None
    # Repository-relative globs of the files to read (all parquet or all tar).
    data_files: list[str] = field(default_factory=list)
    # Image column (parquet) or tar member extension (WebDataset).
    image_key: str = "image"
    # Images read per row: frames of a multi-frame image (a document TIFF) or items of
    # a list-of-images column (the pages of a Docmatix document).
    max_frames: int = 1
    # Examples in the source's `datasets` shuffle buffer; null uses dataset.shuffle_buffer_size.
    shuffle_buffer: int | None = None
    # Directory holding any already-downloaded files with the repository's layout; those
    # are read from disk and the rest streamed. With repo null, the files are all local.
    local_dir: str | None = None
    # Instead of a repository: the local ImageNet root, read map-style like dataset.type imagenet.
    imagenet_root: str | None = None


@dataclass
class DatasetConfig:
    name: str = MISSING
    # type "json": local LLaVA-style json/jsonl/yaml-mixture (path + image_folder
    #   required — validated at load time, not by the schema, because the
    #   "energon" type legitimately omits them).
    # type "energon": stream samples from Azure Blob via Megatron-Energon; data
    #   location comes from `folders` instead of path/image_folder.
    type: str = "json"
    path: str | None = None
    lazy_preprocess: bool = True
    is_multimodal: bool = True
    early_mix_text: bool = False
    image_folder: str | None = None
    audio_folder: str | None = None  # root for samples' relative "audio" paths
    image_aspect_ratio: str = "square"
    image_token: str = "<image>"
    # --- streaming dials (type: "energon" only) ---
    # blob folder -> blend weight; a single entry means no blending. Each folder
    # must contain a prepared <jsonl_name> (auto-prepared on first use).
    # Mutually exclusive with `wds_path` (the prepared-WebDataset layout below).
    folders: dict[str, float] | None = None
    jsonl_name: str = "train.jsonl"
    # Prepared-WebDataset layout (type "energon" only; mutually exclusive with
    # `folders`). Point this at an `energon prepare` output directory — tar
    # shards (`{00000..NNNNN}.tar`) + a `.nv-meta/` dir holding a
    # `CrudeWebdataset` dataset.yaml — to stream samples whose image bytes are
    # bundled IN the tar (one sequential GET per ~10k samples) instead of the
    # loose-file jsonl layout (one Azure GET per image). Selects the WDS cooker
    # + loader branch (vlm.data.energon_wds). Accepts a full
    # `msc://<profile>/<container>/...` URL or a container-relative path
    # (resolved through the same MSC profile/container as `folders`). The in-tar
    # `.json` carries the SAME {id, source, messages} schema as the jsonl path.
    wds_path: str | None = None
    # Image-only Stage-1 source map for type "vision_distill_mix". Supported
    # keys are imagenet, dcvlm, and cc12m; values are local dataset roots. Every
    # configured source receives an equal share of actual decoded image rows.
    sources: dict[str, str] | None = None
    # Image sources of type "hf_stream_mix": Hugging Face datasets streamed at pinned
    # revisions and optionally the local ImageNet, mixed by weight (StreamSourceConfig).
    stream_sources: dict[str, StreamSourceConfig] | None = None
    # (horizontal, vertical) difference-hash pairs (.npy) of images Stage-1 must not see, from
    # devtools/build_stage1_exclusion_hashes.py, and the file's sha256 the run checks.
    exclusion_hashes: str | None = None
    exclusion_hashes_sha256: str | None = None
    # An image is excluded when both of its hashes are within this many bits of a listed pair.
    exclusion_hamming_radius: int = 2
    max_stream_connections_per_rank: int = 8
    # Alternate ImageNet-only and ordinary caption microbatches from step zero.
    # ImageNet rows per microbatch are fixed independently of caption batching.
    joint_imagenet_root: str | None = None
    joint_imagenet_batch_size: int = 144
    # Conversation structure of this dataset's samples, used to validate the
    # trainer template choice (#5). "instruct" = multi-turn chat data, which
    # needs a chat template (e.g. trainer.version=qwen_2_5); pairing it with the
    # 2-turn `plain` caption template silently drops all human text except media
    # placeholders. "caption" = 2-turn caption data, compatible with `plain`.
    # "auto" (default) skips the check (back-compat for json datasets and
    # unclassified mixtures).
    conversation_kind: str = "auto"
    shuffle_buffer_size: int = 10000
    # Energon's shuffle and blend seed (WorkerConfig.seed_offset). trainer.seed does
    # not change the stream, so a seed replicate that should also see a different
    # sample order sets this; 0 is the order every earlier run saw.
    stream_seed_offset: int = 0
    max_samples_per_sequence: int | None = 100
    # energon owns DataLoader workers AND rank sharding; the HF trainer's
    # dataloader_num_workers must stay 0 for this dataset type.
    num_workers: int = 4
    # Length-grouped batching (type "energon" only): upper edges of the
    # effective-length buckets (post-splice tokens: text + per-image patches
    # + per-audio frames + per-query BREEN rows when learnable_query is on).
    # Samples batch only within their bucket, so padding
    # is bounded by bucket width. None = no bucketing. Buckets are
    # worker-local — keep them few and wide so each fills promptly.
    length_buckets: list[int] | None = None
    # Token-budget batching (needs length_buckets): each bucket flushes
    # batch_token_budget // bucket_edge samples per batch, giving every
    # micro-batch ~constant effective tokens — uniform GPU memory and large
    # batches on short buckets. Samples-per-step then VARIES (tokens stay
    # ~constant); trainer.per_device_train_batch_size becomes the loader
    # default only. None = fixed batch size per bucket.
    batch_token_budget: int | None = None
    use_local_jsonl: bool | None = None  # None = prefer a local jsonl copy if present
    # Strip the empty `<think>\n\n</think>` prefix that distilled caption sets
    # (e.g. Bee Stage-1) prepend to every assistant turn, so the boilerplate
    # never enters the loss. Whitespace-bodied blocks only — real reasoning
    # text is preserved. Energon path only.
    strip_empty_think: bool = False
    # Caption-only information-density curriculum. ``first_sentence`` keeps the
    # leading sentence and caps it by words in the shared JSON/Energon message
    # bridge. ``full`` preserves the historical target exactly.
    caption_text_mode: str = "full"
    caption_max_words: int = 32
    # Optional offline student-prefix snapshot for DAgger-style caption
    # alignment. Each JSONL row maps the original supervised target token
    # sequence to one fixed student-generated token sequence. The Energon
    # encoder replaces only that target span; image preprocessing, sampling,
    # prompt/read-token geometry, and all model parameters remain unchanged.
    caption_token_override_path: str | None = None
    # Fail instead of silently falling back to the GPT target when a snapshot
    # path is active but the current sample is absent. This makes an on-policy
    # prefix experiment prove that its required condition actually held.
    caption_token_override_required: bool = False
    # Image-placeholder layout inside human turns (plan 2026-06-10, access
    # arms): "keep" preserves today's layout on both paths; "question_first"
    # / "sandwich" / "random" rewrite single-image human turns. Applied on
    # the energon path after placeholder injection and on the local-json
    # path after preprocess_multimodal's image-first normalization.
    image_position: str = "keep"
    # --- generation task (text->image flow matching; spec 2026-06-20) ---
    # "understanding" (default) = image->text chat encoder; "generation" =
    # caption->image: each record yields (caption prompt, target image patches
    # at a fixed canvas); "vision_distill" is image-only native Stage-1 and
    # never initializes or tokenizes captions.
    task: str = "understanding"
    # Generation target canvas edge (px); must be a multiple of the connector
    # model patch (visual_encoder.patch_size * pooling_kernel_size, default 48).
    gen_resolution: int = 384
    # Max caption (prompt) tokens for the generation condition.
    gen_caption_max_len: int = 128
    # Generation target patch edge (px). null -> use the connector's 48px model
    # patch (legacy, reuse-the-connector path). Set to model.generation.
    # embed_patch_size (e.g. 16) when model.generation.independent_embed is on,
    # so the dataloader patchifies targets at the SAME granularity the model's
    # independent gen embedder + x-head expect (else 768-vs-6912 dim mismatch).
    gen_patch_size: int | None = None


@dataclass
class UnfreezeConfig:
    """Which parts of the base transformer TRUNK to unfreeze.

    These three flags govern ONLY the base trunk, NOT the visual capacity:
      * train_vision_model   -- the vision tower / encoder (n/a for encoder-free)
      * train_language_model -- the TEXT trunk: attention, text FFN, token
                                embeddings, lm_head
      * train_connector      -- the vision->LLM connector / embedder

    The per-layer visual experts (FFN ``mlp_visual`` / norm ``norm_visual`` /
    attention ``proj_visual`` + their sigmoid gates), the learnable queries, and
    the visual distill head are NOT controlled here: they are always trained when
    present, force-enabled in ``train/set_trainable.py:set_trainable_params``
    independent of these flags. So a frozen-LM stage (train_language_model=False)
    still trains its visual capacity -- deliberate, to avoid the silent-no-op
    trap where a frozen-LM arm would otherwise never train its visual experts.
    In the trainable-params log those params are counted under their own
    ``visual_expert`` group, not under ``language_model``.
    """

    train_vision_model: bool = True
    train_language_model: bool = True
    train_connector: bool = True


@dataclass
class LearningRateConfig:
    visual_encoder_learning_rate: float = 1e-4
    language_model_learning_rate: float = 1e-4
    connector_learning_rate: float = 1e-4
    cross_modal_value_gate_learning_rate: float | None = None
    cross_modal_logit_learning_rate: float | None = None
    default_lr: float = 1e-4


@dataclass
class WeightDecayConfig:
    visual_encoder_weight_decay: float = 0.0
    language_model_weight_decay: float = 0.0
    connector_weight_decay: float = 0.0
    default_wd: float = 0.0


@dataclass
class TrainerConfig:
    name: str = MISSING
    output_dir: str = "."
    unfreeze: UnfreezeConfig = field(default_factory=UnfreezeConfig)
    # Constrained caption-alignment phase for an integrated ARM-C checkpoint:
    # train only the patch connector and routed visual FFNs.  The complete
    # language interface (shared attention, text FFNs/norms, embeddings/head)
    # and the visual norms stay fixed, so caption CE cannot lower its loss by
    # rewriting the language path or changing the Stage-1 norm convention.
    visual_alignment_only: bool = False
    # Preserve the patch connector and this many leading ARM-C layers exactly,
    # then use only the remaining routed visual FFNs as the caption interface.
    # Zero keeps the connector + all visual FFNs trainable.
    visual_alignment_preserve_layers: int = 0
    # Freeze the aligned image pathway and shared attention, then adapt only the
    # existing text FFN at every layer. Since image tokens precede caption tokens
    # causally and use mlp_visual, this preserves image states while allowing the
    # text residual stream to learn to read them. Adds no inference parameters.
    text_reader_only: bool = False
    # Stage-1b interface alignment: freeze both modality FFNs, embeddings, and
    # output head, then co-adapt only the existing shared Q/K/V/O projections at
    # every layer. This adds no inference parameters.
    attention_interface_only: bool = False
    # Co-adaptation variant: also train every existing Visual FFN so it can move
    # semantic increments into a subspace shared attention can communicate,
    # while retention and null-reference losses preserve visual/common behavior.
    attention_interface_train_visual_ffn: bool = False
    # Preserve the exact shared Q/K/V/O channel around which Stage-1 trained the
    # routed visual FFNs, while otherwise retaining normal full-VLM caption
    # trainability. This adds no parameter or inference-time operation.
    freeze_shared_attention: bool = False
    # Mechanistic layer-15 bridge experiment: freeze the complete transplanted
    # VLM and optimize only model.visual_residual_bridge.weight.
    visual_residual_bridge_only: bool = False
    # Freeze the complete VLM and optimize only the image-routed visual LoRA A/B
    # matrices selected by model.visual_lora.layers/targets.
    visual_lora_only: bool = False
    # Freeze the complete VLM and optimize only all-layer text-routed q_proj LoRA.
    text_query_lora_only: bool = False
    # Freeze the complete VLM and optimize only the all-layer, strictly gated
    # text-query <- image-value readout adapters.
    cross_modal_value_adapter_only: bool = False
    # Freeze even the existing value readouts/gates and optimize only the
    # all-layer text-query x image-key logit factors.
    cross_modal_logit_adapter_only: bool = False
    # Freeze the fitted image-key selector and optimize only the all-layer
    # text-query <- image-value maps and their scalar gates.
    cross_modal_value_map_only: bool = False
    # Freeze the complete fitted interface and optimize only its zero-initialized
    # all-layer low-rank message-correction branch.
    cross_modal_correction_only: bool = False
    # Freeze the complete VLM and optimize only the all-layer nonlinear K/V view
    # exposed on text-query -> image-key/value edges.
    edge_read_adapter_only: bool = False
    # Freeze the complete VLM and optimize only the all-layer image-only reader
    # norm/K/V/O branch.
    separate_image_reader_only: bool = False
    learning_rate: LearningRateConfig = field(default_factory=LearningRateConfig)
    weight_decay: WeightDecayConfig = field(default_factory=WeightDecayConfig)
    # Weight decay applies only to Linear/conv weight matrices; norm gains,
    # embeddings and bare Parameters are exempt. Set false only to retain the
    # historical HF groups (nn.LayerNorm and biases exempt) when resuming a
    # pre-fix run with nonzero weight decay.
    weight_decay_matrices_only: bool = True
    per_device_train_batch_size: int = 16
    per_device_eval_batch_size: int = 4
    # Precision flags: None means auto-detect; True/False means user override
    bf16: bool | None = None
    fp16: bool = False
    tf32: bool | None = None
    # Precision of the frozen distillation teachers (the Stage-1 SigLIP2 target,
    # Stage-2 continued distillation and the direct distill arm). "autocast"
    # runs them inside the trainer's bf16 autocast, as every run so far did, so
    # their matmuls are bf16 even for an fp32-stored teacher; "fp32" computes the
    # targets in fp32 with autocast and TF32 disabled (audit 3, section 3.3).
    teacher_compute: str = "autocast"
    deepspeed: str | None = None
    num_train_epochs: int = 1
    # Required (> 0) for dataset.type="energon": the streaming loader has no
    # epoch length, so scheduling/stopping must be step-based.
    max_steps: int = -1
    save_strategy: str = "steps"
    save_steps: int = 5000
    save_total_limit: int | None = 20  # None = keep every checkpoint
    save_only_model: bool = False
    logging_steps: int = 1
    # transformers v5 deprecated `warmup_ratio` in favor of `warmup_steps`, which
    # accepts a float < 1 interpreted as a ratio of total training steps.
    warmup_steps: float = 0.0
    lr_scheduler_type: str = "linear"
    # Extra arguments of the HF scheduler named by lr_scheduler_type, e.g. for
    # warmup_stable_decay {num_decay_steps: 18134, decay_type: linear}; empty keeps
    # each scheduler's defaults.
    lr_scheduler_kwargs: dict[str, Any] = field(default_factory=dict)
    # AdamW moments and global gradient-norm clipping, as the HF Trainer applies them.
    adam_beta1: float = 0.9
    adam_beta2: float = 0.999
    adam_epsilon: float = 1e-8
    max_grad_norm: float = 1.0
    gradient_accumulation_steps: int = 1
    # transformers v5 default is the string "none"; passing None yields [None] in
    # post_init (not []), which breaks reporting-integration resolution.
    report_to: str = "none"
    dataloader_num_workers: int = 4
    dataloader_prefetch_factor: int | None = None
    version: str = "v0"
    group_by_length: bool = False
    sequential_sampling: bool = False
    group_by_modality_length: bool = False
    gradient_checkpointing: bool = False
    run_name: str = "small-vlm"
    resume_from_checkpoint: str | None = None
    # Start a new run from another run's full checkpoint (weights, optimizer,
    # scheduler position, RNG and data-stream state), for example a WSD cooldown
    # branch off a long run's stable phase. Unlike resume_from_checkpoint it is
    # used only while trainer.output_dir holds no resumable checkpoint, so a
    # requeued branch continues from its own saves. The branch keeps the source's
    # optimizer groups and base learning rates; its own max_steps and scheduler
    # arguments set the schedule from the source's step on.
    branch_from_checkpoint: str | None = None
    from_pretrained: str | None = None
    seed: int = 42
    attn_implementation: str | None = "flash_attention_2"
    optim: str = "adamw_torch_fused"
    # Training-only chunked cross-entropy (0 = off): drop ignore_index
    # positions before the lm_head matmul, then compute fp32 CE over hidden
    # chunks of this many tokens — never materializing the full
    # (batch*seq, vocab) logits (~25GB fp32 at bs4/seq4k with the 152k vocab).
    # Numerically replicates transformers' ForCausalLMLoss mean reduction.
    loss_chunk_size: int = 0
    # Training-only Spectral Decoupling (Pezeshki et al., NeurIPS 2021):
    # L = CE + weight * mean(raw pre-softmax logits^2), averaged over the
    # vocabulary and valid caption targets. It adds no parameters or inference
    # work. Zero is the exact baseline and positive values require chunked CE.
    spectral_decoupling_weight: float = 0.0
    # Training-only, zero-parameter gradient routing. The forward logits and CE
    # remain exactly those of the real image, while backward subtracts this
    # fraction of the same model's gray-image Jacobian on image-bearing rows.
    # This targets image-independent language-shortcut updates without changing
    # data, targets, architecture, or inference. Requires encoder-free chunked CE.
    counterfactual_gradient_weight: float = 0.0
    # Aux-exit deep supervision for the early-fusion ablation (spec:
    # docs/superpowers/specs/2026-06-05-aux-exit-loss-design.md): at each
    # listed decoder layer k (1-based output index, valid [1, n_layers-1])
    # decode through the SHARED final RMSNorm + lm_head and add the CE to
    # the main loss: L = L_final + aux_exit_weight * sum_k L_k. Empty = off
    # (bit-identical baseline path). Requires loss_chunk_size > 0.
    aux_exit_layers: list[int] = field(default_factory=list)
    # EE-LLM's validated few-exit weight range is 0.1-0.5 (arXiv:2312.04916);
    # only read when aux_exit_layers is non-empty.
    aux_exit_weight: float = 0.25
    # True = detach the shared norm/lm_head weights inside the aux branch so
    # its gradient flows only into layers <= k (fuse for the tied-embedding
    # gradient coupling, arXiv:2603.26663); default False follows the
    # LayerSkip shared-with-grad recipe (arXiv:2404.16710).
    aux_exit_detach: bool = False
    # Visual-aux loss weight λ (spec 2026-06-06): only read when
    # model.visual_aux.objective != "none". L = L_CE + λ·L_visual.
    # AIMv2's literature prior is α=0.4 (arXiv:2411.14402); 0.5 is the
    # user-set value for both v1 arms (spec decision 2026-06-06).
    visual_aux_weight: float = 0.5
    # null = attach the head to the post-final-norm last hidden state;
    # k = decode layer k's output through the shared final RMSNorm first
    # (aux-exit capture mechanism; valid [1, n_layers-1]).
    visual_aux_layer: int | None = None
    # Optimizer dials for the (always-trainable) head; None falls back to
    # default_lr / language_model weight decay.
    visual_aux_head_lr: float | None = None
    visual_aux_head_wd: float | None = None
    # Visual-distill loss weight λ_d (spec 2026-06-21): only read when
    # model.visual_distill.enabled. L = L_CE + λ_d·L_distill. REPA/VoRA use an
    # equal-ish weighting (~0.5-1.0); the head trains with the LM (it falls
    # through to the language_model optimizer group, so no separate lr dial).
    visual_distill_weight: float = 1.0
    # Counterfactual behavior-distillation weight. Caption CE is suppressed while active.
    behavior_distill_weight: float = 1.0
    # Native transformers token accounting, surfaced per log step in wandb
    # (num_input_tokens_seen + train tokens/sec): "non_padding" sums
    # attention_mask across ranks (small per-step gather), "all" counts
    # padding too, "no" disables. Counts input_ids-level tokens — media
    # sentinels count as 1 (the FLOPs metric uses spliced length instead).
    include_num_input_tokens_seen: str = "no"
    # Additional evaluator milestones, independent of the periodic save_steps.
    # Step 0 is a model-only initialization snapshot; positive steps use the
    # normal Trainer checkpoint path (optimizer/scheduler/stream state included).
    milestone_save_steps: list[int] = field(default_factory=list)
    # Collective-op watchdog timeout (seconds). Streaming + token-budget
    # bucketing makes batch-to-batch latency fat-tailed (a rank can wait on a
    # slow bucket flush / Azure stall while peers sit in allreduce) — the
    # 10-min NCCL default killed a run at step 4848; 1h tolerates stalls and
    # lets the run continue instead of paying a full requeue+restore.
    ddp_timeout: int = 3600
    # torch.compile via the HF Trainer (inductor). The multimodal splice and
    # chunked CE graph-break, but the decoder stack (the compute bulk) still
    # compiles; variable spliced lengths settle into dynamic-shape graphs
    # after the first recompile. Validate on a 50-step trial before enabling
    # in production.
    torch_compile: bool = False
    # Training-throughput levers (vlm.train.throughput, docs/training-throughput.md).
    # None changes the optimized parameters, fp32 gradients, DDP reduction or
    # AdamW state. The default-on ones passed the matched 300-step 4xH200 rule
    # (loss within old-vs-old noise, exact resume, COCO/CAPEval not worse) on
    # the precision-control arm. A lever whose preconditions do not hold for a
    # run is skipped, and the applied set is logged at startup and recorded in
    # every checkpoint's config.json (training_throughput_levers).
    #
    # Master switch: false turns every lever below off, restoring the exact
    # computation from before these levers existed, for reproducing or resuming
    # runs started earlier (changing levers mid-run changes numerics there).
    throughput_levers: bool = True
    # Keep activations in the autocast dtype while fp32 master parameters stay
    # fp32: the spliced input embeddings are cast once and RMSNorm applies a
    # bf16 view of its fp32 gain. This is the bf16-storage compute graph with
    # fp32 masters (the Megatron/torchtitan layout); false keeps the fp32
    # residual stream that fp32 storage historically produced under autocast.
    autocast_activations: bool = True
    # Pick routed visual-expert outputs with torch.where instead of the
    # arithmetic text*(1-m)+visual*m blend: identical values, fewer kernels.
    routed_expert_select: bool = True
    # Run each routed visual-expert projection and FFN of the language model on
    # its own rows (text rows through the text weights, image rows through the
    # visual sibling) instead of both experts on every row followed by the
    # select: the same per-row values up to GEMM kernel choice. On the 0.6B
    # ARM-E attention arms the skipped half was 29% of the decoder's linear FLOPs.
    # Opt-in, so existing lines keep their exact numerics; campaign.py
    # --throughput fast turns it on for new lines (docs/training-throughput.md).
    routed_expert_rows: bool = False
    # Train cross_modal_mask.mode=image_encoder layers with compiled
    # FlexAttention on a block-sparse mask instead of memory-efficient SDPA on a
    # dense (B, 1, L, L) mask. Same edges; skips fully masked tiles and the
    # repeat_kv expansion. Requires attn_implementation=sdpa_xmodal; other
    # masks, eval and generation keep SDPA.
    flex_attention: bool = True
    # Train a plain-SDPA language model (attn_implementation=sdpa, no
    # cross-modal mask: the external-tower arms) with compiled FlexAttention on
    # the block-sparse form of its padded causal mask instead of
    # memory-efficient SDPA on the dense mask. Same edges; skips the future
    # half of every row and padding. Eval, generation and towers keep SDPA.
    flex_causal_attention: bool = True
    # >0: compute the chunked caption CE with a fused linear-CE that forms its
    # lm_head/input gradients chunk by chunk in forward (rows per chunk), so no
    # logits are retained or recomputed (replaces VLM_CHECKPOINT_CHUNKED_CE).
    # Same per-chunk GEMM/fp32-softmax arithmetic; 0 keeps the historical loop.
    fused_linear_ce_chunk_size: int = 4096
    # Run HF RMSNorm, SiLU*up gating and rotary embedding as compiled fused
    # kernels (one dynamic-shape compilation each, shared by all layers) instead
    # of ~6-10 eager kernels apiece. Same formulas; fused kernels may keep
    # intermediates in fp32 between the eager path's bf16 roundings.
    fused_elementwise_kernels: bool = True
    # Opt-in, the fastest setting: torch.compile each decoder layer in place
    # (dynamic shapes), fusing the remaining elementwise work and removing most
    # per-op Python/launch overhead (2.11x vs 1.79x steady-state). Its 300-step
    # loss deviation from the baseline reached 0.084% against a 0.068%
    # old-vs-old noise ceiling, so it is not on by default; it later passed a
    # paired-seed check, and campaign.py --throughput fast turns it on for new
    # lines (docs/training-throughput.md).
    compile_decoder_layers: bool = False
    # A separate ARM-E image tower (X-none/X-dist) runs only the visual sibling
    # of each routed attention projection: every valid tower row is an image
    # row, and its padding rows are never attended and are zeroed, so the frozen
    # text projections only fed discarded rows. Identical valid rows, gradients
    # and loss; no effect without such a tower.
    tower_visual_rows_only: bool = True
    # torch.compile each layer of a separate ARM-E image tower in place (dynamic
    # shapes). The tower is bound by per-op host dispatch, which compiling
    # removes; like compile_decoder_layers it fuses kernels, so its rounding
    # differs from eager.
    compile_tower_layers: bool = False
    # Drop a NaFlex tower's suffix padding rows by slicing with counts read in
    # one host transfer, instead of a boolean index per image whose forward and
    # backward each synchronize with the host. Same values and gradients.
    slice_image_padding: bool = False
    # DDP construction dials passed to the HF Trainer. None keeps the HF
    # default: find_unused_parameters=True unless gradient checkpointing, which
    # walks the autograd graph after every forward.
    ddp_find_unused_parameters: bool | None = None
    ddp_bucket_cap_mb: int | None = None
    ddp_static_graph: bool | None = None


@dataclass
class InferenceConfig:
    checkpoint_path: str = MISSING
    num_inference_samples: int | None = None
    chat_template: str = "plain"


@dataclass
class AppConfig:
    is_training: bool = True
    model: ModelConfig = field(default_factory=ModelConfig)
    dataset: DatasetConfig = field(default_factory=DatasetConfig)
    trainer: TrainerConfig = field(default_factory=TrainerConfig)
    inference: InferenceConfig = field(default_factory=InferenceConfig)


def validate_dataset_config(
    dataset: Any,
    model: Any = None,
    trainer: Any = None,
) -> None:
    """Fail loud on dataset/model/trainer config combinations that are otherwise
    silently mis-trained. Pure attribute reads (works on both the dataclasses
    here and the OmegaConf structured config), so it is callable from
    validate_config (full cfg, fails fast in main()) and from
    build_energon_train_loader (dataset only, guards direct callers/tests).

    Checks:
      * #27 — `batch_token_budget` set without `length_buckets`: the loader only
        builds the bucketed (token-budget) encoder when `length_buckets` is set,
        so the budget would be silently ignored.
      * #14 — generation patch-size mismatch: when the model runs an INDEPENDENT
        generation embedder (`model.generation.independent_embed`), the dataset
        must patchify targets at the embedder's `embed_patch_size`, else the
        per-patch target dim (psz**2*3) mismatches the gen embedder / x-head.
      * #5  — `plain` (2-turn caption) template composed with `instruct`
        (multi-turn) data: `preprocess_plain` keeps only media placeholders + the
        final answer and drops all other human text, silently corrupting samples.
    """
    # --- #27: batch_token_budget needs length_buckets -----------------------
    batch_token_budget = getattr(dataset, "batch_token_budget", None)
    length_buckets = getattr(dataset, "length_buckets", None)
    if batch_token_budget is not None and not length_buckets:
        raise ValueError(
            "dataset.batch_token_budget is set but dataset.length_buckets is empty "
            "— token-budget batching only takes effect together with length "
            "buckets (the loader builds the bucketed encoder only when "
            "length_buckets is set). Set dataset.length_buckets, or clear "
            "dataset.batch_token_budget."
        )

    # --- #14: generation data/model patch-size must match -------------------
    if model is not None:
        gen = getattr(model, "generation", None)
        if (
            gen is not None
            and bool(getattr(gen, "enabled", False))
            and bool(getattr(gen, "independent_embed", False))
            and str(getattr(dataset, "task", "understanding")) == "generation"
        ):
            embed_patch_size = int(getattr(gen, "embed_patch_size", 16))
            gen_patch_size = getattr(dataset, "gen_patch_size", None)
            if gen_patch_size is None or int(gen_patch_size) != embed_patch_size:
                raise ValueError(
                    "dataset.gen_patch_size must equal model.generation."
                    f"embed_patch_size ({embed_patch_size}) when model.generation."
                    "independent_embed is enabled — the dataloader patchifies "
                    "generation targets at dataset.gen_patch_size while the model's "
                    "independent gen embedder / x-head expect embed_patch_size, so "
                    "a mismatch makes the per-patch target dim (psz**2*3) wrong "
                    f"(got dataset.gen_patch_size={gen_patch_size!r})."
                )

    # --- #5: plain template requires caption (2-turn) data -----------------
    if trainer is not None:
        version = str(getattr(trainer, "version", "v0"))
        kind = str(getattr(dataset, "conversation_kind", "auto"))
        if version in {"plain", "v0_plain"} and kind == "instruct":
            raise ValueError(
                f"trainer template version={version!r} (2-turn caption preprocessing) "
                "is composed with an instruct (multi-turn) dataset "
                f"(dataset.conversation_kind='instruct', dataset.name="
                f"{getattr(dataset, 'name', '?')!r}). The plain preprocessor keeps "
                "only media placeholders + the final answer and drops all other "
                "human text. Use a caption-only dataset, or select a chat template "
                "(e.g. trainer.version=qwen_2_5)."
            )


def register_configs() -> None:
    cs: ConfigStore = ConfigStore.instance()
    cs.store(name="cfg", node=AppConfig)
