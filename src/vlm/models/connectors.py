import logging
import re
from abc import ABC, abstractmethod
from typing import Any, override

import torch
import torch.nn as nn
from torch import Tensor

log: logging.Logger = logging.getLogger(__name__)


class Connector(nn.Module, ABC):
    """
    Abstract base class for all connector modules.
    Connectors are responsible for projecting visual features to a space
    compatible with text features.
    """

    def __init__(
        self,
        config: Any,
        image_hidden_size: int,
        text_hidden_size: int,
    ) -> None:
        super().__init__()
        self.config: Any = config
        self.name: str = self.config.name
        self.image_hidden_size: int = image_hidden_size
        self.text_hidden_size: int = text_hidden_size
        self.projection_layer: nn.Module = self._build_projection_layer()

    @abstractmethod
    def _build_projection_layer(self) -> nn.Module:
        pass

    @override
    def forward(self, visual_features: Tensor) -> Tensor:
        return self.projection_layer(visual_features)


class IdentityConnector(Connector):
    def __init__(
        self,
        config: Any,
        image_hidden_size: int,
        text_hidden_size: int,
    ) -> None:
        if image_hidden_size != text_hidden_size:
            log.warning(
                f"IdentityConnector initialized with image_hidden_size ({image_hidden_size}) "
                f"!= text_hidden_size ({text_hidden_size}). Features will pass through unchanged."
            )
        super().__init__(config, image_hidden_size, text_hidden_size)

    @override
    def _build_projection_layer(self) -> nn.Module:
        return nn.Identity()


class LinearConnector(Connector):
    def __init__(
        self,
        config: Any,
        image_hidden_size: int,
        text_hidden_size: int,
    ) -> None:
        super().__init__(config, image_hidden_size, text_hidden_size)

    @override
    def _build_projection_layer(self) -> nn.Module:
        return nn.Linear(
            self.image_hidden_size,
            self.text_hidden_size,
        )


class MLPConnector(Connector):
    ACTIVATION_MAP: dict[str, type[nn.Module]] = {
        "relu": nn.ReLU,
        "gelu": nn.GELU,
        "silu": nn.SiLU,  # Swish/SiLU
        "tanh": nn.Tanh,
        "sigmoid": nn.Sigmoid,
    }

    @override
    def __init__(
        self,
        config: Any,
        image_hidden_size: int,
        text_hidden_size: int,
    ) -> None:
        self.num_layers: int = 2
        self.activation_name: str = "gelu"

        # Parse num_layers and activation_name from the connector's name string
        self._parse_config_name(config.name)

        super().__init__(config, image_hidden_size, text_hidden_size)

    def _parse_config_name(self, name: str) -> None:
        pattern = r"mlp_(\d+)_(\w+)"  # e.g., mlp_2_gelu, mlp_3_relu
        match = re.match(pattern, name)
        if match:
            try:
                self.num_layers = int(match.group(1))
                self.activation_name = match.group(2).lower()
                if self.activation_name not in self.ACTIVATION_MAP:
                    log.warning(
                        f"MLPConnector: Activation '{self.activation_name}' from name '{name}' is not recognized. "
                        f"Falling back to default activation '{MLPConnector.activation_name}'. "
                        f"Supported: {list(self.ACTIVATION_MAP.keys())}"
                    )
                    self.activation_name = "gelu"  # Fallback to default if parsed name is invalid
            except ValueError:
                log.warning(
                    f"MLPConnector: Could not parse num_layers from '{match.group(1)}' in name '{name}'. "
                    f"Using default num_layers: {self.num_layers}."
                )
        else:
            log.warning(
                f"MLPConnector name '{name}' does not match pattern 'mlp_NUMLAYERS_ACTIVATION'. "
                f"Using defaults: num_layers={self.num_layers}, activation_name='{self.activation_name}'."
            )

    @override
    def _build_projection_layer(self) -> nn.Module:
        if self.num_layers < 1:
            raise ValueError(
                f"MLPConnector: Number of layers must be at least 1, got {self.num_layers}"
            )

        activation_class = self.ACTIVATION_MAP.get(self.activation_name)
        if activation_class is None:
            # This case should ideally be handled by _parse_config_name fallback,
            # but as a safeguard:
            log.error(
                f"MLPConnector: Unsupported activation function '{self.activation_name}'. "
                f"Supported activations: {list(self.ACTIVATION_MAP.keys())}. "
                f"Defaulting to GELU."
            )
            activation_class = nn.GELU  # Fallback

        layers: list[nn.Module] = []

        for i in range(self.num_layers):
            # The first layer maps from image_hidden_size to text_hidden_size.
            # Subsequent hidden layers map from text_hidden_size to text_hidden_size.
            # The final layer also outputs text_hidden_size.
            input_dim = self.image_hidden_size if i == 0 else self.text_hidden_size
            output_dim = (
                self.text_hidden_size
            )  # All layers in the MLP project towards/maintain text_hidden_size

            layers.append(nn.Linear(input_dim, output_dim))

            # Add activation function for all layers except the last one
            if i < self.num_layers - 1:
                layers.append(activation_class())

        return nn.Sequential(*layers)


class RMSNormNoScale(nn.Module):
    """Gemma-style RMSNorm without a learnable scale.

    Faithful to gemma4_unified's `Gemma4UnifiedRMSNorm(with_scale=False)`
    (modeling_gemma4_unified.py L167-186): computed in float32, uses
    `pow(mean_sq + eps, -0.5)` rather than rsqrt, no weight parameter.
    """

    def __init__(self, dim: int, eps: float = 1e-6) -> None:
        super().__init__()
        self.dim: int = dim
        self.eps: float = eps

    @override
    def forward(self, x: Tensor) -> Tensor:
        input_dtype = x.dtype
        x = x.float()
        x = x * torch.pow(x.pow(2).mean(-1, keepdim=True) + self.eps, -0.5)
        return x.to(input_dtype)


class _RawPatchEmbedder(nn.Module):
    """Encoder-free vision embedder, faithful to gemma4_unified's
    Gemma4UnifiedVisionEmbedder + Gemma4UnifiedMultimodalEmbedder
    (modeling_gemma4_unified.py L775-861):

        pre-patchified raw RGB patches (N, patch_dim) + XY coords (N, 2)
          -> LayerNorm(patch_dim) -> Linear(patch_dim -> mm_embed_dim) -> LayerNorm
          -> + factorized XY position embedding -> LayerNorm
          -> RMSNorm(no scale) -> Linear(mm_embed_dim -> text_hidden, bias=False)

    Patchification lives in RawImageProcessor (dataloader side, like
    gemma4_unified's image processor), so this module is pure projection.
    Variable-resolution by construction: any grid shape works as long as both
    grid sides are < posemb_size.
    """

    # Training-only graph handles of the pre-context path, overwritten every forward
    # (see forward); None until a pre-context forward has run.
    _last_pre_context_rows: Tensor | None = None
    _last_pre_context_steps: list[Tensor] | None = None

    def __init__(
        self,
        patch_dim: int,
        mm_embed_dim: int,
        posemb_size: int,
        text_hidden_size: int,
        bottleneck_dim: int | None = None,
        patch_stem: str | None = None,
        patch_stem_kernel: int = 16,
        patch_mlp_hidden: int | None = None,
        pre_context_depth: int = 0,
        pre_context_repeats: int = 1,
        pre_context_step_embedding: bool = False,
        pre_context_step_adapter_rank: int = 0,
        pre_context_heads: int = 12,
        pre_context_intermediate: int = 3072,
        pre_context_grid_size: int = 14,
        pre_context_clip_init: bool = False,
    ) -> None:
        super().__init__()
        # Optional pretrained-conv patch stem (encoder-free "warm tokenizer",
        # spec 2026-06-22): re-encode each raw model-patch with a transplanted
        # ViT conv patch-embed (e.g. SigLIP-B/16's Conv2d(3,768,16,16)) BEFORE
        # the learned projection. The conv is a per-16px-sub-patch linear with
        # NO attention across sub-patches or across the image, so the model
        # stays encoder-free — it only swaps random-init pixel features for
        # pretrained low-level visual features. Output dim is kept == patch_dim
        # (out_ch * subgrid^2 == 3 * side^2, e.g. 768*3*3 == 3*48*48 == 6912) so
        # the rest of the embedder is structurally unchanged and bit-identical
        # when off. Weights are transplanted post-build in vlm.load_model.
        self.patch_stem: nn.Conv2d | None = None
        self._stem_side: int = 0
        if patch_stem:
            side = int(round((patch_dim // 3) ** 0.5))  # model patch edge, px (48)
            if side * side * 3 != patch_dim:
                raise ValueError(
                    f"patch_stem requires a square RGB patch; patch_dim {patch_dim} "
                    f"is not 3*side^2 (got side={side})."
                )
            if side % int(patch_stem_kernel) != 0:
                raise ValueError(
                    f"patch_stem_kernel {patch_stem_kernel} must divide the model "
                    f"patch side {side}px."
                )
            sub = side // int(patch_stem_kernel)  # sub-patch grid per model patch (3)
            if patch_dim % (sub * sub) != 0:
                raise ValueError(
                    f"patch_stem: patch_dim {patch_dim} not divisible by subgrid^2 "
                    f"{sub * sub}; cannot keep output dim == patch_dim."
                )
            out_ch = patch_dim // (sub * sub)  # 6912 // 9 == 768 (== teacher hidden)
            self.patch_stem = nn.Conv2d(
                3, out_ch, kernel_size=int(patch_stem_kernel), stride=int(patch_stem_kernel)
            )
            self._stem_side = side
            # Per-channel input normalization the transplanted conv was trained
            # with (default SigLIP/ImageNet-standard 0.5 -> (x-0.5)/0.5 == 2x-1;
            # init_patch_stem_from_encoder overwrites with the teacher's true
            # stats, e.g. OpenAI-CLIP mean/std). Persistent so reloads restore
            # the CLIP stats (the transplant runs on fresh build only).
            self.register_buffer("stem_mean", torch.full((1, 3, 1, 1), 0.5), persistent=True)
            self.register_buffer("stem_std", torch.full((1, 3, 1, 1), 0.5), persistent=True)
            # Forward-level freeze enforcement (the connector LR group / delta
            # tuning re-enable requires_grad after build, so a plain
            # requires_grad=False is not enough): when set, the conv weight is
            # detached in forward so no gradient ever reaches it. Persistent bool.
            self.register_buffer("_stem_frozen", torch.zeros((), dtype=torch.bool), persistent=True)
        self.patch_ln1: nn.LayerNorm = nn.LayerNorm(patch_dim)
        # patch projection: a single Linear by default (gemma4 understanding
        # path, bit-identical). When bottleneck_dim is set, factor it through a
        # low-rank intermediate (patch_dim -> bottleneck -> mm_embed_dim, no bias
        # on the first, no activation between) — the minit2i/PRX/HiDream-O1
        # "BottleneckPatchEmbed" trick: a raw image patch's intrinsic dimension
        # is far below patch_dim, so denoising in pixel space benefits from
        # projecting onto the signal subspace before the transformer width.
        self.patch_dense: nn.Module
        if patch_mlp_hidden and int(patch_mlp_hidden) > 0:
            # 2-layer GELU MLP head (LLaVA-1.5 arXiv:2310.03744): a real
            # nonlinear projection, strictly stronger than a single linear (the
            # single linear must collapse the 9 transplanted SigLIP sub-patch
            # features into one token with no nonlinearity). Takes precedence
            # over the linear bottleneck when both are set.
            self.patch_dense = nn.Sequential(
                nn.Linear(patch_dim, int(patch_mlp_hidden)),
                nn.GELU(),
                nn.Linear(int(patch_mlp_hidden), mm_embed_dim),
            )
        elif bottleneck_dim and int(bottleneck_dim) > 0:
            self.patch_dense = nn.Sequential(
                nn.Linear(patch_dim, int(bottleneck_dim), bias=False),
                nn.Linear(int(bottleneck_dim), mm_embed_dim),
            )
        else:
            self.patch_dense = nn.Linear(patch_dim, mm_embed_dim)
        self.patch_ln2: nn.LayerNorm = nn.LayerNorm(mm_embed_dim)
        # Factorized per-axis (X/Y) position table, shape (posemb_size, 2, D):
        # embedding = table[x, 0] + table[y, 1]  (gemma4_unified L798, L823-827).
        # O(side) parameters instead of O(side^2); supports arbitrary grid shapes.
        self.pos_embedding: nn.Parameter = nn.Parameter(torch.empty(posemb_size, 2, mm_embed_dim))
        nn.init.normal_(self.pos_embedding, std=0.02)
        self.pos_norm: nn.LayerNorm = nn.LayerNorm(mm_embed_dim)
        self.pre_projection_norm: RMSNormNoScale = RMSNormNoScale(mm_embed_dim)
        self.pre_context_depth: int = int(pre_context_depth)
        self.pre_context_grid_size: int = int(pre_context_grid_size)
        if self.pre_context_depth > 0:
            if self.patch_stem is None or self._stem_side != patch_stem_kernel:
                raise ValueError(
                    "pre_context requires one transplanted patch-conv token per native patch "
                    "(patch_stem enabled and native patch size == patch_stem_kernel)"
                )
            if patch_dim != mm_embed_dim:
                raise ValueError(
                    f"pre_context requires patch_dim == mm_embed_dim, got {patch_dim} != "
                    f"{mm_embed_dim}"
                )
            # Match CLIP's embedding-level contract exactly at initialization:
            # one CLS row plus a learned absolute 2D position table and pre-LN.
            # init_patch_stem_from_encoder transplants these three tensors from
            # CLIP-B/16 alongside the patch conv on fresh builds.
            n_positions = self.pre_context_grid_size * self.pre_context_grid_size + 1
            self.pre_context_class = nn.Parameter(torch.empty(mm_embed_dim))
            self.pre_context_position = nn.Embedding(n_positions, mm_embed_dim)
            self.pre_context_norm = nn.LayerNorm(mm_embed_dim, eps=1e-5)
            nn.init.normal_(self.pre_context_class, std=0.02)
            nn.init.normal_(self.pre_context_position.weight, std=0.02)
            if pre_context_clip_init:
                self.pre_context = CLIPNativePrefix(
                    dim=mm_embed_dim,
                    depth=self.pre_context_depth,
                    n_heads=int(pre_context_heads),
                    intermediate=int(pre_context_intermediate),
                    repeats=int(pre_context_repeats),
                    step_embedding=bool(pre_context_step_embedding),
                    step_adapter_rank=int(pre_context_step_adapter_rank),
                )
            else:
                self.pre_context = VisualPrefix(
                    dim=mm_embed_dim,
                    depth=self.pre_context_depth,
                    n_heads=int(pre_context_heads),
                    intermediate=int(pre_context_intermediate),
                    repeats=int(pre_context_repeats),
                    step_embedding=bool(pre_context_step_embedding),
                    step_adapter_rank=int(pre_context_step_adapter_rank),
                )
            self.pre_context_clip_init: bool = bool(pre_context_clip_init)
            # Structural shape of the known-readable control connector. Its
            # weights are transplanted from the control checkpoint after build.
            self.projection = nn.Sequential(
                nn.Linear(mm_embed_dim, text_hidden_size),
                nn.GELU(),
                nn.Linear(text_hidden_size, text_hidden_size),
            )
            self.register_buffer(
                "_interface_projection_frozen", torch.ones((), dtype=torch.bool), persistent=True
            )
        else:
            self.projection = nn.Linear(mm_embed_dim, text_hidden_size, bias=False)

    @override
    def forward(
        self,
        patches: Tensor,
        position_ids: Tensor,
        split_sizes: list[int] | None = None,
    ) -> Tensor:
        """patches (N, patch_dim) + position_ids (N, 2) int XY -> (N, text_hidden).

        N may be the concatenation of several images' patches (the caller packs
        variable-length per-image patch lists and splits the output back).
        """
        if position_ids.numel() > 0 and int(position_ids.max()) >= self.pos_embedding.shape[0]:
            raise ValueError(
                f"RawPatchConnector: patch coordinate {int(position_ids.max())} exceeds "
                f"position table size {self.pos_embedding.shape[0]}; increase connector "
                f"mm_posemb_size (it must cover the largest possible grid side, i.e. "
                f">= visual_encoder.max_soft_tokens for worst-case aspect ratios)."
            )
        patches = patches.to(self.patch_ln1.weight.dtype)
        if self.patch_stem is not None:
            # (N, side*side*3) flattened row-major as (row, col, channel)
            # [RawImageProcessor.convert_image_to_patches] -> (N, 3, side, side).
            n = patches.shape[0]
            s = self._stem_side
            img = patches.view(n, s, s, 3).permute(0, 3, 1, 2).to(self.patch_stem.weight.dtype)
            # Raw patches are rescale-only ([0,1]); renorm to the teacher conv's
            # training distribution (SigLIP 0.5/0.5 -> 2x-1; CLIP -> OpenAI stats).
            img = (img - self.stem_mean.to(img.dtype)) / self.stem_std.to(img.dtype)
            w, b = self.patch_stem.weight, self.patch_stem.bias
            if bool(self._stem_frozen):  # robust freeze: no grad reaches the conv
                w = w.detach()
                b = b.detach() if b is not None else None
            feat = nn.functional.conv2d(img, w, b, stride=self.patch_stem.stride)  # (N,C,sub,sub)
            patches = feat.flatten(1).to(self.patch_ln1.weight.dtype)  # (N, patch_dim)
        if self.pre_context_depth > 0:
            if split_sizes is None or sum(split_sizes) != int(patches.shape[0]):
                raise ValueError("pre_context requires exact per-image split_sizes")
            grid = self.pre_context_grid_size
            if position_ids.numel() and int(position_ids.max()) >= grid:
                raise ValueError(
                    f"pre_context fixed grid is {grid}x{grid}, got coordinate "
                    f"{int(position_ids.max())}"
                )
            rows: list[Tensor] = []
            offset = 0
            for size in split_sizes:
                patch = patches[offset : offset + size]
                pos = position_ids[offset : offset + size]
                absolute = 1 + pos[:, 1] * grid + pos[:, 0]
                patch = patch + self.pre_context_position(absolute).to(patch.dtype)
                cls = self.pre_context_class.to(patch.dtype) + self.pre_context_position.weight[
                    0
                ].to(patch.dtype)
                rows.append(self.pre_context_norm(torch.cat((cls[None], patch), dim=0)))
                offset += size
            contextual = self.pre_context(rows)
            native_rows = torch.cat([row[1:] for row in contextual], dim=0)
            # Training-only graph handle used by preinterface distillation. It
            # is a plain attribute (not a buffer/parameter), overwritten every
            # forward and never serialized.
            self._last_pre_context_rows = native_rows
            hidden_steps = getattr(self.pre_context, "_last_hidden_steps", None)
            if hidden_steps is not None:
                self._last_pre_context_steps = [
                    torch.cat([row[1:] for row in step], dim=0) for step in hidden_steps
                ]
            # set_trainable_params intentionally enables the connector group;
            # detach here so the known-readable control connector cannot drift.
            first, second = self.projection[0], self.projection[2]
            hidden = nn.functional.linear(native_rows, first.weight.detach(), first.bias.detach())
            hidden = nn.functional.gelu(hidden)
            return nn.functional.linear(hidden, second.weight.detach(), second.bias.detach())
        hidden = self.patch_ln2(self.patch_dense(self.patch_ln1(patches)))
        pos = self.pos_embedding[position_ids[:, 0], 0] + self.pos_embedding[position_ids[:, 1], 1]
        hidden = self.pos_norm(hidden + pos.to(hidden.dtype))
        return self.projection(self.pre_projection_norm(hidden))


class RawPatchConnector(Connector):
    """Encoder-free 'vision tower as a connector' (gemma4_unified-style).

    No SigLIP/CLIP/ViT: consumes raw flattened RGB patches produced by
    RawImageProcessor (variable resolution, aspect-ratio preserving) and projects
    them into LM space with a factorized 2D position embedding.
    Use with `visual_encoder.hf_name: null`.

    Interface note: forward takes (patches, position_ids) — it deviates from the
    single-argument base Connector.forward on purpose. The only call site is the
    encoder-free branch in modeling_vlm, which packs per-image variable-length
    patch tensors, calls this connector once, and splits the result by per-image
    patch counts. Spatial information exists ONLY here (the LM uses plain 1D
    RoPE), so position_ids are mandatory.

    Config contract (auto-wired by vlm.load_model from the model yaml):
      - image_hidden_size == (patch_size * pooling_kernel_size)**2 * 3,
        derived by load_model into vision_config.hidden_size
      - mm_embed_dim: internal embed dim (default: text_hidden_size)
      - mm_posemb_size: per-axis position-table size; REQUIRED — load_model
        auto-fills it with visual_encoder.max_soft_tokens (worst-case grid side)
    """

    def __init__(
        self,
        config: Any,
        image_hidden_size: int,
        text_hidden_size: int,
    ) -> None:
        self.mm_embed_dim: int = getattr(config, "mm_embed_dim", None) or text_hidden_size
        posemb_size: int | None = getattr(config, "mm_posemb_size", None)
        if not posemb_size:
            raise ValueError(
                "RawPatchConnector: connector mm_posemb_size is not set. It is "
                "auto-filled from visual_encoder.max_soft_tokens by vlm.load_model; "
                "set it explicitly in the connector config if constructing manually."
            )
        self.posemb_size: int = posemb_size
        # Optional low-rank bottleneck inside the shared patch embedding
        # (minit2i/PRX/HiDream-O1 trick). 0 = off -> single Linear, bit-identical
        # to the original understanding connector. Shared by understanding AND
        # generation (encoder-free: one patch embedding replaces the ViT).
        self.bottleneck_dim: int = int(getattr(config, "bottleneck_dim", 0) or 0)
        # Pretrained-conv "warm tokenizer" (spec 2026-06-22): null = off.
        self.patch_stem: str | None = getattr(config, "patch_stem", None) or None
        self.patch_stem_kernel: int = int(getattr(config, "patch_stem_kernel", 16) or 16)
        self.patch_mlp_hidden: int = int(getattr(config, "patch_mlp_hidden", 0) or 0)
        self.pre_context_depth: int = int(getattr(config, "pre_context_depth", 0) or 0)
        self.pre_context_repeats: int = int(getattr(config, "pre_context_repeats", 1) or 1)
        self.pre_context_step_embedding: bool = bool(
            getattr(config, "pre_context_step_embedding", False)
        )
        self.pre_context_step_adapter_rank: int = int(
            getattr(config, "pre_context_step_adapter_rank", 0) or 0
        )
        self.pre_context_core_freeze: bool = bool(getattr(config, "pre_context_core_freeze", False))
        self.pre_context_heads: int = int(getattr(config, "pre_context_heads", 12) or 12)
        self.pre_context_intermediate: int = int(
            getattr(config, "pre_context_intermediate", 3072) or 3072
        )
        self.pre_context_grid_size: int = int(getattr(config, "pre_context_grid_size", 14) or 14)
        self.pre_context_clip_init: bool = bool(getattr(config, "pre_context_clip_init", False))
        super().__init__(config, image_hidden_size, text_hidden_size)

    @override
    def _build_projection_layer(self) -> nn.Module:
        return _RawPatchEmbedder(
            patch_dim=self.image_hidden_size,
            mm_embed_dim=self.mm_embed_dim,
            posemb_size=self.posemb_size,
            text_hidden_size=self.text_hidden_size,
            bottleneck_dim=self.bottleneck_dim if self.bottleneck_dim > 0 else None,
            patch_stem=self.patch_stem,
            patch_stem_kernel=self.patch_stem_kernel,
            patch_mlp_hidden=self.patch_mlp_hidden if self.patch_mlp_hidden > 0 else None,
            pre_context_depth=self.pre_context_depth,
            pre_context_repeats=self.pre_context_repeats,
            pre_context_step_embedding=self.pre_context_step_embedding,
            pre_context_step_adapter_rank=self.pre_context_step_adapter_rank,
            pre_context_heads=self.pre_context_heads,
            pre_context_intermediate=self.pre_context_intermediate,
            pre_context_grid_size=self.pre_context_grid_size,
            pre_context_clip_init=self.pre_context_clip_init,
        )

    @override
    def forward(  # pyright: ignore[reportIncompatibleMethodOverride]
        self,
        visual_features: Tensor,
        position_ids: Tensor,
        split_sizes: list[int] | None = None,
    ) -> Tensor:
        return self.projection_layer(visual_features, position_ids, split_sizes)


class VisionDistillPatchConnector(Connector):
    """Exact linear patch stem from the native Qwen distillation student."""

    @override
    def _build_projection_layer(self) -> nn.Module:
        return nn.Linear(self.image_hidden_size, self.text_hidden_size, bias=True)

    @override
    def forward(  # pyright: ignore[reportIncompatibleMethodOverride]
        self,
        visual_features: Tensor,
        position_ids: Tensor | None = None,
        split_sizes: list[int] | None = None,
    ) -> Tensor:
        del position_ids, split_sizes
        return self.projection_layer(visual_features.to(self.projection_layer.weight.dtype))


class _RawWaveformEmbedder(nn.Module):
    """The entire learned audio path of gemma4_unified
    (Gemma4UnifiedMultimodalEmbedder, modeling_gemma4_unified.py L836-861):

        raw 16kHz waveform frames (..., samples_per_token)
          -> RMSNorm(no scale) -> Linear(samples_per_token -> text_hidden, bias=False)

    Each 640-sample frame (40ms @ 16kHz) becomes one audio soft token. There is
    no spectrogram and no conv frontend — the LM learns acoustic representations
    itself. Validity masking of padded frames is the caller's responsibility
    (modeling layer), exactly as in gemma4_unified (modeling L1078-1090).
    """

    def __init__(self, feature_dim: int, text_hidden_size: int) -> None:
        super().__init__()
        self.pre_projection_norm: RMSNormNoScale = RMSNormNoScale(feature_dim)
        self.projection: nn.Linear = nn.Linear(feature_dim, text_hidden_size, bias=False)

    @override
    def forward(self, features: Tensor) -> Tensor:
        """(..., samples_per_token) -> (..., text_hidden).

        Leading dims are free: works for a padded batch (B, T, 640) or for
        packed per-audio frames (ΣT_i, 640) — the modeling layer chooses.
        """
        features = features.to(self.projection.weight.dtype)
        return self.projection(self.pre_projection_norm(features))


class RawWaveformConnector(Connector):
    """Audio 'tower' for the encoder-free unified model (gemma4_unified-style).

    The whole learned audio pathway is this one connector: with
    samples_per_token=640 and Qwen3-1.7B hidden 2048 it is a single
    640x2048 matrix (~1.3M params).

    Interface note: `image_hidden_size` (base-class naming) carries the audio
    frame size here — samples_per_token, i.e. 640 for gemma4-compatible
    40ms @ 16kHz frames produced by Gemma4UnifiedAudioFeatureExtractor
    (feature_size == audio_samples_per_token == 640; the wiring derives it
    from the audio config, never hand-set).
    """

    @override
    def _build_projection_layer(self) -> nn.Module:
        return _RawWaveformEmbedder(
            feature_dim=self.image_hidden_size,
            text_hidden_size=self.text_hidden_size,
        )


class _MelPatchEmbedder(nn.Module):
    """The learned audio path of the Mel-LLM front-end (arXiv 2606.10231).

    Input is a single clip's fixed log-Mel + MVN features (T, n_mels), produced
    on the data side by ``load_audio_frames`` (torchaudio MelSpectrogram + log +
    per-utterance mean-variance normalization). The mel transform itself is
    fixed/zero-parameter — an input parameterization, not an encoder — so the
    ONLY learned audio params live here:

        (T, n_mels)
          -> [r>1] Conv1d(n_mels -> conv_out, kernel=r, stride=r) over time -> GELU
          -> Linear(conv_out -> text_hidden)                        (r>1)
        or
          -> Linear(n_mels -> text_hidden)                          (r==1)

    Non-overlapping strided conv (kernel==stride==r) is a standard light ASR
    subsampler: it reduces the frame rate by r and gives one continuous audio
    soft token per reduced frame. It runs PER CLIP (2D input, not the packed
    batch the raw-waveform path uses) so a conv window never straddles two
    clips' frames; the time dim is zero-padded up to a multiple of r first, so
    any T (including a 1-frame dummy) is accepted and yields ceil(T/r) tokens.
    Zeros == the per-utterance MVN mean, so the tail pad is mean-padding."""

    def __init__(
        self,
        n_mels: int,
        text_hidden_size: int,
        time_reduction: int,
        conv_out_channels: int,
    ) -> None:
        super().__init__()
        self.time_reduction: int = int(time_reduction)
        if self.time_reduction < 1:
            raise ValueError(f"MelPatch time_reduction must be >= 1, got {time_reduction}")
        self.conv: nn.Conv1d | None = None
        if self.time_reduction > 1:
            conv_out = int(conv_out_channels) or (2 * n_mels)
            self.conv = nn.Conv1d(
                n_mels, conv_out, kernel_size=self.time_reduction, stride=self.time_reduction
            )
            self.act: nn.Module = nn.GELU()
            proj_in = conv_out
        else:
            proj_in = n_mels
        self.projection: nn.Linear = nn.Linear(proj_in, text_hidden_size)

    @override
    def forward(self, features: Tensor) -> Tensor:
        """(T, n_mels) log-Mel+MVN frames for ONE clip -> (ceil(T/r), text_hidden)."""
        dtype = self.projection.weight.dtype
        features = features.to(dtype)
        if self.conv is None:
            return self.projection(features)
        t = features.shape[0]
        r = self.time_reduction
        pad = (-t) % r  # zero-pad the time tail up to a multiple of r (== mean pad)
        if pad:
            features = nn.functional.pad(features, (0, 0, 0, pad))
        # (T', n_mels) -> (1, n_mels, T') -> conv -> (1, conv_out, T'/r)
        x = self.conv(features.transpose(0, 1).unsqueeze(0))
        x = self.act(x.squeeze(0).transpose(0, 1))  # (T'/r, conv_out)
        return self.projection(x)


class MelPatchConnector(Connector):
    """Mel-LLM-style continuous log-Mel audio front-end (arXiv 2606.10231).

    Encoder-free audio 'tower' for the audio-LLM: a fixed log-Mel input
    parameterization (data side) followed by a tiny learned conv+linear (here).
    Registered as connector_map key "mel_patch"; selected via the model yaml
    audio.type. Only the conv + linear are learned (the mel transform is fixed).

    Interface note: `image_hidden_size` (base-class naming) carries n_mels here —
    the log-Mel feature dim — derived from the audio config by _build_audio_
    connector, never hand-set. Unlike raw_waveform, this connector is called
    PER CLIP (see `per_audio`): the conv time-reduction must see one clip's
    frames at a time so a conv window never mixes two clips. The splice contract
    is unchanged — one <audio> sentinel per clip, expanded to the clip's reduced
    frame count."""

    #: encode_raw_audio calls this connector once per clip (2D (T, n_mels)),
    #: not on the packed cross-clip batch the raw-waveform path uses.
    per_audio: bool = True

    def __init__(
        self,
        config: Any,
        image_hidden_size: int,
        text_hidden_size: int,
    ) -> None:
        # image_hidden_size == n_mels (the log-Mel feature dim).
        self.time_reduction: int = int(getattr(config, "time_reduction", 4) or 4)
        self.conv_out_channels: int = int(getattr(config, "mel_conv_channels", 0) or 0)
        super().__init__(config, image_hidden_size, text_hidden_size)

    @override
    def _build_projection_layer(self) -> nn.Module:
        return _MelPatchEmbedder(
            n_mels=self.image_hidden_size,
            text_hidden_size=self.text_hidden_size,
            time_reduction=self.time_reduction,
            conv_out_channels=self.conv_out_channels,
        )


class _VisualPrefixLayer(nn.Module):
    """One bidirectional pre-norm SwiGLU transformer block — a set-encoder over
    an image's connector tokens. No RoPE: 2D spatial position already lives in
    the connector's factorized XY posemb, so the prefix is a permutation-aware
    set encoder, not a sequence model. Standard Qwen-style sublayers (RMSNorm,
    separate Q/K/V/O, SwiGLU) so the geometry matches the backbone."""

    def __init__(self, dim: int, n_heads: int, intermediate: int, eps: float = 1e-6) -> None:
        super().__init__()
        if dim % n_heads != 0:
            raise ValueError(f"VisualPrefix dim {dim} not divisible by n_heads {n_heads}")
        self.n_heads: int = n_heads
        self.head_dim: int = dim // n_heads
        self.input_norm: nn.RMSNorm = nn.RMSNorm(dim, eps=eps)
        self.q_proj: nn.Linear = nn.Linear(dim, dim, bias=False)
        self.k_proj: nn.Linear = nn.Linear(dim, dim, bias=False)
        self.v_proj: nn.Linear = nn.Linear(dim, dim, bias=False)
        self.o_proj: nn.Linear = nn.Linear(dim, dim, bias=False)
        self.post_norm: nn.RMSNorm = nn.RMSNorm(dim, eps=eps)
        self.gate_proj: nn.Linear = nn.Linear(dim, intermediate, bias=False)
        self.up_proj: nn.Linear = nn.Linear(dim, intermediate, bias=False)
        self.down_proj: nn.Linear = nn.Linear(intermediate, dim, bias=False)
        for lin in (
            self.q_proj,
            self.k_proj,
            self.v_proj,
            self.o_proj,
            self.gate_proj,
            self.up_proj,
            self.down_proj,
        ):
            nn.init.normal_(lin.weight, std=0.02)
        # Fresh contextual capacity should not destroy the patch interface at
        # step zero. Zero residual outputs (standard transformer residual init)
        # make each block an exact identity while leaving its attention/MLP
        # pathways able to grow as soon as the output projections update.
        nn.init.zeros_(self.o_proj.weight)
        nn.init.zeros_(self.down_proj.weight)

    @override
    def forward(self, x: Tensor, attn_mask: Tensor) -> Tensor:
        """x (B, n, dim); attn_mask (B, 1, 1, n) additive (-inf on padded keys).
        Bidirectional within each image's valid tokens."""
        b, n, dim = x.shape
        h = self.input_norm(x)
        q = self.q_proj(h).view(b, n, self.n_heads, self.head_dim).transpose(1, 2)
        k = self.k_proj(h).view(b, n, self.n_heads, self.head_dim).transpose(1, 2)
        v = self.v_proj(h).view(b, n, self.n_heads, self.head_dim).transpose(1, 2)
        o = nn.functional.scaled_dot_product_attention(q, k, v, attn_mask=attn_mask)
        x = x + self.o_proj(o.transpose(1, 2).reshape(b, n, dim))
        h = self.post_norm(x)
        x = x + self.down_proj(nn.functional.silu(self.gate_proj(h)) * self.up_proj(h))
        return x


class _StepAdapter(nn.Module):
    def __init__(self, dim: int, rank: int) -> None:
        super().__init__()
        self.down = nn.Linear(dim, rank, bias=False)
        self.up = nn.Linear(rank, dim, bias=False)
        nn.init.zeros_(self.up.weight)

    @override
    def forward(self, hidden: Tensor) -> Tensor:
        return hidden + self.up(nn.functional.gelu(self.down(hidden)))


class VisualPrefix(nn.Module):
    """K bidirectional layers applied to each image's connector tokens BEFORE
    they enter the shared LLM (NEO pre-Buffer / spec 2026-06-14 "early-capacity"
    arm). Grows a data-trained visual encoder *inside* the model with dedicated
    params, instead of importing a ViT. Operates per-image (tokens of one image
    attend only among themselves), batched via padding + a key-padding mask."""

    # Per-layer hidden states of the last forward (read by preinterface distillation).
    _last_hidden_steps: list[list[Tensor]] | None = None

    def __init__(
        self,
        dim: int,
        depth: int,
        n_heads: int,
        intermediate: int,
        repeats: int = 1,
        step_embedding: bool = False,
        step_adapter_rank: int = 0,
    ) -> None:
        super().__init__()
        if repeats < 1:
            raise ValueError(f"VisualPrefix repeats must be positive, got {repeats}")
        self.repeats: int = repeats
        self.step_embedding = nn.Parameter(torch.zeros(repeats, dim)) if step_embedding else None
        self.layers: nn.ModuleList = nn.ModuleList(
            [_VisualPrefixLayer(dim, n_heads, intermediate) for _ in range(depth)]
        )
        self.step_adapters = (
            nn.ModuleList([_StepAdapter(dim, step_adapter_rank) for _ in range(repeats * depth)])
            if step_adapter_rank > 0
            else None
        )

    @override
    def forward(self, features: list[Tensor]) -> list[Tensor]:
        """features: list of per-image (N_i, dim). Returns the same layout."""
        if not features:
            return features
        sizes = [int(f.shape[0]) for f in features]
        m, maxn, dim = len(features), max(sizes), int(features[0].shape[1])
        x = features[0].new_zeros((m, maxn, dim))
        keep = torch.zeros((m, maxn), dtype=torch.bool, device=features[0].device)
        for i, f in enumerate(features):
            x[i, : sizes[i]] = f
            keep[i, : sizes[i]] = True
        # (B,1,1,n) additive mask: a valid query attends to all valid keys of its
        # own image, never to padding; padded query rows are computed then dropped.
        attn_mask = torch.zeros((m, 1, 1, maxn), dtype=x.dtype, device=x.device)
        attn_mask = attn_mask.masked_fill(~keep[:, None, None, :], float("-inf"))
        hidden_steps: list[list[Tensor]] = []
        for repeat in range(self.repeats):
            if self.step_embedding is not None:
                x = x + self.step_embedding[repeat].to(x.dtype)
            for layer_index, layer in enumerate(self.layers):
                x = layer(x, attn_mask)
                if self.step_adapters is not None:
                    x = self.step_adapters[repeat * len(self.layers) + layer_index](x)
                hidden_steps.append([x[i, : sizes[i]] for i in range(m)])
        self._last_hidden_steps = hidden_steps
        return [x[i, : sizes[i]] for i in range(m)]


class CLIPNativePrefix(nn.Module):
    """A deliberately partial CLIP-shaped contextualizer over native patch
    embeddings. It retains only K encoder layers (never the tower wrapper or
    image preprocessing) so exact low-block initialization can be separated
    from the fresh Qwen-shaped VisualPrefix architecture."""

    # Per-layer hidden states of the last forward (read by preinterface distillation).
    _last_hidden_steps: list[list[Tensor]] | None = None

    def __init__(
        self,
        dim: int,
        depth: int,
        n_heads: int,
        intermediate: int,
        repeats: int = 1,
        step_embedding: bool = False,
        step_adapter_rank: int = 0,
    ) -> None:
        super().__init__()
        from transformers import CLIPVisionConfig
        from transformers.models.clip.modeling_clip import CLIPEncoderLayer

        config = CLIPVisionConfig(
            hidden_size=dim,
            intermediate_size=intermediate,
            num_attention_heads=n_heads,
            num_hidden_layers=depth,
            hidden_act="quick_gelu",
            layer_norm_eps=1e-5,
            attention_dropout=0.0,
        )
        # Match the source CLIPVisionModel's pinned inference implementation.
        # A standalone CLIPEncoderLayer otherwise sees implementation=None and
        # falls back to eager attention; the source tower loads with SDPA. That
        # tiny kernel mismatch compounds across depth and defeats a tight exact-
        # transplant activation check even when every tensor is identical.
        config._attn_implementation = "sdpa"
        self.layers = nn.ModuleList([CLIPEncoderLayer(config) for _ in range(depth)])
        if repeats < 1:
            raise ValueError(f"CLIPNativePrefix repeats must be positive, got {repeats}")
        self.repeats: int = repeats
        self.step_embedding = nn.Parameter(torch.zeros(repeats, dim)) if step_embedding else None
        self.step_adapters = (
            nn.ModuleList([_StepAdapter(dim, step_adapter_rank) for _ in range(repeats * depth)])
            if step_adapter_rank > 0
            else None
        )

    @override
    def forward(self, features: list[Tensor]) -> list[Tensor]:
        if not features:
            return features
        sizes = [int(feature.shape[0]) for feature in features]
        batch, max_rows, dim = len(features), max(sizes), int(features[0].shape[-1])
        hidden = features[0].new_zeros((batch, max_rows, dim))
        keep = torch.zeros((batch, max_rows), dtype=torch.bool, device=hidden.device)
        for index, feature in enumerate(features):
            hidden[index, : sizes[index]] = feature
            keep[index, : sizes[index]] = True
        attention_mask = torch.zeros(
            (batch, 1, 1, max_rows), dtype=hidden.dtype, device=hidden.device
        ).masked_fill(~keep[:, None, None, :], float("-inf"))
        hidden_steps: list[list[Tensor]] = []
        for repeat in range(self.repeats):
            if self.step_embedding is not None:
                hidden = hidden + self.step_embedding[repeat].to(hidden.dtype)
            for layer_index, layer in enumerate(self.layers):
                hidden = layer(hidden, attention_mask=attention_mask)
                if self.step_adapters is not None:
                    hidden = self.step_adapters[repeat * len(self.layers) + layer_index](hidden)
                hidden_steps.append([hidden[index, : sizes[index]] for index in range(batch)])
        self._last_hidden_steps = hidden_steps
        return [hidden[index, : sizes[index]] for index in range(batch)]


# --- Connector Mapping and Exports ---

# This map is used by your _build_connector function to instantiate the correct connector type.
# The keys ('identity', 'linear', 'mlp', ...) should match the `connector_config.type` values.
connector_map: dict[str, type[Connector]] = {
    "identity": IdentityConnector,
    "linear": LinearConnector,
    "mlp": MLPConnector,
    "raw_patch": RawPatchConnector,
    "vision_distill_patch": VisionDistillPatchConnector,
    "raw_waveform": RawWaveformConnector,
    "mel_patch": MelPatchConnector,
}
