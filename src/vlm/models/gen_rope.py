"""2D (axial / interleaved-MRoPE) rotary embedding for generation image tokens.

Ported from Qwen3-VL's `Qwen3VLTextRotaryEmbedding` (the reference "online
implementation" for our backbone family; HiDream-O1 uses exactly this). The
stock Qwen3 RoPE is 1D: it rotates every band by a token's 1D sequence index,
so two vertically-adjacent image patches (1D index differs by a full grid row)
are treated as far apart. FLUX / minit2i / Qwen3-VL all instead use 2D RoPE so
spatial neighbours are close in rotary space.

Design (minimal-intrusion): this module REPLACES `model.rotary_emb`. When called
with a plain (B,L) position_ids — text / understanding / any non-generation
forward — it is BIT-IDENTICAL to the stock Qwen3RotaryEmbedding (it reuses the
base module's inv_freq + attention_scaling when they are materialized, and
equal-axis MRoPE reduces exactly to 1D). Under Transformers' meta-device loading,
the stock buffer is not materialized yet; in that case this module deterministically
rebuilds it from the stock rotary class/config before first use. For generation,
`forward_generation` stashes a (3,B,L) position tensor (t,h,w axes) on
`_mrope_positions`; the prefix tokens get equal axes (1D) and the image block gets
distinct h/w coordinates, giving them true 2D spatial RoPE. The interleaving
(apply_interleaved_mrope) spreads each axis across the frequency spectrum so h
and w are isotropic. mrope_section sums to head_dim//2.
"""

from __future__ import annotations

import torch
from torch import Tensor, nn


def default_mrope_section(d2: int) -> list[int]:
    """Split head_dim//2 frequency bands across (t, h, w). Matches Qwen3-VL
    [24,20,20] at d2=64; generic otherwise. Any split keeps TEXT bit-identical
    (equal axes -> 1D); it only sets the h/w band budget for image tokens."""
    if d2 == 64:
        return [24, 20, 20]
    hw = d2 // 3
    return [d2 - 2 * hw, hw, hw]


class Gen2DRotaryEmbedding(nn.Module):
    inv_freq: Tensor

    def __init__(self, base_rotary: nn.Module, mrope_section: list[int] | None = None) -> None:
        super().__init__()
        # Keep enough non-tensor construction state to recover from Transformers'
        # meta-device loading path. Cloning a meta inv_freq and then calling
        # to_empty() produces uninitialized memory; the old implementation did
        # exactly that, so every load used different garbage frequencies.
        self._base_rotary_cls = type(base_rotary)
        self._base_rotary_config = getattr(base_rotary, "config", None)
        inv_freq = base_rotary.inv_freq.clone()
        self._inv_freq_needs_initialization = inv_freq.device.type == "meta"
        # Unlike stock Qwen's derivable non-persistent cache, this replacement is
        # part of the VLM's forward state. Persist it so future checkpoints are
        # self-contained and auditable; old checkpoints fall back to the
        # deterministic config reconstruction below.
        self.register_buffer("inv_freq", inv_freq, persistent=True)
        self.inv_freq = inv_freq
        self.attention_scaling: float = float(getattr(base_rotary, "attention_scaling", 1.0))
        d2 = int(self.inv_freq.shape[0])
        self.mrope_section = list(mrope_section) if mrope_section else default_mrope_section(d2)
        if sum(self.mrope_section) != d2:
            raise ValueError(f"mrope_section {self.mrope_section} must sum to head_dim//2={d2}")
        # Set by forward_generation (try/finally) to inject (3,B,L) positions.
        self._mrope_positions: Tensor | None = None

    def _initialize_inv_freq(self, device: torch.device) -> None:
        """Materialize the stock RoPE frequencies deterministically on ``device``.

        This intentionally reconstructs through the original rotary class rather
        than duplicating Qwen's formula, so configured linear/dynamic/YaRN/etc.
        rope variants keep the same initialization contract as Transformers.
        """
        if self._base_rotary_config is None:
            raise RuntimeError(
                "cannot initialize 2D RoPE after meta-device loading because the "
                "base rotary module did not expose its config"
            )
        # transformers >= 5.19 dropped the rotary constructors' ``device`` kwarg;
        # a device context computes the frequencies on the same device either way.
        with torch.device(device):
            reference = self._base_rotary_cls(self._base_rotary_config)
        inv_freq = reference.inv_freq.detach().clone()
        if inv_freq.shape != self.inv_freq.shape:
            raise RuntimeError(
                "reconstructed RoPE frequency shape changed from "
                f"{tuple(self.inv_freq.shape)} to {tuple(inv_freq.shape)}"
            )
        self.inv_freq = inv_freq
        self.attention_scaling = float(getattr(reference, "attention_scaling", 1.0))
        self._inv_freq_needs_initialization = False

    def _ensure_inv_freq_initialized(self, x: Tensor) -> None:
        if not self._inv_freq_needs_initialization:
            return
        device = self.inv_freq.device if self.inv_freq.device.type != "meta" else x.device
        self._initialize_inv_freq(device)

    def _save_to_state_dict(
        self, destination: dict[str, Tensor], prefix: str, keep_vars: bool
    ) -> None:
        # A direct Transformers caller may save an old checkpoint immediately
        # after loading it, before either our load entry point or forward runs.
        # Never serialize the to_empty allocation in that case.
        # Transformers also calls state_dict() while constructing the model on
        # meta to enumerate expected keys; leave that shape-only tensor alone.
        if self._inv_freq_needs_initialization and self.inv_freq.device.type != "meta":
            self._initialize_inv_freq(self.inv_freq.device)
        super()._save_to_state_dict(destination, prefix, keep_vars)

    def apply_interleaved_mrope(self, freqs: Tensor) -> Tensor:
        """freqs (3, B, L, d2) -> (B, L, d2). Interleave t/h/w across bands
        ([THTHWH...] not chunked [TTT..HHH..WWW..]) to keep frequency continuity
        and make h/w isotropic. Verbatim logic from Qwen3-VL."""
        ms = self.mrope_section
        freqs_t = freqs[0].clone()
        for dim, offset in enumerate((1, 2), start=1):  # H (dim1), W (dim2)
            length = ms[dim] * 3
            idx = slice(offset, length, 3)
            freqs_t[..., idx] = freqs[dim, ..., idx]
        return freqs_t

    @torch.no_grad()
    def forward(self, x: Tensor, position_ids: Tensor) -> tuple[Tensor, Tensor]:
        self._ensure_inv_freq_initialized(x)
        pos = self._mrope_positions if self._mrope_positions is not None else position_ids
        if pos.ndim == 2:  # (B,L) -> equal axes -> exactly 1D
            pos = pos[None, ...].expand(3, pos.shape[0], -1)
        pos = pos.to(x.device)
        inv = self.inv_freq[None, None, :, None].float().expand(3, pos.shape[1], -1, 1).to(x.device)
        pos_exp = pos[:, :, None, :].float()  # (3, B, 1, L)
        dev = x.device.type if isinstance(x.device.type, str) and x.device.type != "mps" else "cpu"
        with torch.autocast(device_type=dev, enabled=False):
            freqs = (inv.float() @ pos_exp.float()).transpose(2, 3)  # (3, B, L, d2)
            freqs = self.apply_interleaved_mrope(freqs)  # (B, L, d2)
            emb = torch.cat((freqs, freqs), dim=-1)
            cos = emb.cos() * self.attention_scaling
            sin = emb.sin() * self.attention_scaling
        return cos.to(dtype=x.dtype), sin.to(dtype=x.dtype)


def initialize_mrope_frequencies(model: nn.Module) -> int:
    """Materialize every meta-constructed 2D RoPE in a loaded model.

    ``forward`` also performs this check as a safety net for direct Transformers
    callers. Load entry points should call this helper so a model is already in a
    valid, saveable state before its first forward.
    """
    initialized = 0
    for module in model.modules():
        if not isinstance(module, Gen2DRotaryEmbedding):
            continue
        if not module._inv_freq_needs_initialization:
            continue
        if module.inv_freq.device.type == "meta":
            raise RuntimeError("cannot initialize 2D RoPE while the model is still on meta device")
        module._initialize_inv_freq(module.inv_freq.device)
        initialized += 1
    return initialized


def build_mrope_position_ids(
    prefix_len: int, grid_h: int, grid_w: int, batch: int, device: torch.device
) -> Tensor:
    """(3, B, L) positions for a [prefix | image-grid] generation sequence.

    Prefix tokens (text + timestep) get equal t=h=w=arange -> 1D, structural
    (padding-independent, for CFG cond/uncond consistency). Each image patch at
    row-major index k -> (y=k//grid_w, x=k%grid_w) gets t=prefix_len (constant),
    h=prefix_len+y, w=prefix_len+x: a 2D block placed right after the prefix.
    """
    n = grid_h * grid_w
    total = prefix_len + n
    pos = torch.zeros(3, 1, total, dtype=torch.long, device=device)
    pr = torch.arange(prefix_len, device=device)
    pos[:, 0, :prefix_len] = pr  # broadcast over the 3 axes
    k = torch.arange(n, device=device)
    pos[0, 0, prefix_len:] = prefix_len
    pos[1, 0, prefix_len:] = prefix_len + (k // grid_w)
    pos[2, 0, prefix_len:] = prefix_len + (k % grid_w)
    return pos.expand(3, batch, total).contiguous()


def build_mixed_mrope_position_ids(
    position_ids: Tensor | None,
    image_block_ids: Tensor,
    image_position_ids: list[Tensor],
) -> Tensor:
    """Overlay raw-patch 2D coordinates on ordinary text position IDs.

    ``image_position_ids`` contains one ``(num_patches, 2)`` coordinate tensor
    per global image ID. ``image_block_ids`` maps each spliced sequence position
    to that image ID (or ``-1`` for text/padding).
    """
    if image_block_ids.ndim != 2:
        raise ValueError(
            "image_block_ids must have shape (batch, sequence), got "
            f"{tuple(image_block_ids.shape)}"
        )
    batch_size, seq_len = image_block_ids.shape
    device = image_block_ids.device
    if position_ids is None:
        scalar = torch.arange(seq_len, device=device, dtype=torch.long).expand(batch_size, -1)
    else:
        scalar = position_ids.to(device=device, dtype=torch.long)
        if scalar.ndim == 1:
            scalar = scalar.unsqueeze(0).expand(batch_size, -1)
        if scalar.shape != image_block_ids.shape:
            raise ValueError(
                "position_ids and image_block_ids must have the same shape, got "
                f"{tuple(scalar.shape)} and {tuple(image_block_ids.shape)}"
            )

    mixed = scalar.unsqueeze(0).expand(3, -1, -1).clone()
    for batch_idx in range(batch_size):
        for image_id in image_block_ids[batch_idx].unique().tolist():
            if image_id < 0:
                continue
            if image_id >= len(image_position_ids):
                raise ValueError(
                    f"image block ID {image_id} has no coordinate tensor "
                    f"(only {len(image_position_ids)} provided)"
                )
            sequence_positions = torch.nonzero(
                image_block_ids[batch_idx] == image_id, as_tuple=False
            ).flatten()
            coords = torch.as_tensor(
                image_position_ids[image_id], device=device, dtype=torch.long
            )
            if coords.ndim != 2 or coords.shape[1] != 2:
                raise ValueError(
                    "each image_position_ids tensor must have shape (num_patches, 2), got "
                    f"{tuple(coords.shape)} for image {image_id}"
                )
            # Over-length splice truncation removes only a block's tail, so the
            # surviving rows are the first patches of the image.
            if sequence_positions.numel() > coords.shape[0]:
                raise ValueError(
                    f"image {image_id} has {sequence_positions.numel()} spliced tokens but "
                    f"{coords.shape[0]} coordinates"
                )
            coords = coords[: sequence_positions.numel()]
            anchor = scalar[batch_idx, sequence_positions[0]]
            mixed[0, batch_idx, sequence_positions] = anchor
            # RawImageProcessor coordinates are (x, y); MRoPE axes are (t, h, w).
            mixed[1, batch_idx, sequence_positions] = anchor + coords[:, 1]
            mixed[2, batch_idx, sequence_positions] = anchor + coords[:, 0]
    return mixed
