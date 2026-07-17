"""Cross-modal 4D attention masks for the early-fusion access arms (plan
docs/superpowers/plans/2026-06-10-early-fusion-access-arms.md).

All builders return (B, 1, L, L) bool masks, True = "query row may attend
key column". transformers 5.10 passes prepared 4D masks through
create_causal_mask untouched (masking_utils.py:839), so these reach SDPA
as-is. Shared invariant: answer keys are never exposed non-causally, so
training matches inference. prefix_lm/img2q_window uphold it by targeting
PREFIX columns only (prefix = non-pad positions strictly before the sample's
first supervised label; labels=None, i.e. generation prefill, makes the whole
prompt the prefix); bidir_image by adding edges only between positions of the
SAME image block (labels unused — image keys are never answer keys).
"""

import torch
from torch import Tensor

IGNORE_INDEX_DEFAULT = -100


def _prefix(
    attn2d: Tensor,
    labels: Tensor | None,
    ignore_index: int,
    prefix_skip_ids: list[int] | None = None,
) -> Tensor:
    """(B, L) bool: non-pad positions before the first supervised ANSWER label.

    The boundary is the first supervised label, EXCEPT that structural chat
    delimiters (Qwen ChatML <|im_start|>/<|im_end|>/newline) are not answer
    content: `preprocess_qwen` globally unmasks them into the labels, including
    the leading system <|im_start|> at position 0, which would otherwise make
    the first "supervised" label land at position 0 and collapse the prefix to
    empty. Passing those ids in `prefix_skip_ids` excludes delimiter labels from
    the boundary search so it falls on the first real answer token (the prompt —
    system + image + question — stays in the prefix). With no skip ids the
    behavior is unchanged (clean templates already put the first supervised
    label at the answer)."""
    keep = attn2d.bool()
    if labels is None:
        return keep
    bsz, seq_len = labels.shape
    idx = torch.arange(seq_len, device=labels.device).expand(bsz, seq_len)
    supervised = labels.ne(ignore_index)
    if prefix_skip_ids:
        is_delim = torch.zeros_like(supervised)
        for tid in prefix_skip_ids:
            is_delim |= labels.eq(int(tid))
        supervised = supervised & ~is_delim
    first = torch.where(supervised, idx, torch.full_like(idx, seq_len)).amin(dim=1)
    return keep & (idx < first.unsqueeze(1))


def build_base_mask(attn2d: Tensor) -> Tensor:
    """Plain causal mask with key-side padding, as a 4D bool tensor."""
    keep = attn2d.bool()
    seq_len = keep.shape[1]
    causal = torch.ones(seq_len, seq_len, dtype=torch.bool, device=keep.device).tril()
    return (causal.unsqueeze(0) & keep.unsqueeze(1)).unsqueeze(1)


def build_cross_modal_mask(
    attn2d: Tensor,
    image_block_ids: Tensor | None,
    labels: Tensor | None,
    mode: str,
    ignore_index: int = IGNORE_INDEX_DEFAULT,
    query_block_ids: Tensor | None = None,
    prefix_skip_ids: list[int] | None = None,
) -> Tensor:
    """Base causal mask plus the arm's cross-modal edges.

    prefix_lm     - bidirectional attention within the prefix
                    (system + image + question), causal suffix. PaliGemma
                    masking transplanted; image_block_ids unused.
    img2q_window  - image-position query rows additionally attend to
                    question-text key columns (prefix & not image). The
                    LAYER windowing happens at install time (the windowed
                    layers get this mask, the rest get build_base_mask).
    bidir_image   - bidirectional attention INSIDE each image token block
                    (NEO-style M = (j<=i) OR (i,j in the same image)),
                    causal everywhere else. labels/prefix unused — the
                    added edges connect image keys to image rows of the
                    SAME block only, so no answer key is ever exposed.

    `query_block_ids` (>=0 at BREEN learnable-query rows) excludes those rows
    from the img2q_window question-text key set — they are learnable queries,
    not question text. `prefix_skip_ids` (chat-delimiter token ids) keeps the
    prefix boundary on the first real answer token under templates that unmask
    delimiters into the labels (see `_prefix`).
    """
    base = build_base_mask(attn2d)
    prefix = _prefix(attn2d, labels, ignore_index, prefix_skip_ids)
    if mode == "prefix_lm":
        extra = prefix.unsqueeze(2) & prefix.unsqueeze(1)
    elif mode == "img2q_window":
        if image_block_ids is None:
            raise ValueError("img2q_window needs image_block_ids")
        is_img = image_block_ids.ge(0)
        q_text = prefix & ~is_img
        if query_block_ids is not None:
            # BREEN learnable-query rows live in the prefix and are not image,
            # so prefix & ~is_img would wrongly count them as question text.
            q_text = q_text & ~query_block_ids.ge(0)
        extra = is_img.unsqueeze(2) & q_text.unsqueeze(1)
    elif mode == "bidir_image":
        if image_block_ids is None:
            raise ValueError("bidir_image needs image_block_ids")
        # Same-image-block bidirectional edges: row i may attend key j iff both
        # carry the same non-negative block id. AND with the key-side padding
        # (attn2d) for symmetry with base — image ids never land on padding,
        # but the guard costs nothing.
        is_img = image_block_ids.ge(0)
        same_block = image_block_ids.unsqueeze(2) == image_block_ids.unsqueeze(1)
        extra = same_block & is_img.unsqueeze(2) & (is_img & attn2d.bool()).unsqueeze(1)
    else:
        raise ValueError(f"unknown cross_modal_mask mode: {mode!r}")
    return base | extra.unsqueeze(1)


def build_cappa_parallel_mask(
    attn2d: Tensor,
    labels: Tensor,
    parallel_ex: Tensor,
    ignore_index: int = IGNORE_INDEX_DEFAULT,
) -> Tensor:
    """(B, 1, L, L) bool, True = attend, for CapPa parallel decoding (nepacap F3,
    arXiv:2306.07915). For samples flagged in `parallel_ex` (B,) bool, the supervised
    caption region (labels != ignore_index) is made NON-causal: a caption query row
    attends the CONTEXT keys (image + prompt = non-caption, non-pad) and ITSELF only,
    never other caption tokens — so every caption token is predicted in parallel from
    the image + prompt alone. Context (image/prompt) query rows stay causal. Samples
    NOT flagged get the plain causal+padding base mask (normal autoregressive). Every
    row keeps its diagonal so a padded/empty query row is never all-False (SDPA
    returns NaN for an all-masked row)."""
    keep = attn2d.bool()  # (B, L) non-pad
    bsz, seq_len = keep.shape
    causal = torch.ones(seq_len, seq_len, dtype=torch.bool, device=keep.device).tril()
    base = causal.unsqueeze(0) & keep.unsqueeze(1)  # (B, L, L) causal + key-padding
    answer = labels.ne(ignore_index) & keep  # (B, L) supervised caption region
    context = keep & ~answer  # (B, L) image + prompt + delimiters (non-answer, non-pad)
    eye = torch.eye(seq_len, dtype=torch.bool, device=keep.device)
    # Caption query rows -> context keys + self (parallel; no answer<->answer edges).
    ans_rows = answer.unsqueeze(2) & (context.unsqueeze(1) | eye.unsqueeze(0))  # (B,L,L)
    # Context query rows -> base causal.
    ctx_rows = context.unsqueeze(2) & base
    cappa = ctx_rows | ans_rows | eye.unsqueeze(0)  # diagonal guards padded rows
    out = torch.where(parallel_ex.view(bsz, 1, 1), cappa, base)  # per-example select
    return out.unsqueeze(1)


def build_generation_mask(prefix_mask: Tensor, image_mask: Tensor) -> Tensor:
    """(B, 1, L, L) bool, True = attend, for text->image flow-matching
    generation (spec 2026-06-20). NOT causal — denoising predicts all image
    patches in one forward.

    Sequence layout per sample: [text tokens | timestep token | noised image
    patches]. `prefix_mask` (B, L) bool marks text + timestep positions (the
    bidirectional condition); `image_mask` (B, L) bool marks the noised
    image-patch positions. Edges:
      - prefix <-> prefix  (bidirectional condition)
      - image  <-> image   (bidirectional denoising block)
      - image  ->  prefix  (image attends the condition)
    Prefix does NOT attend image, so the prefix KV is identical across all
    sampler steps and can be cached. Every position attends itself (diagonal)
    so a fully-padded query row is never all-masked (SDPA returns NaN for an
    all-False row)."""
    pre = prefix_mask.bool()
    img = image_mask.bool()
    pp = pre.unsqueeze(2) & pre.unsqueeze(1)  # (B,L,L): prefix query -> prefix key
    ii = img.unsqueeze(2) & img.unsqueeze(1)  # image query -> image key
    ip = img.unsqueeze(2) & pre.unsqueeze(1)  # image query -> prefix key
    mask = pp | ii | ip
    seq_len = mask.shape[-1]
    eye = torch.eye(seq_len, dtype=torch.bool, device=mask.device)
    return (mask | eye.unsqueeze(0)).unsqueeze(1)


from transformers.integrations.sdpa_attention import sdpa_attention_forward
from transformers.modeling_utils import ALL_ATTENTION_FUNCTIONS


def sdpa_xmodal_forward(module, query, key, value, attention_mask, **kwargs):
    """Stock SDPA, but a layer can carry its own 4D mask override
    (module._xmodal_mask, stashed by the model before the decoder runs). The
    shape guard makes decode steps (q_len 1) fall back to the passed-in
    causal row automatically, so generation needs no per-step bookkeeping."""
    override = getattr(module, "_xmodal_mask", None)
    if (
        override is not None
        and attention_mask is not None
        and override.shape[-2] == query.shape[-2]
        and override.shape[-1] == attention_mask.shape[-1]
    ):
        attention_mask = override
    return sdpa_attention_forward(module, query, key, value, attention_mask, **kwargs)


ALL_ATTENTION_FUNCTIONS["sdpa_xmodal"] = sdpa_xmodal_forward

# Mask-builder registry (masking_utils.py): _preprocess_mask_arguments early-
# exits with a None mask when config._attn_implementation is absent from
# ALL_MASK_ATTENTION_FUNCTIONS._global_mapping (5.10.2, masking_utils.py:848),
# so decode under "sdpa_xmodal" would otherwise fall back to is_causal=True
# WITHOUT key-side padding — silently dropping padding on batched padded
# decode. Register the SAME builder stock "sdpa" uses (sdpa_mask): the
# non-4D path (decode steps, q_len 1) then builds the identical padding-aware
# causal mask, while the 4D-override loss path is handled by
# sdpa_xmodal_forward above (it ignores the passed mask when its shape guard
# matches). Prefill 4D bool masks still pass through create_causal_mask
# untouched.
from transformers.masking_utils import ALL_MASK_ATTENTION_FUNCTIONS, sdpa_mask

ALL_MASK_ATTENTION_FUNCTIONS.register("sdpa_xmodal", sdpa_mask)
