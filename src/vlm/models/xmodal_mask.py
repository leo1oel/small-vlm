"""Cross-modal 4D attention masks for the early-fusion access arms (plan
docs/superpowers/plans/2026-06-10-early-fusion-access-arms.md).

All builders return (B, 1, L, L) bool masks, True = "query row may attend
key column". transformers 5.10 passes prepared 4D masks through
create_causal_mask untouched (masking_utils.py:839), so these reach SDPA
as-is. Added cross-modal edges always target PREFIX columns only (prefix =
non-pad positions strictly before the sample's first supervised label;
labels=None, i.e. generation prefill, makes the whole prompt the prefix) —
answer keys are never exposed non-causally, so training matches inference.
"""

from typing import Any, NamedTuple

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


def build_image_encoder_mask(
    attn2d: Tensor,
    image_block_ids: Tensor,
    *,
    text_reads_image: bool,
) -> Tensor:
    """Image rows read only their own image; optionally isolate text from image.

    ``text_reads_image=True`` is the original image_encoder behavior. False is
    its delayed-fusion prefix: ordinary text rows retain causal text-to-text
    edges but every text-query -> image-key edge is removed. Image rows are
    unchanged, so ARM-C representation building is identical in both phases.
    """
    base = build_base_mask(attn2d)
    query_blocks = image_block_ids.unsqueeze(2)
    key_blocks = image_block_ids.unsqueeze(1)
    image_queries = query_blocks.ge(0)
    image_keys = key_blocks.ge(0)
    same_image = image_queries & image_keys & query_blocks.eq(key_blocks)
    text_mask = base
    if not text_reads_image:
        text_to_image = ~image_queries & image_keys
        text_mask = base & ~text_to_image.unsqueeze(1)
    return torch.where(image_queries.unsqueeze(1), same_image.unsqueeze(1), text_mask)


def build_delayed_vision_mask(attn2d: Tensor, image_block_ids: Tensor) -> Tensor:
    """Keep stock causal edges except text-query -> image-key reads.

    This is the pre-entry mask for an external encoder feature whose sequence
    slots are reserved from layer 1 but whose rows remain identity-held until a
    later decoder layer. Unlike ``image_encoder`` it adds no bidirectional image
    edges, so layers at and after the entry boundary retain the ordinary external
    VLM attention contract.
    """
    base = build_base_mask(attn2d)
    query_blocks = image_block_ids.unsqueeze(2)
    key_blocks = image_block_ids.unsqueeze(1)
    text_to_image = query_blocks.lt(0) & key_blocks.ge(0)
    return base & ~text_to_image.unsqueeze(1)


def build_internal_query_mask(
    attn2d: Tensor, image_block_ids: Tensor, query_block_ids: Tensor
) -> Tensor:
    """Image-local writer, persistent query memory, causal query-only reader.

    Queries read only their own image and query block, never caption/prompt
    text. Text reads preceding query/text rows but never raw image rows. Thus
    neither bidirectional query mixing nor cached decoding leaks future text.
    """
    base = build_base_mask(attn2d)
    image = image_block_ids.ge(0)
    query = query_block_ids.ge(0)
    same_image = image_block_ids[:, :, None].eq(image_block_ids[:, None, :])
    query_image = query_block_ids[:, :, None].eq(image_block_ids[:, None, :])
    same_query = query_block_ids[:, :, None].eq(query_block_ids[:, None, :])
    image_edges = image[:, None, :] & same_image
    query_edges = (image[:, None, :] & query_image) | (query[:, None, :] & same_query)
    text_edges = base[:, 0] & ~image[:, None, :]
    allowed = torch.where(
        image[:, :, None],
        image_edges,
        torch.where(query[:, :, None], query_edges, text_edges),
    )
    return (allowed & attn2d.bool()[:, None, :]).unsqueeze(1)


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
    image_bidir   - patch query rows attend every patch key carrying the same
                    non-negative image-block id. All other edges remain causal.
    image_encoder - image query rows attend only patch keys from the same image,
                    bidirectionally; ordinary text rows remain causal.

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
    elif mode == "image_bidir":
        if image_block_ids is None:
            raise ValueError("image_bidir needs image_block_ids")
        query_blocks = image_block_ids.unsqueeze(2)
        key_blocks = image_block_ids.unsqueeze(1)
        extra = query_blocks.ge(0) & key_blocks.ge(0) & query_blocks.eq(key_blocks)
    elif mode == "image_encoder":
        if image_block_ids is None:
            raise ValueError("image_encoder needs image_block_ids")
        return build_image_encoder_mask(attn2d, image_block_ids, text_reads_image=True)
    else:
        raise ValueError(f"unknown cross_modal_mask mode: {mode!r}")
    return base | extra.unsqueeze(1)


def cappa_predictor_mask(labels: Tensor, ignore_index: int = -100) -> Tensor:
    """Rows predicting supervised NEXT tokens, including the caption read token."""
    predictors = torch.zeros_like(labels, dtype=torch.bool)
    predictors[:, :-1] = labels[:, 1:].ne(ignore_index)
    return predictors


def build_cappa_parallel_mask(
    attention_mask: Tensor,
    labels: Tensor,
    parallel_ex: Tensor,
    ignore_index: int = IGNORE_INDEX_DEFAULT,
    *,
    full_attention: bool = False,
) -> Tensor:
    """Compose CapPa parallel caption decoding with a 2D or existing 4D mask.

    With full_attention=True, use shifted predictor rows and full masked-text
    attention. Otherwise preserve the historical self-only behavior below.

    ``attention_mask`` may be a standard (B, L) padding mask or an already-built
    (B, 1, L, L) bool mask such as ``image_encoder``. For selected examples,
    supervised caption query rows retain only the CONTEXT edges already permitted by
    the base mask plus their diagonal; caption-to-caption edges are removed. This is
    important for native ARM-C: CapPa must not erase either bidirectional image-image
    attention or a layer's text-to-image isolation policy. Non-caption query rows and
    unselected examples remain byte-identical to the supplied base mask.
    """
    if attention_mask.dim() == 2:
        keep = attention_mask.bool()
        base = build_base_mask(attention_mask)
    elif attention_mask.dim() == 4:
        if attention_mask.dtype != torch.bool or attention_mask.shape[1] != 1:
            raise ValueError("CapPa requires a (B, 1, L, L) bool 4D attention mask")
        base = attention_mask
        # A key is valid iff at least one query row can read it. All local 4D mask
        # builders remove padded key columns, so this exactly recovers key padding.
        keep = base.any(dim=-2).squeeze(1)
    else:
        raise ValueError("CapPa requires a 2D padding mask or 4D bool attention mask")

    bsz, seq_len = keep.shape
    answer = labels.ne(ignore_index) & keep
    if full_attention:
        # Masked predictor positions communicate bidirectionally, as in the
        # paper. No ground-truth caption key (including the unused terminal
        # input) is exposed. Keep image/prompt policies and unselected AR intact.
        predictors = cappa_predictor_mask(labels, ignore_index) & keep
        context = keep & ~answer & ~predictors
        queries = predictors[:, None, :, None]
        keys = predictors[:, None, None, :]
        parallel = torch.where(queries, (base & context[:, None, None, :]) | keys, base)
        return torch.where(parallel_ex[:, None, None, None], parallel, base)
    context_keys = (~answer & keep).unsqueeze(1).unsqueeze(1)
    answer_rows = answer.unsqueeze(1).unsqueeze(-1)
    eye = torch.eye(seq_len, dtype=torch.bool, device=keep.device).view(1, 1, seq_len, seq_len)
    # Preserve the base mask's cross-modal policy while removing answer-key edges.
    parallel_mask = torch.where(answer_rows, (base & context_keys) | eye, base) | eye
    return torch.where(parallel_ex.view(bsz, 1, 1, 1), parallel_mask, base)


def caption_block_layout(
    labels: Tensor, end_token_ids: list[int], selected: Tensor, ignore_index: int = -100
) -> tuple[Tensor, Tensor]:
    """Group PREDICTOR rows, not target rows; restart at each boundary input.

    A punctuation label at t is predicted by h[t-1]. Its own input at t is
    replaced by a constant newline and starts the next block, predicting t+1.
    Merely masking from t+1 leaks the previous block through h[t].
    """
    supervised = labels.ne(ignore_index)
    ends = torch.isin(labels, labels.new_tensor(end_token_ids)) & supervised
    starts = torch.zeros_like(supervised)
    starts[:, :-1] = ends[:, :-1] & supervised[:, 1:]
    starts &= selected[:, None]
    groups = starts.long().cumsum(-1).masked_fill(~supervised, -1)
    return groups, starts


def build_caption_block_mask(base: Tensor, groups: Tensor, selected: Tensor) -> Tensor:
    """Intersect every layer's causal/image policy with isolated text blocks.

    Prefix/image queries never read caption keys, so they cannot become an
    indirect communication channel. Unselected full-caption rows are untouched.
    """
    if base.ndim == 2:
        base = build_base_mask(base)
    if base.ndim != 4 or base.dtype != torch.bool:
        raise ValueError("caption blocks require a 2D padding or 4D bool mask")
    query = groups[:, :, None]
    key = groups[:, None, :]
    allowed = key.lt(0) | (query.ge(0) & query.eq(key))
    return torch.where(selected[:, None, None, None], base & allowed[:, None], base)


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


_FLEX_KERNELS: list = []


def _compiled_flex_attention():
    """``flex_attention`` compiled on first use.

    ``dynamic=True`` lets one compilation serve every token-budget microbatch
    shape instead of recompiling per (batch, length).
    """
    if torch.compiler.is_compiling():
        # Inlined into an enclosing compiled graph (e.g. compiled decoder layers).
        from torch.nn.attention.flex_attention import flex_attention

        return flex_attention
    if not _FLEX_KERNELS:
        import sys

        from torch.nn.attention.flex_attention import flex_attention

        # Dynamo traces flex_attention through deep Python recursion; a caller
        # already deep in a stack (e.g. a test runner) can exceed the default.
        sys.setrecursionlimit(max(sys.getrecursionlimit(), 10000))

        _FLEX_KERNELS.append(torch.compile(flex_attention, dynamic=True))
    return _FLEX_KERNELS[0]


def image_encoder_mask_mod(attn2d: Tensor, image_block_ids: Tensor, *, text_reads_image: bool):
    """FlexAttention ``mask_mod`` with exactly ``build_image_encoder_mask``'s edges."""
    valid = attn2d.bool()
    blocks = image_block_ids

    def mask_mod(b, h, q_idx, kv_idx):
        query_block = blocks[b, q_idx]
        key_block = blocks[b, kv_idx]
        text_edge = (kv_idx <= q_idx) & valid[b, kv_idx]
        if not text_reads_image:
            text_edge = text_edge & (key_block < 0)
        return torch.where(query_block >= 0, query_block == key_block, text_edge)

    return mask_mod


class ImageEncoderFlexMask(NamedTuple):
    """Block-sparse form of one dense image_encoder mask (``dense``).

    ``block_mask`` serves eager calls. A compiled caller rebuilds it from the
    plain tensors here (``traced_block_mask``) so per-microbatch Python ints and
    mask_mod closures never become recompilation guards.
    """

    dense: Tensor
    block_mask: Any
    attn2d: Tensor
    image_block_ids: Tensor
    text_reads_image: bool
    kv_num_blocks: Tensor
    kv_indices: Tensor
    full_kv_num_blocks: Tensor
    full_kv_indices: Tensor

    def traced_block_mask(self, q_len: Any, kv_len: Any) -> Any:
        from torch.nn.attention.flex_attention import BlockMask

        return BlockMask.from_kv_blocks(
            self.kv_num_blocks,
            self.kv_indices,
            self.full_kv_num_blocks,
            self.full_kv_indices,
            mask_mod=image_encoder_mask_mod(
                self.attn2d, self.image_block_ids, text_reads_image=self.text_reads_image
            ),
            seq_lengths=(q_len, kv_len),
        )


def build_image_encoder_block_mask(
    dense: Tensor, attn2d: Tensor, image_block_ids: Tensor, *, text_reads_image: bool
) -> ImageEncoderFlexMask:
    """Block-sparse FlexAttention mask for the image_encoder edges.

    ``dense`` is the matching ``build_image_encoder_mask`` tensor: its 128x128
    tiles are classified directly (as ``create_block_mask`` does after
    materializing a mask), which avoids re-evaluating the mask_mod over every
    edge. Fully masked tiles (future keys of causal rows, text keys of image
    rows, left padding) are then skipped; partial tiles apply the mask_mod.
    """
    from torch.nn.attention.flex_attention import (
        _convert_mask_to_block_mask,
        _create_sparse_block_from_block_mask,
    )

    seq_len = int(attn2d.shape[1])
    block_mask = _create_sparse_block_from_block_mask(
        _convert_mask_to_block_mask(dense, separate_full_blocks=True),
        image_encoder_mask_mod(attn2d, image_block_ids, text_reads_image=text_reads_image),
        (seq_len, seq_len),
    )
    return ImageEncoderFlexMask(
        dense,
        block_mask,
        attn2d,
        image_block_ids,
        text_reads_image,
        block_mask.kv_num_blocks,
        block_mask.kv_indices,
        block_mask.full_kv_num_blocks,
        block_mask.full_kv_indices,
    )


def _flex_xmodal_attention(module, query, key, value, block_mask, dropout=0.0, scaling=None):
    """FlexAttention with SDPA's autocast contract and output layout."""
    if dropout:
        raise ValueError("FlexAttention cross-modal training path does not support dropout")
    device_type = query.device.type
    if torch.is_autocast_enabled(device_type):
        dtype = torch.get_autocast_dtype(device_type)
        query, key, value = query.to(dtype), key.to(dtype), value.to(dtype)
    flex_attention = _compiled_flex_attention()
    with torch.autocast(device_type, enabled=False):
        output = flex_attention(
            query,
            key,
            value,
            block_mask=block_mask,
            scale=scaling,
            enable_gqa=query.shape[1] != key.shape[1],
        )
    return output.transpose(1, 2).contiguous(), None


from transformers.integrations.sdpa_attention import sdpa_attention_forward
from transformers.modeling_utils import ALL_ATTENTION_FUNCTIONS

# The last dense mask converted by dense_mask_block_mask and its BlockMask: every
# layer of one forward receives the same mask tensor, so one conversion serves all.
_DENSE_BLOCK_MASK: list[Any] = [None, None]


def dense_mask_block_mask(dense: Tensor) -> Any:
    """Block-sparse FlexAttention form of a (B, 1, L, L) bool mask, with its exact edges.

    Fully masked 128x128 tiles (the future half of a causal mask, padding) are
    skipped and full tiles skip the mask_mod; partial tiles read ``dense``.
    """
    if _DENSE_BLOCK_MASK[0] is dense:
        return _DENSE_BLOCK_MASK[1]
    from torch.nn.attention.flex_attention import (
        _convert_mask_to_block_mask,
        _create_sparse_block_from_block_mask,
    )

    def mask_mod(b, h, q_idx, kv_idx):
        return dense[b, 0, q_idx, kv_idx]

    block_mask = _create_sparse_block_from_block_mask(
        _convert_mask_to_block_mask(dense, separate_full_blocks=True),
        mask_mod,
        (int(dense.shape[-2]), int(dense.shape[-1])),
    )
    _DENSE_BLOCK_MASK[:] = [dense, block_mask]
    return block_mask


def sdpa_flex_dense_mask_forward(module, query, key, value, attention_mask, **kwargs):
    """Stock SDPA, except that training layers flagged ``_flex_dense_mask_training``
    run a dense (B, 1, L, L) bool mask (the padded causal mask of a plain-SDPA
    language model) with FlexAttention on its block-sparse form instead of
    memory-efficient SDPA. Registered over ``sdpa`` by trainer.flex_causal_attention;
    unflagged modules, eval, compiled regions and other masks keep stock SDPA.
    """
    if (
        getattr(module, "_flex_dense_mask_training", False)
        and module.training
        and isinstance(attention_mask, Tensor)
        and attention_mask.dtype == torch.bool
        and attention_mask.dim() == 4
        and attention_mask.shape[1] == 1
        and attention_mask.shape[0] == query.shape[0]
        and attention_mask.shape[-2] == query.shape[-2]
        and attention_mask.shape[-1] == key.shape[-2]
        and not torch.compiler.is_compiling()
    ):
        return _flex_xmodal_attention(
            module,
            query,
            key,
            value,
            dense_mask_block_mask(attention_mask),
            dropout=kwargs.get("dropout", 0.0),
            scaling=kwargs.get("scaling"),
        )
    return sdpa_attention_forward(module, query, key, value, attention_mask, **kwargs)


def sdpa_xmodal_forward(module, query, key, value, attention_mask, **kwargs):
    """Stock SDPA plus per-layer prefill and delayed-fusion decode masks."""
    override = getattr(module, "_xmodal_mask", None)
    used_override = False
    if (
        override is not None
        and attention_mask is not None
        and override.shape[-2] == query.shape[-2]
        and override.shape[-1] == attention_mask.shape[-1]
    ):
        flex = getattr(module, "_xmodal_block_mask", None)
        if (
            flex is not None
            and flex.dense is override
            and module.training
            and override.shape[0] == query.shape[0]
        ):
            # Training-throughput route (trainer.flex_attention): the BlockMask
            # was built from the same inputs as this exact dense override.
            block_mask = (
                flex.traced_block_mask(query.shape[-2], key.shape[-2])
                if torch.compiler.is_compiling()
                else flex.block_mask
            )
            return _flex_xmodal_attention(
                module,
                query,
                key,
                value,
                block_mask,
                dropout=kwargs.get("dropout", 0.0),
                scaling=kwargs.get("scaling"),
            )
        batch = int(query.shape[0])
        if override.shape[0] not in (1, batch):
            # Beam search / num_return_sequences repeat-interleave the prefill
            # batch after generate() installed the per-layer masks.
            if batch % override.shape[0] != 0:
                raise ValueError("per-layer xmodal mask batch does not divide attention batch")
            override = override.repeat_interleave(batch // override.shape[0], dim=0)
        attention_mask = override
        used_override = True
        text_image_bias = getattr(module, "_xmodal_text_image_bias", None)
        if text_image_bias is not None:
            # Scheduled text->image gate: allowed text-query x image-key edges
            # get log(g) instead of 0 in an additive mask of the query dtype.
            edges, log_gate = text_image_bias
            if edges.shape[0] != attention_mask.shape[0]:
                edges = edges.repeat_interleave(attention_mask.shape[0] // edges.shape[0], dim=0)
            additive = torch.zeros(attention_mask.shape, dtype=query.dtype, device=query.device)
            additive.masked_fill_(~attention_mask, torch.finfo(query.dtype).min)
            attention_mask = additive.masked_fill_(edges, log_gate)
    # On cached decode the full prefill override no longer shape-matches, but
    # early-layer text rows must remain unable to read the cached image keys.
    # Extend the stashed prefill image columns with False for newly decoded text.
    blocked = getattr(module, "_xmodal_blocked_image_keys", None)
    if not used_override and blocked is not None:
        batch = int(query.shape[0])
        if blocked.shape[0] != batch:
            if batch % blocked.shape[0] != 0:
                raise ValueError(
                    "delayed-fusion image-key mask batch does not divide attention batch"
                )
            blocked = blocked.repeat_interleave(batch // blocked.shape[0], dim=0)
        key_len = int(key.shape[-2])
        if blocked.shape[-1] > key_len:
            raise ValueError("delayed-fusion image-key mask is longer than the KV cache")
        blocked = torch.nn.functional.pad(blocked, (0, key_len - blocked.shape[-1])).view(
            batch, 1, 1, key_len
        )
        if attention_mask is None:
            # Stock SDPA elides the explicit causal mask for unpadded decode.
            # Recreate it before removing image columns; for the usual q_len=1
            # step this is an all-True row over the complete KV cache.
            query_len = int(query.shape[-2])
            past_len = key_len - query_len
            query_pos = torch.arange(query_len, device=query.device) + past_len
            key_pos = torch.arange(key_len, device=query.device)
            causal = (key_pos[None, :] <= query_pos[:, None])[None, None]
            attention_mask = causal.expand(batch, 1, query_len, key_len) & ~blocked
        elif attention_mask.dtype == torch.bool:
            attention_mask = attention_mask & ~blocked
        else:
            attention_mask = attention_mask.masked_fill(
                blocked, torch.finfo(attention_mask.dtype).min
            )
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
