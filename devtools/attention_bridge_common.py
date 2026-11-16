"""Exact attention-bridge decomposition for caption-trained Qwen VLMs.

The helpers in this file run the real multimodal splice, routed visual experts,
cross-modal mask, and mixed M-RoPE, but stop at the Qwen backbone (no vocabulary
logits).  Forward hooks then reconstruct selected-query attention in fp32 from
the checkpoint's Q/K/V projections.  This makes the decomposition work with the
memory-efficient ``sdpa_xmodal`` implementation, which does not return weights.
"""

from __future__ import annotations

import contextlib
import math
from dataclasses import dataclass
from typing import Any

import torch
from torch import Tensor
from transformers.models.qwen3.modeling_qwen3 import apply_rotary_pos_emb, repeat_kv

from vlm.models.gen_rope import build_mixed_mrope_position_ids
from vlm.models.modeling_vlm import (
    plain_reader_pass,
    recursive_encode_eval_depth,
    recursive_encode_image_rows,
    recursive_encode_taps,
    self_distill_two_pass_embeds,
)


def tensor_rms(value: Tensor, dim: int = -1) -> Tensor:
    return value.float().square().mean(dim=dim).sqrt()


def text_route(module: Any, hidden_states: Tensor) -> Tensor:
    """Run only a routed sublayer's text branch, or an ordinary sublayer.

    Attention output projection is routed by the query row.  The bridge
    decomposition collapses image values into selected text-query messages, so
    calling a routed ``o_proj`` directly would incorrectly reuse its full
    sequence image mask (and is shape-invalid once the query axis is reduced).
    """
    text_forward = getattr(module, "_text_cls_forward", None)
    if text_forward is None:
        return module(hidden_states)
    output = text_forward(module, hidden_states)
    if bool(getattr(module, "_expert_gate", False)):
        output = torch.sigmoid(module.expert_gate_text(hidden_states)) * output
    return output


@dataclass
class PreparedBackboneBatch:
    inputs_embeds: Tensor
    attention_mask: Tensor
    labels: Tensor | None
    image_block_ids: Tensor
    image_position_ids: list[Tensor] | None

    @property
    def image_mask(self) -> Tensor:
        return self.image_block_ids >= 0

    @property
    def valid_mask(self) -> Tensor:
        return self.attention_mask.bool()


def prepare_backbone_batch(
    model: Any,
    input_ids: Tensor,
    attention_mask: Tensor,
    labels: Tensor | None,
    media: dict[str, Any],
) -> PreparedBackboneBatch:
    """Encode and splice one multimodal batch exactly as ``VLM.forward`` does."""
    image_position_ids = media.get("image_position_ids")
    if model.model.vision_model is None:
        image_features = model.encode_raw_patches(media["images"], image_position_ids)
    else:
        image_features, _ = model.encode_images(
            media["images"], media.get("pixel_attention_mask"), media.get("spatial_shapes")
        )
    (
        _,
        _,
        spliced_attention_mask,
        _,
        inputs_embeds,
        spliced_labels,
        image_block_ids,
        _,
        _,
    ) = model.prepare_inputs_labels_for_multimodal(
        input_ids,
        None,
        attention_mask,
        None,
        labels,
        image_features,
        None,
        with_image_block_ids=True,
    )
    if inputs_embeds is None or spliced_attention_mask is None or image_block_ids is None:
        raise RuntimeError("multimodal splice did not return embeds, attention mask, and image IDs")
    return PreparedBackboneBatch(
        inputs_embeds=inputs_embeds,
        attention_mask=spliced_attention_mask,
        labels=spliced_labels,
        image_block_ids=image_block_ids,
        image_position_ids=image_position_ids,
    )


def run_prepared_backbone(
    model: Any,
    batch: PreparedBackboneBatch,
    capture: AttentionBridgeCapture | None = None,
) -> Any:
    """Run the prepared batch with the checkpoint's real routing/mask/RoPE.

    A read cut armed on the model (devtools/read_cut.py, E1) removes text-query ->
    image-key edges over its layer set: in the single pass here, through E6's own
    installer, and in the two-pass path through the reading pass's intervention
    below, so the encoding pass stays committed. Unarmed, every line is the
    committed path.
    """
    xmodal_mode = str(getattr(model.config, "cross_modal_mask_mode", "none") or "none")
    read_cut = getattr(model, "_read_cut", None)
    two_pass = str(getattr(model.config, "self_distill_eval_path", "single")) == "two_pass"
    stack = contextlib.ExitStack()
    backbone_mask: Tensor = batch.attention_mask
    if read_cut is not None and not two_pass:
        backbone_mask = stack.enter_context(read_cut.single_pass(batch))
    elif xmodal_mode != "none":
        backbone_mask = model.install_xmodal_masks(
            batch.attention_mask,
            batch.image_block_ids,
            batch.labels,
            None,
        )

    mrope_positions = None
    if bool(
        getattr(model.config, "vision_distill_transplant", False)
        or getattr(model.config, "native_image_rope", False)
    ):
        if batch.image_position_ids is None:
            raise ValueError("integrated ARM C analysis requires image_position_ids")
        scalar = batch.attention_mask.long().cumsum(-1).sub(1).clamp_min(0)
        mrope_positions = build_mixed_mrope_position_ids(
            scalar, batch.image_block_ids, batch.image_position_ids
        )

    routed = batch.image_mask.unsqueeze(-1).to(batch.inputs_embeds.dtype)
    model._set_visual_mask(routed)
    has_reader = bool(
        getattr(model.config, "cross_modal_value_adapter", False)
        or getattr(model.config, "edge_read_adapter", False)
        or getattr(model.config, "separate_image_reader", False)
        or getattr(model.config, "visual_expert_role_separated_attention", False)
        or str(getattr(model.config, "source_routed_attention_mode", "none") or "none") != "none"
    )
    if has_reader:
        model._set_cross_modal_value_image_mask(routed, clear_cache=True)
    # Routed X-dist: the image-row router keeps or skips this batch's image rows.
    router = getattr(model.model, "image_depth_router", None)
    if router is not None:
        router.begin(batch.image_mask)
    if capture is not None:
        capture.begin(batch)
    # Arm L: keep pass 1's fuse-layer rows, the input of the next encoding iteration.
    # No hook is registered unless a looped encoder is installed.
    kept: dict[int, Tensor] = {}
    tap_handles = recursive_encode_taps(model, kept)
    try:
        try:
            outputs = model.model_forward_with_mrope(
                mrope_positions,
                inputs_embeds=batch.inputs_embeds,
                attention_mask=backbone_mask,
                use_cache=False,
                return_dict=True,
            )
        finally:
            for handle in tap_handles:
                handle.remove()
        if two_pass:
            # Self-distilled native model: read its weight-shared two-pass path.
            encoded = outputs.last_hidden_state
            if getattr(model.model, "recursive_encoder", None) is not None:
                # Arm L's encoding pass is a loop, so the rows the splice reads are the
                # last iteration's. This helper runs the two-pass readout itself instead
                # of going through the model's forward, so WITHOUT this the scorers built
                # on it would silently read the loop at depth one and every depth of the
                # elasticity sweep would score the same.
                encoded = recursive_encode_image_rows(
                    model,
                    mrope_positions=mrope_positions,
                    inputs_embeds=batch.inputs_embeds,
                    attention_mask=backbone_mask,
                    position_ids=None,
                    image_block_ids=batch.image_block_ids,
                    first_hidden=encoded,
                    kept=kept,
                    iterations=recursive_encode_eval_depth(model),
                )[0][-1]
            with plain_reader_pass(model, batch.image_block_ids):
                outputs = model.model(
                    inputs_embeds=self_distill_two_pass_embeds(
                        batch.inputs_embeds,
                        encoded,
                        batch.image_block_ids,
                        getattr(model.model, "self_distill_teacher", None),
                    ),
                    attention_mask=backbone_mask,
                    use_cache=False,
                    return_dict=True,
                )
        return outputs
    finally:
        stack.close()
        if router is not None:
            router.begin(None)
        model._set_visual_mask(None)
        if has_reader:
            model._set_cross_modal_value_image_mask(None, clear_cache=True)
        # install_xmodal_masks stashes per-layer masks that outlive this call.
        for layer in model.model.layers:
            layer.self_attn._xmodal_mask = None
            layer.self_attn._xmodal_blocked_image_keys = None


def padded_image_rows(state: Tensor, image_mask: Tensor) -> tuple[Tensor, Tensor]:
    """Gather image-token rows from a spliced VLM sequence with masked padding."""
    counts = image_mask.sum(1)
    if bool((counts == 0).any()):
        raise ValueError("every frozen-feature sample must contain image rows")
    batch, _, dimension = state.shape
    maximum = int(counts.max())
    valid = torch.arange(maximum, device=state.device)[None] < counts[:, None]
    if bool((counts == maximum).all()):
        return state[image_mask].reshape(batch, maximum, dimension), valid
    packed = state.new_zeros(batch, maximum, dimension)
    for row, count in enumerate(counts.tolist()):
        packed[row, :count] = state[row, image_mask[row]]
    return packed, valid


def load_direct_native_vlm(checkpoint: str, device: torch.device):
    """Load a native VLM that was trained directly rather than transplanted."""
    from vlm.data.dataset import tokenizer_multimodal_token
    from vlm.inference.eval import _data_args_from_config, load_model

    model, processor, _ = load_model(checkpoint, bf16=True, device=device)
    model = model.to(device).eval()
    data_args = _data_args_from_config(model.config)
    prompt_ids = tokenizer_multimodal_token(
        data_args.image_token,
        processor.tokenizer,
        data_args,
        return_tensors="pt",
    ).to(device)
    return model, prompt_ids


def direct_native_vlm_image_rows(model: Any, prompt_ids: Tensor, shared: dict[str, Tensor]):
    """Run the real direct-VLM route and return final-norm image rows only."""
    valid = shared["pixel_attention_mask"].bool()
    media = {
        "images": [row[mask] for row, mask in zip(shared["pixel_patches"], valid, strict=True)],
        "image_position_ids": [
            row[mask] for row, mask in zip(shared["image_position_ids"], valid, strict=True)
        ],
    }
    input_ids = prompt_ids.unsqueeze(0).expand(valid.shape[0], -1)
    prepared = prepare_backbone_batch(
        model,
        input_ids,
        torch.ones_like(input_ids),
        None,
        media,
    )
    output = run_prepared_backbone(model, prepared)
    return padded_image_rows(output.last_hidden_state, prepared.image_mask)


class AttentionBridgeCapture:
    """Reconstruct current Text-query attention and split its Image-V message.

    ``query_mode='caption'`` selects text positions whose next token is a
    supervised caption target (batch size one, used by the detailed recap).
    ``query_mode='last_text'`` selects one final valid text position per sample
    (used by the batched ImageNet bridge probe).
    """

    def __init__(
        self,
        model: Any,
        *,
        query_mode: str,
        keep_matrices_at: set[int] | None = None,
        collect_features: bool = False,
        feature_layers: set[int] | None = None,
    ) -> None:
        if query_mode not in {"caption", "last_text"}:
            raise ValueError(f"unknown query mode: {query_mode}")
        self.model = model
        self.query_mode = query_mode
        self.keep_matrices_at = keep_matrices_at or set()
        self.collect_features = collect_features
        self.feature_layers = feature_layers or set(range(1, len(model.model.layers) + 1))
        self.batch: PreparedBackboneBatch | None = None
        self.query_indices: Tensor | None = None
        self.layer_records: list[dict[str, Any] | None] = [None] * len(model.model.layers)
        self.features: dict[str, Tensor] = {}
        self.matrices: dict[int, Tensor] = {}
        self.image_outputs: dict[int, Tensor] = {}
        self.image_head_outputs: dict[int, Tensor] = {}
        # Per head and selected query, the reconstructed softmax mass on image keys.
        self.image_masses: dict[int, Tensor] = {}
        # Layers (0-based) whose native softmax gives a text query no image key: source-
        # separated attention, where text reads the image in a softmax of its own.
        self.text_only_layers: set[int] = set()
        self._pending_full_output: dict[int, tuple[Tensor, Tensor]] = {}
        self._handles = []
        for layer_index, layer in enumerate(model.model.layers):
            self._handles.append(
                layer.self_attn.register_forward_pre_hook(
                    self._attention_pre_hook(layer_index), with_kwargs=True
                )
            )
            self._handles.append(
                layer.self_attn.register_forward_hook(self._attention_post_hook(layer_index))
            )
            self._handles.append(layer.register_forward_hook(self._layer_post_hook(layer_index)))

    def close(self) -> None:
        for handle in self._handles:
            handle.remove()
        self._handles.clear()

    def begin(self, batch: PreparedBackboneBatch) -> None:
        self.batch = batch
        self.layer_records = [None] * len(self.model.model.layers)
        self.features = {}
        self.matrices = {}
        self.image_outputs = {}
        self.image_head_outputs = {}
        self.image_masses = {}
        self._pending_full_output = {}
        image = batch.image_mask
        valid = batch.valid_mask
        if self.query_mode == "last_text":
            positions = torch.arange(valid.shape[1], device=valid.device).expand_as(valid)
            candidates = valid & ~image
            if not bool(candidates.any(dim=1).all()):
                raise ValueError("every bridge-probe row needs a valid text query")
            self.query_indices = positions.masked_fill(~candidates, -1).amax(dim=1)
            return

        if valid.shape[0] != 1 or batch.labels is None:
            raise ValueError("caption-query analysis requires batch size one and labels")
        predicts_supervised = torch.zeros_like(valid)
        predicts_supervised[:, :-1] = batch.labels[:, 1:].ne(
            int(getattr(self.model.config, "ignore_index", -100))
        )
        candidates = valid & ~image & predicts_supervised
        indices = candidates[0].nonzero(as_tuple=True)[0]
        if indices.numel() == 0:
            raise ValueError("reference caption produced no text-side supervised queries")
        self.query_indices = indices

    def _selected_queries(self, value: Tensor) -> Tensor:
        if self.query_indices is None:
            raise RuntimeError("capture.begin must run before the backbone")
        if self.query_mode == "last_text":
            batch_index = torch.arange(value.shape[0], device=value.device)
            return value[batch_index, :, self.query_indices, :].unsqueeze(2)
        return value[:, :, self.query_indices, :]

    def _selected_hidden(self, value: Tensor) -> Tensor:
        if self.query_indices is None:
            raise RuntimeError("capture.begin must run before the backbone")
        if self.query_mode == "last_text":
            batch_index = torch.arange(value.shape[0], device=value.device)
            return value[batch_index, self.query_indices]
        return value[:, self.query_indices]

    def _actual_mask(self, module: Any, passed: Tensor | None, length: int) -> Tensor:
        override = getattr(module, "_xmodal_mask", None)
        if override is not None and override.shape[-2:] == (length, length):
            return override
        if passed is not None:
            return passed
        causal = torch.ones((length, length), dtype=torch.bool, device=module.q_proj.weight.device)
        return causal.tril().view(1, 1, length, length)

    def _gather_query_mask(self, mask: Tensor) -> Tensor:
        if self.query_indices is None:
            raise RuntimeError("capture.begin must run before the backbone")
        if self.query_mode == "last_text":
            batch_index = torch.arange(mask.shape[0], device=mask.device)
            return mask[batch_index, :, self.query_indices, :].unsqueeze(2)
        return mask[:, :, self.query_indices, :]

    def _attention_pre_hook(self, layer_index: int):
        def hook(module: Any, args: tuple[Any, ...], kwargs: dict[str, Any]) -> None:
            if self.collect_features and layer_index + 1 not in self.feature_layers:
                return
            if self.batch is None:
                raise RuntimeError("capture.begin must run before the backbone")
            hidden = kwargs.get("hidden_states", args[0] if args else None)
            if hidden is None:
                raise RuntimeError("attention hook did not receive hidden_states")
            position_embeddings = kwargs.get("position_embeddings")
            if position_embeddings is None:
                raise RuntimeError("attention hook did not receive RoPE embeddings")
            batch_size, length, _ = hidden.shape
            head_dim = int(module.head_dim)
            with torch.no_grad():
                q = module.q_norm(
                    module.q_proj(hidden).view(batch_size, length, -1, head_dim)
                ).transpose(1, 2)
                k = module.k_norm(
                    module.k_proj(hidden).view(batch_size, length, -1, head_dim)
                ).transpose(1, 2)
                v_kv = module.v_proj(hidden).view(batch_size, length, -1, head_dim).transpose(1, 2)
                q_pre_rope = q
                k_pre_rope = k
                q, k = apply_rotary_pos_emb(q, k, *position_embeddings)
                k_rep = repeat_kv(k, module.num_key_value_groups)
                k_pre_rope_rep = repeat_kv(k_pre_rope, module.num_key_value_groups)
                v = repeat_kv(v_kv, module.num_key_value_groups)
                q_selected = self._selected_queries(q)
                q_pre_rope_selected = self._selected_queries(q_pre_rope)
                logits = torch.matmul(q_selected.float(), k_rep.float().transpose(2, 3))
                logits.mul_(float(module.scaling))
                pre_rope_logits = torch.matmul(
                    q_pre_rope_selected.float(), k_pre_rope_rep.float().transpose(2, 3)
                )
                pre_rope_logits.mul_(float(module.scaling))

                mask = self._actual_mask(module, kwargs.get("attention_mask"), length)
                if mask.shape[0] == 1 and batch_size > 1:
                    mask = mask.expand(batch_size, -1, -1, -1)
                selected_mask = self._gather_query_mask(mask)
                if selected_mask.dtype == torch.bool:
                    allowed = selected_mask
                    masked_logits = logits.masked_fill(~allowed, float("-inf"))
                else:
                    selected_mask = selected_mask.float()
                    allowed = selected_mask > -1.0e4
                    masked_logits = logits + selected_mask
                if layer_index in self.text_only_layers:
                    # The native softmax of these layers sees text keys only; every
                    # later use of the mask reads this boolean one.
                    allowed = allowed & ~self.batch.image_mask[:, None, None, :]
                    selected_mask = allowed
                    masked_logits = logits.masked_fill(~allowed, float("-inf"))
                allowed_expanded = allowed.expand_as(logits)
                weights = torch.softmax(masked_logits, dim=-1, dtype=torch.float32)

                image = self.batch.image_mask[:, None, None, :]
                image_weights = weights * image
                image_mass = image_weights.sum(dim=-1)
                self.image_masses[layer_index] = image_mass.detach()
                image_heads = torch.matmul(image_weights, v.float())
                self.image_head_outputs[layer_index] = (
                    image_heads.transpose(1, 2)
                    .reshape(batch_size, -1, module.config.num_attention_heads * head_dim)
                    .detach()
                )
                full_heads = torch.matmul(weights, v.float())
                value_mean_heads = []
                for batch_index in range(batch_size):
                    value_mean_heads.append(
                        v[batch_index, :, self.batch.image_mask[batch_index]].float().mean(dim=1)
                    )
                value_mean_heads_t = torch.stack(value_mean_heads)

                image_output = text_route(
                    module.o_proj,
                    image_heads.transpose(1, 2)
                    .reshape(batch_size, -1, module.config.num_attention_heads * head_dim)
                    .to(hidden.dtype),
                ).float()
                full_output = text_route(
                    module.o_proj,
                    full_heads.transpose(1, 2)
                    .reshape(batch_size, -1, module.config.num_attention_heads * head_dim)
                    .to(hidden.dtype),
                ).float()
                value_available = text_route(
                    module.o_proj,
                    value_mean_heads_t.reshape(batch_size, -1).to(hidden.dtype),
                ).float()
                selected_hidden = self._selected_hidden(hidden).float()

                if self.collect_features:
                    if self.query_mode != "last_text":
                        raise ValueError("batched bridge features require last_text query mode")
                    self.features[f"attention_image_mass_{layer_index + 1:02d}"] = (
                        image_mass[:, :, 0].mean(dim=1).detach()
                    )
                    value_tokens = text_route(
                        module.o_proj,
                        v.transpose(1, 2)
                        .reshape(batch_size, length, module.config.num_attention_heads * head_dim)
                        .to(hidden.dtype),
                    ).float()
                    self.features[f"value_tokens_{layer_index + 1:02d}"] = value_tokens.detach()
                    self.features[f"value_available_{layer_index + 1:02d}"] = (
                        value_available.detach()
                    )
                    self.features[f"image_message_{layer_index + 1:02d}"] = image_output[
                        :, 0
                    ].detach()

                if self.query_mode == "caption":
                    if batch_size != 1:
                        raise ValueError("detailed caption records require batch size one")
                    image_key = self.batch.image_mask[0]
                    text_key = self.batch.valid_mask[0] & ~image_key
                    ti_logits = logits[0, :, :, image_key]
                    pre_ti_logits = pre_rope_logits[0, :, :, image_key]
                    tt_allowed = allowed_expanded[0, :, :, text_key]
                    tt_logits = logits[0, :, :, text_key][tt_allowed]
                    pre_tt_logits = pre_rope_logits[0, :, :, text_key][tt_allowed]
                    if selected_mask.dtype == torch.bool:
                        pre_rope_masked_logits = pre_rope_logits.masked_fill(
                            ~allowed_expanded, float("-inf")
                        )
                    else:
                        pre_rope_masked_logits = pre_rope_logits + selected_mask
                    pre_rope_weights = torch.softmax(
                        pre_rope_masked_logits, dim=-1, dtype=torch.float32
                    )
                    pre_rope_image_mass = (pre_rope_weights * image).sum(dim=-1)

                    k_image_rms_by_head = tensor_rms(k_rep[0, :, image_key], dim=-1).mean(dim=-1)
                    k_text_rms_by_head = tensor_rms(k_rep[0, :, text_key], dim=-1).mean(dim=-1)
                    k_scale = k_text_rms_by_head / k_image_rms_by_head.clamp_min(1.0e-8)
                    k_matched_logits = logits.clone()
                    k_matched_logits[..., image_key] *= k_scale[None, :, None, None]
                    if selected_mask.dtype == torch.bool:
                        k_matched_logits.masked_fill_(~allowed_expanded, float("-inf"))
                    else:
                        k_matched_logits.add_(selected_mask)
                    k_matched_weights = torch.softmax(k_matched_logits, dim=-1, dtype=torch.float32)
                    k_matched_image_mass = (k_matched_weights * image).sum(dim=-1)

                    v_image_rms_by_head = tensor_rms(v[0, :, image_key], dim=-1).mean(dim=-1)
                    v_text_rms_by_head = tensor_rms(v[0, :, text_key], dim=-1).mean(dim=-1)
                    v_scale = v_text_rms_by_head / v_image_rms_by_head.clamp_min(1.0e-8)
                    v_matched_heads = image_heads[0] * v_scale[:, None, None]
                    v_matched_output = text_route(
                        module.o_proj,
                        v_matched_heads.transpose(0, 1)
                        .reshape(-1, module.config.num_attention_heads * head_dim)
                        .to(hidden.dtype),
                    ).float()
                    entropy = -(weights.clamp_min(1.0e-12).log() * weights).sum(dim=-1)
                    allowed_count = allowed_expanded.sum(dim=-1).clamp_min(2)
                    uniform_image_mass = (allowed_expanded & image).sum(
                        dim=-1
                    ) / allowed_count.float()
                    normalized_entropy = entropy / allowed_count.float().log()
                    # Exact per-query/head competition between image memory and
                    # autoregressive text memory. Its sigmoid reconstructs the
                    # image attention mass, while unlike pooled QK moments it
                    # preserves query-specific offsets before the softmax.
                    text = text_key[None, None, None, :]
                    image_logsumexp = masked_logits.masked_fill(
                        ~(allowed_expanded & image), float("-inf")
                    ).logsumexp(dim=-1)
                    text_logsumexp = masked_logits.masked_fill(
                        ~(allowed_expanded & text), float("-inf")
                    ).logsumexp(dim=-1)
                    modality_margin = image_logsumexp - text_logsumexp
                    img_rms = tensor_rms(image_output[0])
                    full_rms = tensor_rms(full_output[0])
                    residual_rms = tensor_rms(selected_hidden[0])
                    image_mass_by_query = image_mass[0].mean(dim=0)
                    modality_margin_by_query = modality_margin[0].mean(dim=0)
                    image_over_residual_by_query = img_rms / residual_rms.clamp_min(1.0e-8)
                    first_query_window = min(8, image_mass_by_query.numel())
                    cosine = torch.nn.functional.cosine_similarity(
                        image_output[0], full_output[0], dim=-1
                    )
                    record: dict[str, Any] = {
                        "q_text_rms": float(tensor_rms(q_selected[0], dim=-1).mean()),
                        "q_text_rms_by_head": tensor_rms(q_selected[0], dim=-1)
                        .mean(dim=-1)
                        .cpu()
                        .tolist(),
                        "k_image_rms": float(tensor_rms(k_rep[0, :, image_key], dim=-1).mean()),
                        "k_image_rms_by_head": tensor_rms(k_rep[0, :, image_key], dim=-1)
                        .mean(dim=-1)
                        .cpu()
                        .tolist(),
                        "k_text_rms": float(tensor_rms(k_rep[0, :, text_key], dim=-1).mean()),
                        "k_text_rms_by_head": tensor_rms(k_rep[0, :, text_key], dim=-1)
                        .mean(dim=-1)
                        .cpu()
                        .tolist(),
                        "v_image_rms": float(tensor_rms(v[0, :, image_key], dim=-1).mean()),
                        "v_image_rms_by_head": tensor_rms(v[0, :, image_key], dim=-1)
                        .mean(dim=-1)
                        .cpu()
                        .tolist(),
                        "v_text_rms": float(tensor_rms(v[0, :, text_key], dim=-1).mean()),
                        "v_text_rms_by_head": tensor_rms(v[0, :, text_key], dim=-1)
                        .mean(dim=-1)
                        .cpu()
                        .tolist(),
                        "qk_pre_rope_text_image_mean": float(pre_ti_logits.mean()),
                        "qk_pre_rope_text_text_allowed_mean": float(pre_tt_logits.mean()),
                        "qk_text_image_mean": float(ti_logits.mean()),
                        "qk_text_image_mean_by_head": ti_logits.mean(dim=(1, 2)).cpu().tolist(),
                        "qk_text_image_std": float(ti_logits.std(unbiased=False)),
                        "qk_text_image_p95": float(torch.quantile(ti_logits.flatten(), 0.95)),
                        "qk_text_text_allowed_mean": float(tt_logits.mean()),
                        "qk_text_text_allowed_std": float(tt_logits.std(unbiased=False)),
                        "attention_image_mass": float(image_mass.mean()),
                        "attention_image_mass_first_text_query": float(image_mass_by_query[0]),
                        "attention_image_mass_first_8_text_queries": float(
                            image_mass_by_query[:first_query_window].mean()
                        ),
                        "attention_image_mass_last_8_text_queries": float(
                            image_mass_by_query[-first_query_window:].mean()
                        ),
                        "attention_image_mass_p95_text_query": float(
                            torch.quantile(image_mass_by_query, 0.95)
                        ),
                        "attention_modality_margin": float(modality_margin.mean()),
                        "attention_modality_margin_first_text_query": float(
                            modality_margin_by_query[0]
                        ),
                        "attention_modality_margin_first_8_text_queries": float(
                            modality_margin_by_query[:first_query_window].mean()
                        ),
                        "attention_modality_margin_last_8_text_queries": float(
                            modality_margin_by_query[-first_query_window:].mean()
                        ),
                        "attention_modality_margin_by_head": modality_margin[0]
                        .mean(dim=-1)
                        .cpu()
                        .tolist(),
                        "attention_image_mass_pre_rope": float(pre_rope_image_mass.mean()),
                        "attention_image_mass_k_rms_matched": float(k_matched_image_mass.mean()),
                        "attention_image_uniform_mass": float(uniform_image_mass.mean()),
                        "attention_image_mass_over_uniform": float(
                            (image_mass / uniform_image_mass.clamp_min(1.0e-8)).mean()
                        ),
                        "attention_image_mass_by_head": image_mass[0].mean(dim=-1).cpu().tolist(),
                        "attention_image_max_weight": float(
                            image_weights[0, :, :, image_key].amax(dim=-1).mean()
                        ),
                        "attention_normalized_entropy": float(normalized_entropy.mean()),
                        "image_head_message_rms_by_head": tensor_rms(image_heads[0], dim=-1)
                        .mean(dim=-1)
                        .cpu()
                        .tolist(),
                        "image_output_rms": float(img_rms.mean()),
                        "full_attention_output_rms": float(full_rms.mean()),
                        "residual_input_rms": float(residual_rms.mean()),
                        "image_output_over_residual": float(image_over_residual_by_query.mean()),
                        "image_output_over_residual_first_text_query": float(
                            image_over_residual_by_query[0]
                        ),
                        "image_output_over_residual_first_8_text_queries": float(
                            image_over_residual_by_query[:first_query_window].mean()
                        ),
                        "image_output_over_residual_v_rms_matched": float(
                            (tensor_rms(v_matched_output) / residual_rms.clamp_min(1.0e-8)).mean()
                        ),
                        "full_output_over_residual": float(
                            (full_rms / residual_rms.clamp_min(1.0e-8)).mean()
                        ),
                        "image_output_cosine_full": float(cosine.mean()),
                        "value_available_rms": float(tensor_rms(value_available[0]).mean()),
                        "num_caption_queries": int(q_selected.shape[2]),
                        "num_image_keys": int(image_key.sum()),
                    }
                    if layer_index in self.text_only_layers:
                        # No image key competes in this softmax, so the image mass, its
                        # uniform share and the image message are 0 by construction, and
                        # the image-versus-text margin (minus infinity) is undefined.
                        record = {
                            key: value
                            for key, value in record.items()
                            if not key.startswith("attention_modality_margin")
                        }
                        record["text_softmax_reads_image"] = False
                    self.layer_records[layer_index] = record
                    if layer_index + 1 in self.keep_matrices_at:
                        self.matrices[layer_index + 1] = weights[0].mean(dim=0).cpu()

                self.image_outputs[layer_index] = image_output.detach()
                self._pending_full_output[layer_index] = (
                    full_output.detach(),
                    self.query_indices.detach().clone(),
                )

        return hook

    def _attention_post_hook(self, layer_index: int):
        def hook(_module: Any, _args: tuple[Any, ...], output: Any) -> None:
            if layer_index not in self._pending_full_output:
                return
            actual = output[0] if isinstance(output, tuple) else output
            reconstructed, _ = self._pending_full_output[layer_index]
            selected = self._selected_hidden(actual).float()
            if self.query_mode == "last_text":
                selected = selected[:, None, :]
            error = (selected - reconstructed).abs()
            if self.layer_records[layer_index] is not None:
                self.layer_records[layer_index]["reconstruction_max_abs_error"] = float(error.max())
                denom = selected.abs().mean().clamp_min(1.0e-8)
                self.layer_records[layer_index]["reconstruction_relative_mae"] = float(
                    error.mean() / denom
                )

        return hook

    def _layer_post_hook(self, layer_index: int):
        def hook(_module: Any, _args: tuple[Any, ...], output: Any) -> None:
            if not self.collect_features or layer_index + 1 not in self.feature_layers:
                return
            hidden = output[0] if isinstance(output, tuple) else output
            selected = self._selected_hidden(hidden)
            if self.query_mode != "last_text" or selected.ndim != 2:
                raise ValueError("post-layer bridge features require one text query per sample")
            self.features[f"text_hidden_{layer_index + 1:02d}"] = selected.detach().float()

        return hook


def layer_weight_scales(model: Any) -> list[dict[str, float]]:
    rows = []
    for layer_index, layer in enumerate(model.model.layers, start=1):
        attn = layer.self_attn
        rows.append(
            {
                "layer": layer_index,
                "q_weight_rms": float(tensor_rms(attn.q_proj.weight).mean()),
                "k_weight_rms": float(tensor_rms(attn.k_proj.weight).mean()),
                "v_weight_rms": float(tensor_rms(attn.v_proj.weight).mean()),
                "o_weight_rms": float(tensor_rms(attn.o_proj.weight).mean()),
                "attention_scaling": float(attn.scaling),
            }
        )
    return rows


def finite_mean(values: list[float]) -> float:
    finite = [value for value in values if math.isfinite(value)]
    return sum(finite) / len(finite) if finite else float("nan")
