#!/usr/bin/env python3
"""Locate when native VLM decoders causally fuse image evidence into text.

The experiment uses the 300-item/150-pair MMVP benchmark.  For selected decoder
layers it removes only text-query -> image-key/value attention edges.  All other
attention edges, residual paths, FFNs, visual branches, and the checkpoint's
native token ordering are preserved.

Two complementary sweeps are recorded for every decoder boundary d:

* prefix(d): block layers [0, d), then restore normal attention.
* suffix(d): preserve layers [0, d), then block layers [d, L).

The primary signal is the gold A/B logit margin with the correct image minus the
same margin with the opposite member of the MMVP pair used as a donor image.
This paired-image subtraction removes text-only option preference.  Raw
forced-choice accuracy and MMVP pair accuracy are retained as secondary metrics.

This is a causal forced-choice diagnostic using the exact lmms-eval v0.7.2 MMVP
prompt, not an unqualified reproduction of lmms-eval's free-generation score.
"""

from __future__ import annotations

import argparse
import copy
import csv
import hashlib
import json
import math
import re
import sys
import time
from collections.abc import Callable, Sequence
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

import torch
from PIL import Image
from torchvision.transforms import InterpolationMode, v2

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import imagenet_native_attentive_probe as native_probe  # noqa: E402

LMMS_EVAL_VERSION = "0.7.2"
LMMS_EVAL_COMMIT = "cb45ac4d4a667ea5ef89c7a148bff69b3489b981"
LMMS_EVAL_TEMPLATE_SHA256 = "71355eda000a24f2e2f3fd7aaea256b8d09c7489881d530cfa1236720535dfda"
LMMS_EVAL_UTILS_SHA256 = "40c7f7b616cbbb00380e48088f06359e24fcdcb158fee6d6edcc0d906606c533"
MMVP_DATASET_REVISION = "09a45a5d2dcbf69a1e4c16100462bdbc16c48327"
MMVP_POST_PROMPT = "\nAnswer with the option's letter from the given choices directly."
PRIMARY_REGIMES = ("prefix", "suffix")
STRICT_TAGS, _BOUNDARY_TAGS = native_probe.strict_and_boundary_tags()
EVAL_TAGS = (*STRICT_TAGS, "llava15_7", "qwen25vl_7")


@dataclass
class PreparedBatch:
    image_mask: torch.Tensor
    attention_mask: torch.Tensor
    run: Callable[[str, int], tuple[torch.Tensor, MaskAudit]]
    candidate_ids: tuple[int, int]
    sequence_length: int
    image_tokens: int
    candidate_shared_prefix_ids: tuple[int, ...] = ()


@dataclass
class MaskAudit:
    active_layers: list[int] = field(default_factory=list)
    changed_edges: dict[int, int] = field(default_factory=dict)
    mask_kinds: dict[int, str] = field(default_factory=dict)

    def merge(self, other: MaskAudit) -> None:
        self.active_layers.extend(other.active_layers)
        self.changed_edges.update(other.changed_edges)
        self.mask_kinds.update(other.mask_kinds)


def parse_options(options: str) -> list[str]:
    """Exact option parser used by lmms-eval v0.7.2's MMVP utility."""
    pattern = r"\([a-z]\)\s*([^(]+?)(?=\s*\([a-z]\)|$)"
    return [match.strip() for match in re.findall(pattern, options, re.IGNORECASE)]


def mmvp_prompt(row: dict[str, Any]) -> str:
    options = parse_options(str(row["Options"]))
    if len(options) != 2:
        raise ValueError(f"MMVP row {row['Index']} has {len(options)} options")
    choices = "\n".join(f"{chr(65 + index)}. {value}" for index, value in enumerate(options))
    return f"{row['Question']}\n{choices}{MMVP_POST_PROMPT}"


def mmvp_target(row: dict[str, Any]) -> str:
    answer = str(row["Correct Answer"]).strip().lower()
    if answer in {"(a)", "a"}:
        return "A"
    if answer in {"(b)", "b"}:
        return "B"
    raise ValueError(f"MMVP row {row['Index']} has unsupported answer {answer!r}")


def validate_mmvp_pairs(rows: Sequence[dict[str, Any]]) -> None:
    if len(rows) % 2:
        raise ValueError("MMVP needs a whole number of consecutive pairs")
    for offset in range(0, len(rows), 2):
        left, right = rows[offset : offset + 2]
        expected = (offset + 1, offset + 2)
        actual = (int(left["Index"]), int(right["Index"]))
        if actual != expected:
            raise ValueError(f"MMVP pair {offset // 2} indices {actual}, expected {expected}")
        if left["Question"] != right["Question"] or left["Options"] != right["Options"]:
            raise ValueError(f"MMVP pair {offset // 2} does not share one question/options tuple")
        if {mmvp_target(left), mmvp_target(right)} != {"A", "B"}:
            raise ValueError(f"MMVP pair {offset // 2} does not have opposite A/B targets")


def layer_is_active(regime: str, depth: int, layer: int, num_layers: int) -> bool:
    if not 0 <= depth <= num_layers:
        raise ValueError(f"depth {depth} is outside [0, {num_layers}]")
    if regime == "prefix":
        return layer < depth
    if regime == "suffix":
        return layer >= depth
    if regime == "intact":
        return False
    raise ValueError(regime)


def remove_text_to_image_edges(
    attention_mask: torch.Tensor,
    image_mask: torch.Tensor,
    valid_mask: torch.Tensor,
) -> tuple[torch.Tensor, int, str]:
    """Remove q_text -> k_image edges without changing any other mask cell."""
    if attention_mask.ndim != 4 or attention_mask.shape[1] != 1:
        raise ValueError(f"expected a (B,1,Q,K) mask, got {tuple(attention_mask.shape)}")
    batch, _, queries, keys = attention_mask.shape
    if image_mask.shape != valid_mask.shape or image_mask.ndim != 2:
        raise ValueError("image/valid token masks must be aligned 2D tensors")
    if image_mask.shape[0] != batch:
        if batch == 1:
            attention_mask = attention_mask.expand(image_mask.shape[0], -1, -1, -1)
            batch = image_mask.shape[0]
        else:
            raise ValueError("attention and token-mask batch sizes disagree")
    if image_mask.shape[1] != queries or queries != keys:
        raise ValueError(
            f"attention/token lengths disagree: {tuple(attention_mask.shape)} vs {tuple(image_mask.shape)}"
        )
    text_queries = valid_mask.bool() & ~image_mask.bool()
    image_keys = valid_mask.bool() & image_mask.bool()
    targeted = text_queries[:, None, :, None] & image_keys[:, None, None, :]
    output = attention_mask.clone()
    if output.dtype == torch.bool:
        before = output.clone()
        output &= ~targeted
        changed = before ^ output
        kind = "bool_true_is_allowed"
    elif output.is_floating_point():
        before = output.clone()
        # Additive masks represent blocked edges with either -inf or the dtype's
        # finite floor.  Preserve those cells byte-for-byte and alter only edges
        # that were actually allowed by the native geometry.
        previously_allowed = output > torch.finfo(output.dtype).min / 2
        output.masked_fill_(targeted & previously_allowed, float("-inf"))
        changed = output.ne(before)
        kind = "additive_float"
    else:
        raise TypeError(f"unsupported attention-mask dtype {output.dtype}")
    if torch.any(changed & ~targeted):
        raise RuntimeError("cross-modal intervention changed an untargeted attention edge")
    count = int(changed.sum().item())
    if count == 0:
        raise RuntimeError("active cross-modal intervention removed zero previously allowed edges")
    return output, count, kind


class LayerMaskController:
    """Temporarily replace each active decoder layer's prepared 4D mask."""

    def __init__(
        self,
        layers: Sequence[torch.nn.Module],
        image_mask: torch.Tensor,
        valid_mask: torch.Tensor,
        regime: str,
        depth: int,
    ):
        self.layers = layers
        self.image_mask = image_mask.bool()
        self.valid_mask = valid_mask.bool()
        self.regime = regime
        self.depth = depth
        self.audit = MaskAudit()
        self.handles = []

    def __enter__(self) -> LayerMaskController:
        for layer_index, layer in enumerate(self.layers):
            if not layer_is_active(self.regime, self.depth, layer_index, len(self.layers)):
                continue

            def intervene(_module, args, kwargs, index=layer_index):
                original = kwargs.get("attention_mask")
                if original is None:
                    raise RuntimeError(
                        f"active decoder layer {index} received no explicit attention mask"
                    )
                modified, count, kind = remove_text_to_image_edges(
                    original, self.image_mask, self.valid_mask
                )
                kwargs["attention_mask"] = modified
                self.audit.active_layers.append(index)
                self.audit.changed_edges[index] = count
                self.audit.mask_kinds[index] = kind
                return args, kwargs

            self.handles.append(layer.register_forward_pre_hook(intervene, with_kwargs=True))
        return self

    def __exit__(self, exc_type, exc_value, traceback) -> None:
        for handle in self.handles:
            handle.remove()
        self.handles.clear()
        if exc_type is None:
            expected = [
                layer
                for layer in range(len(self.layers))
                if layer_is_active(self.regime, self.depth, layer, len(self.layers))
            ]
            if self.audit.active_layers != expected:
                raise RuntimeError(
                    f"intervention reached layers {self.audit.active_layers}, expected {expected}"
                )


def candidate_token_ids(tokenizer) -> tuple[int, int]:
    values = []
    for candidate in ("A", "B"):
        ids = tokenizer.encode(candidate, add_special_tokens=False)
        if len(ids) != 1:
            raise RuntimeError(f"candidate {candidate!r} tokenizes to {ids}, not one token")
        values.append(int(ids[0]))
    if values[0] == values[1]:
        raise RuntimeError("A and B map to the same token")
    return values[0], values[1]


def candidate_token_plan(tokenizer) -> tuple[tuple[int, int], tuple[int, ...]]:
    """Return comparable A/B terminal ids and any shared generated-token prefix."""
    direct = [tokenizer.encode(candidate, add_special_tokens=False) for candidate in ("A", "B")]
    if all(len(ids) == 1 for ids in direct):
        return (int(direct[0][0]), int(direct[1][0])), ()
    spaced = [tokenizer.encode(candidate, add_special_tokens=False) for candidate in (" A", " B")]
    shared = 0
    for left, right in zip(*spaced, strict=True):
        if left != right:
            break
        shared += 1
    suffixes = [ids[shared:] for ids in spaced]
    if shared == 0 or any(len(suffix) != 1 for suffix in suffixes):
        raise RuntimeError(f"cannot construct comparable A/B token plan from {direct} or {spaced}")
    candidate_ids = (int(suffixes[0][0]), int(suffixes[1][0]))
    if candidate_ids[0] == candidate_ids[1]:
        raise RuntimeError("A and B map to the same terminal token")
    return candidate_ids, tuple(int(value) for value in spaced[0][:shared])


def _last_candidate_logits(
    hidden: torch.Tensor,
    head: torch.nn.Module,
    candidate_ids: tuple[int, int],
    *,
    softcap: float | None = None,
) -> torch.Tensor:
    logits = head(hidden[:, -1:, :])[:, -1, list(candidate_ids)].float()
    if softcap is not None:
        logits = torch.tanh(logits / softcap) * softcap
    return logits


def _normalize_images(images: Sequence[Image.Image], size: int) -> torch.Tensor:
    transform = v2.Compose(
        [
            v2.Resize((size, size), interpolation=InterpolationMode.BICUBIC),
            v2.ToImage(),
            v2.ToDtype(torch.float32, scale=True),
            v2.Normalize(mean=(0.485, 0.456, 0.406), std=(0.229, 0.224, 0.225)),
        ]
    )
    return torch.stack([transform(image.convert("RGB")) for image in images])


def _expanded_prompt(model, text: str, image_tokens: int) -> str:
    template = copy.deepcopy(model.conv_template)
    template.system_message = model.system_message
    template.append_message(template.roles[0], f"<image>\n{text}")
    template.append_message(template.roles[1], None)
    return template.get_prompt().replace(
        "<image>", "<img>" + "<IMG_CONTEXT>" * image_tokens + "</img>", 1
    )


class FusionRunner:
    """Model-specific multimodal prefill preparation plus one shared mask intervention."""

    def __init__(self, tag: str, device: torch.device):
        if tag not in EVAL_TAGS:
            raise ValueError(f"{tag!r} is not one of the supported tags {EVAL_TAGS}")
        self.tag = tag
        self.device = device
        self.backbone = native_probe.NativeTokenBackbone(native_probe.MODEL_SPECS[tag], device)
        self.impl = self.backbone.impl
        self.model = self.backbone.model
        self.num_layers = self.backbone.num_layers
        for parameter in self.model.parameters():
            parameter.requires_grad_(False)

    def prepare(self, images: Sequence[Image.Image], prompt: str) -> PreparedBatch:
        if len(images) != 2:
            raise ValueError("MMVP preparation expects exactly one two-image pair")
        adapter = self.backbone.spec.adapter
        if adapter.startswith("neo"):
            return self._prepare_neo(images, prompt)
        if adapter == "mono":
            return self._prepare_mono(images, prompt)
        if adapter == "sail":
            return self._prepare_sail(images, prompt)
        if adapter == "gemma":
            return self._prepare_gemma(images, prompt)
        if adapter == "eve2":
            return self._prepare_eve2(images, prompt)
        if adapter == "fuyu":
            return self._prepare_fuyu(images, prompt)
        if adapter in {"llava", "qwen25vl"}:
            return self._prepare_modular(images, prompt)
        raise ValueError(adapter)

    def _prepare_modular(self, images, prompt):
        # Left padding preserves the final answer-query position for paired
        # images with different Qwen visual-token counts. The processor still
        # owns image geometry, token insertion, native chat syntax and MRoPE.
        self.impl.processor.tokenizer.padding_side = "left"
        self.impl.prompt = self.impl.processor.apply_chat_template(
            [
                {
                    "role": "user",
                    "content": [
                        {"type": "image"},
                        {"type": "text", "text": prompt},
                    ],
                }
            ],
            add_generation_prompt=True,
        )
        encoded, image_mask = self.impl.prepare(images)
        language = self.model.model.language_model
        for layer in language.layers:
            layer.self_attn.config._attn_implementation = "eager"

        def forward_hidden():
            return self.model.model(**encoded, use_cache=False, return_dict=True).last_hidden_state

        return self._prepared(
            image_mask=image_mask,
            attention_mask=encoded["attention_mask"],
            tokenizer=self.impl.processor.tokenizer,
            layers=language.layers,
            forward_hidden=forward_hidden,
            head=self.model.lm_head,
        )

    def _prepared(
        self,
        *,
        image_mask: torch.Tensor,
        attention_mask: torch.Tensor,
        tokenizer,
        layers: Sequence[torch.nn.Module],
        forward_hidden: Callable[[], torch.Tensor],
        head: torch.nn.Module,
        softcap: float | None = None,
    ) -> PreparedBatch:
        valid = (
            attention_mask.bool()
            if attention_mask.ndim == 2
            else attention_mask[:, 0].any(dim=-2).bool()
        )
        if valid.shape != image_mask.shape:
            raise RuntimeError(
                f"prepared valid/image masks disagree: {tuple(valid.shape)} vs {tuple(image_mask.shape)}"
            )
        ids = candidate_token_ids(tokenizer)

        def run(regime: str, depth: int) -> tuple[torch.Tensor, MaskAudit]:
            with LayerMaskController(layers, image_mask, valid, regime, depth) as controller:
                hidden = forward_hidden()
            logits = _last_candidate_logits(hidden, head, ids, softcap=softcap)
            if logits.shape != (2, 2):
                raise RuntimeError(f"candidate logits have unexpected shape {tuple(logits.shape)}")
            return logits, controller.audit

        return PreparedBatch(
            image_mask=image_mask,
            attention_mask=attention_mask,
            run=run,
            candidate_ids=ids,
            sequence_length=int(image_mask.shape[1]),
            image_tokens=int(image_mask[0].sum().item()),
        )

    def _prepare_neo(self, images, prompt):
        impl = self.impl
        pixels = _normalize_images(images, 256)
        patches = (
            pixels.reshape(2, 3, 16, 16, 16, 16)
            .permute(0, 2, 4, 1, 3, 5)
            .reshape(-1, 768)
            .to(self.device, dtype=torch.bfloat16)
        )
        grid_hw = torch.tensor([[16, 16]] * 2, device=self.device)
        query = _expanded_prompt(self.model, prompt, 64)
        encoded = impl.tokenizer([query] * 2, padding=True, return_tensors="pt").to(self.device)
        input_ids = encoded["input_ids"]
        image_mask = input_ids.eq(self.model.img_context_token_id)
        if not torch.all(image_mask.sum(1) == 64):
            raise RuntimeError(f"{self.tag}: NEO image-token counts {image_mask.sum(1).tolist()}")
        visual = self.model.extract_feature(patches, grid_hw=grid_hw).reshape(2, 64, -1)
        initial = self.model.language_model.get_input_embeddings()(input_ids).clone()
        initial[image_mask] = visual.reshape(-1, visual.shape[-1]).to(initial.dtype)
        indexes = self.model.get_thw_indexes(input_ids[0], grid_hw[:1])
        base_mask = impl._mask(indexes).to(initial.dtype).expand(2, -1, -1, -1).clone()
        layers = self.model.language_model.model.layers
        ids = candidate_token_ids(impl.tokenizer)
        valid = torch.ones_like(image_mask)

        def run(regime: str, depth: int) -> tuple[torch.Tensor, MaskAudit]:
            state = initial
            audit = MaskAudit()
            for layer_index, layer in enumerate(layers):
                mask = base_mask
                if layer_is_active(regime, depth, layer_index, self.num_layers):
                    mask, count, kind = remove_text_to_image_edges(mask, image_mask, valid)
                    audit.active_layers.append(layer_index)
                    audit.changed_edges[layer_index] = count
                    audit.mask_kinds[layer_index] = kind
                state = layer(
                    state,
                    indexes=indexes,
                    attention_mask=mask,
                    past_key_values=None,
                    use_cache=False,
                )
                if isinstance(state, tuple):
                    state = state[0]
            state = self.model.language_model.model.norm(state)
            return _last_candidate_logits(state, self.model.language_model.lm_head, ids), audit

        return PreparedBatch(
            image_mask=image_mask,
            attention_mask=base_mask,
            run=run,
            candidate_ids=ids,
            sequence_length=int(image_mask.shape[1]),
            image_tokens=64,
        )

    def _prepare_mono(self, images, prompt):
        impl = self.impl
        pixels = _normalize_images(images, 448).to(self.device, dtype=torch.bfloat16)
        query = _expanded_prompt(self.model, prompt, int(self.model.num_image_token))
        encoded = impl.tokenizer([query] * 2, padding=True, return_tensors="pt").to(self.device)
        input_ids = encoded["input_ids"]
        image_mask = input_ids.eq(self.model.img_context_token_id)
        visual = self.model.extract_feature(pixels)
        initial = self.model.language_model.get_input_embeddings()(input_ids).clone()
        initial[image_mask] = visual.reshape(-1, visual.shape[-1]).to(initial.dtype)
        visual_mask = image_mask[..., None].to(initial.dtype)
        language = self.model.language_model

        def forward_hidden():
            return language.model(
                inputs_embeds=initial,
                attention_mask=encoded["attention_mask"],
                visual_token_mask=visual_mask,
                use_cache=False,
                return_dict=True,
            ).last_hidden_state

        return self._prepared(
            image_mask=image_mask,
            attention_mask=encoded["attention_mask"],
            tokenizer=impl.tokenizer,
            layers=language.model.layers,
            forward_hidden=forward_hidden,
            head=language.output,
        )

    def _prepare_sail(self, images, prompt):
        impl = self.impl
        pixels = _normalize_images(images, 224)
        patches = (
            pixels.reshape(2, 3, impl.grid, impl.patch_size, impl.grid, impl.patch_size)
            .permute(0, 2, 4, 1, 3, 5)
            .reshape(2 * impl.patch_count, -1)
            .to(self.device, dtype=torch.bfloat16)
        )
        image_tokens = (
            impl.tokenizer.vis_beg_tok
            + impl.tokenizer.vis_patch_tok * impl.patch_count
            + impl.tokenizer.vis_end_tok
        )
        query = image_tokens + impl.tokenizer.bos_token + f"[INST] {prompt} [/INST]"
        encoded = impl.tokenizer(
            [query] * 2, add_special_tokens=False, padding=True, return_tensors="pt"
        ).to(self.device)
        input_ids = encoded["input_ids"]
        image_mask = input_ids.eq(impl.tokenizer.vis_patch_tok_id)
        vision_indices = torch.full_like(input_ids, -1)
        for row in range(2):
            vision_indices[row, image_mask[row]] = (
                torch.arange(impl.patch_count, device=self.device) + row * impl.patch_count
            )
        initial = self.model.model.embed_tokens(input_ids)
        vision = self.model.model.vis_embed(patches)
        vision = torch.cat([vision, torch.zeros_like(vision[:1])])[vision_indices]
        initial = initial + vision
        length = input_ids.shape[1]
        prefix_length = impl.patch_count + 2
        allowed = torch.tril(torch.ones(length, length, dtype=torch.bool, device=self.device))
        allowed[:prefix_length, :prefix_length] = True
        allowed = allowed[None, None].expand(2, -1, -1, -1).clone()
        position_ids = impl._position_ids(input_ids)

        def forward_hidden():
            return self.model.model(
                inputs_embeds=initial,
                attention_mask=allowed,
                position_ids=position_ids,
                use_cache=False,
                return_dict=True,
            ).last_hidden_state

        return self._prepared(
            image_mask=image_mask,
            attention_mask=allowed,
            tokenizer=impl.tokenizer,
            layers=self.model.model.layers,
            forward_hidden=forward_hidden,
            head=self.model.lm_head,
        )

    def _prepare_gemma(self, images, prompt):
        impl = self.impl
        conversations = [
            [
                {
                    "role": "user",
                    "content": [
                        {"type": "image", "image": image},
                        {"type": "text", "text": prompt},
                    ],
                }
            ]
            for image in images
        ]
        encoded = impl.processor.apply_chat_template(
            conversations,
            add_generation_prompt=True,
            tokenize=True,
            return_dict=True,
            return_tensors="pt",
            padding=True,
        )
        encoded = {
            key: value.to(self.device) if isinstance(value, torch.Tensor) else value
            for key, value in encoded.items()
        }
        image_mask = encoded["input_ids"].eq(impl.image_token_id)
        captured: dict[str, Any] = {}

        def capture_language(_module, args, kwargs):
            captured["inputs_embeds"] = kwargs["inputs_embeds"].detach()
            captured["attention_mask"] = kwargs["attention_mask"]
            captured["position_ids"] = kwargs["position_ids"]
            captured["per_layer_inputs"] = kwargs.get("per_layer_inputs")

        handle = self.model.model.language_model.register_forward_pre_hook(
            capture_language, with_kwargs=True
        )
        try:
            self.model.model(**encoded, use_cache=False, return_dict=True)
        finally:
            handle.remove()
        if set(captured) != {"inputs_embeds", "attention_mask", "position_ids", "per_layer_inputs"}:
            raise RuntimeError(
                f"gemma: failed to capture prepared language inputs: {captured.keys()}"
            )
        language = self.model.model.language_model

        def forward_hidden():
            return language(
                inputs_embeds=captured["inputs_embeds"],
                attention_mask=captured["attention_mask"],
                position_ids=captured["position_ids"],
                per_layer_inputs=captured["per_layer_inputs"],
                use_cache=False,
                return_dict=True,
            ).last_hidden_state

        softcap = getattr(self.model.config.text_config, "final_logit_softcapping", None)
        return self._prepared(
            image_mask=image_mask,
            attention_mask=encoded["attention_mask"],
            tokenizer=impl.processor.tokenizer,
            layers=language.layers,
            forward_hidden=forward_hidden,
            head=self.model.lm_head,
            softcap=softcap,
        )

    def _prepare_eve2(self, images, prompt):
        impl = self.impl
        from eve.constants import DEFAULT_IMAGE_TOKEN, IMAGE_TOKEN_INDEX
        from eve.conversation import conv_templates

        template = conv_templates["qwen2"].copy()
        template.append_message(template.roles[0], f"{DEFAULT_IMAGE_TOKEN}\n{prompt}")
        template.append_message(template.roles[1], None)
        rendered = template.get_prompt()
        input_ids_one = impl.tokenizer_image_token(
            rendered, impl.tokenizer, IMAGE_TOKEN_INDEX, return_tensors="pt"
        )
        input_ids = input_ids_one.unsqueeze(0).repeat(2, 1).to(self.device)
        source_attention = torch.ones_like(input_ids)
        pixels = impl.process_images(images, impl.image_processor, None)
        if not isinstance(pixels, torch.Tensor):
            raise RuntimeError("eve2: processor returned ragged images")
        pixels = pixels.to(self.device, dtype=self.model.dtype)
        prepared = self.model.prepare_inputs_labels_for_multimodal(
            input_ids, None, source_attention, None, None, pixels
        )
        prepared_ids, position_ids, attention, past, initial, _, visual_mask = prepared
        if prepared_ids is not None or past is not None:
            raise RuntimeError("eve2: did not produce direct multimodal embeddings")
        image_mask = visual_mask.squeeze(-1).bool()
        length = initial.shape[1]
        allowed = torch.tril(torch.ones(length, length, dtype=torch.bool, device=self.device))
        allowed = allowed[None, None].expand(2, -1, -1, -1)
        base_mask = torch.zeros_like(allowed, dtype=initial.dtype).masked_fill_(
            ~allowed, float("-inf")
        )

        def forward_hidden():
            return self.model.model(
                inputs_embeds=initial,
                attention_mask=base_mask,
                position_ids=position_ids,
                visual_token_mask=visual_mask,
                use_cache=False,
                return_dict=True,
            ).last_hidden_state

        return self._prepared(
            image_mask=image_mask,
            attention_mask=base_mask,
            tokenizer=impl.tokenizer,
            layers=self.model.model.layers,
            forward_hidden=forward_hidden,
            head=self.model.lm_head,
        )

    def _prepare_fuyu(self, images, prompt):
        impl = self.impl
        encoded = impl.processor(
            images=images, text=[prompt] * 2, padding=True, return_tensors="pt"
        )
        patches = encoded.pop("image_patches")
        if isinstance(patches, list):
            if len({tuple(value.shape[1:]) for value in patches}) != 1:
                raise RuntimeError("fuyu: pair produced incompatible patch shapes")
            patches = torch.cat(patches, dim=0)
        encoded = {
            key: value.to(self.device) if isinstance(value, torch.Tensor) else value
            for key, value in encoded.items()
        }
        patches = patches.to(self.device, dtype=self.model.model.vision_embed_tokens.weight.dtype)
        input_ids = encoded["input_ids"]
        initial = self.model.model.language_model.get_input_embeddings()(input_ids)
        features = self.model.model.get_image_features(patches, return_dict=True).last_hidden_state
        features = features.to(initial.device, initial.dtype)
        scatter_mask = self.model.model.get_placeholder_mask(input_ids, initial, features)
        initial = initial.masked_scatter(scatter_mask, features)
        image_mask = input_ids.eq(self.model.config.image_token_id)
        language = self.model.model.language_model
        ids, shared_prefix = candidate_token_plan(impl.processor.tokenizer)
        if shared_prefix:
            prefix_ids = torch.tensor(shared_prefix, device=self.device).repeat(2, 1)
            initial = torch.cat([initial, language.get_input_embeddings()(prefix_ids)], dim=1)
            encoded["attention_mask"] = torch.nn.functional.pad(
                encoded["attention_mask"], (0, len(shared_prefix)), value=1
            )
            image_mask = torch.nn.functional.pad(image_mask, (0, len(shared_prefix)), value=False)
        valid = encoded["attention_mask"].bool()
        length = initial.shape[1]
        base_mask = torch.tril(torch.ones(length, length, dtype=torch.bool, device=self.device))[
            None, None
        ].expand(2, -1, -1, -1)

        def forward_hidden():
            return language(
                inputs_embeds=initial,
                attention_mask=base_mask,
                use_cache=False,
                return_dict=True,
            ).last_hidden_state

        def run(regime: str, depth: int) -> tuple[torch.Tensor, MaskAudit]:
            with LayerMaskController(
                language.layers, image_mask, valid, regime, depth
            ) as controller:
                hidden = forward_hidden()
            return _last_candidate_logits(hidden, self.model.lm_head, ids), controller.audit

        return PreparedBatch(
            image_mask=image_mask,
            attention_mask=base_mask,
            run=run,
            candidate_ids=ids,
            sequence_length=int(image_mask.shape[1]),
            image_tokens=int(image_mask[0].sum().item()),
            candidate_shared_prefix_ids=shared_prefix,
        )


def _prediction_records(
    *,
    pair_index: int,
    rows: Sequence[dict[str, Any]],
    image_source: str,
    regime: str,
    depth: int,
    num_layers: int,
    logits: torch.Tensor,
) -> list[dict[str, Any]]:
    records = []
    for row_offset, (row, values) in enumerate(zip(rows, logits.tolist(), strict=True)):
        target = mmvp_target(row)
        target_index = 0 if target == "A" else 1
        records.append(
            {
                "pair_index": pair_index,
                "index": int(row["Index"]),
                "image_source": image_source,
                "regime": regime,
                "depth": depth,
                "normalized_depth": depth / num_layers,
                "logit_a": values[0],
                "logit_b": values[1],
                "gold_margin": values[target_index] - values[1 - target_index],
                "prediction": "A" if values[0] >= values[1] else "B",
                "target": target,
                "correct": (values[0] >= values[1]) == (target == "A"),
                "donor_index": int(rows[1 - row_offset]["Index"])
                if image_source == "paired_swap"
                else int(row["Index"]),
            }
        )
    return records


def pava(values: Sequence[float], increasing: bool = True) -> list[float]:
    """Unweighted pool-adjacent-violators fit without a scikit-learn dependency."""
    if not values:
        return []
    sign = 1.0 if increasing else -1.0
    blocks: list[list[float]] = []
    for value in values:
        blocks.append([sign * float(value), 1.0])
        while len(blocks) >= 2 and blocks[-2][0] / blocks[-2][1] > blocks[-1][0] / blocks[-1][1]:
            right = blocks.pop()
            left = blocks.pop()
            blocks.append([left[0] + right[0], left[1] + right[1]])
    output = []
    for total, count in blocks:
        output.extend([sign * total / count] * int(count))
    return output


def threshold_crossing(depths: Sequence[float], values: Sequence[float], threshold: float) -> float:
    if len(depths) != len(values) or not depths:
        return math.nan
    if values[0] >= threshold:
        return float(depths[0])
    for index in range(1, len(values)):
        if values[index] < threshold:
            continue
        left_x, right_x = float(depths[index - 1]), float(depths[index])
        left_y, right_y = float(values[index - 1]), float(values[index])
        if right_y == left_y:
            return right_x
        return left_x + (threshold - left_y) * (right_x - left_x) / (right_y - left_y)
    return math.nan


def _bootstrap_ci(values: Sequence[float], draws: torch.Tensor) -> tuple[float, float]:
    tensor = torch.tensor(values, dtype=torch.float64)
    sampled = tensor[draws].mean(dim=1)
    quantiles = torch.tensor([0.025, 0.975], dtype=sampled.dtype)
    return tuple(float(value) for value in torch.quantile(sampled, quantiles))


def aggregate_predictions(
    records: Sequence[dict[str, Any]], *, bootstrap_samples: int, seed: int
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    grouped: dict[tuple[str, int], dict[str, list[dict[str, Any]]]] = {}
    for record in records:
        key = (record["regime"], int(record["depth"]))
        grouped.setdefault(key, {}).setdefault(record["image_source"], []).append(record)
    if not grouped:
        raise ValueError("cannot aggregate empty predictions")
    pair_count = len({int(record["pair_index"]) for record in records})
    generator = torch.Generator().manual_seed(seed)
    draws = torch.randint(pair_count, (bootstrap_samples, pair_count), generator=generator)

    raw: dict[tuple[str, int], dict[str, Any]] = {}
    for key, sources in grouped.items():
        native = sorted(sources["native"], key=lambda value: int(value["index"]))
        swapped = sorted(sources["paired_swap"], key=lambda value: int(value["index"]))
        if len(native) != pair_count * 2 or len(swapped) != pair_count * 2:
            raise ValueError(f"condition {key} has incomplete MMVP pairs")
        pair_accuracy_values = [
            float(native[2 * pair]["correct"] and native[2 * pair + 1]["correct"])
            for pair in range(pair_count)
        ]
        item_accuracy_values = [
            (float(native[2 * pair]["correct"]) + float(native[2 * pair + 1]["correct"])) / 2
            for pair in range(pair_count)
        ]
        swapped_accuracy_values = [
            (float(swapped[2 * pair]["correct"]) + float(swapped[2 * pair + 1]["correct"])) / 2
            for pair in range(pair_count)
        ]
        signal_values = [
            (
                native[2 * pair]["gold_margin"]
                + native[2 * pair + 1]["gold_margin"]
                - swapped[2 * pair]["gold_margin"]
                - swapped[2 * pair + 1]["gold_margin"]
            )
            / 2
            for pair in range(pair_count)
        ]
        raw[key] = {
            "accuracy": sum(item_accuracy_values) / pair_count,
            "pair_accuracy": sum(pair_accuracy_values) / pair_count,
            "swapped_accuracy": sum(swapped_accuracy_values) / pair_count,
            "paired_image_signal": sum(signal_values) / pair_count,
            "accuracy_ci95": _bootstrap_ci(item_accuracy_values, draws),
            "pair_accuracy_ci95": _bootstrap_ci(pair_accuracy_values, draws),
            "paired_image_signal_ci95": _bootstrap_ci(signal_values, draws),
            "signal_by_pair": signal_values,
            "accuracy_by_pair": item_accuracy_values,
        }

    depths = sorted({depth for _regime, depth in raw})
    num_layers = max(depths)
    intact = raw[("prefix", 0)]
    full = raw[("prefix", num_layers)]
    denominator = intact["paired_image_signal"] - full["paired_image_signal"]
    if abs(denominator) < 1e-12:
        denominator = math.nan
    summary = []
    for regime in PRIMARY_REGIMES:
        for depth in sorted(depth for candidate, depth in raw if candidate == regime):
            values = raw[(regime, depth)]
            retained = (values["paired_image_signal"] - full["paired_image_signal"]) / denominator
            summary.append(
                {
                    "regime": regime,
                    "depth": depth,
                    "normalized_depth": depth / num_layers,
                    "accuracy": values["accuracy"],
                    "accuracy_drop": intact["accuracy"] - values["accuracy"],
                    "pair_accuracy": values["pair_accuracy"],
                    "swapped_accuracy": values["swapped_accuracy"],
                    "paired_image_signal": values["paired_image_signal"],
                    "retained_signal": retained,
                    "accuracy_ci95_low": values["accuracy_ci95"][0],
                    "accuracy_ci95_high": values["accuracy_ci95"][1],
                    "pair_accuracy_ci95_low": values["pair_accuracy_ci95"][0],
                    "pair_accuracy_ci95_high": values["pair_accuracy_ci95"][1],
                    "paired_image_signal_ci95_low": values["paired_image_signal_ci95"][0],
                    "paired_image_signal_ci95_high": values["paired_image_signal_ci95"][1],
                }
            )

    suffix = [row for row in summary if row["regime"] == "suffix"]
    suffix_fit = pava([row["retained_signal"] for row in suffix], increasing=True)
    normalized_depths = [row["normalized_depth"] for row in suffix]
    bootstrap_keys = {("prefix", 0), ("prefix", num_layers)} | {
        ("suffix", depth) for depth in depths
    }
    bootstrap_signals = {
        key: torch.tensor(raw[key]["signal_by_pair"], dtype=torch.float64)[draws].mean(dim=1)
        for key in bootstrap_keys
    }
    bootstrap_crossings = {threshold: [] for threshold in (0.2, 0.5, 0.8)}
    for sample in range(bootstrap_samples):
        sample_intact = float(bootstrap_signals[("prefix", 0)][sample])
        sample_full = float(bootstrap_signals[("prefix", num_layers)][sample])
        sample_denominator = sample_intact - sample_full
        if not math.isfinite(sample_denominator) or abs(sample_denominator) < 1e-12:
            continue
        sample_retained = [
            (float(bootstrap_signals[("suffix", depth)][sample]) - sample_full) / sample_denominator
            for depth in depths
        ]
        sample_fit = pava(sample_retained, increasing=True)
        for threshold in bootstrap_crossings:
            crossing = threshold_crossing(normalized_depths, sample_fit, threshold)
            if math.isfinite(crossing):
                bootstrap_crossings[threshold].append(crossing)

    def crossing_ci(threshold: float) -> list[float]:
        values = torch.tensor(bootstrap_crossings[threshold], dtype=torch.float64)
        if values.numel() == 0:
            return [math.nan, math.nan]
        quantiles = torch.tensor([0.025, 0.975], dtype=values.dtype)
        return [float(value) for value in torch.quantile(values, quantiles)]

    fusion = {
        "definition": (
            "suffix retained signal is anchored to 0 at the all-layer cut and 1 at intact; "
            "D20/D50/D80 are crossings of an isotonic fit over normalized decoder depth"
        ),
        "d20": threshold_crossing(normalized_depths, suffix_fit, 0.2),
        "d20_ci95": crossing_ci(0.2),
        "d50": threshold_crossing(normalized_depths, suffix_fit, 0.5),
        "d50_ci95": crossing_ci(0.5),
        "d80": threshold_crossing(normalized_depths, suffix_fit, 0.8),
        "d80_ci95": crossing_ci(0.8),
        "bootstrap_valid_crossings": {
            f"d{int(threshold * 100)}": len(values)
            for threshold, values in bootstrap_crossings.items()
        },
        "isotonic_rmse": math.sqrt(
            sum(
                (fit - row["retained_signal"]) ** 2
                for fit, row in zip(suffix_fit, suffix, strict=True)
            )
            / len(suffix)
        ),
        "intact_accuracy": intact["accuracy"],
        "intact_pair_accuracy": intact["pair_accuracy"],
        "intact_paired_image_signal": intact["paired_image_signal"],
        "full_cut_accuracy": full["accuracy"],
        "full_cut_pair_accuracy": full["pair_accuracy"],
        "full_cut_paired_image_signal": full["paired_image_signal"],
    }
    return summary, fusion


def _write_json(path: Path, value: Any) -> None:
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2) + "\n")
    temporary.replace(path)


def _write_csv(path: Path, rows: Sequence[dict[str, Any]]) -> None:
    if not rows:
        raise ValueError("cannot write an empty CSV")
    temporary = path.with_suffix(path.suffix + ".tmp")
    with temporary.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    temporary.replace(path)


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _parse_depths(value: str, num_layers: int) -> list[int]:
    if value == "all":
        return list(range(num_layers + 1))
    if value == "smoke":
        return sorted({0, 1, num_layers // 2, num_layers - 1, num_layers})
    depths = sorted({int(candidate) for candidate in value.split(",")})
    if not depths or depths[0] < 0 or depths[-1] > num_layers:
        raise ValueError(f"depths must lie in [0, {num_layers}], got {depths}")
    if 0 not in depths or num_layers not in depths:
        raise ValueError("custom depth grids must include both endpoint controls 0 and L")
    return depths


def load_mmvp_rows(dataset_dir: Path | None) -> list[dict[str, Any]]:
    if dataset_dir is None:
        from datasets import load_dataset

        dataset = load_dataset("lmms-lab-eval/MMVP", split="train")
        return [dataset[index] for index in range(len(dataset))]
    manifest = json.loads((dataset_dir / "manifest.json").read_text())
    if manifest["dataset_revision"] != MMVP_DATASET_REVISION:
        raise RuntimeError(
            f"MMVP dataset revision mismatch: {manifest['dataset_revision']} != {MMVP_DATASET_REVISION}"
        )
    rows = []
    for row in manifest["rows"]:
        value = dict(row)
        value["image"] = Image.open(dataset_dir / value.pop("image_file")).convert("RGB")
        rows.append(value)
    return rows


@torch.inference_mode()
def run(args: argparse.Namespace) -> None:
    output = Path(args.output_dir) / args.tag
    pairs_dir = output / "pairs"
    pairs_dir.mkdir(parents=True, exist_ok=True)
    rows = load_mmvp_rows(Path(args.dataset_dir) if args.dataset_dir else None)
    validate_mmvp_pairs(rows)
    pair_count = min(args.limit_pairs or len(rows) // 2, len(rows) // 2)
    rows = rows[: pair_count * 2]

    device = torch.device("cuda", 0)
    torch.cuda.set_device(device)
    runner = FusionRunner(args.tag, device)
    depths = _parse_depths(args.depths, runner.num_layers)
    started = time.time()
    metadata = {
        "schema_version": 1,
        "status": "running",
        "model": asdict(native_probe.MODEL_SPECS[args.tag]),
        "num_layers": runner.num_layers,
        "depths": depths,
        "pair_count": pair_count,
        "protocol": {
            "benchmark": "MMVP",
            "dataset_revision": MMVP_DATASET_REVISION,
            "lmms_eval_version": LMMS_EVAL_VERSION,
            "lmms_eval_commit": LMMS_EVAL_COMMIT,
            "task_template_sha256": LMMS_EVAL_TEMPLATE_SHA256,
            "task_utils_sha256": LMMS_EVAL_UTILS_SHA256,
            "prompt_postfix": MMVP_POST_PROMPT,
            "scoring": (
                "forced choice between terminal A/B logits; append a tokenizer-required "
                "shared generated-token prefix when direct A/B encodings are asymmetric"
            ),
            "official_free_generation_score": False,
            "primary_signal": "gold margin(correct image) - gold margin(paired opposite image)",
            "prefix": "block text-query to image-key/value attention in layers [0,d)",
            "suffix": "block text-query to image-key/value attention in layers [d,L)",
            "image_order": "checkpoint-native image first",
            "bootstrap_unit": "MMVP pair",
        },
        "script_sha256": _sha256(Path(__file__)),
        "started_unix": started,
    }
    _write_json(output / "metadata.json", metadata)

    first_endpoint_logits: dict[tuple[str, int, str], torch.Tensor] = {}
    first_audits: dict[str, Any] = {}
    for pair_index in range(pair_count):
        pair_path = pairs_dir / f"pair_{pair_index:04d}.json"
        if pair_path.is_file() and not args.overwrite:
            continue
        pair_rows = rows[2 * pair_index : 2 * pair_index + 2]
        prompt = mmvp_prompt(pair_rows[0])
        native_images = [row["image"].convert("RGB") for row in pair_rows]
        source_batches = {
            "native": runner.prepare(native_images, prompt),
            "paired_swap": runner.prepare(native_images[::-1], prompt),
        }
        geometry = {
            source: {
                "sequence_length": prepared.sequence_length,
                "image_tokens": prepared.image_tokens,
                "candidate_ids": list(prepared.candidate_ids),
                "candidate_shared_prefix_ids": list(prepared.candidate_shared_prefix_ids),
            }
            for source, prepared in source_batches.items()
        }
        pair_records = []
        for regime in PRIMARY_REGIMES:
            for depth in depths:
                for image_source, prepared in source_batches.items():
                    logits, audit = prepared.run(regime, depth)
                    pair_records.extend(
                        _prediction_records(
                            pair_index=pair_index,
                            rows=pair_rows,
                            image_source=image_source,
                            regime=regime,
                            depth=depth,
                            num_layers=runner.num_layers,
                            logits=logits,
                        )
                    )
                    if pair_index == 0 and depth in {0, runner.num_layers}:
                        first_endpoint_logits[(regime, depth, image_source)] = logits.cpu()
                        first_audits[f"{regime}:{depth}:{image_source}"] = asdict(audit)
        if pair_index == 0:
            for source in source_batches:
                torch.testing.assert_close(
                    first_endpoint_logits[("prefix", 0, source)],
                    first_endpoint_logits[("suffix", runner.num_layers, source)],
                    rtol=0,
                    atol=0,
                    msg=lambda message: f"intact endpoint mismatch for {source}: {message}",
                )
                torch.testing.assert_close(
                    first_endpoint_logits[("prefix", runner.num_layers, source)],
                    first_endpoint_logits[("suffix", 0, source)],
                    rtol=0,
                    atol=0,
                    msg=lambda message: f"full-cut endpoint mismatch for {source}: {message}",
                )
        _write_json(
            pair_path,
            {
                "pair_index": pair_index,
                "indices": [int(row["Index"]) for row in pair_rows],
                "geometry": geometry,
                "records": pair_records,
            },
        )
        print(
            f"[{args.tag}] pair {pair_index + 1}/{pair_count} "
            f"elapsed={(time.time() - started) / 60:.1f}m",
            flush=True,
        )

    records = []
    for pair_index in range(pair_count):
        payload = json.loads((pairs_dir / f"pair_{pair_index:04d}.json").read_text())
        records.extend(payload["records"])
    summary, fusion = aggregate_predictions(
        records, bootstrap_samples=args.bootstrap_samples, seed=args.seed
    )
    with (output / "predictions.jsonl").open("w") as handle:
        for record in records:
            handle.write(json.dumps(record) + "\n")
    _write_csv(output / "summary.csv", summary)
    _write_json(output / "fusion_metrics.json", fusion)
    metadata.update(
        {
            "status": "complete",
            "duration_seconds": time.time() - started,
            "first_pair_endpoint_audits": first_audits,
            "fusion_metrics": fusion,
        }
    )
    _write_json(output / "metadata.json", metadata)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("tag", choices=EVAL_TAGS)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--dataset-dir")
    parser.add_argument("--depths", default="all", help="all, smoke, or comma-separated depths")
    parser.add_argument("--limit-pairs", type=int)
    parser.add_argument("--bootstrap-samples", type=int, default=2000)
    parser.add_argument("--seed", type=int, default=20260825)
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()
    if args.limit_pairs is not None and args.limit_pairs <= 0:
        parser.error("--limit-pairs must be positive")
    if args.bootstrap_samples <= 0:
        parser.error("--bootstrap-samples must be positive")
    run(args)


if __name__ == "__main__":
    main()
