"""Oracle shape-localized read diagnostic for a frozen source-separated VLM.

This is deliberately an inference-only diagnostic: it changes neither pixels nor
parameters.  At reader layers 22--28 it replaces the final text query's image-only
SDPA message by an equal-norm message restricted to a geometry-selected shape.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from contextlib import AbstractContextManager
from pathlib import Path
from typing import Any

import torch
import torch.nn.functional as F
from attention_bridge_common import prepare_backbone_batch
from caption_same_fact_diagnostic import explicit_prefix_ids
from PIL import Image
from torch import Tensor
from torch.nn.attention import SDPBackend, sdpa_kernel

from vlm.inference.eval import load_model, prepare_media_inputs, resolve_conv_mode
from vlm.utils import conversation as conversation_lib

CHECKPOINT = "/gpfs/scrubbed/jiawei/vision-distill-stage1/caption-structure-20260905/source-separated/full/checkpoint-22667"
MANIFEST = Path("artifacts/fact-shapes-20260921/manifest.json")
LAYERS = tuple(range(22, 29))  # one-based, fixed before looking at test results
NEW_TOKENS = 12


def shape_key_masks(batch: Any, row: dict[str, Any], other: dict[str, Any]) -> dict[str, Tensor]:
    """Map source geometry through the processor's actual (x,y) patch positions."""
    if batch.image_position_ids is None or len(batch.image_position_ids) != 1:
        raise ValueError("expected exactly one image_position_ids tensor")
    xy = batch.image_position_ids[0]
    if xy.ndim != 2 or xy.shape[1] != 2 or len(xy) != 256:
        raise ValueError(f"expected 256 image positions, got {tuple(xy.shape)}")
    unique_x, unique_y = xy[:, 0].unique(), xy[:, 1].unique()
    if len(unique_x) != 16 or len(unique_y) != 16 or len(xy.unique(dim=0)) != 256:
        raise ValueError("256px square input did not produce a dense 16x16 position grid")
    for axis in (unique_x, unique_y):
        if not torch.equal(axis, torch.arange(16, device=axis.device)):
            raise ValueError("ROI requires unscaled patch-grid coordinates 0..15")
    image_positions = batch.image_mask[0].nonzero(as_tuple=True)[0]
    if len(image_positions) != len(xy):
        raise ValueError("spliced image rows and image_position_ids disagree")
    # Positions, rather than sequence order, determine source-pixel patch centers.
    centers = torch.stack(((xy[:, 0].float() + 0.5) * 16, (xy[:, 1].float() + 0.5) * 16), -1)

    def make(item: dict[str, Any]) -> Tensor:
        center = centers.new_tensor(item["geometry"]["center"])
        half = float(item["geometry"]["half_extent"])
        delta = centers - center
        if item["subject"] == "the circle":
            selected = delta.square().sum(-1) <= half**2
        elif item["subject"] == "the square":
            selected = (delta.abs() <= half).all(-1)
        else:
            raise ValueError(f"unsupported subject {item['subject']!r}")
        mask = torch.zeros_like(batch.image_mask[0])
        mask[image_positions] = selected
        if not bool(selected.any()):
            raise ValueError(f"empty ROI for {item['subject']}")
        return mask

    own, alternate = make(row), make(other)
    if bool((own & alternate).any()):
        raise ValueError("shape ROI masks overlap")
    return {"self": batch.image_mask[0].clone(), "own_roi": own, "other_shape_roi": alternate}


class ReaderSDPAIntervention(AbstractContextManager):
    """Strictly intercept the second SDPA call in selected attention modules."""

    def __init__(self, model: Any, keys: Tensor):
        self.keys = keys
        self.original = F.scaled_dot_product_attention
        self.active: int | None = None
        self.calls = 0
        self.coverage: dict[int, int] = {layer: 0 for layer in LAYERS}
        self.handles: list[Any] = []
        layers = model.model.layers
        if len(layers) < max(LAYERS):
            raise ValueError(f"model has only {len(layers)} layers")
        for number in LAYERS:
            module = layers[number - 1].self_attn
            if not getattr(module, "_source_conditional_separate_sources", False):
                raise ValueError(f"L{number} is not a source-separated reader")
            self.handles.append(module.register_forward_pre_hook(self._pre(number)))
            self.handles.append(module.register_forward_hook(self._post(number)))

    def _pre(self, number: int):
        def hook(_module: Any, _args: Any) -> None:
            if self.active is not None:
                raise RuntimeError("nested selected attention calls")
            self.active, self.calls = number, 0

        return hook

    def _post(self, number: int):
        def hook(_module: Any, _args: Any, _output: Any) -> None:
            if self.active != number or self.calls != 2:
                raise RuntimeError(f"L{number}: expected exactly two SDPAs, saw {self.calls}")
            self.coverage[number] += 1
            self.active = None

        return hook

    def _sdpa(self, q: Tensor, k: Tensor, v: Tensor, *args: Any, **kwargs: Any) -> Tensor:
        if self.active is None:
            return self.original(q, k, v, *args, **kwargs)
        self.calls += 1
        if self.calls != 2:
            return self.original(q, k, v, *args, **kwargs)
        if args or q.ndim != 4 or q.shape[0] != 1 or q.shape[-2] not in (1, k.shape[-2]):
            raise RuntimeError("unexpected image-reader SDPA signature or query mode")
        mask = kwargs.get("attn_mask")
        if (
            not isinstance(mask, Tensor)
            or mask.dtype != torch.bool
            or mask.shape[-1] != k.shape[-2]
        ):
            raise RuntimeError("image reader did not supply the expected boolean key mask")
        if len(self.keys) > k.shape[-2]:
            raise RuntimeError("prefill image indices exceed current cache length")
        selected = torch.zeros(k.shape[-2], dtype=torch.bool, device=k.device)
        selected[: len(self.keys)] = self.keys.to(k.device)
        if not bool(selected.any()):
            raise RuntimeError("intervention selected no image keys")
        original = self.original(q, k, v, **kwargs)
        # The full-image self control bypasses recomputation, guaranteeing exact identity.
        full_image = mask[0, 0, -1]
        if bool((selected & ~full_image).any()):
            raise RuntimeError("ROI contains non-image or originally disallowed keys")
        if torch.equal(selected, full_image):
            return original
        alternate_kwargs = dict(kwargs)
        alternate_mask = mask.clone()
        alternate_mask[:, :, -1, :] &= selected
        if not bool(alternate_mask[:, :, -1, :].any()):
            raise RuntimeError("ROI was excluded by the original routing mask")
        alternate_kwargs["attn_mask"] = alternate_mask
        alternate = self.original(q, k, v, **alternate_kwargs)
        result = original.clone()
        result[:, :, -1] = self._replacement(original[:, :, -1], alternate[:, :, -1])
        return result

    def _replacement(self, original: Tensor, alternate: Tensor) -> Tensor:
        old = original.float().flatten(1).norm(dim=1)
        new = alternate.float().flatten(1).norm(dim=1)
        if bool((new == 0).any()):
            raise RuntimeError("ROI image message has zero norm")
        return alternate * (old / new).to(alternate.dtype)[:, None, None]

    def __enter__(self):
        F.scaled_dot_product_attention = self._sdpa
        return self

    def __exit__(self, exc_type: Any, exc: Any, traceback: Any) -> bool:
        F.scaled_dot_product_attention = self.original
        for handle in self.handles:
            handle.remove()
        self.handles.clear()
        if exc_type is None and self.active is not None:
            raise RuntimeError("attention hook did not finish")
        return False


def color_logprobs(logits: Tensor, tokenizer: Any, colors: list[str]) -> dict[str, float]:
    result = {}
    logp = logits.float().log_softmax(-1)
    for color in colors:
        ids = tokenizer(" " + color, add_special_tokens=False)["input_ids"]
        if len(ids) != 1:
            raise ValueError(f"candidate color is not one token: {color} -> {ids}")
        result[color] = float(logp[ids[0]])
    return result


@torch.inference_mode()
def run_condition(
    model: Any,
    processor: Any,
    image: Image.Image,
    row: dict[str, Any],
    keys: Tensor | None,
    colors: list[str],
    *,
    intervention_type: type[ReaderSDPAIntervention] = ReaderSDPAIntervention,
):
    ids, data_args = explicit_prefix_ids(model, processor, row["prefix"])
    media = prepare_media_inputs(model, processor, [image], [], data_args)
    attention_mask = torch.ones_like(ids)
    manager = intervention_type(model, keys) if keys is not None else None
    with sdpa_kernel(SDPBackend.MATH):
        if manager is None:
            prefill = model(input_ids=ids, attention_mask=attention_mask, use_cache=False, **media)
            generated = model.generate(
                ids,
                attention_mask=attention_mask,
                do_sample=False,
                num_beams=1,
                max_new_tokens=NEW_TOKENS,
                use_cache=True,
                pad_token_id=processor.tokenizer.pad_token_id,
                eos_token_id=processor.tokenizer.eos_token_id,
                **media,
            )
            coverage = {}
        else:
            with manager:
                prefill = model(
                    input_ids=ids, attention_mask=attention_mask, use_cache=False, **media
                )
                generated = model.generate(
                    ids,
                    attention_mask=attention_mask,
                    do_sample=False,
                    num_beams=1,
                    max_new_tokens=NEW_TOKENS,
                    use_cache=True,
                    pad_token_id=processor.tokenizer.pad_token_id,
                    eos_token_id=processor.tokenizer.eos_token_id,
                    **media,
                )
            coverage = manager.coverage
            if set(coverage.values()) != {len(generated[0]) + 1}:
                raise RuntimeError(f"unexpected selected-layer/call coverage: {coverage}")
    tokens = generated[0].tolist()
    if not 1 <= len(tokens) <= NEW_TOKENS:
        raise RuntimeError(f"unexpected generated token count: {len(tokens)}")
    first = int(prefill.logits[0, -1].argmax())
    if tokens[0] != first:
        raise RuntimeError("cached/uncached first token mismatch")
    return {
        "token_ids": tokens,
        "text": processor.tokenizer.decode(tokens, skip_special_tokens=True),
        "prefill_color_logprobs": color_logprobs(
            prefill.logits[0, -1], processor.tokenizer, colors
        ),
        "first_token_cached_uncached_equal": True,
        "coverage": coverage,
        **({"norm_audit": manager.norm_audit} if hasattr(manager, "norm_audit") else {}),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--manifest", type=Path, default=MANIFEST)
    parser.add_argument("--checkpoint", default=CHECKPOINT)
    parser.add_argument("--num-shards", type=int, default=2)
    parser.add_argument("--shard-index", type=int, required=True)
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError(f"refusing to overwrite {args.output}")
    if args.num_shards != 2 or not 0 <= args.shard_index < 2:
        raise ValueError("protocol requires exactly two shards, indexed 0 or 1")
    raw = args.manifest.read_bytes()
    manifest = json.loads(raw)
    rows = manifest["rows"]
    selected = [
        (i, r) for i, r in enumerate(rows) if r["split"] == "test" and r["different_colors"]
    ]
    if len(selected) != 96:
        raise ValueError(f"expected all 96 test different-color directions, got {len(selected)}")
    model, processor, _ = load_model(args.checkpoint, bf16=True)
    model.eval().requires_grad_(False)
    if resolve_conv_mode(model.config, pretrained=args.checkpoint) != "plain":
        raise ValueError("checkpoint is not a plain-caption model")
    if not getattr(model.config, "source_conditional_separate_sources", False):
        raise ValueError("checkpoint is not source-separated")
    if (
        getattr(model.config, "source_conditional_content_only_image_read", False)
        or getattr(model.config, "source_precomputed_mode", "none") != "none"
    ):
        raise ValueError("unsupported content-only/precomputed reader checkpoint")
    conversation_lib.default_conversation = conversation_lib.conv_templates["plain"]
    payload = {
        "complete": False,
        "checkpoint": args.checkpoint,
        "manifest": str(args.manifest),
        "manifest_sha256": hashlib.sha256(raw).hexdigest(),
        "layers": list(LAYERS),
        "new_tokens": NEW_TOKENS,
        "shard_index": args.shard_index,
        "num_shards": 2,
        "rows": [],
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    by_image = {}
    for index, row in enumerate(rows):
        by_image.setdefault(row["image"], []).append((index, row))
    for original_index, row in selected[args.shard_index :: 2]:
        peers = [(i, r) for i, r in by_image[row["image"]] if r["subject"] != row["subject"]]
        if len(peers) != 1:
            raise ValueError("expected exactly one other shape in each image")
        other_index, other = peers[0]
        path = Path(manifest["image_root"]) / row["image"]
        with Image.open(path) as source:
            image = source.convert("RGB")
        if image.size != (256, 256):
            raise ValueError(f"expected 256x256 image, got {image.size}")
        ids, data_args = explicit_prefix_ids(model, processor, row["prefix"])
        media = prepare_media_inputs(model, processor, [image], [], data_args)
        batch = prepare_backbone_batch(model, ids, torch.ones_like(ids), None, media)
        masks = shape_key_masks(batch, row, other)
        conditions = {
            "baseline": run_condition(model, processor, image, row, None, manifest["colors"])
        }
        conditions["baseline_repeat"] = run_condition(
            model, processor, image, row, None, manifest["colors"]
        )
        for name in ("self", "own_roi", "other_shape_roi"):
            conditions[name] = run_condition(
                model, processor, image, row, masks[name], manifest["colors"]
            )
        baseline_tokens = conditions["baseline"]["token_ids"]
        if any(
            conditions[name]["token_ids"] != baseline_tokens for name in ("baseline_repeat", "self")
        ):
            raise RuntimeError("baseline repeat/self full-token equality failed")
        payload["rows"].append(
            {
                "manifest_index": original_index,
                "other_manifest_index": other_index,
                "subject": row["subject"],
                "color": row["color"],
                "image": row["image"],
                "roi_counts": {k: int(v.sum()) for k, v in masks.items()},
                "conditions": conditions,
            }
        )
        args.output.write_text(json.dumps(payload, indent=2) + "\n")
        print(
            original_index,
            row["subject"],
            {k: v["text"] for k, v in conditions.items()},
            flush=True,
        )
    payload["complete"] = True
    payload["max_cuda_memory_gib"] = torch.cuda.max_memory_allocated() / 2**30
    args.output.write_text(json.dumps(payload, indent=2) + "\n")


if __name__ == "__main__":
    main()
