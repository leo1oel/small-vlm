"""Release the shape-ROI reader restriction after the model emits any color token."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from typing import Any

import torch
from attention_bridge_common import prepare_backbone_batch
from caption_same_fact_diagnostic import explicit_prefix_ids
from caption_shape_roi import (
    CHECKPOINT,
    LAYERS,
    MANIFEST,
    NEW_TOKENS,
    ReaderSDPAIntervention,
    color_logprobs,
    shape_key_masks,
)
from PIL import Image
from torch import Tensor
from torch.nn.attention import SDPBackend, sdpa_kernel

from vlm.inference.eval import load_model, prepare_media_inputs, resolve_conv_mode
from vlm.utils import conversation as conversation_lib


class ReleaseAfterColorIntervention(ReaderSDPAIntervention):
    """Use an ROI until a cached color token is about to be processed."""

    def __init__(self, model: Any, roi_keys: Tensor, full_keys: Tensor, color_ids: set[int]):
        super().__init__(model, roi_keys)
        self.roi_keys = roi_keys
        self.full_keys = full_keys
        self.color_ids = color_ids
        self.released = False
        self.decode_step = 0
        self.switch_step: int | None = None
        self.switch_token_id: int | None = None
        self.post_release_tokens: list[int] = []
        self.model_handle = model.register_forward_pre_hook(self._model_pre, with_kwargs=True)

    def _model_pre(self, _module: Any, args: Any, kwargs: dict[str, Any]):
        ids = kwargs.get("input_ids", args[0] if args else None)
        past = kwargs.get("past_key_values")
        if not isinstance(ids, Tensor):
            return
        if ids.ndim != 2 or ids.shape[0] != 1:
            raise RuntimeError("release diagnostic requires batch-one input_ids")
        if ids.shape[1] != 1 or past is None:
            # Manual uncached prefill and generate's independent prefill each begin a run.
            self.keys = self.roi_keys
            self.released = False
            self.decode_step = 0
            return
        token = int(ids[0, 0])
        if self.released:
            self.post_release_tokens.append(token)
        elif token in self.color_ids:
            self.released = True
            self.keys = self.full_keys
            self.switch_step = self.decode_step
            self.switch_token_id = token
        self.decode_step += 1

    def __exit__(self, exc_type: Any, exc: Any, traceback: Any) -> bool:
        self.model_handle.remove()
        return super().__exit__(exc_type, exc, traceback)


@torch.inference_mode()
def run_condition(
    model: Any,
    processor: Any,
    image: Image.Image,
    row: dict[str, Any],
    keys: Tensor | None,
    colors: list[str],
    *,
    release_to: Tensor | None = None,
):
    ids, data_args = explicit_prefix_ids(model, processor, row["prefix"])
    media = prepare_media_inputs(model, processor, [image], [], data_args)
    attention_mask = torch.ones_like(ids)
    color_ids = {
        processor.tokenizer(" " + color, add_special_tokens=False)["input_ids"][0]
        for color in colors
    }
    if keys is None:
        manager = None
    elif release_to is None:
        manager = ReaderSDPAIntervention(model, keys)
    else:
        manager = ReleaseAfterColorIntervention(model, keys, release_to, color_ids)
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
    if tokens[0] != int(prefill.logits[0, -1].argmax()):
        raise RuntimeError("cached/uncached first token mismatch")
    result = {
        "token_ids": tokens,
        "text": processor.tokenizer.decode(tokens, skip_special_tokens=True),
        "prefill_color_logprobs": color_logprobs(
            prefill.logits[0, -1], processor.tokenizer, colors
        ),
        "first_token_cached_uncached_equal": True,
        "coverage": coverage,
    }
    if isinstance(manager, ReleaseAfterColorIntervention):
        if manager.switch_step is None or manager.switch_token_id not in color_ids:
            raise RuntimeError("generation never processed a color token for release")
        expected_after = tokens[manager.switch_step + 1 : -1]
        if manager.post_release_tokens != expected_after:
            raise RuntimeError("post-release cached-token accounting mismatch")
        result["release"] = {
            "switch_step": manager.switch_step,
            "switch_token_id": manager.switch_token_id,
            "switch_token": processor.tokenizer.decode([manager.switch_token_id]),
            "post_release_token_ids": manager.post_release_tokens,
            "released_to_full_mask": torch.equal(manager.keys, release_to),
        }
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--manifest", type=Path, default=MANIFEST)
    parser.add_argument("--checkpoint", default=CHECKPOINT)
    parser.add_argument("--num-shards", type=int, default=2)
    parser.add_argument("--shard-index", type=int, required=True)
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError(args.output)
    raw = args.manifest.read_bytes()
    manifest = json.loads(raw)
    rows = manifest["rows"]
    selected = [
        (i, r) for i, r in enumerate(rows) if r["split"] == "test" and r["different_colors"]
    ]
    if len(selected) != 96 or args.num_shards != 2 or args.shard_index not in (0, 1):
        raise ValueError("protocol requires 96 rows and exactly two shards")
    model, processor, _ = load_model(args.checkpoint, bf16=True)
    model.eval().requires_grad_(False)
    if resolve_conv_mode(model.config, pretrained=args.checkpoint) != "plain" or not getattr(
        model.config, "source_conditional_separate_sources", False
    ):
        raise ValueError("checkpoint must be source-separated plain-caption model")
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
    by_image: dict[str, list[tuple[int, dict[str, Any]]]] = {}
    for i, row in enumerate(rows):
        by_image.setdefault(row["image"], []).append((i, row))
    for original_index, row in selected[args.shard_index :: 2]:
        peers = [(i, r) for i, r in by_image[row["image"]] if r["subject"] != row["subject"]]
        if len(peers) != 1:
            raise ValueError("expected one other shape")
        other_index, other = peers[0]
        with Image.open(Path(manifest["image_root"]) / row["image"]) as source:
            image = source.convert("RGB")
        ids, data_args = explicit_prefix_ids(model, processor, row["prefix"])
        media = prepare_media_inputs(model, processor, [image], [], data_args)
        batch = prepare_backbone_batch(model, ids, torch.ones_like(ids), None, media)
        masks = shape_key_masks(batch, row, other)
        conditions = {
            "baseline": run_condition(model, processor, image, row, None, manifest["colors"]),
            "self": run_condition(model, processor, image, row, masks["self"], manifest["colors"]),
            "own_roi_release": run_condition(
                model,
                processor,
                image,
                row,
                masks["own_roi"],
                manifest["colors"],
                release_to=masks["self"],
            ),
        }
        if conditions["baseline"]["token_ids"] != conditions["self"]["token_ids"]:
            raise RuntimeError("new baseline/self full-token equality failed")
        payload["rows"].append(
            {
                "manifest_index": original_index,
                "other_manifest_index": other_index,
                "subject": row["subject"],
                "color": row["color"],
                "background": row.get("background"),
                "image": row["image"],
                "roi_counts": {k: int(v.sum()) for k, v in masks.items()},
                "conditions": conditions,
            }
        )
        args.output.write_text(json.dumps(payload, indent=2) + "\n")
        print(original_index, {k: v["text"] for k, v in conditions.items()}, flush=True)
    payload["complete"] = True
    payload["max_cuda_memory_gib"] = torch.cuda.max_memory_allocated() / 2**30
    args.output.write_text(json.dumps(payload, indent=2) + "\n")


if __name__ == "__main__":
    main()
