"""E6: layer-prefix/suffix cuts of caption text-query -> image-key attention.

This is a fixed-12 diagnostic, not a CAPEval result.  Image-query rows and the
image tokens themselves are never masked or removed.  In a Conditional Reader
the mask is consumed by the single augmented SDPA, so it cuts both the native
mixed image contribution and the additive normalized reader message.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from typing import Any

import torch
import torch.nn.functional as F
from attention_bridge_common import PreparedBackboneBatch, prepare_backbone_batch
from caption_gradient_geometry import reference_inputs
from PIL import Image

from vlm.inference.eval import load_model, prepare_media_inputs, resolve_conv_mode
from vlm.models.gen_rope import build_mixed_mrope_position_ids
from vlm.models.xmodal_mask import build_base_mask, build_delayed_vision_mask
from vlm.utils import conversation as conversation_lib

DEPTH = 28


def cut_layer_indices(direction: str, boundary: int, depth: int = DEPTH) -> tuple[int, ...]:
    """Zero-based layers cut by [0,d) or [d,depth)."""
    if direction not in {"prefix", "suffix"}:
        raise ValueError(f"unknown direction {direction!r}")
    if not 0 <= boundary <= depth:
        raise ValueError(f"boundary must be in [0,{depth}], got {boundary}")
    return tuple(range(0, boundary) if direction == "prefix" else range(boundary, depth))


def install_text_image_cut(
    model: Any, batch: PreparedBackboneBatch, direction: str, boundary: int
) -> torch.Tensor:
    """Intersect original per-layer masks with the edge cut of [0,d) or [d,depth)."""
    selected = set(cut_layer_indices(direction, boundary, len(model.model.layers)))
    return install_text_image_cut_layers(model, batch, selected)


def install_text_image_cut_layers(
    model: Any, batch: PreparedBackboneBatch, selected: set[int], edges_only: bool = False
) -> torch.Tensor:
    """Intersect original per-layer masks with the edge cut at the zero-based layers
    in `selected`.

    Starting from the checkpoint's installed mask is essential: ARM-E image
    rows may use non-causal visual construction, which E6 must leave intact.
    The legacy cut (`edges_only=False`) intersects with the stock causal mask minus
    text-query -> image-key edges, which also drops the bidirectional image -> image
    edges of an `image_encoder` checkpoint, so its cut layers make image rows causal
    as well; `edges_only=True` removes exactly the text-query -> image-key edges and
    leaves every image row's attention as the checkpoint has it.
    """
    layers = model.model.layers
    if not layers:
        raise ValueError("E6 requires at least one transformer layer")
    # Module overrides persist across forwards.  Clear them before rebuilding
    # the checkpoint-native mask; otherwise a prefix call followed by a suffix
    # call intersects with the previous intervention and silently accumulates.
    for layer in layers:
        layer.self_attn._xmodal_mask = None
        layer.self_attn._xmodal_blocked_image_keys = None
    mode = str(getattr(model.config, "cross_modal_mask_mode", "none") or "none")
    backbone = batch.attention_mask
    if mode != "none":
        backbone = model.install_xmodal_masks(
            batch.attention_mask, batch.image_block_ids, batch.labels, None
        )
    cut = build_delayed_vision_mask(batch.attention_mask, batch.image_block_ids)
    causal = build_base_mask(batch.attention_mask)
    if edges_only:
        image = batch.image_block_ids.ge(0)
        cut = ~((~image)[:, None, :, None] & image[:, None, None, :])
    # An all-ones 2D mask may be optimized to attention_mask=None by HF. The
    # xmodal attention hook intentionally requires a real mask before replacing
    # it, so an external checkpoint (native mode "none") needs this explicit
    # causal 4D carrier whenever E6 installs at least one intervention.
    if selected and mode == "none":
        backbone = causal
    for index, layer in enumerate(layers):
        original = getattr(layer.self_attn, "_xmodal_mask", None)
        if original is None:
            original = causal
        if original.ndim == 2:
            raise ValueError("E6 expected checkpoint masking to resolve to a 4D mask")
        # Leave native no-override layers as no-override.  Besides preserving
        # the exact ordinary-forward route at no-cut endpoints, this avoids
        # relying on 2D-vs-4D SDPA numerical equivalence.
        if index in selected:
            layer.self_attn._xmodal_mask = original & cut
        layer.self_attn._xmodal_blocked_image_keys = None
    return backbone


def validate_installed_cut(
    model: Any, batch: PreparedBackboneBatch, direction: str, boundary: int
) -> None:
    """Prove selected masks remove exactly text-query/image-key edges."""
    selected = set(cut_layer_indices(direction, boundary, len(model.model.layers)))
    validate_installed_cut_layers(model, batch, selected)


def validate_installed_cut_layers(
    model: Any, batch: PreparedBackboneBatch, selected: set[int]
) -> None:
    image = batch.image_mask
    text_image_edges = (~image)[:, None, :, None] & image[:, None, None, :]
    for index, layer in enumerate(model.model.layers):
        mask = getattr(layer.self_attn, "_xmodal_mask", None)
        if index in selected and mask is not None and bool(mask[text_image_edges].any()):
            raise RuntimeError(f"cut left text-to-image edges active at layer {index + 1}")


def score_prepared(
    model: Any,
    batch: PreparedBackboneBatch,
    direction: str,
    boundary: int,
    edges_only: bool = False,
) -> tuple[float, int]:
    selected = set(cut_layer_indices(direction, boundary, len(model.model.layers)))
    losses = token_losses_with_cut(model, batch, selected, edges_only)
    return float(losses.mean()), int(losses.numel())


def token_losses_with_cut(
    model: Any,
    batch: PreparedBackboneBatch,
    selected: set[int],
    edges_only: bool = False,
    image_rows: list[torch.Tensor] | None = None,
) -> torch.Tensor:
    """Per-target NLL (fp32, target order) with text-to-image attention cut at `selected`.

    When `image_rows` is a list, the final hidden states of the image rows are appended
    to it (fp32), so a caller can check that a cut leaves the image rows unchanged."""
    if batch.labels is None:
        raise RuntimeError("teacher-forced splice dropped labels")
    attention_mask = install_text_image_cut_layers(model, batch, selected, edges_only)
    validate_installed_cut_layers(model, batch, selected)
    scalar = batch.attention_mask.long().cumsum(-1).sub(1).clamp_min(0)
    positions = None
    if bool(
        getattr(model.config, "vision_distill_transplant", False)
        or getattr(model.config, "native_image_rope", False)
    ):
        if batch.image_position_ids is None:
            raise ValueError("mixed image RoPE checkpoint lacks image positions")
        positions = build_mixed_mrope_position_ids(
            scalar, batch.image_block_ids, batch.image_position_ids
        )
    routed = batch.image_mask.unsqueeze(-1).to(batch.inputs_embeds.dtype)
    model._set_visual_mask(routed)
    model._set_cross_modal_value_image_mask(routed, clear_cache=True)
    try:
        with torch.inference_mode():
            output = model.model_forward_with_mrope(
                positions,
                inputs_embeds=batch.inputs_embeds,
                attention_mask=attention_mask,
                use_cache=False,
                return_dict=True,
            )
            targets = batch.labels[:, 1:]
            valid = targets.ne(int(getattr(model.config, "ignore_index", -100)))
            logits = model.lm_head(output.last_hidden_state[:, :-1][valid]).float()
            losses = F.cross_entropy(logits, targets[valid], reduction="none")
            if image_rows is not None:
                image_rows.append(output.last_hidden_state[batch.image_mask].float())
    finally:
        model._set_visual_mask(None)
        model._set_cross_modal_value_image_mask(None, clear_cache=True)
    return losses


def score_normal_forward(
    model: Any,
    input_ids: torch.Tensor,
    attention_mask: torch.Tensor,
    labels: torch.Tensor,
    media: dict[str, Any],
    spliced_labels: torch.Tensor,
) -> tuple[float, int]:
    """Score the original top-level multimodal forward, without E6 helpers."""
    for layer in model.model.layers:
        layer.self_attn._xmodal_mask = None
        layer.self_attn._xmodal_blocked_image_keys = None
    with torch.inference_mode():
        output = model(
            input_ids=input_ids,
            attention_mask=attention_mask,
            labels=labels,
            use_cache=False,
            return_dict=True,
            **media,
        )
        targets = spliced_labels[:, 1:]
        valid = targets.ne(int(getattr(model.config, "ignore_index", -100)))
        logits = output.logits[:, :-1][valid].float()
        losses = F.cross_entropy(logits, targets[valid], reduction="none")
    return float(losses.mean()), int(losses.numel())


def validate_full_cut_image_invariance(
    model: Any, batch: PreparedBackboneBatch, edges_only: bool = False
) -> None:
    """Runtime proof that the full cut is consumed by attention.

    The counterfactual preserves sequence/layout and changes only image-row
    embeddings. With every text-query -> image-key edge cut, losses predicted
    by text rows must therefore be invariant. (The first caption token can be
    predicted by the final image row, which this assay deliberately does not
    cut.) This catches the plain-SDPA failure mode where the installed
    ``_xmodal_mask`` is silently ignored.
    """
    if batch.labels is None:
        raise RuntimeError("teacher-forced splice dropped labels")
    text_query_labels = batch.labels.clone()
    text_query_labels[:, 1:].masked_fill_(
        batch.image_mask[:, :-1], int(getattr(model.config, "ignore_index", -100))
    )
    reference_batch = PreparedBackboneBatch(
        inputs_embeds=batch.inputs_embeds,
        attention_mask=batch.attention_mask,
        labels=text_query_labels,
        image_block_ids=batch.image_block_ids,
        image_position_ids=batch.image_position_ids,
    )
    changed_embeds = batch.inputs_embeds.clone()
    changed_embeds[batch.image_mask] = -changed_embeds[batch.image_mask] + 0.125
    changed = PreparedBackboneBatch(
        inputs_embeds=changed_embeds,
        attention_mask=batch.attention_mask,
        labels=text_query_labels,
        image_block_ids=batch.image_block_ids,
        image_position_ids=batch.image_position_ids,
    )
    depth = len(model.model.layers)
    reference, count = score_prepared(model, reference_batch, "prefix", depth, edges_only)
    counterfactual, changed_count = score_prepared(model, changed, "prefix", depth, edges_only)
    if changed_count != count or abs(reference - counterfactual) > 2e-5:
        raise RuntimeError(
            "full cut did not remove dependence on same-layout image embedding values: "
            f"original={reference:.8f} changed={counterfactual:.8f}"
        )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--arm", required=True, choices=("control", "conditional", "external"))
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--eval-set-dir", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    torch.backends.cuda.enable_flash_sdp(False)
    torch.backends.cuda.enable_mem_efficient_sdp(False)
    torch.backends.cuda.enable_cudnn_sdp(False)
    torch.backends.cuda.enable_math_sdp(True)
    manifest_path = args.eval_set_dir / "manifest.json"
    manifest = json.loads(manifest_path.read_text())
    samples = manifest["samples"]
    if len(samples) != 12:
        raise ValueError(f"fixed12 contract requires 12 samples, got {len(samples)}")
    model, processor, model_info = load_model(
        str(args.checkpoint),
        bf16=True,
        attn_implementation="sdpa_xmodal",
        device=torch.device("cuda"),
    )
    model.eval()
    if len(model.model.layers) != DEPTH:
        raise ValueError("checkpoint is not the required 28-layer model")
    if resolve_conv_mode(model.config, pretrained=str(args.checkpoint)) != "plain":
        raise ValueError("E6 requires the EOS-trained plain caption contract")
    conversation_lib.default_conversation = conversation_lib.conv_templates["plain"]
    if args.arm == "conditional":
        if (
            str(getattr(model.config, "source_routed_attention_mode", "none"))
            != "conditional_image_reader"
        ):
            raise ValueError("conditional arm is not a Conditional Reader")
        if not all(hasattr(x.self_attn, "conditional_image_o_proj") for x in model.model.layers):
            raise ValueError("Conditional Reader additive reader is absent")

    images = [Image.open(args.eval_set_dir / row["image"]).convert("RGB") for row in samples]
    rows: list[dict[str, Any]] = []
    for sample_index, sample in enumerate(samples):
        input_ids, labels, data_args = reference_inputs(model, processor, sample["reference"])
        for condition, image_index in (
            ("correct", sample_index),
            ("shuffle", (sample_index + 1) % 12),
        ):
            media = prepare_media_inputs(model, processor, [images[image_index]], [], data_args)
            batch = prepare_backbone_batch(
                model, input_ids, torch.ones_like(input_ids), labels, media
            )
            if batch.labels is None:
                raise RuntimeError("teacher-forced splice dropped labels")
            normal, normal_count = score_normal_forward(
                model,
                input_ids,
                torch.ones_like(input_ids),
                labels,
                media,
                batch.labels,
            )
            validate_full_cut_image_invariance(model, batch)
            scores: dict[str, float] = {}
            token_count = 0
            for direction in ("prefix", "suffix"):
                for boundary in range(DEPTH + 1):
                    value, count = score_prepared(model, batch, direction, boundary)
                    scores[f"{direction}_{boundary}"] = value
                    token_count = count
            # Two independently executed no-cut endpoints plus a third repeat.
            repeat, repeat_count = score_prepared(model, batch, "prefix", 0)
            if repeat_count != token_count:
                raise RuntimeError("supervised token count changed between interventions")
            if normal_count != token_count:
                raise RuntimeError("normal-forward supervised token count changed")
            tolerance = 2e-5
            if abs(scores["prefix_0"] - normal) > tolerance:
                raise RuntimeError("no-cut endpoint does not match normal forward")
            if abs(scores["prefix_0"] - scores["suffix_28"]) > tolerance:
                raise RuntimeError("prefix0/suffix28 no-cut identity failed")
            if abs(scores["prefix_0"] - repeat) > tolerance:
                raise RuntimeError("repeated baseline identity failed")
            rows.append(
                {
                    "sample_key": sample["key"],
                    "condition": condition,
                    "image_key": samples[image_index]["key"],
                    "target_tokens": token_count,
                    "normal_forward_nll": normal,
                    "baseline_repeat_nll": repeat,
                    "nll": scores,
                }
            )
            print(f"{sample_index + 1:02d}/12 {condition} baseline={repeat:.5f}", flush=True)

    payload = {
        "schema_version": 1,
        "assay": "E6 prefix/suffix text-query-to-image-key attention cuts",
        "arm": args.arm,
        "checkpoint": str(args.checkpoint.resolve()),
        "model_info": model_info,
        "scope": "fixed12 diagnostic; not a CAPEval result",
        "protocol": {
            "depth": DEPTH,
            "boundaries": list(range(DEPTH + 1)),
            "prefix": "cut layers [0,d)",
            "suffix": "cut layers [d,28)",
            "cut_edge": "text-query -> image-key only",
            "image_rows": "unchanged and retained in LM sequence",
            "conditional_reader": "same SDPA mask cuts mixed image contribution and additive reader",
            "loss": "math-only teacher-forced mean NLL over whole EOS-trained supervised target",
            "shuffle": "fixed cyclic +1 image permutation; caption token IDs unchanged",
        },
        "manifest": str(manifest_path.resolve()),
        "manifest_sha256": hashlib.sha256(manifest_path.read_bytes()).hexdigest(),
        "runtime_checks": [
            "no-cut matches normal forward",
            "baseline repeated",
            "prefix0 == suffix28",
            "every selected layer has zero text-query/image-key edges",
            "full cut is invariant to same-layout changed image embeddings",
        ],
        "rows": rows,
        "max_cuda_memory_gb": torch.cuda.max_memory_allocated() / 2**30,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(payload, indent=2) + "\n")


if __name__ == "__main__":
    main()
