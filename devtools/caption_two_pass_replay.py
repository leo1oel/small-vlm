"""Causal two-pass replay of mature ARM-C image states into the same Qwen reader.

Pass A runs the integrated ARM-C checkpoint normally and captures image states
after layer 15 and after the final norm. Pass B replaces the raw image-prefix
embeddings with those mature states and runs the *same* integrated Qwen stack
again. The matrix separates four possible requirements for successful reading:

* visual maturity (layer-15 versus final state);
* a semantic-to-LM basis map (direct versus the successful external connector);
* scalar amplitude (direct versus RMS matched); and
* positional interface (native mixed M-RoPE versus the successful external
  encoder's scalar 1-D RoPE); and
* second-pass image evolution (normal visual routing versus fixed memory or the
  pretrained text route).

The fixed-memory conditions replace image rows at every decoder-layer input, so
a negative result cannot be explained by the replayed mature state being erased
before later text queries can read it. No weights are trained or changed.
"""

from __future__ import annotations

import argparse
import gc
import json
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any

import torch
from caption_cross_model_intervention import (
    PreparedBackboneBatch,
    Snapshot,
    match_row_rms,
    nll_metrics,
    prepare_batch,
    run_backbone,
)
from PIL import Image
from torch import Tensor

from vlm.inference.eval import load_model
from vlm.models.gen_rope import build_mixed_mrope_position_ids
from vlm.utils import conversation as conversation_lib


@dataclass(frozen=True)
class ReplayVariant:
    source: str
    mapping: str
    rms_match: bool
    visual_route: bool
    fixed_memory: bool = False
    position_mode: str = "mrope"


VARIANTS = {
    "replay_final_direct_visual": ReplayVariant("final", "direct", False, True),
    "replay_final_direct_visual_rms": ReplayVariant("final", "direct", True, True),
    "replay_final_mapped_visual": ReplayVariant("final", "frozen_map", False, True),
    "replay_final_mapped_visual_rms": ReplayVariant(
        "final", "frozen_map", True, True
    ),
    "replay_final_mapped_text_route": ReplayVariant(
        "final", "frozen_map", False, False
    ),
    "replay_final_mapped_text_route_rms": ReplayVariant(
        "final", "frozen_map", True, False
    ),
    "replay_l15_mapped_text_route_rms": ReplayVariant(
        "l15_norm", "frozen_map", True, False
    ),
    "replay_final_finetuned_map_text_route_rms": ReplayVariant(
        "final", "finetuned_map", True, False
    ),
    "replay_final_mapped_text_route_rms_scalar_rope": ReplayVariant(
        "final", "frozen_map", True, False, position_mode="scalar"
    ),
    "replay_final_finetuned_map_text_route_rms_scalar_rope": ReplayVariant(
        "final", "finetuned_map", True, False, position_mode="scalar"
    ),
    "fixed_final_mapped_text_route_rms": ReplayVariant(
        "final", "frozen_map", True, False, fixed_memory=True
    ),
    "fixed_final_mapped_text_route_rms_scalar_rope": ReplayVariant(
        "final",
        "frozen_map",
        True,
        False,
        fixed_memory=True,
        position_mode="scalar",
    ),
    "fixed_final_direct_visual_rms": ReplayVariant(
        "final", "direct", True, True, fixed_memory=True
    ),
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--encoder-checkpoint", type=Path, required=True)
    parser.add_argument("--integrated-checkpoint", type=Path, required=True)
    parser.add_argument("--eval-set-dir", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--max-samples", type=int, default=12)
    parser.add_argument("--max-target-tokens", type=int, default=64)
    return parser.parse_args()


def _replace_image_rows(base: Tensor, donor: Tensor, image_mask: Tensor) -> Tensor:
    if base.shape != donor.shape or image_mask.shape != base.shape[:2]:
        raise ValueError(
            f"replay geometry mismatch: base={tuple(base.shape)}, "
            f"donor={tuple(donor.shape)}, mask={tuple(image_mask.shape)}"
        )
    output = base.clone()
    output[image_mask] = donor.to(device=base.device, dtype=base.dtype)[image_mask]
    return output


class FixedImageMemory:
    """Keep one mature image memory visible at every decoder-layer input."""

    def __init__(self, model: Any, donor: Tensor, image_mask: Tensor) -> None:
        self.handles = [
            layer.register_forward_pre_hook(
                self._hook(donor, image_mask),
                with_kwargs=True,
            )
            for layer in model.model.layers
        ]

    @staticmethod
    def _hook(donor: Tensor, image_mask: Tensor):
        def hook(
            _module: Any, args: tuple[Any, ...], kwargs: dict[str, Any]
        ) -> tuple[tuple[Any, ...], dict[str, Any]]:
            hidden = kwargs.get("hidden_states", args[0] if args else None)
            if not isinstance(hidden, Tensor):
                raise RuntimeError("decoder layer did not receive hidden states")
            replayed = _replace_image_rows(hidden, donor, image_mask)
            if "hidden_states" in kwargs:
                kwargs = {**kwargs, "hidden_states": replayed}
            else:
                args = (replayed, *args[1:])
            return args, kwargs

        return hook

    def close(self) -> None:
        for handle in self.handles:
            handle.remove()
        self.handles.clear()


def run_replay(
    model: Any,
    batch: PreparedBackboneBatch,
    replayed_rows: Tensor,
    *,
    visual_route: bool,
    fixed_memory: bool,
    position_mode: str,
) -> Snapshot:
    """Run Pass B with exact mixed M-RoPE/mask and controlled image routing."""
    replayed_inputs = _replace_image_rows(
        batch.inputs_embeds, replayed_rows, batch.image_mask
    )
    replayed_batch = replace(batch, inputs_embeds=replayed_inputs)
    xmodal_mode = str(getattr(model.config, "cross_modal_mask_mode", "none") or "none")
    backbone_mask: Tensor = replayed_batch.attention_mask
    if xmodal_mode != "none":
        backbone_mask = model.install_xmodal_masks(
            replayed_batch.attention_mask,
            replayed_batch.image_block_ids,
            replayed_batch.labels,
            None,
        )
    if position_mode == "mrope":
        if replayed_batch.image_position_ids is None:
            raise ValueError("integrated ARM-C replay requires image position IDs")
        scalar = replayed_batch.attention_mask.long().cumsum(-1).sub(1).clamp_min(0)
        mrope_positions = build_mixed_mrope_position_ids(
            scalar,
            replayed_batch.image_block_ids,
            replayed_batch.image_position_ids,
        )
    elif position_mode == "scalar":
        # Match the successful external-encoder VLM interface exactly. Passing
        # None leaves Qwen's ordinary scalar sequence positions active.
        mrope_positions = None
    else:
        raise ValueError(f"unknown replay position mode: {position_mode}")

    route = (
        replayed_batch.image_mask.unsqueeze(-1).to(replayed_inputs.dtype)
        if visual_route
        else None
    )
    model._set_visual_mask(route)
    has_value_adapter = bool(getattr(model.config, "cross_modal_value_adapter", False))
    if has_value_adapter:
        model._set_cross_modal_value_image_mask(route, clear_cache=True)
    fixed = (
        FixedImageMemory(model, replayed_rows, replayed_batch.image_mask)
        if fixed_memory
        else None
    )
    try:
        with torch.inference_mode():
            output = model.model_forward_with_mrope(
                mrope_positions,
                inputs_embeds=replayed_inputs,
                attention_mask=backbone_mask,
                use_cache=False,
                return_dict=True,
            )
        return Snapshot(final_hidden=output.last_hidden_state.detach().clone())
    finally:
        if fixed is not None:
            fixed.close()
        model._set_visual_mask(None)
        if has_value_adapter:
            model._set_cross_modal_value_image_mask(None, clear_cache=True)
        for layer in model.model.layers:
            layer.self_attn._xmodal_mask = None
            layer.self_attn._xmodal_blocked_image_keys = None


def mapped_states(
    integrated: Any,
    encoder: Any,
    snapshot: Snapshot,
) -> dict[tuple[str, str], Tensor]:
    if snapshot.final_hidden is None or 15 not in snapshot.hidden:
        raise RuntimeError("Pass A did not capture layer-15 and final states")
    integrated_projector = getattr(integrated, "continued_distill_projection", None)
    encoder_projector = getattr(
        getattr(getattr(encoder.model, "vision_model", None), "student", None),
        "distill_projection",
        None,
    )
    if integrated_projector is None or encoder_projector is None:
        raise RuntimeError("two-pass replay needs both Stage-1 projections")
    connector = encoder.model.connector
    # Use no_grad rather than inference_mode: these tensors are subsequently
    # rescaled against ordinary splice tensors before the Pass-B forward.
    # Inference tensors reject that mixed operation even though no backward is
    # requested anywhere in this diagnostic.
    with torch.no_grad():
        sources = {
            "final": snapshot.final_hidden,
            # Match Stage-1's intermediate-probe contract: apply the shared
            # final norm before asking the final-state projection to read L15.
            "l15_norm": integrated.model.norm(snapshot.hidden[15]),
        }
        result: dict[tuple[str, str], Tensor] = {}
        for source_name, source in sources.items():
            result[(source_name, "direct")] = source
            for map_name, projector in (
                ("frozen_map", integrated_projector),
                ("finetuned_map", encoder_projector),
            ):
                parameter = next(projector.parameters())
                projected = projector(
                    source.to(device=parameter.device, dtype=parameter.dtype)
                )
                result[(source_name, map_name)] = connector(projected)
        return result


def summarize(rows: list[dict[str, Any]]) -> dict[str, Any]:
    result: dict[str, Any] = {}
    for recipient in dict.fromkeys(row["recipient"] for row in rows):
        result[recipient] = {}
        selected_recipient = [row for row in rows if row["recipient"] == recipient]
        for variant in dict.fromkeys(row["variant"] for row in selected_recipient):
            selected = [row for row in selected_recipient if row["variant"] == variant]
            metrics = {}
            for metric in ("all", "first_1", "first_8", "text_queries"):
                correct = sum(
                    row["nll"][metric]
                    for row in selected
                    if row["condition"] == "correct"
                ) / sum(row["condition"] == "correct" for row in selected)
                shuffled = sum(
                    row["nll"][metric]
                    for row in selected
                    if row["condition"] == "shuffled"
                ) / sum(row["condition"] == "shuffled" for row in selected)
                metrics[metric] = {
                    "correct": correct,
                    "shuffled": shuffled,
                    "shuffled_minus_correct": shuffled - correct,
                }
            result[recipient][variant] = metrics
    return result


def main() -> None:
    args = parse_args()
    if args.max_samples < 2 or args.max_target_tokens < 8:
        raise ValueError("two-pass replay needs at least two samples and eight target tokens")
    conversation_lib.default_conversation = conversation_lib.conv_templates["plain"]
    encoder, encoder_processor, encoder_info = load_model(
        str(args.encoder_checkpoint), bf16=True
    )
    integrated, integrated_processor, integrated_info = load_model(
        str(args.integrated_checkpoint), bf16=True
    )
    manifest = json.loads((args.eval_set_dir / "manifest.json").read_text())
    samples = manifest["samples"][: args.max_samples]
    images = []
    for sample in samples:
        with Image.open(args.eval_set_dir / sample["image"]) as source:
            images.append(source.convert("RGB"))

    rows: list[dict[str, Any]] = []
    diagnostics: list[dict[str, Any]] = []
    try:
        for sample_index, sample in enumerate(samples):
            for condition, image in (
                ("correct", images[sample_index]),
                ("shuffled", images[(sample_index + 1) % len(images)]),
            ):
                integrated_batch, _, _ = prepare_batch(
                    integrated,
                    integrated_processor,
                    image,
                    sample["reference"],
                    args.max_target_tokens,
                )
                pass_a = run_backbone(integrated, integrated_batch, capture=True)
                rows.append(
                    {
                        "key": sample["key"],
                        "condition": condition,
                        "recipient": "integrated",
                        "variant": "baseline",
                        "nll": nll_metrics(integrated, pass_a, integrated_batch),
                    }
                )
                states = mapped_states(integrated, encoder, pass_a)
                for variant_name, variant in VARIANTS.items():
                    replayed = states[(variant.source, variant.mapping)]
                    if variant.rms_match:
                        with torch.no_grad():
                            replayed = match_row_rms(
                                replayed,
                                integrated_batch.inputs_embeds.detach(),
                                integrated_batch.image_mask,
                            )
                    output = run_replay(
                        integrated,
                        integrated_batch,
                        replayed,
                        visual_route=variant.visual_route,
                        fixed_memory=variant.fixed_memory,
                        position_mode=variant.position_mode,
                    )
                    rows.append(
                        {
                            "key": sample["key"],
                            "condition": condition,
                            "recipient": "integrated",
                            "variant": variant_name,
                            "nll": nll_metrics(integrated, output, integrated_batch),
                        }
                    )
                    if condition == "correct":
                        diagnostics.append(
                            {
                                "key": sample["key"],
                                "variant": variant_name,
                                "replay_rms": float(
                                    replayed[integrated_batch.image_mask]
                                    .detach()
                                    .float()
                                    .square()
                                    .mean()
                                    .sqrt()
                                ),
                                "input_rms": float(
                                    integrated_batch.inputs_embeds[
                                        integrated_batch.image_mask
                                    ]
                                    .detach()
                                    .float()
                                    .square()
                                    .mean()
                                    .sqrt()
                                ),
                            }
                        )

                encoder_batch, _, _ = prepare_batch(
                    encoder,
                    encoder_processor,
                    image,
                    sample["reference"],
                    args.max_target_tokens,
                )
                encoder_output = run_backbone(encoder, encoder_batch)
                rows.append(
                    {
                        "key": sample["key"],
                        "condition": condition,
                        "recipient": "external_encoder",
                        "variant": "baseline",
                        "nll": nll_metrics(encoder, encoder_output, encoder_batch),
                    }
                )
                print(
                    f"[{sample_index + 1:02d}/{len(samples)}] {sample['key']} "
                    f"{condition} variants={len(VARIANTS)}",
                    flush=True,
                )
    finally:
        del encoder, integrated, encoder_processor, integrated_processor
        gc.collect()
        torch.cuda.empty_cache()

    result = {
        "experiment": "integrated_arm_c_two_pass_replay",
        "encoder_checkpoint": str(args.encoder_checkpoint.resolve()),
        "integrated_checkpoint": str(args.integrated_checkpoint.resolve()),
        "encoder_model_info": encoder_info,
        "integrated_model_info": integrated_info,
        "num_samples": len(samples),
        "max_target_tokens": args.max_target_tokens,
        "variants": {
            name: {
                "source": variant.source,
                "mapping": variant.mapping,
                "rms_match": variant.rms_match,
                "visual_route": variant.visual_route,
                "fixed_memory": variant.fixed_memory,
                "position_mode": variant.position_mode,
            }
            for name, variant in VARIANTS.items()
        },
        "summary": summarize(rows),
        "diagnostics": diagnostics,
        "rows": rows,
        "max_cuda_memory_gb": torch.cuda.max_memory_allocated() / 2**30,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2, ensure_ascii=False) + "\n")
    print(json.dumps(result["summary"], indent=2), flush=True)


if __name__ == "__main__":
    main()
