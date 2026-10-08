"""Causally replace only image-derived attention messages in integrated ARM-C.

For the same image and teacher-forced caption prefix, the successful external
ARM-C-encoder VLM supplies the image-only contribution written by attention at
every layer.  On each text query, this script subtracts the integrated model's
exact current image contribution and adds the teacher contribution.  It leaves
image states, text-to-text attention, residual states, FFNs, norms, and all
model parameters untouched.

This is stronger than a low-rank selector experiment: the desired message is
actually present at the interaction boundary by construction.  Therefore the
result tests whether repairing that boundary is sufficient for the integrated
language path under the same prefix, rather than whether a particular adapter
managed to learn the repair.
"""

from __future__ import annotations

import argparse
import gc
import json
from pathlib import Path
from typing import Any

import torch
import torch.nn.functional as F
from attention_bridge_common import PreparedBackboneBatch
from caption_cross_model_intervention import (
    nll_metrics,
    prepare_batch,
    run_backbone,
    validate_geometry,
)
from caption_message_reachability import run_captured
from PIL import Image
from torch import Tensor, nn

from vlm.inference.eval import load_model
from vlm.models.modeling_vlm import (
    AttentionRoutingCapture,
    attention_routing_margin_and_image_message,
)
from vlm.utils import conversation as conversation_lib


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--encoder-checkpoint", type=Path, required=True)
    parser.add_argument("--integrated-checkpoint", type=Path, required=True)
    parser.add_argument("--eval-set-dir", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--max-samples", type=int, default=12)
    parser.add_argument("--max-target-tokens", type=int, default=64)
    return parser.parse_args()


def text_query_indices(batch: PreparedBackboneBatch) -> Tensor:
    valid = batch.attention_mask.bool()
    if valid.ndim != 2:
        raise ValueError(f"expected a 2D pre-backbone mask, got {tuple(valid.shape)}")
    if valid.shape[0] != 1:
        raise ValueError("message intervention currently expects batch size one")
    indices = (valid[0] & ~batch.image_mask[0]).nonzero(as_tuple=True)[0]
    if indices.numel() == 0:
        raise ValueError("sample has no text queries")
    return indices.unsqueeze(0)


def capture_teacher_messages(
    model: Any,
    batch: PreparedBackboneBatch,
    query_indices: Tensor,
) -> list[Tensor]:
    with AttentionRoutingCapture(list(model.model.layers)) as capture:
        run_captured(model, batch, capture)
    messages = []
    with torch.inference_mode():
        for row, layer in zip(capture.layers, model.model.layers, strict=True):
            _, message = attention_routing_margin_and_image_message(
                row,
                layer.self_attn,
                query_indices,
                batch.image_block_ids,
            )
            messages.append(message.detach().clone())
    return messages


class ImageMessageReplacement:
    """Replace the exact text-query <- image-value contribution in every layer."""

    def __init__(
        self,
        model: Any,
        batch: PreparedBackboneBatch,
        query_indices: Tensor,
        teacher_messages: list[Tensor],
    ) -> None:
        if len(teacher_messages) != len(model.model.layers):
            raise ValueError("teacher-message depth differs from recipient depth")
        self.batch = batch
        self.query_indices = query_indices
        self.teacher_messages = teacher_messages
        self.captures: list[dict[str, Any]] = [{} for _ in model.model.layers]
        self.actual_cosines: list[float] = []
        self.actual_rms: list[float] = []
        self.teacher_rms: list[float] = []
        self.handles = []
        for index, layer in enumerate(model.model.layers):
            self.handles.append(
                layer.self_attn.register_forward_pre_hook(
                    self._pre_hook(index), with_kwargs=True
                )
            )
            self.handles.append(
                layer.self_attn.register_forward_hook(self._post_hook(index))
            )

    def _pre_hook(self, index: int):
        def hook(
            module: nn.Module,
            args: tuple[Any, ...],
            kwargs: dict[str, Any],
        ) -> None:
            hidden_states = kwargs.get("hidden_states", args[0] if args else None)
            position_embeddings = kwargs.get(
                "position_embeddings", args[1] if len(args) > 1 else None
            )
            attention_mask = kwargs.get(
                "attention_mask", args[2] if len(args) > 2 else None
            )
            if not isinstance(hidden_states, Tensor) or position_embeddings is None:
                raise RuntimeError("message intervention missed attention inputs")
            override = getattr(module, "_xmodal_mask", None)
            if (
                override is not None
                and attention_mask is not None
                and override.shape[-2:] == attention_mask.shape[-2:]
            ):
                attention_mask = override
            self.captures[index] = {
                "hidden_states": hidden_states,
                "position_embeddings": position_embeddings,
                "attention_mask": attention_mask,
            }

        return hook

    def _post_hook(self, index: int):
        def hook(_module: nn.Module, _args: tuple[Any, ...], output: Any) -> Any:
            attention = _module
            _, actual = attention_routing_margin_and_image_message(
                self.captures[index],
                attention,
                self.query_indices,
                self.batch.image_block_ids,
            )
            teacher = self.teacher_messages[index].to(
                device=actual.device, dtype=actual.dtype
            )
            actual_flat = actual.float().flatten(0, -2)
            teacher_flat = teacher.float().flatten(0, -2)
            self.actual_cosines.append(
                float(F.cosine_similarity(actual_flat, teacher_flat, dim=-1).mean())
            )
            self.actual_rms.append(float(actual_flat.square().mean().sqrt()))
            self.teacher_rms.append(float(teacher_flat.square().mean().sqrt()))

            value = output[0] if isinstance(output, tuple) else output
            if not isinstance(value, Tensor):
                raise RuntimeError("attention did not return a tensor")
            replaced = value.clone()
            for batch_index in range(replaced.shape[0]):
                indices = self.query_indices[batch_index]
                replaced[batch_index, indices] += teacher[batch_index] - actual[batch_index]
            if isinstance(output, tuple):
                return (replaced, *output[1:])
            return replaced

        return hook

    def close(self) -> None:
        for handle in self.handles:
            handle.remove()
        self.handles.clear()


def run_with_teacher_messages(
    model: Any,
    batch: PreparedBackboneBatch,
    query_indices: Tensor,
    teacher_messages: list[Tensor],
) -> tuple[Any, dict[str, float]]:
    hooks = ImageMessageReplacement(model, batch, query_indices, teacher_messages)
    try:
        snapshot = run_backbone(model, batch)
    finally:
        hooks.close()
    return snapshot, {
        "actual_teacher_cosine": sum(hooks.actual_cosines) / len(hooks.actual_cosines),
        "actual_rms": sum(hooks.actual_rms) / len(hooks.actual_rms),
        "teacher_rms": sum(hooks.teacher_rms) / len(hooks.teacher_rms),
        "post_replacement_cosine": 1.0,
    }


def mean(values: list[float]) -> float:
    return sum(values) / len(values)


def summarize(rows: list[dict[str, Any]]) -> dict[str, Any]:
    result: dict[str, Any] = {}
    for variant in ("baseline", "teacher_image_message_all_layers"):
        result[variant] = {}
        selected = [row for row in rows if row["variant"] == variant]
        for metric in ("all", "first_1", "first_8", "text_queries"):
            correct = mean(
                [row["nll"][metric] for row in selected if row["condition"] == "correct"]
            )
            shuffled = mean(
                [row["nll"][metric] for row in selected if row["condition"] == "shuffled"]
            )
            result[variant][metric] = {
                "correct": correct,
                "shuffled": shuffled,
                "shuffled_minus_correct": shuffled - correct,
            }
    diagnostics = [
        row["message_diagnostics"]
        for row in rows
        if row["variant"] == "teacher_image_message_all_layers"
        and row["condition"] == "correct"
    ]
    result["message_diagnostics"] = {
        key: mean([row[key] for row in diagnostics]) for key in diagnostics[0]
    }
    return result


def main() -> None:
    args = parse_args()
    if args.max_samples < 2 or args.max_target_tokens < 8:
        raise ValueError("need at least two samples and eight target tokens")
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

    rows = []
    try:
        for sample_index, sample in enumerate(samples):
            for condition, image in (
                ("correct", images[sample_index]),
                ("shuffled", images[(sample_index + 1) % len(images)]),
            ):
                encoder_batch, encoder_ids, encoder_labels = prepare_batch(
                    encoder,
                    encoder_processor,
                    image,
                    sample["reference"],
                    args.max_target_tokens,
                )
                integrated_batch, integrated_ids, integrated_labels = prepare_batch(
                    integrated,
                    integrated_processor,
                    image,
                    sample["reference"],
                    args.max_target_tokens,
                )
                validate_geometry(
                    encoder_batch,
                    integrated_batch,
                    encoder_ids,
                    integrated_ids,
                    encoder_labels,
                    integrated_labels,
                )
                queries = text_query_indices(integrated_batch)
                teacher_messages = capture_teacher_messages(
                    encoder, encoder_batch, queries
                )
                baseline = run_backbone(integrated, integrated_batch)
                intervened, diagnostics = run_with_teacher_messages(
                    integrated,
                    integrated_batch,
                    queries,
                    teacher_messages,
                )
                rows.extend(
                    (
                        {
                            "key": sample["key"],
                            "condition": condition,
                            "variant": "baseline",
                            "nll": nll_metrics(integrated, baseline, integrated_batch),
                        },
                        {
                            "key": sample["key"],
                            "condition": condition,
                            "variant": "teacher_image_message_all_layers",
                            "nll": nll_metrics(integrated, intervened, integrated_batch),
                            "message_diagnostics": diagnostics,
                        },
                    )
                )
            print(f"[{sample_index + 1:02d}/{len(samples):02d}] {sample['key']}", flush=True)

        result = {
            "encoder_checkpoint": str(args.encoder_checkpoint.resolve()),
            "integrated_checkpoint": str(args.integrated_checkpoint.resolve()),
            "encoder_model_info": encoder_info,
            "integrated_model_info": integrated_info,
            "num_samples": len(samples),
            "max_target_tokens": args.max_target_tokens,
            "summary": summarize(rows),
            "rows": rows,
            "max_cuda_memory_gb": torch.cuda.max_memory_allocated() / 2**30,
        }
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(result, indent=2) + "\n")
        print(json.dumps(result["summary"], indent=2), flush=True)
        print(f"output={args.output}", flush=True)
    finally:
        del encoder, integrated
        gc.collect()
        torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
