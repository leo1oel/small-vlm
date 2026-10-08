"""Measure whether ARM-C image values can reproduce a readable teacher message.

For fixed caption prefixes, this computes two progressively looser oracle upper
bounds at every decoder layer while keeping the student's image K/V/O tensors
fixed:

1. ``free_q`` optimizes an independent post-RoPE query vector per head/query.
2. ``free_weights`` directly optimizes each head's image mass and conditional
   distribution over image values.

If free Q fails but free weights succeeds, Q/K geometry is the bottleneck.  If
even free weights fails, the successful encoder VLM's message is outside the
student image-value/O-projection convex set, so query adaptation alone cannot
establish the desired read interface.
"""

from __future__ import annotations

import argparse
import gc
import json
from pathlib import Path
from typing import Any

import torch
import torch.nn.functional as F
from attention_bridge_common import PreparedBackboneBatch, prepare_backbone_batch
from PIL import Image
from torch import Tensor, nn
from transformers.models.qwen3.modeling_qwen3 import apply_rotary_pos_emb, repeat_kv

from vlm.data.dataset import preprocess
from vlm.inference.eval import _data_args_from_config, load_model, prepare_media_inputs
from vlm.models.gen_rope import build_mixed_mrope_position_ids
from vlm.models.modeling_vlm import (
    AttentionRoutingCapture,
    _attention_query_logits,
    attention_routing_margin_and_image_message,
    caption_routing_query_indices,
)
from vlm.utils import conversation as conversation_lib


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--student", type=Path, required=True)
    parser.add_argument("--teacher", type=Path, required=True)
    parser.add_argument("--eval-set-dir", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--max-samples", type=int, default=2)
    parser.add_argument("--max-queries", type=int, default=4)
    parser.add_argument("--steps", type=int, default=150)
    parser.add_argument("--learning-rate", type=float, default=0.1)
    return parser.parse_args()


def reference_inputs(
    model: Any, processor: Any, reference: str
) -> tuple[Tensor, Tensor]:
    data_args = _data_args_from_config(model.config)
    encoded = preprocess(
        [[{"from": "human", "value": data_args.image_token}, {"from": "gpt", "value": reference}]],
        processor.tokenizer,
        data_args,
        has_image=True,
    )
    return (
        encoded["input_ids"][0].unsqueeze(0).to(model.device),
        encoded["labels"][0].unsqueeze(0).to(model.device),
    )


def prepare_sample(
    model: Any, processor: Any, image: Image.Image, reference: str
) -> PreparedBackboneBatch:
    input_ids, labels = reference_inputs(model, processor, reference)
    media = prepare_media_inputs(
        model,
        processor,
        [image],
        [],
        _data_args_from_config(model.config),
    )
    return prepare_backbone_batch(
        model,
        input_ids,
        torch.ones_like(input_ids),
        labels,
        media,
    )


def run_captured(
    model: Any, batch: PreparedBackboneBatch, capture: AttentionRoutingCapture
) -> None:
    mask: Tensor = batch.attention_mask
    mode = str(getattr(model.config, "cross_modal_mask_mode", "none") or "none")
    if mode != "none":
        mask = model.install_xmodal_masks(
            batch.attention_mask,
            batch.image_block_ids,
            batch.labels,
            None,
        )

    mrope = None
    if bool(getattr(model.config, "vision_distill_transplant", False)):
        if batch.image_position_ids is None:
            raise ValueError("integrated ARM-C model requires image positions")
        scalar = batch.attention_mask.long().cumsum(-1).sub(1).clamp_min(0)
        mrope = build_mixed_mrope_position_ids(
            scalar,
            batch.image_block_ids,
            batch.image_position_ids,
        )

    model._set_visual_mask(batch.image_mask.unsqueeze(-1).to(batch.inputs_embeds.dtype))
    try:
        with torch.inference_mode():
            model.model_forward_with_mrope(
                mrope,
                inputs_embeds=batch.inputs_embeds,
                attention_mask=mask,
                use_cache=False,
                return_dict=True,
            )
    finally:
        model._set_visual_mask(None)
    if any("hidden_states" not in row for row in capture.layers):
        raise RuntimeError("attention hooks did not capture every decoder layer")


def gather_post_rope_queries(
    capture: dict[str, Any], attention: nn.Module, query_indices: Tensor
) -> Tensor:
    hidden = capture["hidden_states"]
    batch, length, _ = hidden.shape
    head_dim = int(attention.head_dim)
    q = attention.q_norm(attention.q_proj(hidden).view(batch, length, -1, head_dim))
    q = q.gather(
        1,
        query_indices[..., None, None].expand(
            batch, query_indices.shape[1], q.shape[2], q.shape[3]
        ),
    ).transpose(1, 2)
    cos, sin = capture["position_embeddings"]
    if cos.shape[0] == 1 and batch > 1:
        cos = cos.expand(batch, -1, -1)
        sin = sin.expand(batch, -1, -1)
    q_cos = cos.gather(1, query_indices[..., None].expand(batch, -1, cos.shape[-1]))
    q_sin = sin.gather(1, query_indices[..., None].expand(batch, -1, sin.shape[-1]))
    q, _ = apply_rotary_pos_emb(q, q, q_cos, q_sin)
    return q.float()


def post_rope_keys_and_values(
    capture: dict[str, Any], attention: nn.Module
) -> tuple[Tensor, Tensor]:
    hidden = capture["hidden_states"]
    batch, length, _ = hidden.shape
    head_dim = int(attention.head_dim)
    k = attention.k_norm(attention.k_proj(hidden).view(batch, length, -1, head_dim)).transpose(
        1, 2
    )
    cos, sin = capture["position_embeddings"]
    _, k = apply_rotary_pos_emb(k, k, cos.to(k.device), sin.to(k.device))
    k = repeat_kv(k, int(attention.num_key_value_groups)).float()
    v = attention.v_proj(hidden).view(batch, length, -1, head_dim).transpose(1, 2)
    v = repeat_kv(v, int(attention.num_key_value_groups)).float()
    return k, v


def message_metrics(message: Tensor, target: Tensor) -> dict[str, float]:
    rows = message.float().flatten(0, -2)
    targets = target.float().flatten(0, -2)
    cosine = F.cosine_similarity(rows, targets, dim=-1, eps=1e-6)
    return {
        "cosine": float(cosine.mean()),
        "cosine_min": float(cosine.min()),
        "message_rms": float(rows.square().mean(dim=-1).sqrt().mean()),
        "teacher_rms": float(targets.square().mean(dim=-1).sqrt().mean()),
    }


def message_loss(message: Tensor, target: Tensor) -> Tensor:
    rows = message.float().flatten(0, -2)
    targets = target.float().flatten(0, -2)
    direction = 1.0 - F.cosine_similarity(rows, targets, dim=-1, eps=1e-6)
    rms = torch.linalg.vector_norm(rows, dim=-1) / rows.shape[-1] ** 0.5
    target_rms = torch.linalg.vector_norm(targets, dim=-1) / targets.shape[-1] ** 0.5
    amplitude = F.huber_loss(
        (rms + 1e-3).log() - (target_rms + 1e-3).log(),
        torch.zeros_like(rms),
        reduction="none",
    )
    return (direction + 0.25 * amplitude).mean()


def output_message(
    head_message: Tensor,
    output_weight: Tensor,
    adapter: tuple[Tensor, Tensor, float, float] | None = None,
) -> Tensor:
    batch, heads, queries, head_dim = head_message.shape
    merged = head_message.transpose(1, 2).reshape(batch, queries, heads * head_dim)
    message = F.linear(merged, output_weight.float(), bias=None)
    if adapter is not None:
        a_weight, b_weight, scaling, gate = adapter
        message = message + F.linear(
            F.linear(merged, a_weight, bias=None), b_weight, bias=None
        ) * float(scaling)
        message = message * float(gate)
    return message


def message_from_logits(
    logits: Tensor,
    allowed: Tensor,
    image: Tensor,
    values: Tensor,
    output_weight: Tensor,
    adapter: tuple[Tensor, Tensor, float, float] | None = None,
) -> Tensor:
    weights = torch.softmax(logits.masked_fill(~allowed, -1e30), dim=-1)
    return output_message(torch.matmul(weights * image, values), output_weight, adapter)


def optimize_free_q(
    initial_q: Tensor,
    keys: Tensor,
    values: Tensor,
    allowed: Tensor,
    image: Tensor,
    output_weight: Tensor,
    target: Tensor,
    *,
    adapter: tuple[Tensor, Tensor, float, float] | None,
    scaling: float,
    steps: int,
    learning_rate: float,
) -> Tensor:
    query = nn.Parameter(initial_q.detach().clone())
    optimizer = torch.optim.Adam([query], lr=learning_rate)
    for _ in range(steps):
        optimizer.zero_grad(set_to_none=True)
        logits = torch.matmul(query, keys.transpose(2, 3)) * scaling
        message = message_from_logits(
            logits, allowed, image, values, output_weight, adapter
        )
        message_loss(message, target).backward()
        optimizer.step()
    with torch.no_grad():
        logits = torch.matmul(query, keys.transpose(2, 3)) * scaling
        return message_from_logits(logits, allowed, image, values, output_weight, adapter)


def optimize_free_weights(
    initial_logits: Tensor,
    allowed: Tensor,
    image: Tensor,
    values: Tensor,
    output_weight: Tensor,
    target: Tensor,
    *,
    adapter: tuple[Tensor, Tensor, float, float] | None,
    steps: int,
    learning_rate: float,
) -> Tensor:
    initial_weights = torch.softmax(initial_logits.masked_fill(~allowed, -1e30), dim=-1)
    image_key = image[0, 0, 0]
    image_weights = initial_weights[..., image_key]
    initial_mass = image_weights.sum(dim=-1).clamp(1e-4, 1.0 - 1e-4)
    conditional = image_weights / initial_mass.unsqueeze(-1)
    conditional_logits = nn.Parameter(conditional.clamp_min(1e-12).log())
    mass_logits = nn.Parameter(torch.logit(initial_mass))
    optimizer = torch.optim.Adam([conditional_logits, mass_logits], lr=learning_rate)
    image_values = values[..., image_key, :]
    for _ in range(steps):
        optimizer.zero_grad(set_to_none=True)
        weights = conditional_logits.softmax(dim=-1) * mass_logits.sigmoid().unsqueeze(-1)
        message = output_message(
            torch.matmul(weights, image_values), output_weight, adapter
        )
        message_loss(message, target).backward()
        optimizer.step()
    with torch.no_grad():
        weights = conditional_logits.softmax(dim=-1) * mass_logits.sigmoid().unsqueeze(-1)
        return output_message(torch.matmul(weights, image_values), output_weight, adapter)


def evaluate_sample(
    student: Any,
    student_processor: Any,
    teacher: Any,
    teacher_processor: Any,
    image: Image.Image,
    reference: str,
    *,
    max_queries: int,
    steps: int,
    learning_rate: float,
) -> list[dict[str, Any]]:
    student_batch = prepare_sample(student, student_processor, image, reference)
    teacher_batch = prepare_sample(teacher, teacher_processor, image, reference)
    if not torch.equal(student_batch.image_block_ids, teacher_batch.image_block_ids):
        raise ValueError("student and teacher image-token geometry differs")
    if student_batch.labels is None or teacher_batch.labels is None:
        raise RuntimeError("caption reachability requires spliced labels")
    query_indices, valid = caption_routing_query_indices(
        student_batch.labels,
        student_batch.image_block_ids,
        ignore_index=int(getattr(student.config, "ignore_index", -100)),
        max_queries_per_sample=max_queries,
    )
    teacher_indices, teacher_valid = caption_routing_query_indices(
        teacher_batch.labels,
        teacher_batch.image_block_ids,
        ignore_index=int(getattr(teacher.config, "ignore_index", -100)),
        max_queries_per_sample=max_queries,
    )
    if not torch.equal(query_indices, teacher_indices) or not torch.equal(valid, teacher_valid):
        raise ValueError("student and teacher selected different caption queries")
    if not bool(valid.all()):
        raise ValueError("single-sample caption query selection unexpectedly padded")

    with AttentionRoutingCapture(list(student.model.layers)) as student_capture:
        run_captured(student, student_batch, student_capture)
    with AttentionRoutingCapture(list(teacher.model.layers)) as teacher_capture:
        run_captured(teacher, teacher_batch, teacher_capture)

    rows = []
    for layer_index, (student_row, teacher_row) in enumerate(
        zip(student_capture.layers, teacher_capture.layers, strict=True)
    ):
        student_attention = student.model.layers[layer_index].self_attn
        teacher_attention = teacher.model.layers[layer_index].self_attn
        with torch.no_grad():
            actual_logits, allowed, image_mask = _attention_query_logits(
                student_row,
                student_attention,
                query_indices,
                student_batch.image_block_ids,
            )
            _, target = attention_routing_margin_and_image_message(
                teacher_row,
                teacher_attention,
                teacher_indices,
                teacher_batch.image_block_ids,
            )
            keys, values = post_rope_keys_and_values(student_row, student_attention)
            initial_q = gather_post_rope_queries(student_row, student_attention, query_indices)
            output_weight = student_attention.o_proj.weight.detach().float()
            adapter = None
            if hasattr(student_attention, "cross_modal_value_A"):
                adapter = (
                    student_attention.cross_modal_value_A.weight.detach().float(),
                    student_attention.cross_modal_value_B.weight.detach().float(),
                    float(student_attention.cross_modal_value_scaling),
                    float(
                        getattr(
                            student_attention,
                            "cross_modal_value_log_gate",
                            torch.zeros(()),
                        )
                        .detach()
                        .float()
                        .exp()
                    ),
                )
            actual = message_from_logits(
                actual_logits.float(), allowed, image_mask, values, output_weight, adapter
            )
        free_q = optimize_free_q(
            initial_q,
            keys,
            values,
            allowed,
            image_mask,
            output_weight,
            target.float(),
            adapter=adapter,
            scaling=float(student_attention.scaling),
            steps=steps,
            learning_rate=learning_rate,
        )
        free_weights = optimize_free_weights(
            actual_logits.float(),
            allowed,
            image_mask,
            values,
            output_weight,
            target.float(),
            adapter=adapter,
            steps=steps,
            learning_rate=learning_rate,
        )
        rows.append(
            {
                "layer": layer_index + 1,
                "actual": message_metrics(actual, target),
                "free_q": message_metrics(free_q, target),
                "free_weights": message_metrics(free_weights, target),
            }
        )
        print(
            f"layer={layer_index + 1:02d} "
            f"cos={rows[-1]['actual']['cosine']:.3f}/"
            f"{rows[-1]['free_q']['cosine']:.3f}/"
            f"{rows[-1]['free_weights']['cosine']:.3f}",
            flush=True,
        )
    return rows


def aggregate(samples: list[dict[str, Any]]) -> list[dict[str, Any]]:
    depth = len(samples[0]["layers"])
    rows = []
    for layer_index in range(depth):
        row: dict[str, Any] = {"layer": layer_index + 1}
        for oracle in ("actual", "free_q", "free_weights"):
            row[oracle] = {
                key: sum(sample["layers"][layer_index][oracle][key] for sample in samples)
                / len(samples)
                for key in samples[0]["layers"][layer_index][oracle]
            }
        rows.append(row)
    return rows


def main() -> None:
    args = parse_args()
    if args.max_samples < 1 or args.max_queries < 1 or args.steps < 1:
        raise ValueError("sample, query, and optimization counts must be positive")
    conversation_lib.default_conversation = conversation_lib.conv_templates["plain"]
    student, student_processor, _ = load_model(str(args.student), bf16=True)
    teacher, teacher_processor, _ = load_model(str(args.teacher), bf16=True)
    manifest = json.loads((args.eval_set_dir / "manifest.json").read_text())
    sample_results = []
    for sample in manifest["samples"][: args.max_samples]:
        image_path = args.eval_set_dir / sample["image"]
        with Image.open(image_path) as source:
            image = source.convert("RGB")
        layers = evaluate_sample(
            student,
            student_processor,
            teacher,
            teacher_processor,
            image,
            sample["reference"],
            max_queries=args.max_queries,
            steps=args.steps,
            learning_rate=args.learning_rate,
        )
        sample_results.append({"key": sample["key"], "layers": layers})
    result = {
        "student": str(args.student.resolve()),
        "teacher": str(args.teacher.resolve()),
        "max_queries": args.max_queries,
        "optimization_steps": args.steps,
        "learning_rate": args.learning_rate,
        "layers": aggregate(sample_results),
        "samples": sample_results,
        "max_cuda_memory_gb": torch.cuda.max_memory_allocated() / 2**30,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2) + "\n")
    print(f"output={args.output}", flush=True)
    del student, teacher
    gc.collect()
    torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
