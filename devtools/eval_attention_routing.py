"""Evaluate teacher/student text-to-image attention routing on the fixed recap set."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch
from eval_language_anchor import padded_caption_batch
from eval_recap_caption import prepare_eval_set
from PIL import Image

from vlm.inference.eval import _data_args_from_config, load_model, prepare_media_inputs
from vlm.train.vlm_trainer import reduce_counted_components
from vlm.utils import conversation as conversation_lib
from vlm.vlm import attach_attention_routing_teacher


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("--teacher-checkpoint", type=Path, required=True)
    parser.add_argument("--eval-set-dir", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--caption-max-words", type=int, default=24)
    parser.add_argument("--max-queries", type=int, default=16)
    parser.add_argument("--message-weight", type=float, default=0.0)
    parser.add_argument("--message-content-weight", type=float, default=0.0)
    parser.add_argument("--message-content-centered", action="store_true")
    parser.add_argument("--message-content-vector-weight", type=float, default=0.0)
    parser.add_argument("--message-content-target-scale", type=float, default=1.0)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    samples = prepare_eval_set(
        args.eval_set_dir,
        "encoder-recap-clean-v1-000704.tar",
        [17, 331, 702, 1229, 1804, 2477, 3188, 3901, 4544, 5260, 5893, 6301],
    )
    model, processor, model_info = load_model(str(args.checkpoint), bf16=True)
    conversation_lib.default_conversation = conversation_lib.conv_templates["plain"]

    # Activate only the routing diagnostics. The checkpoint's caption CE is
    # still evaluated to construct the same teacher-forced query positions, but
    # no other auxiliary teacher or train-time regularizer is needed.
    model.config.attention_routing_distill = True
    model.config.attention_routing_distill_weight = 1.0
    model.config.attention_routing_teacher_checkpoint = str(args.teacher_checkpoint)
    model.config.attention_routing_distill_max_queries = args.max_queries
    model.config.attention_routing_message_weight = args.message_weight
    model.config.attention_routing_message_content_weight = args.message_content_weight
    model.config.attention_routing_message_content_centered = args.message_content_centered
    model.config.attention_routing_message_content_vector_weight = (
        args.message_content_vector_weight
    )
    model.config.attention_routing_message_content_target_scale = (
        args.message_content_target_scale
    )
    model.config.attention_routing_distribution_weight = 1.0
    model.config.attention_routing_logit_weight = 0.0
    model.config.vision_distill_continue_weight = 0.0
    model.config.visual_distill_weight = 0.0
    model.config.behavior_distill_weight = 0.0
    model.config.kv_interface_weight = 0.0
    model.config.language_anchor_weight = 0.0
    model.config.grounding_weight = 0.0
    model.config.loss_chunk_size = 256
    for parameter in model.parameters():
        parameter.requires_grad_(False)
    model.train()
    attach_attention_routing_teacher(model)

    references = [str(sample["reference"]) for sample in samples]
    input_ids, labels, attention_mask, captions = padded_caption_batch(
        model, processor, references, args.caption_max_words
    )
    images = []
    for sample in samples:
        with Image.open(args.eval_set_dir / sample["image"]) as image:
            images.append(image.convert("RGB"))
    media = prepare_media_inputs(
        model,
        processor,
        images,
        [],
        _data_args_from_config(model.config),
    )
    device = model.device
    with torch.no_grad():
        outputs = model(
            input_ids=input_ids.to(device),
            labels=labels.to(device),
            attention_mask=attention_mask.to(device),
            use_cache=False,
            **media,
        )
    if outputs.loss is None or not torch.isfinite(outputs.loss):
        raise ValueError(f"non-finite attention-routing probe loss: {outputs.loss}")
    components = getattr(model, "_last_ce_components", None)
    if not components:
        raise RuntimeError("attention-routing probe produced no components")
    reduced = reduce_counted_components(components, world_size=1)
    metrics = {
        key: float(value.detach().cpu())
        for key, value in reduced.items()
        if key.startswith("attention_routing")
    }
    if "attention_routing_distribution_kl" not in metrics:
        raise RuntimeError("attention-routing probe produced no conditional distribution KL")
    if args.message_weight > 0.0 and "attention_routing_message_cosine" not in metrics:
        raise RuntimeError("attention-routing probe produced no message-alignment metrics")
    if (
        args.message_content_weight > 0.0
        and "attention_routing_message_content_cosine" not in metrics
    ):
        raise RuntimeError("attention-routing probe produced no content-message metrics")

    result = {
        "checkpoint": str(args.checkpoint),
        "teacher_checkpoint": str(args.teacher_checkpoint),
        "model_info": model_info,
        "selection_kind": "fixed 12-image recap functionality set; not guaranteed held out",
        "caption_max_words": args.caption_max_words,
        "max_queries": args.max_queries,
        "message_weight": args.message_weight,
        "message_content_weight": args.message_content_weight,
        "message_content_centered": args.message_content_centered,
        "message_content_vector_weight": args.message_content_vector_weight,
        "message_content_target_scale": args.message_content_target_scale,
        "captions": [
            {"key": sample["key"], "concise_caption": caption}
            for sample, caption in zip(samples, captions, strict=True)
        ],
        "metrics": metrics,
        "max_cuda_memory_gb": torch.cuda.max_memory_allocated() / 2**30,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2, ensure_ascii=False) + "\n")
    print(json.dumps(metrics, indent=2), flush=True)
    print(f"output={args.output}", flush=True)


if __name__ == "__main__":
    main()
