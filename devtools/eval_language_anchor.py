"""Measure the language-anchor condition on the fixed 12-image recap set.

This is deliberately separate from caption generation. It asks whether paired
image-token sets are represented in the corresponding frozen-Qwen caption basis
at every layer. A later caption-CE phase is only informative if this condition
first improves over the nearly unaligned initialization.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import torch
from eval_recap_caption import prepare_eval_set
from PIL import Image
from torch.nn.utils.rnn import pad_sequence

from vlm.data.dataset import preprocess
from vlm.data.energon_dataset import concise_caption
from vlm.inference.eval import _data_args_from_config, load_model, prepare_media_inputs
from vlm.utils import conversation as conversation_lib
from vlm.vlm import attach_language_anchor_teacher


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("--eval-set-dir", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--caption-max-words", type=int, default=24)
    return parser.parse_args()


def padded_caption_batch(
    model: Any,
    processor: Any,
    references: list[str],
    max_words: int,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, list[str]]:
    data_args = _data_args_from_config(model.config)
    captions = [concise_caption(reference, max_words) for reference in references]
    sources = [
        [
            {"from": "human", "value": data_args.image_token},
            {"from": "gpt", "value": caption},
        ]
        for caption in captions
    ]
    encoded = preprocess(sources, processor.tokenizer, data_args, has_image=True)
    input_rows = list(encoded["input_ids"])
    label_rows = list(encoded["labels"])
    input_ids = pad_sequence(
        input_rows,
        batch_first=True,
        padding_value=int(processor.tokenizer.pad_token_id),
    )
    labels = pad_sequence(
        label_rows,
        batch_first=True,
        padding_value=int(data_args.ignore_index),
    )
    lengths = torch.tensor([row.shape[0] for row in input_rows])
    attention_mask = torch.arange(input_ids.shape[1])[None] < lengths[:, None]
    return input_ids, labels, attention_mask, captions


def main() -> None:
    args = parse_args()
    samples = prepare_eval_set(
        args.eval_set_dir,
        "encoder-recap-clean-v1-000704.tar",
        [17, 331, 702, 1229, 1804, 2477, 3188, 3901, 4544, 5260, 5893, 6301],
    )
    model, processor, model_info = load_model(str(args.checkpoint), bf16=True)
    conversation_lib.default_conversation = conversation_lib.conv_templates["plain"]
    model.config.language_anchor = True
    model.config.language_anchor_weight = 1.0
    model.config.language_anchor_caption_ce_weight = 0.0
    model.config.language_anchor_temperature = float(
        getattr(model.config, "language_anchor_temperature", 0.07)
    )
    model.config.language_anchor_max_tokens = int(
        getattr(model.config, "language_anchor_max_tokens", 64)
    )
    model.config.language_anchor_teacher_name = str(
        getattr(model.config, "language_anchor_teacher_name", "Qwen/Qwen3-0.6B")
    )
    model.config.language_anchor_excluded_token_ids = sorted(
        {int(token) for token in processor.tokenizer.all_special_ids}
    )
    # The condition probe must not require either visual teacher. It measures
    # the checkpoint as-is and uses only the language teacher attached below.
    model.config.vision_distill_continue_weight = 0.0
    model.config.visual_distill_weight = 0.0
    model.config.behavior_distill_weight = 0.0
    model.config.kv_interface_weight = 0.0
    model.config.attention_routing_distill_weight = 0.0
    model.config.grounding_weight = 0.0
    model.config.loss_chunk_size = 256
    for parameter in model.parameters():
        parameter.requires_grad_(False)
    model.train()
    attach_language_anchor_teacher(model)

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
        raise ValueError(f"non-finite language-anchor probe loss: {outputs.loss}")
    components = getattr(model, "_last_ce_components", None)
    if not components:
        raise RuntimeError("language-anchor probe produced no components")
    metrics = {
        key: float(value.detach().cpu())
        for key, value in components.items()
        if key.startswith("language_anchor")
    }
    result = {
        "checkpoint": str(args.checkpoint),
        "model_info": model_info,
        "selection_kind": "fixed 12-image recap functionality set; not guaranteed held out",
        "caption_max_words": args.caption_max_words,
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
