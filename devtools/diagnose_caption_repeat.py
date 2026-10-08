"""Stress repeated mixed-sequence forwards for intermittent SDPA NaNs."""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

import torch
from PIL import Image
from torch.nn.attention import SDPBackend, sdpa_kernel

from vlm.data.dataset import tokenizer_multimodal_token
from vlm.inference.eval import _data_args_from_config, load_model, prepare_media_inputs


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("--image", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--repeats", type=int, default=50)
    parser.add_argument("--text", default="This is a photograph of the image.")
    parser.add_argument("--alternate-text")
    args = parser.parse_args()
    local_rank = int(os.environ.get("LOCAL_RANK", "0"))
    world_size = int(os.environ.get("WORLD_SIZE", "1"))
    if torch.cuda.is_available():
        torch.cuda.set_device(local_rank)

    with Image.open(args.image) as source:
        image = source.convert("RGB")
    model, processor, _ = load_model(
        str(args.checkpoint), bf16=True, attn_implementation="sdpa_xmodal"
    )
    data_args = _data_args_from_config(model.config)
    media = prepare_media_inputs(model, processor, [image], [], data_args)
    ids = tokenizer_multimodal_token(
        data_args.image_token + args.text,
        processor.tokenizer,
        data_args=data_args,
        return_tensors="pt",
    ).unsqueeze(0).to(model.device)
    alternate_ids = None
    if args.alternate_text is not None:
        alternate_ids = tokenizer_multimodal_token(
            data_args.image_token + args.alternate_text,
            processor.tokenizer,
            data_args=data_args,
            return_tensors="pt",
        ).unsqueeze(0).to(model.device)
    rows = []
    for backend in ("default", "math"):
        for repeat in range(args.repeats):
            current_ids = (
                alternate_ids
                if alternate_ids is not None and repeat % 2 == 1
                else ids
            )
            context = sdpa_kernel(SDPBackend.MATH) if backend == "math" else torch.no_grad()
            with torch.inference_mode(), context:
                output = model(
                    input_ids=current_ids,
                    attention_mask=torch.ones_like(current_ids),
                    use_cache=False,
                    **media,
                )
            logits = output.logits
            finite = torch.isfinite(logits)
            rows.append(
                {
                    "backend": backend,
                    "repeat": repeat,
                    "sequence_length": int(current_ids.shape[1]),
                    "finite_fraction": float(finite.float().mean()),
                    "argmax": int(logits[0, -1].argmax()),
                }
            )
    result = {
        "checkpoint": str(args.checkpoint),
        "local_rank": local_rank,
        "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES"),
        "device_name": torch.cuda.get_device_name() if torch.cuda.is_available() else "cpu",
        "rows": rows,
    }
    output = args.output
    if world_size > 1:
        output = output.with_name(f"{output.stem}-rank{local_rank}{output.suffix}")
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result), flush=True)


if __name__ == "__main__":
    main()
