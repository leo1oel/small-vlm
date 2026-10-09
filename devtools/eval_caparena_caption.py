"""Generate the official CapArena-Auto caption JSON for one checkpoint."""

from __future__ import annotations

import argparse
import json
import statistics
from pathlib import Path
from typing import Any

from caption_output_provenance import bind_caption_output
from PIL import Image

from vlm.inference.eval import generate_response, load_model, resolve_conv_mode

DEFAULT_QUERY = "Describe this image in detail."


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--images-dir", type=Path, required=True)
    parser.add_argument("--benchmark-json", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--max-new-tokens", type=int, default=512)
    parser.add_argument("--limit", type=int, default=0)
    return parser.parse_args()


def write_json(path: Path, value: Any) -> None:
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2, ensure_ascii=False, default=str) + "\n")
    temporary.replace(path)


def main() -> None:
    args = parse_args()
    if args.max_new_tokens < 1 or args.limit < 0:
        raise ValueError("max-new-tokens must be positive and limit must be non-negative")
    benchmark = json.loads(args.benchmark_json.read_text())
    filenames = list(benchmark)
    if args.limit:
        filenames = filenames[: args.limit]
    if len(filenames) != len(set(filenames)):
        raise ValueError("CapArena metadata contains duplicate image filenames")
    missing = [name for name in filenames if not (args.images_dir / name).is_file()]
    if missing:
        raise FileNotFoundError(f"CapArena is missing {len(missing)} image(s): {missing[:3]}")

    args.output.parent.mkdir(parents=True, exist_ok=True)
    bind_caption_output(args.output, args.checkpoint, {"max_new_tokens": args.max_new_tokens})
    captions: dict[str, str] = {}
    if args.output.is_file():
        captions = json.loads(args.output.read_text())
        unknown = set(captions).difference(filenames)
        if unknown:
            raise ValueError(f"existing output has unknown image keys: {sorted(unknown)[:3]}")
        if not all(isinstance(value, str) and value.strip() for value in captions.values()):
            raise ValueError("existing output contains an empty or non-string caption")

    model, processor, model_info = load_model(str(args.checkpoint), bf16=True)
    conv_mode = resolve_conv_mode(model.config, pretrained=str(args.checkpoint))
    # These caption-pretrained checkpoints use the plain template, which drops
    # human query text by construction. Use their native image-only prompt
    # rather than pretending the CapArena wording reaches the model.
    query = "" if conv_mode == "plain" else DEFAULT_QUERY

    try:
        for index, filename in enumerate(filenames, start=1):
            if filename in captions:
                continue
            with Image.open(args.images_dir / filename) as source:
                image = source.convert("RGB")
            caption = generate_response(
                model,
                processor,
                query,
                images=image,
                conv_mode=conv_mode,
                temperature=0.0,
                do_sample=False,
                max_new_tokens=args.max_new_tokens,
            ).strip()
            if not caption:
                raise ValueError(f"checkpoint generated an empty caption for {filename}")
            captions[filename] = caption
            write_json(args.output, captions)
            print(f"[{index}/{len(filenames)}] {filename}: {caption[:160]}", flush=True)
    finally:
        write_json(args.output, captions)

    if set(captions) != set(filenames):
        raise RuntimeError(f"generated {len(captions)} of {len(filenames)} CapArena captions")
    word_counts = [len(caption.split()) for caption in captions.values()]
    metadata = {
        "checkpoint": str(args.checkpoint.resolve()),
        "benchmark_json": str(args.benchmark_json.resolve()),
        "images_dir": str(args.images_dir.resolve()),
        "num_images": len(captions),
        "conversation_mode": conv_mode,
        "requested_query": DEFAULT_QUERY,
        "effective_query": query,
        "plain_template_drops_query_text": conv_mode == "plain",
        "decoding": {
            "do_sample": False,
            "temperature": 0.0,
            "max_new_tokens": args.max_new_tokens,
        },
        "caption_words": {
            "mean": statistics.fmean(word_counts),
            "min": min(word_counts),
            "max": max(word_counts),
        },
        "model_info": model_info,
    }
    write_json(args.output.with_suffix(".metadata.json"), metadata)


if __name__ == "__main__":
    main()
