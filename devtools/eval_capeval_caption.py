"""Generate CAPEval captions for one local checkpoint."""

from __future__ import annotations

import argparse
import json
import re
import statistics
from pathlib import Path
from typing import Any

from caption_output_provenance import bind_caption_output
from PIL import Image

from vlm.inference.eval import generate_response, load_model, resolve_conv_mode

DEFAULT_QUERY = "Analyze the image in a comprehensive and detailed manner."


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--images-dir", type=Path, required=True)
    parser.add_argument("--checklist-jsonl", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--max-new-tokens", type=int, default=1024)
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument(
        "--disable-reader-layers",
        default="",
        help="Comma-separated 1-based reader O layers; diagnostic only",
    )
    return parser.parse_args()


def write_json(path: Path, value: Any) -> None:
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2, ensure_ascii=False, default=str) + "\n")
    temporary.replace(path)


def load_filenames(path: Path) -> list[str]:
    filenames = []
    with path.open(encoding="utf-8") as source:
        for line in source:
            if not line.strip():
                continue
            row = json.loads(line)
            filename = str(row.get("img_path") or "").strip()
            if not filename:
                raise ValueError("CAPEval checklist row is missing img_path")
            filenames.append(filename)
    if len(filenames) != len(set(filenames)):
        raise ValueError("CAPEval checklist contains duplicate image filenames")
    return filenames


def main() -> None:
    args = parse_args()
    if args.max_new_tokens < 1 or args.limit < 0:
        raise ValueError("max-new-tokens must be positive and limit must be non-negative")
    filenames = load_filenames(args.checklist_jsonl)
    if args.limit:
        filenames = filenames[: args.limit]
    missing = [name for name in filenames if not (args.images_dir / name).is_file()]
    if missing:
        raise FileNotFoundError(f"CAPEval is missing {len(missing)} image(s): {missing[:3]}")

    args.output.parent.mkdir(parents=True, exist_ok=True)
    disabled = [int(x) for x in args.disable_reader_layers.split(",") if x]
    if len(set(disabled)) != len(disabled) or any(x < 1 for x in disabled):
        raise ValueError("disabled reader layers must be unique positive integers")
    intervention_path = args.output.with_suffix(".intervention.json")
    intervention = {
        "checkpoint": str(args.checkpoint.resolve()),
        "disabled_reader_layers": disabled,
    }
    if intervention_path.exists():
        if json.loads(intervention_path.read_text()) != intervention:
            raise ValueError("existing captions use a different reader intervention")
    elif disabled and args.output.exists():
        raise ValueError(
            "cannot append ablated captions to an output without intervention provenance"
        )
    if disabled:
        write_json(intervention_path, intervention)
    bind_caption_output(
        args.output,
        args.checkpoint,
        {"max_new_tokens": args.max_new_tokens, "disabled_reader_layers": disabled},
    )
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
    plain_caption_terminal = str(getattr(model.config, "plain_caption_terminal", "newline"))
    if conv_mode == "plain" and plain_caption_terminal not in ("eos", "newline"):
        raise ValueError(
            "checkpoint plain_caption_terminal must be 'eos' or 'newline', "
            f"got {plain_caption_terminal!r}"
        )
    legacy_plain_terminal = conv_mode == "plain" and plain_caption_terminal == "newline"
    # All current caption checkpoints use the plain template, which discards
    # human query text. Preserve that native image-only inference protocol.
    query = "" if conv_mode == "plain" else DEFAULT_QUERY

    handles = []
    if disabled:
        from caption_conditional_reader_causal_audit import reader_modules

        modules = reader_modules(model)
        if max(disabled) > len(modules):
            raise ValueError("disabled reader layer exceeds model depth")
        for layer in disabled:
            handles.append(
                modules[layer - 1].register_forward_hook(
                    lambda _module, _args, output: output * 0.0
                )
            )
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
                # The recap targets contain internal paragraph newlines. The
                # legacy plain-template default stops at the first newline,
                # which would silently score only the first generated paragraph.
                # EOS-trained checkpoints instead use their natural terminal.
                stop_strings=[] if legacy_plain_terminal else None,
            ).strip()
            if legacy_plain_terminal:
                # Internal recap paragraphs use double newlines, while training
                # appends one terminal newline as the plain-template separator.
                # Generation has no distinct EOS after that separator, so it can
                # continue out of distribution. Keep content through the first
                # standalone newline and discard that unconstrained continuation.
                caption = re.split(r"(?<!\n)\n(?!\n)", caption, maxsplit=1)[0].strip()
            if not caption:
                raise ValueError(f"checkpoint generated an empty caption for {filename}")
            captions[filename] = caption
            write_json(args.output, captions)
            print(f"[{index}/{len(filenames)}] {filename}: {caption[:160]}", flush=True)
    finally:
        for handle in handles:
            handle.remove()
        write_json(args.output, captions)

    if set(captions) != set(filenames):
        raise RuntimeError(f"generated {len(captions)} of {len(filenames)} CAPEval captions")
    word_counts = [len(caption.split()) for caption in captions.values()]
    metadata = {
        "benchmark": "CAPEval",
        "checkpoint": str(args.checkpoint.resolve()),
        "checklist_jsonl": str(args.checklist_jsonl.resolve()),
        "images_dir": str(args.images_dir.resolve()),
        "num_images": len(captions),
        "disabled_reader_layers": disabled,
        "conversation_mode": conv_mode,
        "plain_caption_terminal": plain_caption_terminal if conv_mode == "plain" else None,
        "requested_query": DEFAULT_QUERY,
        "effective_query": query,
        "plain_template_drops_query_text": conv_mode == "plain",
        "decoding": {
            "do_sample": False,
            "temperature": 0.0,
            "max_new_tokens": args.max_new_tokens,
            "stop_strings": [] if legacy_plain_terminal else None,
            "plain_terminal_separator_postprocess": legacy_plain_terminal,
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
