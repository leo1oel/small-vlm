"""Generate CAPEval captions for one local checkpoint.

--self-distill-path two_pass captions with a self-distilled (Arm S) checkpoint's two-pass
path (vlm.inference.eval.set_self_distill_eval_path): the prefill runs the single pass,
then the second pass over its final image rows, and every decode step reads that
second pass's cache.

--read-cut captions under E1's prefix/suffix text-query -> image-key cut
(devtools/read_cut.py), armed on generate with ReadCut.model_forward so the cut holds
over the prefill and every cached decode step. Unset, the committed path runs bit for
bit. A cut's captions get their own output path: the cut is part of the output's
provenance binding, so they cannot be appended to an intact run's file.
"""

from __future__ import annotations

import argparse
import json
import re
import statistics
from pathlib import Path
from typing import Any

from caption_output_provenance import bind_caption_output
from eval_workers import ItemPool, default_workers
from PIL import Image
from read_cut import add_arguments as add_read_cut_arguments
from read_cut import install_from_args as install_read_cut

from vlm.inference.eval import (
    SELF_DISTILL_PATHS,
    generate_response,
    load_model,
    resolve_conv_mode,
    set_self_distill_eval_path,
)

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
        "--workers",
        type=int,
        default=default_workers(),
        help="processes sharing the GPU, one model each (default $VLM_EVAL_WORKERS or 1); "
        "every caption is still generated alone, so the text does not depend on it",
    )
    parser.add_argument(
        "--self-distill-path",
        choices=SELF_DISTILL_PATHS,
        default="single",
        help="caption with a self-distilled model's single pass (inference) or two-pass path",
    )
    parser.add_argument(
        "--disable-reader-layers",
        default="",
        help="Comma-separated 1-based reader O layers; diagnostic only",
    )
    add_read_cut_arguments(parser)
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


def setup_captioner(
    checkpoint: Path,
    disabled: tuple[int, ...],
    self_distill_path: str = "single",
    read_cut: str = "none",
) -> dict[str, Any]:
    """One process's model, with the diagnostic reader-layer ablation hooks installed.

    A read cut is armed for the life of this process (one model, one condition), so
    every caption it generates is cut on its prefill and on each decode step.
    """
    model, processor, model_info = load_model(str(checkpoint), bf16=True)
    set_self_distill_eval_path(model, self_distill_path)
    cut = install_read_cut(model, read_cut)
    cut_description = None
    if cut is not None:
        # Armed for the life of this process, which captions one condition and exits.
        cut.arm_model_forward()
        if not cut.armed_on_forward:
            raise RuntimeError("the read cut did not stay armed on the model's forward")
        cut_description = cut.describe()
    conv_mode = resolve_conv_mode(model.config, pretrained=str(checkpoint))
    plain_caption_terminal = str(getattr(model.config, "plain_caption_terminal", "newline"))
    if conv_mode == "plain" and plain_caption_terminal not in ("eos", "newline"):
        raise ValueError(
            "checkpoint plain_caption_terminal must be 'eos' or 'newline', "
            f"got {plain_caption_terminal!r}"
        )
    if disabled:
        from caption_conditional_reader_causal_audit import reader_modules

        modules = reader_modules(model)
        if max(disabled) > len(modules):
            raise ValueError("disabled reader layer exceeds model depth")
        for layer in disabled:
            modules[layer - 1].register_forward_hook(lambda _module, _args, output: output * 0.0)
    return {
        "model": model,
        "processor": processor,
        "model_info": model_info,
        "conv_mode": conv_mode,
        "plain_caption_terminal": plain_caption_terminal,
        # All current caption checkpoints use the plain template, which discards
        # human query text. Preserve that native image-only inference protocol.
        "query": "" if conv_mode == "plain" else DEFAULT_QUERY,
        "read_cut": cut_description,
    }


def captioner_info(
    state: dict[str, Any], _item: None
) -> tuple[str, str, str, dict[str, Any], dict[str, Any] | None]:
    return (
        state["conv_mode"],
        state["plain_caption_terminal"],
        state["query"],
        state["model_info"],
        state["read_cut"],
    )


def caption_image(state: dict[str, Any], item: tuple[Path, int]) -> str:
    """One image's greedy caption, post-processed as the plain template requires."""
    path, max_new_tokens = item
    conv_mode = state["conv_mode"]
    legacy_plain_terminal = conv_mode == "plain" and state["plain_caption_terminal"] == "newline"
    with Image.open(path) as source:
        image = source.convert("RGB")
    caption = generate_response(
        state["model"],
        state["processor"],
        state["query"],
        images=image,
        conv_mode=conv_mode,
        temperature=0.0,
        do_sample=False,
        max_new_tokens=max_new_tokens,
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
        raise ValueError(f"checkpoint generated an empty caption for {path.name}")
    return caption


def main() -> None:
    args = parse_args()
    if args.max_new_tokens < 1 or args.limit < 0 or args.workers < 1:
        raise ValueError(
            "max-new-tokens and workers must be positive and limit must be non-negative"
        )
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
    binding: dict[str, Any] = {
        "max_new_tokens": args.max_new_tokens,
        "disabled_reader_layers": disabled,
    }
    if args.self_distill_path != "single":
        binding["self_distill_path"] = args.self_distill_path
    if args.read_cut != "none":
        binding["read_cut"] = args.read_cut
    bind_caption_output(args.output, args.checkpoint, binding)
    captions: dict[str, str] = {}
    if args.output.is_file():
        captions = json.loads(args.output.read_text())
        unknown = set(captions).difference(filenames)
        if unknown:
            raise ValueError(f"existing output has unknown image keys: {sorted(unknown)[:3]}")
        if not all(isinstance(value, str) and value.strip() for value in captions.values()):
            raise ValueError("existing output contains an empty or non-string caption")

    pending = [name for name in filenames if name not in captions]
    setup = (args.checkpoint, tuple(disabled), args.self_distill_path, args.read_cut)
    with ItemPool(setup_captioner, setup, args.workers) as pool:
        ((_, info),) = pool.map(captioner_info, [None])
        conv_mode, plain_caption_terminal, query, model_info, read_cut = info
        legacy_plain_terminal = conv_mode == "plain" and plain_caption_terminal == "newline"
        try:
            work = [(args.images_dir / name, args.max_new_tokens) for name in pending]
            for name, (_, caption) in zip(pending, pool.map(caption_image, work), strict=True):
                captions[name] = caption
                write_json(args.output, captions)
                index = filenames.index(name) + 1
                print(f"[{index}/{len(filenames)}] {name}: {caption[:160]}", flush=True)
        finally:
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
        "self_distill_path": args.self_distill_path,
        "read_cut": read_cut,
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
