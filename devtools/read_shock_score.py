"""Score caption CE under image counterfactuals to measure image use.

For each manifest sample (image + reference caption, plain template) the
checkpoint is scored with a full model forward under several conditions, on the
same targets: every caption token after the first plus the EOS terminal (the
text-only input has no row that could predict the first caption token).

Conditions
  image         the real image
  text_blocked  the real image, text-query -> image-key attention removed at
                every layer (cross_modal_text_image_gate = 0); image rows,
                routing and positions are unchanged (image_encoder models only)
  gate=<g>      the real image with text->image attention scaled by g
  text_only     no image at all
  gray          constant 127/255 RGB image of the same size
  shuffled      another sample's image, resized to this image's size

Writes one JSON line per sample with per-condition NLL sums and the shared
target-token count.
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import torch
import torch.nn.functional as F
from PIL import Image

from vlm.data.dataset import preprocess
from vlm.inference.eval import (
    _data_args_from_config,
    load_model,
    prepare_media_inputs,
    resolve_conv_mode,
)
from vlm.utils import conversation as conversation_lib


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--eval-dir", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--conditions", default="image,text_blocked,text_only,gray,shuffled")
    parser.add_argument("--gates", default="", help="comma-separated gates in (0, 1)")
    parser.add_argument(
        "--base-gate",
        type=float,
        default=None,
        help="gate used for image/gray/shuffled; default: the checkpoint's saved gate",
    )
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--max-caption-tokens", type=int, default=0)
    parser.add_argument("--bf16", action="store_true")
    return parser.parse_args()


def caption_ids(processor, data_args, caption: str, max_tokens: int) -> list[int]:
    sources = [
        [{"from": "human", "value": data_args.image_token}, {"from": "gpt", "value": caption}]
    ]
    encoded = preprocess(sources, processor.tokenizer, data_args, has_image=True)
    ids = encoded["input_ids"][0].tolist()
    if ids[0] != data_args.image_token_index:
        raise ValueError(f"expected the plain layout to start with the image token, got {ids[:4]}")
    caption_and_eos = ids[1:]
    if max_tokens and len(caption_and_eos) - 1 > max_tokens:
        caption_and_eos = caption_and_eos[:max_tokens] + caption_and_eos[-1:]
    return caption_and_eos


@torch.inference_mode()
def score(model, ids: list[int], media: dict | None, image_token_index: int) -> tuple[float, float]:
    """Return (sum NLL over caption[1:] + EOS, NLL of the first caption token or nan)."""
    device = model.device
    tokens = ([image_token_index] if media is not None else []) + ids
    input_ids = torch.tensor([tokens], device=device)
    outputs = model(
        input_ids=input_ids,
        attention_mask=torch.ones_like(input_ids),
        use_cache=False,
        return_dict=True,
        **(media or {}),
    )
    logits = outputs.logits[0]
    count = len(ids)
    # The caption occupies the last `count` positions of the spliced sequence.
    tail = logits[-count:]
    targets = torch.tensor(ids[1:], device=device)
    nll = F.cross_entropy(tail[:-1].float(), targets, reduction="sum").item()
    first = float("nan")
    if media is not None:
        first = F.cross_entropy(
            logits[-count - 1 : -count].float(), targets.new_tensor(ids[:1])
        ).item()
    return nll, first


def main() -> None:
    args = parse_args()
    conditions = [c for c in args.conditions.split(",") if c]
    gates = [float(g) for g in args.gates.split(",") if g]
    manifest = json.loads((args.eval_dir / "manifest.json").read_text())
    samples = manifest["samples"][: args.limit or None]
    model, processor, _ = load_model(str(args.checkpoint), bf16=args.bf16)
    model.eval()
    mode = resolve_conv_mode(model.config, pretrained=str(args.checkpoint))
    if mode != "plain":
        raise ValueError(f"expected plain caption checkpoints, got {mode}")
    conversation_lib.default_conversation = conversation_lib.conv_templates[mode]
    data_args = _data_args_from_config(model.config)
    xmodal = str(getattr(model.config, "cross_modal_mask_mode", "none") or "none")
    source_routed = str(getattr(model.config, "source_routed_attention_mode", "none") or "none")
    can_gate = xmodal == "image_encoder" and source_routed == "none"
    if not can_gate:
        dropped = [c for c in conditions if c == "text_blocked"] + [f"gate={g}" for g in gates]
        if dropped:
            print(f"skipping {dropped}: mask mode {xmodal}, source routing {source_routed}")
        conditions = [c for c in conditions if c != "text_blocked"]
        gates = []
    saved_gate = float(getattr(model.config, "cross_modal_text_image_gate", 1.0))
    base_gate = saved_gate if args.base_gate is None else args.base_gate

    def set_gate(value: float) -> None:
        if can_gate:
            model.config.cross_modal_text_image_gate = value

    args.output.parent.mkdir(parents=True, exist_ok=True)
    done = set()
    if args.output.exists():
        done = {json.loads(line)["key"] for line in args.output.read_text().splitlines() if line}
    header = {
        "checkpoint": str(args.checkpoint.resolve()),
        "saved_gate": saved_gate,
        "base_gate": base_gate,
        "dtype": "bf16" if args.bf16 else "fp32",
        "conditions": conditions,
        "gates": gates,
        "max_caption_tokens": args.max_caption_tokens,
    }
    args.output.with_suffix(".header.json").write_text(json.dumps(header, indent=2) + "\n")
    validated = False
    start = time.time()
    with args.output.open("a") as sink:
        for index, sample in enumerate(samples):
            if sample["key"] in done:
                continue
            with Image.open(args.eval_dir / sample["image"]) as handle:
                image = handle.convert("RGB")
            donor_sample = samples[(index + 1) % len(samples)]
            ids = caption_ids(processor, data_args, sample["reference"], args.max_caption_tokens)
            row = {"key": sample["key"], "target_tokens": len(ids) - 1}

            def media_for(picture):
                return prepare_media_inputs(model, processor, [picture], [], data_args)

            real_media = media_for(image)
            row["image_tokens"] = (
                int(real_media["images"][0].shape[0])
                if isinstance(real_media.get("images"), list)
                else None
            )
            for condition in conditions:
                if condition == "text_only":
                    set_gate(base_gate)
                    row["text_only"], _ = score(model, ids, None, data_args.image_token_index)
                    continue
                if condition == "image":
                    set_gate(base_gate)
                    media = real_media
                elif condition == "text_blocked":
                    set_gate(0.0)
                    media = real_media
                elif condition == "gray":
                    set_gate(base_gate)
                    media = media_for(Image.new("RGB", image.size, (127, 127, 127)))
                elif condition == "shuffled":
                    set_gate(base_gate)
                    with Image.open(args.eval_dir / donor_sample["image"]) as handle:
                        donor = handle.convert("RGB").resize(image.size, Image.Resampling.BICUBIC)
                    media = media_for(donor)
                    row["donor_key"] = donor_sample["key"]
                else:
                    raise ValueError(f"unknown condition {condition}")
                row[condition], row[f"{condition}_first"] = score(
                    model, ids, media, data_args.image_token_index
                )
            for gate in gates:
                set_gate(gate)
                row[f"gate={gate:g}"], _ = score(
                    model, ids, real_media, data_args.image_token_index
                )
            set_gate(saved_gate)
            if not validated and "image" in conditions:
                # The full-model training loss on [image]+caption+EOS must equal
                # this scorer's mean over all caption targets incl. the first.
                set_gate(base_gate)
                input_ids = torch.tensor([[data_args.image_token_index, *ids]], device=model.device)
                labels = input_ids.clone()
                labels[0, 0] = -100
                with torch.inference_mode():
                    loss = model(
                        input_ids=input_ids,
                        attention_mask=torch.ones_like(input_ids),
                        labels=labels,
                        use_cache=False,
                        return_dict=True,
                        **real_media,
                    ).loss.item()
                set_gate(saved_gate)
                mine = (row["image"] + row["image_first"]) / len(ids)
                print(f"validation: model loss {loss:.5f} scorer {mine:.5f}", flush=True)
                header["validation"] = {"key": sample["key"], "model_loss": loss, "scorer": mine}
                args.output.with_suffix(".header.json").write_text(
                    json.dumps(header, indent=2) + "\n"
                )
                validated = True
            sink.write(json.dumps(row) + "\n")
            sink.flush()
            means = {
                k: round(v / row["target_tokens"], 3)
                for k, v in row.items()
                if isinstance(v, float) and not k.endswith("_first")
            }
            print(
                f"[{index + 1}/{len(samples)}] {sample['key']} {means} ({time.time() - start:.0f}s)",
                flush=True,
            )


if __name__ == "__main__":
    main()
