"""Greedy caption sanity check on fixed ImageNet validation images."""

from __future__ import annotations

import argparse
import contextlib
import json
from pathlib import Path

import torch
from PIL import Image, ImageDraw, ImageFont, ImageOps
from torch.nn.attention import SDPBackend, sdpa_kernel

from vlm.inference.eval import generate_response, load_model, resolve_conv_mode

EXAMPLES = (
    ("ILSVRC2012_val_00000236", "goldfish"),
    ("ILSVRC2012_val_00013673", "tabby cat"),
    ("ILSVRC2012_val_00042014", "banana"),
    ("ILSVRC2012_val_00004786", "school bus"),
    ("ILSVRC2012_val_00038462", "volcano"),
    ("ILSVRC2012_val_00030374", "acoustic guitar"),
    ("ILSVRC2012_val_00029565", "king penguin"),
    ("ILSVRC2012_val_00025401", "espresso maker"),
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("--imagenet-root", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--max-new-tokens", type=int, default=48)
    parser.add_argument("--fp32", action="store_true")
    parser.add_argument("--math-sdpa", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    model, processor, _ = load_model(
        str(args.checkpoint), bf16=not args.fp32, attn_implementation="sdpa_xmodal"
    )
    conv_mode = resolve_conv_mode(model.config, pretrained=str(args.checkpoint))
    if conv_mode != "plain":
        raise ValueError(
            f"caption checkpoint must use its trained plain template, got {conv_mode!r}"
        )
    if str(getattr(model.config, "cross_modal_mask_mode", "")) != "image_encoder":
        raise ValueError("caption checkpoint must preserve image_encoder attention")
    if list(getattr(model.config, "vision_distill_transplant_mrope_section", [])) != [24, 20, 20]:
        raise ValueError("caption checkpoint must preserve interleaved M-RoPE [24,20,20]")

    image_root = args.imagenet_root / "ILSVRC" / "Data" / "CLS-LOC" / "val"

    def caption(image: Image.Image) -> str:
        attention_context = (
            sdpa_kernel(SDPBackend.MATH) if args.math_sdpa else contextlib.nullcontext()
        )
        with attention_context:
            return generate_response(
                model,
                processor,
                images=image,
                conv_mode=conv_mode,
                max_new_tokens=args.max_new_tokens,
                temperature=0.0,
            )

    rows = []
    for index, (image_id, label) in enumerate(EXAMPLES):
        path = image_root / f"{image_id}.JPEG"
        with Image.open(path) as source:
            image = source.convert("RGB")
        prepared = processor.image_processor.preprocess([image])
        patches = prepared["pixel_values"][0]
        positions = prepared["image_position_ids"][0]
        grid = [
            int(positions[:, 1].max().item()) + 1,
            int(positions[:, 0].max().item()) + 1,
        ]
        generated_caption = caption(image)
        blank = Image.new("RGB", image.size, color=(127, 127, 127))
        blank_caption = caption(blank)
        repeat = None
        if index == 0:
            repeat = caption(image)
        rows.append(
            {
                "image_id": image_id,
                "expected_object": label,
                "image_path": str(path),
                "original_size": list(image.size),
                "patch_count": int(patches.shape[0]),
                "grid_hw": grid,
                "caption": generated_caption,
                "blank_caption": blank_caption,
                "caption_changes_on_blank": generated_caption != blank_caption,
                "repeat_caption": repeat,
            }
        )
        print(
            f"[{index + 1}/{len(EXAMPLES)}] {image_id} expected={label!r} "
            f"caption={generated_caption!r} blank={blank_caption!r}",
            flush=True,
        )

    font_path = Path("/usr/share/fonts/dejavu/DejaVuSans.ttf")
    font = (
        ImageFont.truetype(str(font_path), 15) if font_path.exists() else ImageFont.load_default()
    )
    width, image_height, text_height = 480, 320, 150
    canvas = Image.new("RGB", (width * 2, (image_height + text_height) * 4), "white")
    draw = ImageDraw.Draw(canvas)
    for index, row in enumerate(rows):
        x = index % 2 * width
        y = index // 2 * (image_height + text_height)
        with Image.open(row["image_path"]) as source:
            tile = ImageOps.contain(source.convert("RGB"), (width, image_height))
        canvas.paste(tile, (x + (width - tile.width) // 2, y + (image_height - tile.height) // 2))
        text = (
            f"Expected: {row['expected_object']} | patches: {row['patch_count']} "
            f"grid: {row['grid_hw']}\nCaption: {row['caption'] or '<EMPTY>'}\n"
            f"Blank: {row['blank_caption'] or '<EMPTY>'}"
        )
        draw.multiline_text((x + 8, y + image_height + 8), text, fill="black", font=font, spacing=5)
    montage = args.output_dir / "imagenet-val-captions.jpg"
    canvas.save(montage, quality=92)

    result = {
        "checkpoint": str(args.checkpoint),
        "selection": "fixed ImageNet-1k validation images; held out from ImageNet train",
        "inference": {
            "conversation": conv_mode,
            "greedy": True,
            "attention": "sdpa_xmodal/image_encoder",
            "mrope_section": [24, 20, 20],
            "max_new_tokens": args.max_new_tokens,
            "dtype": "float32" if args.fp32 else "bfloat16",
            "sdpa_backend": "math" if args.math_sdpa else "default",
        },
        "unique_caption_fraction": len({row["caption"] for row in rows}) / len(rows),
        "blank_change_fraction": sum(row["caption_changes_on_blank"] for row in rows) / len(rows),
        "greedy_repeat_exact_match": rows[0]["caption"] == rows[0]["repeat_caption"],
        "max_cuda_memory_gb": torch.cuda.max_memory_allocated() / 2**30,
        "montage": str(montage),
        "examples": rows,
    }
    (args.output_dir / "results.json").write_text(
        json.dumps(result, indent=2, ensure_ascii=False) + "\n"
    )
    print(json.dumps(result, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
