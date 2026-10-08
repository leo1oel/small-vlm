"""Render honest qualitative examples from the transplant functionality run."""

from __future__ import annotations

import argparse
import json
import shutil
from pathlib import Path
from typing import Any

from PIL import Image, ImageDraw, ImageFont, ImageOps

from vlm.inference.eval import generate_response, load_model, resolve_conv_mode

CORRECT_LABELS = ("banana", "acoustic guitar", "tabby cat", "goldfish")
INCORRECT_LABELS = ("African elephant", "soccer ball")
OBJECT_PROMPT = "What is the main object in this image? Answer with only the object name."
CAPTION_PROMPT = "Describe this image in one short sentence."


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("--results", type=Path, required=True)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    return parser.parse_args()


def load_jsonl(path: Path) -> list[dict[str, Any]]:
    with path.open() as handle:
        return [json.loads(line) for line in handle if line.strip()]


def choose_examples(
    rows_by_id: dict[str, dict[str, Any]], evaluations: list[dict[str, Any]]
) -> list[dict[str, Any]]:
    selected: list[dict[str, Any]] = []
    for label in CORRECT_LABELS:
        selected.append(
            next(
                evaluation
                for evaluation in evaluations
                if evaluation["gold"] == label
                and evaluation["prediction_correct"] == label
                and evaluation["id"] in rows_by_id
            )
        )
    for label in INCORRECT_LABELS:
        selected.append(
            next(
                evaluation
                for evaluation in evaluations
                if evaluation["gold"] == label
                and evaluation["prediction_correct"] != label
                and evaluation["id"] in rows_by_id
            )
        )
    return selected


def display_text(value: str) -> str:
    return value if value else "<EMPTY>"


def main() -> None:
    args = parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    image_root = Path(json.loads(args.manifest.read_text())["image_root"])
    rows = load_jsonl(args.data)
    rows_by_id = {row["id"]: row for row in rows}
    evaluations = json.loads(args.results.read_text())["examples"]
    selected = choose_examples(rows_by_id, evaluations)

    model, processor, _ = load_model(
        str(args.checkpoint), bf16=True, attn_implementation="sdpa_xmodal"
    )
    conv_mode = resolve_conv_mode(model.config, pretrained=str(args.checkpoint))
    examples = []
    for index, evaluation in enumerate(selected):
        row = rows_by_id[evaluation["id"]]
        source = image_root / row["image"]
        destination = args.output_dir / f"{index + 1:02d}-{row['id']}{source.suffix}"
        shutil.copy2(source, destination)
        object_output = generate_response(
            model,
            processor,
            query=OBJECT_PROMPT,
            images=source,
            conv_mode=conv_mode,
            max_new_tokens=12,
            temperature=0.0,
        )
        caption_output = generate_response(
            model,
            processor,
            query=CAPTION_PROMPT,
            images=source,
            conv_mode=conv_mode,
            max_new_tokens=24,
            temperature=0.0,
        )
        examples.append(
            {
                "id": row["id"],
                "image": str(destination),
                "gold": row["label"],
                "closed_set_object_prediction": evaluation["prediction_correct"],
                "unconstrained_object_output": object_output,
                "unconstrained_caption_output": caption_output,
            }
        )

    font_path = Path("/usr/share/fonts/dejavu/DejaVuSans.ttf")
    font = ImageFont.truetype(str(font_path), 18) if font_path.exists() else ImageFont.load_default()
    small_font = (
        ImageFont.truetype(str(font_path), 15) if font_path.exists() else ImageFont.load_default()
    )
    cell_w, image_h, text_h = 420, 300, 155
    canvas = Image.new("RGB", (cell_w * 2, (image_h + text_h) * 3), "white")
    draw = ImageDraw.Draw(canvas)
    for index, example in enumerate(examples):
        x = (index % 2) * cell_w
        y = (index // 2) * (image_h + text_h)
        with Image.open(example["image"]) as image:
            tile = ImageOps.fit(image.convert("RGB"), (cell_w, image_h))
        canvas.paste(tile, (x, y))
        lines = [
            f"Gold: {example['gold']}",
            f"Closed-set: {example['closed_set_object_prediction']}",
            f"Object generation: {display_text(example['unconstrained_object_output'])}",
            f"Caption generation: {display_text(example['unconstrained_caption_output'])}",
        ]
        draw.text((x + 8, y + image_h + 8), lines[0], fill="black", font=font)
        for line_index, line in enumerate(lines[1:], start=1):
            draw.text(
                (x + 8, y + image_h + 8 + 34 * line_index), fill="black", text=line, font=small_font
            )
    montage = args.output_dir / "caption-examples.jpg"
    canvas.save(montage, quality=92)
    result = {
        "checkpoint": str(args.checkpoint),
        "object_prompt": OBJECT_PROMPT,
        "caption_prompt": CAPTION_PROMPT,
        "montage": str(montage),
        "examples": examples,
    }
    (args.output_dir / "caption-examples.json").write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
