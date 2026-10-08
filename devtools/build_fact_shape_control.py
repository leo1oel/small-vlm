"""Predeclared, balanced shape/color instrument control; never VLM training data."""

import argparse
import hashlib
import json
import math
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

COLORS = {
    "red": (220, 30, 30),
    "blue": (30, 60, 220),
    "green": (30, 160, 50),
    "yellow": (230, 190, 20),
}


def render(rng, circle_color, square_color):
    scale = 3
    image = Image.new("RGB", (256 * scale, 256 * scale), (200, 200, 200))
    draw = ImageDraw.Draw(image)
    centers = [(64, 64), (192, 192)] if rng.integers(2) else [(192, 64), (64, 192)]
    if rng.integers(2):
        centers.reverse()
    radius = int(rng.integers(28, 42))
    geometry = {}
    for shape, color, (cx, cy) in zip(
        ("circle", "square"), (circle_color, square_color), centers, strict=True
    ):
        cx, cy = cx + int(rng.integers(-12, 13)), cy + int(rng.integers(-12, 13))
        half = radius if shape == "circle" else math.sqrt(math.pi) * radius / 2
        box = [(cx - half) * scale, (cy - half) * scale, (cx + half) * scale, (cy + half) * scale]
        rgb = tuple(
            int(x) for x in np.clip(np.array(COLORS[color]) + rng.integers(-10, 11, 3), 0, 255)
        )
        (draw.ellipse if shape == "circle" else draw.rectangle)(box, fill=rgb)
        geometry[shape] = dict(center=[cx, cy], half_extent=half, rgb=rgb)
    return image.resize((256, 256), Image.Resampling.LANCZOS), geometry


def build(output):
    if output.exists():
        raise FileExistsError(output)
    image_root = output / "images"
    image_root.mkdir(parents=True)
    rows = []
    # 132/44/64 images, balanced per shape/color. Exactly 132 training images as natural control.
    for split, seed, different, same in [
        ("train", 92101, 9, 6),
        ("validation", 92102, 3, 2),
        ("test", 92103, 4, 4),
    ]:
        rng = np.random.default_rng(seed)
        specs = [
            (a, b) for a in COLORS for b in COLORS for _ in range(same if a == b else different)
        ]
        rng.shuffle(specs)
        for i, (a, b) in enumerate(specs):
            image, geometry = render(rng, a, b)
            name = f"{split}-{i:03d}.png"
            image.save(image_root / name)
            for shape, color in [("circle", a), ("square", b)]:
                rows.append(
                    dict(
                        image=name,
                        subject=f"the {shape}",
                        color=color,
                        split=split,
                        prefix=f"The color of the {shape} is",
                        geometry=geometry[shape],
                        different_colors=a != b,
                    )
                )
    manifest = dict(
        image_root=str(image_root.resolve()),
        colors=list(COLORS),
        layers=[7, 14, 21, 24, 27, 28],
        rows=rows,
        source="procedural shape/color instrument control, not natural caption evidence",
        generator_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
    )
    manifest_path = output / "manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n")
    (output / "review.json").write_text(
        json.dumps(
            dict(
                manifest=str(manifest_path.resolve()),
                uncertain={},
                contradicted={},
                method="exact generator labels; not human judgments",
            ),
            indent=2,
        )
        + "\n"
    )
    sheet = Image.new("RGB", (4 * 256, 3 * 280), "white")
    draw = ImageDraw.Draw(sheet)
    examples = [r for r in rows if r["split"] == "train" and r["subject"] == "the circle"][:12]
    for i, row in enumerate(examples):
        with Image.open(image_root / row["image"]) as image:
            sheet.paste(image, (i % 4 * 256, i // 4 * 280))
        draw.text((i % 4 * 256 + 5, i // 4 * 280 + 257), row["image"], fill="black")
    sheet.save(output / "examples.png")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    build(parser.parse_args().output)
