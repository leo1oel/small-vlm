"""Build a balanced ImageNet image-to-object-name caption manifest."""

from __future__ import annotations

import argparse
import json
from pathlib import Path


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--imagenet-root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--per-class", type=int, default=100)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if args.per_class <= 0:
        raise ValueError("--per-class must be positive")

    mapping_path = args.imagenet_root / "LOC_synset_mapping.txt"
    train_root = args.imagenet_root / "ILSVRC" / "Data" / "CLS-LOC" / "train"
    labels = {}
    for line in mapping_path.read_text().splitlines():
        synset, names = line.split(" ", 1)
        labels[synset] = names.split(",", 1)[0].strip()

    synsets = sorted(path.name for path in train_root.iterdir() if path.is_dir())
    if len(synsets) != 1000 or set(synsets) != set(labels):
        raise ValueError(
            f"expected the same 1000 synsets in train and mapping; "
            f"found train={len(synsets)} mapping={len(labels)}"
        )

    args.output.parent.mkdir(parents=True, exist_ok=True)
    count = 0
    with args.output.open("w") as handle:
        for synset in synsets:
            images = sorted((train_root / synset).glob("*.JPEG"))[: args.per_class]
            if len(images) != args.per_class:
                raise ValueError(
                    f"{synset} has only {len(images)} images, need {args.per_class}"
                )
            label = labels[synset]
            for image in images:
                row = {
                    "id": f"identity-{image.stem}",
                    "image": f"{synset}/{image.name}",
                    "label": label,
                    "synset": synset,
                    "conversations": [
                        {"from": "human", "value": "<image>"},
                        {"from": "gpt", "value": label},
                    ],
                }
                handle.write(json.dumps(row, ensure_ascii=False) + "\n")
                count += 1
    print(f"wrote {count} balanced ImageNet identity samples to {args.output}")


if __name__ == "__main__":
    main()
