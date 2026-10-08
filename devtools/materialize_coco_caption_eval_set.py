"""Materialize a deterministic COCO Karpathy test subset for caption NLL eval."""

from __future__ import annotations

import argparse
import io
import json
import random
from pathlib import Path

from coco_karpathy_retrieval_probe import coco_wds_index
from PIL import Image


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset-root", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--num-samples", type=int, default=128)
    parser.add_argument("--seed", type=int, default=20260818)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if args.num_samples < 2:
        raise ValueError("num-samples must be at least two")
    manifest_path = args.output_dir / "manifest.json"
    if manifest_path.exists():
        raise FileExistsError(f"refusing to overwrite existing eval set: {manifest_path}")

    rows = coco_wds_index(args.dataset_root, "test", expected_size=5000)
    if args.num_samples > len(rows):
        raise ValueError(f"requested {args.num_samples} samples from {len(rows)} test images")
    selected_indices = random.Random(args.seed).sample(range(len(rows)), args.num_samples)
    args.output_dir.mkdir(parents=True, exist_ok=True)

    samples = []
    handles = {}
    try:
        for display_index, row_index in enumerate(selected_indices, start=1):
            shard, offset, size, captions, cocoid = rows[row_index]
            handle = handles.get(shard)
            if handle is None:
                handle = shard.open("rb")
                handles[shard] = handle
            handle.seek(offset)
            with Image.open(io.BytesIO(handle.read(size))) as source:
                image = source.convert("RGB")
            image_name = f"{display_index:03d}-{cocoid:012d}.jpg"
            image.save(args.output_dir / image_name, quality=95)
            caption_index = row_index % 5
            samples.append(
                {
                    "display_index": display_index,
                    "key": f"coco-{cocoid}",
                    "image": image_name,
                    "width": image.width,
                    "height": image.height,
                    "reference": captions[caption_index],
                    "reference_index": caption_index,
                    "all_references": list(captions),
                    "source_shard": shard.name,
                    "source_row_index": row_index,
                }
            )
    finally:
        for handle in handles.values():
            handle.close()

    manifest = {
        "dataset": str(args.dataset_root.resolve()),
        "split": "Karpathy test",
        "selection_kind": "deterministic random subset of the official 5000-image test split",
        "seed": args.seed,
        "num_samples": args.num_samples,
        "reference_policy": "one of five human captions, selected by source row index modulo 5",
        "samples": samples,
    }
    manifest_path.write_text(json.dumps(manifest, indent=2, ensure_ascii=False) + "\n")
    print(f"materialized={len(samples)} manifest={manifest_path}")


if __name__ == "__main__":
    main()
