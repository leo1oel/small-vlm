#!/usr/bin/env python3
"""Materialize the pinned MMVP cache for model environments without datasets."""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

from datasets import load_dataset

DATASET_REVISION = "09a45a5d2dcbf69a1e4c16100462bdbc16c48327"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output")
    args = parser.parse_args()
    output = Path(args.output)
    manifest_path = output / "manifest.json"
    if manifest_path.is_file():
        manifest = json.loads(manifest_path.read_text())
        if (
            manifest.get("dataset_revision") == DATASET_REVISION
            and len(manifest.get("rows", [])) == 300
        ):
            return

    dataset = load_dataset("lmms-lab-eval/MMVP", revision=DATASET_REVISION, split="train")
    temporary = output.with_name(f"{output.name}.tmp-{os.getpid()}")
    temporary.mkdir(parents=True, exist_ok=False)
    rows = []
    for offset, row in enumerate(dataset):
        image_file = f"images/{offset + 1:03d}.png"
        target = temporary / image_file
        target.parent.mkdir(exist_ok=True)
        row["image"].convert("RGB").save(target)
        rows.append(
            {
                "Index": int(row["Index"]),
                "Question": row["Question"],
                "Options": row["Options"],
                "Correct Answer": row["Correct Answer"],
                "image_file": image_file,
            }
        )
    (temporary / "manifest.json").write_text(
        json.dumps(
            {
                "dataset": "lmms-lab-eval/MMVP",
                "dataset_revision": DATASET_REVISION,
                "split": "train",
                "rows": rows,
            },
            indent=2,
        )
        + "\n"
    )
    if output.exists():
        raise RuntimeError(f"refusing to replace incomplete existing dataset directory {output}")
    temporary.replace(output)


if __name__ == "__main__":
    main()
