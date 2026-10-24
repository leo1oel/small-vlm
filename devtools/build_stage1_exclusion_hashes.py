"""Build the Stage-1 exclusion file: the hash pair of every Stage-2 training and evaluation image.

A Stage-1 image source of dataset.type hf_stream_mix drops every image whose
`vlm.data.image_hash.dhash_pair` is near a pair in this file, so the mixed Stage-1 never
sees an image that Stage-2 trains on or that an evaluation scores. It reads the WebDataset shards of the
Stage-2 data (encoder-recap-clean-v1) and any number of evaluation image directories:

  python devtools/build_stage1_exclusion_hashes.py --out <dir> \
      --shards $VLM_DATASETS/encoder-recap-clean-v1/shards \
      --images coco1000=$VLM_COCO1000/images --images recap256=$VLM_BENCHMARKS/evalset-recap256 \
      --images capeval=$VLM_BENCHMARKS/CAPEval/data/image \
      --images pope=$VLM_BENCHMARKS/pope-statements/images \
      --images sugarcrepe=$VLM_BENCHMARKS/sugarcrepe/images

and writes `<dir>/hashes.npy` (a (2, N) uint64 array of unique (horizontal, vertical)
pairs sorted by the horizontal hash) and `<dir>/manifest.json` (counts per
input, undecodable images, the hash version and the file's sha256, which a config pins
in dataset.exclusion_hashes_sha256). The shards are hashed in parallel over
$SLURM_CPUS_PER_TASK processes (1 without it); run it in a CPU job, not on a login node.
"""

from __future__ import annotations

import argparse
import io
import json
import multiprocessing as mp
import os
import re
import sys
import tarfile
import time
from pathlib import Path

import numpy as np
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from vlm.data.image_hash import (  # noqa: E402
    DHASH_VERSION,
    dhash_pair,
    file_sha256,
    sorted_unique_pairs,
)

_IMAGE = re.compile(r"\.(jpe?g|png|webp|bmp|gif|tiff?)$", re.IGNORECASE)


def _hash_bytes(raw: bytes) -> tuple[int, int] | None:
    try:
        with Image.open(io.BytesIO(raw)) as image:
            return dhash_pair(image)
    except Exception:
        return None


def hash_shard(path: str) -> tuple[str, np.ndarray, int]:
    """Hash pairs (N, 2) of every image member of one tar shard, and how many failed."""
    hashes, failed = [], 0
    with tarfile.open(path, "r|") as archive:
        for member in archive:
            if not member.isfile() or not _IMAGE.search(member.name):
                continue
            handle = archive.extractfile(member)
            value = _hash_bytes(handle.read()) if handle is not None else None
            if value is None:
                failed += 1
            else:
                hashes.append(value)
    return path, np.asarray(hashes, dtype=np.uint64).reshape(-1, 2), failed


def hash_directory(root: Path) -> tuple[np.ndarray, int, int]:
    files = sorted(path for path in root.rglob("*") if path.is_file() and _IMAGE.search(path.name))
    hashes, failed = [], 0
    for path in files:
        value = _hash_bytes(path.read_bytes())
        if value is None:
            failed += 1
        else:
            hashes.append(value)
    return np.asarray(hashes, dtype=np.uint64).reshape(-1, 2), len(files), failed


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--shards", type=Path, help="directory of WebDataset tar shards")
    parser.add_argument("--expected-shards", type=int, default=705)
    parser.add_argument("--images", action="append", default=[], help="NAME=DIR, repeatable")
    args = parser.parse_args()

    workers = int(os.environ.get("SLURM_CPUS_PER_TASK", "1"))
    parts: list[np.ndarray] = []
    inputs: dict[str, dict[str, int | str]] = {}
    if args.shards is not None:
        shards = sorted(str(path) for path in args.shards.glob("*.tar"))
        if len(shards) != args.expected_shards:
            raise SystemExit(
                f"{args.shards} has {len(shards)} shards, expected {args.expected_shards}"
            )
        start, images, failed = time.time(), 0, 0
        with mp.get_context("fork").Pool(workers) as pool:
            for index, (_, hashes, bad) in enumerate(pool.imap_unordered(hash_shard, shards), 1):
                parts.append(hashes)
                images += len(hashes)
                failed += bad
                if index % 25 == 0 or index == len(shards):
                    rate = images / max(time.time() - start, 1e-9)
                    print(
                        f"{index}/{len(shards)} shards, {images} images, {rate:.0f}/s", flush=True
                    )
        inputs["stage2_shards"] = {
            "root": str(args.shards.resolve()),
            "shards": len(shards),
            "images": images,
            "failed": failed,
            "unique": int(np.unique(np.concatenate(parts), axis=0).shape[0]) if parts else 0,
        }
    for spec in args.images:
        name, _, directory = spec.partition("=")
        if not name or not directory:
            raise SystemExit(f"--images takes NAME=DIR, got {spec!r}")
        hashes, files, failed = hash_directory(Path(directory))
        if not files:
            raise SystemExit(f"--images {name}: no images under {directory}")
        parts.append(hashes)
        inputs[name] = {
            "root": str(Path(directory).resolve()),
            "images": files,
            "failed": failed,
            "unique": int(np.unique(hashes, axis=0).shape[0]),
        }
        print(f"{name}: {files} images, {failed} undecodable", flush=True)
    if not parts:
        raise SystemExit("give --shards and/or --images")
    stacked = np.concatenate(parts)
    hashes = sorted_unique_pairs(stacked[:, 0], stacked[:, 1])
    args.out.mkdir(parents=True, exist_ok=True)
    path = args.out / "hashes.npy"
    np.save(path, hashes)
    manifest = {
        "hash": DHASH_VERSION,
        "count": int(hashes.shape[1]),
        "sha256": file_sha256(path),
        "inputs": inputs,
    }
    (args.out / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    print(json.dumps(manifest, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
