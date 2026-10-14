"""Materialize a deterministic caption subset from local recap WebDataset shards.

The mechanistic caption diagnostics consume the small ``functionality-set``
manifest format.  This utility creates the same format from many independent
training shards so held-out linear/subspace tests are not limited to 12 images.
"""

from __future__ import annotations

import argparse
import json
import math
import random
import tarfile
from pathlib import Path
from typing import Any


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--shard-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--num-samples", type=int, default=64)
    parser.add_argument("--seed", type=int, default=17)
    parser.add_argument("--max-shards", type=int)
    parser.add_argument("--exclude-manifest", type=Path, action="append", default=[])
    return parser.parse_args()


def usable_record(record: dict[str, Any]) -> bool:
    caption = record.get("gpt_caption")
    return bool(record.get("gpt_usable", True) and isinstance(caption, str) and caption.strip())


def main() -> None:
    args = parse_args()
    if args.num_samples <= 0:
        raise ValueError("num-samples must be positive")
    shards = sorted(args.shard_dir.glob("*.tar"))
    if not shards:
        raise FileNotFoundError(f"no tar shards under {args.shard_dir}")
    excluded_keys: set[str] = set()
    for manifest_path in args.exclude_manifest:
        manifest = json.loads(manifest_path.read_text())
        excluded_keys.update(str(sample["key"]) for sample in manifest["samples"])
    args.output_dir.mkdir(parents=True, exist_ok=True)
    rng = random.Random(args.seed)
    rng.shuffle(shards)
    if args.max_shards is not None:
        if args.max_shards < 1:
            raise ValueError("max-shards must be positive")
        shards = shards[: args.max_shards]
    samples: list[dict[str, Any]] = []
    image_extensions = (".jpg", ".jpeg", ".png", ".webp")
    for shard_index, shard in enumerate(shards):
        remaining = args.num_samples - len(samples)
        shard_quota = math.ceil(remaining / (len(shards) - shard_index))
        added = 0
        with tarfile.open(shard) as archive:
            members = {member.name: member for member in archive.getmembers()}
            json_members = [member for name, member in members.items() if name.endswith(".json")]
            rng.shuffle(json_members)
            for json_member in json_members:
                json_file = archive.extractfile(json_member)
                if json_file is None:
                    continue
                record = json.loads(json_file.read())
                if not usable_record(record):
                    continue
                key = str(record.get("key") or Path(json_member.name).stem)
                if key in excluded_keys:
                    continue
                stem = Path(json_member.name).with_suffix("")
                image_member = next(
                    (
                        members[f"{stem}{extension}"]
                        for extension in image_extensions
                        if f"{stem}{extension}" in members
                    ),
                    None,
                )
                if image_member is None:
                    continue
                image_file = archive.extractfile(image_member)
                if image_file is None:
                    continue
                output_name = (
                    f"{len(samples) + 1:05d}-{key}"
                    f"{Path(image_member.name).suffix.lower()}"
                )
                (args.output_dir / output_name).write_bytes(image_file.read())
                samples.append(
                    {
                        "display_index": len(samples) + 1,
                        "key": key,
                        "shard": shard.name,
                        "image": output_name,
                        "width": record.get("width"),
                        "height": record.get("height"),
                        "source_caption": record.get("caption"),
                        "reference": record["gpt_caption"].strip(),
                    }
                )
                excluded_keys.add(key)
                added += 1
                if added == shard_quota or len(samples) == args.num_samples:
                    break
        print(
            f"[{len(samples):05d}/{args.num_samples:05d}] "
            f"{shard.name} added={added}",
            flush=True,
        )
        if len(samples) == args.num_samples:
            break
    if len(samples) != args.num_samples:
        raise RuntimeError(f"materialized only {len(samples)} usable samples")
    manifest = {
        "dataset": str(args.shard_dir.resolve()),
        "selection_kind": "balanced seeded random usable samples across shuffled shards",
        "seed": args.seed,
        "num_shards": len(shards),
        "excluded_manifests": [str(path.resolve()) for path in args.exclude_manifest],
        "samples": samples,
    }
    output = args.output_dir / "manifest.json"
    output.write_text(json.dumps(manifest, indent=2) + "\n")
    print(f"output={output}")


if __name__ == "__main__":
    main()
