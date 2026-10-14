"""Download the Tillicum-only Stage-2 inputs from Azure (docs/clusters/data.md).

The ARM-E attention-copy Stage-1 checkpoint and the COCO-1000 held-out set are copied
from Tillicum into the Azure container that also holds encoder-recap-clean-v1. This
script lands them where the cluster profile expects them:

  $VLM_CHECKPOINTS/campaign-siglip2-naflex-imagenet-10ep-arm-e-attn-copy/checkpoint-12520/
      model.safetensors, vision_distill_config.json   (the only checkpoint files read)
  $VLM_COCO1000/manifest.json, $VLM_COCO1000/images/*.jpg

Every file is checked against a pinned sha256 (the two checkpoint files and manifest.json
here, each image against manifest.json) before it is moved into place, so a run never
reads a partial or different copy, and a file already in place with the right hash is
skipped. Files download one at a time.

`--only encoder-recap` instead downloads the Stage-2 training data (575 GB) into
$VLM_DATASETS/encoder-recap-clean-v1, for clusters whose network cannot stream it fast
enough (docs/clusters/data.md): the files the loader reads, each tar checked against the
sha256 its shard manifest records, pipeline-state.json against a pinned sha256, and the
shard manifests and tar indexes against their blob sizes. It is not part of the default.

Needs AZURE_SAS_TOKEN (a full SAS URL) in the environment, which vlm_load_secrets fills
from 1Password; the token is never printed:

  REPO=$PWD bash -c 'source devtools/cluster_env.sh && vlm_load_secrets AZURE_SAS_TOKEN &&
    uv run --no-sync python devtools/fetch_azure_assets.py'
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
from collections.abc import Iterable
from pathlib import Path
from typing import Any, Protocol

CONTAINER = "data"
CHECKPOINT = "campaign-siglip2-naflex-imagenet-10ep-arm-e-attn-copy/checkpoint-12520"
CHECKPOINT_PREFIX = f"yiming/small-vlm/vision-distill-stage1/{CHECKPOINT}"
CHECKPOINT_FILES = {
    "model.safetensors": "ba1b52de6da1da86579bd18886d5c2f44a435e4ade37c0f83bde449326446fc0",
    "vision_distill_config.json": "f6ac28623d11c3a38b078c6090476336e873a4ee0204dd4ad27a2e2aeaa5a83e",
}
COCO1000_PREFIX = "yiming/small-vlm/artifacts/paper-heldout-20261002-coco-val1000"
COCO1000_MANIFEST_SHA256 = "d3acf996ed2605af17bb7eedef5ef2c61d4fee320694c7a0b36cdbdde6344b67"
RECAP = "encoder-recap-clean-v1"
RECAP_PREFIX = f"yiming/{RECAP}"
RECAP_STATE_SHA256 = "ba2c1ae6703e8a379366546592e9de9acfef56c2e62c0c0e05df833fb7bc31f3"
CHUNK = 8 << 20


class Container(Protocol):
    """The part of azure.storage.blob.ContainerClient this script uses."""

    def get_blob_client(self, blob: str) -> Any: ...

    def list_blobs(self, name_starts_with: str) -> Iterable[Any]: ...


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while chunk := handle.read(CHUNK):
            digest.update(chunk)
    return digest.hexdigest()


def fetch(container: Container, blob: str, dest: Path, expected: str | int) -> bool:
    """Download `blob` to `dest` unless it is already there; True when it downloaded.

    `expected` is the file's sha256, or its size in bytes for files nothing records a
    hash of. The bytes go to `<dest>.part` and are renamed only after they match, so an
    interrupted or corrupted transfer never leaves a file at `dest`.
    """
    by_size = isinstance(expected, int)
    if dest.is_file() and expected == (dest.stat().st_size if by_size else sha256_file(dest)):
        return False
    dest.parent.mkdir(parents=True, exist_ok=True)
    part = dest.with_name(dest.name + ".part")
    digest = hashlib.sha256()
    with part.open("wb") as handle:
        for chunk in container.get_blob_client(blob).download_blob(max_concurrency=1).chunks():
            digest.update(chunk)
            handle.write(chunk)
    actual = part.stat().st_size if by_size else digest.hexdigest()
    if actual != expected:
        part.unlink()
        what = "size" if by_size else "sha256"
        raise ValueError(f"{blob}: {what} {actual} does not match {expected}")
    os.replace(part, dest)
    return True


def fetch_all(
    container: Container, items: Iterable[tuple[str, Path, str | int]], label: str
) -> None:
    downloaded = present = 0
    for blob, dest, expected in items:
        if fetch(container, blob, dest, expected):
            downloaded += 1
        else:
            present += 1
        if (downloaded + present) % 100 == 0:
            print(f"{label}: {downloaded + present} files done", flush=True)
    print(f"{label}: {downloaded} downloaded, {present} already present, all verified")


def fetch_checkpoint(container: Container, checkpoints_root: Path) -> None:
    dest = checkpoints_root / CHECKPOINT
    items = [
        (f"{CHECKPOINT_PREFIX}/{name}", dest / name, sha256)
        for name, sha256 in CHECKPOINT_FILES.items()
    ]
    fetch_all(container, items, f"Stage-1 checkpoint -> {dest}")


def fetch_coco1000(container: Container, root: Path) -> None:
    manifest = root / "manifest.json"
    fetch(container, f"{COCO1000_PREFIX}/manifest.json", manifest, COCO1000_MANIFEST_SHA256)
    samples = json.loads(manifest.read_text())["samples"]
    items = [
        (f"{COCO1000_PREFIX}/{sample['image']}", root / sample["image"], sample["image_sha256"])
        for sample in samples
    ]
    fetch_all(container, items, f"COCO-1000 ({len(items)} images) -> {root}")


def recap_items(container: Container, root: Path) -> Iterable[tuple[str, Path, str | int]]:
    """The files the encoder-recap loader reads, each shard's manifest before its tar."""
    sizes = {
        blob.name.removeprefix(f"{RECAP_PREFIX}/"): int(blob.size)
        for prefix in ("shards/", "manifests/shards/")
        for blob in container.list_blobs(name_starts_with=f"{RECAP_PREFIX}/{prefix}")
    }
    yield (
        f"{RECAP_PREFIX}/manifests/pipeline-state.json",
        root / "manifests/pipeline-state.json",
        RECAP_STATE_SHA256,
    )
    shard_count = json.loads((root / "manifests/pipeline-state.json").read_text())[
        "next_shard_index"
    ]
    for index in range(shard_count):
        tar = f"{RECAP}-{index:06d}.tar"
        manifest = f"manifests/shards/{tar}.manifest.json"
        yield f"{RECAP_PREFIX}/{manifest}", root / manifest, sizes[manifest]
        yield (
            f"{RECAP_PREFIX}/shards/{tar}",
            root / "shards" / tar,
            json.loads((root / manifest).read_text())["archive_sha256"],
        )
        idx = f"shards/{tar}.idx"
        yield f"{RECAP_PREFIX}/{idx}", root / idx, sizes[idx]


def fetch_encoder_recap(container: Container, datasets_root: Path) -> None:
    root = datasets_root / RECAP
    fetch_all(container, recap_items(container, root), f"{RECAP} -> {root}")


def container_from_env() -> Container:
    from azure.storage.blob import BlobServiceClient

    sas_url = os.environ.get("AZURE_SAS_TOKEN", "").strip().strip("\"'")
    if "?" not in sas_url:
        sys.exit("AZURE_SAS_TOKEN (a full SAS URL) is not set; run through vlm_load_secrets")
    account_url, sas = sas_url.split("?", 1)
    service = BlobServiceClient(account_url=account_url.rstrip("/"), credential=sas)
    return service.get_container_client(CONTAINER)


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--only", choices=["checkpoint", "coco1000", "encoder-recap"])
    parser.add_argument("--checkpoints-root", default=os.environ.get("VLM_CHECKPOINTS"))
    parser.add_argument("--coco1000", default=os.environ.get("VLM_COCO1000"))
    parser.add_argument("--datasets-root", default=os.environ.get("VLM_DATASETS"))
    args = parser.parse_args()
    wanted = [args.only] if args.only else ["checkpoint", "coco1000"]
    if "checkpoint" in wanted and not args.checkpoints_root:
        parser.error("set VLM_CHECKPOINTS (source devtools/cluster_env.sh) or --checkpoints-root")
    if "coco1000" in wanted and not args.coco1000:
        parser.error("set VLM_COCO1000 (source devtools/cluster_env.sh) or --coco1000")
    if "encoder-recap" in wanted and not args.datasets_root:
        parser.error("set VLM_DATASETS (source devtools/cluster_env.sh) or --datasets-root")
    container = container_from_env()
    if "checkpoint" in wanted:
        fetch_checkpoint(container, Path(args.checkpoints_root))
    if "coco1000" in wanted:
        fetch_coco1000(container, Path(args.coco1000))
    if "encoder-recap" in wanted:
        fetch_encoder_recap(container, Path(args.datasets_root))


if __name__ == "__main__":
    main()
