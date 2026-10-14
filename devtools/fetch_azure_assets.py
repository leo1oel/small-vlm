"""Download the Tillicum-only inputs of Stage-2 and distillation runs from Azure.

Copies of the Stage-1 checkpoints, teacher checkpoints and the COCO-1000 held-out set
that otherwise exist only on Tillicum sit in the Azure container that also holds
encoder-recap-clean-v1 (docs/clusters/data.md). This script lands them where the
cluster profile expects them, with their Tillicum layout:

  $VLM_CHECKPOINTS/<checkpoint>/<the files runs read>
  $VLM_COCO1000/manifest.json, $VLM_COCO1000/images/*.jpg

The default fetches the current Stage-2 inputs: the ARM-E attention-copy Stage-1
checkpoint (`checkpoint`) and COCO-1000 (`coco1000`). `--only` picks other sets and may
be repeated; each distillation recipe names the checkpoints its config reads
(`visual-effect`, `visual-credit`, `reverse-native`, `final-token-kd`, `kv-interface`),
and `distill` fetches all of them.

Every file is checked against a pinned sha256 (the checkpoint files and manifest.json
here, each image against manifest.json) before it is moved into place, so a run never
reads a partial or different copy, and a file already in place with the right hash is
skipped. Files download one at a time.

`--only encoder-recap` instead downloads the Stage-2 training data (575 GB) into
$VLM_DATASETS/encoder-recap-clean-v1, for clusters whose network cannot stream it fast
enough (docs/clusters/data.md): the files the loader reads, each tar checked against the
sha256 its shard manifest records, pipeline-state.json against a pinned sha256, and the
shard manifests and tar indexes against their blob sizes. The other datasets in that
layout (WDS_DATASETS, staged by devtools/stage_wds_dataset.py) download the same way into
$VLM_DATASETS/<name>, and the energon-prepared ones (PREPARED_DATASETS, such as
`honey-data-1m`) by .nv-meta/.info.json, pinned, and the size of every tar and index.
No dataset is part of the default.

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
CHECKPOINTS_PREFIX = "yiming/small-vlm/vision-distill-stage1"
# The files an encoder-backed caption VLM is loaded from (vlm.inference.eval.load_model).
_VLM_FILES = {
    "chat_template.jinja": "a55ee1b1660128b7098723e0abcd92caa0788061051c62d51cbe87d9cf1974d8",
    "generation_config.json": "0cbc4e58f8b8588db06c0e976ef3d0f659971ece22ab09854e014574a308a49e",
    "tokenizer.json": "be75606093db2094d7cd20f3c2f385c212750648bd6ea4fb2bf507a6a4c55506",
    "tokenizer_config.json": "6e726ff032c4a3c123755ee133d2c093a68fa626219737df4f4af89dd2e62bf5",
}
ARM_E = "campaign-siglip2-naflex-imagenet-10ep-arm-e-attn-copy/checkpoint-12520"
ARM_C_COPY_LAYERWISE = (
    "campaign-siglip2-naflex-imagenet-10ep-arm-c-copy-layerwise-w02-fixed/checkpoint-12520"
)
ARM_C = "campaign-siglip2-naflex-imagenet-10ep-arm-c/checkpoint-12520"
SIGLIP2_CAPTION = "caption-qwen3-0.6b-siglip2-so400m-naflex-1m/checkpoint-22667"
ARM_C_ENCODER_CAPTION = "caption-qwen3-0.6b-arm-c-encoder-1m/checkpoint-22667"
DEEPSTACK_EXTERNAL = "deepstack-interface-20260913/external/full/checkpoint-22667"
CONDITIONAL_READER = (
    "caption-native-arm-e-single-pass-output-readers-20260831/"
    "conditional-image-reader-full/checkpoint-22667"
)
# Each checkpoint's files, by path under VLM_CHECKPOINTS (the Tillicum layout), with
# their sha256. Only the files a run reads were uploaded, never optimizer state.
CHECKPOINTS: dict[str, dict[str, str]] = {
    ARM_E: {
        "model.safetensors": "ba1b52de6da1da86579bd18886d5c2f44a435e4ade37c0f83bde449326446fc0",
        "vision_distill_config.json": "f6ac28623d11c3a38b078c6090476336e873a4ee0204dd4ad27a2e2aeaa5a83e",
    },
    ARM_C_COPY_LAYERWISE: {
        "model.safetensors": "7ff28f73f661b67b5acd8a8b850e9be858c6f52b6f6b9290914b2fd8b1439a7f",
        "vision_distill_config.json": "525d310f351851d7cc02b231f606ba775a91bddd2c3e24a60a93b0e6cac1109d",
    },
    # The ARM-C encoder inside the visual-credit teacher is rebuilt from this manifest;
    # its weights come from the teacher's own model.safetensors.
    ARM_C: {
        "vision_distill_config.json": "c5a43cde05b708a2c4286ff8dfe0bd85b67d95c5d24af72ef73c05706c694456",
    },
    SIGLIP2_CAPTION: {
        "model.safetensors": "4d01592b10774c6798f5e9bc4952d072a0ce3f1c4e88387b37a07e463e423814",
        "config.json": "4069feac9a4c1587999d7d547e50f33c745118feb9851af08cb007532272e4cf",
        "processor_config.json": "db4e163ddb5692af723a9bf4e077178dd9df34a719b8b96d2ce79e5e8d23da1d",
        **_VLM_FILES,
    },
    ARM_C_ENCODER_CAPTION: {
        "model.safetensors": "a69e945a426d5e1d2cded9fa5f283d21a3f1a1fb1e7a7d5be132200dd64d9f5e",
        "config.json": "b61386fc24ffad99ef02057d92a47454577ae117aa0d2556dfa8a4bbdc2de849",
        "processor_config.json": "db4e163ddb5692af723a9bf4e077178dd9df34a719b8b96d2ce79e5e8d23da1d",
        **_VLM_FILES,
    },
    DEEPSTACK_EXTERNAL: {
        "model.safetensors": "5061af75b86abc3a8029bd52613bade4733ec3cab02b96ab519fe5f64f8a07a8",
        "config.json": "dd6ce0347e9a766dc42670b34aa6499e7a7908898cea4c30f6009bcd47f95083",
        "processor_config.json": "db4e163ddb5692af723a9bf4e077178dd9df34a719b8b96d2ce79e5e8d23da1d",
        **_VLM_FILES,
    },
    CONDITIONAL_READER: {
        "model.safetensors": "4290f1108dc9c68686e3127ba153e4b4b8e1e1ac2e1c2cdf1289539014767b9b",
        "config.json": "5a5d5825cc51791c48a6cd3b8ec38853ebe03d3ff8dab44e0fbe9ccb557d90b0",
        "processor_config.json": "ed61dc35151985970e58f4253be766b22208f327e7518f31d8d1eea23768e844",
        "preprocessor_config.json": "001a36469218eed586006a41397ff05291e757cea426a56c4402e1793882c43b",
        **_VLM_FILES,
    },
}
# The checkpoints each `--only` set reads (docs/clusters/data.md#distillation).
CHECKPOINT_SETS: dict[str, list[str]] = {
    "checkpoint": [ARM_E],
    "visual-effect": [ARM_C_COPY_LAYERWISE, SIGLIP2_CAPTION],
    "visual-credit": [ARM_C_COPY_LAYERWISE, ARM_C_ENCODER_CAPTION, ARM_C],
    "reverse-native": [ARM_C_COPY_LAYERWISE],
    "final-token-kd": [CONDITIONAL_READER, SIGLIP2_CAPTION],
    "kv-interface": [ARM_E, DEEPSTACK_EXTERNAL],
}
CHECKPOINT_SETS["distill"] = list(
    dict.fromkeys(name for names in CHECKPOINT_SETS.values() for name in names)
)
COCO1000_PREFIX = "yiming/small-vlm/artifacts/paper-heldout-20261002-coco-val1000"
COCO1000_MANIFEST_SHA256 = "d3acf996ed2605af17bb7eedef5ef2c61d4fee320694c7a0b36cdbdde6344b67"
# Training datasets in our manifest layout (devtools/stage_wds_dataset.py): `--only` name ->
# (directory under VLM_DATASETS, which is also the shard-name prefix; Azure prefix; sha256 of
# manifests/pipeline-state.json). Each tar is checked against its shard manifest's sha256.
WDS_DATASETS: dict[str, tuple[str, str, str]] = {
    "encoder-recap": (
        "encoder-recap-clean-v1",
        "yiming/encoder-recap-clean-v1",
        "ba2c1ae6703e8a379366546592e9de9acfef56c2e62c0c0e05df833fb7bc31f3",
    ),
    # lmms-lab/LLaVA-ReCap-558K (558,072 samples, 56 shards), staged 2026-10-14.
    "llava-recap-558k": (
        "llava-recap-558k",
        "yiming/llava-recap-558k",
        "d01729899f97f22a3f9b0662dbd1f8098602d8916dce9b22c9d20ae6f100dbb3",
    ),
}
# Datasets prepared by `energon prepare` (.nv-meta/), which record no per-tar hash: `--only`
# name -> (directory under VLM_DATASETS, Azure prefix, sha256 of .nv-meta/.info.json). Each
# tar and index is checked against the size the .info.json sample counts and the blob imply.
PREPARED_DATASETS: dict[str, tuple[str, str, str]] = {
    # Open-Bee/Honey-Data-1M as instruct chat (1,072,111 samples, 108 shards, 396 GB), the
    # SFT probe's data.
    "honey-data-1m": (
        "Honey-Data-1M/train-wds",
        "yiming/Honey-Data-1M/train-wds",
        "62cdcefe22971170540b0997ebcd168f799a68b26b0e5cae1ce36de3b49a7cbb",
    ),
}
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
    print(f"{label}: {downloaded} downloaded, {present} already present, all verified", flush=True)


def fetch_checkpoint(container: Container, checkpoints_root: Path, name: str) -> None:
    dest = checkpoints_root / name
    items = [
        (f"{CHECKPOINTS_PREFIX}/{name}/{file}", dest / file, sha256)
        for file, sha256 in CHECKPOINTS[name].items()
    ]
    fetch_all(container, items, f"{name} -> {dest}")


def fetch_coco1000(container: Container, root: Path) -> None:
    manifest = root / "manifest.json"
    fetch(container, f"{COCO1000_PREFIX}/manifest.json", manifest, COCO1000_MANIFEST_SHA256)
    samples = json.loads(manifest.read_text())["samples"]
    items = [
        (f"{COCO1000_PREFIX}/{sample['image']}", root / sample["image"], sample["image_sha256"])
        for sample in samples
    ]
    fetch_all(container, items, f"COCO-1000 ({len(items)} images) -> {root}")


def wds_items(
    container: Container, root: Path, name: str, prefix: str, state_sha256: str
) -> Iterable[tuple[str, Path, str | int]]:
    """The files the manifest-indexed loader reads, each shard's manifest before its tar."""
    sizes = {
        blob.name.removeprefix(f"{prefix}/"): int(blob.size)
        for part in ("shards/", "manifests/shards/")
        for blob in container.list_blobs(name_starts_with=f"{prefix}/{part}")
    }
    yield (
        f"{prefix}/manifests/pipeline-state.json",
        root / "manifests/pipeline-state.json",
        state_sha256,
    )
    shard_count = json.loads((root / "manifests/pipeline-state.json").read_text())[
        "next_shard_index"
    ]
    for index in range(shard_count):
        tar = f"{name}-{index:06d}.tar"
        manifest = f"manifests/shards/{tar}.manifest.json"
        yield f"{prefix}/{manifest}", root / manifest, sizes[manifest]
        yield (
            f"{prefix}/shards/{tar}",
            root / "shards" / tar,
            json.loads((root / manifest).read_text())["archive_sha256"],
        )
        idx = f"shards/{tar}.idx"
        yield f"{prefix}/{idx}", root / idx, sizes[idx]


def prepared_items(
    container: Container, root: Path, prefix: str, info_sha256: str
) -> Iterable[tuple[str, Path, str | int]]:
    """An energon-prepared dataset: .nv-meta/.info.json first, then every shard and index
    by size, then the rest of .nv-meta/ and sizes.json by their blob sizes."""
    sizes = {
        blob.name.removeprefix(f"{prefix}/"): int(blob.size)
        for blob in container.list_blobs(name_starts_with=f"{prefix}/")
    }
    info = ".nv-meta/.info.json"
    yield f"{prefix}/{info}", root / info, info_sha256
    counts = json.loads((root / info).read_text())["shard_counts"]
    for tar, count in counts.items():
        yield f"{prefix}/{tar}", root / tar, sizes[tar]
        yield f"{prefix}/{tar}.idx", root / f"{tar}.idx", (int(count) + 1) * 8
    for name in sorted(sizes):
        if name != info and (name.startswith(".nv-meta/") or name == "sizes.json"):
            yield f"{prefix}/{name}", root / name, sizes[name]


def fetch_dataset(container: Container, datasets_root: Path, key: str) -> None:
    if key in WDS_DATASETS:
        name, prefix, state_sha256 = WDS_DATASETS[key]
        items = wds_items(container, datasets_root / name, name, prefix, state_sha256)
    else:
        name, prefix, info_sha256 = PREPARED_DATASETS[key]
        items = prepared_items(container, datasets_root / name, prefix, info_sha256)
    fetch_all(container, items, f"{name} -> {datasets_root / name}")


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
    parser.add_argument(
        "--only",
        action="append",
        choices=[*CHECKPOINT_SETS, "coco1000", *WDS_DATASETS, *PREPARED_DATASETS],
        help="what to fetch (repeatable); default: checkpoint and coco1000",
    )
    parser.add_argument("--checkpoints-root", default=os.environ.get("VLM_CHECKPOINTS"))
    parser.add_argument("--coco1000", default=os.environ.get("VLM_COCO1000"))
    parser.add_argument("--datasets-root", default=os.environ.get("VLM_DATASETS"))
    args = parser.parse_args()
    wanted = args.only or ["checkpoint", "coco1000"]
    checkpoints = list(
        dict.fromkeys(name for item in wanted for name in CHECKPOINT_SETS.get(item, []))
    )
    if checkpoints and not args.checkpoints_root:
        parser.error("set VLM_CHECKPOINTS (source devtools/cluster_env.sh) or --checkpoints-root")
    if "coco1000" in wanted and not args.coco1000:
        parser.error("set VLM_COCO1000 (source devtools/cluster_env.sh) or --coco1000")
    datasets = [item for item in wanted if item in WDS_DATASETS or item in PREPARED_DATASETS]
    if datasets and not args.datasets_root:
        parser.error("set VLM_DATASETS (source devtools/cluster_env.sh) or --datasets-root")
    container = container_from_env()
    for name in checkpoints:
        fetch_checkpoint(container, Path(args.checkpoints_root), name)
    if "coco1000" in wanted:
        fetch_coco1000(container, Path(args.coco1000))
    for key in datasets:
        fetch_dataset(container, Path(args.datasets_root), key)


if __name__ == "__main__":
    main()
