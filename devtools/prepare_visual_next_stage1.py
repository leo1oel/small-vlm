"""Deterministically prepare four million Visual-Next stage-1 samples.

Conversion is an array-safe transaction per source parquet.  Finalization is a
separate, single job which consumes committed segments in manifest order.
"""

from __future__ import annotations

import argparse
import hashlib
import io
import json
import os
import subprocess
import tarfile
import tempfile
import time
from collections.abc import Iterator
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

import pyarrow.parquet as pq
import requests
from huggingface_hub import HfApi, hf_hub_url
from PIL import Image

REPO_ID = "mvp-lab/LLaVA-OneVision-1.5-Mid-Training-85M"
REVISION = "6ca51e61173b24e5b80958a5ed1383aad2981fd8"
PREFIX = "datacomp1b/EN/"
TARGET = 4_000_000
SHARD_SIZE = 1_000
MANIFEST_VERSION = 1
EXPECTED_FILES = 439
EXPECTED_BYTES = 1_423_391_961_998
INITIAL_SOURCE_FILES = 371


def atomic_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(
        "w", dir=path.parent, prefix=f".{path.name}.", delete=False
    ) as stream:
        tmp = Path(stream.name)
        json.dump(value, stream, sort_keys=True, indent=2)
        stream.write("\n")
        stream.flush()
        os.fsync(stream.fileno())
    tmp.replace(path)


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        while block := stream.read(8 << 20):
            digest.update(block)
    return digest.hexdigest()


def checked_roots(hf_home: str, output: str) -> tuple[Path, Path]:
    hf, out = Path(hf_home), Path(output)
    if not hf.is_absolute() or not out.is_absolute():
        raise ValueError("HF_HOME and --output-root must both be absolute")
    home = Path.home().resolve()
    if hf.resolve() == home or home in hf.resolve().parents:
        raise ValueError(f"HF_HOME must be outside HOME ({home})")
    return hf, out


def seal_manifest(root: Path, hf_home: Path) -> Path:
    """Make the only dynamic Hub listing used by the pipeline."""
    del hf_home  # Hub inventory lookup does not write model/data payloads.
    api = HfApi()
    info = api.dataset_info(REPO_ID, revision=REVISION, files_metadata=True)
    files: list[dict[str, Any]] = []
    for sibling in info.siblings or []:
        if not sibling.rfilename.startswith(PREFIX) or not sibling.rfilename.endswith(".parquet"):
            continue
        lfs = sibling.lfs
        digest = lfs.get("sha256") if isinstance(lfs, dict) else getattr(lfs, "sha256", None)
        if not isinstance(sibling.size, int) or sibling.size <= 0 or not isinstance(digest, str):
            raise RuntimeError(f"Hub did not return LFS size/hash for {sibling.rfilename}")
        files.append({"path": sibling.rfilename, "size": sibling.size, "sha256": digest})
    files.sort(key=lambda item: item["path"])
    manifest = {
        "version": MANIFEST_VERSION,
        "repo_id": REPO_ID,
        "revision": REVISION,
        "prefix": PREFIX.rstrip("/"),
        "file_count": len(files),
        "total_bytes": sum(item["size"] for item in files),
        "files": files,
    }
    if not files:
        raise RuntimeError("sealed manifest would be empty")
    if len(files) != EXPECTED_FILES or manifest["total_bytes"] != EXPECTED_BYTES:
        raise RuntimeError(
            f"pinned corpus inventory changed: got {len(files)} files / {manifest['total_bytes']} bytes; "
            f"expected {EXPECTED_FILES} / {EXPECTED_BYTES}"
        )
    path = root / "source-manifest.json"
    if path.exists() and json.loads(path.read_text()) != manifest:
        raise RuntimeError("sealed source manifest differs; use a new output root")
    atomic_json(path, manifest)
    return path


def load_manifest(root: Path) -> tuple[dict[str, Any], str]:
    path = root / "source-manifest.json"
    if not path.is_file():
        raise RuntimeError("source manifest is not sealed; run seal first")
    manifest = json.loads(path.read_text())
    expected = {"repo_id": REPO_ID, "revision": REVISION, "prefix": PREFIX.rstrip("/")}
    if any(manifest.get(key) != value for key, value in expected.items()):
        raise RuntimeError("source manifest does not match the pinned corpus contract")
    files = manifest.get("files")
    if not isinstance(files, list) or files != sorted(files, key=lambda item: item["path"]):
        raise RuntimeError("manifest files are not a lexical list")
    return manifest, sha256_file(path)


def assigned_sources(
    files: list[dict[str, Any]], task_id: int, num_tasks: int
) -> list[dict[str, Any]]:
    if num_tasks <= 0 or not 0 <= task_id < num_tasks:
        raise ValueError("require 0 <= task-id < num-tasks")
    return [entry for index, entry in enumerate(files) if index % num_tasks == task_id]


def source_identity(entry: dict[str, Any], manifest_sha: str) -> str:
    value = f"{manifest_sha}\0{REVISION}\0{entry['path']}\0{entry['size']}\0{entry['sha256']}"
    return hashlib.sha256(value.encode()).hexdigest()


def download_source(entry: dict[str, Any], destination: Path) -> None:
    url = hf_hub_url(REPO_ID, entry["path"], repo_type="dataset", revision=REVISION)
    partial = destination.with_suffix(".part")
    for attempt in range(3):
        partial.unlink(missing_ok=True)
        digest, size = hashlib.sha256(), 0
        try:
            with requests.get(url, stream=True, timeout=(30, 300)) as response:
                response.raise_for_status()
                with partial.open("wb") as stream:
                    for block in response.iter_content(8 << 20):
                        if block:
                            stream.write(block)
                            digest.update(block)
                            size += len(block)
                    stream.flush()
                    os.fsync(stream.fileno())
            if size != entry["size"] or digest.hexdigest() != entry["sha256"]:
                raise RuntimeError(f"download size/hash mismatch for {entry['path']}")
            partial.replace(destination)
            return
        except (RuntimeError, requests.RequestException) as error:
            partial.unlink(missing_ok=True)
            if attempt == 2:
                raise RuntimeError(
                    f"download failed after 3 attempts for {entry['path']}"
                ) from error
            time.sleep(2**attempt)


def encode_row(row: dict[str, Any]) -> tuple[bytes, str] | None:
    image, caption, sample_id = row.get("image"), row.get("caption"), row.get("id")
    if not isinstance(image, dict) or not isinstance(image.get("bytes"), bytes):
        return None
    if not isinstance(caption, str) or not isinstance(sample_id, str):
        return None
    try:
        with Image.open(io.BytesIO(image["bytes"])) as decoded:
            decoded.load()
            output = io.BytesIO()
            decoded.save(output, format="PNG")
    except (OSError, SyntaxError, ValueError):
        return None
    return output.getvalue(), sample_id


def add_bytes(archive: tarfile.TarFile, name: str, payload: bytes) -> None:
    info = tarfile.TarInfo(name)
    info.size, info.mtime, info.mode = len(payload), 0, 0o644
    archive.addfile(info, io.BytesIO(payload))


def convert_one(root: Path, entry: dict[str, Any], manifest_sha: str, image_workers: int) -> int:
    identity = source_identity(entry, manifest_sha)
    segment_dir = root / "segments"
    segment, marker = segment_dir / f"{identity}.tar", segment_dir / f"{identity}.json"
    provenance = {
        "identity": identity,
        "source_path": entry["path"],
        "source_revision": REVISION,
        "source_size": entry["size"],
        "source_sha256": entry["sha256"],
        "manifest_sha256": manifest_sha,
    }
    if marker.is_file():
        saved = json.loads(marker.read_text())
        if any(saved.get(k) != v for k, v in provenance.items()) or not segment.is_file():
            raise RuntimeError(f"resume marker identity mismatch for {entry['path']}")
        if sha256_file(segment) != saved.get("segment_sha256"):
            raise RuntimeError(f"committed segment changed: {segment}")
        return int(saved["valid_rows"])

    segment_dir.mkdir(parents=True, exist_ok=True)
    work_parent = root / "work" / identity
    work_parent.mkdir(parents=True, exist_ok=True)
    # A killed attempt leaves only identity-scoped work.  The next attempt removes it.
    for stale in work_parent.iterdir():
        if stale.is_file():
            stale.unlink()
    parquet, partial = work_parent / "source.parquet", work_parent / "segment.tar.part"
    download_source(entry, parquet)
    pf = pq.ParquetFile(parquet)
    if pf.schema_arrow.names != ["id", "image", "caption"]:
        raise RuntimeError(f"unexpected parquet schema for {entry['path']}: {pf.schema_arrow}")
    valid = rejected = source_row = 0
    with tarfile.open(partial, "w:") as archive, ThreadPoolExecutor(image_workers) as pool:
        for batch in pf.iter_batches(batch_size=128, columns=["id", "image", "caption"]):
            rows = batch.to_pylist()
            for row, encoded in zip(rows, pool.map(encode_row, rows), strict=True):
                row_number, source_row = source_row, source_row + 1
                if encoded is None:
                    rejected += 1
                    continue
                png, sample_id = encoded
                local = f"{valid:010d}"
                annotation = {
                    "id": sample_id,
                    "source": f"{REPO_ID}/{PREFIX.rstrip('/')}",
                    "source_revision": REVISION,
                    "source_file": entry["path"],
                    "source_row": row_number,
                    "messages": [
                        {
                            "role": "user",
                            "content": [{"type": "image", "path": f"{local}.img0.png"}],
                        },
                        {"role": "assistant", "content": row["caption"]},
                    ],
                }
                add_bytes(archive, f"{local}.img0.png", png)
                add_bytes(
                    archive,
                    f"{local}.json",
                    json.dumps(annotation, ensure_ascii=False, separators=(",", ":")).encode(),
                )
                valid += 1
    partial.replace(segment)
    provenance.update(
        source_rows=source_row,
        valid_rows=valid,
        rejected_rows=rejected,
        segment_sha256=sha256_file(segment),
    )
    atomic_json(marker, provenance)
    parquet.unlink(missing_ok=True)
    return valid


def convert(
    root: Path,
    manifest: dict[str, Any],
    manifest_sha: str,
    workers: int,
    task_id: int,
    num_tasks: int,
    source_limit: int,
) -> None:
    files = manifest["files"]
    if not 0 < source_limit <= len(files):
        raise ValueError(f"source-limit must be in [1, {len(files)}]")
    entries = assigned_sources(files[:source_limit], task_id, num_tasks)
    for position, entry in enumerate(entries, 1):
        valid = convert_one(root, entry, manifest_sha, workers)
        print(
            f"task {task_id}/{num_tasks}: committed {entry['path']} ({valid} valid; {position}/{len(entries)})",
            flush=True,
        )


def _iter_segment(segment: Path) -> Iterator[tuple[bytes, dict[str, Any]]]:
    with tarfile.open(segment, "r:") as archive:
        members = iter(archive)
        while image_member := next(members, None):
            annotation_member = next(members, None)
            if annotation_member is None:
                raise RuntimeError(f"malformed committed segment {segment}")
            image, annotation = (
                archive.extractfile(image_member),
                archive.extractfile(annotation_member),
            )
            if image is None or annotation is None or not image_member.name.endswith(".img0.png"):
                raise RuntimeError(f"malformed committed segment {segment}")
            yield image.read(), json.loads(annotation.read())


def contiguous_segments(
    root: Path, manifest: dict[str, Any], manifest_sha: str, target: int
) -> list[Path]:
    segments, available = [], 0
    for entry in manifest["files"]:
        identity = source_identity(entry, manifest_sha)
        segment, marker = (
            root / "segments" / f"{identity}.tar",
            root / "segments" / f"{identity}.json",
        )
        if not marker.is_file():
            raise RuntimeError(f"missing lexical source position before target: {entry['path']}")
        saved = json.loads(marker.read_text())
        if (
            saved.get("identity") != identity
            or not segment.is_file()
            or sha256_file(segment) != saved.get("segment_sha256")
        ):
            raise RuntimeError(f"invalid committed source: {entry['path']}")
        segments.append(segment)
        available += int(saved["valid_rows"])
        if available >= target:
            return segments
    raise RuntimeError(f"source exhausted with {available:,} valid examples; need {target:,}")


def finalize(
    root: Path,
    manifest: dict[str, Any],
    manifest_sha: str,
    energon: str,
    target: int = TARGET,
    shard_size: int = SHARD_SIZE,
) -> None:
    if target <= 0 or shard_size <= 0 or target % shard_size:
        raise ValueError("target must be positive and divisible by shard-size")
    lock = root / ".finalizing"
    try:
        lock.mkdir()
    except FileExistsError as exc:
        raise RuntimeError(
            "another finalizer is running (remove stale .finalizing only after verifying it stopped)"
        ) from exc
    try:
        segments = contiguous_segments(root, manifest, manifest_sha, target)
        output = root / "train-wds"
        output.mkdir(parents=True, exist_ok=True)
        value = {"manifest_sha256": manifest_sha, "target": target, "shard_size": shard_size}
        binding = root / "finalize-binding.json"
        if binding.exists() and json.loads(binding.read_text()) != value:
            raise RuntimeError("finalization contract changed; use a new output root")
        atomic_json(binding, value)
        completed = sorted(output.glob("[0-9]" * 5 + ".tar"))
        expected = [f"{i:05d}.tar" for i in range(len(completed))]
        if [path.name for path in completed] != expected:
            raise RuntimeError("non-contiguous finalized shards")
        skip, global_index = len(completed) * shard_size, 0
        for segment in segments:
            for image, annotation in _iter_segment(segment):
                if global_index < skip:
                    global_index += 1
                    continue
                if global_index >= target:
                    break
                shard_index = global_index // shard_size
                partial = output / f"{shard_index:05d}.tar.part"
                if global_index % shard_size == 0:
                    partial.unlink(missing_ok=True)
                    shard = tarfile.open(partial, "w:")
                key = f"{global_index:010d}"
                annotation["messages"][0]["content"][0]["path"] = f"{key}.img0.png"
                add_bytes(shard, f"{key}.img0.png", image)
                add_bytes(
                    shard,
                    f"{key}.json",
                    json.dumps(annotation, ensure_ascii=False, separators=(",", ":")).encode(),
                )
                global_index += 1
                if global_index % shard_size == 0:
                    shard.close()
                    partial.replace(output / f"{shard_index:05d}.tar")
            if global_index >= target:
                break
        if (
            global_index != target
            or len(list(output.glob("[0-9]" * 5 + ".tar"))) != target // shard_size
        ):
            raise RuntimeError(f"final output is not exactly {target:,} examples")
        pattern = f"train:{{{0:05d}..{target // shard_size - 1:05d}}}.tar"
        subprocess.run(
            [
                energon,
                "prepare",
                str(output),
                "--non-interactive",
                "--sample-type",
                "CrudeWebdataset",
                "--split-parts",
                pattern,
                "--num-workers",
                "8",
                "--force-overwrite",
            ],
            check=True,
        )
        info = json.loads((output / ".nv-meta/.info.json").read_text())
        counts = info.get("shard_counts", {})
        if (
            len(counts) != target // shard_size
            or sum(counts.values()) != target
            or set(counts.values()) != {shard_size}
        ):
            raise RuntimeError(
                f"Energon metadata does not validate exactly {target:,} fixed-size samples"
            )
        atomic_json(root / "COMPLETE.json", {**value, "examples": target, "shards": len(counts)})
    finally:
        lock.rmdir()


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("command", choices=("seal", "convert", "finalize"))
    parser.add_argument("--output-root", required=True)
    parser.add_argument("--image-workers", type=int, default=8)
    parser.add_argument("--task-id", type=int, default=0)
    parser.add_argument("--num-tasks", type=int, default=1)
    parser.add_argument("--source-limit", type=int, default=INITIAL_SOURCE_FILES)
    parser.add_argument("--energon", default="energon")
    args = parser.parse_args()
    hf, root = checked_roots(os.environ.get("HF_HOME", ""), args.output_root)
    os.environ["HF_HOME"] = str(hf)
    if args.command == "seal":
        seal_manifest(root, hf)
        return
    manifest, manifest_sha = load_manifest(root)
    if args.command == "convert":
        convert(
            root,
            manifest,
            manifest_sha,
            args.image_workers,
            args.task_id,
            args.num_tasks,
            args.source_limit,
        )
    else:
        finalize(root, manifest, manifest_sha, args.energon)


if __name__ == "__main__":
    main()
