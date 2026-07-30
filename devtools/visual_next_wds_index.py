"""Resumably index prepared WDS image members for sealed panel deduplication.

One SQLite transaction commits each shard, so interruption loses at most one
shard. The final manifest/descriptor are emitted only after every selected shard
is indexed. A limited scan is validation-only and can never masquerade as a
complete campaign reference.
"""

from __future__ import annotations

import argparse
import io
import json
import sqlite3
import tarfile
from pathlib import Path

from PIL import Image

from devtools.visual_next_panel import (
    DEDUP_ALGORITHM,
    PHASH_ALGORITHM,
    REFERENCE_SCHEMA,
    _phash_image,
    file_sha256,
    phash_chunks,
    validate_phash,
    validate_sha256,
)

IMAGE_SUFFIXES = frozenset({".jpg", ".jpeg", ".png", ".webp", ".bmp", ".gif"})


def _atomic_json(path: Path, value: dict) -> None:
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2, sort_keys=True) + "\n")
    temporary.replace(path)


def _schema(connection: sqlite3.Connection) -> None:
    connection.executescript(
        """
        PRAGMA journal_mode=WAL;
        PRAGMA synchronous=FULL;
        CREATE TABLE IF NOT EXISTS refs (
            id INTEGER PRIMARY KEY,
            sha256 TEXT NOT NULL,
            phash TEXT NOT NULL,
            shard TEXT NOT NULL,
            sample_id TEXT NOT NULL,
            member TEXT NOT NULL,
            c0 INTEGER NOT NULL, c1 INTEGER NOT NULL, c2 INTEGER NOT NULL,
            c3 INTEGER NOT NULL, c4 INTEGER NOT NULL, c5 INTEGER NOT NULL,
            c6 INTEGER NOT NULL,
            UNIQUE(shard, member)
        );
        CREATE INDEX IF NOT EXISTS refs_sha256 ON refs(sha256);
        CREATE INDEX IF NOT EXISTS refs_c0 ON refs(c0);
        CREATE INDEX IF NOT EXISTS refs_c1 ON refs(c1);
        CREATE INDEX IF NOT EXISTS refs_c2 ON refs(c2);
        CREATE INDEX IF NOT EXISTS refs_c3 ON refs(c3);
        CREATE INDEX IF NOT EXISTS refs_c4 ON refs(c4);
        CREATE INDEX IF NOT EXISTS refs_c5 ON refs(c5);
        CREATE INDEX IF NOT EXISTS refs_c6 ON refs(c6);
        CREATE TABLE IF NOT EXISTS completed_shards (
            shard TEXT PRIMARY KEY,
            size_bytes INTEGER NOT NULL,
            mtime_ns INTEGER NOT NULL,
            image_rows INTEGER NOT NULL
        );
        CREATE TABLE IF NOT EXISTS metadata (key TEXT PRIMARY KEY, value TEXT NOT NULL);
        """
    )


def _metadata(
    role: str,
    dataset_name: str,
    dataset_version: str,
    cleanup_policy: str,
    wds_root: Path,
) -> dict[str, str]:
    if role not in {"bee", "clean_honey"}:
        raise ValueError("role must be bee or clean_honey")
    if role == "clean_honey" and cleanup_policy != "strip-empty-think-v1":
        raise ValueError("clean_honey requires --cleanup-policy strip-empty-think-v1")
    if role == "bee" and cleanup_policy != "none":
        raise ValueError("bee requires --cleanup-policy none")
    if not dataset_name or not dataset_version:
        raise ValueError("explicit dataset name and immutable version are required")
    return {
        "role": role,
        "dataset_name": dataset_name,
        "dataset_version": dataset_version,
        "cleanup_policy": cleanup_policy,
        "wds_root": str(wds_root.resolve()),
        "phash_algorithm": PHASH_ALGORITHM,
        "dedup_algorithm": DEDUP_ALGORITHM,
    }


def _pin_metadata(connection: sqlite3.Connection, expected: dict[str, str]) -> None:
    existing = dict(connection.execute("SELECT key,value FROM metadata"))
    if existing and existing != expected:
        raise ValueError(
            "resume metadata differs from existing index; choose a new output directory"
        )
    if not existing:
        connection.executemany("INSERT INTO metadata(key,value) VALUES (?,?)", expected.items())
        connection.commit()


def _image_rows(shard: Path):
    with tarfile.open(shard, mode="r:") as archive:
        for member in archive:
            suffix = Path(member.name).suffix.casefold()
            if not member.isfile() or suffix not in IMAGE_SUFFIXES:
                continue
            stream = archive.extractfile(member)
            if stream is None:
                raise ValueError(f"{shard}:{member.name}: image member is unreadable")
            payload = stream.read()
            sha = __import__("hashlib").sha256(payload).hexdigest()
            try:
                with Image.open(io.BytesIO(payload)) as image:
                    phash = _phash_image(image)
            except Exception as error:  # noqa: BLE001 - corrupt reference must be explicit
                raise ValueError(f"{shard}:{member.name}: image decode failed") from error
            validate_sha256(sha, member.name)
            validate_phash(phash, member.name)
            sample_id = member.name.split(".", 1)[0]
            yield (sha, phash, shard.name, sample_id, member.name, *phash_chunks(int(phash, 16)))


def _index_shard(connection: sqlite3.Connection, shard: Path) -> int:
    stat = shard.stat()
    completed = connection.execute(
        "SELECT size_bytes,mtime_ns,image_rows FROM completed_shards WHERE shard=?", (shard.name,)
    ).fetchone()
    if completed:
        if completed[:2] != (stat.st_size, stat.st_mtime_ns):
            raise ValueError(f"completed shard changed on disk: {shard}")
        return int(completed[2])
    rows = list(_image_rows(shard))
    with connection:
        connection.executemany(
            "INSERT INTO refs(sha256,phash,shard,sample_id,member,c0,c1,c2,c3,c4,c5,c6) "
            "VALUES (?,?,?,?,?,?,?,?,?,?,?,?)",
            rows,
        )
        connection.execute(
            "INSERT INTO completed_shards(shard,size_bytes,mtime_ns,image_rows) VALUES (?,?,?,?)",
            (shard.name, stat.st_size, stat.st_mtime_ns, len(rows)),
        )
    return len(rows)


def _finalize(
    connection: sqlite3.Connection,
    output_dir: Path,
    metadata: dict[str, str],
    expected_shards: int,
) -> Path:
    completed = int(connection.execute("SELECT COUNT(*) FROM completed_shards").fetchone()[0])
    if completed != expected_shards:
        raise ValueError(f"cannot finalize partial index: {completed}/{expected_shards} shards")
    manifest = output_dir / "reference-images.jsonl"
    temporary = manifest.with_suffix(".jsonl.tmp")
    with temporary.open("w") as stream:
        for sha, phash, shard, sample_id, member in connection.execute(
            "SELECT sha256,phash,shard,sample_id,member FROM refs ORDER BY shard,member"
        ):
            stream.write(
                json.dumps(
                    {
                        "image_sha256": sha,
                        "perceptual_hash": phash,
                        "shard": shard,
                        "sample_id": sample_id,
                        "member": member,
                    },
                    sort_keys=True,
                )
                + "\n"
            )
    temporary.replace(manifest)
    database = output_dir / "reference.sqlite"
    connection.execute("PRAGMA wal_checkpoint(TRUNCATE)")
    connection.execute("VACUUM")
    row_count = int(connection.execute("SELECT COUNT(*) FROM refs").fetchone()[0])
    descriptor = {
        "schema": REFERENCE_SCHEMA,
        "role": metadata["role"],
        "dataset_name": metadata["dataset_name"],
        "dataset_version": metadata["dataset_version"],
        "cleanup_policy": metadata["cleanup_policy"],
        "row_count": row_count,
        "phash_algorithm": PHASH_ALGORITHM,
        "dedup_algorithm": DEDUP_ALGORITHM,
        "manifest_path": str(manifest.resolve()),
        "manifest_sha256": file_sha256(manifest),
        "dedup_index_path": str(database.resolve()),
        "dedup_index_sha256": file_sha256(database),
        "complete": True,
    }
    descriptor_path = output_dir / "reference-index.json"
    _atomic_json(descriptor_path, descriptor)
    return descriptor_path


def build_index(
    wds_root: Path,
    output_dir: Path,
    *,
    role: str,
    dataset_name: str,
    dataset_version: str,
    cleanup_policy: str,
    limit_shards: int | None = None,
    dry_run: bool = False,
) -> dict[str, object]:
    shards = sorted(wds_root.glob("*.tar"))
    if not shards:
        raise FileNotFoundError(f"no *.tar shards under {wds_root}")
    metadata = _metadata(role, dataset_name, dataset_version, cleanup_policy, wds_root)
    selected = shards[:limit_shards] if limit_shards is not None else shards
    if dry_run:
        return {
            "metadata": metadata,
            "total_shards": len(shards),
            "selected_shards": len(selected),
            "first_shard": str(selected[0]),
            "would_finalize": limit_shards is None,
        }
    output_dir.mkdir(parents=True, exist_ok=True)
    database = output_dir / "reference.sqlite"
    connection = sqlite3.connect(database)
    try:
        _schema(connection)
        _pin_metadata(connection, metadata)
        rows = sum(_index_shard(connection, shard) for shard in selected)
        descriptor = None
        if limit_shards is None:
            descriptor = str(_finalize(connection, output_dir, metadata, len(shards)))
        progress = {
            "metadata": metadata,
            "total_shards": len(shards),
            "selected_shards": len(selected),
            "completed_shards": int(
                connection.execute("SELECT COUNT(*) FROM completed_shards").fetchone()[0]
            ),
            "selected_image_rows": rows,
            "descriptor": descriptor,
        }
        _atomic_json(output_dir / "progress.json", progress)
        return progress
    finally:
        connection.close()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--wds-root", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--role", choices=("bee", "clean_honey"), required=True)
    parser.add_argument("--dataset-name", required=True)
    parser.add_argument("--dataset-version", required=True)
    parser.add_argument("--cleanup-policy", choices=("none", "strip-empty-think-v1"), required=True)
    parser.add_argument("--limit-shards", type=int)
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    result = build_index(
        args.wds_root,
        args.output_dir,
        role=args.role,
        dataset_name=args.dataset_name,
        dataset_version=args.dataset_version,
        cleanup_policy=args.cleanup_policy,
        limit_shards=args.limit_shards,
        dry_run=args.dry_run,
    )
    print(json.dumps(result, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
