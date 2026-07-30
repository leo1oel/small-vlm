"""Resumably index prepared WDS image members for sealed panel deduplication.

One SQLite transaction commits each shard, so interruption loses at most one
shard. The final manifest/descriptor are emitted only after every selected shard
is indexed. A limited scan is validation-only and can never masquerade as a
complete campaign reference.
"""

from __future__ import annotations

import argparse
import hashlib
import io
import json
import sqlite3
import tarfile
import uuid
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
INDEX_FORMAT_VERSION = "sqlite-mih7-wds-v3"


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
            sha256 TEXT NOT NULL,
            image_rows INTEGER NOT NULL
        );
        CREATE TABLE IF NOT EXISTS samples (
            shard TEXT NOT NULL, sample_id TEXT NOT NULL,
            annotation_sha256 TEXT NOT NULL, cleaned_sha256 TEXT NOT NULL,
            empty_think_removed INTEGER NOT NULL, retained INTEGER NOT NULL,
            PRIMARY KEY(shard, sample_id)
        );
        CREATE TABLE IF NOT EXISTS metadata (key TEXT PRIMARY KEY, value TEXT NOT NULL);
        """
    )


def _metadata(
    role: str,
    dataset_name: str,
    cleanup_policy: str,
    wds_root: Path,
) -> dict[str, str]:
    if role not in {"bee", "clean_honey"}:
        raise ValueError("role must be bee or clean_honey")
    if role == "clean_honey" and cleanup_policy != "strip-empty-think-v1":
        raise ValueError("clean_honey requires --cleanup-policy strip-empty-think-v1")
    if role == "bee" and cleanup_policy != "none":
        raise ValueError("bee requires --cleanup-policy none")
    if not dataset_name:
        raise ValueError("explicit dataset name is required")
    info_path = wds_root / ".nv-meta/.info.json"
    uuid_path = wds_root / ".nv-meta/index.uuid"
    if not info_path.is_file() or not uuid_path.is_file():
        raise FileNotFoundError("prepared WDS requires .nv-meta/.info.json and index.uuid")
    index_uuid = uuid_path.read_text().strip()
    if str(uuid.UUID(index_uuid)) != index_uuid:
        raise ValueError("prepared WDS index.uuid is not a canonical UUID")
    info_sha256 = file_sha256(info_path)
    info = json.loads(info_path.read_text())
    shard_counts = info.get("shard_counts")
    if (
        not isinstance(shard_counts, dict)
        or not shard_counts
        or any(
            not isinstance(name, str)
            or not name.endswith(".tar")
            or not isinstance(count, int)
            or count <= 0
            for name, count in shard_counts.items()
        )
    ):
        raise ValueError("prepared WDS .info.json requires positive per-tar shard_counts")
    canonical_shards = json.dumps(shard_counts, sort_keys=True, separators=(",", ":"))
    actual_shards = {path.name for path in wds_root.glob("*.tar")}
    if actual_shards != set(shard_counts):
        missing = sorted(set(shard_counts) - actual_shards)
        extra = sorted(actual_shards - set(shard_counts))
        raise ValueError(f"prepared WDS tar set mismatch; missing={missing[:3]} extra={extra[:3]}")
    return {
        "role": role,
        "dataset_name": dataset_name,
        "dataset_version": f"energon-{index_uuid}-{info_sha256}",
        "source_index_uuid": index_uuid,
        "source_info_sha256": info_sha256,
        "source_shard_counts": canonical_shards,
        "source_shard_manifest_sha256": hashlib.sha256(canonical_shards.encode()).hexdigest(),
        "source_shard_count": str(len(shard_counts)),
        "source_sample_count": str(sum(shard_counts.values())),
        "cleanup_policy": cleanup_policy,
        "wds_root": str(wds_root.resolve()),
        "phash_algorithm": PHASH_ALGORITHM,
        "dedup_algorithm": DEDUP_ALGORITHM,
        "index_format_version": INDEX_FORMAT_VERSION,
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


def _clean_annotation(payload: bytes, role: str) -> tuple[str, str, int, int]:
    original = hashlib.sha256(payload).hexdigest()
    data = json.loads(payload)
    if role == "clean_honey":
        from vlm.data.data_arguments import DataArguments
        from vlm.data.energon_dataset import messages_to_conversations

        messages = data.get("messages")
        if not isinstance(messages, list):
            raise ValueError("clean-Honey record must contain a messages list")
        raw = messages_to_conversations(messages, DataArguments(strip_empty_think=False))
        cleaned = messages_to_conversations(messages, DataArguments(strip_empty_think=True))
        removed = sum(
            before["value"] != after["value"] and after["from"] == "gpt"
            for before, after in zip(raw, cleaned, strict=True)
        )
        canonical_value = cleaned
        retained = int(
            not any("<think" in turn["value"] or "</think>" in turn["value"] for turn in cleaned)
        )
    else:
        removed = 0
        retained = 1
        canonical_value = data
    canonical = json.dumps(canonical_value, sort_keys=True, separators=(",", ":")).encode()
    return original, hashlib.sha256(canonical).hexdigest(), removed, retained


def _shard_rows(shard: Path, role: str):
    samples: dict[str, dict[str, object]] = {}
    with tarfile.open(shard, mode="r:") as archive:
        for member in archive:
            if not member.isfile():
                continue
            stream = archive.extractfile(member)
            if stream is None:
                raise ValueError(f"{shard}:{member.name}: image member is unreadable")
            payload = stream.read()
            sample_id = member.name.split(".", 1)[0]
            sample = samples.setdefault(sample_id, {"images": []})
            suffix = Path(member.name).suffix.casefold()
            if suffix == ".json":
                sample["annotation"] = _clean_annotation(payload, role)
                continue
            if suffix not in IMAGE_SUFFIXES:
                continue
            sha = hashlib.sha256(payload).hexdigest()
            try:
                with Image.open(io.BytesIO(payload)) as image:
                    phash = _phash_image(image)
            except Exception as error:  # noqa: BLE001 - corrupt reference must be explicit
                raise ValueError(f"{shard}:{member.name}: image decode failed") from error
            validate_sha256(sha, member.name)
            validate_phash(phash, member.name)
            sample["images"].append(
                (sha, phash, shard.name, sample_id, member.name, *phash_chunks(int(phash, 16)))
            )
    image_rows, sample_rows = [], []
    for sample_id in sorted(samples):
        sample = samples[sample_id]
        annotation = sample.get("annotation")
        if annotation is None:
            raise ValueError(f"{shard}:{sample_id}: image sample lacks annotation")
        original, cleaned, removed, retained = annotation
        sample_rows.append((shard.name, sample_id, original, cleaned, removed, retained))
        if retained:
            image_rows.extend(sample["images"])
    return image_rows, sample_rows


def _index_shard(connection: sqlite3.Connection, shard: Path) -> int:
    stat = shard.stat()
    shard_sha256 = file_sha256(shard)
    completed = connection.execute(
        "SELECT size_bytes,mtime_ns,sha256,image_rows FROM completed_shards WHERE shard=?",
        (shard.name,),
    ).fetchone()
    if completed:
        if completed[:2] != (stat.st_size, stat.st_mtime_ns) or completed[2] != shard_sha256:
            raise ValueError(f"completed shard changed on disk: {shard}")
        return int(completed[3])
    role = dict(connection.execute("SELECT key,value FROM metadata"))["role"]
    rows, samples = _shard_rows(shard, role)
    shard_counts = json.loads(
        dict(connection.execute("SELECT key,value FROM metadata"))["source_shard_counts"]
    )
    if len(samples) != shard_counts[shard.name]:
        raise ValueError(
            f"{shard}: sample count {len(samples)} != authoritative {shard_counts[shard.name]}"
        )
    with connection:
        connection.executemany(
            "INSERT INTO refs(sha256,phash,shard,sample_id,member,c0,c1,c2,c3,c4,c5,c6) "
            "VALUES (?,?,?,?,?,?,?,?,?,?,?,?)",
            rows,
        )
        connection.execute(
            "INSERT INTO completed_shards(shard,size_bytes,mtime_ns,sha256,image_rows) "
            "VALUES (?,?,?,?,?)",
            (shard.name, stat.st_size, stat.st_mtime_ns, shard_sha256, len(rows)),
        )
        connection.executemany(
            "INSERT INTO samples(shard,sample_id,annotation_sha256,cleaned_sha256,"
            "empty_think_removed,retained) VALUES (?,?,?,?,?,?)",
            samples,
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
    shard_counts = json.loads(metadata["source_shard_counts"])
    indexed_counts = dict(
        connection.execute("SELECT shard,COUNT(*) FROM samples GROUP BY shard ORDER BY shard")
    )
    if indexed_counts != shard_counts:
        raise ValueError("indexed per-shard sample counts differ from authoritative manifest")
    if connection.execute("PRAGMA quick_check").fetchone()[0] != "ok":
        raise ValueError("SQLite reference index failed quick_check")
    database = output_dir / "reference.sqlite"
    connection.execute("PRAGMA wal_checkpoint(TRUNCATE)")
    row_count = int(connection.execute("SELECT COUNT(*) FROM refs").fetchone()[0])
    records = int(connection.execute("SELECT COUNT(*) FROM samples").fetchone()[0])
    retained = int(connection.execute("SELECT SUM(retained) FROM samples").fetchone()[0] or 0)
    removed = int(
        connection.execute("SELECT SUM(empty_think_removed) FROM samples").fetchone()[0] or 0
    )
    if metadata["role"] == "clean_honey" and removed == 0:
        raise ValueError("no empty <think> cleanup evidence in clean-Honey reference")
    if metadata["role"] == "clean_honey" and retained == 0:
        raise ValueError("clean-Honey cleanup excluded every record")
    cleaned_digest = hashlib.sha256()
    for (digest,) in connection.execute(
        "SELECT cleaned_sha256 FROM samples WHERE retained=1 ORDER BY shard,sample_id"
    ):
        cleaned_digest.update(bytes.fromhex(digest))
    descriptor = {
        "schema": REFERENCE_SCHEMA,
        "role": metadata["role"],
        "dataset_name": metadata["dataset_name"],
        "dataset_version": metadata["dataset_version"],
        "source_wds_root": metadata["wds_root"],
        "source_index_uuid": metadata["source_index_uuid"],
        "source_info_sha256": metadata["source_info_sha256"],
        "source_shard_manifest_sha256": metadata["source_shard_manifest_sha256"],
        "source_shard_count": int(metadata["source_shard_count"]),
        "source_sample_count": int(metadata["source_sample_count"]),
        "cleanup_policy": metadata["cleanup_policy"],
        "cleanup_summary": {
            "records_before": records,
            "records_after": retained,
            "empty_think_removed": removed,
            # Ordered surviving subset only: exactly the annotations whose images
            # populate refs after residual-<think> exclusion.
            "cleaned_annotations_sha256": cleaned_digest.hexdigest(),
        },
        "row_count": row_count,
        "phash_algorithm": PHASH_ALGORITHM,
        "dedup_algorithm": DEDUP_ALGORITHM,
        "manifest_sha256": file_sha256(database),
        "dedup_index_path": str(database.resolve()),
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
    cleanup_policy: str,
    limit_shards: int | None = None,
    dry_run: bool = False,
) -> dict[str, object]:
    shards = sorted(wds_root.glob("*.tar"))
    metadata = _metadata(role, dataset_name, cleanup_policy, wds_root)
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
    parser.add_argument("--cleanup-policy", choices=("none", "strip-empty-think-v1"), required=True)
    parser.add_argument("--limit-shards", type=int)
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    result = build_index(
        args.wds_root,
        args.output_dir,
        role=args.role,
        dataset_name=args.dataset_name,
        cleanup_policy=args.cleanup_policy,
        limit_shards=args.limit_shards,
        dry_run=args.dry_run,
    )
    print(json.dumps(result, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
