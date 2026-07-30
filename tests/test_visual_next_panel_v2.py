"""Authenticated panel and resumable prepared-WDS reference contracts."""

import hashlib
import io
import json
import sqlite3
import tarfile
from copy import deepcopy
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from devtools.visual_next_panel import (
    DEDUP_ALGORITHM,
    PHASH_ALGORITHM,
    REFERENCE_SCHEMA,
    _phash_image,
    build_panel,
    file_sha256,
    fixed_patch_permutation,
    phash_chunks,
    validate_panel,
    validate_phash,
    validate_sha256,
)
from devtools.visual_next_wds_index import build_index

FIXTURE_INDEX_UUID = "12345678-1234-4234-8234-123456789abc"


def _png(seed: int) -> bytes:
    rng = np.random.default_rng(seed)
    image = Image.fromarray(rng.integers(0, 256, (32, 32, 3), dtype=np.uint8))
    output = io.BytesIO()
    image.save(output, format="PNG")
    return output.getvalue()


def _wds(root: Path, *, honey: bool = False, residual_think: bool = False) -> Path:
    root.mkdir()
    metadata = root / ".nv-meta"
    metadata.mkdir()
    (metadata / "index.uuid").write_text(FIXTURE_INDEX_UUID)
    (metadata / ".info.json").write_text(
        '{"energon_version":"fixture","shard_counts":{"00000.tar":2}}\n'
    )
    shard = root / "00000.tar"
    with tarfile.open(shard, "w") as archive:
        for sample, seed in (("0000000000", 1), ("0000000001", 2)):
            payload = _png(seed)
            member = tarfile.TarInfo(f"{sample}.hash_img0.png")
            member.size = len(payload)
            archive.addfile(member, io.BytesIO(payload))
            content = (
                "<think>real reasoning</think>answer"
                if residual_think and sample == "0000000001"
                else "<think>\n\n</think>\n\nanswer"
            )
            annotation = json.dumps(
                {"messages": [{"role": "assistant", "content": content}] if honey else []}
            ).encode()
            member = tarfile.TarInfo(f"{sample}.json")
            member.size = len(annotation)
            archive.addfile(member, io.BytesIO(annotation))
    return root


def _reference(root: Path, role: str) -> Path:
    root.mkdir()
    source = root / "source-wds"
    source.mkdir()
    metadata = source / ".nv-meta"
    metadata.mkdir()
    (metadata / "index.uuid").write_text(FIXTURE_INDEX_UUID)
    shard_counts = {"00000.tar": 1}
    (metadata / ".info.json").write_text(
        json.dumps({"energon_version": "fixture", "shard_counts": shard_counts}) + "\n"
    )
    (source / "00000.tar").write_bytes(b"fixture")
    info_sha256 = file_sha256(metadata / ".info.json")
    shard_manifest = json.dumps(shard_counts, sort_keys=True, separators=(",", ":"))
    database = root / "reference.sqlite"
    connection = sqlite3.connect(database)
    connection.execute(
        "CREATE TABLE refs (sha256 TEXT, phash TEXT, c0 INTEGER, c1 INTEGER, c2 INTEGER, "
        "c3 INTEGER, c4 INTEGER, c5 INTEGER, c6 INTEGER)"
    )
    connection.execute(
        "INSERT INTO refs VALUES (?,?,?,?,?,?,?,?,?)",
        ("f" * 64, "f" * 16, *phash_chunks(int("f" * 16, 16))),
    )
    connection.commit()
    connection.close()
    descriptor = {
        "schema": REFERENCE_SCHEMA,
        "role": role,
        "dataset_name": f"fixture-{role}",
        "dataset_version": f"energon-{FIXTURE_INDEX_UUID}-{info_sha256}",
        "source_wds_root": str(source),
        "source_index_uuid": FIXTURE_INDEX_UUID,
        "source_info_sha256": info_sha256,
        "source_shard_manifest_sha256": hashlib.sha256(shard_manifest.encode()).hexdigest(),
        "source_shard_count": 1,
        "source_sample_count": 1,
        "cleanup_policy": "strip-empty-think-v1" if role == "clean_honey" else "none",
        "cleanup_summary": {
            "records_before": 1,
            "records_after": 1,
            "empty_think_removed": 1 if role == "clean_honey" else 0,
            "cleaned_annotations_sha256": "a" * 64,
        },
        "row_count": 1,
        "phash_algorithm": PHASH_ALGORITHM,
        "dedup_algorithm": DEDUP_ALGORITHM,
        "manifest_sha256": file_sha256(database),
        "dedup_index_path": str(database),
        "complete": True,
    }
    path = root / "reference-index.json"
    path.write_text(json.dumps(descriptor))
    return path


def _panel_inputs(root: Path) -> tuple[Path, Path]:
    registry = root / "approved.json"
    registry.write_text(
        json.dumps(
            {
                "schema": "small-vlm.visual-next-approved-sources/v1",
                "registry_id": "fixture-v1",
                "sources": [
                    {
                        "id": "local-audit",
                        "version": "v1",
                        "allowed_license_ids": ["CC-BY-4.0"],
                        "strata": ["objects", "text"],
                    }
                ],
            }
        )
    )
    inventory = root / "candidates.jsonl"
    with inventory.open("w") as stream:
        for index in range(256):
            image = root / f"image-{index}.png"
            image.write_bytes(_png(1000 + index))
            row = {
                "id": f"example-{index:03d}",
                "image": str(image),
                "provenance": {
                    "approved_source_id": "local-audit",
                    "source_version": "v1",
                    "source_record_id": str(index),
                    "source_stratum": "objects" if index % 2 else "text",
                    "license_id": "CC-BY-4.0",
                    "uri": f"file://fixture/{index}",
                    "evidence_uri": f"file://audit/{index}",
                },
                "audit": {
                    "auditor_id": "human-1",
                    "audited_at": "2026-07-30",
                    "approved": True,
                    "human_caption": True,
                    "human_qa": True,
                    "evidence_uri": f"file://audit/{index}",
                },
                "caption": f"A human caption for image {index}.",
                "qa": [
                    {
                        "question": "Which index?",
                        "choices": ["a", "b", "c", "d"],
                        "answer_index": 0,
                    },
                    {
                        "question": "Which stratum?",
                        "choices": ["a", "b", "c", "d"],
                        "answer_index": 1,
                    },
                ],
            }
            stream.write(json.dumps(row) + "\n")
    return inventory, registry


def test_phash_algorithm_known_vectors_and_formats():
    black = Image.fromarray(np.zeros((32, 32), dtype=np.uint8))
    gradient = Image.fromarray(np.tile(np.arange(32, dtype=np.uint8) * 8, (32, 1)))
    checker = Image.fromarray((np.indices((32, 32)).sum(0) % 2 * 255).astype(np.uint8))
    assert PHASH_ALGORITHM == "phash-dct32-gray8-ac-median-strict-v1"
    assert _phash_image(black) == "0000000000000000"
    assert _phash_image(gradient) == "82936dad6b83a656"
    assert _phash_image(checker) == "d6aa7d222aa2df22"
    assert sum(width.bit_length() for width in phash_chunks(int("d6aa7d222aa2df22", 16))) > 0
    assert validate_sha256("a" * 64, "x") == "a" * 64
    assert validate_phash("0" * 16, "x") == "0" * 16
    with pytest.raises(ValueError, match="lowercase"):
        validate_sha256("A" * 64, "x")
    with pytest.raises(ValueError, match="uint64"):
        validate_phash("xyz", "x")


def test_fixed_native_patch_permutation_is_length_aware_and_deterministic():
    assert fixed_patch_permutation(7, 19) == fixed_patch_permutation(7, 19)
    assert sorted(fixed_patch_permutation(7, 19)) == list(range(7))
    assert fixed_patch_permutation(7, 19) != list(range(7))
    assert sorted(fixed_patch_permutation(13, 19)) == list(range(13))


def test_panel_binds_audited_inventory_and_rejects_embedded_tampering(tmp_path: Path):
    inventory, registry = _panel_inputs(tmp_path)
    panel = build_panel(
        inventory,
        registry,
        _reference(tmp_path / "bee", "bee"),
        _reference(tmp_path / "honey", "clean_honey"),
    )
    assert sum("quick-64" in row["splits"] for row in panel["examples"]) == 64
    validate_panel(panel)
    reordered = deepcopy(panel)
    reordered["examples"][0], reordered["examples"][1] = (
        reordered["examples"][1],
        reordered["examples"][0],
    )
    with pytest.raises(ValueError, match="stratified order"):
        validate_panel(reordered)
    bad_strata = deepcopy(panel)
    bad_strata["quick_strata_counts"]["objects"] += 1
    with pytest.raises(ValueError, match="stratum allocation"):
        validate_panel(bad_strata)
    panel["examples"][0]["source_record"]["caption"] = "tampered human claim"
    panel["examples"][0]["caption"] = "tampered human claim"
    with pytest.raises(ValueError, match="differs from inventory"):
        validate_panel(panel)


def test_wds_index_limited_resume_then_complete_descriptor(tmp_path: Path):
    root = _wds(tmp_path / "wds")
    output = tmp_path / "index"
    limited = build_index(
        root,
        output,
        role="bee",
        dataset_name="bee-test",
        cleanup_policy="none",
        limit_shards=1,
    )
    assert limited["completed_shards"] == 1
    assert limited["selected_image_rows"] == 2
    assert limited["descriptor"] is None
    complete = build_index(
        root,
        output,
        role="bee",
        dataset_name="bee-test",
        cleanup_policy="none",
    )
    descriptor_path = Path(str(complete["descriptor"]))
    descriptor = json.loads(descriptor_path.read_text())
    assert descriptor["complete"] is True
    assert descriptor["row_count"] == 2
    assert descriptor["role"] == "bee"
    assert descriptor["source_index_uuid"] == FIXTURE_INDEX_UUID
    assert descriptor["source_info_sha256"] == file_sha256(root / ".nv-meta/.info.json")
    assert file_sha256(Path(descriptor["dedup_index_path"])) == descriptor["manifest_sha256"]
    connection = sqlite3.connect(descriptor["dedup_index_path"])
    rows = connection.execute("SELECT shard,sample_id FROM refs ORDER BY shard,member").fetchall()
    connection.close()
    assert rows == [
        ("00000.tar", "0000000000"),
        ("00000.tar", "0000000001"),
    ]
    (root / ".nv-meta/.info.json").write_text(
        '{"energon_version":"changed","shard_counts":{"00000.tar":2}}\n'
    )
    with pytest.raises(ValueError, match="resume metadata differs"):
        build_index(
            root,
            output,
            role="bee",
            dataset_name="bee-test",
            cleanup_policy="none",
            limit_shards=1,
        )


def test_wds_dry_run_and_honey_cleanup_policy_are_fail_closed(tmp_path: Path):
    root = _wds(tmp_path / "wds", honey=True, residual_think=True)
    dry = build_index(
        root,
        tmp_path / "unused",
        role="clean_honey",
        dataset_name="Honey-Data-1M",
        cleanup_policy="strip-empty-think-v1",
        dry_run=True,
    )
    assert dry["would_finalize"] is True and dry["total_shards"] == 1
    complete = build_index(
        root,
        tmp_path / "clean-index",
        role="clean_honey",
        dataset_name="Honey-Data-1M",
        cleanup_policy="strip-empty-think-v1",
    )
    descriptor = json.loads(Path(str(complete["descriptor"])).read_text())
    assert descriptor["cleanup_summary"]["records_before"] == 2
    assert descriptor["cleanup_summary"]["records_after"] == 1
    assert descriptor["cleanup_summary"]["empty_think_removed"] == 1
    connection = sqlite3.connect(descriptor["dedup_index_path"])
    assert connection.execute("SELECT COUNT(*) FROM refs").fetchone()[0] == 1
    assert connection.execute("SELECT SUM(retained) FROM samples").fetchone()[0] == 1
    retained_digest = connection.execute(
        "SELECT cleaned_sha256 FROM samples WHERE retained=1"
    ).fetchone()[0]
    connection.close()
    assert (
        descriptor["cleanup_summary"]["cleaned_annotations_sha256"]
        == hashlib.sha256(bytes.fromhex(retained_digest)).hexdigest()
    )
    uncleaned = _wds(tmp_path / "metadata-only")
    with pytest.raises(ValueError, match="no empty <think> cleanup evidence"):
        build_index(
            uncleaned,
            tmp_path / "metadata-only-index",
            role="clean_honey",
            dataset_name="Honey-Data-1M",
            cleanup_policy="strip-empty-think-v1",
        )
    with pytest.raises(ValueError, match="strip-empty-think-v1"):
        build_index(
            root,
            tmp_path / "bad",
            role="clean_honey",
            dataset_name="Honey-Data-1M",
            cleanup_policy="none",
            dry_run=True,
        )


def test_wds_authoritative_manifest_rejects_missing_shard_and_count_mismatch(tmp_path: Path):
    missing = _wds(tmp_path / "missing")
    (missing / "00000.tar").rename(missing / "missing.tar.bak")
    with pytest.raises(ValueError, match="tar set mismatch"):
        build_index(
            missing,
            tmp_path / "missing-index",
            role="bee",
            dataset_name="bee-test",
            cleanup_policy="none",
            dry_run=True,
        )

    mismatch = _wds(tmp_path / "mismatch")
    (mismatch / ".nv-meta/.info.json").write_text(
        '{"energon_version":"fixture","shard_counts":{"00000.tar":3}}\n'
    )
    with pytest.raises(ValueError, match="sample count 2 != authoritative 3"):
        build_index(
            mismatch,
            tmp_path / "mismatch-index",
            role="bee",
            dataset_name="bee-test",
            cleanup_policy="none",
        )
