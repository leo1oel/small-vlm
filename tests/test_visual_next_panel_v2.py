"""Authenticated panel and resumable prepared-WDS reference contracts."""

import io
import json
import tarfile
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from devtools.visual_next_panel import (
    PHASH_ALGORITHM,
    _phash_image,
    fixed_patch_permutation,
    phash_chunks,
    validate_phash,
    validate_sha256,
)
from devtools.visual_next_wds_index import build_index


def _png(seed: int) -> bytes:
    rng = np.random.default_rng(seed)
    image = Image.fromarray(rng.integers(0, 256, (32, 32, 3), dtype=np.uint8))
    output = io.BytesIO()
    image.save(output, format="PNG")
    return output.getvalue()


def _wds(root: Path) -> Path:
    root.mkdir()
    shard = root / "00000.tar"
    with tarfile.open(shard, "w") as archive:
        for sample, seed in (("0000000000", 1), ("0000000001", 2)):
            payload = _png(seed)
            member = tarfile.TarInfo(f"{sample}.hash_img0.png")
            member.size = len(payload)
            archive.addfile(member, io.BytesIO(payload))
            annotation = b"{}"
            member = tarfile.TarInfo(f"{sample}.json")
            member.size = len(annotation)
            archive.addfile(member, io.BytesIO(annotation))
    return root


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


def test_wds_index_limited_resume_then_complete_descriptor(tmp_path: Path):
    root = _wds(tmp_path / "wds")
    output = tmp_path / "index"
    limited = build_index(
        root,
        output,
        role="bee",
        dataset_name="bee-test",
        dataset_version="fixture-v1",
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
        dataset_version="fixture-v1",
        cleanup_policy="none",
    )
    descriptor_path = Path(str(complete["descriptor"]))
    descriptor = json.loads(descriptor_path.read_text())
    assert descriptor["complete"] is True
    assert descriptor["row_count"] == 2
    assert descriptor["role"] == "bee"
    rows = [json.loads(line) for line in Path(descriptor["manifest_path"]).read_text().splitlines()]
    assert [(row["shard"], row["sample_id"]) for row in rows] == [
        ("00000.tar", "0000000000"),
        ("00000.tar", "0000000001"),
    ]


def test_wds_dry_run_and_honey_cleanup_policy_are_fail_closed(tmp_path: Path):
    root = _wds(tmp_path / "wds")
    dry = build_index(
        root,
        tmp_path / "unused",
        role="clean_honey",
        dataset_name="Honey-Data-1M",
        dataset_version="fixture-clean-v1",
        cleanup_policy="strip-empty-think-v1",
        dry_run=True,
    )
    assert dry["would_finalize"] is True and dry["total_shards"] == 1
    with pytest.raises(ValueError, match="strip-empty-think-v1"):
        build_index(
            root,
            tmp_path / "bad",
            role="clean_honey",
            dataset_name="Honey-Data-1M",
            dataset_version="fixture-clean-v1",
            cleanup_policy="none",
            dry_run=True,
        )
