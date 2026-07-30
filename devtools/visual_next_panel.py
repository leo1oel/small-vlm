"""Build the authenticated, sealed Visual-Next panel (local inputs only)."""

from __future__ import annotations

import argparse
import hashlib
import json
import random
import sqlite3
import uuid
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image, ImageOps

PANEL_SCHEMA = "small-vlm.visual-next-panel/v2"
SOURCE_REGISTRY_SCHEMA = "small-vlm.visual-next-approved-sources/v1"
REFERENCE_SCHEMA = "small-vlm.visual-next-reference-index/v3"
PHASH_ALGORITHM = "phash-dct32-gray8-ac-median-strict-v1"
DEDUP_ALGORITHM = "sha256+phash-hamming6-sqlite-mih7-v1"
PANEL_SIZE = 256
QUICK_SIZE = 64
SEED = 20260730
CONTROLLED_LICENSE_IDS = frozenset({"CC0-1.0", "CC-BY-4.0", "CC-BY-SA-4.0", "PDM-1.0", "US-GOV-PD"})
FORBIDDEN_SOURCES = frozenset(
    {
        "chartqa",
        "docvqa",
        "hallusionbench",
        "hallusionbenchimage",
        "mindcube",
        "mmstar",
        "mmvp",
        "pope",
        "realworldqa",
        "vizwiz",
        "vmcbench",
    }
)


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def image_sha256(path: Path) -> str:
    return file_sha256(path)


def _phash_image(image: Image.Image) -> str:
    gray = ImageOps.exif_transpose(image).convert("L").resize((32, 32), Image.Resampling.LANCZOS)
    pixels = np.asarray(gray, dtype=np.float64)
    axis = np.arange(32, dtype=np.float64)
    frequencies = np.arange(32, dtype=np.float64)[:, None]
    dct = np.cos(np.pi * (2 * axis + 1) * frequencies / 64)
    dct[0] *= 1 / np.sqrt(2)
    low = (dct @ pixels @ dct.T)[:8, :8]
    median = np.median(low.reshape(-1)[1:])
    bits = (low > median).reshape(-1)
    value = sum(int(bit) << (63 - index) for index, bit in enumerate(bits))
    return f"{value:016x}"


def perceptual_hash(path: Path) -> str:
    with Image.open(path) as image:
        return _phash_image(image)


def validate_sha256(value: Any, label: str) -> str:
    text = str(value)
    if len(text) != 64:
        raise ValueError(f"{label}: expected lowercase 64-hex SHA256")
    try:
        int(text, 16)
    except ValueError as error:
        raise ValueError(f"{label}: expected lowercase 64-hex SHA256") from error
    if text != text.lower():
        raise ValueError(f"{label}: expected lowercase 64-hex SHA256")
    return text


def validate_phash(value: Any, label: str) -> str:
    text = str(value)
    if len(text) != 16:
        raise ValueError(f"{label}: expected lowercase uint64 pHash hex")
    try:
        int(text, 16)
    except ValueError as error:
        raise ValueError(f"{label}: expected lowercase uint64 pHash hex") from error
    if text != text.lower():
        raise ValueError(f"{label}: expected lowercase uint64 pHash hex")
    return text


def phash_distance(left: str, right: str) -> int:
    return (int(left, 16) ^ int(right, 16)).bit_count()


def stable_seed(seed: int, *parts: object) -> int:
    encoded = "\0".join((str(seed), *(str(part) for part in parts))).encode()
    return int.from_bytes(hashlib.sha256(encoded).digest()[:8], "big")


def fixed_patch_permutation(length: int, seed: int) -> list[int]:
    """Permutation sealed by example seed, materialized for the native grid length."""
    order = list(range(length))
    random.Random(seed).shuffle(order)
    if length > 1 and order == list(range(length)):
        order = order[1:] + order[:1]
    return order


def _canonical_source(value: str) -> str:
    return "".join(character for character in value.casefold() if character.isalnum())


def _load_json(path: Path) -> dict[str, Any]:
    if not path.is_file():
        raise FileNotFoundError(f"required file does not exist: {path}")
    value = json.loads(path.read_text())
    if not isinstance(value, dict):
        raise ValueError(f"{path}: expected a JSON object")
    return value


def _stream_jsonl(path: Path):
    if not path.is_file():
        raise FileNotFoundError(f"required JSONL does not exist: {path}")
    with path.open() as stream:
        for line_number, line in enumerate(stream, 1):
            if line.strip():
                row = json.loads(line)
                if not isinstance(row, dict):
                    raise ValueError(f"{path}:{line_number}: expected object")
                yield line_number, row


def _approved_sources(path: Path) -> tuple[dict[str, Any], dict[str, dict[str, Any]]]:
    registry = _load_json(path)
    if (
        set(registry) != {"schema", "registry_id", "sources"}
        or registry["schema"] != SOURCE_REGISTRY_SCHEMA
    ):
        raise ValueError("approved-source registry schema is invalid")
    sources = registry["sources"]
    if not isinstance(sources, list) or not sources:
        raise ValueError("approved-source registry must contain sources")
    by_id: dict[str, dict[str, Any]] = {}
    for source in sources:
        if set(source) != {"id", "version", "allowed_license_ids", "strata"}:
            raise ValueError("approved source entry has unstable schema")
        licenses = set(source["allowed_license_ids"])
        if not licenses or not licenses <= CONTROLLED_LICENSE_IDS:
            raise ValueError(f"approved source {source['id']}: uncontrolled license ID")
        if not source["strata"] or source["id"] in by_id:
            raise ValueError("approved source IDs and strata must be non-empty/unique")
        by_id[str(source["id"])] = source
    return registry, by_id


def _validate_candidate(
    row: dict[str, Any], line: int, inventory: Path, approved: dict[str, dict[str, Any]]
) -> tuple[dict[str, Any], Path]:
    if set(row) != {"id", "image", "provenance", "audit", "caption", "qa"}:
        raise ValueError(f"candidate line {line}: unstable schema")
    provenance = row["provenance"]
    if set(provenance) != {
        "approved_source_id",
        "source_version",
        "source_record_id",
        "source_stratum",
        "license_id",
        "uri",
        "evidence_uri",
    }:
        raise ValueError(f"candidate line {line}: unstable provenance schema")
    source_id = str(provenance["approved_source_id"])
    source = approved.get(source_id)
    if source is None:
        raise ValueError(f"candidate line {line}: source is not explicitly approved")
    searchable = _canonical_source(" ".join(str(value) for value in provenance.values()))
    if any(_canonical_source(name) in searchable for name in FORBIDDEN_SOURCES):
        raise ValueError(f"candidate line {line}: final-benchmark provenance is prohibited")
    if provenance["source_version"] != source["version"]:
        raise ValueError(f"candidate line {line}: source version is not approved")
    if provenance["license_id"] not in source["allowed_license_ids"]:
        raise ValueError(f"candidate line {line}: license is not approved for source")
    if provenance["source_stratum"] not in source["strata"]:
        raise ValueError(f"candidate line {line}: source stratum is not approved")
    for field in ("source_record_id", "uri", "evidence_uri"):
        if not str(provenance[field]).strip():
            raise ValueError(f"candidate line {line}: provenance.{field} is required")
    audit = row["audit"]
    if set(audit) != {
        "auditor_id",
        "audited_at",
        "approved",
        "human_caption",
        "human_qa",
        "evidence_uri",
    } or not all(audit[field] is True for field in ("approved", "human_caption", "human_qa")):
        raise ValueError(f"candidate line {line}: explicit human audit attestation is required")
    for field in ("auditor_id", "audited_at", "evidence_uri"):
        if not str(audit[field]).strip():
            raise ValueError(f"candidate line {line}: audit.{field} is required")
    if not str(row["caption"]).strip() or not isinstance(row["qa"], list) or len(row["qa"]) != 2:
        raise ValueError(f"candidate line {line}: human caption and exactly two QA items required")
    for item in row["qa"]:
        if set(item) != {"question", "choices", "answer_index"}:
            raise ValueError(f"candidate line {line}: unstable QA schema")
        if (
            not str(item["question"]).strip()
            or not isinstance(item["choices"], list)
            or len(item["choices"]) != 4
            or len(set(item["choices"])) != 4
            or not isinstance(item["answer_index"], int)
            or not 0 <= item["answer_index"] < 4
        ):
            raise ValueError(f"candidate line {line}: invalid QA item")
    image = Path(str(row["image"])).expanduser()
    image = image if image.is_absolute() else inventory.parent / image
    if not image.is_file():
        raise FileNotFoundError(f"candidate line {line}: image does not exist: {image}")
    return row, image.resolve()


def _load_reference_descriptor(path: Path, expected_role: str) -> dict[str, Any]:
    descriptor = _load_json(path)
    expected = {
        "schema",
        "role",
        "dataset_name",
        "dataset_version",
        "source_wds_root",
        "source_index_uuid",
        "source_info_sha256",
        "source_shard_manifest_sha256",
        "source_shard_count",
        "source_sample_count",
        "cleanup_policy",
        "cleanup_summary",
        "row_count",
        "phash_algorithm",
        "dedup_algorithm",
        "manifest_sha256",
        "dedup_index_path",
        "complete",
    }
    if set(descriptor) != expected or descriptor["schema"] != REFERENCE_SCHEMA:
        raise ValueError(f"{path}: invalid reference descriptor schema")
    if descriptor["role"] != expected_role or descriptor["complete"] is not True:
        raise ValueError(f"{path}: expected complete role={expected_role!r} reference")
    if not descriptor["dataset_name"] or not descriptor["dataset_version"]:
        raise ValueError(f"{path}: dataset identity/version is required")
    source_root = Path(descriptor["source_wds_root"])
    source_uuid = str(descriptor["source_index_uuid"])
    if (
        str(uuid.UUID(source_uuid)) != source_uuid
        or (source_root / ".nv-meta/index.uuid").read_text().strip() != source_uuid
        or file_sha256(source_root / ".nv-meta/.info.json")
        != validate_sha256(descriptor["source_info_sha256"], f"{path}:source_info_sha256")
    ):
        raise ValueError(f"{path}: prepared WDS identity mismatch")
    expected_version = f"energon-{source_uuid}-{descriptor['source_info_sha256']}"
    if descriptor["dataset_version"] != expected_version:
        raise ValueError(f"{path}: dataset version is not derived from WDS identity")
    shard_counts = json.loads((source_root / ".nv-meta/.info.json").read_text()).get("shard_counts")
    canonical_shards = json.dumps(shard_counts, sort_keys=True, separators=(",", ":"))
    if (
        set(shard_counts or {}) != {item.name for item in source_root.glob("*.tar")}
        or descriptor["source_shard_manifest_sha256"]
        != hashlib.sha256(canonical_shards.encode()).hexdigest()
        or descriptor["source_shard_count"] != len(shard_counts or {})
        or descriptor["source_sample_count"] != sum((shard_counts or {}).values())
    ):
        raise ValueError(f"{path}: authoritative WDS shard manifest mismatch")
    if expected_role == "clean_honey" and descriptor["cleanup_policy"] != "strip-empty-think-v1":
        raise ValueError("clean-Honey reference must pin strip-empty-think-v1 cleanup")
    if expected_role == "bee" and descriptor["cleanup_policy"] != "none":
        raise ValueError("Bee reference cleanup policy must be none")
    if (
        descriptor["phash_algorithm"] != PHASH_ALGORITHM
        or descriptor["dedup_algorithm"] != DEDUP_ALGORITHM
    ):
        raise ValueError(f"{path}: dedup algorithm fingerprint mismatch")
    if not isinstance(descriptor["row_count"], int) or descriptor["row_count"] <= 0:
        raise ValueError(f"{path}: positive row_count required")
    value = Path(descriptor["dedup_index_path"])
    descriptor["dedup_index_path"] = str(
        value if value.is_absolute() else (path.parent / value).resolve()
    )
    expected_digest = validate_sha256(descriptor["manifest_sha256"], f"{path}:manifest_sha256")
    if file_sha256(Path(descriptor["dedup_index_path"])) != expected_digest:
        raise ValueError(f"{path}: dedup index/manifest hash mismatch")
    with sqlite3.connect(
        f"file:{Path(descriptor['dedup_index_path']).as_posix()}?mode=ro", uri=True
    ) as connection:
        actual_rows = int(connection.execute("SELECT COUNT(*) FROM refs").fetchone()[0])
    if actual_rows != descriptor["row_count"]:
        raise ValueError(f"{path}: declared reference row_count differs from SQLite index")
    summary = descriptor["cleanup_summary"]
    if expected_role == "clean_honey" and (
        not isinstance(summary, dict)
        or not 0 < summary.get("records_after", 0) <= summary.get("records_before", 0)
        or not summary.get("empty_think_removed")
        or not summary.get("cleaned_annotations_sha256")
    ):
        raise ValueError("clean-Honey cleanup evidence is incomplete")
    return descriptor


class ReferenceIndex:
    """Disk-backed 7-way MIH: Hamming<=6 guarantees one unchanged segment."""

    def __init__(self, descriptor: dict[str, Any]) -> None:
        uri = f"file:{Path(descriptor['dedup_index_path']).as_posix()}?mode=ro"
        self.connection = sqlite3.connect(uri, uri=True)

    def close(self) -> None:
        self.connection.close()

    def contains_sha(self, sha: str) -> bool:
        return (
            self.connection.execute("SELECT 1 FROM refs WHERE sha256=? LIMIT 1", (sha,)).fetchone()
            is not None
        )

    def within_hamming6(self, phash: str) -> bool:
        value = int(phash, 16)
        chunks = phash_chunks(value)
        clauses = " OR ".join(f"c{i}=?" for i in range(7))
        for (candidate,) in self.connection.execute(
            f"SELECT DISTINCT phash FROM refs WHERE {clauses}",
            chunks,  # noqa: S608 - fixed columns
        ):
            if (int(candidate, 16) ^ value).bit_count() <= 6:
                return True
        return False


def phash_chunks(value: int) -> tuple[int, ...]:
    widths = (10, 9, 9, 9, 9, 9, 9)
    output = []
    shift = 0
    for width in widths:
        output.append((value >> shift) & ((1 << width) - 1))
        shift += width
    return tuple(output)


def _stratified_order(rows: list[tuple[dict[str, Any], Path, str, str]], seed: int):
    groups: dict[str, list[tuple[dict[str, Any], Path, str, str]]] = defaultdict(list)
    for item in rows:
        groups[str(item[0]["provenance"]["source_stratum"])].append(item)
    for stratum, items in groups.items():
        items.sort(
            key=lambda item: hashlib.sha256(f"{seed}\0{stratum}\0{item[0]['id']}".encode()).digest()
        )
    quotas = {name: QUICK_SIZE * len(items) / len(rows) for name, items in groups.items()}
    counts = {name: int(value) for name, value in quotas.items()}
    for name in sorted(groups, key=lambda key: (-(quotas[key] - counts[key]), key))[
        : QUICK_SIZE - sum(counts.values())
    ]:
        counts[name] += 1
    quick = [item for name in sorted(groups) for item in groups[name][: counts[name]]]
    quick.sort(key=lambda item: hashlib.sha256(f"{seed}\0quick\0{item[0]['id']}".encode()).digest())
    remainder = [item for name in sorted(groups) for item in groups[name][counts[name] :]]
    remainder.sort(
        key=lambda item: hashlib.sha256(f"{seed}\0full\0{item[0]['id']}".encode()).digest()
    )
    return quick + remainder, counts


def _balanced_qa(items: list[dict[str, Any]], index: int, seed: int) -> list[dict[str, Any]]:
    output = []
    for qa_index, item in enumerate(items):
        old = int(item["answer_index"])
        target = (index * 2 + qa_index) % 4
        order = [choice for choice in range(4) if choice != old]
        random.Random(stable_seed(seed, index, qa_index, "qa")).shuffle(order)
        order.insert(target, old)
        output.append(
            {
                "question": item["question"],
                "choices": [item["choices"][choice] for choice in order],
                "answer_index": target,
            }
        )
    return output


def _donors(count: int, quick_count: int, seed: int) -> list[int]:
    result = []
    for start, size, label in (
        (0, quick_count, "quick"),
        (quick_count, count - quick_count, "rest"),
    ):
        if size == 0:
            continue
        if size == 1:
            raise ValueError("cannot derange singleton split")
        shift = 1 + stable_seed(seed, label) % (size - 1)
        result.extend(start + (index + shift) % size for index in range(size))
    return result


def validate_panel(panel: dict[str, Any], *, verify_images: bool = True) -> None:
    if (
        panel.get("schema") != PANEL_SCHEMA
        or panel.get("campaign") != "visual-next-4m"
        or panel.get("size") != PANEL_SIZE
        or panel.get("quick_size") != QUICK_SIZE
    ):
        raise ValueError("formal panel schema/size is invalid")
    if (
        panel.get("phash_algorithm") != PHASH_ALGORITHM
        or panel.get("dedup_algorithm") != DEDUP_ALGORITHM
    ):
        raise ValueError("panel algorithm fingerprint mismatch")
    examples = panel.get("examples")
    if not isinstance(examples, list) or len(examples) != PANEL_SIZE:
        raise ValueError("formal panel requires exactly 256 examples")
    approved = panel.get("approved_sources")
    if not isinstance(approved, dict) or not approved:
        raise ValueError("panel approved-source snapshot is missing")
    candidate_manifest = Path(str(panel.get("candidate_manifest", "")))
    if not candidate_manifest.is_file() or file_sha256(candidate_manifest) != panel.get(
        "candidate_manifest_sha256"
    ):
        raise ValueError("candidate inventory fingerprint mismatch")
    registry_record = panel.get("approved_source_registry", {})
    registry_path = Path(str(registry_record.get("path", "")))
    if not registry_path.is_file() or file_sha256(registry_path) != registry_record.get("sha256"):
        raise ValueError("approved-source registry fingerprint mismatch")
    registry, canonical_approved = _approved_sources(registry_path)
    if canonical_approved != approved or registry["registry_id"] != registry_record.get(
        "registry_id"
    ):
        raise ValueError("approved-source snapshot differs from its registry")
    canonical_candidates: dict[str, dict[str, Any]] = {}
    for line, candidate in _stream_jsonl(candidate_manifest):
        identifier = str(candidate.get("id"))
        if identifier in canonical_candidates:
            raise ValueError(f"candidate inventory has duplicate ID at line {line}")
        canonical_candidates[identifier] = candidate
    if len(canonical_candidates) != PANEL_SIZE:
        raise ValueError("sealed candidate inventory must contain exactly 256 rows")
    canonical_rows: list[tuple[dict[str, Any], Path, str, str]] = []
    for line, candidate in enumerate(canonical_candidates.values(), 1):
        row, image = _validate_candidate(candidate, line, candidate_manifest, approved)
        sha, phash = image_sha256(image), perceptual_hash(image)
        if any(
            sha == existing[2] or phash_distance(phash, existing[3]) <= 6
            for existing in canonical_rows
        ):
            raise ValueError(f"candidate line {line}: duplicate within sealed panel")
        canonical_rows.append((row, image, sha, phash))
    canonical_order, canonical_quick_strata = _stratified_order(
        canonical_rows, int(panel.get("seed"))
    )
    if [row[0]["id"] for row in canonical_order] != [row.get("id") for row in examples]:
        raise ValueError("panel example order differs from sealed stratified order")
    if panel.get("quick_strata_counts") != canonical_quick_strata:
        raise ValueError("panel quick-64 stratum allocation differs from sealed order")
    references = panel.get("reference_indexes")
    if not isinstance(references, list) or [row.get("role") for row in references] != [
        "bee",
        "clean_honey",
    ]:
        raise ValueError("pinned Bee/clean-Honey references are incomplete")
    for reference in references:
        index_path = Path(str(reference.get("dedup_index_path", "")))
        if (
            reference.get("schema") != REFERENCE_SCHEMA
            or reference.get("complete") is not True
            or reference.get("phash_algorithm") != PHASH_ALGORITHM
            or reference.get("dedup_algorithm") != DEDUP_ALGORITHM
            or not isinstance(reference.get("row_count"), int)
            or reference["row_count"] <= 0
            or not index_path.is_file()
            or file_sha256(index_path) != reference.get("manifest_sha256")
        ):
            raise ValueError("pinned reference index fingerprint is invalid")
        source_root = Path(str(reference.get("source_wds_root", "")))
        if (source_root / ".nv-meta/index.uuid").read_text().strip() != reference.get(
            "source_index_uuid"
        ) or file_sha256(source_root / ".nv-meta/.info.json") != reference.get(
            "source_info_sha256"
        ):
            raise ValueError("pinned prepared-WDS identity is invalid")
        shard_counts = json.loads((source_root / ".nv-meta/.info.json").read_text()).get(
            "shard_counts", {}
        )
        canonical_shards = json.dumps(shard_counts, sort_keys=True, separators=(",", ":"))
        if (
            {item.name for item in source_root.glob("*.tar")} != set(shard_counts)
            or hashlib.sha256(canonical_shards.encode()).hexdigest()
            != reference.get("source_shard_manifest_sha256")
            or len(shard_counts) != reference.get("source_shard_count")
            or sum(shard_counts.values()) != reference.get("source_sample_count")
        ):
            raise ValueError("pinned authoritative WDS shard manifest is invalid")
        with sqlite3.connect(f"file:{index_path.as_posix()}?mode=ro", uri=True) as connection:
            actual_rows = int(connection.execute("SELECT COUNT(*) FROM refs").fetchone()[0])
        if actual_rows != reference["row_count"]:
            raise ValueError("pinned reference row_count differs from SQLite index")
    honey = references[1]
    honey_summary = honey.get("cleanup_summary", {})
    if (
        honey.get("cleanup_policy") != "strip-empty-think-v1"
        or not honey_summary.get("empty_think_removed")
        or not 0 < honey_summary.get("records_after", 0) <= honey_summary.get("records_before", 0)
    ):
        raise ValueError("pinned clean-Honey cleanup evidence is incomplete")
    seen_ids: set[str] = set()
    quick_ids = {str(row.get("id")) for row in examples[:QUICK_SIZE]}
    answer_counts = Counter()
    expected_donors = _donors(PANEL_SIZE, QUICK_SIZE, int(panel.get("seed")))
    indexes = [ReferenceIndex(reference) for reference in references]
    try:
        for index, row in enumerate(examples):
            canonical = canonical_candidates.get(str(row.get("id")))
            if canonical is None or canonical != row.get("source_record"):
                raise ValueError(f"panel row {index}: source record differs from inventory")
            candidate, image = _validate_candidate(
                canonical, index + 1, candidate_manifest, approved
            )
            if candidate["id"] != row["id"] or row["id"] in seen_ids:
                raise ValueError("panel source record identity is invalid")
            seen_ids.add(row["id"])
            if row["caption"] != candidate["caption"] or row["qa"] != _balanced_qa(
                candidate["qa"], index, int(panel["seed"])
            ):
                raise ValueError(f"panel row {index}: caption/QA differs from audited source")
            sha = validate_sha256(row["image_sha256"], f"panel row {index}")
            phash = validate_phash(row["perceptual_hash"], f"panel row {index}")
            if any(item.contains_sha(sha) or item.within_hamming6(phash) for item in indexes):
                raise ValueError(f"panel row {index}: Bee/clean-Honey duplicate")
            if verify_images and (image_sha256(image) != sha or perceptual_hash(image) != phash):
                raise ValueError(f"panel row {index}: local image hash mismatch")
            expected_splits = ["quick-64", "full-256"] if index < QUICK_SIZE else ["full-256"]
            if row["splits"] != expected_splits or row["donor_id"] == row["id"]:
                raise ValueError(f"panel row {index}: split/donor invariant failed")
            if index < QUICK_SIZE and row["donor_id"] not in quick_ids:
                raise ValueError("quick donor escapes quick-64")
            expected_control_seeds = {
                "content_shuffle": stable_seed(panel["seed"], row["id"], "content"),
                "position_shuffle": stable_seed(panel["seed"], row["id"], "position"),
            }
            if row["control_seeds"] != expected_control_seeds:
                raise ValueError("visual control seeds are incomplete")
            for item in row["qa"]:
                answer_counts[item["answer_index"]] += 1
    finally:
        for item in indexes:
            item.close()
    if set(row["donor_id"] for row in examples) != seen_ids:
        raise ValueError("donors are not a full derangement")
    if [row["donor_id"] for row in examples] != [
        examples[index]["id"] for index in expected_donors
    ]:
        raise ValueError("donors differ from the sealed deterministic derangement")
    if set(answer_counts.values()) != {128}:
        raise ValueError("QA answer positions are not exactly balanced")


def build_panel(
    candidates_path: Path,
    approved_sources_path: Path,
    bee_descriptor_path: Path,
    honey_descriptor_path: Path,
    *,
    seed: int = SEED,
) -> dict[str, Any]:
    registry, approved = _approved_sources(approved_sources_path)
    references = [
        _load_reference_descriptor(bee_descriptor_path, "bee"),
        _load_reference_descriptor(honey_descriptor_path, "clean_honey"),
    ]
    indexes = [ReferenceIndex(reference) for reference in references]
    rows: list[tuple[dict[str, Any], Path, str, str]] = []
    try:
        for line, raw in _stream_jsonl(candidates_path):
            row, image = _validate_candidate(raw, line, candidates_path, approved)
            sha, phash = image_sha256(image), perceptual_hash(image)
            if any(index.contains_sha(sha) for index in indexes):
                raise ValueError(f"candidate line {line}: exact Bee/clean-Honey duplicate")
            if any(index.within_hamming6(phash) for index in indexes):
                raise ValueError(f"candidate line {line}: near Bee/clean-Honey duplicate")
            if any(
                sha == existing[2] or phash_distance(phash, existing[3]) <= 6 for existing in rows
            ):
                raise ValueError(f"candidate line {line}: duplicate within panel")
            rows.append((row, image, sha, phash))
    finally:
        for index in indexes:
            index.close()
    if len(rows) != PANEL_SIZE:
        raise ValueError(
            f"candidate inventory must contain exactly 256 audited rows; got {len(rows)}"
        )
    ordered, quick_strata = _stratified_order(rows, seed)
    donors = _donors(PANEL_SIZE, QUICK_SIZE, seed)
    examples = []
    for index, (row, image, sha, phash) in enumerate(ordered):
        examples.append(
            {
                "id": row["id"],
                "image": str(image),
                "image_sha256": sha,
                "perceptual_hash": phash,
                "source_record": row,
                "caption": row["caption"],
                "qa": _balanced_qa(row["qa"], index, seed),
                "splits": ["quick-64", "full-256"] if index < QUICK_SIZE else ["full-256"],
                "donor_id": ordered[donors[index]][0]["id"],
                "control_seeds": {
                    "content_shuffle": stable_seed(seed, row["id"], "content"),
                    "position_shuffle": stable_seed(seed, row["id"], "position"),
                },
            }
        )
    panel = {
        "schema": PANEL_SCHEMA,
        "campaign": "visual-next-4m",
        "seed": seed,
        "size": PANEL_SIZE,
        "quick_size": QUICK_SIZE,
        "phash_algorithm": PHASH_ALGORITHM,
        "dedup_algorithm": DEDUP_ALGORITHM,
        "candidate_manifest": str(candidates_path.resolve()),
        "candidate_manifest_sha256": file_sha256(candidates_path),
        "approved_source_registry": {
            "path": str(approved_sources_path.resolve()),
            "sha256": file_sha256(approved_sources_path),
            "registry_id": registry["registry_id"],
        },
        "approved_sources": approved,
        "reference_indexes": references,
        "quick_strata_counts": quick_strata,
        "examples": examples,
    }
    validate_panel(panel)
    return panel


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--candidates", type=Path, required=True)
    parser.add_argument("--approved-sources", type=Path, required=True)
    parser.add_argument("--bee-reference", type=Path, required=True)
    parser.add_argument("--clean-honey-reference", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    panel = build_panel(
        args.candidates,
        args.approved_sources,
        args.bee_reference,
        args.clean_honey_reference,
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(panel, indent=2, sort_keys=True) + "\n")


if __name__ == "__main__":
    main()
