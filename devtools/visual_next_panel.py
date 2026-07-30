"""Build and validate the sealed Visual-Next checkpoint-selection panel.

The builder is deliberately local-only: it consumes an explicit JSONL inventory
of licensed images and never downloads or invents examples.  Formal manifests
contain exactly 256 single-image examples (quick-64 is a fixed subset), two
balanced four-choice visual questions per image, deterministic corruption
permutations, and a fixed deranged image donor.

Input JSONL rows::

    {"id": "...", "image": "relative/or/absolute.jpg",
     "provenance": {"source": "...", "source_id": "...",
                    "license": "CC-BY-4.0", "uri": "..."},
     "caption": "...",
     "qa": [{"question": "...", "choices": ["...", "...", "...", "..."],
             "answer_index": 0}, ... exactly two ...]}

Reference Bee/clean-Honey manifests are mandatory for a formal build. They may
be JSONL, a JSON list, or a panel-shaped JSON object and must expose an image
path or ``image_sha256`` plus ``perceptual_hash``. Exact SHA256 and pHash Hamming
distance <= ``--near-distance`` are rejected, both against references and
within the panel.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import random
from collections.abc import Iterable
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image, ImageOps

PANEL_SCHEMA = "small-vlm.visual-next-panel/v1"
PANEL_SIZE = 256
QUICK_SIZE = 64
DEFAULT_SEED = 20260730
DEFAULT_NEAR_DISTANCE = 6

# These are selection/evaluation sources, never panel material. Several are
# source datasets represented inside VMCBench and are rejected even when a
# candidate inventory names the source rather than VMCBench itself.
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


def _source_key(value: str) -> str:
    return "".join(ch for ch in value.casefold() if ch.isalnum())


def _stable_seed(seed: int, *parts: object) -> int:
    text = "\0".join((str(seed), *(str(part) for part in parts)))
    return int.from_bytes(hashlib.sha256(text.encode()).digest()[:8], "big")


def image_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def perceptual_hash(path: Path) -> str:
    """Return a deterministic 64-bit DCT pHash without an optional dependency."""
    with Image.open(path) as raw:
        image = ImageOps.exif_transpose(raw).convert("L").resize((32, 32), Image.Resampling.LANCZOS)
        pixels = np.asarray(image, dtype=np.float64)
    n = 32
    x = np.arange(n, dtype=np.float64)
    k = np.arange(n, dtype=np.float64)[:, None]
    dct = np.cos(np.pi * (2 * x + 1) * k / (2 * n))
    dct[0] *= 1 / np.sqrt(2)
    low = (dct @ pixels @ dct.T)[:8, :8]
    median = np.median(low.reshape(-1)[1:])
    bits = (low >= median).reshape(-1)
    value = sum(int(bit) << (63 - i) for i, bit in enumerate(bits))
    return f"{value:016x}"


def phash_distance(left: str, right: str) -> int:
    return (int(left, 16) ^ int(right, 16)).bit_count()


def _load_rows(path: Path) -> list[dict[str, Any]]:
    if not path.is_file():
        raise FileNotFoundError(f"manifest does not exist: {path}")
    if path.suffix.casefold() == ".jsonl":
        return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]
    data = json.loads(path.read_text())
    if isinstance(data, list):
        return data
    if isinstance(data, dict) and isinstance(data.get("examples"), list):
        return data["examples"]
    raise ValueError(f"{path}: expected JSONL, JSON list, or object with examples")


def _resolve_image(row: dict[str, Any], manifest_path: Path) -> Path | None:
    value = row.get("image") or row.get("image_path")
    if value is None:
        return None
    path = Path(str(value)).expanduser()
    return path if path.is_absolute() else manifest_path.parent / path


def _reference_hashes(paths: Iterable[Path]) -> tuple[set[str], list[str], list[int]]:
    exact: set[str] = set()
    perceptual: list[str] = []
    counts: list[int] = []
    for manifest in paths:
        rows = _load_rows(manifest)
        counts.append(len(rows))
        for index, row in enumerate(rows):
            sha = row.get("image_sha256")
            phash = row.get("perceptual_hash") or row.get("image_phash")
            image = _resolve_image(row, manifest)
            if (not sha or not phash) and image is not None:
                if not image.is_file():
                    raise FileNotFoundError(
                        f"{manifest} row {index}: image does not exist: {image}"
                    )
                sha = sha or image_sha256(image)
                phash = phash or perceptual_hash(image)
            if not sha or not phash:
                raise ValueError(
                    f"{manifest} row {index}: reference needs image_sha256 and perceptual_hash, "
                    "or a readable local image path"
                )
            exact.add(str(sha).casefold())
            perceptual.append(str(phash).casefold())
    return exact, perceptual, counts


def _permutation(length: int, seed: int) -> list[int]:
    values = list(range(length))
    random.Random(seed).shuffle(values)
    if length > 1 and values == list(range(length)):
        values = values[1:] + values[:1]
    return values


def _validate_candidate(row: dict[str, Any], index: int) -> None:
    required = {"id", "image", "provenance", "caption", "qa"}
    missing = sorted(required - row.keys())
    if missing:
        raise ValueError(f"candidate row {index}: missing {missing}")
    provenance = row["provenance"]
    if not isinstance(provenance, dict):
        raise ValueError(f"candidate row {index}: provenance must be an object")
    for field in ("source", "source_id", "license"):
        if not str(provenance.get(field, "")).strip():
            raise ValueError(f"candidate row {index}: provenance.{field} is required")
    source_values = [
        provenance.get("source", ""),
        provenance.get("source_id", ""),
        provenance.get("uri", ""),
        row.get("source", ""),
        row.get("dataset", ""),
    ]
    searchable = _source_key(" ".join(str(value) for value in source_values))
    forbidden = sorted(source for source in FORBIDDEN_SOURCES if _source_key(source) in searchable)
    if forbidden:
        raise ValueError(f"candidate row {index}: forbidden final-benchmark source(s): {forbidden}")
    if not str(row["caption"]).strip():
        raise ValueError(f"candidate row {index}: caption is empty")
    qa = row["qa"]
    if not isinstance(qa, list) or len(qa) != 2:
        raise ValueError(f"candidate row {index}: exactly two visual QA items are required")
    for q_index, item in enumerate(qa):
        choices = item.get("choices") if isinstance(item, dict) else None
        answer = item.get("answer_index") if isinstance(item, dict) else None
        if not str(item.get("question", "")).strip() or not isinstance(choices, list):
            raise ValueError(f"candidate row {index} QA {q_index}: question/choices are required")
        if len(choices) != 4 or len({str(choice) for choice in choices}) != 4:
            raise ValueError(f"candidate row {index} QA {q_index}: need four distinct choices")
        if not isinstance(answer, int) or not 0 <= answer < 4:
            raise ValueError(f"candidate row {index} QA {q_index}: invalid answer_index")


def _balanced_qa(
    items: list[dict[str, Any]], example_index: int, seed: int
) -> list[dict[str, Any]]:
    output = []
    for q_index, item in enumerate(items):
        choices = [str(choice) for choice in item["choices"]]
        old_answer = int(item["answer_index"])
        target_answer = (example_index * 2 + q_index) % 4
        remainder = [i for i in range(4) if i != old_answer]
        random.Random(_stable_seed(seed, example_index, q_index, "qa")).shuffle(remainder)
        order = remainder[:]
        order.insert(target_answer, old_answer)
        output.append(
            {
                "question": str(item["question"]).strip(),
                "choices": [choices[i] for i in order],
                "answer_index": target_answer,
            }
        )
    return output


def validate_panel(panel: dict[str, Any], expected_count: int = PANEL_SIZE) -> None:
    top_level_keys = {
        "schema",
        "seed",
        "size",
        "quick_size",
        "near_duplicate_hamming_threshold",
        "forbidden_sources",
        "candidate_manifest",
        "reference_manifests",
        "examples",
    }
    if set(panel) != top_level_keys or panel.get("schema") != PANEL_SCHEMA:
        raise ValueError(f"unsupported panel schema: {panel.get('schema')!r}")
    examples = panel.get("examples")
    if not isinstance(examples, list) or len(examples) != expected_count:
        raise ValueError(f"panel must contain exactly {expected_count} examples")
    quick_expected = min(QUICK_SIZE, expected_count)
    if panel["size"] != expected_count or panel["quick_size"] != quick_expected:
        raise ValueError("panel size metadata is inconsistent")
    if not 0 <= int(panel["near_duplicate_hamming_threshold"]) <= 64:
        raise ValueError("near-duplicate Hamming threshold must be in [0, 64]")
    example_keys = {
        "id",
        "image",
        "image_sha256",
        "perceptual_hash",
        "provenance",
        "caption",
        "qa",
        "splits",
        "donor_id",
        "content_permutation",
        "position_permutation",
    }
    for index, row in enumerate(examples):
        if not isinstance(row, dict) or set(row) != example_keys:
            raise ValueError(f"panel row {index}: unstable example schema")
        try:
            int(row["image_sha256"], 16)
            int(row["perceptual_hash"], 16)
        except (TypeError, ValueError) as error:
            raise ValueError(f"panel row {index}: invalid image hash") from error
        if len(row["image_sha256"]) != 64 or len(row["perceptual_hash"]) != 16:
            raise ValueError(f"panel row {index}: invalid image hash length")
        if not Path(row["image"]).is_absolute() or not str(row["caption"]).strip():
            raise ValueError(f"panel row {index}: image must be absolute and caption non-empty")
        provenance = row["provenance"]
        if not isinstance(provenance, dict) or any(
            not str(provenance.get(field, "")).strip()
            for field in ("source", "source_id", "license")
        ):
            raise ValueError(f"panel row {index}: incomplete provenance")
        if not isinstance(row["qa"], list) or len(row["qa"]) != 2:
            raise ValueError(f"panel row {index}: exactly two QA records are required")
        for item in row["qa"]:
            if set(item) != {"question", "choices", "answer_index"}:
                raise ValueError(f"panel row {index}: unstable QA schema")
            if (
                not str(item["question"]).strip()
                or len(item["choices"]) != 4
                or len(set(item["choices"])) != 4
                or not 0 <= item["answer_index"] < 4
            ):
                raise ValueError(f"panel row {index}: invalid QA record")
        if sorted(row["content_permutation"]) != list(range(len(row["caption"].split()))):
            raise ValueError(f"panel row {index}: invalid content permutation")
        if sorted(row["position_permutation"]) != list(range(16)):
            raise ValueError(f"panel row {index}: invalid position permutation")
        expected_splits = ["full-256"]
        if index < quick_expected:
            expected_splits.insert(0, "quick-64")
        if row["splits"] != expected_splits:
            raise ValueError(f"panel row {index}: invalid split membership")
    ids = [row.get("id") for row in examples]
    if len(set(ids)) != len(ids):
        raise ValueError("panel ids are not unique")
    donors = [row.get("donor_id") for row in examples]
    if set(donors) != set(ids) or any(
        left == right for left, right in zip(ids, donors, strict=True)
    ):
        raise ValueError("donors must be a fixed derangement of panel ids")
    quick_ids = set(ids[:quick_expected])
    if any(row["donor_id"] not in quick_ids for row in examples[:quick_expected]):
        raise ValueError("quick-64 donors must remain inside quick-64")
    counts = [0, 0, 0, 0]
    for row in examples:
        for item in row.get("qa", []):
            counts[int(item["answer_index"])] += 1
    if max(counts) - min(counts) > 1:
        raise ValueError(f"QA answer positions are not balanced: {counts}")


def build_panel(
    candidates_path: Path,
    reference_paths: list[Path],
    *,
    seed: int = DEFAULT_SEED,
    expected_count: int = PANEL_SIZE,
    near_distance: int = DEFAULT_NEAR_DISTANCE,
) -> dict[str, Any]:
    if expected_count < 2:
        raise ValueError("panel requires at least two examples for donor derangement")
    if not 0 <= near_distance <= 64:
        raise ValueError("near_distance must be in [0, 64]")
    formal = expected_count == PANEL_SIZE
    resolved_references = [path.expanduser().resolve() for path in reference_paths]
    if formal and (
        len(resolved_references) != 2 or len(set(resolved_references)) != len(resolved_references)
    ):
        raise ValueError(
            "formal 256-panel build requires two distinct provided Bee and clean-Honey manifests"
        )
    candidates = _load_rows(candidates_path)
    if len(candidates) != expected_count:
        raise ValueError(
            f"candidate inventory must contain exactly {expected_count} rows; got {len(candidates)}. "
            "No sampling or synthetic fill is allowed."
        )
    ref_exact, ref_phash, reference_counts = _reference_hashes(resolved_references)
    if formal and any(count == 0 for count in reference_counts):
        raise ValueError("formal Bee and clean-Honey reference manifests must both be non-empty")
    prepared = []
    seen_exact: set[str] = set()
    seen_phash: list[str] = []
    for index, row in enumerate(candidates):
        _validate_candidate(row, index)
        image = _resolve_image(row, candidates_path)
        if image is None or not image.is_file():
            raise FileNotFoundError(f"candidate row {index}: local image does not exist: {image}")
        sha = image_sha256(image)
        phash = perceptual_hash(image)
        if sha in ref_exact:
            raise ValueError(f"candidate row {index}: exact duplicate of Bee/clean-Honey reference")
        if any(phash_distance(phash, other) <= near_distance for other in ref_phash):
            raise ValueError(f"candidate row {index}: near duplicate of Bee/clean-Honey reference")
        if sha in seen_exact:
            raise ValueError(f"candidate row {index}: exact duplicate within panel")
        if any(phash_distance(phash, other) <= near_distance for other in seen_phash):
            raise ValueError(f"candidate row {index}: near duplicate within panel")
        seen_exact.add(sha)
        seen_phash.append(phash)
        prepared.append((row, image, sha, phash))

    # Ordering is independent of source inventory order and Python hash state.
    prepared.sort(key=lambda item: hashlib.sha256(f"{seed}\0{item[0]['id']}".encode()).hexdigest())
    n = len(prepared)
    quick_count = min(QUICK_SIZE, n)
    donor_indices: list[int] = []
    for start, count, label in (
        (0, quick_count, "quick-donor-shift"),
        (quick_count, n - quick_count, "remainder-donor-shift"),
    ):
        if count == 0:
            continue
        if count == 1:
            raise ValueError(f"cannot derange singleton {label} partition")
        shift = 1 + _stable_seed(seed, label) % (count - 1)
        donor_indices.extend(start + (offset + shift) % count for offset in range(count))
    examples = []
    for index, (row, image, sha, phash) in enumerate(prepared):
        caption_tokens = str(row["caption"]).split()
        examples.append(
            {
                "id": str(row["id"]),
                "image": str(image.resolve()),
                "image_sha256": sha,
                "perceptual_hash": phash,
                "provenance": row["provenance"],
                "caption": str(row["caption"]).strip(),
                "qa": _balanced_qa(row["qa"], index, seed),
                "splits": ["quick-64", "full-256"] if index < quick_count else ["full-256"],
                "donor_id": str(prepared[donor_indices[index]][0]["id"]),
                "content_permutation": _permutation(
                    len(caption_tokens), _stable_seed(seed, row["id"], "content")
                ),
                # Fixed 4x4 normalized patch-order control; the actual processor
                # may map these cells to any native patch grid deterministically.
                "position_permutation": _permutation(16, _stable_seed(seed, row["id"], "position")),
            }
        )
    panel = {
        "schema": PANEL_SCHEMA,
        "seed": seed,
        "size": n,
        "quick_size": min(QUICK_SIZE, n),
        "near_duplicate_hamming_threshold": near_distance,
        "forbidden_sources": sorted(FORBIDDEN_SOURCES),
        "candidate_manifest": str(candidates_path.expanduser().resolve()),
        "reference_manifests": [str(path) for path in resolved_references],
        "examples": examples,
    }
    validate_panel(panel, expected_count)
    return panel


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--candidates", type=Path, required=True)
    parser.add_argument("--bee-manifest", type=Path, required=True)
    parser.add_argument("--clean-honey-manifest", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    parser.add_argument("--near-distance", type=int, default=DEFAULT_NEAR_DISTANCE)
    args = parser.parse_args()
    panel = build_panel(
        args.candidates,
        [args.bee_manifest, args.clean_honey_manifest],
        seed=args.seed,
        near_distance=args.near_distance,
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(panel, indent=2, sort_keys=True) + "\n")
    print(f"wrote sealed panel: {args.output} ({PANEL_SIZE} examples; quick={QUICK_SIZE})")


if __name__ == "__main__":
    main()
