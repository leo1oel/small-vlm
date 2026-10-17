"""The E5 handoff protocol's data and probe helpers (devtools/reader_handoff_audit.py).

Copied unchanged from the main checkout's untracked
neo_report/visual-forgetting-underuse-two-figure/{extract,analyze}_textual_manifold.py,
which the audit used to import from there, so the audit runs from any checkout: the
original 100 classes x 20 ImageNet validation images (first 15 fit, last 5 held out),
the shared 256-patch NaFlex preprocessing, and the held-out nearest-centroid probe.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch
from imagenet_vision_distill_probe import ImageNetDataset, build_transform

from vlm.models.image_processing_raw import prepare_siglip2_naflex_batch


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(8 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def atomic_npz(path: Path, arrays: dict[str, np.ndarray]) -> None:
    temporary = path.with_suffix(path.suffix + ".tmp")
    with temporary.open("wb") as handle:
        np.savez_compressed(handle, **arrays)
    temporary.replace(path)


def class_balanced_samples(
    root: Path,
    *,
    classes: int,
    samples_per_class: int,
    fit_per_class: int,
) -> tuple[list[tuple[Path, int]], dict[str, np.ndarray]]:
    if not 2 <= classes <= 1_000:
        raise ValueError("classes must be in [2, 1000]")
    if not 2 <= samples_per_class <= 50:
        raise ValueError("samples-per-class must be in [2, 50]")
    if not 1 <= fit_per_class < samples_per_class:
        raise ValueError("fit-per-class must be smaller than samples-per-class")

    mapping: dict[str, str] = {}
    with (root / "LOC_synset_mapping.txt").open() as handle:
        for line in handle:
            synset, class_name = line.rstrip().split(" ", 1)
            mapping[synset] = class_name
    synsets = sorted(mapping)
    if len(synsets) != 1_000:
        raise ValueError(f"expected 1,000 ImageNet classes, found {len(synsets)}")
    label_of = {synset: index for index, synset in enumerate(synsets)}

    by_label: dict[int, list[tuple[str, Path]]] = defaultdict(list)
    val_root = root / "ILSVRC" / "Data" / "CLS-LOC" / "val"
    with (root / "LOC_val_solution.csv").open(newline="") as handle:
        rows = list(csv.DictReader(handle))
    if len(rows) != 50_000:
        raise ValueError(f"expected 50,000 ImageNet validation rows, found {len(rows)}")
    for row in rows:
        image_id = row["ImageId"].removesuffix(".JPEG")
        synset = row["PredictionString"].split()[0]
        path = val_root / f"{image_id}.JPEG"
        if not path.is_file():
            raise FileNotFoundError(path)
        by_label[label_of[synset]].append((image_id, path))

    selected_labels = np.linspace(0, 999, classes).round().astype(np.int32)
    if len(np.unique(selected_labels)) != classes:
        raise RuntimeError("deterministic class selection produced duplicates")
    samples: list[tuple[Path, int]] = []
    image_ids: list[str] = []
    labels: list[int] = []
    local_labels: list[int] = []
    splits: list[str] = []
    for local_label, label in enumerate(selected_labels.tolist()):
        candidates = sorted(by_label[label])
        if len(candidates) != 50:
            raise ValueError(
                f"expected 50 validation images for label {label}, found {len(candidates)}"
            )
        # Evenly sample each class rather than taking one contiguous filename range.
        chosen = np.linspace(0, len(candidates) - 1, samples_per_class).round().astype(int)
        for within_class, candidate_index in enumerate(chosen.tolist()):
            image_id, path = candidates[candidate_index]
            samples.append((path, label))
            image_ids.append(image_id)
            labels.append(label)
            local_labels.append(local_label)
            splits.append("fit" if within_class < fit_per_class else "held-out")

    selected_synsets = [synsets[label] for label in selected_labels]
    metadata = {
        "image_id": np.asarray(image_ids),
        "label": np.asarray(labels, dtype=np.int16),
        "local_label": np.asarray(local_labels, dtype=np.int16),
        "split": np.asarray(splits),
        "selected_label": selected_labels.astype(np.int16),
        "selected_synset": np.asarray(selected_synsets),
        "selected_class_name": np.asarray([mapping[synset] for synset in selected_synsets]),
    }
    return samples, metadata


def loader(samples: list[tuple[Path, int]], args: argparse.Namespace):
    from torch.utils.data import DataLoader

    return DataLoader(
        ImageNetDataset(samples, build_transform(False)),
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.workers,
        pin_memory=True,
        persistent_workers=args.workers > 0,
    )


def shared_batch(images: torch.Tensor, device: torch.device) -> dict[str, torch.Tensor]:
    prepared = prepare_siglip2_naflex_batch(
        images.mul(255).round().to(torch.uint8), max_num_patches=256
    )
    return {name: value.to(device, non_blocking=True) for name, value in prepared.items()}


def normalize_rows(value: np.ndarray) -> np.ndarray:
    norm = np.linalg.norm(value, axis=1, keepdims=True)
    return value / np.maximum(norm, 1.0e-12)


def class_means(value: np.ndarray, labels: np.ndarray, classes: int) -> np.ndarray:
    return np.stack([value[labels == label].mean(0) for label in range(classes)])


def bootstrap_mean(
    values: np.ndarray,
    *,
    seed: int,
    resamples: int,
) -> dict[str, float]:
    rng = np.random.default_rng(seed)
    estimates = np.empty(resamples, dtype=np.float64)
    for start in range(0, resamples, 1_000):
        stop = min(start + 1_000, resamples)
        indices = rng.integers(0, len(values), size=(stop - start, len(values)))
        estimates[start:stop] = values[indices].mean(1)
    low, high = np.quantile(estimates, [0.025, 0.975])
    return {
        "mean": float(values.mean()),
        "ci95_low": float(low),
        "ci95_high": float(high),
    }


def heldout_nearest_centroid(
    value: np.ndarray,
    labels: np.ndarray,
    fit: np.ndarray,
) -> tuple[np.ndarray, float]:
    classes = int(labels.max()) + 1
    fit_value = normalize_rows(value[fit].astype(np.float64))
    held_value = normalize_rows(value[~fit].astype(np.float64))
    centroids = normalize_rows(class_means(fit_value, labels[fit], classes))
    prediction = np.argmax(held_value @ centroids.T, axis=1)
    correct = prediction == labels[~fit]
    class_accuracy = np.asarray([correct[labels[~fit] == label].mean() for label in range(classes)])
    return class_accuracy, float(correct.mean())
