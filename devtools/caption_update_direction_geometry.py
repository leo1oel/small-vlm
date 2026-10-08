"""Compare successful external ARM-C updates with native shared-stack updates.

The external model has two attention stacks after Stage-1: an ARM-C image
writer and a fresh Qwen caption reader.  The native model has one shared stack.
All three start from the same frozen Qwen attention weights.  This script reads
checkpoints without running a model and measures which successful update
direction the native stack follows.  It also reports text-FFN and Visual-FFN
positive controls.  No checkpoint state is changed.
"""

from __future__ import annotations

import argparse
import json
import math
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np
import torch
from safetensors import safe_open
from torch import Tensor

ATTENTION_PROJECTIONS = ("q", "k", "v", "o")
FFN_PROJECTIONS = ("gate", "up", "down")


def comparison(value: list[str]) -> tuple[str, Path, Path]:
    label, external, native = value
    paths = (Path(external).expanduser().resolve(), Path(native).expanduser().resolve())
    if not label or not all(path.is_dir() for path in paths):
        raise argparse.ArgumentTypeError(f"invalid comparison: {value}")
    return label, *paths


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base-qwen", type=Path, required=True)
    parser.add_argument("--stage1", type=Path, required=True)
    parser.add_argument(
        "--comparison",
        nargs=3,
        action="append",
        metavar=("LABEL", "EXTERNAL_CHECKPOINT", "NATIVE_CHECKPOINT"),
        required=True,
    )
    parser.add_argument("--output", type=Path, required=True)
    return parser.parse_args()


class TensorStore:
    def __init__(self, path: Path):
        path = path.expanduser().resolve()
        shards = [path] if path.is_file() else sorted(path.glob("*.safetensors"))
        if not shards:
            raise FileNotFoundError(f"no safetensors found at {path}")
        self.path = path
        self.handles = [safe_open(str(shard), framework="pt", device="cpu") for shard in shards]
        self.locations: dict[str, int] = {}
        for index, handle in enumerate(self.handles):
            for key in handle.keys():
                if key in self.locations:
                    raise ValueError(f"duplicate tensor {key!r} at {path}")
                self.locations[key] = index

    def get(self, key: str) -> Tensor:
        try:
            handle = self.handles[self.locations[key]]
        except KeyError as error:
            raise KeyError(f"{self.path} has no tensor {key!r}") from error
        return handle.get_tensor(key)


def empty_stats() -> dict[str, Any]:
    return {"numel": 0, "tensors": 0, "sq": defaultdict(float), "dot": defaultdict(float)}


def add_vectors(stats: dict[str, Any], vectors: dict[str, Tensor]) -> None:
    stats["numel"] += next(iter(vectors.values())).numel()
    stats["tensors"] += 1
    for role, vector in vectors.items():
        stats["sq"][role] += float(torch.sum(vector * vector))
    roles = sorted(vectors)
    for index, left in enumerate(roles):
        for right in roles[index + 1 :]:
            stats["dot"][(left, right)] += float(torch.sum(vectors[left] * vectors[right]))


def finalize(stats: dict[str, Any]) -> dict[str, Any]:
    norms = {role: math.sqrt(max(0.0, value)) for role, value in stats["sq"].items()}
    cosines = {}
    for (left, right), dot in stats["dot"].items():
        denominator = norms[left] * norms[right]
        cosines[f"{left}__{right}"] = dot / denominator if denominator > 0 else None
    return {
        "numel": stats["numel"],
        "parameter_tensors": stats["tensors"],
        "l2": norms,
        "cosine": cosines,
    }


def attention_key(layer: int, projection: str) -> str:
    return f"model.layers.{layer}.self_attn.{projection}_proj.weight"


def text_ffn_key(layer: int, projection: str) -> str:
    return f"model.layers.{layer}.mlp.{projection}_proj.weight"


def stage1_visual_ffn_key(layer: int, projection: str) -> str:
    return f"model.layers.{layer}.visual_mlp.{projection}_proj.weight"


def current_visual_ffn_key(layer: int, projection: str) -> str:
    return f"model.layers.{layer}.mlp.mlp_visual.{projection}_proj.weight"


def delta(store: TensorStore, key: str, baseline: Tensor) -> Tensor:
    value = store.get(key)
    if value.shape != baseline.shape:
        raise ValueError(
            f"shape mismatch for {key}: {tuple(value.shape)} != {tuple(baseline.shape)}"
        )
    return value.float() - baseline.float()


def layer_summary(rows: list[dict[str, Any]]) -> dict[str, dict[str, float | None]]:
    keys = sorted({key for row in rows for key in row["cosine"]})
    result = {}
    for key in keys:
        values = np.asarray(
            [row["cosine"][key] for row in rows if row["cosine"].get(key) is not None],
            dtype=np.float64,
        )
        if values.size == 0:
            result[key] = {
                "min": None,
                "median": None,
                "max": None,
                "positive_fraction": None,
            }
            continue
        result[key] = {
            "min": float(values.min()),
            "median": float(np.median(values)),
            "max": float(values.max()),
            "positive_fraction": float(np.mean(values > 0)),
        }
    return result


def validate_frozen_start(base: TensorStore, stage1: TensorStore) -> dict[str, Any]:
    compared = 0
    differing = 0
    max_absolute_error = 0.0
    for layer in range(28):
        keys = [attention_key(layer, projection) for projection in ATTENTION_PROJECTIONS]
        keys.extend(text_ffn_key(layer, projection) for projection in FFN_PROJECTIONS)
        for key in keys:
            source = base.get(key)
            student = stage1.get(key)
            if source.shape != student.shape:
                raise ValueError(f"Stage-1/base shape mismatch for {key}")
            difference = source.float() - student.float()
            compared += source.numel()
            differing += int(torch.count_nonzero(difference))
            max_absolute_error = max(max_absolute_error, float(difference.abs().max()))
    return {
        "compared_elements": compared,
        "differing_elements": differing,
        "max_absolute_error": max_absolute_error,
        "exact": differing == 0,
    }


def analyze(
    label: str,
    external_path: Path,
    native_path: Path,
    base: TensorStore,
    stage1: TensorStore,
) -> dict[str, Any]:
    external = TensorStore(external_path)
    native = TensorStore(native_path)
    branch_stats: dict[str, dict[tuple[str, int | str | None], dict[str, Any]]] = {
        branch: defaultdict(empty_stats) for branch in ("attention", "text_ffn", "visual_ffn")
    }
    tensor_rows: dict[str, list[dict[str, Any]]] = defaultdict(list)
    cyclic = empty_stats()

    for layer in range(28):
        for projection in ATTENTION_PROJECTIONS:
            key = attention_key(layer, projection)
            baseline = base.get(key)
            vectors = {
                "external_writer": delta(external, f"model.vision_model.student.{key}", baseline),
                "external_reader": delta(external, key, baseline),
                "native_shared": delta(native, key, baseline),
            }
            for group_key in (("all", None), ("projection", projection), ("layer", layer + 1)):
                add_vectors(branch_stats["attention"][group_key], vectors)
            row = {"layer": layer + 1, "projection": projection, **finalize_for_tensor(vectors)}
            tensor_rows["attention"].append(row)

            shifted_layer = (layer + 1) % 28
            shifted_key = attention_key(shifted_layer, projection)
            shifted_reader = delta(external, shifted_key, base.get(shifted_key))
            add_vectors(
                cyclic,
                {
                    "native_shared": vectors["native_shared"],
                    "shifted_external_reader": shifted_reader,
                },
            )

        for projection in FFN_PROJECTIONS:
            key = text_ffn_key(layer, projection)
            baseline = base.get(key)
            vectors = {
                "external_reader": delta(external, key, baseline),
                "native_text": delta(native, key, baseline),
            }
            for group_key in (("all", None), ("projection", projection), ("layer", layer + 1)):
                add_vectors(branch_stats["text_ffn"][group_key], vectors)

            stage1_key = stage1_visual_ffn_key(layer, projection)
            current_key = current_visual_ffn_key(layer, projection)
            visual_baseline = stage1.get(stage1_key)
            visual_vectors = {
                "external_writer": delta(
                    external, f"model.vision_model.student.{current_key}", visual_baseline
                ),
                "native_visual": delta(native, current_key, visual_baseline),
            }
            for group_key in (("all", None), ("projection", projection), ("layer", layer + 1)):
                add_vectors(branch_stats["visual_ffn"][group_key], visual_vectors)

    branches = {}
    for branch, groups in branch_stats.items():
        aggregate = finalize(groups[("all", None)])
        by_projection = {
            str(name): finalize(stats)
            for (kind, name), stats in groups.items()
            if kind == "projection"
        }
        by_layer = [
            {"layer": int(name), **finalize(stats)}
            for (kind, name), stats in groups.items()
            if kind == "layer"
        ]
        by_layer.sort(key=lambda row: row["layer"])
        branches[branch] = {
            "aggregate": aggregate,
            "by_projection": by_projection,
            "by_layer": by_layer,
            "layer_distribution": layer_summary(by_layer),
        }
    branches["attention"]["cyclic_layer_shift_control"] = finalize(cyclic)
    branches["attention"]["by_tensor"] = tensor_rows["attention"]
    return {
        "label": label,
        "external_checkpoint": str(external_path),
        "native_checkpoint": str(native_path),
        "branches": branches,
    }


def finalize_for_tensor(vectors: dict[str, Tensor]) -> dict[str, Any]:
    stats = empty_stats()
    add_vectors(stats, vectors)
    return finalize(stats)


def main() -> None:
    args = parse_args()
    args.base_qwen = args.base_qwen.expanduser().resolve()
    args.stage1 = args.stage1.expanduser().resolve()
    args.output = args.output.expanduser().resolve()
    if args.output.exists():
        raise FileExistsError(f"refusing to overwrite existing output: {args.output}")
    parsed = [comparison(values) for values in args.comparison]
    labels = [item[0] for item in parsed]
    if len(labels) != len(set(labels)):
        raise ValueError("comparison labels must be unique")

    base = TensorStore(args.base_qwen)
    stage1 = TensorStore(args.stage1)
    frozen_start = validate_frozen_start(base, stage1)
    if not frozen_start["exact"]:
        raise RuntimeError(
            f"Stage-1 attention/text FFN did not preserve the Qwen start: {frozen_start}"
        )
    results = [analyze(label, external, native, base, stage1) for label, external, native in parsed]
    output = {
        "schema_version": 1,
        "diagnostic": "caption_update_direction_geometry",
        "protocol": {
            "base_qwen": str(args.base_qwen),
            "stage1_checkpoint": str(args.stage1),
            "frozen_start_validation": frozen_start,
            "attention_roles": {
                "external_writer": "ARM-C vision tower Q/K/V/O",
                "external_reader": "separate caption Qwen Q/K/V/O",
                "native_shared": "one integrated Q/K/V/O serving image and text rows",
            },
            "metric": "cosine between exact BF16-checkpoint parameter displacements",
            "negative_control": (
                "native layer L versus external-reader layer (L+1) mod 28; same tensor shapes"
            ),
            "uncertainty": (
                "deterministic single-run checkpoint geometry; layer distributions are descriptive, "
                "not confidence intervals over seeds"
            ),
        },
        "comparisons": results,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    temporary = args.output.with_suffix(args.output.suffix + ".tmp")
    temporary.write_text(json.dumps(output, indent=2) + "\n")
    temporary.replace(args.output)
    print(args.output)


if __name__ == "__main__":
    main()
