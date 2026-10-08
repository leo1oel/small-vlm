"""Score L28 gain captions with a frozen SigLIP2 semantic diagnostic."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from typing import Any

import numpy as np
import torch
from eval_generated_caption_siglip_retrieval import (
    bootstrap_mean,
    encode_images,
    encode_texts,
    retrieval_metrics,
)
from PIL import Image
from transformers import AutoTokenizer, Siglip2Model


def parse_result(value: str) -> tuple[str, Path]:
    try:
        label, raw_path = value.split("=", 1)
    except ValueError as error:
        raise argparse.ArgumentTypeError("result must be LABEL=/path/to/result.json") from error
    path = Path(raw_path)
    if not label or not path.is_file():
        raise argparse.ArgumentTypeError(f"invalid result: {value}")
    return label, path


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--eval-set-dir", type=Path, required=True)
    parser.add_argument("--stage1-checkpoint", type=Path, required=True)
    parser.add_argument("--result", type=parse_result, action="append", required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--bootstrap-resamples", type=int, default=20_000)
    parser.add_argument("--bootstrap-seed", type=int, default=20260825)
    return parser.parse_args()


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while chunk := handle.read(1024 * 1024):
            digest.update(chunk)
    return digest.hexdigest()


def summarize(values: torch.Tensor) -> float:
    return float(values.float().mean())


def main() -> None:
    args = parse_args()
    if args.output.exists():
        raise FileExistsError(f"refusing to overwrite {args.output}")
    manifest_path = args.eval_set_dir / "manifest.json"
    manifest = json.loads(manifest_path.read_text())
    samples = manifest["samples"]
    keys = [sample["key"] for sample in samples]
    if len(keys) != len(set(keys)):
        raise ValueError("eval manifest contains duplicate keys")

    payloads: dict[str, dict[str, Any]] = {}
    sources = {}
    for label, path in args.result:
        payload = json.loads(path.read_text())
        rows = payload["rows"]
        by_key = {row["key"]: row for row in rows}
        if set(by_key) != set(keys):
            raise ValueError(f"{label} result keys do not exactly match the eval manifest")
        ordered = [by_key[key] for key in keys]
        for index, row in enumerate(ordered):
            expected = keys[(index + 1) % len(keys)]
            if row["shuffled_key"] != expected:
                raise ValueError(
                    f"{label} shuffle mismatch at {row['key']}: "
                    f"{row['shuffled_key']} != {expected}"
                )
        payloads[label] = {**payload, "rows": ordered}
        sources[label] = {
            "path": str(path.resolve()),
            "sha256": sha256(path),
            "gain": payload["gain"],
        }

    vision_manifest = json.loads(
        (args.stage1_checkpoint / "vision_distill_config.json").read_text()
    )
    teacher_name = vision_manifest["teacher_name"]
    teacher_revision = vision_manifest.get("teacher_revision")
    model = (
        Siglip2Model.from_pretrained(
            teacher_name,
            revision=teacher_revision,
            torch_dtype=torch.bfloat16,
        )
        .cuda()
        .eval()
    )
    tokenizer = AutoTokenizer.from_pretrained(teacher_name, revision=teacher_revision)

    images = []
    for sample in samples:
        with Image.open(args.eval_set_dir / sample["image"]) as source:
            images.append(source.convert("RGB"))
    image_embeddings = encode_images(model, images, args.batch_size)
    shuffled_image_embeddings = image_embeddings.roll(-1, dims=0)

    references = [reference for sample in samples for reference in sample["all_references"]]
    reference_embeddings = encode_texts(model, tokenizer, references, args.batch_size)
    reference_embeddings = reference_embeddings.reshape(len(samples), 5, -1).mean(dim=1)
    reference_embeddings = torch.nn.functional.normalize(reference_embeddings, dim=-1)

    rng = np.random.default_rng(args.bootstrap_seed)
    bootstrap_indices = rng.integers(
        0,
        len(keys),
        size=(args.bootstrap_resamples, len(keys)),
    )
    metrics = {}
    bootstrap = {}
    per_sample: dict[str, dict[str, np.ndarray]] = {}
    output_rows = []
    for label, payload in payloads.items():
        rows = payload["rows"]
        correct_captions = [row["correct"] for row in rows]
        shuffled_captions = [row["shuffled"] for row in rows]
        correct_embeddings = encode_texts(model, tokenizer, correct_captions, args.batch_size)
        shuffled_embeddings = encode_texts(model, tokenizer, shuffled_captions, args.batch_size)

        correct_image = (image_embeddings * correct_embeddings).sum(dim=-1)
        shuffled_original_image = (image_embeddings * shuffled_embeddings).sum(dim=-1)
        shuffled_supplied_image = (shuffled_image_embeddings * shuffled_embeddings).sum(dim=-1)
        correct_reference = (reference_embeddings * correct_embeddings).sum(dim=-1)
        shuffled_reference = (reference_embeddings * shuffled_embeddings).sum(dim=-1)
        visual_shuffle_gap = correct_image - shuffled_original_image
        same_image_repeat_cosine = (
            shuffled_embeddings * correct_embeddings.roll(-1, dims=0)
        ).sum(dim=-1)
        similarity = image_embeddings @ correct_embeddings.T
        arrays = {
            "correct_image_cosine": correct_image.numpy(),
            "shuffled_original_image_cosine": shuffled_original_image.numpy(),
            "shuffled_supplied_image_cosine": shuffled_supplied_image.numpy(),
            "correct_reference_cosine": correct_reference.numpy(),
            "shuffled_reference_cosine": shuffled_reference.numpy(),
            "visual_shuffle_gap": visual_shuffle_gap.numpy(),
            "same_image_repeat_cosine": same_image_repeat_cosine.numpy(),
        }
        per_sample[label] = arrays
        metrics[label] = {
            "gain": payload["gain"],
            **{field: summarize(torch.from_numpy(values)) for field, values in arrays.items()},
            "same_image_repeat_exact_fraction": sum(
                row["shuffled"] == rows[(index + 1) % len(rows)]["correct"]
                for index, row in enumerate(rows)
            )
            / len(rows),
            "correct_caption_unique_fraction": len(set(correct_captions)) / len(rows),
            "correct_caption_mean_words": sum(len(text.split()) for text in correct_captions)
            / len(rows),
            "correct_caption_retrieval": retrieval_metrics(similarity),
        }
        bootstrap[label] = {
            field: bootstrap_mean(values, bootstrap_indices) for field, values in arrays.items()
        }
        for index, key in enumerate(keys):
            output_rows.append(
                {
                    "label": label,
                    "key": key,
                    "correct": correct_captions[index],
                    "shuffled": shuffled_captions[index],
                    **{field: float(values[index]) for field, values in arrays.items()},
                }
            )
        print(label, json.dumps(metrics[label]), flush=True)

    baseline_label = min(payloads, key=lambda label: float(payloads[label]["gain"]))
    paired_vs_baseline = {}
    for label, arrays in per_sample.items():
        if label == baseline_label:
            continue
        paired_vs_baseline[label] = {
            f"delta_{field}": bootstrap_mean(
                values - per_sample[baseline_label][field], bootstrap_indices
            )
            for field, values in arrays.items()
        }

    result = {
        "metric": "frozen SigLIP2 model-based semantic diagnostic; not a human judgment",
        "primary_test": (
            "visual_shuffle_gap = cosine(correct image, correct-image caption) - "
            "cosine(correct image, cyclic-shuffled-image caption)"
        ),
        "intervention_scope": (
            "frozen native checkpoint; image-only prefill unchanged; scale only the L28 "
            "image-K/V attention contribution on cached text decode queries"
        ),
        "uncertainty": {
            "method": "paired nonparametric bootstrap over 128 COCO sample keys",
            "seed": args.bootstrap_seed,
            "resamples": args.bootstrap_resamples,
            "scope": "sample-set uncertainty only; no training-seed uncertainty",
        },
        "teacher": teacher_name,
        "teacher_revision": teacher_revision,
        "eval_manifest": str(manifest_path.resolve()),
        "eval_manifest_sha256": sha256(manifest_path),
        "sources": sources,
        "baseline_label": baseline_label,
        "metrics": metrics,
        "bootstrap": bootstrap,
        "paired_vs_baseline": paired_vs_baseline,
        "rows": output_rows,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    temporary = args.output.with_suffix(args.output.suffix + ".tmp")
    temporary.write_text(json.dumps(result, indent=2, ensure_ascii=False) + "\n")
    temporary.replace(args.output)
    print(f"results={args.output.resolve()}")


if __name__ == "__main__":
    main()
