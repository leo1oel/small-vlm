"""Score generated captions by frozen SigLIP2 image-text retrieval on COCO."""

from __future__ import annotations

import argparse
import itertools
import json
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from transformers import AutoTokenizer, Siglip2Model

from vlm.models.image_processing_raw import prepare_siglip2_naflex_batch


def parse_result_spec(value: str) -> tuple[str, Path]:
    try:
        label, raw_path = value.split("=", 1)
    except ValueError as error:
        raise argparse.ArgumentTypeError("result must be LABEL=/path/to/results.json") from error
    path = Path(raw_path)
    if not label or not path.is_file():
        raise argparse.ArgumentTypeError(f"invalid result spec: {value}")
    return label, path


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--eval-set-dir", type=Path, required=True)
    parser.add_argument("--stage1-checkpoint", type=Path, required=True)
    parser.add_argument("--result", type=parse_result_spec, action="append", required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--bootstrap-resamples", type=int, default=20_000)
    parser.add_argument("--bootstrap-seed", type=int, default=20260818)
    return parser.parse_args()


def encode_images(
    model: Siglip2Model, images: list[Image.Image], batch_size: int
) -> torch.Tensor:
    outputs = []
    for start in range(0, len(images), batch_size):
        shared = prepare_siglip2_naflex_batch(images[start : start + batch_size], 256)
        shared = {key: value.to(model.device) for key, value in shared.items()}
        with torch.inference_mode(), torch.autocast("cuda", dtype=torch.bfloat16):
            encoded = model.vision_model(
                pixel_values=shared["teacher_patches"],
                pixel_attention_mask=shared["pixel_attention_mask"],
                spatial_shapes=shared["spatial_shapes"],
            ).pooler_output
        outputs.append(torch.nn.functional.normalize(encoded.float(), dim=-1).cpu())
    return torch.cat(outputs)


def encode_texts(
    model: Siglip2Model,
    tokenizer: object,
    texts: list[str],
    batch_size: int,
) -> torch.Tensor:
    outputs = []
    max_length = int(model.config.text_config.max_position_embeddings)
    for start in range(0, len(texts), batch_size):
        tokens = tokenizer(
            texts[start : start + batch_size],
            padding="max_length",
            truncation=True,
            max_length=max_length,
            return_tensors="pt",
        )
        tokens = {key: value.to(model.device) for key, value in tokens.items()}
        with torch.inference_mode(), torch.autocast("cuda", dtype=torch.bfloat16):
            encoded = model.text_model(**tokens).pooler_output
        outputs.append(torch.nn.functional.normalize(encoded.float(), dim=-1).cpu())
    return torch.cat(outputs)


def retrieval_metrics(similarity: torch.Tensor) -> dict[str, float]:
    target = torch.arange(similarity.shape[0])

    def summarize(scores: torch.Tensor) -> dict[str, float]:
        positive = scores[target, target]
        ranks = (scores > positive[:, None]).sum(dim=1) + 1
        return {
            "r1": float((ranks <= 1).float().mean()),
            "r5": float((ranks <= 5).float().mean()),
            "r10": float((ranks <= 10).float().mean()),
            "median_rank": float(ranks.float().median()),
            "mean_rank": float(ranks.float().mean()),
        }

    return {
        "image_to_text": summarize(similarity),
        "text_to_image": summarize(similarity.T),
    }


def bootstrap_mean(values: np.ndarray, indices: np.ndarray) -> dict[str, float]:
    boot = values[indices].mean(axis=1)
    return {
        "mean": float(values.mean()),
        "ci_low": float(np.quantile(boot, 0.025)),
        "ci_high": float(np.quantile(boot, 0.975)),
        "bootstrap_positive_fraction": float(np.mean(boot > 0.0)),
        "sample_positive_fraction": float(np.mean(values > 0.0)),
    }


def score_variant(
    label: str,
    captions: list[str],
    image_embeddings: torch.Tensor,
    reference_embeddings: torch.Tensor,
    model: Siglip2Model,
    tokenizer: object,
    batch_size: int,
    keys: list[str],
    caption_embeddings: torch.Tensor | None = None,
) -> tuple[dict[str, object], list[dict[str, object]]]:
    if caption_embeddings is None:
        caption_embeddings = encode_texts(model, tokenizer, captions, batch_size)
    similarity = image_embeddings @ caption_embeddings.T
    diagonal = similarity.diag()
    cyclic = similarity[torch.arange(len(keys)), torch.arange(len(keys)).roll(-1)]
    reference_cosine = (caption_embeddings * reference_embeddings).sum(dim=-1)
    metrics: dict[str, object] = {
        "num_samples": len(keys),
        "image_caption_cosine": float(diagonal.mean()),
        "cyclic_mismatch_cosine": float(cyclic.mean()),
        "matched_minus_cyclic": float((diagonal - cyclic).mean()),
        "caption_reference_cosine": float(reference_cosine.mean()),
        **retrieval_metrics(similarity),
    }
    rows = [
        {
            "key": key,
            "variant": label,
            "caption": caption,
            "image_caption_cosine": float(image_score),
            "cyclic_mismatch_cosine": float(cyclic_score),
            "caption_reference_cosine": float(reference_score),
        }
        for key, caption, image_score, cyclic_score, reference_score in zip(
            keys, captions, diagonal, cyclic, reference_cosine, strict=True
        )
    ]
    return metrics, rows


def main() -> None:
    args = parse_args()
    if args.batch_size < 1:
        raise ValueError("batch-size must be positive")
    if args.bootstrap_resamples < 1:
        raise ValueError("bootstrap-resamples must be positive")
    manifest = json.loads((args.eval_set_dir / "manifest.json").read_text())
    samples = manifest["samples"]
    keys = [sample["key"] for sample in samples]
    if len(keys) != len(set(keys)):
        raise ValueError("eval manifest contains duplicate keys")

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

    references = [reference for sample in samples for reference in sample["all_references"]]
    reference_embeddings = encode_texts(model, tokenizer, references, args.batch_size)
    reference_embeddings = reference_embeddings.reshape(len(samples), 5, -1).mean(dim=1)
    reference_embeddings = torch.nn.functional.normalize(reference_embeddings, dim=-1)

    variants = {
        "human-reference-centroid": (
            [" | ".join(sample["all_references"]) for sample in samples],
            reference_embeddings,
        )
    }
    sources = {}
    for label, path in args.result:
        payload = json.loads(path.read_text())
        by_key = {row["key"]: row["baseline_correct"] for row in payload["rows"]}
        missing = set(keys) - set(by_key)
        if missing:
            raise ValueError(f"{label} result is missing {len(missing)} eval keys")
        variants[label] = ([by_key[key] for key in keys], None)
        sources[label] = str(path.resolve())

    metrics = {}
    rows = []
    rows_by_variant = {}
    for label, (captions, caption_embeddings) in variants.items():
        variant_metrics, variant_rows = score_variant(
            label,
            captions,
            image_embeddings,
            reference_embeddings,
            model,
            tokenizer,
            args.batch_size,
            keys,
            caption_embeddings,
        )
        metrics[label] = variant_metrics
        rows.extend(variant_rows)
        rows_by_variant[label] = variant_rows
        print(label, json.dumps(variant_metrics), flush=True)

    rng = np.random.default_rng(args.bootstrap_seed)
    indices = rng.integers(
        0,
        len(keys),
        size=(args.bootstrap_resamples, len(keys)),
    )
    bootstrap_fields = (
        "image_caption_cosine",
        "caption_reference_cosine",
    )
    bootstrap = {}
    for label, variant_rows in rows_by_variant.items():
        bootstrap[label] = {}
        for field in bootstrap_fields:
            values = np.asarray([row[field] for row in variant_rows], dtype=np.float64)
            bootstrap[label][field] = bootstrap_mean(values, indices)
        margins = np.asarray(
            [
                row["image_caption_cosine"] - row["cyclic_mismatch_cosine"]
                for row in variant_rows
            ],
            dtype=np.float64,
        )
        bootstrap[label]["matched_minus_cyclic"] = bootstrap_mean(margins, indices)

    paired_comparisons = {}
    for left, right in itertools.combinations(variants, 2):
        comparison = {}
        for field in bootstrap_fields:
            left_values = np.asarray(
                [row[field] for row in rows_by_variant[left]], dtype=np.float64
            )
            right_values = np.asarray(
                [row[field] for row in rows_by_variant[right]], dtype=np.float64
            )
            comparison[f"delta_{field}"] = bootstrap_mean(left_values - right_values, indices)
        left_margin = np.asarray(
            [
                row["image_caption_cosine"] - row["cyclic_mismatch_cosine"]
                for row in rows_by_variant[left]
            ],
            dtype=np.float64,
        )
        right_margin = np.asarray(
            [
                row["image_caption_cosine"] - row["cyclic_mismatch_cosine"]
                for row in rows_by_variant[right]
            ],
            dtype=np.float64,
        )
        comparison["delta_matched_minus_cyclic"] = bootstrap_mean(
            left_margin - right_margin, indices
        )
        paired_comparisons[f"{left}_minus_{right}"] = comparison

    result = {
        "metric": "frozen SigLIP2 model-based semantic diagnostic; not a human judgment",
        "uncertainty": {
            "method": "paired nonparametric bootstrap over COCO sample keys",
            "seed": args.bootstrap_seed,
            "resamples": args.bootstrap_resamples,
            "scope": "sample-set uncertainty only; retrieval ranks are reported on the fixed candidate set without confidence intervals; no training-seed uncertainty",
        },
        "teacher": teacher_name,
        "teacher_revision": teacher_revision,
        "eval_manifest": str((args.eval_set_dir / "manifest.json").resolve()),
        "sources": sources,
        "metrics": metrics,
        "bootstrap": bootstrap,
        "paired_comparisons": paired_comparisons,
        "rows": rows,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2, ensure_ascii=False) + "\n")
    print(f"results={args.output}")


if __name__ == "__main__":
    main()
