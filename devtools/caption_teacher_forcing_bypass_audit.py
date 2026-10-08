"""Read-only OOD audit of local teacher-forced caption-prefix bypass.

At fixed, manually verified one-token visual words, replace the nearest gold
caption input embeddings with either zeros or real token embeddings from the
cyclic donor caption. Images, prompt rows, labels, target token, splice geometry,
and model parameters stay fixed. This scoring-only corruption is an OOD causal
diagnostic, not a training recommendation.
"""

from __future__ import annotations

import argparse
import gc
import json
import math
from dataclasses import replace
from pathlib import Path
from typing import Any

import numpy as np
import torch
from attention_bridge_common import PreparedBackboneBatch, prepare_backbone_batch
from caption_content_lexical_lens import checkpoint_provenance, select_targets, sha256
from caption_gradient_geometry import reference_inputs, run_backbone
from caption_visual_credit_map import sentence_spans
from PIL import Image
from torch import Tensor

from vlm.inference.eval import load_model, prepare_media_inputs, resolve_conv_mode
from vlm.utils import conversation as conversation_lib

WINDOWS = (0, 4, 8, 16)


def bootstrap(values: list[float], resamples: int, seed: int) -> dict[str, Any]:
    array = np.asarray([x for x in values if math.isfinite(x)], dtype=np.float64)
    if not array.size:
        return {"n": 0, "mean": None, "ci95_low": None, "ci95_high": None}
    rng = np.random.default_rng(seed)
    means = array[rng.integers(0, array.size, (resamples, array.size))].mean(1)
    return {
        "n": int(array.size),
        "mean": float(array.mean()),
        "ci95_low": float(np.quantile(means, 0.025)),
        "ci95_high": float(np.quantile(means, 0.975)),
    }


def visual_targets(path: Path, expected: set[str]) -> tuple[dict[str, set[str]], Any]:
    payload = json.loads(path.read_text())
    targets = {
        str(row["key"]): {
            str(word).lower()
            for region in row.get("regions", [])
            for word in region.get("target_words", [])
        }
        for row in payload.get("samples", [])
    }
    if set(targets) != expected:
        raise ValueError("target-manifest keys must exactly match the evaluation manifest")
    return targets, payload


def prepare_batch(
    model: Any,
    processor: Any,
    image: Image.Image,
    input_ids: Tensor,
    labels: Tensor,
    data_args: Any,
) -> PreparedBackboneBatch:
    media = prepare_media_inputs(model, processor, [image], [], data_args)
    return prepare_backbone_batch(model, input_ids, torch.ones_like(input_ids), labels, media)


def aligned_target(
    model: Any,
    processor: Any,
    reference: str,
    batch: PreparedBackboneBatch,
    allowed: set[str],
) -> tuple[dict[str, Any], Tensor, Tensor, list[Tensor]]:
    targets, ledger = select_targets(reference, processor.tokenizer, allowed)
    if len(targets) != 1:
        raise ValueError(f"expected exactly one fixed visual target, got {len(targets)}")
    if batch.labels is None:
        raise RuntimeError("splice dropped labels")
    ignore = int(getattr(model.config, "ignore_index", -100))
    shifted = torch.nn.functional.pad(batch.labels, (0, 1), value=ignore)[..., 1:]
    valid = (shifted[0].ne(ignore) & batch.valid_mask[0]).nonzero(as_tuple=True)[0]
    target = targets[0]
    index = int(target["reference_token_index"])
    position = valid[index].view(1)
    gold = shifted[0, position]
    if int(gold.item()) != int(target["token_ids"][0]):
        raise RuntimeError("fixed target is not aligned to the teacher-forced label")
    # For target index j, valid[j] contains gold token j-1; valid[0] is the
    # prompt/image predictor and is intentionally never corrupted.
    prefix_positions = [valid[i + 1].view(1) for i in range(index)]
    if any(int(pos.item()) > int(position.item()) for pos in prefix_positions):
        raise RuntimeError("caption prefix position is not causal")
    target["selection_ledger"] = ledger
    return target, position, gold, prefix_positions


def sentence_prefix_count(reference: str, target: dict[str, Any], tokenizer: Any) -> int:
    target_start = int(target["character_span"][0])
    sentence_start = next(
        start for start, end in sentence_spans(reference) if start <= target_start < end
    )
    encoded = tokenizer(reference, add_special_tokens=False, return_offsets_mapping=True)
    offsets = [tuple(int(x) for x in pair) for pair in encoded["offset_mapping"]]
    index = int(target["reference_token_index"])
    return sum(1 for start, end in offsets[:index] if end > sentence_start and start < target_start)


def corruption_positions(prefix_positions: list[Tensor], requested: int) -> list[int]:
    if requested < 0:
        raise ValueError("requested prefix length must be non-negative")
    return [int(value.item()) for value in prefix_positions[-requested:]] if requested else []


def corrupt_batch(
    batch: PreparedBackboneBatch,
    positions: list[int],
    mode: str,
    donor_token_ids: list[int],
    model: Any,
) -> PreparedBackboneBatch:
    embeds = batch.inputs_embeds.clone()
    if not positions:
        return replace(batch, inputs_embeds=embeds)
    if mode == "zero":
        embeds[0, positions] = 0
    elif mode == "matched":
        if len(donor_token_ids) < len(positions):
            raise ValueError("donor caption does not provide enough matched tokens")
        ids = torch.tensor(donor_token_ids[-len(positions) :], device=embeds.device)
        replacements = model.model.embed_tokens(ids).to(embeds.dtype)
        embeds[0, positions] = replacements
    else:
        raise ValueError(f"unknown corruption mode {mode!r}")
    return replace(batch, inputs_embeds=embeds)


def scores(
    model: Any,
    batch: PreparedBackboneBatch,
    position: Tensor,
    gold_id: Tensor,
    competitor_id: int | None,
) -> tuple[dict[str, float | int], int]:
    with torch.inference_mode():
        hidden = run_backbone(model, batch)[0, position].squeeze(0)
        logits = model.lm_head(hidden).float()
        gold = int(gold_id.item())
        if competitor_id is None:
            masked = logits.clone()
            masked[gold] = -torch.inf
            competitor_id = int(masked.argmax())
        log_probs = logits.log_softmax(-1)
        gold_logit = logits[gold]
        return {
            "gold_log_probability": float(log_probs[gold]),
            "gold_vocabulary_rank": int(logits.gt(gold_logit).sum()) + 1,
            "gold_vs_fixed_competitor_margin": float(gold_logit - logits[competitor_id]),
        }, competitor_id


def summarize(rows: list[dict[str, Any]], resamples: int, seed: int) -> list[dict[str, Any]]:
    result = []
    variants = sorted(rows[0]["conditions"])
    metrics = (
        "gold_log_probability",
        "gold_vocabulary_rank",
        "gold_vs_fixed_competitor_margin",
        "correct_minus_shuffled_visual_credit",
    )
    for variant_index, variant in enumerate(variants):
        per_sample = []
        for row in rows:
            correct = row["conditions"][variant]["correct"]
            shuffled = row["conditions"][variant]["shuffled"]
            per_sample.append(
                {
                    **correct,
                    "correct_minus_shuffled_visual_credit": float(
                        correct["gold_log_probability"] - shuffled["gold_log_probability"]
                    ),
                }
            )
        result.append(
            {
                "variant": variant,
                **{
                    metric: bootstrap(
                        [float(item[metric]) for item in per_sample],
                        resamples,
                        seed + variant_index * 101 + metric_index,
                    )
                    for metric_index, metric in enumerate(metrics)
                },
            }
        )
    return result


def evaluate(
    label: str,
    checkpoint: Path,
    samples: list[dict[str, Any]],
    images: list[Image.Image],
    targets: dict[str, set[str]],
    resamples: int,
    seed: int,
) -> dict[str, Any]:
    model, processor, model_info = load_model(str(checkpoint), bf16=True)
    conv_mode = resolve_conv_mode(model.config, pretrained=str(checkpoint))
    if conv_mode != "plain":
        raise ValueError(f"{label}: expected plain caption protocol, got {conv_mode!r}")
    conversation_lib.default_conversation = conversation_lib.conv_templates[conv_mode]
    model.eval()
    rows = []
    try:
        for sample_index, sample in enumerate(samples):
            donor_index = (sample_index + 1) % len(samples)
            reference = str(sample["reference"])
            donor_ids = processor.tokenizer(
                str(samples[donor_index]["reference"]), add_special_tokens=False
            )["input_ids"]
            input_ids, labels, data_args = reference_inputs(model, processor, reference)
            condition_batches = {}
            for condition, image_index in (("correct", sample_index), ("shuffled", donor_index)):
                image = images[image_index]
                if image.size != images[sample_index].size:
                    image = image.resize(images[sample_index].size, Image.Resampling.BICUBIC)
                condition_batches[condition] = prepare_batch(
                    model, processor, image, input_ids, labels, data_args
                )
            correct_batch, shuffled_batch = condition_batches.values()
            if (
                correct_batch.inputs_embeds.shape != shuffled_batch.inputs_embeds.shape
                or not torch.equal(correct_batch.labels, shuffled_batch.labels)
                or not torch.equal(correct_batch.image_block_ids, shuffled_batch.image_block_ids)
            ):
                raise RuntimeError("correct/shuffled token alignment or splice geometry differs")
            target, position, gold, prefix = aligned_target(
                model,
                processor,
                reference,
                correct_batch,
                targets[str(sample["key"])],
            )
            sentence_count = sentence_prefix_count(reference, target, processor.tokenizer)
            requests: list[tuple[str, int]] = [(f"k{k:02d}", k) for k in WINDOWS]
            requests.append(("sentence_prefix", sentence_count))
            conditions: dict[str, Any] = {}
            competitor_id: int | None = None
            for window_name, requested in requests:
                positions = corruption_positions(prefix, requested)
                modes = ("none",) if requested == 0 else ("zero", "matched")
                for mode in modes:
                    variant = window_name if mode == "none" else f"{window_name}_{mode}"
                    conditions[variant] = {"requested": requested, "corrupted": len(positions)}
                    for image_condition, batch in condition_batches.items():
                        changed = (
                            batch
                            if mode == "none"
                            else corrupt_batch(batch, positions, mode, donor_ids, model)
                        )
                        value, selected_competitor = scores(
                            model, changed, position, gold, competitor_id
                        )
                        # Freeze on k=0 correct before any intervention/control.
                        if variant == "k00" and image_condition == "correct":
                            competitor_id = selected_competitor
                        elif competitor_id is None:
                            raise RuntimeError("hard competitor was not preregistered on baseline")
                        conditions[variant][image_condition] = value
            rows.append(
                {
                    "sample_key": sample["key"],
                    "word": target["word"],
                    "target_token_id": int(gold.item()),
                    "target_reference_token_index": int(target["reference_token_index"]),
                    "available_gold_prefix_tokens": len(prefix),
                    "sentence_prefix_tokens": sentence_count,
                    "shuffled_donor_key": samples[donor_index]["key"],
                    "fixed_hard_competitor_id": competitor_id,
                    "fixed_hard_competitor": processor.tokenizer.decode([competitor_id]),
                    "selection_ledger": target["selection_ledger"],
                    "conditions": conditions,
                }
            )
            print(
                f"[{sample_index + 1:02d}/12] {label} {sample['key']} {target['word']}", flush=True
            )
        return {
            "label": label,
            "checkpoint": checkpoint_provenance(checkpoint),
            "model_info": model_info,
            "summary": summarize(rows, resamples, seed),
            "rows": rows,
            "max_cuda_memory_gb": torch.cuda.max_memory_allocated() / 2**30,
        }
    finally:
        del model, processor
        gc.collect()
        torch.cuda.empty_cache()


def parse_model(value: str) -> tuple[str, Path]:
    label, separator, path = value.partition("=")
    resolved = Path(path).expanduser().resolve()
    if not separator or not label or not resolved.is_dir():
        raise argparse.ArgumentTypeError("model must be LABEL=/existing/checkpoint")
    return label, resolved


def synthetic_test() -> None:
    prefix = [torch.tensor([value]) for value in range(1, 21)]
    assert corruption_positions(prefix, 0) == []
    assert corruption_positions(prefix, 4) == [17, 18, 19, 20]
    assert corruption_positions(prefix[:3], 8) == [1, 2, 3]
    samples = [
        {
            "conditions": {
                "k00": {
                    "correct": {
                        "gold_log_probability": -1.0,
                        "gold_vocabulary_rank": 2,
                        "gold_vs_fixed_competitor_margin": 0.5,
                    },
                    "shuffled": {"gold_log_probability": -2.0},
                }
            }
        }
    ]
    summary = summarize(samples, 100, 7)[0]
    assert summary["correct_minus_shuffled_visual_credit"]["mean"] == 1.0
    print("synthetic test passed")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", action="append", type=parse_model)
    parser.add_argument("--eval-set-dir", type=Path)
    parser.add_argument("--target-manifest", type=Path)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--bootstrap-resamples", type=int, default=20_000)
    parser.add_argument("--bootstrap-seed", type=int, default=20260903)
    parser.add_argument("--synthetic-test", action="store_true")
    args = parser.parse_args()
    if args.synthetic_test:
        synthetic_test()
        return
    if not args.model or len(args.model) != 2 or len(dict(args.model)) != 2:
        raise ValueError("pass exactly two uniquely labelled models")
    if args.eval_set_dir is None or args.target_manifest is None or args.output is None:
        raise ValueError("eval-set-dir, target-manifest, and output are required")
    manifest_path = args.eval_set_dir / "manifest.json"
    manifest = json.loads(manifest_path.read_text())
    samples = manifest["samples"]
    if len(samples) != 12:
        raise ValueError(f"fixed-12 protocol requires exactly 12 samples, got {len(samples)}")
    targets, target_payload = visual_targets(
        args.target_manifest, {str(sample["key"]) for sample in samples}
    )
    images = []
    for sample in samples:
        with Image.open(args.eval_set_dir / sample["image"]) as image:
            images.append(image.convert("RGB"))
    payload = {
        "schema_version": 1,
        "audit": "teacher-forcing bypass at fixed visual-word targets",
        "read_only": True,
        "protocol": {
            "targets": "fixed-12 manually verified visual words; exactly one tokenizer token",
            "windows": list(WINDOWS),
            "extra_window": "all preceding supervised caption tokens in the target sentence",
            "zero": "set selected caption input embeddings to the all-zero vector",
            "matched": "replace selected rows by same-count real token embeddings from the cyclic donor caption",
            "invariants": "image/prompt/labels/target/splice geometry unchanged within each image condition; correct and shuffled strictly token-aligned",
            "hard_competitor": "strongest non-gold token selected once at k=0 correct baseline per model/sample and frozen for all conditions",
            "visual_credit": "correct minus cyclic-shuffled gold log probability under the identical token corruption",
            "uncertainty": "paired sample-level percentile bootstrap 95% CI",
            "interpretation": "scoring-only OOD causal diagnostic, not a training recommendation",
            "scope": "fixed 12 functionality images; exploratory, not a population estimate",
        },
        "data_provenance": {
            "manifest": str(manifest_path.resolve()),
            "manifest_sha256": sha256(manifest_path),
            "target_manifest": str(args.target_manifest.resolve()),
            "target_manifest_sha256": sha256(args.target_manifest),
            "target_manifest_provenance": target_payload.get("provenance"),
        },
        "supplemental_5k": {
            "status": "not_computed",
            "reason": "existing visual-credit-5000 shards contain correct/shuffled summaries but no blank-image or token-level predictability fields; no missing token data were fabricated",
        },
        "models": [],
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    for model_index, (label, checkpoint) in enumerate(args.model):
        payload["models"].append(
            evaluate(
                label,
                checkpoint,
                samples,
                images,
                targets,
                args.bootstrap_resamples,
                args.bootstrap_seed + model_index * 10_000,
            )
        )
        args.output.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n")
    print(f"output={args.output}")


if __name__ == "__main__":
    main()
