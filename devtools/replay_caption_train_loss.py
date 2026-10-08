"""Replay caption CE on deterministic samples from the actual training WebDataset.

This uses the same WDS cooker, task encoder, collator, length buckets, multimodal
splice, cross-modal mask, and chunked CE path as training.  It reports both the
Trainer-like mean of complete token-budget batch losses and the globally
token-weighted CE, which are not generally the same statistic.
"""

from __future__ import annotations

import argparse
import bisect
import contextlib
import json
import math
import random
from collections import defaultdict
from pathlib import Path
from typing import Any

import torch
from torch.nn.attention import SDPBackend, sdpa_kernel

from vlm.data.energon_dataset import effective_sample_length
from vlm.data.energon_wds import (
    WDSBucketedChatTaskEncoder,
    cook_mm_chat_wds,
    manifest_shard_layout,
)
from vlm.inference.eval import _data_args_from_config, load_model, resolve_conv_mode
from vlm.utils import conversation as conversation_lib


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("--wds-root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--samples", type=int, default=512)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--length-buckets", type=int, nargs="+", default=[512, 768, 1024, 1536])
    parser.add_argument("--batch-token-budget", type=int, default=16000)
    parser.add_argument("--singleton-samples", type=int, default=64)
    parser.add_argument(
        "--fresh-fp32",
        action="store_true",
        help="Load the checkpoint directly in FP32 and force math SDPA for the primary replay",
    )
    parser.add_argument(
        "--fp32-batches",
        type=int,
        default=8,
        help="Number of complete training-shaped batches to repeat in FP32 with math SDPA",
    )
    return parser.parse_args()


def trainer_loss_baseline(checkpoint: Path) -> dict[str, Any]:
    state = json.loads((checkpoint / "trainer_state.json").read_text())
    records = [row for row in state["log_history"] if "loss" in row]

    def window(count: int) -> dict[str, float | int]:
        losses = [float(row["loss"]) for row in records[-count:]]
        return {
            "steps": len(losses),
            "mean": sum(losses) / len(losses),
            "min": min(losses),
            "max": max(losses),
        }

    last = records[-1]
    return {
        "global_step": int(state["global_step"]),
        "last_logged_step": int(last["step"]),
        "last_logged_loss": float(last["loss"]),
        "last_100": window(100),
        "last_1000": window(1000),
    }


def load_uniform_samples(
    root: Path,
    count: int,
    seed: int,
    encoder: WDSBucketedChatTaskEncoder,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Uniformly select records over the full published WDS and encode them."""
    from megatron.energon.flavors.webdataset.itar_reader import ShardInfosITarReader

    layout = manifest_shard_layout(str(root))
    if layout is None:
        raise ValueError(f"no encoder-recap pipeline manifest under {root}")
    shard_root, shards = layout
    cumulative: list[int] = []
    total = 0
    for shard in shards:
        total += int(shard.count)
        cumulative.append(total)
    if not 0 < count <= total:
        raise ValueError(f"--samples must be in [1, {total}], got {count}")

    selected = random.Random(seed).sample(range(total), count)
    by_shard: dict[int, list[tuple[int, int]]] = defaultdict(list)
    for order, global_index in enumerate(selected):
        shard_index = bisect.bisect_right(cumulative, global_index)
        shard_start = cumulative[shard_index - 1] if shard_index else 0
        by_shard[shard_index].append((order, global_index - shard_start))

    encoded_by_order: dict[int, dict[str, Any]] = {}
    metadata_by_order: dict[int, dict[str, Any]] = {}
    skipped: list[dict[str, Any]] = []
    for shard_index, requests in sorted(by_shard.items()):
        shard = shards[shard_index]
        reader = ShardInfosITarReader(shard_root, [shard])
        try:
            for order, offset in requests:
                try:
                    raw = reader[offset]
                    if raw is None:
                        raise ValueError("indexed tar reader returned None")
                    record = json.loads(raw["json"])
                    caption = record.get("gpt_caption")
                    cooked = cook_mm_chat_wds(raw)
                    sample = encoder.encode_sample(cooked)
                    bucket, batch_size = encoder.batch_group_criterion(sample)
                    if batch_size is None:
                        raise AssertionError("token-budget bucketing returned no batch size")
                    image_entry = sample["image"][0]
                    image_patches = (
                        int(image_entry[1].sum())
                        if len(image_entry) == 5
                        else int(image_entry[0].shape[0])
                    )
                    encoded_by_order[order] = sample
                    metadata_by_order[order] = {
                        "key": str(raw["__key__"]),
                        "shard": str(shard.name),
                        "offset": int(offset),
                        "caption_characters": len(caption) if isinstance(caption, str) else None,
                        "caption_tokens": int(
                            sample["labels"].ne(encoder.data_args.ignore_index).sum()
                        ),
                        "effective_tokens": effective_sample_length(sample, encoder.data_args),
                        "image_patches": image_patches,
                        "bucket": int(bucket),
                        "training_batch_size": int(batch_size),
                    }
                except Exception as exc:
                    skipped.append(
                        {
                            "shard": str(shard.name),
                            "offset": int(offset),
                            "error": f"{type(exc).__name__}: {exc}",
                        }
                    )
        finally:
            reader.close()

    orders = sorted(encoded_by_order)
    return [encoded_by_order[i] for i in orders], [metadata_by_order[i] for i in orders] + skipped


def make_complete_batches(
    samples: list[dict[str, Any]],
    metadata: list[dict[str, Any]],
    encoder: WDSBucketedChatTaskEncoder,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    grouped: dict[int, list[tuple[dict[str, Any], dict[str, Any]]]] = defaultdict(list)
    for sample, meta in zip(samples, metadata, strict=True):
        grouped[int(meta["bucket"])].append((sample, meta))

    batches: list[dict[str, Any]] = []
    bucket_summary: dict[str, Any] = {}
    for bucket in sorted(grouped):
        rows = grouped[bucket]
        batch_size = int(rows[0][1]["training_batch_size"])
        complete = len(rows) // batch_size
        used = complete * batch_size
        bucket_summary[str(bucket)] = {
            "selected_samples": len(rows),
            "training_batch_size": batch_size,
            "complete_batches": complete,
            "evaluated_samples": used,
            "discarded_tail_samples": len(rows) - used,
        }
        for start in range(0, used, batch_size):
            chunk = rows[start : start + batch_size]
            batches.append(
                {
                    "bucket": bucket,
                    "samples": [row[0] for row in chunk],
                    "metadata": [row[1] for row in chunk],
                    "batch": encoder.batch([row[0] for row in chunk]),
                }
            )
    # Preserve a deterministic, population-mixed order for prefix controls.
    random.Random(0).shuffle(batches)
    return batches, bucket_summary


def to_device(value: Any, device: torch.device) -> Any:
    if isinstance(value, torch.Tensor):
        return value.to(device)
    if isinstance(value, list):
        return [to_device(item, device) for item in value]
    if isinstance(value, tuple):
        return tuple(to_device(item, device) for item in value)
    if isinstance(value, dict):
        return {key: to_device(item, device) for key, item in value.items()}
    return value


def valid_shifted_tokens(labels: torch.Tensor, ignore_index: int) -> int:
    shifted = torch.nn.functional.pad(labels, (0, 1), value=ignore_index)[..., 1:]
    return int(shifted.ne(ignore_index).sum())


def summarize_losses(rows: list[dict[str, Any]]) -> dict[str, Any]:
    finite = [row for row in rows if math.isfinite(float(row["loss"]))]
    losses = [float(row["loss"]) for row in finite]
    tokens = [int(row["valid_tokens"]) for row in finite]
    by_bucket: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in finite:
        by_bucket[str(row["bucket"])].append(row)
    return {
        "batches": len(rows),
        "finite_batches": len(finite),
        "samples": sum(int(row["samples"]) for row in finite),
        "valid_caption_tokens": sum(tokens),
        "batch_mean_ce": sum(losses) / len(losses) if losses else None,
        "token_weighted_ce": (
            sum(loss * count for loss, count in zip(losses, tokens, strict=True)) / sum(tokens)
            if tokens
            else None
        ),
        "batch_min_ce": min(losses) if losses else None,
        "batch_max_ce": max(losses) if losses else None,
        "by_bucket": {
            bucket: {
                "batches": len(bucket_rows),
                "samples": sum(int(row["samples"]) for row in bucket_rows),
                "valid_caption_tokens": sum(int(row["valid_tokens"]) for row in bucket_rows),
                "batch_mean_ce": sum(float(row["loss"]) for row in bucket_rows) / len(bucket_rows),
            }
            for bucket, bucket_rows in sorted(by_bucket.items())
        },
    }


def run_batches(
    model: Any,
    batches: list[dict[str, Any]],
    ignore_index: int,
    *,
    label: str,
    bf16_autocast: bool = False,
    math_sdpa: bool = False,
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    rows = []
    attention_context = (
        (lambda: sdpa_kernel(SDPBackend.MATH)) if math_sdpa else contextlib.nullcontext
    )
    for index, spec in enumerate(batches, start=1):
        batch = to_device(spec["batch"], model.device)
        valid_tokens = valid_shifted_tokens(batch["labels"], ignore_index)
        autocast_context = (
            (lambda: torch.autocast("cuda", dtype=torch.bfloat16))
            if bf16_autocast
            else contextlib.nullcontext
        )
        with torch.inference_mode(), autocast_context(), attention_context():
            outputs = model(**batch, use_cache=False)
        loss = float(outputs.loss)
        row = {
            "index": index,
            "bucket": int(spec["bucket"]),
            "samples": int(batch["input_ids"].shape[0]),
            "padded_text_tokens": int(batch["input_ids"].numel()),
            "valid_tokens": valid_tokens,
            "loss": loss,
            "finite": math.isfinite(loss),
            "keys": [meta["key"] for meta in spec["metadata"]],
        }
        rows.append(row)
        print(
            f"{label} [{index:02d}/{len(batches):02d}] bucket={row['bucket']} "
            f"samples={row['samples']} targets={valid_tokens} loss={loss:.6f}",
            flush=True,
        )
        del batch, outputs
    return summarize_losses(rows), rows


def run_singletons(
    model: Any,
    batches: list[dict[str, Any]],
    encoder: WDSBucketedChatTaskEncoder,
    ignore_index: int,
    count: int,
    *,
    label: str,
    bf16_autocast: bool = False,
    math_sdpa: bool = False,
) -> dict[str, Any]:
    selected = [item for batch in batches for item in batch["samples"]][:count]
    rows = [
        {
            "bucket": encoder.batch_group_criterion(sample)[0],
            "samples": 1,
            "batch": encoder.batch([sample]),
            "metadata": [],
        }
        for sample in selected
    ]
    summary, details = run_batches(
        model,
        rows,
        ignore_index,
        label=label,
        bf16_autocast=bf16_autocast,
        math_sdpa=math_sdpa,
    )
    summary["sample_mean_ce"] = summary.pop("batch_mean_ce")
    summary["sample_min_ce"] = summary.pop("batch_min_ce")
    summary["sample_max_ce"] = summary.pop("batch_max_ce")
    summary["details"] = details
    return summary


def main() -> None:
    args = parse_args()
    if not torch.cuda.is_available():
        raise RuntimeError("caption loss replay requires a CUDA GPU")

    model, processor, model_info = load_model(
        str(args.checkpoint),
        bf16=not args.fresh_fp32,
    )
    conv_mode = resolve_conv_mode(model.config, pretrained=str(args.checkpoint))
    if conv_mode != "plain":
        raise ValueError(f"expected conversation_version='plain', got {conv_mode!r}")
    conversation_lib.default_conversation = conversation_lib.conv_templates[conv_mode]
    if int(getattr(model.config, "loss_chunk_size", 0) or 0) <= 0:
        raise ValueError("checkpoint does not carry the training chunked-CE configuration")
    data_args = _data_args_from_config(model.config)
    encoder = WDSBucketedChatTaskEncoder(
        processor,
        data_args,
        args.length_buckets,
        batch_token_budget=args.batch_token_budget,
    )

    samples, metadata = load_uniform_samples(args.wds_root, args.samples, args.seed, encoder)
    # load_uniform_samples appends skipped records after successful metadata;
    # failures are omitted from samples and therefore split out here.
    successful_metadata = [row for row in metadata if "key" in row]
    skipped = [row for row in metadata if "key" not in row]
    batches, bucket_selection = make_complete_batches(samples, successful_metadata, encoder)
    if not batches:
        raise RuntimeError("uniform sample produced no complete training-shaped batches")

    model.train()  # activates the exact training-only chunked CE path; dropout is 0.
    primary_precision = "fp32-math" if args.fresh_fp32 else "bf16-training-backend"
    torch.backends.cuda.matmul.allow_tf32 = not args.fresh_fp32
    primary_summary, primary_rows = run_batches(
        model,
        batches,
        data_args.ignore_index,
        label=primary_precision,
        bf16_autocast=not args.fresh_fp32,
        math_sdpa=args.fresh_fp32,
    )
    singleton_summary = run_singletons(
        model,
        batches,
        encoder,
        data_args.ignore_index,
        min(args.singleton_samples, sum(len(batch["samples"]) for batch in batches)),
        label=f"{primary_precision}-singleton",
        bf16_autocast=not args.fresh_fp32,
        math_sdpa=args.fresh_fp32,
    )

    fp32_summary = None
    fp32_rows: list[dict[str, Any]] = []
    if args.fp32_batches > 0 and not args.fresh_fp32:
        model.float()
        model.train()
        torch.backends.cuda.matmul.allow_tf32 = False
        fp32_summary, fp32_rows = run_batches(
            model,
            batches[: args.fp32_batches],
            data_args.ignore_index,
            label="fp32-math-control",
            bf16_autocast=False,
            math_sdpa=True,
        )

    result = {
        "checkpoint": str(args.checkpoint),
        "dataset": str(args.wds_root),
        "selection": {
            "kind": "uniform without replacement over all published training records",
            "seed": args.seed,
            "requested_samples": args.samples,
            "encoded_samples": len(samples),
            "skipped_samples": skipped,
            "bucket_selection": bucket_selection,
        },
        "training_contract": {
            "conversation_version": conv_mode,
            "length_buckets": args.length_buckets,
            "batch_token_budget": args.batch_token_budget,
            "loss_chunk_size": int(model.config.loss_chunk_size),
            "primary_precision": primary_precision,
            "attention_implementation": "sdpa_xmodal",
            "model_training_mode": True,
            "inference_mode_no_grad": True,
            "bf16_autocast": not args.fresh_fp32,
            "objective": "next-token caption CE; ignored image/padding labels excluded",
        },
        "trainer_baseline": trainer_loss_baseline(args.checkpoint),
        "primary_replay": {**primary_summary, "details": primary_rows},
        "primary_singletons": singleton_summary,
        "post_bf16_fp32_math_control": (
            {**fp32_summary, "details": fp32_rows} if fp32_summary is not None else None
        ),
        "model_info": model_info,
        "max_cuda_memory_gb": torch.cuda.max_memory_allocated() / 2**30,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2, ensure_ascii=False) + "\n")
    print(
        json.dumps(
            {
                key: result[key]
                for key in (
                    "trainer_baseline",
                    "primary_replay",
                    "primary_singletons",
                    "post_bf16_fp32_math_control",
                    "max_cuda_memory_gb",
                )
            },
            indent=2,
        ),
        flush=True,
    )
    print(f"results={args.output}", flush=True)


if __name__ == "__main__":
    main()
