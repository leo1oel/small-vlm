"""Compare teacher-forced caption logits with generation on one real example."""

from __future__ import annotations

import argparse
import contextlib
import json
from pathlib import Path
from typing import Any

import torch
import torch.nn.functional as F
from PIL import Image
from torch.nn.attention import SDPBackend, sdpa_kernel

from vlm.data.dataset import preprocess, tokenizer_multimodal_token
from vlm.inference.eval import (
    _data_args_from_config,
    load_model,
    prepare_media_inputs,
    resolve_conv_mode,
)
from vlm.utils import conversation as conversation_lib


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("--eval-set-dir", type=Path, required=True)
    parser.add_argument("--sample-index", type=int, default=0)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--max-new-tokens", type=int, default=48)
    parser.add_argument("--reference-max-tokens", type=int, default=128)
    parser.add_argument("--continuation-prefix-tokens", type=int, default=8)
    parser.add_argument("--fp32", action="store_true")
    parser.add_argument("--math-sdpa", action="store_true")
    return parser.parse_args()


def token_text(tokenizer: Any, token_id: int) -> str:
    return tokenizer.decode([token_id], skip_special_tokens=False)


def summarize_bin(nll: torch.Tensor, correct: torch.Tensor, start: int, stop: int) -> dict:
    stop = min(stop, nll.numel())
    if start >= stop:
        return {"count": 0, "nll": None, "top1_accuracy": None}
    return {
        "count": stop - start,
        "nll": float(nll[start:stop].mean()),
        "top1_accuracy": float(correct[start:stop].float().mean()),
    }


def main() -> None:
    args = parse_args()
    manifest = json.loads((args.eval_set_dir / "manifest.json").read_text())
    sample = manifest["samples"][args.sample_index]
    with Image.open(args.eval_set_dir / sample["image"]) as source:
        image = source.convert("RGB")

    model, processor, _ = load_model(
        str(args.checkpoint),
        bf16=torch.cuda.is_available() and not args.fp32,
        attn_implementation="sdpa_xmodal",
    )
    conv_mode = resolve_conv_mode(model.config, pretrained=str(args.checkpoint))
    if conv_mode != "plain":
        raise ValueError(f"expected plain caption checkpoint, got {conv_mode!r}")
    conversation_lib.default_conversation = conversation_lib.conv_templates[conv_mode]
    model.config.loss_chunk_size = 0
    tokenizer = processor.tokenizer
    data_args = _data_args_from_config(model.config)
    media = prepare_media_inputs(model, processor, [image], [], data_args)

    prefix_ids = tokenizer_multimodal_token(
        data_args.image_token, tokenizer, data_args=data_args, return_tensors="pt"
    ).unsqueeze(0)
    prefix_ids = prefix_ids.to(model.device)
    prefix_mask = torch.ones_like(prefix_ids)
    reference = sample["reference"]
    sources = [
        [
            {"from": "human", "value": data_args.image_token},
            {"from": "gpt", "value": reference},
        ]
    ]
    encoded = preprocess(sources, tokenizer, data_args, has_image=True)
    reference_stop = 1 + args.reference_max_tokens
    input_ids = encoded["input_ids"][0][:reference_stop].unsqueeze(0).to(model.device)
    labels = encoded["labels"][0][:reference_stop].unsqueeze(0).to(model.device)
    attention_context = (
        (lambda: sdpa_kernel(SDPBackend.MATH))
        if args.math_sdpa
        else contextlib.nullcontext
    )
    with torch.inference_mode(), attention_context():
        prefix_outputs = model(
            input_ids=prefix_ids,
            attention_mask=prefix_mask,
            use_cache=False,
            **media,
        )
        prefix_first_id = int(prefix_outputs.logits[0, -1].argmax())
        # Run the training-shaped teacher-forced sequence before generation so
        # this parity check cannot be confounded by any state retained by HF's
        # cache machinery.
        teacher_outputs = model(
            input_ids=input_ids,
            attention_mask=torch.ones_like(input_ids),
            labels=labels,
            use_cache=False,
            **media,
        )
        generated_ids = model.generate(
            prefix_ids,
            attention_mask=prefix_mask,
            do_sample=False,
            max_new_tokens=args.max_new_tokens,
            use_cache=True,
            pad_token_id=tokenizer.pad_token_id,
            **media,
        )[0]
        no_cache_ids = prefix_ids
        no_cache_generated: list[int] = []
        no_cache_finite_fractions: list[float] = []
        for _ in range(min(16, args.max_new_tokens)):
            outputs = model(
                input_ids=no_cache_ids,
                attention_mask=torch.ones_like(no_cache_ids),
                use_cache=False,
                **media,
            )
            no_cache_finite_fractions.append(
                float(torch.isfinite(outputs.logits[0, -1]).float().mean())
            )
            next_id = int(outputs.logits[0, -1].argmax())
            no_cache_generated.append(next_id)
            no_cache_ids = torch.cat(
                (no_cache_ids, no_cache_ids.new_tensor([[next_id]])), dim=1
            )

    patch_count = int(media["images"][0].shape[0])
    expanded_labels = torch.cat(
        (
            labels.new_full((1, patch_count), data_args.ignore_index),
            labels[:, 1:],
        ),
        dim=1,
    )
    shifted_labels = expanded_labels[:, 1:]
    shifted_logits = teacher_outputs.logits[:, :-1]
    valid = shifted_labels.ne(data_args.ignore_index)
    targets = shifted_labels[valid]
    logits = shifted_logits[valid]
    nll = F.cross_entropy(logits.float(), targets, reduction="none")
    predictions = logits.argmax(dim=-1)
    correct = predictions.eq(targets)

    first_reference_id = int(targets[0])
    first_logits = logits[0].float()
    # Under causal text attention, the last image row is the state that predicts
    # the first caption token.  Supplying later reference tokens must not change
    # it, so this is the strongest direct train/prefill parity check: compare the
    # complete logits, not merely their argmax.
    teacher_prefix_logits = teacher_outputs.logits[0, patch_count - 1].float()
    direct_prefix_logits = prefix_outputs.logits[0, -1].float()
    prefix_logit_abs_diff = (teacher_prefix_logits - direct_prefix_logits).abs()

    continuation_count = min(args.continuation_prefix_tokens, int(targets.numel()))
    continuation_input = torch.cat(
        (prefix_ids, targets[:continuation_count].unsqueeze(0)), dim=1
    )
    with torch.inference_mode(), attention_context():
        continuation_ids = model.generate(
            continuation_input,
            attention_mask=torch.ones_like(continuation_input),
            do_sample=False,
            max_new_tokens=args.max_new_tokens,
            use_cache=True,
            pad_token_id=tokenizer.pad_token_id,
            **media,
        )[0]
    first_probability = float(first_logits.softmax(dim=-1)[first_reference_id])
    first_rank = int((first_logits > first_logits[first_reference_id]).sum()) + 1
    generated_first_id = int(generated_ids[0]) if generated_ids.numel() else -1
    cached_prefix = generated_ids[: len(no_cache_generated)].tolist()
    first_cache_divergence = next(
        (
            index
            for index, (cached, uncached) in enumerate(
                zip(cached_prefix, no_cache_generated, strict=True)
            )
            if cached != uncached
        ),
        None,
    )
    top1_teacher_forced = tokenizer.decode(predictions, skip_special_tokens=True)
    result = {
        "checkpoint": str(args.checkpoint),
        "sample_key": sample["key"],
        "patch_count": patch_count,
        "reference_tokens": int(targets.numel()),
        "reported_model_loss": float(teacher_outputs.loss),
        "recomputed_mean_nll": float(nll.mean()),
        "teacher_forced_top1_accuracy": float(correct.float().mean()),
        "position_bins": {
            "first_1": summarize_bin(nll, correct, 0, 1),
            "first_8": summarize_bin(nll, correct, 0, 8),
            "tokens_8_32": summarize_bin(nll, correct, 8, 32),
            "tokens_32_128": summarize_bin(nll, correct, 32, 128),
            "tokens_128_plus": summarize_bin(nll, correct, 128, nll.numel()),
        },
        "first_token": {
            "reference_id": first_reference_id,
            "reference_text": token_text(tokenizer, first_reference_id),
            "reference_probability": first_probability,
            "reference_rank": first_rank,
            "direct_prefill_argmax_id": prefix_first_id,
            "direct_prefill_argmax_text": token_text(tokenizer, prefix_first_id),
            "generate_id": generated_first_id,
            "generate_text": token_text(tokenizer, generated_first_id),
            "prefill_matches_generate": prefix_first_id == generated_first_id,
        },
        "training_inference_prefix_parity": {
            "direct_prefix_finite_fraction": float(
                torch.isfinite(direct_prefix_logits).float().mean()
            ),
            "teacher_prefix_finite_fraction": float(
                torch.isfinite(teacher_prefix_logits).float().mean()
            ),
            "max_abs_logit_difference": float(prefix_logit_abs_diff.max()),
            "mean_abs_logit_difference": float(prefix_logit_abs_diff.mean()),
            "exact_equal": bool(torch.equal(teacher_prefix_logits, direct_prefix_logits)),
        },
        "cache_parity": {
            "tokens_compared": len(no_cache_generated),
            "exact_match": cached_prefix == no_cache_generated,
            "first_divergence_zero_based": first_cache_divergence,
            "cached_decode": tokenizer.decode(cached_prefix, skip_special_tokens=True),
            "no_cache_decode": tokenizer.decode(no_cache_generated, skip_special_tokens=True),
            "no_cache_step_finite_fractions": no_cache_finite_fractions,
        },
        "ground_truth_prefix_continuation": {
            "prefix_tokens": continuation_count,
            "prefix": tokenizer.decode(targets[:continuation_count], skip_special_tokens=True),
            "generated": tokenizer.decode(continuation_ids, skip_special_tokens=True),
        },
        "generated": tokenizer.decode(generated_ids, skip_special_tokens=True),
        "teacher_forced_top1_decode": top1_teacher_forced[:1000],
        "reference_prefix": reference[:1000],
        "max_cuda_memory_gb": torch.cuda.max_memory_allocated() / 2**30,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2, ensure_ascii=False) + "\n")
    print(json.dumps(result, indent=2, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
