"""Audit strict-native caption training, full-forward, and cached generation parity."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import torch
from PIL import Image

from vlm.data.dataset import preprocess_plain, tokenizer_multimodal_token
from vlm.inference.eval import (
    _data_args_from_config,
    build_prompt,
    load_model,
    prepare_media_inputs,
    resolve_conv_mode,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("--image", type=Path, required=True)
    parser.add_argument("--caption", required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--max-new-tokens", type=int, default=4)
    return parser.parse_args()


def tensor_metrics(left: torch.Tensor, right: torch.Tensor) -> dict[str, Any]:
    left = left.detach().float().reshape(-1)
    right = right.detach().float().reshape(-1)
    difference = left - right
    cosine = torch.nn.functional.cosine_similarity(left, right, dim=0)
    return {
        "max_abs": float(difference.abs().max().item()),
        "mean_abs": float(difference.abs().mean().item()),
        "cosine": float(cosine.item()),
        "argmax_equal": int(left.argmax().item()) == int(right.argmax().item()),
    }


def media_to_device(media: dict[str, Any], device: torch.device) -> dict[str, Any]:
    result: dict[str, Any] = {}
    for key, value in media.items():
        if isinstance(value, torch.Tensor):
            result[key] = value.to(device)
        elif isinstance(value, list):
            result[key] = [
                item.to(device) if isinstance(item, torch.Tensor) else item for item in value
            ]
        else:
            result[key] = value
    return result


def full_forward_logits(
    model: Any,
    prompt_ids: torch.Tensor,
    prefix: torch.Tensor,
    media: dict[str, Any],
) -> torch.Tensor:
    input_ids = torch.cat((prompt_ids, prefix), dim=1)
    outputs = model(
        input_ids=input_ids,
        attention_mask=torch.ones_like(input_ids),
        use_cache=False,
        return_dict=True,
        **media,
    )
    if outputs.logits is None:
        raise RuntimeError("eval full forward unexpectedly returned no logits")
    return outputs.logits[:, -1]


def shifted_alignment_audit(
    model: Any,
    input_ids: torch.Tensor,
    labels: torch.Tensor,
    media: dict[str, Any],
) -> dict[str, Any]:
    images = media.get("images")
    image_position_ids = media.get("image_position_ids")
    if getattr(model.model, "vision_model", None) is None:
        image_features = model.encode_raw_patches(images, image_position_ids)
    else:
        image_features, _ = model.encode_images(
            images,
            media.get("pixel_attention_mask"),
            media.get("spatial_shapes"),
        )
    (
        _,
        _,
        _,
        _,
        inputs_embeds,
        spliced_labels,
        image_block_ids,
        _,
        _,
    ) = model.prepare_inputs_labels_for_multimodal(
        input_ids,
        None,
        torch.ones_like(input_ids),
        None,
        labels,
        image_features,
        None,
        with_image_block_ids=True,
    )
    if inputs_embeds is None or spliced_labels is None or image_block_ids is None:
        raise RuntimeError("multimodal splice returned incomplete tensors")
    ignore_index = int(model.config.ignore_index)
    shifted_targets = torch.nn.functional.pad(spliced_labels, (0, 1), value=ignore_index)[..., 1:]
    valid = shifted_targets[0].ne(ignore_index).nonzero(as_tuple=True)[0]
    if valid.numel() == 0:
        raise RuntimeError("caption splice produced no supervised next-token target")
    first_hidden = int(valid[0].item())
    first_target = int(shifted_targets[0, first_hidden].item())
    image_rows = image_block_ids[0].ge(0)
    return {
        "unspliced_length": int(input_ids.shape[1]),
        "spliced_length": int(inputs_embeds.shape[1]),
        "image_rows": int(image_rows.sum().item()),
        "coordinate_rows": int(sum(item.shape[0] for item in image_position_ids)),
        "first_supervised_hidden_index": first_hidden,
        "first_supervised_hidden_is_image": bool(image_rows[first_hidden].item()),
        "first_target_id": first_target,
    }


def main() -> None:
    args = parse_args()
    model, processor, model_info = load_model(str(args.checkpoint), bf16=True)
    if getattr(model.model, "vision_model", None) is not None:
        raise ValueError("this audit is intentionally strict-native only")
    tokenizer = processor.tokenizer
    data_args = _data_args_from_config(model.config)
    conv_mode = resolve_conv_mode(model.config, pretrained=str(args.checkpoint))
    if conv_mode != "plain":
        raise ValueError(f"native caption parity audit requires plain mode, got {conv_mode!r}")

    with Image.open(args.image) as source:
        image = source.convert("RGB")
    media = media_to_device(
        prepare_media_inputs(model, processor, [image], [], data_args), model.device
    )
    prompt = build_prompt(conv_mode, "<image>", data_args)
    prompt_ids = (
        tokenizer_multimodal_token(prompt, tokenizer, data_args, return_tensors="pt")
        .unsqueeze(0)
        .to(model.device)
    )

    # Exact training preprocessing, including label masking and terminal EOS.
    sources = [[{"from": "human", "value": "<image>"}, {"from": "gpt", "value": args.caption}]]
    training = preprocess_plain(sources, tokenizer, data_args)
    training_ids = training["input_ids"][0].unsqueeze(0).to(model.device)
    training_labels = training["labels"][0].unsqueeze(0).to(model.device)
    alignment = shifted_alignment_audit(model, training_ids, training_labels, media)
    alignment["first_target"] = tokenizer.decode([alignment["first_target_id"]])
    alignment["expected_first_hidden_is_image"] = not bool(data_args.plain_caption_read_token)
    alignment["pass"] = (
        alignment["image_rows"] == alignment["coordinate_rows"]
        and alignment["first_supervised_hidden_is_image"]
        == alignment["expected_first_hidden_is_image"]
    )

    model.eval()
    with torch.inference_mode():
        generated = model.generate(
            prompt_ids,
            attention_mask=torch.ones_like(prompt_ids),
            do_sample=False,
            max_new_tokens=args.max_new_tokens,
            return_dict_in_generate=True,
            output_scores=True,
            pad_token_id=tokenizer.pad_token_id,
            **media,
        )
        score_count = len(generated.scores)
        generated_ids = generated.sequences[:, -score_count:]
        generation_steps = []
        for step, cached_score in enumerate(generated.scores):
            recomputed = full_forward_logits(model, prompt_ids, generated_ids[:, :step], media)
            metrics = tensor_metrics(cached_score, recomputed)
            metrics.update(
                {
                    "step": step,
                    "generated_id": int(generated_ids[0, step].item()),
                    "generated_token": tokenizer.decode([generated_ids[0, step]]),
                }
            )
            generation_steps.append(metrics)

        # Compare the actual training-only chunked CE path with the ordinary HF
        # full-logit loss on exactly the same spliced example.
        model.eval()
        full_eval = model(
            input_ids=training_ids,
            attention_mask=torch.ones_like(training_ids),
            labels=training_labels,
            use_cache=False,
            return_dict=True,
            **media,
        )
        original_chunk_size = int(getattr(model.config, "loss_chunk_size", 0) or 0)
        original_continue_weight = float(
            getattr(model.config, "vision_distill_continue_weight", 0.0) or 0.0
        )
        # Inference loading intentionally does not attach the frozen training-only
        # teacher. This audit isolates caption CE, so disable continued distillation
        # rather than constructing a different model graph solely for the check.
        model.config.vision_distill_continue_weight = 0.0
        model.train()
        model.config.loss_chunk_size = max(original_chunk_size, 64)
        chunked_train = model(
            input_ids=training_ids,
            attention_mask=torch.ones_like(training_ids),
            labels=training_labels,
            use_cache=False,
            return_dict=True,
            **media,
        )
        model.config.loss_chunk_size = 0
        full_train = model(
            input_ids=training_ids,
            attention_mask=torch.ones_like(training_ids),
            labels=training_labels,
            use_cache=False,
            return_dict=True,
            **media,
        )
        model.config.loss_chunk_size = original_chunk_size
        model.config.vision_distill_continue_weight = original_continue_weight
        model.eval()

        # A one-token generation has no cached decode call to overwrite the
        # prefill routing mask. This catches stale module state in generate's
        # finally block rather than relying on a later forward to hide it.
        model.generate(
            prompt_ids,
            attention_mask=torch.ones_like(prompt_ids),
            do_sample=False,
            max_new_tokens=1,
            pad_token_id=tokenizer.pad_token_id,
            **media,
        )
        routed = list(getattr(model.model, "_visual_routed_modules", []) or [])
        stale_masks = sum(getattr(module, "_visual_mask", None) is not None for module in routed)
        stale_sources = sum(
            getattr(module, "_visual_source", None) is not None for module in routed
        )
        model._set_visual_mask(None)
        model._set_visual_source(None)

    loss_audit = {
        "eval_full": float(full_eval.loss.item()),
        "train_full": float(full_train.loss.item()),
        "train_chunked": float(chunked_train.loss.item()),
        "eval_vs_train_full_abs": abs(float(full_eval.loss.item() - full_train.loss.item())),
        "full_vs_chunked_abs": abs(float(full_train.loss.item() - chunked_train.loss.item())),
        "disabled_training_only_continue_weight": original_continue_weight,
    }
    loss_audit["pass"] = (
        loss_audit["eval_vs_train_full_abs"] < 1e-4 and loss_audit["full_vs_chunked_abs"] < 1e-4
    )
    generation_pass = all(row["cosine"] > 0.999 and row["argmax_equal"] for row in generation_steps)
    cleanup = {
        "routed_modules": len(routed),
        "stale_masks_after_one_token_generate": stale_masks,
        "stale_sources_after_one_token_generate": stale_sources,
        "pass": stale_masks == 0 and stale_sources == 0,
    }
    vocab = {
        "tokenizer": len(tokenizer),
        "input_embeddings": int(model.get_input_embeddings().num_embeddings),
        "lm_head": int(model.lm_head.out_features),
        "config": int(model.config.vocab_size),
    }
    # Qwen pads its LM vocabulary above the tokenizer's reachable token count.
    # This is valid as long as every tokenizer ID is representable and all three
    # model-side dimensions agree.
    vocab["pass"] = (
        vocab["tokenizer"] <= vocab["input_embeddings"]
        and len({vocab["input_embeddings"], vocab["lm_head"], vocab["config"]}) == 1
    )
    payload = {
        "checkpoint": str(args.checkpoint.resolve()),
        "model_info": model_info,
        "image": str(args.image.resolve()),
        "caption": args.caption,
        "vocabulary": vocab,
        "splice_and_shift": alignment,
        "cached_generation_vs_full_recompute": {
            "generated": tokenizer.decode(generated_ids[0], skip_special_tokens=False),
            "steps": generation_steps,
            "pass": generation_pass,
        },
        "training_loss": loss_audit,
        "generation_cleanup": cleanup,
    }
    payload["pass"] = all(
        (
            vocab["pass"],
            alignment["pass"],
            generation_pass,
            loss_audit["pass"],
            cleanup["pass"],
        )
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n")
    print(json.dumps(payload, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
