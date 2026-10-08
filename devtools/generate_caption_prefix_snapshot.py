"""Generate a fixed student-prefix snapshot from the real caption train stream.

This is the offline (snapshot) half of a minimal DAgger experiment. Every rank
reads its normal disjoint Energon shard, runs greedy caption generation with the
integrated student, and writes the exact generated token IDs keyed by the
original caption target plus preprocessed image. Training can then replace only
the caption token suffix through ``dataset.caption_token_override_path``.
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
from typing import Any

import torch
import torch.distributed as dist
from omegaconf import OmegaConf, open_dict
from transformers import set_seed

from vlm.data.data_arguments import get_data_args
from vlm.data.energon_dataset import build_energon_train_loader, caption_target_key
from vlm.data.energon_wds import WDSChatTaskEncoder
from vlm.inference.eval import load_model
from vlm.utils import conversation as conversation_lib


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--training-config", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--max-samples", type=int, default=2400)
    parser.add_argument("--max-new-tokens", type=int, default=32)
    parser.add_argument("--num-workers", type=int, default=4)
    return parser.parse_args()


def move_media_to_device(batch: dict[str, Any], device: torch.device) -> dict[str, Any]:
    media = {}
    for key in (
        "images",
        "image_sizes",
        "image_position_ids",
        "pixel_attention_mask",
        "spatial_shapes",
        "audios",
    ):
        if key not in batch:
            continue
        value = batch[key]
        if isinstance(value, list):
            media[key] = [item.to(device) if isinstance(item, torch.Tensor) else item for item in value]
        elif isinstance(value, torch.Tensor):
            media[key] = value.to(device)
        else:
            media[key] = value
    return media


def trim_generated_tokens(
    token_ids: torch.Tensor,
    tokenizer: Any,
    eos_token_ids: set[int],
) -> list[int]:
    """Keep one exact generated prefix through its first newline/EOS."""
    kept: list[int] = []
    for raw_token_id in token_ids.tolist():
        token_id = int(raw_token_id)
        if token_id < 0:
            raise ValueError(f"generation emitted invalid multimodal token ID {token_id}")
        kept.append(token_id)
        if token_id in eos_token_ids:
            break
        if "\n" in tokenizer.decode(kept, skip_special_tokens=False):
            break
    if not kept:
        raise ValueError("generation emitted no tokens")
    return kept


def per_rank_quota(total: int, rank: int, world_size: int) -> int:
    return max(0, (total + world_size - 1 - rank) // world_size)


class SnapshotWDSChatTaskEncoder(WDSChatTaskEncoder):
    """Expose sample IDs only to this offline generator, never to model.forward."""

    def batch(self, samples: list[dict]) -> dict:
        batch = super().batch(samples)
        batch["snapshot_sample_ids"] = [str(sample["id"]) for sample in samples]
        return batch


def main() -> None:
    args = parse_args()
    if args.max_samples < 1 or args.max_new_tokens < 1:
        raise ValueError("max-samples and max-new-tokens must be positive")
    dist.init_process_group("nccl")
    rank = dist.get_rank()
    world_size = dist.get_world_size()
    local_rank = int(os.environ["LOCAL_RANK"])
    torch.cuda.set_device(local_rank)
    device = torch.device("cuda", local_rank)

    cfg = OmegaConf.load(args.training_config)
    with open_dict(cfg.dataset):
        cfg.dataset.num_workers = args.num_workers
        # Snapshot generation must read the original GPT targets, even if the
        # supplied config came from a later snapshot-training run.
        cfg.dataset.caption_token_override_path = None
        cfg.dataset.caption_token_override_required = False
        # A deterministic raw-sample prefix avoids depending on model-load RNG
        # consumption. The paired training config uses the same ordered stream.
        cfg.dataset.shuffle_buffer_size = 1
    if str(cfg.trainer.version) != "plain":
        raise ValueError("caption prefix snapshots require trainer.version=plain")
    # Match the training entrypoint's RNG state before model/data construction.
    set_seed(int(cfg.trainer.seed))
    conversation_lib.default_conversation = conversation_lib.conv_templates["plain"]

    model, processor, _ = load_model(
        str(args.checkpoint),
        bf16=True,
        attn_implementation=str(cfg.trainer.attn_implementation),
        device=device,
    )
    model.config.loss_chunk_size = 0
    data_args = get_data_args(cfg.dataset, cfg.model)
    if not cfg.dataset.wds_path:
        raise ValueError("snapshot generator currently requires WDS caption data")
    # Do not bucket here: generated 32-token captions change effective lengths,
    # so a bucketed generator could leave early raw samples buffered while the
    # paired training loader consumes them. Fixed batches cover a literal prefix
    # of every rank's raw stream instead.
    task_encoder = SnapshotWDSChatTaskEncoder(processor, data_args)
    loader = build_energon_train_loader(
        cfg.dataset,
        processor,
        data_args,
        batch_size=8,
        task_encoder=task_encoder,
    )

    tokenizer = processor.tokenizer
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token_id = tokenizer.eos_token_id
    raw_eos = model.generation_config.eos_token_id
    eos_token_ids = {
        int(token_id) for token_id in (raw_eos if isinstance(raw_eos, list | tuple) else [raw_eos]) if token_id is not None
    }
    quota = per_rank_quota(args.max_samples, rank, world_size)
    rank_path = args.output.with_name(f"{args.output.stem}.rank{rank}{args.output.suffix}")
    rank_path.parent.mkdir(parents=True, exist_ok=True)
    written = 0

    with rank_path.open("w", encoding="utf-8") as handle, torch.inference_mode():
        for batch in loader:
            if written >= quota:
                break
            labels = batch["labels"]
            input_ids = batch["input_ids"]
            attention_mask = batch["attention_mask"]
            sample_ids = batch.pop("snapshot_sample_ids")
            batch_size = int(input_ids.shape[0])
            images = batch.get("images", [])
            if len(images) != batch_size:
                raise ValueError(
                    "snapshot generation currently requires exactly one image per caption: "
                    f"got {len(images)} images for {batch_size} rows"
                )
            prompts = []
            target_keys = []
            references = []
            for row in range(batch_size):
                supervised = labels[row].ne(data_args.ignore_index).nonzero(as_tuple=True)[0]
                if supervised.numel() == 0:
                    raise ValueError("caption batch row has no supervised tokens")
                first = int(supervised[0])
                valid = attention_mask[row].nonzero(as_tuple=True)[0]
                if valid.numel() == 0 or int(valid[0]) >= first:
                    raise ValueError("caption batch row has no valid prompt tokens")
                # The Qwen tokenizer uses left padding. Strip it before
                # generation so every row carries exactly [image, read-token]
                # rather than a variable number of leading pad embeddings.
                prompts.append(input_ids[row, int(valid[0]) : first])
                target_keys.append(
                    caption_target_key(
                        labels[row], data_args.ignore_index, [images[row]]
                    )
                )
                references.append(
                    tokenizer.decode(
                        labels[row][labels[row].ne(data_args.ignore_index)].tolist(),
                        skip_special_tokens=True,
                    ).strip()
                )
            prompt_lengths = {int(prompt.shape[0]) for prompt in prompts}
            if len(prompt_lengths) != 1:
                raise ValueError(f"plain caption prompts unexpectedly differ in length: {prompt_lengths}")
            prompt_batch = torch.stack(prompts).to(device)
            media = move_media_to_device(batch, device)
            generated = model.generate(
                prompt_batch,
                attention_mask=torch.ones_like(prompt_batch),
                pad_token_id=tokenizer.pad_token_id,
                do_sample=False,
                max_new_tokens=args.max_new_tokens,
                use_cache=True,
                stop_strings=["\n"],
                tokenizer=tokenizer,
                **media,
            )
            if generated.ndim != 2 or generated.shape[0] != batch_size:
                raise RuntimeError(f"generation returned unexpected shape {tuple(generated.shape)}")
            for row in range(min(batch_size, quota - written)):
                tokens = trim_generated_tokens(generated[row].cpu(), tokenizer, eos_token_ids)
                record = {
                    "sample_id": sample_ids[row],
                    "target_key": target_keys[row],
                    "token_ids": tokens,
                    "student_caption": tokenizer.decode(tokens, skip_special_tokens=True)
                    .split("\n")[0]
                    .strip(),
                    "reference": references[row],
                }
                handle.write(json.dumps(record, ensure_ascii=False) + "\n")
                written += 1
            handle.flush()
            if written % 100 < batch_size:
                print(f"rank={rank} generated={written}/{quota}", flush=True)

    print(f"rank={rank} complete generated={written} path={rank_path}", flush=True)
    dist.barrier()
    if rank == 0:
        merged: dict[str, dict[str, Any]] = {}
        for source_rank in range(world_size):
            source = args.output.with_name(
                f"{args.output.stem}.rank{source_rank}{args.output.suffix}"
            )
            for line in source.read_text(encoding="utf-8").splitlines():
                row = json.loads(line)
                previous = merged.get(row["target_key"])
                if previous is not None and previous["token_ids"] != row["token_ids"]:
                    raise ValueError(f"conflicting generated prefixes for {row['target_key']}")
                merged[row["target_key"]] = row
        with args.output.open("w", encoding="utf-8") as handle:
            for key in sorted(merged):
                handle.write(json.dumps(merged[key], ensure_ascii=False) + "\n")
        print(f"merged={len(merged)} path={args.output}", flush=True)
    dist.barrier()
    dist.destroy_process_group()


if __name__ == "__main__":
    main()
