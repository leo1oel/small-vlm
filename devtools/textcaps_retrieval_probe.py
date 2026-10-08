"""Frozen text-aware retrieval probe on the official TextCaps train/val splits.

TextCaps captions require reading scene text.  Its public test captions are
hidden, so this controlled representation diagnostic fits on train and reports
retrieval on validation.  It is not the official TextCaps captioning metric.
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import time
from pathlib import Path

import torch

_COMMON_SPEC = importlib.util.spec_from_file_location(
    "coco_retrieval_common", Path(__file__).with_name("coco_karpathy_retrieval_probe.py")
)
assert _COMMON_SPEC and _COMMON_SPEC.loader
common = importlib.util.module_from_spec(_COMMON_SPEC)
_COMMON_SPEC.loader.exec_module(common)

EXPECTED_SPLIT_SIZES = {"train": 21_953, "val": 3_166}
DATASET_REPO = "lmms-lab-encoder/TextCaps"
DATASET_REVISION = "e9e223338832318a6161d04648871c18a024ce85"


class TextCapsParquetDataset(torch.utils.data.Dataset):
    """In-memory Arrow columns shared with forked workers, without image extraction."""

    def __init__(self, root: Path, split: str, expected_size: int | None = None):
        import pyarrow as pa
        import pyarrow.parquet as pq

        paths = sorted((root / "data").glob(f"{split}-*.parquet"))
        if not paths:
            raise FileNotFoundError(f"no TextCaps {split} parquet shards under {root}")
        self.table = pa.concat_tables(
            [
                pq.read_table(
                    path,
                    columns=["image", "image_id", "caption_str", "set_name"],
                    memory_map=True,
                )
                for path in paths
            ]
        )
        if expected_size is not None and len(self.table) != expected_size:
            raise ValueError(
                f"expected {expected_size} TextCaps {split} images, found {len(self.table)}"
            )
        if set(self.table["set_name"].to_pylist()) != {split}:
            raise ValueError(f"TextCaps {split} shards contain another split")
        self.captions = []
        for index, captions in enumerate(self.table["caption_str"].to_pylist()):
            if not isinstance(captions, list) or len(captions) != 5:
                raise ValueError(f"TextCaps {split} row {index} must have five public captions")
            if any(
                not isinstance(caption, str) or not caption.strip() or caption == "None"
                for caption in captions
            ):
                raise ValueError(f"TextCaps {split} row {index} has a missing caption")
            self.captions.append(tuple(caption.strip() for caption in captions))
        image_ids = self.table["image_id"].to_pylist()
        if len(set(image_ids)) != len(image_ids):
            raise ValueError(f"TextCaps {split} must contain one row per unique image")
        self.epoch = 0

    def __len__(self):
        return len(self.table)

    def set_epoch(self, epoch: int):
        self.epoch = epoch

    def __getitem__(self, index):
        import io

        from PIL import Image

        encoded = self.table["image"][index].as_py()
        if not encoded or not encoded.get("bytes"):
            raise ValueError(f"TextCaps row {index} has no embedded image")
        image = Image.open(io.BytesIO(encoded["bytes"])).convert("RGB")
        captions = self.captions[index]
        return image, captions[(index + self.epoch) % 5], captions, index


def collate_textcaps(batch):
    images, captions, all_captions, indices = zip(*batch, strict=True)
    return list(images), list(captions), list(all_captions), torch.tensor(indices)


def deduplicate_distributed_rows(indices, embeddings, expected_size: int):
    """Remove DistributedSampler's padded validation rows after gathering."""
    order = indices.argsort(stable=True)
    indices = indices[order]
    embeddings = {name: values[order] for name, values in embeddings.items()}
    keep = torch.ones(len(indices), dtype=torch.bool, device=indices.device)
    keep[1:] = indices[1:] != indices[:-1]
    indices = indices[keep]
    embeddings = {name: values[keep] for name, values in embeddings.items()}
    if len(indices) != expected_size or not torch.equal(
        indices.cpu(), torch.arange(expected_size, dtype=indices.dtype)
    ):
        raise ValueError("distributed TextCaps validation gather is incomplete")
    return embeddings


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("--dataset-root", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--epochs", type=int, default=5)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--eval-batch-size", type=int, default=128)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--weight-decay", type=float, default=0.01)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--results-name", default="results.json")
    parser.add_argument("--state-name", default="retrieval_state.pt")
    args = parser.parse_args()

    import torch.distributed as dist
    from torch.nn.parallel import DistributedDataParallel
    from torch.utils.data import DataLoader, DistributedSampler
    from transformers import AutoTokenizer

    from vlm.models.image_processing_raw import prepare_siglip2_naflex_batch

    if not torch.cuda.is_available():
        raise RuntimeError("TextCaps retrieval probing requires CUDA")
    rank, world, device = common._distributed()
    torch.manual_seed(args.seed + rank)
    manifest_path = args.checkpoint / "vision_distill_config.json"
    weights_path = args.checkpoint / "model.safetensors"
    if not manifest_path.is_file() or not weights_path.is_file():
        raise FileNotFoundError(f"incomplete Stage-1 checkpoint: {args.checkpoint}")
    manifest = json.loads(manifest_path.read_text())
    if manifest.get("teacher_kind") != "siglip2" or int(manifest.get("max_num_patches", 0)) != 256:
        raise ValueError("probe requires the pinned SigLIP2 NaFlex max256 Stage-1 contract")

    train_dataset = TextCapsParquetDataset(
        args.dataset_root, "train", EXPECTED_SPLIT_SIZES["train"]
    )
    validation_dataset = TextCapsParquetDataset(
        args.dataset_root, "val", EXPECTED_SPLIT_SIZES["val"]
    )
    train_sampler = DistributedSampler(
        train_dataset, world, rank, shuffle=True, seed=args.seed, drop_last=True
    )
    validation_sampler = DistributedSampler(
        validation_dataset, world, rank, shuffle=False, drop_last=False
    )
    loader_options = {
        "num_workers": args.workers,
        "pin_memory": True,
        # Workers must be respawned after set_epoch so each epoch selects the
        # next one of the five references deterministically.
        "persistent_workers": False,
        "collate_fn": collate_textcaps,
    }
    train_loader = DataLoader(
        train_dataset, args.batch_size, sampler=train_sampler, drop_last=True, **loader_options
    )
    validation_loader = DataLoader(
        validation_dataset,
        args.eval_batch_size,
        sampler=validation_sampler,
        drop_last=False,
        **loader_options,
    )

    teacher, student = common.load_backbones(args.checkpoint, manifest, device)
    tokenizer = AutoTokenizer.from_pretrained(
        manifest["teacher_name"], revision=manifest.get("teacher_revision")
    )
    query_init = teacher.vision_model.head.probe.detach().float().squeeze(0)
    raw_heads = common.PairedRetrievalHeads(
        int(manifest["teacher_dim"]),
        args.seed,
        query_init,
        poolings=("attentive",),
        representations=("teacher_dense", "student_projected"),
    ).to(device)
    heads = (
        DistributedDataParallel(raw_heads, device_ids=[device.index]) if world > 1 else raw_heads
    )
    optimizer = torch.optim.AdamW(
        raw_heads.parameters(), lr=args.lr, weight_decay=args.weight_decay
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, args.epochs * len(train_loader)
    )
    protocol = {
        "name": "textcaps_frozen_siglip2_text_anchor_attentive_retrieval_probe",
        "provenance": (
            "custom frozen representation diagnostic on official public TextCaps splits; "
            "not the official TextCaps captioning metric"
        ),
        "dataset": str(args.dataset_root.resolve()),
        "dataset_repo": DATASET_REPO,
        "dataset_revision": DATASET_REVISION,
        "license": "CC BY 4.0 per the official TextCaps dataset card",
        "split": "official train for probe fitting; official validation for retrieval",
        "hidden_test_policy": "not used because official test reference captions are hidden",
        "train_images": len(train_dataset),
        "validation_images": len(validation_dataset),
        "captions_per_image": 5,
        "checkpoint": str(args.checkpoint.resolve()),
        "weights_sha256": common._sha256_file(weights_path) if rank == 0 else None,
        "teacher": manifest["teacher_name"],
        "teacher_revision": manifest.get("teacher_revision"),
        "text_anchor": "frozen SigLIP2 text pooler output, explicit L2 normalization",
        "visual_representations": ["teacher_dense", "student_projected"],
        "pooler": "single learned query over all valid patches then bias-free 1152x1152 linear map",
        "loss": "symmetric InfoNCE with cross-rank in-batch negatives",
        "epochs": args.epochs,
        "per_rank_batch": args.batch_size,
        "global_batch": args.batch_size * world,
        "optimizer": "AdamW over attentive heads only",
        "lr": args.lr,
        "weight_decay": args.weight_decay,
        "schedule": "cosine_to_zero",
        "seed": args.seed,
        "max_num_patches": 256,
        "backbones": "frozen BF16",
        "probe_heads": "FP32",
        "caption_sampling": "caption (image_index + epoch) mod 5",
        "metrics": "exact image-to-text and text-to-image R@1/5/10, median and mean rank",
    }
    args.output_dir.mkdir(parents=True, exist_ok=True)
    state_path = args.output_dir / args.state_name
    start_epoch = 0
    if state_path.exists():
        state = torch.load(state_path, map_location="cpu", weights_only=False)
        if state["protocol"] != protocol:
            raise ValueError("existing TextCaps retrieval state has an incompatible protocol")
        raw_heads.load_state_dict(state["heads"])
        optimizer.load_state_dict(state["optimizer"])
        scheduler.load_state_dict(state["scheduler"])
        start_epoch = int(state["epoch"])

    for epoch in range(start_epoch, args.epochs):
        started = time.monotonic()
        train_dataset.set_epoch(epoch)
        train_sampler.set_epoch(epoch)
        heads.train()
        epoch_losses = {name: 0.0 for name in raw_heads.heads}
        for images, captions, _, _ in train_loader:
            shared = prepare_siglip2_naflex_batch(images, int(manifest["max_num_patches"]))
            shared = {key: value.to(device, non_blocking=True) for key, value in shared.items()}
            with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
                teacher_tokens, student_tokens, valid, _ = common.encode_batch(
                    teacher, student, shared, include_teacher=True, include_canonical=False
                )
                text_embeddings = common.encode_text(teacher, tokenizer, captions, device)
            outputs = heads(teacher_tokens, student_tokens, valid)
            losses = {
                name: common.symmetric_contrastive_loss(
                    output, text_embeddings, raw_heads.heads[name].temperature
                )
                for name, output in outputs.items()
            }
            loss = sum(losses.values())
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
            scheduler.step()
            for name, value in losses.items():
                epoch_losses[name] += float(value.detach())
        if rank == 0:
            common._atomic_save(
                state_path,
                {
                    "protocol": protocol,
                    "epoch": epoch + 1,
                    "heads": raw_heads.state_dict(),
                    "optimizer": optimizer.state_dict(),
                    "scheduler": scheduler.state_dict(),
                    "mean_losses": {
                        name: value / len(train_loader) for name, value in epoch_losses.items()
                    },
                },
                torch_format=True,
            )
            print(
                f"textcaps_retrieval epoch {epoch + 1}/{args.epochs} complete "
                f"losses={{{', '.join(f'{k}: {v / len(train_loader):.4f}' for k, v in epoch_losses.items())}}} "
                f"elapsed={time.monotonic() - started:.1f}s",
                flush=True,
            )
        if world > 1:
            dist.barrier()

    raw_heads.eval()
    local_embeddings = {name: [] for name in raw_heads.heads}
    local_indices = []
    with torch.inference_mode():
        for images, _, _, indices in validation_loader:
            shared = prepare_siglip2_naflex_batch(images, int(manifest["max_num_patches"]))
            shared = {key: value.to(device, non_blocking=True) for key, value in shared.items()}
            with torch.autocast("cuda", dtype=torch.bfloat16):
                teacher_tokens, student_tokens, valid, _ = common.encode_batch(
                    teacher, student, shared, include_teacher=True, include_canonical=False
                )
            outputs = raw_heads(teacher_tokens, student_tokens, valid)
            for name, values in outputs.items():
                local_embeddings[name].append(values.detach())
            local_indices.append(indices.to(device))
    local_indices = torch.cat(local_indices)
    local_embeddings = {name: torch.cat(values) for name, values in local_embeddings.items()}

    def gather_rank0(values):
        if world == 1:
            return values
        received = [torch.empty_like(values) for _ in range(world)] if rank == 0 else None
        dist.gather(values, received, dst=0)
        return torch.cat(received) if received is not None else None

    gathered_indices = gather_rank0(local_indices)
    gathered_embeddings = {name: gather_rank0(values) for name, values in local_embeddings.items()}
    if rank == 0:
        gathered_embeddings = deduplicate_distributed_rows(
            gathered_indices, gathered_embeddings, len(validation_dataset)
        )
        all_captions = [caption for captions in validation_dataset.captions for caption in captions]
        caption_image_indices = torch.arange(len(validation_dataset)).repeat_interleave(5)
        text_batches = []
        with torch.inference_mode(), torch.autocast("cuda", dtype=torch.bfloat16):
            for start in range(0, len(all_captions), args.eval_batch_size):
                text_batches.append(
                    common.encode_text(
                        teacher,
                        tokenizer,
                        all_captions[start : start + args.eval_batch_size],
                        device,
                    ).cpu()
                )
        text_embeddings = torch.cat(text_batches)
        metrics = {
            name: common.retrieval_metrics(values.cpu(), text_embeddings, caption_image_indices)
            for name, values in gathered_embeddings.items()
        }
        common._atomic_save(
            args.output_dir / args.results_name, {"protocol": protocol, "metrics": metrics}
        )
        print(json.dumps(metrics, indent=2, sort_keys=True), flush=True)
    if world > 1:
        dist.barrier()
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
