"""Frozen COCO Karpathy image-text retrieval probe for Stage-1 representations.

This is a controlled representation diagnostic, not an official SigLIP2
zero-shot benchmark.  The SigLIP2 text tower and both visual backbones stay
frozen.  Identically initialized pooling heads are trained separately over the
teacher dense tokens and student projected tokens.
"""

from __future__ import annotations

import argparse
import copy
import hashlib
import io
import json
import math
import os
import tarfile
import time
from pathlib import Path

import torch

EXPECTED_SPLIT_SIZES = {"train": 113_287, "val": 5_000, "test": 5_000}


def coco_wds_index(root: Path, split: str, expected_size: int | None = None):
    """Index image byte ranges and captions without extracting WebDataset shards."""
    shards = sorted((root / split).glob(f"{split}-*.tar"))
    if not shards:
        raise FileNotFoundError(f"no {split} WebDataset shards under {root}")
    rows = []
    for shard in shards:
        pending = {}
        with tarfile.open(shard) as archive:
            for member in archive:
                if not member.isfile():
                    continue
                key, suffix = member.name.rsplit(".", 1)
                if suffix.lower() in {"jpg", "jpeg", "png", "webp"}:
                    pending.setdefault(key, {})["image"] = (
                        shard,
                        member.offset_data,
                        member.size,
                    )
                elif suffix.lower() == "json":
                    handle = archive.extractfile(member)
                    if handle is None:
                        raise ValueError(f"cannot read {member.name} in {shard}")
                    metadata = json.load(handle)
                    pending.setdefault(key, {})["metadata"] = metadata
        for key in sorted(pending):
            item = pending[key]
            if set(item) != {"image", "metadata"}:
                raise ValueError(f"incomplete sample {key} in {shard}")
            captions = item["metadata"].get("captions")
            if not isinstance(captions, list) or len(captions) < 5:
                raise ValueError(f"sample {key} must contain at least five captions")
            rows.append(
                (
                    *item["image"],
                    tuple(str(value).strip() for value in captions[:5]),
                    int(item["metadata"]["cocoid"]),
                )
            )
    if expected_size is not None and len(rows) != expected_size:
        raise ValueError(f"expected {expected_size} {split} images, found {len(rows)}")
    return rows


class CocoTarDataset(torch.utils.data.Dataset):
    def __init__(self, rows):
        self.rows = rows
        self.epoch = 0
        self._handles = {}

    def __len__(self):
        return len(self.rows)

    def set_epoch(self, epoch: int):
        self.epoch = epoch

    def __getitem__(self, index):
        from PIL import Image

        shard, offset, size, captions, cocoid = self.rows[index]
        handle = self._handles.get(shard)
        if handle is None:
            handle = shard.open("rb")
            self._handles[shard] = handle
        handle.seek(offset)
        image = Image.open(io.BytesIO(handle.read(size))).convert("RGB")
        caption = captions[(index + self.epoch) % len(captions)]
        return image, caption, captions, cocoid, index


def collate_coco(batch):
    images, captions, all_captions, cocoids, indices = zip(*batch, strict=True)
    return (
        list(images),
        list(captions),
        list(all_captions),
        torch.tensor(cocoids),
        torch.tensor(indices),
    )


class RetrievalHead(torch.nn.Module):
    """A low-capacity masked pooler followed by one visual-to-text linear map."""

    def __init__(
        self,
        dimension: int,
        pooling: str,
        seed: int,
        query_init=None,
        output_dimension: int | None = None,
    ):
        super().__init__()
        if pooling not in {"mean", "attentive"}:
            raise ValueError(f"unknown pooling: {pooling}")
        self.pooling = pooling
        if pooling == "attentive":
            with torch.random.fork_rng():
                torch.manual_seed(seed)
                self.query = torch.nn.Parameter(torch.empty(dimension).normal_(std=0.02))
            if query_init is not None:
                self.query.data.copy_(query_init.reshape(-1).float())
        output_dimension = dimension if output_dimension is None else output_dimension
        with torch.random.fork_rng():
            torch.manual_seed(seed)
            self.projection = torch.nn.Linear(dimension, output_dimension, bias=False)
        if dimension == output_dimension:
            torch.nn.init.eye_(self.projection.weight)
        self.log_temperature = torch.nn.Parameter(torch.tensor(math.log(1 / 0.07)))

    def forward(self, tokens, valid_mask):
        import torch.nn.functional as F

        tokens = tokens.float()
        valid_mask = valid_mask.bool()
        if self.pooling == "mean":
            pooled = (tokens * valid_mask[..., None]).sum(1) / valid_mask.sum(1, keepdim=True)
        else:
            scores = torch.einsum("bnd,d->bn", tokens, self.query) / math.sqrt(tokens.shape[-1])
            scores = scores.masked_fill(~valid_mask, torch.finfo(scores.dtype).min)
            pooled = torch.einsum("bn,bnd->bd", scores.softmax(-1), tokens)
        return F.normalize(self.projection(pooled), dim=-1)

    @property
    def temperature(self):
        return self.log_temperature.exp().clamp(max=100)


class PairedRetrievalHeads(torch.nn.Module):
    def __init__(
        self,
        dimension: int,
        seed: int,
        query_init=None,
        poolings=("mean", "attentive"),
        representations=("teacher_dense", "student_projected"),
        representation_dims=None,
    ):
        super().__init__()
        self.heads = torch.nn.ModuleDict()
        representation_dims = representation_dims or {
            representation: dimension for representation in representations
        }
        for pooling in poolings:
            template = None
            for representation in representations:
                prefix = "teacher" if representation == "teacher_dense" else "student"
                input_dimension = int(representation_dims[representation])
                candidate = RetrievalHead(
                    input_dimension,
                    pooling,
                    seed,
                    query_init if input_dimension == dimension else None,
                    output_dimension=dimension,
                )
                if template is None:
                    template = candidate
                elif input_dimension == dimension:
                    candidate = copy.deepcopy(template)
                self.heads[f"{prefix}_{pooling}"] = candidate

    def forward(self, teacher_tokens, student_tokens, valid_mask):
        return {
            name: head(
                teacher_tokens if name.startswith("teacher_") else student_tokens, valid_mask
            )
            for name, head in self.heads.items()
        }


def symmetric_contrastive_loss(local_images, local_text, temperature):
    """Symmetric InfoNCE with autograd-capable cross-rank negatives."""
    import torch.distributed as dist
    import torch.distributed.nn.functional as dist_nn
    import torch.nn.functional as F

    if dist.is_initialized():
        all_images = torch.cat(dist_nn.all_gather(local_images), dim=0)
        all_text = torch.cat(dist_nn.all_gather(local_text), dim=0)
        rank = dist.get_rank()
    else:
        all_images, all_text, rank = local_images, local_text, 0
    targets = rank * local_images.shape[0] + torch.arange(
        local_images.shape[0], device=local_images.device
    )
    image_logits = temperature * local_images @ all_text.T
    text_logits = temperature * local_text @ all_images.T
    return (F.cross_entropy(image_logits, targets) + F.cross_entropy(text_logits, targets)) / 2


def retrieval_metrics(image_embeddings, text_embeddings, caption_image_indices, chunk_size=256):
    """Exact COCO 5-caption bidirectional retrieval metrics in bounded memory."""
    image_embeddings = torch.nn.functional.normalize(image_embeddings.float(), dim=-1)
    text_embeddings = torch.nn.functional.normalize(text_embeddings.float(), dim=-1)
    caption_image_indices = caption_image_indices.long()
    i2t_ranks = []
    for start in range(0, len(image_embeddings), chunk_size):
        scores = image_embeddings[start : start + chunk_size] @ text_embeddings.T
        image_ids = torch.arange(start, start + len(scores))[:, None]
        positives = caption_image_indices[None, :] == image_ids
        best_positive = scores.masked_fill(~positives, -torch.inf).max(1).values
        i2t_ranks.append((scores > best_positive[:, None]).sum(1) + 1)
    t2i_ranks = []
    for start in range(0, len(text_embeddings), chunk_size):
        scores = text_embeddings[start : start + chunk_size] @ image_embeddings.T
        targets = caption_image_indices[start : start + len(scores)]
        positive = scores.gather(1, targets[:, None]).squeeze(1)
        t2i_ranks.append((scores > positive[:, None]).sum(1) + 1)

    def summarize(ranks):
        ranks = torch.cat(ranks).float()
        return {
            "r1": float((ranks <= 1).float().mean()),
            "r5": float((ranks <= 5).float().mean()),
            "r10": float((ranks <= 10).float().mean()),
            "median_rank": float(ranks.median()),
            "mean_rank": float(ranks.mean()),
        }

    return {"image_to_text": summarize(i2t_ranks), "text_to_image": summarize(t2i_ranks)}


def _distributed():
    import torch.distributed as dist

    if "RANK" not in os.environ:
        return 0, 1, torch.device("cuda:0")
    dist.init_process_group("nccl")
    rank, world = dist.get_rank(), dist.get_world_size()
    device = torch.device("cuda", int(os.environ["LOCAL_RANK"]))
    torch.cuda.set_device(device)
    return rank, world, device


def _atomic_save(path: Path, payload, torch_format=False):
    temporary = path.with_suffix(path.suffix + ".tmp")
    if torch_format:
        torch.save(payload, temporary)
    else:
        temporary.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n")
    temporary.replace(path)


def _sha256_file(path: Path):
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(8 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def load_backbones(checkpoint: Path, manifest: dict, device, *, direct_native_vlm=False):
    from safetensors.torch import load_file
    from transformers import AutoConfig, Siglip2Model

    from vlm.models.vision_distill_student import (
        VisionDistillStudent,
        load_vision_distill_checkpoint,
        stage1_objective_kwargs,
    )

    teacher = (
        Siglip2Model.from_pretrained(
            manifest["teacher_name"],
            revision=manifest.get("teacher_revision"),
            torch_dtype=torch.bfloat16,
        )
        .to(device)
        .eval()
    )
    if direct_native_vlm:
        from attention_bridge_common import load_direct_native_vlm

        student, prompt_ids = load_direct_native_vlm(str(checkpoint), device)
        teacher.requires_grad_(False)
        return teacher, student, prompt_ids
    config = AutoConfig.from_pretrained(
        manifest["source"], revision=manifest.get("source_revision")
    )
    config._attn_implementation = manifest["attention"]
    layerwise = manifest.get("layerwise_distillation") or {}
    standardization = manifest.get("teacher_feature_standardization") or {}
    visual_lora = manifest.get("visual_lora") or {}
    student = (
        VisionDistillStudent(
            config,
            teacher_dim=manifest["teacher_dim"],
            num_source_layers=manifest["num_source_layers"],
            arm=manifest.get("arm", "A"),
            visual_attention_initialization=manifest.get(
                "visual_attention_initialization", "copy"
            ),
            visual_attention_train_norms=bool(
                manifest.get("visual_attention_train_norms", False)
            ),
            visual_attention_shared_text_q=bool(
                manifest.get("visual_attention_shared_text_q", False)
            ),
            visual_attention_shared_text_k=bool(
                manifest.get("visual_attention_shared_text_k", False)
            ),
            visual_attention_shared_text_o=bool(
                manifest.get("visual_attention_shared_text_o", False)
            ),
            shared_down_projection=bool(
                manifest.get("visual_expert_shared_down_projection", False)
            ),
            write_before_read=bool(manifest.get("visual_expert_write_before_read", False)),
            message_only=bool(manifest.get("visual_expert_message_only", False)),
            layerwise_weight=float(layerwise.get("weight", 0.0)),
            layerwise_alignment=str(layerwise.get("alignment", "fixed")),
            teacher_stats_mode=standardization.get("mode", "none"),
            teacher_stats_momentum=standardization.get("momentum", 0.99),
            teacher_stats_eps=standardization.get("eps", 1e-6),
            lora_rank=int(visual_lora.get("rank", 64)),
            lora_alpha=int(visual_lora.get("alpha", 8)),
            lora_use_rslora=bool(visual_lora.get("use_rslora", True)),
            lora_targets=visual_lora.get("targets"),
            **stage1_objective_kwargs(manifest),
        )
        .to(device)
        .eval()
    )
    load_vision_distill_checkpoint(student, load_file(checkpoint / "model.safetensors"))
    for model in (teacher, student):
        model.requires_grad_(False)
    return teacher, student, None


def encode_batch(
    teacher,
    student,
    shared,
    include_teacher=True,
    include_canonical=True,
    representation="student_projected",
    direct_prompt_ids=None,
):
    from vlm.models.vision_distill_student import encode_stage1_features

    valid = shared["pixel_attention_mask"]
    teacher_output = None
    if include_teacher:
        teacher_output = teacher.vision_model(
            pixel_values=shared["teacher_patches"],
            pixel_attention_mask=valid,
            spatial_shapes=shared["spatial_shapes"],
        )
    if direct_prompt_ids is not None:
        from attention_bridge_common import direct_native_vlm_image_rows

        native, valid = direct_native_vlm_image_rows(student, direct_prompt_ids, shared)
        projected = None
    else:
        native, projected = encode_stage1_features(
            student, shared["pixel_patches"], shared["mrope_coords"], valid
        )
    student_tokens = native if representation == "native_hidden" else projected
    canonical = {}
    if include_canonical:
        if teacher_output is None:
            raise ValueError("canonical metrics require teacher_dense")
        canonical = {
            "teacher_canonical": torch.nn.functional.normalize(
                teacher_output.pooler_output.float(), dim=-1
            ),
            "student_canonical_head": torch.nn.functional.normalize(
                teacher.vision_model.head(projected, valid).float(), dim=-1
            ),
        }
    teacher_tokens = teacher_output.last_hidden_state if teacher_output is not None else None
    return teacher_tokens, student_tokens, valid, canonical


def encode_text(teacher, tokenizer, captions, device):
    tokens = tokenizer(
        captions,
        padding="max_length",
        truncation=True,
        max_length=teacher.config.text_config.max_position_embeddings,
        return_tensors="pt",
    )
    tokens = {key: value.to(device) for key, value in tokens.items()}
    return torch.nn.functional.normalize(teacher.text_model(**tokens).pooler_output.float(), dim=-1)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("--dataset-root", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--epochs", type=int, default=5)
    parser.add_argument("--batch-size", type=int, default=128, help="per-rank batch")
    parser.add_argument("--eval-batch-size", type=int, default=128)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--weight-decay", type=float, default=0.01)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument(
        "--poolings", nargs="+", choices=("mean", "attentive"), default=("mean", "attentive")
    )
    parser.add_argument(
        "--representations",
        nargs="+",
        choices=("teacher_dense", "student_projected", "native_hidden"),
        default=("teacher_dense", "student_projected"),
    )
    parser.add_argument("--canonical", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--max-train-samples", type=int)
    parser.add_argument("--max-test-samples", type=int)
    parser.add_argument("--results-name", default="results.json")
    parser.add_argument("--state-name", default="retrieval_state.pt")
    args = parser.parse_args()

    import torch.distributed as dist
    from torch.nn.parallel import DistributedDataParallel
    from torch.utils.data import DataLoader, DistributedSampler
    from transformers import AutoTokenizer

    from vlm.models.image_processing_raw import prepare_siglip2_naflex_batch

    if not torch.cuda.is_available():
        raise RuntimeError("retrieval probing requires CUDA")
    rank, world, device = _distributed()
    torch.manual_seed(args.seed + rank)
    manifest_path = args.checkpoint / "vision_distill_config.json"
    weights_path = args.checkpoint / "model.safetensors"
    direct_native_vlm = False
    vlm_config = None
    if not manifest_path.is_file() and (args.checkpoint / "config.json").is_file():
        vlm_config = json.loads((args.checkpoint / "config.json").read_text())
        direct_native_vlm = bool(vlm_config.get("visual_distill")) and bool(
            vlm_config.get("native_image_rope")
        )
    if (not direct_native_vlm and not manifest_path.is_file()) or not weights_path.is_file():
        raise FileNotFoundError(f"incomplete Stage-1 checkpoint: {args.checkpoint}")
    manifest = (
        {
            "teacher_kind": vlm_config["visual_distill_teacher_kind"],
            "teacher_name": vlm_config["visual_distill_teacher_name"],
            "teacher_revision": vlm_config.get("visual_distill_teacher_revision"),
            "teacher_dim": int(vlm_config["visual_distill_teacher_dim"]),
            "max_num_patches": 256,
        }
        if direct_native_vlm
        else json.loads(manifest_path.read_text())
    )
    if manifest.get("teacher_kind") != "siglip2" or int(manifest.get("max_num_patches", 0)) != 256:
        raise ValueError("probe requires the pinned SigLIP2 NaFlex max256 Stage-1 contract")
    if args.canonical and set(args.representations) != {"teacher_dense", "student_projected"}:
        raise ValueError("canonical metrics require both teacher_dense and student_projected")
    student_representations = set(args.representations) - {"teacher_dense"}
    if len(student_representations) > 1:
        raise ValueError("probe at most one student representation per run")
    student_representation = next(iter(student_representations), "student_projected")
    if direct_native_vlm and student_representation != "native_hidden":
        raise ValueError("a direct native VLM supports only native_hidden")

    train_rows = coco_wds_index(
        args.dataset_root,
        "train",
        None if args.max_train_samples else EXPECTED_SPLIT_SIZES["train"],
    )
    test_rows = coco_wds_index(
        args.dataset_root, "test", None if args.max_test_samples else EXPECTED_SPLIT_SIZES["test"]
    )
    if args.max_train_samples:
        train_rows = train_rows[: args.max_train_samples]
    if args.max_test_samples:
        test_rows = test_rows[: args.max_test_samples]
    train_dataset, test_dataset = CocoTarDataset(train_rows), CocoTarDataset(test_rows)
    train_sampler = DistributedSampler(
        train_dataset, world, rank, shuffle=True, seed=args.seed, drop_last=True
    )
    test_sampler = DistributedSampler(test_dataset, world, rank, shuffle=False, drop_last=False)
    loader_options = {"num_workers": args.workers, "pin_memory": True, "collate_fn": collate_coco}
    train_loader = DataLoader(
        train_dataset, args.batch_size, sampler=train_sampler, drop_last=True, **loader_options
    )
    test_loader = DataLoader(
        test_dataset, args.eval_batch_size, sampler=test_sampler, drop_last=False, **loader_options
    )

    teacher, student, direct_prompt_ids = load_backbones(
        args.checkpoint, manifest, device, direct_native_vlm=direct_native_vlm
    )
    tokenizer = AutoTokenizer.from_pretrained(
        manifest["teacher_name"], revision=manifest.get("teacher_revision")
    )
    query_init = teacher.vision_model.head.probe.detach().float().squeeze(0)
    raw_heads = PairedRetrievalHeads(
        int(manifest["teacher_dim"]),
        args.seed,
        query_init,
        tuple(args.poolings),
        tuple(args.representations),
        representation_dims={
            "teacher_dense": int(manifest["teacher_dim"]),
            "student_projected": int(manifest["teacher_dim"]),
            "native_hidden": int(student.config.hidden_size),
        },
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

    weights_sha256 = _sha256_file(weights_path) if rank == 0 else None
    pooler_protocol = {
        "mean": "padding-masked mean then bias-free 1152x1152 linear map",
        "attentive": "single learned query softmax over all valid patches then the same linear map",
    }
    pooler_protocol = {name: pooler_protocol[name] for name in args.poolings}
    if args.canonical:
        pooler_protocol["canonical"] = (
            "frozen pretrained SigLIP2 multihead attention pooling head; no probe fitting"
        )
    protocol = {
        "name": "coco_karpathy_frozen_siglip2_text_anchor_retrieval_probe",
        "provenance": "custom controlled frozen representation probe; not an official zero-shot leaderboard",
        "dataset": str(args.dataset_root.resolve()),
        "split": "Karpathy train for probe fitting; Karpathy test for retrieval",
        "train_images": len(train_dataset),
        "test_images": len(test_dataset),
        "captions_per_image": 5,
        "caption_policy": "first five Karpathy captions (the WDS has 328 train and 10 test images with extras)",
        "checkpoint": str(args.checkpoint.resolve()),
        "weights_sha256": weights_sha256,
        "checkpoint_kind": "direct_native_vlm" if direct_native_vlm else "stage1_distill",
        "teacher": manifest["teacher_name"],
        "teacher_revision": manifest.get("teacher_revision"),
        "text_anchor": "frozen SigLIP2 text pooler output, explicit L2 normalization",
        "visual_representations": args.representations,
        "poolers": pooler_protocol,
        "loss": "symmetric InfoNCE with cross-rank in-batch negatives",
        "epochs": args.epochs,
        "per_rank_batch": args.batch_size,
        "global_batch": args.batch_size * world,
        "optimizer": "AdamW over pooling heads only",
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
            raise ValueError("existing retrieval state has an incompatible protocol")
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
        for images, captions, _, _, _ in train_loader:
            shared = prepare_siglip2_naflex_batch(images, int(manifest["max_num_patches"]))
            shared = {key: value.to(device, non_blocking=True) for key, value in shared.items()}
            with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
                teacher_tokens, student_tokens, valid, _ = encode_batch(
                    teacher,
                    student,
                    shared,
                    include_teacher="teacher_dense" in args.representations,
                    include_canonical=False,
                    representation=student_representation,
                    direct_prompt_ids=direct_prompt_ids,
                )
                text_embeddings = encode_text(teacher, tokenizer, captions, device)
            outputs = heads(teacher_tokens, student_tokens, valid)
            losses = {
                name: symmetric_contrastive_loss(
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
            _atomic_save(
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
                f"retrieval_probe epoch {epoch + 1}/{args.epochs} complete "
                f"losses={{{', '.join(f'{k}: {v / len(train_loader):.4f}' for k, v in epoch_losses.items())}}} "
                f"elapsed={time.monotonic() - started:.1f}s",
                flush=True,
            )
        if world > 1:
            dist.barrier()

    raw_heads.eval()
    canonical_names = ("teacher_canonical", "student_canonical_head") if args.canonical else ()
    local_embeddings = {name: [] for name in (*raw_heads.heads.keys(), *canonical_names)}
    local_indices = []
    with torch.inference_mode():
        for images, _, _, _, indices in test_loader:
            shared = prepare_siglip2_naflex_batch(images, int(manifest["max_num_patches"]))
            shared = {key: value.to(device, non_blocking=True) for key, value in shared.items()}
            with torch.autocast("cuda", dtype=torch.bfloat16):
                teacher_tokens, student_tokens, valid, canonical = encode_batch(
                    teacher,
                    student,
                    shared,
                    include_teacher="teacher_dense" in args.representations,
                    include_canonical=args.canonical,
                    representation=student_representation,
                    direct_prompt_ids=direct_prompt_ids,
                )
            outputs = raw_heads(teacher_tokens, student_tokens, valid)
            for name, values in {**outputs, **canonical}.items():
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
        order = gathered_indices.argsort()
        gathered_embeddings = {
            name: values[order].cpu() for name, values in gathered_embeddings.items()
        }
        all_captions = [caption for row in test_rows for caption in row[3]]
        caption_image_indices = torch.arange(len(test_rows)).repeat_interleave(5)
        text_batches = []
        with torch.inference_mode(), torch.autocast("cuda", dtype=torch.bfloat16):
            for start in range(0, len(all_captions), args.eval_batch_size):
                text_batches.append(
                    encode_text(
                        teacher,
                        tokenizer,
                        all_captions[start : start + args.eval_batch_size],
                        device,
                    ).cpu()
                )
        text_embeddings = torch.cat(text_batches)
        metrics = {
            name: retrieval_metrics(values, text_embeddings, caption_image_indices)
            for name, values in gathered_embeddings.items()
        }
        _atomic_save(
            args.output_dir / args.results_name,
            {"protocol": protocol, "metrics": metrics},
        )
        print(json.dumps(metrics, indent=2, sort_keys=True), flush=True)
    if world > 1:
        dist.barrier()
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
