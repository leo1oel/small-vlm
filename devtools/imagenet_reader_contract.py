"""Same-label native/external reading experiment; classification, not caption evaluation."""

import argparse
import contextlib
import hashlib
import json
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from attention_bridge_common import prepare_backbone_batch
from caption_gradient_geometry import run_backbone
from hydra import compose, initialize_config_dir
from imagenet_vision_distill_probe import (
    AttentionPoolingClassifier,
    build_transform,
    imagenet_layout,
)
from omegaconf import OmegaConf
from PIL import Image
from safetensors import safe_open
from torch import nn
from transformers import Trainer, TrainingArguments, set_seed
from transformers.modeling_outputs import SequenceClassifierOutput

from vlm.config import register_configs
from vlm.models.image_processing_raw import prepare_siglip2_naflex_batch
from vlm.vlm import load_model

REPO = Path(__file__).resolve().parents[1]
SOURCE = Path(
    "/gpfs/scrubbed/jiawei/vision-distill-stage1/campaign-siglip2-naflex-imagenet-10ep-arm-e-attn-copy/checkpoint-12520"
)


def image_seed(seed, index):
    return (seed * 1_000_003 + index) % (2**63 - 1)


class Samples:
    def __init__(self, rows, seed, training, condition="correct"):
        self.rows, self.seed = rows, seed
        self.condition = condition
        self.image_rows = rows
        if condition == "donor":
            if len({label for _, label in rows}) < 2:
                raise ValueError("donor evaluation needs at least two classes")
            rng = np.random.default_rng(991)
            self.image_rows = []
            for _, label in rows:
                donor = rows[int(rng.integers(len(rows)))]
                while donor[1] == label:
                    donor = rows[int(rng.integers(len(rows)))]
                self.image_rows.append(donor)
        elif condition not in {"correct", "gray"}:
            raise ValueError(condition)
        self.transform = build_transform(training)

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, index):
        _, label = self.rows[index]
        path, _ = self.image_rows[index]
        # One deterministic augmented view per train image, reused across epochs.
        # Independent of arm, workers, rank, prefetch and resume position.
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(image_seed(self.seed, index))
            with Image.open(path) as image:
                pixels = self.transform(image.convert("RGB"))
        if self.condition == "gray":
            pixels = torch.full_like(pixels, 128 / 255)
        return dict(pixels=pixels, labels=label)


def collate(rows):
    pixels = torch.stack([r["pixels"] for r in rows]).mul(255).round().to(torch.uint8)
    batch = prepare_siglip2_naflex_batch(pixels, max_num_patches=256)
    batch.pop("mrope_coords")
    batch["labels"] = torch.tensor([r["labels"] for r in rows])
    return batch


class ClassReader(nn.Module):
    def __init__(self, backbone, arm, query_id, seed):
        super().__init__()
        self.backbone, self.arm, self.query_id = backbone, arm, query_id
        dim = backbone.config.hidden_size
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(seed)
            self.classifier = nn.Linear(dim, 1000, bias=False)
            nn.init.normal_(self.classifier.weight, std=0.02)
            if arm == "probe":
                self.pool = AttentionPoolingClassifier(dim, 1000, max(1, dim // 64))
                self.pool.classifier = self.classifier
        for name, parameter in backbone.named_parameters():
            parameter.requires_grad_(arm != "probe" and "continued_distill" not in name)
        # The vocabulary head is unused; its tied embedding (if any) is also fixed.
        backbone.lm_head.requires_grad_(False)

    def train(self, mode=True):
        super().train(mode)
        if self.arm == "probe":
            self.backbone.eval()
        return self

    def forward(
        self,
        pixel_patches,
        teacher_patches,
        pixel_attention_mask,
        spatial_shapes,
        image_position_ids,
        labels=None,
    ):
        mask = pixel_attention_mask.bool()
        if self.arm == "external":
            media = dict(
                images=teacher_patches.to(next(self.backbone.parameters()).dtype),
                pixel_attention_mask=mask,
                spatial_shapes=spatial_shapes,
            )
        else:
            media = dict(
                images=[x[m] for x, m in zip(pixel_patches, mask, strict=True)],
                image_position_ids=[x[m] for x, m in zip(image_position_ids, mask, strict=True)],
            )
        ids = torch.tensor([-200, self.query_id], device=pixel_patches.device)[None].expand(
            len(mask), -1
        )
        context = torch.no_grad() if self.arm == "probe" else contextlib.nullcontext()
        with context:
            batch = prepare_backbone_batch(self.backbone, ids, torch.ones_like(ids), None, media)
            states = run_backbone(self.backbone, batch)
        with torch.autocast(device_type=states.device.type, enabled=False):
            if self.arm == "probe":
                counts = batch.image_mask.sum(-1)
                assert torch.equal(counts, counts[:1].expand_as(counts))
                features = states[batch.image_mask].reshape(len(mask), int(counts[0]), -1)
                logits = self.pool(features.float())
            else:
                # Explicit text query follows all image rows; never classify an image row.
                assert not batch.image_mask[:, -1].any() and batch.attention_mask[:, -1].all()
                logits = self.classifier(states[:, -1].float())
        loss = F.cross_entropy(logits, labels) if labels is not None else None
        return SequenceClassifierOutput(loss=loss, logits=logits)


def build(arm, seed):
    register_configs()
    config = (
        "exp-qwen3-arm-e-encoder-recap-caption"
        if arm == "external"
        else "exp-native-qwen3-siglip2-naflex-arm-e-attn-copy-continued-distill-caption-full"
    )
    overrides = [
        "trainer.from_pretrained=null",
        "trainer.resume_from_checkpoint=null",
        # FP32 parameters/Adam states; TrainingArguments enables BF16 autocast.
        "trainer.bf16=false",
        "trainer.gradient_checkpointing=false",
        "model.vision_distill_transplant.continue_distillation=false",
    ]
    if arm == "conditional":
        overrides += ["model.source_routed_attention.mode=conditional_image_reader"]
    with initialize_config_dir(config_dir=str(REPO / "src/vlm/config"), version_base=None):
        cfg = compose(config_name=config, overrides=overrides)
    set_seed(seed)
    backbone, processor = load_model(cfg.model, cfg.trainer)
    backbone.config.cross_modal_mask_mode = "none" if arm == "external" else "image_encoder"
    backbone.config.cross_modal_mask_window = [1, 28]
    backbone.config.cross_modal_text_fusion_start_layer = 1
    assert not getattr(backbone.config, "vision_distill_continue", False)
    assert not hasattr(backbone, "_continued_distill_teacher")
    query = processor.tokenizer.encode("\n", add_special_tokens=False)
    assert query == [198]
    model = ClassReader(backbone, arm, query[0], seed)
    assert all(p.dtype == torch.float32 for p in model.parameters())
    return model, cfg


def metrics(prediction):
    ids, labels = prediction.predictions, prediction.label_ids
    return dict(
        top1=float(np.mean(ids[:, 0] == labels)),
        top5=float(np.mean((ids == labels[:, None]).any(1))),
    )


def audit_source(model):
    """Verify actual initial writer tensors, not just a checkpoint path in YAML."""
    state = model.backbone.state_dict()
    count = 0
    digest = hashlib.sha256()
    with safe_open(SOURCE / "model.safetensors", framework="pt", device="cpu") as source:
        for name in source.keys():
            if not name.startswith(("model.layers.", "patch_projection.")):
                continue
            if model.arm == "external":
                destination = "model.vision_model.student." + name
            else:
                destination = name.replace("patch_projection.", "model.connector.projection_layer.")
            actual = state[destination].detach().cpu()
            expected = source.get_tensor(name).to(actual.dtype)
            if not torch.equal(actual, expected):
                raise RuntimeError(f"initial Stage-1 tensor differs: {destination}")
            digest.update(name.encode())
            digest.update(actual.contiguous().view(torch.uint8).numpy().tobytes())
            count += 1
    return dict(writer_tensors=count, writer_sha256=digest.hexdigest())


class TorchCheckpointTrainer(Trainer):
    def optimizer_layout(self):
        names = {}
        for name, parameter in self.model.named_parameters(remove_duplicate=False):
            names.setdefault(id(parameter), []).append(name)
        return [
            [
                dict(names=names[id(p)], shape=list(p.shape), dtype=str(p.dtype))
                for p in group["params"]
            ]
            for group in self.optimizer.param_groups
        ]

    def _load_optimizer_and_scheduler(self, checkpoint):
        if checkpoint is not None:
            saved = json.loads((Path(checkpoint) / "optimizer-layout.json").read_text())
            if saved != self.optimizer_layout():
                raise RuntimeError("optimizer parameter order/alias/shape/dtype changed on resume")
        return super()._load_optimizer_and_scheduler(checkpoint)

    def _save(self, output_dir=None, state_dict=None):
        # Preserve tied vocabulary weights and the probe's shared classifier.
        # Standard Trainer still owns optimizer/scheduler/RNG checkpointing.
        if self.args.should_save:
            output = Path(output_dir or self.args.output_dir)
            output.mkdir(parents=True, exist_ok=True)
            torch.save(
                self.model.state_dict() if state_dict is None else state_dict,
                output / "pytorch_model.bin",
            )
            torch.save(self.args, output / "training_args.bin")
            (output / "optimizer-layout.json").write_text(
                json.dumps(self.optimizer_layout(), indent=2) + "\n"
            )


def main():
    parser = argparse.ArgumentParser(__doc__)
    parser.add_argument(
        "--arm", choices=["native", "conditional", "external", "probe"], required=True
    )
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--resume")
    args = parser.parse_args()
    torch.backends.cuda.enable_cudnn_sdp(False)
    torch.backends.cuda.enable_flash_sdp(False)
    torch.backends.cuda.enable_mem_efficient_sdp(False)
    torch.backends.cuda.enable_math_sdp(True)
    torch.use_deterministic_algorithms(True)
    model, cfg = build(args.arm, args.seed)
    train, val, synsets = imagenet_layout(Path("/gpfs/datasets/imagenet"))
    if args.smoke:
        # Real samples from different classes; engineering only, not a quality pilot.
        selected, counts = [], [0] * 64
        for row in train:
            if row[1] < 64 and counts[row[1]] < 16:
                selected.append(row)
                counts[row[1]] += 1
            if len(selected) == 1024:
                break
        assert counts == [16] * 64
        train, val = selected, val[:128]
    training = TrainingArguments(
        output_dir=str(args.output),
        num_train_epochs=3,
        max_steps=3 if args.smoke else -1,
        per_device_train_batch_size=16,
        per_device_eval_batch_size=32,
        gradient_accumulation_steps=4,
        bf16=True,
        tf32=True,
        gradient_checkpointing=False,
        eval_strategy="steps" if args.smoke else "epoch",
        eval_steps=3 if args.smoke else None,
        save_strategy="steps",
        save_steps=1 if args.smoke else 1000,
        save_total_limit=2,
        learning_rate=2e-5,
        weight_decay=0.01,
        # transformers 5.15 removed `warmup_ratio`; a float < 1 is read as a ratio.
        warmup_steps=0.03,
        lr_scheduler_type="cosine",
        seed=args.seed,
        data_seed=args.seed,
        dataloader_num_workers=2 if args.smoke else 8,
        remove_unused_columns=False,
        report_to="none",
        logging_steps=1 if args.smoke else 50,
        ddp_find_unused_parameters=True,
        label_names=["labels"],
    )
    if args.arm == "probe" and training.world_size > 1:
        model = nn.SyncBatchNorm.convert_sync_batchnorm(model)
    backbone = [p for p in model.backbone.parameters() if p.requires_grad]
    heads = [
        p for n, p in model.named_parameters() if not n.startswith("backbone.") and p.requires_grad
    ]
    optimizer = torch.optim.AdamW(
        [dict(params=backbone, lr=2e-5), dict(params=heads, lr=1e-3)], weight_decay=0.01
    )
    trainer = TorchCheckpointTrainer(
        model=model,
        args=training,
        train_dataset=Samples(train, args.seed, True),
        eval_dataset=Samples(val, args.seed, False),
        data_collator=collate,
        compute_metrics=metrics,
        preprocess_logits_for_metrics=lambda logits, labels: logits.topk(5, dim=-1).indices,
        optimizers=(optimizer, None),
    )
    if trainer.is_world_process_zero():
        args.output.mkdir(parents=True, exist_ok=True)
        OmegaConf.save(cfg, args.output / "composed.yaml")
        model.backbone.config.to_json_file(args.output / "backbone-config.json")
        source_cfg = (
            cfg.model.visual_encoder.armc_checkpoint
            if args.arm == "external"
            else cfg.model.vision_distill_transplant.checkpoint
        )
        assert Path(source_cfg).resolve() == SOURCE.resolve(), source_cfg
        protocol = dict(
            arm=args.arm,
            seed=args.seed,
            source=str(SOURCE),
            classes=synsets,
            train_images=len(train),
            validation_images=len(val),
            total_parameters=sum(p.numel() for p in model.parameters()),
            trainable_parameters=sum(p.numel() for p in model.parameters() if p.requires_grad),
            classifier_sha256=hashlib.sha256(
                model.classifier.weight.detach().cpu().numpy().tobytes()
            ).hexdigest(),
            query_ids=[-200, 198],
            objective="1000-class CE only; no labels in input",
            precision="FP32 parameters and optimizer states; BF16 autocast; FP32 classifier",
            attention_backend="math SDPA; deterministic algorithms enabled",
            augmentation="one deterministic RRC224+flip view per training image; fixed across epochs",
            comparison="sample/update matched, NOT compute/parameter matched; probe positive control only",
            initialization=audit_source(model),
        )
        (args.output / "protocol.json").write_text(json.dumps(protocol, indent=2) + "\n")
    trainer.train(resume_from_checkpoint=args.resume)
    result = trainer.predict(Samples(val, args.seed, False), metric_key_prefix="final")
    if trainer.is_world_process_zero():
        np.savez(
            args.output / "validation.npz",
            predictions=result.predictions,
            labels=result.label_ids,
            paths=np.array([str(p) for p, _ in val]),
        )
    results = dict(result.metrics)
    indices = np.random.default_rng(991).permutation(len(val))[:5000]
    paired_rows = [val[int(i)] for i in indices]
    for condition in ("correct", "donor", "gray"):
        data = Samples(paired_rows, args.seed, False, condition)
        paired = trainer.predict(data, metric_key_prefix=condition)
        results.update(paired.metrics)
        if trainer.is_world_process_zero():
            np.savez(
                args.output / f"paired-{condition}.npz",
                predictions=paired.predictions,
                labels=paired.label_ids,
                paths=np.array([str(p) for p, _ in paired_rows]),
                image_paths=np.array([str(p) for p, _ in data.image_rows]),
            )
    if trainer.is_world_process_zero():
        (args.output / "results.json").write_text(json.dumps(results, indent=2) + "\n")
    trainer.save_model(str(args.output / "final"))
    trainer.save_state()


if __name__ == "__main__":
    main()
