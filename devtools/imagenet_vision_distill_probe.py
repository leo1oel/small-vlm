"""Quick full-ImageNet one-epoch AIM-style attentive intermediate metric.

This is intentionally a fast representation diagnostic, not a standard published
benchmark or a reproduction of Penguin-VL's evaluation protocol.
"""

from __future__ import annotations

import argparse
import contextlib
import csv
import hashlib
import json
import math
import os
import time
from pathlib import Path

import torch

CLIP_MEAN = (0.48145466, 0.4578275, 0.40821073)
CLIP_STD = (0.26862954, 0.26130258, 0.27577711)


def imagenet_layout(
    root: Path,
    train_per_class: int | None = None,
    seed: int = 0,
    *,
    expected_classes: int = 1000,
    expected_train: int | None = 1_281_167,
    expected_val: int = 50_000,
):
    """Read the official CLS-LOC layout (compatibility args must request full data)."""
    if train_per_class not in (None, 0):
        raise ValueError("standard attentive probing requires the full ImageNet train split")
    train_root = root / "ILSVRC" / "Data" / "CLS-LOC" / "train"
    val_root = root / "ILSVRC" / "Data" / "CLS-LOC" / "val"
    synsets = sorted(p.name for p in train_root.iterdir() if p.is_dir())
    if len(synsets) != expected_classes:
        raise ValueError(f"expected exactly {expected_classes} train synsets, found {len(synsets)}")
    label_of = {name: i for i, name in enumerate(synsets)}
    train = [(p, label_of[s]) for s in synsets for p in sorted((train_root / s).glob("*.JPEG"))]
    if expected_train is not None and len(train) != expected_train:
        raise ValueError(f"expected exactly {expected_train} train images, found {len(train)}")
    if {label for _, label in train} != set(range(expected_classes)):
        raise ValueError("every train synset must contain a JPEG")
    val = []
    with (root / "LOC_val_solution.csv").open(newline="") as handle:
        reader = csv.DictReader(handle)
        if not reader.fieldnames or not {"ImageId", "PredictionString"} <= set(reader.fieldnames):
            raise ValueError("validation CSV needs ImageId and PredictionString columns")
        for row in reader:
            synset = row["PredictionString"].split()[0]
            if synset not in label_of:
                raise ValueError(f"unknown validation synset: {synset}")
            path = val_root / f"{row['ImageId'].removesuffix('.JPEG')}.JPEG"
            if not path.is_file():
                raise FileNotFoundError(path)
            val.append((path, label_of[synset]))
    if len(val) != expected_val:
        raise ValueError(f"expected exactly {expected_val} validation rows, found {len(val)}")
    return train, val, synsets


def build_transform(train: bool):
    """DINOv3 ImageNet transforms, producing unnormalized float RGB."""
    from torchvision.transforms import InterpolationMode, v2

    common = [v2.ToImage(), v2.ToDtype(__import__("torch").float32, scale=True)]
    if train:
        return v2.Compose(
            [
                v2.RandomResizedCrop(224, interpolation=InterpolationMode.BICUBIC),
                v2.RandomHorizontalFlip(0.5),
                *common,
            ]
        )
    return v2.Compose(
        [v2.Resize(256, interpolation=InterpolationMode.BICUBIC), v2.CenterCrop(224), *common]
    )


class ImageNetDataset:
    def __init__(self, samples, transform):
        self.samples, self.transform = samples, transform

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, index):
        from PIL import Image

        path, label = self.samples[index]
        with Image.open(path) as image:
            return self.transform(image.convert("RGB")), label


def pixels_to_patches(images):
    """Convert the same augmented image batch to native16's 196 RGB patches."""
    return images.reshape(-1, 3, 14, 16, 14, 16).permute(0, 2, 4, 3, 5, 1).reshape(-1, 196, 768)


def teacher_representations(model, images):
    """Return the exact pre-post-LN patch-token Stage-1 target (196x768)."""

    mean = images.new_tensor(CLIP_MEAN).view(1, 3, 1, 1)
    std = images.new_tensor(CLIP_STD).view(1, 3, 1, 1)
    outputs = model.vision_model(pixel_values=(images - mean) / std, return_dict=True)
    return outputs.last_hidden_state[:, 1:, :]


class AttentionPoolingClassifier(torch.nn.Module):
    """Apple AIMv1 AttentionPoolingClassifier, without extra projections/MLPs."""

    def __init__(self, dimension: int = 768, classes: int = 1000, heads: int = 12):
        super().__init__()
        if dimension % heads:
            raise ValueError("dimension must be divisible by the number of attention heads")
        self.heads = heads
        self.norm = torch.nn.BatchNorm1d(dimension, eps=1e-6, affine=False)
        self.query = torch.nn.Parameter(torch.empty(1, 1, dimension))
        self.k = torch.nn.Linear(dimension, dimension, bias=False)
        self.v = torch.nn.Linear(dimension, dimension, bias=False)
        self.classifier = torch.nn.Linear(dimension, classes, bias=False)
        torch.nn.init.normal_(self.query, std=0.02)

    def forward(self, tokens, valid_mask=None):
        import torch.nn.functional as F

        batch, length, dimension = tokens.shape
        if valid_mask is None:
            valid_mask = torch.ones((batch, length), dtype=torch.bool, device=tokens.device)
        if valid_mask.shape != (batch, length):
            raise ValueError("valid_mask must match the token sequence")
        flat = tokens.float().reshape(-1, dimension)
        flat_mask = valid_mask.reshape(-1)
        normalized = torch.zeros_like(flat)
        normalized[flat_mask] = self.norm(flat[flat_mask])
        tokens = normalized.reshape(batch, length, dimension)
        query = self.query.expand(batch, -1, -1)
        query = query.reshape(batch, 1, self.heads, dimension // self.heads).transpose(1, 2)
        key = (
            self.k(tokens)
            .reshape(batch, length, self.heads, dimension // self.heads)
            .transpose(1, 2)
        )
        value = (
            self.v(tokens)
            .reshape(batch, length, self.heads, dimension // self.heads)
            .transpose(1, 2)
        )
        pooled = F.scaled_dot_product_attention(
            query, key, value, attn_mask=valid_mask[:, None, None, :]
        )
        return self.classifier(pooled.transpose(1, 2).reshape(batch, dimension))


class AttentiveProbeHeads(torch.nn.Module):
    """Paired probes in one DDP forward for bucketed synchronization."""

    def __init__(
        self,
        representations: tuple[str, ...],
        seed: int,
        classes: int = 1000,
        dimensions: dict[str, int] | None = None,
    ):
        super().__init__()
        self.probes = torch.nn.ModuleDict()
        dimensions = dimensions or {name: 768 for name in representations}
        for representation in representations:
            # Teacher/student probes start identically while retaining independent
            # parameters and BatchNorm running statistics.
            with torch.random.fork_rng():
                torch.manual_seed(seed)
                dimension = dimensions[representation]
                self.probes[representation] = AttentionPoolingClassifier(
                    dimension=dimension,
                    classes=classes,
                    heads=dimension // 64,
                )

    def forward(self, representations, labels=None, valid_masks=None):
        import torch.nn.functional as F

        valid_masks = valid_masks or {}
        logits = {
            name: self.probes[name](value.detach(), valid_masks.get(name))
            for name, value in representations.items()
        }
        if labels is None:
            return logits
        return sum(F.cross_entropy(candidate, labels) for candidate in logits.values())


def native_layer_representations(student, patches, coords, valid):
    """Return post-block 1..L image tokens under one shared early-exit norm.

    The final entry is exactly ``_encode``'s normal post-norm output. Earlier
    block outputs pass through that same frozen/checkpointed final RMSNorm before
    probing, so the curve measures semantic content rather than residual-stream
    scale and layer L stays directly comparable with the existing native-hidden
    probe.
    """
    encoded = student._encode(patches, coords, valid, return_intermediates=True)
    if not isinstance(encoded, tuple) or len(encoded) != 2:
        raise RuntimeError("layerwise probing requires final and intermediate image states")
    final, intermediates = encoded
    num_layers = len(student.model.layers)
    if len(intermediates) != num_layers:
        raise RuntimeError(
            f"expected {num_layers} intermediate image states, got {len(intermediates)}"
        )
    representations = {}
    for layer, hidden in enumerate(intermediates, 1):
        representation = final if layer == num_layers else student.model.norm(hidden)
        if valid is not None:
            representation = representation.masked_fill(~valid[..., None], 0)
        representations[f"native_layer_{layer:02d}"] = representation
    return representations


class LMPostBlockCapture:
    """Capture each decoder block's raw post-block residual state."""

    def __init__(self, model):
        self.layers = [None] * len(model.model.layers)
        self.handles = [
            layer.register_forward_hook(self._hook(index))
            for index, layer in enumerate(model.model.layers)
        ]

    def _hook(self, index):
        def hook(_module, _args, output):
            hidden = output[0] if isinstance(output, tuple) else output
            if not isinstance(hidden, torch.Tensor):
                raise RuntimeError("decoder block did not return a hidden-state tensor")
            self.layers[index] = hidden

        return hook

    def begin(self, _batch):
        self.layers = [None] * len(self.layers)

    def close(self):
        for handle in self.handles:
            handle.remove()
        self.handles.clear()


def _padded_image_rows(state, image_mask):
    """Gather spliced image rows, padding only if token counts differ."""
    counts = image_mask.sum(1)
    if bool((counts == 0).any()):
        raise ValueError("every attentive-probe sample must contain image rows")
    batch, _, dimension = state.shape
    maximum = int(counts.max())
    valid = torch.arange(maximum, device=state.device)[None] < counts[:, None]
    if bool((counts == maximum).all()):
        return state[image_mask].reshape(batch, maximum, dimension), valid
    packed = state.new_zeros(batch, maximum, dimension)
    for row, count in enumerate(counts.tolist()):
        packed[row, :count] = state[row, image_mask[row]]
    return packed, valid


def lm_image_layer_representations(model, prompt_ids, shared, capture):
    """Return actual post-block image rows from the caption VLM's LM decoder.

    External-encoder checkpoints first run their trained vision tower and
    connector, splice those rows into the Qwen sequence, and only then enter
    this captured stream. Integrated checkpoints use their raw-patch splice.
    Thus layer numbers always refer to the language model, never to an external
    vision tower.
    """
    from attention_bridge_common import prepare_backbone_batch, run_prepared_backbone

    valid = shared["pixel_attention_mask"].bool()
    if model.model.vision_model is None:
        media = {
            "images": [row[mask] for row, mask in zip(shared["pixel_patches"], valid, strict=True)],
            "image_position_ids": [
                row[mask] for row, mask in zip(shared["image_position_ids"], valid, strict=True)
            ],
        }
    else:
        # ArmCVisionEncoder receives SigLIP2-normalized patch rows and performs
        # the exact inverse normalization used by the caption model.
        media = {
            "images": shared["teacher_patches"],
            "pixel_attention_mask": valid,
            "spatial_shapes": shared["spatial_shapes"],
        }
    input_ids = prompt_ids.unsqueeze(0).expand(valid.shape[0], -1)
    prepared = prepare_backbone_batch(
        model,
        input_ids,
        torch.ones_like(input_ids),
        None,
        media,
    )
    output = run_prepared_backbone(model, prepared, capture)
    if len(capture.layers) != len(model.model.layers) or any(
        hidden is None for hidden in capture.layers
    ):
        raise RuntimeError("failed to capture every LM decoder block")
    representations = {}
    common_valid = None
    for layer, raw in enumerate(capture.layers, 1):
        assert raw is not None
        normalized = (
            output.last_hidden_state if layer == len(capture.layers) else model.model.norm(raw)
        )
        tokens, token_valid = _padded_image_rows(normalized, prepared.image_mask)
        if common_valid is None:
            common_valid = token_valid
        elif not torch.equal(common_valid, token_valid):
            raise RuntimeError("spliced image-token geometry changed across LM depth")
        representations[f"lm_image_layer_{layer:02d}"] = tokens
    assert common_valid is not None
    return representations, common_valid


def resolve_probe_checkpoint(checkpoint: Path):
    """Resolve Stage-1, integrated-native, or external ARM-C probe provenance."""
    stage1_manifest = checkpoint / "vision_distill_config.json"
    if stage1_manifest.is_file():
        return "stage1_distill", stage1_manifest, None

    config_path = checkpoint / "config.json"
    if not config_path.is_file():
        raise FileNotFoundError(
            f"checkpoint has no probe-compatible manifest or config: {checkpoint}"
        )
    vlm_config = json.loads(config_path.read_text())
    if bool(vlm_config.get("native_image_rope")) and not bool(
        vlm_config.get("vision_distill_transplant_applied")
    ):
        # CE-only direct native checkpoints have no distillation head. Their
        # real full-VLM image route is the same probe source, not a transplant.
        return "direct_native_vlm", None, vlm_config
    if bool(vlm_config.get("vision_distill_transplant_applied")):
        transplant_checkpoint = Path(vlm_config["vision_distill_transplant_checkpoint"])
        manifest_path = transplant_checkpoint / "vision_distill_config.json"
        kind = "integrated_caption_vlm"
    else:
        armc_checkpoint = (vlm_config.get("vision_config") or {}).get("armc_checkpoint")
        if not armc_checkpoint:
            raise ValueError(
                "caption VLM is neither integrated-native nor backed by an ARM-C encoder"
            )
        manifest_path = Path(armc_checkpoint) / "vision_distill_config.json"
        kind = "external_armc_caption_vlm"
    if not manifest_path.is_file():
        raise FileNotFoundError(f"missing Stage-1 manifest for {kind}: {manifest_path}")
    return kind, manifest_path, vlm_config


def load_external_armc_vlm_checkpoint(student, checkpoint: Path):
    """Strictly load only the trained external ARM-C tower from a caption VLM."""
    from safetensors import safe_open

    weights_path = checkpoint / "model.safetensors"
    prefix = "model.vision_model.student."
    expected = set(student.state_dict())
    with safe_open(weights_path, framework="pt", device="cpu") as handle:
        available = {name.removeprefix(prefix) for name in handle.keys() if name.startswith(prefix)}
        missing = expected - available
        unexpected = available - expected
        if missing or unexpected:
            raise RuntimeError(
                "external ARM-C checkpoint does not match its Stage-1 tower: "
                f"missing={sorted(missing)}, unexpected={sorted(unexpected)}"
            )
        state = {name: handle.get_tensor(prefix + name) for name in expected}
    student.load_state_dict(state, strict=True)


def _atomic_save(path: Path, value, torch_format: bool = False):
    temporary = path.with_suffix(path.suffix + ".tmp")
    if torch_format:
        import torch

        torch.save(value, temporary)
    else:
        temporary.write_text(json.dumps(value, indent=2) + "\n")
    temporary.replace(path)


def _distributed():
    import torch
    import torch.distributed as dist

    world = int(os.environ.get("WORLD_SIZE", "1"))
    if world > 1 and not dist.is_initialized():
        dist.init_process_group("nccl")
    rank = dist.get_rank() if world > 1 else 0
    local_rank = int(os.environ.get("LOCAL_RANK", "0"))
    torch.cuda.set_device(local_rank)
    return rank, world, torch.device("cuda", local_rank)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run_dir", type=Path)
    parser.add_argument("--step", type=int, default=1000)
    parser.add_argument("--imagenet-root", type=Path, default=Path("/gpfs/datasets/imagenet"))
    parser.add_argument("--output-dir", type=Path, default=Path("imagenet_attentive_probe"))
    parser.add_argument("--epochs", type=int, default=1)
    parser.add_argument("--epoch-length", type=int, help="optional per-rank batch limit")
    parser.add_argument(
        "--val-length", type=int, help="optional per-rank validation batch limit, for a smoke"
    )
    parser.add_argument("--batch-size", type=int, default=512, help="per-rank train batch")
    parser.add_argument("--val-batch-size", type=int, default=512, help="per-rank val batch")
    parser.add_argument("--gradient-accumulation-steps", type=int, default=1)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--weight-decay", type=float, default=0.01)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--wandb-project")
    parser.add_argument(
        "--representations",
        nargs="+",
        choices=("teacher_dense", "student_projected", "native_hidden"),
        default=None,
    )
    parser.add_argument(
        "--all-native-layers",
        action="store_true",
        help="train one native-hidden probe after each Qwen block",
    )
    parser.add_argument(
        "--all-lm-image-layers",
        action="store_true",
        help=(
            "train one probe on actual spliced image rows after each caption-VLM LM block; "
            "for external checkpoints this is downstream of vision encoder + connector"
        ),
    )
    parser.add_argument("--results-name", default="results.json")
    parser.add_argument("--state-name", default="attentive_state.pt")
    args = parser.parse_args()

    import torch.distributed as dist
    from safetensors.torch import load_file
    from torch.nn.parallel import DistributedDataParallel
    from torch.utils.data import DataLoader, DistributedSampler
    from transformers import AutoConfig

    from vlm.models.image_processing_raw import prepare_siglip2_naflex_batch
    from vlm.models.vision_distill_student import (
        VisionDistillStudent,
        encode_stage1_features,
        load_vision_distill_checkpoint,
        load_vision_distill_vlm_checkpoint,
        stage1_objective_kwargs,
    )

    if not torch.cuda.is_available():
        raise RuntimeError("attentive probing requires CUDA")
    rank, world, device = _distributed()
    torch.manual_seed(args.seed + rank)
    checkpoint = args.run_dir / f"checkpoint-{args.step}"
    weights_path = checkpoint / "model.safetensors"
    if args.all_lm_image_layers and not (checkpoint / "vision_distill_config.json").is_file():
        # Any caption VLM: the image rows come from load_model's own forward, so no
        # Stage-1 provenance is needed, which lets checkpoints without one (an external
        # SigLIP2 tower, a native model trained from no prior) be probed alike. Every
        # campaign arm reads SigLIP2 NaFlex inputs of at most 256 patches.
        vlm_config = json.loads((checkpoint / "config.json").read_text())
        checkpoint_kind, manifest_path = "caption_vlm", None
    else:
        checkpoint_kind, manifest_path, vlm_config = resolve_probe_checkpoint(checkpoint)
    integrated_vlm = checkpoint_kind == "integrated_caption_vlm"
    external_armc_vlm = checkpoint_kind == "external_armc_caption_vlm"
    direct_native_vlm = checkpoint_kind == "direct_native_vlm"
    if (manifest_path is not None and not manifest_path.is_file()) or not weights_path.is_file():
        raise FileNotFoundError(f"incomplete Stage-1 or integrated VLM checkpoint: {checkpoint}")
    manifest = (
        {
            "teacher_kind": vlm_config["visual_distill_teacher_kind"],
            "teacher_name": vlm_config["visual_distill_teacher_name"],
            "teacher_revision": vlm_config.get("visual_distill_teacher_revision"),
            "teacher_dim": int(vlm_config["visual_distill_teacher_dim"]),
            "max_num_patches": 256,
            "num_source_layers": int(vlm_config["num_hidden_layers"]),
        }
        if direct_native_vlm
        else {
            "teacher_kind": "siglip2",
            "max_num_patches": 256,
            "num_source_layers": int(vlm_config["num_hidden_layers"]),
        }
        if checkpoint_kind == "caption_vlm"
        else json.loads(manifest_path.read_text())
    )
    if integrated_vlm:
        assert vlm_config is not None
        expected_manifest_hash = vlm_config.get("vision_distill_transplant_manifest_sha256")
        actual_manifest_hash = hashlib.sha256(manifest_path.read_bytes()).hexdigest()
        if actual_manifest_hash != expected_manifest_hash:
            raise ValueError("integrated VLM provenance does not match its Stage-1 manifest")
    teacher_kind = manifest.get("teacher_kind")
    if teacher_kind not in {"clip", "siglip2"}:
        raise ValueError(f"unsupported attentive-probe teacher kind: {teacher_kind!r}")

    train_rows, val_rows, synsets = imagenet_layout(args.imagenet_root)
    train_ds = ImageNetDataset(train_rows, build_transform(True))
    val_ds = ImageNetDataset(val_rows, build_transform(False))
    train_sampler = DistributedSampler(train_ds, world, rank, shuffle=True, seed=args.seed)
    val_sampler = DistributedSampler(val_ds, world, rank, shuffle=False, drop_last=False)
    loader_args = dict(
        num_workers=args.workers, pin_memory=True, persistent_workers=args.workers > 0
    )
    train_loader = DataLoader(
        train_ds, args.batch_size, sampler=train_sampler, drop_last=False, **loader_args
    )
    val_loader = DataLoader(
        val_ds, args.val_batch_size, sampler=val_sampler, drop_last=False, **loader_args
    )

    selected_modes = sum(
        (args.all_native_layers, args.all_lm_image_layers, args.representations is not None)
    )
    if selected_modes > 1:
        parser.error(
            "--all-native-layers, --all-lm-image-layers, and --representations are mutually "
            "exclusive"
        )
    if args.all_lm_image_layers and checkpoint_kind == "stage1_distill":
        parser.error("--all-lm-image-layers requires a complete caption-VLM checkpoint")
    num_source_layers = (
        int(vlm_config["num_hidden_layers"])
        if args.all_lm_image_layers and vlm_config is not None
        else int(manifest["num_source_layers"])
    )
    native_layerwise_representations = (
        tuple(f"native_layer_{layer:02d}" for layer in range(1, num_source_layers + 1))
        if args.all_native_layers
        else ()
    )
    lm_layerwise_representations = (
        tuple(f"lm_image_layer_{layer:02d}" for layer in range(1, num_source_layers + 1))
        if args.all_lm_image_layers
        else ()
    )
    layerwise_representations = native_layerwise_representations or lm_layerwise_representations
    representations = (
        layerwise_representations
        if layerwise_representations
        else tuple(args.representations or ("teacher_dense", "student_projected"))
    )
    if integrated_vlm and "student_projected" in representations:
        raise ValueError("an integrated VLM has no Stage-1 distill_projection; use native_hidden")
    teacher = None
    if "teacher_dense" in representations:
        if teacher_kind == "siglip2":
            from transformers import Siglip2VisionModel

            teacher = (
                Siglip2VisionModel.from_pretrained(
                    manifest["teacher_name"], revision=manifest.get("teacher_revision")
                )
                .to(device)
                .eval()
            )
        else:
            from transformers import CLIPVisionModelWithProjection

            teacher = (
                CLIPVisionModelWithProjection.from_pretrained(
                    manifest["teacher_name"], revision=manifest.get("teacher_revision")
                )
                .to(device)
                .eval()
            )
    config = None
    if not direct_native_vlm and checkpoint_kind != "caption_vlm":
        config = AutoConfig.from_pretrained(
            manifest["source"], revision=manifest.get("source_revision")
        )
        config._attn_implementation = manifest["attention"]
    standardization = manifest.get("teacher_feature_standardization", {})
    layerwise = manifest.get("layerwise_distillation", {})
    visual_lora = manifest.get("visual_lora") or {}
    lm_capture = None
    prompt_ids = None
    if direct_native_vlm:
        if set(representations) != {"native_hidden"}:
            parser.error(
                "a direct native VLM currently supports only --representations native_hidden"
            )
        from attention_bridge_common import load_direct_native_vlm

        student, prompt_ids = load_direct_native_vlm(str(checkpoint), device)
    elif args.all_lm_image_layers:
        from vlm.data.dataset import tokenizer_multimodal_token
        from vlm.inference.eval import _data_args_from_config, load_model

        student, processor, _ = load_model(str(checkpoint), bf16=True, device=device)
        student = student.to(device).eval()
        data_args = _data_args_from_config(student.config)
        prompt_ids = tokenizer_multimodal_token(
            data_args.image_token + "A photo of",
            processor.tokenizer,
            data_args,
            return_tensors="pt",
        ).to(device)
        lm_capture = LMPostBlockCapture(student)
        if len(student.model.layers) != num_source_layers:
            raise RuntimeError(
                f"VLM config declares {num_source_layers} LM layers but loaded "
                f"{len(student.model.layers)}"
            )
    elif external_armc_vlm:
        from vlm.models.vision_distill_student import ArmCVisionEncoder

        student = ArmCVisionEncoder.from_stage1_checkpoint(
            manifest_path.parent, load_weights=False
        ).student
    else:
        student = VisionDistillStudent(
            config,
            teacher_dim=manifest["teacher_dim"],
            num_source_layers=manifest["num_source_layers"],
            arm=manifest.get("arm", "A"),
            visual_attention_initialization=manifest.get("visual_attention_initialization", "copy"),
            visual_attention_train_norms=bool(manifest.get("visual_attention_train_norms", False)),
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
            # Stage-1 layerwise checkpoints contain the shared auxiliary
            # projector even though final-feature probing does not execute it.
            # Integrated VLM transplants deliberately omit that training-only head.
            layerwise_weight=(0.0 if integrated_vlm else float(layerwise.get("weight", 0.0))),
            layerwise_alignment=(
                "fixed" if integrated_vlm else str(layerwise.get("alignment", "fixed"))
            ),
            lora_rank=int(visual_lora.get("rank", 64)),
            lora_alpha=int(visual_lora.get("alpha", 8)),
            lora_use_rslora=bool(visual_lora.get("use_rslora", True)),
            lora_targets=visual_lora.get("targets"),
            teacher_stats_mode=standardization.get("mode", "none"),
            teacher_stats_momentum=standardization.get("momentum", 0.99),
            teacher_stats_eps=standardization.get("eps", 1e-6),
            **({} if integrated_vlm else stage1_objective_kwargs(manifest)),
        )
    student = student.to(device).eval()
    if direct_native_vlm:
        pass
    elif args.all_lm_image_layers:
        pass
    elif external_armc_vlm:
        load_external_armc_vlm_checkpoint(student, checkpoint)
    elif integrated_vlm:
        load_vision_distill_vlm_checkpoint(student, checkpoint)
    else:
        load_vision_distill_checkpoint(student, load_file(weights_path))
    for model in (teacher, student):
        if model is None:
            continue
        for parameter in model.parameters():
            parameter.requires_grad_(False)

    def representation_dim(name: str) -> int:
        # Only the probed representations are sized: a caption VLM probed by layer has no
        # Stage-1 teacher dimension or student config.
        if name in ("teacher_dense", "student_projected"):
            return int(manifest["teacher_dim"])
        if name in lm_layerwise_representations:
            return int(vlm_config["hidden_size"])
        if name == "native_hidden" and direct_native_vlm:
            return int(vlm_config["hidden_size"])
        return int(config.hidden_size)

    representation_dims = {name: representation_dim(name) for name in representations}
    raw_heads = AttentiveProbeHeads(representations, args.seed, dimensions=representation_dims).to(
        device
    )
    if world > 1:
        raw_heads = torch.nn.SyncBatchNorm.convert_sync_batchnorm(raw_heads)
    heads = (
        DistributedDataParallel(raw_heads, device_ids=[device.index]) if world > 1 else raw_heads
    )
    if args.gradient_accumulation_steps <= 0:
        raise ValueError("gradient_accumulation_steps must be positive")
    global_batch = args.batch_size * world * args.gradient_accumulation_steps
    probe_parameters = list(raw_heads.parameters())
    optimizer = torch.optim.AdamW(probe_parameters, lr=args.lr, weight_decay=args.weight_decay)
    epoch_length = len(train_loader) if args.epoch_length is None else args.epoch_length
    if epoch_length <= 0 or epoch_length > len(train_loader):
        raise ValueError(f"epoch_length must be in [1, {len(train_loader)}], got {epoch_length}")
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer,
        T_max=args.epochs * math.ceil(epoch_length / args.gradient_accumulation_steps),
        eta_min=0,
    )
    weights_sha256 = hashlib.sha256(weights_path.read_bytes()).hexdigest() if rank == 0 else None
    if world > 1:
        digests = [weights_sha256]
        dist.broadcast_object_list(digests, src=0)
        weights_sha256 = digests[0]
    protocol = {
        "name": "quick_full_imagenet_aim_style_attentive_intermediate_metric",
        "architecture": (
            "Apple AIMv1 AttentionPoolingClassifier: non-affine BatchNorm1d(eps=1e-6), "
            "learned query N(0,.02), bias-free K/V, 64-dim attention heads, no output "
            "projection/MLP, bias-free representation-to-1000 classifier"
        ),
        "training_recipe": "quick full-ImageNet AIM-style attentive intermediate metric",
        "provenance": (
            "not a standard published benchmark or Penguin-VL reproduction; intended only "
            "as a fast intermediate representation diagnostic"
        ),
        "representations": {
            "teacher_dense": "manifest teacher final dense patch tokens on the shared geometry",
            "student_projected": (
                "Qwen image tokens through the checkpoint's trained Stage-1 readout "
                "(linear, UNIC ladder, or DUNE transformer projector)"
            ),
            "native_hidden": (
                "final normalized external ARM-C student tokens before distill_projection and "
                "connector"
                if external_armc_vlm
                else "final normalized Qwen trunk tokens before distill_projection"
            ),
            **{
                name: (
                    f"post-block {layer} native Qwen image tokens through the shared final RMSNorm"
                )
                for layer, name in enumerate(native_layerwise_representations, 1)
            },
            **{
                name: (
                    f"post-block {layer} image-token rows inside the caption VLM's Qwen LM, "
                    "after the external vision encoder + connector when present, through the "
                    "LM's shared final RMSNorm"
                )
                for layer, name in enumerate(lm_layerwise_representations, 1)
            },
        },
        "checkpoint": str(checkpoint.resolve()),
        "weights_sha256": weights_sha256,
        "checkpoint_kind": checkpoint_kind,
        "stage1_manifest": str(manifest_path.resolve()) if manifest_path is not None else None,
        "dataset": str(args.imagenet_root.resolve()),
        "train_samples": len(train_rows),
        "val_samples": len(val_rows),
        "classes": len(synsets),
        "epochs": args.epochs,
        "epoch_length": epoch_length,
        "per_rank_batch": args.batch_size,
        "gradient_accumulation_steps": args.gradient_accumulation_steps,
        "global_batch": global_batch,
        "seed": args.seed,
        "lr": args.lr,
        "weight_decay": args.weight_decay,
        "optimizer": "AdamW over probe parameters only",
        "schedule": "cosine_to_zero",
        "probe_precision": "FP32",
        "backbone_precision": "frozen BF16 autocast under no_grad",
        "distributed_batch_norm": "SyncBatchNorm" if world > 1 else "BatchNorm1d",
        "paired_initialization": "teacher/student probes identically seeded with independent BN",
        "train_transform": "RandomResizedCrop(224,bicubic), RandomHorizontalFlip(.5), float [0,1]",
        "val_transform": "Resize(shorter=256,bicubic), CenterCrop(224), float [0,1]",
        "patch_geometry": (
            "SigLIP2ImageProcessor patch16/max256 shared teacher-student grid with padded "
            "rows masked"
            if teacher_kind == "siglip2"
            else "fixed 224 CLIP 14x14"
        ),
        "selection": "none; one probe per representation, reported on official val",
    }
    args.output_dir.mkdir(parents=True, exist_ok=True)
    protocol["representations"] = {
        name: protocol["representations"][name] for name in representations
    }
    state_path = args.output_dir / args.state_name
    payload = None
    if rank == 0 and state_path.exists():
        payload = torch.load(state_path, map_location="cpu", weights_only=False)
        if payload["protocol"] != protocol:
            raise ValueError("resume checkpoint protocol is incompatible")
    if world > 1:
        objects = [payload]
        dist.broadcast_object_list(objects, src=0)
        payload = objects[0]
    start_epoch = 0
    if payload is not None:
        raw_heads.load_state_dict(payload["heads"])
        optimizer.load_state_dict(payload["optimizer"])
        scheduler.load_state_dict(payload["scheduler"])
        start_epoch = payload["epoch"]

    for epoch in range(start_epoch, args.epochs):
        epoch_started = time.monotonic()
        train_sampler.set_epoch(epoch)
        heads.train()
        optimizer.zero_grad(set_to_none=True)
        for batch_index, (images, labels) in enumerate(train_loader):
            if batch_index == epoch_length:
                break
            labels = labels.to(device, non_blocking=True)
            shared = None
            if teacher_kind == "siglip2":
                shared = prepare_siglip2_naflex_batch(
                    images.mul(255).round().to(torch.uint8), int(manifest["max_num_patches"])
                )
                shared = {key: value.to(device, non_blocking=True) for key, value in shared.items()}
            else:
                images = images.to(device, non_blocking=True)
            with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
                if shared is None:
                    patches, coords, valid = pixels_to_patches(images), None, None
                else:
                    patches = shared["pixel_patches"]
                    coords = shared["mrope_coords"]
                    valid = shared["pixel_attention_mask"]
                if direct_native_vlm:
                    from attention_bridge_common import direct_native_vlm_image_rows

                    assert prompt_ids is not None and shared is not None
                    hidden, valid = direct_native_vlm_image_rows(student, prompt_ids, shared)
                    available = {"native_hidden": hidden}
                elif lm_layerwise_representations:
                    assert prompt_ids is not None and lm_capture is not None and shared is not None
                    available, valid = lm_image_layer_representations(
                        student, prompt_ids, shared, lm_capture
                    )
                elif native_layerwise_representations:
                    available = native_layer_representations(student, patches, coords, valid)
                else:
                    if "student_projected" in representations:
                        hidden, projected = encode_stage1_features(student, patches, coords, valid)
                        available = {
                            "native_hidden": hidden,
                            "student_projected": projected,
                        }
                    else:
                        available = {"native_hidden": student._encode(patches, coords, valid)}
                if teacher is not None:
                    available["teacher_dense"] = (
                        teacher_representations(teacher, images)
                        if shared is None
                        else teacher(
                            pixel_values=shared["teacher_patches"],
                            pixel_attention_mask=valid,
                            spatial_shapes=shared["spatial_shapes"],
                        ).last_hidden_state
                    )
                reps = {name: available[name] for name in representations}
                if any(
                    value.shape[-1] != representation_dims[name] for name, value in reps.items()
                ):
                    shapes = {name: tuple(value.shape) for name, value in reps.items()}
                    raise ValueError(f"unexpected representation shapes: {shapes}")
                valid_masks = (
                    {name: valid for name in representations} if valid is not None else None
                )
            window_start = (
                batch_index // args.gradient_accumulation_steps
            ) * args.gradient_accumulation_steps
            window_size = min(args.gradient_accumulation_steps, epoch_length - window_start)
            window_end = batch_index + 1 == window_start + window_size
            sync_context = (
                heads.no_sync() if world > 1 and not window_end else contextlib.nullcontext()
            )
            with sync_context:
                loss = heads(reps, labels, valid_masks) / window_size
                loss.backward()
            if window_end:
                optimizer.step()
                scheduler.step()
                optimizer.zero_grad(set_to_none=True)
        if rank == 0:
            _atomic_save(
                state_path,
                {
                    "protocol": protocol,
                    "epoch": epoch + 1,
                    "heads": raw_heads.state_dict(),
                    "optimizer": optimizer.state_dict(),
                    "scheduler": scheduler.state_dict(),
                },
                True,
            )
            elapsed = time.monotonic() - epoch_started
            print(
                f"attentive_probe epoch {epoch + 1}/{args.epochs} complete "
                f"({epoch_length} steps, {elapsed:.1f}s)",
                flush=True,
            )
        if world > 1:
            dist.barrier()

    heads.eval()
    counts = {name: torch.zeros(3, device=device, dtype=torch.long) for name in representations}
    with torch.inference_mode():
        for val_index, (images, labels) in enumerate(val_loader):
            if args.val_length is not None and val_index == args.val_length:
                break
            labels = labels.to(device, non_blocking=True)
            shared = None
            if teacher_kind == "siglip2":
                shared = prepare_siglip2_naflex_batch(
                    images.mul(255).round().to(torch.uint8), int(manifest["max_num_patches"])
                )
                shared = {key: value.to(device, non_blocking=True) for key, value in shared.items()}
            else:
                images = images.to(device, non_blocking=True)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                if shared is None:
                    patches, coords, valid = pixels_to_patches(images), None, None
                else:
                    patches = shared["pixel_patches"]
                    coords = shared["mrope_coords"]
                    valid = shared["pixel_attention_mask"]
                if direct_native_vlm:
                    from attention_bridge_common import direct_native_vlm_image_rows

                    assert prompt_ids is not None and shared is not None
                    hidden, valid = direct_native_vlm_image_rows(student, prompt_ids, shared)
                    available = {"native_hidden": hidden}
                elif lm_layerwise_representations:
                    assert prompt_ids is not None and lm_capture is not None and shared is not None
                    available, valid = lm_image_layer_representations(
                        student, prompt_ids, shared, lm_capture
                    )
                elif native_layerwise_representations:
                    available = native_layer_representations(student, patches, coords, valid)
                else:
                    if "student_projected" in representations:
                        hidden, projected = encode_stage1_features(student, patches, coords, valid)
                        available = {
                            "native_hidden": hidden,
                            "student_projected": projected,
                        }
                    else:
                        available = {"native_hidden": student._encode(patches, coords, valid)}
                if teacher is not None:
                    available["teacher_dense"] = (
                        teacher_representations(teacher, images)
                        if shared is None
                        else teacher(
                            pixel_values=shared["teacher_patches"],
                            pixel_attention_mask=valid,
                            spatial_shapes=shared["spatial_shapes"],
                        ).last_hidden_state
                    )
                reps = {name: available[name] for name in representations}
                valid_masks = (
                    {name: valid for name in representations} if valid is not None else None
                )
            logits = raw_heads(reps, valid_masks=valid_masks)
            for name, candidate in logits.items():
                counts[name][0] += (candidate.argmax(1) == labels).sum()
                counts[name][1] += (
                    (candidate.topk(5, dim=1).indices == labels[:, None]).any(1).sum()
                )
                counts[name][2] += labels.numel()
    if world > 1:
        for count in counts.values():
            dist.all_reduce(count)
    # DistributedSampler pads val to a multiple of world. ImageNet-50k is divisible
    # by standard world sizes; reject exotic sizes rather than report duplicated rows.
    if 50_000 % world:
        raise ValueError("world size must divide the 50,000-image validation set")
    results = {
        name: {
            "top1": float(count[0] / count[2]),
            "top5": float(count[1] / count[2]),
        }
        for name, count in counts.items()
    }
    if rank == 0:
        output = {"protocol": protocol, "representations": results}
        _atomic_save(args.output_dir / args.results_name, output)
        if args.wandb_project:
            import wandb

            run = wandb.init(project=args.wandb_project, name=f"attentive_probe-step{args.step}")
            run.log(
                {
                    "attentive_probe/trainer_step": args.step,
                    **{
                        f"attentive_probe/{name}/top1": row["top1"] for name, row in results.items()
                    },
                }
            )
            run.finish()
        print(json.dumps(output, indent=2))


if __name__ == "__main__":
    main()
