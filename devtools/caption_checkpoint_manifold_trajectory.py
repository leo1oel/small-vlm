"""Trace how caption training rewrites external and strict-native visual geometry.

The audit uses one deterministic balanced ImageNet-1k subset and never fits a
separate 2-D embedding per checkpoint.  It extracts image-pooled states at the
external ARM-C tower, connector, and selected LM depths, plus the corresponding
strict-native LM depths.  Rotation-invariant CKA/RSA metrics provide the main
evidence; a held-out Procrustes-aligned PCA view is emitted only as a diagnostic
visualization of class-centroid motion.
"""

from __future__ import annotations

import argparse
import csv
import gc
import hashlib
import json
import math
from collections import defaultdict
from pathlib import Path
from typing import Any

import torch
import torch.nn.functional as F
from attention_bridge_common import prepare_backbone_batch, run_prepared_backbone
from imagenet_vision_distill_probe import LMPostBlockCapture
from torch import Tensor

from vlm.data.dataset import tokenizer_multimodal_token
from vlm.inference.eval import _data_args_from_config, load_model
from vlm.models.image_processing_raw import prepare_siglip2_naflex_batch
from vlm.models.vision_distill_student import ArmCVisionEncoder

SELECTED_LAYERS = (1, 15, 28)
FAMILIAR_SYNSETS = (
    "n01443537",  # goldfish
    "n01491361",  # tiger shark
    "n01514859",  # hen
    "n01608432",  # kite
    "n02085620",  # Chihuahua
    "n02123045",  # tabby
    "n02391049",  # zebra
    "n02958343",  # car
    "n03345487",  # fire engine
    "n03662601",  # lifeboat
    "n04356056",  # sunglasses
    "n09472597",  # volcano
)


def parse_steps(value: str) -> tuple[int, ...]:
    steps = tuple(int(item) for item in value.split(",") if item)
    if not steps or any(step <= 0 for step in steps) or len(set(steps)) != len(steps):
        raise argparse.ArgumentTypeError("steps must be unique positive comma-separated integers")
    return steps


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    root = Path("/gpfs/scrubbed/jiawei/vision-distill-stage1")
    parser.add_argument(
        "--stage1-checkpoint",
        type=Path,
        default=root / "campaign-siglip2-naflex-imagenet-10ep-arm-c/checkpoint-12520",
    )
    parser.add_argument(
        "--external-run",
        type=Path,
        default=root / "caption-qwen3-0.6b-arm-c-encoder-1m",
    )
    parser.add_argument(
        "--native-run",
        type=Path,
        default=root / "caption-siglip2-naflex-arm-c-1m-continued-distill",
    )
    parser.add_argument(
        "--external-steps",
        type=parse_steps,
        default=parse_steps("100,500,1000,2000,3000,4000,5000,10000,15000,22667"),
    )
    parser.add_argument(
        "--native-steps",
        type=parse_steps,
        default=parse_steps("1000,3000,5000,10000,15000,20000,22667"),
    )
    parser.add_argument("--imagenet-root", type=Path, default=Path("/gpfs/datasets/imagenet"))
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--classes", type=int, default=100)
    parser.add_argument("--images-per-class", type=int, default=20)
    parser.add_argument("--fit-per-class", type=int, default=15)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--seed", type=int, default=20260827)
    parser.add_argument("--analyze-only", action="store_true")
    return parser.parse_args()


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(8 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def atomic_json(path: Path, payload: Any) -> None:
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(payload, indent=2) + "\n")
    temporary.replace(path)


def atomic_torch(path: Path, payload: Any) -> None:
    temporary = path.with_suffix(path.suffix + ".tmp")
    torch.save(payload, temporary)
    temporary.replace(path)


def selected_synsets(all_synsets: list[str], count: int) -> list[str]:
    """Keep familiar anchors and fill the rest evenly across ImageNet-1k."""
    if not 2 <= count <= len(all_synsets):
        raise ValueError("classes must be in [2, 1000]")
    selected = [synset for synset in FAMILIAR_SYNSETS if synset in all_synsets][:count]
    if len(selected) == count:
        return selected
    candidate_indices = torch.linspace(0, len(all_synsets) - 1, count * 2).round().int().tolist()
    candidates = [all_synsets[index] for index in candidate_indices]
    for synset in candidates:
        if synset not in selected:
            selected.append(synset)
        if len(selected) == count:
            break
    if len(selected) != count:
        raise RuntimeError("failed to construct the deterministic class subset")
    return selected


def build_manifest(args: argparse.Namespace) -> dict[str, Any]:
    mapping = {}
    for line in (args.imagenet_root / "LOC_synset_mapping.txt").read_text().splitlines():
        synset, names = line.split(" ", 1)
        mapping[synset] = names.split(",", 1)[0].strip()
    all_synsets = sorted(mapping)
    if len(all_synsets) != 1000:
        raise ValueError(f"expected 1000 ImageNet names, found {len(all_synsets)}")
    chosen = selected_synsets(all_synsets, args.classes)
    chosen_set = set(chosen)
    by_synset: dict[str, list[Path]] = defaultdict(list)
    val_root = args.imagenet_root / "ILSVRC" / "Data" / "CLS-LOC" / "val"
    with (args.imagenet_root / "LOC_val_solution.csv").open(newline="") as handle:
        for row in csv.DictReader(handle):
            synset = row["PredictionString"].split()[0]
            if synset in chosen_set:
                path = val_root / f"{row['ImageId'].removesuffix('.JPEG')}.JPEG"
                if not path.is_file():
                    raise FileNotFoundError(path)
                by_synset[synset].append(path)
    rows = []
    for label, synset in enumerate(chosen):
        paths = sorted(by_synset[synset])
        if len(paths) != 50:
            raise ValueError(f"expected 50 validation images for {synset}, found {len(paths)}")
        generator = torch.Generator().manual_seed(args.seed + all_synsets.index(synset))
        order = torch.randperm(len(paths), generator=generator)[: args.images_per_class].tolist()
        for ordinal, index in enumerate(order):
            rows.append(
                {
                    "path": str(paths[index].resolve()),
                    "key": paths[index].stem,
                    "synset": synset,
                    "class_name": mapping[synset],
                    "label": label,
                    "split": "fit" if ordinal < args.fit_per_class else "eval",
                }
            )
    return {
        "seed": args.seed,
        "classes": args.classes,
        "images_per_class": args.images_per_class,
        "fit_per_class": args.fit_per_class,
        "rows": rows,
    }


class BalancedImageNetDataset:
    def __init__(self, manifest: dict[str, Any]) -> None:
        from torchvision.transforms import InterpolationMode, v2

        self.rows = manifest["rows"]
        self.transform = v2.Compose(
            [
                v2.Resize(256, interpolation=InterpolationMode.BICUBIC),
                v2.CenterCrop(224),
                v2.ToImage(),
                v2.ToDtype(torch.float32, scale=True),
            ]
        )

    def __len__(self) -> int:
        return len(self.rows)

    def __getitem__(self, index: int) -> tuple[Tensor, int, int]:
        from PIL import Image

        row = self.rows[index]
        with Image.open(row["path"]) as image:
            value = self.transform(image.convert("RGB"))
        return value, int(row["label"]), index


def image_loader(args: argparse.Namespace, manifest: dict[str, Any]):
    from torch.utils.data import DataLoader

    return DataLoader(
        BalancedImageNetDataset(manifest),
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.workers,
        pin_memory=True,
        persistent_workers=args.workers > 0,
    )


def masked_mean(tokens: Tensor, valid: Tensor) -> Tensor:
    weight = valid[..., None].to(tokens.dtype)
    return (tokens * weight).sum(1) / weight.sum(1).clamp_min(1)


def append_feature(storage: dict[str, list[Tensor]], name: str, value: Tensor) -> None:
    storage.setdefault(name, []).append(value.detach().to(device="cpu", dtype=torch.float16))


def text_prototypes(model: Any, tokenizer: Any, class_names: list[str]) -> dict[str, Tensor]:
    prompts = [f"A photo of a {name}" for name in class_names]
    encoded = tokenizer(
        prompts,
        add_special_tokens=False,
        padding=True,
        return_tensors="pt",
    )
    device = next(model.parameters()).device
    input_ids = encoded.input_ids.to(device)
    attention_mask = encoded.attention_mask.to(device)
    token_positions = torch.arange(input_ids.shape[1], device=device).expand_as(input_ids)
    positions = token_positions.masked_fill(~attention_mask.bool(), -1).max(1).values
    batch = torch.arange(input_ids.shape[0], device=device)
    # A preceding multimodal pass may leave layer-local image-encoder masks.
    # Text prototypes must be a clean text-only forward, not a stale image route.
    for layer in model.model.layers:
        layer.self_attn._xmodal_mask = None
        layer.self_attn._xmodal_blocked_image_keys = None
    for method_name, method_args in (
        ("_set_visual_mask", (None,)),
        ("_set_delayed_vision_entry_mask", (None,)),
        ("_set_visual_bridge_mask", (None,)),
        ("_set_cross_modal_value_image_mask", (None,)),
        ("_set_mrope_positions", (None,)),
    ):
        method = getattr(model, method_name, None)
        if method is not None:
            method(*method_args)
    capture = LMPostBlockCapture(model)
    try:
        with torch.inference_mode(), torch.autocast("cuda", dtype=torch.bfloat16):
            model.model(
                input_ids=input_ids,
                attention_mask=attention_mask,
                use_cache=False,
                return_dict=True,
            )
        result = {"text_input": model.model.embed_tokens(input_ids)[batch, positions].float().cpu()}
        for layer in SELECTED_LAYERS:
            raw = capture.layers[layer - 1]
            if raw is None:
                raise RuntimeError(f"text capture missed LM layer {layer}")
            normalized = model.model.norm(raw)
            result[f"text_L{layer}"] = normalized[batch, positions].float().cpu()
        return result
    finally:
        capture.close()


class ExternalInterfaceCapture:
    def __init__(self, model: Any) -> None:
        tower = model.model.vision_model
        if not isinstance(tower, ArmCVisionEncoder):
            raise TypeError("external checkpoint does not contain an ARM-C tower")
        self.native: Tensor | None = None
        self.projected: Tensor | None = None
        self.connector: Tensor | None = None
        self.handles = [
            tower.student.distill_projection.register_forward_pre_hook(self._native_hook),
            tower.student.distill_projection.register_forward_hook(self._projected_hook),
            model.model.connector.register_forward_hook(self._connector_hook),
        ]

    def _native_hook(self, _module: Any, args: tuple[Any, ...]) -> None:
        if not args or not isinstance(args[0], Tensor):
            raise RuntimeError("ARM-C projection did not receive native states")
        self.native = args[0]

    def _projected_hook(self, _module: Any, _args: tuple[Any, ...], output: Any) -> None:
        if not isinstance(output, Tensor):
            raise RuntimeError("ARM-C projection did not return projected states")
        self.projected = output

    def _connector_hook(self, _module: Any, _args: tuple[Any, ...], output: Any) -> None:
        if not isinstance(output, Tensor):
            raise RuntimeError("connector did not return image-token states")
        self.connector = output

    def begin(self) -> None:
        self.native = None
        self.projected = None
        self.connector = None

    def close(self) -> None:
        for handle in self.handles:
            handle.remove()
        self.handles.clear()


def prepare_image_prompt(model: Any, processor: Any) -> Tensor:
    data_args = _data_args_from_config(model.config)
    return tokenizer_multimodal_token(
        data_args.image_token + "A photo of",
        processor.tokenizer,
        data_args,
        return_tensors="pt",
    ).to(model.device)


def capture_vlm_checkpoint(
    checkpoint: Path,
    kind: str,
    args: argparse.Namespace,
    manifest: dict[str, Any],
) -> dict[str, Any]:
    model, processor, model_info = load_model(str(checkpoint), bf16=True, device="cuda")
    model.eval().requires_grad_(False)
    is_external = model.model.vision_model is not None
    if (kind == "external") != is_external:
        raise ValueError(f"{checkpoint} does not match requested kind={kind}")
    prompt_ids = prepare_image_prompt(model, processor)
    lm_capture = LMPostBlockCapture(model)
    interface_capture = ExternalInterfaceCapture(model) if is_external else None
    features: dict[str, list[Tensor]] = {}
    observed_labels: list[Tensor] = []
    observed_indices: list[Tensor] = []
    try:
        with torch.inference_mode():
            for batch_index, (images, labels, indices) in enumerate(image_loader(args, manifest)):
                shared = prepare_siglip2_naflex_batch(
                    images.mul(255).round().to(torch.uint8), max_num_patches=256
                )
                shared = {
                    name: value.to(model.device, non_blocking=True)
                    for name, value in shared.items()
                }
                valid = shared["pixel_attention_mask"].bool()
                if is_external:
                    media = {
                        # encode_images_raw intentionally preserves the image
                        # input dtype through the tower and into the connector.
                        # Match the BF16 checkpoint so connector matmuls do not
                        # receive an accidental float32 tower output.
                        "images": shared["teacher_patches"].to(next(model.parameters()).dtype),
                        "pixel_attention_mask": valid,
                        "spatial_shapes": shared["spatial_shapes"],
                    }
                else:
                    media = {
                        "images": [
                            row[mask]
                            for row, mask in zip(shared["pixel_patches"], valid, strict=True)
                        ],
                        "image_position_ids": [
                            row[mask]
                            for row, mask in zip(shared["image_position_ids"], valid, strict=True)
                        ],
                    }
                batch_prompt = prompt_ids.unsqueeze(0).expand(images.shape[0], -1)
                if interface_capture is not None:
                    interface_capture.begin()
                prepared = prepare_backbone_batch(
                    model,
                    batch_prompt,
                    torch.ones_like(batch_prompt),
                    None,
                    media,
                )
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    output = run_prepared_backbone(model, prepared, lm_capture)
                if any(lm_capture.layers[layer - 1] is None for layer in SELECTED_LAYERS):
                    raise RuntimeError("failed to capture selected LM layers")
                for layer in SELECTED_LAYERS:
                    raw = lm_capture.layers[layer - 1]
                    assert raw is not None
                    normalized = (
                        output.last_hidden_state
                        if layer == len(lm_capture.layers)
                        else model.model.norm(raw)
                    )
                    rows = []
                    for row, mask in zip(normalized, prepared.image_mask, strict=True):
                        rows.append(row[mask].mean(0))
                    append_feature(features, f"lm_L{layer}", torch.stack(rows))
                if interface_capture is not None:
                    if (
                        interface_capture.native is None
                        or interface_capture.projected is None
                        or interface_capture.connector is None
                    ):
                        raise RuntimeError("external interface hooks did not fire")
                    append_feature(
                        features,
                        "tower_native",
                        masked_mean(interface_capture.native, valid),
                    )
                    append_feature(
                        features,
                        "tower_projected",
                        masked_mean(interface_capture.projected, valid),
                    )
                    append_feature(
                        features,
                        "connector",
                        masked_mean(interface_capture.connector, valid),
                    )
                observed_labels.append(labels)
                observed_indices.append(indices)
                print(
                    f"[{kind}:{checkpoint.name}] batch {batch_index + 1}/"
                    f"{math.ceil(len(manifest['rows']) / args.batch_size)}",
                    flush=True,
                )
        class_names = [row["class_name"] for row in manifest["rows"][:: args.images_per_class]]
        local_text = text_prototypes(model, processor.tokenizer, class_names)
        return {
            "checkpoint": str(checkpoint.resolve()),
            "weights_sha256": sha256(checkpoint / "model.safetensors"),
            "kind": kind,
            "model_info": model_info,
            "labels": torch.cat(observed_labels),
            "indices": torch.cat(observed_indices),
            "features": {name: torch.cat(parts) for name, parts in features.items()},
            "local_text": {name: value.half() for name, value in local_text.items()},
        }
    finally:
        lm_capture.close()
        if interface_capture is not None:
            interface_capture.close()
        del model, processor
        gc.collect()
        torch.cuda.empty_cache()


def capture_stage1(
    checkpoint: Path,
    args: argparse.Namespace,
    manifest: dict[str, Any],
) -> dict[str, Any]:
    encoder = ArmCVisionEncoder.from_stage1_checkpoint(checkpoint)
    encoder = encoder.to(device="cuda", dtype=torch.bfloat16).eval().requires_grad_(False)
    parts = []
    labels = []
    indices = []
    with torch.inference_mode():
        for batch_index, (images, batch_labels, batch_indices) in enumerate(
            image_loader(args, manifest)
        ):
            shared = prepare_siglip2_naflex_batch(
                images.mul(255).round().to(torch.uint8), max_num_patches=256
            )
            shared = {name: value.cuda(non_blocking=True) for name, value in shared.items()}
            valid = shared["pixel_attention_mask"].bool()
            with torch.autocast("cuda", dtype=torch.bfloat16):
                hidden = encoder.student._encode(
                    shared["pixel_patches"], shared["mrope_coords"], valid
                )
            if not isinstance(hidden, Tensor):
                raise RuntimeError("Stage-1 encoder unexpectedly returned intermediate states")
            projected = encoder.student.distill_projection(hidden).masked_fill(~valid[..., None], 0)
            parts.append(
                {
                    "stage1_native": masked_mean(hidden, valid).half().cpu(),
                    "stage1_projected": masked_mean(projected, valid).half().cpu(),
                }
            )
            labels.append(batch_labels)
            indices.append(batch_indices)
            print(
                f"[stage1] batch {batch_index + 1}/"
                f"{math.ceil(len(manifest['rows']) / args.batch_size)}",
                flush=True,
            )
    result = {
        "checkpoint": str(checkpoint.resolve()),
        "weights_sha256": sha256(checkpoint / "model.safetensors"),
        "kind": "stage1",
        "labels": torch.cat(labels),
        "indices": torch.cat(indices),
        "features": {
            site: torch.cat([part[site] for part in parts])
            for site in ("stage1_native", "stage1_projected")
        },
    }
    del encoder
    gc.collect()
    torch.cuda.empty_cache()
    return result


def feature_protocol(args: argparse.Namespace, manifest_hash: str) -> dict[str, Any]:
    return {
        "manifest_sha256": manifest_hash,
        "selected_layers": list(SELECTED_LAYERS),
        "image_geometry": "Resize-256 + center-crop-224, shared SigLIP2 NaFlex patch16/max256",
        "pooling": (
            "mean over valid token rows: tower_native uses ARM-C final native norm; "
            "tower_projected uses its learned 1152-d distill projection; connector uses its "
            "direct LM-entry output; LM sites use checkpoint final RMSNorm"
        ),
        "text_prototype": "last token of text-only prompt 'A photo of a {first ImageNet class name}'",
    }


def extract_all(args: argparse.Namespace, manifest: dict[str, Any], manifest_hash: str) -> None:
    feature_dir = args.output_dir / "features"
    feature_dir.mkdir(parents=True, exist_ok=True)
    protocol = feature_protocol(args, manifest_hash)

    jobs = [("stage1", 12520, args.stage1_checkpoint)]
    jobs.extend(
        ("external", step, args.external_run / f"checkpoint-{step}") for step in args.external_steps
    )
    jobs.extend(
        ("native", step, args.native_run / f"checkpoint-{step}") for step in args.native_steps
    )
    for kind, step, checkpoint in jobs:
        if not checkpoint.is_dir():
            raise FileNotFoundError(checkpoint)
        output = feature_dir / f"{kind}-step{step}.pt"
        if output.is_file():
            existing = torch.load(output, map_location="cpu", weights_only=False)
            if existing.get("protocol") != protocol:
                raise ValueError(f"existing feature protocol mismatch: {output}")
            print(f"reuse {output}", flush=True)
            continue
        payload = (
            capture_stage1(checkpoint, args, manifest)
            if kind == "stage1"
            else capture_vlm_checkpoint(checkpoint, kind, args, manifest)
        )
        payload["step"] = step
        payload["protocol"] = protocol
        atomic_torch(output, payload)
        print(f"saved {output}", flush=True)


def normalized(features: Tensor) -> Tensor:
    return F.normalize(features.float(), dim=-1)


def centered_linear_cka(left: Tensor, right: Tensor) -> float:
    if left.ndim != 2 or right.ndim != 2 or left.shape[0] != right.shape[0]:
        raise ValueError("CKA inputs must be sample matrices with equal row counts")
    x = left.float() - left.float().mean(0, keepdim=True)
    y = right.float() - right.float().mean(0, keepdim=True)
    numerator = (x.T @ y).square().sum()
    denominator = ((x.T @ x).square().sum() * (y.T @ y).square().sum()).sqrt()
    return float(numerator / denominator.clamp_min(1.0e-30))


def rankdata(value: Tensor) -> Tensor:
    sorted_value, order = value.sort()
    _, counts = torch.unique_consecutive(sorted_value, return_counts=True)
    ends = counts.cumsum(0)
    starts = ends - counts
    average = (starts + ends - 1).float() / 2
    sorted_ranks = torch.repeat_interleave(average, counts)
    ranks = torch.empty_like(order, dtype=torch.float32)
    ranks[order] = sorted_ranks
    return ranks


def class_rsa(image_centroids: Tensor, text_prototypes_value: Tensor) -> float:
    image_similarity = normalized(image_centroids) @ normalized(image_centroids).T
    text_similarity = normalized(text_prototypes_value) @ normalized(text_prototypes_value).T
    upper = torch.triu_indices(image_similarity.shape[0], image_similarity.shape[0], offset=1)
    x = rankdata(image_similarity[upper[0], upper[1]])
    y = rankdata(text_similarity[upper[0], upper[1]])
    x = x - x.mean()
    y = y - y.mean()
    return float((x * y).sum() / (x.norm() * y.norm()).clamp_min(1.0e-30))


def class_centroids(features: Tensor, labels: Tensor, classes: int) -> Tensor:
    return torch.stack([features[labels == label].float().mean(0) for label in range(classes)])


def nearest_centroid_metrics(
    features: Tensor,
    labels: Tensor,
    fit_mask: Tensor,
    classes: int,
) -> dict[str, float]:
    fit_features = normalized(features[fit_mask])
    fit_labels = labels[fit_mask]
    eval_features = normalized(features[~fit_mask])
    eval_labels = labels[~fit_mask]
    centroids = normalized(class_centroids(fit_features, fit_labels, classes))
    prediction = (eval_features @ centroids.T).argmax(1)
    similarities = eval_features @ fit_features.T
    neighbors = similarities.topk(min(5, fit_features.shape[0]), dim=1).indices
    votes = F.one_hot(fit_labels[neighbors], num_classes=classes).sum(1)
    knn_prediction = votes.argmax(1)
    return {
        "nearest_centroid_top1": float((prediction == eval_labels).float().mean()),
        "knn5_top1": float((knn_prediction == eval_labels).float().mean()),
    }


def spectrum_metrics(features: Tensor) -> dict[str, float]:
    values = features.float() - features.float().mean(0, keepdim=True)
    singular = torch.linalg.svdvals(values)
    variance = singular.square()
    probability = variance / variance.sum().clamp_min(1.0e-30)
    positive = probability > torch.finfo(probability.dtype).eps
    entropy_rank = torch.exp(-(probability[positive] * probability[positive].log()).sum())
    participation = variance.sum().square() / variance.square().sum().clamp_min(1.0e-30)
    unit = normalized(features)
    count = unit.shape[0]
    pairwise_cosine = (unit.sum(0).square().sum() - count) / max(count * (count - 1), 1)
    return {
        "entropy_effective_rank": float(entropy_rank),
        "participation_ratio": float(participation),
        "mean_pairwise_cosine": float(pairwise_cosine),
    }


def scatter_ratio(features: Tensor, labels: Tensor, classes: int) -> float:
    values = features.float()
    centroids = class_centroids(values, labels, classes)
    global_mean = values.mean(0)
    between = (centroids - global_mean).square().sum(1).mean()
    within = torch.stack(
        [
            (values[labels == label] - centroids[label]).square().sum(1).mean()
            for label in range(classes)
        ]
    ).mean()
    return float(between / within.clamp_min(1.0e-30))


def residual_text_top1(image_centroids: Tensor, text: Tensor) -> float | None:
    if image_centroids.shape[1] != text.shape[1]:
        return None
    prediction = (normalized(image_centroids) @ normalized(text).T).argmax(1)
    expected = torch.arange(image_centroids.shape[0], device=prediction.device)
    return float((prediction == expected).float().mean())


def procrustes_map(
    source: Tensor, target: Tensor, fit_mask: Tensor
) -> tuple[Tensor, Tensor, Tensor]:
    x = source.float()
    y = target.float()
    source_mean = x[fit_mask].mean(0, keepdim=True)
    target_mean = y[fit_mask].mean(0, keepdim=True)
    u, _, vh = torch.linalg.svd(
        (x[fit_mask] - source_mean).T @ (y[fit_mask] - target_mean),
        full_matrices=False,
    )
    return u @ vh, source_mean, target_mean


def load_feature_files(args: argparse.Namespace) -> dict[str, dict[int, dict[str, Any]]]:
    result: dict[str, dict[int, dict[str, Any]]] = {"stage1": {}, "external": {}, "native": {}}
    for kind, steps in (
        ("stage1", (12520,)),
        ("external", args.external_steps),
        ("native", args.native_steps),
    ):
        for step in steps:
            path = args.output_dir / "features" / f"{kind}-step{step}.pt"
            if not path.is_file():
                raise FileNotFoundError(path)
            result[kind][step] = torch.load(path, map_location="cpu", weights_only=False)
    return result


def analyze(args: argparse.Namespace, manifest: dict[str, Any], manifest_hash: str) -> None:
    data = load_feature_files(args)
    labels = data["stage1"][12520]["labels"].long().cuda()
    indices = data["stage1"][12520]["indices"].long()
    if not torch.equal(indices, torch.arange(indices.numel())):
        raise ValueError("feature extraction changed manifest order")
    fit_mask = torch.tensor(
        [row["split"] == "fit" for row in manifest["rows"]], dtype=torch.bool, device="cuda"
    )
    class_names = [row["class_name"] for row in manifest["rows"][:: args.images_per_class]]
    synsets = [row["synset"] for row in manifest["rows"][:: args.images_per_class]]
    stage1 = data["stage1"][12520]["features"]["stage1_native"].cuda()
    final_external = data["external"][args.external_steps[-1]]["features"]["lm_L28"].cuda()

    from transformers import AutoModelForCausalLM, AutoTokenizer

    base = (
        AutoModelForCausalLM.from_pretrained(
            "Qwen/Qwen3-0.6B", torch_dtype=torch.bfloat16, attn_implementation="sdpa"
        )
        .cuda()
        .eval()
        .requires_grad_(False)
    )
    tokenizer = AutoTokenizer.from_pretrained("Qwen/Qwen3-0.6B")
    base_text = {
        name: value.cuda() for name, value in text_prototypes(base, tokenizer, class_names).items()
    }
    del base, tokenizer
    gc.collect()
    torch.cuda.empty_cache()

    rows = []
    l28_features: dict[str, Tensor] = {}
    for kind in ("stage1", "external", "native"):
        for step, payload in data[kind].items():
            if not torch.equal(payload["labels"].long(), labels.cpu()) or not torch.equal(
                payload["indices"].long(), indices
            ):
                raise ValueError(f"sample alignment differs for {kind} step {step}")
            for site, feature_cpu in payload["features"].items():
                feature = feature_cpu.cuda()
                image_centroids = class_centroids(feature, labels, args.classes)
                local_text = None
                if kind != "stage1":
                    text_key = (
                        "text_L28"
                        if site in {"tower_native", "tower_projected"}
                        else "text_input"
                        if site == "connector"
                        else f"text_L{int(site.removeprefix('lm_L'))}"
                    )
                    local_text = payload["local_text"][text_key].cuda()
                base_text_key = (
                    "text_L28"
                    if site
                    in {
                        "stage1_native",
                        "stage1_projected",
                        "tower_native",
                        "tower_projected",
                    }
                    else "text_input"
                    if site == "connector"
                    else f"text_L{int(site.removeprefix('lm_L'))}"
                )
                metrics = {
                    **nearest_centroid_metrics(feature, labels, fit_mask, args.classes),
                    **spectrum_metrics(feature),
                    "between_within_ratio": scatter_ratio(feature, labels, args.classes),
                    "cka_to_stage1": centered_linear_cka(feature, stage1),
                    "cka_to_final_external_L28": centered_linear_cka(feature, final_external),
                    "class_rsa_to_base_text": class_rsa(image_centroids, base_text[base_text_key]),
                    "class_rsa_to_local_text": (
                        class_rsa(image_centroids, local_text) if local_text is not None else None
                    ),
                    "residual_text_top1": (
                        residual_text_top1(image_centroids, local_text)
                        if local_text is not None
                        else None
                    ),
                }
                rows.append({"kind": kind, "step": step, "site": site, **metrics})
                if site == "lm_L28":
                    l28_features[f"{kind}:{step}"] = feature

    keys = [f"external:{step}" for step in args.external_steps]
    external_cka = [
        [centered_linear_cka(l28_features[left], l28_features[right]) for right in keys]
        for left in keys
    ]
    external_text_l28 = {
        f"external:{step}": data["external"][step]["local_text"]["text_L28"].float()
        for step in args.external_steps
    }
    external_text_cka = [
        [centered_linear_cka(external_text_l28[left], external_text_l28[right]) for right in keys]
        for left in keys
    ]

    target = l28_features[f"external:{args.external_steps[-1]}"]
    mapped_centroids = {}
    mapped_text = {}
    for key, value in l28_features.items():
        rotation, source_mean, target_mean = procrustes_map(value, target, fit_mask)
        mapped = (value[~fit_mask].float() - source_mean) @ rotation + target_mean
        mapped_centroids[key] = class_centroids(mapped, labels[~fit_mask], args.classes)
        kind, step_value = key.split(":", 1)
        payload = data[kind][int(step_value)]
        if kind == "external":
            text = payload["local_text"]["text_L28"].cuda().float()
            mapped_text[key] = (text - source_mean) @ rotation + target_mean
    target_centroids = mapped_centroids[f"external:{args.external_steps[-1]}"]
    target_center = target_centroids.mean(0, keepdim=True)
    _, _, vh = torch.linalg.svd(target_centroids - target_center, full_matrices=False)
    basis = vh[:2].T
    pca_coordinates = {
        key: ((value - target_center) @ basis).cpu().tolist()
        for key, value in mapped_centroids.items()
    }
    text_pca_coordinates = {
        key: ((value - target_center) @ basis).cpu().tolist() for key, value in mapped_text.items()
    }

    result = {
        "protocol": {
            **feature_protocol(args, manifest_hash),
            "stage1_checkpoint": str(args.stage1_checkpoint.resolve()),
            "external_run": str(args.external_run.resolve()),
            "native_run": str(args.native_run.resolve()),
            "external_steps": list(args.external_steps),
            "native_steps": list(args.native_steps),
            "classes": args.classes,
            "images_per_class": args.images_per_class,
            "fit_per_class": args.fit_per_class,
            "eval_per_class": args.images_per_class - args.fit_per_class,
            "nearest_centroid": "cosine centroids fit on disjoint fit images",
            "knn": "cosine k=5 over the same disjoint fit images",
            "cka": "centered linear CKA over all balanced-subset images",
            "rsa": "Spearman correlation of upper-triangle class-centroid cosine RDMs",
            "pca": (
                "diagnostic only: each L28 checkpoint is orthogonally aligned to final External "
                "on fit images; one PCA basis is fit on final External eval class centroids"
            ),
        },
        "classes": [
            {"index": index, "synset": synset, "name": name}
            for index, (synset, name) in enumerate(zip(synsets, class_names, strict=True))
        ],
        "metrics": rows,
        "external_l28_cka": {"keys": keys, "matrix": external_cka},
        "external_text_l28_cka": {"keys": keys, "matrix": external_text_cka},
        "aligned_pca": pca_coordinates,
        "aligned_text_pca": text_pca_coordinates,
    }
    atomic_json(args.output_dir / "caption_manifold_trajectory_data.json", result)
    plot_main(result, args.output_dir / "caption_manifold_trajectory.png")
    plot_pca(result, args.output_dir / "caption_manifold_aligned_pca.png")


def plot_main(data: dict[str, Any], output: Path) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import numpy as np
    from matplotlib.ticker import FuncFormatter

    rows = data["metrics"]
    external = [row for row in rows if row["kind"] == "external"]
    native = [row for row in rows if row["kind"] == "native" and row["site"] == "lm_L28"]
    background = "#fffdfb"
    colors = {
        "tower_native": "#7251b5",
        "tower_projected": "#9c78c4",
        "connector": "#f28e2b",
        "lm_L1": "#37a6a6",
        "lm_L15": "#4e79a7",
        "lm_L28": "#e15759",
    }
    labels = {
        "tower_native": "ARM-C native",
        "tower_projected": "Tower projected output",
        "connector": "Connector / LM entry",
        "lm_L1": "LM L1",
        "lm_L15": "LM L15",
        "lm_L28": "LM L28",
    }
    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 11,
            "axes.titleweight": "bold",
            "axes.edgecolor": "#b8b0ba",
            "axes.labelcolor": "#29242d",
            "xtick.color": "#514a54",
            "ytick.color": "#514a54",
        }
    )
    figure = plt.figure(figsize=(12, 8.5), facecolor=background)
    grid = figure.add_gridspec(2, 2, height_ratios=(1.0, 0.86), hspace=0.42, wspace=0.28)
    site_axis = figure.add_subplot(grid[0, 0], facecolor=background)
    phase_axis = figure.add_subplot(grid[0, 1], facecolor=background)
    heat_axis = figure.add_subplot(grid[1, :], facecolor=background)

    for site in colors:
        values = sorted(
            (row for row in external if row["site"] == site), key=lambda row: row["step"]
        )
        site_axis.plot(
            [row["step"] for row in values],
            [100 * row["nearest_centroid_top1"] for row in values],
            color=colors[site],
            linewidth=2.3,
            marker="o",
            markersize=5.5,
            label=labels[site],
        )
    for site, text, offset, vertical_alignment in (
        ("stage1_native", "Stage-1 native anchor", 3, "bottom"),
        ("stage1_projected", "Stage-1 projected anchor", -3, "top"),
    ):
        stage1 = next(row for row in rows if row["kind"] == "stage1" and row["site"] == site)
        anchor = 100 * stage1["nearest_centroid_top1"]
        site_axis.axhline(anchor, color="#8f8793", linestyle=(0, (2, 2)), linewidth=1.2)
        site_axis.annotate(
            text,
            xy=(0.015, anchor),
            xycoords=site_axis.get_yaxis_transform(),
            xytext=(0, offset),
            textcoords="offset points",
            color="#716a74",
            fontsize=7.5,
            ha="left",
            va=vertical_alignment,
        )
    site_axis.text(
        0.015,
        0.02,
        "Stage-1 anchors are not composed LM step 0",
        transform=site_axis.transAxes,
        fontsize=7.3,
        color="#716a74",
    )
    site_axis.set_title("A   Where does the transient loss begin?", loc="left", fontsize=13)
    site_axis.set_xlabel("Caption-training step")
    site_axis.set_ylabel("100-way nearest-centroid top-1 (%)")
    site_axis.xaxis.set_major_formatter(
        FuncFormatter(lambda value, _position: "0" if value == 0 else f"{value / 1000:g}k")
    )
    site_axis.grid(axis="y", color="#ded8de", linewidth=0.7, alpha=0.7)
    site_axis.legend(
        loc="lower right",
        frameon=False,
        fontsize=8.7,
        ncol=2,
        handlelength=2.2,
        columnspacing=1.0,
    )

    for values, color, symbol, name in (
        (
            sorted(
                (row for row in external if row["site"] == "lm_L28"), key=lambda row: row["step"]
            ),
            "#00a9d6",
            "circle",
            "External + CE · L28",
        ),
        (
            sorted(native, key=lambda row: row["step"]),
            "#69b34c",
            "diamond",
            "Native distill + CE · L28",
        ),
    ):
        x = np.asarray([row["cka_to_stage1"] for row in values])
        y = np.asarray([row["class_rsa_to_base_text"] for row in values])
        for start, end in zip(range(len(values) - 1), range(1, len(values)), strict=True):
            phase_axis.annotate(
                "",
                xy=(x[end], y[end]),
                xytext=(x[start], y[start]),
                arrowprops=dict(arrowstyle="->", color=color, lw=1.6, alpha=0.8),
            )
        marker = "o" if symbol == "circle" else "D"
        phase_axis.scatter(
            x,
            y,
            s=[35 + 130 * row["nearest_centroid_top1"] for row in values],
            color=color,
            edgecolor="white",
            linewidth=0.8,
            marker=marker,
            zorder=3,
            label=name,
        )
        if symbol == "diamond":
            phase_axis.annotate(
                "1k–22.7k",
                (float(x.mean()), float(y.mean())),
                xytext=(6, 0),
                textcoords="offset points",
                fontsize=8,
                color=color,
                va="center",
            )
        else:
            for index, row in enumerate(values):
                if row["step"] not in {100, 1000, 3000, 5000, 10000, 22667}:
                    continue
                label = f"{row['step'] / 1000:g}k" if row["step"] >= 1000 else str(row["step"])
                phase_axis.annotate(
                    label,
                    (x[index], y[index]),
                    xytext=(3, 5),
                    textcoords="offset points",
                    fontsize=8,
                    color=color,
                )
    phase_axis.set_title("B   Visual–text geometry trajectory", loc="left", fontsize=13)
    phase_axis.set_xlabel("Similarity to Stage-1 visual geometry (CKA)")
    phase_axis.set_ylabel("Alignment to fixed text-label geometry (RSA)")
    phase_axis.grid(color="#ded8de", linewidth=0.7, alpha=0.7)
    phase_axis.legend(loc="best", frameon=False, fontsize=9)
    phase_axis.text(
        0.02,
        0.02,
        "marker area = held-out class separability",
        transform=phase_axis.transAxes,
        fontsize=8,
        color="#716a74",
    )

    heatmap = data["external_l28_cka"]
    tick = [key.split(":", 1)[1] for key in heatmap["keys"]]
    matrix = np.asarray(heatmap["matrix"])
    image = heat_axis.imshow(
        matrix,
        vmin=0,
        vmax=1,
        cmap=matplotlib.colors.LinearSegmentedColormap.from_list(
            "trajectory_cka", ["#f7f3f0", "#81c3d7", "#16425b"]
        ),
        aspect="auto",
        interpolation="nearest",
    )
    heat_axis.set_xticks(range(len(tick)), tick, fontsize=8)
    heat_axis.set_yticks(range(len(tick)), tick, fontsize=8)
    heat_axis.set_xlabel("Checkpoint step")
    heat_axis.set_ylabel("Checkpoint step")
    heat_axis.set_title(
        "C   Pairwise External L28 geometry across training", loc="left", fontsize=13
    )
    if len(tick) <= 10:
        for row_index in range(len(tick)):
            for column_index in range(len(tick)):
                value = matrix[row_index, column_index]
                heat_axis.text(
                    column_index,
                    row_index,
                    f"{value:.2f}",
                    ha="center",
                    va="center",
                    fontsize=6.8,
                    color="white" if value > 0.62 else "#29242d",
                )
    colorbar = figure.colorbar(image, ax=heat_axis, fraction=0.025, pad=0.025)
    colorbar.set_label("centered linear CKA")

    figure.suptitle(
        "Where does External + CE’s transient visual-semantic dip occur?",
        x=0.06,
        y=0.975,
        ha="left",
        fontsize=20,
        fontweight="bold",
        color="#29242d",
    )
    figure.text(
        0.06,
        0.018,
        (
            "Balanced ImageNet: 100 classes × 20 images; 15 fit / 5 held out per class. "
            "CKA/RSA are rotation-invariant; marker size encodes held-out class separability.\n"
            "Single checkpoints/seed; diagnostic recipe comparison, not an architecture-only causal ablation."
        ),
        ha="left",
        va="bottom",
        fontsize=7.5,
        color="#716a74",
    )
    figure.subplots_adjust(left=0.07, right=0.94, top=0.91, bottom=0.115)
    figure.savefig(output, dpi=200, facecolor=background)
    plt.close(figure)


def plot_pca(data: dict[str, Any], output: Path) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import numpy as np

    classes = data["classes"]
    coordinates = data["aligned_pca"]
    text_coordinates = data["aligned_text_pca"]
    external_steps = data["protocol"]["external_steps"]
    requested_steps = [external_steps[0], 3000, external_steps[-1]]
    selected_steps = []
    for step in requested_steps:
        if f"external:{step}" in coordinates and step not in selected_steps:
            selected_steps.append(step)
    familiar = {synset for synset in FAMILIAR_SYNSETS}
    palette = [
        "#e15759",
        "#4e79a7",
        "#59a14f",
        "#f28e2b",
        "#b07aa1",
        "#76b7b2",
        "#edc948",
        "#ff9da7",
        "#9c755f",
        "#2f4b7c",
        "#665191",
        "#a05195",
    ]
    highlighted = [row for row in classes if row["synset"] in familiar]
    color_of = {
        row["index"]: palette[index % len(palette)] for index, row in enumerate(highlighted)
    }
    background = "#fffdfb"
    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 11,
            "axes.titleweight": "bold",
            "axes.edgecolor": "#b8b0ba",
            "axes.labelcolor": "#29242d",
            "xtick.color": "#514a54",
            "ytick.color": "#514a54",
        }
    )
    figure, axes = plt.subplots(1, 2, figsize=(12.5, 6.5), facecolor=background)
    label_offsets = {
        0: {
            "goldfish": (5, -6),
            "kite": (5, 7),
            "fire engine": (5, 6),
            "lifeboat": (5, -6),
        },
        1: {
            "goldfish": (5, 4),
            "zebra": (5, -5),
            "fire engine": (5, -6),
            "lifeboat": (5, 6),
            "kite": (5, -6),
            "volcano": (5, 6),
        },
    }
    all_selected = []
    for source in (coordinates, text_coordinates):
        for step in selected_steps:
            all_selected.extend(source[f"external:{step}"])
    all_selected_array = np.asarray(all_selected)
    x_min, y_min = all_selected_array.min(0)
    x_max, y_max = all_selected_array.max(0)
    x_margin = max((x_max - x_min) * 0.08, 0.1)
    y_margin = max((y_max - y_min) * 0.08, 0.1)

    for axis_index, (axis, coordinate_source, title) in enumerate(
        zip(
            axes,
            (coordinates, text_coordinates),
            (
                "A   Held-out External L28 image class centroids",
                "B   Text prototypes under image-derived alignment",
            ),
            strict=True,
        )
    ):
        axis.set_facecolor(background)
        for step in selected_steps:
            values = np.asarray(coordinate_source[f"external:{step}"])
            gray = [index for index in range(len(values)) if index not in color_of]
            axis.scatter(
                values[gray, 0],
                values[gray, 1],
                s=7,
                color="#8f8793",
                alpha=0.12,
                linewidth=0,
            )
        for class_row in highlighted:
            index = class_row["index"]
            values = np.asarray(
                [coordinate_source[f"external:{step}"][index] for step in selected_steps]
            )
            marker_sizes = [9 + 4 * step for step in range(len(values))]
            axis.plot(values[:, 0], values[:, 1], color=color_of[index], linewidth=1.25, alpha=0.9)
            for point_index, (point, size) in enumerate(zip(values, marker_sizes, strict=True)):
                marker = "*" if point_index == len(values) - 1 and len(values) > 1 else "o"
                axis.scatter(
                    point[0],
                    point[1],
                    s=size**2 / 3,
                    color=color_of[index] if point_index else background,
                    edgecolor=color_of[index],
                    linewidth=1.0,
                    marker=marker,
                    zorder=3,
                )
            axis.annotate(
                class_row["name"],
                values[-1],
                xytext=label_offsets[axis_index].get(class_row["name"], (4, 0)),
                textcoords="offset points",
                fontsize=7.3,
                color=color_of[index],
                ha="left",
                va="center",
            )
        axis.set_title(title, loc="left", fontsize=12.5)
        axis.set_xlabel("Final-External PCA axis 1")
        axis.set_ylabel("Final-External PCA axis 2")
        axis.set_xlim(x_min - x_margin, x_max + x_margin)
        axis.set_ylim(y_min - y_margin, y_max + y_margin)
        axis.grid(color="#ded8de", linewidth=0.65, alpha=0.6)

    figure.suptitle(
        "Image and text geometry in one held-out, aligned coordinate system",
        x=0.055,
        y=0.975,
        ha="left",
        fontsize=19,
        fontweight="bold",
        color="#29242d",
    )
    figure.text(
        0.055,
        0.92,
        (
            f"open circle = {selected_steps[0]} · intermediate = "
            f"{selected_steps[len(selected_steps) // 2]} · star = {selected_steps[-1]} · "
            "gray = other classes"
        ),
        ha="left",
        fontsize=9.5,
        color="#716a74",
    )
    figure.text(
        0.055,
        0.018,
        (
            "Diagnostic visualization only. Orthogonal maps are fit on disjoint images; "
            "all displayed centroids use held-out images.\n"
            "One PCA basis is fit once on final External. Text arrows show relative visual–text "
            f"orientation, not text-only drift (text CKA to step 100 ≥ "
            f"{min(row[0] for row in data['external_text_l28_cka']['matrix']):.2f})."
        ),
        ha="left",
        va="bottom",
        fontsize=7.5,
        color="#716a74",
    )
    figure.subplots_adjust(left=0.07, right=0.96, top=0.86, bottom=0.13, wspace=0.23)
    figure.savefig(output, dpi=200, facecolor=background)
    plt.close(figure)


def main() -> None:
    args = parse_args()
    if not torch.cuda.is_available():
        raise RuntimeError("checkpoint-manifold trajectory analysis requires CUDA")
    if not 2 <= args.fit_per_class < args.images_per_class <= 50:
        raise ValueError("require 2 <= fit-per-class < images-per-class <= 50")
    if min(args.batch_size, args.workers + 1) <= 0:
        raise ValueError("batch-size and workers must be non-negative/positive")
    args.output_dir.mkdir(parents=True, exist_ok=True)
    manifest_path = args.output_dir / "balanced_imagenet_manifest.json"
    if manifest_path.is_file():
        manifest = json.loads(manifest_path.read_text())
    else:
        manifest = build_manifest(args)
        atomic_json(manifest_path, manifest)
    manifest_hash = sha256(manifest_path)
    if not args.analyze_only:
        extract_all(args, manifest, manifest_hash)
    analyze(args, manifest, manifest_hash)
    print((args.output_dir / "caption_manifold_trajectory_data.json").resolve())


if __name__ == "__main__":
    main()
