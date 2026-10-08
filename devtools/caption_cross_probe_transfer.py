"""Cross-apply full-ImageNet probes between external and integrated ARM-C models.

Both frozen caption checkpoints have independently trained ImageNet probes with
high within-model accuracy.  This audit swaps those probe readouts without
retraining them.  It evaluates both the readout exactly as trained and a
label-free calibration control that replaces only the source BatchNorm mean and
variance with exact target-validation moments.  If within-model accuracy stays
high but both transfer variants collapse, the models retain semantic information
in incompatible coordinates rather than sharing one directly usable code.

Only vector representations are used here: mean image value content before Text
Q selection, the actual text-query image message, and the resulting text hidden
state.  The VLMs and classifier weights are frozen throughout.
"""

from __future__ import annotations

import argparse
import gc
import hashlib
import json
from pathlib import Path
from typing import Any

import torch
import torch.nn.functional as F
from imagenet_attention_bridge_probe import BridgeProbeHeads, FrozenBridgeBackbone
from imagenet_vision_distill_probe import ImageNetDataset, build_transform, imagenet_layout

LAYERS = (1, 8, 15, 22, 28)
KINDS = ("value_available", "image_message", "text_hidden")
NAMES = tuple(f"{kind}_{layer:02d}" for layer in LAYERS for kind in KINDS)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--external-checkpoint", type=Path, required=True)
    parser.add_argument("--integrated-checkpoint", type=Path, required=True)
    parser.add_argument("--external-probe-state", type=Path, required=True)
    parser.add_argument("--integrated-probe-state", type=Path, required=True)
    parser.add_argument("--imagenet-root", type=Path, default=Path("/gpfs/datasets/imagenet"))
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--val-samples", type=int, default=50_000)
    return parser.parse_args()


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(8 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def load_heads(path: Path, device: torch.device) -> tuple[BridgeProbeHeads, dict[str, Any]]:
    payload = torch.load(path, map_location="cpu", weights_only=False)
    if int(payload.get("epoch", -1)) != 1:
        raise ValueError(f"expected a completed one-epoch probe state: {path}")
    heads = BridgeProbeHeads(NAMES, dimension=1024, classes=1000, seed=0)
    prefixes = tuple(f"probes.{name}." for name in NAMES)
    state = {key: value for key, value in payload["heads"].items() if key.startswith(prefixes)}
    heads.load_state_dict(state, strict=True)
    return heads.to(device).eval().requires_grad_(False), payload["protocol"]


def empty_counts(device: torch.device) -> dict[str, torch.Tensor]:
    return {name: torch.zeros(3, dtype=torch.long, device=device) for name in NAMES}


def update_counts(
    counts: dict[str, torch.Tensor], logits: dict[str, torch.Tensor], labels: torch.Tensor
) -> None:
    for name, value in logits.items():
        counts[name][0] += (value.argmax(1) == labels).sum()
        counts[name][1] += (value.topk(5, dim=1).indices == labels[:, None]).any(1).sum()
        counts[name][2] += labels.numel()


def serialize_counts(counts: dict[str, torch.Tensor]) -> dict[str, dict[str, float]]:
    return {
        name: {
            "top1": float(value[0] / value[2]),
            "top5": float(value[1] / value[2]),
            "samples": int(value[2]),
        }
        for name, value in counts.items()
    }


def target_moments(
    sums: dict[str, torch.Tensor],
    square_sums: dict[str, torch.Tensor],
    count: int,
    device: torch.device,
) -> dict[str, tuple[torch.Tensor, torch.Tensor]]:
    result = {}
    for name in NAMES:
        mean = (sums[name] / count).to(device=device, dtype=torch.float32)
        variance = (square_sums[name] / count).to(device=device, dtype=torch.float32)
        variance = (variance - mean.square()).clamp_min(0)
        result[name] = (mean, variance)
    return result


def calibrated_logits(
    heads: BridgeProbeHeads,
    features: dict[str, torch.Tensor],
    moments: dict[str, tuple[torch.Tensor, torch.Tensor]],
) -> dict[str, torch.Tensor]:
    result = {}
    for name in NAMES:
        probe = heads.probes[name]
        if not isinstance(probe, torch.nn.Sequential) or len(probe) != 2:
            raise TypeError(f"expected a BatchNorm+Linear vector probe for {name}")
        norm, classifier = probe
        if not isinstance(norm, torch.nn.BatchNorm1d) or not isinstance(
            classifier, torch.nn.Linear
        ):
            raise TypeError(f"unexpected vector-probe modules for {name}")
        mean, variance = moments[name]
        standardized = (features[name].float() - mean) * torch.rsqrt(variance + norm.eps)
        result[name] = F.linear(standardized, classifier.weight, classifier.bias)
    return result


def evaluate_direction(
    label: str,
    target_checkpoint: Path,
    own_state: Path,
    foreign_state: Path,
    loader: Any,
    device: torch.device,
) -> dict[str, Any]:
    own_heads, own_protocol = load_heads(own_state, device)
    foreign_heads, foreign_protocol = load_heads(foreign_state, device)
    backbone = FrozenBridgeBackbone(target_checkpoint, device)
    expected_target_sha = own_protocol["weights_sha256"]
    if str(Path(own_protocol["checkpoint"]).resolve()) != str(target_checkpoint.resolve()):
        raise ValueError(f"own probe state does not belong to target {target_checkpoint}")
    if sha256(target_checkpoint / "model.safetensors") != expected_target_sha:
        raise ValueError(f"target checkpoint weights disagree with own probe protocol: {label}")

    own_counts = empty_counts(device)
    direct_counts = empty_counts(device)
    sums = {name: torch.zeros(1024, dtype=torch.float64) for name in NAMES}
    square_sums = {name: torch.zeros(1024, dtype=torch.float64) for name in NAMES}
    sample_count = 0
    with torch.inference_mode():
        for batch_index, (images, labels) in enumerate(loader):
            labels = labels.to(device, non_blocking=True)
            all_features, _ = backbone(images)
            features = {name: all_features[name] for name in NAMES}
            own_logits = own_heads(features)
            foreign_logits = foreign_heads(features)
            if not isinstance(own_logits, dict) or not isinstance(foreign_logits, dict):
                raise TypeError("vector probe evaluation did not return logits by name")
            update_counts(own_counts, own_logits, labels)
            update_counts(direct_counts, foreign_logits, labels)
            for name, value in features.items():
                value = value.double().cpu()
                sums[name].add_(value.sum(0))
                square_sums[name].add_(value.square().sum(0))
            sample_count += labels.numel()
            if (batch_index + 1) % 100 == 0:
                print(f"[{label}] direct pass {batch_index + 1}/{len(loader)}", flush=True)

        moments = target_moments(sums, square_sums, sample_count, device)
        calibrated_counts = empty_counts(device)
        for batch_index, (images, labels) in enumerate(loader):
            labels = labels.to(device, non_blocking=True)
            all_features, _ = backbone(images)
            features = {name: all_features[name] for name in NAMES}
            update_counts(
                calibrated_counts,
                calibrated_logits(foreign_heads, features, moments),
                labels,
            )
            if (batch_index + 1) % 100 == 0:
                print(f"[{label}] calibrated pass {batch_index + 1}/{len(loader)}", flush=True)

    backbone.close()
    del backbone, own_heads, foreign_heads
    gc.collect()
    torch.cuda.empty_cache()
    return {
        "target_checkpoint": str(target_checkpoint.resolve()),
        "target_probe_state": str(own_state.resolve()),
        "foreign_probe_state": str(foreign_state.resolve()),
        "target_probe_protocol": own_protocol,
        "foreign_probe_protocol": foreign_protocol,
        "within_target_readout": serialize_counts(own_counts),
        "foreign_readout_direct": serialize_counts(direct_counts),
        "foreign_readout_target_mean_variance": serialize_counts(calibrated_counts),
    }


def main() -> None:
    args = parse_args()
    if not torch.cuda.is_available():
        raise RuntimeError("cross-probe transfer requires CUDA")
    if args.batch_size < 1 or args.workers < 0:
        raise ValueError("invalid DataLoader arguments")
    if args.output_dir.exists():
        raise FileExistsError(f"refusing to overwrite existing output: {args.output_dir}")
    for path in (
        args.external_checkpoint,
        args.integrated_checkpoint,
        args.external_probe_state,
        args.integrated_probe_state,
    ):
        if not path.exists():
            raise FileNotFoundError(path)

    device = torch.device("cuda")
    _, val_rows, synsets = imagenet_layout(args.imagenet_root)
    if len(synsets) != 1000 or len(val_rows) != 50_000:
        raise ValueError("cross-probe protocol requires official 1000-class ImageNet validation")
    if not 2 <= args.val_samples <= len(val_rows):
        raise ValueError("val-samples must be in [2, 50000]")
    val_rows = val_rows[: args.val_samples]
    from torch.utils.data import DataLoader

    loader = DataLoader(
        ImageNetDataset(val_rows, build_transform(False)),
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.workers,
        pin_memory=True,
        persistent_workers=args.workers > 0,
    )
    args.output_dir.mkdir(parents=True)
    result = {
        "protocol": {
            "name": "arm_c_bidirectional_cross_probe_transfer",
            "layers": list(LAYERS),
            "representation_kinds": list(KINDS),
            "dataset": str(args.imagenet_root.resolve()),
            "samples": len(val_rows),
            "fixed_text_prefix": "A photo of",
            "model_parameters": "frozen",
            "probe_classifier_weights": "frozen",
            "direct_transfer": "foreign trained BatchNorm statistics and classifier",
            "calibrated_transfer": (
                "foreign classifier with exact unlabeled target-validation mean/variance; "
                "no labels or classifier fitting"
            ),
            "probe_state_sha256": {
                "external": sha256(args.external_probe_state),
                "integrated": sha256(args.integrated_probe_state),
            },
        },
        "integrated_read_by_external": evaluate_direction(
            "integrated_read_by_external",
            args.integrated_checkpoint,
            args.integrated_probe_state,
            args.external_probe_state,
            loader,
            device,
        ),
        "external_read_by_integrated": evaluate_direction(
            "external_read_by_integrated",
            args.external_checkpoint,
            args.external_probe_state,
            args.integrated_probe_state,
            loader,
            device,
        ),
        "max_cuda_memory_gb": torch.cuda.max_memory_allocated() / 2**30,
    }
    temporary = args.output_dir / "results.json.tmp"
    temporary.write_text(json.dumps(result, indent=2) + "\n")
    temporary.replace(args.output_dir / "results.json")
    print((args.output_dir / "results.json").resolve(), flush=True)


if __name__ == "__main__":
    main()
