"""Read-only ARM-E key-interface audit on the fixed 12-image caption set.

Weight comparisons are descriptive.  Activation comparisons apply the visual
and text K branches to the *same captured image-row hidden states* and are also
descriptive; they do not modify the forward pass or claim a causal effect.
"""

from __future__ import annotations

import argparse
import gc
import json
from pathlib import Path
from typing import Any

import torch
from attention_bridge_common import prepare_backbone_batch
from caption_content_lexical_lens import checkpoint_provenance, sha256
from caption_gradient_geometry import reference_inputs, run_backbone
from PIL import Image
from torch import Tensor, nn

from vlm.inference.eval import load_model, prepare_media_inputs
from vlm.models.vision_distill_student import ArmCVisionEncoder
from vlm.utils import conversation as conversation_lib

DEFAULT_LAYERS = (1, 8, 15, 22, 28)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--stage1-source", type=Path, required=True)
    parser.add_argument("--external-reference", type=Path, required=True)
    parser.add_argument("--eval-set-dir", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--layers", default="1,8,15,22,28")
    return parser.parse_args()


def branch(module: nn.Module, visual: bool) -> nn.Module:
    if visual:
        sibling = getattr(module, "proj_visual", None)
        if not isinstance(sibling, nn.Module):
            raise RuntimeError("checkpoint lacks the ARM-E visual K branch")
        return sibling
    return module


def flat_metrics(left: Tensor, right: Tensor) -> dict[str, float]:
    left, right = left.detach().float().flatten(), right.detach().float().flatten()
    return {
        "relative_frobenius_drift": float(
            torch.linalg.vector_norm(left - right)
            / torch.linalg.vector_norm(right).clamp_min(1e-12)
        ),
        "cosine": float(torch.nn.functional.cosine_similarity(left, right, dim=0)),
        "left_norm_over_right_norm": float(
            torch.linalg.vector_norm(left) / torch.linalg.vector_norm(right).clamp_min(1e-12)
        ),
    }


def weight_rows(layers: Any) -> list[dict[str, Any]]:
    rows = []
    for depth, layer in enumerate(layers, 1):
        k_proj = layer.self_attn.k_proj
        rows.append({"layer": depth, **flat_metrics(branch(k_proj, True).weight, k_proj.weight)})
    return rows


def stage1_provenance(path: Path) -> dict[str, Any]:
    files = [path / "vision_distill_config.json", path / "model.safetensors"]
    if any(not file.is_file() for file in files):
        raise FileNotFoundError(f"stage-1 checkpoint lacks manifest/weights: {path}")
    return {
        "path": str(path.resolve()),
        "files": [
            {"name": file.name, "bytes": file.stat().st_size, "sha256": sha256(file)}
            for file in files
        ],
    }


def linear_cka(left: Tensor, right: Tensor) -> float:
    left = left.float() - left.float().mean(0, keepdim=True)
    right = right.float() - right.float().mean(0, keepdim=True)
    cross = torch.linalg.matrix_norm(left.T @ right).square()
    denominator = torch.linalg.matrix_norm(left.T @ left) * torch.linalg.matrix_norm(
        right.T @ right
    )
    return float(cross / denominator.clamp_min(1e-12))


def activation_metrics(visual: Tensor, text: Tensor) -> dict[str, float | int]:
    visual, text = visual.float(), text.float()
    vnorm = torch.linalg.vector_norm(visual, dim=-1)
    tnorm = torch.linalg.vector_norm(text, dim=-1)
    return {
        "rows": visual.shape[0],
        "linear_cka": linear_cka(visual, text),
        "paired_cosine_mean": float(
            torch.nn.functional.cosine_similarity(visual, text, dim=-1).mean()
        ),
        "relative_l2_mean": float(
            (torch.linalg.vector_norm(visual - text, dim=-1) / tnorm.clamp_min(1e-12)).mean()
        ),
        "visual_norm_over_text_norm_mean": float((vnorm / tnorm.clamp_min(1e-12)).mean()),
    }


def capture_activation_rows(
    model: Any, processor: Any, eval_dir: Path, layers: set[int]
) -> dict[int, tuple[Tensor, Tensor]]:
    manifest = json.loads((eval_dir / "manifest.json").read_text())
    if len(manifest["samples"]) != 12:
        raise ValueError("key gauge requires the materialized fixed-12 set")
    accumulated: dict[int, list[tuple[Tensor, Tensor]]] = {layer: [] for layer in layers}
    handles = []
    image_mask: Tensor | None = None

    for depth, layer in enumerate(model.model.layers, 1):
        if depth not in layers:
            continue
        attention = layer.self_attn

        def hook(
            _module: nn.Module,
            args: tuple[Any, ...],
            kwargs: dict[str, Any],
            depth: int = depth,
            attention: Any = attention,
        ) -> None:
            if image_mask is None:
                raise RuntimeError("image mask not initialized")
            hidden_states = args[0] if args else kwargs["hidden_states"]
            hidden = hidden_states[image_mask].detach()
            shape = (hidden.shape[0], -1, attention.head_dim)
            text = attention.k_norm(
                attention.k_proj._text_cls_forward(attention.k_proj, hidden).view(shape)
            )
            visual = attention.k_norm(attention.k_proj.proj_visual(hidden).view(shape))
            accumulated[depth].append(
                (visual.reshape(hidden.shape[0], -1).cpu(), text.reshape(hidden.shape[0], -1).cpu())
            )

        handles.append(attention.register_forward_pre_hook(hook, with_kwargs=True))
    try:
        for index, sample in enumerate(manifest["samples"], 1):
            inputs, labels, data_args = reference_inputs(model, processor, str(sample["reference"]))
            with Image.open(eval_dir / sample["image"]) as source:
                image = source.convert("RGB")
            media = prepare_media_inputs(model, processor, [image], [], data_args)
            batch = prepare_backbone_batch(model, inputs, torch.ones_like(inputs), labels, media)
            image_mask = batch.image_mask
            with torch.inference_mode():
                run_backbone(model, batch)
            print(f"activation [{index:02d}/12] {sample['key']}", flush=True)
    finally:
        for handle in handles:
            handle.remove()
    return {
        layer: (torch.cat([x[0] for x in values]), torch.cat([x[1] for x in values]))
        for layer, values in accumulated.items()
    }


def main() -> None:
    args = parse_args()
    layers = {int(value) for value in args.layers.split(",")}
    checkpoint = args.checkpoint.resolve()
    stage1_source = args.stage1_source.resolve()
    external_reference = args.external_reference.resolve()

    model, processor, model_info = load_model(str(checkpoint), bf16=True)
    model.eval()
    weight_results = {"conditional_reader": weight_rows(model.model.layers)}
    provenance = {
        "conditional_reader": {
            "checkpoint": checkpoint_provenance(checkpoint),
            "model_info": model_info,
        }
    }

    stage1 = ArmCVisionEncoder.from_stage1_checkpoint(stage1_source).eval()
    weight_results["stage1_source"] = weight_rows(stage1.student.model.layers)
    provenance["stage1_source"] = {"checkpoint": stage1_provenance(stage1_source)}
    del stage1
    gc.collect()

    external, external_processor, external_info = load_model(str(external_reference), bf16=True)
    external.eval()
    external_tower = external.model.vision_model
    if not isinstance(external_tower, ArmCVisionEncoder):
        raise TypeError("external reference does not contain an ARM-E Stage-1 vision tower")
    weight_results["external_reference"] = weight_rows(external_tower.student.model.layers)
    provenance["external_reference"] = {
        "checkpoint": checkpoint_provenance(external_reference),
        "model_info": external_info,
    }
    del external, external_processor
    gc.collect()
    torch.cuda.empty_cache()

    conversation_lib.default_conversation = conversation_lib.conv_templates["plain"]
    activations = capture_activation_rows(model, processor, args.eval_set_dir.resolve(), layers)
    activation_results = [
        {"layer": layer, **activation_metrics(*activations[layer])} for layer in sorted(layers)
    ]
    manifest = args.eval_set_dir.resolve() / "manifest.json"
    payload = {
        "schema_version": 1,
        "audit": "ARM-E text-Q to visual-K key gauge",
        "read_only": True,
        "evidence_classes": {
            "weight_geometry": "descriptive",
            "same-hidden_activation_geometry": "descriptive",
            "reader_counterfactual": "not_run",
        },
        "provenance": provenance,
        "data": {"manifest": str(manifest), "manifest_sha256": sha256(manifest), "samples": 12},
        "protocol": {
            "weight": "per-layer visual k_proj sibling versus text k_proj weight; text weight is denominator/reference",
            "activation": "capture real image-row pre-attention hidden states during the untouched native forward; apply visual-K and text-K plus the shared k_norm off-path; flatten KV heads; aggregate all patch rows across fixed-12",
            "selected_layers": sorted(layers),
            "normalization": "Qwen k_norm included; RoPE omitted because both alternatives receive identical position rotation and this gauge tests pre-RoPE key coordinates",
            "counterfactual_reason": "not attempted: this normalized single-pass reader shares one QK softmax with native image-state computation; a posthoc K swap would alter native attention/image states and would not isolate reader-only weighting. A valid test requires a separately validated dual-softmax implementation.",
        },
        "weight_geometry": weight_results,
        "activation_geometry": activation_results,
        "max_cuda_memory_gb": torch.cuda.max_memory_allocated() / 2**30,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(payload, indent=2) + "\n")
    print(json.dumps(activation_results, indent=2), flush=True)
    print(f"output={args.output}", flush=True)


if __name__ == "__main__":
    main()
