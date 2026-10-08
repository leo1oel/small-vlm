"""Read-only, fresh-state AdamW precision audit on real caption gradients.

This is a single-step diagnostic, not a reconstruction of historical optimizer
state or historical update percentages.  It never modifies the checkpoint.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
from collections import defaultdict
from pathlib import Path
from typing import Any

import torch
from caption_gradient_geometry import parameter_group, reference_inputs
from PIL import Image

from vlm.inference.eval import load_model, prepare_media_inputs, resolve_conv_mode
from vlm.utils import conversation as conversation_lib

LRS = (2e-5, 6e-5, 1e-4, 2e-4, 2e-3)
NORM_KEYS = ("parameter_l2", "gradient_l2", "fp32_update_l2", "bf16_update_l2", "update_error_l2")


def audit_tensor(
    parameter: torch.Tensor,
    gradient: torch.Tensor,
    lr: float,
    *,
    weight_decay: float = 0.01,
) -> dict[str, float | int]:
    """Compare genuine fresh AdamW steps with BF16 and FP32 parameters.

    The BF16 branch rounds both the sampled real parameter and its real gradient.
    Only elements whose rounded BF16 gradient is nonzero are in the denominator.
    """
    # Match initial *values*, not only the checkpoint identity. Neither branch
    # may alias the live model: FP32 .to()/float() can otherwise return itself.
    value = parameter.detach().to(torch.bfloat16).float()
    grad = gradient.detach().float()

    def step(dtype: torch.dtype) -> tuple[torch.Tensor, torch.Tensor]:
        p = torch.nn.Parameter(value.to(dtype).clone())
        p.grad = grad.to(dtype).clone()
        before = p.detach().float().clone()
        optimizer = torch.optim.AdamW([p], lr=lr, weight_decay=weight_decay, foreach=False)
        optimizer.step()
        return before, p.detach().float()

    bf_before, bf_after = step(torch.bfloat16)
    fp_before, fp_after = step(torch.float32)
    bf_delta = bf_after - bf_before
    fp_delta = fp_after - fp_before
    active = grad.to(torch.bfloat16) != 0
    unchanged = active & (bf_delta == 0)
    fp_changed = active & (fp_delta != 0)
    error = bf_delta - fp_delta
    active_count = int(active.sum())
    return {
        "elements": value.numel(),
        "fp32_nonzero_gradient": int((grad != 0).sum()),
        "active_elements": active_count,
        "bf16_unchanged_active": int(unchanged.sum()),
        "fp32_changed_active": int(fp_changed.sum()),
        "bf16_stalled_fp32_changed": int((unchanged & fp_changed).sum()),
        "bf16_unchanged_active_fraction": (
            float(unchanged.sum() / active_count) if active_count else 0.0
        ),
        "parameter_l2": float(torch.linalg.vector_norm(value)),
        "gradient_l2": float(torch.linalg.vector_norm(grad)),
        "fp32_update_l2": float(torch.linalg.vector_norm(fp_delta)),
        "bf16_update_l2": float(torch.linalg.vector_norm(bf_delta)),
        "update_error_l2": float(torch.linalg.vector_norm(error)),
        "update_error_l1": float(error.abs().sum()),
    }


def _add(total: dict[str, float], row: dict[str, float | int]) -> None:
    for key, value in row.items():
        if key != "bf16_unchanged_active_fraction":
            total[key] += float(value) ** 2 if key in NORM_KEYS else float(value)


def _finish(total: dict[str, float]) -> dict[str, float | int]:
    active = int(total["active_elements"])
    unchanged = int(total["bf16_unchanged_active"])
    out: dict[str, float | int] = dict(total)
    for key in (
        "elements",
        "fp32_nonzero_gradient",
        "active_elements",
        "bf16_unchanged_active",
        "fp32_changed_active",
        "bf16_stalled_fp32_changed",
    ):
        out[key] = int(total[key])
    for key in NORM_KEYS:
        out[key] = math.sqrt(total[key])
    out["bf16_unchanged_active_fraction"] = unchanged / active if active else 0.0
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--eval-dir", type=Path, required=True)
    parser.add_argument("--count", type=int, default=4)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--weight-decay", type=float, default=0.0)
    args = parser.parse_args()
    if args.count <= 0:
        parser.error("--count must be positive")

    manifest = json.loads((args.eval_dir / "manifest.json").read_text())
    samples = manifest["samples"][: args.count]
    if not samples:
        raise ValueError("manifest contains no selected caption examples")
    model, processor, info = load_model(str(args.checkpoint), bf16=False, device=args.device)
    mode = resolve_conv_mode(model.config, pretrained=str(args.checkpoint))
    if mode != "plain":
        raise ValueError(f"caption audit requires plain conversation mode, got {mode}")
    conversation_lib.default_conversation = conversation_lib.conv_templates[mode]
    # eval disables stochastic modules and train-only retention teachers; the
    # forward still computes the caption CE and autograd remains enabled.
    model.eval()
    model.zero_grad(set_to_none=True)
    losses = []
    for sample in samples:
        with Image.open(args.eval_dir / sample["image"]) as handle:
            image = handle.convert("RGB")
        input_ids, labels, data_args = reference_inputs(model, processor, sample["reference"])
        media = prepare_media_inputs(model, processor, [image], [], data_args)
        with torch.autocast(device_type=torch.device(args.device).type, dtype=torch.bfloat16):
            loss = model(
                input_ids=input_ids,
                labels=labels,
                attention_mask=torch.ones_like(input_ids),
                use_cache=False,
                return_dict=True,
                **media,
            ).loss
        (loss / len(samples)).backward()
        losses.append(float(loss.detach()))

    by_lr: dict[str, Any] = {}
    for lr in LRS:
        groups: defaultdict[str, defaultdict[str, float]] = defaultdict(lambda: defaultdict(float))
        modules: defaultdict[str, defaultdict[str, float]] = defaultdict(lambda: defaultdict(float))
        for name, parameter in model.named_parameters():
            if not parameter.requires_grad or parameter.grad is None:
                continue
            row = audit_tensor(parameter, parameter.grad, lr, weight_decay=args.weight_decay)
            group, layer = parameter_group(name)
            group_name = f"{group}/layer_{layer}" if layer is not None else group
            module_name = name.rsplit(".", 1)[0] if "." in name else "<root>"
            _add(groups[group_name], row)
            _add(modules[module_name], row)
        by_lr[str(lr)] = {
            "groups": {key: _finish(value) for key, value in sorted(groups.items())},
            "modules": {key: _finish(value) for key, value in sorted(modules.items())},
        }

    args.output.parent.mkdir(parents=True, exist_ok=True)

    def sha256(path):
        with path.open("rb") as handle:
            return hashlib.file_digest(handle, "sha256").hexdigest()

    args.output.write_text(
        json.dumps(
            {
                "diagnostic": "fresh-state single-step AdamW; not historical actual updates",
                "checkpoint": str(args.checkpoint.resolve()),
                "weights_sha256": {
                    p.name: sha256(p) for p in sorted(args.checkpoint.glob("*.safetensors"))
                },
                "manifest_sha256": sha256(args.eval_dir / "manifest.json"),
                "script_sha256": sha256(Path(__file__)),
                "sample_keys": [sample["key"] for sample in samples],
                "examples": len(samples),
                "mean_caption_ce": sum(losses) / len(losses),
                "autocast": "bfloat16",
                "reference_parameter_storage": "float32",
                "active_mask": "rounded BF16 gradient != 0; frozen/missing/zero-gradient excluded",
                "adamw": {"betas": [0.9, 0.999], "eps": 1e-8, "weight_decay": args.weight_decay},
                "model_info": info,
                "learning_rates": by_lr,
                "limitations": [
                    "Both update branches start at identical BF16-representable weights; gradients come from the FP32-storage caption forward.",
                    "Fresh zero-moment AdamW state differs from historical optimizer moments.",
                    "A sampled batch does not establish that the whole model was historically frozen.",
                    "DDP reduction/order and optimizer history are not reconstructed.",
                ],
            },
            indent=2,
        )
        + "\n"
    )


if __name__ == "__main__":
    main()
