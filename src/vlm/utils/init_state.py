"""Start a fresh model from prepared initial weights (``model.init_state``).

Some campaign arms begin from weights that no single checkpoint holds: a PORTAL
closed-form connector, K/V or reader initialization (devtools/portal_init.py), or a
cross-wired model whose language model and tower come from two different trained runs
(devtools/campaign_init_state.py). Those tools write one safetensors file named by
the model's own state-dict keys; ``apply_init_state`` copies it into the freshly built
model after every other initialization, refusing any key the model lacks or any shape
that differs, so a stale or mismatched file fails at build time instead of training
the wrong model. fp32 tensors keep fp32 storage, as transplanted Stage-1 tensors do.
"""

from __future__ import annotations

import hashlib
import logging
from pathlib import Path
from typing import Any

import torch
from safetensors.torch import load_file

log = logging.getLogger(__name__)


def file_sha256(path: str | Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for block in iter(lambda: handle.read(1 << 24), b""):
            digest.update(block)
    return digest.hexdigest()


def apply_init_state(model: torch.nn.Module, path: str | Path) -> dict[str, Any]:
    """Copy every tensor of ``path`` into the model parameter or buffer of that name."""
    state = load_file(str(path))
    parameters = dict(model.named_parameters(remove_duplicate=False))
    buffers = dict(model.named_buffers(remove_duplicate=False))
    unknown = sorted(name for name in state if name not in parameters and name not in buffers)
    if unknown:
        raise ValueError(
            f"model.init_state {path} names {len(unknown)} tensors this model does not have, "
            f"e.g. {unknown[:5]}"
        )
    mismatched = {
        name: (tuple(tensor.shape), tuple((parameters.get(name, buffers.get(name))).shape))
        for name, tensor in state.items()
        if tuple(tensor.shape) != tuple((parameters.get(name, buffers.get(name))).shape)
    }
    if mismatched:
        raise ValueError(f"model.init_state {path} has shapes that differ: {mismatched}")
    with torch.no_grad():
        for name, tensor in state.items():
            if name in parameters:
                parameter = parameters[name]
                value = tensor.to(parameter.device)
                if tensor.dtype != torch.float32:
                    value = value.to(parameter.dtype)
                parameter.data = value
            else:
                buffers[name].copy_(tensor.to(buffers[name].device, buffers[name].dtype))
    covered = sum(parameters[name].numel() for name in state if name in parameters)
    total = sum(parameter.numel() for parameter in model.parameters())
    summary = {
        "tensors": len(state),
        "parameter_elements": covered,
        "fraction_of_parameters": covered / max(total, 1),
        "sha256": file_sha256(path),
    }
    log.info(
        f"model.init_state: {summary['tensors']} tensors, "
        f"{summary['fraction_of_parameters']:.1%} of the parameters, from {path}"
    )
    return summary
