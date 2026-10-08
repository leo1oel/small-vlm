"""Content-dependent residual transforms for frozen-VLM visual read experiments."""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any

import torch
import torch.nn.functional as F
from torch import Tensor, nn


class PerLayerResidualMLP(nn.Module):
    """One identity-initialized bottleneck MLP for each decoder layer."""

    def __init__(self, num_layers: int, hidden_size: int, bottleneck_size: int) -> None:
        super().__init__()
        if num_layers < 1 or hidden_size < 1 or bottleneck_size < 1:
            raise ValueError("all residual-MLP dimensions must be positive")
        self.num_layers = num_layers
        self.hidden_size = hidden_size
        self.bottleneck_size = bottleneck_size
        self.down_weight = nn.Parameter(
            torch.empty(num_layers, hidden_size, bottleneck_size)
        )
        self.down_bias = nn.Parameter(torch.zeros(num_layers, bottleneck_size))
        self.up_weight = nn.Parameter(
            torch.zeros(num_layers, bottleneck_size, hidden_size)
        )
        self.up_bias = nn.Parameter(torch.zeros(num_layers, hidden_size))
        nn.init.normal_(self.down_weight, mean=0.0, std=1.0 / math.sqrt(hidden_size))

    def transform(self, layer_index: int, rows: Tensor) -> Tensor:
        if not 0 <= layer_index < self.num_layers:
            raise IndexError(layer_index)
        if rows.shape[-1] != self.hidden_size:
            raise ValueError(
                f"expected hidden width {self.hidden_size}, got {rows.shape[-1]}"
            )
        hidden = rows @ self.down_weight[layer_index] + self.down_bias[layer_index]
        delta = F.silu(hidden) @ self.up_weight[layer_index] + self.up_bias[layer_index]
        return rows + delta

    def layer_gradient_norms(self) -> Tensor:
        squared = torch.zeros(
            self.num_layers,
            device=self.down_weight.device,
            dtype=torch.float32,
        )
        for parameter in self.parameters():
            if parameter.grad is None:
                continue
            squared.add_(parameter.grad.float().flatten(1).square().sum(dim=-1))
        return squared.sqrt()

    def parameter_diagnostics(self) -> dict[str, Any]:
        with torch.no_grad():
            down = self.down_weight.float().flatten(1).norm(dim=-1)
            up = self.up_weight.float().flatten(1).norm(dim=-1)
            up_bias = self.up_bias.float().norm(dim=-1)
            return {
                "down_weight_norm": float(down.norm()),
                "up_weight_norm": float(up.norm()),
                "up_bias_norm": float(up_bias.norm()),
                "by_layer": [
                    {
                        "layer": layer + 1,
                        "down_weight_norm": float(down[layer]),
                        "up_weight_norm": float(up[layer]),
                        "up_bias_norm": float(up_bias[layer]),
                    }
                    for layer in range(self.num_layers)
                ],
            }


def save_residual_mlp(
    path: Path,
    transform: PerLayerResidualMLP,
    *,
    step: int,
    route: str,
) -> None:
    torch.save(
        {
            "kind": "per_layer_residual_mlp",
            "version": 1,
            "step": step,
            "route": route,
            "num_layers": transform.num_layers,
            "hidden_size": transform.hidden_size,
            "bottleneck_size": transform.bottleneck_size,
            "state_dict": {
                name: value.detach().cpu() for name, value in transform.state_dict().items()
            },
        },
        path,
    )


def load_residual_mlp(path: Path, device: torch.device) -> PerLayerResidualMLP:
    payload = torch.load(path, map_location="cpu", weights_only=True)
    if not isinstance(payload, dict) or payload.get("kind") != "per_layer_residual_mlp":
        raise ValueError(f"not a residual-MLP read transform: {path}")
    if payload.get("version") != 1 or not isinstance(payload.get("state_dict"), dict):
        raise ValueError(f"unsupported residual-MLP checkpoint: {path}")
    transform = PerLayerResidualMLP(
        int(payload["num_layers"]),
        int(payload["hidden_size"]),
        int(payload["bottleneck_size"]),
    ).to(device)
    transform.load_state_dict(payload["state_dict"], strict=True)
    if not all(bool(torch.isfinite(parameter).all()) for parameter in transform.parameters()):
        raise ValueError(f"non-finite residual-MLP checkpoint: {path}")
    transform.eval()
    return transform
