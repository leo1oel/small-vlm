"""PORTAL: closed-form, training-free alignment maps (arXiv 2610.18598).

PORTAL builds an MLP connector without paired data: the first layer is the map between
Gaussian approximations of the source features and the language model's input
embeddings, restricted to their top-k principal subspaces,

    W = V_t diag(sigma_t / sigma_s) V_s^T,    b = mu_t - W mu_s,    W2 = I,

so the mapped features have the target's mean and top-k covariance. The campaign uses
the same construction in three places (devtools/portal_init.py computes the statistics
and writes a ``model.init_state`` file):

- PT1, an external arm's ``mlp_2_gelu`` connector: tower outputs -> input embeddings;
- PT2, a native arm's visual K and V projections, per layer and per KV head, so image
  rows' keys and values have the text rows' statistics (and N-none's patch stem:
  raw patches -> input embeddings);
- PT6, the conditional reader's output projection: image messages -> the text rows'
  attention updates.

K, V and the reader's O have no bias, so for them the map is fitted to uncentered
second moments (``centered=False``): W then carries E[x x^T] of the source onto that of
the target, mean direction included, with no offset to add.
"""

from __future__ import annotations

from dataclasses import dataclass

import torch
from torch import Tensor


class Moments:
    """Streaming count, sum and sum of outer products of feature rows, in float64.

    Rows are added in any number of chunks; ``merge`` combines accumulators gathered
    separately (another rank or another pass)."""

    def __init__(self, dim: int, device: torch.device | str = "cpu") -> None:
        self.dim = int(dim)
        self.count = 0
        self.total = torch.zeros(self.dim, dtype=torch.float64, device=device)
        self.outer = torch.zeros(self.dim, self.dim, dtype=torch.float64, device=device)

    def add(self, rows: Tensor) -> None:
        rows = rows.reshape(-1, self.dim).to(self.total.device, torch.float64)
        self.count += int(rows.shape[0])
        self.total += rows.sum(dim=0)
        self.outer += rows.T @ rows

    def merge(self, other: Moments) -> None:
        if other.dim != self.dim:
            raise ValueError(f"cannot merge {other.dim}-d moments into {self.dim}-d")
        self.count += other.count
        self.total += other.total.to(self.total.device)
        self.outer += other.outer.to(self.outer.device)

    def mean(self) -> Tensor:
        if self.count == 0:
            raise ValueError("no rows were added")
        return self.total / self.count

    def second_moment(self, centered: bool) -> Tensor:
        if self.count < 2:
            raise ValueError(f"need at least two rows, got {self.count}")
        second = self.outer / self.count
        if centered:
            mean = self.mean()
            second = second - torch.outer(mean, mean)
        return 0.5 * (second + second.T)


@dataclass
class Principal:
    mean: Tensor  # (d,), zero when uncentered
    components: Tensor  # (d, k) orthonormal columns, by decreasing scale
    scales: Tensor  # (k,) standard deviations (or root second moments)


def principal(moments: Moments, k: int, centered: bool = True) -> Principal:
    """Top-k principal directions and scales, with a deterministic sign per direction."""
    second = moments.second_moment(centered)
    eigenvalues, eigenvectors = torch.linalg.eigh(second)
    order = torch.argsort(eigenvalues, descending=True)[: min(int(k), moments.dim)]
    values = eigenvalues[order].clamp_min(0.0)
    vectors = eigenvectors[:, order]
    # eigh's signs are arbitrary; fix each column's largest entry positive.
    pivot = vectors.abs().argmax(dim=0)
    signs = torch.sign(vectors[pivot, torch.arange(vectors.shape[1])])
    vectors = vectors * torch.where(signs == 0, torch.ones_like(signs), signs)
    mean = moments.mean() if centered else torch.zeros_like(moments.total)
    return Principal(mean, vectors, values.sqrt())


def portal_map(
    source: Moments,
    target: Moments,
    k: int,
    centered: bool = True,
    min_scale: float = 1e-3,
) -> tuple[Tensor, Tensor]:
    """The PORTAL affine map (W [d_t, d_s], b [d_t]) from ``source`` to ``target``.

    Source scales below ``min_scale`` times the largest are floored there, so a
    near-degenerate source direction is not blown up by the ratio. With
    ``centered=False`` the offset is zero and the map matches second moments.
    """
    rank = min(int(k), source.dim, target.dim)
    src = principal(source, rank, centered)
    tgt = principal(target, rank, centered)
    floor = float(min_scale) * float(src.scales.max())
    ratio = tgt.scales / src.scales.clamp_min(max(floor, torch.finfo(torch.float64).tiny))
    weight = tgt.components @ torch.diag(ratio) @ src.components.T
    bias = (
        tgt.mean - weight @ src.mean if centered else torch.zeros(target.dim, dtype=torch.float64)
    )
    return weight, bias.to(weight.device)


def connector_state(
    prefix: str, weight: Tensor, bias: Tensor, dtype: torch.dtype = torch.float32
) -> dict[str, Tensor]:
    """``mlp_2_gelu`` connector tensors for PORTAL: layer 0 the map, layer 2 the identity."""
    hidden = weight.shape[0]
    return {
        f"{prefix}.0.weight": weight.to(dtype),
        f"{prefix}.0.bias": bias.to(dtype),
        f"{prefix}.2.weight": torch.eye(hidden, dtype=dtype),
        f"{prefix}.2.bias": torch.zeros(hidden, dtype=dtype),
    }


def per_head_maps(
    source: list[Moments],
    target: list[Moments],
    k: int,
    min_scale: float = 1e-3,
) -> Tensor:
    """Block-diagonal map over KV heads: head h of the source onto head h of the target,
    fitted to uncentered second moments (K and V projections have no bias)."""
    if len(source) != len(target):
        raise ValueError("source and target need the same number of heads")
    blocks = [
        portal_map(s, t, k, centered=False, min_scale=min_scale)[0]
        for s, t in zip(source, target, strict=True)
    ]
    return torch.block_diag(*blocks)


def apply_to_projection(projection_weight: Tensor, head_map: Tensor) -> Tensor:
    """New projection weight ``head_map @ W``: the projection's outputs pass through the map."""
    return (head_map.to(torch.float64) @ projection_weight.detach().to(torch.float64)).to(
        torch.float32
    )
