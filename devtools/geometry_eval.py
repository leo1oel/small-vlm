"""Training-free geometry of image tokens and visual messages, and the milestone probe.

`geometry` (COCO-1000, one image-caption pair per forward, batch size one):

  N3 readability (arXiv 2610.09411). Per layer, each image's mean image-row state and
     each caption's mean state from a text-only forward of the same language model
     (both through the final RMSNorm, as the ImageNet probes read them); then the
     linear CKA matrix between image layers and caption layers, mutual k-NN overlap
     (k = 10) at matched layers, and FOSCTTM (0 perfect, 0.5 chance) of an unpaired
     Wasserstein-Procrustes alignment: the paper's cluster-matching initialization
     (k-means centers matched by the permutation maximizing their CKA, a quadratic
     assignment solved by FAQ) followed by alternating entropic transport and
     Procrustes, never using the true pairs. The paired Procrustes FOSCTTM is the
     oracle reference. External arms add their tower output (the connector input)
     as layer "tower".
  PT5 dispersion (arXiv 2610.18598). Cosine dispersion omega (population, over a token
     sample pooled across images; intra-image for image rows), effective dimension
     (tr S)^2 / tr(S^2) and norm spread kappa = std|z| / mean|z|, of image rows,
     caption rows and visual messages (the image part of the attention update at
     caption positions, after the text output projection), on raw residual states,
     per layer; the input embedding table is the text reference.
  N7 dynamics, per layer: text-to-image attention mass (and its ratio to the uniform
     mass), and the visual message's RMS relative to the residual it is added to,
     reconstructed in fp32 by attention_bridge_common.AttentionBridgeCapture, which
     checks its reconstruction against the real attention output.

The visual message is reader_handoff_audit.ReaderCapture's: the mixed attention's
image-V part through the text output projection plus a reader's own output (a
conditional reader's separate W_O, a gained-head reader's image-only read), checked
against the real attention output; its L2 norm over the residual entering the layer is
the per-layer `write`. With source-separated attention (R-SEP, R-TKV) text reads the
image in a softmax of its own, so the native softmax's image mass is 0, its image-versus-
text margin is omitted, and the message is the reader's image-only read alone. With the
joint mass kept (R-JOINT) the native softmax's image mass is the joint one, and the
message is the reader's write of the joint softmax's image part alone.

--save-features also writes geometry_features.npz (every image's pooled states, the
sampled token rows, and the per-image attention and write values) and
centroid_correct.json (each validation image's hit per layer), from which
devtools/geometry_stats.py bootstraps intervals over images and pairs arms.

--workers runs that many model processes on the GPU (eval_workers.ItemPool): each COCO pair
and each 16-image centroid batch still runs alone, and the statistics are computed from
all of them in the calling process.

`centroid` (milestones): a 100-class nearest-centroid probe of the mean image-row state
at every layer, centroids from 50 training images per class, accuracy on the 50
validation images per class of ImageNet-100 (every tenth synset). External arms add
their tower output as layer "tower"; an ARM-E tower also adds its own layers T00 (the
patch projection) to T<n> (its final block), pooled and normed like the LM layers.

  python devtools/geometry_eval.py --checkpoint <ckpt> --output-dir <eval dir> \
      [--tasks geometry,centroid] [--limit N] [--save-features]

Writes geometry.json and centroid_probe.json, each with a compact `summary` that
eval_stats.py summarize copies into tier_a.json.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
from eval_workers import ItemPool, default_workers

# ---------------------------------------------------------------------------
# Geometry math (numpy / torch, CPU-testable)
# ---------------------------------------------------------------------------


def linear_cka(x: np.ndarray, y: np.ndarray) -> float:
    """Linear CKA between two (n x d) representations of the same n samples."""
    x = x - x.mean(0, keepdims=True)
    y = y - y.mean(0, keepdims=True)
    cross = np.linalg.norm(x.T @ y) ** 2
    return float(cross / (np.linalg.norm(x.T @ x) * np.linalg.norm(y.T @ y)))


def cka_matrix(xs: list[np.ndarray], ys: list[np.ndarray]) -> np.ndarray:
    """CKA between every pair of layers, through centered Gram matrices (n x n)."""

    def gram(a: np.ndarray) -> np.ndarray:
        a = a - a.mean(0, keepdims=True)
        k = a @ a.T
        return k / np.linalg.norm(k)

    gx = [gram(x.astype(np.float64)) for x in xs]
    gy = [gram(y.astype(np.float64)) for y in ys]
    return np.asarray([[float((a * b).sum()) for b in gy] for a in gx])


def mutual_knn(x: np.ndarray, y: np.ndarray, k: int = 10) -> float:
    """Mean overlap of the k cosine nearest neighbours of each sample in both spaces."""

    def neighbours(a: np.ndarray) -> np.ndarray:
        a = a / np.linalg.norm(a, axis=1, keepdims=True).clip(1e-12)
        sim = a @ a.T
        np.fill_diagonal(sim, -np.inf)
        return np.argsort(-sim, axis=1)[:, :k]

    k = min(k, len(x) - 1)
    nx, ny = neighbours(x), neighbours(y)
    return float(np.mean([len(set(a) & set(b)) / k for a, b in zip(nx, ny, strict=True)]))


def foscttm(x: np.ndarray, y: np.ndarray) -> float:
    """Fraction of samples closer than the true match, averaged over both directions;
    row i of x and of y are the true pair (0 perfect, 0.5 chance)."""
    d = ((x[:, None, :] - y[None, :, :]) ** 2).sum(-1)
    true = np.diag(d)
    n = len(x)
    rows = (d < true[:, None]).sum(1) / (n - 1)
    cols = (d < true[None, :]).sum(0) / (n - 1)
    return float((rows.mean() + cols.mean()) / 2)


def polar(m: np.ndarray) -> np.ndarray:
    u, _, vt = np.linalg.svd(m, full_matrices=False)
    return u @ vt


def linear_assignment(cost: np.ndarray) -> np.ndarray:
    """Minimum-cost perfect matching of a square cost matrix (Hungarian algorithm,
    O(n^3) with the inner scan vectorized); returns the column of each row."""
    cost = np.asarray(cost, dtype=np.float64)
    n, m = cost.shape
    if n != m:
        raise ValueError("linear_assignment expects a square matrix")
    u = np.zeros(n + 1)
    v = np.zeros(m + 1)
    p = np.zeros(m + 1, dtype=np.int64)
    way = np.zeros(m + 1, dtype=np.int64)
    for i in range(1, n + 1):
        p[0] = i
        j0 = 0
        minv = np.full(m + 1, np.inf)
        used = np.zeros(m + 1, dtype=bool)
        while True:
            used[j0] = True
            i0 = p[j0]
            free = ~used[1:]
            current = cost[i0 - 1] - u[i0] - v[1:]
            better = free & (current < minv[1:])
            minv[1:][better] = current[better]
            way[1:][better] = j0
            masked = np.where(free, minv[1:], np.inf)
            j1 = int(np.argmin(masked)) + 1
            delta = masked[j1 - 1]
            used_cols = np.flatnonzero(used)
            u[p[used_cols]] += delta
            v[used_cols] -= delta
            minv[1:][free] -= delta
            j0 = j1
            if p[j0] == 0:
                break
        while True:
            j1 = way[j0]
            p[j0] = p[j1]
            j0 = j1
            if j0 == 0:
                break
    assignment = np.empty(n, dtype=np.int64)
    assignment[p[1:] - 1] = np.arange(m)
    return assignment


def _logsumexp(x: np.ndarray, axis: int) -> np.ndarray:
    peak = x.max(axis=axis, keepdims=True)
    return peak + np.log(np.exp(x - peak).sum(axis=axis, keepdims=True))


def _sinkhorn_np(scores: np.ndarray, iterations: int = 50, temperature: float = 0.1) -> np.ndarray:
    """Entropic transport plan with uniform marginals (log domain)."""
    log_t = scores / temperature
    for _ in range(iterations):
        log_t = log_t - _logsumexp(log_t, 1)
        log_t = log_t - _logsumexp(log_t, 0)
    return np.exp(log_t)


def faq_qap(
    a: np.ndarray, b: np.ndarray, restarts: int = 8, iterations: int = 30, seed: int = 0
) -> np.ndarray:
    """Approximately maximize trace(A P B P^T) over permutations P (Frank-Wolfe on the
    doubly stochastic relaxation, FAQ); returns sigma with P[i, sigma[i]] = 1."""
    n = len(a)
    rng = np.random.default_rng(seed)

    best, best_value = np.arange(n), -np.inf
    for restart in range(restarts):
        p = np.full((n, n), 1.0 / n) if restart == 0 else _sinkhorn_np(rng.normal(size=(n, n)))
        for _ in range(iterations):
            gradient = a @ p @ b.T + a.T @ p @ b
            q = np.zeros_like(p)
            q[np.arange(n), linear_assignment(-gradient)] = 1.0
            direction = q - p
            # f(p + t d) is quadratic in t: f(p) + t * c1 + t^2 * c2.
            c2 = float((a * (direction @ b @ direction.T)).sum())
            c1 = float((a * (p @ b @ direction.T + direction @ b @ p.T)).sum())
            if c2 < 0:
                step = min(1.0, max(0.0, -c1 / (2 * c2)))
            else:
                step = 1.0 if c1 + c2 > 0 else 0.0
            if step == 0.0:
                break
            p = p + step * direction
        perm, value = two_opt(a, b, linear_assignment(-p))
        if value > best_value:
            best, best_value = perm, value
    return best


def two_opt(a: np.ndarray, b: np.ndarray, perm: np.ndarray) -> tuple[np.ndarray, float]:
    """Swap pairs of assignments while trace(A P B P^T) improves (a local search that
    repairs the rounding of the relaxed FAQ solution)."""
    perm = perm.copy()
    value = float((a * b[np.ix_(perm, perm)]).sum())
    improved = True
    while improved:
        improved = False
        for i in range(len(perm) - 1):
            for j in range(i + 1, len(perm)):
                perm[i], perm[j] = perm[j], perm[i]
                candidate = float((a * b[np.ix_(perm, perm)]).sum())
                if candidate > value + 1e-12:
                    value, improved = candidate, True
                else:
                    perm[i], perm[j] = perm[j], perm[i]
    return perm, value


def _sq_distances(x: np.ndarray, c: np.ndarray) -> np.ndarray:
    d = (x * x).sum(1)[:, None] - 2 * x @ c.T + (c * c).sum(1)[None, :]
    return np.maximum(d, 0.0)


def kmeans(
    x: np.ndarray, clusters: int, rng: np.random.Generator, iterations: int = 30, restarts: int = 4
) -> tuple[np.ndarray, np.ndarray]:
    """Lloyd's k-means with k-means++ seeding; the best of `restarts` by inertia."""
    best: tuple[float, np.ndarray, np.ndarray] | None = None
    for _ in range(restarts):
        c = np.empty((clusters, x.shape[1]))
        c[0] = x[rng.integers(len(x))]
        nearest = _sq_distances(x, c[:1])[:, 0]
        for k in range(1, clusters):
            total = nearest.sum()
            c[k] = (
                x[rng.choice(len(x), p=nearest / total)] if total > 0 else x[rng.integers(len(x))]
            )
            nearest = np.minimum(nearest, _sq_distances(x, c[k : k + 1])[:, 0])
        for _ in range(iterations):
            labels = _sq_distances(x, c).argmin(1)
            for k in range(clusters):
                members = labels == k
                if members.any():
                    c[k] = x[members].mean(0)
        d = _sq_distances(x, c)
        labels = d.argmin(1)
        inertia = float(d[np.arange(len(x)), labels].sum())
        if best is None or inertia < best[0]:
            best = (inertia, c.copy(), labels)
    assert best is not None
    return best[1], best[2]


def _prepare(x: np.ndarray, dims: int) -> np.ndarray:
    """Center, L2-normalize rows, then PCA to `dims` dimensions."""
    x = x.astype(np.float64)
    x = x - x.mean(0, keepdims=True)
    x = x / np.linalg.norm(x, axis=1, keepdims=True).clip(1e-12)
    x = x - x.mean(0, keepdims=True)
    _, _, vt = np.linalg.svd(x, full_matrices=False)
    return x @ vt[:dims].T


def unpaired_procrustes(
    x: np.ndarray,
    y: np.ndarray,
    dims: int = 64,
    clusters: int = 32,
    repeats: int = 16,
    iterations: int = 20,
    seed: int = 0,
) -> dict[str, float]:
    """Unpaired Wasserstein-Procrustes alignment of x to y (rows are the same samples,
    but the pairing is only used to score the result) and the paired oracle."""
    rng = np.random.default_rng(seed)
    dims = min(dims, len(x) - 1, x.shape[1], y.shape[1])
    xs, ys = _prepare(x, dims), _prepare(y, dims)
    n = len(xs)
    sample = min(n, 512)
    clusters = max(2, min(clusters, sample // 8))
    m = np.zeros((dims, dims))
    for repeat in range(repeats):
        a, _ = kmeans(xs[rng.choice(n, sample, replace=False)], clusters, rng)
        b, _ = kmeans(ys[rng.choice(n, sample, replace=False)], clusters, rng)
        ka, kb = a @ a.T, b @ b.T
        h = np.eye(clusters) - 1.0 / clusters
        sigma = faq_qap(h @ ka @ h, h @ kb @ h, seed=seed + repeat)
        m += a.T @ b[sigma]
    m /= repeats * clusters
    # Read-out: one conditional-gradient step from the averaged low-rank plan.
    w = polar(xs.T @ ys[linear_assignment(-(xs @ m @ ys.T))])
    for _ in range(iterations):
        plan = _sinkhorn_np((xs @ w) @ ys.T, temperature=0.05)
        w = polar(xs.T @ plan @ ys)
    return {
        "foscttm_unpaired": foscttm(xs @ w, ys),
        "foscttm_paired_procrustes": foscttm(xs @ polar(xs.T @ ys), ys),
        "pca_dims": dims,
    }


def dispersion(tokens: torch.Tensor) -> dict[str, float]:
    """PORTAL's cosine dispersion omega, effective dimension and norm spread kappa of a
    token cloud (n x d), computed in fp32 on whatever device the tokens are on."""
    z = tokens.float()
    norms = z.norm(dim=1)
    unit = z / norms.clamp_min(1e-12)[:, None]
    cos = unit @ unit.T
    upper = cos[torch.triu(torch.ones_like(cos, dtype=torch.bool), diagonal=1)]
    centered = z - z.mean(0, keepdim=True)
    cov = centered.T @ centered / max(1, len(z) - 1)
    return {
        "omega": float(upper.std()),
        "mean_cosine": float(upper.mean()),
        "effective_dim": float(torch.trace(cov) ** 2 / (cov * cov).sum()),
        "kappa": float(norms.std() / norms.mean()),
        "mean_norm": float(norms.mean()),
        "n_tokens": len(z),
    }


def intra_image_omega(rows: torch.Tensor) -> float:
    unit = rows.float() / rows.float().norm(dim=1, keepdim=True).clamp_min(1e-12)
    cos = unit @ unit.T
    return float(cos[torch.triu(torch.ones_like(cos, dtype=torch.bool), diagonal=1)].std())


# ---------------------------------------------------------------------------
# Model-side extraction
# ---------------------------------------------------------------------------


class PostBlockCapture:
    """Raw post-block residual of every decoder layer, and the connector's input."""

    def __init__(self, model: Any, tower: bool):
        self.layers: list[torch.Tensor | None] = [None] * len(model.model.layers)
        self.tower: torch.Tensor | None = None
        self.handles = [
            layer.register_forward_hook(self._hook(index))
            for index, layer in enumerate(model.model.layers)
        ]
        if tower:
            self.handles.append(model.model.connector.register_forward_pre_hook(self._tower_hook))

    def _hook(self, index: int):
        def hook(_module: Any, _args: Any, output: Any) -> None:
            self.layers[index] = output[0] if isinstance(output, tuple) else output

        return hook

    def _tower_hook(self, _module: Any, args: tuple[Any, ...]) -> None:
        self.tower = args[0]

    def reset(self) -> None:
        self.layers = [None] * len(self.layers)
        self.tower = None

    def close(self) -> None:
        for handle in self.handles:
            handle.remove()


class TowerLayerCapture:
    """An external ARM-E tower's own residual stream, hooked on
    `tower.student.model.layers`: the rows entering its first block (T00) and the
    post-block residual of every block (T01 on), named like the LM's L00 on."""

    def __init__(self, tower: Any):
        layers = tower.student.model.layers
        self.norm = tower.student.model.norm
        self.names = [f"T{index:02d}" for index in range(len(layers) + 1)]
        self.layers: list[torch.Tensor | None] = [None] * len(self.names)
        self.handles = [layers[0].register_forward_pre_hook(self._input_hook)] + [
            layer.register_forward_hook(self._hook(index + 1)) for index, layer in enumerate(layers)
        ]

    def _input_hook(self, _module: Any, args: tuple[Any, ...]) -> None:
        self.layers[0] = args[0]

    def _hook(self, index: int):
        def hook(_module: Any, _args: Any, output: Any) -> None:
            self.layers[index] = output[0] if isinstance(output, tuple) else output

        return hook

    def pooled(self, valid: torch.Tensor) -> dict[str, torch.Tensor]:
        """Each layer's mean valid row through the tower's final RMSNorm, as the LM layers
        are read; the last one is the tower's own normed output before its projection."""
        if any(state is None for state in self.layers):
            raise RuntimeError("the tower capture missed a layer")
        weights = valid.float()[..., None]
        return {
            name: (self.norm(state).float() * weights).sum(1) / weights.sum(1)  # type: ignore[arg-type]
            for name, state in zip(self.names, self.layers, strict=True)
        }

    def reset(self) -> None:
        self.layers = [None] * len(self.layers)

    def close(self) -> None:
        for handle in self.handles:
            handle.remove()


def arm_e_tower(model: Any) -> Any | None:
    """The model's external ARM-E tower, or None (no tower, or one of another kind)."""
    student = getattr(model.model.vision_model, "student", None)
    return model.model.vision_model if getattr(student, "arm", None) == "E" else None


def _tower_valid(media: dict[str, Any], rows: torch.Tensor) -> torch.Tensor:
    """(batch, rows) validity of the tower's patch rows, from the processor's mask."""
    mask = media.get("pixel_attention_mask")
    if mask is None:
        return torch.ones(rows.shape[:2], device=rows.device)
    if isinstance(mask, list):
        mask = torch.stack(mask)
    return mask.to(rows.device).float()


def _norm(model: Any, state: torch.Tensor) -> torch.Tensor:
    return model.model.norm(state)


def _sample_rows(count: int, k: int, generator: torch.Generator) -> torch.Tensor:
    return torch.randperm(count, generator=generator)[: min(k, count)]


def _layer_names(n_layers: int) -> list[str]:
    return [f"L{index:02d}" for index in range(n_layers + 1)]  # L00 = spliced input rows


def model_shape(scorer: Any, _item: None) -> tuple[int, bool]:
    """(decoder layers, whether the model has an external tower)."""
    model = scorer.model
    return len(model.model.layers), model.model.vision_model is not None


def load_geometry_pair(item: dict[str, Any]) -> dict[str, Any]:
    from PIL import Image

    with Image.open(item["image"]) as handle:
        return {**item, "picture": handle.convert("RGB")}


@torch.inference_mode()
def geometry_pair(scorer: Any, item: dict[str, Any]) -> dict[str, Any]:
    """One COCO-1000 pair's measurements: the image forward's per-layer attention records,
    writes and reconstruction closure, pooled and sampled rows, and the text-only forward's
    pooled caption states (fp16 samples and fp32 pools as NumPy arrays)."""
    from attention_bridge_common import prepare_backbone_batch, run_prepared_backbone
    from caption_gradient_geometry import reference_inputs
    from reader_handoff_audit import ReaderCapture

    from vlm.inference.eval import prepare_media_inputs

    model, processor = scorer.model, scorer.processor
    external = model.model.vision_model is not None
    n_layers = len(model.model.layers)
    names = _layer_names(n_layers)
    index, tokens_per_image = item["index"], item["tokens_per_image"]
    generator = torch.Generator().manual_seed(index)
    out: dict[str, Any] = {
        kind: [] for kind in ("image_pooled", "image", "caption", "message", "intra")
    }
    blocks = PostBlockCapture(model, tower=external)
    # The attention capture hooks every layer, so it exists only around the image
    # forward and never sees the text-only forward below.
    bridge = ReaderCapture(model, query_mode="caption", capture_layers=set(range(1, n_layers + 1)))
    try:
        input_ids, labels, data_args = reference_inputs(model, processor, item["reference"])
        media = prepare_media_inputs(model, processor, [item["picture"]], [], data_args)
        batch = prepare_backbone_batch(model, input_ids, torch.ones_like(input_ids), labels, media)
        output = run_prepared_backbone(model, batch, bridge)
        if any(r is None for r in bridge.layer_records):
            raise RuntimeError("attention capture missed a layer")
        out["record"] = [dict(r) for r in bridge.layer_records if r is not None]
        image_mask = batch.image_mask[0]
        caption_positions = bridge.query_indices
        assert caption_positions is not None
        states = [batch.inputs_embeds[0]] + [layer[0] for layer in blocks.layers]  # type: ignore[index]
        img_pick = _sample_rows(int(image_mask.sum()), tokens_per_image, generator)
        cap_pick = _sample_rows(len(caption_positions), tokens_per_image, generator)
        out["picked"] = (len(img_pick), len(cap_pick))
        out["write"] = [float(bridge.write[i].float().mean()) for i in range(n_layers)]
        out["closure"] = [bridge.closure[i] for i in range(n_layers)]
        for layer, (_, state) in enumerate(zip(names, states, strict=True)):
            normed = output.last_hidden_state[0] if layer == n_layers else _norm(model, state)
            rows = state[image_mask]
            out["image_pooled"].append(normed[image_mask].float().mean(0).cpu().numpy())
            out["image"].append(rows[img_pick.to(rows.device)].half().cpu().numpy())
            out["caption"].append(
                state[caption_positions[cap_pick.to(state.device)]].half().cpu().numpy()
            )
            out["intra"].append(intra_image_omega(rows))
            if layer > 0:
                message = bridge.messages[layer - 1][0]
                out["message"].append(message[cap_pick.to(message.device)].half().cpu().numpy())
        bridge.close()
        if external and blocks.tower is not None:
            tower = blocks.tower[0]
            mask = media.get("pixel_attention_mask")
            if mask is not None:
                tower = tower[mask[0].bool().to(tower.device)]
            out["tower_pooled"] = tower.float().mean(0).cpu().numpy()
            out["tower_tokens"] = (
                tower[_sample_rows(len(tower), tokens_per_image, generator).to(tower.device)]
                .half()
                .cpu()
                .numpy()
            )
        # Text-only forward of the caption: the language model's own text geometry.
        caption_ids = processor.tokenizer(item["reference"], add_special_tokens=False)["input_ids"]
        ids = torch.tensor([caption_ids], device=model.device)
        blocks.reset()
        text_out = model.model(input_ids=ids, use_cache=False, return_dict=True)
        embeddings = model.model.embed_tokens(ids)[0]
        text_states = [embeddings] + [layer[0] for layer in blocks.layers]  # type: ignore[index]
        out["caption_pooled"] = [
            (text_out.last_hidden_state[0] if layer == n_layers else _norm(model, state))
            .float()
            .mean(0)
            .cpu()
            .numpy()
            for layer, state in enumerate(text_states)
        ]
        return out
    finally:
        bridge.close()
        blocks.close()


@torch.inference_mode()
def embedding_reference(scorer: Any, _item: None) -> dict[str, float]:
    """Dispersion of 4,096 rows of the input embedding table, the text reference."""
    table = scorer.model.model.embed_tokens.weight
    rows = torch.randperm(table.shape[0], generator=torch.Generator().manual_seed(0))[:4096]
    return dispersion(table[rows.to(table.device)])


def peak_memory_gb(_scorer: Any, _item: None) -> float | None:
    if not torch.cuda.is_available():
        return None
    return round(torch.cuda.max_memory_allocated() / 2**30, 2)


@torch.inference_mode()
def run_geometry(
    pool: ItemPool,
    coco_dir: Path,
    limit: int,
    tokens_per_image: int,
    fosc_layers: str,
    features_path: Path | None = None,
) -> dict:
    manifest = json.loads((coco_dir / "manifest.json").read_text())
    samples = manifest["samples"][: limit or None]
    ((_, (n_layers, _)),) = pool.map(model_shape, [None])
    names = _layer_names(n_layers)
    image_pooled = {name: [] for name in names}
    caption_pooled = {name: [] for name in names}
    tower_pooled: list[np.ndarray] = []
    token_sample: dict[str, dict[str, list[torch.Tensor]]] = {
        kind: {name: [] for name in names} for kind in ("image", "caption", "message")
    }
    tower_tokens: list[torch.Tensor] = []
    intra = {name: [] for name in names}
    records: list[list[dict]] = []
    writes: list[list[float]] = []
    bridge_closure = np.zeros(n_layers)
    token_owner: dict[str, list[int]] = {"image": [], "caption": []}
    start = time.time()
    work = [
        {
            "index": index,
            "image": coco_dir / sample["image"],
            "reference": sample["reference"],
            "tokens_per_image": tokens_per_image,
        }
        for index, sample in enumerate(samples)
    ]
    for item, out in pool.map(geometry_pair, work, load_geometry_pair):
        index = item["index"]
        records.append(out["record"])
        token_owner["image"] += [index] * out["picked"][0]
        token_owner["caption"] += [index] * out["picked"][1]
        writes.append(out["write"])
        bridge_closure = np.maximum(bridge_closure, out["closure"])
        for layer, name in enumerate(names):
            image_pooled[name].append(out["image_pooled"][layer])
            token_sample["image"][name].append(torch.from_numpy(out["image"][layer]))
            token_sample["caption"][name].append(torch.from_numpy(out["caption"][layer]))
            intra[name].append(out["intra"][layer])
            if layer > 0:
                token_sample["message"][name].append(torch.from_numpy(out["message"][layer - 1]))
            caption_pooled[name].append(out["caption_pooled"][layer])
        if "tower_pooled" in out:
            tower_pooled.append(out["tower_pooled"])
            tower_tokens.append(torch.from_numpy(out["tower_tokens"]))
        if (index + 1) % 50 == 0 or index + 1 == len(samples):
            print(
                f"[geometry] {index + 1}/{len(samples)} ({time.time() - start:.0f}s)",
                flush=True,
            )

    x = {name: np.stack(v) for name, v in image_pooled.items()}
    y = {name: np.stack(v) for name, v in caption_pooled.items()}
    if features_path is not None:
        save_geometry_features(
            features_path,
            keys=[str(sample["key"]) for sample in samples],
            names=names,
            pooled_image=x,
            pooled_caption=y,
            tokens={
                kind: {n: torch.cat(v).numpy() for n, v in per.items() if v}
                for kind, per in token_sample.items()
            },
            token_owner={
                "image": token_owner["image"],
                "caption": token_owner["caption"],
                "message": token_owner["caption"],
            },
            intra=intra,
            per_image={
                "write": np.asarray(writes),
                "attention_image_mass": np.asarray(
                    [[r["attention_image_mass"] for r in rec] for rec in records]
                ),
                "image_output_over_residual": np.asarray(
                    [[r["image_output_over_residual"] for r in rec] for rec in records]
                ),
            },
            pooled_tower=np.stack(tower_pooled) if tower_pooled else None,
            tokens_tower=torch.cat(tower_tokens).numpy() if tower_tokens else None,
        )
    cka = cka_matrix([x[n] for n in names], [y[n] for n in names])
    result: dict[str, Any] = {
        "n_pairs": len(samples),
        "layers": names,
        "cka_image_layer_by_caption_layer": cka.round(5).tolist(),
        "per_layer": {},
    }
    if fosc_layers == "all":
        chosen = list(names)
    else:
        step = max(1, n_layers // 4)
        chosen = sorted({names[i] for i in [0, *range(step, n_layers + 1, step), n_layers]})
    best_caption = int(cka.max(0).argmax())
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    for layer, name in enumerate(names):
        entry: dict[str, Any] = {
            "cka_matched": float(cka[layer, layer]),
            "cka_best": float(cka[layer].max()),
            "cka_best_caption_layer": names[int(cka[layer].argmax())],
            "mutual_knn10_matched": mutual_knn(x[name], y[name]),
            "intra_image_omega": float(np.mean(intra[name])),
        }
        if name in chosen:
            entry.update(unpaired_procrustes(x[name], y[name]))
        for kind in ("image", "caption", "message"):
            if token_sample[kind][name]:
                entry[f"dispersion_{kind}"] = dispersion(
                    torch.cat(token_sample[kind][name]).to(device)
                )
        if layer > 0:
            entry["attention"] = {
                key: float(np.mean([r[layer - 1][key] for r in records]))
                for key in (
                    "attention_image_mass",
                    "attention_image_mass_over_uniform",
                    "attention_modality_margin",
                    "image_output_rms",
                    "residual_input_rms",
                    "image_output_over_residual",
                    "reconstruction_relative_mae",
                )
                if key in records[0][layer - 1]
            }
            entry["attention"]["write"] = float(np.mean([w[layer - 1] for w in writes]))
            entry["attention"]["reader_closure_max"] = float(bridge_closure[layer - 1])
        result["per_layer"][name] = entry
    if tower_pooled:
        t = np.stack(tower_pooled)
        tower_cka = [linear_cka(t, y[n]) for n in names]
        result["tower"] = {
            "cka_by_caption_layer": [round(v, 5) for v in tower_cka],
            "mutual_knn10_best": mutual_knn(t, y[names[int(np.argmax(tower_cka))]]),
            **unpaired_procrustes(t, y[names[int(np.argmax(tower_cka))]]),
            "dispersion": dispersion(torch.cat(tower_tokens).to(device)),
        }
    ((_, result["input_embedding_reference"]),) = pool.map(embedding_reference, [None])
    layers = result["per_layer"]
    result["summary"] = {
        "n_pairs": len(samples),
        "cka_matched_by_layer": [round(layers[n]["cka_matched"], 4) for n in names],
        "cka_best_by_image_layer": [round(layers[n]["cka_best"], 4) for n in names],
        "best_caption_layer_overall": names[best_caption],
        "foscttm_unpaired": {n: round(layers[n]["foscttm_unpaired"], 4) for n in chosen},
        "foscttm_paired_procrustes": {
            n: round(layers[n]["foscttm_paired_procrustes"], 4) for n in chosen
        },
        "omega_image": [round(layers[n]["dispersion_image"]["omega"], 4) for n in names],
        "omega_caption": [round(layers[n]["dispersion_caption"]["omega"], 4) for n in names],
        "omega_message": [
            round(layers[n]["dispersion_message"]["omega"], 4)
            for n in names
            if "dispersion_message" in layers[n]
        ],
        "kappa_image": [round(layers[n]["dispersion_image"]["kappa"], 4) for n in names],
        "kappa_caption": [round(layers[n]["dispersion_caption"]["kappa"], 4) for n in names],
        "attention_image_mass": [
            round(layers[n]["attention"]["attention_image_mass"], 4) for n in names[1:]
        ],
        "message_over_residual": [
            round(layers[n]["attention"]["image_output_over_residual"], 5) for n in names[1:]
        ],
        "write_over_residual": [round(layers[n]["attention"]["write"], 5) for n in names[1:]],
        "omega_input_embeddings": round(result["input_embedding_reference"]["omega"], 4),
    }
    if "tower" in result:
        result["summary"]["tower_foscttm_unpaired"] = round(result["tower"]["foscttm_unpaired"], 4)
        result["summary"]["tower_omega"] = round(result["tower"]["dispersion"]["omega"], 4)
    return result


@torch.inference_mode()
def load_centroid_batch(item: dict[str, Any]) -> dict[str, Any]:
    from likelihood_suite import open_rgb

    return {**item, "pictures": [open_rgb(path) for path in item["images"]]}


@torch.inference_mode()
def centroid_batch(scorer: Any, item: dict[str, Any]) -> dict[str, np.ndarray]:
    """One batch's mean image row after every layer (and the tower's), by layer name."""
    from attention_bridge_common import (
        padded_image_rows,
        prepare_backbone_batch,
        run_prepared_backbone,
    )

    from vlm.inference.eval import prepare_media_inputs

    model, processor = scorer.model, scorer.processor
    external = model.model.vision_model is not None
    n_layers = len(model.model.layers)
    blocks = PostBlockCapture(model, tower=external)
    tower_model = arm_e_tower(model) if external else None
    tower_layers = TowerLayerCapture(tower_model) if tower_model is not None else None
    try:
        images = item["pictures"]
        media = prepare_media_inputs(model, processor, images, [], scorer.data_args)
        ids = torch.full((len(images), 1), scorer.data_args.image_token_index, device=model.device)
        batch = prepare_backbone_batch(model, ids, torch.ones_like(ids), None, media)
        output = run_prepared_backbone(model, batch)
        pooled: dict[str, np.ndarray] = {}
        states = [batch.inputs_embeds] + list(blocks.layers)
        for layer, state in enumerate(states):
            assert state is not None
            normed = output.last_hidden_state if layer == n_layers else _norm(model, state)
            rows, valid = padded_image_rows(normed, batch.image_mask)
            mean = (rows.float() * valid[..., None]).sum(1) / valid.sum(1, keepdim=True)
            pooled[f"L{layer:02d}"] = mean.cpu().numpy()
        if external and blocks.tower is not None:
            tower = blocks.tower.float()
            valid = _tower_valid(media, tower)
            mean = (tower * valid[..., None]).sum(1) / valid.sum(1, keepdim=True)
            pooled["tower"] = mean.cpu().numpy()
        if tower_layers is not None:
            assert tower_layers.layers[0] is not None
            valid = _tower_valid(media, tower_layers.layers[0])
            for name, mean in tower_layers.pooled(valid).items():
                pooled[name] = mean.cpu().numpy()
        return pooled
    finally:
        blocks.close()
        if tower_layers is not None:
            tower_layers.close()


def tower_layer_names(scorer: Any, _item: None) -> list[str] | None:
    """The ARM-E tower's layer names (T00 on), or None without one."""
    model = scorer.model
    tower = arm_e_tower(model) if model.model.vision_model is not None else None
    if tower is None:
        return None
    return [f"T{index:02d}" for index in range(len(tower.student.model.layers) + 1)]


def run_centroid(
    pool: ItemPool,
    imagenet: Path,
    train_per_class: int,
    val_per_class: int,
    batch_size: int,
    limit: int,
    correct_path: Path | None = None,
) -> dict:
    from likelihood_suite import imagenet100_classes, imagenet100_train, imagenet100_val

    classes = imagenet100_classes(imagenet)
    train = imagenet100_train(imagenet, classes, train_per_class)
    val = imagenet100_val(imagenet, classes, val_per_class)
    if limit:
        train = [s for i, s in enumerate(train) if i % train_per_class < max(1, limit // 100)]
        val = [s for i, s in enumerate(val) if i % val_per_class < max(1, limit // 100)]
    ((_, (n_layers, _)),) = pool.map(model_shape, [None])
    ((_, tower_names),) = pool.map(tower_layer_names, [None])

    def features(samples: list[dict]) -> dict[str, np.ndarray]:
        pooled: dict[str, list[np.ndarray]] = {}
        start = time.time()
        chunks = [
            {"images": [imagenet / s["image"] for s in samples[begin : begin + batch_size]]}
            for begin in range(0, len(samples), batch_size)
        ]
        done = 0
        for chunk, batch in pool.map(centroid_batch, chunks, load_centroid_batch):
            for name, mean in batch.items():
                pooled.setdefault(name, []).append(mean)
            done += len(chunk["images"])
            if done % (batch_size * 20) == 0 or done == len(samples):
                print(f"[centroid] {done}/{len(samples)} ({time.time() - start:.0f}s)", flush=True)
        return {k: np.concatenate(v) for k, v in pooled.items()}

    train_features = features(train)
    val_features = features(val)
    train_labels = np.asarray([s["label"] for s in train])
    val_labels = np.asarray([s["label"] for s in val])
    accuracy = {}
    hits: dict[str, str] = {}
    for name, xs in train_features.items():
        mean = xs.mean(0, keepdims=True)

        def unit(a: np.ndarray) -> np.ndarray:
            a = a - mean
            return a / np.linalg.norm(a, axis=1, keepdims=True).clip(1e-12)

        tr, va = unit(xs), unit(val_features[name])
        centroids = np.stack([tr[train_labels == c].mean(0) for c in range(len(classes))])
        centroids /= np.linalg.norm(centroids, axis=1, keepdims=True).clip(1e-12)
        hit = (va @ centroids.T).argmax(1) == val_labels
        accuracy[name] = float(hit.mean())
        hits[name] = "".join("1" if h else "0" for h in hit)
    if correct_path is not None:
        write_json(
            correct_path,
            {
                "val_images": [s["image"] for s in val],
                "val_labels": val_labels.tolist(),
                "hit_by_layer": hits,
            },
        )
    layers = [k for k in accuracy if k.startswith("L")]
    best = max(layers, key=accuracy.__getitem__)
    summary = {
        "accuracy_last_layer": accuracy[f"L{n_layers:02d}"],
        "accuracy_best_layer": accuracy[best],
        "best_layer": best,
        "accuracy_tower": accuracy.get("tower"),
        "n_val": len(val),
        "chance": 0.01,
    }
    if tower_names is not None:
        best_tower = max(tower_names, key=accuracy.__getitem__)
        summary.update(
            accuracy_tower_last_layer=accuracy[tower_names[-1]],
            accuracy_tower_best_layer=accuracy[best_tower],
            best_tower_layer=best_tower,
        )
    return {
        "task": "imagenet100_nearest_centroid",
        "classes": "every tenth of the sorted 1000 ImageNet-1k synsets",
        "n_train": len(train),
        "n_val": len(val),
        "accuracy_by_layer": accuracy,
        "summary": summary,
    }


def save_geometry_features(
    path: Path,
    *,
    keys: list[str],
    names: list[str],
    pooled_image: dict[str, np.ndarray],
    pooled_caption: dict[str, np.ndarray],
    tokens: dict[str, dict[str, np.ndarray]],
    token_owner: dict[str, list[int]],
    intra: dict[str, list[float]],
    per_image: dict[str, np.ndarray],
    pooled_tower: np.ndarray | None = None,
    tokens_tower: np.ndarray | None = None,
) -> None:
    """The per-image material behind geometry.json, for geometry_stats.py's bootstrap.

    Pooled states are (layers, images, d) and token rows (layers, tokens, d), both
    fp16 as sampled; `owner_<kind>` names each token row's image; messages exist from
    L01 on, so `tokens_message` has one layer fewer than the names."""
    arrays: dict[str, np.ndarray] = {
        "keys": np.asarray(keys),
        "layers": np.asarray(names),
        "pooled_image": np.stack([pooled_image[n] for n in names]).astype(np.float16),
        "pooled_caption": np.stack([pooled_caption[n] for n in names]).astype(np.float16),
        "intra_image_omega": np.asarray([intra[n] for n in names], dtype=np.float32),
    }
    for kind, per in tokens.items():
        arrays[f"tokens_{kind}"] = np.stack([per[n] for n in names if n in per])
        arrays[f"owner_{kind}"] = np.asarray(token_owner[kind], dtype=np.int32)
    for name, value in per_image.items():
        arrays[f"per_image_{name}"] = value.astype(np.float32).T  # (layers, images)
    if pooled_tower is not None:
        arrays["pooled_tower"] = pooled_tower.astype(np.float16)
    if tokens_tower is not None:
        arrays["tokens_tower"] = tokens_tower
    temporary = path.with_name(path.name + ".tmp.npz")
    np.savez(temporary, **arrays)
    temporary.replace(path)


def _json_default(value: Any) -> Any:
    if isinstance(value, np.generic):
        return value.item()
    raise TypeError(type(value))


def write_json(path: Path, value: Any) -> None:
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2, default=_json_default) + "\n")
    temporary.replace(path)


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--tasks", default="geometry,centroid")
    parser.add_argument("--coco1000", type=Path, default=Path(os.environ.get("VLM_COCO1000", ".")))
    parser.add_argument("--imagenet", type=Path, default=Path(os.environ.get("VLM_IMAGENET", ".")))
    parser.add_argument(
        "--limit", type=int, default=0, help="COCO pairs / ImageNet images, for a smoke run"
    )
    parser.add_argument("--tokens-per-image", type=int, default=8)
    parser.add_argument("--foscttm-layers", choices=("quartiles", "all"), default="quartiles")
    parser.add_argument("--centroid-train-per-class", type=int, default=50)
    parser.add_argument("--centroid-val-per-class", type=int, default=50)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument(
        "--save-features",
        action="store_true",
        help="also write geometry_features.npz and centroid_correct.json (geometry_stats.py)",
    )
    parser.add_argument(
        "--workers",
        type=int,
        default=default_workers(),
        help="model processes sharing the GPU (default $VLM_EVAL_WORKERS or 1); each COCO "
        "pair and centroid batch still runs alone",
    )
    args = parser.parse_args()
    from likelihood_suite import CaptionScorer

    tasks = [t for t in args.tasks.split(",") if t]
    if set(tasks) - {"geometry", "centroid"}:
        raise ValueError(f"unknown tasks {tasks}")
    args.output_dir.mkdir(parents=True, exist_ok=True)
    with ItemPool(CaptionScorer, (args.checkpoint,), args.workers) as pool:
        run_tasks(pool, tasks, args)


def run_tasks(scorer: ItemPool, tasks: list[str], args: argparse.Namespace) -> None:
    for task in tasks:
        start = time.time()
        if task == "geometry":
            result = run_geometry(
                scorer,
                args.coco1000,
                args.limit,
                args.tokens_per_image,
                args.foscttm_layers,
                args.output_dir / "geometry_features.npz" if args.save_features else None,
            )
            name = "geometry.json"
        else:
            result = run_centroid(
                scorer,
                args.imagenet,
                args.centroid_train_per_class,
                args.centroid_val_per_class,
                args.batch_size,
                args.limit,
                args.output_dir / "centroid_correct.json" if args.save_features else None,
            )
            name = "centroid_probe.json"
        result["checkpoint"] = str(args.checkpoint.resolve())
        result["limit"] = args.limit
        result["seconds"] = round(time.time() - start, 1)
        # A worker's peak, which is the whole run's with one worker.
        ((_, result["max_cuda_memory_gb"]),) = scorer.map(peak_memory_gb, [None])
        write_json(args.output_dir / name, result)
        print(
            f"[{task}] done in {result['seconds']}s: {json.dumps(result['summary'], default=_json_default)[:600]}",
            flush=True,
        )
        if not math.isfinite(result["seconds"]):
            raise RuntimeError("unreachable")


if __name__ == "__main__":
    main()
