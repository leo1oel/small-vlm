"""Image-bootstrap intervals for geometry_eval.py's measurements, and paired arm differences.

geometry_eval.py --save-features writes, per checkpoint, every COCO image's pooled image
and caption states and a sample of its token rows (geometry_features.npz) and each
ImageNet-100 validation image's centroid-probe hit per layer (centroid_correct.json).
This script resamples images with replacement, with the same draws for every arm, so
each arm's statistic gets a 95% interval and each difference between two arms is paired
over images. Per layer and per arm:

  omega, kappa, mean norm  of image rows, caption rows and visual messages (PT5): over the
                           token rows of the resampled images, rows of two images paired as
                           often as both were drawn, two rows of one image once per draw
                           of it (never across its copies); kappa also without the rows
                           above TRIM x the layer's median norm (the massive-activation
                           rows that dominate a text layer's norm spread)
  intra-image omega        mean over images
  write, attention mass,   the visual message's L2 norm over the residual entering the
  message RMS ratio        layer, text-to-image attention mass and the message's RMS over
                           the residual's (N7), means over images
  CKA                      debiased linear CKA (unbiased HSIC, Nguyen et al. 2021) between
                           pooled image rows at layer l and the text-only caption states at
                           layer l (N3); its draws are random halves of the images without
                           replacement (half_counts), shared by every arm, since duplicated
                           images inflate CKA; geometry.json keeps the biased point values;
                           for an external arm, also the tower output against every
                           caption layer
  mutual k-NN              mean over images of the k = 10 neighbour overlap
  centroid accuracy        over the resampled validation images, per layer (LM layers L*,
                           an external tower's output and an ARM-E tower's layers T*); an
                           arm evaluated with --tasks centroid alone has only these, and a
                           pair of arms gets the paired difference at every shared layer

Reading-layer aggregates average a per-layer statistic over --reading-layers within each
draw; the relative measures are image or message minus caption at the same layer, and
their absolute value (`distance`). Teacher features (teacher_geometry.py) enter as an arm
with only a tower. ReCap-256 image use (read_shock_score.py) and the Spearman correlation
across arms of any two per-arm summaries come with the same draws.

  python devtools/geometry_stats.py --arm control=<eval dir> --arm external=<eval dir> \\
      [--teacher siglip2=<dir>] [--recap control=<recap256.jsonl>] \\
      [--pair control:external] --output stats.json
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from typing import Any

import numpy as np

DRAWS = 2000
SEED = 20261014
HALF_SEED = SEED + 3
READING = "L13-L20"  # 0.46-0.71 of a 28-layer depth, the design report's reading layers
TRIM = 10.0
KINDS = ("image", "caption", "message")


def layer_range(spec: str, names: list[str]) -> list[str]:
    start, _, stop = spec.partition("-")
    first, last = names.index(start), names.index(stop or start)
    return names[first : last + 1]


def draw_counts(n: int, draws: int, seed: int) -> np.ndarray:
    """(draws, n) multinomial counts of n images drawn with replacement; row 0 is the
    point estimate (every image once)."""
    rng = np.random.default_rng(seed)
    counts = np.zeros((draws + 1, n), dtype=np.float64)
    counts[0] = 1.0
    picks = rng.integers(n, size=(draws, n))
    for row, pick in enumerate(picks, start=1):
        counts[row] = np.bincount(pick, minlength=n)
    return counts


def half_counts(n: int, draws: int, seed: int) -> np.ndarray:
    """(draws, n) indicators of a random half of the images, without replacement; row 0
    is every image. A smooth statistic on n/2 images drawn without replacement varies about
    as much as on all n (finite-population correction), and no image is ever duplicated,
    which a pair statistic such as CKA would read as extra similarity."""
    rng = np.random.default_rng(seed)
    counts = np.zeros((draws + 1, n), dtype=np.float64)
    counts[0] = 1.0
    for row in range(1, draws + 1):
        counts[row, rng.permutation(n)[: n // 2]] = 1.0
    return counts


def interval(values: np.ndarray) -> dict[str, Any]:
    """values[0] is the point estimate, values[1:] the bootstrap draws."""
    finite = values[1:][np.isfinite(values[1:])]
    low, high = np.quantile(finite, [0.025, 0.975]) if len(finite) else (math.nan, math.nan)
    return {"value": float(values[0]), "ci95": [float(low), float(high)]}


def difference(a: np.ndarray, b: np.ndarray) -> dict[str, Any]:
    """Paired b - a from two arms' draws on the same image resamples."""
    out = interval(b - a)
    low, high = out["ci95"]
    return {"difference": out["value"], "ci95": [low, high], "excludes_zero": low > 0 or high < 0}


def weighted_omega(tokens: np.ndarray, owner: np.ndarray, counts: np.ndarray) -> np.ndarray:
    """PORTAL's cosine dispersion (std of pairwise cosine over pairs of distinct rows) for
    every row of `counts` (draws x images); `owner` names each token row's image. Image i
    drawn c_i times brings c_i copies of its rows: rows of two different images pair
    c_i * c_j times, and two rows of one image pair once per copy (c_i times), never
    across copies, so resampling does not double the weight of within-image pairs."""
    unit = tokens / np.linalg.norm(tokens, axis=1, keepdims=True).clip(1e-12)
    cosine = unit @ unit.T
    np.fill_diagonal(cosine, 0.0)
    square = cosine * cosine
    images = counts.shape[1]
    same = owner[:, None] == owner[None, :]
    within = np.zeros((images, 3))  # per image: sum of cos, of cos^2, ordered pair count
    np.add.at(within[:, 0], owner, (cosine * same).sum(1))
    np.add.at(within[:, 1], owner, (square * same).sum(1))
    np.add.at(within[:, 2], owner, same.sum(1) - 1.0)
    w = counts[:, owner].astype(np.float32)
    extra = (counts * counts - counts) @ within  # cross-copy pairs, removed below
    first = np.einsum("dn,dn->d", w @ cosine, w) - extra[:, 0]
    second = np.einsum("dn,dn->d", w @ square, w) - extra[:, 1]
    pairs = w.sum(1).astype(np.float64) ** 2 - (w * w).sum(1) - extra[:, 2]
    mean = first / pairs
    return np.sqrt(np.maximum(second / pairs - mean * mean, 0.0)).astype(np.float64)


def weighted_kappa(norms: np.ndarray, weights: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """(kappa = std|z| / mean|z|, mean|z|) for every row of `weights`."""
    total = weights.sum(1)
    mean = weights @ norms / total
    var = weights @ (norms * norms) / total - mean * mean
    return np.sqrt(np.maximum(var, 0.0)) / mean, mean


def gram(x: np.ndarray) -> np.ndarray:
    x = x.astype(np.float64)
    return x @ x.T


def weighted_hsic(k0: np.ndarray, ell0: np.ndarray, counts: np.ndarray) -> np.ndarray:
    """Unbiased HSIC (Song et al. 2012) of the images each row of the 0/1 `counts` keeps,
    from Gram matrices with zeroed diagonals."""
    c = counts
    n = c.sum(1)
    kc, lc = c @ k0, c @ ell0
    trace = np.einsum("dn,dn->d", c @ (k0 * ell0), c)
    sum_k = np.einsum("dn,dn->d", kc, c)
    sum_l = np.einsum("dn,dn->d", lc, c)
    cross = np.einsum("dn,dn,dn->d", c, kc, lc)
    return (trace + sum_k * sum_l / ((n - 1) * (n - 2)) - 2.0 * cross / (n - 2)) / (n * (n - 3))


def weighted_cka(x: np.ndarray, y: np.ndarray, counts: np.ndarray) -> np.ndarray:
    """Debiased linear CKA (Nguyen et al. 2021) of x and y over the images each row of the
    0/1 `counts` keeps (half_counts)."""
    k, ell = gram(x), gram(y)
    np.fill_diagonal(k, 0.0)
    np.fill_diagonal(ell, 0.0)
    xy = weighted_hsic(k, ell, counts)
    return xy / np.sqrt(weighted_hsic(k, k, counts) * weighted_hsic(ell, ell, counts))


def knn_overlap(x: np.ndarray, y: np.ndarray, k: int = 10) -> np.ndarray:
    """Per-sample overlap of the k cosine nearest neighbours in the two spaces."""

    def neighbours(a: np.ndarray) -> np.ndarray:
        a = a.astype(np.float64)
        a = a / np.linalg.norm(a, axis=1, keepdims=True).clip(1e-12)
        sim = a @ a.T
        np.fill_diagonal(sim, -np.inf)
        return np.argsort(-sim, axis=1)[:, :k]

    k = min(k, len(x) - 1)
    nx, ny = neighbours(x), neighbours(y)
    return np.asarray([len(set(a) & set(b)) / k for a, b in zip(nx, ny, strict=True)])


def weighted_mean(values: np.ndarray, counts: np.ndarray) -> np.ndarray:
    return counts @ values / counts.sum(1)


class ArmStats:
    """Every per-layer statistic of one arm as (draws + 1) arrays on shared resamples."""

    def __init__(self, name: str, counts: np.ndarray, keys: np.ndarray):
        self.name = name
        self.counts = counts
        self.keys = keys
        self.layers: list[str] = []
        self.series: dict[str, dict[str, np.ndarray]] = {}  # stat -> layer -> draws
        self.scalars: dict[str, np.ndarray] = {}

    def put(self, stat: str, layer: str, values: np.ndarray) -> None:
        self.series.setdefault(stat, {})[layer] = values

    def reading(self, stat: str, layers: list[str]) -> np.ndarray | None:
        per = self.series.get(stat, {})
        if not all(layer in per for layer in layers):
            return None
        return np.mean([per[layer] for layer in layers], axis=0)


def load_features(directory: Path) -> dict[str, np.ndarray]:
    with np.load(directory / "geometry_features.npz", allow_pickle=False) as data:
        return {key: data[key] for key in data.files}


def arm_geometry(name: str, directory: Path, counts: np.ndarray) -> ArmStats:
    data = load_features(directory)
    names = [str(n) for n in data["layers"]]
    stats = ArmStats(name, counts, data["keys"])
    halves = half_counts(counts.shape[1], counts.shape[0] - 1, HALF_SEED)
    stats.layers = names
    if "pooled_image" in data:
        for index, layer in enumerate(names):
            x = data["pooled_image"][index].astype(np.float64)
            y = data["pooled_caption"][index].astype(np.float64)
            stats.put("cka_matched", layer, weighted_cka(x, y, halves))
            stats.put("mutual_knn10", layer, weighted_mean(knn_overlap(x, y), counts))
            stats.put(
                "intra_image_omega", layer, weighted_mean(data["intra_image_omega"][index], counts)
            )
    for kind in KINDS:
        key = f"tokens_{kind}"
        if key not in data:
            continue
        owner = data[f"owner_{kind}"]
        weights = counts[:, owner]
        kind_layers = names[len(names) - len(data[key]) :]  # messages start at L01
        for index, layer in enumerate(kind_layers):
            tokens = data[key][index].astype(np.float32)
            norms = np.linalg.norm(tokens.astype(np.float64), axis=1)
            stats.put(f"omega_{kind}", layer, weighted_omega(tokens, owner, counts))
            kappa, mean = weighted_kappa(norms, weights)
            stats.put(f"kappa_{kind}", layer, kappa)
            stats.put(f"mean_norm_{kind}", layer, mean)
            keep = norms <= TRIM * np.median(norms)
            trimmed, _ = weighted_kappa(norms[keep], weights[:, keep])
            stats.put(f"kappa_trimmed_{kind}", layer, trimmed)
    for stat in ("write", "attention_image_mass", "image_output_over_residual"):
        key = f"per_image_{stat}"
        if key in data:
            for index, layer in enumerate(names[1:]):
                stats.put(stat, layer, weighted_mean(data[key][index], counts))
    if "pooled_tower" in data:
        tower = data["pooled_tower"].astype(np.float64)
        for index, layer in enumerate(names):
            if "pooled_caption" in data:
                stats.put(
                    "tower_cka",
                    layer,
                    weighted_cka(tower, data["pooled_caption"][index].astype(np.float64), halves),
                )
    if "tokens_tower" in data:
        tokens = data["tokens_tower"].astype(np.float32)
        owner = np.repeat(np.arange(len(tower)), len(tokens) // len(tower))
        if len(owner) == len(tokens):
            weights = counts[:, owner]
            stats.scalars["tower_omega"] = weighted_omega(tokens, owner, counts)
            norms = np.linalg.norm(tokens.astype(np.float64), axis=1)
            stats.scalars["tower_kappa"], _ = weighted_kappa(norms, weights)
    for kind in ("image", "message"):
        for stat in ("omega", "kappa", "kappa_trimmed"):
            ours, text = (
                stats.series.get(f"{stat}_{kind}", {}),
                stats.series.get(f"{stat}_caption", {}),
            )
            for layer in ours:
                if layer in text:
                    stats.put(f"{stat}_{kind}_minus_caption", layer, ours[layer] - text[layer])
                    stats.put(f"{stat}_{kind}_distance", layer, np.abs(ours[layer] - text[layer]))
    return stats


def centroid_draws(path: Path, draws: int, seed: int) -> dict[str, np.ndarray]:
    data = json.loads(path.read_text())
    hits = {
        layer: np.asarray([c == "1" for c in v], dtype=np.float64)
        for layer, v in data["hit_by_layer"].items()
    }
    n = len(next(iter(hits.values())))
    counts = draw_counts(n, draws, seed + 1)
    return {layer: weighted_mean(hit, counts) for layer, hit in hits.items()}


def recap_draws(
    path: Path, keys: np.ndarray | None, draws: int, seed: int
) -> dict[str, np.ndarray]:
    """ReCap-256 image use per token on its own image resamples (shared across arms)."""
    from eval_stats import recap_rows

    rows = recap_rows(path)
    order = np.argsort(rows["keys"])
    if keys is not None and not np.array_equal(rows["keys"][order], keys):
        raise ValueError(f"{path} does not cover the same ReCap-256 images as the other arms")
    counts = draw_counts(len(order), draws, seed + 2)
    tokens = counts @ rows["tokens"][order]
    out = {"nll_image": counts @ rows["image"][order] / tokens}
    for condition in ("shuffled", "text_only", "gray"):
        if condition in rows:
            out[f"gap_{condition}"] = counts @ (rows[condition] - rows["image"])[order] / tokens
    return out


def spearman(xs: np.ndarray, ys: np.ndarray) -> np.ndarray:
    """Spearman correlation across arms (columns) for every draw (rows)."""

    def ranks(a: np.ndarray) -> np.ndarray:
        return np.argsort(np.argsort(a, axis=1), axis=1).astype(np.float64)

    rx, ry = ranks(xs), ranks(ys)
    rx -= rx.mean(1, keepdims=True)
    ry -= ry.mean(1, keepdims=True)
    return (rx * ry).sum(1) / np.sqrt((rx * rx).sum(1) * (ry * ry).sum(1))


def arm_reading(
    arm: ArmStats, reading: str, entry: dict[str, Any], values: dict[str, np.ndarray]
) -> None:
    """One arm's per-layer intervals and reading-layer aggregates into `entry`, and the
    aggregates' draws into `values` for the pairs and correlations."""
    layers = layer_range(reading, arm.layers)
    for stat, per in arm.series.items():
        entry["per_layer"][stat] = {layer: interval(v) for layer, v in per.items()}
        value = arm.reading(stat, layers)
        if value is not None:
            entry["reading"][stat] = interval(value)
            values[stat] = value
    if "tower_cka" in arm.series:
        best = max(arm.series["tower_cka"], key=lambda layer: arm.series["tower_cka"][layer][0])
        entry["tower_cka_best"] = {"caption_layer": best, **interval(arm.series["tower_cka"][best])}
        values["tower_cka_best"] = arm.series["tower_cka"][best]
    for stat, value in arm.scalars.items():
        entry[stat] = interval(value)


def summarize(
    arms: dict[str, Path],
    teachers: dict[str, Path],
    recaps: dict[str, Path],
    pairs: list[tuple[str, str]],
    reading: str,
    draws: int,
    seed: int,
) -> dict[str, Any]:
    keys = None
    stats: dict[str, ArmStats] = {}
    counts = None
    for name, directory in {**arms, **teachers}.items():
        if name in arms and not (directory / "geometry_features.npz").exists():
            continue  # a centroid-only evaluation (geometry_eval.py --tasks centroid)
        with np.load(directory / "geometry_features.npz", allow_pickle=False) as data:
            arm_keys = data["keys"]
        if keys is None:
            keys = arm_keys
            counts = draw_counts(len(keys), draws, seed)
        elif not np.array_equal(keys, arm_keys):
            raise ValueError(f"{name} was measured on other images than {next(iter(stats))}")
        assert counts is not None
        stats[name] = arm_geometry(name, directory, counts)
        print(f"[geometry-stats] {name}: {len(stats[name].series)} statistics", flush=True)
    recap_keys = None
    recap: dict[str, dict[str, np.ndarray]] = {}
    for name, path in recaps.items():
        from eval_stats import recap_rows

        sorted_keys = np.sort(recap_rows(path)["keys"])
        recap_keys = sorted_keys if recap_keys is None else recap_keys
        recap[name] = recap_draws(path, recap_keys, draws, seed)
    centroid_files = {
        name: directory / "centroid_correct.json"
        for name, directory in arms.items()
        if (directory / "centroid_correct.json").exists()
    }
    images = {
        name: json.loads(path.read_text()).get("val_images")
        for name, path in centroid_files.items()
    }
    if len({json.dumps(v) for v in images.values()}) > 1:
        raise ValueError("the arms' centroid probes scored different validation images")
    centroid = {name: centroid_draws(path, draws, seed) for name, path in centroid_files.items()}
    if empty := [name for name in arms if name not in stats and name not in centroid]:
        raise FileNotFoundError(
            f"{empty} hold neither geometry_features.npz nor centroid_correct.json"
        )
    out: dict[str, Any] = {
        "draws": draws,
        "seed": seed,
        "reading_layers": reading,
        "n_images": int(len(keys)) if keys is not None else 0,
        "trim": TRIM,
        "arms": {},
        "pairs": {},
    }
    reading_values: dict[str, dict[str, np.ndarray]] = {}
    for name in dict.fromkeys([*arms, *teachers]):
        entry: dict[str, Any] = {"per_layer": {}, "reading": {}}
        if name in stats:
            arm_reading(stats[name], reading, entry, reading_values.setdefault(name, {}))
        if name in centroid:
            per = centroid[name]
            entry["centroid_accuracy"] = {layer: interval(v) for layer, v in per.items()}
            lm = [layer for layer in per if layer.startswith("L")]
            best = max(lm, key=lambda layer: per[layer][0])
            entry["centroid_best"] = {"layer": best, **interval(per[best])}
            reading_values.setdefault(name, {})["centroid_best"] = per[best]
        if name in recap:
            entry["recap256"] = {stat: interval(v) for stat, v in recap[name].items()}
            for stat, v in recap[name].items():
                reading_values.setdefault(name, {})[f"recap_{stat}"] = v
        out["arms"][name] = entry
    for a, b in pairs:
        shared = sorted(set(reading_values.get(a, {})) & set(reading_values.get(b, {})))
        out["pairs"][f"{b} - {a}"] = {
            stat: difference(reading_values[a][stat], reading_values[b][stat]) for stat in shared
        }
        if a in centroid and b in centroid:
            out["pairs"][f"{b} - {a}"]["centroid_accuracy"] = {
                layer: difference(centroid[a][layer], centroid[b][layer])
                for layer in centroid[a]
                if layer in centroid[b]
            }
    ranked = [name for name in arms if name in recap and name in reading_values]
    if len(ranked) >= 3:
        target = np.stack([reading_values[n]["recap_gap_shuffled"] for n in ranked], axis=1)
        correlations: dict[str, Any] = {"arms": ranked}
        for stat in ("cka_matched", "centroid_best", "mutual_knn10", "omega_image_distance"):
            if all(stat in reading_values[n] for n in ranked):
                xs = np.stack([reading_values[n][stat] for n in ranked], axis=1)
                correlations[stat] = interval(spearman(xs, target))
        if "cka_matched" in correlations and "centroid_best" in correlations:
            xs_cka = np.stack([reading_values[n]["cka_matched"] for n in ranked], axis=1)
            xs_probe = np.stack([reading_values[n]["centroid_best"] for n in ranked], axis=1)
            rho = spearman(xs_cka, target) - spearman(xs_probe, target)
            correlations["cka_minus_probe"] = interval(rho)
            correlations["share_draws_cka_above_probe"] = float(np.mean(rho[1:] > 0))
        out["spearman_vs_recap_gap_shuffled"] = correlations
    return out


def _named(values: list[str]) -> dict[str, Path]:
    out = {}
    for value in values:
        name, _, path = value.partition("=")
        if not path:
            raise SystemExit(f"expected NAME=PATH, got {value!r}")
        out[name] = Path(path)
    return out


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--arm", action="append", default=[], help="NAME=geometry eval dir")
    parser.add_argument("--teacher", action="append", default=[], help="NAME=teacher dir")
    parser.add_argument("--recap", action="append", default=[], help="NAME=recap256.jsonl")
    parser.add_argument("--pair", action="append", default=[], help="A:B, reported as B - A")
    parser.add_argument("--reading-layers", default=READING)
    parser.add_argument("--draws", type=int, default=DRAWS)
    parser.add_argument("--seed", type=int, default=SEED)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    pairs = []
    for pair in args.pair:
        a, _, b = pair.partition(":")
        pairs.append((a, b))
    result = summarize(
        _named(args.arm),
        _named(args.teacher),
        _named(args.recap),
        pairs,
        args.reading_layers,
        args.draws,
        args.seed,
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=1) + "\n")
    print(f"[geometry-stats] wrote {args.output}")


if __name__ == "__main__":
    main()
