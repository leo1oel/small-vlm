"""Intervals for caption_attention_cuts.py's scores, and N4's encoding-vs-reading overlay.

Every number is a ratio of sums over images (caption-token NLL summed over images over
their caption tokens) with a 95% image-bootstrap interval; arms scored on the same
images share their draws, so differences between arms are paired.

  table  per arm and cut: correct-image NLL, the shuffle gap (shuffled - correct), the
         cut's NLL increase over no cut, and the share of the no-cut gap the cut
         removes; --pair A:B adds B - A for each of them.
  depth  N4: per arm, the reading curve r(l), the correct-image NLL increase of every
         sliding window [l, l + w) spread evenly over its w layers and averaged over the
         windows covering l; the encoding curve p(l), the nearest-centroid probe of the
         image rows that layer l reads (geometry_eval.py's centroid_correct.json, layer
         L<l>: the rows entering block l + 1); and the share of sum_l r(l) at layers
         where p(l) < 0.9 max p. The probe and the cuts are resampled independently
         (ImageNet-100 validation images, COCO or ReCap images), each with draws shared
         across arms. The reading curve's centre of mass (in layers) answers N10.

  python devtools/cuts_stats.py table --arm control=cuts.jsonl ... [--pair a:b] --output t.json
  python devtools/cuts_stats.py depth --arm control=cuts.jsonl:centroid_correct.json ... \\
      [--pair a:b] [--threshold 0.9] --output d.json
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import numpy as np
from geometry_stats import draw_counts, interval

DRAWS = 10_000
SEED = 20261014


def load_cuts(path: Path) -> dict[str, Any]:
    lines = [json.loads(line) for line in path.read_text().splitlines() if line]
    header, rows = lines[0]["header"], sorted(lines[1:], key=lambda r: r["key"])
    cuts = list(header["cuts"])
    out: dict[str, Any] = {
        "keys": np.asarray([r["key"] for r in rows]),
        "tokens": np.asarray([r["caption_tokens"] for r in rows], dtype=np.float64),
        "cuts": cuts,
        "depth": int(header["depth"]),
        "layers": {name: list(layers) for name, layers in header["cuts"].items()},
    }
    for condition in header["conditions"]:
        out[condition] = np.asarray(
            [[r[condition][name][0] for name in cuts] for r in rows], dtype=np.float64
        )
    return out


def shared_counts(arms: dict[str, dict[str, Any]], draws: int, seed: int) -> np.ndarray:
    keys = None
    for name, data in arms.items():
        if keys is None:
            keys = data["keys"]
        elif not np.array_equal(keys, data["keys"]):
            raise ValueError(f"{name} was scored on other images")
    assert keys is not None
    return draw_counts(len(keys), draws, seed)


def cut_draws(data: dict[str, Any], counts: np.ndarray) -> dict[str, dict[str, np.ndarray]]:
    tokens = counts @ data["tokens"]
    correct = counts @ data["correct"] / tokens[:, None]  # draws x cuts
    out: dict[str, dict[str, np.ndarray]] = {}
    for column, name in enumerate(data["cuts"]):
        entry = {
            "nll_correct": correct[:, column],
            "nll_increase": correct[:, column] - correct[:, 0],
        }
        if "shuffled" in data:
            shuffled = counts @ data["shuffled"] / tokens[:, None]
            gap = shuffled - correct
            entry["gap_shuffled"] = gap[:, column]
            entry["gap_removed_share"] = 1.0 - gap[:, column] / gap[:, 0]
        out[name] = entry
    return out


def table(arms: dict[str, Path], pairs: list[tuple[str, str]], draws: int, seed: int) -> dict:
    data = {name: load_cuts(path) for name, path in arms.items()}
    counts = shared_counts(data, draws, seed)
    values = {name: cut_draws(d, counts) for name, d in data.items()}
    out: dict[str, Any] = {"draws": draws, "seed": seed, "arms": {}, "pairs": {}}
    for name, per in values.items():
        out["arms"][name] = {
            "n_images": len(data[name]["keys"]),
            "caption_tokens": int(data[name]["tokens"].sum()),
            "cuts": {
                cut: {stat: interval(v) for stat, v in stats.items()} for cut, stats in per.items()
            },
        }
    for a, b in pairs:
        shared = [cut for cut in values[a] if cut in values[b]]
        out["pairs"][f"{b} - {a}"] = {
            cut: {
                stat: _difference(values[a][cut][stat], values[b][cut][stat])
                for stat in values[a][cut]
                if stat in values[b][cut]
            }
            for cut in shared
        }
    return out


def _difference(a: np.ndarray, b: np.ndarray) -> dict[str, Any]:
    out = interval(b - a)
    low, high = out["ci95"]
    return {"difference": out["value"], "ci95": [low, high], "excludes_zero": low > 0 or high < 0}


def reading_curve(data: dict[str, Any], counts: np.ndarray) -> np.ndarray:
    """(draws, depth): each window's NLL increase spread over its layers, averaged over
    the windows covering each layer."""
    depth = data["depth"]
    per = cut_draws(data, counts)
    total = np.zeros((counts.shape[0], depth))
    cover = np.zeros(depth)
    for name, layers in data["layers"].items():
        if not name.startswith("window_"):
            continue
        effect = per[name]["nll_increase"] / len(layers)
        for layer in layers:
            total[:, layer] += effect
            cover[layer] += 1
    if not cover.all():
        raise ValueError("the windows must cover every layer")
    return total / cover


def probe_curve(path: Path, depth: int, draws: int, seed: int) -> np.ndarray:
    """(draws, depth): centroid accuracy of the rows each layer's attention reads."""
    hits = json.loads(path.read_text())["hit_by_layer"]
    matrix = np.asarray(
        [[c == "1" for c in hits[f"L{layer:02d}"]] for layer in range(depth)], dtype=np.float64
    )
    counts = draw_counts(matrix.shape[1], draws, seed + 1)
    return counts @ matrix.T / counts.sum(1, keepdims=True)


def share_below(reading: np.ndarray, probe: np.ndarray, threshold: float) -> np.ndarray:
    below = probe < threshold * probe.max(1, keepdims=True)
    return (reading * below).sum(1) / reading.sum(1)


def depth(
    arms: dict[str, tuple[Path, Path]],
    pairs: list[tuple[str, str]],
    threshold: float,
    draws: int,
    seed: int,
) -> dict:
    data = {name: load_cuts(cuts) for name, (cuts, _) in arms.items()}
    counts = shared_counts(data, draws, seed)
    shares: dict[str, np.ndarray] = {}
    out: dict[str, Any] = {"draws": draws, "seed": seed, "threshold": threshold, "arms": {}}
    for name, (_, centroid) in arms.items():
        reading = reading_curve(data[name], counts)
        probe = probe_curve(centroid, data[name]["depth"], draws, seed)
        shares[name] = share_below(reading, probe, threshold)
        peak = probe[0].max()
        out["arms"][name] = {
            "share_below": interval(shares[name]),
            "reading_curve": [interval(reading[:, layer]) for layer in range(reading.shape[1])],
            "probe_curve": [interval(probe[:, layer]) for layer in range(probe.shape[1])],
            "probe_peak": float(peak),
            "probe_peak_layer": int(probe[0].argmax()),
            "layers_below": [int(x) for x in np.flatnonzero(probe[0] < threshold * peak)],
            "reading_total": interval(reading.sum(1)),
            # N10: where reading happens, the reading curve's centre of mass in layers.
            "reading_center_layer": interval(
                (reading * np.arange(reading.shape[1])).sum(1) / reading.sum(1)
            ),
        }
    out["pairs"] = {f"{b} - {a}": _difference(shares[a], shares[b]) for a, b in pairs}
    return out


def _pairs(values: list[str]) -> list[tuple[str, str]]:
    return [tuple(v.split(":", 1)) for v in values]  # type: ignore[misc]


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    sub = parser.add_subparsers(dest="command", required=True)
    for name in ("table", "depth"):
        p = sub.add_parser(name)
        p.add_argument("--arm", action="append", required=True)
        p.add_argument("--pair", action="append", default=[])
        p.add_argument("--draws", type=int, default=DRAWS)
        p.add_argument("--seed", type=int, default=SEED)
        p.add_argument("--output", type=Path, required=True)
        if name == "depth":
            p.add_argument("--threshold", type=float, default=0.9)
    args = parser.parse_args()
    if args.command == "table":
        arms = {}
        for value in args.arm:
            arm, _, path = value.partition("=")
            arms[arm] = Path(path)
        result = table(arms, _pairs(args.pair), args.draws, args.seed)
    else:
        arms_depth = {}
        for value in args.arm:
            arm, _, paths = value.partition("=")
            cuts, _, centroid = paths.partition(":")
            arms_depth[arm] = (Path(cuts), Path(centroid))
        result = depth(arms_depth, _pairs(args.pair), args.threshold, args.draws, args.seed)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=1) + "\n")
    print(f"[cuts-stats] wrote {args.output}")


if __name__ == "__main__":
    main()
