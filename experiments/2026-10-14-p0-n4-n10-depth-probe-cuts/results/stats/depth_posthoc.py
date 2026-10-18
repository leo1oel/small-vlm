"""Post-hoc companions to cuts_stats.py depth (SMA-17), on the same bootstrap draws.

The pre-registered share and reading centre are ratios over a signed reading curve, which
is ill-defined when early windows lower the NLL (external arms). These use the positive
part r+(l) = max(r(l), 0) per draw:
  share_below_pos   sum r+ * [p < 0.9 max p] / sum r+
  center_pos        sum r+ * l / sum r+
  encoding_at_read  sum r+ * p(l) / max p / sum r+  (how finished the rows are where text reads)
and the same three on the shuffle-gap curve g(l): each window's drop in the shuffled -
correct gap, spread over its layers like r(l).
"""

import argparse
import json
from pathlib import Path

import numpy as np
from cuts_stats import DRAWS, SEED, cut_draws, load_cuts, probe_curve, reading_curve, shared_counts
from geometry_stats import interval


def gap_curve(data, counts):
    depth = data["depth"]
    per = cut_draws(data, counts)
    base = per["none"]["gap_shuffled"] if "none" in per else None
    total = np.zeros((counts.shape[0], depth))
    cover = np.zeros(depth)
    for name, layers in data["layers"].items():
        if not name.startswith("window_"):
            continue
        effect = (base - per[name]["gap_shuffled"]) / len(layers)
        for layer in layers:
            total[:, layer] += effect
            cover[layer] += 1
    return total / cover


def summaries(curve, probe, threshold):
    pos = np.clip(curve, 0, None)
    mass = pos.sum(1)
    rel = probe / probe.max(1, keepdims=True)
    below = rel < threshold
    layers = np.arange(curve.shape[1])
    return {
        "share_below_pos": (pos * below).sum(1) / mass,
        "center_pos": (pos * layers).sum(1) / mass,
        "encoding_at_read": (pos * rel).sum(1) / mass,
        "negative_mass": np.clip(curve, None, 0).sum(1),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--arm", action="append", required=True)
    ap.add_argument("--pair", action="append", default=[])
    ap.add_argument("--threshold", type=float, default=0.9)
    ap.add_argument("--output", type=Path, required=True)
    args = ap.parse_args()
    arms = {}
    for spec in args.arm:
        name, paths = spec.split("=", 1)
        cuts, centroid = paths.split(":")
        arms[name] = (Path(cuts), Path(centroid))
    data = {n: load_cuts(c) for n, (c, _) in arms.items()}
    print({n: sorted(d["layers"])[:3] for n, d in data.items()}, flush=True)
    counts = shared_counts(data, DRAWS, SEED)
    raw, out = {}, {"draws": DRAWS, "seed": SEED, "threshold": args.threshold, "arms": {}}
    for name, (_, centroid) in arms.items():
        probe = probe_curve(centroid, data[name]["depth"], DRAWS, SEED)
        r = reading_curve(data[name], counts)
        g = gap_curve(data[name], counts)
        raw[name] = {
            "nll": summaries(r, probe, args.threshold),
            "gap": summaries(g, probe, args.threshold),
        }
        out["arms"][name] = {
            kind: {k: interval(v) for k, v in s.items()} for kind, s in raw[name].items()
        }
        out["arms"][name]["gap_curve"] = [interval(g[:, layer]) for layer in range(g.shape[1])]
    out["pairs"] = {}
    for p in args.pair:
        a, b = p.split(":", 1)
        out["pairs"][f"{b} - {a}"] = {
            kind: {k: interval(raw[b][kind][k] - raw[a][kind][k]) for k in raw[a][kind]}
            for kind in raw[a]
        }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(out, indent=1))
    print(f"wrote {args.output}")


if __name__ == "__main__":
    main()
