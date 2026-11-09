"""C1 readout: every condition's COCO-1000 and ReCap-256 scores, paired contrasts, shares of G.

  uv run --no-sync python experiments/2026-11-09-c1-twopass-split/analyze.py [results dir]

Reads results/<split>/coco1000.json.gz and recap256.jsonl (run.sh), the content-token
COCO-1000 files of N-dist and X-dist (results/reference/, the svlm-content-token-rescore
scorings at 7c2c25f8) and their committed ReCap-256 files (SMA-64), and writes
results/analysis.json.

Metrics (token-weighted, ratio of sums over images):
  content    COCO correct-image NLL over every non-EOS target but the last (primary)
  caption    COCO correct-image NLL over every non-EOS target
  dependence COCO content NLL with the shuffled image minus with the correct one
  recap      ReCap-256 correct-image NLL over caption[1:] + EOS (tier A's ReCap NLL)
  recap_dependence  ReCap shuffled minus correct
G on a metric is its N-dist minus X-dist value (for the dependences X-dist minus N-dist,
so that a larger dependence closes more). "share" is the share of G a condition closes,
(N-dist - condition) / G; a contrast X - Y is reported in nats and as share(Y) - share(X)
(the share of G it loses). "kept" puts B0, B0.5 and B1 on A's scale: the share of A's
late reading (cut-all - A) an insertion keeps, (cut-all - X) / (cut-all - A).
95% intervals: 10,000 paired image bootstrap draws, seed 20261002, the same draws for
every condition and both references.
"""

from __future__ import annotations

import gzip
import json
import sys
from pathlib import Path
from typing import Any

import numpy as np

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
SMA64 = REPO / "experiments/2026-11-06-twopass-benchmarks/results"
SPLITS = [
    "full",
    "a",
    "a-sink-cut",
    "b0",
    "b0.5",
    "b1",
    "c",
    "c-1d-rope",
    "cut-all",
    "cut-all-sink-cut",
]
CONTRASTS = [
    ("full", "a", "first-half reading (full - A)"),
    ("b0", "a", "B0 - A"),
    ("b0.5", "a", "B0.5 - A"),
    ("b1", "a", "B1 - A"),
    ("b1", "b0.5", "B1 - B0.5"),
    ("b0.5", "b0", "B0.5 - B0"),
    ("c", "full", "text weights, directional (C - full)"),
    ("c-1d-rope", "full", "C with 1D RoPE - full"),
    ("a-sink-cut", "a", "sink cut in layers 1-14 (A sink-cut - A)"),
    ("cut-all", "a", "no reading at all, sink kept (cut-all - A)"),
    ("cut-all-sink-cut", "cut-all", "sink cut in every layer"),
]
# A's late reading kept by each insertion: (cut-all - X) / (cut-all - A), 1 = all of what
# text gains from reading the image in layers 15-28 with layers 1-14 intact, 0 = none.
KEPT = ["b0", "b0.5", "b1"]
DRAWS, SEED = 10000, 20261002
LOWER_IS_BETTER = {"content": True, "caption": True, "recap": True}


def load_json(path: Path) -> dict:
    opener = gzip.open if path.suffix == ".gz" else open
    with opener(path, "rt") as handle:
        return json.load(handle)


def coco_arrays(path: Path) -> dict[str, Any]:
    rows = {r["key"]: r for r in load_json(path)["rows"]}
    keys = sorted(rows)
    get = lambda f: np.asarray([rows[k][f] for k in keys], dtype=np.float64)  # noqa: E731
    content_tokens = get("content_tokens")
    caption_tokens = get("target_tokens") - 1.0
    return {
        "keys": keys,
        "content": (get("correct_content_nll_sum"), content_tokens),
        "caption": (get("correct_nll_sum") - get("correct_eos_nll"), caption_tokens),
        "dependence": (
            get("shuffled_content_nll_sum") - get("correct_content_nll_sum"),
            content_tokens,
        ),
    }


def recap_arrays(path: Path) -> dict[str, Any]:
    rows = {}
    for line in path.read_text().splitlines():
        if line:
            row = json.loads(line)
            rows[row["key"]] = row
    keys = sorted(rows)
    get = lambda f: np.asarray([rows[k][f] for k in keys], dtype=np.float64)  # noqa: E731
    tokens = get("target_tokens")
    return {
        "keys": keys,
        "recap": (get("image"), tokens),
        "recap_dependence": (get("shuffled") - get("image"), tokens),
    }


def ratio(pair: tuple[np.ndarray, np.ndarray], draws: np.ndarray | None = None):
    num, den = pair
    if draws is None:
        return float(num.sum() / den.sum())
    return num[draws].sum(1) / den[draws].sum(1)


def interval(values: np.ndarray) -> list[float]:
    return [float(np.percentile(values, 2.5)), float(np.percentile(values, 97.5))]


def summarize(tables: dict[str, dict], metrics: list[str], n_items: int) -> dict:
    draws = np.random.default_rng(SEED).integers(0, n_items, size=(DRAWS, n_items))
    out: dict = {"metrics": {}, "contrasts": {}, "late_reading_kept": {}}
    for metric in metrics:
        point = {name: ratio(t[metric]) for name, t in tables.items()}
        boot = {name: ratio(t[metric], draws) for name, t in tables.items()}
        sign = 1.0 if LOWER_IS_BETTER.get(metric, False) else -1.0
        gap = sign * (point["n-dist"] - point["x-dist"])
        gap_boot = sign * (boot["n-dist"] - boot["x-dist"])
        share = {n: sign * (point["n-dist"] - point[n]) / gap for n in point}
        share_boot = {n: sign * (boot["n-dist"] - boot[n]) / gap_boot for n in boot}
        out["metrics"][metric] = {
            "G": gap,
            "G_ci": interval(gap_boot),
            "value": point,
            "share_of_G": share,
            "share_of_G_ci": {n: interval(v) for n, v in share_boot.items()},
        }
        for x, y, label in CONTRASTS:
            if x not in point or y not in point:
                continue
            entry = out["contrasts"].setdefault(f"{x} vs {y}", {"label": label})
            entry[metric] = {
                "delta": point[x] - point[y],
                "delta_ci": interval(boot[x] - boot[y]),
                "share_lost": share[y] - share[x],
                "share_lost_ci": interval(share_boot[y] - share_boot[x]),
            }
        if "a" in point and "cut-all" in point:
            span, span_boot = point["cut-all"] - point["a"], boot["cut-all"] - boot["a"]
            out["late_reading_kept"][metric] = {
                n: {
                    "kept": (point["cut-all"] - point[n]) / span,
                    "kept_ci": interval((boot["cut-all"] - boot[n]) / span_boot),
                }
                for n in KEPT
                if n in point
            }
    return out


def main() -> None:
    results = Path(sys.argv[1]) if len(sys.argv) > 1 else HERE / "results"
    reference = HERE / "results/reference"
    coco = {
        "n-dist": coco_arrays(reference / "n-dist-s42.coco1000.json.gz"),
        "x-dist": coco_arrays(reference / "x-dist-s42.coco1000.json.gz"),
    }
    recap = {
        "n-dist": recap_arrays(SMA64 / "n-dist-s42/recap256.jsonl"),
        "x-dist": recap_arrays(SMA64 / "x-dist-s42/recap256.jsonl"),
    }
    for split in SPLITS:
        path = results / split / "coco1000.json.gz"
        if path.exists():
            coco[split] = coco_arrays(path)
        path = results / split / "recap256.jsonl"
        if path.exists():
            recap[split] = recap_arrays(path)
    for tables in (coco, recap):
        keys = {name: t["keys"] for name, t in tables.items()}
        first = next(iter(keys.values()))
        if any(k != first for k in keys.values()):
            raise ValueError(f"image sets differ: { {n: len(k) for n, k in keys.items()} }")
    anchor = load_json(reference / "n-selfdistill-own-s42-twopass.coco1000.json.gz")["rows"]
    full = load_json(results / "full/coco1000.json.gz")["rows"]
    fields = [f for f in anchor[0] if f.endswith(("_sum", "_nll"))]
    worst = max(abs(a[f] - b[f]) for a, b in zip(anchor, full, strict=True) for f in fields)
    committed_recap = recap_arrays(SMA64 / "n-selfdistill-own-s42-twopass/recap256.jsonl")
    recap_worst = max(
        float(np.abs(committed_recap[m][0] - recap["full"][m][0]).max())
        for m in ("recap", "recap_dependence")
    )
    analysis = {
        "anchor": {
            "coco_full_vs_committed_max_abs_row_diff": worst,
            "recap_full_vs_committed_max_abs_row_diff": recap_worst,
        },
        "coco": summarize(coco, ["content", "caption", "dependence"], len(coco["full"]["keys"])),
        "recap": summarize(recap, ["recap", "recap_dependence"], len(recap["full"]["keys"])),
        "maps": load_json(results / "maps.json"),
    }
    (results / "analysis.json").write_text(json.dumps(analysis, indent=1) + "\n")
    print(json.dumps(analysis["anchor"]))
    for task in ("coco", "recap"):
        for metric, m in analysis[task]["metrics"].items():
            print(f"\n{task} {metric}: G {m['G']:.4f} {m['G_ci']}")
            for name, value in m["value"].items():
                lo, hi = m["share_of_G_ci"][name]
                print(
                    f"  {name:18s} {value:.4f}  share {m['share_of_G'][name]:+.3f} [{lo:+.3f}, {hi:+.3f}]"
                )
        for name, c in analysis[task]["contrasts"].items():
            for metric, v in c.items():
                if metric == "label":
                    continue
                d, (lo, hi) = v["delta"], v["delta_ci"]
                s, (slo, shi) = v["share_lost"], v["share_lost_ci"]
                print(
                    f"  {name:24s} {metric:16s} {d:+.4f} [{lo:+.4f}, {hi:+.4f}]  "
                    f"share lost {s:+.3f} [{slo:+.3f}, {shi:+.3f}]"
                )
        for metric, kept in analysis[task]["late_reading_kept"].items():
            for name, v in kept.items():
                lo, hi = v["kept_ci"]
                print(f"  kept {metric:16s} {name:5s} {v['kept']:+.3f} [{lo:+.3f}, {hi:+.3f}]")


if __name__ == "__main__":
    main()
