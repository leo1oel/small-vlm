"""P mechanism readout: COCO-1000 and ReCap-256 scores of every condition on P, shares of G,
paired contrasts against P's full path, C1's contrasts on P next to S-own's, and the
dose-response's ordering.

  uv run --no-sync python experiments/2026-11-11-p-mechanism/analyze.py [results dir]

Reads results/<cond>/coco1000.json.gz and recap256.jsonl (run.sh); the committed rows:
  G endpoints   N-dist and X-dist content-token COCO-1000 rows of the SMA-65 readout
                (experiments/2026-11-10-sma65-tillicum-readout/results/<arm>/coco1000.json.gz)
                and their ReCap-256 rows of SMA-64
                (experiments/2026-11-06-twopass-benchmarks/results/<arm>/recap256.jsonl)
  P anchor      P's committed two-pass rows of the SMA-65 readout (COCO and ReCap)
  S-own C1      experiments/2026-11-09-c1-twopass-split/results/<split>/, scored on the
                same 1,000 COCO images and 256 ReCap images, entered as "own:<split>"
and writes results/analysis.json.

Metrics are C1's (token-weighted ratios of sums over images): content (primary), caption,
dependence (shuffled minus correct content NLL), recap, recap_dependence. Share of G is
(N-dist - condition) / (N-dist - X-dist), sign flipped for the dependences. A contrast X - Y
is in nats with its share of G lost, share(Y) - share(X). "kept" is C1's share of A's late
reading an insertion keeps, (cut-all - X) / (cut-all - A), per model. 95% intervals: 10,000
paired image bootstrap draws, seed 20261002 (C1's), the same draws for every table.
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
READOUT = REPO / "experiments/2026-11-10-sma65-tillicum-readout/results"
SMA64 = REPO / "experiments/2026-11-06-twopass-benchmarks/results"
C1 = REPO / "experiments/2026-11-09-c1-twopass-split/results"
SPLITS = ["full", "a", "a-sink-cut", "b0", "b0.5", "b1", "c", "cut-all"]
DEPTHS = [7, 14, 20, 24]
CONDITIONS = SPLITS + [f"d{d}-ridge" for d in DEPTHS] + [f"d{d}" for d in DEPTHS]
C1_CONTRASTS = [
    ("full", "a", "first-half reading (full - A)"),
    ("b0", "a", "B0 - A"),
    ("b0.5", "a", "B0.5 - A"),
    ("b1", "a", "B1 - A"),
    ("b1", "b0.5", "B1 - B0.5"),
    ("a-sink-cut", "a", "sink cut in layers 1-14"),
    ("cut-all", "a", "no reading at all (cut-all - A)"),
    ("c", "full", "image weights in the second pass, directional (C - full)"),
]
DOSE = [f"d{d}-ridge" for d in DEPTHS] + ["full"]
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
    return {
        "keys": keys,
        "content": (get("correct_content_nll_sum"), content_tokens),
        "caption": (get("correct_nll_sum") - get("correct_eos_nll"), get("target_tokens") - 1.0),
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


def contrast(point, boot, share, share_boot, x: str, y: str) -> dict[str, Any]:
    return {
        "delta": point[x] - point[y],
        "delta_ci": interval(boot[x] - boot[y]),
        "share_lost": share[y] - share[x],
        "share_lost_ci": interval(share_boot[y] - share_boot[x]),
    }


def summarize(tables: dict[str, dict], metrics: list[str], n_items: int) -> dict:
    draws = np.random.default_rng(SEED).integers(0, n_items, size=(DRAWS, n_items))
    out: dict = {
        "metrics": {},
        "vs_full": {},
        "c1": {},
        "c1_p_minus_own": {},
        "late_reading_kept": {},
        "dose": {},
    }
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
        out["vs_full"][metric] = {
            n: contrast(point, boot, share, share_boot, n, "full")
            for n in point
            if n not in ("full", "n-dist", "x-dist") and not n.startswith("own:")
        }
        for prefix, slot in (("", "p"), ("own:", "own")):
            for x, y, label in C1_CONTRASTS:
                if prefix + x not in point or prefix + y not in point:
                    continue
                entry = out["c1"].setdefault(f"{x} vs {y}", {"label": label})
                entry.setdefault(slot, {})[metric] = contrast(
                    point, boot, share, share_boot, prefix + x, prefix + y
                )
            if prefix + "a" in point and prefix + "cut-all" in point:
                a, cut = prefix + "a", prefix + "cut-all"
                span, span_boot = point[cut] - point[a], boot[cut] - boot[a]
                out["late_reading_kept"].setdefault(slot, {})[metric] = {
                    n: {
                        "kept": (point[cut] - point[prefix + n]) / span,
                        "kept_ci": interval((boot[cut] - boot[prefix + n]) / span_boot),
                    }
                    for n in KEPT
                    if prefix + n in point
                }
        # P minus S-own on each C1 contrast's share lost (the pattern comparison).
        for x, y, _ in C1_CONTRASTS:
            names = (x, y, "own:" + x, "own:" + y)
            if not all(n in point for n in names):
                continue
            p_lost = share[y] - share[x]
            own_lost = share["own:" + y] - share["own:" + x]
            p_boot = share_boot[y] - share_boot[x]
            own_boot = share_boot["own:" + y] - share_boot["own:" + x]
            out["c1_p_minus_own"].setdefault(f"{x} vs {y}", {})[metric] = {
                "p_share_lost": p_lost,
                "own_share_lost": own_lost,
                "difference": p_lost - own_lost,
                "difference_ci": interval(p_boot - own_boot),
            }
        dose = [n for n in DOSE if n in point]
        if len(dose) > 1:
            shares = np.stack([share_boot[n] for n in dose], 1)
            out["dose"][metric] = {
                "order": dose,
                "share": [share[n] for n in dose],
                "share_ci": [interval(share_boot[n]) for n in dose],
                "steps": {
                    f"{b} - {a}": {
                        "share_gained": share[b] - share[a],
                        "share_gained_ci": interval(share_boot[b] - share_boot[a]),
                    }
                    for a, b in zip(dose, dose[1:], strict=False)
                },
                "monotone_fraction_of_draws": float(np.all(np.diff(shares, axis=1) > 0, 1).mean()),
                "monotone_point": bool(np.all(np.diff([share[n] for n in dose]) > 0)),
            }
    return out


def anchor(committed: dict[str, Any], scored: dict[str, Any], metrics: list[str]) -> float:
    if committed["keys"] != scored["keys"]:
        raise ValueError("anchor image sets differ")
    return max(float(np.abs(committed[m][i] - scored[m][i]).max()) for m in metrics for i in (0, 1))


def main() -> None:
    results = Path(sys.argv[1]) if len(sys.argv) > 1 else HERE / "results"
    coco = {
        "n-dist": coco_arrays(READOUT / "n-dist-s42/coco1000.json.gz"),
        "x-dist": coco_arrays(READOUT / "x-dist-s42/coco1000.json.gz"),
    }
    recap = {
        "n-dist": recap_arrays(SMA64 / "n-dist-s42/recap256.jsonl"),
        "x-dist": recap_arrays(SMA64 / "x-dist-s42/recap256.jsonl"),
    }
    for name in CONDITIONS:
        path = results / name / "coco1000.json.gz"
        if path.exists():
            coco[name] = coco_arrays(path)
        path = results / name / "recap256.jsonl"
        if path.exists():
            recap[name] = recap_arrays(path)
    for split in SPLITS:
        path = C1 / split / "coco1000.json.gz"
        if path.exists():
            coco["own:" + split] = coco_arrays(path)
        path = C1 / split / "recap256.jsonl"
        if path.exists():
            recap["own:" + split] = recap_arrays(path)
    for tables in (coco, recap):
        first = next(iter(tables.values()))["keys"]
        if any(t["keys"] != first for t in tables.values()):
            raise ValueError(
                f"image sets differ: { {n: len(t['keys']) for n, t in tables.items()} }"
            )
    committed = READOUT / "n-twopass-s42-twopass"
    analysis = {
        "anchor": {
            "coco_full_vs_committed_max_abs_row_diff": anchor(
                coco_arrays(committed / "coco1000.json.gz"),
                coco["full"],
                ["content", "caption", "dependence"],
            ),
        },
        "coco": summarize(coco, ["content", "caption", "dependence"], len(coco["full"]["keys"])),
    }
    if "full" in recap:
        analysis["anchor"]["recap_full_vs_committed_max_abs_row_diff"] = anchor(
            recap_arrays(committed / "recap256.jsonl"), recap["full"], ["recap", "recap_dependence"]
        )
        analysis["recap"] = summarize(
            recap, ["recap", "recap_dependence"], len(recap["full"]["keys"])
        )
    for name in ("maps-c1.json", "maps-depth.json"):
        if (results / name).exists():
            analysis[name.removesuffix(".json")] = load_json(results / name)
    (results / "analysis.json").write_text(json.dumps(analysis, indent=1) + "\n")
    print(json.dumps(analysis["anchor"]))
    for task in ("coco", "recap"):
        if task not in analysis:
            continue
        for metric, m in analysis[task]["metrics"].items():
            print(f"\n{task} {metric}: G {m['G']:.4f} {m['G_ci']}")
            for name, value in m["value"].items():
                lo, hi = m["share_of_G_ci"][name]
                print(
                    f"  {name:16s} {value:.4f}  share {m['share_of_G'][name]:+.3f} [{lo:+.3f}, {hi:+.3f}]"
                )
        for name, c in analysis[task]["c1_p_minus_own"].items():
            for metric, v in c.items():
                lo, hi = v["difference_ci"]
                print(
                    f"  P-own {name:14s} {metric:16s} P {v['p_share_lost']:+.3f} own "
                    f"{v['own_share_lost']:+.3f} diff {v['difference']:+.3f} [{lo:+.3f}, {hi:+.3f}]"
                )
        for metric, d in analysis[task]["dose"].items():
            print(
                f"  dose {metric}: {d['order']} {[round(s, 3) for s in d['share']]} monotone draws {d['monotone_fraction_of_draws']:.3f}"
            )


if __name__ == "__main__":
    main()
