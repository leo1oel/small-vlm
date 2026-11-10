"""Three-pass readout: each condition's COCO-1000 and ReCap-256 scores against two-pass.

  uv run --no-sync python experiments/2026-11-10-three-pass/analyze.py [results dir]

Reads results/<model>/<condition>/coco1000.json.gz and recap256.jsonl (run.sh), the
content-token COCO-1000 files of N-dist and X-dist that C1 committed
(experiments/2026-11-09-c1-twopass-split/results/reference/) and their ReCap-256 files
(SMA-64, experiments/2026-11-06-twopass-benchmarks/results/), and writes
results/analysis.json. The metrics, G, shares of G and bootstrap draws are C1's
(its analyze.py, imported here): token-weighted ratios of sums over images, G = N-dist
minus X-dist (flipped for the dependences), share = (N-dist - condition) / G, 95%
intervals over 10,000 paired image draws with seed 20261002, the same draws for every
condition and both references. Each condition is contrasted with its own model's two-pass
row, X - two-pass in nats and as the share of G it gains.

Anchor: each model's two-pass row against the committed scorings, every per-image NLL field
both files have (S-own: C1's content-token reference; S: SMA-64's COCO file, which predates
the content fields; ReCap: SMA-64's recap256.jsonl for both).
"""

from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
C1 = REPO / "experiments/2026-11-09-c1-twopass-split"
SMA64 = REPO / "experiments/2026-11-06-twopass-benchmarks/results"
_spec = importlib.util.spec_from_file_location("c1_analyze", C1 / "analyze.py")
assert _spec is not None and _spec.loader is not None
c1 = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(c1)

MODELS = {
    "own": {
        "label": "S-own",
        "coco_anchor": C1 / "results/reference/n-selfdistill-own-s42-twopass.coco1000.json.gz",
        "recap_anchor": SMA64 / "n-selfdistill-own-s42-twopass/recap256.jsonl",
    },
    "s": {
        "label": "S",
        "coco_anchor": SMA64 / "n-selfdistill-s42-twopass/coco1000.json.gz",
        "recap_anchor": SMA64 / "n-selfdistill-s42-twopass/recap256.jsonl",
    },
}
ORDER = ["two-pass", "e", "e-ridge", "t", "t-ridge", "ee", "ee-ridge", "tt", "tt-ridge"]
COCO_METRICS = ["content", "caption", "dependence"]
RECAP_METRICS = ["recap", "recap_dependence"]


def conditions(results: Path, model: str) -> list[str]:
    found = {p.name for p in (results / model).iterdir() if p.is_dir()}
    found -= {"cost"}
    unknown = found - set(ORDER)
    if unknown:
        raise ValueError(f"{model}: unknown conditions {sorted(unknown)}")
    return [c for c in ORDER if c in found]


def anchor(results: Path, model: str) -> dict:
    spec = MODELS[model]
    committed = c1.load_json(spec["coco_anchor"])["rows"]
    ours = c1.load_json(results / model / "two-pass/coco1000.json.gz")["rows"]
    if [r["key"] for r in committed] != [r["key"] for r in ours]:
        raise ValueError(f"{model}: anchor rows are not the same images")
    fields = [f for f in committed[0] if f.endswith(("_sum", "_nll")) and f in ours[0]]
    coco = max(abs(a[f] - b[f]) for a, b in zip(committed, ours, strict=True) for f in fields)
    lines = (results / model / "two-pass/recap256.jsonl").read_text().splitlines()
    ours_recap = {r["key"]: r for r in map(json.loads, filter(None, lines))}
    lines = spec["recap_anchor"].read_text().splitlines()
    committed_recap = {r["key"]: r for r in map(json.loads, filter(None, lines))}
    if set(ours_recap) != set(committed_recap):
        raise ValueError(f"{model}: ReCap anchor rows are not the same images")
    recap = max(
        abs(committed_recap[k][f] - ours_recap[k][f])
        for k in ours_recap
        for f in ("image", "shuffled", "image_first", "shuffled_first", "target_tokens")
    )
    return {
        "coco_fields": fields,
        "coco_max_abs_row_diff": coco,
        "recap_max_abs_row_diff": recap,
        "coco_committed": str(spec["coco_anchor"].relative_to(REPO)),
        "recap_committed": str(spec["recap_anchor"].relative_to(REPO)),
    }


def summarize(tables: dict[str, dict], metrics: list[str], names: list[str]) -> dict:
    n_items = len(tables["two-pass"]["keys"])
    draws = np.random.default_rng(c1.SEED).integers(0, n_items, size=(c1.DRAWS, n_items))
    out: dict = {"metrics": {}, "vs_two_pass": {}}
    for metric in metrics:
        point = {name: c1.ratio(t[metric]) for name, t in tables.items()}
        boot = {name: c1.ratio(t[metric], draws) for name, t in tables.items()}
        sign = 1.0 if c1.LOWER_IS_BETTER.get(metric, False) else -1.0
        gap = sign * (point["n-dist"] - point["x-dist"])
        gap_boot = sign * (boot["n-dist"] - boot["x-dist"])
        share = {n: sign * (point["n-dist"] - point[n]) / gap for n in point}
        share_boot = {n: sign * (boot["n-dist"] - boot[n]) / gap_boot for n in boot}
        out["metrics"][metric] = {
            "G": gap,
            "G_ci": c1.interval(gap_boot),
            "value": point,
            "share_of_G": share,
            "share_of_G_ci": {n: c1.interval(v) for n, v in share_boot.items()},
        }
        for name in names:
            if name == "two-pass":
                continue
            entry = out["vs_two_pass"].setdefault(name, {})
            entry[metric] = {
                "delta": point[name] - point["two-pass"],
                "delta_ci": c1.interval(boot[name] - boot["two-pass"]),
                "share_gained": share[name] - share["two-pass"],
                "share_gained_ci": c1.interval(share_boot[name] - share_boot["two-pass"]),
            }
    return out


def main() -> None:
    results = Path(sys.argv[1]) if len(sys.argv) > 1 else HERE / "results"
    reference = C1 / "results/reference"
    analysis: dict = {"references": {}, "models": {}}
    analysis["references"] = {
        "coco": {
            "n-dist": str((reference / "n-dist-s42.coco1000.json.gz").relative_to(REPO)),
            "x-dist": str((reference / "x-dist-s42.coco1000.json.gz").relative_to(REPO)),
        },
        "recap": {
            "n-dist": str((SMA64 / "n-dist-s42/recap256.jsonl").relative_to(REPO)),
            "x-dist": str((SMA64 / "x-dist-s42/recap256.jsonl").relative_to(REPO)),
        },
    }
    for model in MODELS:
        if not (results / model / "two-pass").exists():
            continue
        names = conditions(results, model)
        coco = {
            "n-dist": c1.coco_arrays(reference / "n-dist-s42.coco1000.json.gz"),
            "x-dist": c1.coco_arrays(reference / "x-dist-s42.coco1000.json.gz"),
        }
        recap = {
            "n-dist": c1.recap_arrays(SMA64 / "n-dist-s42/recap256.jsonl"),
            "x-dist": c1.recap_arrays(SMA64 / "x-dist-s42/recap256.jsonl"),
        }
        for name in names:
            path = results / model / name / "coco1000.json.gz"
            if path.exists():
                coco[name] = c1.coco_arrays(path)
            path = results / model / name / "recap256.jsonl"
            if path.exists():
                recap[name] = c1.recap_arrays(path)
        for tables in (coco, recap):
            first = tables["n-dist"]["keys"]
            if any(t["keys"] != first for t in tables.values()):
                raise ValueError(f"{model}: image sets differ")
        entry: dict = {
            "label": MODELS[model]["label"],
            "anchor": anchor(results, model),
            "coco": summarize(coco, COCO_METRICS, [n for n in names if n in coco]),
            "recap": summarize(recap, RECAP_METRICS, [n for n in names if n in recap]),
        }
        maps = results / model / "maps.json"
        if maps.exists():
            entry["maps"] = c1.load_json(maps)
        analysis["models"][model] = entry
    (results / "analysis.json").write_text(json.dumps(analysis, indent=1) + "\n")
    for model, entry in analysis["models"].items():
        print(f"\n== {entry['label']}  anchor {json.dumps(entry['anchor'])}")
        for task in ("coco", "recap"):
            for metric, m in entry[task]["metrics"].items():
                print(f"{task} {metric}: G {m['G']:.4f} {m['G_ci']}")
                for name, value in m["value"].items():
                    lo, hi = m["share_of_G_ci"][name]
                    share = m["share_of_G"][name]
                    print(f"  {name:10s} {value:.4f}  share {share:+.3f} [{lo:+.3f}, {hi:+.3f}]")
            for name, c in entry[task]["vs_two_pass"].items():
                for metric, v in c.items():
                    d, (lo, hi) = v["delta"], v["delta_ci"]
                    s, (slo, shi) = v["share_gained"], v["share_gained_ci"]
                    print(
                        f"  {name:10s} - two-pass {metric:16s} {d:+.4f} [{lo:+.4f}, {hi:+.4f}]"
                        f"  share gained {s:+.3f} [{slo:+.3f}, {shi:+.3f}]"
                    )


if __name__ == "__main__":
    main()
