"""Readout of the P early-read arms (A, M) against P, N-dist and X-dist on Tillicum.

Every likelihood measurement uses the SMA-65 Tillicum readout's loaders and its paired
bootstrap (experiments/2026-11-10-sma65-tillicum-readout/readout.py: one set of draws per
measurement over the items every arm shares, 10,000 draws, 2,000 image-cluster draws for
POPE, seed 20261014), so every contrast and share is on the same draws. P, N-dist and
X-dist read the rows that readout committed (its ARMS); A and M read results/<arm>/ here.

Writes results/readout.json and results/readout.md:

  - each arm's score on every measurement with its 95% CI;
  - the contrasts A - P, M - P, M - A and each arm against N-dist and X-dist, with
    SMA-64's verdict at the SMA-64/65/66 margins (better / worse / matches / unresolved);
  - the share of G, (arm - N-dist) / (X-dist - N-dist), and the share of P's gain kept,
    (arm - N-dist) / (P - N-dist), on the same draws;
  - CAPEval C and P (one judge pass per new arm; P's, N-dist's and X-dist's committed
    passes), by eval_stats' two-level paired bootstrap, at SMA-64's 2.0 pp margin;
  - the owner's reading table: A and M each "good" (matches or beats P on COCO-1000
    content-token NLL), "bad" (worse) or "unresolved", and the row that holds.

  PYTHONPATH=$PWD/src:$PWD/devtools python experiments/2026-11-10-p-early-read-arms/readout.py \
      --p-capeval <dir with P's judge/pass-*> [--sugarcrepe-manifest <manifest.json>]

--p-capeval is P's seed-runner judge directory, extracted from the SMA-65 branch
(experiments/2026-11-07-twopass-reader/results/n-twopass-s42-twopass/judge at
P_CAPEVAL_SOURCE); without it CAPEval is reported for A, M, N-dist and X-dist only.
"""

from __future__ import annotations

import argparse
import importlib.util
from pathlib import Path
from typing import Any

from eval_stats import (
    DRAWS,
    SEED,
    capeval_paired_difference,
    capeval_summary,
    load_judge_passes,
    write_json,
)

REPO = Path(__file__).resolve().parents[2]
HERE = Path(__file__).resolve().parent.relative_to(REPO)
RES = HERE / "results"
SMA64 = Path("experiments/2026-11-06-twopass-benchmarks/results")
P_CAPEVAL_SOURCE = (
    "origin/exp/sma-65-2026-11-07-twopass-reader:"
    "experiments/2026-11-07-twopass-reader/results/n-twopass-s42-twopass/judge"
)
CAPEVAL_MARGIN = 2.0


def _sma65_readout() -> Any:
    path = REPO / "experiments/2026-11-10-sma65-tillicum-readout/readout.py"
    spec = importlib.util.spec_from_file_location("sma65_readout", path)
    if spec is None or spec.loader is None:
        raise ImportError(path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


BASE = _sma65_readout()


def tier_a(arm: str) -> dict[str, Path]:
    d = RES / arm
    return {
        "coco": d / "coco1000.json.gz",
        "recap": d / "recap256.jsonl",
        "pope": d / "likelihood/pope.jsonl.gz",
        "sugarcrepe": d / "likelihood/sugarcrepe.jsonl.gz",
        "imagenet": d / "likelihood/imagenet100_zeroshot.jsonl",
    }


ARMS: dict[str, dict[str, Any]] = {
    "n-dist": BASE.ARMS["n-dist"],
    "x-dist": BASE.ARMS["x-dist"],
    "p": BASE.ARMS["p"],
    "a": {"label": "A (cut 1-14)", **tier_a("n-twopass-cut14-s42-twopass")},
    "m": {"label": "M (insert at 15)", **tier_a("n-twopass-insert14-s42-twopass")},
}
NEW = ("a", "m")
CAPEVAL_DIRS: dict[str, Path] = {
    "n-dist": SMA64 / "n-dist-s42/judge",
    "x-dist": SMA64 / "x-dist-s42/judge",
    "a": RES / "n-twopass-cut14-s42-twopass/judge",
    "m": RES / "n-twopass-insert14-s42-twopass/judge",
}
# B - A, as (B, A).
CONTRASTS = (
    ("a", "p"),
    ("m", "p"),
    ("m", "a"),
    ("a", "n-dist"),
    ("m", "n-dist"),
    ("a", "x-dist"),
    ("m", "x-dist"),
    ("p", "n-dist"),
    ("p", "x-dist"),
    ("x-dist", "n-dist"),
)
PRIMARY = "COCO-1000 content-token NLL"
READING = {
    (
        "good",
        "bad",
    ): "the lower layers' processing of the image rows is needed, early reading is not",
    ("bad", "bad"): "early reading is needed",
    ("good", "good"): "neither is needed: the image only has to be in place before layer 15",
    ("bad", "good"): "outside the owner's table: the lower layers' processing hurts once text "
    "cannot read early",
}


def standing(entry_verdict: str) -> str:
    """good / bad / unresolved for an arm against P on the primary measure."""
    return {"better": "good", "matches": "good", "worse": "bad"}.get(entry_verdict, "unresolved")


def share(points, sampled, arm: str, reference: str) -> dict[str, Any]:
    """(arm - N-dist) / (reference - N-dist) on the shared draws."""
    gap = points[reference] - points["n-dist"]
    draws = (sampled[arm] - sampled["n-dist"]) / (sampled[reference] - sampled["n-dist"])
    return {"value": (points[arm] - points["n-dist"]) / gap, "ci95": BASE.interval(draws)}


def likelihood_measures(both: dict[str, bool]) -> dict[str, Any]:
    measures: dict[str, Any] = {}
    for name, source, field, sign, margin, in_b in BASE.MEASURES:
        file_key = "sugarcrepe" if source == "sugarcrepe_both" else source
        tables = {
            arm: BASE.load(source, field, REPO / spec[file_key], both) for arm, spec in ARMS.items()
        }
        points, sampled, n = BASE.draws_for(tables)
        entry: dict[str, Any] = {
            "higher_is_better": sign > 0,
            "margin": margin,
            "in_b": in_b,
            "n_units": n,
            "sources": {a: BASE.rel(BASE.existing(REPO / ARMS[a][file_key])) for a in ARMS},
            "scores": {a: {"value": points[a], "ci95": BASE.interval(sampled[a])} for a in ARMS},
            "contrasts": {},
        }
        for b, a in CONTRASTS:
            c = BASE.combine(points, sampled, {b: 1.0, a: -1.0})
            entry["contrasts"][f"{b} - {a}"] = {**c, "verdict": BASE.verdict(c, sign, margin)}
        if entry["contrasts"]["x-dist - n-dist"]["verdict"] in ("better", "worse"):
            entry["share_of_g_closed"] = {
                a: share(points, sampled, a, "x-dist") for a in ("p", *NEW)
            }
        if entry["contrasts"]["p - n-dist"]["verdict"] in ("better", "worse"):
            entry["share_of_p_gain_kept"] = {a: share(points, sampled, a, "p") for a in NEW}
        measures[name] = entry
        print(f"[readout] {name}: n={n}", flush=True)
    return measures


def capeval(p_dir: Path | None) -> dict[str, Any]:
    dirs = dict(CAPEVAL_DIRS)
    if p_dir is not None:
        dirs["p"] = p_dir
    passes = {}
    for arm, path in dirs.items():
        full = path if path.is_absolute() else REPO / path
        if full.is_dir():
            passes[arm] = load_judge_passes(full)
    out: dict[str, Any] = {
        "margin_pp": CAPEVAL_MARGIN,
        "sources": {a: BASE.rel(d if d.is_absolute() else REPO / d) for a, d in dirs.items()},
        "p_source": P_CAPEVAL_SOURCE if p_dir is not None else None,
        "scores": {a: capeval_summary(v) for a, v in passes.items()},
        "contrasts": {},
    }
    for b, a in CONTRASTS:
        if a in passes and b in passes:
            diff = capeval_paired_difference(passes[a], passes[b])
            for field in ("C", "P"):
                c = diff[field]
                diff[field] = {**c, "verdict": BASE.verdict(c, +1, CAPEVAL_MARGIN)}
            out["contrasts"][f"{b} - {a}"] = diff
    return out


def reading_table(measures: dict[str, Any]) -> dict[str, Any]:
    primary = measures[PRIMARY]["contrasts"]
    rows = {arm: standing(primary[f"{arm} - p"]["verdict"]) for arm in NEW}
    key = (rows["a"], rows["m"])
    benchmarks = {
        name: {arm: m["contrasts"][f"{arm} - p"]["verdict"] for arm in NEW}
        for name, m in measures.items()
        if m["in_b"] and name != PRIMARY
    }
    return {
        "rule": "good = matches or beats P on COCO-1000 content-token NLL at the 0.012-nat "
        "margin, bad = worse, otherwise unresolved",
        "a": rows["a"],
        "m": rows["m"],
        "row": READING.get(key, "unresolved: " + ", ".join(f"{a}={rows[a]}" for a in NEW)),
        "benchmark_verdicts_against_p": benchmarks,
        "within_0_03_nats_of_p": {
            arm: abs(primary[f"{arm} - p"]["difference"]) < 0.03 for arm in NEW
        },
    }


def fmt(entry: dict[str, Any], digits: int = 4) -> str:
    low, high = entry["ci95"]
    return f"{entry['difference']:+.{digits}f} [{low:+.{digits}f}, {high:+.{digits}f}]"


def span(entry: dict[str, Any]) -> str:
    low, high = entry["ci95"]
    return f"{entry['value']:.3f} [{low:.3f}, {high:.3f}]"


def markdown(result: dict[str, Any]) -> str:
    arms = list(ARMS)
    label = {a: ARMS[a]["label"] for a in arms}
    table = result["reading_table"]
    out = [
        "## Reading table",
        "",
        f"A is **{table['a']}** and M is **{table['m']}** against P on {PRIMARY} "
        f"({table['rule']}): {table['row']}.",
        "",
        "## Scores (95% CI)",
        "",
        "| Measurement | " + " | ".join(label[a] for a in arms) + " |",
        "| --- |" + " ---: |" * len(arms),
    ]
    for name, m in result["measures"].items():
        cells = [f"{m['scores'][a]['value']:.4f}" for a in arms]
        out.append(f"| {name}{' (B)' if m['in_b'] else ''} | " + " | ".join(cells) + " |")
    out += ["", "## Contrasts (B - A, paired 95% CI, verdict at the margin)", ""]
    names = [f"{b} - {a}" for b, a in CONTRASTS]
    out += [
        "| Measurement | Margin | "
        + " | ".join(f"{label[b]} - {label[a]}" for b, a in CONTRASTS)
        + " |",
        "| --- | ---: |" + " --- |" * len(names),
    ]
    for name, m in result["measures"].items():
        cells = [f"{fmt(m['contrasts'][c])} {m['contrasts'][c]['verdict']}" for c in names]
        out.append(f"| {name} | {m['margin']} | " + " | ".join(cells) + " |")
    out += [
        "",
        "## Share of G closed, (arm - N-dist) / (X-dist - N-dist), and of P's gain kept",
        "",
        "| Measurement | X-dist - N-dist | P | A | M | A, of P's gain | M, of P's gain |",
        "| --- | --- | ---: | ---: | ---: | ---: | ---: |",
    ]
    for name, m in result["measures"].items():
        if "share_of_g_closed" not in m:
            continue
        g = m["contrasts"]["x-dist - n-dist"]
        kept = m.get("share_of_p_gain_kept", {})
        cells = [span(m["share_of_g_closed"][a]) for a in ("p", *NEW)]
        cells += [span(kept[a]) if a in kept else "" for a in NEW]
        out.append(f"| {name} | {fmt(g)} {g['verdict']} | " + " | ".join(cells) + " |")
    cap = result["capeval"]
    if cap["scores"]:
        out += ["", "## CAPEval (two-level bootstrap over images and judge passes)", ""]
        out += ["| Arm | Passes | C | P |", "| --- | ---: | ---: | ---: |"]
        for arm, s in cap["scores"].items():
            c, p = s["C"], s["P"]
            out.append(
                f"| {label[arm]} | {s['n_passes']} | {c['mean_over_passes']:.2f} "
                f"[{c['ci95_two_level'][0]:.2f}, {c['ci95_two_level'][1]:.2f}] | "
                f"{p['mean_over_passes']:.2f} [{p['ci95_two_level'][0]:.2f}, "
                f"{p['ci95_two_level'][1]:.2f}] |"
            )
        out += ["", f"| Contrast (margin {cap['margin_pp']} pp) | C | P |", "| --- | --- | --- |"]
        for name, d in cap["contrasts"].items():
            b, a = name.split(" - ")
            out.append(
                f"| {label[b]} - {label[a]} | {fmt(d['C'], 2)} {d['C']['verdict']} | "
                f"{fmt(d['P'], 2)} {d['P']['verdict']} |"
            )
    return "\n".join(out) + "\n"


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--p-capeval", type=Path)
    parser.add_argument(
        "--sugarcrepe-manifest",
        type=Path,
        default=Path("/gpfs/scrubbed/jiawei/benchmarks/sugarcrepe/manifest.json"),
    )
    args = parser.parse_args()
    measures = likelihood_measures(BASE.period_kinds(args.sugarcrepe_manifest))
    result: dict[str, Any] = {
        "draws": {"items": DRAWS, "pope_images": BASE.POPE_DRAWS, "seed": SEED},
        "arms": {a: ARMS[a]["label"] for a in ARMS},
        "measures": measures,
        "capeval": capeval(args.p_capeval),
    }
    result["reading_table"] = reading_table(measures)
    write_json(REPO / RES / "readout.json", result)
    text = markdown(result)
    (REPO / RES / "readout.md").write_text(text)
    print(text)


if __name__ == "__main__":
    main()
