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
    content-token NLL), "bad" (worse) or "unresolved", and the row that holds;
  - the sink check: each arm's COCO-1000 NLL with the second-pass sink row swapped for the
    shuffled donor's, minus its own, paired over images (README, The sink check);
  - the cluster anchor: Tillicum's scores of A and M against seed's tier_a.json for the
    same checkpoints, at SMA-64's anchor tolerances (0.001; 2.0 pp for CAPEval);
  - for an arm whose per-image judge pass is not committed, seed's CAPEval summary
    (one pass, its own two-level interval), reported unpaired.

  PYTHONPATH=$PWD/src:$PWD/devtools python experiments/2026-11-10-p-early-read-arms/readout.py \
      --p-capeval <dir with P's judge/pass-*> [--sugarcrepe-manifest <manifest.json>]

--p-capeval is P's seed-runner judge directory, extracted from the SMA-65 branch
(experiments/2026-11-07-twopass-reader/results/n-twopass-s42-twopass/judge at
P_CAPEVAL_SOURCE); without it CAPEval is reported for A, M, N-dist and X-dist only.
"""

from __future__ import annotations

import argparse
import importlib.util
import json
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
ANCHOR_TOLERANCE = 0.001
SEED_ROWS = HERE / "results/seed-delivery-progress-20261113"
SEED_ARMS = {"a": "n-twopass-cut14", "m": "n-twopass-insert14"}
SINK_FILE = "sink/coco1000-sink-swap.json.gz"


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


def sink_check() -> dict[str, Any]:
    """Swapped-sink minus own COCO-1000 NLL per arm, paired over images, with the A - P deficit."""
    own = {"p": REPO / ARMS["p"]["coco"], **{a: REPO / ARMS[a]["coco"] for a in NEW}}
    swap = {
        "p": REPO / RES / "n-twopass-s42-twopass" / SINK_FILE,
        "a": REPO / RES / "n-twopass-cut14-s42-twopass" / SINK_FILE,
        "m": REPO / RES / "n-twopass-insert14-s42-twopass" / SINK_FILE,
    }
    out: dict[str, Any] = {}
    for arm in own:
        entry: dict[str, Any] = {
            "sources": {"own": BASE.rel(BASE.existing(own[arm])), "swap": BASE.rel(swap[arm])}
        }
        for field in ("content_nll", "caption_nll"):
            tables = {
                "own": BASE.load("coco", field, own[arm], {}),
                "swap": BASE.load("coco", field, swap[arm], {}),
            }
            points, sampled, n = BASE.draws_for(tables)
            entry[field] = {
                "own": points["own"],
                "swap": points["swap"],
                "n_images": n,
                **BASE.combine(points, sampled, {"swap": 1.0, "own": -1.0}),
            }
        out[arm] = entry
    return out


def seed_anchor(measures: dict[str, Any]) -> dict[str, Any]:
    """Tillicum's score of each new arm against seed's tier_a.json for the same checkpoint."""
    picks = {
        "COCO-1000 content-token NLL": ("coco1000", "content_token", "nll_correct"),
        "COCO-1000 caption-token NLL": ("coco1000", "caption_token", "nll_correct"),
        "COCO-1000 content-token shuffled gap": ("coco1000", "content_token", "gap_shuffled"),
        "COCO-1000 caption-token shuffled gap": ("coco1000", "caption_token", "gap_shuffled"),
        "ReCap-256 NLL": ("recap256", "nll_image", "value"),
        "ReCap-256 shuffled gap": ("recap256", "gap_shuffled", "value"),
        "POPE AUROC, image only": ("pope", "all", "auroc_logp_image", "value"),
        "SugarCrepe accuracy (pooled)": ("sugarcrepe", "all", "accuracy", "value"),
        "ImageNet-100 top-1, period-free": ("imagenet100_zeroshot", "top1_no_period", "value"),
        "ImageNet-100 top-1 (committed form)": ("imagenet100_zeroshot", "top1", "value"),
    }
    out: dict[str, Any] = {"tolerance": ANCHOR_TOLERANCE, "rows": {}}
    for arm, seed_arm in SEED_ARMS.items():
        path = REPO / SEED_ROWS / seed_arm / "tier_a.json"
        seed = json.loads(path.read_text())
        rows = {}
        for name, keys in picks.items():
            value: Any = seed
            for key in keys:
                value = value[key]
            tillicum = measures[name]["scores"][arm]["value"]
            rows[name] = {
                "seed": value,
                "tillicum": tillicum,
                "difference": tillicum - value,
                "within": abs(tillicum - value) <= ANCHOR_TOLERANCE,
            }
        out["rows"][arm] = rows
    return out


def seed_capeval(arm: str) -> dict[str, Any] | None:
    """Seed's one-pass CAPEval summary for a new arm, from its tier_a.json."""
    if arm not in SEED_ARMS:
        return None
    cap = json.loads((REPO / SEED_ROWS / SEED_ARMS[arm] / "tier_a.json").read_text())["capeval"]
    return {
        "n_images": cap["n_images"],
        "n_passes": cap["n_passes"],
        "C": {
            "mean_over_passes": cap["C"]["mean_over_passes"],
            "ci95_two_level": cap["C"]["ci95_two_level"],
        },
        "P": {
            "mean_over_passes": cap["P"]["mean_over_passes"],
            "ci95_two_level": cap["P"]["ci95_two_level"],
        },
        "captions": cap.get("captions"),
        "source": BASE.rel(REPO / SEED_ROWS / SEED_ARMS[arm] / "tier_a.json"),
    }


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
        # Arms scored only through seed's summary: no per-image rows, so no paired contrast.
        "seed_summaries_unpaired": {
            a: s for a in NEW if a not in passes and (s := seed_capeval(a)) is not None
        },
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
    sink = result["sink_check"]
    out += [
        "",
        "## Sink check: swapped-sink minus own COCO-1000 NLL (paired 95% CI over images)",
        "",
        "| Arm | Content-token own | Content-token swapped - own | Caption-token swapped - own |",
        "| --- | ---: | --- | --- |",
    ]
    for arm, s in sink.items():
        out.append(
            f"| {label[arm]} | {s['content_nll']['own']:.4f} | {fmt(s['content_nll'])} | "
            f"{fmt(s['caption_nll'])} |"
        )
    anchor = result["seed_anchor"]
    out += [
        "",
        f"## Cluster anchor: Tillicum minus seed on the same checkpoints (tolerance {anchor['tolerance']})",
        "",
        "| Measurement | "
        + " | ".join(f"{label[a]} seed | {label[a]} Tillicum - seed" for a in NEW)
        + " |",
        "| --- |" + " ---: | ---: |" * len(NEW),
    ]
    for name in anchor["rows"][NEW[0]]:
        cells = []
        for a in NEW:
            r = anchor["rows"][a][name]
            cells += [
                f"{r['seed']:.6f}",
                f"{r['difference']:+.1e}{'' if r['within'] else ' (outside)'}",
            ]
        out.append(f"| {name} | " + " | ".join(cells) + " |")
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
    unpaired = cap.get("seed_summaries_unpaired") or {}
    if unpaired:
        out += [
            "",
            "## CAPEval, seed's one-pass summaries (no per-image rows committed: unpaired)",
            "",
            "| Arm | Images | Passes | C | P |",
            "| --- | ---: | ---: | ---: | ---: |",
        ]
        for arm, s in unpaired.items():
            c, p = s["C"], s["P"]
            out.append(
                f"| {label[arm]} | {s['n_images']} | {s['n_passes']} | {c['mean_over_passes']:.2f} "
                f"[{c['ci95_two_level'][0]:.2f}, {c['ci95_two_level'][1]:.2f}] | "
                f"{p['mean_over_passes']:.2f} [{p['ci95_two_level'][0]:.2f}, "
                f"{p['ci95_two_level'][1]:.2f}] |"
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
    result["sink_check"] = sink_check()
    result["seed_anchor"] = seed_anchor(measures)
    write_json(REPO / RES / "readout.json", result)
    text = markdown(result)
    (REPO / RES / "readout.md").write_text(text)
    print(text)


if __name__ == "__main__":
    main()
