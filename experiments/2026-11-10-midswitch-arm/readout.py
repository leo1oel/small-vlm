"""Readout of the mid-switch arm M against the committed Tillicum comparators (README).

Reads each arm's per-item rows (COCO-1000, ReCap-256, POPE, SugarCrepe, ImageNet-100) and
writes results/readout.json and results/readout.md:

  - each arm's score on every measurement with its bootstrap 95% CI;
  - paired contrasts (B - A) with SMA-64's verdict at the SMA-64/65/66 margins;
  - the share of G closed, (arm - N-dist) / (X-dist - N-dist), for M, P, R-SEP, the Tillicum
    N-dist anchor and (COCO-1000 only) SMA-56's learned read depth, with CIs on the same
    draws; M's share with the Tillicum anchor as the zero point; share(M) / share(P);
  - the pre-registered reading on COCO-1000 content-token NLL and the 2x2 of section 6;
  - CAPEval C and P (one judge pass for M) against the Tillicum anchor and E1.1's N-dist
    and X-dist, by eval_stats' image (and judge-pass) bootstrap.

The loading, bootstrap and verdict code is the SMA-65 Tillicum readout's
(experiments/2026-11-10-sma65-tillicum-readout/readout.py), imported unchanged, so every arm
here is measured on the same draws as there: one set per measurement over the items every
arm shares (10,000 draws, 2,000 image-cluster draws for POPE, seed 20261014).

  PYTHONPATH=$PWD/src:$PWD/devtools python experiments/2026-11-10-midswitch-arm/readout.py
"""

from __future__ import annotations

import argparse
import importlib.util
from pathlib import Path
from typing import Any

import numpy as np
from eval_stats import capeval_paired_difference, capeval_summary, load_judge_passes, write_json

REPO = Path(__file__).resolve().parents[2]
HERE = Path(__file__).resolve().parent.relative_to(REPO)
RES = HERE / "results"
SMA65_DIR = Path("experiments/2026-11-10-sma65-tillicum-readout")
SMA56 = Path("experiments/2026-10-20-readdepth-selfret-2x2-0p6b/results")
E11 = Path("experiments/2026-10-14-p1a-e11-factorial-0p6b/results")


def _sma65() -> Any:
    spec = importlib.util.spec_from_file_location("sma65_readout", REPO / SMA65_DIR / "readout.py")
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


S65 = _sma65()


def scored_here(arm: str) -> dict[str, Path]:
    d = RES / arm
    return {
        "coco": d / "coco1000.json.gz",
        "recap": d / "recap256.jsonl",
        "pope": d / "likelihood/pope.jsonl.gz",
        "sugarcrepe": d / "likelihood/sugarcrepe.jsonl.gz",
        "imagenet": d / "likelihood-imagenet/imagenet100_zeroshot.jsonl",
    }


# The committed Tillicum rows of the SMA-65 readout for its arms, and this experiment's
# scoring (same scorers, same commit family) for M and the two Tillicum-trained comparators.
ARMS: dict[str, dict[str, Any]] = {
    "n-dist": S65.ARMS["n-dist"],
    "x-dist": S65.ARMS["x-dist"],
    "r-sep": S65.ARMS["r-sep"],
    "p": S65.ARMS["p"],
    "n-dist-t": {"label": "N-dist, Tillicum anchor", **scored_here("n-dist-tillicum-s42")},
    "m": {"label": "M (mid-switch)", **scored_here("n-midswitch-s42")},
}
COCO_ONLY = {
    "read-depth": {
        "label": "SMA-56 read depth",
        "coco": RES / "n-readdepth-tillicum-s42/coco1000.json.gz",
    }
}
CONTRASTS = (
    ("m", "n-dist"),
    ("m", "n-dist-t"),
    ("m", "x-dist"),
    ("m", "p"),
    ("m", "r-sep"),
    ("p", "n-dist"),
    ("n-dist-t", "n-dist"),
    ("x-dist", "n-dist"),
)
COCO_CONTRASTS = (("read-depth", "n-dist-t"), ("read-depth", "n-dist"))
GAP_ARMS = ("m", "p", "r-sep", "n-dist-t")
PRIMARY = "COCO-1000 content-token NLL"
# Readings set before the run (README, Question and hypothesis).
UPPER_RATIO, LOWER_SHARE = 0.5, 0.15
# CAPEval: M's one judge pass against the Tillicum anchor's passes and E1.1's (merlin).
CAPEVAL = {
    "m": RES / "n-midswitch-s42/judge",
    "n-dist-t": SMA56 / "n-dist/judge",
    "n-dist": E11 / "n-dist-s42/judge",
    "x-dist": E11 / "x-dist-s42/judge",
}
CAPEVAL_MARGIN = 2.0  # pp, SMA-64's


def measure(name: str, source: str, field: str, sign: int, margin: float, in_b: bool, both):
    file_key = "sugarcrepe" if source == "sugarcrepe_both" else source
    arms = dict(ARMS)
    contrasts = list(CONTRASTS)
    gap_arms = list(GAP_ARMS)
    if source == "coco":
        arms |= COCO_ONLY
        contrasts += COCO_CONTRASTS
        gap_arms.append("read-depth")
    tables = {
        arm: S65.load(source, field, REPO / spec[file_key], both) for arm, spec in arms.items()
    }
    points, sampled, n = S65.draws_for(tables)
    entry: dict[str, Any] = {
        "higher_is_better": sign > 0,
        "margin": margin,
        "in_b": in_b,
        "n_units": n,
        "sources": {a: S65.rel(S65.existing(REPO / arms[a][file_key])) for a in arms},
        "scores": {a: {"value": points[a], "ci95": S65.interval(sampled[a])} for a in arms},
        "contrasts": {},
    }
    for b, a in contrasts:
        c = S65.combine(points, sampled, {b: 1.0, a: -1.0})
        entry["contrasts"][f"{b} - {a}"] = {**c, "verdict": S65.verdict(c, sign, margin)}
    gap = points["x-dist"] - points["n-dist"]
    gap_draws = sampled["x-dist"] - sampled["n-dist"]
    if entry["contrasts"]["x-dist - n-dist"]["verdict"] in ("better", "worse"):
        shares = {
            a: {
                "value": (points[a] - points["n-dist"]) / gap,
                "ci95": S65.interval((sampled[a] - sampled["n-dist"]) / gap_draws),
            }
            for a in gap_arms
        }
        shares["m, Tillicum anchor as zero"] = {
            "value": (points["m"] - points["n-dist-t"]) / gap,
            "ci95": S65.interval((sampled["m"] - sampled["n-dist-t"]) / gap_draws),
        }
        p_gain, p_draws = points["p"] - points["n-dist"], sampled["p"] - sampled["n-dist"]
        shares["m / p"] = {
            "value": (points["m"] - points["n-dist"]) / p_gain,
            "ci95": S65.interval((sampled["m"] - sampled["n-dist"]) / p_draws),
        }
        entry["share_of_g_closed"] = shares
        if source == "coco":
            # The 2x2's interaction in shares of G: (P - M) - (read depth - N-dist), how
            # much more a fully encoded image adds once the image rows run on the
            # language weights than it adds on the image weights alone.
            weights = {"p": 1.0, "m": -1.0, "read-depth": -1.0, "n-dist": 1.0}
            point = sum(w * points[k] for k, w in weights.items()) / gap
            draws = sum(w * sampled[k] for k, w in weights.items()) / gap_draws
            entry["interaction_in_shares_of_g"] = {
                "value": float(point),
                "ci95": S65.interval(np.asarray(draws)),
            }
    return entry


def reading(primary: dict[str, Any]) -> dict[str, Any]:
    shares = primary["share_of_g_closed"]
    share, ratio = shares["m"], shares["m / p"]
    if ratio["value"] > UPPER_RATIO:
        call = "B alone recovers most of the two-pass gain"
    elif share["value"] <= LOWER_SHARE:
        call = "A and B are both needed; the single pass itself is the limit"
    else:
        call = "in between: partial recovery, interpreted conservatively"
    straddles = [
        name
        for name, (low, high), threshold in (
            ("share(M) / share(P) vs 0.5", ratio["ci95"], UPPER_RATIO),
            ("share(M) vs 0.15", share["ci95"], LOWER_SHARE),
        )
        if low <= threshold <= high
    ]
    return {
        "share_of_g": share,
        "share_relative_to_p": ratio,
        "thresholds": {"upper_ratio_to_p": UPPER_RATIO, "lower_share_of_g": LOWER_SHARE},
        "call": call,
        "intervals_straddling_a_threshold": straddles,
    }


def capeval() -> dict[str, Any]:
    passes = {arm: load_judge_passes(REPO / path) for arm, path in CAPEVAL.items()}
    first = {arm: {"images": p["images"], "counts": p["counts"][:1]} for arm, p in passes.items()}
    out: dict[str, Any] = {
        "margin_pp": CAPEVAL_MARGIN,
        "sources": {arm: str(path) for arm, path in CAPEVAL.items()},
        "summaries": {arm: capeval_summary(p) for arm, p in passes.items()},
        "contrasts": {},
    }
    for other in ("n-dist-t", "n-dist", "x-dist"):
        out["contrasts"][f"m - {other}, every pass"] = capeval_paired_difference(
            passes[other], passes["m"]
        )
        out["contrasts"][f"m - {other}, pass 1"] = capeval_paired_difference(
            first[other], first["m"]
        )
    return out


def fmt(entry: dict[str, Any], digits: int = 4) -> str:
    return S65.fmt(entry, digits)


def share_cell(s: dict[str, Any]) -> str:
    return f"{s['value']:.3f} [{s['ci95'][0]:.3f}, {s['ci95'][1]:.3f}]"


def markdown(result: dict[str, Any]) -> str:
    arms = list(ARMS)
    label = {a: ARMS[a]["label"] for a in arms} | {a: s["label"] for a, s in COCO_ONLY.items()}
    out = ["## Scores (95% CI in readout.json)", ""]
    out += ["| Measurement | " + " | ".join(label[a] for a in arms) + " | SMA-56 read depth |"]
    out += ["| --- |" + " ---: |" * (len(arms) + 1)]
    for name, m in result["measures"].items():
        cells = [f"{m['scores'][a]['value']:.4f}" for a in arms]
        rd = m["scores"].get("read-depth")
        cells.append(f"{rd['value']:.4f}" if rd else "")
        out.append(f"| {name}{' (B)' if m['in_b'] else ''} | " + " | ".join(cells) + " |")
    out += ["", "## Contrasts (B - A, paired 95% CI, verdict at the margin)", ""]
    names = [f"{b} - {a}" for b, a in CONTRASTS]
    out += [
        "| Measurement | Margin | "
        + " | ".join(f"{label[b]} - {label[a]}" for b, a in CONTRASTS)
        + " |"
    ]
    out += ["| --- | ---: |" + " --- |" * len(names)]
    for name, m in result["measures"].items():
        cells = [f"{fmt(m['contrasts'][c])} {m['contrasts'][c]['verdict']}" for c in names]
        out.append(f"| {name} | {m['margin']} | " + " | ".join(cells) + " |")
    out += ["", "## Share of G closed, (arm - N-dist) / (X-dist - N-dist)", ""]
    cols = [*GAP_ARMS, "read-depth", "m, Tillicum anchor as zero", "m / p"]
    heads = [label.get(c, c) for c in cols]
    out += ["| Measurement | X-dist - N-dist | " + " | ".join(heads) + " |"]
    out += ["| --- | --- |" + " ---: |" * len(cols)]
    for name, m in result["measures"].items():
        if "share_of_g_closed" not in m:
            continue
        g = m["contrasts"]["x-dist - n-dist"]
        shares = m["share_of_g_closed"]
        cells = [share_cell(shares[c]) if c in shares else "" for c in cols]
        out.append(f"| {name} | {fmt(g)} {g['verdict']} | " + " | ".join(cells) + " |")
    r = result["reading"]
    out += [
        "",
        f"## Reading on {PRIMARY}",
        "",
        f"share(M) = {share_cell(r['share_of_g'])}; share(M) / share(P) = "
        f"{share_cell(r['share_relative_to_p'])}: **{r['call']}**"
        + (
            f" (intervals straddling a threshold: {', '.join(r['intervals_straddling_a_threshold'])})"
            if r["intervals_straddling_a_threshold"]
            else ""
        ),
        "",
    ]
    primary = result["measures"][PRIMARY]
    shares = primary["share_of_g_closed"]
    out += [
        "## The 2x2 in shares of G on COCO-1000 content-token NLL",
        "",
        "| Text reads | Image rows on image-specific weights only | Image rows on the language weights |",
        "| --- | --- | --- |",
        f"| a half-encoded image (single pass) | N-dist: 0 | M: {share_cell(shares['m'])} |",
        f"| a fully encoded image | read depth: {share_cell(shares['read-depth'])} | "
        f"P: {share_cell(shares['p'])} |",
        "",
        "Interaction (P - M) - (read depth - N-dist), in shares of G: "
        + share_cell(primary["interaction_in_shares_of_g"]),
        "",
    ]
    if "capeval" in result:
        c = result["capeval"]
        out += ["## CAPEval (C, P in percent)", ""]
        out += ["| Arm | Passes | C | P |", "| --- | ---: | ---: | ---: |"]
        for arm, s in c["summaries"].items():
            out.append(
                f"| {label.get(arm, arm)} | {s['n_passes']} | "
                f"{s['C']['mean_over_passes']:.2f} {s['C']['per_pass']} | "
                f"{s['P']['mean_over_passes']:.2f} {s['P']['per_pass']} |"
            )
        out += ["", "| Contrast | C | P |", "| --- | --- | --- |"]
        for name, d in c["contrasts"].items():
            out.append(f"| {name} | {fmt(d['C'], 2)} | {fmt(d['P'], 2)} |")
        out.append("")
    return "\n".join(out) + "\n"


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument(
        "--sugarcrepe-manifest",
        type=Path,
        default=Path("/gpfs/scrubbed/jiawei/benchmarks/sugarcrepe/manifest.json"),
    )
    parser.add_argument("--no-capeval", action="store_true", help="before M's judge pass exists")
    parser.add_argument(
        "--m",
        default="n-midswitch-s42",
        help="results/<dir> holding M's rows (a dry run points it at another arm's)",
    )
    parser.add_argument(
        "--m-judge",
        default="n-midswitch",
        help="results/<dir> holding M's CAPEval judge pass; seed's evaluation writes it, while "
        "--m holds the Tillicum rescoring of the returned checkpoint",
    )
    parser.add_argument(
        "--out", type=Path, default=REPO / RES, help="where readout.json and readout.md go"
    )
    args = parser.parse_args()
    ARMS["m"] = {"label": "M (mid-switch)", **scored_here(args.m)}
    CAPEVAL["m"] = RES / args.m_judge / "judge"
    both = S65.period_kinds(args.sugarcrepe_manifest)
    measures = {}
    for name, source, field, sign, margin, in_b in S65.MEASURES:
        measures[name] = measure(name, source, field, sign, margin, in_b, both)
        print(f"[readout] {name}: n={measures[name]['n_units']}", flush=True)
    result: dict[str, Any] = {
        "draws": {"items": S65.DRAWS, "pope_images": S65.POPE_DRAWS, "seed": S65.SEED},
        "arms": {a: ARMS[a]["label"] for a in ARMS} | {a: s["label"] for a, s in COCO_ONLY.items()},
        "measures": measures,
        "reading": reading(measures[PRIMARY]),
    }
    if not args.no_capeval:
        result["capeval"] = capeval()
    result["m_rows"] = str(RES / args.m)
    args.out.mkdir(parents=True, exist_ok=True)
    write_json(args.out / "readout.json", result)
    text = markdown(result)
    (args.out / "readout.md").write_text(text)
    print(text)


if __name__ == "__main__":
    main()
