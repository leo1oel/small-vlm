#!/usr/bin/env python3
"""E1 readout: where each architecture's text reads the image, from the cut sweep.

Reads every arm's per-condition rows written by sweep.sh and reports, per cut:

  COCO-1000 content-token NLL   the committed metric (every caption target but the
                                last and the EOS, so the closing period is already
                                out), token-weighted over images
  SugarCrepe pooled accuracy    period-free, the two-alternative caption choice
  POPE AUROC                    period-free, image-only and gray-referenced

and, for each, the **retained** fraction, anchored 0 at the full cut and 1 intact, as
devtools/mmvp_native_fusion_window.py anchors its paired MMVP signal. The read-depth
statistic is that tool's: an isotonic fit of the suffix curve over normalised decoder
depth, read at 0.2, 0.5 and 0.8 (D20/D50/D80). suffix(d) keeps the reading in layers
[0,d) and cuts it above, so the crossing is the depth by which the text has taken the
share of the image evidence it needs.

Every statistic of every cut is taken on one set of bootstrap draws per benchmark
(over COCO images, SugarCrepe pairs, POPE image clusters), so a contrast between two
cuts, and a retained fraction, is paired.

Usage: readout.py --sweep <dir> --output-dir <results dir> [--draws N] [--seed N]
"""

from __future__ import annotations

import argparse
import gzip
import json
import math
import sys
from pathlib import Path
from typing import Any

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "devtools"))

from eval_stats import _indices, auroc, coco1000_rows  # noqa: E402
from mmvp_native_fusion_window import pava, threshold_crossing  # noqa: E402

ARMS = ("n-dist", "x-dist", "p")
ARM_TITLE = {
    "n-dist": "N-dist (native, single pass)",
    "x-dist": "X-dist (external tower)",
    "p": "P (two-pass, shared weights; cut in its reading pass)",
}
BOUNDARIES = (4, 7, 10, 14, 18, 21, 24)
DEPTH = 28
INTACT, FULL = "intact", "full"


def labels() -> list[str]:
    return [INTACT, *(f"p{d:02d}" for d in BOUNDARIES), *(f"s{d:02d}" for d in BOUNDARIES), FULL]


def cut_of(label: str) -> tuple[str, int]:
    """(regime, boundary) of a label, with both endpoints named in both regimes."""
    if label == INTACT:
        return ("prefix", 0)
    if label == FULL:
        return ("prefix", DEPTH)
    return ("prefix" if label[0] == "p" else "suffix", int(label[1:]))


def read_jsonl_gz(path: Path) -> list[dict[str, Any]]:
    opener = gzip.open if path.suffix == ".gz" else open
    with opener(path, "rt", encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]


class Benchmark:
    """One benchmark's per-item vectors for every cut, on one shared draw set."""

    def __init__(self, name: str, unit: str, higher_is_better: bool, draws: np.ndarray):
        self.name = name
        self.unit = unit
        self.higher_is_better = higher_is_better
        self.draws = draws
        self.point: dict[str, float] = {}
        self.sampled: dict[str, np.ndarray] = {}

    def add(self, label: str, point: float, sampled: np.ndarray) -> None:
        self.point[label] = point
        self.sampled[label] = sampled

    def ci(self, label: str) -> list[float]:
        return [float(x) for x in np.quantile(self.sampled[label], [0.025, 0.975])]

    def against_intact(self, label: str) -> dict[str, Any]:
        """Paired difference cut minus intact on the shared draws, and its verdict.

        The marginal CI of a cut's own value is dominated by image-to-image variance;
        what the sweep asks is whether the cut moved *this* model, which is the paired
        contrast on the same resampled items.
        """
        difference = self.sampled[label] - self.sampled[INTACT]
        low, high = (float(x) for x in np.quantile(difference, [0.025, 0.975]))
        point = self.point[label] - self.point[INTACT]
        better = point < 0 if not self.higher_is_better else point > 0
        return {
            "difference": point,
            "ci95": [low, high],
            "excludes_zero": bool(low > 0 or high < 0),
            "direction": (
                "unresolved"
                if not (low > 0 or high < 0)
                else ("better than intact" if better else "worse than intact")
            ),
        }

    def retained(self, label: str) -> dict[str, Any]:
        span = self.point[INTACT] - self.point[FULL]
        sampled_span = self.sampled[INTACT] - self.sampled[FULL]
        with np.errstate(divide="ignore", invalid="ignore"):
            values = (self.sampled[label] - self.sampled[FULL]) / sampled_span
        values = values[np.isfinite(values)]
        point = (self.point[label] - self.point[FULL]) / span if span else math.nan
        return {
            "value": float(point),
            "ci95": [float(x) for x in np.quantile(values, [0.025, 0.975])]
            if values.size
            else [math.nan, math.nan],
        }

    def crossings(self, regime: str = "suffix") -> dict[str, Any]:
        """Where the retained curve crosses 0.2/0.5/0.8, the way the MMVP window tool
        reads its D20/D50/D80: an isotonic fit over normalised decoder depth.

        ``suffix``: reading is kept in layers [0,d) and cut above, so retained rises
        from 0 at the full cut to 1 intact, and the crossing is Section 3's statistic.
        ``prefix``: reading is cut in layers [0,d) and kept above, so retained falls
        from 1 intact to 0 at the full cut and the share taken below d is 1 minus it.
        Both regimes therefore report the same quantity: the depth by which that
        fraction of the image benefit has been taken. The prefix curve is the readable one here,
        because the suffix curve is not monotone for a model that reads late: giving
        it the image only in its early layers is worse than giving it no image at all.
        """
        depths = [0, *BOUNDARIES, DEPTH]
        normalized = [d / DEPTH for d in depths]
        if regime == "suffix":
            names = [FULL, *(f"s{d:02d}" for d in BOUNDARIES), INTACT]
            increasing = True
        else:
            names = [INTACT, *(f"p{d:02d}" for d in BOUNDARIES), FULL]
            increasing = False
        raw_curve = [self.retained(name)["value"] for name in names]
        fit = pava(raw_curve, increasing=increasing)
        per_draw: dict[float, list[float]] = {0.2: [], 0.5: [], 0.8: []}
        span = self.sampled[INTACT] - self.sampled[FULL]
        for draw in range(len(self.draws)):
            if not math.isfinite(span[draw]) or abs(span[draw]) < 1e-12:
                continue
            curve = pava(
                [
                    float((self.sampled[name][draw] - self.sampled[FULL][draw]) / span[draw])
                    for name in names
                ],
                increasing=increasing,
            )
            for threshold, values in per_draw.items():
                taken = curve if increasing else [1.0 - x for x in curve]
                crossing = threshold_crossing(normalized, taken, threshold)
                if math.isfinite(crossing):
                    values.append(crossing)
        out: dict[str, Any] = {
            "regime": regime,
            "definition": (
                f"isotonic fit of the {regime} retained curve over normalised decoder "
                "depth, anchored 0 at the full cut and 1 intact"
            ),
            "monotone": all(a <= b + 1e-9 for a, b in zip(raw_curve, raw_curve[1:], strict=False))
            if increasing
            else all(a >= b - 1e-9 for a, b in zip(raw_curve, raw_curve[1:], strict=False)),
            "retained_curve": dict(zip(names, raw_curve, strict=True)),
            "fit": dict(zip(names, fit, strict=True)),
        }
        for threshold, values in per_draw.items():
            key = f"d{int(threshold * 100)}"
            out[key] = threshold_crossing(
                normalized, fit if increasing else [1.0 - x for x in fit], threshold
            )
            out[f"{key}_layer"] = out[key] * DEPTH
            out[f"{key}_ci95"] = (
                [float(x) for x in np.quantile(values, [0.025, 0.975])]
                if values
                else [math.nan, math.nan]
            )
            out[f"{key}_valid_draws"] = len(values)
        return out


def coco_benchmark(sweep: Path, arm: str, draws_seed: int, n_draws: int) -> Benchmark:
    rows = {label: coco1000_rows(sweep / arm / label / "coco1000.json.gz") for label in labels()}
    keys = rows[INTACT]["keys"]
    for label, value in rows.items():
        if not np.array_equal(value["keys"], keys):
            raise SystemExit(f"{arm}/{label}: COCO keys differ from the intact run")
    idx = _indices(len(keys), n_draws, draws_seed)
    bench = Benchmark("COCO-1000 content-token NLL", "nats", False, idx)
    for label, value in rows.items():
        num, den = value["content_nll"][:, 0], value["content_tokens"]
        bench.add(label, float(num.sum() / den.sum()), num[idx].sum(1) / den[idx].sum(1))
    return bench


def sugarcrepe_benchmark(sweep: Path, arm: str, draws_seed: int, n_draws: int) -> Benchmark:
    rows = {
        label: {
            row["key"]: row
            for row in read_jsonl_gz(sweep / arm / label / "likelihood" / "sugarcrepe.jsonl.gz")
        }
        for label in labels()
    }
    keys = sorted(set.intersection(*(set(value) for value in rows.values())))
    idx = _indices(len(keys), n_draws, draws_seed)
    bench = Benchmark("SugarCrepe pooled accuracy, period-free", "accuracy", True, idx)
    for label, value in rows.items():
        correct = np.asarray(
            [float(value[key]["correct_no_period"]) for key in keys], dtype=np.float64
        )
        bench.add(label, float(correct.mean()), correct[idx].mean(1))
    return bench


def pope_benchmarks(
    sweep: Path, arm: str, draws_seed: int, n_draws: int = 2000
) -> tuple[Benchmark, Benchmark]:
    rows = {
        label: {
            row["key"]: row
            for row in read_jsonl_gz(sweep / arm / label / "likelihood" / "pope.jsonl.gz")
        }
        for label in labels()
    }
    keys = sorted(set.intersection(*(set(value) for value in rows.values())))
    images = sorted({rows[INTACT][key]["image_key"] for key in keys})
    by_image = {image: [] for image in images}
    for position, key in enumerate(keys):
        by_image[rows[INTACT][key]["image_key"]].append(position)
    members = [np.asarray(by_image[image], dtype=np.int64) for image in images]
    gold = np.asarray([float(rows[INTACT][key]["label"]) for key in keys], dtype=np.float64)
    idx = _indices(len(images), n_draws, draws_seed)
    # One resample of image clusters, reused by every cut and both scores.
    takes = [np.concatenate([members[image] for image in pick]) for pick in idx]
    made = []
    for field, title in (
        ("logp_image_no_period", "POPE AUROC image-only, period-free"),
        ("llr_no_period", "POPE AUROC gray-referenced, period-free"),
    ):
        bench = Benchmark(title, "AUROC", True, idx)
        for label, value in rows.items():
            scores = np.asarray([float(value[key][field]) for key in keys], dtype=np.float64)
            sampled = np.asarray([auroc(scores[take], gold[take]) for take in takes])
            bench.add(label, float(auroc(scores, gold)), sampled)
        made.append(bench)
    return made[0], made[1]


def arm_report(sweep: Path, arm: str, seed: int, n_draws: int) -> dict[str, Any]:
    coco = coco_benchmark(sweep, arm, seed, n_draws)
    sugarcrepe = sugarcrepe_benchmark(sweep, arm, seed, n_draws)
    pope_image, pope_gray = pope_benchmarks(sweep, arm, seed)
    report: dict[str, Any] = {"arm": arm, "title": ARM_TITLE[arm], "benchmarks": {}}
    provenance = (sweep / arm / INTACT / "provenance.txt").read_text().splitlines()
    report["provenance"] = provenance
    info = json.load(gzip.open(sweep / arm / f"p{BOUNDARIES[0]:02d}" / "coco1000.json.gz"))
    report["read_cut"] = info["model_info"]["read_cut"]
    report["forward_validation"] = info["first_image_full_forward_validation"]
    for bench in (coco, sugarcrepe, pope_image, pope_gray):
        report["benchmarks"][bench.name] = {
            "unit": bench.unit,
            "higher_is_better": bench.higher_is_better,
            "n_bootstrap_units": int(bench.draws.shape[1]),
            "by_cut": {
                label: {
                    "regime": cut_of(label)[0],
                    "boundary": cut_of(label)[1],
                    "value": bench.point[label],
                    "ci95": bench.ci(label),
                    "retained": bench.retained(label),
                    "against_intact": bench.against_intact(label),
                }
                for label in labels()
            },
            "read_depth": bench.crossings("prefix"),
            "read_depth_suffix": bench.crossings("suffix"),
        }
    return report


def table(report: dict[str, Any], bench_name: str) -> str:
    bench = report["benchmarks"][bench_name]
    lines = [
        f"#### {bench_name}",
        "",
        "| cut | layers cut | value | vs intact (paired) | verdict | retained |",
        "| --- | --- | ---: | ---: | --- | ---: |",
    ]
    for label in labels():
        entry = bench["by_cut"][label]
        regime, boundary = entry["regime"], entry["boundary"]
        if label == INTACT:
            span = "none"
        elif label == FULL:
            span = "all 28"
        elif regime == "prefix":
            span = f"[0, {boundary})"
        else:
            span = f"[{boundary}, 28)"
        name = {INTACT: "intact", FULL: "full cut"}.get(label, f"{regime}({boundary})")
        retained = entry["retained"]
        versus = entry["against_intact"]
        lines.append(
            f"| {name} | {span} | {entry['value']:.4f} | "
            f"{versus['difference']:+.4f} "
            f"[{versus['ci95'][0]:+.4f}, {versus['ci95'][1]:+.4f}] | "
            f"{versus['direction']} | "
            f"{retained['value']:.3f} [{retained['ci95'][0]:.3f}, {retained['ci95'][1]:.3f}] |"
        )
    lines.append("")
    for key, name in (("read_depth", "prefix"), ("read_depth_suffix", "suffix")):
        depth = bench[key]
        note = "" if depth["monotone"] else "  (curve is NOT monotone; read with care)"
        lines.append(
            f"Read depth, {name} curve: D20 {depth['d20_layer']:.1f}, "
            f"D50 {depth['d50_layer']:.1f} "
            f"[{depth['d50_ci95'][0] * DEPTH:.1f}, {depth['d50_ci95'][1] * DEPTH:.1f}], "
            f"D80 {depth['d80_layer']:.1f} of {DEPTH} layers.{note}"
        )
    lines.append("")
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sweep", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--draws", type=int, default=10000)
    parser.add_argument("--seed", type=int, default=20261116)
    args = parser.parse_args()
    reports = {arm: arm_report(args.sweep, arm, args.seed, args.draws) for arm in ARMS}
    payload = {
        "schema_version": 1,
        "experiment": "2026-11-16-read-cut-sweep",
        "boundaries": list(BOUNDARIES),
        "depth": DEPTH,
        "draws": args.draws,
        "seed": args.seed,
        "arms": reports,
    }
    args.output_dir.mkdir(parents=True, exist_ok=True)
    (args.output_dir / "readout.json").write_text(json.dumps(payload, indent=2) + "\n")

    lines = ["# E1 read-cut sweep readout", ""]
    names = list(reports[ARMS[0]]["benchmarks"])
    lines += [
        "## Read depth: the layer by which half the image benefit is taken, of 28",
        "",
        "From the prefix curve (reading cut below the layer), which is the readable one:",
        "the suffix curve is not monotone for a model that reads late, because giving it",
        "the image only in its early layers is worse than giving it no image at all.",
        "",
    ]
    lines += ["| benchmark | " + " | ".join(ARM_TITLE[a] for a in ARMS) + " |"]
    lines += ["| --- | " + " | ".join("---:" for _ in ARMS) + " |"]
    for name in names:
        cells = []
        for arm in ARMS:
            depth = reports[arm]["benchmarks"][name]["read_depth"]
            cells.append(
                f"{depth['d50_layer']:.1f} "
                f"[{depth['d50_ci95'][0] * DEPTH:.1f}, {depth['d50_ci95'][1] * DEPTH:.1f}]"
            )
        lines.append(f"| {name} | " + " | ".join(cells) + " |")
    lines.append("")
    for arm in ARMS:
        lines += [f"## {ARM_TITLE[arm]}", ""]
        for name in names:
            lines.append(table(reports[arm], name))
    (args.output_dir / "readout.md").write_text("\n".join(lines) + "\n")
    print(f"wrote {args.output_dir / 'readout.json'} and readout.md")


if __name__ == "__main__":
    main()
