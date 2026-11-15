"""Period-free POPE AUROC (image only) and SugarCrepe accuracy (pooled) for every model the
paper cites, and the paper's paired contrasts in both forms (README, Readout).

Each model's rows are a committed `likelihood/{pope,sugarcrepe}.jsonl(.gz)` written by
`likelihood_suite.py --period-free`: this experiment's `results/<arm>/` for the six models
rescored here, the earlier readouts' result directories for the rest. With the period the
scores are `logp_image` (POPE, log p(statement | image)) and `correct` (SugarCrepe, positive
caption more likely than the negative); without it `logp_image_no_period` and
`correct_no_period`, the same with the period's token dropped. POPE AUROC is pooled over the
three splits and SugarCrepe accuracy over the seven subsets (7,511 pairs).

Contrasts are B - A with the committed paired bootstraps of `devtools/eval_stats.py`: POPE by
image cluster (`pope_paired_auroc`, 2,000 draws over the 500 images), SugarCrepe by pair
(`paired_mean_difference`, 10,000 draws), seed 20261014. Each is classified with margin 0.01
by the thesis-controls rule: better / worse when the CI excludes zero and |d| >= 0.01,
matches when the unfavourable CI end is >= -0.01, otherwise unresolved.

The anchor compares rows this experiment rescored against committed rows of the same
checkpoint: N-dist's POPE in both forms against 2026-11-09-paper-smallchecks, and each other
new model's with-period score against the rows its own readout committed (thesis-controls).

  PYTHONPATH=$PWD/src:$PWD/devtools python experiments/2026-11-15-pope-period-free/readout.py \
    [--output-dir experiments/2026-11-15-pope-period-free/results]
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import numpy as np
from eval_stats import _find, _paired_rows, auroc, pope_paired_auroc, read_jsonl

REPO = Path(__file__).resolve().parents[2]
HERE = "experiments/2026-11-15-pope-period-free/results"
SMALL = "experiments/2026-11-09-paper-smallchecks/results"
SMA65 = "experiments/2026-11-10-sma65-tillicum-readout/results"
SMA68 = "experiments/2026-11-10-midswitch-arm/results"
SMA67 = "experiments/2026-11-10-p-early-read-arms/results"
THESIS = "experiments/2026-11-07-thesis-controls/results"
MARGIN = 0.01

# key: (name, rows file, with-period field, period-free field, rows per model, draws)
METRICS: dict[str, tuple[str, str, str, str, int, int]] = {
    "pope": (
        "POPE AUROC, image only",
        "pope.jsonl",
        "logp_image",
        "logp_image_no_period",
        9000,
        2000,
    ),
    "sugarcrepe": (
        "SugarCrepe accuracy (pooled)",
        "sugarcrepe.jsonl",
        "correct",
        "correct_no_period",
        7511,
        10000,
    ),
}

# label, rows directory, whether this experiment rescored it, note
MODELS: tuple[tuple[str, str, bool, str], ...] = (
    ("N-none", f"{HERE}/n-none-s42", True, ""),
    ("X-none", f"{HERE}/x-none-s42", True, ""),
    ("N-dist", f"{SMALL}/n-dist-s42", False, ""),
    ("X-dist", f"{SMALL}/x-dist-s42", False, ""),
    ("R-CE", f"{HERE}/n-reader-s42", True, ""),
    ("R-JOINT", f"{HERE}/n-reader-joint-s42", True, ""),
    ("R-SEP", f"{SMALL}/n-reader-sep-s42", False, ""),
    ("S, two-pass", f"{SMALL}/n-selfdistill-s42-twopass", False, ""),
    ("S-own, two-pass", f"{SMALL}/n-selfdistill-own-s42-twopass", False, ""),
    ("P, two-pass", f"{SMA65}/n-twopass-s42-twopass", False, ""),
    ("P+R, two-pass", f"{SMA65}/n-twopass-sep-s42-twopass", False, ""),
    ("P+SEP, two-pass", f"{HERE}/n-twopass-rsep-s42-twopass", True, ""),
    ("P-none, two-pass", f"{HERE}/n-none-twopass-s42-twopass", True, ""),
    ("Arm L (K = 3)", "experiments/2026-11-11-recursive-encoder/results/tier-a", False, ""),
    ("SMA-68 M", f"{SMA68}/n-midswitch-s42", False, ""),
    ("N-dist, Tillicum anchor", f"{SMA68}/n-dist-tillicum-s42", False, ""),
    ("SMA-67 A, two-pass", f"{SMA67}/n-twopass-cut14-s42-twopass", False, ""),
    ("SMA-67 M, two-pass", f"{SMA67}/n-twopass-insert14-s42-twopass", False, ""),
)

# (B, A): B - A, signed for B.
CONTRASTS: tuple[tuple[str, str], ...] = (
    ("X-dist", "N-dist"),
    ("R-SEP", "N-dist"),
    ("R-JOINT", "N-dist"),
    ("R-CE", "N-dist"),
    ("R-SEP", "R-JOINT"),
    ("P, two-pass", "N-dist"),
    ("P, two-pass", "X-dist"),
    ("P+SEP, two-pass", "P, two-pass"),
    ("P-none, two-pass", "N-none"),
    ("X-none", "N-none"),
    ("SMA-68 M", "N-dist"),
    ("SMA-68 M", "N-dist, Tillicum anchor"),
    ("Arm L (K = 3)", "P, two-pass"),
    ("SMA-67 A, two-pass", "P, two-pass"),
    ("SMA-67 M, two-pass", "P, two-pass"),
)

# Model -> (rows rescored here, committed rows of the same checkpoint).
ANCHORS = {
    "N-dist": (f"{HERE}/n-dist-s42", f"{SMALL}/n-dist-s42"),
    "N-none": (f"{HERE}/n-none-s42", f"{THESIS}/n-none-s42"),
    "X-none": (f"{HERE}/x-none-s42", f"{THESIS}/x-none-s42"),
    "R-CE": (f"{HERE}/n-reader-s42", f"{THESIS}/n-reader-s42"),
    "R-JOINT": (f"{HERE}/n-reader-joint-s42", f"{THESIS}/n-reader-joint-s42"),
    "P+SEP, two-pass": (
        f"{HERE}/n-twopass-rsep-s42-twopass",
        f"{THESIS}/n-twopass-rsep-s42-twopass",
    ),
    "P-none, two-pass": (
        f"{HERE}/n-none-twopass-s42-twopass",
        f"{THESIS}/n-none-twopass-s42-twopass",
    ),
}


def rows_of(directory: str, metric: str) -> list[dict[str, Any]] | None:
    path = _find(REPO / directory / "likelihood", METRICS[metric][1])
    return None if path is None else read_jsonl(path)


def score(rows: list[dict[str, Any]], metric: str, field: str) -> float:
    values = np.asarray([r[field] for r in rows], dtype=np.float64)
    if metric == "pope":
        return auroc(values, np.asarray([r["label"] for r in rows]))
    return float(values.mean())


def paired(a: list[dict], b: list[dict], metric: str, field: str) -> dict[str, Any]:
    draws = METRICS[metric][5]
    if metric == "pope":
        return pope_paired_auroc(a, b, draws, score=field)
    return _paired_rows(a, b, field, draws)


def verdict(entry: dict[str, Any]) -> str:
    d = entry["difference"]
    low, high = entry["ci95"]
    if (low > 0 or high < 0) and abs(d) >= MARGIN:
        return "better" if d > 0 else "worse"
    return "matches" if low >= -MARGIN else "unresolved"


def anchor(new: list[dict], old: list[dict], metric: str, fields: tuple[str, ...]) -> dict:
    by_key = {r["key"]: r for r in old}
    shared = [r for r in new if r["key"] in by_key]
    out: dict[str, Any] = {"n_new": len(new), "n_committed": len(old), "shared": len(shared)}
    for field in fields:
        if not all(field in by_key[r["key"]] for r in shared):
            continue
        d = np.asarray([r[field] - by_key[r["key"]][field] for r in shared], dtype=np.float64)
        out[field] = {
            "max_abs_diff": float(np.abs(d).max()),
            "identical": int((d == 0).sum()),
            "score_new": score(shared, metric, field),
            "score_committed": score([by_key[r["key"]] for r in shared], metric, field),
        }
    return out


def fmt(entry: dict[str, Any]) -> str:
    low, high = entry["ci95"]
    return f"{entry['difference']:+.4f} [{low:+.4f}, {high:+.4f}] {entry['verdict']}"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=REPO / HERE)
    args = parser.parse_args()
    rows: dict[str, dict[str, list[dict[str, Any]]]] = {}
    for label, directory, _, _ in MODELS:
        rows[label] = {}
        for metric, (_, _, with_p, without_p, n, _) in METRICS.items():
            r = rows_of(directory, metric)
            if r is None:
                raise FileNotFoundError(f"{label}: {directory}/likelihood/{METRICS[metric][1]}")
            missing = [f for f in (with_p, without_p) if not all(f in row for row in r)]
            if missing or len(r) != n:
                raise ValueError(f"{label} {metric}: {len(r)} rows, missing {missing}")
            rows[label][metric] = r
    scores = {
        label: {
            "rows": directory,
            "rescored_here": new,
            "note": note,
            **{
                metric: {
                    "with_period": score(rows[label][metric], metric, spec[2]),
                    "no_period": score(rows[label][metric], metric, spec[3]),
                }
                for metric, spec in METRICS.items()
            },
        }
        for label, directory, new, note in MODELS
    }
    contrasts = []
    for b, a in CONTRASTS:
        entry: dict[str, Any] = {"b": b, "a": a}
        for metric, spec in METRICS.items():
            entry[metric] = {}
            for form, field in (("with_period", spec[2]), ("no_period", spec[3])):
                result = paired(rows[a][metric], rows[b][metric], metric, field)
                entry[metric][form] = {**result, "verdict": verdict(result)}
            entry[metric]["flips"] = (
                entry[metric]["with_period"]["verdict"] != entry[metric]["no_period"]["verdict"]
            )
        contrasts.append(entry)
    anchors: dict[str, dict[str, Any]] = {}
    for label, (new, old) in ANCHORS.items():
        anchors[label] = {}
        for metric, spec in METRICS.items():
            r_new, r_old = rows_of(new, metric), rows_of(old, metric)
            if r_new is None or r_old is None:
                continue
            fields = (spec[2], spec[3]) if label == "N-dist" else (spec[2],)
            anchors[label][metric] = anchor(r_new, r_old, metric, fields)
    out = {
        "margin": MARGIN,
        "draws": {metric: spec[5] for metric, spec in METRICS.items()},
        "scores": scores,
        "contrasts": contrasts,
        "anchors": anchors,
    }
    args.output_dir.mkdir(parents=True, exist_ok=True)
    (args.output_dir / "readout.json").write_text(json.dumps(out, indent=2) + "\n")

    pope, sc = METRICS["pope"][0], METRICS["sugarcrepe"][0]
    lines = [
        "## Scores",
        "",
        f"| Model | {pope} | {pope}, no period | {sc} | {sc}, no period | rows |",
        "| --- | ---: | ---: | ---: | ---: | --- |",
    ]
    for label, s in scores.items():
        tag = " (rescored here)" if s["rescored_here"] else ""
        lines.append(
            f"| {label} | {s['pope']['with_period']:.4f} | {s['pope']['no_period']:.4f} "
            f"| {s['sugarcrepe']['with_period']:.4f} | {s['sugarcrepe']['no_period']:.4f} "
            f"| `{s['rows']}`{tag} |"
        )
    for metric, spec in METRICS.items():
        lines += [
            "",
            f"## {spec[0]}: paired contrasts (B - A, 95% CI, {spec[5]} draws, margin {MARGIN})",
            "",
            "| B - A | with period | without period | verdict flips |",
            "| --- | --- | --- | --- |",
        ]
        for c in contrasts:
            m = c[metric]
            flip = "**yes**" if m["flips"] else "no"
            lines.append(
                f"| {c['b']} - {c['a']} | {fmt(m['with_period'])} | {fmt(m['no_period'])} "
                f"| {flip} |"
            )
    lines += ["", "## Anchor: rescored rows against committed rows of the same checkpoint", ""]
    for label, by_metric in anchors.items():
        for metric, a in by_metric.items():
            parts = [
                f"{field} max |d| {v['max_abs_diff']:.2e} ({v['identical']} identical), "
                f"score {v['score_new']:.4f} vs committed {v['score_committed']:.4f}"
                for field, v in a.items()
                if isinstance(v, dict)
            ]
            lines.append(
                f"- {label}, {metric} ({a['shared']}/{a['n_committed']} shared): "
                + "; ".join(parts)
            )
    text = "\n".join(lines) + "\n"
    (args.output_dir / "readout.md").write_text(text)
    print(text)


if __name__ == "__main__":
    main()
