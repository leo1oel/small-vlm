"""Tillicum readout of SMA-65's final checkpoints against the committed Tillicum comparators.

Reads each arm's per-item rows (COCO-1000, ReCap-256, POPE, SugarCrepe, ImageNet-100) from
the files named in ARMS, all repository-relative, and writes readout.json and readout.md:

  - each arm's score on every measurement, with its own bootstrap 95% CI;
  - the paired contrasts of SMA-65's design (B - A), classified by SMA-64's rule at the
    SMA-64/65/66 margins (better / worse / matches / unresolved);
  - the share of the N-dist to X-dist difference G each arm closes, (arm - N-dist) /
    (X-dist - N-dist), with a CI on the same draws;
  - the 2x2 (N-dist, R-SEP, P, P+R) and its interaction P+R - P - R-SEP + N-dist, classified
    by SMA-66's rule (super-additive / sub-additive / additive / unresolved);
  - anchors: the rescored comparator rows against their committed rows, and P and P+R
    against the seed runner's records of the same checkpoints.

Every contrast uses one set of bootstrap draws per measurement over the items all arms
share (eval_stats._indices, seed 20261014; 10,000 draws, 2,000 image-cluster draws for
POPE), so a two-arm contrast is exactly eval_stats.compare's; the script checks that on P
against P+R before writing anything.

  PYTHONPATH=$PWD/src:$PWD/devtools python experiments/2026-11-10-sma65-tillicum-readout/readout.py \
      [--seed-p <dir> --seed-evidence <dir>] [--sugarcrepe-manifest <manifest.json>]

--seed-p is a directory holding the seed runner's committed P files (coco1000.json.gz,
recap256.jsonl, likelihood/) and --seed-evidence one holding its two
*-evaluation-validation.json records, both extracted from the SMA-65 branch at the
commits in SEED_SOURCES (README, Run).
"""

from __future__ import annotations

import argparse
import gzip
import hashlib
import json
from pathlib import Path
from typing import Any

import numpy as np
from eval_stats import (
    DRAWS,
    SEED,
    _indices,
    auroc,
    coco1000_rows,
    compare,
    read_jsonl,
    recap_rows,
    write_json,
)

REPO = Path(__file__).resolve().parents[2]
HERE = Path(__file__).resolve().parent.relative_to(REPO)
RES = HERE / "results"
SMA64 = Path("experiments/2026-11-06-twopass-benchmarks/results")
SMALL = Path("experiments/2026-11-09-paper-smallchecks/results")
SMA60 = Path("experiments/2026-11-03-reader-variants/results")
# The SMA-65 branch commits the seed records were read from (README, Run).
SEED_SOURCES = {
    "p_files": "6dd52bce:experiments/2026-11-07-twopass-reader/results/n-twopass-s42-twopass",
    "evidence": "ca1a6722:experiments/2026-11-07-twopass-reader/setup/evidence/final-eval-return-20261110",
}
POPE_DRAWS = 2000


def tier_a(arm: str) -> dict[str, Path]:
    d = RES / arm
    return {
        "coco": d / "coco1000.json.gz",
        "recap": d / "recap256.jsonl",
        "pope": d / "likelihood/pope.jsonl.gz",
        "sugarcrepe": d / "likelihood/sugarcrepe.jsonl.gz",
        "imagenet": d / "likelihood/imagenet100_zeroshot.jsonl",
    }


# Where each arm's rows come from: this experiment's Tillicum scoring (results/) where the
# committed Tillicum rows lack a field (content-token COCO rows, period-free ImageNet-100,
# R-SEP's COCO and ReCap), the committed Tillicum rows otherwise.
ARMS: dict[str, dict[str, Any]] = {
    "n-dist": {
        "label": "N-dist",
        "coco": RES / "n-dist-s42/coco1000.json.gz",
        "recap": SMA64 / "n-dist-s42/recap256.jsonl",
        "pope": SMALL / "n-dist-s42/likelihood/pope.jsonl.gz",
        "sugarcrepe": SMALL / "n-dist-s42/likelihood/sugarcrepe.jsonl.gz",
        "imagenet": RES / "n-dist-s42/likelihood/imagenet100_zeroshot.jsonl",
    },
    "x-dist": {
        "label": "X-dist",
        "coco": RES / "x-dist-s42/coco1000.json.gz",
        "recap": SMA64 / "x-dist-s42/recap256.jsonl",
        "pope": SMALL / "x-dist-s42/likelihood/pope.jsonl.gz",
        "sugarcrepe": SMALL / "x-dist-s42/likelihood/sugarcrepe.jsonl.gz",
        "imagenet": RES / "x-dist-s42/likelihood/imagenet100_zeroshot.jsonl",
    },
    "r-sep": {
        "label": "R-SEP",
        "coco": RES / "n-reader-sep-s42/coco1000.json.gz",
        "recap": RES / "n-reader-sep-s42/recap256.jsonl",
        "pope": SMALL / "n-reader-sep-s42/likelihood/pope.jsonl.gz",
        "sugarcrepe": SMALL / "n-reader-sep-s42/likelihood/sugarcrepe.jsonl.gz",
        "imagenet": RES / "n-reader-sep-s42/likelihood/imagenet100_zeroshot.jsonl",
    },
    "s-own": {
        "label": "S-own, two-pass",
        "coco": RES / "n-selfdistill-own-s42-twopass/coco1000.json.gz",
        "recap": SMA64 / "n-selfdistill-own-s42-twopass/recap256.jsonl",
        "pope": SMALL / "n-selfdistill-own-s42-twopass/likelihood/pope.jsonl.gz",
        "sugarcrepe": SMALL / "n-selfdistill-own-s42-twopass/likelihood/sugarcrepe.jsonl.gz",
        "imagenet": RES / "n-selfdistill-own-s42-twopass/likelihood/imagenet100_zeroshot.jsonl",
    },
    "p": {"label": "P, two-pass", **tier_a("n-twopass-s42-twopass")},
    "p+r": {"label": "P+R, two-pass", **tier_a("n-twopass-sep-s42-twopass")},
}

# name, source, field, +1 higher is better / -1 lower, margin, in the benchmark set B
# (SMA-66's B without CAPEval, which the seed runner judges).
MEASURES: tuple[tuple[str, str, str, int, float, bool], ...] = (
    ("COCO-1000 content-token NLL", "coco", "content_nll", -1, 0.012, True),
    ("COCO-1000 caption-token NLL", "coco", "caption_nll", -1, 0.012, False),
    ("COCO-1000 content-token shuffled gap", "coco", "content_gap", +1, 0.012, False),
    ("COCO-1000 caption-token shuffled gap", "coco", "caption_gap", +1, 0.012, False),
    ("ReCap-256 NLL", "recap", "nll", -1, 0.003, False),
    ("ReCap-256 shuffled gap", "recap", "gap_shuffled", +1, 0.003, False),
    ("POPE AUROC, image only", "pope", "logp_image", +1, 0.01, True),
    ("POPE AUROC, image only, no period", "pope", "logp_image_no_period", +1, 0.01, False),
    ("POPE AUROC, gray-referenced", "pope", "llr", +1, 0.01, False),
    ("POPE AUROC, gray-referenced, no period", "pope", "llr_no_period", +1, 0.01, False),
    ("POPE AUROC, text-referenced", "pope", "llr_text", +1, 0.01, False),
    ("POPE AUROC, text-referenced, no period", "pope", "llr_text_no_period", +1, 0.01, False),
    ("SugarCrepe accuracy (pooled)", "sugarcrepe", "correct", +1, 0.01, True),
    ("SugarCrepe accuracy (pooled), no period", "sugarcrepe", "correct_no_period", +1, 0.01, False),
    ("SugarCrepe, both captions end in a period", "sugarcrepe_both", "correct", +1, 0.01, False),
    (
        "SugarCrepe, both captions end in a period, no period",
        "sugarcrepe_both",
        "correct_no_period",
        +1,
        0.01,
        False,
    ),
    ("ImageNet-100 top-1, period-free", "imagenet", "correct_no_period", +1, 0.02, True),
    ("ImageNet-100 top-1 (committed form)", "imagenet", "correct", +1, 0.02, False),
)
# B - A, as (B, A); SMA-65's design table, plus X-dist - N-dist, which defines G.
CONTRASTS = (
    ("p+r", "p"),
    ("p+r", "x-dist"),
    ("p", "x-dist"),
    ("p", "s-own"),
    ("p+r", "r-sep"),
    ("p", "n-dist"),
    ("s-own", "x-dist"),
    ("x-dist", "n-dist"),
)
GAP_ARMS = ("s-own", "r-sep", "p", "p+r")
# The 2x2: rows are one pass (N-dist, R-SEP) and two passes (P, P+R); columns are without
# and with R-SEP's separate image softmax. Interaction = (P+R - P) - (R-SEP - N-dist).
INTERACTION = {"p+r": 1.0, "p": -1.0, "r-sep": -1.0, "n-dist": 1.0}


def existing(path: Path) -> Path:
    """`path`, or its gzipped copy when only that is committed."""
    gz = path.with_name(path.name + ".gz")
    return gz if not path.is_file() and gz.is_file() else path


def open_text(path: Path):
    return gzip.open(path, "rt") if path.suffix == ".gz" else path.open()


def period_kinds(manifest: Path) -> dict[str, bool]:
    """SugarCrepe key -> whether both captions end in a period (paper-smallchecks)."""
    samples = json.loads(manifest.read_text())["samples"]
    return {s["key"]: s["positive"].endswith(".") and s["negative"].endswith(".") for s in samples}


class Table:
    """One measurement's per-item data for one arm, aligned on sorted keys."""

    def __init__(self, kind: str, keys: np.ndarray, **arrays: np.ndarray) -> None:
        self.kind, self.keys, self.arrays = kind, keys, arrays


def load(source: str, field: str, path: Path, both: dict[str, bool]) -> Table:
    path = existing(path)
    if source == "coco":
        rows = coco1000_rows(path)
        prefix = "content" if field.startswith("content") else "caption"
        nll, tok = rows[f"{prefix}_nll"], rows[f"{prefix}_tokens"]
        num = nll[:, 0] if field.endswith("_nll") else nll[:, 1] - nll[:, 0]
        return Table("ratio", rows["keys"], num=num, den=tok)
    if source == "recap":
        rows = recap_rows(path)
        num = rows["image"] if field == "nll" else rows["shuffled"] - rows["image"]
        return Table("ratio", rows["keys"], num=num, den=rows["tokens"])
    data = sorted(read_jsonl(path), key=lambda r: r["key"])
    if source == "sugarcrepe_both":
        data = [r for r in data if both[r["key"]]]
    keys = np.asarray([r["key"] for r in data])
    if source == "pope":
        return Table(
            "auroc",
            keys,
            score=np.asarray([r[field] for r in data], dtype=np.float64),
            label=np.asarray([r["label"] for r in data]),
            image=np.asarray([r["image_key"] for r in data]),
        )
    return Table("mean", keys, value=np.asarray([r[field] for r in data], dtype=np.float64))


def draws_for(tables: dict[str, Table]) -> tuple[dict[str, float], dict[str, np.ndarray], int]:
    """Each arm's point statistic and its statistic on every shared bootstrap draw."""
    first = next(iter(tables.values()))
    for arm, table in tables.items():
        if not np.array_equal(table.keys, first.keys):
            raise ValueError(f"{arm}: items differ from {next(iter(tables))}'s")
    points, sampled = {}, {}
    if first.kind == "auroc":
        names, inverse = np.unique(first.arrays["image"], return_inverse=True)
        members = [np.flatnonzero(inverse == k) for k in range(len(names))]
        idx = _indices(len(names), POPE_DRAWS, SEED)
        rows_per_draw = [np.concatenate([members[k] for k in draw]) for draw in idx]
        for arm, t in tables.items():
            if not np.array_equal(t.arrays["image"], first.arrays["image"]):
                raise ValueError(f"{arm}: POPE images differ")
            s, lab = t.arrays["score"], t.arrays["label"]
            points[arm] = auroc(s, lab)
            sampled[arm] = np.asarray([auroc(s[r], lab[r]) for r in rows_per_draw])
        return points, sampled, len(names)
    idx = _indices(len(first.keys), DRAWS, SEED)
    for arm, t in tables.items():
        if t.kind == "ratio":
            num, den = t.arrays["num"], t.arrays["den"]
            points[arm] = float(num.sum() / den.sum())
            sampled[arm] = num[idx].sum(1) / den[idx].sum(1)
        else:
            v = t.arrays["value"]
            points[arm] = float(v.mean())
            sampled[arm] = v[idx].mean(1)
    return points, sampled, len(first.keys)


def interval(values: np.ndarray) -> list[float]:
    return [float(x) for x in np.nanquantile(values, [0.025, 0.975])]


def combine(
    points: dict[str, float], sampled: dict[str, np.ndarray], weights: dict[str, float]
) -> dict[str, Any]:
    point = sum(w * points[a] for a, w in weights.items())
    draws = sum(w * sampled[a] for a, w in weights.items())
    low, high = interval(np.asarray(draws))
    return {
        "difference": float(point),
        "ci95": [low, high],
        "excludes_zero": bool(low > 0 or high < 0),
    }


def verdict(entry: dict[str, Any], sign: int, margin: float) -> str:
    """SMA-64's rule (experiments/2026-11-06-twopass-benchmarks/readout.py)."""
    gain = sign * entry["difference"]
    low, high = sorted(sign * b for b in entry["ci95"])
    if (low > 0 or high < 0) and abs(gain) >= margin:
        return "better" if gain > 0 else "worse"
    return "matches" if low >= -margin else "unresolved"


def interaction_verdict(entry: dict[str, Any], sign: int, margin: float) -> str:
    """SMA-66's rule, signed so that positive means the reader helps more in two passes."""
    gain = sign * entry["difference"]
    low, high = sorted(sign * b for b in entry["ci95"])
    if (low > 0 or high < 0) and abs(gain) >= margin:
        return "super-additive" if gain > 0 else "sub-additive"
    return "additive" if -margin <= low and high <= margin else "unresolved"


def check_against_compare(results: dict[str, Any]) -> dict[str, Any]:
    """P+R - P from this script against eval_stats.compare on the same two directories."""
    paired = compare(REPO / RES / "n-twopass-s42-twopass", REPO / RES / "n-twopass-sep-s42-twopass")
    where = {
        "COCO-1000 content-token NLL": ("coco1000", "content_token", "nll_correct"),
        "COCO-1000 caption-token NLL": ("coco1000", "caption_token", "nll_correct"),
        "COCO-1000 caption-token shuffled gap": ("coco1000", "caption_token", "gap_shuffled"),
        "ReCap-256 NLL": ("recap256", "nll_image"),
        "ReCap-256 shuffled gap": ("recap256", "gap_shuffled"),
        "POPE AUROC, gray-referenced": ("pope",),
        "POPE AUROC, image only, no period": ("pope_logp_image_no_period",),
        "SugarCrepe accuracy (pooled)": ("sugarcrepe",),
        "SugarCrepe accuracy (pooled), no period": ("sugarcrepe_no_period",),
        "ImageNet-100 top-1 (committed form)": ("imagenet100_zeroshot",),
    }
    out = {}
    for name, path in where.items():
        theirs: Any = paired
        for key in path:
            theirs = theirs[key]
        mine = results[name]["contrasts"]["p+r - p"]
        gaps = [abs(mine["difference"] - theirs["difference"])] + [
            abs(a - b) for a, b in zip(mine["ci95"], theirs["ci95"], strict=True)
        ]
        if max(gaps) > 1e-9:
            raise AssertionError(f"{name}: {mine} differs from eval_stats.compare {theirs}")
        out[name] = max(gaps)
    return out


def coco_row_anchor(new: Path, old: Path) -> dict[str, Any]:
    """Per-image caption-token (and, when both have it, content-token) NLL differences."""
    new, old = existing(new), existing(old)
    a, b = coco1000_rows(new), coco1000_rows(old)
    if not np.array_equal(a["keys"], b["keys"]):
        raise ValueError(f"{new} and {old} score different images")
    out: dict[str, Any] = {"committed": rel(old), "n": len(a["keys"])}
    for prefix in ("caption", "content"):
        if f"{prefix}_nll" in a and f"{prefix}_nll" in b:
            d = a[f"{prefix}_nll"] - b[f"{prefix}_nll"]
            tokens_equal = bool(np.array_equal(a[f"{prefix}_tokens"], b[f"{prefix}_tokens"]))
            out[prefix] = {
                "max_abs_nll_sum_difference": float(np.abs(d).max()),
                "max_abs_per_token_difference": float(
                    np.abs(d / np.maximum(a[f"{prefix}_tokens"], 1)[:, None]).max()
                ),
                "tokens_equal": tokens_equal,
                "nll_correct_new": float(
                    a[f"{prefix}_nll"][:, 0].sum() / a[f"{prefix}_tokens"].sum()
                ),
                "nll_correct_committed": float(
                    b[f"{prefix}_nll"][:, 0].sum() / b[f"{prefix}_tokens"].sum()
                ),
            }
    return out


def field_anchor(new: Path, old: Path, fields: tuple[str, ...]) -> dict[str, Any]:
    new, old = existing(new), existing(old)
    a = {r["key"]: r for r in read_jsonl(new)}
    b = {r["key"]: r for r in read_jsonl(old)}
    keys = sorted(set(a) & set(b))
    out: dict[str, Any] = {"committed": rel(old), "n_new": len(a), "n_committed": len(b)}
    for f in fields:
        if not all(f in a[k] and f in b[k] for k in keys):
            continue
        d = np.asarray([float(a[k][f]) - float(b[k][f]) for k in keys])
        out[f] = {"max_abs_difference": float(np.abs(d).max()), "identical": int((d == 0).sum())}
    return out


def recap_anchor(new: Path, old: Path) -> dict[str, Any]:
    new, old = existing(new), existing(old)
    a, b = recap_rows(new), recap_rows(old)
    if not np.array_equal(a["keys"], b["keys"]):
        raise ValueError(f"{new} and {old} score different images")
    d = a["image"] - b["image"]
    return {
        "committed": rel(old),
        "n": len(a["keys"]),
        "max_abs_nll_sum_difference": float(np.abs(d).max()),
        "nll_new": float(a["image"].sum() / a["tokens"].sum()),
        "nll_committed": float(b["image"].sum() / b["tokens"].sum()),
    }


def sha256_text(path: Path) -> str:
    path = existing(path)
    with open_text(path) as handle:
        return hashlib.sha256(handle.read().encode()).hexdigest()


def rel(path: Path) -> str:
    return str(path.relative_to(REPO)) if path.is_relative_to(REPO) else str(path)


def anchors(seed_p: Path | None, seed_evidence: Path | None) -> dict[str, Any]:
    out: dict[str, Any] = {}
    committed_coco = {
        "n-dist-s42": SMA64 / "n-dist-s42/coco1000.json.gz",
        "x-dist-s42": SMA64 / "x-dist-s42/coco1000.json.gz",
        "n-selfdistill-own-s42-twopass": SMA64 / "n-selfdistill-own-s42-twopass/coco1000.json.gz",
        "n-reader-sep-s42": SMA60 / "n-reader-sep-s42/coco1000.json.gz",
    }
    committed_imagenet = {
        "n-dist-s42": SMA64 / "n-dist-s42/likelihood/imagenet100_zeroshot.jsonl",
        "x-dist-s42": SMA64 / "x-dist-s42/likelihood/imagenet100_zeroshot.jsonl",
        "n-selfdistill-own-s42-twopass": SMA64
        / "n-selfdistill-own-s42-twopass/likelihood/imagenet100_zeroshot.jsonl",
        "n-reader-sep-s42": SMA60 / "n-reader-sep-s42/likelihood/imagenet100_zeroshot.jsonl",
    }
    for arm, old in committed_coco.items():
        entry = {"coco1000": coco_row_anchor(REPO / RES / arm / "coco1000.json.gz", REPO / old)}
        old_in = REPO / committed_imagenet[arm]
        if existing(old_in).is_file():
            entry["imagenet100_zeroshot"] = field_anchor(
                REPO / RES / arm / "likelihood/imagenet100_zeroshot.jsonl",
                old_in,
                ("correct", "prediction"),
            )
        if arm == "n-reader-sep-s42":
            entry["recap256"] = recap_anchor(
                REPO / RES / arm / "recap256.jsonl", REPO / SMA60 / arm / "recap256.jsonl"
            )
        out[arm] = entry
    # P and P+R against the seed runner's records of the same checkpoints.
    for arm, record in (
        ("n-twopass-s42-twopass", "n-twopass-evaluation-validation.json"),
        ("n-twopass-sep-s42-twopass", "n-twopass-sep-evaluation-validation.json"),
    ):
        if seed_evidence is None:
            continue
        validation = json.loads((seed_evidence / record).read_text())
        coco = coco1000_rows(REPO / RES / arm / "coco1000.json.gz")
        mine = {
            "caption_token_nll": float(
                coco["caption_nll"][:, 0].sum() / coco["caption_tokens"].sum()
            ),
            "content_token_nll": float(
                coco["content_nll"][:, 0].sum() / coco["content_tokens"].sum()
            ),
        }
        seed_sha = {Path(f["path"]).name: f["sha256"] for f in validation["files"]}
        files = {
            "recap256.jsonl": REPO / RES / arm / "recap256.jsonl",
            "pope.jsonl": REPO / RES / arm / "likelihood/pope.jsonl.gz",
            "sugarcrepe.jsonl": REPO / RES / arm / "likelihood/sugarcrepe.jsonl.gz",
            "imagenet100_zeroshot.jsonl": REPO
            / RES
            / arm
            / "likelihood/imagenet100_zeroshot.jsonl",
        }
        entry = {
            "record": f"{SEED_SOURCES['evidence']}/{record}",
            "seed": {k: validation[k] for k in mine},
            "tillicum": mine,
            "difference": {k: mine[k] - validation[k] for k in mine},
            "same_sha256": {
                name: sha256_text(path) == seed_sha.get(name) for name, path in files.items()
            },
        }
        out[f"{arm} vs seed"] = entry
    if seed_p is not None:
        arm = "n-twopass-s42-twopass"
        out.setdefault(f"{arm} vs seed", {})["rows_source"] = SEED_SOURCES["p_files"]
        out[f"{arm} vs seed"]["rows"] = {
            "coco1000": coco_row_anchor(
                REPO / RES / arm / "coco1000.json.gz", seed_p / "coco1000.json.gz"
            ),
            "recap256": recap_anchor(
                REPO / RES / arm / "recap256.jsonl", seed_p / "recap256.jsonl"
            ),
            "pope": field_anchor(
                REPO / RES / arm / "likelihood/pope.jsonl.gz",
                seed_p / "likelihood/pope.jsonl.gz",
                ("logp_image", "llr", "llr_text"),
            ),
            "sugarcrepe": field_anchor(
                REPO / RES / arm / "likelihood/sugarcrepe.jsonl.gz",
                seed_p / "likelihood/sugarcrepe.jsonl.gz",
                ("logp_positive", "logp_negative", "correct"),
            ),
            "imagenet100_zeroshot": field_anchor(
                REPO / RES / arm / "likelihood/imagenet100_zeroshot.jsonl",
                seed_p / "likelihood/imagenet100_zeroshot.jsonl",
                ("correct", "prediction", "correct_no_period"),
            ),
        }
    return out


def fmt(entry: dict[str, Any], digits: int = 4) -> str:
    low, high = entry["ci95"]
    return f"{entry['difference']:+.{digits}f} [{low:+.{digits}f}, {high:+.{digits}f}]"


def markdown(result: dict[str, Any]) -> str:
    arms = list(ARMS)
    label = {a: ARMS[a]["label"] for a in arms}
    out = ["## Scores (95% CI)", ""]
    out += ["| Measurement | " + " | ".join(label[a] for a in arms) + " |"]
    out += ["| --- |" + " ---: |" * len(arms)]
    for name, m in result["measures"].items():
        cells = [f"{m['scores'][a]['value']:.4f}" for a in arms]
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
    out += ["| Measurement | X-dist - N-dist | " + " | ".join(label[a] for a in GAP_ARMS) + " |"]
    out += ["| --- | --- |" + " ---: |" * len(GAP_ARMS)]
    for name, m in result["measures"].items():
        if "share_of_g_closed" not in m:
            continue
        g = m["contrasts"]["x-dist - n-dist"]
        cells = [
            f"{s['value']:.3f} [{s['ci95'][0]:.3f}, {s['ci95'][1]:.3f}]"
            for s in (m["share_of_g_closed"][a] for a in GAP_ARMS)
        ]
        out.append(f"| {name} | {fmt(g)} {g['verdict']} | " + " | ".join(cells) + " |")
    out += [
        "",
        "## 2x2: interaction P+R - P - R-SEP + N-dist",
        "",
        "| Measurement | R-SEP - N-dist (one pass) | P+R - P (two passes) | Interaction | Verdict |",
        "| --- | --- | --- | --- | --- |",
    ]
    for name, m in result["measures"].items():
        i = m["interaction"]
        out.append(
            f"| {name}{' (B)' if m['in_b'] else ''} | {fmt(m['reader_one_pass'])} | "
            f"{fmt(m['contrasts']['p+r - p'])} | {fmt(i)} | {i['verdict']} |"
        )
    return "\n".join(out) + "\n"


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--seed-p", type=Path)
    parser.add_argument("--seed-evidence", type=Path)
    parser.add_argument(
        "--sugarcrepe-manifest",
        type=Path,
        default=Path("/gpfs/scrubbed/jiawei/benchmarks/sugarcrepe/manifest.json"),
    )
    args = parser.parse_args()
    both = period_kinds(args.sugarcrepe_manifest)
    measures: dict[str, Any] = {}
    for name, source, field, sign, margin, in_b in MEASURES:
        file_key = "sugarcrepe" if source == "sugarcrepe_both" else source
        tables = {
            arm: load(source, field, REPO / spec[file_key], both) for arm, spec in ARMS.items()
        }
        points, sampled, n = draws_for(tables)
        entry: dict[str, Any] = {
            "higher_is_better": sign > 0,
            "margin": margin,
            "in_b": in_b,
            "n_units": n,
            "sources": {arm: rel(existing(REPO / ARMS[arm][file_key])) for arm in ARMS},
            "scores": {a: {"value": points[a], "ci95": interval(sampled[a])} for a in ARMS},
            "contrasts": {},
        }
        for b, a in CONTRASTS:
            c = combine(points, sampled, {b: 1.0, a: -1.0})
            entry["contrasts"][f"{b} - {a}"] = {**c, "verdict": verdict(c, sign, margin)}
        entry["reader_one_pass"] = combine(points, sampled, {"r-sep": 1.0, "n-dist": -1.0})
        i = combine(points, sampled, INTERACTION)
        entry["interaction"] = {**i, "verdict": interaction_verdict(i, sign, margin)}
        gap = points["x-dist"] - points["n-dist"]
        gap_draws = sampled["x-dist"] - sampled["n-dist"]
        if entry["contrasts"]["x-dist - n-dist"]["verdict"] in ("better", "worse"):
            entry["share_of_g_closed"] = {
                a: {
                    "value": (points[a] - points["n-dist"]) / gap,
                    "ci95": interval((sampled[a] - sampled["n-dist"]) / gap_draws),
                }
                for a in GAP_ARMS
            }
        measures[name] = entry
        print(f"[readout] {name}: n={n}", flush=True)
    result: dict[str, Any] = {
        "draws": {"items": DRAWS, "pope_images": POPE_DRAWS, "seed": SEED},
        "arms": {a: ARMS[a]["label"] for a in ARMS},
        "measures": measures,
    }
    result["check_against_eval_stats_compare"] = check_against_compare(measures)
    result["anchors"] = anchors(args.seed_p, args.seed_evidence)
    write_json(REPO / RES / "readout.json", result)
    text = markdown(result)
    (REPO / RES / "readout.md").write_text(text)
    print(text)


if __name__ == "__main__":
    main()
