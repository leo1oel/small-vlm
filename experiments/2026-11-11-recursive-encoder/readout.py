"""Arm L's readout: the K = 1..5 depth curve, the decision rule against P, the drop criteria.

Reads this experiment's own rows from `results/` and the comparator rows already committed
by the sibling arms, and writes `readout.json` and `readout.md`:

  - the depth curve, this arm's primary read-out: COCO-1000 content-token NLL and ReCap-256
    NLL of the SAME checkpoint scored at K = 1, 2, 3, 4, 5, each with its bootstrap 95% CI
    and its paired difference against K = 3 and against K = 1;
  - the decision rule: Arm L at its trained depth against P on COCO-1000 content-token NLL
    and the benchmark set (ImageNet-100 period-free top-1, SugarCrepe pooled, POPE AUROC
    image-only), classified at the SMA-64/65/66 margins;
  - the share of the N-dist to X-dist gap G each depth closes, (arm - N-dist) /
    (X-dist - N-dist), on the same draws;
  - the anchor: K = 1 against the loop-less view of the same weights, image by image, which
    must agree to the last bit before anything else is believed;
  - each of the README's five drop criteria, fired or not, and the resulting line.

Every contrast uses one set of bootstrap draws per measurement over the items the arms share
(`eval_stats._indices`, seed 20261014; 10,000 draws, 2,000 image-cluster draws for POPE), so
a two-arm contrast is exactly `eval_stats.compare`'s, which `--check` verifies.

  PYTHONPATH=$PWD/src:$PWD/devtools python experiments/2026-11-11-recursive-encoder/readout.py \
      [--results <dir>] [--check]

`results/` holds one directory per scored condition, written by `score.sh`:
`k1` ... `k5` (coco, recap), `off` (coco; the anchor's loop-less view) and `tier-a` (the
trained depth's full tier A: coco, recap, likelihood/).
"""

from __future__ import annotations

import argparse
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
HERE = Path(__file__).resolve().parent
# The committed comparator rows, from the readout that scored SMA-65's final checkpoints on
# this cluster with these scorers (experiments/2026-11-10-sma65-tillicum-readout).
SMA65 = REPO / "experiments/2026-11-10-sma65-tillicum-readout/results"
SMA64 = REPO / "experiments/2026-11-06-twopass-benchmarks/results"
SMALL = REPO / "experiments/2026-11-09-paper-smallchecks/results"
POPE_DRAWS = 2000
# P's own depth-24 dose-response point: the share of G reached by reading the image rows out
# of layer 24 of a single encoding pass (experiments/2026-11-11-p-mechanism), the control
# Arm L must beat with less compute (drop criterion 4 of the README's supporting set).
DOSE_RESPONSE_24 = 1.142
# P's image dependence on COCO-1000 content tokens, the shuffled gap drop criterion 4 reads.
P_IMAGE_DEPENDENCE = 1.1942

COMPARATORS: dict[str, dict[str, Any]] = {
    "n-dist": {
        "label": "N-dist",
        "coco": SMA65 / "n-dist-s42/coco1000.json.gz",
        "recap": SMA64 / "n-dist-s42/recap256.jsonl",
        "pope": SMALL / "n-dist-s42/likelihood/pope.jsonl.gz",
        "sugarcrepe": SMALL / "n-dist-s42/likelihood/sugarcrepe.jsonl.gz",
        "imagenet": SMA65 / "n-dist-s42/likelihood/imagenet100_zeroshot.jsonl",
    },
    "x-dist": {
        "label": "X-dist",
        "coco": SMA65 / "x-dist-s42/coco1000.json.gz",
        "recap": SMA64 / "x-dist-s42/recap256.jsonl",
        "pope": SMALL / "x-dist-s42/likelihood/pope.jsonl.gz",
        "sugarcrepe": SMALL / "x-dist-s42/likelihood/sugarcrepe.jsonl.gz",
        "imagenet": SMA65 / "x-dist-s42/likelihood/imagenet100_zeroshot.jsonl",
    },
    "s-own": {
        "label": "S-own, two-pass",
        "coco": SMA65 / "n-selfdistill-own-s42-twopass/coco1000.json.gz",
        "recap": SMA64 / "n-selfdistill-own-s42-twopass/recap256.jsonl",
        "pope": SMALL / "n-selfdistill-own-s42-twopass/likelihood/pope.jsonl.gz",
        "sugarcrepe": SMALL / "n-selfdistill-own-s42-twopass/likelihood/sugarcrepe.jsonl.gz",
        "imagenet": SMA65 / "n-selfdistill-own-s42-twopass/likelihood/imagenet100_zeroshot.jsonl",
    },
    "p": {
        "label": "P, two-pass",
        "coco": SMA65 / "n-twopass-s42-twopass/coco1000.json.gz",
        "recap": SMA65 / "n-twopass-s42-twopass/recap256.jsonl",
        "pope": SMA65 / "n-twopass-s42-twopass/likelihood/pope.jsonl.gz",
        "sugarcrepe": SMA65 / "n-twopass-s42-twopass/likelihood/sugarcrepe.jsonl.gz",
        "imagenet": SMA65 / "n-twopass-s42-twopass/likelihood/imagenet100_zeroshot.jsonl",
    },
}
DEPTHS = (1, 2, 3, 4, 5)
# name, source, field, +1 higher is better / -1 lower, margin, in the decision rule's set B
MEASURES: tuple[tuple[str, str, str, int, float, bool], ...] = (
    ("COCO-1000 content-token NLL", "coco", "content_nll", -1, 0.012, True),
    ("COCO-1000 caption-token NLL", "coco", "caption_nll", -1, 0.012, False),
    ("COCO-1000 content-token shuffled gap", "coco", "content_gap", +1, 0.012, False),
    ("ReCap-256 NLL", "recap", "nll", -1, 0.003, False),
    ("ReCap-256 shuffled gap", "recap", "gap_shuffled", +1, 0.003, False),
    ("POPE AUROC, image only", "pope", "logp_image", +1, 0.01, True),
    ("SugarCrepe accuracy (pooled)", "sugarcrepe", "correct", +1, 0.01, True),
    ("ImageNet-100 top-1, period-free", "imagenet", "correct_no_period", +1, 0.02, True),
)
# The measurements the depth curve sweeps; only coco and recap are scored at every K.
CURVE = ("COCO-1000 content-token NLL", "ReCap-256 NLL")


def existing(path: Path) -> Path:
    """``path``, or its gzipped copy when only that is committed."""
    gz = path.with_name(path.name + ".gz")
    if not path.exists() and gz.exists():
        return gz
    if not path.exists():
        raise FileNotFoundError(path)
    return path


def rel(path: Path) -> str:
    try:
        return str(path.resolve().relative_to(REPO))
    except ValueError:
        return str(path)


class Table:
    """One measurement's per-item rows for one arm, aligned on sorted keys."""

    def __init__(self, kind: str, keys: np.ndarray, **arrays: np.ndarray) -> None:
        self.kind, self.keys, self.arrays = kind, keys, arrays


def load(source: str, field: str, path: Path) -> Table:
    path = existing(path)
    if source == "coco":
        rows = coco1000_rows(path)
        prefix = "content" if field.startswith("content") else "caption"
        nll, tokens = rows[f"{prefix}_nll"], rows[f"{prefix}_tokens"]
        num = nll[:, 0] if field.endswith("_nll") else nll[:, 1] - nll[:, 0]
        return Table("ratio", rows["keys"], num=num, den=tokens)
    if source == "recap":
        rows = recap_rows(path)
        num = rows["image"] if field == "nll" else rows["shuffled"] - rows["image"]
        return Table("ratio", rows["keys"], num=num, den=rows["tokens"])
    data = sorted(read_jsonl(path), key=lambda r: r["key"])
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
    """Each arm's point statistic and the same statistic on every shared bootstrap draw."""
    first = next(iter(tables.values()))
    for arm, table in tables.items():
        if not np.array_equal(table.keys, first.keys):
            raise ValueError(f"{arm}: items differ from {next(iter(tables))}'s")
    points: dict[str, float] = {}
    sampled: dict[str, np.ndarray] = {}
    if first.kind == "auroc":
        names, inverse = np.unique(first.arrays["image"], return_inverse=True)
        members = [np.flatnonzero(inverse == k) for k in range(len(names))]
        index = _indices(len(names), POPE_DRAWS, SEED)
        rows_per_draw = [np.concatenate([members[k] for k in draw]) for draw in index]
        for arm, table in tables.items():
            score, label = table.arrays["score"], table.arrays["label"]
            points[arm] = auroc(score, label)
            sampled[arm] = np.asarray([auroc(score[r], label[r]) for r in rows_per_draw])
        return points, sampled, len(names)
    index = _indices(len(first.keys), DRAWS, SEED)
    for arm, table in tables.items():
        if table.kind == "ratio":
            num, den = table.arrays["num"], table.arrays["den"]
            points[arm] = float(num.sum() / den.sum())
            sampled[arm] = num[index].sum(1) / den[index].sum(1)
        else:
            value = table.arrays["value"]
            points[arm] = float(value.mean())
            sampled[arm] = value[index].mean(1)
    return points, sampled, len(first.keys)


def interval(values: np.ndarray) -> list[float]:
    return [float(x) for x in np.nanquantile(values, [0.025, 0.975])]


def combine(
    points: dict[str, float], sampled: dict[str, np.ndarray], weights: dict[str, float]
) -> dict[str, Any]:
    """A weighted contrast of the arms' statistics, with its CI on the shared draws."""
    point = sum(weight * points[arm] for arm, weight in weights.items())
    draws = sum(weight * sampled[arm] for arm, weight in weights.items())
    low, high = interval(np.asarray(draws))
    return {
        "difference": float(point),
        "ci95": [low, high],
        "excludes_zero": bool(low > 0 or high < 0),
    }


def verdict(entry: dict[str, Any], sign: int, margin: float) -> str:
    """SMA-64's rule (experiments/2026-11-06-twopass-benchmarks/readout.py)."""
    gain = sign * entry["difference"]
    low, high = sorted(sign * bound for bound in entry["ci95"])
    if (low > 0 or high < 0) and abs(gain) >= margin:
        return "better" if gain > 0 else "worse"
    return "matches" if low >= -margin else "unresolved"


def gap_share(
    points: dict[str, float], sampled: dict[str, np.ndarray], arm: str
) -> dict[str, Any]:
    """The share of G = X-dist - N-dist that ``arm`` closes, on the shared draws."""
    numerator = points[arm] - points["n-dist"]
    denominator = points["x-dist"] - points["n-dist"]
    draws = (sampled[arm] - sampled["n-dist"]) / (sampled["x-dist"] - sampled["n-dist"])
    low, high = interval(np.asarray(draws))
    return {"share": float(numerator / denominator), "ci95": [low, high]}


def sources(results: Path) -> dict[str, dict[str, Any]]:
    """Every arm whose rows this readout reads: the scored depths, then the comparators."""
    arms: dict[str, dict[str, Any]] = {}
    for depth in DEPTHS:
        directory = results / f"k{depth}"
        if not directory.is_dir():
            continue
        arms[f"k{depth}"] = {
            "label": f"Arm L, K = {depth}",
            "coco": directory / "coco1000.json",
            "recap": directory / "recap256.jsonl",
        }
    tier = results / "tier-a"
    if tier.is_dir():
        arms["arm-l"] = {
            "label": "Arm L, trained depth",
            "coco": tier / "coco1000.json",
            "recap": tier / "recap256.jsonl",
            "pope": tier / "likelihood/pope.jsonl.gz",
            "sugarcrepe": tier / "likelihood/sugarcrepe.jsonl.gz",
            "imagenet": tier / "likelihood/imagenet100_zeroshot.jsonl",
        }
    return {**arms, **COMPARATORS}


def anchor(results: Path) -> dict[str, Any]:
    """K = 1 against the loop-less view of the same weights, image by image."""
    one, off = results / "k1/coco1000.json", results / "off/coco1000.json"
    if not (one.exists() or one.with_suffix(".json.gz").exists()):
        return {"state": "not scored"}
    if not (off.exists() or off.with_suffix(".json.gz").exists()):
        return {"state": "not scored"}
    a, b = coco1000_rows(existing(one)), coco1000_rows(existing(off))
    if not np.array_equal(a["keys"], b["keys"]):
        raise ValueError("the anchor's two runs scored different images")
    out: dict[str, Any] = {"state": "scored", "n_images": len(a["keys"])}
    for prefix in ("caption", "content"):
        if f"{prefix}_nll" in a and f"{prefix}_nll" in b:
            difference = a[f"{prefix}_nll"] - b[f"{prefix}_nll"]
            out[prefix] = {
                "max_abs_nll_sum_difference": float(np.abs(difference).max()),
                "tokens_equal": bool(
                    np.array_equal(a[f"{prefix}_tokens"], b[f"{prefix}_tokens"])
                ),
            }
    out["bit_identical"] = all(
        out[prefix]["max_abs_nll_sum_difference"] == 0.0 and out[prefix]["tokens_equal"]
        for prefix in ("caption", "content")
        if prefix in out
    )
    return out


def drop_criteria(results: dict[str, Any]) -> list[dict[str, Any]]:
    """The README's five pre-registered drop criteria, each fired or not.

    Written before the run, read after it: a criterion whose inputs are missing says so
    rather than passing by default, because an unscored criterion is not a satisfied one.
    """
    content = results["measurements"].get("COCO-1000 content-token NLL", {})
    contrasts = content.get("contrasts", {})
    curve = results["depth_curve"]
    out: list[dict[str, Any]] = []

    def entry(number: int, text: str, state: str, detail: str) -> None:
        out.append({"criterion": number, "test": text, "state": state, "detail": detail})

    beats_p = contrasts.get("arm-l - p")
    if beats_p is None:
        entry(1, "Arm L better than P on COCO content NLL", "not scored", "no tier-A rows")
    else:
        fired = not (beats_p["excludes_zero"] and beats_p["difference"] < 0)
        entry(
            1,
            "Arm L better than P on COCO content NLL",
            "fired" if fired else "passed",
            f"difference {beats_p['difference']:+.4f} nats, CI {beats_p['ci95']}",
        )
    k3, k4 = curve.get("k3"), curve.get("k4")
    if k3 is None or k4 is None:
        entry(2, "K = 4 within 0.05 nats of K = 3", "not scored", "K = 3 or K = 4 missing")
    else:
        degradation = k4["COCO-1000 content-token NLL"] - k3["COCO-1000 content-token NLL"]
        entry(
            2,
            "K = 4 within 0.05 nats of K = 3",
            "fired" if degradation > 0.05 else "passed",
            f"K = 4 is {degradation:+.4f} nats from K = 3",
        )
    k1_vs_p = content.get("contrasts", {}).get("k1 - p")
    if k1_vs_p is None:
        entry(3, "K = 1 within 0.012 nats of P", "not scored", "K = 1 or P rows missing")
    else:
        entry(
            3,
            "K = 1 within 0.012 nats of P",
            "fired" if abs(k1_vs_p["difference"]) > 0.012 else "passed",
            f"K = 1 - P is {k1_vs_p['difference']:+.4f} nats",
        )
    share = results["gap_share"].get("arm-l")
    gap = results["measurements"].get("COCO-1000 content-token shuffled gap", {})
    dependence = gap.get("points", {}).get("arm-l")
    if share is None or dependence is None:
        entry(4, "image dependence at least P's", "not scored", "no tier-A rows")
    else:
        entry(
            4,
            "image dependence at least P's",
            "fired" if dependence < P_IMAGE_DEPENDENCE else "passed",
            f"shuffled gap {dependence:.4f} against P's {P_IMAGE_DEPENDENCE:.4f}",
        )
    counted = [
        (name, measure["verdicts"].get("arm-l - p"))
        for name, _, _, _, _, in_set in MEASURES
        if in_set
        for measure in [results["measurements"].get(name, {"verdicts": {}})]
    ]
    missing = [name for name, state in counted if state is None]
    worse = [name for name, state in counted if state == "worse"]
    if missing:
        entry(5, "no counted deficit on the benchmark set", "not scored", f"missing {missing}")
    else:
        entry(
            5,
            "no counted deficit on the benchmark set",
            "fired" if worse else "passed",
            f"worse on {worse}" if worse else "no counted deficit",
        )
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", type=Path, default=HERE / "results")
    parser.add_argument(
        "--check",
        action="store_true",
        help="verify one contrast against eval_stats.compare on the same directories",
    )
    args = parser.parse_args()
    arms = sources(args.results)
    results: dict[str, Any] = {
        "arms": {name: {"label": arm["label"]} for name, arm in arms.items()},
        "measurements": {},
        "depth_curve": {},
        "gap_share": {},
        "anchor": anchor(args.results),
    }
    for name, source, field, sign, margin, in_set in MEASURES:
        tables = {
            arm: load(source, field, spec[source])
            for arm, spec in arms.items()
            if source in spec
        }
        if len(tables) < 2:
            continue
        points, sampled, n_items = draws_for(tables)
        contrasts: dict[str, Any] = {}
        verdicts: dict[str, str] = {}
        # Every scored condition against P, and the two internal controls against each other.
        pairs = [(arm, "p") for arm in tables if arm != "p" and not arm.startswith("k")]
        pairs += [(f"k{depth}", "p") for depth in DEPTHS if f"k{depth}" in tables]
        pairs += [(f"k{depth}", "k3") for depth in DEPTHS if f"k{depth}" in tables and depth != 3]
        pairs += [(f"k{depth}", "k1") for depth in DEPTHS if f"k{depth}" in tables and depth != 1]
        for b, a in pairs:
            if b not in tables or a not in tables:
                continue
            entry = combine(points, sampled, {b: 1.0, a: -1.0})
            contrasts[f"{b} - {a}"] = entry
            verdicts[f"{b} - {a}"] = verdict(entry, sign, margin)
        results["measurements"][name] = {
            "source": source,
            "field": field,
            "sign": sign,
            "margin": margin,
            "in_decision_set": in_set,
            "n_items": n_items,
            "points": {arm: points[arm] for arm in tables},
            "ci95": {arm: interval(sampled[arm]) for arm in tables},
            "contrasts": contrasts,
            "verdicts": verdicts,
            "files": {arm: rel(existing(arms[arm][source])) for arm in tables},
        }
        if {"n-dist", "x-dist"} <= tables.keys() and name == "COCO-1000 content-token NLL":
            results["gap_share"] = {
                arm: gap_share(points, sampled, arm)
                for arm in tables
                if arm not in {"n-dist", "x-dist"}
            }
        if name in CURVE:
            for depth in DEPTHS:
                arm = f"k{depth}"
                if arm in points:
                    results["depth_curve"].setdefault(arm, {})[name] = points[arm]
    results["dose_response_24_share"] = DOSE_RESPONSE_24
    results["drop_criteria"] = drop_criteria(results)
    if args.check:
        results["check_against_compare"] = check(results, args.results)
    write_json(HERE / "readout.json", results)
    (HERE / "readout.md").write_text(markdown(results), encoding="utf-8")
    print(f"wrote {rel(HERE / 'readout.json')} and {rel(HERE / 'readout.md')}")


def check(results: dict[str, Any], scored: Path) -> dict[str, float]:
    """K = 3 - K = 1 from this script against eval_stats.compare on the same directories.

    The two must agree exactly, because both draw the same bootstrap indices from the same
    items; a disagreement means this script's contrast is not the committed one.
    """
    paired = compare(scored / "k1", scored / "k3")
    where = {
        "COCO-1000 content-token NLL": ("coco1000", "content_token", "nll_correct"),
        "ReCap-256 NLL": ("recap256", "nll_image"),
    }
    out: dict[str, float] = {}
    for name, path in where.items():
        theirs: Any = paired
        for key in path:
            theirs = theirs[key]
        mine = results["measurements"][name]["contrasts"]["k3 - k1"]
        gaps = [abs(mine["difference"] - theirs["difference"])] + [
            abs(a - b) for a, b in zip(mine["ci95"], theirs["ci95"], strict=True)
        ]
        if max(gaps) > 1e-9:
            raise AssertionError(f"{name}: {mine} differs from eval_stats.compare {theirs}")
        out[name] = max(gaps)
    return out


def markdown(results: dict[str, Any]) -> str:
    """The tables the README's Results section quotes."""
    lines = ["# Arm L readout", ""]
    anchor_state = results["anchor"]
    lines += ["## Anchor", ""]
    if anchor_state.get("state") != "scored":
        lines += ["K = 1 and the loop-less view are not both scored yet.", ""]
    else:
        verdict_text = (
            "agree to the last bit"
            if anchor_state["bit_identical"]
            else "DISAGREE, so nothing below is believed"
        )
        lines += [
            f"K = 1 and the loop-less view of the same weights {verdict_text} "
            f"over {anchor_state['n_images']} images "
            f"(largest absolute caption-NLL difference "
            f"{anchor_state.get('caption', {}).get('max_abs_nll_sum_difference', float('nan')):.3g}).",
            "",
        ]
    lines += ["## Depth curve", "", "| K | COCO content NLL | ReCap-256 NLL |", "| - | - | - |"]
    for depth in DEPTHS:
        row = results["depth_curve"].get(f"k{depth}")
        if row is None:
            continue
        coco = row.get("COCO-1000 content-token NLL")
        recap = row.get("ReCap-256 NLL")
        lines.append(
            f"| {depth} | {'-' if coco is None else f'{coco:.4f}'} "
            f"| {'-' if recap is None else f'{recap:.4f}'} |"
        )
    lines += ["", "## Against P", "", "| Measurement | Arm L - P | CI95 | verdict |", "| - | - | - | - |"]
    for name, *_ in MEASURES:
        measure = results["measurements"].get(name)
        if measure is None:
            continue
        entry = measure["contrasts"].get("arm-l - p")
        if entry is None:
            continue
        low, high = entry["ci95"]
        lines.append(
            f"| {name} | {entry['difference']:+.4f} | [{low:+.4f}, {high:+.4f}] "
            f"| {measure['verdicts']['arm-l - p']} |"
        )
    lines += ["", "## Drop criteria", "", "| # | Test | State | Detail |", "| - | - | - | - |"]
    for item in results["drop_criteria"]:
        lines.append(
            f"| {item['criterion']} | {item['test']} | {item['state']} | {item['detail']} |"
        )
    fired = [item for item in results["drop_criteria"] if item["state"] == "fired"]
    unscored = [item for item in results["drop_criteria"] if item["state"] == "not scored"]
    lines += [""]
    if unscored:
        lines.append(f"{len(unscored)} criterion(s) are not scored yet, so the line is open.")
    elif fired:
        numbers = ", ".join(str(item["criterion"]) for item in fired)
        lines.append(f"Drop criterion {numbers} fired: the arm's prediction did not hold.")
    else:
        lines.append("No drop criterion fired: the arm's prediction held.")
    return "\n".join(lines) + "\n"


if __name__ == "__main__":
    main()
