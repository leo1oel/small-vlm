"""The pre-registered decision readout of 2026-11-07-thesis-controls (README, Decision rules).

Reads the outputs compare.sh writes: `devtools/eval_stats.py compare A B` (paired B - A,
`<b>-vs-<a>.json`) and `eval_stats.py interaction A B C D` ((D - C) - (B - A),
`interaction-<name>.json`). Every benchmark of every contrast is classified, signed for
the arm named first (B, or the interaction's D):

  better / worse     the paired 95% CI excludes zero and |difference| is at least the margin
  matches            neither, and the CI's unfavourable end stays within the margin
  unresolved         neither, and the CI reaches past the margin on the unfavourable side

and every interaction, with the same margins:

  super-additive / sub-additive   the CI excludes zero and |interaction| is at least the
                                  margin, positive (favourable) or negative
  additive                        the whole CI lies within plus or minus the margin
  unresolved                      neither

The outcome tables are then applied to the benchmark set B: COCO-1000 content-token NLL,
the period-free ImageNet-100 top-1 (the committed top-1 only in a contrast with a
directory whose rows lack the period-free field, each such contrast named in the output),
CAPEval C and P, SugarCrepe pooled accuracy and POPE AUROC image-only.

  python experiments/2026-11-07-thesis-controls/readout.py <comparisons dir> [--output f.json]
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

# name, path into compare()'s output, +1 when higher is better (-1 lower, 0 diagnostic),
# margin, and whether it is in the benchmark set B (README, Decision rules).
BENCHMARKS = (
    ("COCO-1000 content-token NLL", ("coco1000", "content_token", "nll_correct"), -1, 0.012, True),
    ("COCO-1000 caption-token NLL", ("coco1000", "caption_token", "nll_correct"), -1, 0.012, False),
    (
        "COCO-1000 shuffled gap (content)",
        ("coco1000", "content_token", "gap_shuffled"),
        +1,
        0.012,
        False,
    ),
    (
        "COCO-1000 shuffled gap (caption)",
        ("coco1000", "caption_token", "gap_shuffled"),
        +1,
        0.012,
        False,
    ),
    ("COCO-1000 blank gap (caption)", ("coco1000", "caption_token", "gap_blank"), 0, 0.012, False),
    ("ReCap-256 NLL", ("recap256", "nll_image"), -1, 0.003, False),
    ("ReCap-256 shuffled gap", ("recap256", "gap_shuffled"), +1, 0.003, False),
    ("CAPEval C (pp)", ("capeval", "C"), +1, 2.0, True),
    ("CAPEval P (pp)", ("capeval", "P"), +1, 2.0, True),
    ("POPE AUROC, image only", ("pope_logp_image",), +1, 0.01, True),
    ("POPE AUROC, gray-referenced", ("pope",), +1, 0.01, False),
    ("POPE AUROC, text-referenced", ("pope_llr_text",), +1, 0.01, False),
    ("SugarCrepe accuracy (pooled)", ("sugarcrepe",), +1, 0.01, True),
    ("ImageNet-100 top-1, period-free", ("imagenet100_zeroshot_no_period",), +1, 0.02, True),
    ("ImageNet-100 top-1, committed", ("imagenet100_zeroshot",), +1, 0.02, False),
)
PERIOD_FREE = "ImageNet-100 top-1, period-free"
COMMITTED_IMAGENET = "ImageNet-100 top-1, committed"
CONTENT = "COCO-1000 content-token NLL"

# The evaluation directory of every arm-path (compare.sh links SMA-65's into the root).
PSEP = "n-twopass-rsep-s42-twopass"
RJOINT = "n-reader-joint-s42"
PNONE = "n-none-twopass-s42-twopass"
P = "n-twopass-s42-twopass"
PR = "n-twopass-sep-s42-twopass"
NDIST, XDIST, RSEP, RCE = "n-dist-s42", "x-dist-s42", "n-reader-sep-s42", "n-reader-s42"
NNONE, XNONE = "n-none-s42", "x-none-s42"
# label: (B, A), the paired contrast B - A.
CONTRASTS = {
    # The {one pass, two passes} x {shared, separate softmax} factorial.
    "P+SEP - P": (PSEP, P),
    "R-SEP - N-dist": (RSEP, NDIST),
    "P+SEP - X-dist": (PSEP, XDIST),
    "P+SEP - P+R": (PSEP, PR),
    "P - N-dist": (P, NDIST),
    "P+SEP - R-SEP": (PSEP, RSEP),
    # Normalization against the output map.
    "R-SEP - R-JOINT": (RSEP, RJOINT),
    "R-JOINT - N-dist": (RJOINT, NDIST),
    "R-JOINT - R-CE": (RJOINT, RCE),
    # The visual prior.
    "P - P-none": (P, PNONE),
    "P-none - N-none": (PNONE, NNONE),
    "P-none - X-none": (PNONE, XNONE),
    "X-dist - X-none": (XDIST, XNONE),
}
# name: (A, B, C, D) for (D - C) - (B - A), and what a positive (favourable) value says.
INTERACTIONS = {
    # Does the separate softmax do in two passes what it does in one?
    "separate softmax x two passes": (NDIST, RSEP, P, PSEP),
    # Does the second pass's gain depend on the visual prior?
    "two passes x visual prior": (NNONE, PNONE, NDIST, P),
    # Does the native two-pass model use the prior as the tower does?
    "visual prior x native two-pass vs tower": (XNONE, XDIST, PNONE, P),
}


def dig(value: Any, path: tuple[str, ...]) -> Any:
    for key in path:
        if not isinstance(value, dict) or key not in value:
            return None
        value = value[key]
    return value


def verdict(entry: dict[str, Any], sign: int, margin: float) -> str:
    """Classify B - A for the arm B, with `sign` +1 when higher is better."""
    if sign == 0:
        return "diagnostic"
    gain = sign * entry["difference"]
    low, high = sorted(sign * bound for bound in entry["ci95"])
    if (low > 0 or high < 0) and abs(gain) >= margin:
        return "better" if gain > 0 else "worse"
    return "matches" if low >= -margin else "unresolved"


def additivity(entry: dict[str, Any], sign: int, margin: float) -> str:
    """Classify an interaction, with `sign` +1 when higher is better."""
    if sign == 0:
        return "diagnostic"
    gain = sign * entry["difference"]
    low, high = sorted(sign * bound for bound in entry["ci95"])
    if (low > 0 or high < 0) and abs(gain) >= margin:
        return "super-additive" if gain > 0 else "sub-additive"
    return "additive" if -margin <= low and high <= margin else "unresolved"


def _rows(compared: dict[str, Any], classify: Any) -> dict[str, Any]:
    rows = {}
    for name, path, sign, margin, in_set in BENCHMARKS:
        entry = dig(compared, path)
        if entry is not None:
            rows[name] = {
                **entry,
                "margin": margin,
                "in_benchmark_set": in_set,
                "verdict": classify(entry, sign, margin),
            }
    return rows


def classify(directory: Path) -> tuple[dict[str, Any], dict[str, Any]]:
    contrasts = {
        label: _rows(json.loads((directory / f"{b}-vs-{a}.json").read_text()), verdict)
        for label, (b, a) in CONTRASTS.items()
    }
    interactions = {
        name: _rows(
            json.loads((directory / f"interaction-{name.replace(' ', '-')}.json").read_text()),
            additivity,
        )
        for name in INTERACTIONS
    }
    return contrasts, interactions


def benchmark_set(rows: dict[str, Any]) -> dict[str, str]:
    """The verdicts on B, the committed ImageNet-100 top-1 standing in for the
    period-free one where a directory of the contrast has no period-free rows."""
    names = [name for name, *_, in_set in BENCHMARKS if in_set]
    if PERIOD_FREE not in rows and COMMITTED_IMAGENET in rows:
        names[names.index(PERIOD_FREE)] = COMMITTED_IMAGENET
    missing = [name for name in names if name not in rows]
    if missing:
        raise ValueError(f"benchmark set incomplete: {missing}")
    return {name: rows[name]["verdict"] for name in names}


def outcomes(contrasts: dict[str, Any], interactions: dict[str, Any]) -> list[str]:
    """The README's three outcome tables applied to the benchmark set B."""
    found = []
    stand_ins = [label for label, rows in contrasts.items() if PERIOD_FREE not in rows]
    if stand_ins:
        found.append(
            "No period-free ImageNet-100 rows in every directory of "
            + ", ".join(stand_ins)
            + ": the committed top-1 stands in there"
        )
    # 1. The factorial.
    sep = benchmark_set(contrasts["P+SEP - P"]).values()
    if "worse" in sep:
        found.append(
            "P+SEP - P is worse on a benchmark of B: in two passes the separate softmax hurts"
        )
    elif "better" in sep:
        found.append(
            "P+SEP - P is better on a benchmark of B and worse on none: the separate softmax adds to two passes"
        )
    else:
        found.append(
            "P+SEP - P is better on none of B: two passes already supply what the separate softmax adds"
        )
    mix = interactions["separate softmax x two passes"]
    one_pass = benchmark_set(contrasts["R-SEP - N-dist"])
    counted = [name for name, v in one_pass.items() if v == "better"]
    shapes = {name: mix[name]["verdict"] for name in counted if name in mix}
    if counted and all(v == "additive" for v in shapes.values()):
        found.append("Additive: where R-SEP counts in one pass, it adds the same in two passes")
    elif any(v == "sub-additive" for v in shapes.values()):
        found.append(
            "Sub-additive on "
            + ", ".join(n for n, v in shapes.items() if v == "sub-additive")
            + ": the second pass supplies part of what the separate softmax supplies"
        )
    elif any(v == "super-additive" for v in shapes.values()):
        found.append(
            "Super-additive on "
            + ", ".join(n for n, v in shapes.items() if v == "super-additive")
            + ": the separate softmax does more in two passes than in one"
        )
    else:
        found.append("The interaction is unresolved where R-SEP counts in one pass")
    tower = benchmark_set(contrasts["P+SEP - X-dist"]).values()
    if all(v in ("matches", "better") for v in tower):
        found.append("P+SEP - X-dist matches or is better on every benchmark of B")
    else:
        found.append("P+SEP trails or is unresolved against X-dist on some benchmark of B")
    # 2. Normalization against the output map.
    norm = benchmark_set(contrasts["R-SEP - R-JOINT"])
    output_map = benchmark_set(contrasts["R-JOINT - N-dist"])
    norm_counts = "better" in norm.values() and "worse" not in norm.values()
    map_counts = "better" in output_map.values() and "worse" not in output_map.values()
    if "worse" in output_map.values():
        found.append(
            "R-JOINT - N-dist is worse on a benchmark of B: the fresh output map costs without R-SEP's normalization"
        )
    if norm_counts and map_counts:
        found.append(
            "Both count: the separate normalization and the new output map each carry part of R-SEP's gain"
        )
    elif norm_counts:
        found.append(
            "Normalization: R-SEP - R-JOINT counts and R-JOINT - N-dist does not; the gain is removing the competition"
        )
    elif map_counts:
        found.append(
            "Output map: R-JOINT - N-dist counts and R-SEP - R-JOINT does not; the gain is the image read's own output map"
        )
    elif "worse" in norm.values():
        found.append(
            "R-SEP - R-JOINT is worse on a benchmark of B: the joint mass reads better than separate normalization"
        )
    else:
        found.append("Neither R-SEP - R-JOINT nor R-JOINT - N-dist counts on B")
    # 3. The visual prior.
    no_prior = benchmark_set(contrasts["P-none - N-none"])
    with_prior = benchmark_set(contrasts["P - N-dist"])
    if "better" in no_prior.values() and "worse" not in no_prior.values():
        found.append("P-none - N-none counts: the second pass helps without a visual prior too")
    elif "better" in with_prior.values():
        found.append(
            "Serial composition needs the prior: P - N-dist counts and P-none - N-none does not"
        )
    else:
        found.append("Neither P - N-dist nor P-none - N-none counts on B")
    prior = interactions["two passes x visual prior"].get(CONTENT, {}).get("verdict")
    found.append(f"Two passes x visual prior on content-token NLL: {prior}")
    tower_none = benchmark_set(contrasts["P-none - X-none"]).values()
    if all(v in ("matches", "better") for v in tower_none):
        found.append(
            "P-none - X-none matches or is better on every benchmark of B: the native counterpart of X-none"
        )
    else:
        found.append("P-none trails or is unresolved against X-none on some benchmark of B")
    return found


def fmt(entry: dict[str, Any] | None) -> str:
    if entry is None:
        return "n/a"
    low, high = entry["ci95"]
    return f"{entry['difference']:+.4f} [{low:+.4f}, {high:+.4f}] {entry['verdict']}"


def markdown(contrasts: dict[str, Any], interactions: dict[str, Any], found: list[str]) -> str:
    lines = []
    for title, table in (("Contrasts", contrasts), ("Interactions", interactions)):
        labels = list(table)
        lines += [
            f"### {title}",
            "",
            "| Benchmark | " + " | ".join(labels) + " |",
            "| --- |" + " --- |" * len(labels),
        ]
        for name, *_ in BENCHMARKS:
            cells = [fmt(table[label].get(name)) for label in labels]
            lines.append(f"| {name} | " + " | ".join(cells) + " |")
        lines.append("")
    lines += ["Outcomes:", ""] + [f"- {line}" for line in found]
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("comparisons", type=Path)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    contrasts, interactions = classify(args.comparisons)
    found = outcomes(contrasts, interactions)
    if args.output:
        args.output.write_text(
            json.dumps(
                {"contrasts": contrasts, "interactions": interactions, "outcomes": found},
                indent=2,
            )
            + "\n"
        )
    print(markdown(contrasts, interactions, found))


if __name__ == "__main__":
    main()
