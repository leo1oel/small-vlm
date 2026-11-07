"""The pre-registered decision readout of 2026-11-07-twopass-reader (README, Decision rule).

Reads `devtools/eval_stats.py compare A B` outputs (paired B - A, `<b>-vs-<a>.json`, written
by compare.sh) and classifies every benchmark of every contrast, signed for the arm named
first in the README (B):

  better / worse   the paired 95% CI excludes zero and |difference| is at least the margin
  matches          neither, and the CI's unfavourable end stays within the margin
  unresolved       neither, and the CI reaches past the margin on the unfavourable side

The blank and gray gaps are diagnostic (no verdict). It then applies the outcome table to
the benchmark set B (CAPEval C and P, SugarCrepe, POPE image-only, ImageNet-100).

  python experiments/2026-11-07-twopass-reader/readout.py <comparisons dir> [--output f.json]
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

# name, path into compare()'s output, +1 when higher is better (-1 lower, 0 diagnostic),
# margin, and whether it is in the benchmark set B (README, Decision rule).
BENCHMARKS = (
    ("COCO-1000 caption-token NLL", ("coco1000", "caption_token", "nll_correct"), -1, 0.012, False),
    ("COCO-1000 content-token NLL", ("coco1000", "content_token", "nll_correct"), -1, 0.012, False),
    ("COCO-1000 shuffled gap", ("coco1000", "caption_token", "gap_shuffled"), +1, 0.012, False),
    ("COCO-1000 blank gap", ("coco1000", "caption_token", "gap_blank"), 0, 0.012, False),
    ("ReCap-256 NLL", ("recap256", "nll_image"), -1, 0.003, False),
    ("ReCap-256 shuffled gap", ("recap256", "gap_shuffled"), +1, 0.003, False),
    ("ReCap-256 gray gap", ("recap256", "gap_gray"), 0, 0.003, False),
    ("CAPEval C (pp)", ("capeval", "C"), +1, 2.0, True),
    ("CAPEval P (pp)", ("capeval", "P"), +1, 2.0, True),
    ("POPE AUROC, image only", ("pope_logp_image",), +1, 0.01, True),
    ("POPE AUROC, gray-referenced", ("pope",), +1, 0.01, False),
    ("POPE AUROC, text-referenced", ("pope_llr_text",), +1, 0.01, False),
    ("SugarCrepe accuracy (pooled)", ("sugarcrepe",), +1, 0.01, True),
    ("ImageNet-100 zero-shot top-1", ("imagenet100_zeroshot",), +1, 0.02, True),
)
P = "n-twopass-s42-twopass"
PR = "n-twopass-sep-s42-twopass"
# label: (B, A), the contrast B - A.
CONTRASTS = {
    "P+R - P": (PR, P),
    "P+R - X-dist": (PR, "x-dist-s42"),
    "P - X-dist": (P, "x-dist-s42"),
    "P - S-own two-pass": (P, "n-selfdistill-own-s42-twopass"),
    "P+R - R-SEP": (PR, "n-reader-sep-s42"),
    "P - N-dist": (P, "n-dist-s42"),
    "X-dist - N-dist": ("x-dist-s42", "n-dist-s42"),
}
# The last three are reported without an outcome: the second pass's effect per reader, and
# the native-to-tower reference difference.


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


def classify(directory: Path) -> dict[str, dict[str, Any]]:
    out: dict[str, dict[str, Any]] = {}
    for label, (b, a) in CONTRASTS.items():
        compared = json.loads((directory / f"{b}-vs-{a}.json").read_text())
        rows = {}
        for name, path, sign, margin, in_set in BENCHMARKS:
            entry = dig(compared, path)
            if entry is not None:
                rows[name] = {
                    **entry,
                    "margin": margin,
                    "in_benchmark_set": in_set,
                    "verdict": verdict(entry, sign, margin),
                }
        out[label] = rows
    return out


def benchmark_verdicts(rows: dict[str, Any]) -> list[str]:
    names = [name for name, *_, in_set in BENCHMARKS if in_set]
    missing = [name for name in names if name not in rows]
    if missing:
        raise ValueError(f"benchmark set incomplete: {missing}")
    return [rows[name]["verdict"] for name in names]


def outcomes(table: dict[str, dict[str, Any]]) -> list[str]:
    """The README's outcome table applied to the benchmark set B."""
    reader = benchmark_verdicts(table["P+R - P"])
    tower = benchmark_verdicts(table["P+R - X-dist"])
    objective = table["P - S-own two-pass"]
    objective_set = benchmark_verdicts(objective)
    coco = objective["COCO-1000 caption-token NLL"]["verdict"]
    found = []
    if "worse" in reader:
        found.append("P+R - P is worse on a benchmark of B: drop the reader")
    elif "better" in reader:
        found.append("P+R - P is better on a benchmark of B and worse on none: the reader counts")
    else:
        found.append("P+R - P is better on none of B: the reader does not count")
    if all(v in ("matches", "better") for v in tower):
        found.append("P+R - X-dist matches or is better on every benchmark of B")
    elif "better" in reader and "worse" not in reader:
        found.append("the reader counts but P+R trails X-dist on some benchmark of B")
    if coco == "better" and "worse" not in objective_set:
        found.append("P - S-own two-pass: the single-pass terms cost the two-pass path")
    elif coco == "worse" or "worse" in objective_set:
        found.append("P - S-own two-pass: the single-pass terms helped the two-pass path")
    else:
        found.append("P - S-own two-pass: no counting difference on COCO or the benchmarks")
    return found


def fmt(entry: dict[str, Any] | None) -> str:
    if entry is None:
        return "n/a"
    low, high = entry["ci95"]
    return f"{entry['difference']:+.4f} [{low:+.4f}, {high:+.4f}] {entry['verdict']}"


def markdown(table: dict[str, dict[str, Any]], found: list[str]) -> str:
    labels = list(CONTRASTS)
    lines = [
        "| Benchmark | " + " | ".join(labels) + " |",
        "| --- |" + " --- |" * len(labels),
    ]
    for name, *_ in BENCHMARKS:
        cells = [fmt(table[label].get(name)) for label in labels]
        lines.append(f"| {name} | " + " | ".join(cells) + " |")
    lines += ["", "Outcomes:", ""] + [f"- {line}" for line in found]
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("comparisons", type=Path)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    table = classify(args.comparisons)
    found = outcomes(table)
    if args.output:
        args.output.write_text(json.dumps({"contrasts": table, "outcomes": found}, indent=2) + "\n")
    print(markdown(table, found))


if __name__ == "__main__":
    main()
