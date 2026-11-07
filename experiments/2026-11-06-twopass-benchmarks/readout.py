"""The pre-registered decision readout of 2026-11-06-twopass-benchmarks (README, Decision rule).

Reads `devtools/eval_stats.py compare A B` outputs (paired B - A) and classifies every
benchmark for each two-pass arm against X-dist and against the arm's own single pass:

  better / worse   the paired 95% CI excludes zero and |difference| is at least the margin
  matches          neither, and the CI's unfavourable end stays within the margin
  unresolved       neither, and the CI reaches past the margin on the unfavourable side

The blank and gray gaps are diagnostic (sign 0): the gray image is not a neutral reference
for tower arms (docs/evaluation-harnesses.md), so a larger gap is not better; they get
their paired difference and no verdict.

It also reports the fraction of the N-dist to X-dist difference the two-pass arm closes,
(two-pass - N-dist) / (X-dist - N-dist), on benchmarks where X-dist vs N-dist counts.

With --eval-root and --committed it first checks the reproduction anchor: each
comparator's tier_a.json rerun here against its committed merlin tier_a.json, every
headline metric within ANCHOR_TOLERANCE (README, Fairness and anchors).

  python experiments/2026-11-06-twopass-benchmarks/readout.py <comparisons dir> \
      [--eval-root <eval root> --committed <committed dir>] [--output f.json]

<comparisons dir> holds <b>-vs-<a>.json for every pair below (README, Run).
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

# name, path into compare()'s output, +1 when higher is better (-1 lower, 0 diagnostic),
# margin (README, Decision rule).
BENCHMARKS = (
    ("COCO-1000 caption NLL", ("coco1000", "caption_token", "nll_correct"), -1, 0.012),
    ("COCO-1000 shuffled gap", ("coco1000", "caption_token", "gap_shuffled"), +1, 0.012),
    ("COCO-1000 blank gap", ("coco1000", "caption_token", "gap_blank"), 0, 0.012),
    ("ReCap-256 NLL", ("recap256", "nll_image"), -1, 0.003),
    ("ReCap-256 shuffled gap", ("recap256", "gap_shuffled"), +1, 0.003),
    ("ReCap-256 gray gap", ("recap256", "gap_gray"), 0, 0.003),
    ("CAPEval C (pp)", ("capeval", "C"), +1, 2.0),
    ("CAPEval P (pp)", ("capeval", "P"), +1, 2.0),
    ("POPE AUROC, gray-referenced", ("pope",), +1, 0.01),
    ("POPE AUROC, image only", ("pope_logp_image",), +1, 0.01),
    ("POPE AUROC, text-referenced", ("pope_llr_text",), +1, 0.01),
    ("SugarCrepe accuracy (pooled)", ("sugarcrepe",), +1, 0.01),
    ("ImageNet-100 zero-shot top-1", ("imagenet100_zeroshot",), +1, 0.02),
)
# Reproduction tolerance per headline metric prefix: scoring is deterministic, greedy
# 2,048-token captions are not across GPUs (README, Fairness and anchors).
ANCHOR_TOLERANCE = (("capeval.", 2.0), ("", 0.001))
COMPARATORS = ("n-dist-s42", "x-dist-s42", "n-selfdistill-s42", "n-selfdistill-own-s42")
TWO_PASS = ("n-selfdistill-s42-twopass", "n-selfdistill-own-s42-twopass")
SINGLE = {
    "n-selfdistill-s42-twopass": "n-selfdistill-s42",
    "n-selfdistill-own-s42-twopass": "n-selfdistill-own-s42",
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


def load(directory: Path, b: str, a: str) -> dict[str, Any]:
    return json.loads((directory / f"{b}-vs-{a}.json").read_text())


def readout(directory: Path) -> dict[str, Any]:
    gap = load(directory, "x-dist-s42", "n-dist-s42")
    out: dict[str, Any] = {}
    for arm in TWO_PASS:
        contrasts = {
            "vs_x_dist": load(directory, arm, "x-dist-s42"),
            "vs_single": load(directory, arm, SINGLE[arm]),
            "vs_n_dist": load(directory, arm, "n-dist-s42"),
        }
        if arm == "n-selfdistill-own-s42-twopass":
            contrasts["vs_shared_two_pass"] = load(directory, arm, "n-selfdistill-s42-twopass")
        rows = {}
        for name, path, sign, margin in BENCHMARKS:
            row: dict[str, Any] = {"margin": margin, "higher_is_better": sign > 0}
            for label, compared in contrasts.items():
                entry = dig(compared, path)
                if entry is not None:
                    row[label] = {**entry, "verdict": verdict(entry, sign, margin)}
            tower = dig(gap, path)
            native = row.get("vs_n_dist")
            if tower is not None and native is not None and sign != 0:
                row["x_dist_vs_n_dist"] = {**tower, "verdict": verdict(tower, sign, margin)}
                if row["x_dist_vs_n_dist"]["verdict"] in ("better", "worse"):
                    row["fraction_of_gap_closed"] = native["difference"] / tower["difference"]
            rows[name] = row
        out[arm] = rows
    return out


def anchors(eval_root: Path, committed: Path) -> dict[str, Any]:
    """Each comparator's headline metrics rerun here minus the committed ones."""
    from eval_stats import HEADLINE

    out: dict[str, Any] = {}
    for arm in COMPARATORS:
        mine = json.loads((eval_root / arm / "tier_a.json").read_text())
        theirs = json.loads((committed / arm / "tier_a.json").read_text())
        rows = {}
        for name, path in HEADLINE:
            a, b = dig(theirs, tuple(path)), dig(mine, tuple(path))
            if not isinstance(a, int | float) or not isinstance(b, int | float):
                continue
            tolerance = next(t for prefix, t in ANCHOR_TOLERANCE if name.startswith(prefix))
            rows[name] = {
                "committed": a,
                "rerun": b,
                "difference": b - a,
                "tolerance": tolerance,
                "passes": abs(b - a) <= tolerance,
            }
        out[arm] = rows
    return out


def fmt(entry: dict[str, Any] | None) -> str:
    if entry is None:
        return "n/a"
    low, high = entry["ci95"]
    return f"{entry['difference']:+.4f} [{low:+.4f}, {high:+.4f}] {entry['verdict']}"


def markdown(result: dict[str, Any]) -> str:
    lines = []
    anchor = result.get("anchors")
    if anchor:
        lines += [
            "### Reproduction anchor (rerun minus committed)",
            "",
            "| Comparator | Metric | Committed | Rerun | Difference | Passes |",
            "| --- | --- | ---: | ---: | ---: | --- |",
        ]
        for arm, rows in anchor.items():
            for name, row in rows.items():
                lines.append(
                    f"| {arm} | {name} | {row['committed']:.4f} | {row['rerun']:.4f} | "
                    f"{row['difference']:+.4f} | {'yes' if row['passes'] else 'NO'} |"
                )
        lines.append("")
    for arm, rows in result.items():
        if arm == "anchors":
            continue
        lines += [
            f"### {arm}",
            "",
            "| Benchmark | Two-pass - X-dist | Two-pass - single | Fraction of N-to-X closed |",
            "| --- | --- | --- | ---: |",
        ]
        for name, row in rows.items():
            fraction = row.get("fraction_of_gap_closed")
            lines.append(
                f"| {name} | {fmt(row.get('vs_x_dist'))} | {fmt(row.get('vs_single'))} | "
                + ("" if fraction is None else f"{fraction:.2f}")
                + " |"
            )
        lines.append("")
        if any("vs_shared_two_pass" in row for row in rows.values()):
            lines += [
                "S-own two-pass - S two-pass:",
                "",
                "| Benchmark | Difference |",
                "| --- | --- |",
            ]
            for name, row in rows.items():
                lines.append(f"| {name} | {fmt(row.get('vs_shared_two_pass'))} |")
            lines.append("")
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("comparisons", type=Path)
    parser.add_argument("--eval-root", type=Path)
    parser.add_argument("--committed", type=Path)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    result: dict[str, Any] = {}
    if args.eval_root and args.committed:
        result["anchors"] = anchors(args.eval_root, args.committed)
    result.update(readout(args.comparisons))
    if args.output:
        args.output.write_text(json.dumps(result, indent=2) + "\n")
    print(markdown(result))


if __name__ == "__main__":
    main()
