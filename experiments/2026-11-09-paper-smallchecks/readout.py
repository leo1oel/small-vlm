"""Item 4's readout: SugarCrepe and POPE with and without the closing period.

Reads `<eval root>/<arm>/likelihood/{sugarcrepe,pope}.json[l]` written by
`likelihood_suite.py --tasks pope,sugarcrepe --period-free`, and writes `readout.json`
and `readout.md` to the output dir:

  - each arm's pooled SugarCrepe accuracy and POPE AUROCs (all splits pooled), with the
    period (the committed scores) and without it;
  - each arm minus X-dist, paired (eval_stats.compare: 10,000 draws over SugarCrepe
    pairs, 2,000 image-cluster draws for POPE), classified by SMA-64's rule with
    margin 0.01 (better / worse / matches / unresolved);
  - SugarCrepe accuracy split by whether a pair's two captions differ in having a
    closing period, and each arm minus X-dist on the pairs whose two captions both end
    in one, where dropping the period cannot favour either caption by itself;
  - an anchor: the with-period rows against the committed tier-A rows of the same
    checkpoint (SMA-64 on Tillicum; SMA-60's R-SEP on merlin).

  python experiments/2026-11-09-paper-smallchecks/readout.py <eval root> <output dir>
"""

import argparse
import gzip
import json
from pathlib import Path
from typing import Any

import numpy as np
from eval_stats import compare, mean_bootstrap, paired_mean_difference, read_jsonl, write_json

REPO = Path(__file__).resolve().parents[2]
MARGIN = 0.01
COMPARATOR = "x-dist-s42"
# arm dir, label, committed tier-A dir (repository-relative)
ARMS = (
    ("n-dist-s42", "N-dist", "experiments/2026-11-06-twopass-benchmarks/results/n-dist-s42"),
    (
        "n-selfdistill-s42-twopass",
        "S, two-pass",
        "experiments/2026-11-06-twopass-benchmarks/results/n-selfdistill-s42-twopass",
    ),
    (
        "n-selfdistill-own-s42-twopass",
        "S-own, two-pass",
        "experiments/2026-11-06-twopass-benchmarks/results/n-selfdistill-own-s42-twopass",
    ),
    (
        "n-reader-sep-s42",
        "R-SEP",
        "experiments/2026-11-03-reader-variants/results/n-reader-sep-s42",
    ),
    ("x-dist-s42", "X-dist", "experiments/2026-11-06-twopass-benchmarks/results/x-dist-s42"),
)
# readout name, compare() key, summary path (task, field), committed row field
MEASURES = (
    ("SugarCrepe accuracy (pooled)", "sugarcrepe", ("sugarcrepe", "accuracy")),
    (
        "SugarCrepe accuracy (pooled), no period",
        "sugarcrepe_no_period",
        ("sugarcrepe", "accuracy_no_period"),
    ),
    ("POPE AUROC, gray-referenced", "pope", ("pope", "auroc_llr")),
    (
        "POPE AUROC, gray-referenced, no period",
        "pope_llr_no_period",
        ("pope", "auroc_llr_no_period"),
    ),
    ("POPE AUROC, image only", "pope_logp_image", ("pope", "auroc_logp_image")),
    (
        "POPE AUROC, image only, no period",
        "pope_logp_image_no_period",
        ("pope", "auroc_logp_image_no_period"),
    ),
    ("POPE AUROC, text-referenced", "pope_llr_text", ("pope", "auroc_llr_text")),
    (
        "POPE AUROC, text-referenced, no period",
        "pope_llr_text_no_period",
        ("pope", "auroc_llr_text_no_period"),
    ),
)
ANCHOR_FIELDS = {
    "sugarcrepe": ("logp_positive", "logp_negative", "correct"),
    "pope": ("logp_image", "llr", "llr_text"),
}


def verdict(entry: dict[str, Any]) -> str:
    """SMA-64's rule for B - A, higher is better (experiments/2026-11-06-twopass-benchmarks/readout.py)."""
    gain = entry["difference"]
    low, high = entry["ci95"]
    if (low > 0 or high < 0) and abs(gain) >= MARGIN:
        return "better" if gain > 0 else "worse"
    return "matches" if low >= -MARGIN else "unresolved"


def load_json(path: Path) -> Any:
    for candidate in (path, path.with_name(path.name + ".gz")):
        if candidate.is_file():
            opener = gzip.open if candidate.suffix == ".gz" else open
            with opener(candidate, "rt") as handle:
                return json.load(handle)
    raise FileNotFoundError(path)


def rows(directory: Path, task: str) -> list[dict[str, Any]]:
    for name in (f"{task}.jsonl", f"{task}.jsonl.gz"):
        if (directory / name).is_file():
            return read_jsonl(directory / name)
    raise FileNotFoundError(directory / f"{task}.jsonl")


def anchor(new_dir: Path, committed_dir: Path) -> dict[str, Any]:
    """The with-period fields of the new rows against the committed rows, key by key."""
    out: dict[str, Any] = {"committed": str(committed_dir.relative_to(REPO))}
    for task, fields in ANCHOR_FIELDS.items():
        new = {r["key"]: r for r in rows(new_dir, task)}
        old = {r["key"]: r for r in rows(committed_dir, task)}
        keys = sorted(set(new) & set(old))
        entry: dict[str, Any] = {"n_new": len(new), "n_committed": len(old), "n_shared": len(keys)}
        for field in fields:
            diff = np.asarray([new[k][field] - old[k][field] for k in keys], dtype=np.float64)
            entry[field] = {
                "max_abs_difference": float(np.abs(diff).max()),
                "identical": int((diff == 0).sum()),
            }
        out[task] = entry
    return out


def period_kinds(manifest: dict[str, Any]) -> dict[str, str]:
    """Each SugarCrepe pair's key -> which of its two captions end in a period."""
    kind = {}
    for sample in manifest["samples"]:
        ends = (sample["positive"].endswith("."), sample["negative"].endswith("."))
        kind[sample["key"]] = {
            (True, True): "both end in a period",
            (False, False): "neither ends in a period",
            (False, True): "only the negative ends in a period",
            (True, False): "only the positive ends in a period",
        }[ends]
    return kind


def period_split(directory: Path, kind: dict[str, str]) -> dict[str, Any]:
    """Pooled SugarCrepe accuracy with and without the period, by whether the two captions
    of a pair differ in ending in a period."""
    out: dict[str, Any] = {}
    data = rows(directory, "sugarcrepe")
    for name in sorted(set(kind.values())):
        chosen = [r for r in data if kind[r["key"]] == name]
        out[name] = {
            "n": len(chosen),
            "accuracy": mean_bootstrap(np.asarray([r["correct"] for r in chosen])),
            "accuracy_no_period": mean_bootstrap(
                np.asarray([r["correct_no_period"] for r in chosen])
            ),
        }
    return out


SYMMETRIC = "both end in a period"


def symmetric_minus_x_dist(arm_dir: Path, x_dir: Path, kind: dict[str, str]) -> dict[str, Any]:
    """Arm minus X-dist in SugarCrepe accuracy (paired over pairs, 10,000 draws) on the
    pairs whose two captions both end in a period, with and without the period."""
    arm = {r["key"]: r for r in rows(arm_dir, "sugarcrepe") if kind[r["key"]] == SYMMETRIC}
    ref = {r["key"]: r for r in rows(x_dir, "sugarcrepe") if kind[r["key"]] == SYMMETRIC}
    keys = sorted(set(arm) & set(ref))
    out = {}
    for name, field in (("with period", "correct"), ("no period", "correct_no_period")):
        entry = paired_mean_difference(
            np.asarray([ref[k][field] for k in keys], dtype=np.float64),
            np.asarray([arm[k][field] for k in keys], dtype=np.float64),
        )
        out[name] = {**entry, "verdict": verdict(entry)}
    return out


def fmt(entry: dict[str, Any]) -> str:
    low, high = entry["ci95"]
    return f"{entry['difference']:+.4f} [{low:+.4f}, {high:+.4f}] {verdict(entry)}"


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("eval_root", type=Path)
    parser.add_argument("output_dir", type=Path)
    parser.add_argument(
        "--sugarcrepe-manifest",
        type=Path,
        default=Path("/gpfs/scrubbed/jiawei/benchmarks/sugarcrepe/manifest.json"),
    )
    args = parser.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    kind = period_kinds(json.loads(args.sugarcrepe_manifest.read_text()))
    result: dict[str, Any] = {"margin": MARGIN, "comparator": COMPARATOR, "arms": {}}
    lines = [
        "| Arm | " + " | ".join(m[0] for m in MEASURES) + " |",
        "| --- |" + " ---: |" * len(MEASURES),
    ]
    for arm, label, committed in ARMS:
        likelihood = args.eval_root / arm / "likelihood"
        summaries = {
            t: load_json(likelihood / f"{t}.json")["summary"] for t in ("sugarcrepe", "pope")
        }
        scores = {name: summaries[t]["all"][f]["value"] for name, _, (t, f) in MEASURES}
        entry: dict[str, Any] = {
            "label": label,
            "scores": scores,
            "mean_of_subsets": summaries["sugarcrepe"]["mean_of_subsets"],
            "mean_of_subsets_no_period": summaries["sugarcrepe"]["mean_of_subsets_no_period"],
            "period_split": period_split(likelihood, kind),
            "anchor": anchor(likelihood, REPO / committed / "likelihood"),
        }
        if arm != COMPARATOR:
            paired = compare(args.eval_root / COMPARATOR, args.eval_root / arm)
            entry["minus_x_dist"] = {
                name: {**paired[key], "verdict": verdict(paired[key])} for name, key, _ in MEASURES
            }
            entry["symmetric_minus_x_dist"] = symmetric_minus_x_dist(
                likelihood, args.eval_root / COMPARATOR / "likelihood", kind
            )
        result["arms"][arm] = entry
        lines.append(f"| {label} | " + " | ".join(f"{scores[m[0]]:.4f}" for m in MEASURES) + " |")
    lines += ["", f"Minus X-dist (paired 95% CI, margin {MARGIN}):", ""]
    lines += [
        "| Arm | " + " | ".join(m[0] for m in MEASURES) + " |",
        "| --- |" + " --- |" * len(MEASURES),
    ]
    for entry in result["arms"].values():
        if "minus_x_dist" in entry:
            lines.append(
                f"| {entry['label']} | "
                + " | ".join(fmt(entry["minus_x_dist"][m[0]]) for m in MEASURES)
                + " |"
            )
    lines += ["", "SugarCrepe pooled accuracy by period pattern (with -> without the period):", ""]
    for entry in result["arms"].values():
        parts = [
            f"{name} (n={v['n']}): {v['accuracy']['value']:.4f} -> {v['accuracy_no_period']['value']:.4f}"
            for name, v in entry["period_split"].items()
        ]
        lines.append(f"- {entry['label']}: " + "; ".join(parts))
    lines += [
        "",
        f"SugarCrepe accuracy minus X-dist on the pairs where {SYMMETRIC} (paired 95% CI, margin {MARGIN}):",
        "",
    ]
    for entry in result["arms"].values():
        if "symmetric_minus_x_dist" in entry:
            sym = entry["symmetric_minus_x_dist"]
            lines.append(
                f"- {entry['label']} (n={sym['with period']['n']}): with period {fmt(sym['with period'])}; "
                f"no period {fmt(sym['no period'])}"
            )
    lines += ["", "Anchor (with-period rows against the committed rows):", ""]
    for entry in result["arms"].values():
        a = entry["anchor"]
        parts = [
            f"{task} {a[task]['n_shared']}/{a[task]['n_committed']} shared, "
            + ", ".join(
                f"{f} max |d| {a[task][f]['max_abs_difference']:.2e} ({a[task][f]['identical']} identical)"
                for f in ANCHOR_FIELDS[task]
            )
            for task in ANCHOR_FIELDS
        ]
        lines.append(f"- {entry['label']} vs `{a['committed']}`: " + "; ".join(parts))
    write_json(args.output_dir / "readout.json", result)
    (args.output_dir / "readout.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
