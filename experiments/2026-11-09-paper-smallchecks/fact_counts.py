"""CAPEval checklist fact counts per arm, recomputed from committed judge verdicts.

For every `experiments/<exp>/results/<arm>/judge/pass-<k>/verdicts.jsonl[.gz]` named on
the command line (as `<exp>/<arm>`), sums the judge's per-image yes / no /
not-mentioned / total checklist items over the images it scored ("status": "ok"),
per pass and as the mean over passes, and stops when a pass's counts differ from its
own `metrics.json` summary (where the pass has one). Standard library only, no judge calls:

  python experiments/2026-11-09-paper-smallchecks/fact_counts.py --output <json> \
      2026-11-03-reader-variants/n-reader-sep-s42 ...
"""

import argparse
import gzip
import json
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]


def open_text(path: Path):
    return gzip.open(path, "rt") if path.suffix == ".gz" else path.open()


def first(directory: Path, name: str) -> Path | None:
    for candidate in (directory / name, directory / f"{name}.gz"):
        if candidate.is_file():
            return candidate
    return None


def pass_counts(directory: Path) -> dict:
    path = first(directory, "verdicts.jsonl")
    if path is None:
        raise FileNotFoundError(f"no verdicts.jsonl under {directory}")
    totals = {"images_ok": 0, "images_failed": 0, "yes": 0, "no": 0, "not_mentioned": 0, "total": 0}
    with open_text(path) as handle:
        for line in handle:
            row = json.loads(line)
            if row.get("status") != "ok":
                totals["images_failed"] += 1
                continue
            totals["images_ok"] += 1
            totals["yes"] += int(row["yes1"])
            totals["no"] += int(row["no1"])
            totals["not_mentioned"] += int(row["not_mentioned1"])
            totals["total"] += int(row["total1"])
    if totals["yes"] + totals["no"] + totals["not_mentioned"] != totals["total"]:
        raise ValueError(f"{path}: yes + no + not mentioned != total")
    mentioned = totals["yes"] + totals["no"]
    totals["C"] = 100 * mentioned / totals["total"]
    totals["P"] = 100 * totals["yes"] / mentioned
    totals["source"] = str(path.relative_to(REPO))
    metrics = first(directory, "metrics.json")
    if metrics is not None:
        with open_text(metrics) as handle:
            (model,) = json.load(handle)["models"].values()
        summary = model["summary"]
        totals["matches_metrics_json"] = all(
            int(summary[f"{k}1"]) == totals[k] for k in ("yes", "no", "not_mentioned", "total")
        )
        if not totals["matches_metrics_json"]:
            raise ValueError(f"{path}: counts differ from {metrics}")
    return totals


def arm_counts(exp_arm: str) -> dict:
    exp, arm = exp_arm.split("/", 1)
    judge = REPO / "experiments" / exp / "results" / arm / "judge"
    passes = sorted(judge.glob("pass-*"), key=lambda p: int(p.name.split("-", 1)[1]))
    per_pass = [pass_counts(p) for p in passes]
    if len({p["images_ok"] for p in per_pass}) != 1:
        raise ValueError(f"{exp_arm}: passes scored different image counts")
    keys = ("yes", "no", "not_mentioned", "total", "C", "P")
    mean = {k: sum(p[k] for p in per_pass) / len(per_pass) for k in keys}
    return {"experiment": exp, "arm": arm, "passes": per_pass, "mean_over_passes": mean}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("arms", nargs="+", help="<experiment id>/<arm>")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    result = {a: arm_counts(a) for a in args.arms}
    args.output.write_text(json.dumps(result, indent=2) + "\n")
    print("| arm | images | items/pass | yes | no | not mentioned | C | P |")
    print("| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |")
    for name, r in result.items():
        m, p0 = r["mean_over_passes"], r["passes"][0]
        print(
            f"| {name} | {p0['images_ok']} | {m['total']:.0f} | {m['yes']:.1f} | {m['no']:.1f} "
            f"| {m['not_mentioned']:.1f} | {m['C']:.2f} | {m['P']:.2f} |"
        )


if __name__ == "__main__":
    main()
