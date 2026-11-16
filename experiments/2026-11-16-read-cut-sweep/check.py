#!/usr/bin/env python3
"""Assert E1's preflight: the cut is real, lands where it should, and changes nothing off.

Reads one arm's preflight outputs (experiments/2026-11-16-read-cut-sweep/preflight.sh)
and checks, per arm:

  identity    the committed run, --read-cut prefix:0 and --read-cut suffix:28 agree to
              the last bit on every COCO row, so arming the cut (which forces the
              xmodal attention path) is not itself a change; likewise prefix:28 and
              suffix:0, the two spellings of the full cut
  effect      prefix:14 moves at least one row, so the cut is not silently ignored
  invariance  under the full cut the correct and shuffled images give nearly the same
              content-token NLL: what survives is the first caption target, which the
              last image row predicts and this cut deliberately does not touch
  placement   the recorded pass is "reading" for the two-pass arm and "single" for the
              single-pass arms
  anchor      the committed run reproduces the committed rows of the readouts that
              already scored these checkpoints, image for image

Usage: check.py <preflight out dir> <arm> <repo root> [--json <path>]
"""

from __future__ import annotations

import argparse
import gzip
import json
import sys
from pathlib import Path
from typing import Any

COCO_FIELDS = (
    "correct_nll_sum",
    "correct_content_nll_sum",
    "correct_eos_nll",
    "correct_last_nll",
    "shuffled_nll_sum",
    "shuffled_content_nll_sum",
    "blank_nll_sum",
    "blank_content_nll_sum",
)
SC_FIELDS = (
    "logp_positive",
    "logp_negative",
    "correct",
    "logp_positive_no_period",
    "logp_negative_no_period",
    "correct_no_period",
)
# The committed rows these checkpoints already have, for the anchor.
ANCHOR = {
    "n-dist": ("2026-11-10-sma65-tillicum-readout", "n-dist-s42", "2026-11-09-paper-smallchecks"),
    "x-dist": ("2026-11-10-sma65-tillicum-readout", "x-dist-s42", "2026-11-09-paper-smallchecks"),
    "p": (
        "2026-11-10-sma65-tillicum-readout",
        "n-twopass-s42-twopass",
        "2026-11-10-sma65-tillicum-readout",
    ),
}


def load_json(path: Path) -> Any:
    if path.suffix == ".gz":
        with gzip.open(path, "rt") as handle:
            return json.load(handle)
    return json.loads(path.read_text())


def load_jsonl(path: Path) -> list[dict[str, Any]]:
    opener = gzip.open(path, "rt") if path.suffix == ".gz" else path.open()
    with opener as handle:
        return [json.loads(line) for line in handle if line.strip()]


def accuracy(rows: dict[str, dict[str, Any]]) -> float:
    """Period-free pooled SugarCrepe accuracy over the rows given."""
    values = [float(row["correct_no_period"]) for row in rows.values()]
    return sum(values) / len(values)


def coco_rows(path: Path) -> dict[str, dict[str, Any]]:
    return {row["key"]: row for row in load_json(path)["rows"]}


def compare(
    left: dict[str, dict[str, Any]],
    right: dict[str, dict[str, Any]],
    fields: tuple[str, ...],
    label: str,
) -> dict[str, Any]:
    """Largest absolute per-row difference over the shared keys."""
    shared = sorted(set(left) & set(right))
    if not shared:
        raise SystemExit(f"{label}: no shared keys between the two files")
    worst, where = 0.0, ""
    for key in shared:
        for field in fields:
            if field not in left[key] or field not in right[key]:
                continue
            gap = abs(float(left[key][field]) - float(right[key][field]))
            if gap > worst:
                worst, where = gap, f"{key}.{field}"
    return {"label": label, "n": len(shared), "max_abs_difference": worst, "at": where}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    parser.add_argument("arm", choices=sorted(ANCHOR))
    parser.add_argument("repo", type=Path)
    parser.add_argument("--json", type=Path)
    args = parser.parse_args()
    out = args.out / args.arm
    report: dict[str, Any] = {"arm": args.arm, "checks": [], "failures": []}

    def record(check: dict[str, Any], ok: bool, why: str) -> None:
        check = {**check, "ok": ok, "requirement": why}
        report["checks"].append(check)
        if not ok:
            report["failures"].append(check)

    coco = {name: coco_rows(out / f"coco-{name}.json") for name in
            ("committed", "prefix0", "suffix28", "prefix28", "suffix0", "prefix14", "suffix14")}

    for left, right in (("committed", "prefix0"), ("prefix0", "suffix28"), ("prefix28", "suffix0")):
        result = compare(coco[left], coco[right], COCO_FIELDS, f"coco {left} == {right}")
        record(result, result["max_abs_difference"] == 0.0, "bit-identical")

    for name in ("prefix14", "suffix14", "prefix28"):
        result = compare(coco["committed"], coco[name], COCO_FIELDS, f"coco committed vs {name}")
        record(result, result["max_abs_difference"] > 0.0, "the cut must move the scores")

    # Full-cut invariance: the correct and the shuffled image must now score the same,
    # bar the first caption target, which the last image row predicts.
    def image_gap(rows: dict[str, dict[str, Any]]) -> float:
        values = [
            abs(r["correct_content_nll_sum"] - r["shuffled_content_nll_sum"]) / r["content_tokens"]
            for r in rows.values()
        ]
        return sum(values) / len(values)

    intact, full = image_gap(coco["committed"]), image_gap(coco["prefix28"])
    record(
        {
            "label": "full cut removes the image",
            "mean_abs_correct_minus_shuffled_per_token_intact": intact,
            "mean_abs_correct_minus_shuffled_per_token_full_cut": full,
            "ratio": full / intact if intact else float("nan"),
        },
        full < 0.2 * intact,
        "the full cut must leave under a fifth of the intact image dependence",
    )

    info = load_json(out / "coco-prefix14.json")["model_info"]["read_cut"]
    record(
        {"label": "cut placement", "read_cut": info},
        info["pass"] == ("reading" if args.arm == "p" else "single")
        and info["cut_layers"] == list(range(14)),
        "the cut lands on the reading pass for P and the single pass otherwise",
    )

    sc = {
        name: {row["key"]: row for row in load_jsonl(out / f"sc-{name}" / "sugarcrepe.jsonl")}
        for name in ("committed", "prefix0", "prefix28", "prefix14")
    }
    # SugarCrepe scores texts in batches and does not repeat bit for bit: on N-dist and
    # P two identical runs move a caption's summed log-likelihood by about 1e-5 nats, but
    # on X-dist by up to 0.39 (measured, two no-cut runs of the same command), so the
    # identity that matters is the one the readout uses -- the pooled accuracy.
    result = compare(sc["committed"], sc["prefix0"], SC_FIELDS, "sugarcrepe committed == prefix0")
    result["pooled_accuracy_committed"] = accuracy(sc["committed"])
    result["pooled_accuracy_prefix0"] = accuracy(sc["prefix0"])
    record(
        result,
        result["pooled_accuracy_committed"] == result["pooled_accuracy_prefix0"],
        "the same period-free pooled accuracy",
    )
    for name in ("prefix14", "prefix28"):
        result = compare(sc["committed"], sc[name], SC_FIELDS, f"sugarcrepe committed vs {name}")
        record(result, result["max_abs_difference"] > 0.0, "the cut must move the scores")

    # Anchor against the rows these checkpoints already have in the repo.
    coco_dir, arm_dir, sc_experiment = ANCHOR[args.arm]
    committed_coco = args.repo / "experiments" / coco_dir / "results" / arm_dir / "coco1000.json.gz"
    if committed_coco.exists():
        result = compare(
            coco["committed"], coco_rows(committed_coco), COCO_FIELDS, "coco anchor"
        )
        record(result, result["max_abs_difference"] == 0.0, "reproduces the committed rows")
    else:
        record({"label": "coco anchor", "missing": str(committed_coco)}, False, "file must exist")

    committed_sc = (
        args.repo / "experiments" / sc_experiment / "results" / arm_dir / "likelihood"
        / "sugarcrepe.jsonl.gz"
    )
    if committed_sc.exists():
        rows = {row["key"]: row for row in load_jsonl(committed_sc)}
        rows = {key: rows[key] for key in rows if key in sc["committed"]}
        result = compare(sc["committed"], rows, SC_FIELDS, "sugarcrepe anchor")
        result["pooled_accuracy_here"] = accuracy(sc["committed"])
        result["pooled_accuracy_committed"] = accuracy(rows)
        record(
            result,
            abs(result["pooled_accuracy_here"] - result["pooled_accuracy_committed"]) <= 1 / 63,
            "the committed rows agree on all but at most one of the sampled pairs",
        )
    else:
        record({"label": "sugarcrepe anchor", "missing": str(committed_sc)}, False, "file must exist")

    text = json.dumps(report, indent=2)
    if args.json:
        args.json.parent.mkdir(parents=True, exist_ok=True)
        args.json.write_text(text + "\n")
    print(text)
    if report["failures"]:
        print(f"\n{len(report['failures'])} CHECK(S) FAILED", file=sys.stderr)
        raise SystemExit(1)
    print(f"\nall {len(report['checks'])} checks passed for {args.arm}")


if __name__ == "__main__":
    main()
