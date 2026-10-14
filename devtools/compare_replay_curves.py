"""Compare a 300-step replay of the fp32 control with Tillicum's recorded runs.

`devtools/replay_validation.slurm` replays the first 300 optimizer steps of the
precision-control control arm (fp32 master weights, default throughput levers). This
script reads the per-step `loss`, `grad_norm` and `num_input_tokens_seen` it logged and
compares them with the Tillicum runs recorded in `replay_reference/control-fp32-300.json`
for the same slice shape, with the metrics of docs/training-throughput.md#validation:

  mean abs rel loss diff      mean over steps 2-300 of |a - b| / a
  max step diff               the largest of those per-step differences
  50-step MA diff at 300      |MA50(b) - MA50(a)| / MA50(a) over steps 251-300
  grad-norm diff after 50     mean over steps 51-300 of |a - b| / a for grad_norm

The band is the largest value of each metric among the shape's band runs (Tillicum runs
of the same commit, data and seed that differ only by run-to-run nondeterminism). A
replay passes when it consumed the identical token stream as the reference run (the same
`num_input_tokens_seen` at every step), has no non-finite loss or grad norm, and every
metric against the reference run is inside the band.

  uv run --no-sync python devtools/compare_replay_curves.py <train.log> --shape 4xgpu-ga2

`record` adds a run to the reference file (how Tillicum's curves were recorded):

  uv run --no-sync python devtools/compare_replay_curves.py record <train.log> \\
    --shape 4xgpu-ga2 --name V1-354164 --note "default levers, Tillicum H200, afcc263"
"""

from __future__ import annotations

import argparse
import ast
import itertools
import json
import math
import re
import statistics
import sys
from pathlib import Path
from typing import Any

REFERENCE = Path(__file__).resolve().parent / "replay_reference" / "control-fp32-300.json"
STEPS = 300
METRICS = (
    "loss_mean_abs_rel_diff",
    "loss_max_rel_diff",
    "ma50_rel_diff_at_end",
    "grad_norm_mean_abs_rel_diff_after_50",
)
# The trainer logs one dict per optimizer step (logging_steps=1).
_RECORD = re.compile(r"\{'loss'.*?\}")


def read_curve(path: Path) -> dict[str, list[float]]:
    """Per-step loss, grad norm and tokens seen from a training log or trainer_state.json."""
    if path.name.endswith(".json"):
        history = json.loads(path.read_text())["log_history"]
        rows = [row for row in history if "loss" in row and "grad_norm" in row]
    else:
        rows = []
        for match in _RECORD.finditer(path.read_text(errors="replace")):
            try:
                rows.append(ast.literal_eval(match.group(0)))
            except (ValueError, SyntaxError):
                continue
    return {
        "loss": [float(row["loss"]) for row in rows],
        "grad_norm": [float(row["grad_norm"]) for row in rows],
        "num_input_tokens_seen": [int(float(row["num_input_tokens_seen"])) for row in rows],
    }


def compare(reference: dict[str, list[Any]], other: dict[str, list[Any]]) -> dict[str, Any]:
    """The validation-table metrics of `other` against `reference` over their common steps."""
    steps = min(len(reference["loss"]), len(other["loss"]))
    ref_loss, loss = reference["loss"][:steps], other["loss"][:steps]
    rel = [abs(b - a) / abs(a) for a, b in zip(ref_loss, loss, strict=True)]
    ref_grad, grad = reference["grad_norm"][:steps], other["grad_norm"][:steps]
    grad_rel = [abs(b - a) / abs(a) for a, b in zip(ref_grad[50:], grad[50:], strict=True)]
    ma_ref, ma = statistics.mean(ref_loss[-50:]), statistics.mean(loss[-50:])
    return {
        "steps": steps,
        "same_token_stream": reference["num_input_tokens_seen"][:steps]
        == other["num_input_tokens_seen"][:steps],
        "step1_loss": [ref_loss[0], loss[0]],
        "nonfinite": sum(not math.isfinite(v) for v in [*loss, *grad]),
        "loss_mean_abs_rel_diff": statistics.mean(rel[1:]),
        "loss_max_rel_diff": max(rel[1:]),
        "loss_max_rel_diff_step": rel.index(max(rel[1:])) + 1,
        "ma50_rel_diff_at_end": abs(ma - ma_ref) / ma_ref,
        "grad_norm_mean_abs_rel_diff_after_50": statistics.mean(grad_rel),
    }


def band(runs: dict[str, dict[str, Any]], names: list[str]) -> dict[str, float]:
    """Per metric, the largest difference between any two band runs, either way round
    (the relative differences divide by the first run)."""
    pairs = [compare(runs[a], runs[b]) for a, b in itertools.permutations(names, 2)]
    if not pairs:
        raise ValueError("a band needs at least two runs")
    return {metric: max(pair[metric] for pair in pairs) for metric in METRICS}


def verdict(
    shape: dict[str, Any], replay: dict[str, list[Any]], shapes: dict[str, Any] | None = None
) -> dict[str, Any]:
    """`shape["band_from"]` names another shape whose band applies, for a shape whose own
    runs are bitwise identical and so measure no run-to-run spread."""
    runs = shape["runs"]
    source = (shapes or {}).get(shape.get("band_from", ""), shape)
    limits = band(source["runs"], source["band"])
    result = compare(runs[shape["reference"]], replay)
    failures = []
    if result["steps"] < STEPS:
        failures.append(f"only {result['steps']} of {STEPS} steps logged")
    if not result["same_token_stream"]:
        failures.append("token stream differs from the reference (data, order or batching)")
    if result["nonfinite"]:
        failures.append(f"{result['nonfinite']} non-finite loss or grad-norm values")
    failures += [
        f"{metric} {result[metric]:.4%} exceeds the band {limits[metric]:.4%}"
        for metric in METRICS
        if result[metric] > limits[metric]
    ]
    return {
        "reference": shape["reference"],
        "band_runs": source["band"],
        "band": limits,
        "against_reference": result,
        "against_each_run": {name: compare(run, replay) for name, run in runs.items()},
        "failures": failures,
        "passed": not failures,
    }


def print_table(report: dict[str, Any]) -> None:
    head = f"{'comparison':<34}" + "".join(f"{m.split('_rel')[0][:22]:>24}" for m in METRICS)
    print(head)
    print(
        f"{'band (max over band-run pairs)':<34}"
        + "".join(f"{report['band'][m]:>24.4%}" for m in METRICS)
    )
    for name, row in report["against_each_run"].items():
        mark = " (reference)" if name == report["reference"] else ""
        print(f"{'replay vs ' + name + mark:<34}" + "".join(f"{row[m]:>24.4%}" for m in METRICS))
    print("PASS" if report["passed"] else "FAIL: " + "; ".join(report["failures"]))


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("action", nargs="?", choices=["compare", "record"], default="compare")
    parser.add_argument("log", type=Path, help="the replay's train.log or trainer_state.json")
    parser.add_argument("--shape", required=True, help="slice shape key, e.g. 4xgpu-ga2")
    parser.add_argument("--reference-file", type=Path, default=REFERENCE)
    parser.add_argument("--json-out", type=Path, help="write the comparison report here")
    parser.add_argument("--name", help="record: the run's name in the reference file")
    parser.add_argument("--note", default="", help="record: what the run was")
    parser.add_argument("--band", action="store_true", help="record: add the run to the band")
    parser.add_argument("--reference", action="store_true", help="record: make it the reference")
    args = parser.parse_args()
    curve = read_curve(args.log)
    if len(curve["loss"]) < STEPS:
        sys.exit(f"{args.log}: {len(curve['loss'])} logged steps, need {STEPS}")
    curve = {key: values[:STEPS] for key, values in curve.items()}
    data = json.loads(args.reference_file.read_text()) if args.reference_file.is_file() else {}
    if args.action == "record":
        if not args.name:
            parser.error("record needs --name")
        shape = data.setdefault("shapes", {}).setdefault(
            args.shape, {"reference": args.name, "band": [], "runs": {}}
        )
        shape["runs"][args.name] = {"note": args.note, **curve}
        if args.band and args.name not in shape["band"]:
            shape["band"].append(args.name)
        if args.reference:
            shape["reference"] = args.name
        args.reference_file.parent.mkdir(parents=True, exist_ok=True)
        args.reference_file.write_text(json.dumps(data, indent=2) + "\n")
        print(f"recorded {args.name} under {args.shape} in {args.reference_file}")
        return
    shapes = data.get("shapes", {})
    if args.shape not in shapes:
        sys.exit(f"no recorded runs for shape {args.shape}; recorded: {sorted(shapes)}")
    report = verdict(shapes[args.shape], curve, shapes)
    print_table(report)
    if args.json_out:
        args.json_out.write_text(json.dumps(report, indent=1) + "\n")
    if not report["passed"]:
        sys.exit(1)


if __name__ == "__main__":
    main()
