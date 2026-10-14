"""Check that a stopped, killed and resubmitted run resumed exactly where it left off.

    uv run --no-sync python experiments/<id>/check_resume.py <straight trainer_state.json> \
      <resumed trainer_state.json> --resume-step 100 [--killed-log <log>] [--out resume.json]

Both files are the final checkpoint's trainer_state.json, whose `log_history` holds every
optimizer step's loss, grad norm and data position (`samples_seen`, the run-cumulative
sample count over all ranks, and `num_input_tokens_seen`). The resumed run must log every
step once, in order, with the straight run's data position at every step; its losses after
the resume must stay inside Tillicum's run-to-run band against the straight run (the
limits of Smoke 2: 1.5x the largest Tillicum-vs-Tillicum value). `--killed-log` is the
Slurm log of the invocation that was killed mid-segment: the samples_seen it printed after
the resume must also follow the straight run's, which shows the kill lost no data position.
Stdlib only.
"""

import argparse
import ast
import json
import math
import re
import sys
from pathlib import Path

# 1.5x the largest Tillicum-vs-Tillicum value over 300 steps (Smoke 2's band).
MEAN_REL_LOSS_PCT = 0.105
MAX_REL_LOSS_PCT = 0.605
GRAD_NORM_PCT = 3.158


def history(path: Path) -> list[dict]:
    return [h for h in json.loads(path.read_text())["log_history"] if "loss" in h]


def killed_samples(path: Path) -> list[float]:
    """samples_seen of every step the killed invocation printed, in order."""
    found = []
    for match in re.finditer(r"\{'loss': [^}]*\}", path.read_text(errors="replace")):
        entry = ast.literal_eval(match.group(0))
        if "samples_seen" in entry:
            found.append(float(entry["samples_seen"]))
    return found


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("straight", type=Path)
    parser.add_argument("resumed", type=Path)
    parser.add_argument("--resume-step", type=int, required=True)
    parser.add_argument("--killed-log", type=Path)
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    straight = {int(h["step"]): h for h in history(args.straight)}
    resumed_rows = history(args.resumed)
    resumed = {int(h["step"]): h for h in resumed_rows}
    last = max(resumed)
    steps = [int(h["step"]) for h in resumed_rows]
    checks = {
        "every_step_logged_once": steps == list(range(1, last + 1)),
        "straight_covers_resumed": all(s in straight for s in resumed),
        "finite": all(math.isfinite(h[k]) for h in resumed_rows for k in ("loss", "grad_norm")),
    }
    after = [s for s in range(args.resume_step + 1, last + 1) if s in straight]
    position = [
        s
        for s in resumed
        if s in straight
        and any(
            resumed[s].get(k) != straight[s].get(k)
            for k in ("samples_seen", "num_input_tokens_seen")
        )
    ]
    checks["data_position_matches"] = not position
    rel = [abs(resumed[s]["loss"] - straight[s]["loss"]) / straight[s]["loss"] for s in after]
    grad = [
        abs(resumed[s]["grad_norm"] - straight[s]["grad_norm"]) / straight[s]["grad_norm"]
        for s in after
    ]
    metrics = {
        "mean_rel_loss_pct": 100 * sum(rel) / len(rel) if rel else math.nan,
        "max_rel_loss_pct": 100 * max(rel) if rel else math.nan,
        "grad_norm_pct": 100 * sum(grad) / len(grad) if grad else math.nan,
    }
    checks["loss_in_band"] = (
        bool(rel)
        and metrics["mean_rel_loss_pct"] <= MEAN_REL_LOSS_PCT
        and metrics["max_rel_loss_pct"] <= MAX_REL_LOSS_PCT
        and metrics["grad_norm_pct"] <= GRAD_NORM_PCT
    )
    killed = None
    if args.killed_log:
        seen = killed_samples(args.killed_log)
        expected = [
            float(straight[s]["samples_seen"])
            for s in range(args.resume_step + 1, args.resume_step + 1 + len(seen))
            if s in straight
        ]
        killed = {"steps_logged": len(seen), "first_step": args.resume_step + 1}
        checks["killed_run_resumed_at_the_same_position"] = bool(seen) and seen == expected
    result = {
        "pass": all(checks.values()),
        "checks": checks,
        "resume_step": args.resume_step,
        "last_step": last,
        "first_position_mismatches": position[:10],
        "after_resume_vs_straight": metrics,
        "limits": {
            "mean_rel_loss_pct": MEAN_REL_LOSS_PCT,
            "max_rel_loss_pct": MAX_REL_LOSS_PCT,
            "grad_norm_pct": GRAD_NORM_PCT,
        },
        "killed_invocation": killed,
    }
    text = json.dumps(result, indent=2)
    if args.out:
        args.out.write_text(text + "\n")
    print(text)
    return 0 if result["pass"] else 1


if __name__ == "__main__":
    sys.exit(main())
