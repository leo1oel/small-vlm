"""Render P0.2's per-arm and paired CAPEval tables from eval_stats.py outputs.

    uv run --no-sync python experiments/2026-10-14-p0-capeval-rejudge-2048/tables.py <output_root>

Reads `<root>/<arm>/tier_a.json` (eval_stats.py summarize) and `<root>/compare/<id>.json`
(eval_stats.py compare) for the arms and comparisons in comparisons.json beside this file.
"""

import json
import sys
from pathlib import Path

root = Path(sys.argv[1])
config = json.loads((Path(__file__).parent / "comparisons.json").read_text())


def ci(values):
    return f"[{values[0]:.2f}, {values[1]:.2f}]"


print(
    "| Arm | Cap | Passes | C mean [two-level CI] | C per pass | C spread "
    "| P mean [two-level CI] | P per pass | P spread | Yes-rate | At cap | Looping "
    "| COCO-1000 shuffle gap, caption tokens |"
)
print("| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |")
for name, label in config["arms"].items():
    summary = json.loads((root / name / "tier_a.json").read_text())
    capeval, captions = summary["capeval"], summary["capeval"]["captions"]
    cells = []
    for metric in ("C", "P"):
        m = capeval[metric]
        cells += [
            f"{m['mean_over_passes']:.2f} {ci(m['ci95_two_level'])}",
            " / ".join(f"{x:.2f}" for x in m["per_pass"]),
            f"{m['pass_spread']:.2f}",
        ]
    # Newline-terminal checkpoints have no separable EOS target, so they report all tokens (*).
    coco = summary.get("coco1000")
    gap = "-"
    if coco:
        values, mark = coco[coco["primary"]], "" if coco["primary"] == "caption_token" else " *"
        gap = f"{values['gap_shuffled']:+.3f} {ci(values['gap_shuffled_ci95'])}{mark}"
    print(
        f"| {name}: {label} | {captions['max_new_tokens']} | {capeval['n_passes']} | "
        + " | ".join(cells)
        + f" | {capeval['yes_rate']['mean_over_passes']:.2f} | {captions['at_cap']} "
        f"| {captions['looping']} | {gap} |"
    )
print()
print("\\* all target tokens: the checkpoint's terminal newline has no separable EOS target.")
print()
print("| Comparison | b - a | dC [two-level CI] | dP [two-level CI] | CI excludes zero |")
print("| --- | --- | --- | --- | --- |")
for row in config["comparisons"]:
    capeval = json.loads((root / "compare" / f"{row['id']}.json").read_text())["capeval"]
    cells = [f"{capeval[m]['difference']:+.2f} {ci(capeval[m]['ci95'])}" for m in ("C", "P")]
    real = ", ".join(m for m in ("C", "P") if capeval[m]["excludes_zero"]) or "neither"
    print(
        f"| {row['id']}: {row['note']} | {row['b']} - {row['a']} | "
        + " | ".join(cells)
        + f" | {real} |"
    )
