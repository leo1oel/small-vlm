"""eval_stats summarize and compare on committed records, for a before/after comparison:
the paired statistics this experiment's readout reuses must not move (SMA-66).

  python bitident_stats.py <repo> <output.json>
"""

import json
import sys
from pathlib import Path

import eval_stats

repo, out = Path(sys.argv[1]), Path(sys.argv[2])
sma60 = repo / "experiments/2026-11-03-reader-variants/results"
e11 = repo / "experiments/2026-10-14-p1a-e11-factorial-0p6b/results"
record = {
    "summarize/n-reader-sep": eval_stats.summarize(sma60 / "n-reader-sep-s42"),
    "compare/n-reader-sep-vs-n-reader": eval_stats.compare(
        sma60 / "n-reader-s42", sma60 / "n-reader-sep-s42", draws=2000
    ),
    "compare/x-none-vs-n-none": eval_stats.compare(
        e11 / "n-none-s42", e11 / "x-none-s42", draws=2000
    ),
}
for value in record.values():
    for key in ("eval_dir", "a", "b"):
        value.pop(key, None)  # absolute paths differ between the two trees
out.write_text(json.dumps(record, indent=1, sort_keys=True, default=eval_stats._json_default))
print(f"wrote {out}")
