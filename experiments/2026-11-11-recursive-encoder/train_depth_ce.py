"""The training run's own two-pass caption CE, split by the depth AdaLoop drew that step.

Every optimizer step of Arm L draws one depth k from (0.184, 0.306, 0.510) and logs
`caption_two_pass_ce`, `recursive_depth` and `recursive_state_change`, so the training log
already holds a free, if unpaired, depth comparison: each depth's mean CE over the steps it
was drawn in a window of training. Different depths see different batches, so this is a
supporting read, not a paired one; the paired depth curve is the K = 1..5 scoring in
`results/k*`.

`recursive_state_change` is the mean over a step's iterations of ||delta_k|| / ||V^(1)||,
the size of iteration k's write relative to the stem rows it is written onto
(`recursive_encode_next_embeds`), so it is 0 at k = 1 and, at k = 3, the mean of the two
writes' sizes.

  python -I experiments/2026-11-11-recursive-encoder/train_depth_ce.py <train log> <out.json>
"""

from __future__ import annotations

import json
import re
import sys
from collections import defaultdict
from pathlib import Path

STEP = re.compile(
    r"\{'loss': '[^']+'.*?'caption_two_pass_ce': '([^']+)', 'recursive_depth': '(\d+)', "
    r"'recursive_state_change': '([^']+)'"
)
WINDOWS = ((0.0, 0.1), (0.5, 0.75), (0.9, 1.0))


def main() -> None:
    log, out = Path(sys.argv[1]), Path(sys.argv[2])
    steps = [
        (float(ce), int(depth), float(change))
        for ce, depth, change in STEP.findall(log.read_text(errors="replace"))
    ]
    total = len(steps)
    windows = []
    for low, high in WINDOWS:
        ce: dict[int, list[float]] = defaultdict(list)
        change: dict[int, list[float]] = defaultdict(list)
        for value, depth, drift in steps[int(low * total) : int(high * total)]:
            ce[depth].append(value)
            change[depth].append(drift)
        windows.append(
            {
                "fraction_of_training": [low, high],
                "by_depth": {
                    str(depth): {
                        "steps": len(ce[depth]),
                        "mean_two_pass_ce": sum(ce[depth]) / len(ce[depth]),
                        "mean_state_change": sum(change[depth]) / len(change[depth]),
                    }
                    for depth in sorted(ce)
                },
            }
        )
    out.write_text(
        json.dumps({"log": log.name, "steps": total, "windows": windows}, indent=2) + "\n"
    )
    print(json.dumps(windows, indent=2))


if __name__ == "__main__":
    main()
