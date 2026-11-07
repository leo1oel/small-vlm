# SMA-65 prescribed CPU comparison

This finite CPU job runs the approved `compare.sh` and `readout.py` unchanged
after all six final evaluations and their three judge passes are complete.
It accepts only the six approved final paths, verifies the full SHA and source
identity of every input, and checks identical per-item keys before comparison.
The latest successful CPU judge summary supersedes the GPU-only `tier_a.json`;
all other accepted GPU files remain bound to their original validation receipts.

All seven prescribed contrasts and fourteen readout metrics must be present and
finite. The S-own CAPEval cross-cluster anchor uses the pre-registered 2.0 pp
tolerance; an anchor miss is reported and does not invalidate within-merlin
contrasts. A technical pass is not scientific acceptance.

One job, zero GPUs, eight CPUs, 64000 MiB, eight-hour outer timeout. No credentials
are needed. Deployment does not submit any job; a fresh configuration is one-shot.
