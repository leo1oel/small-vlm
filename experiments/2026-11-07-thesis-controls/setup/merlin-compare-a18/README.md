# SMA-66 prescribed CPU comparison

One CPU job runs the unchanged approved compare.sh and readout.py from 9acf895e.
It requires the six complete SMA-66 evaluation directories, the three new arms'
three-pass judges, and all five period-free copies of SMA-65's directories.
The old comparator judges are reused as prescribed. No harness or training is rerun.

All inputs have full SHA and byte manifests. Every paired image/key set, donor,
token count and ImageNet label must agree, and every ImageNet row must include
correct_no_period. All thirteen contrasts, three interactions and fifteen readout
metrics must be complete and finite. Approved decision rules are applied unchanged;
technical completion is separate from the owner's scientific acceptance.

Zero GPUs, eight CPUs, 64000 MiB, an eight-hour bound. Runtime staging uses the
existing eight-reader helper under one worker-local lock. The small metric files
are then copied sequentially with full bytes/SHA and atomic publication, retaining
partials on failure. No credentials or private logs are read. Prepared only;
configs require actual completed dependencies, and submission is one-shot.

This fresh revision holds the same worker-local staging lock across both runtime
and metric-input copying. Earlier deployed revisions remain untouched and are
superseded before any config or job; no training or evaluation changes.

Operational revision a18: bind the owner-approved one-pass final judges (a15) and the fresh ImageNet-only copies (a17). Reuse only saved pass-1 verdicts from each original three-pass comparator archive, while preserving every original file. The input reader follows the pinned statistics reader's native images/counts arrays and requires exactly (1,300,3), all paired image identities and nonnegative finite counts. The scientific compare.sh, readout, thirteen contrasts, three interactions and fifteen benchmarks remain unchanged. Two additional public files summarize pass-1 primary CAPEval and provenance using the approved scorer; no new judge call. A tested value-free bootstrap records startup errors before the worker. Fresh a18-compare-single; no config/job yet.
