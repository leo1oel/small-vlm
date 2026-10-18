# Smoke 4 parser-fix retry a02

The operator requested continuing on the verified NAS-to-node-local route on
2026-10-16. The captain accepted that route in comment 6200600898 and approved
the experiment-local parser correction c14abeb in comment 6200031478.

This retry retains that correction and changes only attempt/output/source paths.
All six original modes, four H100s/one node/32 CPUs/512000 MiB, seed 42, GA2,
8000 tokens per rank, 22667-step horizon, training timeouts, numerical thresholds,
resume semantics and actual kill window remain unchanged. No GPU precheck is
repeated. Each real worker verifies its own complete NAS-to-local copy.

The immutable checkout is `small-vlm-launch-smoke4-a02`. Create-only evidence and
the new root gate live under `setup/2026-10-14-seed-smoke-resume/a02/`; invocation
attempts are `smoke4-<mode>-a02`. Training outputs use
`runs/2026-10-14-seed-smoke-resume-a02`. The original experiment STOP and global
STOP remain honored alongside the new attempt STOPs.

The old a01 checkout, receipts, checkpoint-0, outputs and controllers remain
unchanged. Never run the old a01 successors. The a02 first resume-check is the
only immediately eligible invocation; subsequent a02 controllers must bind the
actual a02 predecessor jobs and checkpoint hashes before each submission.

Original protocol and data/runtime contracts: [native-smoke4.md](native-smoke4.md).
This source preparation alone is not submission or a passed result.
