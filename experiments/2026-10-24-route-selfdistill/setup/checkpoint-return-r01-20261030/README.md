# Checkpoint delivery r01 (2026-10-30)

Owner-authorized CPU-only return for PR82; immutable scientific head `0c06930c2717cca10d9494822fbb57f97b1bcb8c`.
One job: 8 CPU, 32 GB, zero GPUs, 24-hour hard bound including runtime staging and Azure readback.
Returns 20 checkpoints from the original approved runs, without optimizer state. Stage-2 steps: 1000, 2500, 5000, 10000, 22667. PR80 Stage-1 uses its specified 1252-step milestones through 12520.

Uses approved `checkpoint_return.upload_file`, one file at a time, with full Azure byte/SHA readback (or existing SHA-verified blob metadata). Per-file receipts and fetch-compatible per-run `checkpoints.json` are written under the new control directory. Original checkpoints remain untouched.

The existing eight-reader `checkpoint_cache` computes source SHA in byte order during the only NAS copy, hashes the local copy, and publishes atomically. Only operational extension: Stage-1's `vision_distill_config.json` can replace `config.json` in the identity check. Strict stat/cache identity and fail-closed partial reuse remain. Runtime staging is serialized; worker-local capacity and filesystem checks remain. W&B uses the approved uploader on exactly the completed run directories, with public per-run URLs/readback and no inspection of private logs.

Credentials are resolved freshly through approved `op_secrets` into environment/pipe only; no values in argv, files or public receipts. Frozen source checks run before and after. No training, evaluations, extra seeds or scientific changes.

Submission is one-shot: once `submit-invoked.json` exists, reconcile any uncertain outcome; never replay it. Completion-first observation only. No recurring controller or automation.
