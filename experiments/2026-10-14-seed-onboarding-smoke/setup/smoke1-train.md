# Smoke 1 300-step continuation with node-local data

`merlin_smoke1_train.sh` retains the original
`train_precision_control.slurm control fp32 full`, four H100s / 32 CPUs /
512000 MiB, NPROC=4, seed 42, GA=2, 8,000 tokens/rank, fp32 storage, full
22,667-step schedule and `VLM_SEGMENT_STEPS=300`. Resume and auto-requeue are off.
It runs from a separately frozen approved launch checkout, with approved core
`54d535b3f5d681fca4a3f1bf1d1cf635cd5a42b1`. The selected data route is the verified
NAS corpus copied to node-local disk, as described in `train-precheck.md`.

The new child attempt is `smoke1-train-local-a02`. The new output root
is `$VLM_RUNS_ROOT/2026-10-14-seed-onboarding-smoke-a02`; it and the worker directory
are create-only. Completion requires checkpoint-300, global_step 300,
checkpoint_complete.json world_size 4 and the original checkpoint-0 milestone.

Before model loading, this wrapper checks the actual passed four-step result at
`$VLM_SCRATCH/setup/train-precheck-local-a02/worker/completion.json`, its exact
training shape/core/runtime/source hashes, and its hash-bound `data-stage.json`
and `data-files.json`. The latter must cover the same complete NAS downloader
receipt and local corpus. The same allocation reuses that verified local copy;
no second NAS tar read is needed.

Four-image evaluation and CPU judge remain mandatory. Defaults are
`setup/four-image-eval-a02/worker/completion.json` and
`setup/four-image-judge-a02/worker/completion.json` under scratch. Both must pass,
bind the same checkpoint-4/training completion and frozen sources, and retain
hash-verified result/prior-gate/output files. Evaluation needs four COCO rows
and four captions; judge needs four judged images and a positive checklist
count. Judge also binds the actual evaluation completion. Their setup YAMLs
must use the new `train-precheck-local-a02` completion path.

Root reviews these results and approval sync, then creates (never fabricates)
`$VLM_SCRATCH/setup/smoke1-train-local-a02/prelaunch-gate.json`:

| Field                   | Value                                                              |
| ----------------------- | ------------------------------------------------------------------ |
| schema                  | `small-vlm-merlin-smoke1-prelaunch/v1`                             |
| status                  | `passed`                                                           |
| approved_commit         | frozen core SHA above                                              |
| runtime_sha256          | `b655560cb0c67a52669c86782fdb0695417872b68c1a9b26f88049607e1b5180` |
| train_completion_sha256 | actual four-step completion SHA256                                 |
| checks                  | four reviewed records below                                        |

Every check needs `status=passed` and nonempty `evidence` records with absolute
`path` and exact `sha256`. All except approval_sync need actual `launch_id`.

| Check            | Additional required fields                                                                                                                                                                                                                                                                   |
| ---------------- | -------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| data_choice      | `route=nas-to-node-local`, `source=$VLM_SCRATCH/datasets/encoder-recap-clean-v1`, `destination=/tmp/small-vlm-seed-data/encoder-recap-clean-v1`, `download_completion_sha256`; launch_id is the actual precheck allocation ID and evidence includes its completion.json and data-stage.json. |
| four_image_eval  | `limit=4`, exact checkpoint-4 path; evidence includes its actual completion.json and result.json.                                                                                                                                                                                            |
| four_image_judge | `limit=4`, same checkpoint-4; evidence includes its actual completion.json and result.json.                                                                                                                                                                                                  |
| approval_sync    | `recorded_commit` equals the approved head recorded in this frozen experiment README, with actual approval/sync evidence.                                                                                                                                                                    |

No optional streaming-loader gate or Azure bandwidth threshold remains. This
changes storage placement only; it does not reshape the Smoke 3 experiment or
change any training/evaluation setting.

Runtime staging has a 900-second bound, data verification/staging 7,200 seconds,
and the original 300-step training launcher its own 1,800-second deadline.
The child aggregate limit is 10,200 seconds and outer limit 10,800. Under the
allocation supervisor, waits occur outside the training deadline. Online W&B
is preserved, secrets are loaded only in the child from the private path, and
no credential value enters manifests or receipts.

Worker receipts live at `$VLM_SCRATCH/setup/smoke1-train-local-a02/worker` with
schema `small-vlm-merlin-smoke1-train/v1`. The actual native allocation ID is
retained, with an explicit filename-only SLURM_JOB_ID alias. Passing training
still requires later loss/reference review, original 100-image evaluation and
judge, checkpoint return verification and online W&B evidence before Smoke 1
can be accepted scientifically.
