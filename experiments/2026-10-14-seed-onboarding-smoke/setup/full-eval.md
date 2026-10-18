# Smoke 1: prescribed 100-image evaluation and judge (a02)

Preparation only. These new files leave the frozen four-image helpers, current
training allocation and approved scientific core `54d535b3f5d681fca4a3f1bf1d1cf635cd5a42b1`
unchanged. Do not submit before the actual prerequisite completion exists and root
has reviewed/frozen these launch files.

| Native attempt   | Shape                    | Total worker limit | Original launcher                                                         |
| ---------------- | ------------------------ | ------------------ | ------------------------------------------------------------------------- |
| `full-eval-a02`  | 1 H100, 1 CPU, 30720 MiB | 90 minutes         | `bash devtools/eval_precision_control.slurm "$CHECKPOINT" "$EVAL_OUTPUT"` |
| `full-judge-a02` | 0 GPUs, 2 CPUs, 8192 MiB | 45 minutes         | `bash devtools/eval_capeval_judge.slurm`                                  |

Both use the existing guarantee queue. The limits are the Smoke 1 spec's explicit
Run overrides, including runtime staging (at most 900 seconds). The original
launcher receives the remaining worker time with 45 seconds reserved for receipt
handling; native outer timeout sends TERM at the limit and permits 30 seconds of
termination grace. There is no automatic retry, resume or duplicate judge pass.
The unchanged judge's internal API/output-retry behavior remains its default.

## Inputs and gates

The runtime archive and SHA remain the verified `smoke1-54d535b-runtime.tar` /
`b655560cb0c67a52669c86782fdb0695417872b68c1a9b26f88049607e1b5180`.
The existing runtime helper stages it under `/tmp/small-vlm-seed-runtime`.
Compiled libraries, CUDA caches and temporary files are isolated under
`/tmp/small-vlm-seed-jobs/<actual-native-job-id>/<attempt>/`.

Evaluation requires the actual passed completion at
`$VLM_SCRATCH/setup/smoke1-train-local-a02/worker/completion.json`, its hash-verified
`training-result.json`, the exact original four-rank/GA2/8000-token/22667-horizon/
300-update full shape, finite recorded losses, matching core/runtime/source
hashes and the actual `smoke1-local-allocation-a02/submission.json` identity.
`trainer_state.json` must say step 300 and `checkpoint_complete.json` must say
step 300/world size 4. The required checkpoint is:

```text
$VLM_RUNS_ROOT/2026-10-14-seed-onboarding-smoke-a02/control/fp32/full/checkpoint-300
```

Judge additionally requires the actual passed `full-eval-a02` completion, native
submission identity, hash-verified result/prior-gate, its linkage to the same
training completion and every evaluation output hash. It revalidates the
100-image evaluation settings before calling the API. It reads credentials only
through the original repository loader and an external mode-600 token file;
inherited credential overrides are rejected. No credential values occur in YAML,
command arguments, receipts or logs. Unstructured judge stdout/stderr is suppressed;
progress and numeric exit status are retained. No secret file contents are read by
the adapter's gate.

Both launchers use `LIMIT=100`, `MAX_NEW_TOKENS=1024`, the original MATH-SDPA greedy
caption path and pinned CAPEval revision. Judge keeps original `WORKERS=8` and
`MODEL_NAME=2026-10-14-seed-onboarding-smoke-control`. Output must be new:

```text
$VLM_RUNS_ROOT/2026-10-14-seed-onboarding-smoke-a02/eval/control/
$VLM_RUNS_ROOT/2026-10-14-seed-onboarding-smoke-a02/eval/control/judge/
```

The worker refuses an existing output directory. No previous attempt is replaced.
Evaluation checks the actual one visible H100 and rejects the two known faulty
hosts/IPs and GPU UUIDs. It does not manufacture a Slurm allocation; only the actual
native job ID is aliased as `SLURM_JOB_ID` for original provenance/judge logging.

## Root launch handoff

After review, commit/freeze the prepared files and create separate clean checkouts:

```text
/mnt/bn/tiktok-mm-5/aiic/users/liushuai/small-vlm-launch-full-eval-a02
/mnt/bn/tiktok-mm-5/aiic/users/liushuai/small-vlm-launch-full-judge-a02
```

When the corresponding prerequisite passes, submit its manifest with the existing
native command; preparation has not executed these commands:

```bash
/usr/local/bin/mlx job submitv2 --path /mnt/bn/tiktok-mm-5/aiic/users/liushuai/small-vlm-launch-full-eval-a02/experiments/2026-10-14-seed-onboarding-smoke/setup/merlin-full-eval.yaml
/usr/local/bin/mlx job submitv2 --path /mnt/bn/tiktok-mm-5/aiic/users/liushuai/small-vlm-launch-full-judge-a02/experiments/2026-10-14-seed-onboarding-smoke/setup/merlin-full-judge.yaml
```

Publish `$VLM_SCRATCH/setup/<attempt>/submission.json` immediately after successful
submission with actual `job_id` (16 hex), `attempt`, exact `manifest_sha256` and
frozen `launch_commit`. No placeholder/native ID is supplied by these files.

Each worker writes create-only `start.json`, `prior-gate.json`, `runtime.json`,
`execution-budget.json`, sanitized `original.log`, `result.json` and
`completion.json` at `$VLM_SCRATCH/setup/<attempt>/worker/`.
Completion schemas are `small-vlm-merlin-full-eval/v1` and
`small-vlm-merlin-full-judge/v1`; passed requires original exit zero and validated
100-row outputs, with output/source/artifact hashes. Completion also prints one
JSON receipt. These are execution results; comparison to the Tillicum reference,
collection, checkpoint return and final Smoke 1 acceptance remain separate.
