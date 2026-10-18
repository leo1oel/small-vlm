# One native allocation for the local-data Smoke 1 path

Preparation only. `merlin-smoke1-local-allocation.yaml` requests the existing
AZURE2 queue, one worker with four H100s, 32 CPUs and 512000 MiB RAM. Its attempt
is `smoke1-local-allocation-a02`; freeze it under
`/mnt/bn/tiktok-mm-5/aiic/users/liushuai/small-vlm-launch-smoke1-local-allocation-a02`.
No immutable running or completed checkout is modified.

After root submits, save the actual response and create
`$VLM_SCRATCH/setup/smoke1-local-allocation-a02/submission.json` with the actual
16-hex `job_id`, `attempt=smoke1-local-allocation-a02`, and `manifest_sha256` of
the exact submitted YAML. The supervisor waits at most 60 seconds for this
receipt and verifies it. Child wrappers validate this same native submission;
they do not pretend to be separately submitted jobs.

Execution is bounded:

1. Reject known faulty hosts/IPs `n124-174-050` / `10.124.174.50` and
    `n124-173-212` / `10.124.173.212`, or assigned UUIDs
    `GPU-f20547d1-ef13-fcbb-6672-d8c0b52c3818` and
    `GPU-6ed5f78c-48c5-22ee-f058-5a66bc1ba898`; record hardware-guard.json.
1. Wait up to 7,200 seconds for the verified NAS download receipt. Stage the
    pinned runtime and complete corpus locally, then run the original four-step
    precheck, with independent 900/7200/1800-second limits.
1. Publish the normal child completion at
    `setup/train-precheck-local-a02/worker/completion.json`, plus the allocation's
    `worker/precheck-ready.json`, **before the native allocation exits**.
1. Wait up to 7,200 seconds while external four-image evaluation, CPU judge and
    root's approval sync complete. No artificial GPU work runs during waiting.
1. Require root's hash-bound continuation directive, then run the original
    300-step child from a separate clean frozen checkout. Its own prelaunch gate
    revalidates the complete evidence before model loading. Full training has a
    separate 1,800-second deadline.

A CPU-only transfer allocation cannot guarantee the eventual GPU worker's
local disk, so local staging occurs inside this allocation. Queueing does not
reserve GPUs or defeat platform idle-job policy. The outer process deadline is
39,600 seconds, covering bounded children and waits; it is not a platform
walltime guarantee. Any failure or timeout stops without automatic retry.

Only after actual evaluation, judge and approval evidence pass, root creates
`$VLM_SCRATCH/setup/smoke1-local-allocation-a02/continue.json` atomically:

| Field                            | Required value                                                |
| -------------------------------- | ------------------------------------------------------------- |
| schema                           | `small-vlm-merlin-smoke1-continuation/v1`                     |
| status                           | `approved`                                                    |
| job_id                           | same actual native allocation ID                              |
| approved_commit                  | `54d535b3f5d681fca4a3f1bf1d1cf635cd5a42b1`                    |
| runtime_sha256                   | exact pinned runtime archive SHA                              |
| train_precheck_completion_sha256 | actual passed child completion hash                           |
| prelaunch_gate_sha256            | hash of `setup/smoke1-train-local-a02/prelaunch-gate.json`    |
| training_checkout                | separate absolute clean `small-vlm-launch-*` sibling checkout |
| training_commit                  | that checkout's full 40-character HEAD                        |
| training_wrapper_sha256          | that checkout's `setup/merlin_smoke1_train.sh` hash           |

No directive or approval attestation is supplied by this preparation. The
accepted directive is retained with its hash. Allocation receipts use schema
`small-vlm-merlin-smoke1-allocation/v1`; the final completion is passed only
after both children pass with this actual job ID. Child schemas remain unchanged
and retain their own attempts, source/artifact hashes and original outputs.

## a02 retry after the NAS compiled-library load failure

The failed a01 allocation and its checkpoint-0 remain unchanged. a02 uses fresh
child attempts `train-precheck-local-a02` and `smoke1-train-local-a02`, precheck
output `$VLM_RUNS_ROOT/2026-10-14-seed-onboarding-smoke-smoke-a02`, and full output
`$VLM_RUNS_ROOT/2026-10-14-seed-onboarding-smoke-a02`. Four-image eval/judge use
attempts `four-image-eval-a02` / `four-image-judge-a02` and the new checkpoint-4.

Training, eval and judge set `TORCH_EXTENSIONS_DIR`, `TRITON_CACHE_DIR`,
`TORCHINDUCTOR_CACHE_DIR`, `XDG_CACHE_HOME` and `TMPDIR` under
`/tmp/small-vlm-seed-jobs/<actual native job ID>/<child attempt>/`; `TMP` and
`TEMP` follow `TMPDIR`. These paths are recorded in start/completion receipts.
Receipts, logs and checkpoints stay on NAS. Original launchers, approved core,
training shape and all predecessor/approval gates remain unchanged.

Freeze all a02 setup files together. The later eval, judge and separate full
checkout must retain the exact precheck/eval helper and manifest hashes; only
permitted spec/evidence updates may be added after the first launch. Submit the
parent allocation only, not its standalone precheck/full YAMLs:

```bash
/usr/local/bin/mlx job submitv2 --path /mnt/bn/tiktok-mm-5/aiic/users/liushuai/small-vlm-launch-smoke1-local-allocation-a02/experiments/2026-10-14-seed-onboarding-smoke/setup/merlin-smoke1-local-allocation.yaml
```

Use the prepared create-only submission controller to execute that command and
write the actual native receipt; do not run the command a second time. Publish
`continue.json` only after the unchanged precheck, evaluation, judge and approval
gates pass. No existing output or attempt is resumed.
