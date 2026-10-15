# Prepared Smoke 1 four-step training precheck

Local preparation only: no task has been submitted by these files. Root reviews
the exact manifest and wrapper before submission. This is the original
four-update control/fp32/smoke, not the 300-step run, evaluation or a new
scientific comparison.

## Fixed resource and training contract

merlin-train-precheck.yaml reuses the GPU compatibility manifest's native Merlin
image, namespace, guaranteed AZURE2 H100 queue, group, single-worker role and NAS
mount. Its requested shape is **one node, four H100-SXM-80GB GPUs, 32 CPUs,
512000 MiB = 500 GiB RAM**. It requests no lending/spot pool.

NPROC stays 4. The unmodified approved train_precision_control.slurm invokes
torchrun with four local ranks, keeps the full 22,667-step schedule horizon,
8,000 tokens/rank and GA 2, and stops after four updates through its smoke mode.

The immutable launch checkout is:

    /mnt/bn/tiktok-mm-5/aiic/users/liushuai/small-vlm-launch-train-precheck-a01

Its approved core is 54d535b3f5d681fca4a3f1bf1d1cf635cd5a42b1. Only experiment
records and the Merlin profile may differ. Tracked changes and untracked files
outside those locations cause a refusal before training.

The output root is exactly:

    $VLM_RUNS_ROOT/2026-10-14-seed-onboarding-smoke-smoke

The checkpoint is control/fp32/smoke/checkpoint-4 beneath it. The wrapper refuses
an existing output root or attempt directory, including an earlier failure.
It neither resumes nor retries. Any later attempt requires root's review of
the attempt/output handling; never delete prior evidence to reuse this one.

## Before root submits

1. Require the preceding GPU compatibility completion to pass, with matching
   compute.json hash, approved commit and runtime archive SHA256. Set
   VLM_GPU_COMPLETION to that actual completed attempt. Root also verifies the
   predecessor's terminal native platform state; the wrapper only reads its
   durable completion. This does not assert R580 kernel-driver compliance.
   Also require the actual loader benchmark completion at
   VLM_LOADER_COMPLETION (default setup/loader-a01/worker/completion.json).
   The gate checks status measured/exit 0, actual native job id, approved core,
   runtime and source hashes, and the completion's benchmark-result.json hash.
   Its config must match the original 1-rank/world-size-4 benchmark with eight
   workers, 600 seconds and 240 seconds warmup, and finite positive steady
   samples/s. Root reviews the measured rate for adequacy before submission;
   this gate introduces no throughput threshold or automatic approval.
2. Finish and hash the runtime tar, then fill VLM_RUNTIME_SHA256 in this manifest.
   The GPU helper is reused read-only for stage and runtime-path. Its manifest
   still requires approved_commit, uv_lock_sha256, and paths for venv,
   python_root, cuda_home and cuda_compat_dir, all under
   /tmp/small-vlm-seed-runtime. Staging copies/hashes the archive once and
   extracts at that exact local root; a different or incomplete existing
   runtime is never overwritten. The archive also needs its public uv binary
   at runtime/bin/uv for the original provenance helper. No installation occurs
   on allocated GPUs.
3. Provision the runner token outside checkout at
   $VLM_SCRATCH/private/runners-token, mode 600, and the public op executable at
   $VLM_SCRATCH/runtime/op-2.41.0. The YAML contains paths only. Credential values
   never belong in manifests, commands, logs or git.
   Egress passed, so both VLM_WANDB_MODE and WANDB_MODE are online as the runbook
   requires. The original secret loader resolves WANDB_API_KEY; no key value is
   embedded in the manifest or receipts.
4. Finish the runbook-pinned Qwen3-0.6B and SigLIP2 cache snapshots, refs/main,
   metadata and all referenced weight shards under VLM_HF_HOME. Finish the
   ARM-E Stage-1 checkpoint under VLM_CHECKPOINTS; the wrapper reuses its two
   file hashes from the approved downloader.
5. The first precheck uses the approved **Azure stream**:
   VLM_RECAP_WDS=yiming/encoder-recap-clean-v1. The original cluster loader
   selects msc_config_wds.yaml with 8 MB cache lines. The cache stays under NAS
   $VLM_SCRATCH/msc-cache/job-<actual-id>. Before torchrun, the wrapper resolves
   credentials and reads the pipeline manifest, checking its approved pinned
   SHA256. inputs.json includes the prior loader's actual steady-state rates,
   original shape, native job id, completion hash and result hash. That one-rank
   measurement does not establish four-rank throughput or training success.
   It does not download the 575 GB corpus or run another bandwidth test. HF, checkpoint, dataset
   and run roots stay under the dedicated NAS profile root.
6. Freeze the manifest, wrapper, reused GPU helper and profile while queued.
   Save the actual native submission response, then create, never overwrite:

       $VLM_SCRATCH/setup/train-precheck-a01/submission.json

   Its fields are job_id (the actual 16-hex Merlin ID), attempt
   (train-precheck-a01), and manifest_sha256 (the exact submitted YAML's SHA256).
   The worker waits up to 30 seconds and validates all three. No invented ID
   is accepted. This document contains no submission command.

## Execution, identity and receipts

The original training launcher dereferences SLURM_JOB_ID in filenames.
The wrapper sets it to the **actual Merlin submission job ID**, also stored as
VLM_JOB_ID and VLM_MERLIN_JOB_ID. Receipts say scheduler: merlin/arnold and
scheduler_is_slurm: false, and record Arnold trial/worker identifiers separately.
No Slurm node, rank, allocation or restart facts are fabricated.

Before the original launcher runs, the wrapper verifies source integrity,
the preceding compatibility and loader results, runtime/lock consistency, required inputs,
the CUDA toolkit, and exactly four CUDA-visible devices. It records device
names/UUIDs and torch/CUDA versions without adding model math tests.

The execution subprocess has a **2,400-second (40-minute)** limit including
runtime staging, input checks and training, followed by a 20-second termination
grace. Runtime staging itself has a 900-second limit; the shared helper copies
16 independent NAS ranges at a time and verifies the pinned SHA256 on the full
local archive before extraction. That staging time remains
inside the same 40-minute aggregate budget. The native entrypoint has
a **2,700-second (45-minute)** outer limit and 30-second hard-kill grace, leaving
CPU receipt-writing time. These are enforced process deadlines, not claims
about the platform's maximum walltime. Neither boundary retries.

Create-only receipts live under
$VLM_SCRATCH/setup/train-precheck-a01/worker/: start.json,
compatibility-gate.json, loader-gate.json, runtime.json, inputs.json, cuda.json,
train-precheck.log, training-result.json and completion.json. The final
receipt preserves the actual execution exit code, identities, deadlines,
source/artifact hashes, stream source and cache policy.

Successful execution must produce checkpoint-4 with global_step 4. Losses
are retained for review without a new numerical acceptance threshold. A
nonzero exit, timeout, missing receipt or missing checkpoint is not a passed
precheck. The wrapper returns its real status and exits the sole worker.
Root inspects completion, native terminal state and four-step evidence before
the runbook's short evaluation or approved 300-step Smoke 1 run.
