# Prepared native Merlin GPU compatibility check

These files prepare one 1-H100 check. Nothing here submits a job or installs a
package. This is runbook step 8 plus dependency/kernel checks, not Smoke 1's
four-step training smoke or 300-step experiment.

The native resource shape is the existing verified 1-H100 / 8-CPU / 64-GiB shape
on the AZURE2 guarantee queue, one replica, `keepMins: 0`. The original GPU check
has a ten-minute budget; the wrapper gives its full check subprocess 600 seconds,
then a 20-second termination grace. Verified runtime staging is limited to 900
seconds plus a 20-second termination grace. An outer 1,620-second timeout bounds
all startup and receipt handling, followed by a 30-second hard-kill grace. No platform-wide
maximum walltime is asserted from these wrapper limits.

## Before any submission

1. Prepare the approved checkout `54d535b3f5d681fca4a3f1bf1d1cf635cd5a42b1` at
    `/mnt/bn/tiktok-mm-5/aiic/users/liushuai/small-vlm-launch-gpu-a01`, including the Merlin
    cluster profile and this setup directory. Keep approved training sources and
    `uv.lock` unchanged.

1. Finish the locked CPython 3.13 environment at
    `/tmp/small-vlm-seed-runtime/venvs/small-vlm` with its managed interpreter under
    `/tmp/small-vlm-seed-runtime/python` on the preparation host, then archive it
    together with `cuda13/` and `setup/runtime-manifest.json` under the persistent
    NAS `small-vlm-seed/runtime/` directory. Set `VLM_RUNTIME_ARCHIVE` and its
    verified `VLM_RUNTIME_SHA256` in the manifest. The worker copies the archive
    once from NAS while hashing, then extracts locally to the identical fixed root.
    The runtime manifest needs `approved_commit`, `uv_lock_sha256`, `python_version`,
    `packages`, `created_utc`, and `paths` with `venv`, `python_root`, `cuda_home` and
    `cuda_compat_dir`; every runtime path must remain under that fixed local root.
    Verify installed distributions without importing GPU modules on the devbox.

1. Optionally fill `VLM_CUDA_HOME` with the verified prepared CUDA 13.0 toolkit root and
    `VLM_CUDA_COMPAT_DIR` with the CUDA 13 forward-compatibility directory containing
    `libcuda.so.1`. Empty overrides use the verified runtime manifest paths;
    missing or inconsistent bundle paths deliberately fail. No installer or driver change
    runs in the worker. Only the compatibility library directory is prepended to
    `LD_LIBRARY_PATH`, avoiding unrelated system cuDNN libraries.

1. Choose a fresh attempt/caption if this manifest has ever been submitted.
    Recheck live shared quota; the manifest uses no lending or spot pool.

1. Freeze the exact staged manifest and setup sources while its job is queued.
    Native submitters must save the actual submission response, then create
    `$VLM_SCRATCH/setup/gpu-smoke-a01/submission.json` exclusively with this schema:

    ```json
    {"job_id": "ACTUAL_16_HEX_MERLIN_ID", "attempt": "gpu-smoke-a01", "manifest_sha256": "SHA256_OF_EXACT_SUBMITTED_MANIFEST"}
    ```

    The worker allows up to 30 seconds for this receipt and checks its attempt,
    job-id format and manifest hash. `VLM_JOB_ID` comes from that receipt.
    An optional inherited `VLM_MERLIN_JOB_ID` must agree. Arnold trial/replica IDs
    are recorded separately; `SLURM_JOB_ID` is never synthesized. Upstream
    `check_gpu.slurm` therefore prints `job=local`, with the real Merlin identity
    printed separately and included in every receipt. This file contains no
    executable submit command and no secret environment variables.

## What the job verifies

- Exact approved core/lock, CUDA 13.0 `nvcc`, one CUDA-visible H100, actual kernel driver,
    local/shared scratch facts and visible topology/IB devices.
- `nvidia-smi` may show other host GPUs. The compute check requires exactly one
    CUDA-visible device and matches its UUID to the H100 telemetry; it records the
    two GPU visibility variables without selecting or exposing extra compute GPUs.
- The unmodified `bash devtools/check_gpu.slurm` path, including profile loading,
    `nvcc`, `nvidia-smi` and CUDA visibility.
- CPython 3.13; imports of torch `2.14.1+cu130`, DeepSpeed `0.19.7` and FlashAttention
    `2.8.3+cu130torch2.14` matching the committed lock.
- Real FP32 and BF16 CUDA matrix products checked against a CPU FP32 reference;
    a small BF16 FlashAttention kernel, finite results and synchronization.
- Mapped CUDA user libraries, so a compatibility-library path is distinguishable
    from the unchanged host kernel driver.

No model, dataset, 1Password, W&B or Azure credentials are required or loaded.
A successful result only establishes this compatibility check on its allocated
GPU. It does not establish R580 kernel-driver compliance, training correctness,
full-node NVLink, NCCL bandwidth, throughput or the complete Smoke 1 result.

## Receipts and lifecycle

The worker refuses an existing attempt output directory. It writes `start.json`,
`runtime.json`, `hardware.json`, `compute.json`, `checks.log` and create-only `completion.json`
under `$VLM_SCRATCH/setup/<attempt>/worker/`. Completion includes return code,
actual identities, timestamps, source/artifact hashes and known hardware/runtime
deviations, and is also printed as the final `merlin-gpu-smoke-receipt:` JSON line.
Require both a passing completion receipt and final native platform state. A hard
kill can prevent a receipt; absence is never success. The sole replica returns
its real check exit code and exits; it does not keep a GPU alive.

The verified worker-local bundle includes the interpreter the venv symlinks to.
Do not blindly copy only the venv or install packages on a live smoke GPU; absolute
interpreter links and editable source paths must be checked. A pre-existing local
runtime is reused only when its verified bundle hash matches; an incomplete or
different runtime is not overwritten. Source/bundle hashes remain in the receipts.
