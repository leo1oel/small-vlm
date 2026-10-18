# Merlin / Arnold: runner seed

Setup/result audit: 2026-10-15 17:44 UTC. **Smoke 1 a02 completed the required four-step/four-image gates, 300-step training, 100-image evaluation/judge, collection, verified checkpoint return and online W&B logging. Quantitative checks pass; automatic sync bookkeeping was replaced by documented manual native lifecycle records. The host remains R535 with a local CUDA compatibility library, and whole-node topology, inter-node operation and authoritative ≥24-hour wall policy remain unverified.**

## Identity

Runner `seed`, cluster `merlin`, operated by Choiszt (`choiszt` on GitHub).
Main checkout: `/mnt/bn/tiktok-mm-5/aiic/users/liushuai/small-vlm`.
Local main checkout: `/Users/bytedance/Desktop/code/small-vlm`.
Both main checkouts were verified at `61b51460eb2b46eb62b53c34e41e7900539db9f7`.
Smoke 1 approved head: `54d535b3f5d681fca4a3f1bf1d1cf635cd5a42b1`.

## Python environment

The approved Smoke 1 `uv.lock` installed successfully on the submission host at `/tmp/small-vlm-seed-runtime/venvs/small-vlm` (2026-10-15 04:53:07-04:54:46 UTC), using `uv sync --frozen --python 3.13` with a 2 GiB virtual-memory ceiling. Lock SHA256: `47ff0edbb50daa66a22acdee78d6277319700a2b5bf7734b63512d870b9d7560`. The interpreter and environment were bundled to persistent storage and verified by tar comparison and NAS readback at 05:10:10 UTC. Bundle: `runtime/smoke1-54d535b-runtime.tar`, 8,320,860,160 bytes, SHA256 `b655560cb0c67a52669c86782fdb0695417872b68c1a9b26f88049607e1b5180`. Workers extract it at the same absolute paths. Staging allows 900 seconds because NAS readback measured roughly 20 MB/s. The subsequent one-H100 compute check verified Python 3.13.16, torch 2.14.1+cu130, CUDA 13.0, FlashAttention 2.8.3 and DeepSpeed 0.19.7, including fp32/bf16 matmul and a FlashAttention kernel ([compute receipt](../../experiments/2026-10-14-seed-onboarding-smoke/setup/evidence/gpu-smoke-a01/compute.json)). This setup job established kernel compatibility; the subsequent four-rank300-step run separately established model training for the tested workload. Do not substitute the existing VLA environment.

## CUDA toolkit and driver

The dedicated GPU compatibility job `747b1c2517dfb2fe` completed at 2026-10-15 05:28:27 UTC with exit 0 and native status 4 / finished. Its direct hardware query on `n124-174-065` recorded one NVIDIA H100 80GB HBM3, 81,559 MiB, and kernel driver **535.161.08**. The compute process loaded `/tmp/small-vlm-seed-runtime/cuda13/usr/local/cuda-13.0/compat/libcuda.so.580.178.04` and passed the real-kernel checks. Sources: [hardware](../../experiments/2026-10-14-seed-onboarding-smoke/setup/evidence/gpu-smoke-a01/hardware.json), [compute](../../experiments/2026-10-14-seed-onboarding-smoke/setup/evidence/gpu-smoke-a01/compute.json), [completion](../../experiments/2026-10-14-seed-onboarding-smoke/setup/evidence/gpu-smoke-a01/completion.json), [native terminal state](../../experiments/2026-10-14-seed-onboarding-smoke/setup/evidence/gpu-smoke-a01/platform-latest.json).

The runbook specifies an R580+ host driver. This result establishes a working CUDA 13 forward-compatibility setup on the tested R535 H100; it does **not** turn the host into R580 or establish compatibility on every worker. The isolated runtime contains CUDA 13.0 nvcc V13.0.88 and `cuda-compat-13-0`, extracted from 10 official packages checked against the NVIDIA index's SHA256 and sizes. Location: `/tmp/small-vlm-seed-runtime/cuda13/usr/local/cuda-13.0`. No system installation or host-driver changes were made. The later four-rank300-step run passed; Smoke2 matched numerical validation and multi-node validation remain separate.

## Launching

Submission host: `ssh 63662`, `/usr/local/bin/mlx` version 1.0.0.1355. No `sbatch`, `srun`, `sacct` or `sinfo` in PATH. The devbox has no visible GPU.

The runbook allows a non-Slurm scheduler. The native path is `mlx job submitv2 --path <launch.yaml>`, with state read through `mlx job get --output json <id>`. The single-worker GPU and egress setup jobs have actual Merlin IDs, exit receipts and verified terminal states. Smoke 1 allocation `69753752c1ccc42e` / `smoke1-local-allocation-a01` was submitted at 2026-10-15 06:18 UTC with four H100s, 32 CPUs and 512000 MiB RAM on one worker. It failed at 09:03:32 UTC after local data staging, during the first forward in the four-step precheck. Loading a Triton CUDA helper from the NAS cache raised ImportError; checkpoint-0 exists but checkpoint-4 does not. Its `running` spec status records an unfinished experiment lifecycle, not an active allocation. Immutable launch HEAD is `15e974597029204e79750ce188fedec248f78b26`, with recorded approval `c668a0fd8e333994df15408f0cf0d13692658f46` and scientific core `54d535b` unchanged. Dependency completion, process isolation, deadlines, multi-node rendezvous and resume accounting must preserve the approved GPU/node/GA/token shapes. Existing `submit.sh` directly executes `sbatch`; multi-node launch and campaign preflight also query Slurm utilities. Do not fabricate scheduler facts or bypass preflight STOPs.

Retry a02 `4d8253a5de242374` was submitted at 14:41:32 UTC from immutable HEAD `1bc1637e464ea0a835fafa54a9d5ed2c86790cf8`, with the same four-GPU shape. Triton, Torch extensions, Inductor and temporary files now use `/tmp/small-vlm-seed-jobs/<native-id>/<attempt>/`; durable receipts/checkpoints remain on NAS. The a01 output remains preserved. a02 subsequently passed its four-step training and four-image eval/judge gates, then completed300 steps at16:49:42UTC. The prescribed100-image eval passed17:27:28 and judge17:41:44. [Results and complete native receipts](../../experiments/2026-10-14-seed-onboarding-smoke/README.md#results).

## Storage

Persistent roots are in `devtools/clusters/merlin.sh`; the verified runtime archive and downloaded inputs are on the dedicated NAS root. The GPU check successfully staged and validated the runtime at `/tmp/small-vlm-seed-runtime`. Its `df` output reports 9.0P available for the shared NAS filesystem, which does not establish a personal quota or the required worker-local free space. The a01 staging receipt established sufficient node-local disk for that worker; later workers retain their own space and integrity checks. a02 copied and verified575,135,408,302bytes/2,116files locally in4,305.1seconds; free space after that copy was863,346,761,728bytes. Full300 reused the copy in9.35seconds. These are actual staging observations, not a local capacity guarantee. Keep run directories until returned checkpoints are acknowledged.

## Data

**Operator update, 2026-10-16 Singapore time:** use HDFS for subsequent corpus
distribution, then copy to worker-local disk for training. The completed NAS
corpus remains the canonical source and backup. The HDFS mirror is being prepared
at `hdfs://harunava/home/byte_malia_gcp_aiic/liushuai/small-vlm/datasets/encoder-recap-clean-v1`;
its actual completion receipt must pass before a future launch selects it.
Existing submitted jobs and frozen checkouts retain their recorded NAS route.
The native HDFS client supports parallel files and chunks; this is not yet a
measurement of worker download speed. See [mirror protocol and receipts](../../experiments/2026-10-14-seed-onboarding-smoke/setup/hdfs-storage.md).

Training data is Azure `msc://azure/data/yiming/encoder-recap-clean-v1`: 705 shards / 7,046,382 records; the verified-download layout requires about 575 GB. At 04:51:35 UTC the submission host fetched its 310-byte pipeline manifest with HTTP 200 and verified the pinned SHA256 `ba2c1ae6703e8a379366546592e9de9acfef56c2e62c0c0e05df833fb7bc31f3`. This proves access to the manifest, not completion of the dataset download or compute-node streaming throughput.

ARM-E Stage-1, COCO-1000 and ReCap-256 were fetched with current-main `fetch_azure_assets.py` into the dedicated roots; the sanitized [asset receipt](../../experiments/2026-10-14-seed-onboarding-smoke/setup/evidence/assets-fetch-receipt.json) reports passed at 05:16:00 UTC for script commit `61b51460eb2b46eb62b53c34e41e7900539db9f7`. Its NAS source is `$VLM_SCRATCH/setup/assets-fetch-receipt.json`. The downloader used a separate CPU utility environment with `azure-storage-blob==12.29.0`, leaving the experiment lock and environment unchanged. Qwen/Qwen3-0.6B revision `c1899de289a04d12100db370d81485cdf75e47ca` and SigLIP2 revision `cc24074f717b612951c2dead130904ab9b65a81e` finished downloading at 04:59:59 UTC ([HF receipt](../../experiments/2026-10-14-seed-onboarding-smoke/setup/evidence/hf-fetch-receipt.json), from `$VLM_SCRATCH/setup/hf-fetch-receipt.json`). CAPEval is checked out at `4097b9c8f246609b426f14791caf9f74e7e44657`. Keep these revisions pinned.

The route used by the completed Smoke 1 and already-submitted attempts is Azure -> persistent NAS `/mnt/bn/tiktok-mm-5/aiic/users/liushuai/small-vlm-seed/datasets/encoder-recap-clean-v1` -> each worker's `/tmp/small-vlm-seed-data/encoder-recap-clean-v1`. Export `VLM_RECAP_WDS` as that absolute worker-local path; the approved loader uses it verbatim and retains the existing shard order, indexes and sample counts. Those frozen attempts have no HDFS source. The later operator-requested HDFS mirror above is separate; there is no automatic NAS/HDFS synchronization. Full acquisition started at 2026-10-15 06:13:57 UTC with 16 distinct-shard workers. NAS acquisition completed at 07:52:10 UTC: 705 shards, 2,116 files and 575,135,408,302 bytes. Receipt SHA256 `309c5c3ec3313b03d1f2213f8b0d59d6d575cd63ef27d0bbdb4c1ae2224ca694`. The a01 worker verified its local copy in 3,769.3 seconds (152.6 MB/s), leaving 1.224 TB free; this is actual staging time, not an added benchmark. [Evidence](../../experiments/2026-10-14-seed-onboarding-smoke/setup/evidence/train-precheck-local-a01/failure-and-data.json). Later workers must still stage/verify their own copies.

Current-main `fetch_azure_assets.py --only encoder-recap` verifies the pinned pipeline state, each tar's manifest SHA256 and the published sizes of manifests/indexes before atomic rename. An experiment-local parallel wrapper can call these unchanged functions for distinct files. Record all 2,116 required files (705 tars, 705 indexes, 705 shard manifests and the pipeline state), with size and SHA256, in the completed NAS receipt. Worker copies must match those receipts before training; do not regenerate indexes or run `energon prepare`. Verify worker-local space after runtime staging for the full dataset plus working headroom. These are copy-integrity checks, not an extra benchmark.

The original one-rank/eight-CPU/64-GiB/no-GPU streaming loader benchmark was submitted as Merlin `a081de37db1fb952` at 05:42:10 UTC, from approved core `54d535b` plus setup `9cbd50b`. It failed at its `WORLD_SIZE` guard before a valid throughput measurement and was not retried. Submitted manifest SHA256: `846426282e638e4da4a73d6f2a6563bc3df5ee5d7420edfb9f13fd9e23b79c24`. It no longer blocks training on the verified local copy. This failure is not a measured streaming-performance result; do not add a replacement benchmark.

Use each PR's approved code for training/evaluation. Current main has expanded evaluation requirements; frozen PRs 50/51 use the earlier COCO/ReCap/CAPEval tier A and defer the expanded probes.

## GPUs

Observed pool: H100-SXM-80GB, 8-card-node configurations supported. The new one-GPU compatibility job confirms one H100 with 81,559 MiB and exposes nine `mlx5` interfaces. Its single-GPU topology cannot establish whole-node NVLink links or cross-node bandwidth. A previous 2x8 job on the same queue logged NCCL `Using network IB`; this does not validate the new software stack or its bandwidth. Whole-node topology and the 16-card campaign preflight remain pending.

The operator's 2026-10-15 inspection notice `0c46c452672f64c4` reports Xid 109 and a seven-day maintenance warning for the following GPUs. The new Smoke 1 and PR50 startup guards refuse either affected host/IP or an assigned affected UUID, record the refusal and stop without a GPU reset. This guard does not establish scheduler placement exclusion or repair; unrelated projects' jobs were not changed.

| Host           | IP               | GPU UUID                                   |
| -------------- | ---------------- | ------------------------------------------ |
| `n124-174-050` | `10.124.174.50`  | `GPU-f20547d1-ef13-fcbb-6672-d8c0b52c3818` |
| `n124-173-212` | `10.124.173.212` | `GPU-6ed5f78c-48c5-22ee-f058-5a66bc1ba898` |

On 2026-10-15 the `azure_test` Arnold quota query reported 106 remaining guaranteed AZURE2 H100s at 05:08 UTC (an earlier query returned 59). It also listed 79 borrowed H100s expiring at 06:00 UTC (14:00 Singapore), and spot capacity with negative CPU/memory quota. These are dynamic, separate resource categories; do not treat them as 115 stable usable GPUs.

## Memory and login-node rules

Do not load models or run training on the submission host. CPU/RAM requests and the >=24-hour wall-limit requirement remain to be checked for the chosen worker shape.

## Secrets

The supplied runner token was provisioned at `~/.config/op/runners-token` on the operator's machine and submission host, mode 600, without emitting its value. No credential is in this checkout or a command argument. The pinned `op` 2.41.0 CLI is installed on the submission host; the repository loader resolved 9 secret variables and confirmed the required keys. The completed GPU compatibility smoke required and received no secrets. Egress used the runner credential outside the checkout; copied evidence is sanitized. Local GitHub access is the operator's own account with WRITE permission; `gh` is absent from the submission host.

## Network and Weights & Biases

Submission-host HTTPS HEAD checks returned 200 for GitHub, PyPI, the pinned 1Password CLI archive, the pinned FlashAttention wheel and the pinned Qwen model config. The Azure training manifest was authenticated and hash-verified; the Azure OpenAI root returned HTTP 404 (network reachability only, not a judge request), and W&B health returned 200. The sanitized receipt is `$VLM_SCRATCH/setup/submission-host-network.json`.

Compute-node egress job `97a4a8855b841ba6` on `n124-253-235` completed at 05:29:28 UTC with exit 0 and native status 4 / finished. The original `check_egress.slurm` reported **Azure Blob, Azure OpenAI and W&B reachable** ([reachability](../../experiments/2026-10-14-seed-onboarding-smoke/setup/evidence/egress-a01/reachability.json), [completion](../../experiments/2026-10-14-seed-onboarding-smoke/setup/evidence/egress-a01/completion.json), [native terminal state](../../experiments/2026-10-14-seed-onboarding-smoke/setup/evidence/egress-a01/platform-latest.json)). The later completed four-image and100-image judges separately establish successful real requests, with the100-image response model `gpt-5.4-2026-03-05`.

Four parallel 64-MiB ranges from the canonical ARM-E checkpoint blob returned HTTP 206 and all **268,435,456 bytes in 2.490512821 seconds**, or **0.862265647 Gbit/s** aggregate including TLS setup ([bandwidth receipt](../../experiments/2026-10-14-seed-onboarding-smoke/setup/evidence/egress-a01/bandwidth.json)). This exceeds the runbook's 0.5-Gbit/s reference for this bounded probe; it is not sustained four-GPU-node throughput, a training-loader benchmark or full-checkpoint integrity verification. The optional loader attempt failed before a valid measurement. The cluster shell profile is unchanged to preserve the recorded egress hash; the submitted training allocation selects online W&B per the runbook now that reachability is confirmed. The actual online control run completed and its name/group/runner and cluster tags were verified; see the Smoke1 Results. No offline upload was needed.

## Known differences and next gates

1. Full NAS acquisition and a02 worker-local staging passed. a01 failed loading a NAS Triton helper; a02 isolated compilation/temp on local disk and completed the prescribed training/evaluation loop. Retain the R535-kernel/580.178.04-user-library deviation. The optional streaming benchmark remains excluded by operator instruction; no replacement benchmark was run.
1. Smoke1 execution/collection/return is complete with the manual lifecycle deviation documented; prioritize the actual Smoke2 result. The operator's forwarded instruction explicitly allows PR 50 after Smoke 1/2 pass; a separate throughput benchmark is not a prerequisite for this task.
1. PR 50 keeps ten independent 4-GPU jobs (40 GPUs), two approved seeds per arm. PR 51 depends on the corresponding N-dist/X-sig final checkpoints. Do not apply the unrelated Context-for-VLA one-seed rule to this repository.
1. Inspect PR 50/51 Run commands before submission: `campaign.py submit` already queues final evaluation by default and prints jobs YAML, while their specs capture stdout as a single ID and queue evaluation again. Use a reviewed spec-level correction such as `--no-eval` with the explicit evaluation flow; do not duplicate jobs.
1. Preserve the operator's explicit prohibition on changing `exp:approved`. Native lifecycle labels and prefixed PR comments record running/results while approval remains. The original sync command runs, but the native retry approval-head/status fields were recorded manually; this does not reproduce the literal automatic-bookkeeping criterion.
1. Smoke1 finished with last50 loss2.7475867987, CAPEval C23.9505/P7.0275 on100 images/5169items, and verified checkpoint300 return (10files/3,108,471,088bytes). This is not strict Smoke2 parity or campaign acceptance. Reference NLL anchors include EOS despite the spec's caption-token label; Results report both metrics separately. PR50's prior failed allocations remain stopped under the repeated-failure rule.

## Smoke 6 preparation

This branch copies the Smoke 1 profile and historical setup record above. The experiment-local [native adapter](../../experiments/2026-10-14-seed-smoke-judge/setup/native-smoke6.md) is preparation only: no Smoke 6 allocation, API call or passed gate is claimed. It uses the same verified lock/runtime, one H100 per GPU evaluation, CPU-only judge/summary jobs, and local compilation caches. It reads checkpoints and benchmark inputs from NAS and does not stage the 575-GB training corpus. Submission must first run the read-only actual-evidence gate; workers never wait for unfinished predecessor jobs.
