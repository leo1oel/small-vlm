# Merlin / Arnold: runner seed

Setup audit: 2026-10-15, Asia/Singapore. **GPU compatibility precheck prepared. Training remains gated on a successful GPU check.**

## Identity

Runner `seed`, cluster `merlin`, operated by Choiszt (`choiszt` on GitHub).
Main checkout: `/mnt/bn/tiktok-mm-5/aiic/users/liushuai/small-vlm`.
Local main checkout: `/Users/bytedance/Desktop/code/small-vlm`.
Both main checkouts were verified at `61b51460eb2b46eb62b53c34e41e7900539db9f7`.
Smoke 1 approved head: `54d535b3f5d681fca4a3f1bf1d1cf635cd5a42b1`.

## Python environment

The approved Smoke 1 `uv.lock` installed successfully on the submission host at `/tmp/small-vlm-seed-runtime/venvs/small-vlm` (2026-10-15 04:53:07-04:54:46 UTC), using `uv sync --frozen --python 3.13` with a 2 GiB virtual-memory ceiling. Lock SHA256: `47ff0edbb50daa66a22acdee78d6277319700a2b5bf7734b63512d870b9d7560`. The interpreter and environment were bundled to persistent storage and verified by tar comparison and NAS readback at 05:10:10 UTC. Bundle: `runtime/smoke1-54d535b-runtime.tar`, 8,320,860,160 bytes, SHA256 `b655560cb0c67a52669c86782fdb0695417872b68c1a9b26f88049607e1b5180`. Workers extract it at the same absolute paths. Staging allows 900 seconds because NAS readback measured roughly 20 MB/s. Installation success is not GPU/ABI validation. Do not substitute the existing VLA environment.

## CUDA toolkit and driver

An active worker's `worker-system.json`, written on 2026-10-15 at 04:02 UTC, records H100 80GB and driver **535.161.08**. Source: `context-for-vla/runs/rrd-eval/w1ev-robocasa-hyrd-d025-IPM-s0-k30000-own-rc-e12-12/a01/worker-system.json` under the same user NAS root; a second shard agrees. This is a worker-start snapshot, not a fresh direct `nvidia-smi` query of every node.

The runbook requires R580+. No eligible R580 pool or successful locked-stack GPU smoke is confirmed. NVIDIA documents a CUDA 13 forward-compatibility option for data-center GPUs on R535, but this is an unvalidated alternative here, not evidence of compliance with the specified setup. The isolated runtime now contains CUDA 13.0 nvcc V13.0.88 and `cuda-compat-13-0`, extracted from 10 official packages checked against the NVIDIA index's SHA256 and sizes. Location: `/tmp/small-vlm-seed-runtime/cuda13/usr/local/cuda-13.0`. No system installation or host-driver changes were made. The one-GPU check must record both kernel driver and loaded user-mode libraries and execute real kernels before any training.

## Launching

Submission host: `ssh 63662`, `/usr/local/bin/mlx` version 1.0.0.1355. No `sbatch`, `srun`, `sacct` or `sinfo` in PATH. The devbox has no visible GPU.

The runbook allows a non-Slurm scheduler. The native path is `mlx job submitv2 --path <launch.yaml>`, with state read through `mlx job get --output json <id>`. An adapter is still required: actual attempt IDs, dependency completion, process isolation, deadlines, multi-node rendezvous and resume accounting must be mapped without changing the approved GPU/node/GA/token shapes. Existing `submit.sh` directly executes `sbatch`; multi-node launch and campaign preflight also query Slurm utilities. Do not fabricate scheduler facts or bypass preflight STOPs.

## Storage

Planned persistent roots are in `devtools/clusters/merlin.sh`. Worker-local staging, free scratch, durability and quota must be measured before launch; the required 1 TiB has not been verified for this runtime. Keep run directories until returned checkpoints are acknowledged.

## Data

Training data is Azure `msc://azure/data/yiming/encoder-recap-clean-v1`: 705 shards / 7,046,382 records; the verified-download layout requires about 575 GB. At 04:51:35 UTC the submission host fetched its 310-byte pipeline manifest with HTTP 200 and verified the pinned SHA256 `ba2c1ae6703e8a379366546592e9de9acfef56c2e62c0c0e05df833fb7bc31f3`. This proves access to the manifest, not completion of the dataset download or compute-node streaming throughput.

Streaming is an alternative after the loader/egress check. ARM-E Stage-1, COCO-1000 and ReCap-256 are being fetched with current-main `fetch_azure_assets.py` into the dedicated roots; completion must be checked from the fetch receipt. The downloader uses a separate CPU utility environment with `azure-storage-blob==12.29.0`, leaving the experiment lock and environment unchanged. Qwen/Qwen3-0.6B revision `c1899de289a04d12100db370d81485cdf75e47ca` and SigLIP2 revision `cc24074f717b612951c2dead130904ab9b65a81e` finished downloading at 04:59:59 UTC. CAPEval is checked out at `4097b9c8f246609b426f14791caf9f74e7e44657`. Keep these revisions pinned.

Use each PR's approved code for training/evaluation. Current main has expanded evaluation requirements; frozen PRs 50/51 use the earlier COCO/ReCap/CAPEval tier A and defer the expanded probes.

## GPUs

Observed pool: H100-SXM-80GB, 8-card-node configurations supported. A previous 2x8 job on the same queue logged NCCL `Using network IB`; this does not validate the new software stack or its bandwidth. NVLink/topology and the 16-card campaign preflight remain pending.

On 2026-10-15 the `azure_test` Arnold quota query reported 106 remaining guaranteed AZURE2 H100s at 05:08 UTC (an earlier query returned 59). It also listed 79 borrowed H100s expiring at 06:00 UTC (14:00 Singapore), and spot capacity with negative CPU/memory quota. These are dynamic, separate resource categories; do not treat them as 115 stable usable GPUs.

## Memory and login-node rules

Do not load models or run training on the submission host. CPU/RAM requests and the >=24-hour wall-limit requirement remain to be checked for the chosen worker shape.

## Secrets

The supplied runner token was provisioned at `~/.config/op/runners-token` on the operator's machine and submission host, mode 600, without emitting its value. No credential is in this checkout or a command argument. The pinned `op` 2.41.0 CLI is installed on the submission host; the repository loader resolved 9 secret variables and confirmed the required keys. The GPU compatibility smoke needs no secrets and will not receive the token. Local GitHub access is the operator's own account with WRITE permission; `gh` is absent from the submission host.

## Network and Weights & Biases

Submission-host HTTPS HEAD checks returned 200 for GitHub, PyPI, the pinned 1Password CLI archive, the pinned FlashAttention wheel and the pinned Qwen model config. The Azure training manifest was authenticated and hash-verified; the Azure OpenAI root returned HTTP 404 (network reachability only, not a judge request), and W&B health returned 200. The sanitized receipt is `$VLM_SCRATCH/setup/submission-host-network.json`. Compute-node Azure Blob, Azure OpenAI and W&B egress/bandwidth are **not measured**. Offline W&B is a provisional default only.

## Known differences and next gates

1. Resolve the driver/software-stack setup and native scheduler mapping; then run the prescribed GPU and egress checks.
2. Complete Smoke 1, then prioritize Smoke 2. The operator's forwarded instruction explicitly allows PR 50 after Smoke 1/2 pass; a separate throughput benchmark is not a prerequisite for this task.
3. PR 50 keeps ten independent 4-GPU jobs (40 GPUs), two approved seeds per arm. PR 51 depends on the corresponding N-dist/X-sig final checkpoints. Do not apply the unrelated Context-for-VLA one-seed rule to this repository.
4. Inspect PR 50/51 Run commands before submission: `campaign.py submit` already queues final evaluation by default and prints jobs YAML, while their specs capture stdout as a single ID and queue evaluation again. Use a reviewed spec-level correction such as `--no-eval` with the explicit evaluation flow; do not duplicate jobs.
5. The forwarded prompt forbids changing `exp:approved` but its step f removes it. No labels were changed. Preserve the explicit prohibition until the conflict is resolved.
6. No matched numerical anchor, training result, checkpoint-return receipt or scientific acceptance exists yet on this cluster.
