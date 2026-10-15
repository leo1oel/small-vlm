# Native two-node campaign hardware preflight

Prepared locally only. No submission, commit, push, system change or RDMA package
copy/install has occurred. PR52 is assigned to runner `seed`; the current head
`5bd49c9c11e7ddb75631396ca6f368d9de871ccc` has `exp:approved` and an explicit
[owner approval comment](https://github.com/leo1oel/small-vlm/pull/52#issuecomment-6176729786).
Root must record approval in the spec, review/commit these files, and create the
clean frozen remote checkout before any submission.

This job runs the campaign's mandatory hardware preflight. It does not run
Smoke7's Qwen3-4B training arms, its one-node launch smoke, or any dataset/throughput
benchmark. It needs the existing runtime and secret-loader files, not the 575-GB
caption corpus or Qwen3-4B download.

## What remains unchanged

`devtools/campaign_preflight.py` stays byte-for-byte unchanged (SHA256
`1f783f1c3142575da4699c7aa10f2f55c22e732b3141a0f874201a5fa5578e1c`). The
adapter invokes its original `job-facts`, `facts` and `check` commands. The
`facts` stage runs through the experiment's short rank-recorder, which calls
`runpy.run_path` on the original file without modifying its code or arguments.
The original NCCL allocation, three warmups, ten measured all-reduces, intra-node
and whole-slice bandwidth computation, GPU/memory gathering and STOP thresholds
all remain intact. Egress uses the unchanged `devtools/check_egress.slurm` on both
workers; the shared summary marks a service reachable only when both workers do.

The original shell `campaign_preflight.slurm` cannot run directly here: it calls
`scontrol`, `sacctmgr`, and the Slurm-specific `vlm_torchrun`. The experiment-only
wrapper replaces those scheduler operations. It does not change core files or
set any Slurm variables. Original fact fields `job`/`partition` may consequently
remain null; `native-job.json` and native receipts carry the real Merlin ID.

## Native allocation and evidence

`merlin-preflight.yaml` requests **2 workers × 8 H100-SXM-80GB**, each 64 CPUs and
1,000 GiB, on the existing guarantee queue. The 1,800-second per-worker outer
timeout includes preparation and is an execution bound, not evidence of a
24-hour scheduler policy. Runtime staging is bounded to 900 seconds; individual
egress, hardware and NCCL phases also have finite bounds clamped by that outer
deadline. Any worker failure stops its peer's next wait; there is no automatic
retry, reset, installation, or dummy GPU activity.

Trusted native template: existing EgoTools job `77cb12fe27a123c3`, whose saved
manifest is at
`/mnt/bn/tiktok-mm-5/aiic/users/liushuai/egotools-pr2-20261002/runs/2x8h100-node2-full-20261002-144217/launch.yaml`.
Its `worker.num=2`, `gpu=8`, queue and image were read again. Both node logs still
show two distinct hosts and `Using network IB`. This is historical evidence for
the adapter pattern, not a current hardware pass. Only its native identity and
assigned-port pattern is reused; its fixed-port fallback and forced
`CUDA_VISIBLE_DEVICES` are not copied.

The adapter checks actual `ARNOLD_ID` 0/1, `ARNOLD_WORKER_NUM=2`, and a present,
valid `METIS_WORKER_0_PORT`. Both workers must report the same real submission
ID, frozen source hashes and assigned master port, two distinct hostnames/eth0
IPv4 addresses, exactly eight visible H100s each and 16 distinct assigned UUIDs.
The reported faulty hosts/IPs and GPU UUIDs are refused. Node zero's actual eth0
address and first platform-assigned port form the static torchrun rendezvous:

```text
torchrun --nnodes=2 --nproc-per-node=8 --node-rank=<actual ARNOLD_ID>
  --master-addr=<actual node-0 eth0 IPv4> --master-port=<assigned METIS port>
  --rdzv-backend=static --rdzv-id=<actual Merlin job ID> --max-restarts=0
  experiments/<id>/setup/preflight_rank.py
```

Only torchrun supplies global/local rank and world-size environment. Every rank
writes its real identity and assigned GPU UUID before entering the original
facts program. The coordinator validates all 16 rank receipts against the two
hardware receipts and original `preflight.json`. GPU telemetry, actual kernel
driver, CUDA compatibility library path, NVLink status, topology, InfiniBand
device names and local `/tmp` free space are recorded separately. Kernel 535
with CUDA13 compatibility libraries is reported honestly, never as an R580 host.

## Runtime and unresolved readiness

`runtime_stage.py` is copied unchanged from PR40's currently prepared helper. It
verifies the existing archive SHA256
`b655560cb0c67a52669c86782fdb0695417872b68c1a9b26f88049607e1b5180`, stages via
bounded NAS ranges, hashes the local copy, and validates the runtime manifest.
Runtime provenance remains core `54d535b3f5d681fca4a3f1bf1d1cf635cd5a42b1`;
the PR52 training/preflight core remains `5bd49c9...`. Both use the same uv.lock
SHA256 `47ff0edbb50daa66a22acdee78d6277319700a2b5bf7734b63512d870b9d7560`.
The bundle's absolute interpreter paths require `/tmp/small-vlm-seed-runtime`.
Temporary, CUDA, Torch, Triton, Inductor and XDG caches use a new node-local path
`/tmp/small-vlm-preflight/<actual-job>/node-<rank>/`; NAS contains evidence/logs.

Two facts must not be invented:

1. **RDMA user libraries.** The historical EgoTools wrapper needed external
   `libibverbs`/mlx5 provider libraries with this image. Those historical files
   still exist, but their presence does not validate the new runtime. This
   adapter copies none of them and loads no foreign-project library path. Each
   worker records whether `ctypes.CDLL("libibverbs.so.1")` succeeds. Missing
   libraries produce `blocked_dependency` and exit 2 before collectives, with
   the original hardware receipt preserved. A separate reviewed, pinned
   dependency provision is required if the current image lacks them. No
   package-manager installation or driver change is part of this preparation.
2. **Native scheduler wall policy.** CLI help and allowlisted old-job metadata
   did not establish the queue's maximum wall time. Without authoritative
   evidence, the adapter passes an empty `--wall-limit` to the original
   `job-facts`; the unchanged checker reports `STOP wall limit ... unknown`.
   A requested timeout, historical successful job, or a hand-written “24h”
   value is not accepted as proof.

If root later obtains authoritative native wall policy evidence, put a receipt at
`$VLM_SCRATCH/setup/hardware-preflight-a01/wall-policy.json`:

```text
schema: small-vlm-native-wall-policy/v1
status: verified
scheduler: merlin/arnold
queue: compute-590-aliyun.va-cloudnative-aiazure2-azure.test-guarantee
wall_limit: the actual native limit in the original checker's accepted format
evidence: [{path: absolute source evidence file, sha256: its actual hash}]
```

No such policy receipt or passed preflight receipt is created by this preparation.

## Root review and submission interface

Intended immutable checkout:
`/mnt/bn/tiktok-mm-5/aiic/users/liushuai/small-vlm-launch-hardware-preflight-a01`.
The future submission command is:

```bash
/usr/local/bin/mlx job submitv2 --path /mnt/bn/tiktok-mm-5/aiic/users/liushuai/small-vlm-launch-hardware-preflight-a01/experiments/2026-10-14-seed-smoke-multinode-zero2/setup/merlin-preflight.yaml
```

Save the actual returned ID within 60 seconds into
`$VLM_SCRATCH/setup/hardware-preflight-a01/submission.json`, with `job_id`,
`attempt: hardware-preflight-a01`, `manifest_sha256`, and `launch_commit`.
Both workers validate the same receipt. Do not reuse an attempt after a failure.

Native start/hardware/rendezvous/log/completion receipts live under
`$VLM_SCRATCH/setup/hardware-preflight-a01/nodes/node-{0,1}/`.
Original `job-facts.json`, `preflight.json`, combined egress and per-rank receipts
live under `$VLM_RUNS_ROOT/2026-10-14-seed-smoke-multinode-zero2/hardware-preflight-a01/`.
The coordinator's `native-verdict.json` binds the original preflight/check log and
all 16 rank hashes. `status: passed` requires original checker exit 0; any original
STOP yields `status: stopped`, exit 1. A missing verdict is never success.
Per-node completion schema is `small-vlm-merlin-hardware-preflight/v1`, including
phase, safe error class/return code/timeout and hashes of evidence. To stop a future
attempt cooperatively, create its `STOP` file or `$VLM_SCRATCH/setup/STOP`.

This hardware pass, when obtained, does not mark PR52's training arms or any
campaign run complete. Their independent original gates still apply.
