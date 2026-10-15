# Seed continuation record — 2026-10-15 05:51 UTC

This is operational state, not an experiment result. Runner `seed`, native cluster `merlin`. No four-GPU training has been submitted, and none of the nine experiments has passed yet.

## Verified and submitted

- Main clones stay at `61b51460eb2b46eb62b53c34e41e7900539db9f7`. Approved Smoke 1 core is `54d535b3f5d681fca4a3f1bf1d1cf635cd5a42b1`. PR40 worktree is `/Users/bytedance/Desktop/code/pr-40`.
- Dedicated remote root: `/mnt/bn/tiktok-mm-5/aiic/users/liushuai/small-vlm-seed`, via `ssh 63662`. Never alter other projects' jobs.
- GPU setup `747b1c2517dfb2fe` and egress `97a4a8855b841ba6` completed with native terminal status 4 / finished and verified artifact hashes. See committed `evidence/` and the Run/Log sections. The R535 host driver plus CUDA13 forward-compatibility deviation remains explicit.
- Loader setup `a081de37db1fb952`, native trial `303706683`, submitted 05:42:10 UTC. At 05:50:55 UTC native trial said `running`, but `setup/loader-a01/worker/` did not yet exist. No loader throughput has been observed. Inspect actual worker startup/logs before assuming the benchmark began. Native log command is `mlx job log --job-id <id>`; capture and sanitize output before displaying it.
- Loader immutable checkout: `/mnt/bn/tiktok-mm-5/aiic/users/liushuai/small-vlm-launch-loader-a01`, approved core plus setup `9cbd50bb9f9a5e6863b11a76931287550bdbf6b0`. Do not edit it. Manifest SHA256 `846426282e638e4da4a73d6f2a6563bc3df5ee5d7420edfb9f13fd9e23b79c24`.
- Runtime archive SHA256 `b655560cb0c67a52669c86782fdb0695417872b68c1a9b26f88049607e1b5180`; 8,320,860,160 bytes. Worker runtime `/tmp/small-vlm-seed-runtime`. New helper copies NAS ranges in parallel and hashes the local copy; actual speed has not yet been measured.

## Prepared, not submitted

- Four-step training immutable checkout is ready at `/mnt/bn/tiktok-mm-5/aiic/users/liushuai/small-vlm-launch-train-precheck-a01`, approved core plus `3bba612d58bd23b30f53410674ad672ac459b7b2`. Manifest SHA256 `92fe3792cece5c4b590118ae3319b61d28d5527c1dcd0e64cfa3b9f9cfb869ca`. Controller `/tmp/small-vlm-submit-train-precheck-a01.py` exists locally and remotely, but has NOT run. Do not submit until actual loader results are adequate. Exact four GPUs, GA2, 8k tokens/rank, full 22,667-step horizon, stop at four updates; W&B online.
- Five four-image evaluation/judge files and three 300-step training files are prepared in this setup directory. Author syntax/fixture validation passed; root integration review and immutable checkout creation are still required before submission. Their original launchers remain unchanged. Eval/judge must finish before the full 300-step run. Root must write the actual hash-bound prelaunch attestation only after all required evidence exists.
- Run approval `sync --no-linear` only after the full four-step/train/eval/judge precheck, recording the current approved PR head and allowed-file diff. Local GitHub auth is available; remote `gh` is absent. CPU utility coordination may use a separately documented local Python environment; worker training must retain the frozen Linux environment.

## Boundaries and unresolved decisions

- Model and evaluation inputs are on dedicated NAS; training data is still Azure. The current loader benchmark streams Azure with NAS MSC cache. No full 575-GB corpus download and no HDFS small-vlm mirror exist. User has asked about storage speed/history but has not selected the pending HDFS-persistence option. Do not claim a final training-storage decision.
- Every PR comment starts `🤖 seed (runner seed)`. Never use Linear, push main, merge, add or remove `exp:approved`, change approved GPU/node/GA/token/seed shapes, or bypass safety checks. Keep exact job receipts and never duplicate an unknown submission.
- Raw `mlx job get --output json` includes a platform access token in `job_run.meta`; never print it. CLI appends text after JSON, so decode the first object and allowlist status fields. Local helper `/tmp/small-vlm-native-status.py` performs this and writes a sanitized `platform-latest.json`.
- PR50/51 single-node launchers can run natively. Their campaign hardware gate still needs actual facts and the original STOP checker. PR52's frozen two-node shell calls `scontrol`/`srun`; no fake Slurm values/utilities or independent one-node substitution. Resolve a permitted native equivalent or report the blocked PR rather than bypassing the gate.
- PR50/51 currently have uncommitted spec `--no-eval` corrections to avoid duplicate final evaluations. PR51 additionally needs `--init-state "$BASE"` alongside `--base-init-state "$BASE"` for PORTAL; frozen command validation reproduced the missing-argument failure without submission. Preserve 1024 PORTAL images/rank512/KV-rank128.
- PR44's 150-step vs two-minute-overlap ambiguity was reported on its PR; no shape change is authorized.
- A finite thread heartbeat `small-vlm-seed` is active every ten minutes to continue only the nine existing PRs. Stop it after their evidenced terminal report. Do not poll for new work.

Latest setup report: https://github.com/leo1oel/small-vlm/pull/40#issuecomment-6185341278
