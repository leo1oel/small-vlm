# Native Merlin preparation for Smoke 2

Prepared only: no job has been submitted by these files. The approved PR41 core
is `96acd24f5f3a0c6f599b05359d83a2d842eb29e3`. Its `uv.lock` is identical to the
verified Smoke1 runtime (`47ff0edbb50daa66a22acdee78d6277319700a2b5bf7734b63512d870b9d7560`).
The runtime provenance remains core `54d535b3f5d681fca4a3f1bf1d1cf635cd5a42b1`,
archive SHA256 `b655560cb0c67a52669c86782fdb0695417872b68c1a9b26f88049607e1b5180`.
The runtime helper receives that runtime core only for bundle validation; the
training receipt and source guard retain the PR41 core.

The two jobs preserve the explicit PR41 commands:

| Manifest | Allocation | Original command | Training limit |
| --- | --- | --- | --- |
| `merlin-smoke2-precheck.yaml` | 1 H100, 8 CPU, 64 GiB, 1 node | `KEEP_CKPT=1 bash devtools/benchmark_training_throughput.slurm replay-smoke 4` | 1,800 s |
| `merlin-smoke2-replay.yaml` | 4 H100, 32 CPU, 500 GiB, 1 node | `KEEP_CKPT=1 bash devtools/benchmark_training_throughput.slurm replay 300` | 2,700 s |

The original launcher detects `torch.cuda.device_count()` itself. Before it runs,
the native guard requires exactly the allocation's one or four visible H100s and
rejects the two reported faulty hosts/IPs/assigned UUIDs. No Slurm allocation or
rank environment is invented. `SLURM_JOB_ID` aliases the actual 16-hex Merlin ID
only because the original launcher uses it in output filenames.

Both jobs use the guarantee queue and the same pinned runtime. They copy verified
NAS data into `/tmp/small-vlm-seed-data/encoder-recap-clean-v1` using the unchanged
shared staging helper. The runtime and corpus stages are bounded at 900 and 7,200
seconds; the allocation has a 14,400-second outer limit including preparation.
`VLM_STOP_AT` is derived from the actual entrypoint start; no dummy GPU activity,
automatic retry, or resume occurs. A `STOP` file at either attempt root or
`$VLM_SCRATCH/setup/STOP` terminates the active process group. W&B stays online,
and the original secret loader reads its key only in the training child.

Before submission, root must commit/review the prepared profile and helpers,
record approval in the spec, and create clean immutable remote worktrees:

- `/mnt/bn/tiktok-mm-5/aiic/users/liushuai/small-vlm-launch-smoke2-precheck-a01`
- `/mnt/bn/tiktok-mm-5/aiic/users/liushuai/small-vlm-launch-smoke2-local-a01`

Native submission commands, after the actual prerequisite gate exists:

```bash
/usr/local/bin/mlx job submitv2 --path /mnt/bn/tiktok-mm-5/aiic/users/liushuai/small-vlm-launch-smoke2-precheck-a01/experiments/2026-10-14-seed-smoke-numerics-parity/setup/merlin-smoke2-precheck.yaml
# Run only after the separate launch check really passed and its gate was reviewed:
/usr/local/bin/mlx job submitv2 --path /mnt/bn/tiktok-mm-5/aiic/users/liushuai/small-vlm-launch-smoke2-local-a01/experiments/2026-10-14-seed-smoke-numerics-parity/setup/merlin-smoke2-replay.yaml
```

For each attempt, save the actual returned ID within 60 seconds to
`$VLM_SCRATCH/setup/<attempt>/submission.json`, with `job_id`, `attempt`,
`manifest_sha256`, and `launch_commit`. The launcher checks all four values.
Attempts are `smoke2-precheck-a01` and `smoke2-local-a01`. It refuses an existing
worker directory or training output rather than merging attempts.

Root prepares `$VLM_SCRATCH/setup/<attempt>/prelaunch-gate.json` before submission.
There is deliberately no fabricated ready gate. Required keys:

```text
schema: small-vlm-merlin-smoke2-prelaunch/v1
status: passed
mode: precheck | replay
approved_commit: 96acd24f5f3a0c6f599b05359d83a2d842eb29e3
launch_commit: actual clean frozen worktree HEAD
runtime_sha256: b655560cb0c67a52669c86782fdb0695417872b68c1a9b26f88049607e1b5180
data_receipt_sha256: SHA256 of the actual verified NAS download-completion.json
smoke1_completion: absolute path to actual Smoke1 300-step completion.json
smoke1_completion_sha256: SHA256 of that completion
approval_sync: {status: passed, recorded_commit: the frozen spec's commit field,
                evidence: [{path: absolute actual approval evidence, sha256: its hash}]}
```

For `mode: replay`, additionally require `precheck_completion` and
`precheck_completion_sha256` pointing to the actual separate one-GPU completion.
The wrapper verifies its 4-step checkpoint result, one-rank shape, source hashes,
Smoke1 gate, and data receipt. The two frozen worktrees may differ in spec updates,
but their prepared helpers, manifests, approved core and band reference must match.

Worker evidence is create-only under `$VLM_SCRATCH/setup/<attempt>/worker/`.
`completion.json` uses schema `small-vlm-merlin-smoke2/v1`, actual `job_id`, `mode`,
approved/launch/runtime identities, `status`, `exit_code`, phase, and hashes of all
worker evidence. The launch check writes `replay-smoke-result.json`; the 300-step
run writes `replay-result.json` and invokes the unchanged experiment
`compare_band.py` into `band.json`. A successful replay completion requires the
original band validator to return 0 with `pass: true`. A completed replay outside
the band is recorded as `outside_band`, exit 1, for the captain's interpretation;
it is not silently promoted to scientific acceptance. Nonfinite/incomplete
training is a failure.

Outputs retain the original launcher's roots:
`$VLM_SCRATCH/runs/2026-10-14-seed-smoke-numerics-parity/smoke2-precheck-a01/throughput-benchmarks/replay-smoke-<actual job id>/out/checkpoint-4`
and the analogous `smoke2-local-a01/throughput-benchmarks/replay-<actual job id>/out/checkpoint-300`. No checkpoint is deleted by this
wrapper. Checkpoint return/upload and PR result publication remain separate
authorized workflow steps after actual completion.


The original throughput launcher unconditionally sets Triton and Inductor under
`$VLM_RUNS_ROOT/throughput-benchmarks/cache`. Each attempt therefore gets its own
NAS `VLM_RUNS_ROOT` under `$VLM_SCRATCH/runs/<experiment>/<attempt>`, and its fresh
`throughput-benchmarks/cache` is a symlink to
`/tmp/small-vlm-seed-jobs/<actual-job>/<attempt>/benchmark-cache`. Original
launcher code remains unchanged; only compiled cache files are redirected.
Temporary/Torch-extension/XDG paths also stay local. Training logs, provenance
and checkpoints stay on NAS. The wrapper refuses any existing attempt root or
run rather than replacing a shared cache; it records paths in `start.json`.
