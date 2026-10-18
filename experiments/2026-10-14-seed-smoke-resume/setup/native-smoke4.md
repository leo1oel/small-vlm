# Smoke 4 native preparation (not submitted)

PR43 / SMA-50, runner `seed`, approved scientific core
`8adf5a5b585891cbe1b07426694882eeb29830a4`:
https://github.com/leo1oel/small-vlm/pull/43#issuecomment-6175656424 .
The original `train_precision_control.slurm`, trainer and `check_resume.py` are
unchanged. The approval covers bringing the Smoke 1 cluster profile onto this
branch. Root owns README approval recording, review, commit and launch.

## Exact invocation sequence

All six native jobs request **one worker, four H100s, 32 CPUs, 512000 MiB** on the
existing guarantee queue. No one-GPU/short-QoS exception is assumed. Every original
command is `bash devtools/train_precision_control.slurm control fp32 <mode>` with
seed 42, four ranks, GA2, 8000 tokens/rank and the 22667-step horizon unchanged.

| Native mode / manifest suffix | Original mode | RESUME | Segment | Required predecessor | Expected outcome |
| --- | --- | --- | --- | --- | --- |
| `resume-first` | `resume-check` | 0 | 4 | actual Smoke 1 four-step/four-image setup pass | checkpoint-4 |
| `resume-second` | `resume-check` | 1 | 4 | resume-first | first new log/progress step 5, checkpoint-8 |
| `straight` | `full` | 0 | 200 | resume-second | checkpoint-200 |
| `resumed-first` | `full` | 0 | 100 | resume-second | checkpoint-100 |
| `resumed-kill` | `full` | 1 | 100 | resumed-first | observed progress >=130 and <200, actual child-group termination, checkpoint-100 unchanged |
| `resumed-final` | `full` | 1 | 100 | resumed-first, resumed-kill and straight | starts 101 from checkpoint-100, checkpoint-200; original resume comparison |

Attempts are `smoke4-<mode>-a01`, with unique native IDs/submission receipts.
Straight and resumed-first may run independently after the two resume checks.
Resumed-final waits for straight completion before submission so its original
`check_resume.py --resume-step 100 --killed-log ...` can compare final results.
No job sits on a GPU allocation awaiting these dependencies: a missing or failed
gate aborts before runtime/data staging. Root/controller submits only ready work.

The four full invocations have their original **1800-second training limit**;
resume checks allow the runbook's 2700 seconds. Node-local staging is separate
infrastructure overhead: runtime <=900 seconds, shared runtime/data staging
including any same-node copy lock <=7200 seconds, hardware identity <=120 seconds,
pinned input verification <=600 seconds. Outer limits are 10800 seconds for full
calls and 12000 for resume checks, with 30 seconds termination grace. The extra
staging time is explicitly not claimed to fit the original 30-minute training
budget or prove a native queue wall-policy limit. Startup contains only necessary
preparation followed by the prescribed run, no utilization loops or extra
benchmarks. The platform may reclaim low-utilization preparation; that leaves a
failed attempt and never triggers an automatic retry.

## Frozen paths, runtime, data and actual identity

Intended clean immutable checkout:
`/mnt/bn/tiktok-mm-5/aiic/users/liushuai/small-vlm-launch-smoke4-a01`.
All six manifests must be committed together before freezing that checkout.
Each submission uses its `merlin-smoke4-<mode>.yaml` and writes immediately to:
`$VLM_SCRATCH/setup/2026-10-14-seed-smoke-resume/smoke4-<mode>-a01/submission.json`.
Required keys: actual 16-hex `job_id`, `attempt`, exact `manifest_sha256`, frozen
`launch_commit`. No placeholder receipt is created here. Actual native worker
metadata must say worker 0 of 1; torch must expose four H100s. The two known faulty
hosts/IPs and GPU UUIDs are refused. `SLURM_JOB_ID` is only an alias for the real
native job ID required by original provenance, with no fabricated Slurm ranks,
allocation or QoS. Git HEAD, approved core, clean checkout, sources and lock are
checked with granular safe error classes/return codes/timeouts in completion.

The runtime archive is the verified PR40 bundle with SHA256
`b655560cb0c67a52669c86782fdb0695417872b68c1a9b26f88049607e1b5180` and runtime core
`54d535b3f5d681fca4a3f1bf1d1cf635cd5a42b1`; PR43 `uv.lock` is identical. Copied
`runtime_stage.py` and `stage_local_dataset.py` are unmodified PR40 helpers.
The full hash-verified NAS corpus stages to
`/tmp/small-vlm-seed-data/encoder-recap-clean-v1`. All compilation/temp caches use
`/tmp/small-vlm-seed-jobs/<actual-job-id>/<attempt>/`. A node-local file lock only
serializes the shared copy when two four-GPU jobs share a host; its wait counts
inside the staging limit. No persistent datasets, runtimes or failed outputs are
removed. The original loader order/state remain unchanged.

## Required root gate (no passing attestation provided)

Before any submission, root writes
`$VLM_SCRATCH/setup/2026-10-14-seed-smoke-resume/prelaunch-gate.json` only after the
underlying evidence actually passes. Required identity fields:

- `schema: small-vlm-merlin-smoke4-prelaunch/v1`, `status: passed`;
- `approved_commit` equal the PR43 core above, actual frozen `launch_commit`,
  verified `runtime_sha256`, `data_receipt_sha256`;
- `output_root` equal `$VLM_RUNS_ROOT/2026-10-14-seed-smoke-resume-a01`;
- `smoke1_precheck`, `smoke1_four_image_eval`, `smoke1_four_image_judge`: each
  `{path, sha256}` of actual passed a02 PR40 setup completions (four ranks/four
  optimizer steps, then four-image eval and judge). Their result hashes, source,
  core/runtime, checkpoint-4, output hashes and predecessor linkage are rechecked;
- `smoke1_setup_gate: {path, sha256}` of the actual reviewed
  `$VLM_SCRATCH/setup/smoke1-train-local-a02/prelaunch-gate.json`, schema
  `small-vlm-merlin-smoke1-prelaunch/v1`. Its four-step completion hash and
  `data_choice`, `four_image_eval`, `four_image_judge`, `approval_sync` evidence
  must match actual passed native receipts and results;
- `approval_sync: {status: passed, recorded_commit, evidence: [{path, sha256}, ...]}`
  matching PR43's recorded README `commit:` and actual captain approval.

All evidence paths must be absolute. This schema is a contract, not approval or a
claim that Smoke 1 has passed. User authorization permits these independent smokes
once setup passes: Smoke 1's later 300-step training, final 100-image evaluation,
collection and checkpoint return remain required for Smoke 1 itself, but do not
block PR43 preparation execution. PR50's full Smoke 1/Smoke 2 gates are unaffected.
Own predecessor receipts additionally bind the same
frozen sources, native submission IDs/manifests and complete checkpoint file hashes.

## Kill, preservation and results

The killed invocation reads the original numeric loss records and original tqdm
progress. Only after >=30 new loss records and actual progress >=130/<200 does it
send SIGTERM to the child process group created with `start_new_session=True`.
If it has not terminated after 20 seconds, it sends SIGKILL to that same group.
`kill-request.json`, `training-trace.json`, the filtered original numeric/progress log and
actual child exit preserve the observation. Passing this intentional-interruption
stage uses `status: killed_as_requested`, never a completed-training claim. Its
native wrapper exits zero only after checking that checkpoint-100 is byte-identical
and no later checkpoint directory exists. Resumed-final requires that distinct
status and starts from the original checkpoint-100. Missed windows, checkpoint-200
already present, incomplete checkpoints, or unexpected child outcomes fail without
deleting anything or restarting. Any next attempt needs a new root/attempt reviewed
by root. Existing run metadata/hydra files are copied before original resumes.

Each worker writes create-only artifacts under its `.../worker/`, ending in schema
`small-vlm-merlin-smoke4/v1` completion with actual job identity and hashes. The
training log retains the original validated numeric dictionary strings and original
tqdm lines (including CR/ANSI formatting); numeric parsing is separate in
`training-trace.json`. Unstructured training/API text is suppressed rather than
risking credentials. Before the unchanged final checker runs, the killed log is
rehashed against R2's immutable completion and straight trainer_state.json against
S's checkpoint hash inventory; resumed state is checked against its own newly saved
inventory. `comparison-inputs.json` binds those exact checker inputs.
Secrets are loaded only by the original loader from the external mode-600 token
file; no values are stored in manifests or receipts. W&B remains online.

Outputs remain under the fresh `.../runs/2026-10-14-seed-smoke-resume-a01/` root,
with `resume-check/`, `straight/`, `resumed/` subroots. The final invocation writes
`worker/resume.json` from the unchanged checker. Collection and Azure checkpoint
returns (straight checkpoint-200; resumed checkpoint-100 and checkpoint-200 with
optimizer/resume state) remain the spec's subsequent root actions. No upload or
final scientific acceptance is claimed by these prepared adapters.
