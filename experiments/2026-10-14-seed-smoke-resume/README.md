---
id: 2026-10-14-seed-smoke-resume
title: "[P0-X] Smoke 4: a run stopped, killed mid-segment and resubmitted on the seed cluster resumes exactly, and its checkpoints return"
# proposed -> approved -> running -> results -> done, or abandoned (docs/experiment-workflow.md)
status: results
owner: firstmate (svlm-seed-smoke)
# The agent that launches it once approved. The runner:<name> label on the Linear issue wins over this field; empty means tillicum, the captain's own agent (docs/experiment-workflow.md#runners).
runner: seed
question: On the seed cluster, does a Stage-2 run that saves at step 100, is killed mid-way through its next segment and is resubmitted continue at the same step and data position as an uninterrupted run, with losses inside the run-to-run band, and do its checkpoints (with optimizer state) return through Azure?
pr: https://github.com/leo1oel/small-vlm/pull/43
# Linear issue (e.g. SMA-12) where the captain discusses and approves; `new --from-linear`, `new --create-linear` or `link` fills it.
linear: SMA-50
# Becomes exp/sma-12-YYYY-MM-DD-slug when linked, so Linear's GitHub integration links the PR.
branch: exp/sma-50-2026-10-14-seed-smoke-resume
# Full SHA the jobs run, recorded at approval. Later commits may only touch experiments/.
commit: 9a941f44a89e3df9f6ae67d3e697fc73381eedab
config: exp-native-qwen3-siglip2-naflex-arm-e-attn-copy-continued-distill-caption-full
launcher: devtools/train_precision_control.slurm control fp32 full, in segments set by VLM_SEGMENT_STEPS (straight 200; resumed 100, then RESUME=1 twice)
# The cluster profile the jobs run on (docs/clusters/<name>.md); required once launched.
cluster: merlin
# Absolute path on the runner's cluster, normally $VLM_RUNS_ROOT/<id>.
output_root: /mnt/bn/tiktok-mm-5/aiic/users/liushuai/small-vlm-seed/runs/2026-10-14-seed-smoke-resume-a02
gpu_budget: 4 train jobs x 4 GPUs x 20-30 min each, about 6 GPU-hours at most (most of it start-up)
# The Slurm jobs (or, off Slurm, launch ids) whose completion finishes the run; move superseded jobs to the Log.
jobs:
  - {id: 5bec68137d796aa6, arm: straight, kind: train}
  - {id: eb16749b077d80bc, arm: resumed, kind: train}
  - {id: e9075da951da25a4, arm: resumed, kind: train}
#  - {id: 123456, arm: baseline, kind: train}
result: "PASS: exact step/data-position replay after kill; original loss/gradient bounds pass; straight 200 and resumed 100/200 checkpoints returned with all 52 blobs verified."
# Checkpoints the runner uploads to Azure for later analysis (devtools/checkpoint_return.py): always the final one of every run, plus these steps; optimizer: true adds optimizer and resume state.
return_checkpoints: {steps: [], optimizer: false}
# W&B (project small-vlm, group = id; runs are named <id>/<arm>): `experiments.py wandb <id>` and `sync` fill runs with each arm's run URL; report is an optional W&B report URL.
wandb:
  runs:
    straight: https://wandb.ai/leonardo666-tsinghua-university/small-vlm/runs/b76bcc7dd7e7be6a
    resumed: https://wandb.ai/leonardo666-tsinghua-university/small-vlm/runs/112481a8522051a1
  report:
---

# [P0-X] Smoke 4: a run stopped, killed mid-segment and resubmitted on the seed cluster resumes exactly, and its checkpoints return

Smoke 4 of 6 for runner `seed`; run it after Smoke 1, whose setup it reuses.
Follow [docs/onboarding-external-agent.md](../../docs/onboarding-external-agent.md) for every step; this spec says what runs and what counts as passing.

## Question and hypothesis

A full Stage-2 run takes 7-11 hours on four H200s and the campaign's larger rungs take longer than any wall limit, so every long run on the seed cluster will stop and resubmit (`RESUME=1`, runbook step 12), and some jobs will die between checkpoints.
A resume must continue at the same optimizer step and the same place in the data, or the run silently trains on a different stream.
On Tillicum a run resumed from step 150 matched the uninterrupted run's steps 151-170 exactly, step and data position included (docs/training-throughput.md); this checks the same on the seed cluster, adds a kill between checkpoints, and returns a checkpoint with optimizer state, which no other smoke does.

## Design

| Arm      | Invocations                                                                                                                                                                             | Ends with                          |
| -------- | --------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- | ---------------------------------- |
| straight | one: `VLM_SEGMENT_STEPS=200`                                                                                                                                                            | `checkpoint-200`                   |
| resumed  | part 1: `VLM_SEGMENT_STEPS=100` (saves `checkpoint-100` and stops); part 2: `RESUME=1`, killed with `scancel` after it logs step 130; part 3: `RESUME=1`, resumes from `checkpoint-100` | `checkpoint-100`, `checkpoint-200` |

Both arms run the fp32 control arm on 4 GPUs of one node with the full 22,667-step schedule horizon, seed 42 and the profile's data source, so they consume the same token stream.
`VLM_SEGMENT_STEPS` counts steps per invocation from the loaded state and saves a full checkpoint (optimizer, scheduler, RNG and loader state) before it stops; the killed part 2 saves nothing, so part 3 must start again from `checkpoint-100` and replay steps 101-130.

[`check_resume.py`](check_resume.py) (stdlib only) compares the two final `trainer_state.json` files and the killed invocation's log; on Tillicum it passes on the uninterrupted 300-step run against the run resumed at step 150 (every check true, steps 151-170 identical), and fails when told the wrong resume step.

## Run

Environment: the cluster profile from Smoke 1 (bring it onto this branch as runbook step 5 says; the approval covers it, see Smoke 1's Run section) and the same venv.

Before launch (runbook step 10), the launcher's own resume check: its `resume-check` mode twice into a scratch root, the second with `RESUME=1`, on one GPU if your short QoS allows only one (`NPROC=1 --gpus=1`); the second log must start at step 5.

After approval, from the launch checkout (runbook step 11):

```bash
ID=2026-10-14-seed-smoke-resume; ROOT=$VLM_RUNS_ROOT/$ID; export VLM_LOG_DIR=$ROOT/logs VLM_EXPERIMENT=$ID
S=$(PRECISION_CONTROL_ROOT=$ROOT/straight VLM_ARM=straight VLM_SEGMENT_STEPS=200 \
  devtools/submit.sh train --parsable --time=00:30:00 devtools/train_precision_control.slurm control fp32 full)
R1=$(PRECISION_CONTROL_ROOT=$ROOT/resumed VLM_ARM=resumed VLM_SEGMENT_STEPS=100 \
  devtools/submit.sh train --parsable --time=00:30:00 devtools/train_precision_control.slurm control fp32 full)
R2=$(PRECISION_CONTROL_ROOT=$ROOT/resumed VLM_ARM=resumed VLM_SEGMENT_STEPS=100 RESUME=1 \
  devtools/submit.sh train --parsable --time=00:30:00 --dependency=afterok:$R1 devtools/train_precision_control.slurm control fp32 full)
echo "S=$S R1=$R1 R2=$R2"
```

Watch part 2's log (`tail -c 2000 $VLM_LOG_DIR/precision-control-$R2.out | tr '\r' '\n'`); once its progress bar shows step 130 or later, and before it reaches 200, kill it and submit part 3:

```bash
scancel $R2
R3=$(PRECISION_CONTROL_ROOT=$ROOT/resumed VLM_ARM=resumed VLM_SEGMENT_STEPS=100 RESUME=1 \
  devtools/submit.sh train --parsable --time=00:30:00 --dependency=afterany:$R2 devtools/train_precision_control.slurm control fp32 full)
echo "  - {id: $S, arm: straight, kind: train}"; echo "  - {id: $R1, arm: resumed, kind: train}"; echo "  - {id: $R3, arm: resumed, kind: train}"
```

List `S`, `R1` and `R3` under `jobs:` (their completion finishes the run) and note `R2`, killed on purpose, in the Log; if `R2` reached step 200 before you killed it, delete `$ROOT/resumed`, note it, and repeat from `R1` with an earlier kill.
Once the jobs completed, from the experiment checkout:

```bash
uv run --no-sync python experiments/$ID/check_resume.py \
  $ROOT/straight/control/fp32/full/checkpoint-200/trainer_state.json \
  $ROOT/resumed/control/fp32/full/checkpoint-200/trainer_state.json --resume-step 100 \
  --killed-log $VLM_LOG_DIR/precision-control-$R2.out --out experiments/$ID/results/resumed/resume.json; echo "exit $?"
uv run --no-sync python devtools/experiments.py collect $ID straight $ROOT/straight/control/fp32/full --into train
uv run --no-sync python devtools/experiments.py collect $ID resumed $ROOT/resumed/control/fp32/full --into train
export ID ROOT
REPO=$PWD bash -c 'source devtools/cluster_env.sh && vlm_load_secrets AZURE_SAS_TOKEN &&
  uv run --no-sync python devtools/checkpoint_return.py upload $ID straight $ROOT/straight/control/fp32/full &&
  uv run --no-sync python devtools/checkpoint_return.py upload $ID resumed $ROOT/resumed/control/fp32/full --step 100 --optimizer'
```

The resumed arm returns `checkpoint-100` and `checkpoint-200` with their optimizer and resume state (about 10 GB in all), the straight arm its `checkpoint-200` without; the Results say how long each upload took.

Smoke check before approval (job id and what it showed):

Native Merlin execution (a01 historical submission, followed by a02 below):
[the native run contract](setup/native-smoke4.md) preserves the two four-step
resume checks and all four full-mode invocations above. Each invocation requests
one node and four H100s, with the original seed, token budget, accumulation and
schedule. The native interruption targets only the resumed invocation's own
process group after its actual progress reaches step 130 and before step 200.
It preserves the killed output and original checkpoint-100 for the final resume.

The first `resume-check` invocation, `smoke4-resume-first-a01`, was submitted at
**2026-10-15 16:45:42 UTC** as native job **`af7c19b6b40d756a`**, requesting one
worker and four H100s. [The exact submission receipt](setup/evidence/smoke4-resume-first-a01/submission.json)
binds frozen launch HEAD `85c572dff66fd94034ee1f202549ca4064977e24`, the reviewed
four-GPU manifest and [the actual prelaunch gate](setup/evidence/prelaunch-gate.json)
(SHA256 `8718ecf245934ae155d48d7e5025205f2f00c5dfe4a6973d2b60284a30c6d689`).
That gate verifies Smoke 1 a02's passed four-step training, four-image evaluation,
four-image judge and released setup gate, plus this PR's actual approval evidence.
The recorded approval remains `9a941f44a89e3df9f6ae67d3e697fc73381eedab` and the
scientific core remains `8adf5a5b585891cbe1b07426694882eeb29830a4`.

The a01 first invocation failed on 2026-10-15 because its experiment-local
parser rejected the callback's finite numeric strings. Its source, output and
receipts remain preserved; none of its dependent controllers may be used.

The fixed, isolated `smoke4-resume-first-a02` was submitted at **2026-10-16
05:52:18 UTC** as native job **`0b20acc864ad3572`**, frozen at
`66f28f1b422a778b33faa98cfbe104203faf7d62`. Its [submission receipt](setup/evidence/smoke4-resume-first-a02/submission.json)
and [new gate](setup/evidence/smoke4-resume-first-a02/prelaunch-gate.json) bind the
[retry approval/source audit](setup/evidence/retry-a02-approval.json), existing
passed Smoke1 dependencies, unchanged original core and exact four-GPU shape.
The [a02 contract](setup/native-smoke4-a02.md) isolates all new receipts and output
without changing the original sequence, data order, numerical thresholds or STOP
checks. The first invocation **passed at 07:27:28 UTC**, with checkpoint-4,
four ranks and finite full-precision steps 1–4. Its [completion](setup/evidence/smoke4-resume-first-a02/worker/completion.json)
and [training result](setup/evidence/smoke4-resume-first-a02/worker/training-result.json)
are archived with verified original hashes; native status was finished/4 at 07:28:38 UTC.

The reviewed a02 successor verified the complete checkpoint-4 inventory, published
gate, retry approval and unchanged frozen sources before submitting **`22e465e5cd6a3489`**
at **07:45:45 UTC**, attempt `smoke4-resume-second-a02`. The [submission](setup/evidence/smoke4-resume-second-a02/submission.json)
binds that actual predecessor and requires first new step 5 / checkpoint-8.
At [07:46:52 UTC](setup/evidence/smoke4-resume-second-a02/native-status-20261016T0747Z.json),
it was queued/status 3, trial `303733201`; no worker result existed. The
[controller](setup/controllers/a02/small-vlm-submit-smoke4-resume-second-a02.py)
was consumed once and must not be run again. The second invocation subsequently
**passed at 09:50:51 UTC**: checkpoint-8, four ranks and first new step 5 are verified
in the [completion](setup/evidence/smoke4-resume-second-a02/worker/completion.json)
and [training result](setup/evidence/smoke4-resume-second-a02/worker/training-result.json).
Native finished/status 4 was observed at 09:51 UTC.

After this real predecessor passed, straight200 and resumed-first100 were submitted
independently at 10:03 UTC, each retaining the original one-node/four-H100 shape.
**Both passed**: straight job `5bec68137d796aa6` reached checkpoint-200 at 11:42:42 UTC,
and resumed-first job `eb16749b077d80bc` reached checkpoint-100 at 11:41:35 UTC.
Their original [straight](setup/evidence/smoke4-straight-a02/worker/completion.json)
and [resumed-first](setup/evidence/smoke4-resumed-first-a02/worker/completion.json)
receipts, full-precision training traces and complete checkpoint state inventories
are archived with original hashes.

The resumed-kill controller submitted **`5020fb286d926cd0`** at **12:44:10 UTC**,
trial `303738016`. It completed **as intentionally killed at 14:48:12 UTC**:
the actual first new step was **101**, progress reached **130** with **30 new
numeric loss rows**, and SIGTERM targeted its own child process group `1991`.
The child exited `-15`; the wrapper completed with `killed_as_requested` / exit 0.
[Completion](setup/evidence/smoke4-resumed-kill-a02/worker/completion.json),
[kill proof](setup/evidence/smoke4-resumed-kill-a02/worker/kill-request.json),
[training result](setup/evidence/smoke4-resumed-kill-a02/worker/training-result.json)
and [validation](setup/evidence/smoke4-resumed-kill-a02/kill-validation-20261016T1450Z.json)
bind the actual job and unchanged checkpoint-100 inventory. All 24 completion
artifact hashes were verified, including preserved prior-run metadata. The 16
flat public worker files are archived; original logs use deterministic gzip with
the decompressed bytes and hashes preserved. Native finished/status 4 was
observed at 14:48:49 UTC. This job and its controller are terminal and must not
be rerun.

The new
[final controller](setup/controllers/a02/small-vlm-submit-smoke4-resumed-final-a02.py)
was [reviewed](setup/evidence/smoke4-resumed-final-a02-controller-review.json) and
[invoked once at 14:52:41 UTC](setup/evidence/smoke4-resumed-final-a02/controller-invoked.json).
After its full prerequisite checkpoint hash validation, it **submitted at
15:33:50 UTC** as **`e9075da951da25a4`**, trial `303740532`. The original
[submission receipt](setup/evidence/smoke4-resumed-final-a02/submission.json) and
[submission attempt](setup/evidence/smoke4-resumed-final-a02/submission-attempt.json)
bind the actual passed checks, witnessed kill, unchanged checkpoint-100,
straight200 and immutable source. At [15:34:56 UTC](setup/evidence/smoke4-resumed-final-a02/native-status-20261016T1535Z.json)
the native platform reported **queued/status 3**, with no worker receipt yet.
The controller has exited after successful submission and must never be invoked
again. The final invocation subsequently **passed at 17:37:50 UTC**, resuming
from 100 to 200 with first new step 101, world size four and the original
scientific parameters. Its [completion](setup/evidence/smoke4-resumed-final-a02/worker/completion.json)
and [training result](setup/evidence/smoke4-resumed-final-a02/worker/training-result.json)
are archived; all 29 completion artifact hashes were verified, including prior
run metadata. Native finished/status 4 was observed at 17:47:24 UTC.

**Smoke4 passed. All six segments are complete, the original numerical/data-position
checker passed, collection is complete, and both Azure returns finished with every blob verified.**
The original [comparison](setup/evidence/smoke4-resumed-final-a02/worker/resume.json)
passes every check: steps 1–200 once and in order, finite loss/gradients, identical
per-step sample/token positions and the killed segment's 30 steps beginning at
101\. Mean relative loss difference is **0.024345177456520446%** (limit 0.105%),
maximum **0.05485929039672396%** (limit 0.605%), and mean gradient difference
**1.0876866198260422%** (limit 3.158%). No threshold or checker changed.
Both [W&B runs](setup/evidence/smoke4-wandb-20261016T1752Z.json) are verified
finished. Each worker verified its own complete local data corpus.

The [CPU closeout controller](setup/controllers/a02/small-vlm-closeout-smoke4-a02.py)
was [reviewed](setup/evidence/smoke4-closeout-a02-review.json), passed read-only
prevalidation and was [invoked exactly once at 17:52:07 UTC](setup/evidence/smoke4-closeout-a02/invocation.json).
It uses a separate results checkout and the unchanged original collect/upload
tools: straight checkpoint-200 without optimizer, resumed checkpoint-100 and
checkpoint-200 with optimizer, scheduler, RNG and Energon state. Returned file
names, sizes and SHA256 values must match the original checkpoint inventories.
The first CPU closeout stopped at the results checkout after the 60-second git timeout, before any collect or upload; its [failure](setup/evidence/smoke4-closeout-a02/completion.json) and partial checkout are preserved. The controller is consumed. A separately [reviewed CPU successor](setup/evidence/smoke4-closeout-a02b-review.json) changes only the checkout timeout to 600 seconds and uses new results/output directories, while retaining the original guards and tools. It was [invoked once at 17:55:33 UTC](setup/evidence/smoke4-closeout-a02b/invocation.json), PID `642457`, and is also consumed. If checkout times out again, no further blind retry is allowed.
The successor completed checkout in 12.69 seconds and both original collect
commands (straight: 2.97 seconds; resumed: 2.82 seconds). It completed both returns
and wrote its [passed completion](setup/evidence/smoke4-closeout-a02b/completion.json)
at **18:57:21 UTC**. Straight returned in **491.924 seconds**, resumed in
**3189.520 seconds**, including the original size/SHA256 read-back checks.
The process has exited; neither closeout controller may be invoked again.
The [collected files and public phase receipts](setup/evidence/smoke4-closeout-a02b/transfer-manifest-20261016T1800Z.json)
were transferred with matching hashes. All Smoke4 training jobs and training submission controllers are terminal/consumed;
no training or evaluation was rerun for this closeout.

## Expected outputs

- `$ROOT/straight/control/fp32/full/checkpoint-200`, `$ROOT/resumed/control/fp32/full/checkpoint-{100,200}` (and the `checkpoint-0` milestone of each), logs under `$ROOT/logs/`.
- `results/resumed/resume.json` from `check_resume.py`, and `results/<arm>/train/` with the provenance and composed config.
- Returned checkpoints: Azure `data/yiming/small-vlm/runs/seed/2026-10-14-seed-smoke-resume/<arm>/`, recorded in `results/<arm>/checkpoints.json`.

## Evaluation plan

The smoke passes when `check_resume.py` exits 0, which needs every one of:

1. The resumed run logs every step 1-200 exactly once and in order, with finite losses and grad norms.
1. Its data position (`samples_seen`, `num_input_tokens_seen`) equals the straight run's at every step.
1. The killed invocation, from its first step 101 to where it died, printed the straight run's `samples_seen` at every step.
1. Over steps 101-200 the resumed run stays inside Smoke 2's limits against the straight run: mean relative loss difference at most 0.105%, max at most 0.605%, mean grad-norm difference at most 3.158%.

And both uploads verified every blob's sha256 into `results/<arm>/checkpoints.json`.
A failure of check 2 or 3 blocks long campaign runs on the seed cluster until it is understood, since their resubmissions rely on it.

## Results

**PASS:** on Merlin, the stopped and deliberately killed run resumed from checkpoint-100
at step 101, completed step 200, and reproduced the uninterrupted run's exact
per-step sample/token positions. The original numerical bounds all pass. The
original collect and Azure return tools completed, including every returned
blob's size and full-byte SHA256 read-back.

| Original acceptance check                          | Observed result                                                       | Outcome |
| -------------------------------------------------- | --------------------------------------------------------------------- | ------- |
| Final history and finite values                    | Steps 1–200 exactly once, ordered; all losses/gradients finite        | PASS    |
| Straight/resumed data position                     | Identical `samples_seen` and `num_input_tokens_seen` at every step    | PASS    |
| Killed invocation replay                           | First step 101; 30 logged steps through 130; sample positions match   | PASS    |
| Mean / max relative loss difference, steps 101–200 | 0.024345177456520446% / 0.05485929039672396%; limits 0.105% / 0.605%  | PASS    |
| Mean relative gradient difference                  | 1.0876866198260422%; limit 3.158%                                     | PASS    |
| Azure return verification                          | 52 files, 21,700,163,346 bytes, exact original checkpoint inventories | PASS    |

The [original checker output](results/resumed/resume.json), collected
[straight provenance](results/straight/train/collected.json) and
[resumed provenance](results/resumed/train/collected.json) retain the full-precision
state and configuration used for these checks. Both
[W&B runs are finished](setup/evidence/smoke4-wandb-20261016T1752Z.json).

| Returned checkpoint                                 | Optimizer and resume state                   | Files |         Bytes |            Return and verification time |
| --------------------------------------------------- | -------------------------------------------- | ----: | ------------: | --------------------------------------: |
| [straight / 200](results/straight/checkpoints.json) | Excluded, as specified                       |    10 | 3,108,384,566 |                               491.924 s |
| [resumed / 100](results/resumed/checkpoints.json)   | Included: optimizer, scheduler, RNG, Energon |    21 | 9,295,845,963 | 3189.520 s for both resumed checkpoints |
| [resumed / 200](results/resumed/checkpoints.json)   | Included: optimizer, scheduler, RNG, Energon |    21 | 9,295,932,817 |                          Included above |

The [closeout completion](setup/evidence/smoke4-closeout-a02b/completion.json)
(SHA256 `95a768cd050d9c671f8ea7174b922c0e7a3600bd4652c99d3acbc78ed435147d`)
binds both original collect manifests, the unchanged resume checker output and
both checkpoint return records. An
[independent read-only archive validation](setup/evidence/smoke4-closeout-a02b/final-validation-20261016T1907Z.json)
verified the eight transferred public files byte-for-byte, the exact original
checkpoint file hashes and current NAS sizes, and both frozen launch checkouts.
It did not repeat training, evaluation, collection or uploads.

This is the approved four-H100 Merlin resume smoke with seed 42, GA 2,
8000 tokens per rank and the full 22,667-step schedule horizon; the actual
segments stop at 200. Five segments passed and the deliberate kill segment
ended `killed_as_requested`. No scientific parameter, checker or threshold was
changed. The earlier a01 parser failure and the CPU closeout's initial checkout
timeout remain in the Log and evidence. All runs, checkpoints and partial
checkouts remain retained until the captain confirms receipt. Results await
captain review; this does not mark the PR merged or the full campaign complete.

## Log

- 2026-10-16 18:57:21 UTC: CPU closeout a02b completed with status `passed` / exit 0. Both original collect commands and original checkpoint returns succeeded; straight 10 files / 3,108,384,566 bytes, resumed 42 files / 18,591,778,780 bytes, all original Azure size/SHA read-backs passed. The original checker and both W&B runs were already complete. Final records were independently validated and archived; status is `results`. All training and closeout controllers are consumed. Retain all run/checkpoint directories until captain acknowledgment.

- 2026-10-16 17:55:33 UTC: invoked CPU closeout a02b once, SHA256 `9918a34d83f8b69041d2121580ce46ebaed48cdc431e3d11ae0056965ad7199e`, PID `642457`. Its read-only validation passed and pins the original closeout failure `33ed75b5d9a6babaa9e3e226d47b220aaf8aeb2edd27693363a11dd34e10e971`. The previous process exited and no git process or collected result existed; its partial checkout and index.lock remain untouched. The successor has a fresh clone/output and a 600-second checkout limit. This is CPU closeout recovery, with zero training submissions or retries.

- 2026-10-16 17:52:07 UTC: after final job `e9075da951da25a4` passed at 17:37:50 UTC and all 29 public artifact hashes were checked, invoked the reviewed CPU closeout once (PID `638260`; controller SHA256 `bbfe86e5902f4e3a9e19ca3abd5c357c2dba7ea8350027c059457e94b879c142`). Original checker SHA256 `8c2d12b881e62791076716f35f61938ff91527e48078fbd4a1e764e73ccc4336` passes every numerical and data-position check; final completion SHA256 `19732c9e900e3696de96781fd497a7745aa83f92a0e7e0fef5a4505e5b704b20`. Both W&B runs are finished. Collection/returns remain pending; labels and overall running status are retained. Do not poll the now-terminal final training job or invoke any consumed controller again.

- 2026-10-16 15:33:50 UTC: the already-invoked final controller completed full prerequisite validation and submitted `smoke4-resumed-final-a02` exactly once as job `e9075da951da25a4` / trial `303740532`. Submission SHA256 `dcfa406b0caee223e59bd05ea5247079e934be6041856d673cd43d7c28c747df`; attempt SHA256 `215a60d5f62368617db56a5448bf0179ab9f087231925147e60e46baaccc8649`. At 15:34:56 UTC native status was queued/3 with no worker receipt. Source, manifest, original 100→200 resume, resources, numeric thresholds and STOP guards are unchanged. The controller exited and is consumed; final training/checker, collection and checkpoint returns remain pending.

- 2026-10-16 14:52:41 UTC: reviewed and invoked the new final controller once, SHA256 `520bc003e7a2cc8b5f9e007434d2a2b73defff67b4569d448f379840af14b79d`, detached PID `3732851`. At 14:53:31 UTC it was validating full predecessor checkpoint hashes with no submission attempt or job receipt yet. The final manifest remains `f9f8dc412be00a80f8ffcf70986f075346ac7fbe589e0a194cf3929bb779b917`; original resources, source, STOP guards, numerical thresholds and create-only submission are retained. Preparation is not submission; never rerun this consumed controller.

- 2026-10-16 14:48:12 UTC: resumed-kill job `5020fb286d926cd0` completed `killed_as_requested` / wrapper exit 0, child exit `-15`. Actual first new step 101, progress 130 and 30 new numeric loss rows preceded SIGTERM to its own PGID 1991. Completion SHA256 `a9977f2496eb42f2fa2617f4e3f3d0aac113c1ddffee084aab3b60326265185d`; kill-request `4f8bf296194c470e1221cb8261d894879ec9463b7f36ffcf46ca1fcfe6196cf4`; training-result `2e273f355ca0c16682522fabe53668fa1555f6110b620764ec5bdeb3044b607f`. The checkpoint-100 inventory matches resumed-first100. All 24 artifact hashes were verified; public worker files and byte-preserving compressed original logs are archived. Native finished/status 4 at 14:48:49 UTC. Five of six prescribed segments are complete; final resume, original checker, collection and checkpoint returns remain pending.

- 2026-10-16 12:44:10 UTC: the already-invoked kill controller finished predecessor validation and submitted `smoke4-resumed-kill-a02` as job `5020fb286d926cd0` / trial `303738016`. Submission SHA256 `bd2c038dcaa7b116d7e06de9846b25d71effc471e0e884bb7a91f41438a98a2d`; original manifest SHA256 `ff8533f24fd69fc9bfbe9f39b95aad95f94b11e2604e76583fab1285e309508e`. Native running/status8 and worker start were observed at 12:49:48 UTC. Submission is not evidence of a completed kill or resume; final segment, original comparison, collection and checkpoint returns remain pending.

- 2026-10-16 12:32 UTC: four of six a02 segments have real passing completion receipts. Second completion SHA256 `3da93c82b7a5b9ddb1f789c341c39d0e397a8266de1ae255d54c6cf1c34d008f`; straight200 `9ed3a3e5ff3041317d0ba83cf84e37b1463cbb5c9b1d84d40fdca5d50018eb5c`; resumed-first100 `0555cc620ffb8a2b2ec880ba9d6deddb3263c04437e436a23978611ff16736a1`. Straight and resumed-first submission receipts survived the SSH disconnect; both jobs completed normally, and neither controller was rerun. Reviewed kill controller SHA256 `634babc5a7f25bc470c2660a4264652badfa3ad63e6f2b8998a1a9afffdb6c6d` was invoked once and is still validating predecessor hashes, with no submission receipt yet. Original numerical thresholds, kill window (130–199 and at least 30 new loss rows), STOP guards and frozen source remain unchanged. The operator separately authorized PR50 early formal launch while this smoke finishes; that authorization does not assert a Smoke4 pass.

- 2026-10-16 07:45:45 UTC: after `smoke4-resume-first-a02` / `0b20acc864ad3572` actually passed and checkpoint-4's entire model/optimizer/RNG/data-loader inventory was rehashed, submitted only the original 4→8 check as `smoke4-resume-second-a02` / `22e465e5cd6a3489`. New controller SHA256 `3a63c2e839af892c6745b3e3e435c0b4aeb14c21e4c75f41317d4a96190a38a7`; submission SHA256 `ef6a0c1c2268f9ddccb9e33b52b14cd4c8398627c6ca3da4031ed6b9768b8c39`. First completion SHA256 `1c5453c4a9f007b4f87b04abb33e3f83ebb3d2a21b14e0bda72cd14fcc081512`; first training-result SHA256 `0beb3272ea3bb14f0fd65c22019710dee5b50e64ef051e91b0519d4a92d3a2c0`. Original a02 frozen source/resources/numerics/STOPs remain unchanged; no old a01 controller was invoked. Final comparison and checkpoint returns remain outstanding.

- 2026-10-16 05:52:18 UTC: actually submitted `smoke4-resume-first-a02` / `0b20acc864ad3572` after the operator authorized NAS→node-local continuation, superseding the earlier HDFS wait. Frozen source `66f28f1b422a778b33faa98cfbe104203faf7d62` includes approved parser fix `c14abeb` plus only attempt/output isolation and preservation of the original experiment STOP. All six manifests retain original resources/protocol; only attempt names and checkout paths changed. New first-stage publisher/submitter were consumed once; old a01 successors remain forbidden. Submission SHA256 `80008b24f900028b7393f47e30334d9c18c494369d35705cbfb2370f926f775d`; root gate SHA256 `ffeb3e97260a15e813e31aec79e850dfef227d4e3e4fb7b414e856d50f3a659a`. No GPU precheck was repeated, no scientific pass is claimed, and final comparison/collection/checkpoint return remain outstanding.

- 2026-10-15 18:48 UTC diagnosis: the preserved W&B [console output](setup/evidence/smoke4-resume-first-a01/wandb-training-output.txt) contains the actual first loss dictionary with finite numeric strings (`loss: "12.16"`, `samples_seen: "60"`). The installed Transformers 5.19.0 callback formats floats with `.4g`; its source excerpt/hash are in [diagnosis evidence](setup/evidence/smoke4-resume-first-a01/log-parser-diagnosis.json). The native wrapper rejected these strings and raised its numeric-log RuntimeError. Prepared an experiment-only parser correction: accept strictly lexical finite numeric strings, retain the original dictionary text, compare console loss to the exact `.4g` rendering of full checkpoint loss, and reset child exit state for each invocation. Original trainer, launcher, checkpoint/state validation, kill window, data-position comparison and numerical thresholds remain unchanged. Validation used the real failing row and seven malformed/nonfinite cases; no GPU or API rerun. This is a prepared fix only: a01 frozen source/output remain unchanged; no new attempt, retry gate or dependent submission exists.

- 2026-10-15 18:32:30 UTC: `smoke4-resume-first-a01` / `af7c19b6b40d756a` failed during `training`, wrapper exit 2 / `RuntimeError`. Exact worker call: `bash experiments/2026-10-14-seed-smoke-resume/setup/merlin_smoke4.sh --train`, invoking unchanged `devtools/train_precision_control.slurm control fp32 resume-check`. [Completion](setup/evidence/smoke4-resume-first-a01/completion.json) SHA256 `d256cb78ce79dc96a8b6d8436c0c33f6e39d777f72b26c316d0ab946914fb506`. Runtime/hardware/full local staging succeeded. The preserved 54-byte original-training log contains only progress step 1/22667; no training trace or successful training-result receipt exists. The recorded child_exit_code 0 is the last completed preparation child, not evidence that training exited successfully. The wrapper retained exception class only, so the exact RuntimeError message is not recoverable from this receipt. Keep all outputs and source unchanged; do not classify this as a GPU fault or a successful four-step check. No retry or dependent second invocation was submitted. Read-only diagnosis continues before any new attempt.

- 2026-10-14: proposed by firstmate (svlm-seed-smoke) as Smoke 4 of the seed onboarding series; `check_resume.py` checked on Tillicum's 300-step run against its step-150 resume (pass) and with a wrong resume step (fail).

- 2026-10-15: prepared native Merlin manifests and adapters for the exact resume
    sequence in [setup/native-smoke4.md](setup/native-smoke4.md). The approved
    launcher, trainer and resume checker remain unchanged. No native job submitted;
    no passing scientific result or checkpoint-return receipt yet.

- 2026-10-15 16:45:42 UTC: submitted only the first four-rank/four-update
    `resume-check`, native job `af7c19b6b40d756a`, after the actual Smoke 1 a02 setup
    gate passed. The [submission receipt](setup/evidence/smoke4-resume-first-a01/submission.json)
    has SHA256 `c9461d4477c95abbf2f5f3932cab32802ba8d826001265351920facd8d0b12d0`.
    At 16:48:11 UTC the [allowlisted native query](setup/evidence/smoke4-resume-first-a01/native-status-20261015T164811Z.json)
    reported status `3`. This records submission and platform state, not a passed
    resume check, final comparison or checkpoint return.

- 2026-10-15 16:52:00 UTC: the [next native snapshot](setup/evidence/smoke4-resume-first-a01/native-status-20261015T165200Z.json)
    reported status `8`. At 16:52:49 UTC the [worker observation](setup/evidence/smoke4-resume-first-a01/worker-observation-20261015T165249Z.json)
    found `start.json` bound to the actual job, frozen launch/core and runtime;
    `completion.json` was absent. Worker preparation has started; training steps
    and a passed resume check are not yet established by these receipts.
