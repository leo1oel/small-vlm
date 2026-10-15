# Native Smoke 6 preparation

Prepared only; no native submission, model/API execution or passed gate is represented here.
Approved scientific core is `b32c74ada2524b2a9137c7efd64d181832b4131f`, confirmed by
[the captain's approval](https://github.com/leo1oel/small-vlm/pull/45#issuecomment-6175853121).
The README's fixed-caption command now explicitly supplies `LIMIT=100`: its approved
input has 100 captions, whereas the unchanged judge defaults to requiring 300.
This corrects the invocation without changing its input, model, pass count or guard.

## Invocations and paths

All jobs have one worker/node. GPU jobs each request one H100, one CPU and 30720 MiB;
CPU jobs request zero GPUs, two CPUs and 8192 MiB. Native limits include preparation
and runtime staging; the worker reserves 45 seconds for termination/receipts.
There is no added runtime allowance and no training-data copy or benchmark.

| Mode | Original command | Limit / passes | Whole allocation | Predecessors |
| --- | --- | --- | --- | --- |
| `judge-check` | `bash devtools/eval_capeval_judge.slurm` | 5 / 1 | 900 s | Actual Smoke 1 setup |
| `fixed-captions` | Same judge launcher, bundled fixed captions | 100 / 3 | 5400 s | `judge-check` passed |
| `scores` | `bash devtools/eval_tier_a.slurm "$CHECKPOINT" "$OUTPUT_DIR" scores` | 100 | 5400 s | `judge-check`, actual checkpoint-300 and baseline |
| `captions` | Same tier-A launcher, `captions` | 100, 2048 tokens | 5400 s | Same as scores |
| `judge` | Original judge, generated tier-A captions | 100 / 3 | 14400 s | `captions` passed |
| `summary` | `python -u devtools/eval_stats.py summarize "$OUTPUT_DIR"` | Every present measurement | 1200 s | `scores`, `captions`, `judge` all terminal |

Scores and captions are separate GPU jobs and may run concurrently. The four-hour
tier judge is the original default: the spec's tier-A `--time=01:30:00` affects only
its GPU jobs. Judge passes remain sequential inside each of the two main judge jobs.
The five-image precheck reads the complete fixed-caption input; its original
`prepared.jsonl` has 100 rows and only the first five are judged. Every required
pass must report actual response model `gpt-5.4-2026-03-05`; labels cannot substitute
for that response metadata. Judge `WORKERS=8` and default API/output retry behavior
are unchanged; the native adapter never retries an allocation or original command.

Frozen checkout: `/mnt/bn/tiktok-mm-5/aiic/users/liushuai/small-vlm-launch-smoke6-a01`,
created and verified clean at `4b3bd2775088da3b52d9a2690f60ba07f8a36655` after actual
approval sync recorded `3a9d8380b92228c7ff02c8e0c9fac639c8b44234`. The approval audit
is `setup/evidence/approval-sync.json`, SHA256
`2b809114de9b77c845f109a1508018e4d4207950753591ef601f848ea60334ba`.
Let `SCRATCH=/mnt/bn/tiktok-mm-5/aiic/users/liushuai/small-vlm-seed` and
`ID=2026-10-14-seed-smoke-judge`:

- Run root: `$SCRATCH/runs/$ID-a01`; judge check and fixed arm use `judge-check/`
  and `fixed-captions/`; tier outputs use `tier-a/`, its judge `tier-a/judge/`.
- Attempt: `smoke6-<mode>-a01`; its create-only `submission.json` and `worker/`
  live under `$SCRATCH/setup/$ID/<attempt>/`.
- Model input: `$SCRATCH/runs/2026-10-14-seed-onboarding-smoke-a02/control/fp32/full/checkpoint-300`.
- First-100 baseline: `$SCRATCH/runs/2026-10-14-seed-onboarding-smoke-a02/eval/control/coco1000.json`.
- Root-published gate: `$SCRATCH/setup/$ID/prelaunch-gate.json`.

The six YAMLs encode these resources and entrypoints. Preserve all native identities:
the actual `submission.json` job ID is mapped into `SLURM_JOB_ID` only because the
unchanged launchers use that variable for logs/provenance. The receipt separately
records `scheduler: merlin/arnold` and Arnold IDs; no Slurm utilities are fabricated.

## Before submission: actual evidence, no waiting

Root must finish approval metadata, freeze the reviewed setup, and publish an
evidence-backed gate. No gate or successful receipt is shipped with this preparation.
The submission controller must import the frozen `native_smoke6.py` and call
`validate_gate(mode, repo, scratch)` **before allocating resources**. This function
only reads files and Git metadata; it neither creates receipts nor reads credential
contents, stages runtime, imports torch or calls an API. A missing/mismatched
prerequisite raises immediately. Worker validation repeats it before runtime stage.
No job waits for a predecessor; the only receipt propagation wait is at most 30 s
for that job's own real submission ID. The controller remains root-owned and is not
part of this preparation; do not directly submit YAMLs without its gate/one-attempt
checks. Never submit against an uncommitted or mutable checkout.

The independently reviewed root controller is now saved in
`controllers/small-vlm-smoke6-a01.py`, SHA256
`c710afe6ec929d0c7f9f6d084a12e51f6b27586792b128ed4a3795303393a23e`.
Its initial publication and judge-check submission are now complete; the README
Run/Log and actual receipts are authoritative for spent modes. `publish` requires actual Smoke 1 setup, full300 and
full100 completion and publishes the complete gate once. `submit <mode>` invokes
the frozen mode validator, rejects existing attempt/output receipts, then submits
exactly that manifest once. Copy the reviewed controller outside the frozen tree
and verify its hash before use. Missing evidence is not a reason to execute it as
a test. No future completion hashes, gates or submissions are prepared in advance.

The root gate is JSON with the following required fields (all paths absolute):

- `schema: small-vlm-merlin-smoke6-prelaunch/v1`, `status: passed`,
  `approved_commit` equal to the approved core, `launch_commit` equal to the frozen
  checkout HEAD, `runtime_sha256` equal to the verified bundle, and `output_root`
  equal to the run root above.
- `approval_sync: {status: passed, recorded_commit: <README commit>, evidence: [...]}`.
  Each evidence entry has `path` and `sha256`; it may be JSON or text. This is actual
  approval evidence, not authority for the worker to edit approval or labels.
- Hash references `{path, sha256}` named `smoke1_setup_gate`, `smoke1_precheck`,
  `smoke1_four_image_eval`, and `smoke1_four_image_judge`. Canonical paths are,
  respectively, `$SCRATCH/setup/smoke1-train-local-a02/prelaunch-gate.json`,
  `$SCRATCH/setup/train-precheck-local-a02/worker/completion.json`, and the matching
  `four-image-eval-a02` / `four-image-judge-a02` worker completion files.
- Tier-A modes additionally need `smoke1_training` referencing
  `$SCRATCH/setup/smoke1-train-local-a02/worker/completion.json` and
  `smoke1_baseline` referencing `$SCRATCH/setup/full-eval-a02/worker/completion.json`.
  They must be actual passed results bound to checkpoint-300 and its first 100 COCO
  pairs. No full-100 Smoke 1 judge, collection, upload or acceptance dependency is
  added. The fixed-caption arm does not require checkpoint-300.

The gate checks the actual completion schemas, runtime, source and artifact hashes,
native submission identity, setup's four-step/four-image evidence, exact checkpoint
markers, and the COCO baseline's checkpoint weight/config and manifest hashes.
Its own predecessors are read from canonical attempt paths with frozen-source and
output hashes. Summary honors `afterany`: failed predecessors do not prevent its
original summary command, but they prevent a passing result except for the spec's
explicit missing-ReCap exception. If a job never produced a completion receipt,
report it for root review; do not manufacture a passing or native-ID receipt.

## Runtime and outputs

`runtime_stage.py` is copied unchanged from PR40's `gpu_compute_smoke.py`. This
adapter calls **only `stage`**, with the original runtime core `54d535b`; it does not
call its optional GPU checks. PR45's lock matches that bundle. Staging shares the
node-local `/tmp/small-vlm-seed-runtime-data.lock`, is bounded by 900 s and the
remaining allocation time, and reuses only the matching verified bundle. Runtime
copy, hash and extraction counts are recorded in `runtime.json`. Python, uv and
CUDA come from `/tmp/small-vlm-seed-runtime`; compilation and temporary caches use
`/tmp/small-vlm-seed-jobs/<actual-native-id>/<attempt>/`. GPU workers check actual
visibility/type and refuse the two known Xid hosts/IPs/UUIDs before model loading.
This is launch validation, not an extra benchmark.

Inputs remain the original NAS checkpoints and benchmark roots. The chosen full
training corpus is irrelevant to these evaluation jobs; no 575-GB copy occurs.
The shell loads judge credentials only in the original-command child from the
external mode-600 token file. Raw API URLs/credential-like lines are redacted from
the persisted native log; no token is embedded in YAML, the gate or this checkout.

Each worker writes create-only `start.json`, `prior-gate.json`, `runtime.json`,
`original.log`, `result.json` when validation succeeds, and `completion.json` with
actual child exit/status, native IDs, source/artifact hashes and timings. Existing
owned outputs refuse execution. Original scores/captions timing TSVs and original
judge pass layouts are preserved. Native output validation does not replace the
README's final agreement calculation/collection/reporting.

For the COCO comparison use `aggregate.caption_token_weighted_nll[0]` (`correct`,
EOS excluded), with identical first-100 row keys, manifest and checkpoint hashes;
the allowed absolute difference from Smoke 1 is 0.01. Tier-A summaries must contain
COCO, ReCap and CAPEval with intervals, 100 images and three passes; merely creating
`tier_a.json` does not pass. If the original scores launcher fails specifically
because the ReCap manifest is absent after completing COCO, its nonzero child
status is preserved as `accepted_missing_recap`, with the omission explicit in the
summary. Other failures remain failures. Fixed passes each require 100 images,
zero failed images, 5,169 items and the exact response model. C spread is recorded;
above three points is reported on the PR, without inventing a new failure gate.

Once results exist, run the README's original collect commands and agreement
snippet, record native IDs/status manually, and complete review. No checkpoint is
returned by this evaluation-only experiment.
