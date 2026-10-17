---
id: 2026-10-14-p0-capeval-rejudge-2048
title: "[P0] P0.2 Re-judge fp32 captions three times and regenerate the precision controls at 2048"
# proposed -> approved -> running -> results -> done, or abandoned (docs/experiment-workflow.md)
status: results
owner: firstmate (svlm-campaign-linear)
# The agent that launches it once approved. The runner:<name> label on the Linear issue wins over this field; empty means tillicum, the captain's own agent (docs/experiment-workflow.md#runners).
runner: tillicum
question: With a 2048-token cap and three judge passes, how large are the fp32 CAPEval differences between the existing reference arms, and which survive judge noise?
pr: https://github.com/leo1oel/small-vlm/pull/49
# Linear issue (e.g. SMA-12) where the captain discusses and approves; `new --from-linear`, `new --create-linear` or `link` fills it.
linear: SMA-12
# Becomes exp/sma-12-YYYY-MM-DD-slug when linked, so Linear's GitHub integration links the PR.
branch: exp/sma-12-2026-10-14-p0-capeval-rejudge-2048
# Full SHA the jobs run, recorded at approval. Later commits may only touch experiments/.
commit: 9f1627ae2caf01ea1e1501c66cf2fff8d0ffed96
config: none (existing checkpoints)
launcher: experiments/2026-10-14-p0-capeval-rejudge-2048/run.sh (devtools/eval_tier_a.sh per regenerated checkpoint; devtools/eval_capeval_judge.slurm, 3 passes, per existing caption set; devtools/eval_stats.py)
# The cluster profile the jobs run on (docs/clusters/<name>.md); required once launched.
cluster: tillicum
# Absolute path on the runner's cluster, normally $VLM_RUNS_ROOT/<id>.
output_root: $VLM_RUNS_ROOT/2026-10-14-p0-capeval-rejudge-2048
gpu_budget: 12 MIG jobs (tier-A scores and captions for 6 checkpoints, about 1-1.5 h each for the captions), about 12 MIG-h or 1.7 H200-equivalent h; 30 judge passes on the API shape (no GPU)
# The Slurm jobs (or, off Slurm, launch ids) whose completion finishes the run; move superseded jobs to the Log.
jobs:
  - {id: 361089, arm: external-siglip2-2048, kind: eval}  # scores
  - {id: 361093, arm: control-fp32-2048, kind: eval}  # scores
  - {id: 361094, arm: control-fp32-2048, kind: eval}  # captions
  - {id: 361095, arm: control-fp32-2048, kind: judge}  # judge
  - {id: 361096, arm: control-fp32-2048, kind: eval}  # summary
  - {id: 361097, arm: conditional-fp32-2048, kind: eval}  # scores
  - {id: 361101, arm: conditional-bf16-2048, kind: eval}  # scores
  - {id: 361102, arm: conditional-bf16-2048, kind: eval}  # captions
  - {id: 361103, arm: conditional-bf16-2048, kind: judge}  # judge
  - {id: 361104, arm: conditional-bf16-2048, kind: eval}  # summary
  - {id: 361105, arm: external-arm-e-2048, kind: eval}  # scores
  - {id: 361106, arm: external-arm-e-2048, kind: eval}  # captions
  - {id: 361107, arm: external-arm-e-2048, kind: judge}  # judge
  - {id: 361108, arm: external-arm-e-2048, kind: eval}  # summary
  - {id: 361109, arm: control-bf16-2048, kind: eval}  # scores
  - {id: 361110, arm: control-bf16-2048, kind: eval}  # captions
  - {id: 361111, arm: control-bf16-2048, kind: judge}  # judge
  - {id: 361112, arm: control-bf16-2048, kind: eval}  # summary
  - {id: 361149, arm: direct-ce-2048, kind: judge}
  - {id: 361150, arm: control-fp32-1024, kind: judge}
  - {id: 361129, arm: direct-distill-2048, kind: judge}
  - {id: 361130, arm: conditional-fp32-1024, kind: judge}
  - {id: 362549, arm: external-siglip2-2048, kind: eval}  # captions (resumes 361090)
  - {id: 362550, arm: external-siglip2-2048, kind: judge}  # judge
  - {id: 362551, arm: external-siglip2-2048, kind: eval}  # summary
  - {id: 362552, arm: conditional-fp32-2048, kind: eval}  # captions (resumes 361098)
  - {id: 362553, arm: conditional-fp32-2048, kind: judge}  # judge
  - {id: 362554, arm: conditional-fp32-2048, kind: eval}  # summary
#  - {id: 123456, arm: baseline, kind: train}
result: "3 judge passes at a 2048 cap: fp32 control P 39.96, conditional reader +5.15 P [+2.34, +7.96], external ARM-E +3.77 P [+0.84, +6.68] over the control; direct pair and the 2048-vs-1024 cap differ in neither C nor P; P pass spread median 0.79, max 3.02"
tldr:
  question: With longer captions (2048 tokens) and three judge passes, how big are the real fp32 caption-quality (CAPEval) gaps between our reference models, and which ones survive judge noise?
  answer: "Judge noise is about 1 precision point per pass (up to 3), and the old 1024-token cap did not bias scores. In fp32 the native model trails the external ARM-E reference by only 3.8 precision points [0.8, 6.7], not the 24 the bf16 runs showed; the separate reader adds 5.2 points [2.3, 8.0]; CE versus CE plus distillation no longer differ."
  meaning: "The paper's 'optic aphasia' gap shrinks from 24 to about 4 precision points but stays real. Existing 1024-cap numbers stay usable, and every later caption evaluation should use three judge passes and treat about 1 point as noise."
  needs_decision:
  progress:
  eta:
  setup:
    Kind: analysis of existing checkpoints, no training
    Checkpoints: "8 existing Qwen3-0.6B captioners (22,667 steps each): native control and conditional reader in fp32 and bf16, direct CE and CE + distillation, external ARM-E and external SigLIP2 references"
    Eval set: "CAPEval, 300 images, greedy captions up to 2048 tokens; the fp32 control and reader also at 1024 to test the cap"
    Judge: 3 passes per arm; two-level bootstrap over images and passes, 10,000 draws
    Compute: "Tillicum MIG slices, about 12 MIG-h (1.7 H200-h), plus 30 API judge passes"
# Checkpoints the runner uploads to Azure for later analysis (devtools/checkpoint_return.py): always the final one of every run, plus these steps; optimizer: true adds optimizer and resume state.
return_checkpoints: {steps: [], optimizer: false}
# W&B (project small-vlm, group = id; runs are named <id>/<arm>): `experiments.py wandb <id>` and `sync` fill runs with each arm's run URL; report is an optional W&B report URL.
wandb:
  runs: {}
  report:
---

# [P0] P0.2 Re-judge fp32 captions three times and regenerate the precision controls at 2048

**Phase 0, approved in the design report's section 14 (decision 1).**
Analysis only: no training, existing checkpoints, MIG slices and judge API calls.
Runs on Tillicum (runner `tillicum`): generation on `gpu-h200-mig` under QoS `normal` (the debug slot is shared by several workers), the judge on the `api` shape with no GPU.
Design report: `/gpfs/projects/krishna/jiaweigu/firstmate/data/svlm-paper-exp-design/report.md` (sections cited below); summary: <https://linear.app/leonardo6/document/how-native-are-native-vlms-training-campaign-design-summary-a1125cf6377d>.

## Question and hypothesis

The 1024-token cap truncates about 20% of fp32 captions (B9), and one judge pass moves C and P by 1-2 points on identical captions (B11), so the single-pass 1024 numbers understate fp32 arms and cannot rank arms closer than about 3 points.
This resolves the open call SMA-5 (re-evaluate the four precision-control arms at 2048) and turns the fp32 references into baselines with a measured judge spread.
Builds on `svlm-fp32-caption-verdict` and `svlm-pixelumm-bug-audit` section 5.1.

## Design

### Units

Checkpoints are `checkpoint-22667` under `/gpfs/scrubbed/jiawei/vision-distill-stage1/`.

| Arm (eval dir)        | Checkpoint                                                 | Captions                                             | Judge passes |
| --------------------- | ---------------------------------------------------------- | ---------------------------------------------------- | ------------ |
| control-fp32-2048     | `precision-controls-20261006/control/fp32/full`            | regenerate at 2048 (tier A)                          | 3            |
| conditional-fp32-2048 | `precision-controls-20261006/conditional/fp32/full`        | regenerate at 2048 (tier A)                          | 3            |
| control-bf16-2048     | `precision-controls-20261006/control/bf16_legacy/full`     | regenerate at 2048 (tier A)                          | 3            |
| conditional-bf16-2048 | `precision-controls-20261006/conditional/bf16_legacy/full` | regenerate at 2048 (tier A)                          | 3            |
| external-arm-e-2048   | `caption-external-arm-e-encoder-20260830/trainable-full`   | regenerate at 2048 (tier A)                          | 3            |
| external-siglip2-2048 | `caption-qwen3-0.6b-siglip2-so400m-naflex-1m`              | regenerate at 2048 (tier A)                          | 3            |
| control-fp32-1024     | `precision-controls-20261006/control/fp32/full`            | existing 1024 captions (`.../control/fp32/eval`)     | 3 new        |
| conditional-fp32-1024 | `precision-controls-20261006/conditional/fp32/full`        | existing 1024 captions (`.../conditional/fp32/eval`) | 3 new        |
| direct-ce-2048        | `caption-direct-matched-fp32-20261007/ce/full`             | existing 2048 captions (`.../ce/eval-2048`)          | 3 new        |
| direct-distill-2048   | `caption-direct-matched-fp32-20261007/distill/full`        | existing 2048 captions (`.../distill/eval-2048`)     | 3 new        |

Every existing fp32 caption set gets three fresh passes, so all arms are judged by the same deployment in the same window; the original single passes stay where they are and are cited only as history.
Generation is greedy under the MATH SDPA backend at a 2048 cap, the tier-A default; tier A also scores COCO-1000 (caption-token NLL) and ReCap-256 for the six regenerated checkpoints, which come for free in the same jobs.
The comparisons, each `b - a`, are in [comparisons.json](comparisons.json): the reader effect in fp32 (R1), fp32 vs bf16_legacy storage (R2, R3), external ARM-E vs the native fp32 arms (R4, R5), SigLIP2 vs ARM-E features (R6), the direct pair (R7), distilled vs raw-patch native (R8), and the 2048 vs 1024 cap on identical checkpoints (K1, K2).

### Evaluation and decision rule

| Setting        | Value                                                                                                                                                                                                                                   |
| -------------- | --------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| Metrics        | CAPEval C, P, yes-rate; captions at the cap; looping captions                                                                                                                                                                           |
| CAPEval        | 300 images, `max_new_tokens=2048`, greedy, three judge passes; report the mean, the pass-to-pass spread, captions at the cap and looping captions per arm                                                                               |
| Primary metric | CAPEval P (precision), with C beside it                                                                                                                                                                                                 |
| Decision rule  | a pairwise difference is reported as real only when the two-level CI (images, judge passes) excludes zero; the measured pass-to-pass spread becomes the judge-noise term every later spec uses                                          |
| Statistics     | two-level paired bootstrap, 10,000 draws (`eval_stats.py compare`); cap and loop counts from `eval_stats.py caption-stats` (at the cap: re-tokenized length at least 99.5% of the cap; looping: a word 12-gram occurs at least 5 times) |

### Cost and placement

| Setting | Value                                                                                   |
| ------- | --------------------------------------------------------------------------------------- |
| GPU-h   | about 12 MIG-h (6 caption jobs of 1-1.5 h, 6 scoring jobs), about 1.7 H200-equivalent h |
| API     | 30 judge passes of about 10 min each                                                    |
| Where   | Tillicum `gpu-h200-mig` under QoS `normal`; judge through the `api` shape (no GPU)      |

### Code status

| Piece                                                                                       | Status  |
| ------------------------------------------------------------------------------------------- | ------- |
| tier A at a 2048 cap with three judge passes (`devtools/eval_tier_a.sh`)                    | main    |
| three judge passes as the launcher default (`devtools/eval_capeval_judge.slurm`, `PASSES`)  | main    |
| two-level CAPEval bootstrap, cap and loop counts (`devtools/eval_stats.py`)                 | main    |
| per-arm and paired tables ([tables.py](tables.py)) and the launch script ([run.sh](run.sh)) | this PR |

## Run

Environment: cluster `tillicum` ([docs/clusters/tillicum.md](../../docs/clusters/tillicum.md)), venv `small-vlm-t214` (torch 2.14.1, transformers 5.19.0), modules `gcc/13.4.0 cuda/13.0.0`, account `video`, `gpu-h200-mig` slices under QoS `normal`.
From a checkout at `commit`, which stays there until every judge job has started:

```bash
E=experiments/2026-10-14-p0-capeval-rejudge-2048
$E/run.sh regenerate  # per checkpoint: devtools/eval_tier_a.sh <ckpt> $ROOT/<arm>-2048 --name <id>-<arm>-2048 --time=04:00:00
$E/run.sh rejudge     # per existing set: copy captions, caption-stats, eval_capeval_judge.slurm (3 passes)
# after every job completed:
$E/run.sh summary     # eval_stats.py summarize per arm, compare per comparison, tables.py -> $ROOT/summary.md
```

`ROOT` is `$VLM_RUNS_ROOT/2026-10-14-p0-capeval-rejudge-2048`.

Smoke check before approval (2026-10-14):

- `LIMIT=2 PASSES=2 devtools/eval_tier_a.sh` on the external SigLIP2 checkpoint, the one with the least history (jobs 361054 scores, 361055 captions, 361056 judge, 361057 summary; MIG under QoS normal, judge on the `api` shape): all four completed, writing `coco1000.json`, `recap256.jsonl`, captions at 2048 with `capeval-caption-stats.json`, `judge/pass-{1,2}/` and `tier_a.json`.
    The SigLIP2 checkpoint uses the newline terminal, so its COCO-1000 numbers cover all tokens; the table marks such arms.
- A three-pass-style judge smoke on the existing fp32 control captions (`LIMIT=2`, job 361040) completed.
- `eval_stats.py compare` and `tables.py` render the per-arm and paired tables from those outputs.

## Expected outputs

- `<output_root>/<arm>/capeval-captions.json`, `capeval-caption-stats.json`, `judge/pass-{1,2,3}/`, `tier_a.json`
- regenerated arms also `coco1000.json` and `recap256.jsonl`
- `<output_root>/compare/<comparison>.json` and `<output_root>/summary.md`

## Evaluation plan

The metrics, checkpoints, primary metric and decision rule are in the Design section's evaluation table, fixed before launch as the workflow requires.
Results use `experiments.py collect` for evaluation outputs and `checkpoint_return.py upload` for checkpoints.

## Results

With three judge passes and a 2048 cap, the fp32 native ARM-E control reaches P 39.96 and the fp32 conditional reader P 45.11; the reader's precision gain (+5.15) and the external ARM-E arm's edge over the native control (+3.77 P) both survive judge noise, the direct CE + distill pair differs in neither C nor P, and raising the cap from 1024 to 2048 changes neither metric.
Full per-arm and paired tables: [results/summary.md](results/summary.md); per-arm scores, captions, caption stats and the three judge passes in `results/<arm>/`, paired bootstraps in [results/compare/](results/compare/).

| Arm                   | Cap  | C mean [two-level CI] | C spread | P mean [two-level CI] | P spread | Yes-rate | At cap | Looping |
| --------------------- | ---- | --------------------- | -------- | --------------------- | -------- | -------- | ------ | ------- |
| control-fp32-2048     | 2048 | 41.12 [38.64, 43.63]  | 0.64     | 39.96 [37.19, 42.88]  | 0.54     | 16.43    | 34     | 45      |
| conditional-fp32-2048 | 2048 | 42.59 [40.25, 44.98]  | 0.37     | 45.11 [42.27, 48.02]  | 0.52     | 19.21    | 31     | 50      |
| control-bf16-2048     | 2048 | 28.94 [26.39, 31.61]  | 1.36     | 19.11 [16.87, 21.52]  | 1.04     | 5.53     | 13     | 21      |
| conditional-bf16-2048 | 2048 | 33.52 [31.24, 35.89]  | 1.33     | 38.41 [35.44, 41.43]  | 1.12     | 12.87    | 25     | 44      |
| external-arm-e-2048   | 2048 | 39.98 [37.48, 42.51]  | 2.35     | 43.73 [40.57, 46.83]  | 2.33     | 17.47    | 31     | 63      |
| external-siglip2-2048 | 2048 | 52.24 [50.09, 54.38]  | 0.65     | 67.88 [65.95, 69.82]  | 0.43     | 35.46    | 37     | 71      |
| direct-ce-2048        | 2048 | 29.76 [27.11, 32.48]  | 1.60     | 22.19 [19.84, 24.83]  | 1.32     | 6.60     | 17     | 21      |
| direct-distill-2048   | 2048 | 32.69 [29.76, 35.70]  | 0.50     | 22.89 [20.42, 25.66]  | 0.51     | 7.48     | 26     | 28      |
| control-fp32-1024     | 1024 | 41.59 [39.00, 44.13]  | 3.15     | 39.60 [36.73, 42.48]  | 3.02     | 16.45    | 60     | 42      |
| conditional-fp32-1024 | 1024 | 43.28 [40.89, 45.72]  | 0.24     | 44.44 [41.73, 47.19]  | 0.34     | 19.24    | 55     | 49      |

Spread is the max minus min of the three passes; at cap is a re-tokenized length of at least 99.5% of the cap, looping a word 12-gram occurring at least 5 times (300 captions per arm).

| Comparison (b - a)                                   | dC [two-level CI]      | dP [two-level CI]       | CI excludes zero |
| ---------------------------------------------------- | ---------------------- | ----------------------- | ---------------- |
| R1 fp32 conditional reader - fp32 control            | +1.47 [-1.02, +3.92]   | +5.15 [+2.34, +7.96]    | P                |
| R2 fp32 control - bf16_legacy control                | +12.18 [+9.07, +15.29] | +20.85 [+17.57, +24.13] | C, P             |
| R3 fp32 conditional - bf16_legacy conditional        | +9.07 [+6.42, +11.62]  | +6.70 [+3.49, +9.92]    | C, P             |
| R4 external ARM-E - fp32 control                     | -1.14 [-3.96, +1.66]   | +3.77 [+0.84, +6.68]    | P                |
| R5 external ARM-E - fp32 conditional reader          | -2.60 [-5.45, +0.18]   | -1.38 [-4.61, +1.75]    | neither          |
| R6 external SigLIP2 - external ARM-E                 | +12.25 [+9.55, +14.85] | +24.15 [+21.07, +27.24] | C, P             |
| R7 direct CE + distill - direct CE                   | +2.94 [-0.36, +6.42]   | +0.70 [-2.18, +3.58]    | neither          |
| R8 fp32 control - direct CE (distilled vs raw-patch) | +11.36 [+8.22, +14.53] | +17.77 [+14.67, +20.82] | C, P             |
| K1 fp32 control, cap 2048 - 1024                     | -0.47 [-2.44, +1.39]   | +0.36 [-1.43, +2.33]    | neither          |
| K2 fp32 conditional reader, cap 2048 - 1024          | -0.70 [-2.28, +0.89]   | +0.67 [-1.01, +2.35]    | neither          |

What this changes in the draft and the design report:

- **Judge noise (B11).** The pass-to-pass spread is 0.24-3.15 C and 0.34-3.02 P, with a median of 0.79 P; eight of ten arms have a P spread under 1.4 points, and two (external ARM-E, the fp32 control's 1024 set) reach 2.3-3.0. Later specs should carry about 1 point of judge noise per pass and keep three passes, since one pass can move an arm by 3.
- **The 1024 cap (B9) does not bias C or P.** Regenerating at 2048 halves the captions at the cap (60 to 34, 55 to 31) but moves C and P by under 0.7 points with intervals across zero (K1, K2); the "fp32 understated by the cap" reading is withdrawn, and existing 1024-cap numbers stay usable as point estimates.
- **"Optic aphasia" headline (P 20.71 native vs 45.09 external).** In fp32 the native control is at P 39.96 and the matched-feature external ARM-E arm at 43.73: the external edge shrinks from 24 to 3.8 points but its interval still excludes zero (R4), while C does not differ. Design-report reading 1 ("the external arm's 5-point edge comes from the bf16 bug") becomes "a 3.8-point P edge survives in fp32 and judge noise", still from the unmatched external run (B2).
- **Separate W_O reader.** The fp32 reader adds +5.15 P [+2.34, +7.96] at 2048 (+4.84 at 1024, `compare/S1-reader-1024.json`) and no C; the design report's "about 6 points" becomes about 5, confirmed at 2048 with three passes (one seed). The reader matches the external ARM-E arm (R5, neither metric).
- **Direct pair.** CE + distillation vs CE now differs in neither metric: the earlier single-pass +3.3 C [+0.2, +6.6] does not survive judge noise (+2.94 [-0.36, +6.42]), and the old "distillation lowers precision" verdict stays withdrawn (dP +0.70).
- **Large gaps hold.** fp32 vs bf16_legacy storage (+20.85 P control, +6.70 P conditional), distilled vs raw-patch native (+17.77 P) and SigLIP2 vs ARM-E features (+24.15 P, SigLIP2 at P 67.88) are all far outside judge noise.
- **New reference number.** External SigLIP2-so400m had no CAPEval in the audits; at 2048 with three passes it scores C 52.24 / P 67.88, with the most looping captions (71 of 300).

Checks: the regenerated arms' ReCap-256 shuffled gaps reproduce the design report's section 4 values (fp32 control +0.250, conditional +0.328, external ARM-E +0.257, SigLIP2 +0.571), and their caption-token COCO-1000 shuffle gaps match SMA-11's within 0.001 (0.735, 0.914, 0.829); the four existing caption sets' at-cap counts match their earlier records.
Caveats: one seed per arm; the comparisons are not matched runs (section 3.1 of the design report), the external arms in particular (B2); judge passes are one deployment in one window; two caption jobs were cancelled by the node and resumed from their partial files, so those two sets mix two jobs' greedy outputs on identical code.

## Log

- 2026-10-14: proposed by firstmate (svlm-campaign-linear) from the approved design report (section 14 decisions and the captain's two conditions); code pieces marked TBD-in-code are being built by svlm-campaign-train-code and svlm-campaign-eval-code.
- 2026-10-14: firstmate (svlm-p0-rejudge) moved the run onto tier A (main 6b8e06b), filled in the commands and the smoke evidence, and judges all four existing fp32 sets three times afresh instead of adding two passes to the direct pair; the captain approved running P0.1 and P0.2 with the factorial ("可以, 我们跑因子实验, 和 smoke 并行跑, 你这些实验 approved 一下"), recorded here once Linear shows Approved; jobs run under QoS `normal` instead of `debug` per firstmate's instruction.
- 2026-10-14: SMA-12 Approved in Linear; `sync` recorded commit 9f1627a; from a checkout at that commit `run.sh regenerate` submitted tier A for six checkpoints (361089-361112) and `run.sh rejudge` the three-pass judges of the four existing sets (361114-361117). The existing sets' caption stats: at the cap 60 / 55 (fp32 control / conditional, 1024) and 17 / 26 (direct CE / distill, 2048), matching the earlier counts.
- 2026-10-14: judge jobs 361116 (direct-distill-2048) and 361117 (conditional-fp32-1024) failed on one Azure 408 timeout each during pass 1; resubmitted once from the approved checkout as 361129 and 361130, which resume the unfinished pass.
- 2026-10-14: judge jobs 361114 (direct-ce-2048) and 361115 (control-fp32-1024) finished pass 1 and failed in pass 2 on one Azure 408 timeout each; resubmitted from the approved checkout as 361149 and 361150. `eval_capeval_judge.py` treats 408 as fatal instead of retrying it like 429 and 5xx; the fix goes to main separately (fm/svlm-p0-rejudge), since a code change here would need a new approval and only the retry policy is affected.
- 2026-10-14: caption jobs 361090 (external-siglip2-2048, 214 of 300 captions) and 361098 (conditional-fp32-2048, 283 of 300) were cancelled together on node g024 at 22:26, inside their 4 h limit, so their judges 361091 and 361099 and summaries 361092 and 361100 never ran; those four were cancelled on 2026-10-16.
- 2026-10-16: from a checkout whose code matches the approved commit (later commits touch only experiments/), the two caption jobs were resubmitted as 362549 and 362552 (the caption script resumes from the partial file), with judges 362550 and 362553 and summaries 362551 and 362554; control-fp32-2048, control-bf16-2048, conditional-bf16-2048 and external-arm-e-2048 finished and were collected.
- 2026-10-17: 362549-362554 completed (resumed captions, judges, summaries); `run.sh summary` ran as a CPU Slurm job, and all ten arms and the comparisons are collected; Results filled.
