---
id: 2026-10-14-p0-capeval-rejudge-2048
title: "[P0] P0.2 Re-judge fp32 captions three times and regenerate the precision controls at 2048"
# proposed -> approved -> running -> results -> done, or abandoned (docs/experiment-workflow.md)
status: approved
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
result: # one line, filled at the results stage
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

Filled at the results stage.

## Log

- 2026-10-14: proposed by firstmate (svlm-campaign-linear) from the approved design report (section 14 decisions and the captain's two conditions); code pieces marked TBD-in-code are being built by svlm-campaign-train-code and svlm-campaign-eval-code.
- 2026-10-14: firstmate (svlm-p0-rejudge) moved the run onto tier A (main 6b8e06b), filled in the commands and the smoke evidence, and judges all four existing fp32 sets three times afresh instead of adding two passes to the direct pair; the captain approved running P0.1 and P0.2 with the factorial ("可以, 我们跑因子实验, 和 smoke 并行跑, 你这些实验 approved 一下"), recorded here once Linear shows Approved; jobs run under QoS `normal` instead of `debug` per firstmate's instruction.
- 2026-10-14: SMA-12 Approved in Linear; `sync` recorded commit 9f1627a; from a checkout at that commit `run.sh regenerate` submitted tier A for six checkpoints (361089-361112) and `run.sh rejudge` the three-pass judges of the four existing sets (361114-361117). The existing sets' caption stats: at the cap 60 / 55 (fp32 control / conditional, 1024) and 17 / 26 (direct CE / distill, 2048), matching the earlier counts.
- 2026-10-14: judge jobs 361116 (direct-distill-2048) and 361117 (conditional-fp32-1024) failed on one Azure 408 timeout each during pass 1; resubmitted once from the approved checkout as 361129 and 361130, which resume the unfinished pass.
- 2026-10-14: judge jobs 361114 (direct-ce-2048) and 361115 (control-fp32-1024) finished pass 1 and failed in pass 2 on one Azure 408 timeout each; resubmitted from the approved checkout as 361149 and 361150. `eval_capeval_judge.py` treats 408 as fatal instead of retrying it like 429 and 5xx; the fix goes to main separately (fm/svlm-p0-rejudge), since a code change here would need a new approval and only the retry policy is affected.
- 2026-10-14: caption jobs 361090 (external-siglip2-2048, 214 of 300 captions) and 361098 (conditional-fp32-2048, 283 of 300) were cancelled together on node g024 at 22:26, inside their 4 h limit, so their judges 361091 and 361099 and summaries 361092 and 361100 never ran; those four were cancelled on 2026-10-16.
- 2026-10-16: from a checkout whose code matches the approved commit (later commits touch only experiments/), the two caption jobs were resubmitted as 362549 and 362552 (the caption script resumes from the partial file), with judges 362550 and 362553 and summaries 362551 and 362554; control-fp32-2048, control-bf16-2048, conditional-bf16-2048 and external-arm-e-2048 finished and were collected.
