---
id: 2026-10-14-p0-capeval-rejudge-2048
title: "[P0] P0.2 Re-judge fp32 captions three times and regenerate the precision controls at 2048"
# proposed -> approved -> running -> results -> done, or abandoned (docs/experiment-workflow.md)
status: proposed
owner: firstmate (svlm-campaign-linear)
# The agent that launches it once approved. The runner:<name> label on the Linear issue wins over this field; empty means tillicum, the captain's own agent (docs/experiment-workflow.md#runners).
runner: tillicum
question: With a 2048-token cap and three judge passes, how large are the fp32 CAPEval differences between the existing reference arms, and which survive judge noise?
pr: # full https:// URL once the PR is open
# Linear issue (e.g. SMA-12) where the captain discusses and approves; `new --from-linear`, `new --create-linear` or `link` fills it.
linear: SMA-12
# Becomes exp/sma-12-YYYY-MM-DD-slug when linked, so Linear's GitHub integration links the PR.
branch: exp/sma-12-2026-10-14-p0-capeval-rejudge-2048
# Full SHA the jobs run, recorded at approval. Later commits may only touch experiments/.
commit:
config: none (existing checkpoints)
launcher: devtools/eval_precision_control.slurm (MAX_NEW_TOKENS=2048) and devtools/eval_capeval_judge.slurm x3
# The cluster profile the jobs run on (docs/clusters/<name>.md); required once launched.
cluster:
# Absolute path on the runner's cluster, normally $VLM_RUNS_ROOT/<id>.
output_root: $VLM_RUNS_ROOT/2026-10-14-p0-capeval-rejudge-2048
gpu_budget: 4 MIG caption jobs x about 1 h, plus 3 judge passes per caption set (CPU, about 10 min of API each)
# The Slurm jobs (or, off Slurm, launch ids) whose completion finishes the run; move superseded jobs to the Log.
jobs: []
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
Runs on Tillicum (runner `tillicum`), short `--qos=debug` jobs on `gpu-h200-mig`.
Caption generation on MIG; the judge is CPU plus Azure OpenAI.
Design report: `/gpfs/projects/krishna/jiaweigu/firstmate/data/svlm-paper-exp-design/report.md` (sections cited below); summary: <https://linear.app/leonardo6/document/how-native-are-native-vlms-training-campaign-design-summary-a1125cf6377d>.

## Question and hypothesis

The 1024-token cap truncates about 20% of fp32 captions (B9), and one judge pass moves C and P by 1-2 points on identical captions (B11), so the single-pass 1024 numbers understate fp32 arms and cannot rank arms closer than about 3 points.
This resolves the open call SMA-5 (re-evaluate the four precision-control arms at 2048) and turns the fp32 references into baselines with a measured judge spread.
Builds on `svlm-fp32-caption-verdict` and `svlm-pixelumm-bug-audit` section 5.1.

## Design

### Units

| Unit                             | Checkpoint                                                                                                          | Captions               | Judge passes     |
| -------------------------------- | ------------------------------------------------------------------------------------------------------------------- | ---------------------- | ---------------- |
| control fp32                     | `/gpfs/scrubbed/jiawei/vision-distill-stage1/precision-controls-20261006/control/fp32/full/checkpoint-22667`        | regenerate at 2048     | 3                |
| conditional fp32                 | `/gpfs/scrubbed/jiawei/vision-distill-stage1/precision-controls-20261006/conditional/fp32/full/checkpoint-22667`    | regenerate at 2048     | 3                |
| control bf16                     | `/gpfs/scrubbed/jiawei/vision-distill-stage1/precision-controls-20261006/control/bf16_legacy/full/checkpoint-22667` | regenerate at 2048     | 3                |
| conditional bf16                 | precision-controls-20261006/conditional/bf16_legacy/full/checkpoint-22667                                           | regenerate at 2048     | 3                |
| direct CE / CE + distill fp32    | caption-direct-matched-fp32-20261007/{ce,distill}                                                                   | existing 2048 captions | 2 more (3 total) |
| external ARM-E, external SigLIP2 | the two external references                                                                                         | regenerate at 2048     | 3                |

Generation is greedy under the MATH SDPA backend, the repository default for CAPEval.

### Evaluation and decision rule

| Setting        | Value                                                                                                                                                                                          |
| -------------- | ---------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| Metrics        | CAPEval C, P, yes-rate; captions at the cap; looping captions                                                                                                                                  |
| CAPEval        | 300 images, `max_new_tokens=2048`, greedy, three judge passes; report the mean, the pass-to-pass spread, captions at the cap and looping captions per arm                                      |
| Primary metric | CAPEval P (precision), with C beside it                                                                                                                                                        |
| Decision rule  | a pairwise difference is reported as real only when the two-level CI (images, judge passes) excludes zero; the measured pass-to-pass spread becomes the judge-noise term every later spec uses |
| Statistics     | two-level paired bootstrap, 10,000 draws                                                                                                                                                       |

### Cost and placement

| Setting | Value                                                                 |
| ------- | --------------------------------------------------------------------- |
| GPU-h   | about 6 MIG-h (under 1 H200-equivalent hour)                          |
| API     | about 24 judge passes of about 10 min each                            |
| Where   | Tillicum `gpu-h200-mig`, `--qos=debug`; judge through the `api` shape |

### Code status

Names marked TBD-in-code are the planned names; the spec is updated to the landed names before its PR opens.

| Piece                                                                          | Owner                   | Status      |
| ------------------------------------------------------------------------------ | ----------------------- | ----------- |
| `devtools/eval_precision_control.slurm` with a 2048 cap                        | exists                  | main        |
| three judge passes as the launcher default (devtools/eval_capeval_judge.slurm) | svlm-campaign-eval-code | TBD-in-code |
| two-level CAPEval bootstrap helper                                             | svlm-campaign-eval-code | TBD-in-code |

## Run

Environment: cluster `tillicum` ([docs/clusters/tillicum.md](../../docs/clusters/tillicum.md)), venv `small-vlm-t214` (torch 2.14.1, transformers 5.19.0), modules `gcc/13.4.0 cuda/13.0.0`, account `video`, `gpu-h200-mig` slices under `--qos=debug`.

```bash
ROOT=$VLM_RUNS_ROOT/2026-10-14-p0-capeval-rejudge-2048; export VLM_LOG_DIR=$ROOT/logs
EVAL=$(MAX_NEW_TOKENS=2048 devtools/submit.sh eval --parsable --qos=debug devtools/eval_precision_control.slurm <ckpt> $ROOT/<name>)
for PASS in 1 2 3; do
  CAPTIONS=$ROOT/<name>/capeval-captions.json MODEL_NAME=2026-10-14-p0-capeval-rejudge-2048-<name> OUTPUT_DIR=$ROOT/<name>/judge-$PASS \
    devtools/submit.sh api --parsable --dependency=afterok:$EVAL devtools/eval_capeval_judge.slurm
done
```

Smoke check before approval: not run yet; it runs once the TBD-in-code pieces land.

## Expected outputs

- `<output_root>/<name>/capeval-captions.json`
- `<output_root>/<name>/judge-{1,2,3}/`

## Evaluation plan

The metrics, checkpoints, primary metric and decision rule are in the Design section's evaluation table, fixed before launch as the workflow requires.
Results use `experiments.py collect` for evaluation outputs and `checkpoint_return.py upload` for checkpoints.

## Results

Filled at the results stage.

## Log

- 2026-10-14: proposed by firstmate (svlm-campaign-linear) from the approved design report (section 14 decisions and the captain's two conditions); code pieces marked TBD-in-code are being built by svlm-campaign-train-code and svlm-campaign-eval-code.
