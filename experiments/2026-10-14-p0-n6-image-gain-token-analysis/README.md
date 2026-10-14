---
id: 2026-10-14-p0-n6-image-gain-token-analysis
title: "[P0] N6 first test: where the native model's per-token deficit sits relative to the encoder's image gain"
# proposed -> approved -> running -> results -> done, or abandoned (docs/experiment-workflow.md)
status: proposed
owner: firstmate (svlm-campaign-linear)
# The agent that launches it once approved. The runner:<name> label on the Linear issue wins over this field; empty means tillicum, the captain's own agent (docs/experiment-workflow.md#runners).
runner: tillicum
question: Does a native model's per-token caption-CE deficit, relative to an encoder model, concentrate on the tokens whose prediction depends most on the image?
pr: # full https:// URL once the PR is open
# Linear issue (e.g. SMA-12) where the captain discusses and approves; `new --from-linear`, `new --create-linear` or `link` fills it.
linear: SMA-18
# Becomes exp/sma-12-YYYY-MM-DD-slug when linked, so Linear's GitHub integration links the PR.
branch: exp/sma-18-2026-10-14-p0-n6-image-gain-token-analysis
# Full SHA the jobs run, recorded at approval. Later commits may only touch experiments/.
commit:
config: none (existing checkpoints)
launcher: per-token gain scorer (TBD-in-code)
# The cluster profile the jobs run on (docs/clusters/<name>.md); required once launched.
cluster:
# Absolute path on the runner's cluster, normally $VLM_RUNS_ROOT/<id>.
output_root: $VLM_RUNS_ROOT/2026-10-14-p0-n6-image-gain-token-analysis
gpu_budget: about 3 MIG-h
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

# [P0] N6 first test: where the native model's per-token deficit sits relative to the encoder's image gain

**Phase 0, approved in the design report's section 14 (decision 1).**
Analysis only: no training, existing checkpoints, MIG slices and judge API calls.
Runs on Tillicum (runner `tillicum`), short `--qos=debug` jobs on `gpu-h200-mig`.
Design report: `/gpfs/projects/krishna/jiaweigu/firstmate/data/svlm-paper-exp-design/report.md` (sections cited below); summary: <https://linear.app/leonardo6/document/how-native-are-native-vlms-training-campaign-design-summary-a1125cf6377d>.

## Question and hypothesis

After training, text-only caption CE is only 0.1-0.2 nats/token above image-conditioned CE in native models, so most caption tokens are predictable from the language prior and carry little gradient toward the image.
If the native deficit sits on the tokens with high image gain under the encoder teacher, weighting the caption loss by that gain (N6 full, Phase 1b) targets exactly what the native model misses.

## Design

### Units

| Role    | Checkpoint                                                                                                                                                                                            | Per-token quantity                                                        |
| ------- | ----------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- | ------------------------------------------------------------------------- |
| teacher | external SigLIP2 reference (`/gpfs/scrubbed/jiawei/vision-distill-stage1/caption-qwen3-0.6b-siglip2-so400m-naflex-1m/checkpoint-22667`); the E1.1 X-sig seed-42 checkpoint replaces it once it exists | image gain = log p(token \| right image) - log p(token \| shuffled image) |
| native  | fp32 ARM-E control (`/gpfs/scrubbed/jiawei/vision-distill-stage1/precision-controls-20261006/control/fp32/full/checkpoint-22667`)                                                                     | deficit = teacher log p - native log p, right image                       |

Data: 50,000 encoder-recap samples outside the first 1.33M of the seed-42 order (held out from every Phase-1 run).

### Evaluation and decision rule

| Setting        | Value                                                                                                 |
| -------------- | ----------------------------------------------------------------------------------------------------- |
| Primary metric | share of the total native deficit carried by the top 20% of tokens by teacher image gain              |
| Decision rule  | a share above 50% (more than 2.5x its token share) funds N6 full at Gate A; a share near 20% drops it |
| Statistics     | bootstrap over samples                                                                                |

### Cost and placement

| Setting | Value                                  |
| ------- | -------------------------------------- |
| GPU-h   | about 3 MIG-h                          |
| Where   | Tillicum `gpu-h200-mig`, `--qos=debug` |

### Code status

Pieces marked TBD-in-code are not committed yet; pieces on a sibling branch are named as committed there, and the spec is checked against main before its PR opens.

| Piece                                   | Owner                   | Status      |
| --------------------------------------- | ----------------------- | ----------- |
| per-token image-gain and deficit scorer | svlm-campaign-eval-code | TBD-in-code |

## Run

Environment: cluster `tillicum` ([docs/clusters/tillicum.md](../../docs/clusters/tillicum.md)), venv `small-vlm-t214` (torch 2.14.1, transformers 5.19.0), modules `gcc/13.4.0 cuda/13.0.0`, account `video`, `gpu-h200-mig` slices under `--qos=debug`.

```bash
# two MIG debug jobs (teacher pass, native pass) and a CPU summary (TBD-in-code)
```

Smoke check before approval: not run yet; the runner runs it once the code named here is on main and records the job ids here.

## Expected outputs

- `<output_root>/tokens.parquet` (per-token gain and deficit)
- `<output_root>/summary.json`

## Evaluation plan

The metrics, checkpoints, primary metric and decision rule are in the Design section's evaluation table, fixed before launch as the workflow requires.
Results use `experiments.py collect` for evaluation outputs and `checkpoint_return.py upload` for checkpoints.

## Results

Filled at the results stage.

## Log

- 2026-10-14: proposed by firstmate (svlm-campaign-linear) from the approved design report (section 14 decisions and the captain's two conditions); code pieces marked TBD-in-code are being built by svlm-campaign-train-code and svlm-campaign-eval-code.
