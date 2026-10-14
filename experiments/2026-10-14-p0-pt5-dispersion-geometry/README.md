---
id: 2026-10-14-p0-pt5-dispersion-geometry
title: "[P0] PT5 Cosine dispersion, effective dimension and norm spread along depth"
# proposed -> approved -> running -> results -> done, or abandoned (docs/experiment-workflow.md)
status: proposed
owner: firstmate (svlm-campaign-linear)
# The agent that launches it once approved. The runner:<name> label on the Linear issue wins over this field; empty means tillicum, the captain's own agent (docs/experiment-workflow.md#runners).
runner: tillicum
question: Do native image rows and visual messages sit far from the text rows' cosine dispersion and norm spread at the reading layers, while external arms after the connector sit close?
pr: # full https:// URL once the PR is open
# Linear issue (e.g. SMA-12) where the captain discusses and approves; `new --from-linear`, `new --create-linear` or `link` fills it.
linear: SMA-15
# Becomes exp/sma-12-YYYY-MM-DD-slug when linked, so Linear's GitHub integration links the PR.
branch: exp/sma-15-2026-10-14-p0-pt5-dispersion-geometry
# Full SHA the jobs run, recorded at approval. Later commits may only touch experiments/.
commit:
config: none (existing checkpoints)
launcher: geometry script from svlm-campaign-eval-code (TBD-in-code)
# The cluster profile the jobs run on (docs/clusters/<name>.md); required once launched.
cluster:
# Absolute path on the runner's cluster, normally $VLM_RUNS_ROOT/<id>.
output_root: $VLM_RUNS_ROOT/2026-10-14-p0-pt5-dispersion-geometry
gpu_budget: about 2 MIG-h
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

# [P0] PT5 Cosine dispersion, effective dimension and norm spread along depth

**Phase 0, approved in the design report's section 14 (decision 1).**
Analysis only: no training, existing checkpoints, MIG slices and judge API calls.
Runs on Tillicum (runner `tillicum`), short `--qos=debug` jobs on `gpu-h200-mig`.
Design report: `/gpfs/projects/krishna/jiaweigu/firstmate/data/svlm-paper-exp-design/report.md` (sections cited below); summary: <https://linear.app/leonardo6/document/how-native-are-native-vlms-training-campaign-design-summary-a1125cf6377d>.

## Question and hypothesis

2610.18598 (PORTAL) shows that what matters to a normalized language model is the spread of token directions: cosine dispersion omega, effective dimension and norm spread kappa; PORTAL moves CLIP patches from omega 0.23 to about 0.10, toward text embeddings' 0.05.
If native image rows and messages are far from the text rows at the reading layers, the draft's "messages are too weak" finding (and the norm-discrepancy result of 2512.08374) gets a geometric footing.
The same measurement runs later on every E1.1 checkpoint as part of tier A.

## Design

### Units

| Rows measured                                                          | Checkpoints                                        | Statistics per layer                                                                           |
| ---------------------------------------------------------------------- | -------------------------------------------------- | ---------------------------------------------------------------------------------------------- |
| image rows                                                             | the six fp32 references                            | omega (std of pairwise cosine), effective dimension (participation ratio), kappa (norm spread) |
| visual messages at text positions (image part of the attention update) | native references                                  | same                                                                                           |
| text rows                                                              | every reference, and Qwen3-0.6B's input embeddings | same                                                                                           |

Measured on COCO-1000 images with their reference captions, every layer.

Existing fp32 reference checkpoints (Tillicum; copied to Azure by svlm-campaign-data because `/gpfs/scrubbed` purges after 60 idle days):

| Checkpoint                                     | Path                                                                                                                  |
| ---------------------------------------------- | --------------------------------------------------------------------------------------------------------------------- |
| fp32 ARM-E control (continued distillation)    | `/gpfs/scrubbed/jiawei/vision-distill-stage1/precision-controls-20261006/control/fp32/full/checkpoint-22667`          |
| fp32 ARM-E conditional reader                  | `/gpfs/scrubbed/jiawei/vision-distill-stage1/precision-controls-20261006/conditional/fp32/full/checkpoint-22667`      |
| fp32 direct native, CE                         | `/gpfs/scrubbed/jiawei/vision-distill-stage1/caption-direct-matched-fp32-20261007/ce/full/checkpoint-22667`           |
| fp32 direct native, CE + distill               | `/gpfs/scrubbed/jiawei/vision-distill-stage1/caption-direct-matched-fp32-20261007/distill/full/checkpoint-22667`      |
| external ARM-E encoder (tower fp32, LM bf16)   | `/gpfs/scrubbed/jiawei/vision-distill-stage1/caption-external-arm-e-encoder-20260830/trainable-full/checkpoint-22667` |
| external SigLIP2-so400m (storage not verified) | `/gpfs/scrubbed/jiawei/vision-distill-stage1/caption-qwen3-0.6b-siglip2-so400m-naflex-1m/checkpoint-22667`            |

### Evaluation and decision rule

| Setting        | Value                                                                                                                                                                                                       |
| -------------- | ----------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| Primary metric | omega and kappa of image rows and of visual messages relative to text rows at the reading layers                                                                                                            |
| Decision rule  | a native-vs-external difference larger than the bootstrap CI motivates PT2 (native moment match) and supports the geometric reading of Section 5; no difference sends Section 5 to the visual-prior framing |
| Statistics     | bootstrap over images                                                                                                                                                                                       |

### Cost and placement

| Setting | Value                                  |
| ------- | -------------------------------------- |
| GPU-h   | about 2 MIG-h                          |
| Where   | Tillicum `gpu-h200-mig`, `--qos=debug` |

### Code status

Pieces marked TBD-in-code are not committed yet; pieces on a sibling branch are named as committed there, and the spec is checked against main before its PR opens.

| Piece                                             | Owner                   | Status      |
| ------------------------------------------------- | ----------------------- | ----------- |
| PT5 omega / effective dimension / kappa per layer | svlm-campaign-eval-code | TBD-in-code |

## Run

Environment: cluster `tillicum` ([docs/clusters/tillicum.md](../../docs/clusters/tillicum.md)), venv `small-vlm-t214` (torch 2.14.1, transformers 5.19.0), modules `gcc/13.4.0 cuda/13.0.0`, account `video`, `gpu-h200-mig` slices under `--qos=debug`.

```bash
# one MIG debug job per checkpoint (TBD-in-code)
```

Smoke check before approval: not run yet; the runner runs it once the code named here is on main and records the job ids here.

## Expected outputs

- `<output_root>/<checkpoint>/dispersion.json` per layer

## Evaluation plan

The metrics, checkpoints, primary metric and decision rule are in the Design section's evaluation table, fixed before launch as the workflow requires.
Results use `experiments.py collect` for evaluation outputs and `checkpoint_return.py upload` for checkpoints.

## Results

Filled at the results stage.

## Log

- 2026-10-14: proposed by firstmate (svlm-campaign-linear) from the approved design report (section 14 decisions and the captain's two conditions); code pieces marked TBD-in-code are being built by svlm-campaign-train-code and svlm-campaign-eval-code.
