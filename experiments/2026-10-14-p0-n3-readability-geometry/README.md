---
id: 2026-10-14-p0-n3-readability-geometry
title: "[P0] N3 Readability geometry (CKA, mutual k-NN, FOSCTTM) on fp32 checkpoints"
# proposed -> approved -> running -> results -> done, or abandoned (docs/experiment-workflow.md)
status: proposed
owner: firstmate (svlm-campaign-linear)
# The agent that launches it once approved. The runner:<name> label on the Linear issue wins over this field; empty means tillicum, the captain's own agent (docs/experiment-workflow.md#runners).
runner: tillicum
question: Does cross-modal CKA between image representations and the language model's caption states at the reading layers predict each arm's image-use gap better than its ImageNet probe accuracy?
pr: # full https:// URL once the PR is open
# Linear issue (e.g. SMA-12) where the captain discusses and approves; `new --from-linear`, `new --create-linear` or `link` fills it.
linear: SMA-14
# Becomes exp/sma-12-YYYY-MM-DD-slug when linked, so Linear's GitHub integration links the PR.
branch: exp/sma-14-2026-10-14-p0-n3-readability-geometry
# Full SHA the jobs run, recorded at approval. Later commits may only touch experiments/.
commit:
config: none (existing checkpoints and frozen teachers)
launcher: geometry script from svlm-campaign-eval-code (TBD-in-code)
# The cluster profile the jobs run on (docs/clusters/<name>.md); required once launched.
cluster:
# Absolute path on the runner's cluster, normally $VLM_RUNS_ROOT/<id>.
output_root: $VLM_RUNS_ROOT/2026-10-14-p0-n3-readability-geometry
gpu_budget: 3-5 MIG-h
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

# [P0] N3 Readability geometry (CKA, mutual k-NN, FOSCTTM) on fp32 checkpoints

**Phase 0, approved in the design report's section 14 (decision 1).**
Analysis only: no training, existing checkpoints, MIG slices and judge API calls.
Runs on Tillicum (runner `tillicum`), short `--qos=debug` jobs on `gpu-h200-mig`.
Design report: `/gpfs/projects/krishna/jiaweigu/firstmate/data/svlm-paper-exp-design/report.md` (sections cited below); summary: <https://linear.app/leonardo6/document/how-native-are-native-vlms-training-campaign-design-summary-a1125cf6377d>.

## Question and hypothesis

2610.09411 shows that geometric similarity (CKA) predicts how well two embedding spaces can be aligned without pairs.
If image rows of native models sit far from the text geometry at the reading layers, a shared output projection cannot map them cheaply (one reading of the draft's separate-W_O result); if they are close, the bottleneck is elsewhere.
It also ranks SigLIP2 (language-aligned) against DINOv3 (self-supervised) as distillation targets before D2.3 spends any training.

## Design

### Units

| Representation                           | Source                                                                   | Pooled states compared with                         |
| ---------------------------------------- | ------------------------------------------------------------------------ | --------------------------------------------------- |
| native image rows, every layer           | fp32 control, fp32 conditional, fp32 direct CE and CE + distill          | the same model's pooled caption states, every layer |
| external tower outputs (after connector) | external ARM-E, external SigLIP2                                         | the same model's pooled caption states              |
| teacher features                         | SigLIP2-so400m-naflex (pinned), DINOv3 if its gated weights are obtained | Qwen3-0.6B caption states (text-only forward)       |

Measures on COCO-1000 pairs: linear CKA, mutual k-NN (k = 10), and the unpaired Wasserstein-Procrustes alignment's FOSCTTM (0.5 is chance).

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

| Setting        | Value                                                                                                                                                                                                                                  |
| -------------- | -------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| Primary metric | Spearman correlation across arms between CKA at the reading layers (0.46-0.71 of depth) and the ReCap-256 shuffled-minus-correct image gap                                                                                             |
| Decision rule  | if CKA ranks arms by image use and the ImageNet probe does not, readability geometry enters the paper and D2.3 is funded at Gate A when SigLIP2 targets beat DINOv3 on CKA; if CKA and probe agree, N3 is reported as descriptive only |
| Statistics     | bootstrap over COCO-1000 pairs for each CKA value; with six arms the correlation is descriptive, not a test                                                                                                                            |

### Cost and placement

| Setting | Value                                  |
| ------- | -------------------------------------- |
| GPU-h   | 3-5 MIG-h                              |
| Where   | Tillicum `gpu-h200-mig`, `--qos=debug` |

### Open settings for review

- DINOv3 weights are gated on Hugging Face and not cached; the run proceeds without them unless the captain obtains access (proposed variant: `facebook/dinov3-vitl16-pretrain-lvd1689m`, 16-px patches to match the 256-patch grid).

### Code status

Pieces marked TBD-in-code are not committed yet; pieces on a sibling branch are named as committed there, and the spec is checked against main before its PR opens.

| Piece                                                          | Owner                   | Status      |
| -------------------------------------------------------------- | ----------------------- | ----------- |
| N3 geometry (CKA, mutual k-NN, Wasserstein-Procrustes FOSCTTM) | svlm-campaign-eval-code | TBD-in-code |

## Run

Environment: cluster `tillicum` ([docs/clusters/tillicum.md](../../docs/clusters/tillicum.md)), venv `small-vlm-t214` (torch 2.14.1, transformers 5.19.0), modules `gcc/13.4.0 cuda/13.0.0`, account `video`, `gpu-h200-mig` slices under `--qos=debug`.

```bash
# one MIG debug job per checkpoint (TBD-in-code)
```

Smoke check before approval: not run yet; the runner runs it once the code named here is on main and records the job ids here.

## Expected outputs

- `<output_root>/<checkpoint>/geometry.json` per layer

## Evaluation plan

The metrics, checkpoints, primary metric and decision rule are in the Design section's evaluation table, fixed before launch as the workflow requires.
Results use `experiments.py collect` for evaluation outputs and `checkpoint_return.py upload` for checkpoints.

## Results

Filled at the results stage.

## Log

- 2026-10-14: proposed by firstmate (svlm-campaign-linear) from the approved design report (section 14 decisions and the captain's two conditions); code pieces marked TBD-in-code are being built by svlm-campaign-train-code and svlm-campaign-eval-code.
