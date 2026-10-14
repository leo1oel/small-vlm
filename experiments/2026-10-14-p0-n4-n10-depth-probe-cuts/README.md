---
id: 2026-10-14-p0-n4-n10-depth-probe-cuts
title: "[P0] N4/N10 first tests: encoding depth vs reading depth on fp32 checkpoints"
# proposed -> approved -> running -> results -> done, or abandoned (docs/experiment-workflow.md)
status: proposed
owner: firstmate (svlm-campaign-linear)
# The agent that launches it once approved. The runner:<name> label on the Linear issue wins over this field; empty means tillicum, the captain's own agent (docs/experiment-workflow.md#runners).
runner: tillicum
question: In fp32 native models, does text read image rows mostly at layers where those rows are not yet near their peak probe accuracy, unlike external models?
pr: # full https:// URL once the PR is open
# Linear issue (e.g. SMA-12) where the captain discusses and approves; `new --from-linear`, `new --create-linear` or `link` fills it.
linear: SMA-17
# Becomes exp/sma-12-YYYY-MM-DD-slug when linked, so Linear's GitHub integration links the PR.
branch: exp/sma-17-2026-10-14-p0-n4-n10-depth-probe-cuts
# Full SHA the jobs run, recorded at approval. Later commits may only touch experiments/.
commit:
config: none (existing checkpoints)
launcher: per-layer probe and attention-cut scripts (TBD-in-code)
# The cluster profile the jobs run on (docs/clusters/<name>.md); required once launched.
cluster:
# Absolute path on the runner's cluster, normally $VLM_RUNS_ROOT/<id>.
output_root: $VLM_RUNS_ROOT/2026-10-14-p0-n4-n10-depth-probe-cuts
gpu_budget: about 5 MIG-h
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

# [P0] N4/N10 first tests: encoding depth vs reading depth on fp32 checkpoints

**Phase 0, approved in the design report's section 14 (decision 1).**
Analysis only: no training, existing checkpoints, MIG slices and judge API calls.
Runs on Tillicum (runner `tillicum`), short `--qos=debug` jobs on `gpu-h200-mig`.
Design report: `/gpfs/projects/krishna/jiaweigu/firstmate/data/svlm-paper-exp-design/report.md` (sections cited below); summary: <https://linear.app/leonardo6/document/how-native-are-native-vlms-training-campaign-design-summary-a1125cf6377d>.

## Question and hypothesis

In an external VLM every language layer reads image tokens that are already encoded; in a native model, text at layer l reads image rows only partly encoded at l.
N4 asks whether that depth misalignment costs image use; N10 asks whether our controlled models reproduce the public-model finding that reading happens in the middle layers (Section 3, Takeaway 1).
If native reading concentrates where image rows are below 90% of their peak, the two-pass depth-aligned reader (N4 full, Phase 1b) is worth building.

## Design

### Units

| Curve                                     | Checkpoints                                                                     | Method                                                                                                          |
| ----------------------------------------- | ------------------------------------------------------------------------------- | --------------------------------------------------------------------------------------------------------------- |
| encoding depth: image-row probe per layer | fp32 control, conditional, direct CE; external ARM-E and SigLIP2 (tower layers) | ImageNet 100-class nearest-centroid per layer; the full attentive probe at the reading layers                   |
| reading depth: attention cuts             | same                                                                            | caption-token NLL on COCO-1000 and ReCap-256 with text-to-image attention removed in a sliding window of layers |
| overlay                                   | same                                                                            | fraction of the cut effect located at layers where the probe is below 90% of its peak                           |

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

| Setting        | Value                                                                                                                                                             |
| -------------- | ----------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| Primary metric | share of the reading effect located below 90% of peak encoding, native vs external                                                                                |
| Decision rule  | a native share above one half with a CI excluding the external share funds N4 full at Gate A (if E1.1 also shows a large interface term); otherwise N4 is dropped |
| Statistics     | bootstrap over images for both curves                                                                                                                             |

### Cost and placement

| Setting | Value                                  |
| ------- | -------------------------------------- |
| GPU-h   | about 5 MIG-h                          |
| Where   | Tillicum `gpu-h200-mig`, `--qos=debug` |

### Open settings for review

- N10 on the E1.1 checkpoints runs later as part of their tier-A evaluation (encoding-depth probe and reading cuts), not as a separate issue.

### Code status

Pieces marked TBD-in-code are not committed yet; pieces on a sibling branch are named as committed there, and the spec is checked against main before its PR opens.

| Piece                                                                                       | Owner                   | Status      |
| ------------------------------------------------------------------------------------------- | ----------------------- | ----------- |
| per-layer nearest-centroid probe                                                            | svlm-campaign-eval-code | TBD-in-code |
| sliding-window attention cuts on COCO-1000 / ReCap-256 (from `devtools/e6_caption_cuts.py`) | svlm-campaign-eval-code | TBD-in-code |

## Run

Environment: cluster `tillicum` ([docs/clusters/tillicum.md](../../docs/clusters/tillicum.md)), venv `small-vlm-t214` (torch 2.14.1, transformers 5.19.0), modules `gcc/13.4.0 cuda/13.0.0`, account `video`, `gpu-h200-mig` slices under `--qos=debug`.

```bash
# one MIG debug job per checkpoint and curve (TBD-in-code)
```

Smoke check before approval: not run yet; the runner runs it once the code named here is on main and records the job ids here.

## Expected outputs

- `<output_root>/<checkpoint>/{probe,cuts}.json`

## Evaluation plan

The metrics, checkpoints, primary metric and decision rule are in the Design section's evaluation table, fixed before launch as the workflow requires.
Results use `experiments.py collect` for evaluation outputs and `checkpoint_return.py upload` for checkpoints.

## Results

Filled at the results stage.

## Log

- 2026-10-14: proposed by firstmate (svlm-campaign-linear) from the approved design report (section 14 decisions and the captain's two conditions); code pieces marked TBD-in-code are being built by svlm-campaign-train-code and svlm-campaign-eval-code.
