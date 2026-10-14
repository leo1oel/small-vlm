---
id: 2026-10-14-p0-message-norms-layer-cuts-fp32
title: "[P0] P0.3 Re-measure message norms, visual writing and layer cuts on fp32 checkpoints"
# proposed -> approved -> running -> results -> done, or abandoned (docs/experiment-workflow.md)
status: proposed
owner: firstmate (svlm-campaign-linear)
# The agent that launches it once approved. The runner:<name> label on the Linear issue wins over this field; empty means tillicum, the captain's own agent (docs/experiment-workflow.md#runners).
runner: tillicum
question: Do the draft's Section-5 mechanisms (visual messages at 0.7-1.6% of the text-state norm, gain x64 recovering class information, the layer-cut and writing tables) still hold on fp32-trained checkpoints?
pr: # full https:// URL once the PR is open
# Linear issue (e.g. SMA-12) where the captain discusses and approves; `new --from-linear`, `new --create-linear` or `link` fills it.
linear: SMA-13
# Becomes exp/sma-12-YYYY-MM-DD-slug when linked, so Linear's GitHub integration links the PR.
branch: exp/sma-13-2026-10-14-p0-message-norms-layer-cuts-fp32
# Full SHA the jobs run, recorded at approval. Later commits may only touch experiments/.
commit:
config: none (existing checkpoints)
launcher: the scripts behind Tables 8, 11 and 12, rerun on COCO-1000 and ReCap-256 (TBD-in-code)
# The cluster profile the jobs run on (docs/clusters/<name>.md); required once launched.
cluster:
# Absolute path on the runner's cluster, normally $VLM_RUNS_ROOT/<id>.
output_root: $VLM_RUNS_ROOT/2026-10-14-p0-message-norms-layer-cuts-fp32
gpu_budget: about 1 H200-equivalent hour on MIG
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

# [P0] P0.3 Re-measure message norms, visual writing and layer cuts on fp32 checkpoints

**Phase 0, approved in the design report's section 14 (decision 1).**
Analysis only: no training, existing checkpoints, MIG slices and judge API calls.
Runs on Tillicum (runner `tillicum`), short `--qos=debug` jobs on `gpu-h200-mig`.
Design report: `/gpfs/projects/krishna/jiaweigu/firstmate/data/svlm-paper-exp-design/report.md` (sections cited below); summary: <https://linear.app/leonardo6/document/how-native-are-native-vlms-training-campaign-design-summary-a1125cf6377d>.

## Question and hypothesis

Tables 8, 11 and 12 (Appendices I, L, M) were measured on bf16-era checkpoints over a fixed 12-image set, so they carry B1.
If the fp32 messages are still a small fraction of the text-state norm and a gain still recovers class information, the "messages are too weak" mechanism survives; if not, Section 5 is rewritten around the visual prior (H\*).
PT5's dispersion and norm-spread measurements (separate issue) add the geometric view.

## Design

### Units

| Unit                             | Checkpoints                                  | Measurement                                                                              | Eval set                |
| -------------------------------- | -------------------------------------------- | ---------------------------------------------------------------------------------------- | ----------------------- |
| Message norms and gain (Table 8) | fp32 control, fp32 conditional, bf16 control | visual-message norm / text-state norm per layer; text-state class accuracy at gains 1-64 | COCO-1000 and ReCap-256 |
| Visual writing (Table 11)        | same                                         | per-layer writing of image information into text states                                  | COCO-1000               |
| Layer cuts (Table 12)            | same plus fp32 direct CE                     | caption-token NLL with text-to-image attention cut from layer l onward                   | COCO-1000 and ReCap-256 |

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

| Setting        | Value                                                                                                                                         |
| -------------- | --------------------------------------------------------------------------------------------------------------------------------------------- |
| Primary metric | visual-message norm ratio at the reading layers, and the caption-token NLL increase under layer cuts                                          |
| Decision rule  | a Section-5 claim survives when its fp32 value keeps the bf16 direction with a paired CI excluding zero; otherwise it is dropped or rewritten |
| Statistics     | paired image-level bootstrap, 10,000 draws                                                                                                    |

### Cost and placement

| Setting | Value                                  |
| ------- | -------------------------------------- |
| GPU-h   | about 1 (MIG)                          |
| Where   | Tillicum `gpu-h200-mig`, `--qos=debug` |

### Code status

Pieces marked TBD-in-code are not committed yet; pieces on a sibling branch are named as committed there, and the spec is checked against main before its PR opens.

| Piece                                                                                                                                                                                    | Owner                   | Status                                                          |
| ---------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- | ----------------------- | --------------------------------------------------------------- |
| Table 8/11/12 scripts pointed at COCO-1000 / ReCap-256 (candidates: `devtools/reader_gain_caption_audit.py`, `devtools/e6_caption_cuts.py`, `devtools/caption_reader_layer_ablation.py`) | svlm-campaign-eval-code | TBD-in-code                                                     |
| ReCap-256 image-use scorer re-landed                                                                                                                                                     | svlm-campaign-eval-code | on branch fm/svlm-campaign-eval-code (578ca18), not yet on main |

## Run

Environment: cluster `tillicum` ([docs/clusters/tillicum.md](../../docs/clusters/tillicum.md)), venv `small-vlm-t214` (torch 2.14.1, transformers 5.19.0), modules `gcc/13.4.0 cuda/13.0.0`, account `video`, `gpu-h200-mig` slices under `--qos=debug`.

```bash
# one MIG debug job per checkpoint and unit; commands are filled in once the scripts land (TBD-in-code)
```

Smoke check before approval: not run yet; the runner runs it once the code named here is on main and records the job ids here.

## Expected outputs

- `<output_root>/<unit>/<checkpoint>/` JSON per layer

## Evaluation plan

The metrics, checkpoints, primary metric and decision rule are in the Design section's evaluation table, fixed before launch as the workflow requires.
Results use `experiments.py collect` for evaluation outputs and `checkpoint_return.py upload` for checkpoints.

## Results

Filled at the results stage.

## Log

- 2026-10-14: proposed by firstmate (svlm-campaign-linear) from the approved design report (section 14 decisions and the captain's two conditions); code pieces marked TBD-in-code are being built by svlm-campaign-train-code and svlm-campaign-eval-code.
