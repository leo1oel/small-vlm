---
id: 2026-10-14-p0-portal-step0-tests
title: "[P0] PT1/PT2 step-0 tests: PORTAL connectors and the native K/V moment match"
# proposed -> approved -> running -> results -> done, or abandoned (docs/experiment-workflow.md)
status: proposed
owner: firstmate (svlm-campaign-linear)
# The agent that launches it once approved. The runner:<name> label on the Linear issue wins over this field; empty means tillicum, the captain's own agent (docs/experiment-workflow.md#runners).
runner: tillicum
question: Does a training-free PORTAL initialization remove the worse-than-blind step-0 penalty of the external arms (PT1) and of the native ARM-E transplant (PT2)?
pr: # full https:// URL once the PR is open
# Linear issue (e.g. SMA-12) where the captain discusses and approves; `new --from-linear`, `new --create-linear` or `link` fills it.
linear: SMA-16
# Becomes exp/sma-12-YYYY-MM-DD-slug when linked, so Linear's GitHub integration links the PR.
branch: exp/sma-16-2026-10-14-p0-portal-step0-tests
# Full SHA the jobs run, recorded at approval. Later commits may only touch experiments/.
commit:
config: the E1.1 0.6B arm configs at step 0, with and without PORTAL init
launcher: PORTAL construction and step-0 scorer (TBD-in-code)
# The cluster profile the jobs run on (docs/clusters/<name>.md); required once launched.
cluster:
# Absolute path on the runner's cluster, normally $VLM_RUNS_ROOT/<id>.
output_root: $VLM_RUNS_ROOT/2026-10-14-p0-portal-step0-tests
gpu_budget: about 1-2 MIG-h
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

# [P0] PT1/PT2 step-0 tests: PORTAL connectors and the native K/V moment match

**Phase 0, approved in the design report's section 14 (decision 1).**
Analysis only: no training, existing checkpoints, MIG slices and judge API calls.
Runs on Tillicum (runner `tillicum`), short `--qos=debug` jobs on `gpu-h200-mig`.
Step-0 forward passes only.
Design report: `/gpfs/projects/krishna/jiaweigu/firstmate/data/svlm-paper-exp-design/report.md` (sections cited below); summary: <https://linear.app/leonardo6/document/how-native-are-native-vlms-training-campaign-design-summary-a1125cf6377d>.

## Question and hypothesis

External arms start worse than blind on ReCap-256 (+1.98 nats/token for SigLIP2, +3.22 for the ARM-E tower at step 0), and the native transplant starts at +8.32 nats/token, all of it from text reading the transplanted image K/V (`svlm-read-shock-verify`).
PORTAL builds a connector in closed form (W1 = V_t diag(sigma_t/sigma_s) V_s^T, b1 = mu_t - W1 mu_s on the top-512 PCA subspaces, W2 = I) from about 1,024 unlabeled images; PT2 applies the same moment match per layer and per KV head to the visual K and V projections so image-row key and value statistics match the text rows'.
If the penalty disappears, PT1/PT2 full runs (Phase 1b) test whether it changes the final model.

## Design

### Units

| Arm at step 0                                   | Baseline init        | PORTAL init                                                               | Statistics source                                                                        |
| ----------------------------------------------- | -------------------- | ------------------------------------------------------------------------- | ---------------------------------------------------------------------------------------- |
| X-sig (SigLIP2 tower + MLP)                     | random MLP connector | PT1 closed-form connector                                                 | 1,024 unlabeled encoder-recap images through the tower; Qwen3-0.6B input-embedding table |
| X-dist (ARM-E Stage-1 tower + MLP)              | random MLP connector | PT1 closed-form connector                                                 | same                                                                                     |
| X-none (ARM-E-shaped tower, language-copy init) | random MLP connector | PT1 closed-form connector                                                 | same                                                                                     |
| N-dist (ARM-E transplant)                       | Stage-1 visual K/V   | PT2 per-layer, per-KV-head K/V moment match                               | a few hundred captioned images: image-row vs text-row K and V statistics                 |
| N-none (language-copy visual Q/K/V/O, new stem) | default linear stem  | PT2 PORTAL stem matched to input-embedding statistics, plus the K/V match | same                                                                                     |

Measure: ReCap-256 caption CE with the correct image minus text-only CE (nats/token) at step 0, plus omega and kappa of the first-layer inputs.

### Evaluation and decision rule

| Setting        | Value                                                                                                                                                                            |
| -------------- | -------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| Primary metric | step-0 ReCap-256 image-minus-text-only CE (nats/token)                                                                                                                           |
| Decision rule  | PORTAL init enters the PT1/PT2 full runs for an arm when it brings the step-0 gap to zero or below (no worse than blind); an arm where it does not is dropped from the full test |
| Statistics     | paired bootstrap over the 256 images                                                                                                                                             |

### Cost and placement

| Setting | Value                                  |
| ------- | -------------------------------------- |
| GPU-h   | about 1-2 MIG-h                        |
| Where   | Tillicum `gpu-h200-mig`, `--qos=debug` |

### Open settings for review

- PORTAL subspace size k = 512 and 1,024 images, as in 2610.18598; PT2 uses the top-k directions per KV head (k at most the head dimension, 128).

### Code status

Pieces marked TBD-in-code are not committed yet; pieces on a sibling branch are named as committed there, and the spec is checked against main before its PR opens.

| Piece                                                                                                                                     | Owner                                       | Status                                                           |
| ----------------------------------------------------------------------------------------------------------------------------------------- | ------------------------------------------- | ---------------------------------------------------------------- |
| PORTAL construction: `devtools/campaign.py portal <arm> --target connector\|kv\|stem-kv` (`devtools/portal_init.py`, `vlm.models.portal`) | svlm-campaign-train-code                    | on branch fm/svlm-campaign-train-code (9b76fa8), not yet on main |
| E1.1 0.6B arm configs (`exp-campaign-n-none`, `exp-campaign-x-none` in particular)                                                        | svlm-campaign-train-code                    | on branch fm/svlm-campaign-train-code (9b76fa8), not yet on main |
| step-0 ReCap-256 scorer                                                                                                                   | svlm-campaign-eval-code (ReCap-256 re-land) | TBD-in-code                                                      |

## Run

Environment: cluster `tillicum` ([docs/clusters/tillicum.md](../../docs/clusters/tillicum.md)), venv `small-vlm-t214` (torch 2.14.1, transformers 5.19.0), modules `gcc/13.4.0 cuda/13.0.0`, account `video`, `gpu-h200-mig` slices under `--qos=debug`.

```bash
# one MIG debug job per arm, each scoring both inits (TBD-in-code)
```

Smoke check before approval: not run yet; the runner runs it once the code named here is on main and records the job ids here.

## Expected outputs

- `<output_root>/<arm>/step0-{baseline,portal}.json`

## Evaluation plan

The metrics, checkpoints, primary metric and decision rule are in the Design section's evaluation table, fixed before launch as the workflow requires.
Results use `experiments.py collect` for evaluation outputs and `checkpoint_return.py upload` for checkpoints.

## Results

Filled at the results stage.

## Log

- 2026-10-14: proposed by firstmate (svlm-campaign-linear) from the approved design report (section 14 decisions and the captain's two conditions); code pieces marked TBD-in-code are being built by svlm-campaign-train-code and svlm-campaign-eval-code.
