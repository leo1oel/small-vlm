---
id: 2026-10-14-p0-portal-step0-tests
title: "[P0] PT1/PT2 step-0 tests: PORTAL connectors and the native K/V moment match"
# proposed -> approved -> running -> results -> done, or abandoned (docs/experiment-workflow.md)
status: running
owner: firstmate (svlm-phase0-diagnostics)
# The agent that launches it once approved. The runner:<name> label on the Linear issue wins over this field; empty means tillicum, the captain's own agent (docs/experiment-workflow.md#runners).
runner: tillicum
question: Does a training-free PORTAL initialization remove the worse-than-blind step-0 penalty of the external arms (PT1) and of the native ARM-E transplant (PT2)?
pr: https://github.com/leo1oel/small-vlm/pull/59
# Linear issue (e.g. SMA-12) where the captain discusses and approves; `new --from-linear`, `new --create-linear` or `link` fills it.
linear: SMA-16
# Becomes exp/sma-12-YYYY-MM-DD-slug when linked, so Linear's GitHub integration links the PR.
branch: exp/sma-16-2026-10-14-p0-portal-step0-tests
# Full SHA the jobs run, recorded at approval. Later commits may only touch experiments/.
commit: 3a56fdf14eea24cb4fa75a6e6be6702e78699a96
config: the E1.1 0.6B arm configs at step 0 (exp-campaign-x-sig, -x-dist, -x-none, -n-dist, -n-none), with and without PORTAL init
launcher: experiments/2026-10-14-p0-portal-step0-tests/run.sh (devtools/campaign.py portal, campaign_step0.slurm, read_shock_score.py, geometry_eval.py, then summarize.py)
# The cluster profile the jobs run on (docs/clusters/<name>.md); required once launched.
cluster: tillicum
# Absolute path on the runner's cluster, normally $VLM_RUNS_ROOT/<id>.
output_root: $VLM_RUNS_ROOT/2026-10-14-p0-portal-step0-tests
gpu_budget: 35 MIG jobs (5 PORTAL fits, 10 step-0 snapshots, 10 ReCap-256 scorings, 10 input-geometry passes) of 5-30 min, about 8 MIG-h at the time limits, about 1 H200-equivalent hour
# The Slurm jobs (or, off Slurm, launch ids) whose completion finishes the run; move superseded jobs to the Log.
jobs:
  - {id: 362005, arm: portal-x-sig, kind: eval}
  - {id: 362006, arm: step0-x-sig-baseline, kind: eval}
  - {id: 362007, arm: recap-x-sig-baseline, kind: eval}
  - {id: 362008, arm: geometry-x-sig-baseline, kind: eval}
  - {id: 362009, arm: step0-x-sig-portal, kind: eval}
  - {id: 362010, arm: recap-x-sig-portal, kind: eval}
  - {id: 362011, arm: geometry-x-sig-portal, kind: eval}
  - {id: 362012, arm: portal-x-dist, kind: eval}
  - {id: 362013, arm: step0-x-dist-baseline, kind: eval}
  - {id: 362014, arm: recap-x-dist-baseline, kind: eval}
  - {id: 362015, arm: geometry-x-dist-baseline, kind: eval}
  - {id: 362016, arm: step0-x-dist-portal, kind: eval}
  - {id: 362017, arm: recap-x-dist-portal, kind: eval}
  - {id: 362018, arm: geometry-x-dist-portal, kind: eval}
  - {id: 362019, arm: portal-x-none, kind: eval}
  - {id: 362020, arm: step0-x-none-baseline, kind: eval}
  - {id: 362021, arm: recap-x-none-baseline, kind: eval}
  - {id: 362022, arm: geometry-x-none-baseline, kind: eval}
  - {id: 362023, arm: step0-x-none-portal, kind: eval}
  - {id: 362024, arm: recap-x-none-portal, kind: eval}
  - {id: 362025, arm: geometry-x-none-portal, kind: eval}
  - {id: 362026, arm: portal-n-dist, kind: eval}
  - {id: 362027, arm: step0-n-dist-baseline, kind: eval}
  - {id: 362028, arm: recap-n-dist-baseline, kind: eval}
  - {id: 362029, arm: geometry-n-dist-baseline, kind: eval}
  - {id: 362030, arm: step0-n-dist-portal, kind: eval}
  - {id: 362031, arm: recap-n-dist-portal, kind: eval}
  - {id: 362032, arm: geometry-n-dist-portal, kind: eval}
  - {id: 362033, arm: portal-n-none, kind: eval}
  - {id: 362034, arm: step0-n-none-baseline, kind: eval}
  - {id: 362035, arm: recap-n-none-baseline, kind: eval}
  - {id: 362036, arm: geometry-n-none-baseline, kind: eval}
  - {id: 362037, arm: step0-n-none-portal, kind: eval}
  - {id: 362038, arm: recap-n-none-portal, kind: eval}
  - {id: 362039, arm: geometry-n-none-portal, kind: eval}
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
Analysis only: step-0 models and forward passes, no optimizer step; MIG slices only.
Runs on Tillicum (runner `tillicum`), `gpu-h200-mig` slices under QoS `normal`.
Design report: `/gpfs/projects/krishna/jiaweigu/firstmate/data/svlm-paper-exp-design/report.md` (section 7.2, PT1 and PT2); summary: <https://linear.app/leonardo6/document/how-native-are-native-vlms-training-campaign-design-summary-a1125cf6377d>.

## Question and hypothesis

External arms start worse than blind on ReCap-256 (+1.98 nats/token for SigLIP2, +3.22 for the ARM-E tower at step 0), and the native transplant starts at +8.32 nats/token, all of it from text reading the transplanted image K/V (`svlm-read-shock-verify`).
PORTAL builds a connector in closed form (W1 = V_t diag(sigma_t/sigma_s) V_s^T, b1 = mu_t - W1 mu_s on the top-512 PCA subspaces, W2 = I) from about 1,024 unlabeled images; PT2 applies the same moment match per layer and per KV head to the visual K and V projections so image-row key and value statistics match the text rows'.
If the penalty disappears, PT1/PT2 full runs (Phase 1b) test whether it changes the final model.

## Design

### Units

| Arm at step 0                                   | Baseline init (`campaign.py` arm, checkpoint-0) | PORTAL init (`campaign.py portal`, merged through `model.init_state`)                              | Statistics source                                                                                                          |
| ----------------------------------------------- | ----------------------------------------------- | -------------------------------------------------------------------------------------------------- | -------------------------------------------------------------------------------------------------------------------------- |
| X-sig (SigLIP2 tower + MLP)                     | `x-sig`: random MLP connector                   | PT1 closed-form connector (`--target connector`)                                                   | the first 1,024 images of the arm's own seed-42 encoder-recap stream through the tower; Qwen3-0.6B's input-embedding table |
| X-dist (ARM-E Stage-1 tower + MLP)              | `x-dist`: random MLP connector                  | PT1 closed-form connector                                                                          | same                                                                                                                       |
| X-none (ARM-E-shaped tower, language-copy init) | `x-none`: random MLP connector                  | PT1 closed-form connector                                                                          | same                                                                                                                       |
| N-dist (ARM-E transplant)                       | `n-dist`: Stage-1 visual K/V                    | PT2 per-layer, per-KV-head K/V moment match (`--target kv`)                                        | the same 1,024 captioned images: image-row vs text-row K and V statistics, layer by layer                                  |
| N-none (language-copy visual Q/K/V/O, new stem) | `n-none`: default linear stem                   | PT2 PORTAL stem matched to the input-embedding statistics, then the K/V match (`--target stem-kv`) | same                                                                                                                       |

Each step-0 model is the arm's own `checkpoint-0`, written by its training entry exactly as a run's initialization milestone (`devtools/save_step0.py`: the arm's smoke plan, `trainer.milestone_save_steps=[0]`, and a stop where the first optimizer step would run), so it carries the arm's config, Stage-1 transplant or tower, and the PORTAL tensors when given.

Measures on ReCap-256 (`read_shock_score.py`, fp32): caption CE per token with the correct image, with no image, and with a shuffled image, on the same targets (every caption token after the first plus EOS); and on the first 256 COCO-1000 pairs (`geometry_eval.py --tasks geometry`), omega and kappa of the first-layer inputs (L00 image rows) against the input-embedding table's.

### Evaluation and decision rule

| Setting        | Value                                                                                                                                                                                                                                                                                                |
| -------------- | ---------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| Primary metric | step-0 ReCap-256 image - text-only CE (nats/token; positive is worse than blind), and PORTAL - baseline of it                                                                                                                                                                                        |
| Decision rule  | PORTAL init enters the PT1/PT2 full runs for an arm when it brings the step-0 gap to zero or below (the CI of PORTAL's image - text-only CE reaches zero or lies below it) and improves on the baseline init with a paired CI excluding zero; an arm where it does not is dropped from the full test |
| Statistics     | paired bootstrap over the 256 images, 10,000 draws (`eval_stats.ratio_bootstrap` and `paired_ratio_difference`)                                                                                                                                                                                      |
| Reproduction   | the baseline inits should reproduce the read-shock scout's step-0 values (+1.98 X-sig, +3.22 ARM-E tower, +8.32 N-dist) up to the config differences between those runs and E1.1                                                                                                                     |

### Cost and placement

| Setting | Value                                                                                                                                                                                                      |
| ------- | ---------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| GPU-h   | 5 PORTAL fits (1,024 images; up to 2 h for the 28 per-layer K/V passes), 10 step-0 snapshots (minutes), 10 ReCap-256 scorings (about 5 min), 10 geometry passes (about 3 min): about 8 MIG-h at the limits |
| Disk    | ten step-0 checkpoints of about 3 GB under `output_root`, deleted after the results are collected                                                                                                          |
| Where   | Tillicum `gpu-h200-mig`, QoS `normal`, chained with `afterok` dependencies; the summary on the login node                                                                                                  |

### Open settings for review

- PORTAL subspace size k = 512 and 1,024 images, as in 2610.18598; PT2 uses the top-k directions per KV head (k at most the head dimension, 128).

### Code status

| Piece                                                                                                                                     | Status                                                            |
| ----------------------------------------------------------------------------------------------------------------------------------------- | ----------------------------------------------------------------- |
| PORTAL construction: `devtools/campaign.py portal <arm> --target connector\|kv\|stem-kv` (`devtools/portal_init.py`, `vlm.models.portal`) | on main (b055fde)                                                 |
| E1.1 0.6B arm configs (`exp-campaign-n-none`, `exp-campaign-x-none` in particular)                                                        | on main (b055fde)                                                 |
| step-0 snapshot of any arm (`devtools/save_step0.py`, `devtools/campaign_step0.slurm`)                                                    | this PR                                                           |
| step-0 ReCap-256 scorer                                                                                                                   | `read_shock_score.py` on main (the read-shock scorer tier A uses) |
| summary (`summarize.py` next to this file)                                                                                                | this PR                                                           |

## Run

Environment: cluster `tillicum` ([docs/clusters/tillicum.md](../../docs/clusters/tillicum.md)), venv `small-vlm-t214` (torch 2.14.1, transformers 5.19.0), one `gpu-h200-mig` slice (1g.18gb) per job; the encoder-recap stream from the local copy under `$VLM_DATASETS`.
From a checkout at `commit`:

```bash
# PORTAL fits, then the ten step-0 snapshots, then their scorings, chained with afterok
experiments/2026-10-14-p0-portal-step0-tests/run.sh submit
# after every job completed (login node, seconds): $ROOT/summary.{md,json}
experiments/2026-10-14-p0-portal-step0-tests/run.sh summary
```

`ROOT` is `$VLM_RUNS_ROOT/2026-10-14-p0-portal-step0-tests`.

Smoke check before approval (2026-10-14, MIG slices):

- Step 0 of `x-sig` (job 361779, 21 s; the first attempt, 361744, wrote checkpoint-0 but exited 1 because Hydra turns the planned stop into `sys.exit(1)`, fixed in `save_step0.py`): ReCap-256 on 8 images (361780) gives image - text-only +2.55 nats/token and shuffled - image -1.05, so the random-connector start is worse than blind as the read-shock scout found (+1.98 on its config); the L00 image rows have omega 0.080 against the input embeddings' 0.068 (361781, 8 pairs).
- PORTAL K/V fit of `n-dist` from 16 images (361746, 54 s: per layer 4,008 image and 10,504 text rows, 56 tensors), then its step-0 snapshot with `model.init_state` (361747: "model.init_state: 56 tensors, 7.6% of the parameters") and ReCap-256 on 4 images (361748): image - text-only +6.79 nats/token, against the scout's +8.32 for the transplant without the match. Hydra still prints "Error executing job" for the planned stop; the job exits 0 with the snapshot written.
- `pytest tests/test_geometry_stats.py tests/test_geometry_eval.py tests/test_cuts_stats.py tests/test_token_image_gain.py tests/test_e6_caption_cuts.py tests/test_e5_reader_handoff_layers.py tests/test_launcher_contracts.py tests/test_experiments_registry.py tests/test_campaign.py`: 235 passed.

## Expected outputs

- `<output_root>/portal/<arm>.safetensors` (and `.json`, the fit record)
- `<output_root>/<arm>-{baseline,portal}/checkpoint-0/`, `recap256.jsonl`, `geometry.json`
- `<output_root>/summary.{md,json}`: per arm and init the step-0 image - text-only and shuffled - correct CE with intervals, PORTAL - baseline, and the L00 omega and kappa

## Evaluation plan

The metrics, checkpoints, primary metric and decision rule are in the Design section's evaluation table, fixed before launch as the workflow requires.
`experiments.py collect` copies the scores, geometry and summary into `results/`; the step-0 checkpoints are not returned (they are rebuilt from the configs and the PORTAL files in seconds).

## Results

Filled at the results stage.

## Log

- 2026-10-14: proposed by firstmate (svlm-campaign-linear) from the approved design report (section 14 decisions and the captain's two conditions).
- 2026-10-14: firstmate (svlm-phase0-diagnostics) filled in the commands: the step-0 models are each arm's own checkpoint-0 from its training entry, the scorer is `read_shock_score.py`, and "zero or below" became the CI rule above; jobs run under QoS `normal` on MIG slices per firstmate's instruction.
