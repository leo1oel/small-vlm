---
id: 2026-10-14-x0-hardware-replay-300-step
title: "[P0-X] External cluster facts and the 300-step replay of the fp32 control against Tillicum's band"
# proposed -> approved -> running -> results -> done, or abandoned (docs/experiment-workflow.md)
status: proposed
owner: firstmate (svlm-campaign-linear)
# The agent that launches it once approved. The runner:<name> label on the Linear issue wins over this field; empty means tillicum, the captain's own agent (docs/experiment-workflow.md#runners).
runner: seed
question: Does the external cluster meet the plan's hardware assumptions, and do the first 300 steps of the fp32 control config replayed there land inside Tillicum's run-to-run band?
pr: # full https:// URL once the PR is open
# Linear issue (e.g. SMA-12) where the captain discusses and approves; `new --from-linear`, `new --create-linear` or `link` fills it.
linear: SMA-19
# Becomes exp/sma-12-YYYY-MM-DD-slug when linked, so Linear's GitHub integration links the PR.
branch: exp/sma-19-2026-10-14-x0-hardware-replay-300-step
# Full SHA the jobs run, recorded at approval. Later commits may only touch experiments/.
commit:
config: exp-native-qwen3-siglip2-naflex-arm-e-attn-copy-continued-distill-caption-full (the precision-control control arm, fp32)
launcher: devtools/campaign.py preflight (hardware facts); 300-step replay and band comparison from svlm-campaign-data (TBD-in-code)
# The cluster profile the jobs run on (docs/clusters/<name>.md); required once launched.
cluster:
# Absolute path on the runner's cluster, normally $VLM_RUNS_ROOT/<id>.
output_root: $VLM_RUNS_ROOT/2026-10-14-x0-hardware-replay-300-step
gpu_budget: 1 job x 4 GPUs x 0.5 h, plus one 2-node 16-GPU NCCL check of a few minutes
# The Slurm jobs (or, off Slurm, launch ids) whose completion finishes the run; move superseded jobs to the Log.
jobs: []
#  - {id: 123456, arm: baseline, kind: train}
result: # one line, filled at the results stage
# Checkpoints the runner uploads to Azure for later analysis (devtools/checkpoint_return.py): always the final one of every run, plus these steps; optimizer: true adds optimizer and resume state.
return_checkpoints: {steps: [300], optimizer: false}
# W&B (project small-vlm, group = id; runs are named <id>/<arm>): `experiments.py wandb <id>` and `sync` fill runs with each arm's run URL; report is an optional W&B report URL.
wandb:
  runs: {}
  report:
---

# [P0-X] External cluster facts and the 300-step replay of the fp32 control against Tillicum's band

**Phase 0, external-cluster validation, approved in section 14 (decision 1).**
It must pass before any Phase-1a job is launched on the external cluster.
Runs on the external cluster (runner `seed`); the Linear issue carries `runner:seed`.
Every arm of the comparison runs on that cluster with one slice shape.
Before approval it needs a PR from its `exp/*` branch once the code it names has landed on main, and the runner's smoke evidence on that PR.
Design report: `/gpfs/projects/krishna/jiaweigu/firstmate/data/svlm-paper-exp-design/report.md` (sections cited below); summary: <https://linear.app/leonardo6/document/how-native-are-native-vlms-training-campaign-design-summary-a1125cf6377d>.

## Question and hypothesis

A different GPU type, driver or interconnect changes kernels and can move the numerics.
The captain confirmed (steering 2026-10-14) that the external agent establishes the hardware facts itself and stops if they contradict the plan's assumptions (report section 5.2); budgets stay on those assumptions until then.
The replay is the matched anchor run that the experiment workflow requires before any Tillicum number is placed next to an external one.

## Design

### Step 1: hardware facts (stop if any check fails)

| Fact                              | Plan assumes                                                    | How to record it                                                                                                         |
| --------------------------------- | --------------------------------------------------------------- | ------------------------------------------------------------------------------------------------------------------------ |
| GPU model and memory              | H100/H200 class, at least 80 GB                                 | `campaign.py preflight` (torch-reported memory at least 75 GiB); `nvidia-smi --query-gpu=name,memory.total --format=csv` |
| GPUs per node and intra-node link | 8 per node with NVLink, so 4- and 8-GPU slices stay in one node | `nvidia-smi topo -m`                                                                                                     |
| Interconnect for 16-GPU slices    | InfiniBand or RoCE between two nodes                            | `ibstat` / `ibv_devinfo`, and the NCCL all-reduce bus bandwidth of a 2-node 16-GPU `all_reduce_perf` run                 |
| Scheduler wall limit              | at least 24 h per job, with resubmission                        | `scontrol show partition` / `sacctmgr show qos`                                                                          |
| Egress to Azure blob              | at least 1 Gbit/s per node                                      | `devtools/check_egress.slurm`                                                                                            |
| Egress to Azure OpenAI (judge)    | reachable from the nodes that run the judge                     | `devtools/check_egress.slurm`                                                                                            |
| Scratch capacity                  | at least 1 TB node-local or shared scratch                      | `df -h $VLM_SCRATCH`                                                                                                     |
| Software stack                    | torch 2.14.1 / CUDA 13 builds from `uv.lock`                    | the runbook's environment step                                                                                           |

Record every value in the cluster profile (`docs/clusters/seed.md`) and in this spec's Results.
If any fact contradicts the assumption, stop before step 2, comment on the PR with the measured value, and wait for the captain: 40-48 GB GPUs move 4B to ZeRO-2 on more GPUs and 8B to ZeRO-3 or 32 GPUs, and every budget grows by about 1.5x (report section 5.2).

### Step 2: the replay

| Setting                   | Value                                                                                                                                                                                                 |
| ------------------------- | ----------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| Config                    | the fp32 control arm of `train_precision_control.slurm` (continued distillation, ARM-E Stage-1 transplant), exactly as in `docs/training-throughput.md` Validation                                    |
| Steps                     | first 300 optimizer steps of the 22,667-step schedule (same warmup and LR), seed 42                                                                                                                   |
| Tokens per step and slice | 4 GPUs (one node) x GA 2 x 8,000 tokens = 64k                                                                                                                                                         |
| Data                      | encoder-recap-clean-v1 streamed from Azure, the same token stream as the Tillicum runs                                                                                                                |
| Precision                 | fp32 masters, bf16 autocast, default levers on, `compile_decoder_layers` off                                                                                                                          |
| Reference band            | Tillicum baselines A/B/C: mean abs relative loss difference 0.039-0.068%, max step difference 0.30-0.40%, 50-step MA difference at step 300 0.004-0.014%, grad-norm difference after step 50 1.8-2.2% |
| Step-300 quality          | COCO-1000 caption-token NLL and CAPEval (first 100 images, 2048 cap) on the step-300 checkpoint, against Tillicum's baselines A and C                                                                 |

### Evaluation and decision rule

| Setting        | Value                                                                                                                                                                                                                                                                                                                                                                                                       |
| -------------- | ----------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| Primary metric | the four loss and grad-norm differences against Tillicum baseline A                                                                                                                                                                                                                                                                                                                                         |
| Decision rule  | inside the band (no metric above the largest Tillicum-vs-Tillicum value by more than 1.5x) means Tillicum references can be cited beside external results with this run as the anchor; outside the band means every comparison stays within the external cluster and Tillicum numbers are context only; either way Phase 1a proceeds, but a NaN, a loss above 12.3 at step 1 or a diverging curve blocks it |
| Statistics     | the band is the spread of three Tillicum runs; the step-300 quality check uses a paired image bootstrap                                                                                                                                                                                                                                                                                                     |

### Cost and placement

| Setting | Value                                        |
| ------- | -------------------------------------------- |
| GPU-h   | about 2 (4 GPUs x 0.5 h) plus the NCCL check |
| Wall    | under 1 h                                    |
| Where   | external cluster, runner `seed`              |

### Code status

Pieces marked TBD-in-code are not committed yet; pieces on a sibling branch are named as committed there, and the spec is checked against main before its PR opens.

| Piece                                                                                                                                                                              | Owner                                        | Status                                                           |
| ---------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- | -------------------------------------------- | ---------------------------------------------------------------- |
| 300-step replay command and band comparison                                                                                                                                        | svlm-campaign-data (external validation kit) | TBD-in-code                                                      |
| Tillicum reference band recorded by the kit                                                                                                                                        | svlm-campaign-data                           | TBD-in-code                                                      |
| hardware check `devtools/campaign.py preflight` (`devtools/campaign_preflight.slurm`): one 16-GPU job checks every fact of step 1 and ends with `campaign-preflight: ok` or `STOP` | svlm-campaign-train-code                     | on branch fm/svlm-campaign-train-code (9e5ad0e), not yet on main |
| `devtools/check_egress.slurm`                                                                                                                                                      | exists                                       | main                                                             |
| cluster profile `docs/clusters/seed.md`, `devtools/clusters/seed.sh`                                                                                                               | runner seed (first PR)                       | to write                                                         |

## Run

Environment: the external cluster's profile (`docs/clusters/seed.md`, written by runner `seed` with its first PR), venv built from `uv.lock` (torch 2.14.1, transformers 5.19.0), GPU model and count recorded in the profile; submit through `devtools/submit.sh` from a launch checkout at `commit` ([onboarding-external-agent.md](../../docs/onboarding-external-agent.md), steps 10-12); every training arm's command is in [campaign-training.md](../../docs/campaign-training.md).

```bash
# Step 1: one 16-GPU job checks every hardware fact against section 5.2; STOP means stop and report
uv run --no-sync python devtools/campaign.py preflight   # writes preflight.json, ends with campaign-preflight: ok | STOP
devtools/submit.sh eval --time=00:20:00 devtools/check_egress.slurm   # egress detail for the profile
# Step 2: replay (command from the validation kit)
ROOT=$VLM_RUNS_ROOT/2026-10-14-x0-hardware-replay-300-step; VLM_EXPERIMENT=2026-10-14-x0-hardware-replay-300-step VLM_ARM=replay devtools/submit.sh train --parsable <replay launcher, TBD-in-code>
```

Smoke check before approval: not run yet; the runner runs it once the code named here is on main and records the job ids here.

## Expected outputs

- `docs/clusters/seed.md` with every hardware fact
- `<output_root>/replay/` trainer logs and the step-300 checkpoint
- `<output_root>/replay/band.json` (the four differences)

## Evaluation plan

The metrics, checkpoints, primary metric and decision rule are in the Design section's evaluation table, fixed before launch as the workflow requires.
Results use `experiments.py collect` for evaluation outputs and `checkpoint_return.py upload` for checkpoints.

## Results

Filled at the results stage.

## Log

- 2026-10-14: proposed by firstmate (svlm-campaign-linear) from the approved design report (section 14 decisions and the captain's two conditions); code pieces marked TBD-in-code are being built by svlm-campaign-train-code and svlm-campaign-eval-code.
