---
id: 2026-10-14-x0-hardware-replay-300-step
title: "[P0-X] External cluster facts and the 300-step replay of the fp32 control against Tillicum's band"
# proposed -> approved -> running -> results -> done, or abandoned (docs/experiment-workflow.md)
status: proposed
owner: firstmate (svlm-campaign-linear)
# The agent that launches it once approved. The runner:<name> label on the Linear issue wins over this field; empty means tillicum, the captain's own agent (docs/experiment-workflow.md#runners).
runner: seed
question: Does the external cluster meet the plan's hardware assumptions, and do the first 300 steps of the fp32 control config replayed there land inside Tillicum's run-to-run band?
pr: https://github.com/leo1oel/small-vlm/pull/47
# Linear issue (e.g. SMA-12) where the captain discusses and approves; `new --from-linear`, `new --create-linear` or `link` fills it.
linear: SMA-19
# Becomes exp/sma-12-YYYY-MM-DD-slug when linked, so Linear's GitHub integration links the PR.
branch: exp/sma-19-2026-10-14-x0-hardware-replay-300-step
# Full SHA the jobs run, recorded at approval. Later commits may only touch experiments/.
commit:
config: exp-native-qwen3-siglip2-naflex-arm-e-attn-copy-continued-distill-caption-full (the fp32 control, default levers)
launcher: devtools/cluster_facts.slurm; devtools/replay_validation.slurm <name> (docs/clusters/validation.md steps 1-2)
# The cluster profile the jobs run on (docs/clusters/<name>.md); required once launched.
cluster:
# Absolute path on the runner's cluster, normally $VLM_RUNS_ROOT/<id>.
output_root: $VLM_RUNS_ROOT/2026-10-14-x0-hardware-replay-300-step
gpu_budget: "a few 1-GPU check jobs, one 1-GPU replay (about 8 min) and one 4-GPU replay (a few minutes): under 2 GPU-h"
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

# [P0-X] External cluster facts and the 300-step replay of the fp32 control against Tillicum's band

**Phase 0, external-cluster validation, approved in section 14 (decision 1).**
It must pass before any Phase-1a job is launched on the external cluster.
Runs on the external cluster (runner `seed`); the Linear issue carries `runner:seed`.
Every arm of the comparison runs on that cluster with one slice shape.
Before approval it needs a PR from its `exp/*` branch once the code it names has landed on main, and the runner's smoke evidence on that PR.
Design report: `/gpfs/projects/krishna/jiaweigu/firstmate/data/svlm-paper-exp-design/report.md` (sections cited below); summary: <https://linear.app/leonardo6/document/how-native-are-native-vlms-training-campaign-design-summary-a1125cf6377d>.

## Question and hypothesis

A different GPU type, driver or interconnect changes kernels and can move the numerics.
The captain confirmed (steering 2026-10-14) that the external agent establishes the hardware facts itself and stops if they contradict the plan's assumptions (report section 5.2); budgets stay on those assumptions until the captain decides otherwise.
The replay is the matched anchor run that the experiment workflow requires before any Tillicum number is placed next to an external one.

## Design

### Step 1: the cluster's facts (stop on any STOP or unknown)

| Fact                                          | Plan assumes                                            | Answered by                                                                                                                                             |
| --------------------------------------------- | ------------------------------------------------------- | ------------------------------------------------------------------------------------------------------------------------------------------------------- |
| GPU model and memory                          | H100/H200 class, at least 80 GB                         | `cluster_facts.slurm` `gpu-memory`                                                                                                                      |
| GPUs per node                                 | 8 per node, so 4- and 8-GPU slices stay inside one node | `cluster_facts.slurm` `gpus-per-node`                                                                                                                   |
| Intra-node link                               | NVLink between a node's GPUs                            | `cluster_facts.slurm` `nvlink`                                                                                                                          |
| Interconnect for 16-GPU slices                | InfiniBand or RoCE between two nodes                    | `cluster_facts.slurm` `fabric-16gpu`; the measured all-reduce bus bandwidth of a 16-GPU slice from `campaign.py preflight` once the launcher is on main |
| Scheduler wall limit                          | at least 24 h per job, with resubmission                | `cluster_facts.slurm` `wall-limit` (QoS limits printed beside it)                                                                                       |
| Scratch capacity                              | at least 1 TB under `VLM_SCRATCH`                       | `cluster_facts.slurm` `scratch`                                                                                                                         |
| Software stack                                | torch 2.14.1 / CUDA 13 from `uv.lock` runs              | `check_gpu.slurm` ending `gpu-check: ok` (runbook step 8)                                                                                               |
| Egress to Azure blob and Azure OpenAI (judge) | reachable from the training nodes                       | `check_egress.slurm` on the `train` shape: `azure-blob-egress`, `azure-openai-egress`                                                                   |
| Bandwidth to Azure                            | at least 1 Gbit/s per node                              | the `azure` step of `benchmark_streaming_sources.slurm` (SMA-21): steady-state `rx_mb_per_s` against 125 MB/s                                           |

Record every value on the cluster profile page (`docs/clusters/seed.md`) and in this spec's Results, with the job ids.
When any line says `STOP` or `unknown`, or `check_gpu`, `check_egress` or the Azure rate falls short, do not start Phase 1: write the facts into the Results and a PR comment and wait for the captain.
Smaller GPUs (40-48 GB) mean ZeRO-2 for 4B and ZeRO-3 or 32 GPUs for 8B and about 1.5 times every budget; never change a slice shape or arm to fit the cluster without the captain.

### Step 2: the replay

| Setting          | Value                                                                                                                                                                                                                                   |
| ---------------- | --------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| Config           | `exp-native-qwen3-siglip2-naflex-arm-e-attn-copy-continued-distill-caption-full`, fp32 master weights, default throughput levers, the ARM-E Stage-1 transplant (`fetch_azure_assets.py --only checkpoint`)                              |
| Steps            | the first 300 optimizer steps of the full 22,667-step schedule, seed 42                                                                                                                                                                 |
| Shapes           | 4xgpu-ga2 (4 GPUs x GA 2 x 8,000 tokens, the one that counts, since every 0.6B comparison runs on 4-GPU slices) and 1xgpu-ga8 as a cheaper first check; 8 loader workers per rank, because the worker count is part of the sample order |
| Data             | encoder-recap-clean-v1 from the Azure stream or a local copy; the token stream must equal the reference's at every step                                                                                                                 |
| Reference        | `devtools/replay_reference/control-fp32-300.json`: Tillicum jobs 354162-354164 and 354177 (4xH200) and 360986/360987 (1xH200, bitwise identical)                                                                                        |
| Band (4xgpu-ga2) | mean abs relative loss difference 0.0685%, max step difference 0.399%, 50-step MA difference at step 300 0.0255%, grad-norm difference after step 50 2.17%; the 1-GPU shape takes the same band                                         |

### Evaluation and decision rule

| Setting        | Value                                                                                                                                                                                                                                                                                                                                                                                                                                                                                       |
| -------------- | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| Primary metric | `replay-compare.json`: token-stream equality, finiteness, and the four metrics against the reference run of the shape                                                                                                                                                                                                                                                                                                                                                                       |
| Decision rule  | a replay passes when it consumed exactly the reference's token stream, logged no non-finite loss or grad norm, and each metric is no larger than the band; a pass makes this run the matched anchor, so Tillicum references can be cited beside external results; a token-stream mismatch is a data or loader difference to fix first; a numerics failure keeps every comparison within the external cluster with Tillicum numbers as context only, and goes to the captain before Phase 1a |
| Statistics     | the band is the largest pairwise difference among Tillicum's recorded runs of the shape (`docs/clusters/validation.md`)                                                                                                                                                                                                                                                                                                                                                                     |

### Cost and placement

| Setting | Value                           |
| ------- | ------------------------------- |
| GPU-h   | under 2                         |
| Wall    | under 1 h                       |
| Where   | external cluster, runner `seed` |

### Code status

Pieces marked TBD-in-code are not committed yet; pieces on a sibling branch are named as committed there, and the spec is checked against main before its PR opens.

| Piece                                                                                                   | Owner                     | Status                                                           |
| ------------------------------------------------------------------------------------------------------- | ------------------------- | ---------------------------------------------------------------- |
| `devtools/cluster_facts.slurm`, `devtools/check_egress.slurm`, `devtools/check_gpu.slurm`               | svlm-campaign-data / main | on main (ffeee04)                                                |
| `devtools/replay_validation.slurm`, `devtools/compare_replay_curves.py` and the Tillicum reference runs | svlm-campaign-data        | on main (ffeee04)                                                |
| 16-GPU all-reduce check `devtools/campaign.py preflight`                                                | svlm-campaign-train-code  | on branch fm/svlm-campaign-train-code (9e5ad0e), not yet on main |
| cluster profile `docs/clusters/seed.md`, `devtools/clusters/seed.sh`                                    | runner seed (first PR)    | to write                                                         |

## Run

Environment: the external cluster's profile (`docs/clusters/seed.md`, written by runner `seed` with its first PR), venv built from `uv.lock` (torch 2.14.1, transformers 5.19.0), GPU model and count recorded in the profile; submit through `devtools/submit.sh` from a launch checkout at `commit` ([onboarding-external-agent.md](../../docs/onboarding-external-agent.md), steps 10-12); every training arm's command is in [campaign-training.md](../../docs/campaign-training.md).

```bash
# Step 1: the facts (docs/clusters/validation.md); any STOP or unknown means stop and report
devtools/submit.sh train --gpus=1 --cpus-per-task=1 --mem=8G --time=00:10:00 devtools/cluster_facts.slurm
devtools/submit.sh train --gpus=1 --cpus-per-task=1 --mem=2G devtools/check_egress.slurm
# Step 2: the replays (the 1-GPU one first, under a short QoS when the cluster has one)
devtools/submit.sh train --gpus=1 --cpus-per-task=8 --mem=150G --time=00:45:00 devtools/replay_validation.slurm seed-1gpu
devtools/submit.sh train --time=01:00:00 devtools/replay_validation.slurm seed-4gpu
# verdicts: $VLM_RUNS_ROOT/replay-validation/<name>-<job>/replay-compare.txt
```

Smoke check before approval: not run yet; the runner runs it once the code named here is on main and records the job ids here.

## Expected outputs

- `docs/clusters/seed.md` with every fact and the job ids
- `$VLM_RUNS_ROOT/replay-validation/<name>-<job>/`: `train.log`, `trainer_state-300.json`, `meta.txt`, `gpus.txt`, `replay-compare.{txt,json}` (the step-300 checkpoint is deleted), collected into `results/replay-<shape>/`

## Evaluation plan

The metrics, checkpoints, primary metric and decision rule are in the Design section's evaluation table, fixed before launch as the workflow requires.
Results use `experiments.py collect` for evaluation outputs and `checkpoint_return.py upload` for checkpoints.

## Results

Filled at the results stage.

## Log

- 2026-10-14: proposed by firstmate (svlm-campaign-linear) from the approved design report (section 14 decisions and the captain's two conditions); code pieces marked TBD-in-code are being built by svlm-campaign-train-code and svlm-campaign-eval-code.
