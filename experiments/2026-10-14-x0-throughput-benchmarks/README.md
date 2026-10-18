---
id: 2026-10-14-x0-throughput-benchmarks
title: "[P0-X] Per-arm, per-size 150-step throughput benchmarks on the external cluster"
# proposed -> approved -> running -> results -> done, or abandoned (docs/experiment-workflow.md)
status: proposed
owner: firstmate (svlm-campaign-linear)
# The agent that launches it once approved. The runner:<name> label on the Linear issue wins over this field; empty means tillicum, the captain's own agent (docs/experiment-workflow.md#runners).
runner: seed
question: What are the measured seconds per step, tokens per second and peak memory of every arm type at every model size on its fixed slice shape, and does any rung need a larger slice?
pr: https://github.com/leo1oel/small-vlm/pull/53
# Linear issue (e.g. SMA-12) where the captain discusses and approves; `new --from-linear`, `new --create-linear` or `link` fills it.
linear: SMA-20
# Becomes exp/sma-12-YYYY-MM-DD-slug when linked, so Linear's GitHub integration links the PR.
branch: exp/sma-20-2026-10-14-x0-throughput-benchmarks
# Full SHA the jobs run, recorded at approval. Later commits may only touch experiments/.
commit:
config: exp-campaign-<arm> for n-none, n-dist, x-none, x-dist, x-sig
launcher: devtools/campaign.py submit <arm> --size <0.6b|1.7b|4b|8b> --seed 42 --mode bench; devtools/campaign.py bench-summary <run dir>
# The cluster profile the jobs run on (docs/clusters/<name>.md); required once launched.
cluster:
# Absolute path on the runner's cluster, normally $VLM_RUNS_ROOT/<id>.
output_root: $VLM_RUNS_ROOT/2026-10-14-x0-throughput-benchmarks
gpu_budget: 11 jobs, about 15 GPU-h in total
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

# [P0-X] Per-arm, per-size 150-step throughput benchmarks on the external cluster

**Phase 0, external-cluster validation, approved in section 14 (decision 1).**
It must pass before any Phase-1a job is launched on the external cluster.
Runs on the external cluster (runner `seed`); the Linear issue carries `runner:seed`.
Every arm of the comparison runs on that cluster with one slice shape.
Before approval it needs a PR from its `exp/*` branch once the code it names has landed on main, and the runner's smoke evidence on that PR.
Design report: `/gpfs/projects/krishna/jiaweigu/firstmate/data/svlm-paper-exp-design/report.md` (sections cited below); summary: <https://linear.app/leonardo6/document/how-native-are-native-vlms-training-campaign-design-summary-a1125cf6377d>.

## Question and hypothesis

Every budget in the plan comes from one measured 0.6B workload (0.371 s/step on 4xH200) and parameter- or FLOP-scaled estimates for the other sizes (report section 5.2, +/-30-50%).
This benchmark replaces them before Phase 1a, decides whether X-sig fits the native contract on memory, and decides whether the 8B ladder needs 32-GPU slices.

## Design

### Units

| Size | Arm types                                                                                                              | Slice (GPUs x GA x per-GPU tokens) | Jobs | GPU-h   |
| ---- | ---------------------------------------------------------------------------------------------------------------------- | ---------------------------------- | ---- | ------- |
| 0.6B | N-none, N-dist, X-none, X-dist, X-sig                                                                                  | 4 x GA 2 x 8k                      | 5    | about 5 |
| 1.7B | N-none, X-sig (N-dist reads the 1.7B Stage-1 checkpoint, which is not on Azure; the native arms share their step cost) | 8 x GA 1 x 8k                      | 2    | about 3 |
| 4B   | N-none, X-sig (ZeRO-2)                                                                                                 | 16 x GA 1 x 4k                     | 2    | about 4 |
| 8B   | N-none, X-sig (ZeRO-2)                                                                                                 | 16 x GA 1 x 4k                     | 2    | about 5 |

Each job runs 150 optimizer steps of the full config (same data stream, levers, precision) and reports steady-state seconds per step over steps 50-150, real tokens per second, peak allocated memory per GPU and samples per step.
The 4B and 8B jobs also validate the two-node launch through the cluster profile (torchrun rendezvous over Slurm).

### Evaluation and decision rule

| Setting        | Value                                                                                                                                                                                                                                                                                             |
| -------------- | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| Primary metric | steady-state seconds per step, converted to GPU-h for one 1.33M-sample run and one 5.3M-sample run per arm and size                                                                                                                                                                               |
| Decision rule  | the measured numbers replace the report's section 5.2 table in every spec's budget; if an 8B 5.3M run exceeds about 40 h on 16 GPUs, all three 8B arms move together to 32-GPU slices; an arm that does not fit in memory on its slice blocks Phase 1a for that size and goes back to the captain |
| Statistics     | none (deterministic timing; report the spread over steps 50-150)                                                                                                                                                                                                                                  |

### Cost and placement

| Setting | Value                               |
| ------- | ----------------------------------- |
| GPU-h   | about 15                            |
| Wall    | 1-2 h, the 16-GPU jobs back to back |
| Where   | external cluster, runner `seed`     |

### Open settings for review

- The Qwen3-1.7B, 4B and 8B revisions are Tillicum's `refs/main` (1.7B `70d244cc`, 4B `1cfa9a72`, 8B `b968826d`); the 16-GPU rows also exercise the two-node launch that Smoke 7 (SMA-53) checks first.

### Code status

Pieces marked TBD-in-code are not committed yet; pieces on a sibling branch are named as committed there, and the spec is checked against main before its PR opens.

| Piece                                                                                                                      | Owner                    | Status            |
| -------------------------------------------------------------------------------------------------------------------------- | ------------------------ | ----------------- |
| `devtools/campaign.py submit <arm> --size <s> --mode bench` (150 steps) and `devtools/campaign.py bench-summary <run dir>` | svlm-campaign-train-code | on main (b055fde) |
| Qwen3-4B / Qwen3-8B model configs and ZeRO-2 path                                                                          | svlm-campaign-train-code | on main (b055fde) |
| `devtools/benchmark_training_throughput.slurm` (0.6B control)                                                              | exists                   | main              |

## Run

Environment: the external cluster's profile (`docs/clusters/seed.md`, written by runner `seed` with its first PR), venv built from `uv.lock` (torch 2.14.1, transformers 5.19.0), GPU model and count recorded in the profile; submit through `devtools/submit.sh` from a launch checkout at `commit` ([onboarding-external-agent.md](../../docs/onboarding-external-agent.md), steps 10-12); every training arm's command is in [campaign-training.md](../../docs/campaign-training.md).

```bash
# before launch, on a login or transfer node: the three larger Qwen3 models at Tillicum's pinned revisions (runbook step 9's loop)
for spec in Qwen/Qwen3-1.7B@70d244cc86ccca08cf5af4e1e306ecf908b1ad5e Qwen/Qwen3-4B@1cfa9a7208912126459214e8b04321603b3df60c \
  Qwen/Qwen3-8B@b968826d9c46dd6066d109eabc6255188de91218; do
  repo=${spec%@*} sha=${spec#*@} cache=$VLM_HF_HOME/hub/models--${repo//\//--}
  HF_HOME=$VLM_HF_HOME uv run --no-sync hf download "$repo" --revision "$sha" --max-workers 1
  mkdir -p "$cache/refs" && printf %s "$sha" > "$cache/refs/main"
done
ROOT=$VLM_RUNS_ROOT/2026-10-14-x0-throughput-benchmarks; export VLM_LOG_DIR=$ROOT/logs VLM_EXPERIMENT=2026-10-14-x0-throughput-benchmarks
for ARM in n-none n-dist x-none x-dist x-sig; do uv run --no-sync python devtools/campaign.py submit $ARM --size 0.6b --seed 42 --mode bench; done
for ARM in n-none x-sig; do uv run --no-sync python devtools/campaign.py submit $ARM --size 1.7b --seed 42 --mode bench; done
for SIZE in 4b 8b; do for ARM in n-none x-sig; do uv run --no-sync python devtools/campaign.py submit $ARM --size $SIZE --seed 42 --mode bench; done; done
# after each job: uv run --no-sync python devtools/campaign.py bench-summary $ROOT/<arm>/<size>/s42/cosine-bench --drop-weights
```

Smoke check before approval: not run yet; the runner runs it once the code named here is on main and records the job ids here.

## Expected outputs

- `<output_root>/<size>-<arm>/throughput.json`
- a summary table in Results that the other specs' budgets cite

## Evaluation plan

The metrics, checkpoints, primary metric and decision rule are in the Design section's evaluation table, fixed before launch as the workflow requires.
Results use `experiments.py collect` for evaluation outputs and `checkpoint_return.py upload` for checkpoints.

## Results

Filled at the results stage.

## Log

- 2026-10-14: proposed by firstmate (svlm-campaign-linear) from the approved design report (section 14 decisions and the captain's two conditions); code pieces marked TBD-in-code are being built by svlm-campaign-train-code and svlm-campaign-eval-code.
