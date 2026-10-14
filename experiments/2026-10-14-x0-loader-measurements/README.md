---
id: 2026-10-14-x0-loader-measurements
title: "[P0-X] Data-loader measurements: Azure energon streaming vs Hugging Face streaming"
# proposed -> approved -> running -> results -> done, or abandoned (docs/experiment-workflow.md)
status: proposed
owner: firstmate (svlm-campaign-linear)
# The agent that launches it once approved. The runner:<name> label on the Linear issue wins over this field; empty means tillicum, the captain's own agent (docs/experiment-workflow.md#runners).
runner: seed
question: On the external cluster's compute nodes, does Azure energon streaming sustain at least twice each rank's consumption with exact resume, and would Hugging Face streaming?
pr: # full https:// URL once the PR is open
# Linear issue (e.g. SMA-12) where the captain discusses and approves; `new --from-linear`, `new --create-linear` or `link` fills it.
linear: SMA-21
# Becomes exp/sma-12-YYYY-MM-DD-slug when linked, so Linear's GitHub integration links the PR.
branch: exp/sma-21-2026-10-14-x0-loader-measurements
# Full SHA the jobs run, recorded at approval. Later commits may only touch experiments/.
commit:
config: none (loader only)
launcher: loader measurement script from svlm-campaign-data (TBD-in-code); `devtools/benchmark_data_loader.slurm` for Azure
# The cluster profile the jobs run on (docs/clusters/<name>.md); required once launched.
cluster:
# Absolute path on the runner's cluster, normally $VLM_RUNS_ROOT/<id>.
output_root: $VLM_RUNS_ROOT/2026-10-14-x0-loader-measurements
gpu_budget: 0 GPU-h (CPU jobs, about 1 h)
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

# [P0-X] Data-loader measurements: Azure energon streaming vs Hugging Face streaming

**Phase 0, external-cluster validation, approved in section 14 (decision 1).**
It must pass before any Phase-1a job is launched on the external cluster.
Runs on the external cluster (runner `seed`); the Linear issue carries `runner:seed`.
Every arm of the comparison runs on that cluster with one slice shape.
CPU only; the Tillicum side is run once by svlm-campaign-data for reference.
Before approval it needs a PR from its `exp/*` branch once the code it names has landed on main, and the runner's smoke evidence on that PR.
Design report: `/gpfs/projects/krishna/jiaweigu/firstmate/data/svlm-paper-exp-design/report.md` (sections cited below); summary: <https://linear.app/leonardo6/document/how-native-are-native-vlms-training-campaign-design-summary-a1125cf6377d>.

## Question and hypothesis

At 0.6B one 4-GPU slice consumes about 152 samples/s; 16 slices need about 120-200 MB/s in aggregate.
Azure streaming with the 8 MB-line MSC config delivers 382 samples/s per rank on Tillicum with exact resume; HF streaming loses shuffle buffers on resume by design, shares Hub rate limits across the fleet, and reads every shard on every rank when the shard count does not divide the world size.
The captain chose staging to Azure (section 14, decision 6); this confirms it on the external cluster before Phase 1a.

## Design

### Units

| Test                     | Setup                                                                                                                                    | Recorded                                              |
| ------------------------ | ---------------------------------------------------------------------------------------------------------------------------------------- | ----------------------------------------------------- |
| Azure energon throughput | encoder-recap-clean-v1 from Azure, 8 workers per rank, 10 min                                                                            | samples/s per rank, MB/s, stalls                      |
| HF streaming throughput  | lmms-lab/LLaVA-ReCap-CC12M through `datasets` streaming and `StatefulDataLoader`, 8 workers, 10 min                                      | samples/s, bytes per sample, request count, HTTP 429s |
| Resume exactness         | 2 ranks x 2 workers; save at sample 5,000, restart, compare the next 5,000 keys with an uninterrupted run, with and without `.shuffle()` | first mismatching key, mismatch count                 |
| Node split               | `split_dataset_by_node` at world sizes 4, 8, 16 on the 943-file set                                                                      | bytes read per rank                                   |

### Evaluation and decision rule

| Setting        | Value                                                                                                                                                                                                                                                                        |
| -------------- | ---------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| Primary metric | sustained samples/s per rank against consumption (152 samples/s per 4-GPU slice at 0.6B), and resume exactness                                                                                                                                                               |
| Decision rule  | a loader is acceptable only if one rank sustains at least twice its consumption with zero 429s at the planned total worker count and resume is exact; Azure streaming passing keeps the plan; Azure failing means a one-time copy to local disk with `fetch_azure_assets.py` |
| Statistics     | none                                                                                                                                                                                                                                                                         |

### Cost and placement

| Setting | Value                                         |
| ------- | --------------------------------------------- |
| GPU-h   | 0                                             |
| Wall    | about 1 h of CPU jobs                         |
| Where   | external cluster compute nodes, runner `seed` |

### Code status

Pieces marked TBD-in-code are not committed yet; pieces on a sibling branch are named as committed there, and the spec is checked against main before its PR opens.

| Piece                                                                | Owner              | Status      |
| -------------------------------------------------------------------- | ------------------ | ----------- |
| HF-vs-Azure loader measurement script (report section 5.3 steps 2-4) | svlm-campaign-data | TBD-in-code |
| `devtools/benchmark_data_loader.slurm`                               | exists             | main        |

## Run

Environment: the external cluster's profile (`docs/clusters/seed.md`, written by runner `seed` with its first PR), venv built from `uv.lock` (torch 2.14.1, transformers 5.19.0), GPU model and count recorded in the profile; submit through `devtools/submit.sh` from a launch checkout at `commit` ([onboarding-external-agent.md](../../docs/onboarding-external-agent.md), steps 10-12); every training arm's command is in [campaign-training.md](../../docs/campaign-training.md).

```bash
# CPU jobs from the validation kit (TBD-in-code)
```

Smoke check before approval: not run yet; the runner runs it once the code named here is on main and records the job ids here.

## Expected outputs

- `<output_root>/loader/*.json`

## Evaluation plan

The metrics, checkpoints, primary metric and decision rule are in the Design section's evaluation table, fixed before launch as the workflow requires.
Results use `experiments.py collect` for evaluation outputs and `checkpoint_return.py upload` for checkpoints.

## Results

Filled at the results stage.

## Log

- 2026-10-14: proposed by firstmate (svlm-campaign-linear) from the approved design report (section 14 decisions and the captain's two conditions); code pieces marked TBD-in-code are being built by svlm-campaign-train-code and svlm-campaign-eval-code.
