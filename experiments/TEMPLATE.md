---
id: YYYY-MM-DD-slug
title: One-line name of the experiment
# proposed -> approved -> running -> results -> done, or abandoned (docs/experiment-workflow.md)
status: proposed
owner: who runs it (agent task name or person)
# The agent that launches it once approved. The runner:<name> label on the Linear issue wins over this field; empty means tillicum, the captain's own agent (docs/experiment-workflow.md#runners).
runner:
question: The one question this experiment answers, phrased so the result can say yes or no.
pr: # full https:// URL once the PR is open
# Linear issue (e.g. SMA-12) where the captain discusses and approves; `new --from-linear`, `new --create-linear` or `link` fills it.
linear:
# Becomes exp/sma-12-YYYY-MM-DD-slug when linked, so Linear's GitHub integration links the PR.
branch: exp/YYYY-MM-DD-slug
# Full SHA the jobs run, recorded at approval. Later commits may only touch experiments/.
commit:
config: exp-... # primary Hydra config (-cn)
launcher: devtools/....slurm <args>
# The cluster profile the jobs run on (docs/clusters/<name>.md); required once launched.
cluster:
output_root: /gpfs/scrubbed/jiawei/vision-distill-stage1/YYYYMMDD-slug
gpu_budget: N jobs x 4 H200 x H h
# The Slurm jobs (or, off Slurm, launch ids) whose completion finishes the run; move superseded jobs to the Log.
jobs: []
#  - {id: 123456, arm: baseline, kind: train}
result: # one line, filled at the results stage
# W&B (project small-vlm, group = id; runs are named <id>/<arm>): `experiments.py wandb <id>` and `sync` fill runs with each arm's run URL; report is an optional W&B report URL.
wandb:
  runs: {}
  report:
---

# One-line name of the experiment

## Question and hypothesis

What we want to learn, why it matters now, and what we expect to see.
Name the earlier result or report this builds on.

## Design

| Arm      | What differs | Command or overrides                      |
| -------- | ------------ | ----------------------------------------- |
| baseline | nothing      | `sbatch devtools/....slurm baseline full` |

Everything not in this table is held fixed: data, seed, schedule, environment, evaluation.
Say why the step budget is enough to answer the question.

## Run

Environment: cluster `tillicum` ([docs/clusters/tillicum.md](../../docs/clusters/tillicum.md)), venv `/gpfs/scrubbed/jiawei/venvs/small-vlm-t214`, modules `gcc/13.4.0 cuda/13.0.0`, account `video`, GPUs H200.
On another cluster, name its profile, venv, GPU type and anything that differs from Tillicum.

```bash
# from a worktree checked out at `commit`; VLM_EXPERIMENT and VLM_ARM name the W&B run <id>/<arm>
REPO=$PWD VLM_EXPERIMENT=YYYY-MM-DD-slug VLM_ARM=baseline sbatch devtools/....slurm baseline full
```

Smoke check before approval (job id and what it showed):

## Expected outputs

- Checkpoints: `<output_root>/<arm>/checkpoint-*` (milestones: ...).
- Logs: `<output_root>/logs/%j.out`.
- Evaluation outputs: `<output_root>/<arm>/eval/`.

## Evaluation plan

Metrics, the checkpoints they run on, the launcher for each, and the decision rule: which outcome answers the question which way, and how large a difference counts given known noise.

## Results

Filled at the results stage.
Lead with the answer to the question, then the table, then caveats.
Link the W&B group and embed 1-3 key curves (`experiments.py wandb <id> --metric train/loss` writes `figures/wandb-<metric>.png`), which the Linear results comment also shows.
Small figures go in `figures/` next to this file; large artifacts stay under `output_root` and are linked by path.

## Log

- YYYY-MM-DD: proposed.
