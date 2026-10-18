---
id: 2026-10-14-p1b-pt4-interpolation-basins
title: "[P1b · Gate A] PT4 Weight interpolation: one basin or several?"
# proposed -> approved -> running -> results -> done, or abandoned (docs/experiment-workflow.md)
status: proposed
owner: firstmate (svlm-campaign-linear)
# The agent that launches it once approved. The runner:<name> label on the Linear issue wins over this field; empty means tillicum, the captain's own agent (docs/experiment-workflow.md#runners).
runner: tillicum
question: Do Stage-2 solutions that share the Stage-1 initialization interpolate linearly without a loss barrier, across objectives and across seeds?
pr: # full https:// URL once the PR is open
# Linear issue (e.g. SMA-12) where the captain discusses and approves; `new --from-linear`, `new --create-linear` or `link` fills it.
linear: SMA-35
# Becomes exp/sma-12-YYYY-MM-DD-slug when linked, so Linear's GitHub integration links the PR.
branch: exp/sma-35-2026-10-14-p1b-pt4-interpolation-basins
# Full SHA the jobs run, recorded at approval. Later commits may only touch experiments/.
commit:
config: none (weight interpolation of existing checkpoints)
launcher: interpolation evaluator (TBD-in-code)
# The cluster profile the jobs run on (docs/clusters/<name>.md); required once launched.
cluster:
# Absolute path on the runner's cluster, normally $VLM_RUNS_ROOT/<id>.
output_root: $VLM_RUNS_ROOT/2026-10-14-p1b-pt4-interpolation-basins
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

# [P1b · Gate A] PT4 Weight interpolation: one basin or several?

**Phase 1b candidate, gated on Gate A.**
It stays proposed until the captain reads the E1.1 0.6B gap decomposition and funds this item; approving the overall plan did not approve this run.
It needs the E1.1 and D2.1 checkpoints returned to Azure.
Runs on Tillicum (runner `tillicum`), short `--qos=debug` jobs on `gpu-h200-mig`.
Evaluation only, on checkpoints fetched with `checkpoint_return.py fetch`.
Design report: `/gpfs/projects/krishna/jiaweigu/firstmate/data/svlm-paper-exp-design/report.md` (sections cited below); summary: <https://linear.app/leonardo6/document/how-native-are-native-vlms-training-campaign-design-summary-a1125cf6377d>.

## Question and hypothesis

2610.18598 found that projectors trained from the same initialization on different data interpolate linearly, while different seeds do not ("initialization selects the basin, data selects the solution within it").
If the CE-only and retention models interpolate without a barrier, retention only moves the model within one basin; if even different seeds interpolate, Stage-2 solutions are pinned by the shared Stage-1 initialization.

## Design

### Pairs

| Pair            | Endpoint A                | Endpoint B                                    | What differs                                         |
| --------------- | ------------------------- | --------------------------------------------- | ---------------------------------------------------- |
| objective       | E1.1 N-dist s42 (CE-only) | D2.1 N-dist + retention s42                   | objective, same init and data order                  |
| seed            | E1.1 N-dist s42           | E1.1 N-dist s43                               | data order and init of nothing else (Stage-1 shared) |
| data (optional) | N-dist on encoder-recap   | N-dist on ReCap-CC12M (the Gate-C bridge run) | data; runs only if the bridge run exists             |

W_alpha = (1 - alpha) W_A + alpha W_B at alpha in {0, 0.25, 0.5, 0.75, 1}, every tensor including the visual experts.

### Evaluation and decision rule

| Setting        | Value                                                                                                |
| -------------- | ---------------------------------------------------------------------------------------------------- |
| Metrics        | COCO-1000 caption-token NLL and ReCap-256 shuffled-minus-image gap at each alpha                     |
| Primary metric | barrier = the largest excess of the interpolated NLL over the straight line between the endpoints    |
| Decision rule  | a barrier larger than twice its bootstrap CI half-width means different basins; none means one basin |
| Statistics     | paired image bootstrap at each alpha                                                                 |

### Cost and placement

| Setting | Value                                  |
| ------- | -------------------------------------- |
| GPU-h   | about 5 MIG-h                          |
| Where   | Tillicum `gpu-h200-mig`, `--qos=debug` |

### Code status

Pieces marked TBD-in-code are not committed yet; pieces on a sibling branch are named as committed there, and the spec is checked against main before its PR opens.

| Piece                                        | Owner                   | Status      |
| -------------------------------------------- | ----------------------- | ----------- |
| interpolation evaluator over two checkpoints | svlm-campaign-eval-code | TBD-in-code |
| `checkpoint_return.py fetch`                 | exists                  | main        |

## Run

Environment: cluster `tillicum` ([docs/clusters/tillicum.md](../../docs/clusters/tillicum.md)), venv `small-vlm-t214` (torch 2.14.1, transformers 5.19.0), modules `gcc/13.4.0 cuda/13.0.0`, account `video`, `gpu-h200-mig` slices under `--qos=debug`.

```bash
uv run --no-sync python devtools/checkpoint_return.py fetch <E1.1 id>   # and the D2.1 id
# then one MIG debug job per pair (TBD-in-code)
```

Smoke check before approval: not run yet; the runner runs it once the code named here is on main and records the job ids here.

## Expected outputs

- `<output_root>/<pair>/alpha-<a>.json`

## Evaluation plan

The metrics, checkpoints, primary metric and decision rule are in the Design section's evaluation table, fixed before launch as the workflow requires.
Results use `experiments.py collect` for evaluation outputs and `checkpoint_return.py upload` for checkpoints.

## Results

Filled at the results stage.

## Log

- 2026-10-14: proposed by firstmate (svlm-campaign-linear) from the approved design report (section 14 decisions and the captain's two conditions); code pieces marked TBD-in-code are being built by svlm-campaign-train-code and svlm-campaign-eval-code.
