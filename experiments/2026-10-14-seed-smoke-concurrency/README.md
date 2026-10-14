---
id: 2026-10-14-seed-smoke-concurrency
title: "[P0-X] Smoke 5: two 4-GPU training jobs at once on the seed cluster, each on its own slice"
# proposed -> approved -> running -> results -> done, or abandoned (docs/experiment-workflow.md)
status: proposed
owner: firstmate (svlm-seed-smoke)
# The agent that launches it once approved. The runner:<name> label on the Linear issue wins over this field; empty means tillicum, the captain's own agent (docs/experiment-workflow.md#runners).
runner: seed
question: When runner seed submits two 4-GPU Stage-2 jobs at once, does each get exactly 4 GPUs on one node with its own GPUs and caches, and do both train as a lone job would, matching each other within the run-to-run band?
pr: https://github.com/leo1oel/small-vlm/pull/44
# Linear issue (e.g. SMA-12) where the captain discusses and approves; `new --from-linear`, `new --create-linear` or `link` fills it.
linear: SMA-51
# Becomes exp/sma-12-YYYY-MM-DD-slug when linked, so Linear's GitHub integration links the PR.
branch: exp/sma-51-2026-10-14-seed-smoke-concurrency
# Full SHA the jobs run, recorded at approval. Later commits may only touch experiments/.
commit:
config: exp-native-qwen3-siglip2-naflex-arm-e-attn-copy-continued-distill-caption-full
launcher: devtools/train_precision_control.slurm control fp32 full, stopped at step 150 by VLM_SEGMENT_STEPS=150, two jobs submitted together
# The cluster profile the jobs run on (docs/clusters/<name>.md); required once launched.
cluster:
# Absolute path on the runner's cluster, normally $VLM_RUNS_ROOT/<id>.
output_root: $VLM_RUNS_ROOT/2026-10-14-seed-smoke-concurrency (the runner records the absolute path at launch)
gpu_budget: 2 train jobs x 4 GPUs x under 30 min, about 4 GPU-hours at most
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

# [P0-X] Smoke 5: two 4-GPU training jobs at once on the seed cluster, each on its own slice

Smoke 5 of 6 for runner `seed`; run it after Smoke 1, whose setup it reuses.
Follow [docs/onboarding-external-agent.md](../../docs/onboarding-external-agent.md) for every step; this spec says what runs and what counts as passing.

## Question and hypothesis

The campaign runs many 4-GPU slices side by side, often two on one 8-GPU node, and the runbook's rule for several experiments at once is that each job keeps its slice shape.
Two jobs on one node can still collide: on the same GPUs if the scheduler does not bind them, on the same `torchrun` port, on one streaming cache, or on a shared network link that slows both.
This smoke submits two identical short runs together and checks that Slurm gives each its own 4 GPUs on one node, that nothing is shared that should not be, and that both train as one alone does.
Because the two runs are identical (seed 42, same data), their difference is also the seed cluster's own run-to-run noise, the counterpart of Tillicum's band in Smoke 2.

## Design

| Arm | What runs                                                                            | Submitted       |
| --- | ------------------------------------------------------------------------------------ | --------------- |
| a   | fp32 control arm, 4 GPUs of one node, full schedule horizon, stopped after 150 steps | together with b |
| b   | identical to a, its own output root                                                  | together with a |

150 steps keeps both inside the default-levers steady state (about 0.37 s per step on 4 H200s) for about a minute each after start-up, long enough to measure step time while both run.

## Run

Environment: the cluster profile from Smoke 1 (bring it onto this branch as runbook step 5 says; the approval covers it, see Smoke 1's Run section) and the same venv.

Before launch (runbook step 10), the runbook's four-step smoke of the same launcher; it does not need to run twice.

After approval, from the launch checkout (runbook step 11), submit both at once, with no dependency between them:

```bash
ID=2026-10-14-seed-smoke-concurrency; ROOT=$VLM_RUNS_ROOT/$ID; export VLM_LOG_DIR=$ROOT/logs VLM_EXPERIMENT=$ID
A=$(PRECISION_CONTROL_ROOT=$ROOT/a VLM_ARM=a VLM_SEGMENT_STEPS=150 \
  devtools/submit.sh train --parsable --time=00:30:00 devtools/train_precision_control.slurm control fp32 full)
B=$(PRECISION_CONTROL_ROOT=$ROOT/b VLM_ARM=b VLM_SEGMENT_STEPS=150 \
  devtools/submit.sh train --parsable --time=00:30:00 devtools/train_precision_control.slurm control fp32 full)
echo "  - {id: $A, arm: a, kind: train}"; echo "  - {id: $B, arm: b, kind: train}"
```

While both are running, record which GPUs each holds:

```bash
mkdir -p experiments/$ID/results
for j in $A $B; do scontrol show job -d $j | grep -E 'JobId=|NodeList=|GRES=|TRES='; done > experiments/$ID/results/placement.txt
```

If Slurm cannot start both together (fewer than 8 free GPUs), say so in the Log with `squeue` output, cancel neither, and let them run one after the other: the shape checks still apply, but the concurrency check is then not answered and the Results say so.
Once both completed, from the experiment checkout:

```bash
sacct -X -j $A,$B --format=JobID,JobName,State,Start,End,Elapsed,NNodes,NodeList,AllocTRES%80 -P > experiments/$ID/results/sacct.txt
for arm in a b; do
  uv run --no-sync python devtools/experiments.py collect $ID $arm $ROOT/$arm/control/fp32/full --into train
done
uv run --no-sync python - "$ROOT" <<'EOF' | tee experiments/$ID/results/a-vs-b.json
import json, statistics, sys
root = sys.argv[1]
def history(arm):
    path = f"{root}/{arm}/control/fp32/full/checkpoint-150/trainer_state.json"
    return {h["step"]: h for h in json.load(open(path))["log_history"] if "loss" in h}
a, b = history("a"), history("b")
steps = sorted(set(a) & set(b))
rel = [abs(a[s]["loss"] - b[s]["loss"]) / b[s]["loss"] for s in steps]
grad = [abs(a[s]["grad_norm"] - b[s]["grad_norm"]) / b[s]["grad_norm"] for s in steps if s > 50]
late = [s for s in steps if s > 20]
print(json.dumps({
    "steps": len(steps),
    "same_data_position": all(a[s]["samples_seen"] == b[s]["samples_seen"] for s in steps),
    "mean_rel_loss_pct": 100 * sum(rel) / len(rel),
    "max_rel_loss_pct": 100 * max(rel),
    "grad_norm_after_50_pct": 100 * sum(grad) / len(grad),
    "median_step_time_s": {arm: statistics.median(h[s]["step_time_s"] for s in late) for arm, h in (("a", a), ("b", b))},
}, indent=2))
EOF
export ID ROOT
REPO=$PWD bash -c 'source devtools/cluster_env.sh && vlm_load_secrets AZURE_SAS_TOKEN &&
  for arm in a b; do uv run --no-sync python devtools/checkpoint_return.py upload $ID $arm $ROOT/$arm/control/fp32/full; done'
for j in $A $B; do rm -rf $VLM_SCRATCH/msc-cache/job-$j; done   # streaming caches, if the profile streams
```

Smoke check before approval (job id and what it showed):

## Expected outputs

- `$ROOT/{a,b}/control/fp32/full/checkpoint-150`, logs under `$ROOT/logs/`.
- `results/placement.txt`, `results/sacct.txt`, `results/a-vs-b.json`, and `results/<arm>/train/` with each run's provenance.
- Returned checkpoints: Azure `data/yiming/small-vlm/runs/seed/2026-10-14-seed-smoke-concurrency/<arm>/checkpoint-150/`, recorded in `results/<arm>/checkpoints.json`.

## Evaluation plan

The smoke passes when every one of these holds:

1. **Shape:** each job ran on 1 node with `gres/gpu=4` in `AllocTRES`, and its CPUs and memory are the profile's train shape.
1. **Concurrency:** the two jobs' Start-End intervals in `sacct.txt` overlap by at least 2 minutes of training.
1. **Isolation:** when both ran on one node, `placement.txt` shows disjoint GPU indices; each job used its own `msc-cache/job-<id>` directory, and neither log shows an address-in-use or NCCL error.
1. **Training:** both reached step 150 with finite losses, `same_data_position` is true, and a vs b stays inside Smoke 2's limits (mean relative loss difference at most 0.105%, max at most 0.605%, grad norm at most 3.158%).
1. **Throughput:** each run's median step time after step 20 is within 15% of a lone run's (Smoke 1's training log, or Tillicum's 0.37 s on H200 when Smoke 1 did not log it); slower means the two shared something, usually the node's network link when streaming, and the Results say which.

## Results

Filled at the results stage: pass or fail per item, the placement (same node or two nodes, GPU indices), the a-vs-b numbers as the seed cluster's run-to-run noise beside Tillicum's band, and the step times.

## Log

- 2026-10-14: proposed by firstmate (svlm-seed-smoke) as Smoke 5 of the seed onboarding series.
