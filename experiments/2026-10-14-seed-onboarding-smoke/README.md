---
id: 2026-10-14-seed-onboarding-smoke
title: "[P0-X] Smoke 1: the whole runbook loop on the seed cluster, from setup to a returned 300-step checkpoint"
# proposed -> approved -> running -> results -> done, or abandoned (docs/experiment-workflow.md)
status: proposed
owner: firstmate (svlm-seed-smoke)
# The agent that launches it once approved. The runner:<name> label on the Linear issue wins over this field; empty means tillicum, the captain's own agent (docs/experiment-workflow.md#runners).
runner: seed
question: Can runner seed take an approved experiment PR through the whole runbook on its own cluster, from setup to a 300-step Stage-2 run, a small evaluation, collected results and a returned checkpoint, with every number where the runbook says it goes?
pr: https://github.com/leo1oel/small-vlm/pull/40
# Linear issue (e.g. SMA-12) where the captain discusses and approves; `new --from-linear`, `new --create-linear` or `link` fills it.
linear: SMA-47
# Becomes exp/sma-12-YYYY-MM-DD-slug when linked, so Linear's GitHub integration links the PR.
branch: exp/sma-47-2026-10-14-seed-onboarding-smoke
# Full SHA the jobs run, recorded at approval. Later commits may only touch experiments/.
commit:
config: exp-native-qwen3-siglip2-naflex-arm-e-attn-copy-continued-distill-caption-full
launcher: devtools/train_precision_control.slurm control fp32 full, stopped at step 300 by VLM_SEGMENT_STEPS=300
# The cluster profile the jobs run on (docs/clusters/<name>.md); required once launched.
cluster:
# Absolute path on the runner's cluster, normally $VLM_RUNS_ROOT/<id>.
output_root: $VLM_RUNS_ROOT/2026-10-14-seed-onboarding-smoke (the runner records the absolute path at launch)
gpu_budget: 1 train job x 4 GPUs x under 45 min, 1 eval job x 1 GPU x under 90 min, 1 judge job without GPU; about 4 GPU-hours with the pre-launch smoke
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

# [P0-X] Smoke 1: the whole runbook loop on the seed cluster, from setup to a returned 300-step checkpoint

Smoke 1 of 6 for runner `seed`, and the first one it runs: it sets up the cluster once for the others.
The series checks, one thing per experiment, that the external cluster can run the campaign (SMA-10 to SMA-46) before any campaign GPU time is spent there.
Follow [docs/onboarding-external-agent.md](../../docs/onboarding-external-agent.md) for every step; this spec only says what this experiment runs and what counts as passing.

## Question and hypothesis

Every step of the runbook has been walked on Tillicum, but no external runner has yet taken an experiment PR from its approval to returned results, so the GitHub-only loop (approval label, `sync --no-linear` recording `commit:`, labels, collected results, the checkpoint upload, the Results write-up and firstmate's mirror to Linear) is untested end to end.
This smoke runs the loop with the cheapest real workload: the first 300 optimizer steps of the fp32 control arm, a 100-image evaluation and one judge pass.
It also records the cluster facts the campaign is planned around, which are SMA-19's step 1 (hardware facts); SMA-19 cites this table rather than measuring it again.

## Design

| Arm     | What runs                                                                                                                      | Command                                                                          |
| ------- | ------------------------------------------------------------------------------------------------------------------------------ | -------------------------------------------------------------------------------- |
| control | fp32 control arm on 4 GPUs of one node, full 22,667-step schedule horizon, stopped after 300 optimizer steps with a checkpoint | `VLM_SEGMENT_STEPS=300 devtools/train_precision_control.slurm control fp32 full` |

Everything else is the launcher's default: seed 42, 8,000 tokens x GA 2 x 4 ranks per step, default throughput levers, encoder-recap-clean-v1 streamed from Azure with 8 MB cache lines or read from a local copy, whichever step 9 of the runbook chose.
300 steps is the length of Tillicum's matched-run validation (docs/training-throughput.md), so the loss and the step-300 evaluation have Tillicum references at the same step.

### Cluster facts (record each in `docs/clusters/<cluster>.md` and in the Results)

| Fact                               | Campaign assumes                                         | How to record it                                                               |
| ---------------------------------- | -------------------------------------------------------- | ------------------------------------------------------------------------------ |
| GPU model and memory               | H100/H200 class, at least 80 GB                          | `nvidia-smi --query-gpu=name,memory.total --format=csv` in a job on a GPU node |
| GPUs per node, intra-node link     | 8 per node with NVLink                                   | `nvidia-smi topo -m` in the same job                                           |
| Interconnect between nodes         | InfiniBand or RoCE                                       | `ibstat` or `ibv_devinfo` on a compute node (bandwidth is Smoke 7's)           |
| Wall limit per job, QoS limits     | at least 24 h, with resubmission                         | `scontrol show partition`, `sacctmgr show qos`                                 |
| Egress to Azure blob, Azure OpenAI | blob at least 0.5 Gbit/s per 4-GPU node; judge reachable | runbook step 8 (`devtools/check_egress.slurm` on the eval and train shapes)    |
| Scratch                            | at least 1 TB                                            | `df -h $VLM_SCRATCH`                                                           |
| Software stack                     | torch 2.14.1+cu130 from `uv.lock`, driver R580 or newer  | the `gpu-check` lines of runbook step 8                                        |

A fact that contradicts the assumption does not stop this smoke, but say so first in the PR comment, because it changes the campaign's slice shapes and budgets.

## Run

Environment: the cluster profile runner `seed` writes in runbook step 5; venv from `uv.lock`.
Your cluster profile (`devtools/clusters/<cluster>.sh`, `docs/clusters/<cluster>.md`) is allowed to be committed after this PR was approved: it describes the cluster, not the experiment, so the freeze check is `git diff --name-only $COMMIT HEAD -- . ':!experiments' ':!devtools/clusters/<cluster>.sh' ':!docs/clusters/<cluster>.md'`, and the launch checkout takes the profile from the branch head: after `git worktree add ../launch-$ID "$COMMIT"` in runbook step 11, run `git -C ../launch-$ID checkout "$(git rev-parse HEAD)" -- devtools/clusters/$VLM_CLUSTER.sh docs/clusters/$VLM_CLUSTER.md` from the experiment checkout.
The approval for this PR was given before you set up, so it covers this.

Before launch (runbook step 10), the four-step smoke of the same launcher, exactly as the runbook gives it, with `ID=2026-10-14-seed-onboarding-smoke`.

After approval, from the launch checkout (runbook step 11):

```bash
ID=2026-10-14-seed-onboarding-smoke; ROOT=$VLM_RUNS_ROOT/$ID; export VLM_LOG_DIR=$ROOT/logs VLM_EXPERIMENT=$ID
TRAIN=$(PRECISION_CONTROL_ROOT=$ROOT VLM_ARM=control VLM_SEGMENT_STEPS=300 \
  devtools/submit.sh train --parsable --time=00:45:00 devtools/train_precision_control.slurm control fp32 full)
EVAL=$(LIMIT=100 devtools/submit.sh eval --parsable --time=01:30:00 --dependency=afterok:$TRAIN \
  devtools/eval_precision_control.slurm "$ROOT/control/fp32/full/checkpoint-300" "$ROOT/eval/control")
JUDGE=$(CAPTIONS=$ROOT/eval/control/capeval-captions.json MODEL_NAME=$ID-control OUTPUT_DIR=$ROOT/eval/control/judge \
  devtools/submit.sh api --parsable --time=00:45:00 --dependency=afterok:$EVAL devtools/eval_capeval_judge.slurm)
echo "  - {id: $TRAIN, arm: control, kind: train}"; echo "  - {id: $EVAL, arm: control, kind: eval}"; echo "  - {id: $JUDGE, arm: control, kind: judge}"
```

Then the results (runbook step 12), from the experiment checkout:

```bash
uv run --no-sync python devtools/experiments.py collect $ID control $ROOT/eval/control
uv run --no-sync python devtools/experiments.py collect $ID control $ROOT/control/fp32/full --into train
export ID ROOT
REPO=$PWD bash -c 'source devtools/cluster_env.sh && vlm_load_secrets AZURE_SAS_TOKEN &&
  uv run --no-sync python devtools/checkpoint_return.py upload $ID control $ROOT/control/fp32/full'
```

`checkpoint_return.py upload` sends `checkpoint-300`, the run's final checkpoint, without optimizer state.

Smoke check before approval (job id and what it showed):

- Native GPU compatibility setup: Merlin `747b1c2517dfb2fe`, submitted 2026-10-15 05:12:11 UTC; last observed queued. One H100, approved core `54d535b`, profile/setup `5d137c3`. Command: `mlx job submitv2 --path /mnt/bn/tiktok-mm-5/aiic/users/liushuai/small-vlm-launch-gpu-a01/experiments/2026-10-14-seed-onboarding-smoke/setup/merlin-gpu-smoke.yaml`. The actual four-update train/eval/judge precheck remains pending; this setup job is not an experiment result.

## Expected outputs

- Checkpoints: `<output_root>/control/fp32/full/checkpoint-0` (milestone) and `checkpoint-300`.
- Logs: `<output_root>/logs/%x-%j.out`.
- Evaluation outputs: `<output_root>/eval/control/` (`coco1000.json` on the first 100 COCO-1000 pairs, `capeval-captions.json` on the first 100 CAPEval images, `judge/`), collected into `results/control/`, with the training provenance in `results/control/train/`.
- Returned checkpoint: Azure `data/yiming/small-vlm/runs/seed/2026-10-14-seed-onboarding-smoke/control/checkpoint-300/`, recorded in `results/control/checkpoints.json`.
- The cluster profile and its page with every fact above.

## Evaluation plan

The smoke passes when every one of these holds, and the Results say which did not:

1. The runbook steps ran as written, or each deviation is in the Log with the command that worked instead.
1. `sync --no-linear` recorded the approved head as `commit:`, and the labels moved `exp:approved` to `exp:running` to `exp:results` with a marked PR comment at each move.
1. Training reached step 300 with every logged loss finite, a step-1 loss of 12.16 +- 0.05 (12.155 on every Tillicum run) and a mean loss over steps 251-300 within 2% of Tillicum's 2.747 (default-levers run, W&B `o1hig7v6`; the three baselines give 2.747-2.748); Smoke 2 is the strict numerics test, so a larger gap is flagged there, not failed here.
1. The evaluation and judge completed on 100 images; their numbers sit beside Tillicum's three step-300 runs on the same 100 images and protocol (1024-token captions, MATH SDPA): COCO-1000 caption-token NLL on the first 100 pairs 5.395-5.402 (correct image) and 5.842-5.854 (blank image), CAPEval C 24.0-28.2 and P 5.5-6.1. A COCO NLL more than 0.05 away or a CAPEval C outside 17-35 is flagged for Smoke 2.
1. `collect` stored the outputs under `results/control/` within the caps, `checkpoint_return.py upload` verified every blob's sha256, and `experiments.py check` passes on the branch.
1. The W&B run `2026-10-14-seed-onboarding-smoke/control` is in project small-vlm with tags `runner:seed` and `cluster:<cluster>` (uploaded with `experiments.py wandb $ID` if the nodes are offline).

## Results

Filled at the results stage.
Lead with pass or fail per item of the evaluation plan, then the cluster facts table, then the training and evaluation numbers beside Tillicum's.

## Log

- 2026-10-14: proposed by firstmate (svlm-seed-smoke) as Smoke 1 of the seed onboarding series.
- 2026-10-15: runner seed prepared independent local and submission-host clones and a draft Merlin cluster profile. Setup audit is in `docs/clusters/merlin.md`. No small-vlm jobs have been submitted: native scheduler mapping and the R580/locked-stack GPU gate remain unresolved; no experiment result or passing smoke is claimed.
- 2026-10-15 05:10 UTC: frozen Python/CUDA runtime archive verified by local tar comparison and NAS SHA256 readback. Prepared one native 1-H100 compatibility precheck and the gated original 4-GPU/four-update training precheck in `setup/`; core launchers and lock are unchanged. Compatibility libraries do not upgrade the R535 kernel driver. GPU submission/results follow separately.
- 2026-10-15 05:12 UTC: submitted GPU compatibility setup job `747b1c2517dfb2fe` from immutable checkout; manifest and runtime hashes are in the setup submission PR comment. No 4-GPU training has been submitted. Before choosing streaming, compute-node egress and measured bandwidth must be recorded; submission-host manifest access is insufficient.
