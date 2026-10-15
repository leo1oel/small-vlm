---
id: 2026-10-14-seed-smoke-numerics-parity
title: "[P0-X] Smoke 2: the first 300 fp32-control steps on the seed cluster against Tillicum's run-to-run band"
# proposed -> approved -> running -> results -> done, or abandoned (docs/experiment-workflow.md)
status: approved
owner: firstmate (svlm-seed-smoke)
# The agent that launches it once approved. The runner:<name> label on the Linear issue wins over this field; empty means tillicum, the captain's own agent (docs/experiment-workflow.md#runners).
runner: seed
question: Do the first 300 optimizer steps of the fp32 control arm on the seed cluster stay inside Tillicum's run-to-run band on loss and grad norm?
pr: https://github.com/leo1oel/small-vlm/pull/41
# Linear issue (e.g. SMA-12) where the captain discusses and approves; `new --from-linear`, `new --create-linear` or `link` fills it.
linear: SMA-48
# Becomes exp/sma-12-YYYY-MM-DD-slug when linked, so Linear's GitHub integration links the PR.
branch: exp/sma-48-2026-10-14-seed-smoke-numerics-parity
# Full SHA the jobs run, recorded at approval. Later commits may only touch experiments/.
commit: 34e6c5f8f7aaa2f79a9f2893784aca7692b9f2ce
config: exp-native-qwen3-siglip2-naflex-arm-e-attn-copy-continued-distill-caption-full
launcher: devtools/benchmark_training_throughput.slurm replay 300 (KEEP_CKPT=1), the launcher of Tillicum's reference runs
# The cluster profile the jobs run on (docs/clusters/<name>.md); required once launched.
cluster:
# Absolute path on the runner's cluster, normally $VLM_RUNS_ROOT/<id>.
output_root: $VLM_RUNS_ROOT/throughput-benchmarks/replay-<train job id> (the launcher's fixed root; the runner records the absolute path at launch)
gpu_budget: 1 train job x 4 GPUs x under 45 min (about 3 GPU-hours at most), plus a one-GPU launch smoke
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

# [P0-X] Smoke 2: the first 300 fp32-control steps on the seed cluster against Tillicum's run-to-run band

Smoke 2 of 6 for runner `seed`; run it after Smoke 1, whose setup it reuses.
Follow [docs/onboarding-external-agent.md](../../docs/onboarding-external-agent.md) for every step; this spec says what runs and what counts as passing.

## Question and hypothesis

A different GPU, driver or interconnect changes kernels and can move the numerics, and the experiment workflow forbids putting an external number next to a Tillicum one without a matched anchor.
Tillicum ran the first 300 steps of this exact workload four times on 2026-10-10 (three baselines and the default-levers run of docs/training-throughput.md), which gives a run-to-run band for loss and grad norm.
If one replay on the seed cluster lands inside that band, its runs can be compared with Tillicum's; if not, every campaign comparison stays within the seed cluster.

This is the replay of SMA-19 step 2, done now with what is on `main` instead of waiting for the campaign's validation kit, so SMA-19 can cite it rather than run it again; SMA-19's hardware facts are Smoke 1's and its two-node NCCL check is Smoke 7's.

## Design

| Arm    | What runs                                                                                                                     | Command                                                               |
| ------ | ----------------------------------------------------------------------------------------------------------------------------- | --------------------------------------------------------------------- |
| replay | the fp32 control arm, 4 GPUs of one node, full 22,667-step schedule horizon stopped after 300 optimizer steps, default levers | `KEEP_CKPT=1 devtools/benchmark_training_throughput.slurm replay 300` |

It is the launcher, config, seed (42), batch (8,000 tokens x GA 2 x 4 ranks) and step count of Tillicum's reference runs, so the replay sees the same token stream; only the cluster, the data source (Azure stream or local copy, as Smoke 1 chose) and the code commit can differ.
The reference ran code `afcc263` (frozen copy of the levers commit); `main` has gained infrastructure commits since (W&B logging, portable launchers, Azure streaming) and none meant to change the training numerics.

The reference is [`tillicum-300-step-reference.csv`](tillicum-300-step-reference.csv): loss and grad norm of every step of the four Tillicum runs (W&B `dso3vp68`, `e9yykvjq`, `00fk2h9h`, `o1hig7v6`), read from W&B at full precision.
[`compare_band.py`](compare_band.py) (stdlib only) computes the four metrics of docs/training-throughput.md, Validation, for every Tillicum pair and for the replay against each Tillicum run.
On the reference itself it gives this band, which reproduces the documented table within rounding of the metric definitions:

| Metric                                              | Tillicum band (largest pair) | Pass limit (1.5x) |
| --------------------------------------------------- | ---------------------------- | ----------------- |
| mean relative loss difference per step              | 0.070%                       | 0.105%            |
| max relative loss difference at one step            | 0.403%                       | 0.605%            |
| relative difference of the step 251-300 mean losses | 0.024%                       | 0.036%            |
| mean relative grad-norm difference after step 50    | 2.105%                       | 3.158%            |

## Run

Environment: the cluster profile from Smoke 1 (bring it onto this branch as runbook step 5 says; the approval covers it, see Smoke 1's Run section) and the same venv.

Before launch (runbook step 10), a one-GPU launch check that writes a `trainer_state.json`:

```bash
KEEP_CKPT=1 VLM_EXPERIMENT=$ID VLM_ARM=replay-smoke devtools/submit.sh train --parsable --gpus=1 --time=00:30:00 \
  devtools/benchmark_training_throughput.slurm replay-smoke 4
```

After approval, from the launch checkout (runbook step 11):

```bash
ID=2026-10-14-seed-smoke-numerics-parity; export VLM_LOG_DIR=$VLM_RUNS_ROOT/$ID/logs VLM_EXPERIMENT=$ID
TRAIN=$(KEEP_CKPT=1 VLM_ARM=replay devtools/submit.sh train --parsable --time=00:45:00 \
  devtools/benchmark_training_throughput.slurm replay 300)
echo "  - {id: $TRAIN, arm: replay, kind: train}"
```

The run directory is `$VLM_RUNS_ROOT/throughput-benchmarks/replay-$TRAIN`; set `output_root:` to it.
Once the job completed, from the experiment checkout:

```bash
RUN=$VLM_RUNS_ROOT/throughput-benchmarks/replay-$TRAIN
uv run --no-sync python devtools/experiments.py collect $ID replay $RUN/out --into train
uv run --no-sync python experiments/$ID/compare_band.py $RUN/out/checkpoint-300/trainer_state.json \
  --out experiments/$ID/results/replay/band.json; echo "exit $?"   # 0 inside the band, 1 outside
export ID; REPO=$PWD RUN=$RUN bash -c 'source devtools/cluster_env.sh && vlm_load_secrets AZURE_SAS_TOKEN &&
  uv run --no-sync python devtools/checkpoint_return.py upload $ID replay $RUN/out'
```

Smoke check before approval (job id and what it showed):

Native Merlin preparation (2026-10-15): [adapter and gates](setup/native-smoke2.md).
The separate one-H100/four-step launch check and four-H100/300-step replay are
prepared, with no job submitted and no passing result claimed. Both wait for the
actual successful Smoke 1 300-step receipt; replay additionally requires this
experiment's one-GPU launch check. The original launcher, seed 42, GA 2,
8,000-token budget and 22,667-step horizon are unchanged. Every worker verifies
its NAS-to-local dataset copy. Each attempt sets its own NAS `VLM_RUNS_ROOT`
under `$VLM_SCRATCH/runs/$ID/<attempt>`; its `throughput-benchmarks/cache` points to
the actual job's local compilation cache, while logs and checkpoints stay on NAS.
The exact absolute `output_root` and native IDs will be recorded on submission.

## Expected outputs

- `$RUN/out/checkpoint-300/` with `trainer_state.json` (every step's loss and grad norm), logs under `$VLM_RUNS_ROOT/$ID/logs/`.
- `results/replay/band.json` (the band, the replay's worst value per metric and its metrics against each Tillicum run) and `results/replay/train/` (provenance, composed config).
- Returned checkpoint: Azure `data/yiming/small-vlm/runs/seed/2026-10-14-seed-smoke-numerics-parity/replay/checkpoint-300/`, recorded in `results/replay/checkpoints.json`.

## Evaluation plan

`compare_band.py` decides, with SMA-19's rule: the replay passes when every logged loss and grad norm is finite, the step-1 loss is at most 12.3, and against every Tillicum run no metric exceeds 1.5x the largest Tillicum-vs-Tillicum value.
Inside the band means a Tillicum number may be cited beside a seed number with this run as the anchor.
Outside the band means campaign comparisons stay within the seed cluster, and the Results say which metric failed and by how much; the next diagnostic, which firstmate runs and is not part of this smoke, is a Tillicum replay at this PR's commit, which separates code drift since `afcc263` from the cluster.
A NaN, a step-1 loss above 12.3 or a diverging curve fails the smoke and blocks Phase 1a on the seed cluster.

## Results

Filled at the results stage: pass or fail, the four metrics beside the band, the step-1 and step 251-300 mean losses, and the GPU model the replay ran on.

## Log

- 2026-10-15: prepared native launch-check/replay wrappers and imported the current Merlin profile from PR40. Isolated compiled caches and temporary files on each actual job's local disk without modifying the original throughput launcher. No GPU test, new submission, approval bypass or experiment result is represented by this preparation.

- 2026-10-14: proposed by firstmate (svlm-seed-smoke) as Smoke 2 of the seed onboarding series; `compare_band.py` checked on Tillicum against the default-levers run's own `trainer_state.json` (all four metrics 0) and the reference CSV.
