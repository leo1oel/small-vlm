---
id: 2026-10-14-seed-smoke-data-path
title: "[P0-X] Smoke 3: Stage-2 data path on the seed cluster, Azure streaming with 8 MB cache lines vs a local copy against what training consumes"
# proposed -> approved -> running -> results -> done, or abandoned (docs/experiment-workflow.md)
status: proposed
owner: firstmate (svlm-seed-smoke)
# The agent that launches it once approved. The runner:<name> label on the Linear issue wins over this field; empty means tillicum, the captain's own agent (docs/experiment-workflow.md#runners).
runner: seed
question: Does Azure streaming with 8 MB cache lines sustain at least twice each rank's training consumption on the seed cluster's compute nodes, and how does it compare with reading a local copy?
pr: https://github.com/leo1oel/small-vlm/pull/42
# Linear issue (e.g. SMA-12) where the captain discusses and approves; `new --from-linear`, `new --create-linear` or `link` fills it.
linear: SMA-49
# Becomes exp/sma-12-YYYY-MM-DD-slug when linked, so Linear's GitHub integration links the PR.
branch: exp/sma-49-2026-10-14-seed-smoke-data-path
# Full SHA the jobs run, recorded at approval. Later commits may only touch experiments/.
commit:
config: exp-native-qwen3-siglip2-naflex-arm-e-attn-copy-continued-distill-caption-full
launcher: devtools/benchmark_data_loader.slurm (no GPU), RANKS=4 per 4-GPU slice
# The cluster profile the jobs run on (docs/clusters/<name>.md); required once launched.
cluster:
# Absolute path on the runner's cluster, normally $VLM_RUNS_ROOT/<id>.
output_root: $VLM_RUNS_ROOT/2026-10-14-seed-smoke-data-path (the runner records the absolute path at launch)
gpu_budget: 0 GPU-hours; 2-3 CPU jobs x 32-64 CPUs x 15 min on the training nodes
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

# [P0-X] Smoke 3: Stage-2 data path on the seed cluster, Azure streaming with 8 MB cache lines vs a local copy against what training consumes

Smoke 3 of 6 for runner `seed`; run it after Smoke 1, whose setup it reuses.
Follow [docs/onboarding-external-agent.md](../../docs/onboarding-external-agent.md) for every step; this spec says what runs and what counts as passing.

## Question and hypothesis

Every campaign run reads encoder-recap-clean-v1, and the captain chose to stage it on Azure (design report section 14, decision 6).
On Tillicum's 1 GbE compute nodes, one rank streaming with 8 MB cache lines delivered 382 samples/s, 10 times its consumption, and a local copy 842 samples/s ([docs/clusters/data.md](../../docs/clusters/data.md#streaming-or-downloading)); those were single-rank measurements, and a 4-GPU slice shares one node's link.
This smoke measures a whole slice's four ranks at once on the seed cluster's training nodes, which decides whether its campaign runs stream or need the 575 GB copy.

It is the Azure-energon unit of SMA-21 (loader measurements), measured with the benchmark already on `main`; SMA-21 cites it and keeps its Hugging Face streaming, resume-exactness and node-split units.

## Design

| Arm      | Source                                                                                   | Ranks (CPUs)            | When                                                                  |
| -------- | ---------------------------------------------------------------------------------------- | ----------------------- | --------------------------------------------------------------------- |
| stream-4 | Azure, `msc_config_wds.yaml` (8 MB lines), `VLM_RECAP_WDS=yiming/encoder-recap-clean-v1` | 4 of a 4-GPU slice (32) | always                                                                |
| stream-8 | the same                                                                                 | 8 of an 8-GPU node (64) | when the training nodes have 8 GPUs, so two slices share one link     |
| local-4  | `$VLM_DATASETS/encoder-recap-clean-v1`                                                   | 4 (32)                  | when the local copy exists, or after downloading it if stream-4 fails |

Each job runs the config's 8 loader workers per rank for 10 minutes and averages the 6 minutes after a 4-minute warm-up, as Tillicum's measurements did.
Training consumes 38 samples/s per rank (152 per 4-GPU slice with the default levers, 58.6 samples per optimizer step) and 45 with `compile_decoder_layers`.
The local arm is not downloaded just for this smoke: the copy is 575 GB and about 4 hours of one stream, so it is fetched only when streaming fails (the campaign then needs it anyway) or when Smoke 1's step 9 already fetched it; otherwise the Results say the local arm was not needed.

## Run

Environment: the cluster profile from Smoke 1 (bring it onto this branch as runbook step 5 says; the approval covers it, see Smoke 1's Run section) and the same venv.
These jobs need no GPU: submit them on the training nodes with `--gpus=0`, or, if your training partition requires a GPU, with the smallest request it accepts, and say which in the Log.

Before launch (runbook step 10), a two-minute single-rank check:

```bash
VLM_RECAP_WDS=yiming/encoder-recap-clean-v1 RANKS=1 DURATION=120 WARMUP=60 \
  devtools/submit.sh train --parsable --gpus=0 --cpus-per-task=8 --mem=64G --time=00:15:00 devtools/benchmark_data_loader.slurm \
  dataset.wds_path=yiming/encoder-recap-clean-v1
```

After approval, from the launch checkout (runbook step 11):

```bash
ID=2026-10-14-seed-smoke-data-path; export VLM_LOG_DIR=$VLM_RUNS_ROOT/$ID/logs VLM_EXPERIMENT=$ID
S4=$(VLM_RECAP_WDS=yiming/encoder-recap-clean-v1 RANKS=4 \
  devtools/submit.sh train --parsable --gpus=0 --cpus-per-task=32 --mem=200G --time=00:20:00 devtools/benchmark_data_loader.slurm \
  dataset.wds_path=yiming/encoder-recap-clean-v1)
echo "  - {id: $S4, arm: stream-4, kind: loader}"
# only with 8-GPU nodes:
S8=$(VLM_RECAP_WDS=yiming/encoder-recap-clean-v1 RANKS=8 WORLD_SIZE=8 \
  devtools/submit.sh train --parsable --gpus=0 --cpus-per-task=64 --mem=400G --time=00:20:00 devtools/benchmark_data_loader.slurm \
  dataset.wds_path=yiming/encoder-recap-clean-v1)
echo "  - {id: $S8, arm: stream-8, kind: loader}"
# only with a local copy; the Hydra override picks the source whatever the profile streams:
L4=$(RANKS=4 devtools/submit.sh train --parsable --gpus=0 --cpus-per-task=32 --mem=200G --time=00:20:00 \
  devtools/benchmark_data_loader.slurm dataset.wds_path=$VLM_DATASETS/encoder-recap-clean-v1)
echo "  - {id: $L4, arm: local-4, kind: loader}"
```

Each log's first JSON line names the source (`wds_path`), and its `steady_state` line holds `samples_per_s` summed over the job's ranks.
Once the jobs completed, keep each log's JSON lines in the spec's results and delete the streaming caches:

```bash
for arm_job in stream-4:$S4 stream-8:$S8 local-4:$L4; do   # the arms you ran
  arm=${arm_job%%:*} job=${arm_job#*:}; mkdir -p experiments/$ID/results/$arm
  grep '^{' $VLM_LOG_DIR/data-loader-bench-$job.out > experiments/$ID/results/$arm/loader.jsonl
  du -sh $VLM_SCRATCH/msc-cache/job-$job 2>/dev/null; rm -rf $VLM_SCRATCH/msc-cache/job-$job
done
```

There is no checkpoint to return.

Smoke check before approval (job id and what it showed):

## Expected outputs

- `results/<arm>/loader.jsonl` per arm: the setup line, one line per 30 s, `steady_state` and `overall`.
- Logs under `$VLM_RUNS_ROOT/2026-10-14-seed-smoke-data-path/logs/`.

## Evaluation plan

Per arm, the steady-state samples/s per rank is `steady_state.samples_per_s / ranks`.

- **Pass:** stream-4 sustains at least 76 samples/s per rank (twice the default-levers consumption), every rank process exits 0, the first samples arrive within 5 minutes, and the cache directory stays under 50 GB; then the seed cluster's profile streams (`export VLM_RECAP_WDS=yiming/encoder-recap-clean-v1`), as Smoke 1 assumed if it streamed.
- **stream-8**, where measured, must also reach 76 per rank, or campaign jobs on 8-GPU nodes read a local copy.
- **Fail:** below 76 per rank means download the copy (`fetch_azure_assets.py --only encoder-recap`), run local-4, and switch the profile to the local copy; the Results then compare the two.
- Report the network receive rate per arm and the bytes per sample (receive rate over samples/s), next to Tillicum's 0.15 MB per sample with 8 MB lines.

## Results

Filled at the results stage: samples/s per rank per arm against 38 (consumption) and 76 (pass), receive rate, bytes per sample, cache size, and the profile's resulting data source.

## Log

- 2026-10-14: proposed by firstmate (svlm-seed-smoke) as Smoke 3 of the seed onboarding series.
