---
id: 2026-10-14-seed-smoke-multinode-zero2
title: "[P0-X] Smoke 7: a 16-GPU two-node short run and an 8-GPU ZeRO-2 run on the seed cluster"
# proposed -> approved -> running -> results -> done, or abandoned (docs/experiment-workflow.md)
status: proposed
owner: firstmate (svlm-campaign-linear)
# The agent that launches it once approved. The runner:<name> label on the Linear issue wins over this field; empty means tillicum, the captain's own agent (docs/experiment-workflow.md#runners).
runner: seed
question: On the seed cluster, does a 4B campaign run train for 150 steps on a two-node 16-GPU slice (16 x GA 1 x 4k tokens, DeepSpeed ZeRO-2) and on one 8-GPU node with ZeRO-2, with finite falling losses, every rank present, memory to spare and a step time inside the plan's 4B budget?
pr: https://github.com/leo1oel/small-vlm/pull/52
# Linear issue (e.g. SMA-12) where the captain discusses and approves; `new --from-linear`, `new --create-linear` or `link` fills it.
linear: SMA-53
# Becomes exp/sma-12-YYYY-MM-DD-slug when linked, so Linear's GitHub integration links the PR.
branch: exp/sma-53-2026-10-14-seed-smoke-multinode-zero2
# Full SHA the jobs run, recorded at approval. Later commits may only touch experiments/.
commit:
config: exp-campaign-n-none (model qwen3-4b-native-arm-e-text-init)
launcher: uv run --no-sync python devtools/campaign.py submit n-none --size 4b --seed 42 --mode bench [--gpus 8]
# The cluster profile the jobs run on (docs/clusters/<name>.md); required once launched.
cluster:
# Absolute path on the runner's cluster, normally $VLM_RUNS_ROOT/<id>.
output_root: $VLM_RUNS_ROOT/2026-10-14-seed-smoke-multinode-zero2 (the runner records the absolute path at launch)
gpu_budget: 1 job x 16 GPUs x under 30 min plus 1 job x 8 GPUs x under 30 min, at most 12 GPU-hours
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

# [P0-X] Smoke 7: a 16-GPU two-node short run and an 8-GPU ZeRO-2 run on the seed cluster

Smoke 7 for runner `seed`; run it after Smoke 1, whose setup it reuses, and after SMA-19's cluster facts (or `campaign.py preflight`) passed, since a `STOP` there on GPU memory, GPUs per node or the inter-node fabric changes what this smoke should run.
Follow [docs/onboarding-external-agent.md](../../docs/onboarding-external-agent.md) for every step and [docs/campaign-training.md](../../docs/campaign-training.md) for the launcher; this spec says what runs and what counts as passing.

## Question and hypothesis

Every 4B and 8B run of the campaign (the E1.2 rungs, their Stage-1 runs and the E1.3 SFT probes) trains on a 16-GPU slice that spans two nodes, with DeepSpeed ZeRO-2 holding the fp32 master weights in partitions.
Smokes 1-6 run only single-node 4-GPU DDP jobs, so the two-node launch (one `torchrun` per node, c10d rendezvous through `srun`) and ZeRO-2 have run only on Tillicum, and only at world size 2 for six steps (`docs/campaign-training.md`, job 361059: ZeRO-2's losses equal DDP's at steps 1-2 and stay within 8e-4 relative over 6 steps).
This smoke runs both on the seed cluster at the 4B size, short enough to fit in 30 minutes each: arm a on the real 4B slice (2 nodes x 8 GPUs), arm b on one 8-GPU node with ZeRO-2, which separates a ZeRO-2 or memory problem from a multi-node one if arm a fails.
Both use `--mode bench`, so they also give the first measured 4B step time on this cluster, which replaces the plan's estimate (report section 5.2: 25-75 GPU-h per 22,667-step run on 16 GPUs).

## Design

| Arm | Slice                            | Tokens per step                                            | ZeRO                  | What it checks                                                                                                     |
| --- | -------------------------------- | ---------------------------------------------------------- | --------------------- | ------------------------------------------------------------------------------------------------------------------ |
| a   | 2 nodes x 8 GPUs (the 4B preset) | 16 x GA 1 x 4,000 = 64k (the campaign contract)            | ZeRO-2 (`zero2.json`) | the two-node launch: rendezvous, NCCL across the fabric, ZeRO-2 at world size 16, the 4B step time the budgets use |
| b   | 1 node x 8 GPUs (`--gpus 8`)     | 8 x GA 1 x 4,000 = 32k (a bench shape, not a campaign one) | ZeRO-2 (`zero2.json`) | ZeRO-2 and 4B memory on one node, without the inter-node fabric                                                    |

Shared by both: arm `n-none` (native ARM-E, language-copy visual Q/K/V/O, fresh stem, no Stage-1 checkpoint needed) on `Qwen/Qwen3-4B` at revision `1cfa9a7208912126459214e8b04321603b3df60c` (Tillicum's `refs/main`), seed 42, the full 22,667-step cosine horizon stopped after 150 optimizer steps (`--mode bench`), encoder-recap-clean-v1 as the profile reads it, fp32 master partitions under bf16 autocast, default throughput levers.
`n-none` is chosen because it is the one native 4B arm that reads nothing besides Qwen3-4B and the caption data; the plan is checked on Tillicum with `devtools/campaign.py show n-none --size 4b --mode bench [--gpus 8]` (world 16 on 2 nodes, or 8 on 1, GA 1, 4,000 tokens per GPU, `zero2.json`, 150 steps).
Each arm gets its own campaign root, because both would otherwise write `<root>/n-none/4b/s42/cosine-bench`.

## Run

Environment: the cluster profile from Smoke 1 (bring it onto this branch as runbook step 5 says; the approval covers it, see Smoke 1's Run section) and the same venv; the profile's slice variables (`VLM_GPUS_PER_NODE`, `VLM_GPU_TYPE`, `VLM_CPUS_PER_GPU`, `VLM_MEM_PER_GPU`) size both jobs ([campaign-training.md](../../docs/campaign-training.md#before-the-first-run)).

Before launch, download Qwen3-4B at the pinned revision on a login or transfer node, as runbook step 9 does for Qwen3-0.6B (about 8 GB):

```bash
repo=Qwen/Qwen3-4B sha=1cfa9a7208912126459214e8b04321603b3df60c cache=$VLM_HF_HOME/hub/models--Qwen--Qwen3-4B
HF_HOME=$VLM_HF_HOME uv run --no-sync hf download "$repo" --revision "$sha" --max-workers 1
mkdir -p "$cache/refs" && printf %s "$sha" > "$cache/refs/main"
```

Smoke check before approval (runbook step 10): `--mode smoke` of arm b on one node, `uv run --no-sync python devtools/campaign.py submit n-none --size 4b --seed 42 --mode smoke --gpus 8 --root $VLM_RUNS_ROOT/$ID-smoke`, four steps.

After approval, from the launch checkout (runbook step 11):

```bash
ID=2026-10-14-seed-smoke-multinode-zero2; ROOT=$VLM_RUNS_ROOT/$ID; export VLM_LOG_DIR=$ROOT/logs VLM_EXPERIMENT=$ID
A=$(VLM_ARM=a uv run --no-sync python devtools/campaign.py submit n-none --size 4b --seed 42 --mode bench \
  --root $ROOT/a --sbatch=--parsable --sbatch=--time=00:30:00)
B=$(VLM_ARM=b uv run --no-sync python devtools/campaign.py submit n-none --size 4b --seed 42 --mode bench --gpus 8 \
  --root $ROOT/b --sbatch=--parsable --sbatch=--time=00:30:00)
echo "  - {id: $A, arm: a, kind: train}"; echo "  - {id: $B, arm: b, kind: train}"
```

While arm a runs, record where its ranks are:

```bash
mkdir -p experiments/$ID/results
scontrol show job -d $A | grep -E 'JobId=|NodeList=|NumNodes=|GRES=|TRES=' > experiments/$ID/results/placement-a.txt
```

Once both completed, from the experiment checkout:

```bash
sacct -X -j $A,$B --format=JobID,JobName,State,Start,End,Elapsed,NNodes,NodeList,AllocTRES%80 -P > experiments/$ID/results/sacct.txt
for arm in a b; do
  RUN=$ROOT/$arm/n-none/4b/s42/cosine-bench
  uv run --no-sync python devtools/campaign.py bench-summary $RUN --drop-weights > experiments/$ID/results/bench-$arm.json
  uv run --no-sync python devtools/experiments.py collect $ID $arm $RUN --into train
done
grep -h -iE 'rendezvous|world.?size|nccl (warn|error)|timeout|zero.*stage|stage 2' $VLM_LOG_DIR/*-$A.out $VLM_LOG_DIR/*-$B.out > experiments/$ID/results/launch-lines.txt || true
for j in $A $B; do rm -rf $VLM_SCRATCH/msc-cache/job-$j; done   # streaming caches, if the profile streams
```

The bench weights are deleted (`--drop-weights`), so nothing goes back to Azure.

Smoke check before approval (job id and what it showed):

### Merlin preparation (2026-10-15)

Runner `seed` prepared the mandatory campaign hardware preflight under [setup/native-preflight.md](setup/native-preflight.md). It maps the native two-worker/eight-GPU allocation and assigned rendezvous address/port to `torchrun`, then executes the unchanged `campaign_preflight.py` facts/NCCL/checker and original egress script. It does not synthesize Slurm metadata or alter original STOP thresholds. Smoke 7 training has not been submitted, and no hardware pass is claimed.

The native queue's authoritative wall limit remains unverified; a requested timeout is not evidence of a >=24-hour policy. The original checker receives unknown until actual policy evidence is available and must STOP accordingly. External RDMA libraries are also checked on the assigned workers; missing libraries stop before collectives. No foreign-project libraries were copied or installed. The native preflight remains unsubmitted while these readiness facts are resolved. Python/shell/YAML syntax and the exact two-node/eight-GPU manifest identities were checked without launching a test job.

## Expected outputs

- `$ROOT/{a,b}/n-none/4b/s42/cosine-bench/` with `trainer_state.json` of the stop checkpoint, `bench.json` and the campaign plan; logs under `$ROOT/logs/`.
- `results/placement-a.txt`, `results/sacct.txt`, `results/bench-{a,b}.json`, `results/launch-lines.txt`, and `results/<arm>/train/` with each run's provenance.

## Evaluation plan

The smoke passes when every one of these holds:

1. **Two-node shape (arm a):** `sacct.txt` shows 2 nodes and 16 GPUs for job a (8 per node), the trainer log reports world size 16 with ranks from both nodes, and `bench-a.json` has `gpus: 16`.
1. **Training (both arms):** 150 optimizer steps with every logged loss and grad norm finite, a step-1 loss of at most 12.3, and the mean loss over steps 101-150 below the mean over steps 1-20; no NCCL error, timeout or restart in either log.
1. **ZeRO-2 (both arms):** the run's composed config has `trainer.deepspeed` set to `zero2.json` and the log shows DeepSpeed initializing ZeRO stage 2; `precision-contract.json` in the run directory records ZeRO's fp32 master partitions for every trainable tensor.
1. **Memory (both arms):** `peak_memory_allocated_gib` in `bench-*.json` is at most 90% of the GPU memory SMA-19 recorded; arm b's peak is higher than arm a's (ZeRO-2 shards the optimizer state over 8 rather than 16 ranks) but still fits.
1. **Throughput (arm a):** `hours_per_22667_steps` in `bench-a.json` is reported against the plan's 1.6-4.7 h (25-75 GPU-h on 16 GPUs); above 5 h is not a failure, but the Results flag it and the E1.2 4B and 8B budgets (SMA-44, SMA-45) are updated from it before Gate B, and above 40 h for an 8B 5.3M-sample run (scale `hours_per_5.3m_ladder_run` by about 2 for 8B) triggers the 32-GPU rule of report section 10.

A failure in arm a with arm b passing points at the two-node launch or the fabric (rendezvous, NCCL, `srun`); a failure in both points at ZeRO-2 or memory; in either case stop, put the log lines in the Results and a PR comment, and wait for the captain before any 4B or 8B run.

## Results

Filled at the results stage: pass or fail per item, the placement of arm a, both arms' `bench.json` (step time, tokens per step, samples per step, peak memory, projected hours), and the 4B budget implied for E1.2.

## Log

- 2026-10-15: read the full spec and live approval at `5bd49c9c11e7ddb75631396ca6f368d9de871ccc`; prepared the Merlin profile and experiment-only native hardware adapter. No jobs submitted, no original preflight run, no training or scientific result. Native >=24-hour wall policy remains unknown; keep the original STOP and resolve this fact before campaign release.

- 2026-10-14: proposed by firstmate (svlm-campaign-linear) as Smoke 7 of the seed onboarding series, on the captain's request once the multi-node and ZeRO-2 code reached `main` (`b055fde`).
