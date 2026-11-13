# Cluster profile template

A cluster profile lets one launcher run on a cluster other than Tillicum, and lets a spec say where its jobs ran.
Every cluster that runs an experiment has two committed files with the same lowercase name, which is also what specs put in `cluster:`:

- `docs/clusters/<name>.md`, a copy of this page filled in, which `devtools/experiments.py check` requires for every launched spec that names the cluster;
- `devtools/clusters/<name>.sh`, the shell profile that `devtools/cluster_env.sh` sources when `VLM_CLUSTER=<name>`.

[tillicum.md](tillicum.md) is the worked example, and step 5 of the [external-agent runbook](../onboarding-external-agent.md#5-write-the-cluster-profile-first-experiment-on-this-cluster) says when to write a profile and how to check it.
Commit the profile on your experiment branch before asking for approval, so the reviewer sees exactly where the run will happen and the launch checkout contains it.

## The shell profile

The launchers source `devtools/cluster_env.sh` right after `REPO` is set; it sources `devtools/clusters/$VLM_CLUSTER.sh` and exports the values below, except the `VLM_SBATCH_*` strings, which only the submitting shell reads.
Use `: "${VAR:=value}"` for each, as `tillicum.sh` does, so a job can still override any of them from its environment.

```bash
# shellcheck shell=bash
# <Name>: <who runs it, one line>. Sourced through devtools/cluster_env.sh.
: "${VLM_SCRATCH:=/scratch/<user>}"
: "${VLM_HF_HOME:=$VLM_SCRATCH/hf}"
: "${VLM_RUNS_ROOT:=$VLM_SCRATCH/small-vlm-runs}"
: "${VLM_CHECKPOINTS:=$VLM_SCRATCH/small-vlm-checkpoints}"
: "${VLM_DATASETS:=$VLM_SCRATCH/datasets}"
: "${VLM_IMAGENET:=$VLM_SCRATCH/datasets/imagenet}"
: "${VLM_BENCHMARKS:=$VLM_SCRATCH/benchmarks}"
: "${VLM_COCO1000:=$VLM_SCRATCH/benchmarks/paper-heldout-20261002-coco-val1000}"
: "${VLM_VENV:=$VLM_SCRATCH/venvs/small-vlm}"
# the tier-B benchmark env (lmms-eval), built by devtools/build_eval_venv.slurm
: "${VLM_EVAL_VENV:=$VLM_SCRATCH/venvs/small-vlm-eval}"
: "${VLM_MODULES:=}"     # e.g. "gcc/13 cuda/12.8"; empty when nvcc is already on PATH
: "${VLM_MODULE_INIT:=}" # the script that defines `module` in a batch shell
# the script that sets MODULEPATH when the batch shell's own tree is wrong or missing,
# which happens when the scheduler's BASH_ENV points lmod at another tree
: "${VLM_MODULE_PATH_INIT:=}"
# online once devtools/check_egress.slurm says wandb-egress: reachable
: "${VLM_WANDB_MODE:=offline}"
# worker-local disk for compiled-helper caches and temporary files, one directory per job;
# set it (for example to /tmp) when devtools/worker_preflight.slurm says the scratch cannot
# load compiled helpers, and leave it unset when it can
: "${VLM_LOCAL_CACHE:=}"
# sbatch options per job shape, read by devtools/submit.sh in the submitting shell: the
# account, partition, QoS and GPU type the launchers leave out. Use --gpus, not --gres,
# because the launchers' own #SBATCH --gpus line conflicts with a --gres GPU request; drop
# an option your cluster does not use (for example --account or --qos).
: "${VLM_SBATCH_TRAIN:=--account=<acct> --qos=<qos> --partition=<gpu partition> --gpus=4 --cpus-per-task=32 --mem=500G}"
: "${VLM_SBATCH_EVAL:=--account=<acct> --qos=<qos> --partition=<gpu partition> --gpus=1 --cpus-per-task=8 --mem=30G}"
: "${VLM_SBATCH_API:=--account=<acct> --qos=<qos> --partition=<cpu partition> --cpus-per-task=2 --mem=8G}"
# Stream the Stage-2 training data from Azure instead of reading a local copy under
# VLM_DATASETS, when the compute nodes reach the blob fast enough (docs/clusters/data.md):
# export VLM_RECAP_WDS=yiming/encoder-recap-clean-v1
# The training campaign's 4-, 8- and 16-GPU slices (devtools/campaign.py, submit.sh slice):
# GPUs per node, the GPU type for --gpus-per-node (empty for an untyped request), and the
# CPUs and memory per GPU. VLM_SBATCH_SLICE (account, partition, QoS only) defaults to
# VLM_SBATCH_TRAIN without its GPU, CPU, memory, node and task counts.
: "${VLM_GPUS_PER_NODE:=8}"
: "${VLM_GPU_TYPE:=}"
: "${VLM_CPUS_PER_GPU:=8}"
: "${VLM_MEM_PER_GPU:=125G}"
```

The data under `VLM_DATASETS`, `VLM_CHECKPOINTS`, `VLM_HF_HOME` and `VLM_BENCHMARKS` must keep the layout described in [data.md](data.md), because configs and launchers append the same relative paths on every cluster.
The launchers' `#SBATCH` lines hold only cluster-neutral resources (GPU count, CPUs, memory, time), and `devtools/submit.sh <train|eval|api>` adds the matching `VLM_SBATCH_*` string and a log file under `$VLM_RUNS_ROOT/logs`; `sbatch` options on the command line win over the `#SBATCH` lines, and options after the shape win over the profile's.
The `slice` shape is for the campaign launcher ([campaign-training.md](../campaign-training.md)), which sizes each job itself from `VLM_GPUS_PER_NODE`, `VLM_GPU_TYPE`, `VLM_CPUS_PER_GPU` and `VLM_MEM_PER_GPU`, so only the account, partition and QoS come from the profile.
`tillicum.sh` holds Tillicum's.
`VLM_SBATCH_API` needs no GPU: the CAPEval judge only calls the Azure OpenAI API, so on a cluster whose partitions all require a GPU, request the smallest one there.

## What the profile page must define

Fill in every section below; write "not applicable" rather than deleting one.

1. **Identity.**
    The cluster name, the runner name (the agent's `runner:` value, usually the same), who operates the agent, and how to reach them.
1. **Python environment.**
    Where the venv lives and how it was built from the committed `uv.lock` (runbook step 6), the Python version, and the resulting torch, CUDA and transformers versions.
    Record the versions you actually ran in the spec.
1. **CUDA toolkit and driver.**
    The modules to load (`VLM_MODULES`) or why `nvcc` is already on `PATH`; DeepSpeed's import probes `nvcc` even when `trainer.deepspeed=null`.
    The driver version and the output of the CUDA smoke job (runbook step 8).
1. **Launching.**
    For Slurm: the account, QOS, and the partitions and resource requests of the three job shapes, as the profile's `VLM_SBATCH_TRAIN`, `VLM_SBATCH_EVAL` and `VLM_SBATCH_API` strings.
    `devtools/submit.sh` adds them, with the log file under `$VLM_RUNS_ROOT/logs` (or `$VLM_LOG_DIR`); a launcher that still names a Tillicum path or `#SBATCH` option is listed in [data.md](data.md#launchers-that-still-hard-code-tillicum).
    For a cluster without Slurm, say how a job is launched (for example `torchrun` under `nohup` or a different scheduler), how it gets an id for the spec's `jobs:` list, and how its completion is checked, since `experiments.py sync` only reads Slurm.
1. **Storage.**
    The scratch root (`VLM_SCRATCH`), the run output root (`VLM_RUNS_ROOT`), and quota, purge and backup rules: how long outputs survive, and what must be copied off before a purge.
1. **Data.**
    Where each item of [data.md](data.md) lives locally and when it was copied (date and source), and which items are missing.
1. **GPUs.**
    The GPU model and memory, GPUs per node, the interconnect, and anything that changes numerics or speed compared with Tillicum's H200s: no bf16 or fp8 support, different SDPA kernels, MIG or shared GPUs.
    The Stage-2 training launchers run `torchrun --nproc_per_node=4` whatever the allocation holds, and the effective batch (`batch_token_budget` 8000 × `gradient_accumulation_steps` 2 × 4 ranks) is part of the experiment, so request exactly 4 GPUs on one node; on a node with 8, the other 4 sit idle, and with fewer the job fails.
    Changing the rank count changes the optimisation, so it needs its own spec, not a launcher edit.
1. **Memory and login-node rules.**
    Login-node memory limits, how many agents share the account, and where tests and model loading must run instead.
1. **Secrets.**
    How jobs get their secrets: normally the read-only 1Password service-account token in `~/.config/op/runners-token` and the `op` CLI's path (see [onboarding-external-agent.md](../onboarding-external-agent.md#secrets)), else where a `.env` outside the repository lives and who issued its keys.
1. **Network and Weights & Biases.**
    The three summary lines of `devtools/check_egress.slurm` on the training and evaluation shapes (runbook step 8), and what they imply: the `VLM_WANDB_MODE` (`online` when compute nodes reach api.wandb.ai, else `offline`, with runs uploaded from the login node by `devtools/experiments.py wandb <id>` or `sync`), whether training streams from Azure (`VLM_RECAP_WDS`) or reads a local copy, and where the judge runs.
1. **Known differences.**
    Anything a reviewer comparing this cluster's results with Tillicum's should know, and the matched anchor run, if one exists, that makes them comparable.
