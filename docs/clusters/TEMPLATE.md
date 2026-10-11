# Cluster profile template

A cluster profile lets one launcher run on a cluster other than Tillicum, and lets a spec say where its jobs ran.
Every cluster that runs an experiment has two committed files with the same lowercase name, which is also what specs put in `cluster:`:

- `docs/clusters/<name>.md`, a copy of this page filled in, which `devtools/experiments.py check` requires for every launched spec that names the cluster;
- `devtools/clusters/<name>.sh`, the shell profile that `devtools/cluster_env.sh` sources when `VLM_CLUSTER=<name>`.

[tillicum.md](tillicum.md) is the worked example.
Commit the profile on your experiment branch before asking for approval, so the reviewer sees exactly where the run will happen.

## The shell profile

The launchers source `devtools/cluster_env.sh` right after `REPO` is set; it sources `devtools/clusters/$VLM_CLUSTER.sh` and exports the values below.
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
: "${VLM_MODULES:=}"     # e.g. "gcc/13 cuda/12.8"; empty when nvcc is already on PATH
: "${VLM_MODULE_INIT:=}" # the script that defines `module`, if VLM_MODULES is set
: "${VLM_BWS_PROJECT_ID:=516707fb-4114-435f-9670-b4e000d55af3}" # Bitwarden project small-vlm-runners
: "${VLM_WANDB_MODE:=offline}" # online once devtools/check_wandb_egress.slurm reaches W&B
```

The data under `VLM_DATASETS`, `VLM_CHECKPOINTS`, `VLM_HF_HOME` and `VLM_BENCHMARKS` must keep the layout described in [data.md](data.md), because configs and launchers append the same relative paths on every cluster.

## What the profile page must define

Fill in every section below; write "not applicable" rather than deleting one.

1. **Identity.**
    The cluster name, the runner name (the agent's `runner:` value, usually the same), who operates the agent, and how to reach them.
1. **Python environment.**
    Where the venv lives and how it was built from the committed `uv.lock`: `uv sync --frozen` from a checkout (a non-frozen sync fails without the lmms-eval clone, see [installation.md](../installation.md)), the Python version, and the resulting torch, CUDA and transformers versions.
    Rebuild it when `uv.lock` changes on `main`, and record the versions you actually ran in the spec.
1. **CUDA toolkit.**
    The modules to load (`VLM_MODULES`) or why `nvcc` is already on `PATH`; DeepSpeed's import probes `nvcc` even when `trainer.deepspeed=null`.
1. **Launching.**
    For Slurm: the account, QOS, and the partitions and resource requests for training (4 GPUs) and for small jobs (one GPU for evaluation and tests).
    The launchers' `#SBATCH` lines carry Tillicum's values; override them with `SBATCH_ACCOUNT`, `SBATCH_QOS` and `SBATCH_PARTITION` in the environment, or with `sbatch` options, which win over both.
    Name the `--output` log path too, since most launchers hard-code a Tillicum log directory that does not exist elsewhere.
    For a cluster without Slurm, say how a job is launched (for example `torchrun` under `nohup` or a different scheduler), how it gets an id for the spec's `jobs:` list, and how its completion is checked, since `experiments.py sync` only reads Slurm.
1. **Storage.**
    The scratch root (`VLM_SCRATCH`), the run output root (`VLM_RUNS_ROOT`), and quota, purge and backup rules: how long outputs survive, and what must be copied off before a purge.
1. **Data.**
    Where each item of [data.md](data.md) lives locally and when it was copied (date and source), and which items are missing.
1. **GPUs.**
    The GPU model and memory, GPUs per node, the interconnect, and anything that changes numerics or speed compared with Tillicum's H200s: no bf16 or fp8 support, different SDPA kernels, MIG or shared GPUs, a different number of GPUs per node, which changes the effective batch unless gradient accumulation is adjusted.
1. **Memory and login-node rules.**
    Login-node memory limits, how many agents share the account, and where tests and model loading must run instead.
1. **Secrets.**
    How jobs get their secrets: normally this runner's own Bitwarden machine-account token in `~/.config/bws/token` (see [onboarding-external-agent.md](../onboarding-external-agent.md#secrets)), else where a `.env` outside the repository lives and who issued its keys.
1. **Weights & Biases.**
    The result of `sbatch devtools/check_wandb_egress.slurm` on the training partition and the `VLM_WANDB_MODE` it implies: `online` when compute nodes reach api.wandb.ai, else `offline`, with runs uploaded from the login node by `devtools/experiments.py wandb <id>` or `sync`.
1. **Known differences.**
    Anything a reviewer comparing this cluster's results with Tillicum's should know, and the matched anchor run, if one exists, that makes them comparable.
