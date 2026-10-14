# Cluster profile template

A cluster profile lets one launcher run on a cluster other than Tillicum, and lets a spec say where its jobs ran.
Every cluster that runs an experiment has two committed files with the same lowercase name, which is also what specs put in `cluster:`:

- `docs/clusters/<name>.md`, a copy of this page filled in, which `devtools/experiments.py check` requires for every launched spec that names the cluster;
- `devtools/clusters/<name>.sh`, the shell profile that `devtools/cluster_env.sh` sources when `VLM_CLUSTER=<name>`.

[tillicum.md](tillicum.md) is the worked example.
Commit the profile on your experiment branch before asking for approval, so the reviewer sees exactly where the run will happen.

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
: "${VLM_MODULES:=}"     # e.g. "gcc/13 cuda/12.8"; empty when nvcc is already on PATH
: "${VLM_MODULE_INIT:=}" # the script that defines `module`, if VLM_MODULES is set
# online once devtools/check_egress.slurm says wandb-egress: reachable
: "${VLM_WANDB_MODE:=offline}"
# sbatch options per job shape, for the submitting shell; use --gpus, not --gres, because
# the training launchers' own #SBATCH --gpus line conflicts with a --gres GPU request.
: "${VLM_SBATCH_TRAIN:=--account=<acct> --partition=<gpu partition> --gpus=4 --cpus-per-task=32 --mem=500G}"
: "${VLM_SBATCH_EVAL:=--account=<acct> --partition=<gpu partition> --gpus=1 --cpus-per-task=8 --mem=30G}"
: "${VLM_SBATCH_API:=--account=<acct> --partition=<cpu partition> --cpus-per-task=2 --mem=8G}"
```

The data under `VLM_DATASETS`, `VLM_CHECKPOINTS`, `VLM_HF_HOME` and `VLM_BENCHMARKS` must keep the layout described in [data.md](data.md), because configs and launchers append the same relative paths on every cluster.
The three `VLM_SBATCH_*` strings replace the Tillicum account, partition and resources of each launcher's `#SBATCH` lines, since `sbatch` options win over them; `tillicum.sh` holds Tillicum's.
`VLM_SBATCH_API` needs no GPU: the CAPEval judge only calls the Azure OpenAI API, so on a cluster whose partitions all require a GPU, request the smallest one there.

## Setup checklist

Work through these in order on the new cluster, with a checkout of `main` as the working directory, and record each result on the profile page.
Steps 4 and 6 submit jobs of a few minutes, step 7 a four-step training smoke, and everything else runs on the login node.

1. **Name the runner and the cluster.**
    Add `export VLM_RUNNER=<name> VLM_CLUSTER=<name>` to the shell startup file (for example `~/.bashrc`), so every shell and every job inherits them, because `sbatch` passes the submitting environment to the job.
    A job without `VLM_RUNNER` tags its W&B run `runner:tillicum`, as if the captain had run it, and one without `VLM_CLUSTER` loads Tillicum's profile.

1. **Install and log in to `gh`.**
    Install the GitHub CLI, run `gh auth login` with your own account, and check access with `gh repo view leo1oel/small-vlm`.
    `experiments.py sync` reads approval (the `exp:approved` label) and the approved head through `gh pr view <spec pr:>`, so set the spec's `pr:` field to the PR's URL as soon as the PR exists; without `gh` or `pr:`, `sync` only warns and the spec stays `proposed`.

1. **Write the profile and build the venv.**
    Commit `devtools/clusters/<name>.sh` from the block above, then load it and build the venv at `VLM_VENV` from the committed lock, and link it into the checkout:

    ```bash
    source devtools/clusters/$VLM_CLUSTER.sh
    UV_PROJECT_ENVIRONMENT=$VLM_VENV uv sync --frozen
    ln -sfn "$VLM_VENV" .venv
    ```

    The launchers activate `$VLM_VENV`, while `uv run --no-sync` (every `experiments.py` command) uses `./.venv`, so make the same `.venv` symlink in every checkout, including each launch checkout.
    Use `--frozen`, because a non-frozen sync fails without the lmms-eval clone ([installation.md](../installation.md)).
    Rebuild the venv when `uv.lock` changes on `main`.

1. **Check the driver and CUDA.**
    The lock pins `torch 2.14.1+cu130` and a `cu130` flash-attn wheel for x86-64 and Python 3.13, so the GPU nodes need an NVIDIA driver that supports CUDA 13.0 (the R580 series or newer).
    Submit one smoke job on the evaluation shape and check that it prints `True` and the GPU model:

    ```bash
    mkdir -p "$VLM_RUNS_ROOT/logs"
    sbatch $VLM_SBATCH_EVAL --time=00:10:00 --output="$VLM_RUNS_ROOT/logs/cuda-smoke-%j.out" --wrap \
      "nvidia-smi --query-gpu=name,driver_version --format=csv; $VLM_VENV/bin/python -c 'import torch; print(torch.__version__, torch.version.cuda, torch.cuda.is_available(), torch.cuda.get_device_name(0))'"
    ```

1. **Install the secrets.**
    Install the runner token and the `op` CLI as [onboarding-external-agent.md](../onboarding-external-agent.md#secrets) describes, then check them without printing values: `REPO=$PWD bash -c 'source devtools/cluster_env.sh && vlm_load_secrets WANDB_API_KEY AZURE_SAS_TOKEN AZURE_OPENAI_ENDPOINT'`.

1. **Check egress from the compute nodes.**
    Run `REPO=$PWD sbatch $VLM_SBATCH_EVAL --output="$VLM_RUNS_ROOT/logs/egress-%j.out" devtools/check_egress.slurm` (and again with `$VLM_SBATCH_TRAIN` if training runs on other nodes).
    It ends with one line per service:

    - `wandb-egress` decides `VLM_WANDB_MODE`: `online` when reachable, else `offline`, with runs uploaded later from the login node by `devtools/experiments.py wandb <id>`.
    - `azure-blob-egress` decides whether a run can stream `dataset.wds_path=yiming/encoder-recap-clean-v1`; when unreachable, download the data from a login or transfer node into `VLM_DATASETS` and train from the local copy.
    - `azure-openai-egress` decides where the CAPEval judge runs; when unreachable, run it on a node that reaches the endpoint, since it needs no GPU.

1. **Stage the data.**
    Put every input from [data.md](data.md) under the profile's roots, and run the smoke mode of the training launcher (`smoke` for `train_precision_control.slurm`) before the first real job.

1. **Launch the Stage-2 jobs.**
    The current Stage-2 experiment is three jobs: training, then evaluation of the final checkpoint, then the judge.
    From the launch checkout (at the spec's `commit`, with a `.venv` symlink), with the profile loaded and `<id>` the spec id:

    ```bash
    source devtools/clusters/$VLM_CLUSTER.sh
    ROOT=$VLM_RUNS_ROOT/<id>; mkdir -p "$ROOT/logs"
    # 1. Training, 4 GPUs, writes $ROOT/control/fp32/full/checkpoint-22667
    REPO=$PWD VLM_EXPERIMENT=<id> VLM_ARM=control PRECISION_CONTROL_ROOT=$ROOT \
      sbatch $VLM_SBATCH_TRAIN --output="$ROOT/logs/%j.out" devtools/train_precision_control.slurm control fp32 full
    # 2. COCO-1000 and CAPEval captions, one GPU
    REPO=$PWD sbatch $VLM_SBATCH_EVAL --output="$ROOT/logs/eval-%j.out" \
      devtools/eval_precision_control.slurm "$ROOT/control/fp32/full/checkpoint-22667" "$ROOT/eval/control"
    # 3. CAPEval judge, no GPU
    REPO=$PWD CAPTIONS=$ROOT/eval/control/capeval-captions.json MODEL_NAME=<id>-control OUTPUT_DIR=$ROOT/eval/control/judge \
      sbatch $VLM_SBATCH_API --output="$ROOT/logs/judge-%j.out" devtools/eval_capeval_judge.slurm
    ```

    Slurm does not create the `--output` directory, which is why the `mkdir` comes first; a job whose log directory is missing fails at start without a log.
    Chain the jobs with `--dependency=afterok:<job id>` or submit each after the previous one finishes.

## What the profile page must define

Fill in every section below; write "not applicable" rather than deleting one.

1. **Identity.**
    The cluster name, the runner name (the agent's `runner:` value, usually the same), who operates the agent, and how to reach them.
1. **Python environment.**
    Where the venv lives and how it was built from the committed `uv.lock` (checklist step 3), the Python version, and the resulting torch, CUDA and transformers versions.
    Record the versions you actually ran in the spec.
1. **CUDA toolkit and driver.**
    The modules to load (`VLM_MODULES`) or why `nvcc` is already on `PATH`; DeepSpeed's import probes `nvcc` even when `trainer.deepspeed=null`.
    The driver version and the output of the CUDA smoke job (checklist step 4).
1. **Launching.**
    For Slurm: the account, QOS, and the partitions and resource requests of the three job shapes, as the profile's `VLM_SBATCH_TRAIN`, `VLM_SBATCH_EVAL` and `VLM_SBATCH_API` strings.
    The launchers' `#SBATCH` lines carry Tillicum's values; `sbatch` options win over them, as do `SBATCH_ACCOUNT`, `SBATCH_QOS` and `SBATCH_PARTITION` in the environment.
    Name the `--output` log path too, since most launchers hard-code a Tillicum log directory that does not exist elsewhere.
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
    The three summary lines of `devtools/check_egress.slurm` on the training and evaluation shapes (checklist step 6), and what they imply: the `VLM_WANDB_MODE` (`online` when compute nodes reach api.wandb.ai, else `offline`, with runs uploaded from the login node by `devtools/experiments.py wandb <id>` or `sync`), whether training streams from Azure or reads a local copy, and where the judge runs.
1. **Known differences.**
    Anything a reviewer comparing this cluster's results with Tillicum's should know, and the matched anchor run, if one exists, that makes them comparable.
