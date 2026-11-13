# Tillicum

Tillicum is the captain's cluster and the default profile: its runner is `tillicum`, the captain's own agent (firstmate), and every launcher works there without setting `VLM_CLUSTER`.
Submit through `devtools/submit.sh <train|eval|api> devtools/<launcher>.slurm ...`, which adds the account, QoS, partition and log path below; a plain `sbatch` still runs, on the default `gpu-h200` partition with the log in the submit directory, so an evaluation submitted that way holds a full H200 instead of a MIG slice.
This page holds the Tillicum-specific setup that [running-experiments.md](../running-experiments.md) assumes; [TEMPLATE.md](TEMPLATE.md) lists what a profile for another cluster must define.

## Profile values

`devtools/clusters/tillicum.sh` sets these through `devtools/cluster_env.sh`, and each can be overridden by exporting it before submitting.

| Variable               | Tillicum value                                                                                                                 |
| ---------------------- | ------------------------------------------------------------------------------------------------------------------------------ |
| `VLM_CLUSTER`          | `tillicum` (the default when unset)                                                                                            |
| `VLM_SCRATCH`          | `/gpfs/scrubbed/jiawei`                                                                                                        |
| `VLM_HF_HOME`          | `/gpfs/scrubbed/jiawei/hf`, used offline (`HF_HUB_OFFLINE=1`)                                                                  |
| `VLM_RUNS_ROOT`        | `/gpfs/scrubbed/jiawei/vision-distill-stage1`, the parent of campaign output roots                                             |
| `VLM_CHECKPOINTS`      | `/gpfs/scrubbed/jiawei/vision-distill-stage1`, where the Stage-1 checkpoints sit                                               |
| `VLM_DATASETS`         | `/gpfs/scrubbed/jiawei/datasets`                                                                                               |
| `VLM_IMAGENET`         | `/gpfs/datasets/imagenet`                                                                                                      |
| `VLM_BENCHMARKS`       | `/gpfs/scrubbed/jiawei/benchmarks` (CAPEval)                                                                                   |
| `VLM_COCO1000`         | `artifacts/paper-heldout-20261002-coco-val1000` in the main checkout                                                           |
| `VLM_VENV`             | `/gpfs/scrubbed/jiawei/venvs/small-vlm-t214`                                                                                   |
| `VLM_MODULES`          | `gcc/13.4.0 cuda/13.0.0`; DeepSpeed's import probes `nvcc` even with `trainer.deepspeed=null`                                  |
| `VLM_MODULE_INIT`      | `/opt/ohpc/admin/lmod/lmod/init/bash` (`$LMOD_PKG/init/bash`; login shells already pass it as `BASH_ENV`)                      |
| `VLM_MODULE_PATH_INIT` | `/etc/profile.d/modules.sh`, the system profile that sets `MODULEPATH` (see below)                                             |
| `VLM_WANDB_MODE`       | `online`: the W&B probe of `devtools/check_egress.slurm` reached api.wandb.ai from `gpu-h200` and `gpu-h200-mig` on 2026-10-11 |
| `VLM_SBATCH_TRAIN`     | `--account=video --qos=normal --partition=gpu-h200 --gpus=h200:4 --cpus-per-task=32 --mem=500G`                                |
| `VLM_SBATCH_EVAL`      | `--account=video --qos=normal --partition=gpu-h200-mig --gpus=1 --cpus-per-task=1 --mem=30G`                                   |
| `VLM_SBATCH_API`       | `--account=video --qos=normal --cpus-per-task=2 --mem=8G`, no GPU, so it bills no GPU hours on the default partition           |

`VLM_MODULE_INIT` defines `module` in a batch shell but not the tree it searches, and Slurm hands the script `BASH_ENV=/opt/ohpc/admin/lmod/lmod/init/profile`, which points `MODULEPATH` at the *admin* module tree instead of this cluster's own.
A job submitted from a shell that never ran `/etc/profile.d` — an agent's — therefore reaches lmod with the wrong tree and finds every module of `VLM_MODULES` unknown, while the same launcher works from a login shell.
`vlm_load_modules` handles it by sourcing `VLM_MODULE_PATH_INIT` and loading again whenever the first `module load` fails, so a correct `MODULEPATH` costs nothing and is left alone.

## Ground rules on the login node

- The login node caps memory at 16 GB for all of the user's processes together, and several agents share it.
    Keep login-node Python under about 2 GB: editing, git, `devtools/experiments.py`, and single light test files are fine; loading a model, GPU work, or the full test suite go to Slurm.
- The home directory is nearly out of quota.
    Keep caches and scratch on `/gpfs/scrubbed/jiawei/`: `UV_CACHE_DIR=/gpfs/scrubbed/jiawei/uv-cache` and `HF_HOME=/gpfs/scrubbed/jiawei/hf` are the conventions, and set `TMPDIR`, `npm_config_cache` and `MSC_CACHE_DIR` there too before anything that downloads, plus `TRITON_CACHE_DIR` and `TORCHINDUCTOR_CACHE_DIR` for runs with the compiled throughput flags.
- Never modify the main checkout `/gpfs/projects/krishna/jiaweigu/small-vlm` or any shared venv from a task; work in your own worktree.

## Environment

| What                      | Where                                                                                                                                                                                             |
| ------------------------- | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| Shared venv (current)     | `/gpfs/scrubbed/jiawei/venvs/small-vlm-t214`: torch 2.14.1, transformers 5.19.0, built from `uv.lock`                                                                                             |
| Previous venv (read-only) | `/gpfs/scrubbed/jiawei/venvs/small-vlm-orb`: torch 2.12.0, transformers 5.10.1, only to extend a campaign begun on it                                                                             |
| Modules                   | `module load gcc/13.4.0 cuda/13.0.0` (the launchers call `vlm_load_modules`)                                                                                                                      |
| Slurm account and QOS     | `--account=video --qos=normal`, from the profile's `VLM_SBATCH_*` through `devtools/submit.sh` (also the account's and partition's defaults)                                                      |
| Training partition        | `gpu-h200`, typically `--gpus=h200:4 --cpus-per-task=32 --mem=500G`                                                                                                                               |
| Small jobs                | `gpu-h200-mig`, one 18 GB slice: `--gpus=1 --cpus-per-task=1 --mem=30G` (the `eval` shape)                                                                                                        |
| API-only jobs             | the CAPEval judge: no GPU on the default partition, `--cpus-per-task=2 --mem=8G`; `gpu-h200-mig` refuses a job without a GPU and allows at most 2 CPUs per slice                                  |
| GPUs                      | NVIDIA H200 (141 GB), and H200 MIG slices of about 18 GB on `gpu-h200-mig`                                                                                                                        |
| Run outputs               | `/gpfs/scrubbed/jiawei/vision-distill-stage1/<campaign>/`                                                                                                                                         |
| Hugging Face cache        | `/gpfs/scrubbed/jiawei/hf`, used offline (`HF_HUB_OFFLINE=1`)                                                                                                                                     |
| CAPEval data              | `/gpfs/scrubbed/jiawei/benchmarks/CAPEval`                                                                                                                                                        |
| Runner secrets            | 1Password vault `small-vlm-runners` (W&B, Azure judge, SAS token), read by `vlm_load_secrets` with the service-account token in `~/.config/op/runners-token` and `op` 2.41.0 at `~/.local/bin/op` |
| Weights & Biases          | project `small-vlm` under entity `leonardo666-tsinghua-university`; training logs online from the compute nodes                                                                                   |
| Linear API key            | `$LINEAR_API_KEY` or `~/.config/linear/api_key`, read by `devtools/experiments.py`; never commit or print it                                                                                      |

A worktree's `.venv` is a symlink to the shared venv, whose editable `vlm` install points at the main checkout.
So set `PYTHONPATH=$PWD/src:$PWD/devtools` (the launchers do this from `REPO`) to run your own code, and never `uv sync` in a worktree, because that re-points the shared venv for every other worktree.
Run tools with `uv run --no-sync`, for example `uv run --no-sync python devtools/experiments.py list`.

Use a MIG slice for evaluation, inference, debugging and tests, and full `gpu-h200` GPUs for training and multi-GPU work.
A slice has about 18 GB of GPU memory and 30 GB of host RAM is a safe request; when moving an existing script to MIG, change its whole resource request (partition, GPUs, CPUs, memory), not just the partition, and keep prompts, decoding and sample sets unchanged.
MIG timings are not comparable with full-GPU timings, so benchmark compared arms on the same resource shape.

## Tests

Run one light test file on the login node at most, and the full suite in a MIG job, where it takes about eight minutes (1911 passing on 2026-11-12).

Three tests fail on a MIG slice and pass on a full H200, because the subprocess they spawn cannot load the venv's `libcudnn_engines_runtime_compiled.so.9`: `test_eval_tier_a_workers.py::test_captions_do_not_depend_on_the_worker_count`, `test_reader_capture_modes.py::test_geometry_runs_on_a_reloaded_source_separated_checkpoint` and `test_twopass_reader.py::test_the_reader_under_the_throughput_levers_on_cuda[fresh_reader_under_the_default_levers_is_the_plain_two_pass_on_cuda]`.
They fail identically at older commits, so they are the slice and not a regression; check them on a full GPU (`submit.sh eval --partition=gpu-h200 --gpus=h200:1`) before believing one of them is yours.
