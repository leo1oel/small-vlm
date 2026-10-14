# devtools/

Launchers, evaluation scripts, audits, and research probes for the current experiments.
Nothing here ships with the `vlm` package; see [docs/architecture.md](../docs/architecture.md) for how these scripts sit on top of `src/vlm`.

Every script here was used by a run between 2026-08-29 and 2026-10-10, or is imported by one that was.
Older scripts were removed in the 2026-10-10 cleanup; recover them with `git show pre-cleanup-20261010:devtools/<name>`.

## Conventions

- Scripts import `vlm` and each other as top-level modules, so run them with `PYTHONPATH=<repo>/src:<repo>/devtools`.
- The `.slurm` launchers target Tillicum (account `video`) and fix their output roots under `/gpfs/scrubbed/jiawei/`; most take `REPO` from the environment and default to the main checkout `/gpfs/projects/krishna/jiaweigu/small-vlm`, so `REPO=$PWD sbatch ...` runs a worktree's code.
    For a new campaign or another user, copy the launcher and change its output root and `#SBATCH --output` path.
- Launchers activate `VLM_VENV` (default `/gpfs/scrubbed/jiawei/venvs/small-vlm-t214`) or the checkout's `.venv`.

## Experiment registry

`experiments.py` lists, validates and refreshes the experiment specs under `experiments/` and mirrors them to their Linear issues through `linear_api.py` (`list`, `sync`, `render`, `check`, `new`, `link`), and `experiment_labels.sh` creates the GitHub labels of the experiment PR lifecycle; see [docs/experiment-workflow.md](../docs/experiment-workflow.md).
Its `wandb` command, through `wandb_runs.py`, uploads a spec's offline W&B runs, names them `<id>/<arm>`, records their URLs in the spec and exports key curves to `figures/`; `op_secrets.py` gives it `WANDB_API_KEY` from 1Password.

## Key experiments

| Experiment                                                                                    | Train                                                                                                                                                   | Evaluate                                                               |
| --------------------------------------------------------------------------------------------- | ------------------------------------------------------------------------------------------------------------------------------------------------------- | ---------------------------------------------------------------------- |
| Stage-1 vision distillation (ARM-E, ARM-C copy)                                               | `STAGE1_ARM=E sbatch stage1_imagenet_visual_copy.slurm`                                                                                                 | `vision_distill_final_probe.slurm`, `imagenet_vision_distill_probe.py` |
| Stage-2 precision control (control / conditional reader, fp32 / bf16_legacy)                  | `PRECISION_CONTROL_ROOT=<new dir> sbatch train_precision_control.slurm <control\|conditional> <fp32\|bf16_legacy> <smoke\|resume-check\|full>`          | `sbatch eval_precision_control.slurm <checkpoint> <out_dir>`           |
| Stage-2 caption-direct (CE / CE + distill)                                                    | `DIRECT_CAPTION_ROOT=<new dir> sbatch train_direct_caption.slurm <ce\|distill> <smoke\|resume-smoke\|full>`                                             | `eval_precision_control.slurm` (COCO-1000 + CAPEval captions)          |
| Stage-2 teacher distillation (visual effect / visual credit and its control / reverse native) | `CAPTION_DISTILL_ROOT=<new dir> sbatch train_caption_distill.slurm <visual-effect\|visual-credit\|visual-credit-control\|reverse-native> <smoke\|full>` | `eval_precision_control.slurm` (COCO-1000 + CAPEval captions)          |

`train_precision_control.py` wraps the normal `vlm` entry point to pick fp32 or legacy bf16 master weights and to audit real optimizer updates.
These launchers, `train_caption_distill.slurm` and `arm_e_encoder_caption.slurm` source `run_dir_guard.sh`, which refuses a run directory that already holds a checkpoint at `max_steps`, and any directory with checkpoints unless `RESUME=1` (or a Slurm requeue).
`run_vlm_with_sdpa_backend.py` is the plain training entry used by most launchers; it only disables cuDNN SDPA when `VLM_DISABLE_CUDNN_SDPA=1`.
Launchers source `cluster_env.sh` right after `REPO` is set, which loads the cluster profile `clusters/$VLM_CLUSTER.sh` (default `tillicum`) for the cache, data, venv and output paths and defines `vlm_load_modules`; `launcher_provenance.sh` records that cluster with the commit and environment ([docs/clusters/TEMPLATE.md](../docs/clusters/TEMPLATE.md)).
`cluster_env.sh` also defines `vlm_load_secrets` (`secrets.sh`: API keys from 1Password through the references in `runner-secrets.env`, else `$REPO/.env`) and `vlm_wandb_env` (`wandb_env.sh`: the run's W&B project, group, name, tags and mode), and `check_egress.slurm` tells whether a cluster's compute nodes reach W&B, the Azure blob and Azure OpenAI ([docs/running-experiments.md](../docs/running-experiments.md#secrets)).
On another cluster, `fetch_azure_assets.py` downloads the ARM-E Stage-1 checkpoint and COCO-1000 (and, with `--only <recipe>`, the Stage-1 students and teachers of each distillation recipe) from Azure into the profile's `VLM_CHECKPOINTS` and `VLM_COCO1000`, and `benchmark_data_loader.slurm` measures how fast the Stage-2 data pipeline streams from Azure ([docs/clusters/data.md](../docs/clusters/data.md#from-azure)).

## Evaluation

- CAPEval: `eval_capeval_caption.py` writes captions and `eval_capeval_judge.py` scores them (`eval_capeval_*.slurm`; `diagnose_capeval_pair.py` compares two runs).
- COCO-1000 held-out captions: `paper_heldout_score.py` / `paper_heldout_eval.py` (`paper_heldout_eval.slurm`); `paper_heldout_eval.py materialize` builds the evaluation set, which the launchers read from `$VLM_COCO1000` (on Tillicum `artifacts/paper-heldout-20261002-coco-val1000` in the main checkout); `materialize_coco_caption_eval_set.py` builds the older 128-image Karpathy-test NLL set.
- Recaption and grounding: `eval_recap_caption.py`, `final_caption_grounding_eval.slurm`, `e1234_caption_eval.slurm`.
- Retrieval and probes: `coco_karpathy_retrieval_probe.py`, `ade20k_vision_distill_probe.py`, `imagenet_*_probe.py`, `mmvp_native_fusion_window.py`.
- Benchmarks through lmms-eval: `s2_bench_eval.slurm`, `run_lmms_eval.py`, `s2_collect.py`.

## Other launchers

`train_*.slurm`, `stage1_*.slurm`, `e4_data_stage1.slurm`, and `arm_e_encoder_caption.slurm` launch the reader, routing, data-mixture, and encoder-baseline arms of the recent campaigns.
Each one names its Hydra config with `-cn`, so `grep -l <config> devtools/*.slurm` finds the launcher for a config.

## Audits and analysis

- `audit_*.py` / `audit_*.slurm` check one run's contract (precision, resume, data, reader wiring); `audit_training_precision.py` is the fp32-master audit.
- `benchmark_*.py` / `.slurm` time the reader and SDPA variants; `benchmark_training_throughput.slurm` times (and with `BENCH_PROFILE` profiles) real Stage-2 training steps, see [docs/training-throughput.md](../docs/training-throughput.md).
- `caption_*.py`, `e2_*`–`e7_*`, `reader_*`, `region_key_read_audit.py`, and `retention_projection_audit.py` are mechanism probes of trained caption checkpoints.
    `attention_bridge_common.py` and `caption_gradient_geometry.py` hold the shared backbone-replay helpers they import.
- `lint.py` is the CI lint gate (`make lint`).
