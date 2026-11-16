# devtools/

Launchers, evaluation scripts, audits, and research probes for the current experiments.
Nothing here ships with the `vlm` package; see [docs/architecture.md](../docs/architecture.md) for how these scripts sit on top of `src/vlm`.

Every script here was used by a run between 2026-08-29 and 2026-10-10, or is imported by one that was.
Older scripts were removed in the 2026-10-10 cleanup; recover them with `git show pre-cleanup-20261010:devtools/<name>`.

## Conventions

- Scripts import `vlm` and each other as top-level modules, so run them with `PYTHONPATH=<repo>/src:<repo>/devtools`.
- Submit launchers with `submit.sh <train|eval|api> [sbatch options] <launcher>.slurm [args]`, which adds the cluster profile's account, partition, QoS, GPU type and log path for that job shape and sets `REPO` to the checkout it lives in, so a worktree runs its own code.
- The current launchers (every one a spec names, and those [docs/clusters/data.md](../docs/clusters/data.md#launchers-that-still-hard-code-tillicum) lists as converted) take every path from the profile and carry only cluster-neutral `#SBATCH` lines; older ones still target Tillicum (account `video`) and fix their output roots under `/gpfs/scrubbed/jiawei/`.
    For a new campaign, copy a current launcher and give it its own root under `$VLM_RUNS_ROOT`.
- Launchers activate `VLM_VENV` (on Tillicum `/gpfs/scrubbed/jiawei/venvs/small-vlm-t214`).
- `worker_preflight.slurm` (`worker_preflight.py`) checks on a worker that scratch, the runs root and the caches support flock, an atomic mkdir lock and loading compiled helpers; a profile whose scratch cannot load them sets `VLM_LOCAL_CACHE`, which `cluster_env.sh` turns into per-job cache and temporary directories on worker-local disk.
    `worker_preflight.DirLock` is the mkdir lock for shared state under scratch (`campaign.py` takes it around the slice record).
- API failures leave public receipts (`api_errors.py`): a category, the HTTP status and the exception classes, never the API's text, a caption or a key; the judge writes them to `judge_errors.json` and `checkpoint_return.py` prints a `public-error:` line.
- `analysis_job.slurm <output dir> <script.py> [args]` runs one analysis script of this directory with provenance; it requests no GPU itself, so `submit.sh eval` gives it a MIG slice and `submit.sh api` none.

## Experiment registry

`experiments.py` lists, validates and refreshes the experiment specs under `experiments/` and mirrors them to their Linear issues through `linear_api.py` (`list`, `sync`, `render`, `check`, `new`, `link`), and `experiment_labels.sh` creates the GitHub labels of the experiment PR lifecycle; see [docs/experiment-workflow.md](../docs/experiment-workflow.md).
Its `collect` command copies a run's small evaluation outputs into the spec's `results/<arm>/`, and `checkpoint_return.py` uploads a run's checkpoints to Azure and fetches them back, both verified ([docs/experiment-workflow.md](../docs/experiment-workflow.md#results-and-figures)).
Its `wandb` command, through `wandb_runs.py`, uploads a spec's offline W&B runs, names them `<id>/<arm>`, records their URLs in the spec and exports key curves to `figures/`; `op_secrets.py` gives it `WANDB_API_KEY` from 1Password.

## Key experiments

| Experiment                                                                                    | Train                                                                                                                                                            | Evaluate                                                                                                               |
| --------------------------------------------------------------------------------------------- | ---------------------------------------------------------------------------------------------------------------------------------------------------------------- | ---------------------------------------------------------------------------------------------------------------------- |
| Stage-1 vision distillation (ARM-E, ARM-C copy)                                               | `STAGE1_ARM=E submit.sh train stage1_imagenet_visual_copy.slurm`                                                                                                 | `vision_distill_final_probe.slurm`, `imagenet_vision_distill_probe.py`                                                 |
| Stage-2 precision control (control / conditional reader, fp32 / bf16_legacy)                  | `PRECISION_CONTROL_ROOT=<new dir> submit.sh train train_precision_control.slurm <control\|conditional> <fp32\|bf16_legacy> <smoke\|resume-check\|full>`          | `submit.sh eval eval_precision_control.slurm <checkpoint> <out_dir>`, then `submit.sh api eval_capeval_judge.slurm`    |
| Stage-2 caption-direct (CE / CE + distill, fp32 masters)                                      | `DIRECT_CAPTION_ROOT=<new dir> submit.sh train train_direct_caption_fp32.slurm <ce\|distill> <smoke\|resume-smoke\|full>`                                        | `eval_precision_control.slurm` (COCO-1000 + CAPEval captions)                                                          |
| Stage-2 read-shock control (text-to-image gate schedules)                                     | `READ_SHOCK_ROOT=<new dir> submit.sh train train_read_shock_control.slurm <baseline\|delayed\|ramp>` (`train_read_shock_control.py`)                             | `read_shock_score.slurm` (image use, `read_shock_score.py`), `eval_precision_control.slurm` with `MAX_NEW_TOKENS=2048` |
| Stage-2 teacher distillation (visual effect / visual credit and its control / reverse native) | `CAPTION_DISTILL_ROOT=<new dir> submit.sh train train_caption_distill.slurm <visual-effect\|visual-credit\|visual-credit-control\|reverse-native> <smoke\|full>` | `eval_precision_control.slurm` (COCO-1000 + CAPEval captions)                                                          |

`train_precision_control.py` wraps the normal `vlm` entry point to pick fp32 or legacy bf16 master weights and to audit real optimizer updates.
These launchers, `train_caption_distill.slurm` and `arm_e_encoder_caption.slurm` source `run_dir_guard.sh`, which refuses a run directory that already holds a checkpoint at `max_steps`, and any directory with checkpoints unless `RESUME=1` (or a Slurm requeue).
`run_vlm_with_sdpa_backend.py` is the plain training entry used by most launchers; it only disables cuDNN SDPA when `VLM_DISABLE_CUDNN_SDPA=1`.
Launchers source `cluster_env.sh` right after `REPO` is set, which loads the cluster profile `clusters/$VLM_CLUSTER.sh` (default `tillicum`) for the cache, data, venv and output paths and defines `vlm_load_modules`; `launcher_provenance.sh` records that cluster with the commit and environment ([docs/clusters/TEMPLATE.md](../docs/clusters/TEMPLATE.md)).
`cluster_env.sh` also defines `vlm_load_secrets` (`secrets.sh`: API keys from 1Password through the references in `runner-secrets.env`, else `$REPO/.env`) and `vlm_wandb_env` (`wandb_env.sh`: the run's W&B project, group, name, tags and mode), and `check_egress.slurm` tells whether a cluster's compute nodes reach W&B, the Azure blob and Azure OpenAI ([docs/running-experiments.md](../docs/running-experiments.md#secrets)).
On another cluster, `fetch_azure_assets.py` downloads the ARM-E Stage-1 checkpoint and COCO-1000 (and, with `--only <recipe>`, the Stage-1 students and teachers of each distillation recipe) from Azure into the profile's `VLM_CHECKPOINTS` and `VLM_COCO1000`, and `benchmark_data_loader.slurm` measures how fast the Stage-2 data pipeline streams from Azure ([docs/clusters/data.md](../docs/clusters/data.md#from-azure)).
`stage_wds_dataset.py` converts a pinned Hugging Face caption dataset into our WebDataset layout on Azure, `upload_azure_checkpoints.py` copies Tillicum-only checkpoints and evaluation sets there for `fetch_azure_assets.py`, and `stage_imagenet100.py` stages the ImageNet-100 subset the centroid probe and the zero-shot task read (`--only imagenet100`) ([docs/clusters/data.md](../docs/clusters/data.md#campaign-datasets)).
`cluster_facts.slurm`, `replay_validation.slurm` with `compare_replay_curves.py`, and `benchmark_streaming_sources.slurm` with `benchmark_hf_streaming.py` validate a new cluster against Tillicum ([docs/clusters/validation.md](../docs/clusters/validation.md)).

## Evaluation

- The campaign suite, one command per checkpoint ([docs/evaluation-harnesses.md](../docs/evaluation-harnesses.md#the-campaign-suite)): `eval_tier_a.sh` submits `eval_tier_a.slurm` (COCO-1000, ReCap-256, `likelihood_suite.py`, `geometry_eval.py`, CAPEval captions), the judge and the `eval_stats.py` summary, and optionally `eval_imagenet_attentive_probe.slurm`; `eval_tier_b.sh` runs `s2_bench_eval.slurm` under three image conditions after the `train_sft_probe.slurm` instruct probe, in the env `build_eval_venv.slurm` builds; `materialize_eval_sets.py` builds the POPE and SugarCrepe sets and caches the benchmark datasets; `eval_stats.py compare` and `decide` give paired intervals and the seed rule, and `interaction` the paired 2x2 interaction of four arms.
    `teacher_geometry.py` puts a frozen vision teacher's COCO-1000 features against the base language model's caption states in the same format, for N3's teacher row.
    `geometry_eval.py --save-features` also keeps each image's pooled states and sampled rows, from which `geometry_stats.py` gives image-bootstrap intervals and paired arm differences of the N3 and PT5 measures.
    Each of its scripts runs its per-item work in `--workers` model processes on the one GPU through `eval_workers.py` (`ItemPool`), each item still alone so the outputs do not depend on the count; `eval_tier_a.slurm` picks the count from the job's CPUs and memory and starts a job-local CUDA MPS daemon for them, and `benchmark_eval_tier_a.slurm` times each tier-A phase with its GPU utilization for any code tree, to measure a change against the commit before it.
- CAPEval: `eval_capeval_caption.py` writes captions and `eval_capeval_judge.py` scores them (`eval_capeval_*.slurm`; `diagnose_capeval_pair.py` compares two runs); a rerun judges only the images a pass is missing and leaves finished passes untouched.
- Two-pass path of self-distilled checkpoints: `SELF_DISTILL_PATH=two_pass eval_tier_a.sh` ([docs/evaluation-harnesses.md](../docs/evaluation-harnesses.md#the-campaign-suite)); `two_pass_harness_check.py` checks every harness against a committed COCO-1000 file, and `inference_cost.py` measures parameters, prefill FLOPs and per-image times of several arms in one job.
- COCO-1000 held-out captions: `paper_heldout_score.py` / `paper_heldout_eval.py` (`paper_heldout_eval.slurm`); `paper_heldout_eval.py materialize` builds the evaluation set, which the launchers read from `$VLM_COCO1000` (on Tillicum `artifacts/paper-heldout-20261002-coco-val1000` in the main checkout); `materialize_coco_caption_eval_set.py` builds the older 128-image Karpathy-test NLL set.
- Routed X-dist (SMA-61): `image_router_probe.py probe` (`image_router_probe.slurm`) measures, on COCO-1000, the caption NLL a checkpoint loses when every image row skips one LM-pass layer, each layer in turn, and with `--static-curve` when the cheapest layers are skipped together; a checkpoint without a router (X-dist) gets a pass-through one, which gives the skip-cost ceiling. `image_router_probe.py compare` puts routed arms' tier-A keep fractions and NLL against that ceiling (Spearman rho, costly layers kept, the static curve at each arm's keep).
- Recaption and grounding: `eval_recap_caption.py`, `final_caption_grounding_eval.slurm`, `e1234_caption_eval.slurm`.
- Caption eval sets from the training shards: `materialize_caption_eval_set.py` (the read-shock control's 256-image `evalset-recap256`, [docs/clusters/data.md](../docs/clusters/data.md#evaluation-data)); `stream_heldout.py` replays energon's sample order to list the samples a training stream reads, so a set can leave them out.
- Per-token image gain of a teacher and a native model's per-token deficit (N6): `token_image_gain.py`.
- Retrieval and probes: `coco_karpathy_retrieval_probe.py`, `ade20k_vision_distill_probe.py`, `imagenet_*_probe.py`, `mmvp_native_fusion_window.py`.
- Benchmarks through lmms-eval: `s2_bench_eval.slurm`, `run_lmms_eval.py`, `s2_collect.py`.

## Training campaign

`campaign.py` launches every arm of the native-VLM training campaign by arm, model size and seed (`list`, `show`, `submit`, `portal`, `preflight`, `bench-summary`) through `train_campaign.slurm` and `train_campaign.py`, with multi-node slices started by `torchrun_slurm.sh`; `campaign_preflight.slurm` checks a cluster against the plan's hardware, `portal_init.py` writes PORTAL initial weights and `campaign_init_state.py` the N2 cross-wired ones; `campaign_step0.slurm` (`save_step0.py`) writes an arm's step-0 model, `checkpoint-0`, through its training entry without training, for the PT1/PT2 step-0 tests.
[docs/campaign-training.md](../docs/campaign-training.md) has the command of each arm.
`build_stage1_exclusion_hashes.py` writes the hash file that keeps Stage-2 and evaluation images out of a streamed Stage-1 (`hf_stream_mix`), and `benchmark_stage1_stream.slurm` (`benchmark_stage1_stream.py`) measures that stream for one rank ([docs/data-pipeline.md](../docs/data-pipeline.md#streamed-stage-1-images-hf_stream_mix)).

## Other launchers

`train_*.slurm`, `stage1_*.slurm`, `e4_data_stage1.slurm`, and `arm_e_encoder_caption.slurm` launch the reader, routing, data-mixture, and encoder-baseline arms of the recent campaigns.
Each one names its Hydra config with `-cn`, so `grep -l <config> devtools/*.slurm` finds the launcher for a config.

## Audits and analysis

- `audit_*.py` / `audit_*.slurm` check one run's contract (precision, resume, data, reader wiring); `audit_training_precision.py` is the fp32-master audit.
- `benchmark_*.py` / `.slurm` time the reader and SDPA variants; `benchmark_training_throughput.slurm` times (and with `BENCH_PROFILE` profiles) real Stage-2 training steps, see [docs/training-throughput.md](../docs/training-throughput.md).
- `caption_*.py`, `e2_*`–`e7_*`, `reader_*`, `region_key_read_audit.py`, and `retention_projection_audit.py` are mechanism probes of trained caption checkpoints.
    `attention_bridge_common.py` and `caption_gradient_geometry.py` hold the shared backbone-replay helpers they import.
    `handoff_protocol.py` holds E5's ImageNet handoff protocol (the 100 x 20 images, the shared NaFlex preprocessing, the held-out centroid probe) that `reader_handoff_audit.py` runs.
    `caption_attention_cuts.py` applies E6's text-to-image attention cuts (prefix, suffix, sliding windows, single layers) to any image set with caption-token NLL, and `cuts_stats.py` gives their intervals and N4's encoding-vs-reading overlay.
    `caption_position_signature.py` measures how far each model's image message decays across caption position (the appendix's 7.9x for the native single pass against 1.5x for the separate-softmax reader); `position_signature_reference/` holds the committed eight-model table it checks a rerun against.
- `lint.py` is the CI lint gate (`make lint`).
