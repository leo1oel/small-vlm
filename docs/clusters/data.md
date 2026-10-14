# Data an external cluster needs

This page lists every external input that the current training and evaluation runs read, with its size and its Tillicum path, and how to point a run at a local copy on another cluster.
Copy what your experiment needs yourself; nothing here is mirrored automatically, and nobody copies data on your behalf.
Sizes are apparent sizes measured on Tillicum on 2026-10-11.

The current Stage-2 runs (every spec in `experiments/` and `benchmark_training_throughput.slurm`) use `exp-native-qwen3-siglip2-naflex-arm-e-attn-copy-continued-distill-caption-full` or a config that inherits from it (the precision launcher's `conditional` arm, and caption-direct's `exp-native-direct-caption-full`).
A fresh Stage-2 run with CAPEval and COCO-1000 evaluation needs about 545 GB of training data and checkpoints, about 6 GB of Hugging Face cache and about 0.4 GB of evaluation data; Stage-1 adds ImageNet.

## Keep the layout

Configs and launchers build paths from the cluster profile's roots (see [TEMPLATE.md](TEMPLATE.md)) plus the same relative path as on Tillicum, so copy each item to the same relative place under your root:

| Profile variable  | Tillicum root                                 | What sits under it                                                                  |
| ----------------- | --------------------------------------------- | ----------------------------------------------------------------------------------- |
| `VLM_DATASETS`    | `/gpfs/scrubbed/jiawei/datasets`              | `encoder-recap-clean-v1/`                                                           |
| `VLM_CHECKPOINTS` | `/gpfs/scrubbed/jiawei/vision-distill-stage1` | `campaign-siglip2-naflex-imagenet-10ep-arm-e-attn-copy/checkpoint-12520/`           |
| `VLM_IMAGENET`    | `/gpfs/datasets/imagenet`                     | `ILSVRC/Data/CLS-LOC/{train,val}/` and `LOC_val_solution.csv`                       |
| `VLM_HF_HOME`     | `/gpfs/scrubbed/jiawei/hf`                    | `hub/models--<org>--<name>/`                                                        |
| `VLM_BENCHMARKS`  | `/gpfs/scrubbed/jiawei/benchmarks`            | `CAPEval/`                                                                          |
| `VLM_COCO1000`    | the main checkout's `artifacts/` directory    | the set itself, `paper-heldout-20261002-coco-val1000/` (`manifest.json`, `images/`) |

The configs read `${oc.env:VLM_DATASETS,...}`, `${oc.env:VLM_IMAGENET,...}` and `${oc.env:VLM_CHECKPOINTS,...}` with the Tillicum path as the fallback, and `devtools/cluster_env.sh` exports the profile's values, so a job launched through a converted launcher picks up the local copies without overrides.
Outside a launcher, export the variables yourself or pass the Hydra override in the last column of the tables below.

## Training data

| Item                                                                                        | Tillicum path                                                   | Size                                         | Used by                                                                                                   | Local copy                                                                                                                                                                                           |
| ------------------------------------------------------------------------------------------- | --------------------------------------------------------------- | -------------------------------------------- | --------------------------------------------------------------------------------------------------------- | ---------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| encoder-recap-clean-v1, the Stage-2 caption data (705 WebDataset shards, 7,046,382 records) | `/gpfs/scrubbed/jiawei/datasets/encoder-recap-clean-v1`         | 539 GB                                       | every current Stage-2 and caption-direct run, through `exp-native-qwen3-siglip2-naflex-arm-c-vlm-s1.yaml` | copy `shards/*.tar`, `shards/*.tar.idx`, `manifests/pipeline-state.json` and `manifests/shards/*.manifest.json` (`manifests/runs/` is not read); or `dataset.wds_path=/local/encoder-recap-clean-v1` |
| ImageNet-1k, for Stage-1 and the ImageNet probes                                            | `/gpfs/datasets/imagenet`                                       | 157 GB, of which `test/` (13 GB) is not read | `exp-native-qwen3-clip-distill-imagenet-s1.yaml` and every `stage1_imagenet_*.slurm`                      | `VLM_IMAGENET`, or `dataset.path=/local/imagenet`                                                                                                                                                    |
| cc12m-wds                                                                                   | `/gpfs/scrubbed/jiawei/datasets/cc12m-wds`                      | 1.1 TB                                       | the E4 data configs only, not current                                                                     | `dataset.sources.cc12m=...`                                                                                                                                                                          |
| dcvlm-baseline-200b                                                                         | `/gpfs/scrubbed/jiawei/datasets/dcvlm-baseline-200b/shards/000` | 2.2 TB                                       | the E4 data configs only, not current                                                                     | `dataset.wds_path=...` or `dataset.sources.dcvlm=...`                                                                                                                                                |

The loader refuses an encoder-recap copy that is not exactly 705 shards and 7,046,382 samples, so a partial copy fails at startup rather than training on less data.

The same encoder-recap data is also on Azure as `msc://azure/data/yiming/encoder-recap-clean-v1`, and `dataset.wds_path=yiming/encoder-recap-clean-v1` streams it instead of reading a local copy.
Streaming needs `AZURE_SAS_TOKEN` (a full SAS URL), which every training launcher loads with `vlm_load_secrets` from 1Password ([running-experiments.md](../running-experiments.md#secrets)), or a `.env` next to the checkout; the multi-storage-client profile is in `src/vlm/data/msc_config.yaml`.
A local copy needs no Azure variables at all: without a token, the data module fills placeholders that let local paths read and refuse `msc://` streaming.
Set `MSC_CACHE_DIR` to scratch even for local-data runs, because importing the data module creates `~/.cache/vlm/msc-cache` otherwise.

## Checkpoints

| Item                                       | Tillicum path                                                                                                        | Size                                                                                          | Used by                                                                                                                                   | Local copy                                                                    |
| ------------------------------------------ | -------------------------------------------------------------------------------------------------------------------- | --------------------------------------------------------------------------------------------- | ----------------------------------------------------------------------------------------------------------------------------------------- | ----------------------------------------------------------------------------- |
| ARM-E attention-copy Stage-1 checkpoint    | `/gpfs/scrubbed/jiawei/vision-distill-stage1/campaign-siglip2-naflex-imagenet-10ep-arm-e-attn-copy/checkpoint-12520` | 3.7 GB, of which only `model.safetensors` (2.47 GB) and `vision_distill_config.json` are read | both precision arms, the read-shock control and the throughput levers (`model/qwen3-0.6b-siglip2-naflex-arm-e-attn-copy-transplant.yaml`) | `VLM_CHECKPOINTS`, or `model.vision_distill_transplant.checkpoint=/local/...` |
| The same checkpoint as an external encoder | as above                                                                                                             | as above                                                                                      | `arm_e_encoder_caption.slurm`                                                                                                             | `ARME_ENCODER_CHECKPOINT`                                                     |

Caption-direct sets `vision_distill_transplant.enabled=false` and needs no Stage-1 checkpoint.
The visual-effect and visual-credit distillation options check their student and teacher checkpoints against fixed Tillicum paths in `src/vlm/vlm.py`, so they only run on Tillicum until those checks compare contents instead of paths.

## Hugging Face cache

Runs set `HF_HUB_OFFLINE=1`, so the models must be in `VLM_HF_HOME` before the job starts.
Copy whole `hub/models--<org>--<name>` directories so the `refs/`, `blobs/` and `snapshots/` links survive, or download the same revisions with `HF_HOME=$VLM_HF_HOME uv run --no-sync hf download <repo> --revision <sha>` on a node with network access (the locked `huggingface_hub` has no working `huggingface-cli`).

| Repository                             | Revision                                   | Size   | Needed for                                                                      |
| -------------------------------------- | ------------------------------------------ | ------ | ------------------------------------------------------------------------------- |
| `Qwen/Qwen3-0.6B`                      | `c1899de289a04d12100db370d81485cdf75e47ca` | 1.5 GB | every current training and evaluation run                                       |
| `google/siglip2-so400m-patch16-naflex` | `cc24074f717b612951c2dead130904ab9b65a81e` | 4.3 GB | the continued-distillation teacher, Stage-1, and caption-direct's `distill` arm |
| `Qwen/Qwen3-1.7B`                      | `70d244cc86ccca08cf5af4e1e306ecf908b1ad5e` | 3.8 GB | the 1.7B configs only                                                           |
| `openai/clip-vit-base-patch16`         | `57c21647...` (the cached `refs/main`)     | 575 MB | the older CLIP-distill configs only                                             |

## Evaluation data

| Item                                                                                                             | Tillicum path                                                                             | Size        | Used by                                                                                                                                       | Local copy                                             |
| ---------------------------------------------------------------------------------------------------------------- | ----------------------------------------------------------------------------------------- | ----------- | --------------------------------------------------------------------------------------------------------------------------------------------- | ------------------------------------------------------ |
| CAPEval, a clone of `github.com/liuzhipenggg/CAPEval` at `4097b9c8f246609b426f14791caf9f74e7e44657` (300 images) | `/gpfs/scrubbed/jiawei/benchmarks/CAPEval`                                                | 238 MB      | `eval_precision_control.slurm` (images and checklist) and `eval_capeval_judge.slurm`, which also imports the `capeval` package from the clone | clone it at that commit into `$VLM_BENCHMARKS/CAPEval` |
| COCO-1000 held-out set                                                                                           | `/gpfs/projects/krishna/jiaweigu/small-vlm/artifacts/paper-heldout-20261002-coco-val1000` | 156 MB      | `eval_precision_control.slurm`                                                                                                                | copy it to `VLM_COCO1000`, or rebuild it (below)       |
| MMVP                                                                                                             | the Hugging Face dataset `lmms-lab-eval/MMVP` in `VLM_HF_HOME`                            | about 30 MB | `s2_bench_eval.slurm` and `mmvp_native_fusion_window.slurm`, not in the current evaluation loop                                               | `materialize_mmvp.py <out>`                            |

COCO-1000 is built by `paper_heldout_eval.py materialize --metadata <parquet> --wds-dir <coco-karpathy-wds>/val --output <dir> --revision metadata-sha256:1cf263128100efa185592296b3caeacf24aa88a5341844b82aba5422d85bf815` from the Karpathy validation metadata (`/gpfs/scrubbed/jiawei/datasets/coco-karpathy-metadata`, 49 MB) and shards (`/gpfs/scrubbed/jiawei/datasets/coco-karpathy-wds/val`, 784 MB).
Both inputs are public Hugging Face datasets: the metadata is `data/validation-00000-of-00001.parquet` of `yerevann/coco-karpathy`, and the shards are `val/` of `undefined443/coco-karpathy-wds`, for example `uv run --no-sync hf download undefined443/coco-karpathy-wds --repo-type dataset --include 'val/*' --local-dir <dir>`.
Check that the parquet's sha256 is `1cf263128100efa185592296b3caeacf24aa88a5341844b82aba5422d85bf815` before materializing.
Copying the 156 MB set is simpler, and its `manifest.json` records the hashes a rebuild must match.

## Launchers that still hard-code Tillicum

The launchers source the cluster profile for the Hugging Face cache, the CUDA modules and (in the current ones) the venv, output root, CAPEval and COCO-1000 paths, but older ones still name Tillicum paths directly.
Before running one elsewhere, grep it for `/gpfs/` and override or edit what it finds: the `#SBATCH --output` log path (pass `--output`), and fixed campaign roots (`ROOT=/gpfs/...`); keys come from `vlm_load_secrets`, so no launcher needs the main checkout's `.env`.
`caption_direction_validation.slurm`, `caption_fact_attentive.slurm`, `caption_fact_path.slurm`, `caption_same_fact_diagnostic.slurm`, `paper_heldout_eval.slurm` and `s2_bench_eval.slurm` do not source the profile at all.
