# Data an external cluster needs

This page lists every external input that the current training and evaluation runs read, with its size and its Tillicum path, and how to point a run at a local copy on another cluster.
Copy what your experiment needs yourself; nobody copies data on your behalf.
Everything a current Stage-2 run and its evaluation read is reachable from outside Tillicum: the training data and the two Tillicum-only inputs are in Azure ([below](#from-azure)), the Hugging Face models are public, and CAPEval is a public GitHub clone.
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

## From Azure

The Azure storage account behind `AZURE_SAS_TOKEN` (container `data`) holds the Stage-2 training data and copies of the two inputs that otherwise exist only on Tillicum.
The copies were uploaded on 2026-10-14 and checked against the Tillicum originals by size and by the sha256 of a re-download.

| Item                                                             | Azure location                                                                                                                                                                        | Size                  |
| ---------------------------------------------------------------- | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- | --------------------- |
| encoder-recap-clean-v1                                           | `msc://azure/data/yiming/encoder-recap-clean-v1`                                                                                                                                      | 539 GB                |
| ARM-E attention-copy Stage-1 checkpoint, the two files runs read | `msc://azure/data/yiming/small-vlm/vision-distill-stage1/campaign-siglip2-naflex-imagenet-10ep-arm-e-attn-copy/checkpoint-12520/` (`model.safetensors`, `vision_distill_config.json`) | 2.47 GB               |
| COCO-1000 held-out set                                           | `msc://azure/data/yiming/small-vlm/artifacts/paper-heldout-20261002-coco-val1000/` (`manifest.json`, `images/`)                                                                       | 161 MB (1,000 images) |

The `yiming/small-vlm/` copies keep their Tillicum layout: the checkpoint sits under `vision-distill-stage1/` as under Tillicum's `VLM_CHECKPOINTS`, and COCO-1000 under `artifacts/` as in the main checkout.
`devtools/fetch_azure_assets.py` downloads both into your profile's `VLM_CHECKPOINTS` and `VLM_COCO1000`, one file at a time, checking every file's sha256 (pinned in the script for the checkpoint files and `manifest.json`, and read from `manifest.json` for each image) before moving it into place, and skipping files already there:

```bash
REPO=$PWD VLM_CLUSTER=<your profile> bash -c 'source devtools/cluster_env.sh &&
  vlm_load_secrets AZURE_SAS_TOKEN && uv run --no-sync python devtools/fetch_azure_assets.py'
```

`--only checkpoint` or `--only coco1000` fetches one of them, and `--checkpoints-root` or `--coco1000` overrides a destination.
From the Tillicum login node the whole fetch took about a minute.

## Training data

| Item                                                                                        | Tillicum path                                                   | Size                                         | Used by                                                                                                   | Local copy                                                                                                                                                                                                                                                                                       |
| ------------------------------------------------------------------------------------------- | --------------------------------------------------------------- | -------------------------------------------- | --------------------------------------------------------------------------------------------------------- | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------ |
| encoder-recap-clean-v1, the Stage-2 caption data (705 WebDataset shards, 7,046,382 records) | `/gpfs/scrubbed/jiawei/datasets/encoder-recap-clean-v1`         | 539 GB                                       | every current Stage-2 and caption-direct run, through `exp-native-qwen3-siglip2-naflex-arm-c-vlm-s1.yaml` | `fetch_azure_assets.py --only encoder-recap` (below), or copy `shards/*.tar`, `shards/*.tar.idx`, `manifests/pipeline-state.json` and `manifests/shards/*.manifest.json` (`manifests/runs/` is not read); then `dataset.wds_path=/local/encoder-recap-clean-v1` unless it sits in `VLM_DATASETS` |
| ImageNet-1k, for Stage-1 and the ImageNet probes                                            | `/gpfs/datasets/imagenet`                                       | 157 GB, of which `test/` (13 GB) is not read | `exp-native-qwen3-clip-distill-imagenet-s1.yaml` and every `stage1_imagenet_*.slurm`                      | `VLM_IMAGENET`, or `dataset.path=/local/imagenet`                                                                                                                                                                                                                                                |
| cc12m-wds                                                                                   | `/gpfs/scrubbed/jiawei/datasets/cc12m-wds`                      | 1.1 TB                                       | the E4 data configs only, not current                                                                     | `dataset.sources.cc12m=...`                                                                                                                                                                                                                                                                      |
| dcvlm-baseline-200b                                                                         | `/gpfs/scrubbed/jiawei/datasets/dcvlm-baseline-200b/shards/000` | 2.2 TB                                       | the E4 data configs only, not current                                                                     | `dataset.wds_path=...` or `dataset.sources.dcvlm=...`                                                                                                                                                                                                                                            |

The loader refuses an encoder-recap copy that is not exactly 705 shards and 7,046,382 samples, so a partial copy fails at startup rather than training on less data.

The same encoder-recap data is also on Azure as `msc://azure/data/yiming/encoder-recap-clean-v1`, and `dataset.wds_path=yiming/encoder-recap-clean-v1` streams it instead of reading a local copy.
Streaming needs `AZURE_SAS_TOKEN` (a full SAS URL), which every training launcher loads with `vlm_load_secrets` from 1Password ([running-experiments.md](../running-experiments.md#secrets)), or a `.env` next to the checkout; the multi-storage-client profile is in `src/vlm/data/msc_config.yaml`, or in `msc_config_wds.yaml` when `MSC_CONFIG` names it (below).
A local copy needs no Azure variables at all: without a token, the data module fills placeholders that let local paths read and refuse `msc://` streaming.
Set `MSC_CACHE_DIR` to scratch even for local-data runs, because importing the data module creates `~/.cache/vlm/msc-cache` otherwise.

### Streaming or downloading

Streaming keeps up with Stage-2 training only with 8 MB cache lines: run the job with `export MSC_CONFIG=$REPO/src/vlm/data/msc_config_wds.yaml`, which needs about 0.2 Gbit/s to Azure per 4-GPU node.
With the default `msc_config.yaml` (64 MB lines) a 4-GPU node needs about 0.8-0.9 Gbit/s, which leaves no headroom on a 1 GbE compute node like Tillicum's, so either opt in to the 8 MB config or download the data first.

Training consumes, on 4xH200 with `exp-native-qwen3-siglip2-naflex-arm-e-attn-copy-continued-distill-caption-full` (58.6 samples per optimizer step at the 8,000-token budget, about 611 tokens and 81 KB of shard per sample):

| Trainer setting                                                                      | Samples/s per 4-GPU node | Per GPU | Shard bytes |
| ------------------------------------------------------------------------------------ | ------------------------ | ------- | ----------- |
| levers off, as the read-shock runs (W&B `tuglntp5`, `mi014m4e`, `o3go65ag`)          | 83.5                     | 21      | 6.8 MB/s    |
| default levers, 93.1k tokens/s ([training-throughput.md](../training-throughput.md)) | 152                      | 38      | 12.4 MB/s   |
| default levers plus `compile_decoder_layers`, 109.9k tokens/s                        | 180                      | 45      | 14.6 MB/s   |

The loader delivers, for one rank of such a job (its 8 workers on 8 CPUs, no GPU), measured with `devtools/benchmark_data_loader.slurm` on Tillicum compute nodes (1 GbE) on 2026-10-14, as the mean of the 6 minutes after a 4-minute warm-up:

| Source (Slurm job)                                   | Samples/s per rank | Network receive | Downloaded per sample   | First samples after |
| ---------------------------------------------------- | ------------------ | --------------- | ----------------------- | ------------------- |
| local copy on GPFS (360783)                          | 842                | none            | none                    | under 30 s          |
| Azure, `msc_config.yaml`, 64 MB cache lines (360782) | 143.5              | 90.8 MB/s       | 0.63 MB, 7.8x the shard | about 3 min         |
| Azure, `msc_config_wds.yaml`, 8 MB lines (360788)    | 382                | 57.9 MB/s       | 0.15 MB, 1.9x the shard | about 1 min         |

Decoding is not the limit: the local copy gives one rank 842 samples/s, 19 times what a rank consumes even with compiled layers.
Streaming is limited by bytes on the wire, because the cache fetches a whole cache line around every range the loader reads, while a worker reads only about 100 consecutive samples (8 MB) of a shard before it moves to another, and the 20 GB cache seldom sees the rest of the line again.
With 64 MB lines that is 0.63 MB per sample, so a 4-GPU node needs 96 MB/s (0.77 Gbit/s) with the default levers and 114 MB/s (0.91 Gbit/s) with compiled layers; a 1 GbE link carries about 118 MB/s, the single rank already drew 68-125 MB/s per 30-second interval, and every start or resume waits about 3 minutes for the shuffle buffers.
With 8 MB lines it is 0.15 MB per sample, so the node needs 23-27 MB/s (about 0.2 Gbit/s), a 1 GbE link has about 4x headroom, and one rank delivered 8 times its consumption; an 8-GPU node needs twice these rates.
The debug QoS caps a job at 8 CPUs, so each run measured one rank, and the per-node figures multiply its bytes per sample by the node's rate; `RANKS=4` with `--cpus-per-task=32` under `--qos=normal` measures four ranks sharing a link.
Run the benchmark on your own compute nodes before streaming, with `MSC_CONFIG` exported as above and `dataset.wds_path=yiming/encoder-recap-clean-v1` as its argument.
In these 10-minute runs the cache directory grew to 35-44 GB although the config sets 20G, so leave at least 50 GB free under `MSC_CACHE_DIR` and watch it on long runs.

Download first when your compute nodes have less than about 0.5 Gbit/s to Azure per 4-GPU node (2x the need with 8 MB lines), or when they cannot reach Azure at all.
`fetch_azure_assets.py --only encoder-recap` downloads the 2,116 files the loader reads, 575 GB (536 GiB), into `$VLM_DATASETS/encoder-recap-clean-v1`, one file at a time, checking each tar against the sha256 in its shard manifest; rerunning it skips verified files, so an interrupted copy resumes.
One stream from Tillicum's login node ran at about 42 MB/s, which is about 4 hours for the whole set:

```bash
REPO=$PWD VLM_CLUSTER=<your profile> bash -c 'source devtools/cluster_env.sh &&
  vlm_load_secrets AZURE_SAS_TOKEN && uv run --no-sync python devtools/fetch_azure_assets.py --only encoder-recap'
```

## Checkpoints

| Item                                       | Tillicum path                                                                                                        | Size                                                                                          | Used by                                                                                                                                   | Local copy                                                                                                                   |
| ------------------------------------------ | -------------------------------------------------------------------------------------------------------------------- | --------------------------------------------------------------------------------------------- | ----------------------------------------------------------------------------------------------------------------------------------------- | ---------------------------------------------------------------------------------------------------------------------------- |
| ARM-E attention-copy Stage-1 checkpoint    | `/gpfs/scrubbed/jiawei/vision-distill-stage1/campaign-siglip2-naflex-imagenet-10ep-arm-e-attn-copy/checkpoint-12520` | 3.7 GB, of which only `model.safetensors` (2.47 GB) and `vision_distill_config.json` are read | both precision arms, the read-shock control and the throughput levers (`model/qwen3-0.6b-siglip2-naflex-arm-e-attn-copy-transplant.yaml`) | `fetch_azure_assets.py --only checkpoint` into `VLM_CHECKPOINTS`, or `model.vision_distill_transplant.checkpoint=/local/...` |
| The same checkpoint as an external encoder | as above                                                                                                             | as above                                                                                      | `arm_e_encoder_caption.slurm`                                                                                                             | `ARME_ENCODER_CHECKPOINT`                                                                                                    |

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

| Item                                                                                                             | Tillicum path                                                                             | Size        | Used by                                                                                                                                       | Local copy                                                                         |
| ---------------------------------------------------------------------------------------------------------------- | ----------------------------------------------------------------------------------------- | ----------- | --------------------------------------------------------------------------------------------------------------------------------------------- | ---------------------------------------------------------------------------------- |
| CAPEval, a clone of `github.com/liuzhipenggg/CAPEval` at `4097b9c8f246609b426f14791caf9f74e7e44657` (300 images) | `/gpfs/scrubbed/jiawei/benchmarks/CAPEval`                                                | 238 MB      | `eval_precision_control.slurm` (images and checklist) and `eval_capeval_judge.slurm`, which also imports the `capeval` package from the clone | clone it at that commit into `$VLM_BENCHMARKS/CAPEval`                             |
| COCO-1000 held-out set                                                                                           | `/gpfs/projects/krishna/jiaweigu/small-vlm/artifacts/paper-heldout-20261002-coco-val1000` | 156 MB      | `eval_precision_control.slurm`                                                                                                                | `fetch_azure_assets.py --only coco1000` into `VLM_COCO1000`, or rebuild it (below) |
| MMVP                                                                                                             | the Hugging Face dataset `lmms-lab-eval/MMVP` in `VLM_HF_HOME`                            | about 30 MB | `s2_bench_eval.slurm` and `mmvp_native_fusion_window.slurm`, not in the current evaluation loop                                               | `materialize_mmvp.py <out>`                                                        |

COCO-1000 is built by `paper_heldout_eval.py materialize --metadata <parquet> --wds-dir <coco-karpathy-wds>/val --output <dir> --revision metadata-sha256:1cf263128100efa185592296b3caeacf24aa88a5341844b82aba5422d85bf815` from the Karpathy validation metadata (`/gpfs/scrubbed/jiawei/datasets/coco-karpathy-metadata`, 49 MB) and shards (`/gpfs/scrubbed/jiawei/datasets/coco-karpathy-wds/val`, 784 MB).
Both inputs are public Hugging Face datasets: the metadata is `data/validation-00000-of-00001.parquet` of `yerevann/coco-karpathy`, and the shards are `val/` of `undefined443/coco-karpathy-wds`, for example `uv run --no-sync hf download undefined443/coco-karpathy-wds --repo-type dataset --include 'val/*' --local-dir <dir>`.
Check that the parquet's sha256 is `1cf263128100efa185592296b3caeacf24aa88a5341844b82aba5422d85bf815` before materializing.
Fetching the set from Azure is simpler, and its `manifest.json` records the hashes a rebuild must match.

## Launchers that still hard-code Tillicum

The launchers source the cluster profile for the Hugging Face cache, the CUDA modules and (in the current ones) the venv, output root, CAPEval and COCO-1000 paths, but older ones still name Tillicum paths directly.
Before running one elsewhere, grep it for `/gpfs/` and override or edit what it finds: the `#SBATCH --output` log path (pass `--output`), and fixed campaign roots (`ROOT=/gpfs/...`); keys come from `vlm_load_secrets`, so no launcher needs the main checkout's `.env`.
`caption_direction_validation.slurm`, `caption_fact_attentive.slurm`, `caption_fact_path.slurm`, `caption_same_fact_diagnostic.slurm`, `paper_heldout_eval.slurm` and `s2_bench_eval.slurm` do not source the profile at all.
