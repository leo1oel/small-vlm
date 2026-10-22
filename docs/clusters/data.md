# Data an external cluster needs

This page lists every external input that the current training and evaluation runs and the distillation recipes read, with its size and its Tillicum path, and how to point a run at a local copy on another cluster.
Copy what your experiment needs yourself; nobody copies data on your behalf.
Everything a current Stage-2 run and its evaluation read is reachable from outside Tillicum: the training data and the Tillicum-only checkpoints and COCO-1000 are in Azure ([below](#from-azure)), the Hugging Face models are public, and CAPEval is a public GitHub clone.
The same holds for the distillation recipes in [Distillation](#distillation), except ImageNet-1k, which each runner obtains itself ([below](#imagenet-1k)).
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

The Azure storage account behind `AZURE_SAS_TOKEN` (container `data`) holds the Stage-2 training data and copies of the inputs that otherwise exist only on Tillicum.
The copies were uploaded on 2026-10-14 and checked against the Tillicum originals by size and by the sha256 of a re-download.
Each checkpoint holds only the files a run reads, never optimizer or trainer state.

| Item                                                                                                 | Azure location                                                                                                                                                                                                                           | Size                    |
| ---------------------------------------------------------------------------------------------------- | ---------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- | ----------------------- |
| encoder-recap-clean-v1                                                                               | `msc://azure/data/yiming/encoder-recap-clean-v1`                                                                                                                                                                                         | 539 GB                  |
| ARM-E attention-copy Stage-1 checkpoint, the two files runs read                                     | `msc://azure/data/yiming/small-vlm/vision-distill-stage1/campaign-siglip2-naflex-imagenet-10ep-arm-e-attn-copy/checkpoint-12520/` (`model.safetensors`, `vision_distill_config.json`)                                                    | 2.47 GB                 |
| 1.7B ARM-E Stage-1 checkpoint (layerwise), the two files runs read                                   | `msc://azure/data/yiming/small-vlm/vision-distill-stage1/campaign-siglip2-naflex-imagenet-10ep-visual-attention-copy-layerwise-qwen3-1.7b/checkpoint-12520/` (`model.safetensors`, `vision_distill_config.json`), uploaded on 2026-10-18 | 7.07 GB                 |
| COCO-1000 held-out set                                                                               | `msc://azure/data/yiming/small-vlm/artifacts/paper-heldout-20261002-coco-val1000/` (`manifest.json`, `images/`)                                                                                                                          | 161 MB (1,000 images)   |
| The distillation students and teachers ([Distillation](#distillation))                               | `msc://azure/data/yiming/small-vlm/vision-distill-stage1/<checkpoint>/`, the six checkpoints of the distillation table                                                                                                                   | 15.1 GB                 |
| ReCap-256, tier A's image-use set ([Evaluation data](#evaluation-data))                              | `msc://azure/data/yiming/small-vlm/artifacts/evalset-recap256/` (`manifest.json`, 256 images, `sha256sums.json`)                                                                                                                         | 18.6 MB                 |
| The Phase-0 analysis checkpoints ([below](#phase-0-analysis-checkpoints))                            | `msc://azure/data/yiming/small-vlm/vision-distill-stage1/<run>/checkpoint-22667/`, five runs                                                                                                                                             | 15.0 GB                 |
| The ImageNet-100 subset the centroid probe and the zero-shot task read ([ImageNet-1k](#imagenet-1k)) | `msc://azure/data/yiming/small-vlm/artifacts/imagenet100-50x50/` (the ImageNet layout, `imagenet100_manifest.json`, `sha256sums.json`)                                                                                                   | 1.26 GB (10,000 images) |
| The campaign datasets ([below](#campaign-datasets))                                                  | `msc://azure/data/yiming/<name>`                                                                                                                                                                                                         | see the table there     |

The `yiming/small-vlm/` copies keep their Tillicum layout: the checkpoints sit under `vision-distill-stage1/` as under Tillicum's `VLM_CHECKPOINTS`, and COCO-1000 and ReCap-256 under `artifacts/`.
By default `devtools/fetch_azure_assets.py` downloads the ARM-E checkpoint, COCO-1000 and ReCap-256 into your profile's `VLM_CHECKPOINTS`, `VLM_COCO1000` and `$VLM_BENCHMARKS/evalset-recap256`, one file at a time, checking every file's sha256 (pinned in the script for the checkpoint files, COCO-1000's `manifest.json` and ReCap-256's `sha256sums.json`, and read from those for each image) before moving it into place, and skipping files already there:

```bash
REPO=$PWD VLM_CLUSTER=<your profile> bash -c 'source devtools/cluster_env.sh &&
  vlm_load_secrets AZURE_SAS_TOKEN && uv run --no-sync python devtools/fetch_azure_assets.py'
```

`--only checkpoint`, `--only coco1000` or `--only recap256` fetches one of them, `--only <recipe>` fetches the checkpoints of one distillation recipe (`visual-effect`, `visual-credit`, `reverse-native`, `final-token-kd`, `kv-interface`, or `distill` for all six), `--only phase0` the Phase-0 analysis checkpoints, `--only checkpoint-1.7b` the 1.7B ARM-E Stage-1 checkpoint the 1.7B N-dist and X-dist arms read, `--only imagenet100` the ImageNet-100 subset into `VLM_IMAGENET`, `--only <dataset>` a dataset of [Campaign datasets](#campaign-datasets), `--only` may be repeated, and `--checkpoints-root`, `--coco1000`, `--benchmarks-root`, `--imagenet` or `--datasets-root` overrides a destination.
From the Tillicum login node the whole fetch took about a minute.

## Training data

| Item                                                                                        | Tillicum path                                                   | Size                                         | Used by                                                                                                   | Local copy                                                                                                                                                                                                                                                                                       |
| ------------------------------------------------------------------------------------------- | --------------------------------------------------------------- | -------------------------------------------- | --------------------------------------------------------------------------------------------------------- | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------ |
| encoder-recap-clean-v1, the Stage-2 caption data (705 WebDataset shards, 7,046,382 records) | `/gpfs/scrubbed/jiawei/datasets/encoder-recap-clean-v1`         | 539 GB                                       | every current Stage-2 and caption-direct run, through `exp-native-qwen3-siglip2-naflex-arm-c-vlm-s1.yaml` | `fetch_azure_assets.py --only encoder-recap` (below), or copy `shards/*.tar`, `shards/*.tar.idx`, `manifests/pipeline-state.json` and `manifests/shards/*.manifest.json` (`manifests/runs/` is not read); then `dataset.wds_path=/local/encoder-recap-clean-v1` unless it sits in `VLM_DATASETS` |
| ImageNet-1k, for Stage-1 and the ImageNet probes                                            | `/gpfs/datasets/imagenet`                                       | 157 GB, of which `test/` (13 GB) is not read | `exp-native-qwen3-clip-distill-imagenet-s1.yaml` and every `stage1_imagenet_*.slurm`                      | obtain it yourself ([ImageNet-1k](#imagenet-1k)), then `VLM_IMAGENET`, or `dataset.path=/local/imagenet`                                                                                                                                                                                         |
| cc12m-wds                                                                                   | `/gpfs/scrubbed/jiawei/datasets/cc12m-wds`                      | 1.1 TB                                       | the E4 data configs only, not current                                                                     | `dataset.sources.cc12m=...`                                                                                                                                                                                                                                                                      |
| dcvlm-baseline-200b                                                                         | `/gpfs/scrubbed/jiawei/datasets/dcvlm-baseline-200b/shards/000` | 2.2 TB                                       | the E4 data configs only, not current                                                                     | `dataset.wds_path=...` or `dataset.sources.dcvlm=...`                                                                                                                                                                                                                                            |

The loader refuses an encoder-recap copy that is not exactly 705 shards and 7,046,382 samples, so a partial copy fails at startup rather than training on less data.

The same encoder-recap data is also on Azure as `msc://azure/data/yiming/encoder-recap-clean-v1`, and `VLM_RECAP_WDS=yiming/encoder-recap-clean-v1` in the cluster profile (or the job's environment) makes every encoder-recap config stream it instead of reading `$VLM_DATASETS/encoder-recap-clean-v1`; `devtools/cluster_env.sh` then also selects `msc_config_wds.yaml`'s 8 MB cache lines through `MSC_CONFIG` (below).
A launcher that takes Hydra overrides can stream with `dataset.wds_path=yiming/encoder-recap-clean-v1` too, with `MSC_CONFIG` exported by hand.
Streaming needs `AZURE_SAS_TOKEN` (a full SAS URL), which every training launcher loads with `vlm_load_secrets` from 1Password ([running-experiments.md](../running-experiments.md#secrets)), or a `.env` next to the checkout; the multi-storage-client profile is in `src/vlm/data/msc_config.yaml`, or in `msc_config_wds.yaml` when `MSC_CONFIG` names it.
A local copy needs no Azure variables at all: without a token, the data module fills placeholders that let local paths read and refuse `msc://` streaming.
`devtools/cluster_env.sh` puts the cache (`MSC_CACHE_DIR`) at `$VLM_SCRATCH/msc-cache/job-<job id>` for every launcher, because importing the data module creates `~/.cache/vlm/msc-cache` otherwise; delete a job's directory once it has ended.

### Streaming or downloading

Streaming keeps up with Stage-2 training only with 8 MB cache lines (`msc_config_wds.yaml`, which `VLM_RECAP_WDS` selects), which need about 0.2 Gbit/s to Azure per 4-GPU node.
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
Run the benchmark on your own compute nodes before streaming, with `VLM_RECAP_WDS=yiming/encoder-recap-clean-v1` exported (the comment at the top of `devtools/benchmark_data_loader.slurm` has the submission line).
In these 10-minute runs the cache directory grew to 35-44 GB although the config sets 20G, so leave at least 50 GB free under `MSC_CACHE_DIR` and watch it on long runs.

Download first when your compute nodes have less than about 0.5 Gbit/s to Azure per 4-GPU node (2x the need with 8 MB lines), or when they cannot reach Azure at all.
`fetch_azure_assets.py --only encoder-recap` downloads the 2,116 files the loader reads, 575 GB (536 GiB), into `$VLM_DATASETS/encoder-recap-clean-v1`, one file at a time, checking each tar against the sha256 in its shard manifest; rerunning it skips verified files, so an interrupted copy resumes.
One stream from Tillicum's login node ran at about 42 MB/s, which is about 4 hours for the whole set:

```bash
REPO=$PWD VLM_CLUSTER=<your profile> bash -c 'source devtools/cluster_env.sh &&
  vlm_load_secrets AZURE_SAS_TOKEN && uv run --no-sync python devtools/fetch_azure_assets.py --only encoder-recap'
```

### Campaign datasets

The training campaign's other caption and instruct data sit on Azure in the same container, staged once from Hugging Face rather than streamed from it during training ([validation.md](validation.md#streaming-from-hugging-face-or-azure) measures why).
Each is read by pointing a Stage-2 config's dataset at it with the Hydra override in the table; it streams like encoder-recap (export `MSC_CONFIG=$REPO/src/vlm/data/msc_config_wds.yaml` for the 8 MB cache lines), or `fetch_azure_assets.py --only <name>` downloads it into `$VLM_DATASETS/<directory>` first, after which the override names that local path.

| Dataset                                                                                                 | Use in the campaign                                                                                            | Hydra override                                                                                                                               | Samples, shards, size                | `--only`                   |
| ------------------------------------------------------------------------------------------------------- | -------------------------------------------------------------------------------------------------------------- | -------------------------------------------------------------------------------------------------------------------------------------------- | ------------------------------------ | -------------------------- |
| LLaVA-ReCap-558K (`lmms-lab/LLaVA-ReCap-558K` at `ea976d30`)                                            | PT3 and PT7, the paired-data fractions                                                                         | `dataset.wds_path=yiming/llava-recap-558k`                                                                                                   | 558,072, 56, 13.8 GB                 | `llava-recap-558k`         |
| LLaVA-ReCap-CC12M (`lmms-lab/LLaVA-ReCap-CC12M` at `45e2e1fa`)                                          | the optional Gate-C rung beyond 5.3M samples; not staged until Phase 1's results decide that rung (2026-10-14) | `dataset.wds_path=yiming/llava-recap-cc12m`                                                                                                  | not staged (9,531,765 in the source) | (once staged)              |
| LLaVA-OneVision-1.5 Mid-Training Quick-Start-3M (`mvp-lab/...-Webdataset-Quick-Start-3M` at `adb750d2`) | the factorial's distribution-robustness check                                                                  | `dataset.wds_path=yiming/llava-ov15-quickstart-3m`                                                                                           | 3,431,880, 344, 158 GB               | `llava-ov15-quickstart-3m` |
| Honey-Data-1M (`Open-Bee/Honey-Data-1M`), already on Azure as an energon-prepared dataset               | the instruct-SFT probe of E1.3                                                                                 | `dataset.wds_path=yiming/Honey-Data-1M/train-wds dataset.conversation_kind=instruct dataset.strip_empty_think=true trainer.version=qwen_2_5` | 1,072,111, 108, 396 GB               | `honey-data-1m`            |
| Bee Stage-2 long captions (`yiming/bee_stage2/train-wds`), energon-prepared                             | not in the plan                                                                                                | `dataset.wds_path=yiming/bee_stage2/train-wds`                                                                                               | 12,600,590, 1,261, 838 GB            | none                       |

The three LLaVA sets use encoder-recap's layout (`manifests/pipeline-state.json`, one manifest per shard with its sha256, `shards/<name>-NNNNNN.tar` of 10,000 samples with energon `.tar.idx` indexes), so the loader reads them with no `energon prepare` and `fetch_azure_assets.py` checks each tar's sha256.
Each sample is one image with its original bytes and one JSON record whose `gpt_caption` is the recaption and whose `source` is the dataset's name, plus where it came from (source file, row, id), so the plain caption template trains on it exactly as on encoder-recap.
Records come in source-file order; a fraction of a set is its leading shards.
`devtools/stage_wds_dataset.py` made them: it downloads each pinned source file over one connection and checks it against the sha256 Hugging Face records, drops records whose image does not parse, whose caption is empty or whose image is byte-identical to a COCO-1000 or CAPEval image, writes the shards, and uploads each with its index and manifest (Azure checks every block's MD5, then the blob size is compared), writing `pipeline-state.json` last; `verify <name>` checks the copy on Azure against the manifests.
ReCap-558K lost 56 records with empty captions and none to the other rules.
The OneVision quick-start ships packed samples (several images per sample, one caption each, as `img<i>.jpg` and `captions[i]`); staging unpacked them into 3,431,880 one-image records from its 60 tars, keeping each image's original path (DataComp-1B, COYO-700M, OBELICS, Zero250M and others) as `data_source`, and dropped none.
A set is staged, or an interrupted staging resumed after its last uploaded shard, with:

```bash
REPO=$PWD bash -c 'source devtools/cluster_env.sh && vlm_load_secrets AZURE_SAS_TOKEN &&
  uv run --no-sync python devtools/stage_wds_dataset.py convert <name> --work-dir <scratch>/<name>'
```

On Tillicum's login node ReCap-558K took 18 minutes and the quick-start 2 hours 50 minutes; ReCap-CC12M, when Gate C asks for it, would take about 11 hours.
Exact-hash exclusion does not catch rescaled or re-encoded copies of an evaluation image; audit-2's dHash scan is the stronger check for those.

LLaVA-ReCap-118K is deliberately not staged: it recaptions COCO train2017, which contains most Karpathy val/test images and therefore overlaps COCO-1000.
Honey-Data-1M and Bee Stage-2 were checked on 2026-10-14: every shard named in `.nv-meta/.info.json` is on Azure with an index of the matching size, and `sizes.json` agrees; Honey's records are multi-turn `messages` with one image and an empty `<think>` block before each answer.

**Terms.**
None of these Hugging Face cards declares a license except the OneVision quick-start's (apache-2.0, while its images keep their sources' terms); the LLaVA-ReCap captions were generated by LLaVA-NeXT for research use.
ReCap-558K's images are LLaVA's LCS-558K subset of LAION, CC3M and SBU, whose card (`liuhaotian/LLaVA-Pretrain`) asks users to comply with the CC-3M and BLIP licenses and to use the images for research reproduction only.
ReCap-CC12M's images come from Conceptual 12M, which Google's license lets anyone use for any purpose with an acknowledgement of Google LLC as the source.
Honey-Data-1M (Open-Bee, from the Bee-8B project) declares no license.
Each staged dataset records its source repository, revision and these terms in `manifests/pipeline-state.json`; cite the sources in the paper.

### ImageNet-1k

ImageNet-1k is not on Azure: it is a third-party dataset whose terms bind each user, so a runner uses its own cluster's copy or downloads one with its own access.
The one exception, uploaded at the captain's request for the prior-retention probe (SMA-55), is the ImageNet-100 subset that `geometry_eval.py --tasks centroid` and the `imagenet100_zeroshot` likelihood task read: the class list, the validation labels, and per class of ImageNet-100 (every tenth synset) the first 50 training and the 50 validation images, 10,000 images and 1.26 GB, listed by the tasks' own selection functions (`devtools/stage_imagenet100.py`).
`fetch_azure_assets.py --only imagenet100` restores it into `VLM_IMAGENET` in the layout below, each file checked against the pinned `sha256sums.json`, and those two tasks read it like the full dataset; Stage-1 training and the attentive probe still need the full dataset, and the training selection refuses a request for more than 50 images per class.
Using the subset binds the runner to ImageNet's terms as much as the full dataset does.
Stage-1 training reads only the train split, and the ImageNet probes also read the validation split, both in the layout of the Kaggle "ImageNet Object Localization Challenge" archive, which is the layout of Tillicum's `/gpfs/datasets/imagenet`:

```text
$VLM_IMAGENET/
  ILSVRC/Data/CLS-LOC/train/<wnid>/<wnid>_<n>.JPEG        1,000 class directories, 1,281,167 images
  ILSVRC/Data/CLS-LOC/val/ILSVRC2012_val_<8 digits>.JPEG  50,000 images, read by the probes only
  LOC_val_solution.csv                                    columns ImageId,PredictionString, whose
                                                          first token is the wnid; probes only
```

The Stage-1 loader (`src/vlm/data/imagenet_distill.py`) refuses a copy without exactly 1,000 class directories and 1,281,167 train JPEGs, and the probes (`devtools/imagenet_vision_distill_probe.py`) refuse one without exactly 50,000 validation rows whose images exist.
The loader sorts the classes and then the file names within each class, so a copy whose file names differ from the originals feeds the images in a different order.

- **The cluster's own copy.** Many clusters keep ImageNet in a shared datasets directory; point `VLM_IMAGENET` at it when it has this layout (look for `ILSVRC/Data/CLS-LOC/train` and `LOC_val_solution.csv`).
- **Kaggle.** `kaggle competitions download -c imagenet-object-localization-challenge`, with an account that accepted the competition rules, unzips to exactly this layout, plus `test/` and annotations that runs do not read (157 GB in all on Tillicum).
- **Hugging Face.** `ILSVRC/imagenet-1k` is gated, so accept its terms with your own account and download with your own token. It ships parquet shards of image bytes with integer labels, not this directory layout, so it needs converting: each train image into `train/<wnid>/` under its original file name, with label `i` meaning the `i`-th wnid in sorted order, and the validation images plus a `LOC_val_solution.csv`. The repository has no conversion script, and no converted copy has been checked against Tillicum's, so check yours as below and compare a few image hashes with a known copy when you can.

Check a copy on a compute node before the first job, since it lists 1.3 million files; it prints `1281167`:

```bash
uv run --no-sync python -c "from vlm.data.imagenet_distill import ImageNetVisionDistillDataset as D; print(len(D('$VLM_IMAGENET')))"
```

## Checkpoints

| Item                                                                            | Tillicum path                                                                                                                                   | Size                                                                                          | Used by                                                                                                                                   | Local copy                                                                                                                   |
| ------------------------------------------------------------------------------- | ----------------------------------------------------------------------------------------------------------------------------------------------- | --------------------------------------------------------------------------------------------- | ----------------------------------------------------------------------------------------------------------------------------------------- | ---------------------------------------------------------------------------------------------------------------------------- |
| ARM-E attention-copy Stage-1 checkpoint                                         | `/gpfs/scrubbed/jiawei/vision-distill-stage1/campaign-siglip2-naflex-imagenet-10ep-arm-e-attn-copy/checkpoint-12520`                            | 3.7 GB, of which only `model.safetensors` (2.47 GB) and `vision_distill_config.json` are read | both precision arms, the read-shock control and the throughput levers (`model/qwen3-0.6b-siglip2-naflex-arm-e-attn-copy-transplant.yaml`) | `fetch_azure_assets.py --only checkpoint` into `VLM_CHECKPOINTS`, or `model.vision_distill_transplant.checkpoint=/local/...` |
| The same checkpoint as an external encoder                                      | as above                                                                                                                                        | as above                                                                                      | `arm_e_encoder_caption.slurm`                                                                                                             | `ARME_ENCODER_CHECKPOINT`                                                                                                    |
| 1.7B ARM-E Stage-1 checkpoint (layerwise supervision, FFN frozen at Qwen3-1.7B) | `/gpfs/scrubbed/jiawei/vision-distill-stage1/campaign-siglip2-naflex-imagenet-10ep-visual-attention-copy-layerwise-qwen3-1.7b/checkpoint-12520` | 9.9 GB, of which only `model.safetensors` (7.07 GB) and `vision_distill_config.json` are read | the campaign's 1.7B N-dist and X-dist arms (`campaign.py` Stage-1 default at 1.7B)                                                        | `fetch_azure_assets.py --only checkpoint-1.7b` into `VLM_CHECKPOINTS`                                                        |

Caption-direct sets `vision_distill_transplant.enabled=false` and needs no Stage-1 checkpoint.
The distillation recipes read the further checkpoints listed in [Distillation](#distillation).

### Phase-0 analysis checkpoints

The campaign's Phase-0 diagnostics analyze the finished caption runs of the fp32 era, whose only copies were under Tillicum's `/gpfs/scrubbed`, which purges files left untouched for 60 days.
Their final checkpoints (`checkpoint-22667`, the step every evaluation of them used) are on Azure in the Tillicum layout, holding the files a model is loaded from and no optimizer or trainer state, each verified by the sha256 of its bytes read back after upload (`devtools/upload_azure_checkpoints.py`).
`fetch_azure_assets.py --only phase0` restores them, with the ARM-E Stage-1 checkpoint (the external ARM-E arm's encoder, found through `VLM_CHECKPOINTS` like the distillation teachers') and the external SigLIP2 arm, into the same paths under `VLM_CHECKPOINTS`.

| Run (path under `VLM_CHECKPOINTS`)                                        | What it is                                                                 | Storage                         | Size    |
| ------------------------------------------------------------------------- | -------------------------------------------------------------------------- | ------------------------------- | ------- |
| `precision-controls-20261006/control/fp32/full/checkpoint-22667`          | native ARM-E control with continued distillation                           | fp32                            | 3.12 GB |
| `precision-controls-20261006/conditional/fp32/full/checkpoint-22667`      | native ARM-E conditional reader (separate zero-initialized W_O)            | fp32                            | 3.36 GB |
| `caption-direct-matched-fp32-20261007/ce/full/checkpoint-22667`           | direct native, raw patches, caption CE                                     | fp32                            | 2.41 GB |
| `caption-direct-matched-fp32-20261007/distill/full/checkpoint-22667`      | direct native, caption CE + SigLIP2 distillation                           | fp32                            | 2.42 GB |
| `caption-external-arm-e-encoder-20260830/trainable-full/checkpoint-22667` | external ARM-E encoder arm                                                 | fp32 tower, bf16 language model | 3.70 GB |
| `caption-qwen3-0.6b-siglip2-so400m-naflex-1m/checkpoint-22667`            | external SigLIP2-so400m arm, already on Azure for the visual-effect recipe | fp32 tower, bf16 language model | 2.87 GB |

The two external arms are the bf16-era mixed-storage runs (section 4 of the design report): their language model was stored in bf16, so they are not fp32 references, only the existing anchors.

After restoring one, `devtools/eval_tier_a.sh <checkpoint dir> <eval dir> --name <id>-<arm>` evaluates it on tier A ([evaluation-harnesses.md](../evaluation-harnesses.md)).

## Distillation

Each distillation recipe an experiment may ask for, with its configs, its launcher and every input it reads besides the Stage-2 caption data (encoder-recap-clean-v1, read by every row except Stage-1) and `Qwen/Qwen3-0.6B`.
Checkpoints are named by their path under `VLM_CHECKPOINTS`, which keeps Tillicum's layout, and `fetch_azure_assets.py --only <set>` fetches the checkpoints of the last column into it (sizes are of the files fetched).

| Recipe                                                   | Configs                                                                                                                     | Launcher                                                                                                  | Reads                                                                                                                                                                                                                                                                                                                                                                                                                                                              | `--only`                                                 |
| -------------------------------------------------------- | --------------------------------------------------------------------------------------------------------------------------- | --------------------------------------------------------------------------------------------------------- | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------ | -------------------------------------------------------- |
| Stage-1 vision distillation on ImageNet                  | `exp-native-qwen3-siglip2-naflex-*-imagenet-s1`, `exp-native-qwen3-arm-e-*-imagenet-s1`                                     | `stage1_imagenet_*.slurm`, `stage1_layer_target_ablations.slurm`                                          | ImageNet-1k ([above](#imagenet-1k)); the teacher `google/siglip2-so400m-patch16-naflex` and the student's base `Qwen/Qwen3-0.6B` (`Qwen/Qwen3-1.7B` for the 1.7B launcher) from Hugging Face; no caption data                                                                                                                                                                                                                                                      | none                                                     |
| Continued distillation in Stage-2, the current baseline  | `exp-native-qwen3-siglip2-naflex-arm-e-attn-copy-continued-distill-caption-full` and the configs inheriting from it         | `train_precision_control.slurm`                                                                           | the ARM-E checkpoint `campaign-siglip2-naflex-imagenet-10ep-arm-e-attn-copy/checkpoint-12520` (2.47 GB) as the student and its frozen readout; the SigLIP2 teacher from Hugging Face                                                                                                                                                                                                                                                                               | `checkpoint`                                             |
| Visual effect                                            | `exp-native-qwen3-siglip2-naflex-arm-c-copy-visual-effect-distill-caption-full`                                             | `train_caption_distill.slurm visual-effect`                                                               | the student `campaign-siglip2-naflex-imagenet-10ep-arm-c-copy-layerwise-w02-fixed/checkpoint-12520` (2.83 GB); the teacher `caption-qwen3-0.6b-siglip2-so400m-naflex-1m/checkpoint-22667` (2.87 GB), whose vision tower is configured from the SigLIP2 Hugging Face repository                                                                                                                                                                                     | `visual-effect`                                          |
| Visual credit and its control                            | `...-arm-c-copy-visual-credit-ce-caption-full`, `...-arm-c-copy-visual-credit-control-caption-full`                         | `train_caption_distill.slurm visual-credit` or `visual-credit-control`                                    | the same ARM-C student, or the ARM-E checkpoint through `model.vision_distill_transplant.checkpoint=...`; the teacher `caption-qwen3-0.6b-arm-c-encoder-1m/checkpoint-22667` (4.04 GB), whose ARM-C encoder is rebuilt from the manifest of `campaign-siglip2-naflex-imagenet-10ep-arm-c/checkpoint-12520` (2 KB, its weights are in the teacher); the SigLIP2 teacher of continued distillation from Hugging Face. The control reads only the student and SigLIP2 | `visual-credit`, plus `checkpoint` for the ARM-E student |
| Reverse native                                           | `...-arm-c-copy-reverse-native-alternating-caption-full`                                                                    | `train_caption_distill.slurm reverse-native`                                                              | the ARM-C student, which is also its frozen teacher                                                                                                                                                                                                                                                                                                                                                                                                                | `reverse-native`                                         |
| Caption-direct's distill arm                             | `exp-native-direct-caption-full` with `model.visual_distill.enabled=true`                                                   | `train_direct_caption_fp32.slurm distill`                                                                 | no Stage-1 checkpoint; the SigLIP2 teacher from Hugging Face                                                                                                                                                                                                                                                                                                                                                                                                       | none                                                     |
| Final-token KD                                           | `exp-native-conditional-final-token-kd-pilot`                                                                               | `train_final_token_kd.slurm`                                                                              | the start `caption-native-arm-e-single-pass-output-readers-20260831/conditional-image-reader-full/checkpoint-22667` (1.68 GB); the visual-effect teacher                                                                                                                                                                                                                                                                                                           | `final-token-kd`                                         |
| K/V-interface distillation                               | `exp-native-conditional-kv-interface-caption-full`                                                                          | `train_conditional_kv_interface.slurm`                                                                    | the ARM-E student; the teacher `deepstack-interface-20260913/external/full/checkpoint-22667` (3.69 GB), whose encoder is rebuilt from the ARM-E manifest                                                                                                                                                                                                                                                                                                           | `kv-interface`                                           |
| Joint and two-stage read-aware, Q reallocation, E1 to E4 | `exp-joint-read-aware-*`, `exp-read-aware-*`, `exp-q-reallocation-*`, `exp-e1-*` to `exp-e4-*`, `exp-e1234-caption-matched` | `train_joint_read_aware.slurm`, `train_read_aware_q_reallocation.slurm`, `e1234_caption_completion.slurm` | ImageNet-1k for the joint and Q-reallocation stage 1; the SigLIP2 teacher; the E4 cases read the ARM-E checkpoint; each stage 2 reads the stage-1 checkpoint its launcher wrote under the same campaign root. `CASE=e2-full-trunk` reads `campaign-siglip2-naflex-imagenet-10ep-arm-a/checkpoint-12520`, which is not on Azure                                                                                                                                     | `checkpoint` for E4                                      |

The visual-effect, visual-credit and reverse-native recipes hold only with the exact checkpoints their audits used, so `load_model` checks each student and teacher by the sha256 of its `model.safetensors` (`src/vlm/utils/checkpoint_identity.py`) and refuses any other checkpoint, including another step of the same run; a copy fetched from Azure passes wherever it sits.
Encoder-backed teachers trained on Tillicum record their encoder's Tillicum path in `config.json`, and loading reads that path's copy under `VLM_CHECKPOINTS` instead whenever one is there, which is why the ARM-C and ARM-E manifests sit there too.
Smoke a recipe on one GPU before a full run; `smoke` stops after four optimizer steps of the full schedule and saves a checkpoint, and reads the caption data the profile names (the Azure stream with `VLM_RECAP_WDS=yiming/encoder-recap-clean-v1`):

```bash
CAPTION_DISTILL_ROOT=$VLM_RUNS_ROOT/<id> devtools/submit.sh train --gpus=1 --cpus-per-task=8 --mem=160G \
  --time=00:45:00 devtools/train_caption_distill.slurm visual-credit smoke
```

`full` runs on the profile's `train` shape with exactly 4 GPUs, the effective batch the recipes were run with.
A visual-credit smoke holds the student, the encoder-backed teacher and SigLIP2 at once, which does not fit an 18 GB MIG slice, which is why it takes one GPU of the training shape (on Tillicum add `--qos=debug`).

## Hugging Face cache

Runs set `HF_HUB_OFFLINE=1`, so the models must be in `VLM_HF_HOME` before the job starts.
Copy whole `hub/models--<org>--<name>` directories so the `refs/`, `blobs/` and `snapshots/` links survive, or download the revisions below with `hf` on a node with network access (the locked `huggingface_hub` has no working `huggingface-cli`).
Runs load the models by name, which offline resolves through `refs/main`, and a download by commit writes no such ref, so pin it to the commit after downloading:

```bash
source devtools/clusters/$VLM_CLUSTER.sh
for spec in Qwen/Qwen3-0.6B@c1899de289a04d12100db370d81485cdf75e47ca \
  google/siglip2-so400m-patch16-naflex@cc24074f717b612951c2dead130904ab9b65a81e; do
  repo=${spec%@*} sha=${spec#*@} cache=$VLM_HF_HOME/hub/models--${repo//\//--}
  HF_HOME=$VLM_HF_HOME uv run --no-sync hf download "$repo" --revision "$sha" --max-workers 1
  mkdir -p "$cache/refs" && printf %s "$sha" > "$cache/refs/main"
done
```

For the campaign's larger rungs add `Qwen/Qwen3-4B@1cfa9a7208912126459214e8b04321603b3df60c` and `Qwen/Qwen3-8B@b968826d9c46dd6066d109eabc6255188de91218` to that loop; both sit in Tillicum's cache with `refs/main` pinned (2026-10-14).
Their files come through the Xet backend, which opens many parallel range requests unless `HF_XET_FIXED_DOWNLOAD_CONCURRENCY` caps them; Tillicum's downloads used 4.
Without the ref, the first job fails with "We couldn't connect to '<https://huggingface.co>' to load the files".

| Repository                             | Revision                                   | Size    | Needed for                                                                      |
| -------------------------------------- | ------------------------------------------ | ------- | ------------------------------------------------------------------------------- |
| `Qwen/Qwen3-0.6B`                      | `c1899de289a04d12100db370d81485cdf75e47ca` | 1.5 GB  | every current training and evaluation run                                       |
| `google/siglip2-so400m-patch16-naflex` | `cc24074f717b612951c2dead130904ab9b65a81e` | 4.3 GB  | the continued-distillation teacher, Stage-1, and caption-direct's `distill` arm |
| `Qwen/Qwen3-1.7B`                      | `70d244cc86ccca08cf5af4e1e306ecf908b1ad5e` | 3.8 GB  | the 1.7B configs only                                                           |
| `Qwen/Qwen3-4B`                        | `1cfa9a7208912126459214e8b04321603b3df60c` | 8.1 GB  | the campaign's 4B rung                                                          |
| `Qwen/Qwen3-8B`                        | `b968826d9c46dd6066d109eabc6255188de91218` | 16.4 GB | the campaign's 8B rung                                                          |
| `openai/clip-vit-base-patch16`         | `57c21647...` (the cached `refs/main`)     | 575 MB  | the older CLIP-distill configs only                                             |

## Evaluation data

| Item                                                                                                             | Tillicum path                                                                                    | Size                | Used by                                                                                                                                       | Local copy                                                                                                                   |
| ---------------------------------------------------------------------------------------------------------------- | ------------------------------------------------------------------------------------------------ | ------------------- | --------------------------------------------------------------------------------------------------------------------------------------------- | ---------------------------------------------------------------------------------------------------------------------------- |
| CAPEval, a clone of `github.com/liuzhipenggg/CAPEval` at `4097b9c8f246609b426f14791caf9f74e7e44657` (300 images) | `/gpfs/scrubbed/jiawei/benchmarks/CAPEval`                                                       | 238 MB              | `eval_precision_control.slurm` (images and checklist) and `eval_capeval_judge.slurm`, which also imports the `capeval` package from the clone | clone it at that commit into `$VLM_BENCHMARKS/CAPEval`                                                                       |
| COCO-1000 held-out set                                                                                           | `/gpfs/projects/krishna/jiaweigu/small-vlm/artifacts/paper-heldout-20261002-coco-val1000`        | 156 MB              | `eval_precision_control.slurm`                                                                                                                | `fetch_azure_assets.py --only coco1000` into `VLM_COCO1000`, or rebuild it (below)                                           |
| MMVP                                                                                                             | the Hugging Face dataset `lmms-lab-eval/MMVP` in `VLM_HF_HOME`                                   | about 30 MB         | `s2_bench_eval.slurm` and `mmvp_native_fusion_window.slurm`, not in the current evaluation loop                                               | `materialize_mmvp.py <out>`                                                                                                  |
| Read-shock eval set `evalset-recap256` (256 encoder-recap samples)                                               | `/gpfs/scrubbed/jiawei/benchmarks/evalset-recap256` (and the read-shock control's run directory) | 18.6 MB (257 files) | `read_shock_score.slurm` in the read-shock control, and tier A's ReCap-256 image use (`eval_tier_a.slurm`)                                    | `fetch_azure_assets.py --only recap256` (part of its default) into `$VLM_BENCHMARKS/evalset-recap256`, or rebuild it (below) |

COCO-1000 is built by `paper_heldout_eval.py materialize --metadata <parquet> --wds-dir <coco-karpathy-wds>/val --output <dir> --revision metadata-sha256:1cf263128100efa185592296b3caeacf24aa88a5341844b82aba5422d85bf815` from the Karpathy validation metadata (`/gpfs/scrubbed/jiawei/datasets/coco-karpathy-metadata`, 49 MB) and shards (`/gpfs/scrubbed/jiawei/datasets/coco-karpathy-wds/val`, 784 MB).
Both inputs are public Hugging Face datasets: the metadata is `data/validation-00000-of-00001.parquet` of `yerevann/coco-karpathy`, and the shards are `val/` of `undefined443/coco-karpathy-wds`, for example `uv run --no-sync hf download undefined443/coco-karpathy-wds --repo-type dataset --include 'val/*' --local-dir <dir>`.
Check that the parquet's sha256 is `1cf263128100efa185592296b3caeacf24aa88a5341844b82aba5422d85bf815` before materializing.
Fetching the set from Azure is simpler, and its `manifest.json` records the hashes a rebuild must match.

The read-shock eval set is on Azure as `msc://azure/data/yiming/small-vlm/artifacts/evalset-recap256/` (uploaded 2026-10-14 from Tillicum's copy), with a `sha256sums.json` of every file, whose own sha256 `fetch_azure_assets.py` pins and against which it checks each file; `--only recap256` fetches it alone.
Without Azure, rebuild it from a full local copy of encoder-recap-clean-v1 (the shuffle draws from the names of all 705 shards, then reads 64 of them) with `uv run --no-sync python devtools/materialize_caption_eval_set.py --shard-dir $VLM_DATASETS/encoder-recap-clean-v1/shards --output-dir <dir> --num-samples 256 --seed 20261010 --max-shards 64`, and check that its `manifest.json` lists the same `key` and `shard` for every sample as Tillicum's copy, which the captain can send.

### Evaluation sets

The campaign's evaluation suite ([evaluation-harnesses.md](../evaluation-harnesses.md#the-campaign-suite)) reads these too; `devtools/materialize_eval_sets.py` builds each from public, pinned sources on a login node, one download at a time, and checks every count and hash it records.

| Item                                                                                                              | Tillicum path                                                                       | Size                                                                      | Used by                                | Build it                                                               |
| ----------------------------------------------------------------------------------------------------------------- | ----------------------------------------------------------------------------------- | ------------------------------------------------------------------------- | -------------------------------------- | ---------------------------------------------------------------------- |
| POPE statements: lmms-lab/POPE at `4db12766…`, 9,000 questions over 500 COCO val2014 images, as object statements | `/gpfs/scrubbed/jiawei/benchmarks/pope-statements`                                  | 109 MB                                                                    | tier A's likelihood suite              | `materialize_eval_sets.py pope`                                        |
| SugarCrepe at commit `0047054b…`, 7,511 caption pairs over COCO val2017 images                                    | `/gpfs/scrubbed/jiawei/benchmarks/sugarcrepe`                                       | 336 MB (from the 778 MB val2017 zip, kept under `$VLM_SCRATCH/downloads`) | tier A's likelihood suite              | `materialize_eval_sets.py sugarcrepe`                                  |
| ImageNet-100: every tenth of the 1,000 synsets, read from ImageNet-1k in place                                    | `/gpfs/datasets/imagenet`                                                           | none extra                                                                | tier A's zero-shot and centroid probes | nothing; needs `LOC_synset_mapping.txt` next to `LOC_val_solution.csv` |
| POPE, MMVP, MMStar, VMCBench and CV-Bench at their pinned revisions                                               | the Hugging Face datasets in `VLM_HF_HOME` (hub snapshots and the `datasets` cache) | 3.5 GB                                                                    | tier B (`s2_bench_eval.slurm`)         | `materialize_eval_sets.py hf-cache`                                    |

`materialize_eval_sets.py all` does all four; run it from a checkout with the profile loaded (`REPO=$PWD bash -c 'source devtools/cluster_env.sh && uv run --no-sync python devtools/materialize_eval_sets.py all'`).

## Launchers that still hard-code Tillicum

Every launcher an experiment spec names takes its paths from the cluster profile and carries only cluster-neutral `#SBATCH` lines, with the account, partition, QoS, GPU type and log path added by `devtools/submit.sh`; `tests/test_launcher_contracts.py` checks this for each of them.
So do `benchmark_data_loader.slurm`, `caption_direction_validation.slurm`, `caption_fact_attentive.slurm`, `caption_fact_path.slurm`, `caption_same_fact_diagnostic.slurm`, `check_egress.slurm`, `eval_capeval_judge_all.slurm`, `paper_heldout_eval.slurm` and `s2_bench_eval.slurm`.
So do the distillation launchers of [Distillation](#distillation).
The four caption diagnostics still read inputs from the main checkout's untracked `artifacts/` (their `MANIFEST`, `REVIEW` and checkpoints), which exist only on Tillicum.

The other launchers in `devtools/` predate the profile's job shapes and still name Tillicum's account, partitions, log paths or campaign roots under `/gpfs/`.
Before running one elsewhere, convert it the same way: delete its `#SBATCH --account`, `--partition`, `--qos`, `--output` and `--error` lines, turn `--gres=gpu:N` or `--gpus=h200:N` into `--gpus=N`, set `REPO=${REPO:-${SLURM_SUBMIT_DIR:-$PWD}}` and source `devtools/cluster_env.sh` right after it, replace each `/gpfs/` path with the profile variable it stands for, and add it to `PORTABLE` in `tests/test_launcher_contracts.py`.
Keys come from `vlm_load_secrets`, so no launcher needs the main checkout's `.env`.
