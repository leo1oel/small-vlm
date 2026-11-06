---
id: 2026-10-23-stage1-hf-mix
title: "Stage-1 on a streamed image mixture: does a more diverse distilled prior close the teacher-fidelity gap?"
# proposed -> approved -> running -> results -> done, or abandoned (docs/experiment-workflow.md)
status: results
owner: firstmate (svlm-stage1-mix-stream)
# The agent that launches it once approved. The runner:<name> label on the Linear issue wins over this field; empty means tillicum, the captain's own agent (docs/experiment-workflow.md#runners).
runner: seed
question: At Qwen3-0.6B and matched Stage-1 compute, does distilling Stage-1 on a category-balanced streamed mixture (ImageNet, web, scenes, documents and screens) instead of ImageNet alone lower COCO-1000 caption NLL for X-dist and N-dist?
pr: https://github.com/leo1oel/small-vlm/pull/80
# Linear issue (e.g. SMA-12) where the captain discusses and approves; `new --from-linear`, `new --create-linear` or `link` fills it.
linear: SMA-57
# Becomes exp/sma-12-2026-10-23-stage1-hf-mix when linked, so Linear's GitHub integration links the PR.
branch: exp/sma-57-2026-10-23-stage1-hf-mix
# Full SHA the jobs run, recorded at approval. Later commits may only touch experiments/.
commit: ca9812f3ee6eee3ea9064af6a94aa1f26fdf62ce
config: exp-campaign-s1-arm-e-mix (Stage-1); exp-campaign-n-dist and exp-campaign-x-dist (Stage-2; the -mix arms read the mixed Stage-1)
launcher: uv run --no-sync python devtools/campaign.py submit <arm> --size 0.6b --seed 42 [--mode smoke|full]
# The cluster profile the jobs run on (docs/clusters/<name>.md); required once launched.
cluster: merlin
# Absolute path on the runner's cluster, normally $VLM_RUNS_ROOT/<id>.
output_root: $VLM_RUNS_ROOT/2026-10-23-stage1-hf-mix
gpu_budget: 1 Stage-1 job x 4 GPUs x 6-8 h + 4 Stage-2 jobs x 4 GPUs x 2.5-4 h, about 72-80 GPU-h, plus tier-A evaluation (1-2 GPU-h per final checkpoint) and 12 judge passes
# The Slurm jobs (or, off Slurm, launch ids) whose completion finishes the run; move superseded jobs to the Log.
jobs:
  - id: 4c99068ba4b21d4b
    arm: n-dist
    kind: eval-unit
    step: 1000
    state: COMPLETED
  - id: bbde915b2e64be4a
    arm: n-dist
    kind: eval-unit
    step: 10000
    state: COMPLETED
  - id: 02e266cdbf593792
    arm: n-dist
    kind: eval-unit
    step: 2500
    state: COMPLETED
  - id: a3f3d13ebe2df7dc
    arm: n-dist
    kind: eval-unit
    step: 5000
    state: COMPLETED
  - id: 6270eff9a245c904
    arm: n-dist-mix
    kind: eval-unit
    step: 1000
    state: COMPLETED
  - id: 6bb3e2aa5d76fba2
    arm: n-dist-mix
    kind: eval-unit
    step: 10000
    state: COMPLETED
  - id: eacf97c178da61b8
    arm: n-dist-mix
    kind: eval-unit
    step: 2500
    state: COMPLETED
  - id: bdc22e28b0f6b8ec
    arm: n-dist-mix
    kind: eval-unit
    step: 5000
    state: COMPLETED
  - id: a8f4380331556b49
    arm: x-dist
    kind: eval-unit
    step: 1000
    state: COMPLETED
  - id: 20abc436f76a0013
    arm: x-dist
    kind: eval-unit
    step: 10000
    state: COMPLETED
  - id: 0bc4d3b75524ddfd
    arm: x-dist
    kind: eval-unit
    step: 2500
    state: COMPLETED
  - id: a3baec2e093eb209
    arm: x-dist
    kind: eval-unit
    step: 5000
    state: COMPLETED
  - id: 1a1f44ea32596287
    arm: x-dist
    kind: judge
    state: COMPLETED
  - id: 113f3abb7525f69d
    arm: x-dist-mix
    kind: eval-unit
    step: 1000
    state: COMPLETED
  - id: 7df5bf10fe97a05c
    arm: x-dist-mix
    kind: eval-unit
    step: 10000
    state: COMPLETED
  - id: 3981c2aefd6192f1
    arm: x-dist-mix
    kind: eval-unit
    step: 2500
    state: COMPLETED
  - id: a7d69829a8582290
    arm: x-dist-mix
    kind: eval-unit
    step: 5000
    state: COMPLETED
  - id: 9b7f6b890862ae60
    arm: x-dist-mix
    kind: judge
    state: COMPLETED
  - id: b08e90e6ca43d44c
    arm: n-dist
    kind: judge
    state: COMPLETED
  - id: b882e46901ec1ee7
    arm: n-dist-mix
    kind: judge
    state: COMPLETED
  - id: b02585c0fc56f2a4
    arm: checkpoint-return-s0
    kind: checkpoint-return
    state: COMPLETED
  - id: 5e15bebead904577
    arm: checkpoint-return-s1
    kind: checkpoint-return
    state: COMPLETED
result: At matched compute, the mixed prior does not improve tower NLL (-0.00011 [-0.01110, +0.01089]) and worsens native NLL (+0.03572 [+0.02164, +0.04988]); retain ImageNet.
# The TL;DR `sync` keeps at the top of the Linear issue, in plain words a researcher reads in 15 seconds: numbers with their interval, no job ids or internal arm names (docs/experiment-workflow.md#the-tldr).
# question defaults to the question above; fill answer and meaning with the results; needs_decision names the decision the captain must make (sync labels the issue needs-decision while it is set) and is emptied once decided.
# progress and eta extend the Status line while it runs (sync counts Slurm jobs itself); setup is the key configuration at a glance, one row per setting.
tldr:
  question: Does a Stage-1 distilled on more diverse images, at the same compute, give a better visual prior than the ImageNet-only one?
  answer: At matched compute, the mixed prior does not improve tower NLL (-0.00011 [-0.01110, +0.01089]) and worsens native NLL (+0.03572 [+0.02164, +0.04988]); retain ImageNet.
  meaning: The original decision rule selects ImageNet at this budget. The owner accepted this conclusion; no further runs on this PR.
  needs_decision: ''
  progress: 5/5 training runs, 4/4 final Tier-A score units, 16/16 milestone units and 4/4 three-pass judges passed. Final statistics and figures are collected. All 5 original W&B runs are synced and API-verified. All 30/30 required checkpoints (94,161,165,479 bytes) are returned to Azure with complete byte/SHA verification and no optimizer. The owner accepted the conclusions; firstmate merge is pending.
  eta: Complete; firstmate merge pending.
  setup:
    Arms: a mixed-data Stage-1, then N-dist and X-dist from it and from the existing ImageNet Stage-1 (four caption runs)
    Model: Qwen3-0.6B; Stage-1 trains the visual Q/K/V/O and the patch stem, the caption runs train everything
    Data: 'Stage-1: 25% ImageNet, 25% CC12M web images, 25% Places365 scenes, 12.5% Docmatix PDF pages, 12.5% WebSight screenshots, streamed from Hugging Face, with every Stage-2 and evaluation image removed; captions: encoder-recap as in E1.1'
    Steps x batch: Stage-1 12,520 x 1,024 images, as the ImageNet Stage-1; caption runs 22,667 x 64k tokens
    LR schedule: Stage-1 3e-4 / 1e-3 cosine with 376 warmup steps; caption runs 2e-5 cosine with 680
    Precision: fp32 masters with bf16 autocast; the Stage-1 teacher under bf16 autocast, like the ImageNet prior's
    Seeds: 42, one seed per run; results are reported as they are
    Compute: seed's cluster, 4-GPU slices, about 72-80 GPU-h plus evaluation
# Checkpoints the runner uploads to Azure for later analysis (devtools/checkpoint_return.py): always the final one of every run, plus these steps; optimizer: true adds optimizer and resume state.
return_checkpoints: {steps: [1000, 2500, 5000, 10000], optimizer: false}
# W&B (project small-vlm, group = id; runs are named <id>/<arm>): `experiments.py wandb <id>` and `sync` fill runs with each arm's run URL; report is an optional W&B report URL.
wandb:
  runs:
    n-dist-mix-s42: https://wandb.ai/leonardo666-tsinghua-university/small-vlm/runs/9nxd4gi3
    n-dist-s42: https://wandb.ai/leonardo666-tsinghua-university/small-vlm/runs/ykuj3n37
    s1-arm-e-mix-s42: https://wandb.ai/leonardo666-tsinghua-university/small-vlm/runs/4ut6jbre
    x-dist-mix-s42: https://wandb.ai/leonardo666-tsinghua-university/small-vlm/runs/yw4rqcwj
    x-dist-s42: https://wandb.ai/leonardo666-tsinghua-university/small-vlm/runs/gpq613c4
  report:
---

# Stage-1 on a streamed image mixture: does a more diverse distilled prior close the teacher-fidelity gap?

## Question and hypothesis

E1.1 (SMA-10) found that X-dist beats native N-dist by about 0.29 nats per token of COCO-1000 caption NLL at 0.6B, and that its gain needs the distilled prior (X-none, the same structure without Stage-1, is no better).
The same factorial put the teacher-fidelity term, X-sig minus X-dist, at -0.10 at 0.6B (-0.12 at 1.7B): the ImageNet-distilled prior still falls short of the SigLIP2 tower it imitates.
That prior saw only ImageNet-1k (10 epochs, 12.8M image views), while SigLIP2 was trained on web-scale images.

Hypothesis: distilling the same student on a more diverse mixture at the same compute (object-centric, web, scene and text-rich images) gives a prior closer to SigLIP2 on caption data, so X-dist-mix beats X-dist and the teacher-fidelity gap shrinks; N-dist, which reads the same prior inside the backbone, should improve with it.
A null result says image diversity is not what limits the distilled prior at this compute, which points the next Stage-1 lever at the objective or the compute rather than the data.

Fairness, as the owner set it: every Stage-2 run compared here trains on one cluster with one code commit and one seed, and the new Stage-1 sees neither a Stage-2 training image nor an evaluation image.

## Design

### Stage-1: only the image source differs

| Setting               | ImageNet prior (reused)                                                                                                                        | Mixed prior (new, `s1-arm-e-mix`)                                                                                                                                                                                                                                   |
| --------------------- | ---------------------------------------------------------------------------------------------------------------------------------------------- | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| Checkpoint            | `campaign-siglip2-naflex-imagenet-10ep-arm-e-attn-copy/checkpoint-12520` (`fetch_azure_assets.py --only checkpoint`)                           | `<output_root>/s1-arm-e-mix/0.6b/s42/cosine/checkpoint-12520`                                                                                                                                                                                                       |
| Student and objective | ARM-E attention copy on Qwen3-0.6B (28 layers), final-only 0.9 token cosine + 0.1 SmoothL1 toward SigLIP2 so400m NaFlex, bf16-autocast teacher | identical (`exp-campaign-s1-arm-e-mix` inherits the reused run's config `exp-native-qwen3-siglip2-naflex-arm-e-attn-copy-imagenet-s1`)                                                                                                                              |
| Steps, batch, views   | 12,520 steps x 1,024 images = 12.82M image views; 4 GPUs x 128 x GA 2                                                                          | identical                                                                                                                                                                                                                                                           |
| Optimizer             | AdamW, LR 3e-4 (visual experts) / 1e-3 (stem and head), 376 warmup steps, cosine, seed 42                                                      | identical                                                                                                                                                                                                                                                           |
| Images                | ImageNet-1k train, 10 epochs                                                                                                                   | equal shares of four categories per microbatch: ImageNet-1k 25%, CC12M (web) 25%, Places365 (scenes) 25%, text-rich 25% split into Docmatix PDF pages 12.5% and WebSight screenshots 12.5%                                                                          |
| Exclusion             | none needed (ImageNet train shares no image with Stage-2 data or the evaluation sets in E1.1's audit)                                          | a streamed image is dropped when both of its difference hashes (horizontal and vertical luminance gradients) are within 2 bits of those of an encoder-recap-clean-v1 image (all 7,046,382) or an evaluation image (COCO-1000, ReCap-256, CAPEval, POPE, SugarCrepe) |
| Cluster and code      | Tillicum, September 2026 code                                                                                                                  | the runner's cluster, this PR's commit                                                                                                                                                                                                                              |

The mixed prior's 12.82M views are 3.21M ImageNet (2.5 epochs), 3.21M CC12M (0.29 of its 10.97M images), 3.21M Places365 (1.8 of its 1.80M), 1.60M Docmatix pages (up to the first 4 pages of each PDF) and 1.60M WebSight screenshots (0.83 of its 1.92M), exactly, per the run's `dataset_mixture` contract.

### Sources (verified on the Hugging Face Hub on 2026-10-23)

| Source    | Repository @ revision                                      | Size                                                                   | License                                                            | Category             |
| --------- | ---------------------------------------------------------- | ---------------------------------------------------------------------- | ------------------------------------------------------------------ | -------------------- |
| ImageNet  | local `VLM_IMAGENET` (or `ILSVRC/imagenet-1k` @ `49e2ee2`) | 1,281,167 images                                                       | ImageNet terms (research, non-commercial; gated on the Hub)        | object-centric       |
| CC12M     | `pixparse/cc12m-wds` @ `796118f`                           | 10,968,539 images, 2,176 tar shards, 1.2 TB                            | CC12M terms (Google; use with attribution)                         | web                  |
| Places365 | `ljnlonoljpiljm/places365-256px` @ `2bcb495`               | 1,803,460 images at 256 px, 39 parquet files, 24.7 GB                  | Places365 terms (research, non-commercial); the repack states none | scenes               |
| Docmatix  | `HuggingFaceM4/Docmatix` (images) @ `0725b65`              | 1,273,215 PDFs, about 2.4M rendered pages, 1,106 parquet files, 549 GB | MIT (pages of PDFA, Common Crawl PDFs)                             | text-rich: documents |
| WebSight  | `HuggingFaceM4/WebSight` v0.2 @ `b11f817`                  | 1,922,671 screenshots, 738 parquet files, 286 GB                       | CC-BY-4.0                                                          | text-rich: screens   |

All decoded in Tillicum probes (jobs 384753, 384765); ImageNet from the Hub needs a token that accepted its terms.
Sources considered and not used: IDL (`pixparse/idl-wds`) works but is 1-bit scans of tobacco-litigation documents at about 360 KB on the wire per page used; PDFA (`pixparse/pdfa-eng-wds`) ships only PDFs, which would need a renderer; ChartQA is 28k images under GPL-3.0; DataComp and Recap-DataComp ship URLs, not images; SA-1B repacks are 1.6 TB of 1,500-px images.

### Arms

| Arm               | Visual prior   | Interface                                 | Launcher arm   | GPU-h |
| ----------------- | -------------- | ----------------------------------------- | -------------- | ----- |
| Stage-1 mixed     | -              | Stage-1 distillation                      | `s1-arm-e-mix` | 24    |
| N-dist (ImageNet) | ImageNet prior | native ARM-E transplant, CE only          | `n-dist`       | 12    |
| X-dist (ImageNet) | ImageNet prior | external ARM-E tower (the LM's FFN) + MLP | `x-dist`       | 12    |
| N-dist (mixed)    | mixed prior    | native ARM-E transplant, CE only          | `n-dist-mix`   | 12    |
| X-dist (mixed)    | mixed prior    | external ARM-E tower (the LM's FFN) + MLP | `x-dist-mix`   | 12    |

The four Stage-2 runs are E1.1's N-dist and X-dist recipe unchanged (Qwen3-0.6B fully trainable, 22,667 steps x 64k tokens on encoder-recap-clean-v1, LR 2e-5, fp32 masters, bf16 autocast, seed 42, 4-GPU slice) and differ only in the Stage-1 checkpoint they read; `n-dist-mix` and `x-dist-mix` read the mixed Stage-1 of the same campaign root and seed by default.
The ImageNet-prior pair is rerun rather than reused so that all four Stage-2 runs share the cluster, the commit and the batch.
X-sig is not rerun: the change in the teacher-fidelity term, (X-sig - X-dist-mix) - (X-sig - X-dist), is X-dist - X-dist-mix, which this batch measures directly; E1.1's X-sig only scales it into a fraction of the gap closed.

### Evaluation and decision rule

| Setting               | Value                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                          |
| --------------------- | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------ |
| Checkpoints evaluated | the final checkpoint of each Stage-2 run with the full tier-A suite (`devtools/eval_tier_a.sh`); milestones 1k, 2.5k, 5k and 10k with `--milestone`                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                            |
| Readouts              | (1) teacher-fidelity change X-dist(mixed) - X-dist(ImageNet) on COCO-1000 caption-token NLL, and the fraction of E1.1's X-sig - X-dist gap it closes; (2) interface term X-dist - N-dist under each prior and its change; (3) N-dist(mixed) - N-dist(ImageNet) on COCO-1000 NLL, CAPEval C / P / yes-rate and ReCap-256 image use; (4) the SMA-55 ImageNet-100 centroid probe per layer (tower layers T00-T28 for X-dist, LM layers for N-dist)                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                |
| Primary metric        | COCO-1000 caption-token NLL (no EOS), as in E1.1                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                               |
| Decision rule         | One seed per run; each difference is reported as measured, with its paired image-bootstrap interval and E1.1's largest within-arm seed spread (0.0059 nats) beside it for scale. What each outcome changes next: (a) X-dist(mixed) and N-dist(mixed) both lower COCO-1000 NLL: the mixture becomes the Stage-1 data of the campaign, and the next Stage-1 work is its scale and composition (more steps, the 1.7B prior, a mix set by the data rather than by hand); (b) X-dist(mixed) improves but N-dist(mixed) does not: the better prior reaches the tower but not the native reader, which puts the interface (reading) work ahead of further Stage-1 data; (c) N-dist(mixed) improves but X-dist(mixed) does not: the gain is in what the transplant gives the backbone rather than in teacher fidelity, and the teacher-fidelity gap needs another lever; (d) neither improves: image diversity is not what limits the distilled prior at this compute, ImageNet stays the Stage-1 data, and the next Stage-1 lever is the objective or the compute. The fraction of E1.1's teacher-fidelity gap closed, (X-dist - X-dist(mixed)) / 0.0999, is reported with its interval. The centroid probe is in-distribution for the ImageNet prior, which saw 4x more ImageNet; a drop there reads as retention, not as the answer |
| Statistics            | paired image-level bootstrap (10,000 draws) for every difference, two-level for CAPEval (images, then one of three judge passes); single-seed results, stated as they are                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                      |

### Cost and placement

| Setting | Value                                                                                                                                                                                                                                                                  |
| ------- | ---------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| GPU-h   | about 72-80: Stage-1 about 24-31 (4 GPUs x 6-8 h; the stream costs up to 30% more step time at 8 CPUs per GPU, below), then four Stage-2 runs of about 12 (4 GPUs x 2.5-4 h, in parallel); plus tier-A evaluation (1-2 GPU-h per final checkpoint) and 12 judge passes |
| Wall    | 6-8 h of Stage-1, then 3-4 h for the four Stage-2 runs in parallel                                                                                                                                                                                                     |
| Where   | the external cluster, runner `seed`, the 4-GPU slices of the E1.1 0.6B factorial                                                                                                                                                                                       |

### Streaming throughput, measured on Tillicum

One rank of the 4-GPU slice on 8 CPUs of a training node (1 GbE), no GPU, `devtools/benchmark_stage1_stream.slurm` (job 384861): the mix sustains 423 images/s per rank, 2.7 times the 157 per rank the ImageNet Stage-1 consumed (1.63 s per step of 1,024 images on four H200s), at 36 MB/s of network per rank (about 54 MB/s per node at the training rate); a resume from saved state reaches its first microbatch in 53 s; no Hub throttling, no undecodable image in 365k.
In training on one H200 with 8 CPUs, the mix takes 9.2 s per 1,024-image step against 7.2 s for the ImageNet-only config with the same code; 0.9 s of it is waiting for images (the loader's own log) and the rest is the training process sharing the CPUs with busier decoding workers.
So Stage-1 stays mostly GPU-bound but runs up to 30% longer at 8 CPUs per GPU; seed's H100s consume fewer images per second than H200s, which leaves the stream more headroom.
The fallback when seed's benchmark says `loader-bound`: stage the two expensive text-rich sources (WebSight's 2560x1440 PNGs and Docmatix pages decode at 37-45 ms each) once into local copies under `local_dir`, or give the job more CPUs per GPU; when the Hub is slow or unreachable, stage the files the run reads (`hf download --revision <sha>` into `local_dir`).

### Open settings for review

- **Hugging Face egress from seed's compute nodes is not established**: seed's profile verified Azure Blob, Azure OpenAI and W&B from compute nodes, and the Hub only from the submission host. The smoke below checks it. Without it, stage the files the run reads (about 350 GB of CC12M, 25 GB of Places365, about 280 GB of Docmatix and 240 GB of WebSight at the planned fractions, less if only the first files are staged) with `hf download --repo-type dataset --revision <sha>` and point each source's `local_dir` at the copy; the loader reads local files after checking their sizes against the Hub and streams the rest.
- **ImageNet on seed**: the source reads the full ImageNet-1k train split from `VLM_IMAGENET` (1,281,167 images, checked at startup); if seed only has the ImageNet-100 subset, stream it from the Hub instead (override in the config's header comment; needs a token that accepted its terms).
- **Exclusion file**: the run refuses any file but the pinned sha256. Either firstmate copies Tillicum's `stage1-exclusion-dhash-hv-v2/hashes.npy` to seed (via Azure), or seed rebuilds it from its encoder-recap copy with `devtools/build_stage1_exclusion_hashes.py` (7.4 min on 32 CPUs at Tillicum) and checks that the sha256 matches.
- **Stage-1 cluster and code differ between the priors**: the ImageNet prior was trained on Tillicum with September code, the mixed one trains on seed with this commit; only the Stage-2 half of the comparison is same-cluster, same-code. Rerunning the ImageNet Stage-1 on seed (`s1-arm-e` with the bf16-autocast teacher, about +24 GPU-h) would remove that confound.
- **Places365 terms**: the repack states no license; Places365's own terms are research and non-commercial, like ImageNet's.

### Code status

| Piece                                                                    | Status                                         |
| ------------------------------------------------------------------------ | ---------------------------------------------- |
| `hf_stream_mix` loader, exclusion hashes, `s1-arm-e-mix` and `-mix` arms | <https://github.com/leo1oel/small-vlm/pull/79> |

## Run

Environment: seed's cluster profile (`docs/clusters/merlin.md`), the `uv.lock` venv; a Hugging Face token in `HF_TOKEN` gets higher Hub rate limits.

```bash
ROOT=$VLM_RUNS_ROOT/2026-10-23-stage1-hf-mix; export VLM_LOG_DIR=$ROOT/logs VLM_EXPERIMENT=2026-10-23-stage1-hf-mix
# Stage-1 on the mixture (4 GPUs, about 6 h)
S1=$(VLM_ARM=s1-arm-e-mix-s42 uv run --no-sync python devtools/campaign.py submit s1-arm-e-mix --size 0.6b --seed 42 --sbatch=--parsable)
# the four Stage-2 runs; the -mix arms read $ROOT/s1-arm-e-mix/0.6b/s42/cosine/checkpoint-12520 by default
for ARM in n-dist x-dist n-dist-mix x-dist-mix; do
  AFTER=; case $ARM in *-mix) AFTER=--sbatch=--dependency=afterok:$S1 ;; esac
  TRAIN=$(VLM_ARM=$ARM-s42 uv run --no-sync python devtools/campaign.py submit $ARM --size 0.6b --seed 42 --sbatch=--parsable $AFTER)
  devtools/eval_tier_a.sh $ROOT/$ARM/0.6b/s42/cosine/checkpoint-22667 $ROOT/eval/$ARM-s42 --name 2026-10-23-stage1-hf-mix-$ARM-s42 --after $TRAIN
  for STEP in 1000 2500 5000 10000; do devtools/eval_tier_a.sh $ROOT/$ARM/0.6b/s42/cosine/checkpoint-$STEP $ROOT/eval/$ARM-s42-$STEP --milestone --after $TRAIN; done
done
```

Smoke check before approval (one node, short):

```bash
# 1. the stream on a compute node without a GPU: Hub reachable, every source decodes, the mix keeps up
devtools/submit.sh train --gpus=0 --cpus-per-task=8 --mem=48G --time=00:55:00 devtools/benchmark_stage1_stream.slurm
#    passes when mix-results.json says "gpu-bound" or better and every source reports images and few failures
# 2. four optimizer steps of the full horizon (one GPU is enough)
uv run --no-sync python devtools/campaign.py submit s1-arm-e-mix --size 0.6b --seed 42 --mode smoke --gpus 1
#    passes when checkpoint-4 holds hf_stream_state_rank<r>.json for every rank (micro_batches 4 x GA)
#    and vision_distill_config.json records dataset_mixture and the pinned exclusion sha256
```

Smoke check before approval: not run yet; the runner records its job ids here.

## Expected outputs

- Checkpoints: `<output_root>/s1-arm-e-mix/0.6b/s42/cosine/checkpoint-{1252,...,12520}` (each with `hf_stream_state_rank<r>.json`) and `<output_root>/<arm>/0.6b/s42/cosine/checkpoint-{1000,2500,5000,10000,22667}` for the four Stage-2 arms; the final ones and the milestones go back to Azure with `checkpoint_return.py`.
- Logs: `<output_root>/logs/<job name>-<job id>.out`; W&B runs `<id>/<arm>-s42`. The Stage-1 manifest records the per-source image totals and the stream state records the per-source excluded and undecodable counts.
- Evaluation: `<output_root>/eval/<arm>-s42/` (tier A) and `.../judge/pass-{1,2,3}/`, collected into `results/<arm>-s42/` with `experiments.py collect`.

## Evaluation plan

The metrics, checkpoints, primary metric and decision rule are in the Design section's evaluation table, fixed before launch.

## Results

The category-balanced mixed Stage-1 does not improve the tower at the final checkpoint: X-mix minus X is -0.00011 nats/token (95% paired CI [-0.01110, +0.01089]). It worsens the native arm by +0.03572 [+0.02164, +0.04988]. At this budget the approved rule selects retaining ImageNet; image diversity is not supported as the limiting lever in these matched runs.

The final analysis, all milestone curves, three-pass CAPEval intervals, centroid retention and measured training costs are in [the final report](final-report-20261030.md), with [machine-readable statistics](final-analysis-20261030.json.gz) and [collected outputs](results/). One training seed (42); paired image intervals do not capture training-seed uncertainty. The original fixed final checkpoint remains the primary comparison.

Training, evaluation and delivery are complete. All 5 original W&B runs are synced and API-verified. All **30/30 checkpoints (94,161,165,479 bytes)** are returned to Azure, with complete byte/SHA verification and no optimizer state; [delivery proof and per-run records](setup/evidence/delivery-verified-20261031/summary.json). The [owner decision recorded by firstmate](https://github.com/leo1oel/small-vlm/pull/80#issuecomment-6529805332) accepts the final-report conclusions and requests no further runs. Firstmate will land the results on main; originals remain preserved until receipt is confirmed.

## Log

- 2026-10-23: proposed by firstmate (svlm-stage1-mix-stream) from the owner's request to distill Stage-1 on more data streamed from Hugging Face and compare it fairly on seed; the code lands in <https://github.com/leo1oel/small-vlm/pull/79>, and the stream was measured on Tillicum (jobs 384861, 384869 and 384890) and a one-GPU smoke saved and resumed it (jobs 384860 and 384864).

- 2026-10-24: the owner wants no defensive extra seeds: the rule adding seed 43 is removed, single-seed results are reported as they are, and the decision rule now says what each outcome changes next.

- 2026-10-24 (seed, 09:17 UTC): CPU-only exclusion-hash preparation submitted (`e3c82f86a233d9c4`), queued at 09:17 UTC. The existing runner token gets HTTP 403 / GatedRepo for the pinned ImageNet training shard; formal work remains held pending authorized access, the compute-node stream benchmark and smoke. Rebuilding must match the spec's original exclusion SHA exactly; no new training or changed data is allowed. Approved code remains pinned in `commit:`. [Launch package and evidence](setup/merlin-a01/README.md).

- 2026-10-24 (seed, 20:47 SGT): CPU preparation `e3c82f86a233d9c4` failed at 20:35 SGT in `cache-recap-inputs` with `TimeoutError`, before exclusion hashing. Last transfer counter was 408,949,553,152 / 575,135,408,302 bytes, not completed SHA validation. Its polling and controller are retired. Targeted CPU-only recovery `cf263137d9b906dc` was submitted once with an eight-hour ReCap cache budget and twelve-hour outer budget, retaining 32 CPUs, original input identities, eight readers, full SHA checks, strict cache reuse and the approved scientific code. Fourteen CPU checks passed before submission. Partials remain untouched; no cross-worker resume is claimed. ImageNet gated access remains unresolved; no GPU smoke or formal training was submitted. [Original failure](setup/evidence/prepare-exclusion-a01-timeout/README.md) · [Recovery package and verified submission](setup/merlin-a02-cpu/README.md).

- 2026-10-24 (seed, 22:16 SGT): The owner and [firstmate](https://github.com/leo1oel/small-vlm/pull/80#issuecomment-6385161424) confirmed gated ImageNet access through the runner 1Password HF_TOKEN reference. Cleared the ImageNet item from `tldr.needs_decision`. Prepared and CPU-tested a job-start environment wrapper using the approved secret loader; no real token was read for this update. The active CPU exclusion preparation remains unchanged. Its successful completion and exact exclusion SHA are required before the compute-node stream benchmark, followed by the prescribed Stage-1 smoke and approved runs. [Authentication integration and launch plan](setup/hf-auth-a01/README.md).

### 2026-10-25 — exclusion preparation passed; compute-node benchmark submitted

CPU recovery `cf263137d9b906dc` completed at 2026-10-24 16:38:57 UTC with exit 0. The canonical exclusion file has 7,004,909 hashes, zero undecodable failures, 112,078,672 bytes and the exact approved SHA `7a6b794df55024c6f5ca7ef27290a4c84e10cf129715d49c30b1747e448c9738`. [Completion](setup/merlin-a03-stream/evidence/preparation-completion.json), [exclusion verification](setup/merlin-a03-stream/evidence/preparation-exclusion-verification.json) and [manifest](setup/merlin-a03-stream/evidence/exclusion-manifest.json) are retained. This completed job is removed from active polling.

The fresh [CPU benchmark package](setup/merlin-a03-stream/README.md) was [submitted once](setup/merlin-a03-stream/evidence/submission.json) at 13:11:22 UTC on 2026-10-25 as `ea3c0ef98ee59446` (trial `303959971`), with 0 GPUs / 8 CPUs / 48,000 MiB. [Initial native observation](setup/merlin-a03-stream/evidence/initial-observation.json) at 13:12 UTC is queued, with no worker start. Control: `setup/2026-10-23-stage1-hf-mix/a03-stream/jobs/stream-benchmark-a03`. The clean scientific checkout remains `ca9812f3ee6eee3ea9064af6a94aa1f26fdf62ce`. It runs the original `benchmark_stage1_stream.slurm sources mix`, 120 seconds per source and 900 seconds for the mixture plus resume, rank 0/world 4/batch 128/157 images per second per rank threshold, using the previously composed pinned ImageNet Hub fallback. Runtime and HF/dataset caches are worker-local; both exclusion files get full SHA verification locally. HF_TOKEN is resolved afresh from the runner's 1Password reference at job start, in memory only.

Twenty-one CPU fixtures passed locally and on the submission host across copy integrity/cache reuse, auth secrecy and one-shot submission. The remote auth fixture needed only its repository locator bound to the approved checkout in memory; no deployed source changed and no real secret or scheduler call occurred in tests. [Local validation](setup/merlin-a03-stream/local-validation.json), [remote validation](setup/merlin-a03-stream/evidence/remote-validation.json) and [deployment readback](setup/merlin-a03-stream/evidence/deployment.json) are retained. The new submit invocation is consumed.

No compute-node Hub throughput result, Stage-1 smoke or formal training result exists yet. A measured gpu-bound verdict or better permits the prescribed smoke; otherwise the approved local prefetch/cache path is required. The successful shared ReCap preparation recorded on SMA-58 is retained for SMA-57 Stage-2; it does not replace any Stage-1 mixture source. No automation was created.

### 2026-10-25 — compute-node throughput passed; Stage-1 smoke submitted

Benchmark `ea3c0ef98ee59446` completed at 13:54:05 UTC. It measured **220.6 images/s/rank**, 1.41 times the 157 threshold, with a `gpu-bound` verdict. All five pinned sources decoded images and reported zero failures; mixture stream resume reached its first microbatch in 53.6 s. HF authentication was freshly resolved through 1Password at job start; these successful compute-node reads now establish actual Hub access for this run. [Gate and per-source/mix evidence](setup/merlin-a04-s1/evidence/benchmark/benchmark-gate.json). The terminal benchmark is removed from active polling.

Submitted prescribed Stage-1 smoke `6c53957c9d1a436c`, trial `303960706`, once at 14:07:08 UTC: 1 H100 / 8 CPUs / 128,000 MiB, original four optimizer steps with full 12,520-step horizon, batch 128 x accumulation 8 x world 1 = 1,024 images. It runs the approved code `ca9812f3ee6eee3ea9064af6a94aa1f26fdf62ce`, original schedule, seed 42, exact mixture/exclusion SHA and the same validated pinned ImageNet Hub fallback. Only original Qwen/SigLIP2 model inputs (21 files, 6.10 GB) and the exclusion artifacts copy to worker-local verified caches; no ReCap corpus copy. Runtime and Hub dataset caches remain local. [Launch package and tests](setup/merlin-a04-s1/README.md), [submission](setup/merlin-a04-s1/evidence/submission.json), [initial queued observation](setup/merlin-a04-s1/evidence/initial-observation.json). Control `setup/2026-10-23-stage1-hf-mix/a04-s1/jobs/s1-smoke-a04`, output `runs/2026-10-23-stage1-hf-mix-smoke-a04/s1-arm-e-mix/0.6b/s42/cosine-smoke`. The invocation is consumed; no controller replay.

The owner explicitly instructed proceeding to formal GPU allocation after smoke without another prompt. Successful exit, checkpoint-4 completeness, finite loss/gradients, every rank's stream state at 4 x GA microbatches, full training horizon and exact mixture/exclusion contract are required. Formal Stage-1 remains 4 GPUs / global 1,024 images / 12,520 steps, followed by the approved Stage-2 runs. No scientific acceptance or formal training result is claimed.

### 2026-10-25 — Stage-1 smoke passed; formal training submitted

Smoke `6c53957c9d1a436c` completed at 14:37:21 UTC with exit 0. Independent validation of transferred, full-SHA-verified checkpoint metadata confirmed four finite loss/gradient rows (loss 1.13365 to 1.12285), checkpoint-4, world 1 with 32 microbatches (4 x GA8), full 12,520-step horizon and global 1,024 images. All five source repositories/revisions, exact mixture and exclusion SHA/count/radius, original teacher objective and input geometry match the approved plan. The worker-local model and exclusion caches passed full SHA checks; fresh 1Password authentication stayed in memory. [Smoke evidence and independent validation](setup/merlin-a05-s1-formal/evidence/smoke/independent-validation.json). The terminal smoke is removed from active polling.

Submitted exactly once, at unchanged scientific code `ca9812f3ee6eee3ea9064af6a94aa1f26fdf62ce`:

| Run                      | Native job       | Trial     | Submission (UTC) | Slice / horizon                           |
| ------------------------ | ---------------- | --------- | ---------------- | ----------------------------------------- |
| Mixed Stage-1            | a2404d60cdff73ec | 303961262 | 14:40:18         | 4 H100, 12,520 steps, global 1,024 images |
| N-dist ImageNet baseline | bb7e549f6d3b828d | 303961265 | 14:40:32         | 4 H100, 22,667 steps, 64k tokens          |
| X-dist ImageNet baseline | 31ff7ab356692817 | 303961272 | 14:40:46         | 4 H100, 22,667 steps, 64k tokens          |

All three are initially queued. Every run retains seed42, original LR/schedule, fp32 masters and bf16 compute; 16-hour outer budgets include bounded preparation and up to 12 hours training. The original baseline pair has no dependency on new mixed weights in the approved run commands. The mixed-prior caption pair remains unsubmitted until formal Stage-1 succeeds and checkpoint-12520 identity is verified. No additional ImageNet Stage-1 is run.

[Stage-1 package, exact gates and submission](setup/merlin-a05-s1-formal/README.md) · [Stage-2 baseline package, shared-cache reuse and submissions](setup/merlin-a06-stage2/README.md). Twelve Stage-1 and thirteen Stage-2 CPU fixtures passed locally and on the submission host; fresh live receipt gates passed before any scheduler invocation. Pure approved-launcher plans confirmed all four caption arms' world4/GA2/8000-token/22667-step contract and correct prior paths. The SHA-verified SMA-58 shared publication retains its original producer provenance; PR80 GPU workers verify the immutable copy and do not copy the corpus.

All three submit invocations are consumed. Failed or unknown outcomes must be reconciled before further action. Training results, evaluations, checkpoint return and scientific acceptance are pending. No automation or recurring monitor was created.

### 2026-10-26 — Stage-1 and baselines completed; mixed-prior pair submitted

All three preceding formal jobs completed with child/wrapper exit 0 at approved `ca9812f3ee6eee3ea9064af6a94aa1f26fdf62ce`:

| Run                      | Native job       | Completion (UTC)    | Final step |
| ------------------------ | ---------------- | ------------------- | ---------- |
| Mixed Stage-1            | a2404d60cdff73ec | 2026-10-25 22:24:21 | 12,520     |
| N-dist ImageNet baseline | bb7e549f6d3b828d | 2026-10-25 18:29:53 | 22,667     |
| X-dist ImageNet baseline | 31ff7ab356692817 | 2026-10-25 19:29:12 | 22,667     |

[Public completions and independent validation](setup/evidence/formal-completions-20261026/index.json) confirm world 4 and finite complete loss/gradient histories. Stage-1 additionally reproduces the approved schedule, mixture and exclusion contract, with 25,040 microbatches on each of four ranks. Its 2,474,436,008-byte `model.safetensors` has full SHA256 `1160f9bfeb910949351c6624fa442dbb80152f2189b5f5c69ec25b95a3d9b55a`; its manifest and checkpoint marker are also pinned. [Final prior identity](setup/merlin-a06-stage2/evidence/stage1-final-prior-20261026.json). No scientific acceptance is implied.

The original follow-on pair was submitted exactly once after these gates passed:

| Run                | Native job       | Submission (UTC)    |
| ------------------ | ---------------- | ------------------- |
| N-dist mixed prior | ee57ad6f4a7f6147 | 2026-10-26 04:14:29 |
| X-dist mixed prior | 86d3e868c5302ceb | 2026-10-26 04:14:49 |

Each retains the original four-H100 slice, seed42, 22,667 steps, 4 x GA2 x 8,000 tokens, LR/schedule and fp32-master/bf16 precision. Only fresh config/manifest files were added to the frozen a06 adapter; no deployed worker source was edited. Both configs bind the exact successful Stage-1 completion/verification SHA and complete prior weights/manifest identity. The original shared corpus is reused directly. [N-dist-mix submission](setup/merlin-a06-stage2/evidence/train-n-dist-mix-a06-submission.json) · [X-dist-mix submission](setup/merlin-a06-stage2/evidence/train-x-dist-mix-a06-submission.json). Both submit invocations are consumed.

The three completed native jobs are retired from polling and moved to the Log. Only the new pair remains active. No timer, extra arm, extra seed or ImageNet-only Stage-1 was added. Formal evaluation, checkpoint return and scientific comparison remain pending.

### 2026-10-27: all training complete; prescribed evaluation submitted

The mixed-prior native and tower runs completed at 2026-10-26 07:56:12 and 09:07:14 UTC respectively. Both reached 22,667 steps/world 4 with child and wrapper exit 0, finite complete recorded loss/gradient histories, and all required checkpoint markers. This completes all five formal training runs including Stage-1. [Fresh checkpoint and public receipt verification](setup/evidence/formal-completions-20261027/index.json).

All completed training jobs are retired from native polling. The owner already authorized continuing through evaluation without another prompt; firstmate reiterated that instruction on October 26. The original scientific commit, eight arm-specific training outcomes across the two PRs, seeds and evaluation contracts are unchanged.

| Arm        | Evaluation job     | Submitted UTC                    | GPU    |
| ---------- | ------------------ | -------------------------------- | ------ |
| n-dist     | `a940c39012312362` | 2026-10-27T02:35:37.270820+00:00 | 1 H100 |
| n-dist-mix | `afc4320973e58dd9` | 2026-10-27T02:35:52.785953+00:00 | 1 H100 |
| x-dist     | `93ed83bc1ec96802` | 2026-10-27T02:36:10.412763+00:00 | 1 H100 |
| x-dist-mix | `c73536a48f9e602a` | 2026-10-27T02:36:24.338835+00:00 | 1 H100 |

Each job executes final Tier-A scores and full CAPEval captions, then milestones 1,000 / 2,500 / 5,000 / 10,000 through the original approved launchers. The original per-layer ImageNet-100 centroid probe is included at each prescribed checkpoint. Inputs bind successful training receipts, complete checkpoints and strict source identities. Workers compute full weight SHA256, verify unchanged inputs and validate full output coverage, exact checkpoint, MATH backend and inference path. All jobs read the SHA-verified persistent shared inputs directly, with zero corpus copying on GPU allocations. The existing local runtime lock, source/runtime pins and hardware guards remain intact.

[Operational package, 11 CPU submission/integrity fixtures, deployment readback and four one-shot submissions](setup/merlin-a07-eval/README.md). Each job uses 8 CPUs / 128000 MiB and a 12-hour outer safety limit; this is a timeout bound, not a claimed runtime. No new scientific runs, seeds, parameters, low-utilization exception or scheduled monitor was introduced.

Three CAPEval judge passes per arm will run on CPU after validated captions; full statistics and checkpoint return without optimizer remain required. GPU evaluation submission is not evaluation completion, results-ready, or scientific acceptance.

### 2026-10-27 05:07 UTC — Evaluation advancing; low-utilization warning

Merlin reported two-hour mean **SM 5.1–5.2%**, and **GPU utilization 8.5–9.9%**, on all four original evaluation jobs at 13:01–13:03 SGT. The reported policy warns after two hours and terminates after three sustained hours; no exact termination time or actual kill is established.

Final score verification passed for `n-dist`, `n-dist-mix`, `x-dist-mix`; caption files are actively being produced. All four arms have COCO-1000, ReCap-256 and likelihood output files, while the remaining score work has not passed its full gate. Native states were running at 05:03 UTC and the 05:07 public snapshot contains no completion/error receipt. Completed geometry-plus-centroid work took about 70–72 minutes. Sequential image evaluation and mixed CPU/GPU work are potential efficiency limits; no measured NAS, disk or hardware root cause is claimed.

[Warning evidence, raw public verification/timings, and execution-efficiency review](setup/evidence/eval-low-util-20261027T0507Z/README.md). Current jobs, sources and outputs are preserved; no restart, extra allocation, hot edit, scientific change or watchdog exception was performed. Core batching/pipeline changes require review under the frozen-code rule; unchanged authorized work retains its existing authorization. Evaluation, statistical conclusions and scientific acceptance remain incomplete.

### 2026-10-27 06:31 UTC — Platform killed all four evaluation jobs; outputs preserved

Native observation at 06:27:50 UTC confirmed all four jobs `killed` (status 7), with the platform reason explicitly naming three-hour mean SM below 20%. Exact kill times are unknown. Retired jobs: `93ed83bc1ec96802`, `a940c39012312362`, `afc4320973e58dd9`, `c73536a48f9e602a`. They remain listed as terminal history until replacement jobs exist and have been removed from native polling; the original submission invocations remain consumed. Training remains 5/5 complete.

All four final score units survived and every artifact SHA/size was reverified. Retained CAPEval captions: n-dist 172/300, n-dist-mix 170/300, x-dist 109/300, x-dist-mix 168/300 (619/1200 total). Checkpoint identities and caption provenance/keys/nonempty values passed. Partial captions can be resumed under the original settings, but no restart was submitted. Milestones, judges, statistics, checkpoint returns remain pending.

[Terminal identity evidence, full-SHA validation and retained caption snapshots](setup/evidence/eval-killed-20261027T0631Z/README.md). Recover only missing work after an efficient execution plan is verified; no scientific source/settings changes, extra arms/seeds, blind replay or timer.

### 2026-10-27 07:03 UTC — finite caption recovery submitted

Four new one-H100 / eight-CPU jobs were submitted exactly once from `setup/merlin-a08-eval-shards`. Native readback: queued; worker execution is not yet established. The common budget ledger reserves eight GPU slots across PR80 and PR82, including queued or unknown submissions.

| Arm        | New job            | Trial     | Missing captions | Fixed shard sizes |
| ---------- | ------------------ | --------- | ---------------- | ----------------- |
| n-dist     | `7fa560d222c0be92` | 304014043 | 128              | 32, 32, 32, 32    |
| n-dist-mix | `2471efa95bcd543c` | 304014049 | 130              | 33, 33, 32, 32    |
| x-dist     | `48d1f391031b48e1` | 304014056 | 191              | 48, 48, 48, 47    |
| x-dist-mix | `b82eee665e0a34b1` | 304014066 | 132              | 33, 33, 33, 33    |

[Configurations, full source hashes, 28 CPU fixtures, SHA-verified deployment, validation and native receipts](setup/merlin-a08-eval-shards/README.md). Each fixed shard checks one saved caption for exact equivalence before missing-only generation; validation anchors are excluded from coverage. Four useful concurrent processes share the one allocated GPU. Model assets and image inputs use SHA-verified local caches; the full training corpus is not copied. Original checkpoints, greedy/2048/MATH settings, seeds and arms are unchanged. The finite job exits when done; it has no timer, automatic retry or fake GPU load.

`setup/merlin-a08-eval-shards/remaining-work.json` records 16 unsubmitted checkpoint evaluation units for subsequent finite jobs within the same capacity. Complete caption gates enable the original three CPU judge passes per arm. Statistical analysis and original checkpoint returns remain required. Submission is not scientific completion.

### 2026-10-27 — remaining checkpoint units prepared

Prepared and SHA-verified deployment of 16 finite one-GPU checkpoint jobs in [the new operational package](setup/merlin-a09-eval-units/README.md), covering 16 originally approved measurement units. All configurations passed remote frozen-head, training/checkpoint identity, source SHA, missing-output and input checks; 18 CPU integrity/command/submission fixtures passed. These jobs are **prepared, not submitted**. The eight caption allocations currently reserve the full shared GPU capacity; subsequent one-shot submissions must wait for native terminal evidence and preserve the same cap. Original evaluator modules, samples, precision and statistical settings remain unchanged.

### 2026-10-27 — fixed evaluation continuation

The owner authorized finite evaluation shards and disabled the recurring Merlin monitor. The remaining work is now executable in a single closed [batch package](setup/finite-eval-batch-20261027/README.md): 33 one-GPU checkpoint jobs across both PRs (32 milestones plus five S two-pass measurements), and eight caption-gated CPU jobs, each with the original three judge passes. The queue adopts the existing eight caption jobs; it cannot discover other experiments or exceed eight queued/running/unknown GPU allocations, and limits CPU judges to two. It checks fresh PR heads/comments/reviews/approval before each submission, retires native terminal jobs, and stops new dispatch on failure, uncertain submission, changed PR instructions, STOP or its 48-hour deadline. No automatic retry, recurring automation, scientific change or artificial GPU load.

Nine queue CPU fixtures, seven judge fixtures, the prior 18 checkpoint fixtures and remote source/config/resource validation passed without scheduler or judge API calls. All templates/configs/manifests were transferred with full bytes/SHA readback. The batch is prepared at this commit; its exclusive local `evidence/batch-start.json`, `latest.json` and per-task submission receipts distinguish activation from actual downstream submissions. Existing frozen GPU jobs are unchanged. At 07:35 UTC three of eight workers had entered caption computation; DCGM SM samples were unavailable, so GPU-Util readings do not establish SMA recovery. Statistical analysis, checkpoint returns and captain acceptance remain required.

### 2026-10-27 — first caption recovery passed; continuation lock validated

N-dist recovery `7fa560d222c0be92` completed successfully: exactly 300 captions, four saved-output equivalence anchors, retained captions preserved, all output byte/SHA gates passed. Native terminal state is recorded, its GPU slot released and native polling retired. The other three caption jobs were running at 07:51 UTC. [Completion and output gates](setup/finite-eval-batch-b02-20261027/evidence/completed-caption-gates.json).

The first finite queue process stopped before any downstream submission because this NAS rejects blocking flock (errno 38). The corrected [B02 continuation](setup/finite-eval-batch-b02-20261027/README.md) uses the nonblocking lock already used by all one-shot submitters. Ten CPU fixtures and an actual NAS nonblocking lock plus terminal-slot-release transaction passed. Original failed process/state receipts remain preserved; B02 adopts terminal evidence without querying or resubmitting completed jobs. It will be activated once after this status commit; exclusive launch and subsequent submission receipts live under its evidence directory. This is operational recovery only; scientific worker packages are unchanged.

### 2026-10-28: preparation-timeout diagnosis and approved item-worker relaunch

Fresh public receipts confirm all four caption jobs passed (300 images each), with all retained captions and equivalence anchors preserved. PR80 N-dist and N-dist-mix each completed all three CPU judge passes (300 images / 14,965 checklist items per pass, zero failed items). Six CPU judges had not been submitted. Across both PRs, none of the 33 continuation checkpoint jobs scored: the eight attempted jobs failed at `local-checkpoint` after the 1200-second preparation bound, and 25 were never submitted. The old fixed B02 queue stopped on failure; these terminal jobs are retired from polling. This is a checkpoint preparation timeout, not an established watchdog kill, disk exhaustion, training failure or NAS fault. [SHA-verified public receipts](setup/merlin-a11-eval-workers/evidence/previous-workers.json.gz).

The owner authorized relaunch; [firstmate's instruction](https://github.com/leo1oel/small-vlm/pull/80#issuecomment-6468321756) authorizes the item-worker evaluation scripts from merge `462646cc02d55dd03df0a5778a3f2dcc887c18af`. The [new package](setup/merlin-a11-eval-workers/README.md) retains the original scientific model commit and checkpoint bytes. It fixes single-reader large-weight preparation with at most eight range readers total, complete streamed-source and local SHA256, strict identities, atomic publication and public byte/rate/free-disk progress. Original partials remain untouched. Each GPU job remains 1 H100 / 8 CPUs / 128000 MiB; sequential components each use eight item workers, with job-scoped MPS when available and normal CUDA fallback. Numerical backend settings are isolated by fresh component processes. No training, final scores or captions are repeated.

Submitted exactly once: checkpoint canary `4c99068ba4b21d4b` (n-dist, step 1000, including S two-pass where required), and CPU judge `1a1f44ea32596287` (x-dist, the original three passes). The [fixed C01 continuation](setup/finite-eval-batch-c01-20261028/README.md) contains the original remaining 33 GPU jobs plus six CPU judges. PR80 N/1000 and PR82 S/1000 must both pass before the other 31 GPU jobs may launch; limits remain eight GPU jobs and two CPU judges. The initial two GPU and two CPU submissions are actual; other tasks are prepared, not submitted. It stops new dispatch on any failure, uncertain submission, changed PR instructions, STOP or its finite deadline. No recurring automation, automatic retry, new arms or scientific acceptance. [Submission and observation evidence](setup/finite-eval-batch-c01-20261028/evidence).

Validation: 22 CPU adapter fixtures per package, 12 finite-queue fixtures, 33 remote configuration checks, six existing caption/judge-input gates and imports in the pinned PyTorch 2.14.1+cu130 runtime passed. Every deployed file was SHA verified. Runtime import checks did not load a model or perform GPU work. Real canary outputs remain the execution gate.

### 2026-10-29: reconcile stopped finite driver and resume only missing evaluations

The local C01 driver stopped at 2026-10-28 15:30:58 UTC on an assertion that a remote observation transaction exited successfully. The public receipt does not establish the underlying SSH/platform cause. Previously submitted workers continued independently: fresh completion-first validation on October 29 verified both canaries, all 29 submitted GPU checkpoint jobs, and all six remaining three-pass judges, including every artifact byte count and SHA. The two earlier PR80 judges also remain fully verified: all eight arms now have three complete passes, 300 images per pass, with zero failed images. Terminal jobs were retired from native polling.

All 16 milestone units and four three-pass judges for this PR have passed. No new GPU job was submitted for PR80. The separate PR82 continuation submitted only its four never-invoked configurations.

[Public recovery evidence](setup/evidence/resume-20261029/) records the audit and exact submissions. [Preliminary final-checkpoint numbers and paired intervals](preliminary-final-20261029.md) answer firstmate's request; [full summaries](preliminary-final-20261029.json) and `results/<arm>-s42/` retain the numerical evidence. COCO intervals use 10,000 paired image-bootstrap draws at seed 20261014; CAPEval intervals resample images and judge passes. Results remain preliminary and single-seed; no follow-on experiment is authorized by these measurements. Required checkpoint returns remain pending.

### 2026-10-30 — final evaluation verified; checkpoint delivery submitted

Completion-first artifact audit verified every prescribed evaluation and judge, including the last four PR82 units completed on October 29. Terminal job gates and full bytes/SHA are in [closeout evidence](setup/evidence/closeout-20261030/). No terminal job was polled natively or rerun. Final report contains the original primary contrasts/decision rules, learning curves and cost/retention analyses. Original model commits, settings, seed and arms remain unchanged.

CPU-only return `4ea12a8cd2dafa79` submitted once at 2026-10-30T14:20:41.620731+00:00: 8 CPUs / 32 GB / zero GPUs, fixed 24-hour bound. [Package and submission evidence](setup/checkpoint-return-r01-20261030/README.md). Returns 30 approved checkpoints to `data/yiming/small-vlm/runs/seed/2026-10-23-stage1-hf-mix/<arm>-s42/checkpoint-<step>/`, model/config/tokenizer/trainer and Stage1 stream-state files only; no optimizer. The existing eight-reader cache computes source-order SHA during one NAS copy and rechecks the local SHA; the approved Azure utility performs complete blob byte/SHA readback. Reuse remains strict and partials fail closed. Thirty-two CPU fixtures passed without real scheduler/secret calls. W&B synchronization is restricted to this experiment's completed training run directories. No recurring automation was created.

The review copy of the now-terminal evaluation package's large benchmark manifest was losslessly gzipped to respect repository artifact limits; original byte/SHA identity is recorded and remote deployed bytes remain unchanged. Original checkpoints and outputs remain on Merlin pending captain confirmation.

### 2026-10-30 — W&B delivery verified

All 5 original training runs passed synchronization and API name/group readback at the approved scientific commit. The [public W&B gate](setup/checkpoint-return-r01-20261030/evidence/worker/wandb-gate.json) binds every run URL. Azure upload/readback is running separately; no completion or allocation-release claim is made.

### 2026-10-30 — owner-requested parallel checkpoint return

The owner requested parallel/multiple-shard delivery. Original r01 was stopped through its existing STOP interface after a newly verified checkpoint, with public terminal evidence: 11 complete checkpoint records retained. This was an operational handoff, not a training/evaluation failure. W&B sync is already complete and is not repeated. No hot edits or checkpoint deletion occurred; old incomplete local caches remain preserved.

Fresh CPU submissions: `b02585c0fc56f2a4` (10 checkpoints, 34674016745 bytes) and `5e15bebead904577` (9 checkpoints, 31569971793 bytes), each 8 CPU / 32 GB / zero GPU / 24-hour bound. Across the two PRs there are four disjoint shards. Every old parent terminal/config/STOP/cache record is pinned; partition coverage and non-overlap are checked before submission and worker start. Final checkpoints are visited first within each owned run.

The original Azure uploader still uses one stream per shard and complete byte/SHA readback; verified Azure files are reused. Worker-local staging stays at eight bounded reads under one lock, with strict complete-cache reuse. The final aggregate rejects duplicate/missing steps and byte/model-SHA mismatches before emitting fetch-compatible checkpoint records. All 52 CPU fixtures passed without real scheduler/secret calls. [Frozen parallel package and submission receipts](setup/checkpoint-return-r02-parallel-20261030/README.md). No recurring automation or scientific changes.

The initial boundary observer was reconciled without job replay after an observation transaction error. A subsequent public receipt identified FileNotFoundError during atomic progress publication; PR80's issued STOP was preserved, and PR82 was stopped separately at its already verified checkpoint boundary. Both terminal receipts were checked before any replacement submission.

### 2026-10-31 — delivery verified; owner conclusions accepted

The [owner decision](https://github.com/leo1oel/small-vlm/pull/80#issuecomment-6529805332), recorded at 2026-10-30T17:57:33Z, accepts the final-report conclusions and requests no further runs. Both finite CPU return shards passed (child and wrapper exit 0); the last worker finished at 2026-10-30T17:39:59.450578+00:00. Completion-first collection made no post-terminal native queries.

Full delivery was aggregated and independently checked on 2026-10-31: **30 checkpoints / 270 files / 94,161,165,479 bytes**, with exact prescribed step coverage, disjoint shard ownership, source-model identity, byte/SHA verification and no optimizer state. Verified parent records were retained; fetch-compatible `results/<arm>-s42/checkpoints.json` records are committed for every run. [Delivery summary](setup/evidence/delivery-verified-20261031/summary.json), [aggregate gate](setup/checkpoint-return-r02-parallel-20261030/evidence/delivery-gate.json), and [public receipt transfer SHA records](setup/evidence/delivery-verified-20261031/public-artifact-transfer.json). The raw technical gates remain unchanged: their `scientific_acceptance: false` means the gate itself grants no scientific acceptance; the separate owner decision supplies that acceptance.

All original W&B runs were already synced and verified. No training/evaluation was repeated and no recurring task was created. Runner work is complete; firstmate handles the main merge. Checkpoints, partials and original outputs remain preserved pending captain confirmation of receipt.

### 2026-10-31 — owner acceptance recorded for the main merge

On 2026-10-30 the owner accepted the final report ("是的, 我同意"): Stage-1 stays on ImageNet, because at matched compute the streamed mixture does not lower X-dist caption NLL and raises N-dist caption NLL. No further runs are requested. Firstmate lands these results on main in a replacement of [PR #80](https://github.com/leo1oel/small-vlm/pull/80); the Results, tldr and records above are the runner's, unchanged.
