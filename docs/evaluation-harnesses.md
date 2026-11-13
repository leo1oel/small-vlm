# Evaluation harnesses

This note holds the evaluation details that used to live in `AGENTS.md`, which now links here.
The launchers themselves are indexed in [devtools/README.md](../devtools/README.md#evaluation).

## The campaign suite

The 2026-10 campaign (the "how native are native VLMs" experiments) measures every checkpoint with two commands.
Tier A runs on every caption checkpoint and milestone; tier B runs on the headline arms after an instruct-SFT probe, because caption-trained checkpoints cannot answer questions.

### Tier A

```bash
devtools/eval_tier_a.sh <checkpoint> <eval dir> --name <id>-<arm> [--attentive]   # final checkpoints
devtools/eval_tier_a.sh <checkpoint> <eval dir> --milestone                       # training milestones
```

The script submits its jobs through `devtools/submit.sh` with the cluster profile's shapes and prints their ids for the spec's `jobs:` list; extra arguments go to `sbatch` for the GPU jobs (for example `--qos=debug`), `--after <job>` waits for the training job, and `LIMIT=<n>` smokes every measurement on n items.
Final checkpoints get four jobs:

1. **`scores` (one GPU).**
    COCO-1000 (`coco1000.json`), ReCap-256 image use (`recap256.jsonl`), the likelihood suite (`likelihood/`), geometry (`geometry.json`) and the ImageNet-100 centroid probe (`centroid_probe.json`), from `devtools/eval_tier_a.slurm <checkpoint> <eval dir> scores`.
1. **`captions` (one GPU).**
    CAPEval captions at a 2048-token cap (`MAX_NEW_TOKENS`), MATH SDPA and greedy decoding, plus the number of captions at the cap and of looping captions (`capeval-caption-stats.json`).
1. **`judge` (no GPU).**
    Three judge passes of those captions into `judge/pass-<k>/` (`PASSES`), after `captions`.
1. **`summary` (no GPU).**
    `devtools/eval_stats.py summarize <eval dir>`, which writes `tier_a.json` with every measurement and its interval, after the others.

Every measurement script runs its items in `VLM_EVAL_WORKERS` model processes that share the job's GPU (`devtools/eval_workers.py`): one model load per process, and each COCO pair, ReCap sample, likelihood image, centroid batch or caption still runs alone, so the outputs do not depend on the count and greedy captions stay token-identical.
`eval_tier_a.slurm` sets one worker per CPU of the job, as many as the GPU and host memory hold (a worker needs about the checkpoint's weight files plus 2 GB of GPU memory), and with more than one starts a CUDA MPS daemon inside the job, so the workers' kernels run side by side instead of taking turns (`VLM_EVAL_MPS=0` turns it off; the daemon ends with the job).
A single process cannot keep a GPU busy here: it spends about 26 ms of CPU launching some 1,850 small kernels per generated token against about 5 ms of GPU work.
To use the workers, give the GPU jobs a whole GPU and 8 CPUs, for example `--partition=gpu-h200 --gpus=h200:1 --cpus-per-task=8 --mem=120G` on Tillicum; the profile's default eval shape, a one-CPU MIG slice, still runs one process as before.

`--milestone` runs one GPU job instead: COCO-1000, ReCap-256, the centroid probe, and the per-layer attention and dispersion of geometry on the first 256 COCO-1000 pairs (the N7 training-dynamics curves: attention mass and image-use gap along training).
`devtools/submit.sh eval devtools/eval_tier_a.slurm <checkpoint> <eval dir> centroid` runs the centroid probe alone, with each validation image's hit per layer (`centroid_correct.json`), which `devtools/geometry_stats.py --arm <name>=<eval dir> --pair <a>:<b>` turns into image-bootstrap intervals per layer and paired differences between checkpoints; an ARM-E tower adds its own layers `T00` to `T28` (the prior-retention probe, SMA-55).
`--attentive` adds the one-epoch ImageNet-1k attentive probe of the image rows after every layer (`devtools/eval_imagenet_attentive_probe.slurm`, the training shape, into `imagenet-attentive-probe/`).
Bring the results back with `uv run --no-sync python devtools/experiments.py collect <id> <arm> <eval dir>`; the judge's 8 MB `evaluate.jsonl` per pass stays on the cluster, because `collect` keeps the pass's compact `verdicts.jsonl`, which holds every verdict without the judge's reasoning.

A self-distilled checkpoint (`model.self_distill`, Arm S and S-own) has a second, two-pass path: its single pass's final image rows are spliced back in and read by a second pass through the same LM as plain tokens.
`SELF_DISTILL_PATH=two_pass devtools/eval_tier_a.sh ...` evaluates that path in every benchmark: it passes `--self-distill-path two_pass` to COCO-1000, ReCap-256, the likelihood suite and the CAPEval captions, and skips geometry and the centroid probe, which read the first pass's image rows the single-pass run already measured.
All of them go through one switch, `vlm.inference.eval.set_self_distill_eval_path`, which refuses `two_pass` on a checkpoint that was not self-distilled.
On that path ReCap-256 drops `text_blocked` (it equals the image condition by construction), text-only forwards run the second pass alone (with an own teacher's norms, as in the training loss), and `generate` runs the single pass and then the second pass at the prefill and decodes on the second pass's cache.
`devtools/two_pass_harness_check.py` checks that the COCO, ReCap, likelihood and generation routes reproduce a committed COCO-1000 file on either path, and `devtools/inference_cost.py` measures parameters, prefill FLOPs and per-image times of several arms in one GPU job (experiments/2026-11-06-twopass-benchmarks).

What each measurement is:

| File                                            | Measurement                                                                                                                                                                                                                                                                                                                                                                                                                                                                           | Primary number                                                                                                             |
| ----------------------------------------------- | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- | -------------------------------------------------------------------------------------------------------------------------- |
| `coco1000.json`                                 | COCO-1000 reference NLL with the correct, a shuffled and a blank image (`paper_heldout_score.py`)                                                                                                                                                                                                                                                                                                                                                                                     | caption-token NLL and its shuffled and blank gaps (the EOS target is excluded; with-EOS numbers are kept for the appendix) |
| `recap256.jsonl`                                | ReCap-256 caption NLL with the image, no image, a gray and a shuffled image, and with text-to-image attention blocked (`read_shock_score.py`, fp32)                                                                                                                                                                                                                                                                                                                                   | shuffled minus image NLL per token                                                                                         |
| `judge/pass-<k>/`, `capeval-caption-stats.json` | CAPEval coverage C, precision P and yes-rate over 300 images and 14,965 checklist items                                                                                                                                                                                                                                                                                                                                                                                               | mean over three passes, with a two-level interval                                                                          |
| `likelihood/pope.json`                          | POPE's 9,000 object questions as statements, "The image shows a dog.", scored by log p(statement given the image) minus log p(statement given a gray image); also by log p(statement given the image) alone and minus the text-only log p(statement given no image), both terms of that one over the tokens after the first                                                                                                                                                           | AUROC of present vs absent objects per split (adversarial is the hardest); co-primary `auroc_logp_image`, `auroc_llr_text` |
| `likelihood/sugarcrepe.json`                    | SugarCrepe's 7,511 positive and hard-negative caption pairs                                                                                                                                                                                                                                                                                                                                                                                                                           | accuracy of preferring the positive caption, per subset (and with the gray-image or text-only prior subtracted)            |
| `likelihood/imagenet100_zeroshot.json`          | 1,000 ImageNet validation images of 100 classes (every tenth synset) against `A photo of a {class}.` for all 100 classes                                                                                                                                                                                                                                                                                                                                                              | top-1 of the total caption log-likelihood (and with the gray-image or text-only prior subtracted)                          |
| `geometry.json`                                 | N3: linear CKA and mutual k-NN between each image layer's pooled image rows (or an external tower's output) and each layer's pooled caption states from a text-only forward, and the FOSCTTM of an unpaired Wasserstein-Procrustes alignment (arXiv 2610.09411); PT5: cosine dispersion ω, effective dimension and norm spread κ of image rows, caption rows and visual messages per layer (arXiv 2610.18598); N7: text-to-image attention mass and message-to-residual RMS per layer | CKA at the reading layers, FOSCTTM, ω and κ against the text rows                                                          |
| `centroid_probe.json`                           | 100-class nearest-centroid accuracy of the mean image row after every layer (50 train and 50 validation images per class); an external arm adds its tower output (`tower`), and an ARM-E tower its own layers `T00` (patch projection) to `T28`, through the tower's final norm like the LM layers                                                                                                                                                                                    | best-layer and last-layer accuracy                                                                                         |
| `imagenet-attentive-probe/results.json`         | one-epoch ImageNet-1k attentive probe per layer (`--attentive`)                                                                                                                                                                                                                                                                                                                                                                                                                       | per-layer top-1                                                                                                            |

Inputs, all under the profile's roots: COCO-1000 (`VLM_COCO1000`), CAPEval and ReCap-256 (`$VLM_BENCHMARKS/CAPEval`, `$VLM_BENCHMARKS/evalset-recap256`, or `RECAP256`), ImageNet (`VLM_IMAGENET`; the centroid probe and the zero-shot task need only the ImageNet-100 subset, `fetch_azure_assets.py --only imagenet100`), and the POPE and SugarCrepe sets that `devtools/materialize_eval_sets.py pope sugarcrepe` builds from public pinned sources into `$VLM_BENCHMARKS` ([clusters/data.md](clusters/data.md#evaluation-sets)).
Every likelihood score goes through the checkpoint's own plain template, splice, masks and image RoPE, scores every text token but not the caption terminal, and is checked once per run against the model's own training loss (the `validation` field).
Texts are batched only with texts of the same token length, so none is padded and each scores exactly as it does alone: the splice left-pads, and on a routed checkpoint (SMA-61) the bf16 difference a padded row picks up flips annealed gates and moved its score by 0.02-0.05 nats per token, past that check's tolerance.
A failed check writes both compared losses to `likelihood/parity-failure.json` before the job stops.
Geometry's attention capture (`reader_handoff_audit.ReaderCapture`) splits each layer's update at the caption queries into the native softmax's image part through text O plus the reader's own write, and checks the sum against the real attention output, for every SMA-60 reader: on source-separated attention (R-SEP, R-TKV) the native softmax has no image key, so its image mass is 0, the image-versus-text margin is not reported, and the whole visual message is the reader W_O's image-only read.
The gray image is not a neutral reference for every checkpoint: SMA-57's X-dist-mix, a tower arm on the mixed Stage-1 prior, gives ordinary captions a COCO NLL of 8.57 given gray (5.2-6.2 for the other arms), which took its gray-referenced POPE AUROC to 0.520 while its image-only AUROC stayed at 0.661, and its gray-debiased ImageNet-100 top-1 to 0.020.
So every gray-referenced likelihood score has a text-only twin, the same score minus log p(text given no image) over the tokens after the first (nothing predicts the first without an image), and POPE reports the image-only AUROC beside both; compare tower arms on those, not on the gray-referenced numbers, unless the gray-minus-text-only NLL on ReCap-256 is near zero for each arm.
ReCap-256 scores in fp32 as the read-shock scout did, so at 8B it needs a full GPU rather than a MIG slice; submit the GPU jobs with the profile's training partition and `--gpus=1` there.

What it costs, measured on one Tillicum MIG slice (1/7 of an H200) with the 0.6B fp32 precision-control checkpoint on 2026-10-14 (`/gpfs/scrubbed/jiawei/svlm-campaign-eval-code/full/control-fp32`):
the `scores` job took 63 minutes and 2.5 GB of GPU memory, of which COCO-1000 took 2.5 minutes, ReCap-256 9, the likelihood suite 43 (zero-shot ImageNet-100 27, SugarCrepe 11.5, POPE 4) and geometry with the centroid probe 9.
It reproduced the audits' numbers for that checkpoint, a caption-token COCO-1000 shuffled gap of 0.734 and a ReCap-256 shuffled gap of +0.250.
The `captions` job generated about 27 seconds per caption at the 2048 cap in the smoke (the earlier fp32 evaluations measured 50-60 MIG-minutes for COCO-1000 and all 300 captions), and one judge pass of 300 captions takes about 10 minutes of API time.
A milestone job takes about 15 minutes.
On one full H200 with 8 CPUs (2026-10-27, the 0.6B N-dist and X-dist final checkpoints, `devtools/benchmark_eval_tier_a.slurm`), eight workers took the `scores` job from 21 to 11 minutes for N-dist and from 26 to 12 for X-dist (the likelihood suite 12 to 7 and 15 to 7, geometry with the centroid probe 6 to 2.4 and 6.5 to 2.9), and all 300 CAPEval captions from about 94 minutes (48 measured at 19 seconds each) to 15 and 16.
On that checkpoint the unpaired FOSCTTM stayed near chance (0.44-0.55) while the paired Procrustes FOSCTTM fell from 0.22 at the input rows to 0.017 at the last layer, so read the unpaired score as a coarse comparison between arms, not as an absolute measure.

### Statistics

`devtools/eval_stats.py` implements report section 5.5 and runs on a login node in seconds.
Every arm difference is a paired image-level bootstrap with 10,000 draws: both arms are resampled with the same images, so image difficulty cancels.
CAPEval adds a second level: after resampling images, each sampled image takes the verdicts of one of its judge passes at random, independently per arm, so judge noise widens the interval.
POPE's AUROC resamples images rather than items, because each image carries 18 questions.

```bash
uv run --no-sync python devtools/eval_stats.py compare <eval dir A> <eval dir B> --output diff.json
uv run --no-sync python devtools/eval_stats.py decide --a <A seed 42> <A seed 43> --b <B seed 42> <B seed 43>
uv run --no-sync python devtools/eval_stats.py interaction <A> <B> <C> <D> --output interaction.json
```

`compare` reports B minus A with its interval on every measurement both directories hold.
For COCO-1000 that is caption-token, content-token (no EOS and no last word, see [the EOS note](#caption-evaluation-precision-control-era)) and with-EOS NLL and gaps.
It also pairs the period-free ImageNet-100 top-1 (`imagenet100_zeroshot_no_period`) when both directories' per-item rows carry a `correct_no_period` field, which main's scorer does not write yet.
`interaction` is the paired 2x2 contrast (D minus C) minus (B minus A) on the same images (CAPEval: each arm its own judge pass per sampled image; POPE: the same image clusters), under `compare`'s keys: with A and B one row of a factorial and C and D the other, it says whether B's change over A is the same change in the other row; zero means the two factors add.
`decide` applies the campaign's rule to the headline metrics of two arms with matched seeds: a difference counts when every seed pair's interval excludes zero on the same side and the mean difference exceeds twice the seed spread (the larger within-arm range over seeds); between one and two seed spreads, add a third seed.

### Tier B

```bash
SFT_ROOT=$VLM_RUNS_ROOT/<id> VLM_EXPERIMENT=<id> VLM_ARM=<arm> \
  devtools/submit.sh train devtools/train_sft_probe.slurm <stage-2 config> <stage-2 checkpoint> full
devtools/eval_tier_b.sh <SFT checkpoint> <bench dir> --arm <arm> [--after <SFT job>]
```

The SFT probe is the same recipe for every arm (report E1.3): one epoch of Honey-Data-1M (Open-Bee, 108 shards, 1,072,111 multi-turn samples, streamed from Azure with the 8 MB cache lines), the Qwen chat template `qwen_2_5`, full fine-tuning from the Stage-2 checkpoint at LR 2e-5 with a cosine schedule and fp32 master weights, on the arm's own Stage-2 config and token budget, because a checkpoint only loads under the config that describes its structure.
One epoch is `SFT_MAX_STEPS` optimizer steps; run the `smoke` mode first, which trains 20 steps and prints the steps of one epoch from the samples it measured per step.
On Tillicum the smoke from the 0.6B fp32 direct-caption CE checkpoint (`exp-native-direct-caption-full`, one H200, its 8,000-token budget) took 2.5 minutes and measured 3.7 samples per optimizer step per rank, Honey samples averaging about 1,900 tokens, so one epoch on 4 ranks is about 72,440 steps (`SFT_MAX_STEPS=72440`), about 2B tokens; a MIG slice runs out of memory, since full fine-tuning keeps fp32 weights and Adam state.
An arm trained with retention keeps its retention term during the probe, because the checkpoint loads only under its own structure and the config refuses a zero continued-distillation weight; the factorial's arms are all CE-only, so their probes train on the chat loss alone.

`eval_tier_b.sh` runs POPE, MMVP, MMStar, VMCBench and CV-Bench (2D and 3D) three times through lmms-eval, with the real images, with gray images and with another item's image (`IMAGE_CONDITION` of `s2_bench_eval.slurm`), and writes `tier_b.json` with each metric per condition and R0, intact minus swapped accuracy, the measure that separated the 1.7B pilot's arms.
Each condition of the smoke (8 items per task, on that SFT smoke's checkpoint and one MIG slice) took about a minute after loading.
The jobs run in the separate eval env `VLM_EVAL_VENV`, never in the training env: `devtools/submit.sh api devtools/build_eval_venv.slurm` builds it once per cluster from the `eval` and `cluster` groups of `uv.lock` and an editable lmms-eval v0.7.2 clone, and `devtools/materialize_eval_sets.py hf-cache` downloads the five benchmark datasets at their pinned revisions.

## Caption evaluation (precision-control era)

The 2026-10 experiments before the campaign compared Stage-2 checkpoints on CAPEval and COCO-1000 with one launcher, which tier A now supersedes.
`devtools/eval_precision_control.slurm <checkpoint> <out_dir>` runs both for one checkpoint on a MIG slice: it scores COCO-1000 with `paper_heldout_score.py`, then writes CAPEval captions with `eval_capeval_caption.py` under the MATH SDPA backend with greedy decoding and `--max-new-tokens 1024` (`MAX_NEW_TOKENS`).
`devtools/eval_capeval_judge.slurm` then scores the captions with the GPT judge, reading `CAPTIONS`, `MODEL_NAME` and `OUTPUT_DIR` from the environment and the judge credentials through `vlm_load_secrets` (1Password, else `.env` in the checkout; [running-experiments.md](running-experiments.md#secrets)); it runs `PASSES` (default 3) passes into `OUTPUT_DIR/pass-<k>/`, and older evaluations hold one pass directly in `OUTPUT_DIR`.
Each judged image is appended to the pass's `evaluate.jsonl` as it finishes, so after a failure the same command judges only the missing images: it first checks every kept record against the prepared captions (a changed caption stops the run rather than mixing two caption sets), drops a last line a killed job left unfinished, and leaves a finished pass's outputs untouched.
Failed images are listed in `pass-<k>/judge_errors.json` with a category (`http_retries_exhausted`, `http_nonretryable`, `transport_retries_exhausted`, `invalid_output_retries_exhausted`), the HTTP status and the error class; it holds no API text, caption or key, so it can be committed and quoted on a PR, while the full errors stay in the job log.
Both write provenance next to the outputs (checkpoint hashes, the environment freeze, the torch and CUDA versions, and the commit).
The COCO-1000 `token_weighted_nll` and its gaps score the reference plus its final EOS target, which alone is 18-23% of the NLL because training puts EOS only after long captions (audit 3, section 3.2).
`coco1000.json` therefore also reports `caption_token_weighted_nll`, its gaps and bootstrap interval, and `mean_eos_nll` per condition, computed without that EOS target; the captain chose the caption-token NLL as the primary metric on 2026-10-14, with the with-EOS numbers in an appendix.
The caption-token NLL still counts the last target before EOS, a period in 72% of the references, and a recap-trained model that reads the image more strongly keeps predicting more description there instead of ending the sentence.
On the SMA-60 checkpoints R-SEP's image message costs 1.46 nats per caption on that one target, 0.124 nats per scored token or about 42% of the N-dist-to-X-dist gap G (0.297 nats, SMA-58), and X-dist pays a similar penalty, so on caption-token NLL a weaker image reader can look better on the period alone (the R-SEP diagnosis, 2026-11-07).
Each row of `coco1000.json` therefore also keeps `<condition>_last_nll`, the last non-EOS target's NLL, and `<condition>_content_nll_sum` over `content_tokens` targets, every non-EOS target before it, so that `nll_sum = content_nll_sum + last_nll + eos_nll`; the aggregate adds `content_token_weighted_nll`, its gaps and paired-image bootstrap interval on the same draws, and `mean_last_nll`.
`tier_a.json` reports them as `coco1000.content_token`, next to `caption_token` (still the primary metric) and `with_eos`, and `eval_stats.py compare` and `decide` include `coco1000.content_token.*` and `recap256.nll_image` among the headline metrics.
Report content-token NLL and ReCap-256 NLL beside caption-token NLL for any change to how strongly the model reads the image.
The two-pass path (`SELF_DISTILL_PATH=two_pass`) scores through the same `scored_row` and gets the same fields; files scored before the split have none, and their existing numbers come out unchanged.
A single judge pass moves coverage and precision by about one to two points on identical captions, which is why the judge now runs three passes by default.

## S2 benchmark harness (lmms-eval)

`devtools/s2_bench_eval.slurm` measures a finished chat checkpoint on VMCBench, POPE, MMVP and MMStar through lmms-eval, and on any other lmms-eval task named in `TASKS` (tier B adds `cv_bench_2d,cv_bench_3d`).
It takes only `CKPT` (and an optional `ARM` label, defaulting to the checkpoint's parent directory), because everything that differs between arms is read from the checkpoint's self-describing `config.json`.
The task list and full sets are pinned; set `LIMIT=8` and redirect `OUT_ROOT` and `CAMPAIGN_JSONL` for a smoke run.
Submit it with `devtools/submit.sh eval`, which supplies the profile's partition, account and log path.

lmms-eval is pinned to v0.7.2, installed editable from a source clone, and the script fails when the installed version differs.
It must be editable because lmms-eval packages only `*.yaml`, `*.yml`, `*.json` and `*.txt` data files, so any wheel build drops the extensionless `_default_template_yaml` files that the MMStar and MMVP tasks include.
`uv.lock` records the clone at Tillicum's `/gpfs/scrubbed/jiawei/pkgs/lmms-eval` (`[tool.uv.sources]` in `pyproject.toml`), so `uv sync --group eval` works only where that path exists; `devtools/build_eval_venv.slurm` instead installs the locked requirements of the `eval` and `cluster` groups into `VLM_EVAL_VENV` and the clone at `LMMS_EVAL_SRC` (default `$VLM_SCRATCH/pkgs/lmms-eval`, cloned at the tag when absent) on any cluster, and the launcher runs in that env.
The `eval` group is declared as conflicting with `dev` (lmms-eval pins an older wandb), and a non-frozen `uv sync` re-validates every lock source, including the editable path, and fails wherever the clone is absent; sync the training env from the lock with `uv sync --frozen` or `UV_FROZEN=1`, as CI does.
The adapter `vlm.inference.lmms_eval.SmallVLM` implements only `generate_until`, which all these tasks use.

The inference contract is fixed for every arm.
The conversation template comes from `config.conversation_version` and fails loudly if absent, the template owns the system prompt `"You are a helpful assistant."` and task system messages are dropped, decoding uses the task-pinned greedy `generation_kwargs` (do not pass `--gen_kwargs`), and runs use batch size 1, `sdpa` and bf16.
Training-only features (CapPa, caption dropout, auxiliary objectives, distillation teachers) are inert in `generate()`.
The cross-modal mask modes and the routed experts, LoRAs and learnable queries do change the inference graph; they are recorded, not normalized away.
`IMAGE_CONDITION` (the adapter's `image_condition`) replaces every image with a gray image of its size (`blank`) or with the image of the item half the split away, resized to the original's size (`swapped`), and the run goes to `<arm>__checkpoint-<step>__<condition>`.

`devtools/s2_collect.py` appends one row per arm, step and image condition to `CAMPAIGN_JSONL` (default `${OUT_ROOT}/campaign.jsonl` in the launcher).
Each row carries the metric columns (`S2_VMC` and its four subcategories, `MMStar`, `POPE`, `MMVP`, `CVBench_2D`, `CVBench_3D` and their mean `CVBench`, and `im5`, the item-pooled VMCBench accuracy over the MMStar, ChartQA, RealWorldQA, VizWiz and DocVQA source categories), the `image_condition`, a fingerprint, and a `leaks` list.
`s2_collect.py --r0-from <campaign.jsonl> --arm <arm> --step <step> --output tier_b.json` summarizes one arm's three conditions and R0 per metric.
The fingerprint (conversation version, cross-modal mask mode and window, CapPa fraction, expert and LoRA routing, learnable queries, distillation method, image position, image token index) is the anti-contamination check: two rows are a clean head-to-head only when their fingerprints match.
`leaks` names anything that makes a row not comparable, such as an active eval-time cross-modal mask or an lmms-eval version mismatch.
Pinned offline by `tests/test_s2_collect.py`.

With `HF_HUB_OFFLINE=1` the cached dataset snapshot is the revision pin, and `materialize_eval_sets.py hf-cache` points each cached `refs/main` at it: MMStar `Lin-Chen/MMStar` at `bc98d668…` (val, 1500 items, metric key `average`), VMCBench `suyc21/VMCBench` at `ac748b6f…` (dev, 1000), POPE `lmms-lab/POPE` at `4db12766…` (test, 9000), MMVP `lmms-lab-eval/MMVP` at `09a45a5d…` (train, 300), and CV-Bench `nyu-visionx/CV-Bench` at `bc284db5…` (test, 2D and 3D).

## Stage-1 representation probes

A per-row distillation cosine (`distill_cos`) can be high while every image maps to the same collapsed constant, so it does not show that Stage-1 features carry per-image information.
Check per-image structure instead: pool each image's features into one normalized descriptor and require that self-similarity clearly exceeds cross-image similarity, that retrieval top-1 is well above chance, and that self-similarity stays high after subtracting the across-image mean.
The probe scripts that implemented these checks for the encoder-ablation campaign are in tag `pre-cleanup-20261010`; the current Stage-1 probes are listed under "Retrieval and probes" in `devtools/README.md`.
