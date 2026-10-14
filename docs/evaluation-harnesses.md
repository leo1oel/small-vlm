# Evaluation harnesses

This note holds the evaluation details that used to live in `AGENTS.md`, which now links here.
The launchers themselves are indexed in [devtools/README.md](../devtools/README.md#evaluation).

## The campaign suite

The 2026-10 campaign (the "how native are native VLMs" experiments) measures every caption checkpoint and milestone with one command, tier A.

### Tier A

```bash
devtools/eval_tier_a.sh <checkpoint> <eval dir> --name <id>-<arm>   # final checkpoints
devtools/eval_tier_a.sh <checkpoint> <eval dir> --milestone         # training milestones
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

`--milestone` runs one GPU job instead: COCO-1000, ReCap-256, the centroid probe, and the per-layer attention and dispersion of geometry on the first 256 COCO-1000 pairs (the N7 training-dynamics curves: attention mass and image-use gap along training).
Bring the results back with `uv run --no-sync python devtools/experiments.py collect <id> <arm> <eval dir>`; the judge's 8 MB `evaluate.jsonl` per pass stays on the cluster, because `collect` keeps the pass's compact `verdicts.jsonl`, which holds every verdict without the judge's reasoning.

What each measurement is:

| File                                            | Measurement                                                                                                                                                                                                                                                                                                                                                                                                                                                                           | Primary number                                                                                                             |
| ----------------------------------------------- | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- | -------------------------------------------------------------------------------------------------------------------------- |
| `coco1000.json`                                 | COCO-1000 reference NLL with the correct, a shuffled and a blank image (`paper_heldout_score.py`)                                                                                                                                                                                                                                                                                                                                                                                     | caption-token NLL and its shuffled and blank gaps (the EOS target is excluded; with-EOS numbers are kept for the appendix) |
| `recap256.jsonl`                                | ReCap-256 caption NLL with the image, no image, a gray and a shuffled image, and with text-to-image attention blocked (`read_shock_score.py`, fp32)                                                                                                                                                                                                                                                                                                                                   | shuffled minus image NLL per token                                                                                         |
| `judge/pass-<k>/`, `capeval-caption-stats.json` | CAPEval coverage C, precision P and yes-rate over 300 images and 14,965 checklist items                                                                                                                                                                                                                                                                                                                                                                                               | mean over three passes, with a two-level interval                                                                          |
| `likelihood/pope.json`                          | POPE's 9,000 object questions as statements, "The image shows a dog.", scored by log p(statement given the image) minus log p(statement given a gray image)                                                                                                                                                                                                                                                                                                                           | AUROC of present vs absent objects, per split (adversarial is the hardest)                                                 |
| `likelihood/sugarcrepe.json`                    | SugarCrepe's 7,511 positive and hard-negative caption pairs                                                                                                                                                                                                                                                                                                                                                                                                                           | accuracy of preferring the positive caption, per subset                                                                    |
| `likelihood/imagenet100_zeroshot.json`          | 1,000 ImageNet validation images of 100 classes (every tenth synset) against `A photo of a {class}.` for all 100 classes                                                                                                                                                                                                                                                                                                                                                              | top-1 of the total caption log-likelihood (and with the gray-image prior subtracted)                                       |
| `geometry.json`                                 | N3: linear CKA and mutual k-NN between each image layer's pooled image rows (or an external tower's output) and each layer's pooled caption states from a text-only forward, and the FOSCTTM of an unpaired Wasserstein-Procrustes alignment (arXiv 2610.09411); PT5: cosine dispersion ω, effective dimension and norm spread κ of image rows, caption rows and visual messages per layer (arXiv 2610.18598); N7: text-to-image attention mass and message-to-residual RMS per layer | CKA at the reading layers, FOSCTTM, ω and κ against the text rows                                                          |
| `centroid_probe.json`                           | 100-class nearest-centroid accuracy of the mean image row after every layer (50 train and 50 validation images per class)                                                                                                                                                                                                                                                                                                                                                             | best-layer and last-layer accuracy                                                                                         |

Inputs, all under the profile's roots: COCO-1000 (`VLM_COCO1000`), CAPEval and ReCap-256 (`$VLM_BENCHMARKS/CAPEval`, `$VLM_BENCHMARKS/evalset-recap256`, or `RECAP256`), ImageNet (`VLM_IMAGENET`), and the POPE and SugarCrepe sets that `devtools/materialize_eval_sets.py pope sugarcrepe` builds from public pinned sources into `$VLM_BENCHMARKS` ([clusters/data.md](clusters/data.md#evaluation-sets)).
Every likelihood score goes through the checkpoint's own plain template, splice, masks and image RoPE, scores every text token but not the caption terminal, and is checked once per run against the model's own training loss (the `validation` field).
ReCap-256 scores in fp32 as the read-shock scout did, so at 8B it needs a full GPU rather than a MIG slice; submit the GPU jobs with the profile's training partition and `--gpus=1` there.

### Statistics

`devtools/eval_stats.py` implements report section 5.5 and runs on a login node in seconds.
Every arm difference is a paired image-level bootstrap with 10,000 draws: both arms are resampled with the same images, so image difficulty cancels.
CAPEval adds a second level: after resampling images, each sampled image takes the verdicts of one of its judge passes at random, independently per arm, so judge noise widens the interval.
POPE's AUROC resamples images rather than items, because each image carries 18 questions.

```bash
uv run --no-sync python devtools/eval_stats.py compare <eval dir A> <eval dir B> --output diff.json
uv run --no-sync python devtools/eval_stats.py decide --a <A seed 42> <A seed 43> --b <B seed 42> <B seed 43>
```

`compare` reports B minus A with its interval on every measurement both directories hold.
`decide` applies the campaign's rule to the headline metrics of two arms with matched seeds: a difference counts when every seed pair's interval excludes zero on the same side and the mean difference exceeds twice the seed spread (the larger within-arm range over seeds); between one and two seed spreads, add a third seed.

## Caption evaluation (precision-control era)

The 2026-10 experiments before the campaign compared Stage-2 checkpoints on CAPEval and COCO-1000 with one launcher, which tier A now supersedes.
`devtools/eval_precision_control.slurm <checkpoint> <out_dir>` runs both for one checkpoint on a MIG slice: it scores COCO-1000 with `paper_heldout_score.py`, then writes CAPEval captions with `eval_capeval_caption.py` under the MATH SDPA backend with greedy decoding and `--max-new-tokens 1024` (`MAX_NEW_TOKENS`).
`devtools/eval_capeval_judge.slurm` then scores the captions with the GPT judge, reading `CAPTIONS`, `MODEL_NAME` and `OUTPUT_DIR` from the environment and the judge credentials through `vlm_load_secrets` (1Password, else `.env` in the checkout; [running-experiments.md](running-experiments.md#secrets)); it runs `PASSES` (default 3) passes into `OUTPUT_DIR/pass-<k>/`, and older evaluations hold one pass directly in `OUTPUT_DIR`.
Both write provenance next to the outputs (checkpoint hashes, the environment freeze, the torch and CUDA versions, and the commit).
The COCO-1000 `token_weighted_nll` and its gaps score the reference plus its final EOS target, which alone is 18-23% of the NLL because training puts EOS only after long captions (audit 3, section 3.2).
`coco1000.json` therefore also reports `caption_token_weighted_nll`, its gaps and bootstrap interval, and `mean_eos_nll` per condition, computed without that EOS target; the captain chose the caption-token NLL as the primary metric on 2026-10-14, with the with-EOS numbers in an appendix.
A single judge pass moves coverage and precision by about one to two points on identical captions, which is why the judge now runs three passes by default.

## S2 benchmark harness (lmms-eval)

`devtools/s2_bench_eval.slurm` measures a finished chat checkpoint on VMCBench, POPE, MMVP and MMStar through lmms-eval.
It takes only `CKPT` (and an optional `ARM` label, defaulting to the checkpoint's parent directory), because everything that differs between arms is read from the checkpoint's self-describing `config.json`.
The task list and full sets are pinned; set `LIMIT=8` and redirect `OUT_ROOT`, `CAMPAIGN_JSONL` and the Slurm log paths for a smoke run.

The script still carries Hyak-era settings: the `ckpt-all` partition, the `cse-ckpt` account, an `l40s` GPU, and `/gscratch` / `/mmfs1` paths for logs and the Hugging Face dataset cache.
Adapt the partition, account, GPU request and paths before running it on Tillicum.
It derives `REPO` from `SLURM_SUBMIT_DIR`, so submit it from the checkout root.

lmms-eval is pinned to v0.7.2 and installed editable from a source clone at `/gpfs/scrubbed/jiawei/pkgs/lmms-eval` (`[tool.uv.sources]` in `pyproject.toml`), and the script fails when the installed version differs.
It must be editable because lmms-eval packages only `*.yaml`, `*.yml`, `*.json` and `*.txt` data files, so any wheel build drops the extensionless `_default_template_yaml` files that the MMStar and MMVP tasks include.
Set it up once on the eval machine:

```bash
git clone --branch v0.7.2 https://github.com/EvolvingLMMs-Lab/lmms-eval.git /gpfs/scrubbed/jiawei/pkgs/lmms-eval
uv sync --no-group dev --group eval
```

The `eval` group is opt-in and declared as conflicting with `dev` (lmms-eval pins an older wandb), so the eval environment is installed without the dev group.
A non-frozen `uv sync` re-validates every lock source, including this editable path, and fails wherever the clone is absent; elsewhere, sync from the lock with `uv sync --frozen` or `UV_FROZEN=1`, as CI does.
The adapter `vlm.inference.lmms_eval.SmallVLM` implements only `generate_until`, which all four tasks use.

The inference contract is fixed for every arm.
The conversation template comes from `config.conversation_version` and fails loudly if absent, the template owns the system prompt `"You are a helpful assistant."` and task system messages are dropped, decoding uses the task-pinned greedy `generation_kwargs` (do not pass `--gen_kwargs`), and runs use batch size 1, `sdpa` and bf16.
Training-only features (CapPa, caption dropout, auxiliary objectives, distillation teachers) are inert in `generate()`.
The cross-modal mask modes and the routed experts, LoRAs and learnable queries do change the inference graph; they are recorded, not normalized away.

`devtools/s2_collect.py` appends one row per arm and step to `CAMPAIGN_JSONL` (default `${OUT_ROOT}/campaign.jsonl` in the launcher).
Each row carries the metric columns (`S2_VMC` and its four subcategories, `MMStar`, `POPE`, `MMVP`, and `im5`, the item-pooled VMCBench accuracy over the MMStar, ChartQA, RealWorldQA, VizWiz and DocVQA source categories), a fingerprint, and a `leaks` list.
The fingerprint (conversation version, cross-modal mask mode and window, CapPa fraction, expert and LoRA routing, learnable queries, distillation method, image position, image token index) is the anti-contamination check: two rows are a clean head-to-head only when their fingerprints match.
`leaks` names anything that makes a row not comparable, such as an active eval-time cross-modal mask or an lmms-eval version mismatch.
Pinned offline by `tests/test_s2_collect.py`.

With `HF_HUB_OFFLINE=1` the cached dataset snapshot is the revision pin: MMStar `Lin-Chen/MMStar` at `bc98d668…` (val, 1500 items, metric key `average`), VMCBench `suyc21/VMCBench` at `ac748b6f…` (dev, 1000), POPE `lmms-lab/POPE` at `4db12766…` (test, 9000), and MMVP `lmms-lab-eval/MMVP` at `09a45a5d…` (train, 300).

## Stage-1 representation probes

A per-row distillation cosine (`distill_cos`) can be high while every image maps to the same collapsed constant, so it does not show that Stage-1 features carry per-image information.
Check per-image structure instead: pool each image's features into one normalized descriptor and require that self-similarity clearly exceeds cross-image similarity, that retrieval top-1 is well above chance, and that self-similarity stays high after subtracting the across-image mean.
The probe scripts that implemented these checks for the encoder-ablation campaign are in tag `pre-cleanup-20261010`; the current Stage-1 probes are listed under "Retrieval and probes" in `devtools/README.md`.
