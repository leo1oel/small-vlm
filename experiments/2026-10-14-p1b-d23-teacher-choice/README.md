---
id: 2026-10-14-p1b-d23-teacher-choice
title: "[P1b · Gate A] D2.3 Distillation teacher: SigLIP2 vs DINOv3 vs both"
# proposed -> approved -> running -> results -> done, or abandoned (docs/experiment-workflow.md)
status: proposed
owner: firstmate (svlm-campaign-linear)
# The agent that launches it once approved. The runner:<name> label on the Linear issue wins over this field; empty means tillicum, the captain's own agent (docs/experiment-workflow.md#runners).
runner: seed
question: At equal ImageNet probe accuracy, do language-aligned (SigLIP2) distillation targets give a native model more readable features and higher image use than self-supervised (DINOv3) targets?
pr: # full https:// URL once the PR is open
# Linear issue (e.g. SMA-12) where the captain discusses and approves; `new --from-linear`, `new --create-linear` or `link` fills it.
linear: SMA-26
# Becomes exp/sma-12-YYYY-MM-DD-slug when linked, so Linear's GitHub integration links the PR.
branch: exp/sma-26-2026-10-14-p1b-d23-teacher-choice
# Full SHA the jobs run, recorded at approval. Later commits may only touch experiments/.
commit:
config: exp-campaign-<arm>-0.6b (TBD-in-code)
launcher: devtools/train_campaign.slurm <arm> 0.6b <seed> <smoke|full> (TBD-in-code)
# The cluster profile the jobs run on (docs/clusters/<name>.md); required once launched.
cluster:
# Absolute path on the runner's cluster, normally $VLM_RUNS_ROOT/<id>.
output_root: $VLM_RUNS_ROOT/2026-10-14-p1b-d23-teacher-choice
gpu_budget: 3 Stage-1 jobs x 4 GPUs x 6-7 h, then 3 Stage-2 jobs x 4 GPUs x 3 h, about 110 GPU-h
# The Slurm jobs (or, off Slurm, launch ids) whose completion finishes the run; move superseded jobs to the Log.
jobs: []
#  - {id: 123456, arm: baseline, kind: train}
result: # one line, filled at the results stage
# Checkpoints the runner uploads to Azure for later analysis (devtools/checkpoint_return.py): always the final one of every run, plus these steps; optimizer: true adds optimizer and resume state.
return_checkpoints: {steps: [1000, 2500, 5000, 10000], optimizer: false}
# W&B (project small-vlm, group = id; runs are named <id>/<arm>): `experiments.py wandb <id>` and `sync` fill runs with each arm's run URL; report is an optional W&B report URL.
wandb:
  runs: {}
  report:
---

# [P1b · Gate A] D2.3 Distillation teacher: SigLIP2 vs DINOv3 vs both

**Phase 1b candidate, gated on Gate A.**
It stays proposed until the captain reads the E1.1 0.6B gap decomposition and funds this item; approving the overall plan did not approve this run.
Runs on the external cluster (runner `seed`); the Linear issue carries `runner:seed`.
Every arm of the comparison runs on that cluster with one slice shape.
Before approval it needs a PR from its `exp/*` branch once the code it names has landed on main, and the runner's smoke evidence on that PR.
Design report: `/gpfs/projects/krishna/jiaweigu/firstmate/data/svlm-paper-exp-design/report.md` (sections cited below); summary: <https://linear.app/leonardo6/document/how-native-are-native-vlms-training-campaign-design-summary-a1125cf6377d>.

## Question and hypothesis

2610.09411 predicts that a language-aligned teacher yields features closer to the language model's geometry, so more readable at equal probe accuracy.
If DINOv3-distilled natives read as well, geometry is not the issue.
Funded at Gate A only if N3 (Phase 0) shows a geometry difference between the two targets.
Per the captain's decision on teacher precision (SMA-4), every Stage-1 here uses an fp32-computed teacher, including a rerun of the SigLIP2 baseline.

## Design

### Settings shared by every arm

| Setting                   | Value                                                                                                                                                                                                                                                      |
| ------------------------- | ---------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| Language model            | Qwen3-0.6B, pretrained, fully trainable, DDP                                                                                                                                                                                                               |
| Steps and samples         | 22,667 optimizer steps, about 1.33M image-caption samples; the run reports `samples_seen` and `num_input_tokens_seen`                                                                                                                                      |
| Tokens per step and slice | 4 GPUs (one node) x GA 2 x 8,000 tokens per GPU = 64k tokens per step                                                                                                                                                                                      |
| Optimizer and schedule    | AdamW (0.9, 0.999), weight decay 0, grad clip 1.0; LR 2e-5 for every trainable group; 3% linear warmup (680 steps), cosine to 0 over 22,667 steps                                                                                                          |
| Precision                 | fp32 master weights for every trainable tensor (towers, connectors, visual experts, language model); bf16 autocast compute                                                                                                                                 |
| Teacher                   | none (CE only)                                                                                                                                                                                                                                             |
| Data and order            | encoder-recap-clean-v1 (7,046,382 records, the three contaminated records skipped), streamed from Azure `yiming/encoder-recap-clean-v1` (`VLM_RECAP_WDS`); data seed = run seed, so arms with the same seed and slice shape see the identical sample order |
| Vision input              | SigLIP2 NaFlex preprocessing, 16-px patches, at most 256 patches per image; the native stem and the SigLIP2 tower get the same pixels and the same token count                                                                                             |
| Native front end          | linear patch stem without a per-patch LayerNorm; bidirectional attention among an image's own tokens (`image_encoder` mask); 2D mixed MRoPE                                                                                                                |
| Prompt contract           | plain caption template, EOS terminal, no read token (the ARM-E contract)                                                                                                                                                                                   |
| Throughput levers         | default throughput levers on, `compile_decoder_layers` off, never toggled mid-run                                                                                                                                                                          |
| Environment               | the `small-vlm-t214` lock (torch 2.14.1, transformers 5.19.0) built from `uv.lock`                                                                                                                                                                         |
| Checkpoints               | milestones outside rotation at 1k, 2.5k, 5k, 10k and 22,667 steps; the final checkpoint and the milestones go back to Azure with `checkpoint_return.py`                                                                                                    |
| Stage-1                   | ImageNet-1k train, 10 epochs (12,520 steps at the existing batch), the existing ARM-E attention-copy recipe, fp32 student, seed 42, 4 GPUs                                                                                                                 |

### Arms

| Arm           | Interface                  | Visual prior and init                                                 | Trainable (fp32 masters) | LR   | Teacher (compute)                                                                                                 | Seeds | Launcher arm / config (TBD-in-code) | GPU-h   |
| ------------- | -------------------------- | --------------------------------------------------------------------- | ------------------------ | ---- | ----------------------------------------------------------------------------------------------------------------- | ----- | ----------------------------------- | ------- |
| S1-sig -> CE  | inside the backbone: ARM-E | Stage-1 ARM-E, SigLIP2 target, fp32 teacher (rerun)                   | LM, visual Q/K/V/O, stem | 2e-5 | Stage-1: `google/siglip2-so400m-patch16-naflex` at `cc24074f717b612951c2dead130904ab9b65a81e` fp32; Stage-2: none | 42    | `d23-sig` (Stage-1 + Stage-2)       | 24 + 11 |
| S1-dino -> CE | inside the backbone: ARM-E | Stage-1 ARM-E, DINOv3 ViT-L/16 target, fp32 teacher                   | LM, visual Q/K/V/O, stem | 2e-5 | Stage-1: DINOv3 fp32; Stage-2: none                                                                               | 42    | `d23-dino`                          | 24 + 11 |
| S1-both -> CE | inside the backbone: ARM-E | Stage-1 ARM-E, both targets (two heads, equal weights), fp32 teachers | LM, visual Q/K/V/O, stem | 2e-5 | Stage-1: both fp32; Stage-2: none                                                                                 | 42    | `d23-both`                          | 28 + 11 |

### Evaluation and decision rule

| Setting               | Value                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                              |
| --------------------- | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------ |
| Checkpoints evaluated | the final checkpoint of every run with the full tier-A suite; the milestones with COCO-1000, ReCap-256 and the nearest-centroid probe                                                                                                                                                                                                                                                                                                                                                                              |
| Metrics               | COCO-1000 caption-token NLL with shuffle and blank gaps (with-EOS numbers kept for the appendix); ReCap-256 image-use gaps (text-only, gray, shuffled); CAPEval C / P / yes-rate; ImageNet attentive probe per layer (final) and 100-class nearest-centroid probe (milestones); POPE object statements (AUROC of the image-conditional log-likelihood ratio); SugarCrepe; zero-shot ImageNet-100 by caption likelihood; geometry (N3 CKA and mutual k-NN, PT5 cosine dispersion, effective dimension, norm spread) |
| CAPEval               | 300 images, `max_new_tokens=2048`, greedy, three judge passes; report the mean, the pass-to-pass spread, captions at the cap and looping captions per arm                                                                                                                                                                                                                                                                                                                                                          |
| Primary metric        | ReCap-256 shuffled-minus-image gap and COCO-1000 caption-token NLL of the Stage-2 models, read against their Stage-1 ImageNet probe accuracy; N3 CKA as the mechanism                                                                                                                                                                                                                                                                                                                                              |
| Decision rule         | with ImageNet attentive-probe accuracy within 1 point between S1-sig and S1-dino, a higher image-use gap and caption-token NLL for S1-sig beyond twice the seed spread supports the readability account; similar image use says the target's geometry does not matter                                                                                                                                                                                                                                              |
| Statistics            | paired image-level bootstrap (10,000 draws) for every arm difference, two-level for CAPEval (images, then one of the three judge passes); a difference counts only when its CI excludes zero and it exceeds twice the seed spread, and a third seed is added when it falls between one and two seed spreads                                                                                                                                                                                                        |

### Cost and placement

| Setting | Value                                                                                                         |
| ------- | ------------------------------------------------------------------------------------------------------------- |
| GPU-h   | about 110 (3 Stage-1 x 24-28, 3 Stage-2 x 11)                                                                 |
| Wall    | 6-7 h Stage-1 then 3 h Stage-2                                                                                |
| Where   | external cluster, runner `seed`, 4-GPU slices like the E1.1 0.6B factorial, so its arms are valid comparators |

### Open settings for review

- The report counted 2 Stage-1 runs (about 90 GPU-h); three are needed for SigLIP2, DINOv3 and both, unless the multi-teacher arm is dropped.
- DINOv3 weights are gated on Hugging Face and not cached; proposed `facebook/dinov3-vitl16-pretrain-lvd1689m` (16-px patches) if access is granted.
- Stage-1 on the external cluster needs its own licensed ImageNet-1k copy; otherwise the Stage-1 jobs run on Tillicum and only Stage-2 is external.

### Code status

Names marked TBD-in-code are the planned names; the spec is updated to the landed names before its PR opens.

| Piece                                                                 | Owner                    | Status      |
| --------------------------------------------------------------------- | ------------------------ | ----------- |
| Stage-1 with fp32 teacher compute and a DINOv3 / multi-teacher target | svlm-campaign-train-code | TBD-in-code |
| Stage-1 slice preset and Stage-1 -> Stage-2 chaining                  | svlm-campaign-train-code | TBD-in-code |

## Run

Environment: the external cluster's profile (`docs/clusters/seed.md`, written by runner `seed` with its first PR), venv built from `uv.lock` (torch 2.14.1, transformers 5.19.0), GPU model and count recorded in the profile; submit through `devtools/submit.sh` from a launch checkout at `commit` ([onboarding-external-agent.md](../../docs/onboarding-external-agent.md), steps 10-12).

```bash
ROOT=$VLM_RUNS_ROOT/2026-10-14-p1b-d23-teacher-choice; export VLM_LOG_DIR=$ROOT/logs VLM_EXPERIMENT=2026-10-14-p1b-d23-teacher-choice
for SEED in 42; do for ARM in d23-sig d23-dino d23-both; do
  RUN=$ARM-s$SEED
  TRAIN=$(CAMPAIGN_ROOT=$ROOT VLM_ARM=$RUN devtools/submit.sh train --parsable \
    devtools/train_campaign.slurm $ARM 0.6b $SEED full)
  EVAL=$(devtools/submit.sh eval --parsable --dependency=afterok:$TRAIN \
    devtools/eval_tier_a.slurm $ROOT/$RUN/checkpoint-22667 $ROOT/eval/$RUN)
  JUDGE=$(PASSES=3 CAPTIONS=$ROOT/eval/$RUN/capeval-captions.json MODEL_NAME=2026-10-14-p1b-d23-teacher-choice-$RUN \
    OUTPUT_DIR=$ROOT/eval/$RUN/judge devtools/submit.sh api --parsable --dependency=afterok:$EVAL devtools/eval_capeval_judge.slurm)
  echo "  - {id: $TRAIN, arm: $RUN, kind: train}"; echo "  - {id: $EVAL, arm: $RUN, kind: eval}"; echo "  - {id: $JUDGE, arm: $RUN, kind: judge}"
done; done
# smoke before approval: the same launcher with `smoke` (four steps of the full horizon), NPROC=1 --gpus=1 on a short QoS
```

Smoke check before approval: not run yet; it runs once the TBD-in-code pieces land.

## Expected outputs

- Checkpoints: `<output_root>/<arm>-s<seed>/checkpoint-{1000,2500,5000,10000,22667}` (milestones outside rotation), returned to Azure with `checkpoint_return.py upload`.
- Logs: `<output_root>/logs/<job name>-<job id>.out`; W&B runs `<id>/<arm>-s<seed>`.
- Evaluation: `<output_root>/eval/<arm>-s<seed>/` (tier A) and `.../judge/pass-{1,2,3}/`, collected into `results/<arm>-s<seed>/` with `experiments.py collect`.

## Evaluation plan

The metrics, checkpoints, primary metric and decision rule are in the Design section's evaluation table, fixed before launch as the workflow requires.
Results use `experiments.py collect` for evaluation outputs and `checkpoint_return.py upload` for checkpoints.

## Results

Filled at the results stage.

## Log

- 2026-10-14: proposed by firstmate (svlm-campaign-linear) from the approved design report (section 14 decisions and the captain's two conditions); code pieces marked TBD-in-code are being built by svlm-campaign-train-code and svlm-campaign-eval-code.
