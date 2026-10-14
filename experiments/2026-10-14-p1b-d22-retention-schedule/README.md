---
id: 2026-10-14-p1b-d22-retention-schedule
title: "[P1b · Gate A] D2.2 Retention weight and schedule"
# proposed -> approved -> running -> results -> done, or abandoned (docs/experiment-workflow.md)
status: proposed
owner: firstmate (svlm-campaign-linear)
# The agent that launches it once approved. The runner:<name> label on the Linear issue wins over this field; empty means tillicum, the captain's own agent (docs/experiment-workflow.md#runners).
runner: seed
question: Does a retention weight other than 1, or a schedule that stops retaining features late in training, beat constant w = 1?
pr: # full https:// URL once the PR is open
# Linear issue (e.g. SMA-12) where the captain discusses and approves; `new --from-linear`, `new --create-linear` or `link` fills it.
linear: SMA-25
# Becomes exp/sma-12-YYYY-MM-DD-slug when linked, so Linear's GitHub integration links the PR.
branch: exp/sma-25-2026-10-14-p1b-d22-retention-schedule
# Full SHA the jobs run, recorded at approval. Later commits may only touch experiments/.
commit:
config: exp-campaign-<arm>-0.6b (TBD-in-code)
launcher: devtools/train_campaign.slurm <arm> 0.6b <seed> <smoke|full> (TBD-in-code)
# The cluster profile the jobs run on (docs/clusters/<name>.md); required once launched.
cluster:
# Absolute path on the runner's cluster, normally $VLM_RUNS_ROOT/<id>.
output_root: $VLM_RUNS_ROOT/2026-10-14-p1b-d22-retention-schedule
gpu_budget: 4 jobs x 4 GPUs x 3 h, about 45 GPU-h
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

# [P1b · Gate A] D2.2 Retention weight and schedule

**Phase 1b candidate, gated on Gate A.**
It stays proposed until the captain reads the E1.1 0.6B gap decomposition and funds this item; approving the overall plan did not approve this run.
Runs on the external cluster (runner `seed`); the Linear issue carries `runner:seed`.
Every arm of the comparison runs on that cluster with one slice shape.
Before approval it needs a PR from its `exp/*` branch once the code it names has landed on main, and the runner's smoke evidence on that PR.
Design report: `/gpfs/projects/krishna/jiaweigu/firstmate/data/svlm-paper-exp-design/report.md` (sections cited below); summary: <https://linear.app/leonardo6/document/how-native-are-native-vlms-training-campaign-design-summary-a1125cf6377d>.

## Question and hypothesis

Retention competes with caption CE for shared capacity late in training.
An interior optimum, or a decayed schedule that keeps the features early and frees the language model late, would beat constant w = 1 (the D2.1 retention arm).

## Design

### Settings shared by every arm

| Setting                   | Value                                                                                                                                                                                                                                                      |
| ------------------------- | ---------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| Language model            | Qwen3-0.6B, pretrained, fully trainable, DDP                                                                                                                                                                                                               |
| Steps and samples         | 22,667 optimizer steps, about 1.33M image-caption samples; the run reports `samples_seen` and `num_input_tokens_seen`                                                                                                                                      |
| Tokens per step and slice | 4 GPUs (one node) x GA 2 x 8,000 tokens per GPU = 64k tokens per step                                                                                                                                                                                      |
| Optimizer and schedule    | AdamW (0.9, 0.999), weight decay 0, grad clip 1.0; LR 2e-5 for every trainable group; 3% linear warmup (680 steps), cosine to 0 over 22,667 steps                                                                                                          |
| Precision                 | fp32 master weights for every trainable tensor (towers, connectors, visual experts, language model); bf16 autocast compute                                                                                                                                 |
| Teacher                   | SigLIP2 `google/siglip2-so400m-patch16-naflex` at `cc24074f717b612951c2dead130904ab9b65a81e`, frozen, fp32 compute (`trainer.teacher_compute=fp32`)                                                                                                        |
| Data and order            | encoder-recap-clean-v1 (7,046,382 records, the three contaminated records skipped), streamed from Azure `yiming/encoder-recap-clean-v1` (`VLM_RECAP_WDS`); data seed = run seed, so arms with the same seed and slice shape see the identical sample order |
| Vision input              | SigLIP2 NaFlex preprocessing, 16-px patches, at most 256 patches per image; the native stem and the SigLIP2 tower get the same pixels and the same token count                                                                                             |
| Native front end          | linear patch stem without a per-patch LayerNorm; bidirectional attention among an image's own tokens (`image_encoder` mask); 2D mixed MRoPE                                                                                                                |
| Prompt contract           | plain caption template, EOS terminal, no read token (the ARM-E contract)                                                                                                                                                                                   |
| Throughput levers         | default throughput levers on, `compile_decoder_layers` off, never toggled mid-run                                                                                                                                                                          |
| Environment               | the `small-vlm-t214` lock (torch 2.14.1, transformers 5.19.0) built from `uv.lock`                                                                                                                                                                         |
| Checkpoints               | milestones outside rotation at 1k, 2.5k, 5k, 10k and 22,667 steps; the final checkpoint and the milestones go back to Azure with `checkpoint_return.py`                                                                                                    |

### Arms

| Arm              | Interface                  | Visual prior and init                                                                                                                                                                                                                                                                                | Trainable (fp32 masters) | LR   | Teacher (compute)                                                                                                                                                | Seeds | Launcher arm / config (TBD-in-code) | GPU-h |
| ---------------- | -------------------------- | ---------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- | ------------------------ | ---- | ---------------------------------------------------------------------------------------------------------------------------------------------------------------- | ----- | ----------------------------------- | ----- |
| w = 1 (D2.1)     | inside the backbone: ARM-E | ImageNet-distilled Stage-1 `/gpfs/scrubbed/jiawei/vision-distill-stage1/campaign-siglip2-naflex-imagenet-10ep-arm-e-attn-copy/checkpoint-12520` (ARM-E attention-copy, ImageNet 10 epochs, fp32-trained, bf16-computed teacher: label-noise note B3)                                                 | LM, visual Q/K/V/O, stem | 2e-5 | SigLIP2 `google/siglip2-so400m-patch16-naflex` at `cc24074f717b612951c2dead130904ab9b65a81e`, frozen, fp32 compute (`trainer.teacher_compute=fp32`)              | 42    | reused from D2.1                    | 0     |
| w = 0.3          | inside the backbone: ARM-E | ImageNet-distilled Stage-1 `/gpfs/scrubbed/jiawei/vision-distill-stage1/campaign-siglip2-naflex-imagenet-10ep-arm-e-attn-copy/checkpoint-12520` (ARM-E attention-copy, ImageNet 10 epochs, fp32-trained, bf16-computed teacher: label-noise note B3); retention w = 0.3                              | LM, visual Q/K/V/O, stem | 2e-5 | SigLIP2 `google/siglip2-so400m-patch16-naflex` at `cc24074f717b612951c2dead130904ab9b65a81e`, frozen, fp32 compute (`trainer.teacher_compute=fp32`)              | 42    | `ret-w0.3`                          | 12    |
| w = 3            | inside the backbone: ARM-E | ImageNet-distilled Stage-1 `/gpfs/scrubbed/jiawei/vision-distill-stage1/campaign-siglip2-naflex-imagenet-10ep-arm-e-attn-copy/checkpoint-12520` (ARM-E attention-copy, ImageNet 10 epochs, fp32-trained, bf16-computed teacher: label-noise note B3); retention w = 3                                | LM, visual Q/K/V/O, stem | 2e-5 | SigLIP2 `google/siglip2-so400m-patch16-naflex` at `cc24074f717b612951c2dead130904ab9b65a81e`, frozen, fp32 compute (`trainer.teacher_compute=fp32`)              | 42    | `ret-w3`                            | 12    |
| cosine-decayed w | inside the backbone: ARM-E | ImageNet-distilled Stage-1 `/gpfs/scrubbed/jiawei/vision-distill-stage1/campaign-siglip2-naflex-imagenet-10ep-arm-e-attn-copy/checkpoint-12520` (ARM-E attention-copy, ImageNet 10 epochs, fp32-trained, bf16-computed teacher: label-noise note B3); w follows the LR cosine from 1 to 0            | LM, visual Q/K/V/O, stem | 2e-5 | SigLIP2 `google/siglip2-so400m-patch16-naflex` at `cc24074f717b612951c2dead130904ab9b65a81e`, frozen, fp32 compute (`trainer.teacher_compute=fp32`)              | 42    | `ret-cosine`                        | 12    |
| first half only  | inside the backbone: ARM-E | ImageNet-distilled Stage-1 `/gpfs/scrubbed/jiawei/vision-distill-stage1/campaign-siglip2-naflex-imagenet-10ep-arm-e-attn-copy/checkpoint-12520` (ARM-E attention-copy, ImageNet 10 epochs, fp32-trained, bf16-computed teacher: label-noise note B3); w = 1 for steps 0-11,333, then 0 (teacher off) | LM, visual Q/K/V/O, stem | 2e-5 | SigLIP2 `google/siglip2-so400m-patch16-naflex` at `cc24074f717b612951c2dead130904ab9b65a81e`, frozen, fp32 compute (`trainer.teacher_compute=fp32`) (first half) | 42    | `ret-half`                          | 9     |

### Evaluation and decision rule

| Setting               | Value                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                              |
| --------------------- | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------ |
| Checkpoints evaluated | the final checkpoint of every run with the full tier-A suite; the milestones with COCO-1000, ReCap-256 and the nearest-centroid probe                                                                                                                                                                                                                                                                                                                                                                              |
| Metrics               | COCO-1000 caption-token NLL with shuffle and blank gaps (with-EOS numbers kept for the appendix); ReCap-256 image-use gaps (text-only, gray, shuffled); CAPEval C / P / yes-rate; ImageNet attentive probe per layer (final) and 100-class nearest-centroid probe (milestones); POPE object statements (AUROC of the image-conditional log-likelihood ratio); SugarCrepe; zero-shot ImageNet-100 by caption likelihood; geometry (N3 CKA and mutual k-NN, PT5 cosine dispersion, effective dimension, norm spread) |
| CAPEval               | 300 images, `max_new_tokens=2048`, greedy, three judge passes; report the mean, the pass-to-pass spread, captions at the cap and looping captions per arm                                                                                                                                                                                                                                                                                                                                                          |
| Primary metric        | COCO-1000 caption-token NLL on the correct image; key secondaries: COCO-1000 caption-token shuffled-minus-correct gap, ReCap-256 shuffled-minus-image gap, CAPEval P and C                                                                                                                                                                                                                                                                                                                                         |
| Decision rule         | an arm that beats w = 1 on the primary metric by more than twice the E1.1 seed spread gets a second seed (43) and becomes the retention default for N-best; otherwise w = 1 stays                                                                                                                                                                                                                                                                                                                                  |
| Statistics            | paired image-level bootstrap (10,000 draws) for every arm difference, two-level for CAPEval (images, then one of the three judge passes); a difference counts only when its CI excludes zero and it exceeds twice the seed spread, and a third seed is added when it falls between one and two seed spreads                                                                                                                                                                                                        |

### Cost and placement

| Setting | Value                                                                                                         |
| ------- | ------------------------------------------------------------------------------------------------------------- |
| GPU-h   | about 45                                                                                                      |
| Wall    | 2.5-4 h, all runs in parallel                                                                                 |
| Where   | external cluster, runner `seed`, 4-GPU slices like the E1.1 0.6B factorial, so its arms are valid comparators |

### Code status

Names marked TBD-in-code are the planned names; the spec is updated to the landed names before its PR opens.

| Piece                                                               | Owner                    | Status      |
| ------------------------------------------------------------------- | ------------------------ | ----------- |
| retention weight and schedule knobs (constant, cosine, cutoff step) | svlm-campaign-train-code | TBD-in-code |

## Run

Environment: the external cluster's profile (`docs/clusters/seed.md`, written by runner `seed` with its first PR), venv built from `uv.lock` (torch 2.14.1, transformers 5.19.0), GPU model and count recorded in the profile; submit through `devtools/submit.sh` from a launch checkout at `commit` ([onboarding-external-agent.md](../../docs/onboarding-external-agent.md), steps 10-12).

```bash
ROOT=$VLM_RUNS_ROOT/2026-10-14-p1b-d22-retention-schedule; export VLM_LOG_DIR=$ROOT/logs VLM_EXPERIMENT=2026-10-14-p1b-d22-retention-schedule
for SEED in 42; do for ARM in ret-w0.3 ret-w3 ret-cosine ret-half; do
  RUN=$ARM-s$SEED
  TRAIN=$(CAMPAIGN_ROOT=$ROOT VLM_ARM=$RUN devtools/submit.sh train --parsable \
    devtools/train_campaign.slurm $ARM 0.6b $SEED full)
  EVAL=$(devtools/submit.sh eval --parsable --dependency=afterok:$TRAIN \
    devtools/eval_tier_a.slurm $ROOT/$RUN/checkpoint-22667 $ROOT/eval/$RUN)
  JUDGE=$(PASSES=3 CAPTIONS=$ROOT/eval/$RUN/capeval-captions.json MODEL_NAME=2026-10-14-p1b-d22-retention-schedule-$RUN \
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
