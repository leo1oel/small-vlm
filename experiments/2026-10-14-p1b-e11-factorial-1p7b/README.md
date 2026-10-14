---
id: 2026-10-14-p1b-e11-factorial-1p7b
title: "[P1b · Gate A] E1.1 1.7B interface x visual-prior factorial"
# proposed -> approved -> running -> results -> done, or abandoned (docs/experiment-workflow.md)
status: proposed
owner: firstmate (svlm-campaign-linear)
# The agent that launches it once approved. The runner:<name> label on the Linear issue wins over this field; empty means tillicum, the captain's own agent (docs/experiment-workflow.md#runners).
runner: seed
question: Does the 0.6B gap decomposition (prior, interface, teacher fidelity) hold at Qwen3-1.7B?
pr: # full https:// URL once the PR is open
# Linear issue (e.g. SMA-12) where the captain discusses and approves; `new --from-linear`, `new --create-linear` or `link` fills it.
linear: SMA-23
# Becomes exp/sma-12-YYYY-MM-DD-slug when linked, so Linear's GitHub integration links the PR.
branch: exp/sma-23-2026-10-14-p1b-e11-factorial-1p7b
# Full SHA the jobs run, recorded at approval. Later commits may only touch experiments/.
commit:
config: exp-campaign-<arm> (one config per arm; the model file follows --size)
launcher: uv run --no-sync python devtools/campaign.py submit <arm> --size 1.7b --seed <n> [--mode smoke|full]
# The cluster profile the jobs run on (docs/clusters/<name>.md); required once launched.
cluster:
# Absolute path on the runner's cluster, normally $VLM_RUNS_ROOT/<id>.
output_root: $VLM_RUNS_ROOT/2026-10-14-p1b-e11-factorial-1p7b
gpu_budget: 5 jobs x 8 GPUs x 2-4 h, about 115 GPU-h for one seed (about 230 with the second seed Gate A may ask for)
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

# [P1b · Gate A] E1.1 1.7B interface x visual-prior factorial

**Phase 1b candidate, gated on Gate A.**
It stays proposed until the captain reads the E1.1 0.6B gap decomposition and funds this item; approving the overall plan did not approve this run.
Runs on the external cluster (runner `seed`); the Linear issue carries `runner:seed`.
Every arm of the comparison runs on that cluster with one slice shape.
Before approval it needs a PR from its `exp/*` branch once the code it names has landed on main, and the runner's smoke evidence on that PR.
Design report: `/gpfs/projects/krishna/jiaweigu/firstmate/data/svlm-paper-exp-design/report.md` (sections cited below); summary: <https://linear.app/leonardo6/document/how-native-are-native-vlms-training-campaign-design-summary-a1125cf6377d>.

## Question and hypothesis

2609.35457 predicts that an encoder-free model's gap shrinks with model size faster than with data, because removing the encoder shifts the optimal allocation toward the decoder.
Repeating the factorial at 1.7B shows whether each term of the decomposition shrinks, stays or grows with size before Phase 2 spends about 3,900 GPU-h on the ladder.

## Design

### Settings shared by every arm

| Setting                   | Value                                                                                                                                                                                                                                                                                                                                                             |
| ------------------------- | ----------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| Language model            | Qwen3-1.7B, pretrained, fully trainable, DDP                                                                                                                                                                                                                                                                                                                      |
| Steps and samples         | 22,667 optimizer steps, about 1.33M image-caption samples; the run reports `samples_seen` and `num_input_tokens_seen`                                                                                                                                                                                                                                             |
| Tokens per step and slice | 8 GPUs (one node) x GA 1 x 8,000 tokens per GPU = 64k tokens per step                                                                                                                                                                                                                                                                                             |
| Optimizer and schedule    | AdamW (0.9, 0.999), weight decay 0, grad clip 1.0; LR 2e-5 for every trainable group; 3% linear warmup (680 steps), cosine to 0 over 22,667 steps                                                                                                                                                                                                                 |
| Precision                 | fp32 master weights for every trainable tensor (towers, connectors, visual experts, language model); bf16 autocast compute                                                                                                                                                                                                                                        |
| Teacher                   | none (CE only)                                                                                                                                                                                                                                                                                                                                                    |
| Data and order            | encoder-recap-clean-v1 (7,046,382 records, the three contaminated records skipped), streamed from Azure `yiming/encoder-recap-clean-v1` (`VLM_RECAP_WDS`); the seed also shifts the stream (`dataset.stream_seed_offset` = seed - 42), so arms with the same seed and slice shape see the identical sample order and seed 42 keeps the order of every earlier run |
| Vision input              | SigLIP2 NaFlex preprocessing, 16-px patches, at most 256 patches per image; the native stem and the SigLIP2 tower get the same pixels and the same token count                                                                                                                                                                                                    |
| Native front end          | linear patch stem without a per-patch LayerNorm; bidirectional attention among an image's own tokens (`image_encoder` mask); 2D mixed MRoPE                                                                                                                                                                                                                       |
| External interface        | tower output -> 2-layer MLP connector -> language model input; tower, connector and language model all trainable                                                                                                                                                                                                                                                  |
| Prompt contract           | plain caption template, EOS terminal, no read token (the ARM-E contract)                                                                                                                                                                                                                                                                                          |
| Throughput levers         | default throughput levers on, `compile_decoder_layers` off, never toggled mid-run                                                                                                                                                                                                                                                                                 |
| Environment               | the `small-vlm-t214` lock (torch 2.14.1, transformers 5.19.0) built from `uv.lock`                                                                                                                                                                                                                                                                                |
| Checkpoints               | milestones outside rotation at 1k, 2.5k, 5k, 10k and 22,667 steps; the final checkpoint and the milestones go back to Azure with `checkpoint_return.py`                                                                                                                                                                                                           |
| Training dynamics         | N7: the COCO-1000 shuffled-image gap at every milestone (`eval_tier_a.sh --milestone`); per-layer text-to-image attention mass and the share of gradient norm on visual parameters are not logged by the current code (to be added, or measured on the returned milestones)                                                                                       |

Every setting matches the 0.6B factorial except the language model and the slice shape (8 GPUs x GA 1 x 8k, still 64k tokens per step).

### Arms

| Arm    | Interface                         | Visual prior and init                                                                                                                                                                                                      | Trainable (fp32 masters) | LR   | Teacher (compute) | Seeds                  | Launcher arm / config            | GPU-h |
| ------ | --------------------------------- | -------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- | ------------------------ | ---- | ----------------- | ---------------------- | -------------------------------- | ----- |
| N-none | inside the backbone: ARM-E        | none: language-copy visual Q/K/V/O, new linear stem                                                                                                                                                                        | LM, visual Q/K/V/O, stem | 2e-5 | none              | 42 (43 if Gate A asks) | `n-none` / `exp-campaign-n-none` | 22    |
| N-dist | inside the backbone: ARM-E        | ImageNet-distilled 1.7B Stage-1: `/gpfs/scrubbed/jiawei/vision-distill-stage1/campaign-siglip2-naflex-imagenet-10ep-visual-attention-copy-layerwise-qwen3-1.7b` (existing, fp32-trained, bf16-computed teacher, layerwise) | LM, visual Q/K/V/O, stem | 2e-5 | none              | 42 (43)                | `n-dist` / `exp-campaign-n-dist` | 22    |
| X-none | external ARM-E-shaped tower + MLP | none: language-copy init, random connector                                                                                                                                                                                 | tower, connector, LM     | 2e-5 | none              | 42 (43)                | `x-none` / `exp-campaign-x-none` | 23    |
| X-dist | external ARM-E tower + MLP        | the same 1.7B Stage-1 checkpoint as N-dist                                                                                                                                                                                 | tower, connector, LM     | 2e-5 | none              | 42 (43)                | `x-dist` / `exp-campaign-x-dist` | 23    |
| X-sig  | external SigLIP2 tower + MLP      | pretrained SigLIP2 `google/siglip2-so400m-patch16-naflex` at `cc24074f717b612951c2dead130904ab9b65a81e`                                                                                                                    | tower, connector, LM     | 2e-5 | none              | 42 (43)                | `x-sig` / `exp-campaign-x-sig`   | 25    |

The 1.7B Stage-1 checkpoint was trained with layerwise supervision, unlike the 0.6B final-only one; see Open settings.

### Evaluation and decision rule

| Setting               | Value                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                |
| --------------------- | ---------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| Checkpoints evaluated | as at 0.6B: full tier A on finals, the lite subset on milestones                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                     |
| Metrics               | with `devtools/eval_tier_a.sh` (summary in `tier_a.json`): COCO-1000 caption-token NLL with shuffle and blank gaps (with-EOS numbers kept for the appendix), ReCap-256 image-use gaps (text-only, gray, shuffled), CAPEval C / P / yes-rate; added by later svlm-campaign-eval-code increments and run on the returned checkpoints from the commit that adds them (recorded in the Log): ImageNet attentive probe per layer and 100-class nearest-centroid probe, POPE object statements (AUROC of the image-conditional log-likelihood ratio), SugarCrepe, zero-shot ImageNet-100 by caption likelihood, geometry (N3 CKA and mutual k-NN, PT5 cosine dispersion, effective dimension, norm spread) |
| CAPEval               | 300 images, `max_new_tokens=2048`, greedy, three judge passes; report the mean, the pass-to-pass spread, captions at the cap and looping captions per arm                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                            |
| Primary metric        | COCO-1000 caption-token NLL on the correct image; key secondaries: COCO-1000 caption-token shuffled-minus-correct gap, ReCap-256 shuffled-minus-image gap, CAPEval P and C                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                           |
| Decision rule         | the same decomposition as at 0.6B; a term counts at 1.7B when it clears twice the 0.6B seed spread (scaled by the 1.7B spread if a second seed runs); the change of each term from 0.6B to 1.7B is the readout Gate B uses to choose N-best and to decide whether X-dist joins the ladder                                                                                                                                                                                                                                                                                                                                                                                                            |
| Statistics            | paired image-level bootstrap (10,000 draws) for every arm difference, two-level for CAPEval (images, then one of the three judge passes); a difference counts only when its CI excludes zero and it exceeds twice the seed spread, and a third seed is added when it falls between one and two seed spreads                                                                                                                                                                                                                                                                                                                                                                                          |

### Cost and placement

| Setting | Value                                                |
| ------- | ---------------------------------------------------- |
| GPU-h   | about 115 (one seed), about 230 (two)                |
| Wall    | 2-4 h, five 8-GPU slices in parallel                 |
| Where   | external cluster, runner `seed`, all on 8-GPU slices |

### Open settings for review

- Seeds: one seed by default, a second if Gate A finds the 0.6B seed spread large.
- N-dist Stage-1: the existing 1.7B checkpoint is layerwise and used a bf16-computed teacher; option b reruns a 1.7B final-only Stage-1 with an fp32 teacher (8 GPUs x about 7 h, about 56 GPU-h) for a recipe matched to 0.6B.
- The 1.7B Stage-1 checkpoint must be uploaded to Azure first (svlm-campaign-data).

### Code status

Pieces marked TBD-in-code are not committed yet; pieces on a sibling branch are named as committed there, and the spec is checked against main before its PR opens.

| Piece                                       | Owner                    | Status                                                           |
| ------------------------------------------- | ------------------------ | ---------------------------------------------------------------- |
| 1.7B arm configs and the 8-GPU slice preset | svlm-campaign-train-code | on branch fm/svlm-campaign-train-code (9e5ad0e), not yet on main |
| tier-A evaluation `devtools/eval_tier_a.sh` | svlm-campaign-eval-code  | on main (6b8e06b)                                                |

## Run

Environment: the external cluster's profile (`docs/clusters/seed.md`, written by runner `seed` with its first PR), venv built from `uv.lock` (torch 2.14.1, transformers 5.19.0), GPU model and count recorded in the profile; submit through `devtools/submit.sh` from a launch checkout at `commit` ([onboarding-external-agent.md](../../docs/onboarding-external-agent.md), steps 10-12); every training arm's command is in [campaign-training.md](../../docs/campaign-training.md).

```bash
ROOT=$VLM_RUNS_ROOT/2026-10-14-p1b-e11-factorial-1p7b; export VLM_LOG_DIR=$ROOT/logs VLM_EXPERIMENT=2026-10-14-p1b-e11-factorial-1p7b
for SEED in 42; do for ARM in n-none n-dist x-none x-dist x-sig; do
  RUN=$ARM-s$SEED; OUT=$ROOT/$ARM/1.7b/s$SEED/cosine
  TRAIN=$(VLM_ARM=$RUN uv run --no-sync python devtools/campaign.py submit $ARM --size 1.7b --seed $SEED --sbatch=--parsable)
  # the final checkpoint's tier A (scores, captions, 3 judge passes, summary), then the milestone subset
  devtools/eval_tier_a.sh $OUT/checkpoint-22667 $ROOT/eval/$RUN --name 2026-10-14-p1b-e11-factorial-1p7b-$RUN --after $TRAIN
  for STEP in 1000 2500 5000 10000; do devtools/eval_tier_a.sh $OUT/checkpoint-$STEP $ROOT/eval/$RUN-$STEP --milestone --after $TRAIN; done
  echo "  - {id: $TRAIN, arm: $RUN, kind: train}"   # with the eval lines eval_tier_a.sh printed
done; done
# smoke before approval: the same submit with --mode smoke (four steps of the full horizon); under a
# one-GPU debug QoS add --gpus 1 --sbatch=--qos=debug; `uv run --no-sync python devtools/campaign.py show <arm> --size 1.7b` prints the plan;
# docs/campaign-training.md documents every arm
```

Smoke check before approval: not run yet; the runner runs it once the code named here is on main and records the job ids here.

## Expected outputs

- Checkpoints: `<output_root>/<arm>/<size>/s<seed>/<schedule>/checkpoint-{0,1000,2500,5000,10000,22667}` (milestones outside rotation), returned to Azure with `checkpoint_return.py upload` (or `RETURN_CHECKPOINTS=1` at the end of the job).
- Logs: `<output_root>/logs/<job name>-<job id>.out`; W&B runs `<id>/<arm>-s<seed>`.
- Evaluation: `<output_root>/eval/<arm>-s<seed>/` (tier A) and `.../judge/pass-{1,2,3}/`, collected into `results/<arm>-s<seed>/` with `experiments.py collect`.

## Evaluation plan

The metrics, checkpoints, primary metric and decision rule are in the Design section's evaluation table, fixed before launch as the workflow requires.
Results use `experiments.py collect` for evaluation outputs and `checkpoint_return.py upload` for checkpoints.

## Results

Filled at the results stage.

## Log

- 2026-10-14: proposed by firstmate (svlm-campaign-linear) from the approved design report (section 14 decisions and the captain's two conditions); code pieces marked TBD-in-code are being built by svlm-campaign-train-code and svlm-campaign-eval-code.
