---
id: 2026-10-14-p1b-pt2-native-moment-match
title: "[P1b · Gate A] PT2 Closed-form K/V moment matching inside the native backbone"
# proposed -> approved -> running -> results -> done, or abandoned (docs/experiment-workflow.md)
status: proposed
owner: firstmate (svlm-campaign-linear)
# The agent that launches it once approved. The runner:<name> label on the Linear issue wins over this field; empty means tillicum, the captain's own agent (docs/experiment-workflow.md#runners).
runner: seed
question: Does a training-free per-layer K/V moment match (and a PORTAL stem for N-none) give equal or higher final image use, not just a smoother start?
pr: # full https:// URL once the PR is open
# Linear issue (e.g. SMA-12) where the captain discusses and approves; `new --from-linear`, `new --create-linear` or `link` fills it.
linear: SMA-33
# Becomes exp/sma-12-YYYY-MM-DD-slug when linked, so Linear's GitHub integration links the PR.
branch: exp/sma-33-2026-10-14-p1b-pt2-native-moment-match
# Full SHA the jobs run, recorded at approval. Later commits may only touch experiments/.
commit:
config: exp-campaign-<arm> (one config per arm; the model file follows --size)
launcher: uv run --no-sync python devtools/campaign.py submit <arm> --size 0.6b --seed <n> [--mode smoke|full]
# The cluster profile the jobs run on (docs/clusters/<name>.md); required once launched.
cluster:
# Absolute path on the runner's cluster, normally $VLM_RUNS_ROOT/<id>.
output_root: $VLM_RUNS_ROOT/2026-10-14-p1b-pt2-native-moment-match
gpu_budget: 2 jobs x 4 GPUs x 3 h, about 22 GPU-h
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

# [P1b · Gate A] PT2 Closed-form K/V moment matching inside the native backbone

**Phase 1b candidate, gated on Gate A.**
It stays proposed until the captain reads the E1.1 0.6B gap decomposition and funds this item; approving the overall plan did not approve this run.
It also needs the Phase-0 PT1/PT2 step-0 test to have passed for the arms it runs.
Runs on the external cluster (runner `seed`); the Linear issue carries `runner:seed`.
Every arm of the comparison runs on that cluster with one slice shape.
Before approval it needs a PR from its `exp/*` branch once the code it names has landed on main, and the runner's smoke evidence on that PR.
Design report: `/gpfs/projects/krishna/jiaweigu/firstmate/data/svlm-paper-exp-design/report.md` (sections cited below); summary: <https://linear.app/leonardo6/document/how-native-are-native-vlms-training-campaign-design-summary-a1125cf6377d>.

## Question and hypothesis

The native read shock (+8.32 nats/token at step 0) comes entirely from text reading transplanted image K/V; delaying or ramping reading removed it but cost 4-15% of final image use (`2026-10-10-read-shock-control`).
A moment match removes the distribution mismatch without blocking reading.

## Design

### Settings shared by every arm

| Setting                   | Value                                                                                                                                                                                                                                                                                                                                                             |
| ------------------------- | ----------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| Language model            | Qwen3-0.6B, pretrained, fully trainable, DDP                                                                                                                                                                                                                                                                                                                      |
| Steps and samples         | 22,667 optimizer steps, about 1.33M image-caption samples; the run reports `samples_seen` and `num_input_tokens_seen`                                                                                                                                                                                                                                             |
| Tokens per step and slice | 4 GPUs (one node) x GA 2 x 8,000 tokens per GPU = 64k tokens per step                                                                                                                                                                                                                                                                                             |
| Optimizer and schedule    | AdamW (0.9, 0.999), weight decay 0, grad clip 1.0; LR 2e-5 for every trainable group; 3% linear warmup (680 steps), cosine to 0 over 22,667 steps                                                                                                                                                                                                                 |
| Precision                 | fp32 master weights for every trainable tensor (towers, connectors, visual experts, language model); bf16 autocast compute                                                                                                                                                                                                                                        |
| Teacher                   | none (CE only)                                                                                                                                                                                                                                                                                                                                                    |
| Data and order            | encoder-recap-clean-v1 (7,046,382 records, the three contaminated records skipped), streamed from Azure `yiming/encoder-recap-clean-v1` (`VLM_RECAP_WDS`); the seed also shifts the stream (`dataset.stream_seed_offset` = seed - 42), so arms with the same seed and slice shape see the identical sample order and seed 42 keeps the order of every earlier run |
| Vision input              | SigLIP2 NaFlex preprocessing, 16-px patches, at most 256 patches per image; the native stem and the SigLIP2 tower get the same pixels and the same token count                                                                                                                                                                                                    |
| Native front end          | linear patch stem without a per-patch LayerNorm; bidirectional attention among an image's own tokens (`image_encoder` mask); 2D mixed MRoPE                                                                                                                                                                                                                       |
| Prompt contract           | plain caption template, EOS terminal, no read token (the ARM-E contract)                                                                                                                                                                                                                                                                                          |
| Throughput levers         | default throughput levers on, `compile_decoder_layers` off, never toggled mid-run                                                                                                                                                                                                                                                                                 |
| Environment               | the `small-vlm-t214` lock (torch 2.14.1, transformers 5.19.0) built from `uv.lock`                                                                                                                                                                                                                                                                                |
| Checkpoints               | milestones outside rotation at 1k, 2.5k, 5k, 10k and 22,667 steps; the final checkpoint and the milestones go back to Azure with `checkpoint_return.py`                                                                                                                                                                                                           |

### Arms

| Arm                              | Interface                  | Visual prior and init                                                                                                                                                                                                                                                                                                                                | Trainable (fp32 masters) | LR   | Teacher (compute) | Seeds | Launcher arm / config | GPU-h |
| -------------------------------- | -------------------------- | ---------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- | ------------------------ | ---- | ----------------- | ----- | --------------------- | ----- |
| N-dist + K/V match               | inside the backbone: ARM-E | ImageNet-distilled Stage-1 `/gpfs/scrubbed/jiawei/vision-distill-stage1/campaign-siglip2-naflex-imagenet-10ep-arm-e-attn-copy/checkpoint-12520` (ARM-E attention-copy, ImageNet 10 epochs, fp32-trained, bf16-computed teacher: label-noise note B3); visual K and V projections affinely matched per layer and KV head to the text rows' statistics | LM, visual Q/K/V/O, stem | 2e-5 | none              | 42    | `pt2-n-dist`          | 11    |
| N-none + K/V match + PORTAL stem | inside the backbone: ARM-E | none: language-copy visual Q/K/V/O, new linear stem; stem in closed form to the input-embedding statistics; K/V match                                                                                                                                                                                                                                | LM, visual Q/K/V/O, stem | 2e-5 | none              | 42    | `pt2-n-none`          | 11    |

### Evaluation and decision rule

| Setting               | Value                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                |
| --------------------- | ---------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| Checkpoints evaluated | the final checkpoint of every run with the full tier-A suite; the milestones with the `--milestone` subset (COCO-1000 and ReCap-256)                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                 |
| Metrics               | with `devtools/eval_tier_a.sh` (summary in `tier_a.json`): COCO-1000 caption-token NLL with shuffle and blank gaps (with-EOS numbers kept for the appendix), ReCap-256 image-use gaps (text-only, gray, shuffled), CAPEval C / P / yes-rate; added by later svlm-campaign-eval-code increments and run on the returned checkpoints from the commit that adds them (recorded in the Log): ImageNet attentive probe per layer and 100-class nearest-centroid probe, POPE object statements (AUROC of the image-conditional log-likelihood ratio), SugarCrepe, zero-shot ImageNet-100 by caption likelihood, geometry (N3 CKA and mutual k-NN, PT5 cosine dispersion, effective dimension, norm spread) |
| CAPEval               | 300 images, `max_new_tokens=2048`, greedy, three judge passes; report the mean, the pass-to-pass spread, captions at the cap and looping captions per arm                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                            |
| Primary metric        | ReCap-256 shuffled-minus-image gap at the final step; secondaries: E1.1's metrics and the step-0 to 1k trajectory                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                    |
| Decision rule         | success means equal or higher final ReCap-256 image use than the E1.1 counterpart (seed 42, read against the E1.1 seed spread); a smoother start with lower final image use counts as failure, as in the read-shock control                                                                                                                                                                                                                                                                                                                                                                                                                                                                          |
| Statistics            | paired image-level bootstrap (10,000 draws) for every arm difference, two-level for CAPEval (images, then one of the three judge passes); a difference counts only when its CI excludes zero and it exceeds twice the seed spread, and a third seed is added when it falls between one and two seed spreads                                                                                                                                                                                                                                                                                                                                                                                          |

### Cost and placement

| Setting | Value                                                                                                         |
| ------- | ------------------------------------------------------------------------------------------------------------- |
| GPU-h   | about 22                                                                                                      |
| Wall    | 2.5-4 h, all runs in parallel                                                                                 |
| Where   | external cluster, runner `seed`, 4-GPU slices like the E1.1 0.6B factorial, so its arms are valid comparators |

### Code status

Pieces marked TBD-in-code are not committed yet; pieces on a sibling branch are named as committed there, and the spec is checked against main before its PR opens.

| Piece                                | Owner                    | Status                                                           |
| ------------------------------------ | ------------------------ | ---------------------------------------------------------------- |
| PT2 K/V moment match and PORTAL stem | svlm-campaign-train-code | on branch fm/svlm-campaign-train-code (9e5ad0e), not yet on main |

## Run

Environment: the external cluster's profile (`docs/clusters/seed.md`, written by runner `seed` with its first PR), venv built from `uv.lock` (torch 2.14.1, transformers 5.19.0), GPU model and count recorded in the profile; submit through `devtools/submit.sh` from a launch checkout at `commit` ([onboarding-external-agent.md](../../docs/onboarding-external-agent.md), steps 10-12); every training arm's command is in [campaign-training.md](../../docs/campaign-training.md).

```bash
ROOT=$VLM_RUNS_ROOT/2026-10-14-p1b-pt2-native-moment-match; export VLM_LOG_DIR=$ROOT/logs VLM_EXPERIMENT=2026-10-14-p1b-pt2-native-moment-match; mkdir -p $ROOT/init
for SEED in 42; do
  INIT=$ROOT/init/pt2-n-dist-s$SEED.safetensors
  PORTAL=$(uv run --no-sync python devtools/campaign.py portal pt2-n-dist --size 0.6b --seed $SEED --target kv --out $INIT --sbatch=--parsable)
  TRAIN=$(VLM_ARM=pt2-n-dist-s$SEED uv run --no-sync python devtools/campaign.py submit pt2-n-dist --size 0.6b --seed $SEED --init-state $INIT \
    --sbatch=--parsable --sbatch=--dependency=afterok:$PORTAL); echo "  - {id: $TRAIN, arm: pt2-n-dist-s$SEED, kind: train}";
done
for SEED in 42; do
  INIT=$ROOT/init/pt2-n-none-s$SEED.safetensors
  PORTAL=$(uv run --no-sync python devtools/campaign.py portal pt2-n-none --size 0.6b --seed $SEED --target stem-kv --out $INIT --sbatch=--parsable)
  TRAIN=$(VLM_ARM=pt2-n-none-s$SEED uv run --no-sync python devtools/campaign.py submit pt2-n-none --size 0.6b --seed $SEED --init-state $INIT \
    --sbatch=--parsable --sbatch=--dependency=afterok:$PORTAL); echo "  - {id: $TRAIN, arm: pt2-n-none-s$SEED, kind: train}";
done
# then `devtools/eval_tier_a.sh <final checkpoint> $ROOT/eval/<run> --name 2026-10-14-p1b-pt2-native-moment-match-<run> --after $TRAIN` per run, as in E1.1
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
