---
id: 2026-10-14-p1b-pt3-alignment-saturation
title: "[P1b · Gate A] PT3 Does alignment saturate early for encoder arms but not for native arms?"
# proposed -> approved -> running -> results -> done, or abandoned (docs/experiment-workflow.md)
status: proposed
owner: firstmate (svlm-campaign-linear)
# The agent that launches it once approved. The runner:<name> label on the Linear issue wins over this field; empty means tillicum, the captain's own agent (docs/experiment-workflow.md#runners).
runner: seed
question: On LLaVA-ReCap-558K fractions, does X-sig's image use plateau by 10-20% of the data while N-dist keeps improving?
pr: # full https:// URL once the PR is open
# Linear issue (e.g. SMA-12) where the captain discusses and approves; `new --from-linear`, `new --create-linear` or `link` fills it.
linear: SMA-34
# Becomes exp/sma-12-YYYY-MM-DD-slug when linked, so Linear's GitHub integration links the PR.
branch: exp/sma-34-2026-10-14-p1b-pt3-alignment-saturation
# Full SHA the jobs run, recorded at approval. Later commits may only touch experiments/.
commit:
config: exp-campaign-<arm> (one config per arm; the model file follows --size)
launcher: uv run --no-sync python devtools/campaign.py submit <arm> --size 0.6b --seed <n> [--mode smoke|full]
# The cluster profile the jobs run on (docs/clusters/<name>.md); required once launched.
cluster:
# Absolute path on the runner's cluster, normally $VLM_RUNS_ROOT/<id>.
output_root: $VLM_RUNS_ROOT/2026-10-14-p1b-pt3-alignment-saturation
gpu_budget: 8 jobs x 4 GPUs x 0.3-2.5 h, about 25 GPU-h
# The Slurm jobs (or, off Slurm, launch ids) whose completion finishes the run; move superseded jobs to the Log.
jobs: []
#  - {id: 123456, arm: baseline, kind: train}
result: # one line, filled at the results stage
# Checkpoints the runner uploads to Azure for later analysis (devtools/checkpoint_return.py): always the final one of every run, plus these steps; optimizer: true adds optimizer and resume state.
return_checkpoints: {steps: [], optimizer: false}
# W&B (project small-vlm, group = id; runs are named <id>/<arm>): `experiments.py wandb <id>` and `sync` fill runs with each arm's run URL; report is an optional W&B report URL.
wandb:
  runs: {}
  report:
---

# [P1b · Gate A] PT3 Does alignment saturate early for encoder arms but not for native arms?

**Phase 1b candidate, gated on Gate A.**
It stays proposed until the captain reads the E1.1 0.6B gap decomposition and funds this item; approving the overall plan did not approve this run.
Runs on the external cluster (runner `seed`); the Linear issue carries `runner:seed`.
Every arm of the comparison runs on that cluster with one slice shape.
Before approval it needs a PR from its `exp/*` branch once the code it names has landed on main, and the runner's smoke evidence on that PR.
Design report: `/gpfs/projects/krishna/jiaweigu/firstmate/data/svlm-paper-exp-design/report.md` (sections cited below); summary: <https://linear.app/leonardo6/document/how-native-are-native-vlms-training-campaign-design-summary-a1125cf6377d>.

## Question and hypothesis

2610.18598 found projector alignment saturates with 10-20% of 558k pairs.
Under H\*, X-sig saturates early (its connection is coarse alignment) and N-dist keeps improving (it is still learning a representation).
A second readout comes free from E1.2's WSD cooldown branches (0.05M-1.33M samples).

## Design

### Settings shared by every arm

| Setting                   | Value                                                                                                                                                                                                                                                                                              |
| ------------------------- | -------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| Language model            | Qwen3-0.6B, pretrained, fully trainable, DDP                                                                                                                                                                                                                                                       |
| Steps and samples         | one epoch over each fraction of ReCap-558K (55.8k, 111.6k, 223k, 558k samples)                                                                                                                                                                                                                     |
| Tokens per step and slice | 4 GPUs (one node) x GA 2 x 8,000 tokens per GPU = 64k tokens per step                                                                                                                                                                                                                              |
| Optimizer and schedule    | AdamW (0.9, 0.999), weight decay 0, clip 1.0; LR 2e-5; 3% warmup, cosine over each run's own length                                                                                                                                                                                                |
| Precision                 | fp32 master weights for every trainable tensor (towers, connectors, visual experts, language model); bf16 autocast compute                                                                                                                                                                         |
| Teacher                   | none (CE only)                                                                                                                                                                                                                                                                                     |
| Data and order            | LLaVA-ReCap-558K (`lmms-lab/LLaVA-ReCap-558K` at `ea976d30`; 558,072 records after dropping 56 empty captions; LCS-558K images, research-reproduction terms), staged on Azure in encoder-recap's layout: `VLM_RECAP558K_WDS=yiming/llava-recap-558k`; nested prefix fractions of the seed-42 order |
| Vision input              | SigLIP2 NaFlex preprocessing, 16-px patches, at most 256 patches per image; the native stem and the SigLIP2 tower get the same pixels and the same token count                                                                                                                                     |
| Native front end          | linear patch stem without a per-patch LayerNorm; bidirectional attention among an image's own tokens (`image_encoder` mask); 2D mixed MRoPE                                                                                                                                                        |
| External interface        | tower output -> 2-layer MLP connector -> language model input; tower, connector and language model all trainable                                                                                                                                                                                   |
| Prompt contract           | plain caption template, EOS terminal, no read token (the ARM-E contract)                                                                                                                                                                                                                           |
| Throughput levers         | default throughput levers on, `compile_decoder_layers` off, never toggled mid-run                                                                                                                                                                                                                  |
| Environment               | the `small-vlm-t214` lock (torch 2.14.1, transformers 5.19.0) built from `uv.lock`                                                                                                                                                                                                                 |
| Checkpoints               | final checkpoint of each run, returned to Azure                                                                                                                                                                                                                                                    |

### Arms

| Arm                   | Interface                  | Visual prior and init                                                                                                                                                                                                                                | Trainable (fp32 masters) | LR   | Teacher (compute) | Seeds | Launcher arm / config        | GPU-h            |
| --------------------- | -------------------------- | ---------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- | ------------------------ | ---- | ----------------- | ----- | ---------------------------- | ---------------- |
| X-sig, 10/20/40/100%  | external SigLIP2 + MLP     | pretrained SigLIP2, random connector                                                                                                                                                                                                                 | tower, connector, LM     | 2e-5 | none              | 42    | `pt3-x-sig --max-steps <f>`  | 4 runs, about 13 |
| N-dist, 10/20/40/100% | inside the backbone: ARM-E | ImageNet-distilled Stage-1 `/gpfs/scrubbed/jiawei/vision-distill-stage1/campaign-siglip2-naflex-imagenet-10ep-arm-e-attn-copy/checkpoint-12520` (ARM-E attention-copy, ImageNet 10 epochs, fp32-trained, bf16-computed teacher: label-noise note B3) | LM, visual Q/K/V/O, stem | 2e-5 | none              | 42    | `pt3-n-dist --max-steps <f>` | 4 runs, about 12 |

### Evaluation and decision rule

| Setting               | Value                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                |
| --------------------- | ---------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| Checkpoints evaluated | the final checkpoint of every run with the full tier-A suite; the milestones with the `--milestone` subset (COCO-1000 and ReCap-256)                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                 |
| Metrics               | with `devtools/eval_tier_a.sh` (summary in `tier_a.json`): COCO-1000 caption-token NLL with shuffle and blank gaps (with-EOS numbers kept for the appendix), ReCap-256 image-use gaps (text-only, gray, shuffled), CAPEval C / P / yes-rate; added by later svlm-campaign-eval-code increments and run on the returned checkpoints from the commit that adds them (recorded in the Log): ImageNet attentive probe per layer and 100-class nearest-centroid probe, POPE object statements (AUROC of the image-conditional log-likelihood ratio), SugarCrepe, zero-shot ImageNet-100 by caption likelihood, geometry (N3 CKA and mutual k-NN, PT5 cosine dispersion, effective dimension, norm spread) |
| CAPEval               | 300 images, `max_new_tokens=2048`, greedy, three judge passes; report the mean, the pass-to-pass spread, captions at the cap and looping captions per arm                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                            |
| Primary metric        | ReCap-256 shuffled-minus-image gap and COCO-1000 caption-token NLL against the fraction                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                              |
| Decision rule         | a plateau is the smallest fraction whose image use is within the bootstrap CI of the 100% run; X-sig plateauing at 20% or less while N-dist's image use still rises between 40% and 100% supports H\*                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                |
| Statistics            | paired image-level bootstrap (10,000 draws) for every arm difference, two-level for CAPEval (images, then one of the three judge passes); a difference counts only when its CI excludes zero and it exceeds twice the seed spread, and a third seed is added when it falls between one and two seed spreads                                                                                                                                                                                                                                                                                                                                                                                          |

### Cost and placement

| Setting | Value                                                                                                         |
| ------- | ------------------------------------------------------------------------------------------------------------- |
| GPU-h   | about 25                                                                                                      |
| Wall    | 0.3-2.5 h                                                                                                     |
| Where   | external cluster, runner `seed`, 4-GPU slices like the E1.1 0.6B factorial, so its arms are valid comparators |

### Open settings for review

- One epoch per fraction (about 950, 1,900, 3,800 and 9,500 steps at about 59 samples per step; the true count depends on ReCap caption lengths), cosine over each run's own length with 3% warmup.
- Keep ReCap-118K out of training: it is COCO train2017, which overlaps COCO-1000.

### Code status

Pieces marked TBD-in-code are not committed yet; pieces on a sibling branch are named as committed there, and the spec is checked against main before its PR opens.

| Piece                                                                                            | Owner                    | Status                                                           |
| ------------------------------------------------------------------------------------------------ | ------------------------ | ---------------------------------------------------------------- |
| ReCap-558K on Azure (`yiming/llava-recap-558k`, `fetch_azure_assets.py --only llava-recap-558k`) | svlm-campaign-data       | on main (ffeee04)                                                |
| `pt3-x-sig` / `pt3-n-dist` reading `VLM_RECAP558K_WDS`, horizon by `--max-steps`                 | svlm-campaign-train-code | on branch fm/svlm-campaign-train-code (9e5ad0e), not yet on main |

## Run

Environment: the external cluster's profile (`docs/clusters/seed.md`, written by runner `seed` with its first PR), venv built from `uv.lock` (torch 2.14.1, transformers 5.19.0), GPU model and count recorded in the profile; submit through `devtools/submit.sh` from a launch checkout at `commit` ([onboarding-external-agent.md](../../docs/onboarding-external-agent.md), steps 10-12); every training arm's command is in [campaign-training.md](../../docs/campaign-training.md).

```bash
ROOT=$VLM_RUNS_ROOT/2026-10-14-p1b-pt3-alignment-saturation; export VLM_LOG_DIR=$ROOT/logs VLM_EXPERIMENT=2026-10-14-p1b-pt3-alignment-saturation
export VLM_RECAP558K_WDS=yiming/llava-recap-558k
SPS=<measured ReCap-558K samples per 64k-token step, from a bench run>
for F in 10 20 40 100; do STEPS=$(( 558072 * F / 100 / SPS )); for ARM in pt3-x-sig pt3-n-dist; do
  TRAIN=$(VLM_ARM=$ARM-f$F uv run --no-sync python devtools/campaign.py submit $ARM --size 0.6b --seed 42 --max-steps $STEPS --root $ROOT/f$F --sbatch=--parsable)
  echo "  - {id: $TRAIN, arm: $ARM-f$F, kind: train}"
done; done
# then `devtools/eval_tier_a.sh <final checkpoint> $ROOT/eval/<run> --name 2026-10-14-p1b-pt3-alignment-saturation-<run> --after $TRAIN` per run, as in E1.1
```

Smoke check before approval: not run yet; the runner runs it once the code named here is on main and records the job ids here.

## Expected outputs

- Checkpoints: `<output_root>/<arm>/<size>/s<seed>/<schedule>/checkpoint-<last step>`, returned to Azure with `checkpoint_return.py upload` (or `RETURN_CHECKPOINTS=1` at the end of the job).
- Logs: `<output_root>/logs/<job name>-<job id>.out`; W&B runs `<id>/<arm>-s<seed>`.
- Evaluation: `<output_root>/eval/<arm>-s<seed>/` (tier A) and `.../judge/pass-{1,2,3}/`, collected into `results/<arm>-s<seed>/` with `experiments.py collect`.

## Evaluation plan

The metrics, checkpoints, primary metric and decision rule are in the Design section's evaluation table, fixed before launch as the workflow requires.
Results use `experiments.py collect` for evaluation outputs and `checkpoint_return.py upload` for checkpoints.

## Results

Filled at the results stage.

## Log

- 2026-10-14: proposed by firstmate (svlm-campaign-linear) from the approved design report (section 14 decisions and the captain's two conditions); code pieces marked TBD-in-code are being built by svlm-campaign-train-code and svlm-campaign-eval-code.
