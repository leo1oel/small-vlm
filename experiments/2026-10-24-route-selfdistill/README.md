---
id: 2026-10-24-route-selfdistill
title: Routed X-dist and shared-weight self-distillation at 0.6B
# proposed -> approved -> running -> results -> done, or abandoned (docs/experiment-workflow.md)
status: results
owner: firstmate (svlm-route-selfdistill)
# The agent that launches it once approved. The runner:<name> label on the Linear issue wins over this field; empty means tillicum, the captain's own agent (docs/experiment-workflow.md#runners).
runner: seed
question: How much LM-pass depth do X-dist's image rows need under a learned router (R), and can a native single pass absorb a weight-shared second pass through self-distillation (S)?
pr: https://github.com/leo1oel/small-vlm/pull/82
# Linear issue (e.g. SMA-12) where the captain discusses and approves; `new --from-linear`, `new --create-linear` or `link` fills it.
linear: SMA-58
# Becomes exp/sma-12-YYYY-MM-DD-slug when linked, so Linear's GitHub integration links the PR.
branch: exp/sma-58-2026-10-24-route-selfdistill
# Full SHA the jobs run, recorded at approval. Later commits may only touch experiments/.
commit: 0c06930c2717cca10d9494822fbb57f97b1bcb8c
config: exp-campaign-<arm> (n-dist, x-dist, x-route, n-selfdistill; the model file follows --size)
launcher: uv run --no-sync python devtools/campaign.py submit <arm> --size 0.6b --seed 42 --no-eval [--mode smoke|full], then devtools/eval_tier_a.sh per checkpoint
# The cluster profile the jobs run on (docs/clusters/<name>.md); required once launched.
cluster: merlin
# Absolute path on the runner's cluster, normally $VLM_RUNS_ROOT/<id>.
output_root: $VLM_RUNS_ROOT/2026-10-24-route-selfdistill
gpu_budget: 4 jobs x 4 GPUs x 3.3-7 h, about 87 GPU-h for training (one seed), plus tier-A and two-pass evaluation (about 8 GPU-h) and 12 judge passes
# The Slurm jobs (or, off Slurm, launch ids) whose completion finishes the run; move superseded jobs to the Log.
jobs:
  - id: 5809afdaefa81526
    arm: n-dist
    kind: eval-unit
    step: 1000
    state: COMPLETED
  - id: 0897b8cfbb31a7a0
    arm: n-dist
    kind: eval-unit
    step: 10000
    state: COMPLETED
  - id: 38907dfad3c3d44e
    arm: n-dist
    kind: eval-unit
    step: 2500
    state: COMPLETED
  - id: 87e1af65dc5b859f
    arm: n-dist
    kind: eval-unit
    step: 5000
    state: COMPLETED
  - id: 8fbc0708174e4693
    arm: n-dist
    kind: judge
    state: COMPLETED
  - id: 4f7c14b0f5e61b9c
    arm: n-selfdistill
    kind: eval-unit
    step: 1000
    state: COMPLETED
  - id: d12524b619bfe040
    arm: n-selfdistill
    kind: eval-unit
    step: 10000
    state: COMPLETED
  - id: 7d1af1d81f4efc01
    arm: n-selfdistill
    kind: eval-unit
    step: 22667
    state: COMPLETED
  - id: 5bdba8f3b615b67f
    arm: n-selfdistill
    kind: eval-unit
    step: 2500
    state: COMPLETED
  - id: 8b95eb8bea1e7d0e
    arm: n-selfdistill
    kind: eval-unit
    step: 5000
    state: COMPLETED
  - id: 477c890fdd2704dd
    arm: n-selfdistill
    kind: judge
    state: COMPLETED
  - id: 1540b8d4d057819c
    arm: x-dist
    kind: eval-unit
    step: 1000
    state: COMPLETED
  - id: ce43d5b3d56854a5
    arm: x-dist
    kind: eval-unit
    step: 10000
    state: COMPLETED
  - id: 28a370d5b9a0e133
    arm: x-dist
    kind: eval-unit
    step: 2500
    state: COMPLETED
  - id: 44bfc4f306f0ceed
    arm: x-dist
    kind: eval-unit
    step: 5000
    state: COMPLETED
  - id: 9308dec67564657a
    arm: x-dist
    kind: judge
    state: COMPLETED
  - id: f52c3f6bc3d07164
    arm: x-route
    kind: eval-unit
    step: 1000
    state: COMPLETED
  - id: e2da83159eccc2f2
    arm: x-route
    kind: eval-unit
    step: 10000
    state: COMPLETED
  - id: c4618634ea464e28
    arm: x-route
    kind: eval-unit
    step: 2500
    state: COMPLETED
  - id: f0da924279b07fa8
    arm: x-route
    kind: eval-unit
    step: 5000
    state: COMPLETED
  - id: 062e537d9d80e8c1
    arm: x-route
    kind: judge
    state: COMPLETED
  - id: fed295d691cd1a32
    arm: checkpoint-return-s0
    kind: checkpoint-return
    state: COMPLETED
  - id: c427beb2d86bff81
    arm: checkpoint-return-s1
    kind: checkpoint-return
    state: COMPLETED
result: Routing loses image use and fails the quality gate (+0.65588 nats); self-distillation closes 13.4% of the native-tower gap, while its two-pass teacher remains +0.09108 [0.07704, 0.10555] worse than the tower.
# The TL;DR `sync` keeps at the top of the Linear issue, in plain words a researcher reads in 15 seconds: numbers with their interval, no job ids or internal arm names (docs/experiment-workflow.md#the-tldr).
# question defaults to the question above; fill answer and meaning with the results; needs_decision names the decision the captain must make (sync labels the issue needs-decision while it is set) and is emptied once decided.
# progress and eta extend the Status line while it runs (sync counts Slurm jobs itself); setup is the key configuration at a glance, one row per setting.
tldr:
  question: Can the separate-tower model skip most of its second pass over the image with a learned router, and can a native model learn that second pass's benefit by distilling from a weight-shared copy of itself?
  answer: Routing loses image use and fails the quality gate (+0.65588 nats); self-distillation closes 13.4% of the native-tower gap, while its two-pass teacher remains +0.09108 [0.07704, 0.10555] worse than the tower.
  meaning: The original rule rejects routing and selects the shared-weight teacher-quality branch for self-distillation. The owner accepted this conclusion; no further runs on this PR.
  needs_decision: ''
  progress: 4/4 training runs, 4/4 final Tier-A score units, 17/17 additional checkpoint units (including all five S two-pass scores) and 4/4 three-pass judges passed. Final statistics and figures are collected. All 4 original W&B runs are synced and API-verified. All 20/20 required checkpoints (69,397,081,706 bytes) are returned to Azure with complete byte/SHA verification and no optimizer. The owner accepted the conclusions; firstmate merge is pending.
  eta: Complete; firstmate merge pending.
  setup:
    Arms: native baseline and separate-tower baseline (both rerun on this commit); routed tower (learned keep/skip per image row per LM layer, compute penalty 0.03 nats/token); self-distilled native (single pass distilled toward its own weight-shared two-pass path)
    Model: Qwen3-0.6B, fully trainable, ImageNet-distilled ARM-E Stage-1 prior
    Data: encoder-recap-clean-v1, same sample order for every arm
    Steps x batch: 22,667 steps x 64k tokens (about 1.28M captions)
    LR schedule: 2e-5 for every group, 3% warmup, cosine to 0
    Precision: fp32 master weights, bf16 autocast
    Seeds: 42 (one per arm)
    Compute: seed cluster (merlin), 4 H100 per run, about 87 GPU-h training plus about 8 GPU-h evaluation
# Checkpoints the runner uploads to Azure for later analysis (devtools/checkpoint_return.py): always the final one of every run, plus these steps; optimizer: true adds optimizer and resume state.
return_checkpoints: {steps: [1000, 2500, 5000, 10000], optimizer: false}
# W&B (project small-vlm, group = id; runs are named <id>/<arm>): `experiments.py wandb <id>` and `sync` fill runs with each arm's run URL; report is an optional W&B report URL.
wandb:
  runs:
    n-dist-s42: https://wandb.ai/leonardo666-tsinghua-university/small-vlm/runs/9xpqa5mz
    n-selfdistill-s42: https://wandb.ai/leonardo666-tsinghua-university/small-vlm/runs/0vodrwf6
    x-dist-s42: https://wandb.ai/leonardo666-tsinghua-university/small-vlm/runs/89kke5ym
    x-route-s42: https://wandb.ai/leonardo666-tsinghua-university/small-vlm/runs/x25996tz
  report:
---

# Routed X-dist and shared-weight self-distillation at 0.6B

Runs on the external cluster (runner `seed`); the Linear issue carries `runner:seed`.
The code is in <https://github.com/leo1oel/small-vlm/pull/81> (flags default off), which this branch builds on; every arm, baselines included, runs on that cluster at this branch's approved commit.

## Question and hypothesis

E1.1 found that the distilled tower arm X-dist beats native N-dist by 0.294 nats/token of COCO-1000 caption NLL at Qwen3-0.6B (0.281 at 1.7B), with nearly identical trainable parameters ([SMA-10](https://linear.app/leonardo6/issue/SMA-10), `experiments/2026-10-14-p1a-e11-factorial-0p6b`; [SMA-23](https://linear.app/leonardo6/issue/SMA-23)).
X-dist is in effect a two-loop, weight-shared pre-pass for image tokens: loop 1 is the tower (visual Q/K/V/O plus the LM's own FFN, over the image alone), loop 2 is the LM pass, where the image rows go through the 28 text layers again with the caption.
Its gain needs the distilled prior: X-none, the same structure without the prior, is no better than N-none (+0.024 at 0.6B, +0.092 at 1.7B).
Two ways of handing native text the prior's finished rows inside one pass did not count (SMA-56: learned read depth -0.012 [-0.025, +0.001], self-retention -0.011 [-0.029, +0.008]).
The working hypothesis from the literature scout (`/gpfs/projects/krishna/jiaweigu/firstmate/data/svlm-lit-recursive-vision/report.md`, sections 3-5) is that the second pass helps because it re-encodes the distilled image on the LM's own text weights.

This experiment asks two questions about that second pass, each with a mechanism the model decides rather than a hand-set split:

- **Arm R (routed X-dist): how much of the LM pass do image rows need?**
    A learned router on every image row at every LM layer keeps or skips the row (Mixture-of-Depths); a compute penalty prices keeping.
    If image rows keep X-dist's NLL while skipping most LM-pass layers, the two-pass design is cheap: lower prefill cost and an image KV cache smaller than native's.
    The learned keep fraction per layer is itself the measurement of where the image needs extra depth.
- **Arm S (shared-weight self-distillation): does inference need a second pass at all?**
    One native model, one training run: each sample goes through the native single pass and through a two-pass path with the same weights (X-dist's structure, weight-shared), and the single pass is distilled toward the two-pass path's caption distribution.
    If the single pass closes much of the gap, the second pass becomes a training-time device and native keeps its exact inference cost, with no separately trained teacher and no external VLM.

Expected: R keeps most of X-dist's advantage with a keep fraction well below 1 in the upper layers (p-MoD and LLaVA-Mini find deep-layer vision rows skippable); S's two-pass path approaches X-dist, and its single pass closes part, not all, of the gap.

## Design

### Settings shared by every arm

Everything is the E1.1 0.6B recipe (full table in `experiments/2026-10-14-p1a-e11-factorial-0p6b/README.md`):

| Setting                | Value                                                                                                                                                                                                                            |
| ---------------------- | -------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| Language model         | Qwen3-0.6B, pretrained, fully trainable, DDP                                                                                                                                                                                     |
| Steps and tokens       | 22,667 optimizer steps, 64k tokens per step (4 GPUs x GA 2 x 8,000 tokens), about 1.28M image-caption samples                                                                                                                    |
| Optimizer and schedule | AdamW (0.9, 0.999), weight decay 0, grad clip 1.0, LR 2e-5 for every group, 3% warmup (680 steps), cosine to 0                                                                                                                   |
| Precision              | fp32 master weights, bf16 autocast; default throughput levers on, `compile_decoder_layers` off                                                                                                                                   |
| Data and order         | encoder-recap-clean-v1, seed 42 (`stream_seed_offset` 0), so every arm sees the same sample order                                                                                                                                |
| Vision input           | SigLIP2 NaFlex preprocessing, 16-px patches, at most 256 patches per image                                                                                                                                                       |
| Visual prior           | the ImageNet-distilled ARM-E Stage-1 `campaign-siglip2-naflex-imagenet-10ep-arm-e-attn-copy/checkpoint-12520`: transplanted into the LM (native arms) or run as the separate tower sharing the LM's FFN (tower arms), as in E1.1 |
| Prompt contract        | plain caption template, EOS terminal, no read token                                                                                                                                                                              |
| Checkpoints            | milestones at 1k, 2.5k, 5k, 10k and 22,667 steps, all returned to Azure                                                                                                                                                          |
| Environment            | cluster `merlin` (runner seed), the `small-vlm-t214` lock (torch 2.14.1, transformers 5.19.0), 4 H100 80 GB per run                                                                                                              |

### Arms

| Arm                      | What runs                                                                                                             | Init                                       | Inference cost         | Launcher arm / config                          |
| ------------------------ | --------------------------------------------------------------------------------------------------------------------- | ------------------------------------------ | ---------------------- | ---------------------------------------------- |
| N-dist (baseline rerun)  | native ARM-E: image rows inside the LM with their own Q/K/V/O, `image_encoder` mask, CE only                          | Stage-1 transplanted                       | native                 | `n-dist` / `exp-campaign-n-dist`               |
| X-dist (baseline rerun)  | ARM-E Stage-1 tower (the LM's own FFN) + MLP connector + plain causal LM, CE only                                     | Stage-1 as the tower                       | tower + full LM pass   | `x-dist` / `exp-campaign-x-dist`               |
| R: routed X-dist         | X-dist plus a learned keep router on image rows at every LM layer and a compute penalty                               | as X-dist; router starts keeping every row | tower + kept LM layers | `x-route` / `exp-campaign-x-route`             |
| S: self-distilled native | N-dist trained with a weight-shared two-pass path: CE on both paths plus KL from the single pass to the two-pass path | as N-dist                                  | native (single pass)   | `n-selfdistill` / `exp-campaign-n-selfdistill` |

One seed (42) per arm.
The owner asked for same-code comparisons, so N-dist and X-dist are rerun at this experiment's commit on the same cluster rather than reused from E1.1; the reruns are compared with E1.1's seed-cluster runs (N-dist 4.8627, X-dist 4.5685 COCO NLL, seed 42) as a sanity check first, and every arm is then compared with the reruns only.
Everything not in the arm table is held fixed, including the data order and the slice.

### Arm R: the router

1. **Where.** At each of the 28 LM-pass layers of X-dist, a linear sigmoid router scores every image row from its RMS-normalized residual: g = sigmoid(w_l . rms(h) + b_l), 1,025 parameters per layer. Text rows are never routed; the tower is untouched.
1. **Keep or skip.** A row with g > 0.5 is processed and its layer update is scaled by the gate, h' = h + g (f_l(h) - h), as in Mixture-of-Depths, which puts the router on the caption-loss gradient path. Any other row carries its residual unchanged and is removed from that layer's keys and values, for text and image queries alike, which is what saves KV cache. The same rule runs in training and at inference.
1. **Penalty.** The loss adds lambda x mean(g) over image rows and layers, so keeping every row at every layer costs lambda. It is 0 until the end of LR warmup (3%), then ramps linearly to full at 10% of training (step 2,267), so the reader first learns to read the tower (SMA-55: most adaptation happens in the first 1,000 steps), then compute is priced.
1. **lambda = 0.03 nats/token, one value, no sweep.** The penalty is an exchange rate: at the optimum the router drops a set of row-layers only if the caption NLL it gives up is smaller than lambda times the share of LM-pass image compute it saves. Setting lambda to 0.03 prices the whole LM-pass image compute at 0.03 nats/token, the same tolerance the decision rule allows R against X-dist, so the router can only trade NLL for compute at the rate the readout accepts. It is 5x the distilled-pair seed spread (0.006) and about a tenth of the 0.29-nat interface gain the second pass delivers: much smaller and the router has no reason to skip, much larger and it is pushed to drop depth whose NLL value exceeds the readout's tolerance.
1. **Initialization and LR.** w starts at 0 and b at 3 (gate 0.95 on every row), so R starts as X-dist with LM-pass image updates scaled by 0.95. The router trains at the LM LR: Adam moves all 1,024 inputs of w at once, so a consistent gradient shifts a row's logit by about 0.016 per step, enough to cross from 3 to 0 within a few hundred steps; it needs no LR of its own.
1. **What it costs and saves.** Training masks skipped rows instead of gathering them, so R trains at X-dist's cost (it pays for a per-layer mask; the Tillicum smoke measured 1.38x X-dist step time) and saves nothing in training. At inference the measured keep fractions give the image KV relative to X-dist (mean keep fraction) and the image prefill in units of one 28-layer image pass (1 + mean keep fraction; N-dist 1, X-dist 2).

### Arm S: the two paths

1. **Single pass (the student, the inference model).** The N-dist forward: image rows inside the LM on their visual Q/K/V/O with the `image_encoder` mask (image rows attend only to their own image, bidirectionally; text reads them).
1. **Two-pass path (the teacher), same weights.** Because image rows never see the text under the `image_encoder` mask, the single pass's image rows after 28 layers are exactly an image-only pass through the same layers (X-dist's loop 1, weight-shared); they are reused rather than recomputed. Each final-norm image row is scaled back to the RMS of its own stem row (as shared image preparation does, so final-layer amplitude does not enter at layer 1) and spliced in place of the stem rows; the sequence then runs through the same 28 layers again as plain causal tokens on the text weights with 1D RoPE, exactly as X-dist's LM reads its tower (loop 2). No connector, no new parameters.
1. **Loss.** CE(single) + CE(two-pass) + KL(two-pass || single) on caption tokens, each a mean over supervised caption tokens, weights 1, temperature 1. The KL teacher is detached, so the KL trains only the single pass; the two-pass CE trains every weight it touches, including the image stream through the spliced rows, as X-dist's CE trains its tower.
1. **Cost.** About two forward and backward passes per sample (the image-only pass is free), plus the KL's vocabulary projection, checkpointed per 256-token chunk. Inference runs the single pass only, at N-dist's exact cost.

### Cost

The Tillicum smokes (1 H200, 8 steps each, default throughput levers, same commit) measured median step times (steps 3-8) of 0.445 s for X-dist and 0.613 s for R, a ratio of 1.38, and 0.345 s for N-dist and 0.774 s for S, a ratio of 2.24.
Peak memory was 31, 32, 27 and 38 GiB.
R's overhead comes from rebuilding each layer's attention mask and its FlexAttention block mask.
S's overhead is the second forward and backward pass plus the KL head.

| Arm    | Training GPU-h on 4 H100 (estimate) | Basis                                                                                             |
| ------ | ----------------------------------- | ------------------------------------------------------------------------------------------------- |
| N-dist | about 12.5                          | E1.1 seed-cluster runtime, 11,216 s x 4 GPUs                                                      |
| X-dist | about 19.6                          | E1.1 seed-cluster runtime, 17,635 s x 4 GPUs                                                      |
| R      | about 27                            | X-dist x 1.38 (smoke step-time ratio)                                                             |
| S      | about 28                            | N-dist x 2.24 (smoke step-time ratio)                                                             |
| Total  | about 87                            | plus four tier-A evaluations and S's two-pass COCO scores (about 8 GPU-h) and 12 CPU judge passes |

## Run

Environment: cluster profile `merlin` ([docs/clusters/merlin.md](../../docs/clusters/merlin.md)), the verified runtime bundle built from `uv.lock` (torch 2.14.1, transformers 5.19.0), 4 H100 80 GB per run on one node; launch from a checkout at `commit` ([onboarding-external-agent.md](../../docs/onboarding-external-agent.md)).
The inputs are the E1.1 0.6B factorial's (the 0.6B Stage-1 checkpoint as transplant and as tower, encoder-recap-clean-v1, COCO-1000, CAPEval), already on merlin; nothing new to fetch.
Merlin has no `sbatch`: submit each command through the native scheduler with the same arguments, as for the E1.1 factorials, and record the native ids in `jobs:`.

```bash
ROOT=$VLM_RUNS_ROOT/2026-10-24-route-selfdistill; export VLM_LOG_DIR=$ROOT/logs VLM_EXPERIMENT=2026-10-24-route-selfdistill
for ARM in n-dist x-dist x-route n-selfdistill; do
  RUN=$ARM-s42; OUT=$ROOT/$ARM/0.6b/s42/cosine
  TRAIN=$(VLM_ARM=$RUN uv run --no-sync python devtools/campaign.py submit $ARM --size 0.6b --seed 42 --no-eval --sbatch=--parsable)
  devtools/eval_tier_a.sh $OUT/checkpoint-22667 $ROOT/eval/$RUN --name 2026-10-24-route-selfdistill-$RUN --after $TRAIN
  for STEP in 1000 2500 5000 10000; do devtools/eval_tier_a.sh $OUT/checkpoint-$STEP $ROOT/eval/$RUN-$STEP --milestone --after $TRAIN; done
done
# Arm S's two-pass path on COCO-1000, final checkpoint and milestones (single GPU each)
for STEP in 1000 2500 5000 10000 22667; do
  CHECKPOINT=$ROOT/n-selfdistill/0.6b/s42/cosine/checkpoint-$STEP EVAL_DIR=$VLM_COCO1000 ALLOW_UNVERIFIED_OVERLAP=1 \
    OUTPUT=$ROOT/eval/n-selfdistill-s42-twopass/coco1000-$STEP.json SELF_DISTILL_PATH=two_pass \
    devtools/submit.sh eval --dependency=afterok:<n-selfdistill train id> devtools/paper_heldout_eval.slurm
done
```

Arm R's per-layer keep fractions come out of tier A by themselves: `paper_heldout_score.py` writes them into `coco1000.json` under `image_depth_router` for a routed checkpoint.

### Smoke for seed (before the formal runs)

On one 4-GPU node, run each new arm in smoke mode: 4 optimizer steps of the full horizon on the real slice.
Then score 20 COCO images with each smoke checkpoint.
The same smoke passed on Tillicum on one H200 (see Log).

```bash
SMOKE=$VLM_RUNS_ROOT/2026-10-24-route-selfdistill-smoke; export VLM_EXPERIMENT=2026-10-24-route-selfdistill-smoke
for ARM in x-route n-selfdistill; do
  VLM_ARM=$ARM-smoke uv run --no-sync python devtools/campaign.py submit $ARM --size 0.6b --seed 42 --mode smoke --root $SMOKE
done
# pass: both exit 0 with finite losses and peak memory under 80 GB;
#   x-route logs route_keep_l01..l28 = 1, route_gate = 0.9526, route_penalty_weight = 0 (penalty off before 3%);
#   n-selfdistill logs caption_single_ce (near N-dist's loss), caption_two_pass_ce and a positive caption_self_distill_kl.
for RUN in "x-route single" "n-selfdistill two_pass" "n-selfdistill single"; do set -- $RUN
  CHECKPOINT=$SMOKE/$1/0.6b/s42/cosine-smoke/checkpoint-4 EVAL_DIR=$VLM_COCO1000 OUTPUT=$SMOKE/eval/$1-$2.json \
    LIMIT=20 ALLOW_UNVERIFIED_OVERLAP=1 SELF_DISTILL_PATH=$2 devtools/submit.sh eval devtools/paper_heldout_eval.slurm
done
# pass: all three exit 0; x-route-single.json has image_depth_router.keep_fraction_per_layer (28 values);
#   the two n-selfdistill files report self_distill_path two_pass and single and give different NLLs.
```

## Expected outputs

- Four training runs under `$VLM_RUNS_ROOT/2026-10-24-route-selfdistill/<arm>/0.6b/s42/cosine/`, with checkpoints at 1k, 2.5k, 5k, 10k and 22,667 steps, the final one and the milestones returned to Azure.
- Tier-A results per arm and checkpoint under `$VLM_RUNS_ROOT/2026-10-24-route-selfdistill/eval/<arm>-s42[-<step>]/` (COCO-1000 `coco1000.json`; CAPEval at the final checkpoint). For R, `coco1000.json` also carries the per-layer keep fractions.
- S's two-pass COCO-1000 scores under `$VLM_RUNS_ROOT/2026-10-24-route-selfdistill/eval/n-selfdistill-s42-twopass/`.
- Trainer logs with `step_time_s`, `peak_memory_allocated_gib`, `route_keep_lXX` (R) and `caption_single_ce`, `caption_two_pass_ce`, `caption_self_distill_kl` (S).

## Evaluation plan

### Readouts

| Readout                                                               | Arms | How                                                                                                                                                                                                                                                                 |
| --------------------------------------------------------------------- | ---- | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| COCO-1000 caption-token NLL (primary) and its shuffled and blank gaps | all  | tier A (`devtools/eval_tier_a.sh`), final checkpoint; milestones with `--milestone`                                                                                                                                                                                 |
| CAPEval C and P, three judge passes                                   | all  | tier A                                                                                                                                                                                                                                                              |
| Learned keep fraction per layer, image KV and prefill cost            | R    | per layer on COCO-1000 (`coco1000.json` -> `image_depth_router`, written by `paper_heldout_score.py`), and over training (`route_keep_lXX` in the trainer log)                                                                                                      |
| Single- vs two-pass NLL                                               | S    | tier A scores the single pass; `SELF_DISTILL_PATH=two_pass devtools/paper_heldout_eval.slurm` scores the two-pass path on COCO-1000 at the final checkpoint and the milestones; training logs `caption_single_ce`, `caption_two_pass_ce`, `caption_self_distill_kl` |
| Step time, peak memory, training GPU-h                                | all  | trainer log (`step_time_s`, `peak_memory_allocated_gib`), `train_runtime`                                                                                                                                                                                           |
| Prefill FLOPs                                                         | all  | per sample, in 28-layer image passes plus the text pass: N-dist and S 1, X-dist 2, R 1 + mean keep fraction (from the measured keep fractions)                                                                                                                      |

### Decision rule

Noise yardstick: the E1.1 0.6B within-arm seed spread of the primary metric, 0.0059 nats for the distilled pair and 0.0204 for the five-arm maximum (owner-confirmed, SMA-23). A difference counts when its paired image-level 95% CI (10,000 draws, seed 20261014) excludes zero and it exceeds twice the distilled-pair spread (0.012); between one and two spreads it is unresolved. Let G = NLL(N-dist rerun) - NLL(X-dist rerun), expected about 0.29.

| Outcome                                                              | What it changes next                                                                                                                                                                                                                                                                              |
| -------------------------------------------------------------------- | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| R within 0.03 nats of X-dist and mean keep fraction at most 0.5      | Adopt the routed two-pass design as the tower arm's default (prefill at most 1.5 image passes, image KV at most half); the per-layer keep profile says where the image needs depth; next, routed X-dist at 1.7B and an inference kernel that gathers kept rows                                    |
| R within 0.03 of X-dist but keep fraction above 0.5                  | Image rows need most of the LM pass at this price, so the second pass's cost is mostly necessary; drop routing and make X-dist cheaper by engineering (pack and fuse the tower path, report lever I)                                                                                              |
| R more than 0.03 worse than X-dist                                   | Skipping LM-pass depth costs more NLL than the price allows; the keep profile shows which layers the router cut; the full second pass is the price of the prior, and elastic recursion (report lever H) is the next mechanism                                                                     |
| S's single pass closes at least half of G (NLL at most N-dist - G/2) | Native stays single-pass and the second pass becomes a training-time device; next, S at 1.7B and stacked with the best native levers                                                                                                                                                              |
| S closes a counting amount but less than half of G                   | Split by the two-pass NLL: if the two-pass path is within 0.03 of X-dist, the teacher was good and distillation is the bottleneck (next: a longer or stronger KL schedule); if it is worse, weight sharing cost the teacher its quality (next: give the second pass its own norms or a connector) |
| S does not count against N-dist                                      | A single pass does not absorb the second pass at this budget; if the two-pass path matches X-dist, the gain needs the extra compute at inference, which R prices; if not, shared weights cannot serve both passes                                                                                 |

R and S are read independently; both failing means the full second pass is the price of the prior's gain.

## Results

Routing fails the approved quality/cost gate: R minus X is +0.65588 nats/token [0.61886, 0.69322], and all 28 held-out keep fractions are zero from step 2,500 onward. Self-distillation gives a counting single-pass gain of 0.03972 nats [0.02467, 0.05473], closing 13.4% [8.5%, 18.3%] of the N-X gap, below half. Its two-pass path is 4.65668 nats, worse than X by +0.09108 [0.07704, 0.10555]; the prespecified decision therefore selects the shared-weight teacher-quality branch. No follow-on run is launched.

The final analysis, all milestone curves, three-pass CAPEval intervals, centroid retention and measured training costs are in [the final report](final-report-20261030.md), with [machine-readable statistics](final-analysis-20261030.json.gz) and [collected outputs](results/). One training seed (42); paired image intervals do not capture training-seed uncertainty. The original fixed final checkpoint remains the primary comparison.

Training, evaluation and delivery are complete. All 4 original W&B runs are synced and API-verified. All **20/20 checkpoints (69,397,081,706 bytes)** are returned to Azure, with complete byte/SHA verification and no optimizer state; [delivery proof and per-run records](setup/evidence/delivery-verified-20261031/summary.json). The [owner decision recorded by firstmate](https://github.com/leo1oel/small-vlm/pull/82#issuecomment-6529805993) accepts the final-report conclusions and requests no further runs. Firstmate will land the results on main; originals remain preserved until receipt is confirmed.

## Log

- 2026-10-24: proposed by firstmate (svlm-route-selfdistill). Code: <https://github.com/leo1oel/small-vlm/pull/81>.
    Tillicum evidence at this branch's code: full test suite 1624 passed, 3 skipped (Slurm job 384910); lint passed (384909).
    1-GPU debug smokes, 8 steps each on the real slice, exited 0 with finite losses: x-route 384951, n-selfdistill 384952, x-dist 384953, n-dist 384954.
    x-route logged `route_keep_l01..l28 = 1`, `route_gate = 0.9526` and `route_penalty_weight = 0`.
    n-selfdistill logged `caption_single_ce` 11.6-12.5 (N-dist's loss in the same steps: 11.1-12.4), `caption_two_pass_ce` 12.6-12.9 and `caption_self_distill_kl` 7.7-8.1.
    COCO-1000 scoring smokes of those checkpoints (`LIMIT=20`, MIG) all exited 0 (jobs 384969-384971).
    x-route's `coco1000.json` carried `image_depth_router` with 28 per-layer keep fractions (all 1 at step 8, image prefill 2.0 passes).
    n-selfdistill scored 14.45 nats/token on its single pass and 15.08 on its two-pass path, as expected 8 steps into training.
    No formal run was launched on Tillicum.

- 2026-10-24 (seed, 09:17 UTC): The prescribed four-H100 smoke was submitted (`429eb138dd92690c`), queued at 09:17 UTC. It runs four full-horizon steps for each new arm, followed by the three prescribed COCO-20 scores. Formal N-dist, X-dist, routed and self-distilled runs have not been submitted; all require the successful worker preflight and smoke gate. Approved code remains pinned in `commit:`. [Launch package and evidence](setup/merlin-a01/README.md).

- 2026-10-24 (seed, 20:12 SGT): Low SM/GPU-utilization alerts concern local data preparation, before smoke training. The original worker remains native running with no completion receipt; 329.6/575.1 GB was copied at 20:11 SGT. The last ten minutes averaged 42.1 MiB/s, projecting copy completion around 21:44 SGT before full SHA verification. The frozen adapter's three-hour cache deadline is earlier, at about 20:45 SGT. The alerts imply a possible 21:02–21:03 SGT platform kill window if low utilization continues; the exact platform enforcement time is not verified. Model/evaluation inputs are already verified on the worker's local overlay filesystem; current remaining disk space could not be independently measured because the read-only worker SSH probe stopped at host-key verification. Copy continues, so this is a preparation deadline mismatch and an operational risk, not evidence of training failure or a diagnosed NAS fault. The frozen source, original partials, scientific recipe and smoke gate are preserved. No restart, cancellation, new allocation or rule bypass was performed. Any recovery first requires actual terminal evidence and a preparation plan that preserves validated input identity. [Public evidence and diagnosis](setup/evidence/alert-low-util-20261024T1210Z/README.md).

- 2026-10-24 (seed, 20:45 SGT): Original smoke job `429eb138dd92690c` failed in local ReCap preparation with `TimeoutError` at the fixed three-hour deadline; no smoke optimizer steps or formal runs started. Last copied bytes were 428,639,858,688 / 575,135,408,302, without completed SHA validation. Native polling stopped on worker completion. No new GPU submission; a verified local-input preparation/placement plan that fits the platform low-utilization window is needed before retry. Original partials and approved code are preserved. [Terminal public evidence](setup/evidence/smoke-a01-preparation-timeout/README.md).

- 2026-10-25 (seed, 01:46 SGT): The owner directly approved: “Stage the training corpus once in a CPU-only job ... to a persistent shared location on Merlin ... with full SHA verification”; “Point every GPU job at that verified copy ... so GPU allocations never copy the corpus”; then rerun the prescribed smoke at `0c06930` and, after it passes, the four formal runs. This resolves the preparation-plan decision, not the scientific acceptance gates. Submitted fresh CPU job `c2bd5b63e2a4f7b1` (trial `303937957`), 0 GPU / 32 CPU / 128000 MiB, once at 17:46:34 UTC. Initial native state was queued at 17:47 UTC. It has a 48-hour safety limit and no three-hour cache timeout. The terminal a01 smoke is removed from active jobs and polling; original partials remain untouched.
    Shared retained path: `/mnt/bn/tiktok-mm-5/aiic/users/liushuai/small-vlm-seed/shared-inputs/stage2-9321fec2670e7ced65e3e47f5e1e0a455bb4c19a3006bc293de9c141285c4315`. The combined original-input manifest contains 15,765 files / 585,613,985,799 bytes, SHA `9321fec2670e7ced65e3e47f5e1e0a455bb4c19a3006bc293de9c141285c4315`; it includes all 705 original ReCap shards, model/prior, COCO, CAPEval, ReCap-256, POPE, SugarCrepe and ImageNet100 evaluation inputs. ImageNet100 is only the existing evaluation slice, not a replacement for SMA-57 Stage-1 ImageNet. The copy is retained for SMA-57 Stage-2 and later use. Full SHA and source/destination identity checks precede read-only atomic publication; eight global read streams and four separate verification streams, no GPU allocation. Reported NAS free capacity is filesystem-reported and does not establish a per-user quota.
    The fresh GPU adapter uses the shared copy through `VLM_RECAP_WDS`, `VLM_DATASETS`, `VLM_HF_HOME`, `VLM_CHECKPOINTS`, `VLM_BENCHMARKS`, `VLM_COCO1000` and `VLM_IMAGENET`. It requires the exact passed CPU and shared-cache receipts before launch, and verifies immutable file identities without copying the corpus. Training/score commands and scientific smoke validations are unchanged; approved head, settings, seed 42 and all four arms are preserved. No replacement GPU smoke or formal run is submitted yet, and shared-read performance is not measured. Local and submission-host CPU fixtures: 24 passed, zero real scheduler calls in tests. No scheduled automation or background monitor was created. [CPU launch package and evidence](setup/merlin-a02-shared/README.md); [prepared GPU adapter and invariance check](setup/merlin-a03-shared-gpu/README.md).

### 2026-10-25 — verified shared preparation; replacement smoke submitted

CPU staging `c2bd5b63e2a4f7b1` completed successfully at 04:31:55 UTC. All 15,765 files / 585,613,985,799 bytes passed full SHA verification, including the original 705 ReCap shards, models and evaluation inputs. The [shared completion receipt](setup/merlin-a03-shared-gpu/evidence/shared-completion.json) binds manifest `9321fec2670e7ced65e3e47f5e1e0a455bb4c19a3006bc293de9c141285c4315`; the [CPU completion](setup/merlin-a03-shared-gpu/evidence/stage-completion.json) and [cross-host verification](setup/merlin-a03-shared-gpu/evidence/verification.json) passed. Copy and verification are both complete. The persistent cache remains at `/mnt/bn/tiktok-mm-5/aiic/users/liushuai/small-vlm-seed/shared-inputs/stage2-9321fec2670e7ced65e3e47f5e1e0a455bb4c19a3006bc293de9c141285c4315`, retained for these runs and SMA-57 Stage-2.

Replacement smoke `9cf63e55cd3f04e8`, trial `303959925`, was [submitted once](setup/merlin-a03-shared-gpu/evidence/submission.json) at 13:07:44 UTC, with 4 H100 / 32 CPUs / 512,000 MiB. [Initial observation](setup/merlin-a03-shared-gpu/evidence/initial-observation.json) at 13:09 UTC is native queued, with no worker start. Its fresh control is `setup/2026-10-24-route-selfdistill/a03-shared-gpu/jobs/smoke-new-arms-a03-shared`, campaign `runs/2026-10-24-route-selfdistill-smoke-a03-shared`. The [package](setup/merlin-a03-shared-gpu/README.md) pins the approved scientific head `0c06930c2717cca10d9494822fbb57f97b1bcb8c`, full input manifest and passed publication receipts. GPU workers perform strict metadata identity verification and read shared inputs directly; only runtime staging remains local. Five one-shot submission fixtures passed locally and on the submission host without real scheduler calls. The submission invocation is now consumed.

This is preparation completion and smoke submission, not smoke success or scientific acceptance. The two prescribed four-step new-arm smokes and three COCO-20 checks must all pass before `formal_allowed` opens. No formal job has been submitted; old failed smoke controllers remain consumed. No automation was created.

### 2026-10-25 — smoke passed; all four formal runs submitted

The replacement smoke `9cf63e55cd3f04e8` passed at 13:50:06 UTC. Independent verification confirmed four optimizer steps on four GPUs, finite losses/gradients, peak allocated memory 33.34 GiB (R) / 40.00 GiB (S), all 28 R keep fractions 1, gate about 0.9526 and penalty 0, and positive S CE/KL. All three COCO20 outputs passed exact checkpoint/path/MATH checks; S single/two-pass NLLs were 14.0677 / 15.1106. These are four-step smoke diagnostics, not experiment results. Actual GPU-worker shared-cache verification recorded zero corpus bytes copied. [Complete smoke evidence](setup/merlin-a04-formal/evidence/smoke/independent-validation.json).

The owner instructed proceeding to formal GPU allocation after smoke without another prompt. At 14:03 UTC, submitted each approved formal run exactly once:

| Arm           | Native job        | Trial     |
| ------------- | ----------------- | --------- |
| n-dist        | 93bfdcd175ee385a  | 303960660 |
| x-dist        | aded2e55fa790750 | 303960667 |
| x-route       | 7c0dda75acffe878  | 303960668 |
| n-selfdistill | ab7a1385a8964581  | 303960672 |

Each has 4 H100 / 32 CPUs / 512,000 MiB, 22,667 steps, seed 42, 4 x GA2 x 8,000 tokens, LR 2e-5, fp32 masters/bf16, at `0c06930c2717cca10d9494822fbb57f97b1bcb8c`. The full-run worker is byte-identical to the passed-smoke worker. It reads the retained shared copy directly and revalidates its identity. The 16-hour outer limit covers bounded staging plus up to 12 hours of training. Fresh controls are under `setup/2026-10-24-route-selfdistill/a04-formal/jobs/`; outputs use the original campaign root `runs/2026-10-24-route-selfdistill/<arm>/0.6b/s42/cosine`. [Package, six CPU gate/submission tests and evidence](setup/merlin-a04-formal/README.md); [initial queued states](setup/merlin-a04-formal/evidence/initial-observation.json). Smoke gate SHA is `5f3df7a89169ca958051a698887bd7abd84cb134c37e311dac40400e1e6fa0c6`, completion SHA `ad2c4c030621d573e1a675eb4cc7ca110e3d4a50841e84e7aff1c26fd487ab19`. Every invocation is now consumed; no replay or timer was installed.

Formal completion, all final/milestone Tier-A evaluations, S's additional two-pass COCO1000 evaluations, checkpoint returns and the original statistical decision rules remain outstanding. No scientific acceptance is claimed.

### 2026-10-25 — N-dist formal training completed

Formal N-dist job `93bfdcd175ee385a` completed at 17:45:58 UTC (2026-10-26 01:45:58 Singapore) with child and wrapper exit 0 at the approved `0c06930c2717cca10d9494822fbb57f97b1bcb8c`. Independent validation of SHA-verified public receipts confirms checkpoint-22667, global step 22,667, world 4, finite recorded losses/gradients and a matching trainer-state SHA. Final training loss is 1.36543; this is a training diagnostic, not held-out caption NLL. Required milestone checkpoint directories at 1,000/2,500/5,000/10,000 are present; their complete contents still require evaluation/return identity checks. [Completion and independent validation](setup/evidence/formal-n-dist-completed-20261025T1745Z/independent-validation.json).

At 18:06 UTC the other three native jobs were still running. Their newest complete saved checkpoints were X-dist 18,000/22,667 (79.4%), routed X-dist 12,000/22,667 (52.9%) and self-distilled native 12,000/22,667 (52.9%); live training may be ahead of these saved steps. All recorded losses in these snapshots were finite. The routed arm's last saved training row has keep fraction zero in all 28 layers; this is an interim training diagnostic and does not establish a held-out NLL/compute tradeoff or trigger a change to the approved run. [Checkpoint snapshot](setup/evidence/formal-n-dist-completed-20261025T1745Z/checkpoint-progress-snapshot.json).

The completed N-dist job moves from active `jobs` to this Log and receives no further native polling. Tier-A, milestone evaluations, checkpoint return and scientific acceptance remain pending; no formal evaluation has been submitted by this progress check. Original outputs, milestones and scientific settings are preserved.

### 2026-10-26 — All four formal training runs completed

The three remaining formal runs completed successfully at the approved `0c06930c2717cca10d9494822fbb57f97b1bcb8c`:

| Arm                   | Native job        | Completion (UTC)    | Final step | Training loss |
| --------------------- | ----------------- | ------------------- | ---------- | ------------- |
| X-dist                | aded2e55fa790750 | 2026-10-25 18:57:08 | 22,667     | 1.33635       |
| Routed X-dist         | 7c0dda75acffe878  | 2026-10-25 21:00:55 | 22,667     | 1.43577       |
| Self-distilled native | ab7a1385a8964581  | 2026-10-25 21:11:43 | 22,667     | 2.73796       |

N-dist's earlier completion was already reported. All four wrapper/child exit codes are zero, final checkpoint markers record world 4 and step 22,667, and the full trainer histories have finite recorded loss and gradient values. Required milestone markers at 1,000/2,500/5,000/10,000 exist for every arm. Full public receipts and independently checked trainer-state SHA values are in [completion evidence](setup/evidence/formal-completions-20261026/index.json). Training losses use different objectives and are not held-out metrics or a scientific comparison. The routed arm's final training keep fraction is zero; the prescribed held-out NLL comparison is still required before applying its decision rule.

All completed training jobs are retired from native polling. Their ids remain in the spec as the completed training inventory until evaluation jobs are registered; this does not mean they are still running. Tier-A, milestones, S two-pass evaluation, checkpoint return and scientific acceptance remain pending. This update submits no evaluation or follow-on experiment and changes no scientific parameter.

### 2026-10-27: all training complete; prescribed evaluation submitted

All completed training jobs are retired from native polling. The owner already authorized continuing through evaluation without another prompt; firstmate reiterated that instruction on October 26. The original scientific commit, eight arm-specific training outcomes across the two PRs, seeds and evaluation contracts are unchanged.

| Arm           | Evaluation job     | Submitted UTC                    | GPU    |
| ------------- | ------------------ | -------------------------------- | ------ |
| n-dist        | `b1c3e3c35fb12411` | 2026-10-27T02:34:36.004214+00:00 | 1 H100 |
| n-selfdistill | `70d21001f5725f2f` | 2026-10-27T02:34:50.502195+00:00 | 1 H100 |
| x-dist        | `d727e5226bfaac36` | 2026-10-27T02:35:07.815191+00:00 | 1 H100 |
| x-route       | `78f42d09b27bc704` | 2026-10-27T02:35:21.964675+00:00 | 1 H100 |

Each job executes final Tier-A scores and full CAPEval captions, then milestones 1,000 / 2,500 / 5,000 / 10,000 through the original approved launchers. The self-distilled arm additionally scores two-pass COCO-1000 at all five checkpoints. Inputs bind successful training receipts, complete checkpoints and strict source identities. Workers compute full weight SHA256, verify unchanged inputs and validate full output coverage, exact checkpoint, MATH backend and inference path. All jobs read the SHA-verified persistent shared inputs directly, with zero corpus copying on GPU allocations. The existing local runtime lock, source/runtime pins and hardware guards remain intact.

[Operational package, 11 CPU submission/integrity fixtures, deployment readback and four one-shot submissions](setup/merlin-a05-eval/README.md). Each job uses 8 CPUs / 128000 MiB and a 12-hour outer safety limit; this is a timeout bound, not a claimed runtime. No new scientific runs, seeds, parameters, low-utilization exception or scheduled monitor was introduced.

Three CAPEval judge passes per arm will run on CPU after validated captions; full statistics and checkpoint return without optimizer remain required. GPU evaluation submission is not evaluation completion, results-ready, or scientific acceptance.

### 2026-10-27 05:07 UTC — Evaluation advancing; low-utilization warning

Merlin reported two-hour mean **SM 4.9–6.1%**, and **GPU utilization 8.3–12.5%**, on all four original evaluation jobs at 13:01–13:03 SGT. The reported policy warns after two hours and terminates after three sustained hours; no exact termination time or actual kill is established.

Final score verification passed for `n-dist`, `n-selfdistill`; caption files are actively being produced. All four arms have COCO-1000, ReCap-256 and likelihood output files, while the remaining score work has not passed its full gate. Native states were running at 05:03 UTC and the 05:07 public snapshot contains no completion/error receipt. Completed geometry-plus-centroid work took about 70–72 minutes. Sequential image evaluation and mixed CPU/GPU work are potential efficiency limits; no measured NAS, disk or hardware root cause is claimed.

[Warning evidence, raw public verification/timings, and execution-efficiency review](setup/evidence/eval-low-util-20261027T0507Z/README.md). Current jobs, sources and outputs are preserved; no restart, extra allocation, hot edit, scientific change or watchdog exception was performed. Core batching/pipeline changes require review under the frozen-code rule; unchanged authorized work retains its existing authorization. Evaluation, statistical conclusions and scientific acceptance remain incomplete.

### 2026-10-27 06:31 UTC — Platform killed all four evaluation jobs; outputs preserved

Native observation at 06:27:50 UTC confirmed all four jobs `killed` (status 7), with the platform reason explicitly naming three-hour mean SM below 20%. Exact kill times are unknown. Retired jobs: `70d21001f5725f2f`, `78f42d09b27bc704`, `b1c3e3c35fb12411`, `d727e5226bfaac36`. They remain listed as terminal history until replacement jobs exist and have been removed from native polling; the original submission invocations remain consumed. Training remains 4/4 complete.

All four final score units survived and every artifact SHA/size was reverified. Retained CAPEval captions: n-dist 165/300, n-selfdistill 155/300, x-dist 139/300, x-route 169/300 (628/1200 total). Checkpoint identities and caption provenance/keys/nonempty values passed. Partial captions can be resumed under the original settings, but no restart was submitted. Milestones, judges, statistics, checkpoint returns, and the five self-distillation two-pass COCO evaluations remain pending.

[Terminal identity evidence, full-SHA validation and retained caption snapshots](setup/evidence/eval-killed-20261027T0631Z/README.md). Recover only missing work after an efficient execution plan is verified; no scientific source/settings changes, extra arms/seeds, blind replay or timer.

### 2026-10-27 07:03 UTC — finite caption recovery submitted

Four new one-H100 / eight-CPU jobs were submitted exactly once from `setup/merlin-a06-eval-shards`. Native readback: queued; worker execution is not yet established. The common budget ledger reserves eight GPU slots across PR80 and PR82, including queued or unknown submissions.

| Arm           | New job            | Trial     | Missing captions | Fixed shard sizes |
| ------------- | ------------------ | --------- | ---------------- | ----------------- |
| n-dist        | `4f3a03ecbce57b9b` | 304014074 | 135              | 34, 34, 34, 33    |
| n-selfdistill | `6c0de42a9ca901f9` | 304014083 | 145              | 37, 36, 36, 36    |
| x-dist        | `5eb391adbf4821d6` | 304014106 | 161              | 41, 40, 40, 40    |
| x-route       | `94890172d35a8d63` | 304014112 | 131              | 33, 33, 33, 32    |

[Configurations, full source hashes, 28 CPU fixtures, SHA-verified deployment, validation and native receipts](setup/merlin-a06-eval-shards/README.md). Each fixed shard checks one saved caption for exact equivalence before missing-only generation; validation anchors are excluded from coverage. Four useful concurrent processes share the one allocated GPU. Model assets and image inputs use SHA-verified local caches; the full training corpus is not copied. Original checkpoints, greedy/2048/MATH settings, seeds and arms are unchanged. The finite job exits when done; it has no timer, automatic retry or fake GPU load.

`setup/merlin-a06-eval-shards/remaining-work.json` records 21 unsubmitted checkpoint evaluation units for subsequent finite jobs within the same capacity. Complete caption gates enable the original three CPU judge passes per arm. Statistical analysis and original checkpoint returns remain required. Submission is not scientific completion.

### 2026-10-27 — remaining checkpoint units prepared

Prepared and SHA-verified deployment of 17 finite one-GPU checkpoint jobs in [the new operational package](setup/merlin-a07-eval-units/README.md), covering 21 originally approved measurement units. All configurations passed remote frozen-head, training/checkpoint identity, source SHA, missing-output and input checks; 18 CPU integrity/command/submission fixtures passed. These jobs are **prepared, not submitted**. The eight caption allocations currently reserve the full shared GPU capacity; subsequent one-shot submissions must wait for native terminal evidence and preserve the same cap. Original evaluator modules, samples, precision and statistical settings remain unchanged.

### 2026-10-27 — fixed evaluation continuation

The owner authorized finite evaluation shards and disabled the recurring Merlin monitor. The remaining work is now executable in a single closed [batch package](setup/finite-eval-batch-20261027/README.md): 33 one-GPU checkpoint jobs across both PRs (32 milestones plus five S two-pass measurements), and eight caption-gated CPU jobs, each with the original three judge passes. The queue adopts the existing eight caption jobs; it cannot discover other experiments or exceed eight queued/running/unknown GPU allocations, and limits CPU judges to two. It checks fresh PR heads/comments/reviews/approval before each submission, retires native terminal jobs, and stops new dispatch on failure, uncertain submission, changed PR instructions, STOP or its 48-hour deadline. No automatic retry, recurring automation, scientific change or artificial GPU load.

Nine queue CPU fixtures, seven judge fixtures, the prior 18 checkpoint fixtures and remote source/config/resource validation passed without scheduler or judge API calls. All templates/configs/manifests were transferred with full bytes/SHA readback. The batch is prepared at this commit; its exclusive local `evidence/batch-start.json`, `latest.json` and per-task submission receipts distinguish activation from actual downstream submissions. Existing frozen GPU jobs are unchanged. At 07:35 UTC three of eight workers had entered caption computation; DCGM SM samples were unavailable, so GPU-Util readings do not establish SMA recovery. Statistical analysis, checkpoint returns and captain acceptance remain required.

### 2026-10-27 — first caption recovery passed; continuation lock validated

N-dist recovery `4f3a03ecbce57b9b` completed successfully: exactly 300 captions, four saved-output equivalence anchors, retained captions preserved, all output byte/SHA gates passed. Native terminal state is recorded, its GPU slot released and native polling retired. The other three caption jobs were running at 07:51 UTC. [Completion and output gates](setup/finite-eval-batch-b02-20261027/evidence/completed-caption-gates.json).

The first finite queue process stopped before any downstream submission because this NAS rejects blocking flock (errno 38). The corrected [B02 continuation](setup/finite-eval-batch-b02-20261027/README.md) uses the nonblocking lock already used by all one-shot submitters. Ten CPU fixtures and an actual NAS nonblocking lock plus terminal-slot-release transaction passed. Original failed process/state receipts remain preserved; B02 adopts terminal evidence without querying or resubmitting completed jobs. It will be activated once after this status commit; exclusive launch and subsequent submission receipts live under its evidence directory. This is operational recovery only; scientific worker packages are unchanged.

### 2026-10-28: preparation-timeout diagnosis and approved item-worker relaunch

Fresh public receipts confirm all four caption jobs passed (300 images each), with all retained captions and equivalence anchors preserved. PR80 N-dist and N-dist-mix each completed all three CPU judge passes (300 images / 14,965 checklist items per pass, zero failed items). Six CPU judges had not been submitted. Across both PRs, none of the 33 continuation checkpoint jobs scored: the eight attempted jobs failed at `local-checkpoint` after the 1200-second preparation bound, and 25 were never submitted. The old fixed B02 queue stopped on failure; these terminal jobs are retired from polling. This is a checkpoint preparation timeout, not an established watchdog kill, disk exhaustion, training failure or NAS fault. [SHA-verified public receipts](setup/merlin-a09-eval-workers/evidence/previous-workers.json.gz).

The owner authorized relaunch; [firstmate's instruction](https://github.com/leo1oel/small-vlm/pull/82#issuecomment-6468322191) authorizes the item-worker evaluation scripts from merge `462646cc02d55dd03df0a5778a3f2dcc887c18af`. The [new package](setup/merlin-a09-eval-workers/README.md) retains the original scientific model commit and checkpoint bytes. It fixes single-reader large-weight preparation with at most eight range readers total, complete streamed-source and local SHA256, strict identities, atomic publication and public byte/rate/free-disk progress. Original partials remain untouched. Each GPU job remains 1 H100 / 8 CPUs / 128000 MiB; sequential components each use eight item workers, with job-scoped MPS when available and normal CUDA fallback. Numerical backend settings are isolated by fresh component processes. No training, final scores or captions are repeated.

Submitted exactly once: checkpoint canary `4f7c14b0f5e61b9c` (n-selfdistill, step 1000, including S two-pass where required), and CPU judge `8fbc0708174e4693` (n-dist, the original three passes). The [fixed C01 continuation](setup/finite-eval-batch-c01-20261028/README.md) contains the original remaining 33 GPU jobs plus six CPU judges. PR80 N/1000 and PR82 S/1000 must both pass before the other 31 GPU jobs may launch; limits remain eight GPU jobs and two CPU judges. The initial two GPU and two CPU submissions are actual; other tasks are prepared, not submitted. It stops new dispatch on any failure, uncertain submission, changed PR instructions, STOP or its finite deadline. No recurring automation, automatic retry, new arms or scientific acceptance. [Submission and observation evidence](setup/finite-eval-batch-c01-20261028/evidence).

Validation: 22 CPU adapter fixtures per package, 12 finite-queue fixtures, 33 remote configuration checks, six existing caption/judge-input gates and imports in the pinned PyTorch 2.14.1+cu130 runtime passed. Every deployed file was SHA verified. Runtime import checks did not load a model or perform GPU work. Real canary outputs remain the execution gate.

### 2026-10-29: reconcile stopped finite driver and resume only missing evaluations

The local C01 driver stopped at 2026-10-28 15:30:58 UTC on an assertion that a remote observation transaction exited successfully. The public receipt does not establish the underlying SSH/platform cause. Previously submitted workers continued independently: fresh completion-first validation on October 29 verified both canaries, all 29 submitted GPU checkpoint jobs, and all six remaining three-pass judges, including every artifact byte count and SHA. The two earlier PR80 judges also remain fully verified: all eight arms now have three complete passes, 300 images per pass, with zero failed images. Terminal jobs were retired from native polling.

The owner asked to continue. Only four never-invoked configurations were dispatched, exactly once: S/10000 `d12524b619bfe040`, X/10000 `ce43d5b3d56854a5`, R/10000 `e2da83159eccc2f2`, and S/22667 two-pass `7d1af1d81f4efc01`. All preserve the already approved a09 package (1 H100 / 8 CPUs, 9000 seconds); no new driver or recurring automation was installed. Initial native observation at 04:49 UTC: S/10000 running, the other three queued. Public worker starts subsequently appeared for X/10000 and R/10000. No new passed unit is claimed here.

[Public recovery evidence](setup/evidence/resume-20261029/) records the audit and exact submissions. [Preliminary final-checkpoint numbers and paired intervals](preliminary-final-20261029.md) answer firstmate's request; [full summaries](preliminary-final-20261029.json) and `results/<arm>-s42/` retain the numerical evidence. COCO intervals use 10,000 paired image-bootstrap draws at seed 20261014; CAPEval intervals resample images and judge passes. Results remain preliminary and single-seed; no follow-on experiment is authorized by these measurements. Required checkpoint returns remain pending.

### 2026-10-30 — final evaluation verified; checkpoint delivery submitted

Completion-first artifact audit verified every prescribed evaluation and judge, including the last four PR82 units completed on October 29. Terminal job gates and full bytes/SHA are in [closeout evidence](setup/evidence/closeout-20261030/). No terminal job was polled natively or rerun. Final report contains the original primary contrasts/decision rules, learning curves and cost/retention analyses. Original model commits, settings, seed and arms remain unchanged.

CPU-only return `2c6e0a838a9a6f4c` submitted once at 2026-10-30T14:20:59.143345+00:00: 8 CPUs / 32 GB / zero GPUs, fixed 24-hour bound. [Package and submission evidence](setup/checkpoint-return-r01-20261030/README.md). Returns 20 approved checkpoints to `data/yiming/small-vlm/runs/seed/2026-10-24-route-selfdistill/<arm>-s42/checkpoint-<step>/`, model/config/tokenizer/trainer and Stage1 stream-state files only; no optimizer. The existing eight-reader cache computes source-order SHA during one NAS copy and rechecks the local SHA; the approved Azure utility performs complete blob byte/SHA readback. Reuse remains strict and partials fail closed. Thirty-two CPU fixtures passed without real scheduler/secret calls. W&B synchronization is restricted to this experiment's completed training run directories. No recurring automation was created.

The review copy of the now-terminal evaluation package's large benchmark manifest was losslessly gzipped to respect repository artifact limits; original byte/SHA identity is recorded and remote deployed bytes remain unchanged. Original checkpoints and outputs remain on Merlin pending captain confirmation.

### 2026-10-30 — W&B delivery verified

All 4 original training runs passed synchronization and API name/group readback at the approved scientific commit. The [public W&B gate](setup/checkpoint-return-r01-20261030/evidence/worker/wandb-gate.json) binds every run URL. Azure upload/readback is running separately; no completion or allocation-release claim is made.

### 2026-10-30 — owner-requested parallel checkpoint return

The owner requested parallel/multiple-shard delivery. Original r01 was stopped through its existing STOP interface after a newly verified checkpoint, with public terminal evidence: 9 complete checkpoint records retained. This was an operational handoff, not a training/evaluation failure. W&B sync is already complete and is not repeated. No hot edits or checkpoint deletion occurred; old incomplete local caches remain preserved.

Fresh CPU submissions: `fed295d691cd1a32` (5 checkpoints, 17727173811 bytes) and `c427beb2d86bff81` (6 checkpoints, 20830698939 bytes), each 8 CPU / 32 GB / zero GPU / 24-hour bound. Across the two PRs there are four disjoint shards. Every old parent terminal/config/STOP/cache record is pinned; partition coverage and non-overlap are checked before submission and worker start. Final checkpoints are visited first within each owned run.

The original Azure uploader still uses one stream per shard and complete byte/SHA readback; verified Azure files are reused. Worker-local staging stays at eight bounded reads under one lock, with strict complete-cache reuse. The final aggregate rejects duplicate/missing steps and byte/model-SHA mismatches before emitting fetch-compatible checkpoint records. All 52 CPU fixtures passed without real scheduler/secret calls. [Frozen parallel package and submission receipts](setup/checkpoint-return-r02-parallel-20261030/README.md). No recurring automation or scientific changes.

The initial boundary observer was reconciled without job replay after an observation transaction error. A subsequent public receipt identified FileNotFoundError during atomic progress publication; PR80's issued STOP was preserved, and PR82 was stopped separately at its already verified checkpoint boundary. Both terminal receipts were checked before any replacement submission.

### 2026-10-31 — delivery verified; owner conclusions accepted

The [owner decision](https://github.com/leo1oel/small-vlm/pull/82#issuecomment-6529805993), recorded at 2026-10-30T17:57:35Z, accepts the final-report conclusions and requests no further runs. Both finite CPU return shards passed (child and wrapper exit 0); the last worker finished at 2026-10-30T17:13:58.898963+00:00. Completion-first collection made no post-terminal native queries.

Full delivery was aggregated and independently checked on 2026-10-31: **20 checkpoints / 190 files / 69,397,081,706 bytes**, with exact prescribed step coverage, disjoint shard ownership, source-model identity, byte/SHA verification and no optimizer state. Verified parent records were retained; fetch-compatible `results/<arm>-s42/checkpoints.json` records are committed for every run. [Delivery summary](setup/evidence/delivery-verified-20261031/summary.json), [aggregate gate](setup/checkpoint-return-r02-parallel-20261030/evidence/delivery-gate.json), and [public receipt transfer SHA records](setup/evidence/delivery-verified-20261031/public-artifact-transfer.json). The raw technical gates remain unchanged: their `scientific_acceptance: false` means the gate itself grants no scientific acceptance; the separate owner decision supplies that acceptance.

All original W&B runs were already synced and verified. No training/evaluation was repeated and no recurring task was created. Runner work is complete; firstmate handles the main merge. Checkpoints, partials and original outputs remain preserved pending captain confirmation of receipt.

### 2026-10-31 — owner acceptance recorded for the main merge

On 2026-10-30 the owner accepted the final report ("是的, 我同意"). Arm R is inconclusive about routing itself: the hard router collapsed, so its failed quality gate says nothing about a working router, and a follow-up is under way. Arm S closes 13.4% of the N-dist to X-dist gap, and its shared-weight teacher is 0.091 nats worse than X-dist. Firstmate lands these results on main in a replacement of [PR #82](https://github.com/leo1oel/small-vlm/pull/82); the Results, tldr and records above are the runner's, unchanged.
