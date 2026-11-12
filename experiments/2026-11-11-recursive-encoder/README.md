---
id: 2026-11-11-recursive-encoder
title: "Arm L: the two-pass path's encoding pass looped with shared weights, and whether its depth curve says recursion"
# proposed -> approved -> running -> results -> done, or abandoned (docs/experiment-workflow.md)
status: running
owner: firstmate (svlm-true-recursive-arm-l)
# The agent that launches it once approved. The runner:<name> label on the Linear issue wins over this field; empty means tillicum, the captain's own agent (docs/experiment-workflow.md#runners).
runner: tillicum
question: Does looping the two-pass path's encoding pass three times on shared weights, with a zero-init multi-layer connector residual between iterations, beat P on COCO-1000 content-token NLL, and does the trained checkpoint's K = 1..5 depth curve behave like a recursion rather than a three-stage pipeline?
pr: https://github.com/leo1oel/small-vlm/pull/117
# Linear issue (e.g. SMA-12) where the captain discusses and approves; `new --from-linear`, `new --create-linear` or `link` fills it.
linear:
branch: fm/svlm-true-recursive-arm-l
# Full SHA the jobs run, recorded at approval. Later commits may only touch experiments/.
commit: 21e55c7e04fff6c07778218621d43d634598684d
config: exp-campaign-n-loop
launcher: VLM_EXPERIMENT=2026-11-11-recursive-encoder VLM_RUNS_ROOT=/gpfs/scrubbed/jiawei/svlm-true-recursive-arm-l devtools/campaign.py submit n-loop --size 0.6b --seed 42
# The cluster profile the jobs run on (docs/clusters/<name>.md); required once launched.
cluster: tillicum
# Absolute path on the runner's cluster, normally $VLM_RUNS_ROOT/<id>.
output_root: /gpfs/scrubbed/jiawei/svlm-true-recursive-arm-l
gpu_budget: one 4 x H200 training run of about 35 GPU-hours, plus about 5 GPU-hours of MIG scoring (tier A, the K = 1..5 elasticity sweep, the per-iteration word-level probe and the cost report); about 40 H200-hours, roughly $36
# The Slurm jobs (or, off Slurm, launch ids) whose completion finishes the run; move superseded jobs to the Log.
jobs:
  - {id: 459301, kind: train}
  - {id: 459302, kind: eval-scores}
  - {id: 459303, kind: eval-captions}
  - {id: 459304, kind: judge}
  - {id: 459305, kind: eval-summary}
  - {id: 458820, kind: smoke}
  - {id: 459158, kind: smoke-eval}
  - {id: 459295, kind: smoke-eval}
result:
# The TL;DR `sync` keeps at the top of the Linear issue, in plain words a researcher reads in 15 seconds: numbers with their interval, no job ids or internal arm names (docs/experiment-workflow.md#the-tldr).
tldr:
  question: Does running the image-encoding stage three times through the same weights, feeding each run's output back into the next, read better than running it once?
  answer:
  meaning:
  needs_decision:
  progress: proposed; smoke pending
  eta:
  setup:
    Arms: "one, n-loop: P with its encoding pass looped K = 3 times on shared weights; every comparator row is already committed"
    Model: Qwen3-0.6B native (encoder-free), ARM-E fp32 Stage-1 transplant checkpoint-12520, plus 4.20M new parameters (+0.54%)
    Data: E1.1 caption recipe, identical to P
    Steps x batch: 22,667 steps x 64k tokens (4 GPUs x GA 2 x 8k)
    LR schedule: 2e-5 cosine, warmup 0.03
    Precision: bf16 with fp32 master weights, sdpa_xmodal
    Seeds: one, 42
    Compute: Tillicum, 4 x H200, about 9 h wall
# Checkpoints the runner uploads to Azure for later analysis (devtools/checkpoint_return.py): always the final one of every run, plus these steps; optimizer: true adds optimizer and resume state.
return_checkpoints: {steps: [], optimizer: false}
# W&B (project small-vlm, group = id; runs are named <id>/<arm>): `experiments.py wandb <id>` and `sync` fill runs with each arm's run URL; report is an optional W&B report URL.
wandb:
  runs: {}
  report:
---

# Arm L: the two-pass path's encoding pass looped with shared weights

P (`n-twopass`, SMA-65) closes 0.945 [0.913, 0.977] of the native-to-tower COCO content-token gap by training a native model on its two-pass caption CE alone: an encoding pass that puts image rows on the image weights under the `image_encoder` mask, then a reading pass that splices those rows back as plain tokens and reads them on the text weights.
This arm asks whether that encoding pass is worth running more than once, on the same weights, with a state carried between runs.

The design is the one a literature scout recommended after reading seven recursion papers against our own P-arm evidence (2602.02156, 2610.21323, 2602.09080, 2610.30824, 2610.34563, 2608.01534, 2610.33517).
It is a firstmate direct-PR arm run on Tillicum, so it has no Linear issue; the GPU budget below was authorized before it was written.

## Question and hypothesis

Three results of ours point at the encoding pass rather than the reading pass as the place a loop could help.

- The pass-1 depth dose-response rises monotonically to depth 24, where it closes 1.142 of G, past the full path: how well the image rows are encoded is the binding axis right now (`experiments/2026-11-11-p-mechanism`).
- Running the *reading* pass again makes every condition worse: three-pass T3 raw loses 0.481 of G and T4 loses 2.598, and even after a fitted ridge map back into pass 1's space T3 still loses 0.039 [0.021, 0.057] (`experiments/2026-11-10-three-pass`).
- P beats S-own by sending a *bigger* message, not a better-used one: image-specific DLA per unit is 2.73 for P against 2.75 for X-dist, already level, while `‖m‖/‖x‖` is 0.447 against S-own's 0.309 (`experiments/2026-11-09-image-message-dla`). The message is what the encoding pass produces.

So the hypothesis is that three encoding iterations produce rows the same reading pass reads better, and that the gain survives the controls below.

The honest counter-evidence is recorded in **Adverse prior** at the end; it is the reason the depth curve, not the headline NLL, is the primary read-out.

## Design

| Arm      | What differs                                                                       | Command or overrides                                       |
| -------- | ---------------------------------------------------------------------------------- | ---------------------------------------------------------- |
| `n-loop` | `model.recursive_encode.{enabled: true, iterations: 3, fuse_layers: [14, 24, 28]}` | `devtools/campaign.py submit n-loop --size 0.6b --seed 42` |
| P        | nothing; the committed comparator rows are reused, not rerun                       | `experiments/2026-11-10-sma65-tillicum-readout/results/`   |

Everything not in that table is P's E1.1 recipe: the same Stage-1 transplant, data, 22,667 steps at 64k tokens, 2e-5 cosine with 0.03 warmup, seed 42, `sdpa_xmodal`.
`exp-campaign-n-loop` inherits `exp-campaign-n-twopass` and adds exactly those three lines.

### What the loop does

Write `V^(1)` for the image rows' stem embeddings and `F` for the 28-layer decoder under pass 1's own machinery (the visual experts' Q/K/V/O, the `image_encoder` mask, the 2D image MRoPE).

```text
H^(k)   = F(V^(k))                                  # pass 1, unchanged, image rows only
V^(k+1) = V^(1) + scale * (sum_l A_l(H_l^(k)) + e_k)   # l in {14, 24, 28}
A_l(h)  = MLP_l(h / rms(h))                         # two-layer GELU, output layer zero-init
```

`scale` is each row's own stem RMS, the scale the committed splice already uses.
Four properties carry the design:

1. **The residual is written onto the stem, never over it.** This is RecursiveVLM's Eq. 11-13 and also our own known fix: the B0 and E2-raw conditions that *replaced* the rows collapsed.
1. **The fuse layers come from our dose-response, not from a paper.** 14 is C1's split boundary, where the reading pass stops re-encoding image rows near-linearly (its ridge map holds R² = 0.794); 24 is the dose-response maximum; 28 is the layer the splice reads, and its connector *is* P's existing `self_distill.teacher_connector`, so it costs no new parameters.
1. **Only image rows loop.** Text never enters the encoding pass, so no text compute is repeated and no later text attends a changed image KV cache.
1. **The reading pass is untouched and still runs once**, so the reading-side inference cost is exactly P's.

### Loss

The loss is P's two-pass caption CE alone — no single-pass CE, no KL — with geometric per-iteration weights `w_k ∝ 0.6^(K-k)`, normalized: (0.184, 0.306, 0.510) for K = 3.
Each optimizer step draws one `k ~ Categorical(w)` (AdaLoop's unbiased depth sampling), unrolls to iteration k and takes that CE, which estimates `sum_k w_k CE_k` at an expected 2.33 encoding iterations instead of 3.
The draw is seeded by the step, so every rank runs the same graph.

**Why per-iteration supervision here is not S-own's conflict.** 2610.33517 and our own S-own (0.740 recovery against P's 0.945) both show that training a single-pass and a two-pass read-out together costs accuracy. In S-own the single-pass CE supervises `lm_head` on *pass 1's text rows* — a different mask, different weights, a read-out the two-pass path never uses — so it is genuinely a second task. Here iteration k's compute is a strict prefix of iteration k+1's (`H^(k)` is the only input to `V^(k+1)`) and the reader is the same function on every k, so `sum_k w_k CE_k` is deep supervision along one trajectory. Drop criterion 3 below is what falsifies that argument.

### Parameters

| Item                               |                       Count |
| ---------------------------------- | --------------------------: |
| connector at layer 14              |                   2,099,200 |
| connector at layer 24              |                   2,099,200 |
| connector at layer 28              | 0 (P's `teacher_connector`) |
| iteration embeddings (K-1 x 1,024) |                       2,048 |
| **net, against P**                 |      **4,200,448 (+0.54%)** |

For scale, P+R's separate image reader added 58.7M (+7.6%) and was dropped.
Every connector output layer and every embedding starts at zero, so a fresh Arm L is bit-identical to P and `iterations: 1` stays bit-identical after training (`tests/test_recursive_encode.py`).

### Cost, stated plainly

Prefill is about 2.0x P's: each extra encoding pass adds roughly 50% of the two-pass prefill (61.04 ms two-pass, 91.57 ms at three passes, measured on a MIG slice in `experiments/2026-11-10-three-pass/results/own/cost/inference-cost.json`), so K = 3 lands near 122 ms where P sits level with the external tower at 61 ms.
Training is about 1.67x P's: 1.41 s/step against 0.84, or 35.4 GPU-h against 21.2.

There is **no FLOP-matched non-loop control in this budget**, and that is the design's most attackable point — most of the seven papers' loops shrink or vanish once such a control is run.
The two controls we do have cost nothing: the same checkpoint scored at `K = 1` is exactly parameter- and compute-matched to P, and the existing depth-24 dose-response point already reaches 1.142 of G with *less* encoding compute than the full path, which rules out half of the "more compute always helps" explanation.
The single most valuable follow-up, if an outcome justifies it, is P trained for 1.67x the steps (37,900).

## Run

Environment: cluster `tillicum` ([`docs/clusters/tillicum.md`](../../docs/clusters/tillicum.md)), venv `/gpfs/scrubbed/jiawei/venvs/small-vlm-t214` (torch 2.14.1, transformers 5.19.0), 4 x H200 on `gpu-h200`.
Checkpoints, logs and scratch all live under `/gpfs/scrubbed/jiawei/svlm-true-recursive-arm-l/`, because `/gpfs/projects/krishna` is full.

```bash
# from a checkout at `commit`
VLM_EXPERIMENT=2026-11-11-recursive-encoder VLM_ARM=n-loop VLM_RUNS_ROOT=/gpfs/scrubbed/jiawei/svlm-true-recursive-arm-l \
  devtools/campaign.py submit n-loop --size 0.6b --seed 42 --mode full
```

`devtools/train_campaign.slurm` saves a full checkpoint 30 minutes before the wall limit, stops and requeues itself, and the requeued job resumes from it, so the run survives a wall-clock boundary; `--time` is sized from the smoke's measured step time with margin.

Smoke check before the full run: job 458820, one H200 under `--qos=debug` with `--mode smoke --gpus 1`, four steps; the eval-side checks are 459158. What they showed is in the Log.

## Expected outputs

- Checkpoints: `/gpfs/scrubbed/jiawei/svlm-true-recursive-arm-l/2026-11-11-recursive-encoder/n-loop/0.6b/s42/cosine/checkpoint-*` (the campaign root `VLM_RUNS_ROOT` points at, `-smoke` beside it for a smoke).
- Logs: `/gpfs/scrubbed/jiawei/svlm-true-recursive-arm-l/logs/%x-%j.out`, which is `$VLM_RUNS_ROOT/logs`.
- Evaluation outputs: `/gpfs/scrubbed/jiawei/svlm-true-recursive-arm-l/eval/<condition>/`, collected into `results/<condition>/` next to this file: `k1` ... `k5` for the depth curve, `off` for the anchor's loop-less view, `tier-a` for the trained depth's full tier A.

## Evaluation plan

All of it runs on Tillicum MIG slices with the committed scorers, through [`score.sh`](score.sh), and is read out by [`readout.py`](readout.py) against the comparator rows already committed in `experiments/2026-11-10-sma65-tillicum-readout/results/`: `n-dist-s42`, `x-dist-s42`, `n-twopass-s42-twopass` (P), `n-reader-sep-s42` (R-SEP) and `n-selfdistill-own-s42-twopass` (S-own).
Statistics are that experiment's: one shared set of bootstrap draws per measurement (10,000 over items, 2,000 over 500 POPE image clusters, seed 20261014), so an arm-to-arm comparison is a paired difference.
Margins are SMA-64/65/66's: COCO NLL and shuffled gap 0.012 nats, ReCap-256 0.003 nats, POPE AUROC and SugarCrepe 0.01, ImageNet-100 0.02.

**Anchor, which must pass before anything else is believed.** Score the trained checkpoint at `K = 1` and score it again with `recursive_encode.enabled=false`; the two must agree image by image to the last bit. That proves `iterations: 1` is still P's path on *trained* weights, not only at init, and it is the same anchor the three-pass and p-mechanism experiments used.

**Tier A** (`SELF_DISTILL_PATH=two_pass devtools/eval_tier_a.sh`, with `PASSES=1` so CAPEval runs one judge pass): COCO-1000 caption- and content-token NLL with the shuffled gap, ReCap-256 NLL in fp32, POPE and SugarCrepe with and without the closing period, ImageNet-100 zero-shot in both forms, CAPEval C and P.

**The depth curve (K = 1, 2, 3, 4, 5), this arm's primary read-out.** COCO-1000 content NLL and ReCap-256 NLL at each depth, through `--recursive-iterations`; past K = 3 the last iteration embedding repeats (LoopViT's identity extrapolation).
P's own third pass is the contrast: it collapses, at -1.744 raw G on the best three-pass condition and with no three- or four-pass condition beating two passes anywhere.

**Per-iteration encoding quality.** `devtools/image_word_level.py` at `--recursive-iterations 1, 2, 3`, class-held-out ridge map, five shuffled-name tables, a random-init floor, on the same bootstrap draws as the existing N-dist / X-dist / P streams. P's encoding pass reads 0.34 at layer 28 (shuffled 0.05) against the tower's 0.36.

**Cost.** `devtools/inference_cost.py` at `K = 1, 2, 3`, for parameters, prefill FLOPs and wall time, so the cost ratio in the Results is measured rather than estimated.

### Decision rule, written before the run

Arm L must beat P on COCO-1000 content NLL by more than the 0.012-nat margin (closing more than 0.98 of G), and must not be worse than P by a counted amount on any of COCO content NLL, ImageNet-100 period-free top-1, SugarCrepe pooled, or POPE AUROC image-only.

Any one of these five drops the line:

1. Arm L is not better than P on COCO content NLL (the interval does not exclude zero) — 1.67x the training cost and 2.0x the prefill bought nothing.
1. `K = 4` collapses (more than 0.05 nats worse than `K = 3`) — it is a three-stage pipeline, not a recursion.
1. `K = 1` is clearly worse than P (outside 0.012 nats of 4.3527, e.g. back near S-own's 4.4223) — the prefix argument is wrong and the per-iteration supervision has re-created S-own's conflict; the repair to evaluate next would be supervising only the last iteration.
1. Content NLL improves but image dependence falls below P's 1.1942 — the gain is a language prior, as the depth-24 pattern is, not vision.
1. Any counted deficit on the benchmark set above — the rule SMA-65 used to drop P+R.

Supporting, not go/no-go: per-iteration word-level top-1 should be monotone non-decreasing and `H^(3)` above P's 0.34, and the logged state change `‖V^(k+1) − V^(k)‖/‖V^(k)‖` should shrink with k, because a recursion's state contracts while a pipeline's next stage has no reason to.

## Adverse prior

2610.33517 extends its native Parcae architecture — one *designed* for recurrence — with a loop, and the loop does not beat the same budget spent on continued non-looped training (its Table 38 is positive throughout).
Rauba et al. 2026 reach the same conclusion more broadly: transplanting latent recursion into autoregressive architectures does not reliably pay.
Neither setting is an encoder-free native VLM and neither has a Stage-1 distillation prior, so they are not a reason to skip the experiment, but if drop criterion 1 fires they are the simplest explanation and should be reported as such.

## Results

Filled at the results stage.

## Log

- 2026-11-11: proposed; code, tests and launcher written.
- 2026-11-12: smoke and pre-launch validation on Tillicum.
    Every module load in a batch job had been failing (the scheduler's `BASH_ENV` points lmod at the admin module tree, not the cluster's), which killed the first attempt three seconds in; `vlm_load_modules` now retries after sourcing the system profile.
    Smoke 458820 (1 x H200, `--mode smoke`, 4 steps) runs the loop: `recursive_encoder: 4.2M (100.0% of 4.2M) [trainable]`, exactly the +4.20M the design predicts, the two connectors for layers 14 and 24 with layer 28 sharing the teacher's, and the per-step log carries `recursive_depth` 3, 1, 2, 1 — AdaLoop's draw from (0.184, 0.306, 0.510) — with `recursive_state_change` exactly 0 at the first step, which is the zero start being real.
    `install_recursive_encoder` had refused every run because it read `config.self_distill`, which `load_model` sets only after construction; the requirement now lives in `load_model`'s early config validation.
    Job 459158 scored the smoke checkpoint at `K = 1` and against a loop-less view of the same weights: the rows agree **to the last bit** on every field of all 8 images, so the anchor holds on trained weights and not only at init.
- 2026-11-12: the launch was held, and 459281 cancelled before it started, because the depth curve would have been a flat line for a tooling reason.
    `attention_bridge_common.run_prepared_backbone` runs the two-pass readout itself rather than going through the model's forward, and COCO-1000, the likelihood suite and the word-level probe all score through it — so the loop never ran on the route that produces this arm's primary metric, whatever `--recursive-iterations` was set to.
    Nothing would have failed: the `K = 1..5` sweep would have scored the same NLL five times, drop criterion 2 would have read that flat line as a three-stage pipeline, and the anchor would have passed because neither side looped.
    What caught it was the scorer's own forward-vs-scorer self-check, which failed at `K = 3` by 0.193 nats while passing at `K = 1` — the model's forward looped and the scorer did not.
    The loop now runs in that helper too, through the same shared functions; the new test scores the tapped route at `K = 1..4` and fails without the fix.
    Job 459295 then measured the real thing on the smoke checkpoint: `K = 1` agrees with the loop-less view to the last bit, `K = 2, 3, 4, 5` each move the scored rows, and the self-check passes at all five depths.
    `tests/test_recursive_encode.py` is 19 passing tests; the full suite is 1911 passing.
    `commit:` is re-recorded as `21e55c7e`, which carries the prek fixes the hooks wanted on the new files (`readout.py` unformatted and importing `json` unused, the design's formula block with no language); its only training-relevant difference from `f6e0b611` is a `ruff format` line-join inside one error message, so the queued jobs were left alone.
    The launchers run `REPO=$PWD` against this worktree at job start rather than a frozen copy, so the commit worth recording is the one whose tree the jobs will read; later commits touch only `experiments/`.
