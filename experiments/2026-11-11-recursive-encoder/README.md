---
id: 2026-11-11-recursive-encoder
title: "Arm L: the two-pass path's encoding pass looped with shared weights, and whether its depth curve says recursion"
# proposed -> approved -> running -> results -> done, or abandoned (docs/experiment-workflow.md)
status: results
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
gpu_budget: one 4 x H200 training run of about 35 GPU-hours, plus about 5 GPU-hours of MIG scoring (tier A, the K = 1..5 elasticity sweep, the per-iteration word-level probe and the cost report); about 40 H200-hours, roughly $36. Used 25.6 H200-hours of training and about 10 MIG slice-hours of scoring and checks (about 1.5 H200-hours), roughly $25
# The Slurm jobs (or, off Slurm, launch ids) whose completion finishes the run; move superseded jobs to the Log.
jobs:
  - {id: 459301, kind: train}
  - {id: 463223, kind: eval-depth}
  - {id: 463224, kind: eval-depth}
  - {id: 463225, kind: eval-depth}
  - {id: 463226, kind: eval-depth}
  - {id: 463227, kind: eval-depth}
  - {id: 463228, kind: eval-anchor}
  - {id: 463229, kind: eval-cost}
  - {id: 463234, kind: eval-scores}
  - {id: 463235, kind: eval-scores}
  - {id: 463277, kind: eval-summary}
  - {id: 463401, kind: eval-summary}
  - {id: 458820, kind: smoke}
  - {id: 459158, kind: smoke-eval}
  - {id: 459295, kind: smoke-eval}
result: "Dropped by criterion 1: at its trained depth (K = 3) Arm L matches P on COCO-1000 content-token NLL, +0.0013 [-0.0057, +0.0082] nats (0.941 of G against 0.945), and matches it on every benchmark; the depth curve gains only from K = 1 to 2 (-0.0065 nats) and holds flat to K = 5, at 2.0x P's prefill"
# The TL;DR `sync` keeps at the top of the Linear issue, in plain words a researcher reads in 15 seconds: numbers with their interval, no job ids or internal arm names (docs/experiment-workflow.md#the-tldr).
tldr:
  question: Does running the image-encoding stage three times through the same weights, feeding each run's output back into the next, read better than running it once?
  answer: No. Run three times, the encoding stage matches the run-once model on held-out COCO caption likelihood (+0.001 nats per token, 95% CI -0.006 to +0.008) and on every benchmark, while taking twice as long to process an image.
  meaning: "The pre-registered drop rule fired, so the line stops. The loop is stable at extra depths it never trained, unlike re-running an untrained pass, but its second run only wins back what training the loop cost the first, and its third adds nothing."
  needs_decision:
  progress: results; training and every scoring job done
  eta:
  setup:
    Arms: "one, n-loop: P with its encoding pass looped K = 3 times on shared weights; every comparator row is already committed"
    Model: Qwen3-0.6B native (encoder-free), ARM-E fp32 Stage-1 transplant checkpoint-12520, plus 4.20M new parameters (+0.54%)
    Data: E1.1 caption recipe, identical to P
    Steps x batch: 22,667 steps x 64k tokens (4 GPUs x GA 2 x 8k)
    LR schedule: 2e-5 cosine, warmup 0.03
    Precision: bf16 with fp32 master weights, sdpa_xmodal
    Seeds: one, 42
    Compute: Tillicum, 4 x H200, 6.4 h wall (25.6 H200-h), plus about 10 MIG slice-hours of scoring
# Checkpoints the runner uploads to Azure for later analysis (devtools/checkpoint_return.py): always the final one of every run, plus these steps; optimizer: true adds optimizer and resume state.
return_checkpoints: {steps: [], optimizer: false}
# W&B (project small-vlm, group = id; runs are named <id>/<arm>): `experiments.py wandb <id>` and `sync` fill runs with each arm's run URL; report is an optional W&B report URL.
wandb:
  runs: {n-loop: "https://wandb.ai/leonardo666-tsinghua-university/small-vlm/runs/84f311948919808b"}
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

Evaluation, on MIG slices from this worktree at `45f40d4c` (its only difference from `commit:` is this README), against the final checkpoint (`model.safetensors` sha256 `a2f92ebe306bb4151e911a7263ee9bcfe91b98a5852a0fc557f0ce9a577efa03`):

```bash
CK=/gpfs/scrubbed/jiawei/svlm-true-recursive-arm-l/2026-11-11-recursive-encoder/n-loop/0.6b/s42/cosine/checkpoint-22667
P=/gpfs/scrubbed/jiawei/svlm-sma65-tillicum-score/ckpt/n-twopass-s42/checkpoint-22667
SHA=a2f92ebe306bb4151e911a7263ee9bcfe91b98a5852a0fc557f0ce9a577efa03
S=experiments/2026-11-11-recursive-encoder/score.sh
export REPO=$PWD VLM_RUNS_ROOT=/gpfs/scrubbed/jiawei/svlm-true-recursive-arm-l
for k in 1 2 3; do devtools/submit.sh eval --time=01:30:00 $S k$k $CK $SHA coco,recap,word $k; done  # 463223-463225
for k in 4 5; do devtools/submit.sh eval --time=01:15:00 $S k$k $CK $SHA coco,recap $k; done        # 463226-463227
devtools/submit.sh eval --time=00:30:00 $S off $CK $SHA coco off                                     # 463228, the anchor
devtools/submit.sh eval --time=01:00:00 experiments/2026-11-11-recursive-encoder/cost.sh $CK $P      # 463229
devtools/submit.sh eval --time=04:00:00 $S tier-a $CK $SHA pope_sc 0                                 # 463234
devtools/submit.sh eval --time=03:00:00 $S tier-a $CK $SHA coco,recap,imagenet 0                     # 463235
# then, on a MIG slice (CPU work; the readout's bootstrap draws do not fit the login node):
#   image_word_level.py analyze <eval>/words-summary --run n-dist=... --run x-dist=... --run p=...
#     --run n-dist-random=... --run arm-l-k1=<eval>/k1/word-level.npz --tower x-dist   (the committed
#     streams are p-mechanism's, /gpfs/scrubbed/jiawei/svlm-p-mechanism/run/words/)
#   experiments/2026-11-11-recursive-encoder/collect.sh <eval> k1 k2 k3 k4 k5 off tier-a cost
#   python experiments/2026-11-11-recursive-encoder/readout.py --check
#   python -I experiments/2026-11-11-recursive-encoder/plot_depth_curve.py
#   python -I experiments/2026-11-11-recursive-encoder/train_depth_ce.py <logs>/campaign-train-459301.out results/train-depth-ce.json
```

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

**Drop criterion 1 fired, so the line is dropped, as the decision rule says.**
At its trained depth (K = 3) Arm L *matches* P on COCO-1000 content-token NLL instead of beating it: +0.0013 [−0.0057, +0.0082] nats, closing 0.941 [0.908, 0.974] of G against P's 0.945 [0.913, 0.977].
The other four criteria pass, and the depth curve does look like a recursion rather than a three-stage pipeline: the second iteration improves on the first by −0.0065 [−0.0104, −0.0026] nats, the third adds nothing, and K = 4 and 5 hold flat to within 0.001 nats.
But what the second iteration buys is mostly the 0.0068 nats the looped model gave up against P at K = 1, so the loop spends 2.0x P's prefill to arrive back at P.
The one thing it does add is image dependence: the shuffled-image gap is 0.0126 [0.0026, 0.0225] nats above P's at K = 3, just over the 0.012 margin, with no matching NLL gain.

![Arm L at K = 1..5 minus P, COCO-1000 content-token NLL and shuffled gap, paired 95% intervals](figures/depth-curve.svg)

The training run is [`n-loop` on W&B](https://wandb.ai/leonardo666-tsinghua-university/small-vlm/runs/84f311948919808b) (loss, `caption_two_pass_ce`, `recursive_depth` and `recursive_state_change` per step).

**The depth curve** (`results/k1` ... `results/k5`; `readout.md`, `readout.json`): the same checkpoint scored at each encoding depth K, every contrast on the same 10,000 paired bootstrap draws over the 1,000 COCO images (256 ReCap items), against P's committed rows.

|               K |        COCO content NLL |                        − P |                  − (K = 1) |           Share of G |           Shuffled gap − P |          ReCap-256 NLL − P | Prefill, ms |
| --------------: | ----------------------: | -------------------------: | -------------------------: | -------------------: | -------------------------: | -------------------------: | ----------: |
|               P | 4.3527 [4.2807, 4.4241] |                            |                            | 0.945 [0.913, 0.977] |                            |                            |        62.1 |
|               1 |                  4.3595 | +0.0068 [−0.0001, +0.0136] |                            | 0.925 [0.892, 0.958] | −0.0061 [−0.0158, +0.0034] | +0.0019 [+0.0010, +0.0028] |        62.1 |
|               2 |                  4.3531 | +0.0004 [−0.0065, +0.0071] | −0.0065 [−0.0104, −0.0026] | 0.944 [0.911, 0.977] | +0.0110 [+0.0011, +0.0208] | −0.0002 [−0.0012, +0.0008] |        93.0 |
| **3** (trained) |                  4.3540 | +0.0013 [−0.0057, +0.0082] | −0.0056 [−0.0098, −0.0013] | 0.941 [0.908, 0.974] | +0.0126 [+0.0026, +0.0225] | −0.0003 [−0.0013, +0.0007] |       123.9 |
|               4 |                  4.3539 | +0.0012 [−0.0059, +0.0083] | −0.0057 [−0.0100, −0.0013] | 0.941 [0.908, 0.974] | +0.0130 [+0.0028, +0.0229] | −0.0003 [−0.0013, +0.0007] |             |
|               5 |                  4.3530 | +0.0004 [−0.0067, +0.0074] | −0.0065 [−0.0109, −0.0021] | 0.944 [0.911, 0.976] | +0.0132 [+0.0031, +0.0232] | −0.0003 [−0.0013, +0.0007] |             |

K = 3 − K = 2 is +0.0009 [−0.0008, +0.0026] nats on COCO and −0.0001 [−0.0003, +0.0001] on ReCap: the gain stops at the second iteration.
Every K-to-K difference in NLL is inside its margin, so none counts by the SMA-64 rule; the K = 1 → 2 step is real (its interval excludes zero on COCO and on ReCap) but small.
On the shuffled gap it does count: K = 2..5 sit 0.017-0.019 nats above K = 1 (K = 3 − K = 1 is +0.0187 [+0.0125, +0.0247]).
ReCap-256 repeats the COCO shape at a fifth of the size: K = 1 sits 0.0019 nats behind P, K = 2..5 sit level with it, and no depth beats it.
Prefill is the median over 100 COCO-1000 images on one MIG 1g.18gb slice, P and Arm L in the same job (`results/cost/inference-cost.json`); prefill FLOPs for the first image are 628, 628, 950 and 1,272 GFLOP for P and K = 1, 2, 3.

**Anchor.** K = 1 and the loop-less view of the same trained weights agree to the last bit on every field of all 1,000 images (`results/k1`, `results/off`), so `iterations: 1` is P's path on trained weights as well as at init, and the K = 1 row above is exactly P's architecture and compute.
The trained-depth tier-A COCO rows (`results/tier-a`) equal the K = 3 rows to the last bit, which is the depth override and the trained default agreeing.

**Against P at the trained depth** (`results/tier-a`, the decision rule's benchmark set and the rest of tier A; margins SMA-64/65/66's):

| Measurement                                        |            Arm L, K = 3 |      P |                  Arm L − P | Verdict |
| -------------------------------------------------- | ----------------------: | -----: | -------------------------: | ------- |
| COCO-1000 content-token NLL (set B)                | 4.3540 [4.2821, 4.4256] | 4.3527 | +0.0013 [−0.0057, +0.0082] | matches |
| COCO-1000 caption-token NLL                        |                  4.5761 | 4.5731 | +0.0030 [−0.0035, +0.0097] | matches |
| COCO-1000 content-token shuffled gap               |                  1.2068 | 1.1942 | +0.0126 [+0.0026, +0.0225] | better  |
| ReCap-256 NLL                                      |                  1.3635 | 1.3638 | −0.0003 [−0.0013, +0.0007] | matches |
| ReCap-256 shuffled gap                             |                  0.3024 | 0.3027 | −0.0003 [−0.0015, +0.0008] | matches |
| POPE AUROC, image only (set B; 500 image clusters) |                  0.6629 | 0.6627 | +0.0003 [−0.0026, +0.0029] | matches |
| SugarCrepe accuracy, pooled (set B)                |                  0.7970 | 0.7972 | −0.0003 [−0.0040, +0.0036] | matches |
| ImageNet-100 top-1, period-free (set B)            |                  0.2760 | 0.2680 | +0.0080 [−0.0030, +0.0190] | matches |

**The five pre-registered drop criteria:**

| #   | Criterion                               | State     | Evidence                                                                                                              |
| --- | --------------------------------------- | --------- | --------------------------------------------------------------------------------------------------------------------- |
| 1   | Arm L better than P on COCO content NLL | **fired** | +0.0013 [−0.0057, +0.0082] nats: the interval does not exclude zero                                                   |
| 2   | K = 4 within 0.05 nats of K = 3         | passed    | K = 4 is −0.0001 [−0.0014, +0.0013] from K = 3, K = 5 is −0.0009 [−0.0025, +0.0006]                                   |
| 3   | K = 1 within 0.012 nats of P            | passed    | +0.0068 \[−0.0001, +0.0136\]: inside the margin, though the point is over half of it and the interval reaches past it |
| 4   | image dependence at least P's 1.1942    | passed    | shuffled gap 1.2068 at K = 3, +0.0126 [+0.0026, +0.0225] above P (counted better)                                     |
| 5   | no counted deficit on the benchmark set | passed    | all four set-B measures match P (table above)                                                                         |

The firstmate brief's own reading of the discriminator agrees: the improvement is not monotone to K = 3 (it stops at K = 2); K = 4 and 5 do not degrade (far inside 0.05 nats); K = 3 beats K = 1, with an interval that excludes zero but inside the margin; K = 3 does not beat the depth-24 dose-response point, which closes 1.142 of G with less encoding compute than one full pass, against 0.941 here; and no FLOP-matched control was run, which is moot because there is no gain over P for one to erase.

**What the loop is doing.** The flat tail from K = 2 to K = 5 is what an iteration that has reached a fixed point looks like, and it is the opposite of what untrained extra passes do: S-own's third pass loses 0.481 of G raw and its fourth 2.598 (`experiments/2026-11-10-three-pass`), and inserting P's pass-1 rows raw into its reading pass (B0) sits at −1.744 of G (`experiments/2026-11-11-p-mechanism`). Training the encoding pass to loop does make it depth-elastic.
It does not make it *better*: the K = 1 view of the looped model reads 0.0068 nats worse than P, and the second iteration only recovers that.
The training log says the same on the training batches, unpaired (`results/train-depth-ce.json`, `train_depth_ce.py`): over the last 10% of steps the two-pass CE was 1.3632 at sampled depth 1 (428 steps), 1.3581 at depth 2 (718) and 1.3578 at depth 3 (1,121).
Per-iteration supervision did not recreate S-own's conflict in the measured sense (criterion 3 passes, K = 1 is 0.063 nats better than S-own), but it is a reasonable reading that training K = 1 as one of three supervised depths cost K = 1 a little, which the deeper iterations then repay.

**Supporting checks.**

- Word level (`results/words/word-level.md`, unseen map, text target): Arm L's encoding pass at K = 1 peaks at 0.367 [0.340, 0.399] top-1 at layer 24 and reads 0.350 at layer 28 (shuffled 0.052), level with P's encoding pass (0.354 [0.328, 0.385] at layer 26, 0.339 at layer 28).
    The per-iteration curve at K = 2 and 3 was **not measured**: `devtools/image_word_level.py collect` checks that a two-pass forward makes exactly two backbone calls, and the loop makes one more per extra iteration, so both collections stopped with `expected 2 backbone calls, saw 3` (and `saw 4`). The fix is two lines (take the last two calls as pass 1 and pass 2), but it is in `devtools/`, which may not change after approval, so it is left for a follow-up.
- State contraction: the README asked for `‖V^(k+1) − V^(k)‖/‖V^(k)‖` shrinking with k, but the logged `recursive_state_change` is something else, the size of each write relative to the stem rows, `‖δ_k‖/‖V^(1)‖`, averaged over a step's iterations (`recursive_encode_next_embeds`; the docstring of `recursive_encode_image_rows` misdescribes it as the former).
    At the end of training it is 0.1734 on depth-2 steps (the first write alone) and 0.1730 on depth-3 steps (the mean of both), so the second write is the same size as the first; whether it points the same way is not logged, so contraction is inferred from the flat K = 2..5 curve rather than measured.
- Cost, measured: +4,200,448 parameters (+0.54%), exactly the design's count; training ran 22,667 steps in 23,030 s (1.015 s/step) on 4 x H200, 25.6 H200-hours, against the README's smoke-based estimate of 1.41 s/step and 35.4 hours, about 1.21x the 0.84 s/step it cites for P; prefill 2.00x P's at K = 3.
- CAPEval was not run on the two-pass path (Log, 2026-11-13); it is outside the decision set.

**The adverse prior.** 2610.33517's native Parcae extension found that looping did not beat the same budget spent on continued non-looped training, and Rauba et al. 2026 that latent recursion transplanted into autoregressive models does not reliably pay.
This run lands on the same side, at a lower bar: Arm L did not beat a non-looped P that trained on about 0.83x the wall-clock and prefills in half the time, so no FLOP-matched control was needed to erase a gain.
What separates our setting from theirs, an encoder-free native VLM with a Stage-1 distillation prior, did not change the outcome; the simplest explanation, as pre-registered, is theirs.
The one place this run goes beyond that prior is mechanistic: training the encoding pass to loop makes it stable at depths it never trained (K = 4, 5), where untrained extra passes on S-own and P's raw re-insertion collapse.

**Recommendation.** Drop the line.
The README's suggested follow-up (P trained for 1.67x the steps as a FLOP-matched control) has nothing left to explain.
The scout's next-ranked alternative, P whose reading pass reads depth-14 rows through a trained map (about 17-21 H200-hours), asks a different question and is not affected by this result.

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
- 2026-11-13: training 459301 finished: 22,667 steps in 6 h 25 min on 4 x H200 (final mean train loss 1.513), with AdaLoop's draws landing at depths 1, 2 and 3 in 19%, 30% and 51% of steps and no NaN or spike.
    The campaign's automatic evaluation chain behind it (459302 scores, 459303 captions, 459304 judge, 459305 summary) scored the **single-pass** path: `devtools/campaign.py` never passes `SELF_DISTILL_PATH=two_pass` to `eval_tier_a.sh`, so its rows read pass 1's text rows through `lm_head`, a read-out this arm never trains (COCO content NLL 10.96, shuffled gap 0.11, and `coco1000.json` records `self_distill_path: single`).
    Those rows measure nothing this experiment asks, so the judge and summary were cancelled and the chain's outputs stay on scratch, uncommitted; tier A was rescored on the two-pass path at the trained depth with `score.sh` (463234, 463235), beside the depth curve (463223-463227), the anchor (463228) and a measured cost report (463229, the new `cost.sh`).
    CAPEval was not rerun on the two-pass path: it is outside the decision set, and caption generation through the looped two-pass path has no test.
    The word-level collections at K = 2 and 3 (the last part of 463224 and 463225) stopped on `image_word_level.py`'s two-call check, so those two jobs read FAILED; their COCO and ReCap parts ran first and completed, and those are the rows used.
    Two corrections to this spec's own pre-registered text, recorded here rather than rewritten: the Evaluation plan's "P's own third pass ... -1.744 raw G on the best three-pass condition" is P's B0 condition in `experiments/2026-11-11-p-mechanism` (pass-1 rows inserted raw into the reading pass at layer 15), and the three-pass experiment ran on S-own and S, not P; and the supporting state-change check names `‖V^(k+1) − V^(k)‖/‖V^(k)‖`, which the trainer does not log (Results, Supporting checks).
    The readout's bootstrap draws and the word-level analysis ran in 463277 on a MIG slice, because the full-H200 partition had no free node for a CPU-only job; the final readout, with tier A's ImageNet rows, is 463401.
