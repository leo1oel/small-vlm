---
id: 2026-10-20-readdepth-selfret-2x2-0p6b
title: "Learned image read depth and image-position self-retention: a 0.6B 2x2 on N-dist"
# proposed -> approved -> running -> results -> done, or abandoned (docs/experiment-workflow.md)
status: results
owner: firstmate (svlm-spec-readdepth-ssl)
# The agent that launches it once approved. The runner:<name> label on the Linear issue wins over this field; empty means tillicum, the captain's own agent (docs/experiment-workflow.md#runners).
runner: tillicum
question: At Qwen3-0.6B on the E1.1 N-dist recipe, does a learned per-layer image read depth, a self-retention loss on the image positions, or both, lower COCO caption NLL by more than the E1.1 yardstick, and which depth does each text layer learn to read?
pr: https://github.com/leo1oel/small-vlm/pull/74
# Linear issue (e.g. SMA-12) where the captain discusses and approves; `new --from-linear`, `new --create-linear` or `link` fills it.
linear: SMA-56
# Becomes exp/sma-12-YYYY-MM-DD-slug when linked, so Linear's GitHub integration links the PR.
branch: exp/sma-56-2026-10-20-readdepth-selfret-2x2-0p6b
# Full SHA the jobs run, recorded at approval. Later commits may only touch experiments/.
# Re-approved head. The N-dist anchor and read-depth runs (376915, 376928) launched at the first approved head
# 4abeb141e1983a3002be944fa906ab466087b6b9, which differs only by PR #76's self-retention load-time guard.
commit: 410db73d36f302df41bee3e32eea4bcf5f0abe79
config: exp-campaign-n-dist (the Tillicum anchor), exp-campaign-n-readdepth, exp-campaign-n-selfret, exp-campaign-n-readdepth-selfret (PR https://github.com/leo1oel/small-vlm/pull/75, each inheriting exp-campaign-n-dist)
launcher: uv run --no-sync python devtools/campaign.py submit <arm> --size 0.6b --seed 42 [--mode smoke]
# The cluster profile the jobs run on (docs/clusters/<name>.md); required once launched.
cluster: tillicum
# Absolute path on the runner's cluster, normally $VLM_RUNS_ROOT/<id>.
output_root: $VLM_RUNS_ROOT/2026-10-20-readdepth-selfret-2x2-0p6b
gpu_budget: 4 jobs x 4 GPUs x about 3-3.5 h (the two read-depth arms up to about 40% longer, see Design), about 50 GPU-h for training (up to about 60), plus about 12 GPU-h of evaluation (tier A, milestone subset, centroid probe) and 12 CAPEval judge passes
# The Slurm jobs (or, off Slurm, launch ids) whose completion finishes the run; move superseded jobs to the Log.
jobs:
  - {id: 376915, arm: n-dist, kind: train}
  - {id: 376916, arm: n-dist, kind: eval-scores}
  - {id: 376917, arm: n-dist, kind: eval-captions}
  - {id: 376918, arm: n-dist, kind: judge}
  - {id: 376919, arm: n-dist, kind: eval-summary}
  - {id: 376920, arm: n-dist, kind: eval-milestone}
  - {id: 376921, arm: n-dist, kind: eval-summary}
  - {id: 376922, arm: n-dist, kind: eval-milestone}
  - {id: 376923, arm: n-dist, kind: eval-summary}
  - {id: 376924, arm: n-dist, kind: eval-milestone}
  - {id: 376925, arm: n-dist, kind: eval-summary}
  - {id: 376926, arm: n-dist, kind: eval-milestone}
  - {id: 376927, arm: n-dist, kind: eval-summary}
  - {id: 376928, arm: n-readdepth, kind: train}
  - {id: 376930, arm: n-readdepth, kind: eval-captions}
  - {id: 376931, arm: n-readdepth, kind: judge}
  - {id: 376932, arm: n-readdepth, kind: eval-summary}
  - {id: 376934, arm: n-readdepth, kind: eval-summary}
  - {id: 376936, arm: n-readdepth, kind: eval-summary}
  - {id: 376938, arm: n-readdepth, kind: eval-summary}
  - {id: 376940, arm: n-readdepth, kind: eval-summary}
  - {id: 380887, arm: n-readdepth, kind: eval-centroid}
  - {id: 380888, arm: n-readdepth, kind: eval-centroid}
  - {id: 380889, arm: n-readdepth, kind: eval-centroid}
  - {id: 380890, arm: n-readdepth, kind: eval-centroid}
  - {id: 380891, arm: n-readdepth, kind: eval-centroid}
  - {id: 380892, arm: n-dist, kind: eval-centroid}
  - {id: 380509, arm: n-readdepth, kind: probe-mixed-states}
  - {id: 378150, arm: n-selfret, kind: train}
  - {id: 378151, arm: n-selfret, kind: eval-scores}
  - {id: 378152, arm: n-selfret, kind: eval-captions}
  - {id: 378153, arm: n-selfret, kind: judge}
  - {id: 378154, arm: n-selfret, kind: eval-summary}
  - {id: 378155, arm: n-selfret, kind: eval-milestone}
  - {id: 378156, arm: n-selfret, kind: eval-summary}
  - {id: 378157, arm: n-selfret, kind: eval-milestone}
  - {id: 378158, arm: n-selfret, kind: eval-summary}
  - {id: 378159, arm: n-selfret, kind: eval-milestone}
  - {id: 378160, arm: n-selfret, kind: eval-summary}
  - {id: 378161, arm: n-selfret, kind: eval-milestone}
  - {id: 378162, arm: n-selfret, kind: eval-summary}
  - {id: 378164, arm: n-readdepth-selfret, kind: train}
  - {id: 378165, arm: n-readdepth-selfret, kind: eval-scores}
  - {id: 378166, arm: n-readdepth-selfret, kind: eval-captions}
  - {id: 378167, arm: n-readdepth-selfret, kind: judge}
  - {id: 378168, arm: n-readdepth-selfret, kind: eval-summary}
  - {id: 378169, arm: n-readdepth-selfret, kind: eval-milestone}
  - {id: 378170, arm: n-readdepth-selfret, kind: eval-summary}
  - {id: 378171, arm: n-readdepth-selfret, kind: eval-milestone}
  - {id: 378172, arm: n-readdepth-selfret, kind: eval-summary}
  - {id: 378173, arm: n-readdepth-selfret, kind: eval-milestone}
  - {id: 378174, arm: n-readdepth-selfret, kind: eval-summary}
  - {id: 378175, arm: n-readdepth-selfret, kind: eval-milestone}
  - {id: 378176, arm: n-readdepth-selfret, kind: eval-summary}
  - {id: 385013, arm: n-readdepth-selfret, kind: eval-centroid}
  - {id: 385014, arm: n-readdepth-selfret, kind: eval-centroid}
  - {id: 385015, arm: n-readdepth-selfret, kind: eval-centroid}
  - {id: 385016, arm: n-readdepth-selfret, kind: eval-centroid}
  - {id: 385017, arm: n-readdepth-selfret, kind: eval-centroid}
  - {id: 385018, arm: n-readdepth-selfret, kind: probe-mixed-states}
#  - {id: 123456, arm: baseline, kind: train}
result: "Neither lever counts alone (read depth -0.012 [-0.025, +0.001], self-retention -0.011 [-0.029, +0.008] nats COCO-1000 caption NLL vs the Tillicum N-dist anchor); both together count, -0.026 [-0.045, -0.007] (9% of the 0.29-nat tower gap), about the sum of the two and not beyond read depth alone (-0.014 [-0.033, +0.005]), while image use falls; learned K weights of text layers 4-16 spread onto depths about 14-24, none go to the last layer, and self-retention does not move them deeper"
# The TL;DR `sync` keeps at the top of the Linear issue, in plain words a researcher reads in 15 seconds: numbers with their interval, no job ids or internal arm names (docs/experiment-workflow.md#the-tldr).
# question defaults to the question above; fill answer and meaning with the results; needs_decision names the decision the captain must make (sync labels the issue needs-decision while it is set) and is emptied once decided.
# progress and eta extend the Status line while it runs (sync counts Slurm jobs itself); setup is the key configuration at a glance, one row per setting.
tldr:
  question: Does letting each text layer learn which depth of the image stream it reads, giving image positions a self-retention loss, or both, close part of native N-dist's 0.29-nat caption gap to the distilled tower?
  answer: "Neither alone, a little together. Read depth changes caption NLL by -0.012 nats [-0.025, +0.001] and self-retention by -0.011 [-0.029, +0.008], neither past the 0.012-nat yardstick; both together lower it by 0.026 [0.007, 0.045], 9% of the 0.29-nat gap to the tower, about the sum of the two and not significantly beyond read depth alone (-0.014 [-0.033, +0.005]). Text layers 4-16 move half their key weight off the native depth onto depths about 14-24; the upper layers stay native and no layer reads the last layer (weight 0.03)."
  meaning: "Native text reads mid-layer rows mostly because it should: given the choice, only the lower-middle text layers reach deeper, and not to the top, and the reach buys little. Self-retention keeps the top image rows semantic (ImageNet-100 centroid 0.88 at the last layer against 0.38) but text does not choose to read them (the learned weights are the same with and without it), CAPEval coverage falls 5 points under it alone, and in every arm, most with self-retention, the caption NLL with a wrong or blank image falls more than with the right one, so part of the combined gain is less image dependence, not better reading."
  needs_decision: "The combination counts against the anchor (-0.026 nats) but neither lever counts alone and the combination does not beat read depth alone, so the outcome table's 'carry only the single lever that counted' has no lever to carry. Decide: (a) carry nothing to 1.7B and close the read-depth and self-retention line (recommended: 9% of the gap, lower image use, CAPEval not better); (b) carry the combined recipe to 1.7B on SMA-23's recipe; (c) run one of the listed follow-ups (encoder-init or stop-gradient read depth). No runs are launched until you decide."
  progress: all four arms trained and evaluated; results recorded
  eta:
  # Training: arms and what differs, model, data, steps x batch, LR schedule, precision, seeds, compute. Analysis: checkpoints, eval sets, sample counts, compute.
  setup:
    Arms: N-dist anchor (the E1.1 N-dist recipe rerun on Tillicum); + learned read depth; + image self-retention; + both
    Model: Qwen3-0.6B native ARM-E transplanted from the ImageNet-distilled Stage-1 model, fully trainable (the E1.1 N-dist recipe)
    Data: encoder-recap-clean-v1 in the seed-42 sample order, identical to the baseline
    Steps x batch: 22,667 steps x 64k tokens (4 GPUs x 2 accumulation x 8k tokens)
    LR schedule: 2e-5, 3% warmup, cosine to 0; the read-depth logits at their own peak LR (proposed 1e-3, no decay)
    Precision: fp32 master weights, bf16 autocast
    Seeds: one per arm (42)
    Readouts: COCO-1000 caption NLL (primary), CAPEval C and P, per-layer ImageNet-100 centroid probe, the learned read depth per layer
    Compute: Tillicum H200, 4 runs on 4 GPUs, about 12-13 GPU-h each (read-depth arms up to about 18), about 50-60 GPU-h, plus about 12 GPU-h of evaluation
# Checkpoints the runner uploads to Azure for later analysis (devtools/checkpoint_return.py): always the final one of every run, plus these steps; optimizer: true adds optimizer and resume state.
return_checkpoints: {steps: [1000, 2500, 5000, 10000], optimizer: false}
# W&B (project small-vlm, group = id; runs are named <id>/<arm>): `experiments.py wandb <id>` and `sync` fill runs with each arm's run URL; report is an optional W&B report URL.
wandb:
  runs:
    n-dist-0p6b-s42-cosine: https://wandb.ai/leonardo666-tsinghua-university/small-vlm/runs/de3ff6aab53f5d23
    n-selfret-0p6b-s42-cosine: https://wandb.ai/leonardo666-tsinghua-university/small-vlm/runs/a23e2bd18ec1876a
    n-readdepth-0p6b-s42-cosine: https://wandb.ai/leonardo666-tsinghua-university/small-vlm/runs/8d716d51b8910a90
    n-readdepth-selfret-0p6b-s42-cosine: https://wandb.ai/leonardo666-tsinghua-university/small-vlm/runs/4bbaf49ca8a8a42d
  report:
---

# Learned image read depth and image-position self-retention: a 0.6B 2x2 on N-dist

## Question and hypothesis

Requested in [SMA-56](https://linear.app/leonardo6/issue/SMA-56/learned-image-read-depth-and-image-position-self-retention-a-06b-2x2):

> Write these two ideas up as experiment specs and Linear issues for review.
>
> Idea 1 - let the model learn which depth each layer reads the image from. The image stream runs all 28 layers as in native (same weights, single backbone, no connector). At text layer l, K/V no longer come only from layer l's image rows but from a weighted combination of the image rows at all depths: image read at text layer l = sum_d softmax(alpha_l)\_d \* h_img^(d), alpha learnable per layer (or per head). Native (same layer) and encoder (all read the last layer) are both special cases (one-hot alpha). Initialize near the native reading (alpha concentrated on layer l) and let training decide. The learned alpha is itself an analysis result: which depth each text layer ends up reading, answering whether native reads mid-layers because it must or because it should. Cost: the image stream is computed once (as in prefill), FLOPs about the same as native plus a small weighted sum per layer and extra memory; training computes the 28 image layers first, then text, similar to N4's two-pass forward but with the image computed once. Related work: DenseFormer, Hyper-Connections, MUDDFormer (cross-layer connections in LMs); DeepStack, Dense Connector (VLMs); making text's read depth learnable in a native setting may be new, which needs a literature check. Risk: it may learn "everyone reads the last layer", i.e. the encoder reading, which would still be a finding.
>
> Idea 2 - give image positions their own loss. In native, text tokens have next-token loss but image tokens have none; the image stream only gets signal indirectly through being read, so upper features drift. Add a self-supervised objective on the image positions' final-layer output with no external teacher, e.g. AIMv2-style next-patch pixel/feature prediction, or I-JEPA/data2vec-style prediction of masked patch features against an EMA target, so every token has a loss (same spirit as Emu3/Chameleon). Unlike retention (fixed external SigLIP2 teacher on the last layer), the target comes from the model itself. Risk: retention results suggest keeping top features without text reading them helps captions little, so idea 2 alone may repeat that; combined with idea 1 it is more sensible (idea 2 gives every image layer a signal, idea 1 lets text read the layer it wants).
>
> Context: E1.1 (0.6B and 1.7B) found the distilled tower beats native N-dist by about 0.28-0.29 nats/token COCO caption NLL; SMA-55 found native N-dist's upper image layers lose about 49 pp of ImageNet-100 centroid accuracy at L28 (87.9% -> \~39%) mostly within the first 1,000 steps while X-dist's tower loses about 13 pp and mid layers (L14) barely move; SMA-17 found native reads half-encoded rows at no image-use cost; N2 arm b showed native final rows are read well by a trained reader.
>
> Agreed shape: a 0.6B 2x2 on the E1.1 N-dist recipe, one seed per arm: N-dist (reuse the existing E1.1 run as the baseline, no rerun), + idea 1, + idea 2, both. Agreed refinements: (1) normalize image rows per depth (RMSNorm or a learnable per-depth scale) before mixing so alpha does not just learn norm differences; (2) initialize alpha with a moderate bias (e.g. +3) on layer l plus a temperature rather than a near-one-hot softmax, so it can move; (3) for idea 2, use the frozen step-0 model as the target (self-retention to the initial state) as the primary variant, since EMA targets drift with the model; (4) readouts: COCO NLL, CAPEval, the SMA-55 per-layer centroid probe, and the learned alpha. A stop-gradient variant of idea 1 is deferred until the 2x2 is in.


### What this builds on

- E1.1 at 0.6B ([SMA-10](https://linear.app/leonardo6/issue/SMA-10), `experiments/2026-10-14-p1a-e11-factorial-0p6b`): the distilled tower beats native N-dist by 0.294 nats/token on COCO-1000 caption NLL (X-dist 4.569 vs N-dist 4.863, seed means), with a largest within-arm seed spread of 0.006; 1.7B ([SMA-23](https://linear.app/leonardo6/issue/SMA-23)) shows the same size of gap.
- SMA-55 (`2026-10-18-p1a-prior-retention-probe`, PR https://github.com/leo1oel/small-vlm/pull/72): N-dist's last image layer loses about 49 pp of ImageNet-100 centroid accuracy (87.9% to 38-40%), mostly in the first 1,000 steps, while X-dist's tower loses about 13 pp and L14 barely moves.
- SMA-17 (`2026-10-14-p0-n4-n10-depth-probe-cuts`): native text reads image rows at about half their peak readability, at no measured image-use cost; N2 arm b (SMA-22) shows native final rows are read well by a trained reader.
- N4 (SMA-38, `2026-10-14-p1b-n4-depth-aligned-reading`, proposed): every text layer reads the final image rows. In this experiment's terms N4 is the fixed one-hot encoder endpoint of the learned read depth, so the read-depth arm covers it as a special case rather than needing it as a separate run.

### Hypotheses

- **Read depth (idea 1).** Native text layer l reads the image rows entering layer l, which SMA-17 found half-built. If text layers would rather read finished rows, a learned mixture over depths will move its weight up the stack and close part of the 0.29-nat gap; if native reads mid-layer rows because they are the right ones to read, the weight stays near the diagonal and the caption NLL does not move. Either way the learned weights answer "must or should".
- **Self-retention (idea 2).** Image positions get no loss of their own, and their upper layers drift (SMA-55). Holding the final image rows to the model's own step-0 rows keeps them from drifting without an external teacher. Retention toward SigLIP2 suggests that keeping top features nobody reads helps captions little, so on its own this may only move the probe, not the NLL.
- **Both.** Self-retention keeps the deep image rows good, and the learned read depth lets text use them; the combination may beat the sum of its parts.

### Related work (literature check, 2026-10-20)

The scout report is at `/gpfs/projects/krishna/jiaweigu/firstmate/data/svlm-lit-readdepth/report.md` on Tillicum.

- **Mechanism ancestor: transparent attention** (Bapna et al., EMNLP 2018, arXiv 1808.07561). Each decoder layer's cross-attention reads a learned softmax combination of all encoder layers, the same formula as idea 1, but in seq2seq with a separate encoder and used for gradient flow, not as a measurement.
- **Cross-depth mixing inside one LM stream:** DenseFormer (arXiv 2402.02622; identity-initialized depth-weighted averages of raw outputs), Hyper-Connections (arXiv 2409.19606), MUDDFormer (arXiv 2502.12170; separate dense aggregation for Q, K, V and residual, with a static one-hot-on-current-layer prior it calls critical; the V stream gains most and leans on the first layer).
- **VLMs with a separate encoder:** DeepStack (arXiv 2406.04334; fixed token-group-to-layer injection), Dense Connector (arXiv 2405.13800; multi-layer ViT features mixed once at the input), Cross-Layer Injection (arXiv 2601.10710), Mixture of Layers (arXiv 2610.09440), Look Shallower (arXiv 2504.21447); LCKV (arXiv 2410.14442) hard-codes "every layer reads the top" for efficiency.
- **Native models** (EVEv2, Mono-InternVL, NaViL, NEO) read same-depth image rows only. The check found no paper that gives text layer l of a single native backbone a learned mixture over that backbone's image rows from every depth, so the novelty claim is scoped to "a learnable read depth inside one native backbone, used as a measurement".
- **Idea 2 prior art: LaVer** (arXiv 2512.06281, CVPR 2026). In an encoder-based MLLM, it masks vision tokens at the input and trains them against an EMA-of-self teacher with a vision head (DINO-style CE plus clipped Gram anchoring), motivated by the same deep-layer drift SMA-55 measured. Native models that supervise image positions use an external teacher (EVE: CLIP; VoRA, HoVLE: ViT) or generative targets (Chameleon, Emu3, Transfusion, AIMv2). A self-target loss inside a native backbone appears untried.
- **Why a semantic target and not pixels:** ASVR (arXiv 2506.09040) reports that raw-appearance reconstruction does not help and can hurt understanding while semantic targets help, and ROSS (arXiv 2410.09575) avoids raw RGB. AIMv2-style next-patch pixel prediction is therefore not used.

## Design

### Settings shared by every arm

Everything is the E1.1 N-dist recipe (`exp-campaign-n-dist`, launcher arm `n-dist`; full table in `experiments/2026-10-14-p1a-e11-factorial-0p6b/README.md`):

| Setting | Value |
| --- | --- |
| Language model and init | Qwen3-0.6B, fully trainable, native ARM-E (image rows use their own Q/K/V/O, shared FFN), transplanted from the ImageNet-distilled Stage-1 checkpoint `campaign-siglip2-naflex-imagenet-10ep-arm-e-attn-copy/checkpoint-12520` |
| Steps and tokens | 22,667 optimizer steps, 64k tokens per step (4 GPUs x GA 2 x 8,000 tokens) |
| Optimizer and schedule | AdamW (0.9, 0.999), weight decay 0, grad clip 1.0, LR 2e-5, 3% warmup then cosine to 0 |
| Precision | fp32 master weights, bf16 autocast |
| Data and order | encoder-recap-clean-v1, seed 42, so every arm sees the baseline's sample order |
| Vision input and mask | SigLIP2 NaFlex preprocessing, 16-px patches, at most 256 patches; `image_encoder` mask (image rows attend only to their own image, bidirectionally); 2D mixed MRoPE |
| Prompt contract | plain caption template, EOS terminal, no read token |
| Checkpoints | milestones at 1k, 2.5k, 5k, 10k and 22,667 steps, all returned |

### Arms

| Arm | Read depth | Image-position loss | Launcher arm / config | GPU-h |
| --- | --- | --- | --- | --- |
| N-dist anchor (baseline) | native: text layer l reads the image rows entering layer l | none | `n-dist` / `exp-campaign-n-dist`, rerun on Tillicum at this commit | about 12 |
| + read depth | learned per text layer over all 29 image-stream depths, separate weights for K and V | none | `n-readdepth` / `exp-campaign-n-readdepth` | about 12-18 |
| + self-retention | native | final-layer image rows held to the frozen step-0 model's final-layer image rows | `n-selfret` / `exp-campaign-n-selfret` | about 13 |
| + both | learned, as above | self-retention, as above | `n-readdepth-selfret` / `exp-campaign-n-readdepth-selfret` | about 13-19 |

One seed (42) per arm. Everything not in this table is held fixed, including the data order and the 4-GPU slice.
The runs go on Tillicum, so the cross-cluster rule (docs/experiment-workflow.md#results-and-figures) applies: the baseline is an N-dist anchor rerun on Tillicum at this commit, compared first with the seed cluster's E1.1 run `n-dist-s42` (COCO-1000 caption NLL 4.8627), and every arm is then compared with the Tillicum anchor only. 22,667 steps is the exposure of the baseline, so the arms are compared at the same point; SMA-55 shows most of the drift happens in the first 1,000 steps, so both levers act well inside the budget.

### Idea 1: learned read depth

Notation: h^(d), for d = 0..28, is an image's rows after d decoder layers of the image stream (h^(0) is the stem output entering layer 1, h^(28) the output of layer 28 before the final norm). Text layer l (1..28) reads h^(l-1) in native; the encoder reading is h^(28) at every layer.

1. **The image stream runs once, first.** Because image rows attend only to their own image, they never depend on the text, so an image-only pass through the same 28 layers reproduces native's image rows exactly and yields all 29 depths. The image stream's own computation is unchanged from native (same weights, same mask, no connector).
2. **Normalize each depth, then mix hidden states.** For text layer l, the K source is m_l^K = Σ_d w_{l,d}^K · rms(h^(d)) and the V source is m_l^V = Σ_d w_{l,d}^V · rms(h^(d)), where rms() is a parameter-free RMS normalization per row, so the weights read as a depth preference rather than a norm preference (residual-stream norm grows with depth). The weights are w_l^K = softmax(a_l^K / T) and w_l^V = softmax(a_l^V / T) over the 29 depths: static (not input-dependent), one 29-vector for K and one for V per layer, 28 x 29 x 2 = 1,624 parameters.
3. **Then apply layer l's own projections.** The image keys and values text layer l attends to are k_norm_l(K-visual_l(input_layernorm_l(m_l^K))) with RoPE at the image's own MRoPE positions, and V-visual_l(input_layernorm_l(m_l^V)). Mixing hidden states, not already-projected K/V, keeps everything text layer l sees in layer l's own key space. Text queries, the text O and everything on the text side are native's. Because rms() is scale-invariant up to eps, a one-hot weight on depth l-1 reproduces native reading, and a one-hot weight on depth 28 reproduces N4's final read with native's visual K/V and text O.
4. **Initialization: identity, not saturated.** Each a_l starts at +3 on the native depth (l-1) and 0 elsewhere, with temperature T = 0.6, an effective logit of 5: 0.84 of the weight sits on the native depth at step 0 and about 0.006 on each of the other 28. That is close to native but leaves the off-diagonal gradient alive (a near-one-hot start would scale it by tiny probabilities and bias the answer toward "native because it must"); MUDDFormer and DenseFormer both start from the identity. K and V start identical and separate only through training.
5. **Learning rate.** At the shared LR of 2e-5, Adam can move a logit by at most about 0.45 over 22,667 steps, which would pin the weights at their start. The logits get their own peak LR of 1e-3 (same warmup and cosine shape, no weight decay), which allows several logit units of movement within the first few thousand steps if the gradient is consistent.
6. **Cost.** Image rows go through the 28 layers once and text rows once, as in native; the extra work is 56 weighted sums of 29 states per layer pass and the RMS normalizations, negligible next to the layers. Memory adds the 29 stored depths and 56 mixed states per micro-batch, a few hundred MB per GPU at 8k tokens. In generation, the prefill runs the image pass and writes each layer's mixed image K/V into the KV cache, which then has native's size; decoding is unchanged.

### Idea 2: image-position self-retention

1. **Target.** A frozen copy of the step-0 model (the N-dist transplant before any caption step) runs the same image-only pass without gradient and supplies its final-layer image rows. The target never moves, unlike an EMA teacher that drifts with the student, and it is semantic: the step-0 final rows are the Stage-1 rows distilled toward SigLIP2, without SigLIP2 or the readout at training time.
2. **Loss.** On every image position, the student's final-layer image rows (through the final norm) are compared with the target rows (through the step-0 model's final norm) with the retention loss form, smooth-L1 on amplitude (beta 0.001) plus cosine on direction, weights 1.0 each, and the total is added to caption CE with weight 1.0, matching `exp-campaign-n-dist-ret`'s weighting. The loss is exactly zero at step 0. In the read-depth arms the student rows are h^(28) from the image pass; otherwise the final-layer image rows of the ordinary forward.
3. **What differs from retention.** Retention (`n-dist-ret`, D2.1) pulls the final rows through the frozen Stage-1 readout toward a running fp32 SigLIP2 teacher; self-retention pulls them toward the model's own initial rows, with no external model in the loop.
4. **Cost.** One no-gradient forward of the frozen copy over image rows only, about 10-15% of a step, and the frozen copy's bf16 weights, about 1.5 GB per GPU.

### Optional follow-ups for the owner to choose (not in this 2x2)

- **Encoder-init read depth:** the read-depth arm started at one-hot-like weight on depth 28 (the encoder reading) instead of the native depth, so the learned depth does not depend on where it started. One run, about 12 GPU-h.
- **Stop-gradient read depth:** the weights learn, but caption gradient does not reach the image rows through the cross-depth read, separating "text prefers depth d" from "text reshapes depth d". The captain deferred it until the 2x2 is in. One run, about 12 GPU-h.

Also not in this experiment: per-KV-head weights, a masked-prediction form of idea 2 (LaVer's input masking with an EMA-of-self teacher, DINO head and Gram anchoring is the template), and the loss at a middle image layer.

### Implementation (PR https://github.com/leo1oel/small-vlm/pull/75, merged into main and into this branch)

The code, configs and tests are in main; this branch carries them by merge, so the approved head is the commit the jobs run.
Two differences from the plan below:

- **Image computed twice.** The read-depth arms use the fallback path: image slots stay in the caption pass, their outputs are overwritten with the image-only pass's next depth, and image K/V at each text layer come from the mixed states. That is exact, but the caption pass recomputes the image rows, about +40% of step FLOPs at roughly 40% image tokens, which is why the read-depth arms carry a wider GPU-h range; the smoke reports the measured step time against the anchor.
- **Probe.** The existing centroid probe (`devtools/geometry_eval.py`, post-layer hooks) needs no change: in the read-depth arms the caption pass's image rows equal the image-only pass, so its L01-L28 are image depths 1-28 as in native. The probe of the mixed K and V states runs from a script under `experiments/<id>/` at evaluation time, reading `ReadDepthMixer.capture`.

Tests (`tests/test_read_depth_self_retention.py`): with both options off the model is unchanged; the initial weights put 0.84-form mass on the native depth and every logit gets gradient; one-hot weight on the native depth reproduces native logits, loss and gradients; one-hot weight on the last depth reads the normalized final rows; cached generation matches uncached and reload keeps the weights; self-retention is about zero at step 0 against a target outside the state dict and optimizer that does not move.

| Piece | Where | What |
| --- | --- | --- |
| Config keys | `src/vlm/config/config_schema.py` (new dataclasses on `ModelConfig`), flattened into `configuration_vlm.py` so `config.json` records them | `model.read_depth_mix`: `enabled: false`, `separate_kv: true`, `init_bias: 3.0`, `temperature: 0.6`, `init_depth: native` (`final` reserved for the encoder-init follow-up), `depth_norm: rms`, `lr: 1e-3`, `stop_gradient: false` (reserved for the follow-up), `granularity: layer`. `model.image_self_retention`: `enabled: false`, `target: step0` (`ema` reserved), `layer: final`, `weight: 1.0`, `amplitude_weight: 1.0`, `direction_weight: 1.0`, `smooth_l1_beta: 0.001`. Both default off, so the default path stays bit-identical. |
| Image pass | `prepare_images_with_shared_backbone` in `src/vlm/models/modeling_vlm.py` (about line 11902) | It already runs an image-only pass through the same stack and returns all 29 depths (`output_hidden_states` plus the pre-norm final via a hook) for N4's precomputed sources. Keep all 29 for the mixer instead of one fixed depth per layer. |
| Mixer | new `ReadDepthMixer` module next to `DualImageStream` in `modeling_vlm.py`, installed by an `install_read_depth_mix(model, config)` beside `install_dual_image_stream` | Holds the K and V logits (28 x 29 each), computes the per-layer mixed states, and logs per layer the expected read depth Σ_d d·w_{l,d}, the weight on the native depth, the weight on depth 28 and the entropy, for K and V. It rejects stacking with source-routed attention, dual image streams, DeepStack, shared image preparation and any mask other than `image_encoder`. |
| Read | the ARM-E attention forward of each decoder layer | Image-position K/V come from `k_proj.proj_visual` / `v_proj.proj_visual` applied to `input_layernorm_l` of the mixed states, then `k_norm` and RoPE, the projection path N4's precomputed read already uses in `_source_routed_attention_forward` (about lines 4300-4320), but in ordinary ARM-E attention with the text O, no separate reader O. |
| Image computed once | the main (caption) pass | The caption pass carries text rows only and each layer's image K/V enter as a prefix, with the `image_encoder` mask restricted to text query rows; image rows are not recomputed. If packing makes this too invasive, the fallback keeps image slots in place and overwrites their K/V (N4-style), which is correct but recomputes image rows, about +40% of step FLOPs at roughly 40% image tokens; the smoke reports which path and its throughput, and the GPU-h above assume the text-only pass. |
| Generation | prefill and cache | Prefill runs the image pass and writes the mixed image K/V per layer into the cache; decode is unchanged. Inference rebuilds the mixer from `config.json`; regenerate `templates/modeling_vlm.py.j2` with `python -m vlm.utils.export_template`. |
| Self-retention loss | new `compute_image_self_retention_loss` beside `compute_continued_distill_loss` (about line 10912; called from the forward at about line 8673) | Reuses `siglip2_distill_loss_sums` for the amplitude and direction sums. The frozen step-0 copy is held as an unregistered reference (like `DualImageStream._parent`), so it is not in `state_dict`, checkpoints or the optimizer; on resume it is rebuilt from the Stage-1 transplant, never from the resumed weights. |
| Trainable setup | `set_trainable.py`, the logging groups, and `configure_optimizers` in `src/vlm/train/optimizer.py` | The mixer logits are a new group, force-trained when enabled, with their own LR and no weight decay; `configure_optimizers` silently drops a group it has no mapping for, so the mapping and a test for it are required. |
| Probe | the centroid probe in `devtools/eval_tier_a.sh` (`centroid` mode, from PR https://github.com/leo1oel/small-vlm/pull/71) | For read-depth arms the image rows come from the image pass, so the probe reads those 29 depths; it also probes the mixed K and V states per layer, which is what text actually reads. |
| Arms | `devtools/campaign.py` `ARMS` and `src/vlm/config/exp-campaign-n-readdepth*.yaml`, `exp-campaign-n-selfret.yaml` | Three configs inheriting `exp-campaign-n-dist`, registered under experiment tag "read depth" with `stage1="transplant"`. |
| Tests | `tests/` | Flags off: bit-identical to N-dist. One-hot weight on the native depth reproduces N-dist logits within fp32 tolerance, and on depth 28 reproduces a final-row read. Cached generation matches the full forward. The self-retention loss is zero at step 0, its gradient reaches only the student, and the frozen copy is absent from `state_dict` and the optimizer. The mixer group reaches the optimizer with its LR. |

## Run

Environment: Tillicum (`gpu-h200`, 4 x H200 per run, account `video`, QoS `normal`, the shared `small-vlm-t214` venv), chosen by the owner. The E1.1 baseline trained on the seed cluster (`merlin`, 4-GPU H100 slices), so the N-dist anchor reruns it here first.

```bash
# from a checkout at `commit`; campaign.py sets VLM_EXPERIMENT and VLM_ARM so W&B names each run <id>/<arm>
VLM_EXPERIMENT=2026-10-20-readdepth-selfret-2x2-0p6b uv run --no-sync python devtools/campaign.py submit n-dist --size 0.6b --seed 42
VLM_EXPERIMENT=2026-10-20-readdepth-selfret-2x2-0p6b uv run --no-sync python devtools/campaign.py submit n-readdepth --size 0.6b --seed 42
VLM_EXPERIMENT=2026-10-20-readdepth-selfret-2x2-0p6b uv run --no-sync python devtools/campaign.py submit n-selfret --size 0.6b --seed 42
VLM_EXPERIMENT=2026-10-20-readdepth-selfret-2x2-0p6b uv run --no-sync python devtools/campaign.py submit n-readdepth-selfret --size 0.6b --seed 42
```

Smoke after approval and before the formal runs: `--mode smoke` for the three new arms (debug QoS), reporting step time against the N-dist anchor, peak memory, the step-0 read weights (0.84 on the native depth), a near-zero self-retention loss at step 0, and finite losses throughout.

## Expected outputs

- Checkpoints: `<output_root>/<arm>/checkpoint-*` (milestones 1k, 2.5k, 5k, 10k, 22,667).
- Logs: `<output_root>/logs/%x-%j.out`; the read weights per layer in W&B and in each checkpoint (they are parameters).
- Evaluation outputs: `<output_root>/eval/<arm>/`, collected into `results/<arm>/` next to this file.
- Returned checkpoints (off Tillicum): Azure `data/yiming/small-vlm/runs/<runner>/<id>/<arm>/`, recorded in `results/<arm>/checkpoints.json`.

## Evaluation plan

| Readout | Checkpoints | How |
| --- | --- | --- |
| COCO-1000 caption-token NLL (primary), shuffled and blank gaps; ReCap-256 image-use gaps | final with the full tier A; milestones with the `--milestone` subset | `devtools/eval_tier_a.sh`, as E1.1 |
| CAPEval C and P, three judge passes | final | as E1.1 (300 images, greedy, `max_new_tokens=2048`) |
| ImageNet-100 nearest-centroid accuracy per image layer (and per mixed read state) | step 0 and every milestone | the SMA-55 probe on every arm, the anchor included; SMA-55's `n-dist-s42` numbers are the seed-cluster reference |
| Learned read depth | every logging step and milestone | per layer, for K and V: expected depth, weight on the native depth, weight on depth 28, entropy |

**Cross-cluster check first.** The Tillicum anchor's COCO-1000 caption NLL is compared with the seed cluster's `n-dist-s42` (4.8627) by the same paired bootstrap; the difference is reported, and if it exceeds the yardstick below it is recorded in `tldr.needs_decision` before any arm is interpreted against the seed-cluster numbers. Arms are compared with the Tillicum anchor either way.

**Yardstick (E1.1's, no new noise gates).** Every arm is compared with the Tillicum N-dist anchor by paired image-level bootstrap; a difference counts when its 95% interval excludes zero and it exceeds 0.012 nats (twice E1.1's largest within-arm seed spread). The 0.294-nat X-dist minus N-dist gap is the scale: each arm's change is also reported as a fraction of it. No extra seeds or controls are added whatever the outcome.

**What each outcome changes next.**

| Outcome | What it means | What changes next |
| --- | --- | --- |
| Read depth lowers NLL (counts) and its weights move up toward depth 28 | native reads mid-layer rows because it must: they are not finished | the learned read depth becomes the native reading at 1.7B on SMA-23's recipe; N4 (SMA-38) is subsumed and dropped; the stop-gradient follow-up becomes the next run, to tell reading better rows from reshaping them |
| Read depth lowers NLL and its weights spread across depths, or V settles shallow while K goes deep | dense, multi-depth reading is the lever, not "read the top" | per-KV-head weights and the 1.7B carry-over are next |
| Read depth does not count and its weights stay near the native depth | native reads mid-layer rows because it should | read-depth levers, N4 included, drop; the interface gap is looked for in the tower's extra pre-pass depth and compute instead |
| Read depth does not count but its weights move to depth 28 | reading the top inside one stream does not buy what the tower buys | points at the tower's extra depth, not reading position; the encoder-init follow-up is not needed |
| Self-retention keeps the L28 probe near step 0 but NLL does not count | the retention result repeats: unread top features do not help captions | idea 2 stays only as a partner of idea 1 |
| Self-retention lowers NLL (counts) | an image-position loss helps by itself | compare against SigLIP2 retention (D2.1, SMA-24) to see whether an external teacher adds anything; the LaVer-style masked variant is next |
| Self-retention raises NLL (counts) | the anchor fights caption adaptation | drop it, or decay it as D2.2 does for retention |
| Both beats the better single arm by more than the yardstick | the levers are complementary, as hypothesized | the combined recipe is the native candidate at 1.7B |
| Both does not beat the better single arm | no interaction | carry only the single lever that counted |

The learned weights are reported whatever the NLL does: they are the answer to "must or should", and whether self-retention shifts them deeper (both vs read depth alone) says whether keeping the top rows good makes text want them.

## Results

**Answer.** Neither lever counts on its own; together they do, by a small margin. Against the Tillicum N-dist anchor (paired image bootstrap, yardstick 0.012 nats), COCO-1000 caption-token NLL changes by -0.0118 [-0.0249, +0.0010] with the learned read depth, -0.0106 [-0.0293, +0.0083] with self-retention, and -0.0260 [-0.0449, -0.0074] with both, which counts: 8.8% of the 0.294-nat X-dist minus N-dist gap, about the sum of the two single effects (-0.022), and not significantly more than read depth alone (both minus read depth -0.0142 [-0.0333, +0.0045]; both minus self-retention -0.0155 [-0.0260, -0.0054]). The learned weights answer "must or should" mostly with "should": only text layers 4-16 move key weight off the native depth, onto depths about 14-24, the upper text layers stay native, and the last layer is never chosen. Self-retention keeps the top image rows as semantic as at step 0, and text still does not choose to read them.

All four runs: Qwen3-0.6B on the E1.1 N-dist recipe, seed 42, 22,667 steps, Tillicum 4 x H200 (`gpu-h200`, the `small-vlm-t214` venv); the anchor and read depth at 4abeb14, self-retention and both at 410db73 (identical except PR https://github.com/leo1oel/small-vlm/pull/76's load-time guard). The anchor passed the cross-cluster check (-0.0003 [-0.0034, +0.0027] nats against the seed cluster's `n-dist-s42`), so every arm is compared with it.

| Readout (final checkpoint) | N-dist anchor | + read depth | + self-retention | + both |
| --- | --- | --- | --- | --- |
| COCO-1000 caption NLL (nats/token) | 4.8624 | 4.8506 | 4.8518 | **4.8364** |
| difference vs anchor [95% CI] | | -0.0118 [-0.0249, +0.0010] | -0.0106 [-0.0293, +0.0083] | **-0.0260 [-0.0449, -0.0074]** |
| fraction of the 0.294-nat tower gap | | 4.0% | 3.6% | 8.8% |
| shuffled-image gap (wrong minus right image) | 0.764 | 0.702 | 0.518 | 0.610 |
| blank-image gap | 1.348 | 1.271 | 1.194 | 1.095 |
| ReCap-256 image NLL | 1.3945 | 1.3930 | 1.4418 | 1.4308 |
| CAPEval C (3 judge passes) | 43.0 | 40.7 (-2.4 [-5.0, +0.2]) | 38.0 (**-5.1 [-7.6, -2.6]**) | 40.8 (-2.2 [-4.9, +0.4]) |
| CAPEval P | 38.4 | 40.2 (+1.8 [-0.9, +4.4]) | 36.0 (-2.4 [-4.8, +0.1]) | 37.6 (-0.8 [-3.8, +2.1]) |
| ImageNet-100 centroid, image layer L28 (step 0: 0.879) | 0.383 | 0.360 | 0.875 | 0.878 |
| centroid, best layer | L22 0.507 | L22 0.456 | L27 0.879 | L27 0.881 |
| learned K weight on the native depth, mean over text layers (step 0: 0.84) | | 0.48 | | 0.47 |
| learned V weight on the native depth | | 0.67 | | 0.73 |
| weight on the last depth (28), mean K / V (step 0: 0.006) | | 0.030 / 0.009 | | 0.037 / 0.007 |
| training GPU-h (4 x H200) | 9.7 | 21 | 33 | 22 |

![Final read weights per text layer over the 29 image depths, K and V, for the read-depth and both arms](figures/read-depth-weights.png)

![Expected read depth per text layer at every saved checkpoint, K and V](figures/read-depth-expected.png)

What the figures show (`figures/read-depth-summary.json` holds the numbers):

- **Where text reads.** In both read-depth arms, text layers 1 and 4-16 put only 0.07-0.42 of their key weight on the native depth by the end (0.84 at the start) and spread the rest over depths about 14-24, so their expected key depth sits about 3-12 depths above native; text layers 2 and 3 keep 0.7-0.9, and layers 17-28 keep their expected key depth within about 4 of native (native weight 0.31-0.83 in read depth, 0.35-0.94 in both), at or below it from layer 19 up. Values move less: mean native weight 0.67 and 0.73, with a few layers (4, 7, 10, 13, 14 in read depth; 9 and 10 in both) reaching deeper. No layer reads the last depth; the largest single weight on depth 28 is 0.18 (layer 20's key in both). The move is gradual, mostly within the first 10,000 steps, not a jump, and the two arms land on the same pattern.
- **Self-retention does not change what text reads.** With the top image rows held semantic (centroid 0.86-0.88 at L28 from step 1,000 on, against the anchor's 0.33-0.38), the learned weights are the same as without it (mean native K weight 0.47 against 0.48, weight on depth 28 0.037 against 0.030). Keeping the top rows good does not make text want them.
- **What text actually reads.** The mixed read-state probe (ImageNet-100 centroid on each text layer's mixed K and V source states) shows the difference self-retention makes downstream: at the end, the key states text layers 4-16 read score 0.45-0.84 in the both arm against 0.35-0.41 in read depth alone (upper layers 0.71-0.88 against 0.37-0.45), because the same weights now mix in deep rows that stayed semantic. Text reads far more class-separable states, and caption NLL moves by 0.014 nats and CAPEval not at all.
- **What read depth does to the image stream.** Without self-retention, the read-depth arm's image rows lose more and sooner than the anchor's (L28 centroid 0.133 at 1,000 steps against 0.352; best layer L10 at 0.21), then recover to slightly below the anchor by the end; its caption NLL sits above the anchor's at the 1k and 2.5k milestones (+0.10, +0.13) while the weights move, and closes by the end. In the both arm the self-retention loss prevents that dip (L28 0.865 at 1,000 steps).

Caveats:

- **Image use falls with the gain.** In every arm the caption NLL with a wrong or a blank image falls more than with the right one, so the shuffled- and blank-image gaps shrink (both arm: -0.154 [-0.178, -0.130] and -0.254 [-0.286, -0.221]), most under self-retention. ReCap-256 image NLL is worse in both self-retention arms (+0.047, +0.036; both arm vs anchor +0.036 [+0.034, +0.039]). Part of the combined NLL gain is a better caption prior rather than better use of the image, and CAPEval does not improve in any arm.
- **One seed.** The yardstick (twice E1.1's largest within-arm seed spread) stands in for seed noise; the both arm clears it by about 0.014 nats, with an interval whose upper end is 0.007.
- **Missing tier-A parts.** The likelihood suite (POPE, SugarCrepe, ImageNet-100 zero-shot) and the N3/PT5/N7 geometry do not run on read-depth checkpoints (see the Log, 2026-10-22), so they exist only for the anchor and self-retention; fixing the tools is a code change after approval. Neither is a spec readout. The centroid probe was rerun on its own for both read-depth arms.
- **Compute.** Training came to about 85 GPU-h against the approved 50-60: the read-depth arms run the image rows twice (the fallback path, about 2x the anchor's step time) and the self-retention arm hit a slow node (Log, 2026-10-22); the owner let the both arm run as approved.

Outcome-table rows: read depth "does not count", with weights that neither stay at native nor go to depth 28 but spread the lower-middle layers' keys deeper, closest to "stay near the native depth" for the upper half; self-retention "keeps the L28 probe near step 0 but NLL does not count"; both "does not beat the better single arm". That last row says to carry only a lever that counted, and none did on its own, so what to carry is in `tldr.needs_decision`; nothing further is launched.

Files: `results/<arm>/` (tier A, CAPEval captions and judge passes, centroid probes at step 0, every milestone and the end, the mixed read-state probes for the read-depth arms under `results/<arm>/mixed_state_probe/`), `figures/`. W&B: group [2026-10-20-readdepth-selfret-2x2-0p6b](https://wandb.ai/leonardo666-tsinghua-university/small-vlm/groups/2026-10-20-readdepth-selfret-2x2-0p6b), runs listed in the front matter; the learned weights are logged per layer under `read_depth/` and saved in each checkpoint as `read_depth_weights.json`.

## Log

- 2026-10-20: proposed in PR https://github.com/leo1oel/small-vlm/pull/74. Linear issue SMA-56 created in Todo from the captain's two ideas and the agreed 2x2; spec written before any code. Literature check folded in (transparent attention as the mechanism ancestor, LaVer as idea 2's prior art, hidden-state mixing with per-depth normalization, separate K and V weights, an identity start at 0.84 on the native depth, N4 as the encoder endpoint); the encoder-init and stop-gradient arms are listed as optional follow-ups for the owner.
- 2026-10-21: the owner chose Tillicum (runner `tillicum`), so an N-dist anchor run joins the three new arms (four runs, about 50-60 GPU-h of training) and the cross-cluster check opens the evaluation. Implementation merged in PR https://github.com/leo1oel/small-vlm/pull/75 and merged into this branch; the read-depth arms use the fallback path that recomputes image rows (up to about +40% step time), and the mixed-state probe runs from this directory at evaluation time.
- 2026-10-21: approved at 4abeb14. Smokes submitted on Tillicum (debug QoS, one H200, 20 optimizer steps each, chained): n-dist 376895, n-readdepth 376896, n-selfret 376897, n-readdepth-selfret 376898.
- 2026-10-21: smoke results (one H200, 20 steps, GA 2 x 8k tokens). N-dist anchor 376895 passed: 0.33 s per step, peak 26.6 GiB. Read depth 376896 passed: step-0 weights 0.841 on the native depth and 0.006 on the last for K and V, as designed; finite losses; 0.67-0.69 s per step (about 2x the anchor, not +40%) and peak 36-38 GiB. At those rates a 4-GPU run takes about 2.1 h for the anchor and 4.3 h for a read-depth arm, about 55 GPU-h of training for the four runs, inside the approved range. The logged training loss starts at about 11.5 for both: it is summed over the two accumulation microbatches (about 5.75 nats each at step 0), the same in every arm. Self-retention 376897 and both 376898 failed at load: the image_self_retention guard in `load_model` accepted only the `raw_patch` connector, while the N-dist recipe uses `vision_distill_patch`. The fix and a load-time test for all three arm configs are in PR https://github.com/leo1oel/small-vlm/pull/76; it is a code change after approval, so SMA-56 needs re-approval at a head that carries it before the self-retention smokes rerun and the formal runs start.
- 2026-10-21: on firstmate's instruction the passing arms went ahead at the approved 4abeb14: N-dist anchor training 376915 (5 h limit) and read-depth training 376928 (9 h limit), each with tier A, the CAPEval judge and the milestone subset chained after it. The smoke jobs are superseded: n-dist 376895 and n-readdepth 376896 passed, n-selfret 376897 and n-readdepth-selfret 376898 failed at load (see above).
- 2026-10-21: N-dist anchor training 376915 finished in 2 h 26 min on 4 H200; its milestone subset is done and tier A is running.
- 2026-10-22: PR https://github.com/leo1oel/small-vlm/pull/76 merged and merged into this branch; SMA-56 re-approved at 410db73. The two self-retention arms launch from a checkout at 410db73 (read depth 376928 still runs at 4abeb14, identical except the guard). Smokes there passed (one H200, 20 steps): self-retention 378149 at 0.40 s per step (anchor 0.33) and peak 28.8 GiB, both 378163 at 0.75-0.77 s and peak 41 GiB; the self-retention loss at step 0 is near zero, not exactly zero (smooth-L1 amplitude 0.0075 and 0.0042, token cosine to the target 0.9998 and 0.9999), the bf16-autocast difference between the training pass and the frozen fp32 target. Formal trainings submitted behind the smokes (afterok): self-retention 378150, both 378164, each with tier A, the judge and the milestone subset chained.
- 2026-10-22: N-dist anchor evaluation done (tier A, three CAPEval judge passes, milestone subset). Cross-cluster check passes: COCO-1000 caption-token NLL 4.8624 [4.792, 4.933] against the seed cluster's `n-dist-s42` 4.8627, paired difference -0.0003 [-0.0034, +0.0027] nats, far inside the 0.012 yardstick; CAPEval C 43.0 [40.5, 45.6] and P 38.4 [35.5, 41.3], differences from `n-dist-s42` -0.4 [-2.9, +2.2] and -0.2 [-2.5, +2.3]. The arms are compared with the Tillicum anchor.
- 2026-10-22: self-retention training 378150 ran 4.5 h on g011, reached step 17,251, and at 00:56 PDT saved and requeued itself 30 min before its 5 h limit, as `train_campaign.slurm` does; it restarted on g013 at 06:38 and resumed from checkpoint-17251 with the exact loader state and the same W&B run, not from step 0. Its 4-GPU step time is 0.9 s before the requeue and about 2 s after, against 0.39 s for the anchor (the one-GPU smoke measured 0.40 s); the main processes sit at 100% CPU with the GPUs at 50-100% utilization and about 150 W, so the slowdown is host-side, not a numerics change. Read-depth training 376928 started at 07:31 PDT on g001 at 0.87 s per step (about 5.5 h). Because the both arm combines the two costs (possibly 1.5-2.5 s per step, 10-16 h), its pending job 378164 had its time limit raised from 10 h to 20 h before it started, so it should not need a requeue and a second wait in the queue; the self-requeue still covers it.
- 2026-10-22: self-retention training 378150 finished all 22,667 steps (10:29 PDT); its tier A, judge and milestone subset started at once. Wall time 8 h 22 min on 4 H200 (4.5 h before the self-requeue, 3.85 h after), about 33 GPU-h against about 13 planned. W&B step timing explains it: a steady 0.92 s per step on g011 (2.4x the anchor's 0.39 s, where the one-GPU smoke suggested +20%), then a steady 1.97 s per step on g013 after the requeue, the same code and data at twice the time, so that node is slow for this job. At the last step the final-layer image rows still sit at token cosine 0.9975 to the frozen step-0 target (smooth-L1 amplitude 0.030, direction loss 0.0025), so the loss held them close to where they started. Projected training total: anchor 9.7, self-retention 33, read depth about 22, both about 35 on a normal node (up to about 70 on a slow one), about 100 GPU-h against the approved 50-60.
- 2026-10-22: self-retention evaluated (tier A, three judge passes, milestones), against the Tillicum anchor by paired bootstrap. COCO-1000 caption-token NLL 4.8518, a change of -0.0106 [-0.0293, +0.0083] nats, which does not count (interval spans zero, under 0.012). Image use fell: the shuffled-image gap -0.246 [-0.269, -0.224] (0.764 to 0.518) and the blank-image gap -0.155 [-0.186, -0.123], since a wrong or blank image now costs less. CAPEval C 38.0, -5.1 [-7.6, -2.6]; P 36.0, -2.4 [-4.8, +0.1]; ImageNet-100 zero-shot -3.8 [-5.5, -2.1] points; POPE and SugarCrepe unchanged. The centroid probe shows what the loss did: final-layer accuracy 0.875 against the anchor's 0.383 (best layer L27 0.879 against L22 0.507), already 0.862 at step 1,000, with the layers up to L14 unchanged. This is the outcome-table row "keeps the L28 probe near step 0 but NLL does not count": as with retention, keeping the top image rows semantic does not help captions, and here it also lowers CAPEval coverage. No rule calls for a decision.
- 2026-10-22: read-depth training 376928 finished all 22,667 steps in 5 h 16 min on 4 H200 (0.84 s per step, about 21 GPU-h); its tier A, judge and milestone subset are running. Learned weights at the last step (`checkpoint-22667/read_depth_weights.json`): every text layer keeps its largest weight on the native depth (layer 13's K excepted, which peaks at depth 18), but text layers 1 and 4-16 hold only 0.17-0.42 of the K weight there (layers 2 and 3 keep 0.76 and 0.87), against 0.84 at the start, spreading the rest over depths about 14-28 centred near 20; text layers 17-28 stay near native (0.47-0.83). V moves less (mean native weight 0.67 against K's 0.48), mostly at layers 4, 7, 10, 13 and 14. The weight on depth 28 stays small (mean 0.030 for K, 0.009 for V; layer 1's K the largest at 0.14). Over the run the move is steady, not a jump (see the figure at the results stage). Interpretation waits for the NLL: the weights did not go to "everyone reads the last layer", they spread lower text layers' reads over deeper rows.
- 2026-10-22: read depth evaluated against the Tillicum anchor by paired bootstrap. COCO-1000 caption-token NLL 4.8506, a change of -0.0118 [-0.0249, +0.0010] nats, which does not count (interval spans zero, just under 0.012). Image use fell less than under self-retention: shuffled-image gap -0.062 [-0.082, -0.043], blank-image gap -0.077 [-0.101, -0.054]. CAPEval C 40.7, -2.4 [-5.0, +0.2]; P 40.2, +1.8 [-0.9, +4.4]; neither counts. ReCap-256 image NLL -0.0015 [-0.0028, -0.0001]. Milestone caption NLL sits above the anchor's early (+0.10 at 1k, +0.13 at 2.5k steps, while the weights move) and closes by the end.
- 2026-10-22: two tier A tools do not run on read-depth checkpoints, so 376929 (scores: COCO-1000 and ReCap-256 done, then failed) and the milestone jobs 376933, 376935, 376937, 376939 (COCO-1000 and ReCap-256 done, then failed) failed after their NLL parts. `likelihood_suite.py` scores several texts against one image's features (`[features] * len(rows)`), while the mixer's sources hold that image's rows once, so `ReadDepthMixer.image_rows` rejects the count; `geometry_eval.py`'s geometry task installs `ReaderCapture` hooks before the image-only pass, which then fire inside it. Neither is a training or model-numerics problem, and fixing either is a code change after approval, so POPE, SugarCrepe, ImageNet-100 zero-shot and the N3/PT5/N7 geometry are not reported for the read-depth arms (they exist for the anchor and self-retention). The centroid probe, a spec readout, never ran because it follows geometry in the same job; it is rerun with the `centroid` part alone at the same commit: final 380887, milestones 380888-380891, and the anchor's step 0 (380892), the one step-0 reference the plan asks for. The mixed K/V read-state probe (`mixed_state_probe.py`) ran on the read-depth milestones and final checkpoint (380509).
- 2026-10-22: centroid probes complete (ImageNet-100, 5,000 validation images). The step-0 model (the anchor's `checkpoint-0`, shared by every arm) reads 0.879 at L28 and rises with depth. The anchor loses the top: L28 0.352 at 1k steps and 0.383 at the end, best layer L22 (0.507). Self-retention keeps the step-0 profile at every depth (L28 0.862 at 1k, 0.875 at the end). Read depth loses more and sooner: at 1k steps its image stream peaks at L10 (0.21) with L28 at 0.133, against the anchor's 0.352, then recovers to L28 0.360 and best L22 (0.45) by the end, slightly below the anchor. The mixed read states (`mixed_state_probe.py`) of text layers 4-16 at the end read 0.35-0.41 for K, against 0.12-0.39 at the native depths 3-15 in the anchor, because they mix in rows from depths about 14-28.
- 2026-10-23: the both arm's 20 h job could not backfill, and Slurm's start estimate slipped to Oct 24 17:55 PDT, so on firstmate's instruction 378164's time limit went to 4 h while still pending. It runs in 4 h segments: `train_campaign.slurm` reads the job's end time at start, saves a full checkpoint 30 min before it and requeues itself, and the next segment resumes from that checkpoint with the exact loader state, as self-retention's requeue did on Oct 22. Only the wall-time segmentation changes; config, data order, seed and every training setting are unchanged. Slurm's estimate did not move in the first minutes after the change (still Oct 24 17:55 PDT): the job sits behind several hundred higher-priority `gpu-h200` array tasks, so the estimate follows priority order; a 4 h segment can still start early whenever a 4-GPU hole of that length opens.
- 2026-10-23: the extra GPU-h (about 100 for training against the approved 50-60) was put to the project owner with "run the both arm as approved" as the default; no reply came, so the both arm runs as approved.
- 2026-10-23: both-arm training 378164 started at 06:37 PDT on g005 (backfilled into a 4 h slot well ahead of Slurm's estimate), from step 0 at 410db73. This segment saves and requeues at 10:07 PDT; each later segment resumes from that checkpoint.
- 2026-10-23: the both arm's first segment reached step 14,444 in 3 h 29 min on g005 (0.87 s per step, the read-depth arm's pace; self-retention's extra cost did not appear on this node), saved a complete checkpoint (`checkpoint-14444`, loader, optimizer and read weights) and requeued itself at 10:07 PDT. About 2 h of training remain.
- 2026-10-23: both-arm training 378164 finished all 22,667 steps at 15:59 PDT: the second segment resumed from `checkpoint-14444` on g014 at 13:59 and ran 2 h 00 min at 0.85 s per step. Total 5 h 30 min on 4 H200, about 22 GPU-h; training for the four runs came to about 85 GPU-h (anchor 9.7, read depth 21, self-retention 33, both 22). At the last step the final image rows sit at token cosine 0.998 to the step-0 target (smooth-L1 amplitude 0.027), as in the self-retention arm. Its CAPEval captions and three judge passes completed (378166, 378167); the scores job 378165 and the milestone jobs 378169, 378171, 378173, 378175 failed after their COCO-1000 and ReCap-256 parts on the read-depth tool incompatibility recorded above (`likelihood_suite.py`), so as for the read-depth arm POPE, SugarCrepe, ImageNet-100 zero-shot and geometry are not reported, and the centroid probe is rerun with the `centroid` part alone at 410db73: final 385013, milestones 385014-385017; the mixed read-state probe runs on the five checkpoints (385018).
- 2026-10-24: both arm evaluated, and the 2x2 written up in Results. Both minus anchor: COCO-1000 caption NLL -0.0260 [-0.0449, -0.0074] (counts), CAPEval C -2.2 [-4.9, +0.4], P -0.8 [-3.8, +2.1], shuffled- and blank-image gaps -0.154 and -0.254; centroid L28 0.878 (0.865 already at 1,000 steps); learned weights the same pattern as read depth alone. Centroid reruns 385013-385017 and the mixed read-state probe 385018 completed. The outcome table's row "both does not beat the better single arm" says to carry only a lever that counted, and none counted alone, so the choice is put in `tldr.needs_decision`; nothing further is launched.
