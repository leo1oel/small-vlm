---
id: 2026-11-03-route-variants
title: Routed X-dist with five soft-router variants at 0.6B
# proposed -> approved -> running -> results -> done, or abandoned (docs/experiment-workflow.md)
status: results
owner: firstmate (svlm-route-next2)
# The agent that launches it once approved. The runner:<name> label on the Linear issue wins over this field; empty means tillicum, the captain's own agent (docs/experiment-workflow.md#runners).
runner: seed
question: Does any of five soft-router training rules (anneal only, capped grad floor, straight-through, straight-through with soft keys, skip-cost-priced penalty) keep routed X-dist within 0.03 nats/token of X-dist's COCO-1000 caption NLL while keeping at most half of its LM-pass image rows, at 0.6B?
pr: https://github.com/leo1oel/small-vlm/pull/94
# Linear issue (e.g. SMA-12) where the captain discusses and approves; `new --from-linear`, `new --create-linear` or `link` fills it.
linear: SMA-61
# Becomes exp/sma-12-2026-11-03-route-variants when linked, so Linear's GitHub integration links the PR.
branch: exp/sma-61-2026-11-03-route-variants
# Full SHA the jobs run, recorded at approval. Later commits may only touch experiments/.
commit: b40165213d4d29fd17d6196216a4e5ddcaff2192
config: exp-campaign-x-route-<variant> (anneal, floor, straight, straight-keys, priced; the model file follows --size)
launcher: uv run --no-sync python devtools/campaign.py submit x-route-<variant> --size 0.6b --seed 42 --no-eval [--mode smoke|full], then devtools/eval_tier_a.sh per checkpoint and devtools/image_router_probe.slurm
# The cluster profile the jobs run on (docs/clusters/<name>.md); required once launched.
cluster: merlin
# Absolute path on the runner's cluster, normally $VLM_RUNS_ROOT/<id>.
output_root: $VLM_RUNS_ROOT/2026-11-03-route-variants
gpu_budget: 5 jobs x 4 GPUs x 6.3-8.3 h, about 150 GPU-h for training (one seed), plus the smoke (about 3 GPU-h), tier-A evaluation (about 10 GPU-h), skip-cost probes (about 2 GPU-h) and 15 judge passes
# The Slurm jobs (or, off Slurm, launch ids) whose completion finishes the run; move superseded jobs to the Log.
jobs:
  - {"id": "710b1a3964b0964e", "arm": "x-dist", "kind": "eval", "state": "COMPLETED"}
  - {"id": "a18d82409676c3b0", "arm": "x-route-anneal", "kind": "eval", "state": "COMPLETED"}
  - {"id": "331c5b3ff2d0951a", "arm": "x-route-floor", "kind": "eval", "state": "COMPLETED"}
  - {"id": "9ef7faa2a5f33dc0", "arm": "x-route-priced", "kind": "eval", "state": "COMPLETED"}
  - {"id": "287e17d9177cf19d", "arm": "x-route-straight-keys", "kind": "eval", "state": "COMPLETED"}
  - {"id": "9dc52a87106cab43", "arm": "x-route-straight", "kind": "eval", "state": "COMPLETED"}
  - {"id": "9897d4785e043999", "arm": "x-route-anneal", "kind": "train", "state": "COMPLETED"}
  - {"id": "7ea0d50738d48936", "arm": "x-route-floor", "kind": "train", "state": "FAILED"}
  - {"id": "8fb3a65cf01e1625", "arm": "x-route-priced", "kind": "train", "state": "COMPLETED"}
  - {"id": "913ce00d6032e68b", "arm": "x-route-straight-keys", "kind": "train", "state": "FAILED"}
  - {"id": "799142d179d5bbe2", "arm": "x-route-straight", "kind": "train", "state": "FAILED"}
  - {"id": "eb0511fe6b0fb773", "arm": "x-route-anneal", "kind": "eval", "part": "scores", "step": 22667, "state": "FAILED", "result_gate": "PREFIX_PASSED_TAIL_PENDING"}
  - {"id": "52973db88ee37059", "arm": "x-route-priced", "kind": "eval", "part": "scores", "step": 22667, "state": "FAILED", "result_gate": "PREFIX_PASSED_TAIL_PENDING"}
  - {"id": "4a70d2bdb0cb42d0", "arm": "x-route-anneal", "kind": "eval", "part": "captions", "step": 22667, "state": "COMPLETED"}
  - {"id": "f1f830704ff11643", "arm": "x-route-priced", "kind": "eval", "part": "captions", "step": 22667, "state": "COMPLETED"}
  - {"id": "9d629a07dacc507a", "arm": "x-route-anneal", "kind": "return", "part": "return", "step": 22667, "state": "COMPLETED"}
  - {"id": "ff13cb4419c086f6", "arm": "x-route-priced", "kind": "return", "part": "return", "step": 22667, "state": "COMPLETED"}
  - {"id": "f63ecfab295df2b7", "arm": "x-dist", "kind": "eval", "part": "probe", "step": 22667, "state": "COMPLETED"}
  - {"id": "65aea8204b4ff537", "arm": "x-route-anneal", "kind": "eval", "part": "probe", "step": 22667, "state": "COMPLETED"}
  - {"id": "ecb6430e361d9569", "arm": "x-route-priced", "kind": "eval", "part": "probe", "step": 22667, "state": "COMPLETED"}
  - {"id": "d7738fe780b12538", "arm": "x-route-anneal", "kind": "eval", "part": "milestone", "step": 1000, "state": "COMPLETED"}
  - {"id": "15f34fabd178d4a0", "arm": "x-route-anneal", "kind": "eval", "part": "milestone", "step": 10000, "state": "COMPLETED"}
  - {"id": "eaf47c20e25b9419", "arm": "x-route-anneal", "kind": "eval", "part": "milestone", "step": 2500, "state": "COMPLETED"}
  - {"id": "e2be98f7174e3f70", "arm": "x-route-anneal", "kind": "eval", "part": "milestone", "step": 5000, "state": "COMPLETED"}
  - {"id": "1f3ef0da2c155fec", "arm": "x-route-priced", "kind": "eval", "part": "milestone", "step": 1000, "state": "COMPLETED"}
  - {"id": "53136d8bf4ca17b8", "arm": "x-route-priced", "kind": "eval", "part": "milestone", "step": 10000, "state": "COMPLETED"}
  - {"id": "5a805ecbfad59cfc", "arm": "x-route-priced", "kind": "eval", "part": "milestone", "step": 2500, "state": "COMPLETED"}
  - {"id": "060cf7eb60905f1c", "arm": "x-route-priced", "kind": "eval", "part": "milestone", "step": 5000, "state": "COMPLETED"}
  - {"id": "f27bb6eb58e0504b", "arm": "x-route-anneal", "kind": "judge", "part": "judge", "step": 22667, "state": "FAILED", "attempt": "closeout-a01", "failure": "judge-input-omission-before-results"}
  - {"id": "3bc234a568513b01", "arm": "x-route-priced", "kind": "judge", "part": "judge", "step": 22667, "state": "FAILED", "attempt": "closeout-a01", "failure": "judge-input-omission-before-results"}
  - {"id": "58d514f7714d132c", "arm": "x-route-anneal", "kind": "eval", "part": "likelihood", "step": 22667, "state": "FAILED", "attempt": "score-tail-a02", "failure": "scorer-model-loss-parity", "result_gate": "NOT_PASSED"}
  - {"id": "b46623622a395038", "arm": "x-route-anneal", "kind": "eval", "part": "geometry", "step": 22667, "state": "COMPLETED", "attempt": "score-tail-a02"}
  - {"id": "3f0270100b90ec6a", "arm": "x-route-priced", "kind": "eval", "part": "likelihood", "step": 22667, "state": "FAILED", "attempt": "score-tail-a02", "failure": "scorer-model-loss-parity", "result_gate": "NOT_PASSED"}
  - {"id": "a30710e36bddb45b", "arm": "x-route-priced", "kind": "eval", "part": "geometry", "step": 22667, "state": "COMPLETED", "attempt": "score-tail-a02"}
  - {"id": "b35e18e20a13a485", "arm": "x-route-anneal", "kind": "judge", "part": "judge", "step": 22667, "state": "COMPLETED", "attempt": "judge-input-a02"}
  - {"id": "28eace795c9f8977", "arm": "x-route-priced", "kind": "judge", "part": "judge", "step": 22667, "state": "COMPLETED", "attempt": "judge-input-a02"}

  - {"id": "2449f5b062dd13fb", "arm": "x-route-anneal", "kind": "eval", "part": "likelihood", "step": 22667, "state": "COMPLETED", "attempt": "eval-fixes-a01", "evaluation_commit": "e43555874fc57e25b12b074a8ce7b6cbd74dfad7"}
  - {"id": "b18f3bee602f22ba", "arm": "x-route-priced", "kind": "eval", "part": "likelihood", "step": 22667, "state": "COMPLETED", "attempt": "eval-fixes-a01", "evaluation_commit": "e43555874fc57e25b12b074a8ce7b6cbd74dfad7"}
  - {"id": "abce049712a2ca69", "arm": "x-dist", "kind": "eval", "part": "probe", "step": 22667, "state": "COMPLETED", "attempt": "eval-fixes-a01", "evaluation_commit": "e43555874fc57e25b12b074a8ce7b6cbd74dfad7"}

#  - {id: 123456, arm: baseline, kind: train}
result: "Anneal meets the COCO point quality/compute gates (delta +0.02922, keep 0.48767); priced improves COCO NLL (delta -0.01659) while retaining 0.71550. The paired static comparison is complete."
# The TL;DR `sync` keeps at the top of the Linear issue, in plain words a researcher reads in 15 seconds: numbers with their interval, no job ids or internal arm names (docs/experiment-workflow.md#the-tldr).
# question defaults to the question above; fill answer and meaning with the results; needs_decision names the decision the captain must make (sync labels the issue needs-decision while it is set) and is emptied once decided.
# progress and eta extend the Status line while it runs (sync counts Slurm jobs itself); setup is the key configuration at a glance, one row per setting.
tldr:
  question: Can a learned router let the separate-tower model skip most of its second pass over the image without losing caption quality, once the router is trained in a way that lets it see which layers matter?
  answer: "Anneal meets the COCO point quality/compute gates (delta +0.02922, keep 0.48767); priced improves COCO NLL (delta -0.01659) while retaining 0.71550. The paired static comparison is complete."
  meaning: "Anneal preserves COCO NLL within the specified point threshold while halving image KV, but CAPEval C/P is lower. Priced misses the half-keep target. Completed-arm evidence does not settle the three held arms."
  needs_decision: "Review the completed-arm quality/compute tradeoff and paired static contrasts; the three stopped arms and any follow-on training remain held pending an owner decision."
  progress: "All authorized closeout work for anneal/priced passed: final likelihood at PR96, the full 1000-image static ceiling, and exact CPU paired comparison. Previously accepted results, ten checkpoint returns and two W&B histories stand. Three stopped arms remain held."
  eta: "Technical closeout complete; awaiting captain review."
  setup:
    Arms: five routed separate-tower models that differ only in how the router trains (temperature anneal only; plus a gradient floor; trained on the inference rule; that rule with soft keys; per-layer prices from measured skip costs), compared with SMA-58's separate-tower and native baselines on the same cluster
    Model: Qwen3-0.6B, fully trainable, ImageNet-distilled ARM-E Stage-1 prior as the tower
    Data: encoder-recap-clean-v1, the sample order of SMA-58
    Steps x batch: 22,667 steps x 64k tokens (about 1.28M captions)
    LR schedule: 2e-5 for every group, 3% warmup, cosine to 0
    Router: compute price 0.03 nats/token ramped in over 3-10% of training; temperature annealed to 0.05 by step 3,000, then held
    Precision: fp32 master weights, bf16 autocast
    Seeds: 42 (one run per arm)
    Compute: seed cluster (merlin), 4 H100 per run, about 150 GPU-h training plus about 15 GPU-h smoke and evaluation
# Checkpoints the runner uploads to Azure for later analysis (devtools/checkpoint_return.py): always the final one of every run, plus these steps; optimizer: true adds optimizer and resume state.
return_checkpoints: {steps: [1000, 2500, 5000, 10000], optimizer: false}
# W&B (project small-vlm, group = id; runs are named <id>/<arm>): `experiments.py wandb <id>` and `sync` fill runs with each arm's run URL; report is an optional W&B report URL.
wandb:
  runs: {"x-route-anneal": "https://wandb.ai/leonardo666-tsinghua-university/small-vlm/runs/b4no2hjt", "x-route-priced": "https://wandb.ai/leonardo666-tsinghua-university/small-vlm/runs/niz60i2g"}
  report:
---

# Routed X-dist with five soft-router variants at 0.6B

Runs on the external cluster (runner `seed`, cluster `merlin`), as SMA-58 and SMA-59 do; the Linear issue carries `runner:seed`.
The code is on this branch, on top of `main` f76f5c90, which holds the soft router (https://github.com/leo1oel/small-vlm/pull/87) and its value-aware options (https://github.com/leo1oel/small-vlm/pull/92).
This branch adds two router options behind default-off flags, five campaign configs and launcher arms, and the skip-cost probe; the default training path is unchanged.

**No arm has trained on a GPU at this branch's code.**
Tillicum's MIG slices and H200s were fully queued when this was proposed, and on 2026-11-03 the owner directed that the GPU short-training check be skipped in that case and the arms handed to seed (Log).
The branch was verified by code review and CPU tests only (Log), so the first GPU run of every arm is seed's smoke, and the formal runs carry the stop rules under [Run](#run).

## Question and hypothesis

SMA-58's Arm R ([SMA-58](https://linear.app/leonardo6/issue/SMA-58), `experiments/2026-10-24-route-selfdistill`) put a learned keep router on X-dist's image rows at every LM-pass layer, with a compute penalty of 0.03 nats/token.
Its hard router collapsed: every held-out keep fraction was 0 from step 2,500 on, and it ended 0.65588 [0.61886, 0.69322] nats/token worse than X-dist on COCO-1000.
The owner accepted that result as inconclusive about routing itself, since a collapsed router says nothing about a working one (SMA-58 Log, 2026-10-31).

Three short checks on Tillicum since then (1 H200, the real init, data and 22,667-step schedule, 3,000-4,000 steps at a quarter of the per-step batch, single seed) built a router that trains:

- **Soft gating** (https://github.com/leo1oel/small-vlm/pull/87): training processes every image row, scales its update by its gate and adds log(gate) to its key, so the caption loss sees what lowering a gate costs; inference keeps the 0.5 rule.
- **The anneal check** (`/gpfs/projects/krishna/jiaweigu/firstmate/data/svlm-route-anneal-check/report.md`): annealing the sigmoid temperature from the start of the penalty ramp (run Q) cut the train/inference keep gap from 0.70 to 0.09 and gave the best COCO CE of any router so far (5.06 at step 4,000) and the best skip-all cost (+1.66 nats).
- **The value-gate check** (`/gpfs/projects/krishna/jiaweigu/firstmate/data/svlm-route-value-gate/report.md`, code in https://github.com/leo1oel/small-vlm/pull/92):
    straight-through training with a grad floor (T) kept layer 3, the most costly layer to skip, but dropped layers 20-28 (inference keep 0.00-0.07) and kept layers 8 and 19, where skipping helps (ρ −0.47, COCO CE 5.54 at step 4,000);
    the grad floor alone (F) collapsed to three layers after grad-norm spikes up to 7.5e9, caused by an unbounded floor / g factor on the key-bias path, which is now capped and tested (eca667db) but has never trained.

None of them keeps the layers that are costly to skip.
In the λ = 0 reference run (the collapse diagnosis's x-route at λ = 0, 3,000 steps) those are layers 1-3, 11, 12 and 20-28, each costing more than 0.01 nats per caption token to skip (layer 3: +1.61); Q keeps 1 of the 15.
The price does not explain it: keeping one layer's image rows costs 0.03 / 28 ≈ 0.001 nats/token, about a tenth of the cheapest costly layer's skip cost and a thousandth of layer 3's.
The checks point instead at what the router's gradient can see:

- at low temperature a saturated gate's sigmoid derivative is about 0, so Q's decisions freeze (its layer 1's bias gradient is about 1e-21 at step 4,000);
- under straight-through a skipped row leaves the attention, so its key, which is where a deep layer's value lies (the text reads its keys and values there, while its own update reaches few later layers), gets no gradient.

This experiment runs each training rule that the checks or the code point to as a plausible fix, at full length and in parallel on seed, and measures each against X-dist's own per-layer skip costs.

Expected:

- P (priced layers) keeps the costly layers by construction and comes closest to X-dist.
- H (soft keys) keeps layer 3 like T and more of layers 20-28 than T.
- Q and F stay diffuse.

Whether any arm meets SMA-58's bar (within 0.03 nats of X-dist at keep at most 0.5) is open: keeping all 15 λ = 0-costly layers whole is already a keep of 0.54, so meeting it needs per-row savings inside costly layers.

## Design

### Settings shared by every arm

Everything is SMA-58's Arm R on the E1.1 0.6B recipe (full tables in `experiments/2026-10-24-route-selfdistill/README.md` and `experiments/2026-10-14-p1a-e11-factorial-0p6b/README.md`):

| Setting                | Value                                                                                                                                                                                                                                                      |
| ---------------------- | ---------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| Language model         | Qwen3-0.6B, pretrained, fully trainable, DDP                                                                                                                                                                                                               |
| Steps and tokens       | 22,667 optimizer steps, 64k tokens per step (4 GPUs x GA 2 x 8,000 tokens), about 1.28M image-caption samples                                                                                                                                              |
| Optimizer and schedule | AdamW (0.9, 0.999), weight decay 0, grad clip 1.0, LR 2e-5 for every group including the router, 3% warmup (680 steps), cosine to 0                                                                                                                        |
| Precision              | fp32 master weights, bf16 autocast; default throughput profile (not `--throughput fast`), `compile_decoder_layers` off                                                                                                                                     |
| Data and order         | encoder-recap-clean-v1, seed 42 (`stream_seed_offset` 0), the sample order of every SMA-58 arm                                                                                                                                                             |
| Vision input           | SigLIP2 NaFlex preprocessing, 16-px patches, at most 256 patches per image                                                                                                                                                                                 |
| Visual prior           | the ImageNet-distilled ARM-E Stage-1 `campaign-siglip2-naflex-imagenet-10ep-arm-e-attn-copy/checkpoint-12520`, run as the separate tower sharing the LM's FFN, as in X-dist                                                                                |
| Router                 | SMA-58's: a linear sigmoid router per LM-pass layer on each image row's RMS-normalized residual, init bias 3 (gate 0.95), penalty λ = 0.03 nats/token over the mean gate, 0 until 3% (step 680), ramped to full at 10% (step 2,267); `blind_alarm_logs` 20 |
| Soft gating            | `gating: soft`; temperature 1 until step 680, log-linear to 0.05 at step 3,000 (`anneal_start` 0.03, `anneal_end` 3000 / 22667 = 0.132351), held at 0.05 to the end; inference keeps a row when its gate exceeds 0.5                                       |
| Prompt contract        | plain caption template, EOS terminal, no read token                                                                                                                                                                                                        |
| Checkpoints            | milestones at 1k, 2.5k, 5k, 10k and 22,667 steps, all returned to Azure without optimizer state                                                                                                                                                            |
| Environment            | cluster `merlin` (runner seed), the `small-vlm-t214` lock (torch 2.14.1, transformers 5.19.0), 4 H100 80 GB per run on one node                                                                                                                            |

The temperature schedule is the value-gate check's for T and F, and Q's check reached 0.05 at step 4,000.
It keeps the first 3,000 steps of every arm on the schedule the checks trained, and the long hold at 0.05 lets the model adapt to near-inference routing while the LR decays, so the final checkpoint is not taken mid-anneal (the anneal check's caution 2).
An anneal over most of the run (for example to 80%) was considered and not chosen: its temperature stays above 0.7 until about step 4,000, the regime in which PR #87's soft run dimmed every row in training and kept a 0.7 train/inference gap.

### Arms

| Arm | Training rule (what differs from Q)         | Launcher arm / config                                          | Why it could fix the allocation                                                                                                                                                                                                                                       |
| --- | ------------------------------------------- | -------------------------------------------------------------- | --------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| Q   | soft gating with the anneal only            | `x-route-anneal` / `exp-campaign-x-route-anneal`               | The best recipe so far (anneal check run Q); the reference the other four change one thing against.                                                                                                                                                                   |
| F   | + `grad_floor` 0.05, capped key-bias factor | `x-route-floor` / `exp-campaign-x-route-floor`                 | Saturated gates keep a gradient, so decisions the anneal froze (Q's layer 1) can still move; the cap removes the defect that made the check's F spike, and the capped floor has not trained before.                                                                   |
| T   | + `straight_through` and `grad_floor` 0.05  | `x-route-straight` / `exp-campaign-x-route-straight`           | Training on the inference forward removes the train/inference gap by construction and gave the only router that kept layer 3.                                                                                                                                         |
| H   | T + `soft_keys` (new)                       | `x-route-straight-keys` / `exp-campaign-x-route-straight-keys` | T's skipped rows leave the keys, so the deep layers' value, read through their keys, never reaches their gates; soft keys keep every row visible to the text with its log(gate) bias in training, the soft forward's key path, while updates keep the inference rule. |
| P   | Q + `penalty_layer_weights` (new)           | `x-route-priced` / `exp-campaign-x-route-priced`               | The gradient does not see a layer's value, so the price carries it: layer l's penalty weight is min(1, 0.01 / skip_l), 1 where skip_l is at most 0.01, from the λ = 0 reference probe, so costly layers cost 0.006-0.3 of the others.                                 |

One seed (42) per arm, five training runs in parallel; everything not in the table is held fixed.

Candidates considered and left out:

- **Straight-through on the key bias alone** (the hard forward, with the soft key bias's gradient in the backward only, the value-gate report's first suggestion): it needs a second attention pass per layer, and for a closed key its gradient is proportional to the gate, as H's is, so H gets the same key signal from one attention pass; H's training forward differs from inference only in the closed rows' keys, whose bias falls toward minus infinity as the anneal closes them.
- **A larger or uncapped floor on the key path**: the uncapped floor / g factor is the only estimator that gives a closed key an O(1) signal, and it is what blew up in the check's F; no bounded version is in the code.
- **Other λ values**: the price is already about a tenth of the cheapest costly layer's skip cost, so a different λ does not change which layers the gradient can see.
- **The hard router, `anneal_start` 0.1, or the anneal without a hold**: already run (SMA-58's R; the anneal check's P and Q), and worse or equal.
- **Combinations (for example T with prices)**: each arm changes one thing against Q or T, so a single arm's effect can be read; combinations wait for a single that works.
- **Extra seeds and controls**: not requested; the comparators are reused (next section).

### Comparators and the anchor

| Comparator   | Role                                                                  | Source                           |
| ------------ | --------------------------------------------------------------------- | -------------------------------- |
| X-dist       | the reference for every contrast, and the ceiling probe's checkpoint  | SMA-58 `x-dist-s42`, step 22,667 |
| N-dist       | context: the tower's gain over native, G = 0.29714 [0.26646, 0.32731] | SMA-58 `n-dist-s42`              |
| SMA-58 Arm R | the collapsed hard router, for reference only                         | SMA-58 `x-route-s42`             |

The fairness rule ([experiment-workflow.md](../../docs/experiment-workflow.md#results-and-figures)) puts two runs into one comparison only on the same cluster and hardware, or through a matched anchor run; SMA-59 reuses SMA-58's comparators under the same argument as here:

- **Same cluster and hardware.** Every arm runs on merlin on 4 H100 80 GB, as all of SMA-58's arms did, under the same lock and launcher profile.
- **Same code on the compared path.** SMA-58 ran at 0c06930c.
    Between it and this branch, `uv.lock` and the `exp-campaign-x-dist`, `-n-dist` and `-x-route` configs are unchanged.
    SMA-59's audit found every model, trainer and throughput change up to 2097989e behind a default-off flag, and since then only router options have changed (f951ca71, eca667db and this branch), each default off.
- **Anchors, at no training cost.**
    1. X-dist's 4-step smoke at this branch's commit must reproduce SMA-58 X-dist's step-1 loss (W&B run `89kke5ym` and its trainer log on merlin) to within 1e-4 relative.
    1. The five arms' step-1 losses must agree with each other to within 1e-4 relative: at step 1 they run one forward (identical init, gates 0.95, temperature 1, penalty 0; F, T and H change only the backward, P only prices that are still 0).
    1. The ceiling probe's base NLL on X-dist must reproduce SMA-58's tier-A COCO-1000 scores of the same checkpoint, image by image (`image_router_probe.py compare` reports it as `anchor`): token-weighted to within 1e-3 nats/token.
        If an anchor fails, the runner stops, records the values in the Log and asks firstmate; the comparators would then need reruns at this commit (X-dist about 17 GPU-h), which this proposal does not include.

SMA-58's per-image COCO-1000 scores are committed in `experiments/2026-10-24-route-selfdistill/results/` (`x-dist-s42`, `n-dist-s42`, `x-route-s42` and their milestones), so every contrast is paired on the same 1,000 images without re-scoring old checkpoints.

### The ceiling: X-dist's per-layer skip cost (SMA-58 option b)

`devtools/image_router_probe.py probe` scores COCO-1000 captions (caption-token NLL, EOS excluded, bf16, MATH SDPA, as tier A does) on a checkpoint whose image rows skip one LM-pass layer at a time, every layer at once, and, with `--static-curve`, the m layers of lowest skip cost together for m = 1..28.
On X-dist, which has no router, the probe installs a pass-through router whose gates are exactly 1, so the base is X-dist's own forward and a skip is exactly what a gate at most 0.5 does: the rows leave that layer's keys and values and take no update.
This gives, for X-dist at the end of training:

- the skip cost of every layer, the routing-independent value that every arm's keep profile is judged against (ρ and costly layers kept);
- the static curve: the NLL cost of keeping a fraction k of the layers chosen by skip cost, with no training, which a learned router trained with skipping should beat at its own keep.

SMA-58's X-dist checkpoint is reachable: the original is on merlin under SMA-58's `output_root`, and the copy returned to Azure is listed in `experiments/2026-10-24-route-selfdistill/results/x-dist-s42/checkpoints.json` (`checkpoint-22667/model.safetensors`, sha256 `bfae4cf9de5574ffa69bdbaaf266e31d7c0fe5e911db009e37cf0318851f3f48`); the runner checks that sha256 before probing.
The probe runs on all 1,000 images (58 forwards each), about half a GPU-hour on one H100.
The same probe on each arm's final checkpoint (200 images, no static curve) gives its own skip costs, a secondary diagnostic.

### Cost

SMA-58 measured X-dist at 17.035 GPU-h and the hard router at 25.288 GPU-h (1.48x, mean step 1.000 s) on 4 H100 ([final report](../2026-10-24-route-selfdistill/final-report-20261030.md)).
The soft router's mask is a float bias with a gradient, so the FlexAttention lever leaves its layers on SDPA (docs/model-invariants.md); on one H200 two soft runs sharing the GPU took 1.23-1.24 s per step each, against 0.613 s for the hard router alone in SMA-58's smoke, so the soft path costs about the same per step, and the estimate allows 30% more.
Straight-through, soft keys and layer prices add no compute: every image row is processed in training under each rule.

| Item                                                                                       |    GPU-h (estimate) | Basis                                                                        |
| ------------------------------------------------------------------------------------------ | ------------------: | ---------------------------------------------------------------------------- |
| Smoke on merlin: X-dist and five arms for 4 steps, five COCO-20 scores, two 5-image probes |             about 3 | SMA-58's smoke                                                               |
| Training, five arms                                                                        | about 150 (126-165) | 25.3-33 per arm: SMA-58's measured hard router, up to 1.3x for the soft path |
| Tier A: final and four milestones per arm                                                  |            about 10 | SMA-58's about 8 GPU-h for four arms and S's two-pass scores                 |
| Probes: the X-dist ceiling (1,000 images, static curve) and each arm's final (200 images)  |             about 2 | 58 and 30 forwards per image                                                 |
| Total                                                                                      |           about 165 | plus 15 CPU/API judge passes (three per arm)                                 |

On five 4-GPU nodes in parallel, each arm trains in about 6.3-8.3 hours.

## Run

Environment: cluster profile `merlin` ([docs/clusters/merlin.md](../../docs/clusters/merlin.md)), the verified runtime bundle built from `uv.lock` (torch 2.14.1, transformers 5.19.0), 4 H100 80 GB per run on one node; launch from a checkout at `commit` ([onboarding-external-agent.md](../../docs/onboarding-external-agent.md)).
The inputs are SMA-58's (the 0.6B Stage-1 checkpoint as the tower, encoder-recap-clean-v1, COCO-1000, CAPEval) and SMA-58's X-dist final checkpoint, all already on merlin; nothing new to fetch.
Merlin has no `sbatch`: submit each command through the native scheduler with the same arguments, as for SMA-58, and record the native ids in `jobs:`.

### Smoke (before the formal runs; the first GPU run of every arm)

```bash
SMOKE=$VLM_RUNS_ROOT/2026-11-03-route-variants-smoke; export VLM_EXPERIMENT=2026-11-03-route-variants-smoke
ARMS="x-route-anneal x-route-floor x-route-straight x-route-straight-keys x-route-priced"
for ARM in x-dist $ARMS; do
  VLM_ARM=$ARM-smoke uv run --no-sync python devtools/campaign.py submit $ARM --size 0.6b --seed 42 --mode smoke --root $SMOKE
done
# pass: every job exits 0 with finite losses and grad norms and peak memory under 80 GB;
#   x-dist's step-1 loss equals SMA-58 X-dist's step 1 to 1e-4 relative (anchor 1);
#   the five arms' step-1 losses agree to 1e-4 relative (anchor 2);
#   each arm logs route_keep_l01..l28 = 1, route_gate about 0.9526 and route_penalty_weight = 0 (penalty off before 3%),
#   and its composed config shows its rule (grad_floor, straight_through, soft_keys, penalty_layer_weights with 28 values).
for ARM in $ARMS; do
  CHECKPOINT=$SMOKE/$ARM/0.6b/s42/cosine-smoke/checkpoint-4 EVAL_DIR=$VLM_COCO1000 OUTPUT=$SMOKE/eval/$ARM.json \
    LIMIT=20 ALLOW_UNVERIFIED_OVERLAP=1 devtools/submit.sh eval devtools/paper_heldout_eval.slurm
done
# pass: all exit 0, and each file has image_depth_router.keep_fraction_per_layer (28 values, all 1 at step 4).
XDIST=$VLM_RUNS_ROOT/2026-10-24-route-selfdistill/x-dist/0.6b/s42/cosine/checkpoint-22667  # sha256 above
CHECKPOINT=$XDIST EVAL_DIR=$VLM_COCO1000 OUTPUT=$SMOKE/probe/x-dist.json LIMIT=5 STATIC_CURVE=1 \
  devtools/submit.sh eval devtools/image_router_probe.slurm
CHECKPOINT=$SMOKE/x-route-priced/0.6b/s42/cosine-smoke/checkpoint-4 EVAL_DIR=$VLM_COCO1000 OUTPUT=$SMOKE/probe/x-route-priced.json \
  LIMIT=5 devtools/submit.sh eval devtools/image_router_probe.slurm
# pass: both exit 0; x-dist.json has pass_through_router true, keep 1 at every layer, 28 skip costs and a 28-point
#   static curve; its per-image base matches SMA-58's tier-A scores of the same images (compare's anchor, below).
```

If any smoke check fails, the runner stops, records it in the Log and on the PR, and launches no formal run.

### Formal runs

```bash
ROOT=$VLM_RUNS_ROOT/2026-11-03-route-variants; export VLM_LOG_DIR=$ROOT/logs VLM_EXPERIMENT=2026-11-03-route-variants
for ARM in x-route-anneal x-route-floor x-route-straight x-route-straight-keys x-route-priced; do
  RUN=$ARM-s42; OUT=$ROOT/$ARM/0.6b/s42/cosine
  TRAIN=$(VLM_ARM=$RUN uv run --no-sync python devtools/campaign.py submit $ARM --size 0.6b --seed 42 --no-eval --sbatch=--parsable)
  devtools/eval_tier_a.sh $OUT/checkpoint-22667 $ROOT/eval/$RUN --name 2026-11-03-route-variants-$RUN --after $TRAIN
  for STEP in 1000 2500 5000 10000; do devtools/eval_tier_a.sh $OUT/checkpoint-$STEP $ROOT/eval/$RUN-$STEP --milestone --after $TRAIN; done
  CHECKPOINT=$OUT/checkpoint-22667 EVAL_DIR=$VLM_COCO1000 OUTPUT=$ROOT/probe/$RUN.json LIMIT=200 \
    devtools/submit.sh eval --dependency=afterok:$TRAIN devtools/image_router_probe.slurm
done
# The ceiling: X-dist's skip cost on all of COCO-1000 with the static curve (needs no training run).
CHECKPOINT=$XDIST EVAL_DIR=$VLM_COCO1000 OUTPUT=$ROOT/probe/x-dist-s42.json STATIC_CURVE=1 \
  devtools/submit.sh eval devtools/image_router_probe.slurm
# Once tier A and the ceiling are done (CPU only): paired contrasts and the allocation readouts.
SMA58=experiments/2026-10-24-route-selfdistill/results
for ARM in x-route-anneal x-route-floor x-route-straight x-route-straight-keys x-route-priced; do
  uv run --no-sync python devtools/eval_stats.py compare $SMA58/x-dist-s42 $ROOT/eval/$ARM-s42 --output $ROOT/eval/$ARM-s42-vs-x-dist.json
done
uv run --no-sync python devtools/image_router_probe.py compare --ceiling $ROOT/probe/x-dist-s42.json \
  --reference $SMA58/x-dist-s42/coco1000.json.gz \
  --arm Q=$ROOT/eval/x-route-anneal-s42/coco1000.json --arm F=$ROOT/eval/x-route-floor-s42/coco1000.json \
  --arm T=$ROOT/eval/x-route-straight-s42/coco1000.json --arm H=$ROOT/eval/x-route-straight-keys-s42/coco1000.json \
  --arm P=$ROOT/eval/x-route-priced-s42/coco1000.json --output $ROOT/probe/compare.json
```

### Stop and report rules for the formal runs

Every rule here first runs on a GPU on seed, so the runner reads each arm's trainer log at about step 3,500 and again at about step 5,000.
That covers the end of the penalty ramp (2,267), the end of the anneal (3,000) and 2,000 steps of the hold, where every earlier failure appeared.
It stops an arm, records the values in the Log, reports on the PR and waits for firstmate when any of these holds:

1. **Grad-norm spikes:** any step after 680 with grad norm above 1,000, or more than 30 steps above 10 in any 500-step window.
    For scale, in the Tillicum checks Q had at most 9 per 500 steps (max 140), T 26 per 1,000 (max 355), and the uncapped F 125 per 1,000 (max 7.5e9).
1. **Keep collapse:** the 50-step mean training keep (`route_keep`) below 0.03 after step 2,267, or the blind alarm stopping the run (`RouteBlindError`).
    The lowest values in the checks were Q 0.086, T 0.136 and the uncapped F 0.035.
1. **Non-finite values:** any loss, grad norm or `route_gate` that is not finite.

The other arms keep running while one is stopped; firstmate decides whether the stopped arm is resumed, dropped or fixed.

## Expected outputs

- Five training runs under `$VLM_RUNS_ROOT/2026-11-03-route-variants/<arm>/0.6b/s42/cosine/`, with checkpoints at 1k, 2.5k, 5k, 10k and 22,667 steps, all returned to Azure without optimizer state.
- Tier-A results per arm and checkpoint under `eval/<arm>-s42[-<step>]/` (COCO-1000 `coco1000.json` with `image_depth_router`, the per-layer inference keep; CAPEval at the final checkpoint), and the paired contrasts with SMA-58's X-dist, collected into `results/`.
- The ceiling probe `probe/x-dist-s42.json`, each arm's own probe `probe/<arm>-s42.json` and `probe/compare.json`, collected into `results/`.
- Trainer logs with `step_time_s`, `peak_memory_allocated_gib`, `grad_norm`, `route_gate`, `route_keep`, `route_keep_lXX` and `route_penalty_weight`.

## Evaluation plan

### Readouts

| Readout                                                                                                                                                                                             | How                                                               |
| --------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- | ----------------------------------------------------------------- |
| **Primary: COCO-1000 caption NLL** (caption tokens, EOS excluded), final checkpoint, minus SMA-58 X-dist's: Δ, paired 95% CI                                                                        | tier A; `eval_stats.py compare`                                   |
| **Primary: inference keep** k (mean over the 28 layers and all COCO-1000 image rows), the image KV it implies (k of X-dist's) and the image prefill (1 + k passes of 28 layers; X-dist 2, N-dist 1) | `coco1000.json` → `image_depth_router` (`paper_heldout_score.py`) |
| **Primary: ρ** (Spearman) between an arm's per-layer inference keep and X-dist's per-layer skip cost                                                                                                | `image_router_probe.py compare`                                   |
| **Primary: costly layers kept**: of the layers whose X-dist skip cost exceeds 0.01 nats, how many the arm keeps (keep above 0.5)                                                                    | `image_router_probe.py compare`                                   |
| The static ceiling S(k): the X-dist static curve's NLL cost at the arm's keep k, and Δ − S(k)                                                                                                       | `image_router_probe.py compare`                                   |
| Each arm's own per-layer skip cost and skip-all cost                                                                                                                                                | `image_router_probe.py probe`, 200 images                         |
| Milestone curves at 1k, 2.5k, 5k, 10k (diagnostic, no checkpoint selection)                                                                                                                         | tier A `--milestone`                                              |
| Shuffled and blank gaps, CAPEval C and P (three judge passes)                                                                                                                                       | tier A, final checkpoint; secondary                               |
| Grad norm, training keep, step time, peak memory, training GPU-h                                                                                                                                    | trainer log                                                       |

### Decision rule

Fixed before launch.
Noise yardstick, as in SMA-58: the E1.1 0.6B within-arm seed spread of the primary metric, 0.0059 nats for the distilled pair (owner-confirmed, SMA-23).
A difference counts when its paired image-level 95% CI (10,000 draws, seed 20261014, identical 1,000 keys and token counts) excludes zero and it exceeds twice that spread (0.012 nats); between one and two spreads it is unresolved.
All contrasts use the final checkpoint; every arm is one seed against single-seed comparators, so the intervals do not include training-seed variation.

An arm passes on quality when Δ ≤ +0.03 nats/token (SMA-58's tolerance for Arm R, the point estimate; its CI is reported) and on compute when k ≤ 0.5.
Among arms that pass both, the one with the lowest k is the recipe; two arms whose k differ by less than 0.05 are split by Δ.

| Outcome                                         | What it changes next                                                                                                                                                                                                                                                                                                                                                                                            |
| ----------------------------------------------- | --------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| An arm passes quality with k ≤ 0.5              | Adopt its rule as Arm R's recipe (image prefill at most 1.5 passes, image KV at most half of X-dist's); next, routed X-dist at 1.7B and an inference kernel that gathers the kept rows. If its Δ − S(k) does not count, X-dist's own cheapest-layer subset at that keep loses no more without training, so a fixed layer subset trained from the start, with no router, is the simpler recipe to scale instead. |
| The best arm passing quality has 0.5 < k ≤ 0.75 | Routing saves a quarter to half of the LM pass's image compute; the same Δ − S(k) test decides learned router against fixed subset, and whether that saving is worth the next step is a captain decision.                                                                                                                                                                                                       |
| Arms pass quality only with k > 0.75            | Image rows need most of the LM pass at this price (SMA-58's second row): drop routing and make X-dist cheaper by engineering.                                                                                                                                                                                                                                                                                   |
| No arm passes quality, and S(0.5) ≤ 0.03        | X-dist can skip half its layers at no more than the tolerance without training, so the routers misallocate; ρ and the costly layers kept show how. Next, a fixed layer subset chosen from the ceiling probe, trained from the start.                                                                                                                                                                            |
| No arm passes quality, and S(0.5) > 0.03        | X-dist's image rows need most of the LM pass; the full second pass is the price of the prior's gain. Park routing.                                                                                                                                                                                                                                                                                              |

The arm contrasts say which rule moved the allocation, read only where they count: F − Q (the floor), T − F (training on the inference forward), H − T (the key path) and P − Q (layer prices).
ρ, the costly layers kept, the own skip costs and the training curves explain an outcome; they do not change it.

## Results

Anneal meets the COCO point quality/compute gates (delta +0.02922, keep 0.48767); priced improves COCO NLL (delta -0.01659) while retaining 0.71550. The paired static comparison is complete.

| Arm              | COCO caption NLL | Contrast vs X-dist (paired 95% CI) | CAPEval C (%) | CAPEval P (%) |
| ---------------- | ---------------: | ---------------------------------- | ------------: | ------------: |
| `x-route-anneal` |          4.59482 | +0.02922 [+0.00945, +0.04937]      |       41.1894 |       43.6028 |
| `x-route-priced` |          4.54901 | -0.01659 [-0.02753, -0.00560]      |       43.8022 |       45.8510 |

All arms use the approved seed 42 and final step 22,667. COCO intervals use 10,000 paired image bootstrap draws (seed 20261014), identical 1,000 image keys and token counts, and EOS-excluded bf16/MATH scores. They exclude training-seed variation. CAPEval has three zero-error passes on 300 images / 14,965 checklist items per arm; its intervals resample images and judge passes. Milestones are diagnostic, with no checkpoint selection. [Full readouts and learning curves](results/analysis.json).

| Arm              | Mean keep | Quality point gate (delta \<= +0.03) | Compute gate (keep \<= 0.5) | Delta minus S(k), paired 95% CI |
| ---------------- | --------: | ------------------------------------ | --------------------------- | ------------------------------- |
| `x-route-anneal` |   0.48767 | pass                                 | pass                        | -1.63503 [-1.68902, -1.58033]   |
| `x-route-priced` |   0.71550 | pass                                 | fail                        | -0.14692 [-0.19793, -0.09520]   |

The quality gate is a point threshold; anneal's COCO interval extends above +0.03 and its CAPEval C/P is lower, so the readout is not a general quality-parity claim. The full static probe exports all 1,000 by 28 per-image scores, passes the original X-dist anchor, and feeds the exact PR96 CPU compare. Delta minus S(k) is paired over images at each arm's mean keep using the prescribed linear interpolation. [Comparison and intervals](results/probe/compare-pr96.json); [identity and reconstruction checks](results/probe/compare-pr96-validation.json). It compares to this measured static subset, not every possible fixed subset.

| Arm              | POPE LLR AUROC (all 9,000) | SugarCrepe accuracy (7,511) | ImageNet-100 top-1 (1,000) |
| ---------------- | -------------------------: | --------------------------: | -------------------------: |
| `x-route-anneal` |                    0.68043 |                     0.78591 |                    0.12600 |
| `x-route-priced` |                    0.62607 |                     0.78977 |                    0.21200 |

Both scorer/model-loss parity errors are 1.59e-7, below the unchanged absolute tolerances 0.07482 (anneal) and 0.06810 (priced). Full benchmark intervals, debiased scores and public parity values are in each arm's `likelihood/` results and `analysis.json`.

The new likelihood suites pass the original scorer/model-loss tolerance without padding. They are descriptive PR96 outputs; no paired contrast is claimed against scores from the legacy likelihood scorer. All other accepted scores, captions, judgments and probes are unchanged. The floor, straight-through and straight-through-key arms remain stopped; this closeout does not compare their nonexistent final checkpoints.

Every completed arm's five checkpoints are returned to Azure without optimizer state, with full SHA verification and readback-bound receipts. The per-arm raw `checkpoints.json` records are usable by `checkpoint_return.py fetch`. Original outputs and checkpoints remain preserved. [Component identities and checkpoint deliveries](setup/evidence/pr96-closeout-20261107/closeout.json). Training histories and the [W&B group](https://wandb.ai/leonardo666-tsinghua-university/small-vlm?groups=2026-11-03-route-variants) are recorded in the spec.

Technical closeout is complete for the authorized scope. Scientific acceptance and any follow-on launch remain with the captain.

## Log

- 2026-11-06: Deduplicated identical public input manifests in Git review storage only; each package now has SHA-bound references to one shared compressed copy. All original raw filenames/bytes/SHA256 and prior stored-file identities remain recorded, and restoration into a new local directory passed for every package. Frozen remote packages, submitted jobs, data identities and results are unchanged. See [storage evidence](setup/evidence/review-manifest-dedup-20261106.json) and [restoration instructions](setup/public-input-manifests/README.md).

- 2026-11-03: proposed by firstmate (svlm-route-next2) as SMA-61, after the value-gate check, on the captain's instruction to run several routing variants in parallel on seed as long as they have no bugs.
    Code on this branch: `soft_keys` and `penalty_layer_weights` for the image router (default off; the default path's ops are unchanged when they are off), the five campaign configs and launcher arms, and `devtools/image_router_probe.py` with its launcher.
    The GPU short-training check was skipped: the Tillicum MIG partition (56 of 56 slices) and the H200 partition (about 690 jobs pending) were fully queued, and the owner's instruction of 2026-11-03 was "如果 mig 排队很紧张, 很难用 gpu 进行短训练, 那么你检查一下, 没啥问题我们先交给 seed 去跑, 不用跑短训练测试了" (if the MIG queue is tight and GPU short training is hard to get, check the code, and if nothing is wrong hand it to seed without the short training test).
    A 0.6B routed run also needs about 31-37 GiB, more than one 18 GB MIG slice holds.
    Verification instead, at this branch's code: a review of every new and changed path, and CPU-only Slurm jobs on Tillicum (4 CPUs, no GPU).
    The last of them, job 414820, passed lint, re-exported the Hub template, and passed the full test suite: 1,702 passed and 11 skipped (the CUDA-only checks).
    The earlier jobs 414788 and 414796 caught a stale template and two test premises that did not hold (fixed).
    The new tests pin each change on a tiny model:
    with straight-through alone a fully skipped last layer's router gets exactly zero gradient, and with `soft_keys` it gets a nonzero one while skipped rows still take no update and inference is bitwise unchanged;
    `penalty_layer_weights` left empty, or set to all ones, gives the unweighted penalty bitwise, and a last layer priced 0 gets exactly zero penalty gradient;
    the five configs pass load-time validation and invalid stacks are refused;
    the probe's pass-through router reproduces the plain reader, and its skip, skip-all and static-curve sums match hand-set router biases.
    The first GPU run of every arm is seed's smoke.

- 2026-11-04 (runner seed): owner requested all approved arms in parallel without an additional GPU concurrency cap. Launched the prescribed four-step smoke jobs from the unchanged approved scientific commit `b40165213d4d29fd17d6196216a4e5ddcaff2192`, default throughput, seed 42, 4 H100 per job, 4 GPU x GA2 x 8000 tokens and the full 22,667-step schedule. SMA-61 X-dist is its prescribed smoke anchor, not an additional formal arm. The unsubmitted sequential a01 package was superseded before any native submission.

    - `x-dist`: native job `6fbc5e10d2081765`, submitted 2026-11-04T05:12:44.843047+00:00.
    - `x-route-anneal`: native job `0babd86ea52feed8`, submitted 2026-11-04T05:12:50.131872+00:00.
    - `x-route-floor`: native job `791863cea7226b86`, submitted 2026-11-04T05:12:55.268709+00:00.
    - `x-route-priced`: native job `a30f3a51eeddf4f2`, submitted 2026-11-04T05:12:59.870262+00:00.
    - `x-route-straight`: native job `30753c519f96a305`, submitted 2026-11-04T05:13:05.028770+00:00.
    - `x-route-straight-keys`: native job `855b235c724dc12e`, submitted 2026-11-04T05:13:10.173919+00:00.
    - [Frozen operational package](setup/merlin-a03-parallel/README.md), [submission receipts](setup/merlin-a03-parallel/evidence/submissions.json), and [deployment evidence](setup/merlin-a03-parallel/evidence/pr94-a03-deployment.json). Runtime/model inputs stage locally under a single bounded worker lock; the corpus uses the previously fully SHA-verified shared copy with strict consumer identity checks. No corpus is copied on GPU allocations.
    - Individual failures stop and are reported; independent arms may continue under the owner instruction. A failed shared comparator blocks its dependent comparisons. Local smoke passes alone do not authorize formal training: cross-job anchors and the prescribed score/probe checks remain required. No formal run or scientific result is claimed.

- 2026-11-04 (pre-submission operations): the first full checkout deployment exceeded the local transport deadline and left a partial PR94 checkout. It was preserved. A fresh sparse checkout at the same approved commit passed source, lock and clean-tree checks. Two operational paths in the unsubmitted a03 configs were corrected before submission; full old/new SHA evidence is retained in [path correction](setup/merlin-a03-parallel/evidence/pr94-config-path-correction.json), and [fresh validation](setup/merlin-a03-parallel/evidence/preflight-parallel-94-a03.json) passed all six configs. No scientific source, setting, input identity or seed changed; neither superseded a01 nor a02 was submitted.

### 2026-11-04: parallel smoke attempts stopped by the runner log reader

All 6 submitted smoke jobs reached their training phase after input and hardware validation, then exited with public `nonnumeric-training-record` receipts (wrapper exit 2). The full public files were copied with byte-count and SHA256 verification; [the summary](setup/evidence/smoke-observer-failure-20261104/summary.json) links their identities. No checkpoint-4 completion marker or trainer state is present, no full-precision step-1 values were captured, and no smoke evaluation/anchor is accepted. Formal submissions: **0**. These terminal jobs are excluded from further native polling; a platform allocation-release time is not inferred from the worker receipts.

| Arm                   | Native smoke job   | Worker terminal time (UTC)       |
| --------------------- | ------------------ | -------------------------------- |
| x-dist                | `6fbc5e10d2081765` | 2026-11-04T05:28:58.094259+00:00 |
| x-route-anneal        | `0babd86ea52feed8` | 2026-11-04T05:26:54.896670+00:00 |
| x-route-floor         | `791863cea7226b86` | 2026-11-04T05:28:47.181002+00:00 |
| x-route-priced        | `a30f3a51eeddf4f2` | 2026-11-04T05:28:38.371178+00:00 |
| x-route-straight      | `30753c519f96a305` | 2026-11-04T05:26:54.905487+00:00 |
| x-route-straight-keys | `855b235c724dc12e` | 2026-11-04T05:28:45.951471+00:00 |

The runner adapter is responsible for this technical failure. Its numeric-only parser rejected the pinned Transformers callbacks' four-significant-digit strings; the CPU fixtures missed that real callback representation. The [diagnosis](setup/evidence/smoke-observer-failure-20261104/numeric-log-format-diagnosis.json) binds the runtime source SHA and shows why converting the strings back to floats cannot establish the 1e-4 relative anchors. Historical baseline rounding examples are explicitly not measurements of these new arms. No model divergence, grad spike, router collapse, or anchor disagreement has been demonstrated.

The [review-only remedy](setup/public-metrics-proposal/README.md) includes an opt-in, rank-zero full-precision public export and a matching reader, with 12 passing CPU protocol fixtures and clean patch checks at all three approved commits. It is **not applied or deployed**. The hook would touch `devtools/train_campaign.py`, so under onboarding step 11 / AGENTS.md the runner requests approval of that code identity (or explicit approval of an observation-only adapter alternative) and fresh smoke attempts. All existing launch trees, configs, outputs, and checkpoints remain preserved; no core change, consumed-controller replay, new GPU retry, or formal submission was made.

### 2026-11-04: owner-approved full-precision observation recovery

[Firstmate's copy of the owner's approval](https://github.com/leo1oel/small-vlm/pull/94#issuecomment-6628407391) authorizes the exact proposed opt-in, rank-zero public-metric export and matching reader, and fresh prescribed smokes in parallel. Scientific base remains `b40165213d4d29fd17d6196216a4e5ddcaff2192`; the executable code identity is **`1e20ab67c581d1ef1b8d8abe9deef7ed971559e1`**, adding only `devtools/train_campaign.py`'s approved hook and `devtools/public_training_metrics.py` (patch SHA256 `d41a1999517cff14afb27285e761fd69e7c6c60d2d544985aab02b3aa52f8476`). The frozen launch checkout is `/mnt/bn/tiktok-mm-5/aiic/users/liushuai/small-vlm-launch-pr94-metrics-a01`; [code identity and source pins](setup/merlin-metrics-a01/evidence/code-identity.json) and [verified deployment](setup/merlin-metrics-a01/evidence/code-deployment.json).

The fresh [metrics-a01 operational package](setup/merlin-metrics-a01/README.md) retains every original arm, seed 42, default throughput profile, batch, horizon, scientific parameter and anchor tolerance. Runtime/model caches and the full-SHA-verified shared corpus keep their original identities. Console width/color are operational presentation settings, to prevent Rich wrapping fixed startup facts across lines. The approved hook and reader were tested against the actual pinned Transformers callback and Rich 14.1.0 output, alongside existing safety, integrity and one-shot fixtures: **46 CPU tests passed**, no real scheduler calls in those tests.

The owner explicitly replaces the experiment-wide completion barrier with per-arm release: submit a formal arm when its own completed smoke, anchor and evaluation gates pass. Text-KV still requires SEP's immutable step-1 row; routed arms still require the prescribed five-arm step-1 comparison and the X-dist step-1 comparator. These comparisons wait for the required public rows, not all other arms' completed evaluations. Failed arms are reported and held individually; there are no extra arms/seeds or automatic retries. The prior failures remain in the preceding Log and their original outputs are retained.

Fresh one-shot smoke submissions (all seed 42 / 4 H100; previous failed job IDs are retained in the earlier Log):

| Arm                   | Native job         | Submitted UTC                    |
| --------------------- | ------------------ | -------------------------------- |
| x-dist                | `0e965b4464ff2082` | 2026-11-04T14:38:15.182545+00:00 |
| x-route-anneal        | `67ae6e9b5fabe7eb` | 2026-11-04T14:38:20.439683+00:00 |
| x-route-floor         | `c96e88185e938ada` | 2026-11-04T14:38:25.671297+00:00 |
| x-route-priced        | `27e6dcf72fcc2761` | 2026-11-04T14:38:30.861336+00:00 |
| x-route-straight-keys | `047a5fdb8d0d579e` | 2026-11-04T14:38:35.913791+00:00 |
| x-route-straight      | `a09d5337d30df298` | 2026-11-04T14:38:41.460522+00:00 |

No formal run was submitted by this smoke launch. The [native submission receipts](setup/merlin-metrics-a01/evidence/submissions.json) bind each config, manifest and code SHA.

### 2026-11-04: checkpoint-4 completed; live observation gate failed

The fresh metrics-a01 smoke workers are all terminal with wrapper exit 2 after their training children exited 0. Each saved a complete step-4/world-4 checkpoint, but the runner captured **zero** public full-precision metric rows and failed its `public metric stream incomplete` assertion. The prescribed smoke scores/captions/probes did not start. Formal submissions: **0**. [Full public evidence and post-hoc audit](setup/evidence/smoke-metrics-a01/summary.json). Terminal jobs are excluded from further native polling; allocation-release time is not inferred.

| Arm                   | Native smoke       | Step-1 loss (checkpoint) |  Peak GiB | Worker terminal UTC              |
| --------------------- | ------------------ | -----------------------: | --------: | -------------------------------- |
| x-dist                | `0e965b4464ff2082` |           6.887552261353 | 32.597284 | 2026-11-04T14:56:32.384962+00:00 |
| x-route-anneal        | `67ae6e9b5fabe7eb` |           6.859247207642 | 34.474136 | 2026-11-04T14:54:09.803965+00:00 |
| x-route-floor         | `c96e88185e938ada` |           6.859247207642 | 34.474149 | 2026-11-04T14:54:09.699630+00:00 |
| x-route-priced        | `27e6dcf72fcc2761` |           6.859247207642 | 34.474136 | 2026-11-04T14:53:58.160203+00:00 |
| x-route-straight      | `a09d5337d30df298` |           6.859247207642 | 34.474149 | 2026-11-04T14:54:11.366002+00:00 |
| x-route-straight-keys | `047a5fdb8d0d579e` |           6.859247207642 | 34.474149 | 2026-11-04T14:54:03.246925+00:00 |

All checkpoint metrics are finite, all peak-memory checks are under 80 GiB, and the original startup/config/precision checks pass in the separately labelled post-hoc audit. X-dist exactly matches 6.887552261352539; all five routed losses equal 6.859247207641602 (relative span 0). All 28 keep fractions remain 1, gate is about 0.952574, and penalty weight is 0. These saved values do not establish a working live guard or completed smoke evaluation, so no smoke/formal gate is accepted.

This is a runner observation defect. The initial CPU tests exercised PrinterCallback and Rich startup formatting but missed ProgressCallback with merged stdout/stderr and LF-only framing. [The pinned-callback CPU reproduction](setup/evidence/smoke-metrics-a01/diagnosis/progress-framing-reproduction.json) emits four full-precision records but the reader accepts zero; `TQDM_DISABLE=1` before Python starts gives [4/4 exact records through the unchanged reader](setup/evidence/smoke-metrics-a01/diagnosis/progress-framing-display-fix.json). The actual private stream remains unread, so its prefix is not asserted as directly observed. No divergence, non-finite loss, anchor mismatch or router collapse is evidenced by these four-step checkpoints.

Following the owner's explicit failed-gate stop instruction, all affected arms are held. [Concrete recovery choice](setup/metric-framing-recovery/README.md): prefer accepting the SHA-bound post-hoc four-step audit and running only missing smoke evaluations/probes, then per-arm formal release with the display-only fix; otherwise authorize fresh smokes. The [prepared formal source package](setup/merlin-metrics-formal-a01/README.md) has zero configs/submissions and is protected by STOP. Its source checks passed before the smoke outcome, which did not grant permission to submit. The existing failed attempts, frozen code and checkpoint-4 outputs remain preserved; no hot edit, controller replay or new GPU retry occurred after these terminal outcomes.

### 2026-11-05 SGT: owner accepts the retained smoke audit; missing-only evaluations

[Owner decision via firstmate](https://github.com/leo1oel/small-vlm/pull/94#issuecomment-6635536429) accepts the labelled post-hoc checkpoint-4 audit and authorizes only the missing prescribed evaluations/probes, followed by independent per-arm formal release. The approved executable head remains `1e20ab67c581d1ef1b8d8abe9deef7ed971559e1`; the scientific base and all settings remain unchanged. The old failed receipts and held packages remain intact. No smoke optimizer steps are rerun.

The [fresh recovery package](setup/merlin-recovery-a01/README.md) sets `TQDM_DISABLE=1` before Python starts and preserves the approved hook/reader. Checkpoint weights, tokenizer/chat template and configuration stage once to actual worker-local disk with source-stream and local SHA checks; optimizer state and the corpus are not copied. 33 CPU integrity, gate and one-shot fixtures passed. Each evaluation uses 1 H100 / 16 CPUs; each eligible formal arm uses its unchanged 4-H100 recipe. Runtime/input manifests and the global staging lock retain their original identity.

| Arm                   | Native evaluation job | Submitted UTC                    |
| --------------------- | --------------------- | -------------------------------- |
| x-dist                | `775b415862eb1203`    | 2026-11-04T16:27:48.369538+00:00 |
| x-route-anneal        | `033ec5b0b5e17ef0`    | 2026-11-04T16:27:53.756072+00:00 |
| x-route-floor         | `740d24356c7d0c45`    | 2026-11-04T16:27:59.028520+00:00 |
| x-route-priced        | `a9186e518f607caa`    | 2026-11-04T16:28:04.391220+00:00 |
| x-route-straight-keys | `cf8d729d5b5c8073`    | 2026-11-04T16:28:09.755723+00:00 |
| x-route-straight      | `7f0db4ce057a15d8`    | 2026-11-04T16:28:15.019420+00:00 |

[Submission and source evidence](setup/merlin-recovery-a01/evidence/evaluation-submissions.json). All listed recovery-a01 jobs subsequently reached native terminal failure before any worker receipt or evaluation output; the resource correction is documented below. The original failed smoke job IDs remain in the preceding Log. Observation-only runner fixes may proceed under the owner’s direct instruction, with scientific settings and tolerances unchanged.

### 2026-11-05 SGT: correct the single-GPU evaluation resource ratio

All recovery-a01 evaluation jobs are native-terminal failed; no worker directory, model evaluation or formal training started. A read-only view of PR89's Merlin run information identifies exit `-80002`: the CPU/memory request exceeds the machine limit for the GPU count. The common request was 1 H100 / 16 CPU / 128000 MiB. This exact exit code was inspected for PR89 only; the other jobs used the same shape and have independently recorded native failure and absent worker receipts. [Diagnosis and terminal evidence](setup/merlin-recovery-a01/evidence/resource-failure-diagnosis.json). No private logs were opened.

The fresh [recovery-a02 package](setup/merlin-recovery-a02/README.md) uses the previously successful 1 H100 / 8 CPU / 128000 MiB evaluation shape. Nine mocked one-shot submission tests pass, including rejection of the failed CPU shape; deployed bytes and all 13 configs passed verification. The evaluation worker, approved scientific code and metrics hook/reader are byte-identical to recovery-a01. Formal resources remain 4 H100 / 32 CPU. Old jobs and frozen launch packages are retained and never replayed.

Replacement native jobs (one-shot submissions, seed/settings unchanged):

| Arm                   | Native evaluation/probe ID | Submitted UTC                    |
| --------------------- | -------------------------- | -------------------------------- |
| x-dist                | `710b1a3964b0964e`         | 2026-11-04T16:48:30.426554+00:00 |
| x-route-anneal        | `a18d82409676c3b0`         | 2026-11-04T16:48:42.006038+00:00 |
| x-route-floor         | `331c5b3ff2d0951a`         | 2026-11-04T16:48:54.826881+00:00 |
| x-route-priced        | `9ef7faa2a5f33dc0`         | 2026-11-04T16:49:07.155901+00:00 |
| x-route-straight-keys | `287e17d9177cf19d`         | 2026-11-04T16:49:18.850717+00:00 |
| x-route-straight      | `9dc52a87106cab43`         | 2026-11-04T16:49:30.539615+00:00 |

[Replacement receipts](setup/merlin-recovery-a02/evidence/evaluation-submissions.json). The first corrected allocation, SMA-59, produced its worker start receipt at 16:46:14 UTC, establishing that the corrected shape reaches the worker. Every formal release still requires its own completed prescribed evaluations and original anchor/probe gates.

### 2026-11-05 SGT: per-arm recovery gates passed; formal training released

<!-- seed-formal-release-pr94-count5 -->

The owner-approved labelled checkpoint-4 audit is accepted together with the completed missing-only evaluation receipts. The executable head remains `1e20ab67c581d1ef1b8d8abe9deef7ed971559e1`; original arms, seed 42, default throughput, 22,667-step horizon, 4 GPU x GA2 x 8,000-token batch, LR and tolerances are unchanged. `TQDM_DISABLE=1` and the approved hook/reader are enabled before the training child starts. The actual-worker synthetic callback/reader fixture must pass before any optimizer step; the original failed smoke receipts are preserved.

| Arm                   | Native formal job  | Submitted UTC                    | Gate / public evaluation evidence                                                                                                                                                 |
| --------------------- | ------------------ | -------------------------------- | --------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| x-route-anneal        | `9897d4785e043999` | 2026-11-04T17:16:18.528581+00:00 | [Release gate](setup/merlin-recovery-a02/gates/x-route-anneal-r02.json), [evaluation completion](setup/evidence/recovery-a02/x-route-anneal/worker/completion.json)               |
| x-route-floor         | `7ea0d50738d48936` | 2026-11-04T17:13:38.389781+00:00 | [Release gate](setup/merlin-recovery-a02/gates/x-route-floor-r02.json), [evaluation completion](setup/evidence/recovery-a02/x-route-floor/worker/completion.json)                 |
| x-route-priced        | `8fb3a65cf01e1625` | 2026-11-04T17:15:42.077473+00:00 | [Release gate](setup/merlin-recovery-a02/gates/x-route-priced-r02.json), [evaluation completion](setup/evidence/recovery-a02/x-route-priced/worker/completion.json)               |
| x-route-straight-keys | `913ce00d6032e68b` | 2026-11-04T17:14:24.323369+00:00 | [Release gate](setup/merlin-recovery-a02/gates/x-route-straight-keys-r02.json), [evaluation completion](setup/evidence/recovery-a02/x-route-straight-keys/worker/completion.json) |
| x-route-straight      | `799142d179d5bbe2` | 2026-11-04T17:14:01.574030+00:00 | [Release gate](setup/merlin-recovery-a02/gates/x-route-straight-r02.json), [evaluation completion](setup/evidence/recovery-a02/x-route-straight/worker/completion.json)           |

[Formal native/config receipts](setup/merlin-recovery-a02/evidence/formal-submissions.json). Each arm was submitted only after its own gate passed, without waiting for unrelated arms. Submission does not establish training progress or scientific acceptance. The worker preserves the finite/gradient/router guards and stops the affected arm on a violation; no extra arm, seed or smoke-training replay is included.

### 2026-11-05: formal training completion and prescribed gradient stops

<!-- seed-formal-outcome-20261105-pr94 -->

All 5 formal workers are terminal. Their executable head remains `1e20ab67c581d1ef1b8d8abe9deef7ed971559e1`; arms, seed 42, settings and thresholds were not changed. [Full public receipts, metric streams and independent audits](setup/evidence/formal-outcomes-20261105/summary.json) were transferred with complete byte and SHA256 checks. Private logs were not opened; terminal jobs were removed from native polling. Worker completion does not independently prove the platform allocation-release time.

| Arm                   | Native job         | Outcome / gate step                 | Worker terminal UTC              |
| --------------------- | ------------------ | ----------------------------------- | -------------------------------- |
| x-route-anneal        | `9897d4785e043999` | Completed 22,667                    | 2026-11-04T23:29:09.562258+00:00 |
| x-route-floor         | `7ea0d50738d48936` | Stopped at 5007 (router-grad-spike) | 2026-11-04T18:51:27.485759+00:00 |
| x-route-priced        | `8fb3a65cf01e1625` | Completed 22,667                    | 2026-11-04T23:38:57.602516+00:00 |
| x-route-straight      | `799142d179d5bbe2` | Stopped at 4839 (router-grad-spike) | 2026-11-04T18:48:46.064067+00:00 |
| x-route-straight-keys | `913ce00d6032e68b` | Stopped at 5573 (router-grad-spike) | 2026-11-04T19:02:54.160002+00:00 |

Each of the 2 completed arms has 22,667 sequential finite public metric rows, a passed training-verification receipt, final trainer-state SHA agreement, and verified checkpoint-completion markers at 1k, 2.5k, 5k, 10k and 22,667 (world 4). Final weights and all outputs are retained. These checks establish technical training completion, not the held-out result.

The three stops match the original post-step-680 thresholds:

| Arm                   | Gate step |     Grad norm | Steps with grad >10 in the last 500 | Trigger                 |
| --------------------- | --------: | ------------: | ----------------------------------: | ----------------------- |
| x-route-floor         |      5007 | 19.5209083557 |                                  31 | 31 > 30 high-grad steps |
| x-route-straight      |      4839 |   1900.765625 |                                   4 | single grad >1000       |
| x-route-straight-keys |      5573 | 13.7813196182 |                                  31 | 31 > 30 high-grad steps |

The independent audit recomputes each rolling window from the public stream plus the triggering value in its stop receipt. The stopping row is intentionally absent from the accepted metric stream; its previous row is not the gate step. Recorded stop reasons are gradient violations, with finite published losses; no timeout or keep-collapse stop is claimed. Keep these three arms held for firstmate’s decision. Other arms completed independently; no relaunch, threshold relaxation or added run was performed.

The canonical formal evaluation/probe directories contain no JSON results in the current inventory. Final evaluation and required checkpoint return remain outstanding. The experiment remains `running` for this unfinished work and is not marked results-ready or scientifically accepted.

### 2026-11-06: owner-authorized closeout and recovery

<!-- seed-closeout-launch-20261106-pr94 -->

The owner directly requested completion of all prescribed held-out evaluations, probes and checkpoint returns for the five completed arms across SMA-59/60/61. No extra seeds or arms are added. The executable code and the spec's scientific `commit` are unchanged. [Frozen native closeout adapter and source pins](setup/merlin-closeout-a01/README.md); [SHA-verified deployment](setup/merlin-closeout-a01/deployment.json); [one-shot native submissions](setup/merlin-closeout-a01/evidence/submissions.json).

The owner explicitly kept `x-route-floor`, `x-route-straight` and `x-route-straight-keys` held; none is relaunched. This resolves the previous recovery question without changing their failed receipts. The completed arms and the prescribed SMA-58 X-dist ceiling proceed independently.

Final Tier A is split into the original `scores` and `captions` parts; each milestone uses the original full COCO-1000/ReCap-256/centroid measurements and 256-pair geometry. Tier-A item parallelism uses the approved implementation with eight workers on one H100. All caption decoding remains greedy/MATH with a 2048-token cap. CPU return jobs verify every required 1k/2.5k/5k/10k/final checkpoint without optimizer, including full SHA readback from Azure. CPU judge configs remain unsubmitted until their own 300-caption gate passes, then run the original three independent judge passes.

| Part      | Arm            |  Step | Native job         |
| --------- | -------------- | ----: | ------------------ |
| scores    | x-route-anneal | 22667 | `eb0511fe6b0fb773` |
| scores    | x-route-priced | 22667 | `52973db88ee37059` |
| captions  | x-route-anneal | 22667 | `4a70d2bdb0cb42d0` |
| captions  | x-route-priced | 22667 | `f1f830704ff11643` |
| return    | x-route-anneal | 22667 | `9d629a07dacc507a` |
| return    | x-route-priced | 22667 | `ff13cb4419c086f6` |
| probe     | x-dist         | 22667 | `f63ecfab295df2b7` |
| probe     | x-route-anneal | 22667 | `65aea8204b4ff537` |
| probe     | x-route-priced | 22667 | `ecb6430e361d9569` |
| milestone | x-route-anneal |  1000 | `d7738fe780b12538` |
| milestone | x-route-anneal | 10000 | `15f34fabd178d4a0` |
| milestone | x-route-anneal |  2500 | `eaf47c20e25b9419` |
| milestone | x-route-anneal |  5000 | `e2be98f7174e3f70` |
| milestone | x-route-priced |  1000 | `1f3ef0da2c155fec` |
| milestone | x-route-priced | 10000 | `53136d8bf4ca17b8` |
| milestone | x-route-priced |  2500 | `5a805ecbfad59cfc` |
| milestone | x-route-priced |  5000 | `060cf7eb60905f1c` |

Checkpoints were inventoried read-only; their complete byte/SHA verification occurs on each actual worker before use. Runtime/model caches retain the existing lock, bounded readers, atomic publication and strict identity reuse. No GPU job copies the training corpus. Private logs remain unread; no old terminal job is polled or relaunched and no recurring monitor was installed. All results and original checkpoints remain retained pending captain confirmation.

### 2026-11-06: preserve completed scores and submit only missing tails

<!-- seed-score-tail-recovery-20261106 -->

The original final-score children exited 1 after completing COCO-1000 and ReCap-256. Public phase/timing receipts, input-manifest inspection and a CPU reproduction identify an input mapping defect: POPE and SugarCrepe are absent from the local model/eval cache, but are present in the SHA-verified shared corpus. The private exception text and private logs were not read. [Diagnosis and five-arm CPU audit](setup/score-prefix-audit-a01/README.md). The SHA-bound prefix gates accept only the completed COCO/ReCap outputs; the original failed completion receipts remain unchanged.

The fresh [missing-only package](setup/merlin-score-tail-a02/README.md) points likelihood to those same verified shared datasets and runs only the approved likelihood suite and geometry/centroid commands. Twelve CPU contract/sanitization fixtures per package and the shell check passed; the original launcher preamble, checkpoint, dataset identities, model code, sample counts, precision and eight-worker profile are unchanged. [Deployment](setup/merlin-score-tail-a02/deployment.json), [native submissions](setup/merlin-score-tail-a02/evidence/submissions.json), [launcher equivalence](setup/evidence/score-tail-recovery-20261106/launcher-equivalence.json). No completed score, smoke or training is repeated.

Every completed arm's 300-caption/2048-token gate passed before its three-pass CPU judge submission. Checkpoint-return jobs retain the originals and still require full Azure SHA readback. New native jobs:

| Part       | Arm            | Native job ID      |
| ---------- | -------------- | ------------------ |
| judge      | x-route-anneal | `f27bb6eb58e0504b` |
| judge      | x-route-priced | `3bc234a568513b01` |
| likelihood | x-route-anneal | `58d514f7714d132c` |
| geometry   | x-route-anneal | `b46623622a395038` |
| likelihood | x-route-priced | `3f0270100b90ec6a` |
| geometry   | x-route-priced | `a30710e36bddb45b` |

The anneal/priced milestone and own-arm 200-image probe gates passed. Floor, straight and straight-keys remain held as the owner instructed.

### 2026-11-06: complete official CAPEval inputs and recover CPU judging

<!-- seed-judge-input-recovery-20261106 -->

The original judge children exited 1 without writing any result files. Public manifest inspection found that the local image-only cache omitted the 45 official CAPEval Python modules and `gt_caption.jsonl`; the complete official input remains available at the pinned benchmark source. This is an operational diagnosis from public receipts and source/manifest checks; private exception text and logs were not read. [Original terminal evidence](setup/evidence/judge-input-recovery-20261106/).

The [fresh CPU-only package](setup/merlin-judge-input-a02/README.md) stages all 347 files / 125,181,180 bytes with full SHA verification and strict local-cache reuse. The 45 Python files also match official commit `4097b9c8f246609b426f14791caf9f74e7e44657`. It checks the official imports/GT before loading credentials in memory or making API requests. Only value-free public stage/error receipts were added. The scientific executable commit, completed captions, three judge passes, eight API workers, 300 images / 14,965 items, token limits, retries and zero-error acceptance remain unchanged. No GPU/caption rerun and no original-output mutation. Twelve CPU fixtures passed without real API, credential or scheduler calls. [Source verification](setup/merlin-judge-input-a02/judge-source-validation.json), [deployment](setup/merlin-judge-input-a02/deployment.json), [submissions](setup/merlin-judge-input-a02/evidence/submissions.json).

| Arm              | New CPU judge ID   | Original terminal ID |
| ---------------- | ------------------ | -------------------- |
| `x-route-anneal` | `b35e18e20a13a485` | `f27bb6eb58e0504b`   |
| `x-route-priced` | `28eace795c9f8977` | `3bc234a568513b01`   |

All completion, error-free verdict coverage and Azure readback gates remain required before closeout. The published primary results and outstanding scientific decisions are unchanged.

Historical review mirrors were losslessly XZ-compressed with full decompressed SHA checks to preserve the experiment storage cap; [storage map](setup/evidence/lossless-review-storage-20261106.json). Frozen remote files and running processes are unchanged.

### 2026-11-06: core evaluation blockers and independent closeout

<!-- seed-eval-core-blockers-20261106 -->

Both final likelihood workers exposed a `RuntimeError` at the approved `devtools/likelihood_suite.py:337 _validate` parity gate: `abs(model_loss - scorer_mean_nll) <= 0.02 + 0.01 * abs(model_loss)`. They failed before any accepted POPE item or final likelihood JSON. The public error receipts contain class/frames but do not export the two numeric loss values; those values and the underlying cause remain unknown. Private logs were not read. [Exact-code diagnosis](setup/evidence/eval-core-blockers-20261106/likelihood-parity-diagnosis.json).

Both affected workers are terminal after per-job STOP; all original outputs and the existing tolerance are preserved. No native allocation-release claim, blind retry, model/scorer patch or tolerance relaxation. [Public errors, terminal and STOP receipts](setup/evidence/eval-core-blockers-20261106/). A compatible core scorer/parity correction requires approval before these likelihood tasks can resume.

Both independent final geometry/centroid jobs passed. Milestone COCO/ReCap/geometry/centroid, final COCO/ReCap/captions and own-arm probes remain valid within their individual gates. The full 1000-image X-dist ceiling probe, three-pass CPU judging and full Azure returns continue. No stopped training arm is relaunched and no final routing acceptance is claimed.

### 2026-11-06: independent closeout results and checkpoint return verified

<!-- seed-independent-closeout-20261106 -->

Anneal/priced milestone and own/ceiling probes, geometry/centroid, captions, three-pass CAPEval and all ten checkpoint returns verified. Routed likelihood remains held at its failed parity gate; the three stopped arms stay held. The prior failed wrappers, stop receipts and core holds remain unchanged. No training/core-code change, new arm, extra seed, tolerance relaxation, or replay of completed scoring. [Full accepted component, transfer and delivery bindings](setup/evidence/independent-closeout-20261106/closeout.json).

### 2026-11-06: approved PR96 closeout jobs submitted

<!-- seed-eval-fixes-launched-20261106 -->

Submitted anneal/priced final likelihood and the full 1000-image X-dist STATIC_CURVE=1 probe at e435558; CPU compare follows the validated new per-image static output.

[Owner authorization](https://github.com/leo1oel/small-vlm/pull/94#issuecomment-6678340209) applies evaluation merge `e43555874fc57e25b12b074a8ce7b6cbd74dfad7` to exactly the listed missing measurements. The spec scientific `commit:` and every retained checkpoint, seed, setting and tolerance are unchanged. The old accepted components remain valid; original failure evidence is retained. [Fresh frozen adapter](setup/merlin-eval-fixes-a01/README.md), [code identity and approval](setup/evidence/eval-fixes-20261106/approval.json), [actual native submissions](setup/evidence/eval-fixes-20261106/submissions.json).

The first checkout exceeded its SSH transport deadline while Git continued writing files. It was reconciled by the final exact HEAD, clean worktree and complete bundle SHA; no checkout or scheduler submission was replayed. This was a preparation/observation issue, not an experiment failure. The original runtime/model/checkpoint staging helpers and full verification rules remain unchanged.

The ceiling rerun uses all 1000 images, `STATIC_CURVE=1`, the original sequential probe and four-hour science budget plus staging. Its reference NLL anchor and 1000 aligned per-image rows of 28 static values are mandatory before the unchanged CPU compare. The existing two 200-image own-arm probes are not repeated. Likelihood keeps the original parity tolerance and full counts (POPE 9000, SugarCrepe 7511, ImageNet-100 1000); old-vs-new scorer values will not be mixed into a new paired likelihood claim.

### 2026-11-07: PR96 closeout verified

<!-- seed-pr96-closeout-20261107 -->

All authorized closeout work for anneal/priced passed: final likelihood at PR96, the full 1000-image static ceiling, and exact CPU paired comparison. Previously accepted results, ten checkpoint returns and two W&B histories stand. Three stopped arms remain held. [Complete evidence and delivery audit](setup/evidence/pr96-closeout-20261107/closeout.json). Scientific training commits, original settings and accepted raw metrics remain unchanged. Repository review-storage deduplication is lossless and did not modify any remote deployment.
