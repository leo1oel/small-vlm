---
id: 2026-11-05-route-priced-keep
title: Priced soft router P with a stronger penalty, aiming at keep at most 0.5, at 0.6B
# proposed -> approved -> running -> results -> done, or abandoned (docs/experiment-workflow.md)
status: results
owner: firstmate (svlm-route-priced-next)
# The agent that launches it once approved. The runner:<name> label on the Linear issue wins over this field; empty means tillicum, the captain's own agent (docs/experiment-workflow.md#runners).
runner: seed
question: Does SMA-61's priced soft router P, with its penalty raised three to eight times, keep at most half of X-dist's LM-pass image rows at inference while staying within 0.03 nats/token of X-dist's COCO-1000 caption NLL and losing no CAPEval coverage or precision, at 0.6B?
pr: https://github.com/leo1oel/small-vlm/pull/95
# Linear issue (e.g. SMA-12) where the captain discusses and approves; `new --from-linear`, `new --create-linear` or `link` fills it.
linear: SMA-62
# Becomes exp/sma-12-2026-11-05-route-priced-keep when linked, so Linear's GitHub integration links the PR.
branch: exp/sma-62-2026-11-05-route-priced-keep
# Full SHA the jobs run, recorded at approval. Later commits may only touch experiments/.
commit: 419d042f66a2e0538ebfd07ad592edc47855dee6
config: exp-campaign-x-route-priced-<l009|l015|l024|l015-held> (the model file follows --size)
launcher: uv run --no-sync python devtools/campaign.py submit x-route-priced-<suffix> --size 0.6b --seed 42 --no-eval [--mode smoke|full], then devtools/eval_tier_a.sh per checkpoint and devtools/image_router_probe.slurm
# The cluster profile the jobs run on (docs/clusters/<name>.md); required once launched.
cluster: merlin
# Absolute path on the runner's cluster, normally $VLM_RUNS_ROOT/<id>.
output_root: $VLM_RUNS_ROOT/2026-11-05-route-priced-keep
gpu_budget: 4 jobs x 4 GPUs x about 6.3 h, about 102 GPU-h for training (one seed), plus the smoke (about 2 GPU-h), tier-A evaluation (about 8 GPU-h), own skip-cost probes (about 1 GPU-h) and 12 judge passes
# The Slurm jobs (or, off Slurm, launch ids) whose completion finishes the run; move superseded jobs to the Log.
jobs:
  - {"id": "f8a233b720e4afa9", "arm": "historical-resume-packaging-a02", "kind": "artifact-preparation", "state": "COMPLETED"}
  - {"id": "fdf26499289b0787", "arm": "sma62-model-mirror-a06", "kind": "artifact-delivery", "state": "COMPLETED"}
  - {"id": "edc6877dcac5269d", "arm": "shared-model-mirror-a03", "kind": "artifact-delivery", "state": "FAILED"}
  - {"id": "51945ae55f898c33", "arm": "sma62-model-mirror-a04", "kind": "artifact-delivery", "state": "FAILED"}
  - {"id": "14faa60721252a4f", "arm": "x-route-priced-l009", "kind": "posttrain-eval", "state": "COMPLETED"}
  - {"id": "dd9f1c3b698e7dce", "arm": "x-route-priced-l015", "kind": "posttrain-eval", "state": "COMPLETED"}
  - {"id": "5fa9f054d177b033", "arm": "x-route-priced-l015-held", "kind": "posttrain-eval", "state": "COMPLETED"}
  - {"id": "84170d9aad05ebc1", "arm": "x-route-priced-l024", "kind": "posttrain-eval", "state": "COMPLETED"}
  - {"id": "4a5fa35bf4fa9b7c", "arm": "x-route-priced-l009", "kind": "posttrain-eval", "state": "COMPLETED"}
  - {"id": "c5061acdd163ed67", "arm": "x-route-priced-l015", "kind": "posttrain-eval", "state": "COMPLETED"}
  - {"id": "9085650b3dc37be3", "arm": "x-route-priced-l015-held", "kind": "posttrain-eval", "state": "COMPLETED"}
  - {"id": "5c70262f05f5c4a5", "arm": "x-route-priced-l024", "kind": "posttrain-eval", "state": "COMPLETED"}
  - {"id": "ecb767b1b3d048f7", "arm": "x-route-priced-l009", "kind": "checkpoint-return", "state": "COMPLETED"}
  - {"id": "a381545f126a442d", "arm": "x-route-priced-l015", "kind": "checkpoint-return", "state": "COMPLETED"}
  - {"id": "253681d083ac5ccf", "arm": "x-route-priced-l015-held", "kind": "checkpoint-return", "state": "COMPLETED"}
  - {"id": "8280a93f25014ecd", "arm": "x-route-priced-l024", "kind": "checkpoint-return", "state": "COMPLETED"}
  - {"id": "3d2ff04563440de3", "arm": "x-route-priced-l009", "kind": "tier-a-judge", "state": "COMPLETED"}
  - {"id": "61e483980a32e151", "arm": "x-route-priced-l015", "kind": "tier-a-judge", "state": "COMPLETED"}
  - {"id": "d5bc18efa996d1cd", "arm": "x-route-priced-l024", "kind": "tier-a-judge", "state": "COMPLETED"}
  - {"id": "74572bd0fbd5b58f", "arm": "x-route-priced-l015-held", "kind": "tier-a-judge", "state": "COMPLETED"}
#  - {id: 123456, arm: baseline, kind: train}
result: "All four reach keep <= 0.5 but lose CAPEval C/P; no arm passes the registered primary conjunction."
# The TL;DR `sync` keeps at the top of the Linear issue, in plain words a researcher reads in 15 seconds: numbers with their interval, no job ids or internal arm names (docs/experiment-workflow.md#the-tldr).
# question defaults to the question above; fill answer and meaning with the results; needs_decision names the decision the captain must make (sync labels the issue needs-decision while it is set) and is emptied once decided.
# progress and eta extend the Status line while it runs (sync counts Slurm jobs itself); setup is the key configuration at a glance, one row per setting.
tldr:
  question: Can the priced router, which kept quality but still used 72% of the image rows, get down to half of them by charging more for compute, without losing caption quality?
  answer: "No arm passes all three final primary gates. Every arm keeps at most half of image rows, but all four lose CAPEval coverage and precision versus X-dist. Holding costly-layer prices passes NLL and keep yet loses 4.98 pp coverage and 8.55 pp precision."
  meaning: "Raising the price, including holding the costly-layer prices, does not preserve caption quality at keep <= 0.5 in this one-seed experiment. Negative delta-minus-static intervals only establish an advantage over the measured static subset."
  needs_decision: "Artifact delivery only: the fresh private HF quota is insufficient for the frozen full recovery-state allocation by 144.71 GB including its safety margin. Increase small-vlm storage capacity or explicitly defer the recovery-state mirror while retaining NAS originals. The compute gate remains parked; no scientific follow-up is requested."
  progress: "All accepted scientific results, Azure model returns and 65 historical HF model checkpoints stand. All 715 recovery archives retain full restoration and persistent SHA verification. Fresh HF quota now blocks their planned private transfer; no recovery upload was submitted. Originals are retained and the final HF restoration index remains pending."
  eta:
  setup:
    Arms: SMA-61's priced router at three, five and eight times its compute price, plus one arm at five times that raises the costly layers' prices only twice; compared with SMA-58's separate-tower model and SMA-61's anneal-only and priced routers, all on the same cluster
    Model: Qwen3-0.6B, fully trainable, ImageNet-distilled ARM-E Stage-1 prior as the tower
    Data: encoder-recap-clean-v1, the sample order of SMA-58 and SMA-61
    Steps x batch: 22,667 steps x 64k tokens (about 1.28M captions)
    LR schedule: 2e-5 for every group, 3% warmup, cosine to 0
    Router: soft gating, temperature annealed to 0.05 by step 3,000 then held; compute price 0.09-0.24 nats/token (SMA-61's 0.03) ramped in over 3-10% of training, with SMA-61's per-layer prices
    Precision: fp32 master weights, bf16 autocast
    Seeds: 42 (one run per arm)
    Compute: seed cluster (merlin), 4 H100 per run, about 102 GPU-h training plus about 11 GPU-h smoke and evaluation
# Checkpoints the runner uploads to Azure for later analysis (devtools/checkpoint_return.py): always the final one of every run, plus these steps; optimizer: true adds optimizer and resume state.
return_checkpoints: {steps: [1000, 2500, 5000, 10000], optimizer: false}
# W&B (project small-vlm, group = id; runs are named <id>/<arm>): `experiments.py wandb <id>` and `sync` fill runs with each arm's run URL; report is an optional W&B report URL.
wandb:
  runs:
    x-route-priced-l009-s42: https://wandb.ai/leonardo666-tsinghua-university/small-vlm/runs/p63l8rka
    x-route-priced-l015-held-s42: https://wandb.ai/leonardo666-tsinghua-university/small-vlm/runs/m4m5th5q
    x-route-priced-l015-s42: https://wandb.ai/leonardo666-tsinghua-university/small-vlm/runs/dl2a7ccg
    x-route-priced-l024-s42: https://wandb.ai/leonardo666-tsinghua-university/small-vlm/runs/qqqzcgwe
  report:
---

# Priced soft router P with a stronger penalty, aiming at keep at most 0.5, at 0.6B

Runs on the external cluster (runner `seed`, cluster `merlin`), as SMA-58 and SMA-61 do; the Linear issue carries `runner:seed`.
This follows SMA-61 ([SMA-61](https://linear.app/leonardo6/issue/SMA-61), <https://github.com/leo1oel/small-vlm/pull/94>, `experiments/2026-11-03-route-variants` on its branch), on the captain's approval of the recommendation after its results: continue from P with a stronger penalty so that keep falls to 0.5 or below while quality holds, and do not rerun the three guard-stopped arms (F, T, H).

The code on this branch is SMA-61's approved commit b40165213d4d29fd17d6196216a4e5ddcaff2192, plus SMA-61's approved metrics-export commit (1e20ab67, cherry-picked unchanged), plus four campaign configs, their launcher arms and their load-time validation tests.
No model, trainer or evaluation code changes: each arm is P's config with a different `penalty_weight` and, in one arm, different `penalty_layer_weights`.
Until <https://github.com/leo1oel/small-vlm/pull/94> merges, this PR's diff against `main` also shows SMA-61's code; the review is only of the last commit's configs, arms, tests and this spec.

**No arm has trained on a GPU at this branch's code.**
Tillicum's H200 and MIG queues were full when this was proposed (a 4-CPU debug job's earliest start was 2026-11-08, and a MIG debug slice could not be allocated), and the owner's standing instruction is to skip the GPU check in that case and say so.
The arms are P with two config numbers changed, so the first GPU run of each arm is seed's smoke, and the formal runs carry SMA-61's stop rules unchanged (Run).

## Question and hypothesis

SMA-61 trained five soft-router recipes for routed X-dist at full length on seed; two completed, and three stopped on their guard rules (F, T and H, which are not rerun).
Against SMA-58's X-dist (COCO-1000 caption NLL 4.56560), at the final checkpoint:

| SMA-61 arm                  | Inference keep | Δ NLL vs X-dist (paired 95% CI) | CAPEval C / P vs X-dist (pp, paired 95% CI) |    ρ | Costly layers kept |
| --------------------------- | -------------: | ------------------------------- | ------------------------------------------- | ---: | -----------------: |
| Q, anneal only (λ = 0.03)   |          0.488 | +0.029 [+0.009, +0.049]         | −3.7 [−6.3, −1.0] / −3.9 [−6.7, −1.0]       | 0.29 |            5 of 13 |
| P, priced layers (λ = 0.03) |          0.716 | −0.017 [−0.028, −0.006]         | −1.1 [−3.3, +1.1] / −1.6 [−4.0, +0.8]       | 0.55 |           12 of 13 |

Q meets the compute gate but loses caption quality on CAPEval; P keeps quality and 12 of the 13 layers that X-dist cannot skip cheaply, but its keep of 0.716 fails the keep ≤ 0.5 gate.
P's price list is `penalty_layer_weights` = min(1, 0.01 / skip_l), from the λ = 0 reference run's per-layer skip costs: layers 1-3, 11, 12 and 20-28 (the priced layers) cost 0.006-0.299 of the other 14 layers (the unpriced layers, weight 1).

This experiment asks whether a stronger penalty moves P along the compute axis to keep ≤ 0.5 before it gives up the quality that its prices bought.

### What SMA-61's training curves say about the price

The trainer logs each layer's training keep every step, and the penalty ramps linearly from 0 at step 680 to λ at step 2,267, so the ramp shows at what price each layer gives up its rows (SMA-61's committed metrics, `setup/evidence/formal-outcomes-20261105/<arm>/worker/train-<arm>-metrics.jsonl.xz` on its branch).
Call a layer's effective price e_l = λ · w_l, its penalty weight times the ramped λ; for Q every w_l is 1.

- **Each layer drops at a price of its own, and that price carries from Q to P.**
    In Q the training keep falls below 0.5 at e ≈ 0.004-0.008 for layers 20-27, about 0.009 for layer 28, 0.011 for layers 16 and 19, 0.013-0.017 for layers 13, 14, 15, 17 and 18, and 0.018-0.022 for layers 4, 7, 9, 10 and 12.
    P's unpriced layers 7, 9, 10 and 13-19 drop at about the same prices as Q's, and its priced layers never reach their drop price (the highest are layer 11 at 0.009 and layer 20 at 0.006; the deep layers 21-27 reach 0.0009-0.0026).
- **Seven layers are not dropped at 0.03 by either arm**: 1, 2, 3, 5, 6, 8 and 11 keep every training row to the end in both, and P also keeps layer 4; their drop price is above 0.03 and unmeasured.
- **The decisions settle by step 5,000.**
    Inference keep at the milestones moves from 0.472 to 0.488 (Q) and from 0.737 to 0.716 (P) between step 5,000 and the end, while the temperature is held at 0.05.
- **Inference keeps more than training.**
    A layer that training drops still keeps some COCO-1000 rows at inference: Q's training keep is 0.27 against an inference keep of 0.49 (layers 18-24 train at 0.01-0.02 and keep 0.40-0.65 at inference); P's gap is smaller, 0.66 against 0.72.

P keeps 20.0 of its 28 layers' rows at inference: its 14 priced layers whole (14.0), the robust unpriced layers 4, 5, 6 and 8 whole (4.0), and 2.0 spread over layers 7, 9, 10 and 13-19.
Keep ≤ 0.5 is 14.0 layers, so a stronger penalty must remove about six layers' worth: the 2.0 in the dropping unpriced layers, and then either the four robust unpriced layers or some priced ones.

### Hypothesis and expected keep per arm

Raising λ by a factor k multiplies every e_l by k.
The unpriced layers then sit at 3-8 times the price at which Q and P dropped them, so their residual 2.0 should shrink toward Q's levels or below, and the robust layers 4, 5, 6 and 8 should start to drop at some k (unknown, so each estimate below gives the range from "they hold" to "they drop").
Among the priced layers, layer 20 (w 0.208) crosses its drop price already at k ≈ 1.2, the deep layers 21-27 (w 0.029-0.085) between k ≈ 1.6 (layer 24) and k ≈ 9 (layer 26), layer 12 (w 0.082) at about k ≈ 8, and layers 1-3 and 28 not below k ≈ 15; layer 11 (w 0.299) has a drop price above 0.03 that was never reached, so it holds at least to k ≈ 3.
A priced layer that drops returns toward Q's per-layer state, and Q's dropped deep layers are what separates Q's quality from P's, so the arms with the most deep-layer drops carry the most quality risk.

| Arm |                       λ | Priced layers' e_l | Expected inference keep | Why this value                                                                                                                                                                                                                                   |
| --- | ----------------------: | ------------------ | ----------------------: | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------ |
| P3  |                    0.09 | 3 × P's            |               0.47-0.61 | The smallest step expected to cross 0.5 if the robust layers drop; priced layers 1-3, 11, 12, 26 and 28 stay below their drop price, 21 and 27 sit at its low edge and 22-25 at it, so the deep costly layers should mostly hold.                |
| P5  |                    0.15 | 5 × P's            |               0.39-0.53 | The middle of the range; the deep layers 21-25 and 27 pass their drop price, the cost P was meant to avoid, while 1-3, 12 and 28 hold and layer 11 is untested at its 0.045.                                                                     |
| P8  |                    0.24 | 8 × P's            |               0.33-0.48 | The low end: below 0.5 even if the robust layers hold, at the price of most deep layers and part of layer 12; it bounds how much quality a keep near 0.35 costs.                                                                                 |
| P5h | 0.15 on unpriced layers | 2 × P's            |               0.48-0.55 | The unpriced layers at P5's price, the priced layers at 0.4 of P's weights (twice P's price instead of five times); layer 20 drops and the deep layers hold, so it tests whether a keep at 0.5 is reachable without giving up the costly layers. |

The four arms span an expected keep of about 0.35-0.55.
These ranges extrapolate one run per arm beyond the prices SMA-61 measured, which is why the sweep runs several values in parallel instead of picking one.

Expected: P3 and P5h end near keep 0.5 with P's quality, P5 crosses 0.5 with a quality cost between P's and Q's, and P8 loses quality like Q or worse.

## Design

### Settings shared by every arm

Everything is SMA-61's arm P ([its spec](https://github.com/leo1oel/small-vlm/blob/exp/sma-61-2026-11-03-route-variants/experiments/2026-11-03-route-variants/README.md#settings-shared-by-every-arm)), which is SMA-58's Arm R on the E1.1 0.6B recipe:

| Setting                | Value                                                                                                                                                                                                    |
| ---------------------- | -------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| Language model         | Qwen3-0.6B, pretrained, fully trainable, DDP                                                                                                                                                             |
| Steps and tokens       | 22,667 optimizer steps, 64k tokens per step (4 GPUs x GA 2 x 8,000 tokens), about 1.28M image-caption samples                                                                                            |
| Optimizer and schedule | AdamW (0.9, 0.999), weight decay 0, grad clip 1.0, LR 2e-5 for every group including the router, 3% warmup (680 steps), cosine to 0                                                                      |
| Precision              | fp32 master weights, bf16 autocast; default throughput profile (not `--throughput fast`), `compile_decoder_layers` off                                                                                   |
| Data and order         | encoder-recap-clean-v1, seed 42 (`stream_seed_offset` 0), the sample order of every SMA-58 and SMA-61 arm                                                                                                |
| Vision input           | SigLIP2 NaFlex preprocessing, 16-px patches, at most 256 patches per image                                                                                                                               |
| Visual prior           | the ImageNet-distilled ARM-E Stage-1 `campaign-siglip2-naflex-imagenet-10ep-arm-e-attn-copy/checkpoint-12520`, run as the separate tower sharing the LM's FFN, as in X-dist                              |
| Router                 | a linear sigmoid router per LM-pass layer on each image row's RMS-normalized residual, init bias 3 (gate 0.95), penalty 0 until 3% (step 680), ramped to full at 10% (step 2,267); `blind_alarm_logs` 20 |
| Soft gating            | `gating: soft`; temperature 1 until step 680, log-linear to 0.05 at step 3,000 (`anneal_start` 0.03, `anneal_end` 0.132351), held at 0.05 to the end; inference keeps a row when its gate exceeds 0.5    |
| Prompt contract        | plain caption template, EOS terminal, no read token                                                                                                                                                      |
| Checkpoints            | milestones at 1k, 2.5k, 5k, 10k and 22,667 steps, all returned to Azure without optimizer state                                                                                                          |
| Environment            | cluster `merlin` (runner seed), the `small-vlm-t214` lock (torch 2.14.1, transformers 5.19.0), 4 H100 80 GB per run on one node                                                                          |

### Arms

| Arm | What differs from P                                                                                                                                                                                                                | Launcher arm / config                                                |
| --- | ---------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- | -------------------------------------------------------------------- |
| P3  | `penalty_weight` 0.09                                                                                                                                                                                                              | `x-route-priced-l009` / `exp-campaign-x-route-priced-l009`           |
| P5  | `penalty_weight` 0.15                                                                                                                                                                                                              | `x-route-priced-l015` / `exp-campaign-x-route-priced-l015`           |
| P8  | `penalty_weight` 0.24                                                                                                                                                                                                              | `x-route-priced-l024` / `exp-campaign-x-route-priced-l024`           |
| P5h | `penalty_weight` 0.15 and P's priced-layer weights times 0.4 (layers 1-3, 11, 12, 20-28: 0.0072, 0.0048, 0.0024, 0.1196, 0.0328, 0.0832, 0.0168, 0.028, 0.0248, 0.034, 0.0272, 0.0116, 0.0172, 0.0072); the unpriced layers stay 1 | `x-route-priced-l015-held` / `exp-campaign-x-route-priced-l015-held` |

One seed (42) per arm, four training runs in parallel; everything not in the table is held fixed, and the composed configs differ from P's only in those keys and `trainer.run_name` (Log).

Left out:

- **An arm that targets keep directly** (a keep-fraction constraint or a dual variable on λ): the router has no such option, and the brief allows one only if the code already supports it.
- **New price lists** (for example from X-dist's own skip costs, which disagree with the λ = 0 reference at layers 5, 9, 11, 12 and 20): a new price is a new mechanism to read, and this experiment changes only P's strength.
- **The guard-stopped SMA-61 arms (F, T, H)**, other routers, extra seeds and new controls: not requested; the comparators are reused.

### Comparators and the anchor

| Comparator | Role                                                                      | Source                                                                                           |
| ---------- | ------------------------------------------------------------------------- | ------------------------------------------------------------------------------------------------ |
| X-dist     | the reference for every contrast and the ceiling probe's checkpoint       | SMA-58 `x-dist-s42`, step 22,667 (`experiments/2026-10-24-route-selfdistill/results/x-dist-s42`) |
| P          | the recipe each arm strengthens; the P_k − P contrasts                    | SMA-61 `x-route-priced-s42` (results on SMA-61's branch)                                         |
| Q          | the uniform-price router at keep 0.49, for the quality cost of a low keep | SMA-61 `x-route-anneal-s42`                                                                      |

The fairness rule ([experiment-workflow.md](../../docs/experiment-workflow.md#results-and-figures)) allows these comparisons on the same cluster and hardware, or through a matched anchor run:

- **Same cluster and hardware.** Every arm runs on merlin on 4 H100 80 GB, as X-dist, Q and P did, under the same lock and launcher profile.
- **Same code on the compared path.** The branch is P's approved commit plus SMA-61's approved metrics-export change and the new configs and arms; nothing on the training, model or evaluation path differs from P's run.
- **Anchors, at no training cost.**
    1. Each arm's step-1 loss in its smoke must equal P's step-1 loss, 6.859247207641602 (SMA-61 `train-x-route-priced-step1.json`, itself equal to X-dist's), to within 1e-4 relative: the penalty is 0 until step 680, so the step-1 forward is P's in every arm.
    1. Every arm's smoke logs `route_penalty_weight` 0, `route_keep` 1 at all 28 layers and `route_gate` about 0.9526, and its composed config shows its `penalty_weight` and 28 `penalty_layer_weights`.
    1. The X-dist ceiling probe is SMA-61's full 1,000-image static probe from its PR #96 closeout (`results/probe/x-dist-static-pr96.json.gz`, written with `--static-curve` by the probe now on `main` from <https://github.com/leo1oel/small-vlm/pull/96>, with `static_per_image` for all 1,000 by 28 scores, and passing the original X-dist anchor that `results/probe/x-dist-s42.json.gz` set at SMA-58's tier-A NLL 4.565601192 against 4.565601193); it is reused, not rerun.
        If an anchor fails, the runner stops, records the values in the Log and asks firstmate.

### Cost

From SMA-61's measured costs on merlin: P trained in 24.4 GPU-h (25.4 allocated) at 0.967 s per step, Q in 24.1 (24.7 allocated); the price changes no compute, since every image row is processed in training.

| Item                                                         | GPU-h (estimate) | Basis                                        |
| ------------------------------------------------------------ | ---------------: | -------------------------------------------- |
| Smoke on merlin: four arms for 4 steps, four COCO-20 scores  |          about 2 | SMA-61's smoke of six jobs, about 3          |
| Training, four arms                                          |        about 102 | 25.4 allocated per arm, P's measured cost    |
| Tier A: final and four milestones per arm                    |          about 8 | SMA-61's estimate of about 10 for five arms  |
| Own skip-cost probes (200 images per arm's final checkpoint) |          about 1 | SMA-61's arm probes                          |
| Total                                                        |        about 113 | plus 12 CPU/API judge passes (three per arm) |

On four 4-GPU nodes in parallel, each arm trains in about 6.1-6.3 hours.

## Run

Environment: cluster profile `merlin` ([docs/clusters/merlin.md](../../docs/clusters/merlin.md)), the verified runtime bundle built from `uv.lock` (torch 2.14.1, transformers 5.19.0), 4 H100 80 GB per run on one node; launch from a checkout at `commit` ([onboarding-external-agent.md](../../docs/onboarding-external-agent.md)).
The inputs are SMA-61's (the 0.6B Stage-1 checkpoint as the tower, encoder-recap-clean-v1, COCO-1000, CAPEval) and SMA-61's committed ceiling probe; nothing new to fetch.
Merlin has no `sbatch`: submit each command through the native scheduler with the same arguments, as for SMA-61, and record the native ids in `jobs:`.

### Smoke (before the formal runs; the first GPU run of every arm)

```bash
SMOKE=$VLM_RUNS_ROOT/2026-11-05-route-priced-keep-smoke; export VLM_EXPERIMENT=2026-11-05-route-priced-keep-smoke
ARMS="x-route-priced-l009 x-route-priced-l015 x-route-priced-l024 x-route-priced-l015-held"
for ARM in $ARMS; do
  VLM_ARM=$ARM-smoke uv run --no-sync python devtools/campaign.py submit $ARM --size 0.6b --seed 42 --mode smoke --root $SMOKE
done
# pass: every job exits 0 with finite losses and grad norms and peak memory under 80 GB;
#   each step-1 loss equals P's 6.859247207641602 to 1e-4 relative (anchor 1);
#   each logs route_keep_l01..l28 = 1, route_gate about 0.9526 and route_penalty_weight = 0 (anchor 2),
#   and its composed config shows its penalty_weight and 28 penalty_layer_weights.
for ARM in $ARMS; do
  CHECKPOINT=$SMOKE/$ARM/0.6b/s42/cosine-smoke/checkpoint-4 EVAL_DIR=$VLM_COCO1000 OUTPUT=$SMOKE/eval/$ARM.json \
    LIMIT=20 ALLOW_UNVERIFIED_OVERLAP=1 devtools/submit.sh eval devtools/paper_heldout_eval.slurm
done
# pass: all exit 0, and each file has image_depth_router.keep_fraction_per_layer (28 values, all 1 at step 4).
```

If any smoke check fails, the runner stops, records it in the Log and on the PR, and launches no formal run.

### Formal runs

```bash
ROOT=$VLM_RUNS_ROOT/2026-11-05-route-priced-keep; export VLM_LOG_DIR=$ROOT/logs VLM_EXPERIMENT=2026-11-05-route-priced-keep
ARMS="x-route-priced-l009 x-route-priced-l015 x-route-priced-l024 x-route-priced-l015-held"
for ARM in $ARMS; do
  RUN=$ARM-s42; OUT=$ROOT/$ARM/0.6b/s42/cosine
  TRAIN=$(VLM_ARM=$RUN uv run --no-sync python devtools/campaign.py submit $ARM --size 0.6b --seed 42 --no-eval --sbatch=--parsable)
  devtools/eval_tier_a.sh $OUT/checkpoint-22667 $ROOT/eval/$RUN --name 2026-11-05-route-priced-keep-$RUN --after $TRAIN
  for STEP in 1000 2500 5000 10000; do devtools/eval_tier_a.sh $OUT/checkpoint-$STEP $ROOT/eval/$RUN-$STEP --milestone --after $TRAIN; done
  CHECKPOINT=$OUT/checkpoint-22667 EVAL_DIR=$VLM_COCO1000 OUTPUT=$ROOT/probe/$RUN.json LIMIT=200 \
    devtools/submit.sh eval --dependency=afterok:$TRAIN devtools/image_router_probe.slurm
done
# Once tier A is done (CPU only): paired contrasts against X-dist and P, and the allocation readouts
# against SMA-61's static ceiling probe (reused, not rerun), which also gives the paired Δ − S(k) interval.
SMA58=experiments/2026-10-24-route-selfdistill/results
SMA61=<checkout of SMA-61's branch>/experiments/2026-11-03-route-variants/results
for ARM in $ARMS; do
  uv run --no-sync python devtools/eval_stats.py compare $SMA58/x-dist-s42 $ROOT/eval/$ARM-s42 --output $ROOT/eval/$ARM-s42-vs-x-dist.json
  uv run --no-sync python devtools/eval_stats.py compare $SMA61/x-route-priced-s42 $ROOT/eval/$ARM-s42 --output $ROOT/eval/$ARM-s42-vs-p.json
done
uv run --no-sync python devtools/image_router_probe.py compare --ceiling $SMA61/probe/x-dist-static-pr96.json.gz \
  --reference $SMA58/x-dist-s42/coco1000.json.gz \
  --arm P=$SMA61/x-route-priced-s42/coco1000.json.gz --arm Q=$SMA61/x-route-anneal-s42/coco1000.json.gz \
  --arm P3=$ROOT/eval/x-route-priced-l009-s42/coco1000.json --arm P5=$ROOT/eval/x-route-priced-l015-s42/coco1000.json \
  --arm P8=$ROOT/eval/x-route-priced-l024-s42/coco1000.json --arm P5h=$ROOT/eval/x-route-priced-l015-held-s42/coco1000.json \
  --output $ROOT/probe/compare.json
```

CAPEval runs inside tier A on the final checkpoint with three judge passes per arm, as in SMA-61, and the CAPEval contrasts against X-dist use SMA-61's paired two-level image/pass bootstrap.

### Stop and report rules for the formal runs (SMA-61's, unchanged)

The runner reads each arm's trainer log at about step 3,500 and again at about step 5,000, which covers the end of the penalty ramp (2,267), the end of the anneal (3,000) and 2,000 steps of the hold.
It stops an arm, records the values in the Log, reports on the PR and waits for firstmate when any of these holds:

1. **Grad-norm spikes:** any step after 680 with grad norm above 1,000, or more than 30 steps above 10 in any 500-step window.
1. **Keep collapse:** the 50-step mean training keep (`route_keep`) below 0.03 after step 2,267, or the blind alarm stopping the run (`RouteBlindError`).
1. **Non-finite values:** any loss, grad norm or `route_gate` that is not finite.

The other arms keep running while one is stopped; firstmate decides whether the stopped arm is resumed, dropped or fixed.
For scale, P's and Q's runs never came near these: a largest grad norm after step 680 of 21.9 (Q) and 21.7 (P), at most one step above 10 in any 500-step window, and the lowest 50-step training keep 0.27 (Q) and 0.66 (P).
A higher λ is expected to lower the training keep, but layers 1-3, whose effective price stays below 0.005 in every arm, hold it above 3 / 28 ≈ 0.11 unless they collapse too.

## Expected outputs

- Four training runs under `$VLM_RUNS_ROOT/2026-11-05-route-priced-keep/<arm>/0.6b/s42/cosine/`, with checkpoints at 1k, 2.5k, 5k, 10k and 22,667 steps, all returned to Azure without optimizer state.
- Tier-A results per arm and checkpoint under `eval/<arm>-s42[-<step>]/` (COCO-1000 `coco1000.json` with `image_depth_router`, the per-layer inference keep; CAPEval at the final checkpoint), and the paired contrasts with X-dist and P, collected into `results/`.
- Each arm's own probe `probe/<arm>-s42.json` and `probe/compare.json`, collected into `results/`.
- Trainer logs with `step_time_s`, `peak_memory_allocated_gib`, `grad_norm`, `route_gate`, `route_keep`, `route_keep_lXX` and `route_penalty_weight`.

## Evaluation plan

### Readouts

| Readout                                                                                                                                                                                                                                                                    | How                                                                                                  |
| -------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- | ---------------------------------------------------------------------------------------------------- |
| **Primary: COCO-1000 caption NLL** (caption tokens, EOS excluded), final checkpoint, minus SMA-58 X-dist's 4.56560: Δ, paired 95% CI                                                                                                                                       | tier A; `eval_stats.py compare`                                                                      |
| **Primary: inference keep** k (mean over the 28 layers and all COCO-1000 image rows), the image KV it implies (k of X-dist's) and the image prefill (1 + k passes of 28 layers; X-dist 2), so the saving against X-dist is 1 − k of the second pass's image KV and compute | `coco1000.json` → `image_depth_router`                                                               |
| **Primary: CAPEval C and P** against X-dist, paired 95% CI (three judge passes)                                                                                                                                                                                            | tier A, final checkpoint                                                                             |
| **Primary: ρ** (Spearman) between an arm's per-layer inference keep and X-dist's per-layer skip cost                                                                                                                                                                       | `image_router_probe.py compare`                                                                      |
| **Primary: costly layers kept**: of the 13 layers whose X-dist skip cost exceeds 0.01 nats, how many the arm keeps (keep above 0.5)                                                                                                                                        | `image_router_probe.py compare`                                                                      |
| Δ against P (what the stronger price costs), with its paired CI                                                                                                                                                                                                            | `eval_stats.py compare` against P                                                                    |
| The static ceiling S(k) at the arm's keep, and Δ − S(k) with its paired image-level 95% CI (see below)                                                                                                                                                                     | `image_router_probe.py compare`: `static_ceiling_at_keep`, `nll_minus_reference_minus_static_paired` |
| Per-layer inference keep and training keep, and their gap                                                                                                                                                                                                                  | `coco1000.json`, trainer log                                                                         |
| Each arm's own per-layer skip cost and skip-all cost                                                                                                                                                                                                                       | `image_router_probe.py probe`, 200 images                                                            |
| Milestone curves at 1k, 2.5k, 5k, 10k (diagnostic, no checkpoint selection)                                                                                                                                                                                                | tier A `--milestone`                                                                                 |
| Shuffled and blank gaps                                                                                                                                                                                                                                                    | tier A, final checkpoint; secondary                                                                  |
| Grad norm, step time, peak memory, training GPU-h                                                                                                                                                                                                                          | trainer log                                                                                          |

The learned-versus-static comparison asks whether a learned router beats X-dist's own cheapest-layer subset at the same keep.
It uses the per-image static-curve scores that the probe on `main` exports since <https://github.com/leo1oel/small-vlm/pull/96>: `compare` pairs each image's static excess at the arm's mean keep (interpolated linearly, as S(k) is) with X-dist's NLL, so `nll_minus_reference_minus_static_paired` is the arm's NLL minus X-dist's with its cheapest layers skipped at that keep, with a paired image bootstrap.
Δ − S(k) counts under the same rule as the COCO contrasts below, and it compares the arm with this measured static subset, not with every possible fixed subset.

### Decision rule

Fixed before launch.
Noise yardstick, as in SMA-58 and SMA-61: the E1.1 0.6B within-arm seed spread of the primary metric, 0.0059 nats for the distilled pair (owner-confirmed, SMA-23).
A COCO difference counts when its paired image-level 95% CI (10,000 draws, seed 20261014, identical 1,000 keys and token counts) excludes zero and it exceeds twice that spread (0.012 nats); between one and two spreads it is unresolved.
A CAPEval C or P difference counts as a loss when its paired 95% CI lies entirely below zero.
All contrasts use the final checkpoint; every arm is one seed against single-seed comparators, so the intervals do not include training-seed variation.

An arm **passes** when all three hold:

1. **Quality:** Δ ≤ +0.03 nats/token against X-dist (SMA-58's tolerance, the point estimate; its CI is reported).
1. **Compute:** inference keep k ≤ 0.5.
1. **No counting CAPEval loss:** neither CAPEval C nor CAPEval P is a counting loss against X-dist.

Among arms that pass, the one with the lowest k is the recipe; two arms whose k differ by less than 0.05 are split by Δ.

| Outcome                                                                                                         | What it changes next                                                                                                                                                                                                                                                                                                                    |
| --------------------------------------------------------------------------------------------------------------- | --------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| An arm passes                                                                                                   | P's price list at that strength is Arm R's recipe at 0.6B (image prefill at most 1.5 passes, image KV at most half of X-dist's); whether to scale it (routed X-dist at 1.7B, a kernel that gathers kept rows) is a captain decision, and whether a fixed layer subset would do as well is read from the paired Δ − S(k) interval above. |
| Arms reach k ≤ 0.5 only by failing quality or CAPEval, and an arm with 0.5 < k ≤ 0.6 passes quality and CAPEval | The keep-quality frontier of this router crosses the gate between those arms; the result reports that frontier, and whether 0.5 is the right gate or a recipe between the two strengths is worth a run is a captain decision.                                                                                                           |
| No arm reaches k ≤ 0.5                                                                                          | The router's keep responds less to price than SMA-61's ramp suggests (the robust layers and the priced layers hold); report the per-layer keeps, and stop raising the price of this recipe.                                                                                                                                             |
| Every arm with k ≤ 0.5 fails quality or CAPEval and no arm passes quality below k = 0.6                         | P's quality depends on keeping layers that a keep of 0.5 cannot afford at 0.6B; the next step is a different allocation (for example prices from X-dist's own skip costs) or parking the compute gate, a captain decision.                                                                                                              |

The contrasts say what the price did, read only where they count: P3, P5 and P8 against P (the cost of a stronger price) and P5h against P5 (holding the costly layers' prices).
ρ, the costly layers kept, the per-layer keeps, the own skip costs and the training curves explain an outcome; they do not change it.

## Results

Final primary readout, 2026-11-08: **none of the four arms passes the pre-registered conjunction**. All keep at most half of X-dist's image rows, but all four lose CAPEval coverage and precision against X-dist with paired 95% intervals wholly below zero. P3/P5/P8 also exceed the +0.03 caption-NLL tolerance. P5h passes NLL and keep but fails both CAPEval criteria. No recipe is selected.

All prescribed training and evaluations are audited: four final Tier-A records, sixteen milestone records, twelve CAPEval passes, four own probes and nine quality contrasts. All twenty required checkpoints and four W&B runs were returned. No native job remains active. The public artifact archive has been returned and reopened with full SHA verification; scientific acceptance remains a captain decision.

| Arm | COCO caption NLL |   Keep | Delta NLL vs X-dist (95% CI)  | CAPEval C delta (pp, 95% CI)   | CAPEval P delta (pp, 95% CI)   | All gates |
| --- | ---------------: | -----: | ----------------------------- | ------------------------------ | ------------------------------ | --------- |
| P3  |         4.613721 | 0.4637 | +0.04812 [+0.03001, +0.06629] | -6.18777 [-8.57112, -3.82537]  | -5.04113 [-7.94804, -2.19570]  | fail      |
| P5  |         4.643417 | 0.4088 | +0.07782 [+0.05665, +0.09901] | -7.72024 [-10.19571, -5.35807] | -4.01673 [-6.89532, -1.02960]  | fail      |
| P8  |         4.667712 | 0.3900 | +0.10211 [+0.07923, +0.12477] | -9.19702 [-11.83407, -6.56699] | -8.60479 [-11.72966, -5.47243] | fail      |
| P5h |         4.560292 | 0.4786 | -0.00531 [-0.02422, +0.01307] | -4.97606 [-7.61730, -2.32725]  | -8.55069 [-11.56064, -5.56723] | fail      |

The original rule maps this outcome to a captain decision on a different allocation or parking the compute gate. This report does not authorize another arm, seed or sweep. Each arm has one training seed; paired intervals resample images and judge passes and exclude training-seed variation.

All four delta-minus-measured-S(k) intervals remain below zero. This shows an advantage over the measured static subset at matched keep, not over every possible fixed subset, and does not rescue the failed CAPEval criteria. [Router/static comparison](results/compare-primary/router-compare.json).

[Full-precision primary audit and decision](results/compare-primary/validation.json), [paired comparisons](results/compare-primary/), [judge collection and public receipts](setup/evidence/final-primary-20261108/), and per-arm Tier-A and all three judge-pass files under `results/`. The earlier pre-judge partial analysis remains under `results/compare-prejudge/` for provenance.

### Milestones and diagnostics

The intermediate checkpoints are diagnostic only; all primary decisions use step 22,667. Each milestone row reports caption-token NLL / inference keep.

| Arm |            1,000 |            2,500 |            5,000 |           10,000 |           22,667 |
| --- | ---------------: | ---------------: | ---------------: | ---------------: | ---------------: |
| P3  | 4.48088 / 0.9513 | 4.44247 / 0.4703 | 4.50138 / 0.4182 | 4.55317 / 0.4360 | 4.61372 / 0.4637 |
| P5  | 4.46400 / 0.8080 | 4.43624 / 0.3996 | 4.54670 / 0.3284 | 4.55171 / 0.3780 | 4.64342 / 0.4088 |
| P8  | 4.42034 / 0.6503 | 4.45123 / 0.3630 | 4.56744 / 0.3217 | 4.56404 / 0.3583 | 4.66771 / 0.3900 |
| P5h | 4.40419 / 0.8046 | 4.39593 / 0.4604 | 4.44247 / 0.4606 | 4.49123 / 0.4689 | 4.56029 / 0.4786 |

| Arm | Image KV fraction | Image prefill passes | Keep/skip rho | Costly layers kept / 13 | Last-50 training keep | Training GPU-h |
| --- | ----------------: | -------------------: | ------------: | ----------------------: | --------------------: | -------------: |
| P3  |            0.4637 |               1.4637 |        0.7565 |                      10 |                0.2714 |          25.91 |
| P5  |            0.4088 |               1.4088 |        0.7328 |                       9 |                0.1778 |          26.43 |
| P8  |            0.3900 |               1.3900 |        0.7414 |                       9 |                0.1581 |          26.39 |
| P5h |            0.4786 |               1.4786 |        0.7356 |                      11 |                0.3881 |          25.73 |

Training GPU-hours are four times trainer runtime, excluding worker staging; allocation-time estimates, step-time summaries, peak memory, full-stream guard checks, per-layer training/inference keeps, own skip-all and per-layer costs, shuffled/blank gaps, and all full-precision curves are in [the closeout record](results/final-closeout.json). The [training audit](results/training/validation.json) binds every one of the 22,667 logged steps to raw and compressed SHA receipts. The four full public streams exceed the repository result-file caps and are included in the separately returned artifact archive, rather than in Git. These compute ratios describe image rows; no gathered-row kernel speedup is claimed.

## Log

- 2026-11-05: proposed by firstmate (svlm-route-priced-next) as SMA-62, on the captain's approval of the recommendation after SMA-61 ("好的, 按你推荐的来, 用正常的 claude 账号": follow up from P with a stronger penalty so keep falls to 0.5 or below while quality holds; F, T and H are not rerun).
    The arm values come from SMA-61's committed per-step training metrics and milestone COCO-1000 keeps for P and Q (Question and hypothesis).
    Code on this branch: SMA-61's approved commit b4016521 and its approved metrics-export commit 1e20ab67 (cherry-picked), plus four configs, four launcher arms in `devtools/campaign.py` and the four configs added to `tests/test_route_selfdistill.py::test_arm_configs_pass_load_time_validation`.
- 2026-11-05: verification before the PR, on the Tillicum login node without torch.
    Hydra composes all four configs; each differs from `exp-campaign-x-route-priced` only in `model.image_depth_router.penalty_weight` (and, for P5h, `penalty_layer_weights`) and `trainer.run_name`, with 28 layer weights each.
    `campaign.py submit <arm> --size 0.6b --seed 42 --no-eval --dry-run` resolves each new arm to `train_campaign.slurm` on a 4-GPU slice.
    The GPU smoke and the pytest load-time validation were not run: Tillicum's H200 queue gave a 4-CPU debug job an earliest start of 2026-11-08 and a MIG debug slice could not be allocated, and torch and pytest may not run on the login node; per the owner's instruction for a full queue, seed's smoke is the first GPU run of every arm.
- 2026-11-06: merged `main` into this branch to clear the conflicts with <https://github.com/leo1oel/small-vlm/pull/96> and <https://github.com/leo1oel/small-vlm/pull/98>, taking `main`'s `devtools/image_router_probe.py` and `tests/test_image_router_probe.py` over SMA-61's copies; configs, launcher arms and the experiment design are unchanged.
    The readout now reads Δ − S(k) with its paired interval from SMA-61's 1,000-image static ceiling probe `x-dist-static-pr96.json.gz`, which the probe on `main` makes possible.

### 2026-11-07: runner seed starts the approved SMA-62 smokes

The owner approval is [firstmate comment 6692692084](https://github.com/leo1oel/small-vlm/pull/95#issuecomment-6692692084), mirrored by [6692744554](https://github.com/leo1oel/small-vlm/pull/95#issuecomment-6692744554). Fresh comments, reviews, review comments and the approved head were checked before submission. The PR was already merged; merging did not complete this experiment. Scientific code remains `419d042f66a2e0538ebfd07ad592edc47855dee6`.

The first GPU runs of the four arms are their four-step smokes, submitted once each in parallel, with seed 42, 4 H100, 32 CPUs, the original 64k-token batch and 22,667-step horizon, and default throughput. Formal submissions: **0**. The public full-precision hook already in the approved head runs with `TQDM_DISABLE=1`; the original step-1 anchor, finite/gradient/memory checks, all-28 keep checks and COCO20 gates are enforced. All four smoke completions and evaluation gates are required before any formal run.

| Arm                        | Native smoke job   | Submitted (UTC)                  |
| -------------------------- | ------------------ | -------------------------------- |
| `x-route-priced-l009`      | `6ce4990324c63402` | 2026-11-06T19:29:53.294376+00:00 |
| `x-route-priced-l015`      | `ecd5e3297066cef7` | 2026-11-06T19:29:53.142689+00:00 |
| `x-route-priced-l024`      | `4a15d4e235182b57` | 2026-11-06T19:29:53.066235+00:00 |
| `x-route-priced-l015-held` | `0e16ab18b364e612` | 2026-11-06T19:29:53.288886+00:00 |

[Frozen operational package](setup/merlin-a01/README.md), [submission receipts](setup/merlin-a01/evidence/smoke-submissions.json), [deployment receipt](setup/merlin-a01/evidence/deployment.json), [CPU fixtures](setup/merlin-a01/validation.json), and [composed configs](setup/merlin-a01/evidence/composed.json). Nineteen CPU integrity/guard/submission fixtures and all eight smoke/full config compositions passed before submission; scheduler calls were mocked in those fixtures. Every submitted config pins the deployed sources, approved launch sources, runtime and inputs.

The original fully SHA-verified shared corpus is reused under its manifest and strict file-identity protocol; no GPU allocation copies the corpus. Runtime, models, evaluation inputs and smoke checkpoint copies use the existing worker-local lock, bounded copying and complete SHA verification. The retained X-dist, P, Q and 1,000-image static-probe inputs have identical image keys and token counts ([comparison readiness](setup/merlin-a01/evidence/comparator-readiness.json)); none is rerun.

Observation/deployment recovery only: broad NAS directory listing was replaced by exact-path checks. A 90-second local-bundle fetch timeout had already imported the approved objects; the later 180-second full checkout also timed out. Both the full checkout and its sparse replacement timed out while materializing files and were preserved. The runner then transferred a locally materialized sparse snapshot at the same approved head, containing every runtime-code directory plus this spec: 804 files, eight bounded IO workers, full SHA verification, and a refreshed Git index and clean-tree check before atomic publication. No scientific code, setting, arm, seed or native submission was changed or replayed.

SMA-61's three stopped arms remain stopped. After all smoke gates pass, the four formal runs retain SMA-61's non-finite, post-warmup gradient and router-collapse rules. Final and milestone Tier A, own router probes, paired comparisons, 12 CAPEval judge passes and 20 optimizer-free checkpoint returns remain outstanding; technical completion will not be reported as scientific acceptance.

### 2026-11-07: all four smoke gates pass; formal runs submitted in parallel

The four prescribed four-step smoke jobs completed with exit 0, finite losses and gradient norms, world size 4, the original 22,667-step horizon and default throughput. All four step-1 losses match the P reference `6.859247207641602` within the prescribed relative tolerance `1e-4`; maximum observed relative error is 0. Peak allocated memory is at most 34.474136 GiB. All 28 per-layer keeps are 1, gate is about 0.952574, penalty is 0, and the checkpoint configs retain each approved penalty and price vector. Every COCO20 evaluation passed its exact checkpoint, single-pass, MATH, three-condition and all-28-keep checks.

The [all-four release gate](setup/merlin-a01/evidence/all-four-smokes-gate.json) binds the full public evidence by SHA256; [smoke receipts](setup/merlin-a01/evidence/smokes-passed/) preserve the original complete public files. No smoke was rerun. Every formal config pins that gate's exact SHA256. All four formal jobs were submitted exactly once after the gate passed, from scientific code `419d042f66a2e0538ebfd07ad592edc47855dee6`, with unchanged settings and seed 42.

| Arm                        | Passed native smoke | Native formal job  | Submitted (UTC)                  |
| -------------------------- | ------------------- | ------------------ | -------------------------------- |
| `x-route-priced-l009`      | `6ce4990324c63402`  | `35abe040bba4c1a3` | 2026-11-06T20:15:40.905023+00:00 |
| `x-route-priced-l015`      | `ecd5e3297066cef7`  | `4d1bb085bb5612f4` | 2026-11-06T20:15:41.331959+00:00 |
| `x-route-priced-l024`      | `4a15d4e235182b57`  | `a6621173c8b854ce` | 2026-11-06T20:15:40.978763+00:00 |
| `x-route-priced-l015-held` | `0e16ab18b364e612`  | `e37996106f02e85e` | 2026-11-06T20:15:41.483712+00:00 |

[Formal submission receipts](setup/merlin-a01/evidence/formal-submissions.json) and [fresh config deployment](setup/merlin-a01/evidence/formal-config-deployment.json). The training budget remains 22,667 steps, four H100 per arm, GA2 x 8,000 tokens/rank, LR 2e-5, fp32 master weights and bf16 autocast, with `TQDM_DISABLE=1` and the approved full-precision hook/reader. Worker timeout covers bounded preparation plus up to 12 hours of training. Runtime/models/evaluation inputs are cached locally; no GPU job copies the verified shared corpus.

SMA-61's unchanged non-finite, post-step-680 gradient and post-step-2,267 keep-collapse guards remain active, with public snapshots at steps 3,500 and 5,000. A stopped arm is reported and held for firstmate while the others continue. The three stopped SMA-61 arms remain stopped. Final and milestone Tier A, each arm's router probe, the paired comparisons using the retained per-image static ceiling, 12 CAPEval judge passes and 20 optimizer-free checkpoint returns remain outstanding. Scientific acceptance awaits the completed results and captain confirmation.

- 2026-11-08: verified all four formal training completions at the unchanged approved code `419d042f66a2e0538ebfd07ad592edc47855dee6`. Each has 22,667 metric rows, exit 0, step-3,500/5,000 guard passes, and the five required checkpoints (1k/2.5k/5k/10k/final). Original training ids: P3 `35abe040bba4c1a3`, P5 `4d1bb085bb5612f4`, P8 `a6621173c8b854ce`, P5h `e37996106f02e85e`; all completed on 2026-11-07 and were removed from native polling. [Full public receipts](setup/evidence/closeout-started-20261108/formal-outcomes/summary.json). Training keep is not inference keep or scientific acceptance.
- 2026-11-08: submitted eight independent one-H100 closeout jobs (one final tier-A plus own 200-image router probe and one four-checkpoint milestone job per arm), plus four CPU-only jobs returning all 20 required checkpoints without optimizer state. Native ids are in `jobs:`; [evaluation receipts](setup/evidence/closeout-started-20261108/posttrain-submissions.json), [return receipts](setup/evidence/closeout-started-20261108/return-a02-submissions.json). Both finite packages validate source/manifest identities, completed training and full checkpoint SHA; they retain bounded worker-local staging and strict reuse. Their 22 evaluation and seven return CPU fixture checks passed. No training or retained X-dist static probe is rerun. Three CAPEval passes per final arm and the paired comparisons remain pending; original outputs are preserved.

### 2026-11-08: final evaluations, probes and returns passed; CAPEval released

All four final GPU evaluation/probe jobs passed with the prescribed per-item counts, exact checkpoints and MATH path. P3/P5 milestone jobs passed all four checkpoints. The public receipts were transferred with full SHA verification and the original validation predicates were independently rerun. All four return jobs passed: 20 checkpoints, 180 files, no optimizer; source-cache manifests and Azure readback match on full SHA and bytes. Completed native IDs remain in the earlier Log and [observation](setup/evidence/posttrain-judges-20261108/observation/summary.json); they are no longer queried natively.

The four final CAPEval CPU jobs were submitted once at 09:15-09:17 UTC and worker-confirmed judging by 09:31 UTC. Each uses three passes on the original 300 greedy captions; no GPU inference is repeated.

| Arm                        | CPU judge job      |
| -------------------------- | ------------------ |
| `x-route-priced-l009`      | `3d2ff04563440de3` |
| `x-route-priced-l015`      | `61e483980a32e151` |
| `x-route-priced-l024`      | `d5bc18efa996d1cd` |
| `x-route-priced-l015-held` | `74572bd0fbd5b58f` |

[Submission receipts](setup/evidence/posttrain-judges-20261108/final-judge-a03-submissions.json), [frozen judge package](setup/merlin-a03-final-judge/), and [partial paired comparisons](results/compare-prejudge/validation.json). Scientific code, metric definitions, arms and seed remain unchanged. The X-dist static probe is reused, not rerun.

Observation-only corrections: the local collector initially required 1,000 geometry pairs at milestones, while the approved milestone protocol requires 256. It stopped without changing remote outputs; the corrected collector only filled missing local files. The return audit initially looked for full SHA in source identity manifests; it now joins the original staged-checkpoint full-SHA receipts. Both original failed local audit records are preserved; all accepted evaluation/return artifacts independently pass the corrected audit. No training, inference or checkpoint upload was replayed.

All four offline training runs have now been uploaded once and grouped/named according to the runbook. W&B API readback verified the approved commit and final `train/global_step=22667` for every run; links are in the frontmatter. [Sync and readback receipts](setup/evidence/posttrain-judges-20261108/wandb/wandb-a04-public/completion.json). The system W&B installation had a protobuf import failure; an isolated CPU sync environment uses the pinned W&B/protobuf versions. An initial identity preflight stopped before authentication/upload because the native trainer display name is `<arm>-0p6b-s42-cosine`; the corrected check binds that exact name and native job ID before the standard post-upload annotation. No training, model runtime or metrics were changed, and no secret or private log is included.

### 2026-11-08: all twelve judge passes audited; final primary gate fails for all arms

All four CPU judge jobs completed with exit 0 at 09:54-09:56 UTC: P3 `3d2ff04563440de3`, P5 `61e483980a32e151`, P8 `d5bc18efa996d1cd`, P5h `74572bd0fbd5b58f`. They are terminal and removed from native polling. The read-only collector transferred 76 public files with complete byte/SHA verification. Independent CPU validation confirmed every pass has exactly the same 300 image IDs, zero failures, finite metrics, the original caption-file identity and the original three passes. CAPEval means and intervals were recomputed from verdict counts and matched the worker summary.

The approved `eval_stats.py` at `419d042f` produced all nine requested contrasts with 10,000 paired bootstrap draws and seed 20261014. COCO contrasts exactly reproduce the accepted pre-judge analysis; the final CAPEval contrasts complete the fixed primary rule. Every arm fails because coverage and precision lose against X-dist. P5h's COCO/compute pass is insufficient. `tldr.needs_decision` records the registered captain decision; no new experiment or retry was launched.

Scientific code, arms, seed, scores, judge items/passes and tolerances are unchanged. P8/P5h's existing milestone jobs remain in `jobs:` and will be technically closed out; this is not a claim of complete milestone evaluation or scientific acceptance. [Audit](results/compare-primary/validation.json) and [public receipt binding](setup/evidence/final-primary-20261108/collection/collection.json).

- 2026-11-08 10:15 UTC: P8 milestone job `5c70262f05f5c4a5` completed at 10:14:29 UTC and was removed from native polling. All four checkpoint evaluations were transferred (32 public files) with full SHA and independently rerun through the original validation predicates: 1,000 COCO images, 256 ReCap images and geometry pairs per checkpoint. [Audit and receipt](setup/evidence/final-primary-20261108/milestone-p8/). Only P5h milestone job `9085650b3dc37be3` remains active, most recently running the step-5,000 evaluation; final-primary failure does not cancel this required technical closeout.

### 2026-11-08: prescribed evaluations and final analysis complete

P5h milestone job `9085650b3dc37be3` completed at 10:23:01 UTC. All four checkpoints passed the original count/path/geometry validators and independent CPU revalidation; 32 public files were collected with complete SHA verification. All sixteen closeout jobs now have passed terminal receipts and are removed from native polling; their completed ids remain in `jobs:` for provenance, as required by the spec validator. [P5h audit](setup/evidence/final-primary-20261108/milestone-p5h/).

The final closeout record binds all twenty evaluation checkpoints, twelve judge passes, nine paired contrasts, four own probes and all twenty accepted Azure checkpoint returns. The four complete public training streams were additionally collected and independently checked for finite metrics and the unchanged SMA-61 guard rules over all 22,667 steps. Scientific code, seeds, arms, settings and decision thresholds are unchanged. Scientific acceptance is pending; the primary outcome is failure of all four arms. The additional public archive and newly authorized private HF mirror have separate delivery receipts and are not implied by this results-ready state.

### 2026-11-08: public artifact archive returned

The complete public results/evidence snapshot at status commit `0b54ea917a607a470b859095276b23f7ea5a399b`, including all four full 22,667-step public training streams, was returned to Azure as `yiming/small-vlm/runs/seed/2026-11-05-route-priced-keep/artifact-returns/closeout-a05/experiment-records.tar.gz` with its `MANIFEST.json`. Both blobs passed full remote byte/SHA readback; reopening the downloaded archive verified all **863 members / 46,845,444 uncompressed bytes**. The archive is 38,963,440 bytes. [Return receipt](setup/evidence/artifact-return-20261108/return-validation.json) and [per-member manifest](setup/evidence/artifact-return-20261108/MANIFEST.json). All original checkpoint/NAS outputs remain intact. The newly authorized private HF mirror is a separate ongoing delivery, not implied by this Azure completion.

### 2026-11-08 — Private HF mirror: reconciled failure and missing-only CPU recovery

The additional private HF delivery worker a03 (`edc6877dcac5269d`, trial `304354349`) terminated at **15:46:04 UTC** in the SDK LFS preupload path. Its public wrapper recorded `RuntimeError` without the nested cause, so the underlying cause remains unknown. This is an artifact transport failure; accepted scientific results and Azure returns stand. [Terminal receipt](setup/evidence/hf-model-recovery-a04-20261108/prior-completion.json).

Read-only reconciliation at 15:52 UTC found exactly **49/65 checkpoint batches / 525 payload files / 169,616,895,212 bytes** already committed and fully read back. The repository HEAD is `48fff89de20f42ade629cff330102feafe670e13`. The first missing checkpoint (`x-route-priced-l009`, step 5,000) was not committed; all **16 remaining SMA-62 batches / 160 payload files / 61,397,566,567 bytes** are absent. The prior accepted fixed-revision full-byte/SHA receipts are retained. [Reconciliation](setup/evidence/hf-model-recovery-a04-20261108/reconciliation.json) · [accepted receipts](setup/evidence/hf-model-recovery-a04-20261108/prior-progress.json).

Fresh CPU-only recovery a04 was submitted once at **16:06:14 UTC**: native job **`51945ae55f898c33`**, trial **`304357672`**, 0 GPU / 8 CPU / 64,000 MiB, 24-hour bound. Initial native state is queued; no worker start was observed in that receipt. It verifies the prior terminal SHA, immutable accepted receipts and live private repository tree, then stages/uploads only the sixteen missing batches. No a03 controller was replayed and no accepted checkpoint is recopied or reuploaded. A deployment command returned nonzero before its final receipt; complete file/SHA reconciliation and a read-only submission validation passed with no control directory, so deployment was not replayed. [Submission](setup/evidence/hf-model-recovery-a04-20261108/submission.json) · [initial native observation](setup/evidence/hf-model-recovery-a04-20261108/initial-observation.json) · [deployed identity](setup/evidence/hf-model-recovery-a04-20261108/preparation.json).

The new operational adapter uses the pinned 1.30.0 SDK LFS protocol with eight globally bounded actual PUT streams across two file threads, independent descriptors, at most three same-interval transport attempts, ordered ETags, precommit full SHA/identity checks and the unchanged whole fixed-revision remote byte/SHA readback. Public error cause chains contain only types, HTTP statuses and function positions. **44 CPU model/integrity/submission/readback integration tests** passed, plus the unchanged transport's **23 actual-SDK localhost HTTP fixtures**; these tests made no real HF write, credential read or native submission. [Integration validation](setup/evidence/hf-model-recovery-a04-20261108/model-integration-validation.json) · [transport validation summary](setup/evidence/hf-model-recovery-a04-20261108/bounded-lfs-validation-summary.json).

Only dedicated private small-vlm repositories are targets; small-vlm files are not uploaded to a FreeMorph repository. All original NAS/Azure outputs and prior partials remain preserved. The global NAS read bound stays eight, and recovery-state packaging waits for all 65 model checkpoints to pass acceptance. Scientific commit `419d042f66a2e0538ebfd07ad592edc47855dee6`, arms, seed 42, checkpoints, settings, scores and decision rules remain unchanged. Scientific acceptance still awaits the captain's decision above.

### 2026-11-08 — HF a04 terminal: observed zero-padded multipart labels

The additional mirror a04 (`51945ae55f898c33`) terminated at **16:12:47 UTC** before any object PUT or Git commit. Its public nested cause is `IntegrityFailure` in the adapter's numeric part-key check; accepted bytes and maximum active PUTs are both zero. All **49/65 accepted checkpoint batches** and the private repository HEAD `48fff89de20f42ade629cff330102feafe670e13` remain. This failure does not change any scientific result or accepted Azure return; the older a03 underlying cause remains unknown. [Terminal receipt](setup/evidence/hf-a04-padded-keys-20261108/completion.json).

A bounded metadata-only request to the approved target returned **239 keys `00001` through `00239`**, chunk size 16,000,000 bytes, for the 3,810,743,108-byte model object. Their numeric sequence, exact coverage, unique HTTPS endpoints and signed part numbers 1–239 pass. The pinned SDK sorts keys numerically; the adapter had incorrectly required their unpadded string spelling. No signed URL, credential, response body or source weight bytes were recorded. [Sanitized response structure](setup/evidence/hf-a04-padded-keys-20261108/lfs-layout.json).

The fresh, unlaunched operational correction normalizes numeric keys and still rejects duplicate numeric aliases, gaps, wrong signed numbers, wrong lengths/hashes and changed cache identity. **26 actual-SDK localhost CPU fixtures pass**, including padded-label upload, duplicate-alias rejection and padded-gap rejection, with at most 8 actual PUTs. Frozen a04 files and partials are preserved; no automatic retry was made. Missing-only recovery will use a fresh control after final reconciliation and serialized input preparation. [Fixture validation](setup/evidence/hf-a04-padded-keys-20261108/fixture-validation.json). The frozen HF delivery scope remains the original 65 models and 715 recovery files; new SMA-65/66 model returns go separately to Azure without optimizer.

- 2026-11-09 (Merlin; 2026-11-08 17:13 UTC): missing-only HF CPU recovery a06 submitted exactly once as `fdf26499289b0787` (0 GPU / 8 CPU; initial native queued, trial `304358892`). The unused deployed a05 is preserved, never submitted. Full scope remains the original 65 model checkpoints and 715 recovery files in dedicated private small-vlm repositories; no FreeMorph repository is a target. A fresh metadata reconciliation preserved all 49 accepted checkpoints and found the remaining 16 / 61,397,566,567 bytes absent. The numeric multipart-label correction passed 27 transport tests; 54 CPU integration fixtures include the measured four-reader shared pool, full local SHA, atomic cache publication, partial rejection and local-only upload reuse. The whole remainder stages once on actual worker-local disk with a 100 GB reserve before `nas-staging-complete.json` permits uploads. Its four source streams may overlap one eight-reader GPU preparation; total source reads are capped at twelve, with no third bulk preparation. Running/frozen scientific packages remain unchanged. [Native receipt and operational identity](setup/evidence/hf-model-recovery-a06-20261109/submission.json), [validation](setup/evidence/hf-model-recovery-a06-20261109/integration-validation.json), [budget](setup/evidence/hf-model-recovery-a06-20261109/nas-budget-release.json). All scientific results and Azure returns stand; this is additional delivery, not an experiment rerun.

- 2026-11-09 (Merlin; worker completion 2026-11-08T19:22:53.189990+00:00): HF model delivery a06 `fdf26499289b0787` passed. Independent acceptance binds all 65 checkpoints (SMA-59: 5; SMA-60: 30; SMA-61: 10; SMA-62: 20), 620 original model files / 231,014,301,023 bytes and 231,014,461,779 total payload bytes to their original manifests. Every remote object was reopened at its fixed commit and verified in full against its byte count and SHA256. The independent coordinator also verified that final revision `4bf258469f93f451898b9aef9c36682800960bcd` retains all 685 matching immutable file identities. The model repository is private `funnyhappy2/small-vlm-checkpoints`; no FreeMorph repository is used. The original 49 accepted checkpoint receipts are retained; a06 supplied only the missing 16. The separate 715 recovery files / 417,236,919,014 raw bytes remain pending and all original NAS/Azure outputs remain preserved. Native allocation release is not inferred from the worker terminal receipt. [Independent audit](setup/evidence/hf-models-complete-20261109/audit.json), [terminal receipt](setup/evidence/hf-models-complete-20261109/completion.json), [SHA-verified collection](setup/evidence/hf-models-complete-20261109/collection.json). [Independent final-revision check](setup/evidence/hf-models-complete-20261109/independent-final-revision-audit.json). Scientific results, decision rules, approved code, required checkpoint returns and captain acceptance are unchanged.

- 2026-11-09 (Merlin; submission 2026-11-08T22:00:09.071648+00:00): submitted the original 715-file / 417,236,919,014-byte recovery-state packaging job once as `f8a233b720e4afa9` (zero GPUs, eight CPUs, four total source readers, 24-hour outer limit). Initial observed state: queued. The next released preparation slot was assigned to this existing delivery scope before further GPU preparation; queued workers remain reserved, at most two preparation pools and sixteen total readers. Nineteen CPU fixtures passed. The worker uses local disk, deterministic gzip-6, complete source and compressed SHA, decompression byte/SHA verification, strict source identity and atomic persistent publication. It performs no HF writes. Actual compressed size and a fresh private quota check gate the later dedicated small-vlm upload; restored files, full fixed-revision remote readbacks and the final index remain pending. All original outputs and the 65 accepted model deliveries are preserved; scientific results and captain decisions are unchanged. [Submission](setup/evidence/hf-resume-packaging-a02-20261109/submission.json), [identity and validation](setup/evidence/hf-resume-packaging-a02-20261109/preparation.json), [capacity gate](setup/evidence/hf-resume-packaging-a02-20261109/nas-budget-release.json).

- 2026-11-09: the owner, relayed by [firstmate at 04:47:43 UTC](https://github.com/leo1oel/small-vlm/pull/95#issuecomment-6732484991), decided to park this compute gate. No different allocation, further arm, seed or price increase is authorized; the final closeout results stand. The corresponding decision item is cleared. Numerical results, scientific code and checkpoints are unchanged. This scientific closeout decision is separate from the already-authorized historical recovery-file packaging and private small-vlm artifact delivery, which continue with full restoration and immutable-version byte/SHA verification. [Owner-decision record](setup/evidence/compute-gate-owner-decision-20261109/owner-decision.json). No new experiment or scheduler action was taken.

- 2026-11-09 (worker completion 2026-11-09T05:37:17.068296+00:00): CPU packaging `f8a233b720e4afa9` passed. The independent audit binds all 715 original recovery files (65 checkpoints, 11 files each), 417,236,919,014 original bytes and 383,664,229,950 compressed bytes to the frozen source inventory. Every archive passed decompression to the original byte count and SHA256, persistent full SHA verification and source-identity checks. All originals are preserved. This job performed no HF upload; a fresh private-quota check, dedicated small-vlm transfer, immutable-version full readbacks and the final restoration index remain required. The worker terminal receipt retires this job from native polling; native allocation release is not inferred. [Audit](setup/evidence/hf-resume-packaging-complete-20261109/audit.json), [terminal receipt](setup/evidence/hf-resume-packaging-complete-20261109/completion.json), [archive identities](setup/evidence/hf-resume-packaging-complete-20261109/MANIFEST.json). The owner's compute-gate decision, scientific results, code and checkpoints are unchanged.

- 2026-11-10 (2026-11-10T03:44:13.917020+00:00): a fresh read-only private HF quota check found 158,974,070,425 free bytes on the account hosting the small-vlm results repository. Its frozen allocation requires 283,673,327,620 payload bytes plus a 20,000,000,000-byte safety margin and 8,388,608 bytes of metadata: the shortfall is 144,707,645,803 bytes. The separate small-vlm resume-state repository has room for its 99,990,902,330-byte allocation. Both target revisions still match the plan; no local invocation or remote control/submission exists. The recovery uploader remains uninvoked. All 715 original archives stay preserved, no FreeMorph repository is a destination, and accepted model/evaluation deliveries stand. A storage decision is pending; SMA-65/66 work continues independently. [Quota and submission-reconciliation evidence](setup/evidence/resume-quota-block-20261110/quota-block.json).
