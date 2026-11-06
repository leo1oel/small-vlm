---
id: 2026-10-14-p1b-e11-factorial-1p7b
title: "[P1b · Gate A] E1.1 1.7B interface x visual-prior factorial"
# proposed -> approved -> running -> results -> done, or abandoned (docs/experiment-workflow.md)
status: results
owner: firstmate (svlm-sma23-pr)
# The agent that launches it once approved. The runner:<name> label on the Linear issue wins over this field; empty means tillicum, the captain's own agent (docs/experiment-workflow.md#runners).
runner: seed
question: At Qwen3-1.7B, does each term of the 0.6B gap decomposition (visual prior, interface, teacher fidelity) keep its 0.6B sign and size?
pr: https://github.com/leo1oel/small-vlm/pull/73
# Linear issue (e.g. SMA-12) where the captain discusses and approves; `new --from-linear`, `new --create-linear` or `link` fills it.
linear: SMA-23
# Becomes exp/sma-12-YYYY-MM-DD-slug when linked, so Linear's GitHub integration links the PR.
branch: exp/sma-23-2026-10-14-p1b-e11-factorial-1p7b
# Full SHA the jobs run, recorded at approval. Later commits may only touch experiments/.
commit: b9cc0fa8649cf1719403fd80a2ed763f488cd7aa
config: exp-campaign-<arm> (one config per arm; the model file follows --size)
launcher: uv run --no-sync python devtools/campaign.py submit <arm> --size 1.7b --seed 42 --no-eval [--mode smoke|full], then devtools/eval_tier_a.sh per checkpoint
# The cluster profile the jobs run on (docs/clusters/<name>.md); required once launched.
cluster: merlin
# Absolute path on the runner's cluster, normally $VLM_RUNS_ROOT/<id>.
output_root: /mnt/bn/tiktok-mm-5/aiic/users/liushuai/small-vlm-seed/runs/2026-10-14-p1b-e11-factorial-1p7b
gpu_budget: 5 jobs x 8 GPUs x 2.5-4 h, about 115-150 GPU-h for training (one seed), plus tier-A evaluation (about 25 GPU-h) and 15 judge passes
# The Slurm jobs (or, off Slurm, launch ids) whose completion finishes the run; move superseded jobs to the Log.
jobs:
  - {"id": "bf8f6a0cab538df9", "kind": "eval-captions", "arm": "x-dist", "seed": 42, "step": 22667, "backend": "merlin", "gpus": 1}
  - {"id": "04765b43f8e3b273", "kind": "eval-scores", "arm": "x-dist", "seed": 42, "step": 22667, "backend": "merlin", "gpus": 1}
  - {"id": "80e7b659ede873cf", "kind": "eval-milestone", "arm": "x-dist", "seed": 42, "step": 1000, "backend": "merlin", "gpus": 1}
  - {"id": "dd1ddfe16d41453c", "kind": "eval-milestone", "arm": "x-dist", "seed": 42, "step": 2500, "backend": "merlin", "gpus": 1}
  - {"id": "6283f6eb2d9eb4d3", "kind": "eval-milestone", "arm": "x-dist", "seed": 42, "step": 5000, "backend": "merlin", "gpus": 1}
  - {"id": "7a4df9f388d13d84", "kind": "eval-milestone", "arm": "x-dist", "seed": 42, "step": 10000, "backend": "merlin", "gpus": 1}
  - {"id": "0ac0f4c74dce50c5", "kind": "judge", "arm": "n-none", "seed": 42, "step": 22667, "backend": "merlin", "gpus": 0}
  - {"id": "753ea232362b4bda", "kind": "judge", "arm": "n-dist", "seed": 42, "step": 22667, "backend": "merlin", "gpus": 0}
  - {"id": "842e4351a71af013", "kind": "judge", "arm": "x-none", "seed": 42, "step": 22667, "backend": "merlin", "gpus": 0}
  - {"id": "15fb2734632ba594", "kind": "judge", "arm": "x-sig", "seed": 42, "step": 22667, "backend": "merlin", "gpus": 0}
  - {"id": "9dce0e3e3ba519a9", "kind": "judge", "arm": "x-dist", "seed": 42, "step": 22667, "backend": "merlin", "gpus": 0}
# Completed training and original evaluation jobs are retained in the Log and evidence.
result: "The distilled interface advantage persists at 1.7B: -0.280563 nats (95% CI [-0.313958, -0.247039]); all four primary contrasts count under both baseline-spread thresholds."
# The TL;DR `sync` keeps at the top of the Linear issue, in plain words a researcher reads in 15 seconds: numbers with their interval, no job ids or internal arm names (docs/experiment-workflow.md#the-tldr).
tldr:
  question: Does the 0.6B gap decomposition (a large interface term, smaller visual-prior and teacher-fidelity terms) hold at Qwen3-1.7B?
  answer: At 1.7B, the distilled tower advantage is 0.281 nats/token (paired 95% CI 0.247 to 0.314), close to 0.294 at 0.6B. Visual prior and teacher fidelity also matter; the tower without a prior is worse by 0.092.
  meaning: The main distilled interface advantage persists. All four primary effects exceed both baseline noise thresholds. One seed and different Stage-1 recipes limit causal scaling claims.
  needs_decision:
  progress: 5/5 trainings, 30/30 GPU units, 15/15 judge passes, final paired statistics and 5/5 W&B histories verified. 25/25 checkpoint returns verified on Azure; technical closeout complete, awaiting captain review.
  setup:
    Arms: N-none, N-dist (image inside the LM, no prior / ImageNet-distilled); X-none, X-dist (separate ARM-E tower sharing the LM's FFN, same two priors); X-sig (separate pretrained SigLIP2 tower)
    Model: Qwen3-1.7B, fully trainable, fp32 master weights, bf16 compute
    Data: encoder-recap-clean-v1 captions, about 1.33M samples, the same order in every arm
    Steps x batch: 22,667 steps x 64k tokens (8 GPUs x 8k tokens, GA 1)
    LR schedule: 2e-5 everywhere, 3% warmup, cosine to 0
    Seeds: one (42) per arm, the design report's Phase 1b plan; noise from the 0.6B seed pairs
    Evaluation: COCO-1000 caption-token NLL and image gaps, ReCap-256 gaps, CAPEval-300 at 2048 tokens with three judge passes, plus the approved likelihood, geometry and centroid probes; exact scopes are recorded in the Log.
    Compute: Five eight-H100 trainings complete (126.96 trainer GPU-h, excluding preparation/evaluation); 30 single-GPU evaluation units and 15 CPU judge passes complete. No further GPU or judge work remains.
# Checkpoints the runner uploads to Azure for later analysis (devtools/checkpoint_return.py): always the final one of every run, plus these steps; optimizer: true adds optimizer and resume state.
return_checkpoints: {steps: [1000, 2500, 5000, 10000], optimizer: false}
# W&B (project small-vlm, group = id; runs are named <id>/<arm>): `experiments.py wandb <id>` and `sync` fill runs with each arm's run URL; report is an optional W&B report URL.
wandb:
  runs:
    n-none-s42: https://wandb.ai/leonardo666-tsinghua-university/small-vlm/runs/f7c4c1f6ce4ae09c
    n-dist-s42: https://wandb.ai/leonardo666-tsinghua-university/small-vlm/runs/1e2b0c43ac2f7fdb
    x-none-s42: https://wandb.ai/leonardo666-tsinghua-university/small-vlm/runs/21d1fc065b067614
    x-dist-s42: https://wandb.ai/leonardo666-tsinghua-university/small-vlm/runs/b69f7bc4d4d0f60d
    x-sig-s42: https://wandb.ai/leonardo666-tsinghua-university/small-vlm/runs/9bea2f7fb24f1c55
  report:
---

# [P1b · Gate A] E1.1 1.7B interface x visual-prior factorial

**Phase 1b, gated on Gate A.**
It stays proposed until the captain reads the E1.1 0.6B gap decomposition ([SMA-10](https://linear.app/leonardo6/issue/SMA-10), [PR 50](https://github.com/leo1oel/small-vlm/pull/50), at the results stage) and funds this item; approving the overall plan did not approve this run.
It is meant to run on seed's cluster in parallel with SMA-55.
Runs on the external cluster (runner `seed`, cluster profile `merlin`); the Linear issue carries `runner:seed`.
Every arm of the comparison runs on that cluster with one slice shape, so the 0.6B and 1.7B factorials share their cluster, environment and evaluation code path.
Design report: `/gpfs/projects/krishna/jiaweigu/firstmate/data/svlm-paper-exp-design/report.md` (E1.1, sections 5 and 12); summary: <https://linear.app/leonardo6/document/how-native-are-native-vlms-training-campaign-design-summary-a1125cf6377d>.

## Question and hypothesis

At 0.6B the decomposition came out against H\* (the gap is mostly visual prior): on the primary metric, COCO-1000 caption-token NLL on the correct image (lower is better), the distilled interface term X-dist minus N-dist is -0.294 nats, against a largest within-arm seed spread of 0.006, and the prior and teacher-fidelity terms also count.

| 0.6B term (B minus A, mean of seeds 42 and 43) | Primary NLL difference | Verdict under the 0.6B rule |
| ---------------------------------------------- | ---------------------: | --------------------------- |
| visual prior, N-dist - N-none                  |                 -0.124 | counts                      |
| interface (distilled), X-dist - N-dist         |                 -0.294 | counts                      |
| interface (no prior), X-none - N-none          |                 +0.024 | between one and two spreads |
| teacher fidelity, X-sig - X-dist               |                 -0.100 | counts                      |

| 0.6B arm | COCO caption NLL | COCO shuffled gap | ReCap shuffled gap | CAPEval C (%) | CAPEval P (%) |
| -------- | ---------------: | ----------------: | -----------------: | ------------: | ------------: |
| N-none   |            4.987 |             0.344 |              0.128 |          34.6 |          27.4 |
| N-dist   |            4.863 |             0.757 |              0.250 |          42.9 |          38.5 |
| X-none   |            5.012 |             0.288 |              0.092 |          32.5 |          23.8 |
| X-dist   |            4.569 |             1.077 |              0.303 |          47.2 |          46.2 |
| X-sig    |            4.469 |             1.508 |              0.610 |          61.6 |          69.4 |

Source: the Results section of `experiments/2026-10-14-p1a-e11-factorial-0p6b/README.md` on PR 50's branch, read on 2026-10-18; the captain has not yet reviewed it, and its open call (a third seed for X-none versus N-none) stays with SMA-10.
The 0.6B interface contrast still bundles topology with the tower's extra 28-layer visual pre-pass (56 layers of image processing in a tower arm against 28 in a native arm), so it is not a topology-only estimate; the same holds here.

2609.35457 predicts that an encoder-free model's gap shrinks with model size faster than with data, because removing the encoder shifts the optimal allocation toward the decoder.
Repeating the factorial at 1.7B shows whether each term shrinks, stays or grows with size before Phase 2 spends about 3,900 GPU-h on the ladder: in particular whether the large distilled interface term survives a backbone with 3.2x the decoder parameters per token, and whether X-none minus N-none, unresolved at 0.6B, separates at 1.7B.

## Design

### Settings shared by every arm

| Setting                   | Value                                                                                                                                                                                                                                                                                                                                                                                          |
| ------------------------- | ---------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| Language model            | Qwen3-1.7B (`Qwen/Qwen3-1.7B` at `70d244cc86ccca08cf5af4e1e306ecf908b1ad5e`; tokenizer from Qwen3-0.6B, which all Qwen3 sizes share), pretrained, fully trainable, DDP                                                                                                                                                                                                                         |
| Steps and samples         | 22,667 optimizer steps, about 1.33M image-caption samples (the 0.6B runs saw 1,280,694 samples and 783.8M input tokens); the run reports `samples_seen` and `num_input_tokens_seen`                                                                                                                                                                                                            |
| Tokens per step and slice | 8 GPUs (one node) x GA 1 x 8,000 tokens per GPU = 64k tokens per step, the same 64k as 0.6B's 4 x GA 2 x 8k                                                                                                                                                                                                                                                                                    |
| Optimizer and schedule    | AdamW (0.9, 0.999), weight decay 0, grad clip 1.0; LR 2e-5 for every trainable group; 3% linear warmup (680 steps), cosine to 0 over 22,667 steps                                                                                                                                                                                                                                              |
| Precision                 | fp32 master weights for every trainable tensor (towers, connectors, visual experts, language model); bf16 autocast compute                                                                                                                                                                                                                                                                     |
| Teacher                   | none (CE only)                                                                                                                                                                                                                                                                                                                                                                                 |
| Data and order            | encoder-recap-clean-v1 (7,046,382 records, the three contaminated records skipped) from Azure `yiming/encoder-recap-clean-v1`; on merlin as the verified worker-local copy the 0.6B factorial read (`VLM_RECAP_WDS` set to the worker path, docs/clusters/merlin.md), same shards, indexes and order; seed 42 (`dataset.stream_seed_offset` = 0), so every arm sees the identical sample order |
| Vision input              | SigLIP2 NaFlex preprocessing, 16-px patches, at most 256 patches per image; the native stem and the SigLIP2 tower get the same pixels and the same token count                                                                                                                                                                                                                                 |
| Native front end          | linear patch stem without a per-patch LayerNorm; bidirectional attention among an image's own tokens (`image_encoder` mask); 2D mixed MRoPE                                                                                                                                                                                                                                                    |
| External interface        | tower output -> 2-layer GELU MLP connector -> language model input; tower, connector and language model all trainable; the ARM-E towers (X-none, X-dist) run the language model's own FFN (`model.arm_e_shared_ffn: true`), as at 0.6B                                                                                                                                                         |
| Prompt contract           | plain caption template, EOS terminal, no read token (the ARM-E contract)                                                                                                                                                                                                                                                                                                                       |
| Throughput levers         | default throughput levers on, `compile_decoder_layers` off, never toggled mid-run                                                                                                                                                                                                                                                                                                              |
| Environment               | the `small-vlm-t214` lock (torch 2.14.1, transformers 5.19.0) built from `uv.lock`; on merlin the verified runtime bundle of docs/clusters/merlin.md (CUDA 13.0 forward-compatibility libraries on the R535 driver), as for the 0.6B factorial                                                                                                                                                 |
| Checkpoints               | milestones outside rotation at 1k, 2.5k, 5k, 10k and 22,667 steps; the final checkpoint and the milestones go back to Azure with `checkpoint_return.py`                                                                                                                                                                                                                                        |
| Training dynamics         | N7: the COCO-1000 shuffled-image gap at every milestone (`eval_tier_a.sh --milestone`); per-layer text-to-image attention mass and the share of gradient norm on visual parameters are not logged by the current code (measured on the returned milestones if Gate B asks)                                                                                                                     |

Every setting matches the 0.6B factorial except the language model, the Stage-1 checkpoint of the distilled arms, the slice shape (8 GPUs x GA 1 instead of 4 x GA 2, still 64k tokens per step and 8k per micro-batch) and the number of seeds.

### Arms

| Arm    | Interface                                                                                                          | Visual prior and init                                                                                                                                                                                                                           | Trainable (fp32 masters)                                                                         | LR   | Seeds | Launcher arm / config            |
| ------ | ------------------------------------------------------------------------------------------------------------------ | ----------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- | ------------------------------------------------------------------------------------------------ | ---- | ----- | -------------------------------- |
| N-none | inside the backbone: ARM-E (image rows use their own Q/K/V/O, shared FFN and norms)                                | none: visual Q/K/V/O copied from the language weights, new linear stem (random, seeded)                                                                                                                                                         | LM, visual Q/K/V/O (+352M), stem                                                                 | 2e-5 | 42    | `n-none` / `exp-campaign-n-none` |
| N-dist | inside the backbone: ARM-E                                                                                         | ImageNet-distilled: the 1.7B ARM-E Stage-1 `campaign-siglip2-naflex-imagenet-10ep-visual-attention-copy-layerwise-qwen3-1.7b/checkpoint-12520` (attention-copy, ImageNet 10 epochs, layerwise supervision, fp32-trained, bf16-computed teacher) | LM, visual Q/K/V/O, stem                                                                         | 2e-5 | 42    | `n-dist` / `exp-campaign-n-dist` |
| X-none | external tower with the ARM-E student's architecture, running the LM's own FFN, + 2-layer MLP connector            | none: tower attention copied from the language weights as in N-none, random connector                                                                                                                                                           | LM (FFN shared with the tower), tower visual Q/K/V/O (+352M), stem, readout and norms, connector | 2e-5 | 42    | `x-none` / `exp-campaign-x-none` |
| X-dist | external ARM-E tower (the 1.7B Stage-1 student run as a separate tower), running the LM's own FFN, + MLP connector | ImageNet-distilled: the same Stage-1 checkpoint as N-dist, random connector                                                                                                                                                                     | LM (FFN shared with the tower), tower visual Q/K/V/O (+352M), stem, readout and norms, connector | 2e-5 | 42    | `x-dist` / `exp-campaign-x-dist` |
| X-sig  | external SigLIP2-so400m-naflex tower + MLP connector                                                               | pretrained SigLIP2 `google/siglip2-so400m-patch16-naflex` at `cc24074f717b612951c2dead130904ab9b65a81e`, random connector                                                                                                                       | tower (about 400M), connector, LM                                                                | 2e-5 | 42    | `x-sig` / `exp-campaign-x-sig`   |

Everything not in the arm table is held fixed, including the data order and the slice shape.
The ARM-E tower arms share the language model's FFN exactly as at 0.6B (`model.arm_e_shared_ffn: true` in `exp-campaign-x-none` and `exp-campaign-x-dist`, PR 50's commit `0b42da3`, carried on this branch): each tower layer calls the FFN module of the language-model layer at the same depth, so the tower has no private FFN and both paths train the one set of FFN weights.
The 1.7B Stage-1 checkpoint kept its FFN frozen at the Qwen3-1.7B weights the language model starts from: all 84 FFN tensors and 56 layer norms of its `model.safetensors` are bit-identical to `Qwen/Qwen3-1.7B` at `70d244cc` (checked on 2026-10-18, Log), so sharing leaves X-dist's initial tower output unchanged, and X-none starts from the same weights either way.
The visual-specific trainable parameters are then matched between the native and tower arms: visual Q/K/V/O (352.3M at 1.7B) and the patch stem (1.6M) in all four, plus, in the tower arms, the 2048-to-1152 readout (2.4M), the connector (6.6M) and the tower's own RMSNorm gains (0.1M).
Without sharing, each tower would carry a private 28-layer FFN of 1.06B trainable parameters that the native arms do not have.
X-sig's SigLIP2 tower has its own parameters (about 400M) and is not matched, so the Results report trainable parameters and the trainer's `total_flos` proxy per arm (separate decoder and tower FLOPs are not instrumented, as at 0.6B).

The 1.7B Stage-1 differs from the 0.6B one in its supervision: it was trained with layerwise targets (student blocks 1-27 to SigLIP2 blocks 1-27, weight 0.2, plus the final target), where the 0.6B checkpoint used the final target only.
So the 1.7B prior term carries the size change and this recipe change together; see Open settings.

### Evaluation and decision rule

| Setting               | Value                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                      |
| --------------------- | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------ |
| Checkpoints evaluated | as at 0.6B: the final checkpoint of every run with the full tier-A suite; the milestones with the `--milestone` subset (COCO-1000 and ReCap-256)                                                                                                                                                                                                                                                                                                                                                                                                                                           |
| Metrics               | with `devtools/eval_tier_a.sh` (summary in `tier_a.json`), the 0.6B factorial's tier A: COCO-1000 caption-token NLL with shuffle and blank gaps (with-EOS numbers kept for the appendix), ReCap-256 image-use gaps (text-only, gray, shuffled), CAPEval C / P / yes-rate; the later probes (ImageNet attentive probe, POPE log-likelihood ratio, SugarCrepe, zero-shot ImageNet-100, geometry) run on the returned checkpoints from the commit that adds them, as at 0.6B, recorded in the Log                                                                                             |
| CAPEval               | 300 images, `max_new_tokens=2048`, greedy, three judge passes; report the mean, the pass-to-pass spread, captions at the cap and looping captions per arm                                                                                                                                                                                                                                                                                                                                                                                                                                  |
| Judge failures        | the judge retries HTTP 408 like 429 and 5xx, records failed images in `pass-<k>/judge_errors.json`, and a rerun of the same judge command judges only the missing images of an unfinished pass and leaves finished passes untouched (on main since PR 61 and #68); a pass with failed images is recovered that way, never by re-judging finished images or regenerating captions, as PR 50 recovered its two failed passes                                                                                                                                                                 |
| Primary metric        | COCO-1000 caption-token NLL on the correct image; key secondaries: COCO-1000 caption-token shuffled-minus-correct gap, ReCap-256 shuffled-minus-image gap, CAPEval P and C                                                                                                                                                                                                                                                                                                                                                                                                                 |
| Decision rule         | the 0.6B decomposition per metric: prior term N-dist - N-none; interface terms X-dist - N-dist and X-none - N-none; teacher-fidelity term X-sig - X-dist. With one seed per arm the noise yardstick is the 0.6B seed spread of the same metric (the largest within-arm spread across the five 0.6B arms; 0.0059 nats on the primary metric). A 1.7B term counts when its paired image-level CI excludes zero and its size exceeds twice that spread; the readout is each term's change from 0.6B to 1.7B, which Gate B uses to choose N-best and to decide whether X-dist joins the ladder |
| Statistics            | paired image-level bootstrap (10,000 draws, `eval_stats.py decide` with seed 20261014 as at 0.6B) for every arm difference, two-level for CAPEval (images, then one of the three judge passes); a term between one and two 0.6B seed spreads is reported as unresolved at 1.7B; no extra seed is added by this experiment (a second 1.7B seed, if Gate A or B wants one, is a new proposal)                                                                                                                                                                                                |

### Cost and placement

| Setting | Value                                                                                                                                                                                                                                                                                                                                                                                                                                                                     |
| ------- | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| GPU-h   | about 115-150 for training: about 21 GPU-h for each native arm, 25 for each ARM-E tower arm and 22 for X-sig. These come from the 1.7B step times of the Tillicum smoke (Smoke check: 0.31-0.33 s native, 0.38 s ARM-E tower, 0.34 s X-sig per 8k-token micro-batch on one H200), times 1.3 for merlin's H100s (the 0.6B ARM-E control's 0.371 s/step on H200 against the 0.6B factorial's measured 3.1 h runs on merlin). The design report's estimate was 10-30 per run |
| Eval    | about 25 GPU-h (five final tier-A evaluations and 20 milestone subsets, one GPU each) and 15 CPU-only judge passes                                                                                                                                                                                                                                                                                                                                                        |
| Wall    | 2.5-4 h per run with the five 8-GPU runs in parallel (40 GPUs)                                                                                                                                                                                                                                                                                                                                                                                                            |
| Where   | external cluster, runner `seed`, cluster profile `merlin` (`devtools/clusters/merlin.sh`, docs/clusters/merlin.md), all on 8-GPU single-node slices                                                                                                                                                                                                                                                                                                                       |

### Open settings for review

- Seeds: one seed (42) per arm, as the design report's Phase 1b plan (1b-1) budgets; the noise yardstick is the 0.6B seed spread. A second seed is not part of this proposal.
- N-dist / X-dist Stage-1: the existing 1.7B checkpoint is layerwise and used a bf16-computed teacher, unlike the final-only 0.6B checkpoint. The alternative reruns a 1.7B final-only Stage-1 with an fp32 teacher (`s1-arm-e --size 1.7b`, 8 GPUs x about 7 h, about 56 GPU-h) before this factorial, for a recipe matched to 0.6B. This proposal uses the existing checkpoint, as the captain decided for 0.6B (design report section 14, decision 4).
- Memory: the 1.7B slice keeps 8k tokens per GPU without gradient checkpointing (`exp-campaign-caption`) on 80 GB H100s. The Tillicum smoke peaked at 53 GiB allocated, 57 GB on the device, for the ARM-E tower arms. That leaves about 20 GB for DDP's gradient buckets and heavier batches than the four it saw; the runner's 8-GPU smoke on merlin confirms the shape before launch.

### Code status

| Piece                                                                                                                      | Status                                                                                                                                                                 |
| -------------------------------------------------------------------------------------------------------------------------- | ---------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| arm configs `exp-campaign-<arm>`, the 1.7B model files and launcher `devtools/campaign.py submit` (`train_campaign.slurm`) | on main (b055fde)                                                                                                                                                      |
| the shared FFN of `x-none` and `x-dist` (`model.arm_e_shared_ffn: true`)                                                   | on this branch, the same change as PR 50's `0b42da3` (configs, `campaign.py` summaries, docs/campaign-training.md, tests); its test also covers 1.7B                   |
| the 1.7B Stage-1 checkpoint on Azure and `fetch_azure_assets.py --only checkpoint-1.7b`                                    | on this branch: uploaded 2026-10-18 with `upload_azure_checkpoints.py` and pinned by sha256; a test checks every `campaign.py` Stage-1 default is pinned and fetchable |
| tier-A evaluation `devtools/eval_tier_a.sh`, three judge passes, 408 retry and missing-only judge recovery                 | on main (6b8e06b, PR 61, #68)                                                                                                                                          |
| worker filesystem preflight (`worker_preflight.py`, the NAS flock failure of PR 50's a02 pilot)                            | on main (#68)                                                                                                                                                          |
| merlin cluster profile `devtools/clusters/merlin.sh`, docs/clusters/merlin.md                                              | on main                                                                                                                                                                |
| `experiments.py collect`, `checkpoint_return.py`, `eval_stats.py`                                                          | on main                                                                                                                                                                |

## Run

Environment: cluster profile `merlin` ([docs/clusters/merlin.md](../../docs/clusters/merlin.md)), the verified runtime bundle built from `uv.lock` (torch 2.14.1, transformers 5.19.0), 8 H100 80 GB per job on one node; launch from a checkout at `commit` ([onboarding-external-agent.md](../../docs/onboarding-external-agent.md), steps 10-12); every training arm's command is in [campaign-training.md](../../docs/campaign-training.md).
Merlin has no `sbatch`: the runner submits each job through its native scheduler (`mlx job submitv2`) with the same arguments, as for the 0.6B factorial, and records the native ids in `jobs:`.

Inputs beyond the 0.6B factorial's: `Qwen/Qwen3-1.7B` at `70d244cc86ccca08cf5af4e1e306ecf908b1ad5e` into `VLM_HF_HOME`, and the 1.7B Stage-1 checkpoint into `VLM_CHECKPOINTS`:

```bash
REPO=$PWD VLM_CLUSTER=merlin bash -c 'source devtools/cluster_env.sh &&
  vlm_load_secrets AZURE_SAS_TOKEN && uv run --no-sync python devtools/fetch_azure_assets.py --only checkpoint-1.7b'
```

```bash
ROOT=$VLM_RUNS_ROOT/2026-10-14-p1b-e11-factorial-1p7b; export VLM_LOG_DIR=$ROOT/logs VLM_EXPERIMENT=2026-10-14-p1b-e11-factorial-1p7b
SEED=42
for ARM in n-none n-dist x-none x-dist x-sig; do
  RUN=$ARM-s$SEED; OUT=$ROOT/$ARM/1.7b/s$SEED/cosine
  # --no-eval: submit queues no evaluation of its own, so the explicit tier A below runs once
  TRAIN=$(VLM_ARM=$RUN uv run --no-sync python devtools/campaign.py submit $ARM --size 1.7b --seed $SEED --no-eval --sbatch=--parsable)
  # the final checkpoint's tier A (scores, captions, 3 judge passes, summary), then the milestone subset
  devtools/eval_tier_a.sh $OUT/checkpoint-22667 $ROOT/eval/$RUN --name 2026-10-14-p1b-e11-factorial-1p7b-$RUN --after $TRAIN
  for STEP in 1000 2500 5000 10000; do devtools/eval_tier_a.sh $OUT/checkpoint-$STEP $ROOT/eval/$RUN-$STEP --milestone --after $TRAIN; done
  echo "  - {id: $TRAIN, arm: $RUN, kind: train}"   # with the eval lines eval_tier_a.sh printed
done
# smoke before approval: the same submit with --mode smoke (four steps of the full horizon) on the
# 8-GPU slice; `uv run --no-sync python devtools/campaign.py show <arm> --size 1.7b` prints the plan
```

A judge pass that ends with failed images is recovered by rerunning the same `eval_capeval_judge.slurm` command on the same `OUTPUT_DIR` (missing images only), recorded in the Log with the new job id.

### Smoke check

Tillicum smoke (2026-10-18, by firstmate, from this branch): every arm ran `train_campaign.slurm <arm> --size 1.7b --seed 42 --mode smoke` on one H200 under the debug QoS (Slurm jobs 369070 for X-dist and X-sig, 369092 for N-none, N-dist and X-none). Each run made four optimizer steps of the full 22,667-step horizon with 8k-token micro-batches and GA 1, the per-GPU shape of the 8-GPU slice, so its memory and step time carry over per GPU. All five exited 0 with finite losses. Device memory was sampled every 2 s with `nvidia-smi`.

| Arm    | Trainable | Loss, steps 1-4            | Step time, steps 2-4 (s) | Peak allocated (GiB) | Peak on device (MiB) |
| ------ | --------: | -------------------------- | ------------------------ | -------------------: | -------------------: |
| N-none |      2.1B | 4.052, 4.497, 4.197, 4.197 | 0.330, 0.672, 0.266      |                 46.2 |               49,957 |
| N-dist |      2.1B | 7.117, 6.690, 6.557, 6.699 | 0.313, 0.660, 0.264      |                 46.2 |               49,937 |
| X-none |      2.1B | 3.977, 4.153, 3.998, 4.067 | 0.412, 0.375, 0.345      |                 52.9 |               56,975 |
| X-dist |      2.1B | 3.491, 3.839, 3.368, 3.405 | 0.403, 0.378, 0.350      |                 53.0 |               56,995 |
| X-sig  |      2.1B | 3.359, 3.415, 3.453, 3.489 | 0.343, 0.336, 0.304      |                 50.2 |               54,097 |

The trainer reports 2.1B trainable parameters in every arm. The ARM-E tower arms report 85.5% of 2.4B because the shared FFN is counted once as trainable. Their towers hold 358.7M trainable parameters: visual Q/K/V/O, stem, readout and norms, with no private FFN. N-dist starts 3.1 nats above N-none. That is the known step-0 read shock of ARM-E transplants (+8.32 nats/token at 0.6B, gone within 100-250 steps; `2026-10-10-read-shock-control`), so step-0 loss is context only. The logs and memory samples are in `/gpfs/projects/krishna/jiaweigu/firstmate/data/svlm-sma23-pr/` on Tillicum.

Runner smoke on Merlin: **5/5 full launch-smoke gates passed**, including four optimizer steps on the eight-GPU slice, four COCO scores, four greedy MATH captions and the original one-pass four-image judge. [Original gate and per-arm verification receipts](setup/evidence/recovery-20261020/training/) preserve the separate attempts and reused successful work. Formal training then completed for all five arms; see the Log.

## Expected outputs

- Checkpoints: `<output_root>/<arm>/1.7b/s42/cosine/checkpoint-{0,1000,2500,5000,10000,22667}` (milestones outside rotation), returned to Azure with `checkpoint_return.py upload` (or `RETURN_CHECKPOINTS=1` at the end of the job).
- Logs: `<output_root>/logs/<job name>-<job id>.out`; W&B runs `<id>/<arm>-s42`.
- Evaluation: `<output_root>/eval/<arm>-s42/` (tier A) and `.../judge/pass-{1,2,3}/`, collected into `results/<arm>-s42/` with `experiments.py collect`.

## Evaluation plan

The metrics, checkpoints, primary metric and decision rule are in the Design section's evaluation table, fixed before launch as the workflow requires.
The Results put each 1.7B term next to its 0.6B value, with the 0.6B seed spread as the yardstick.
Results use `experiments.py collect` for evaluation outputs and `checkpoint_return.py upload` for checkpoints.

## Results

**Final scientific results, 2026-10-20.** All approved computation and archival checks are complete; awaiting captain review.

**The distilled interface advantage persists at 1.7B:** X-dist minus N-dist is **−0.280563 nats/token**, paired 95% CI **[−0.313958, −0.247039]**, compared with −0.294193 at 0.6B. This is 95.4% of the earlier point-estimate magnitude. Visual prior and teacher fidelity also contribute; a separate tower without a prior is worse than the native model by +0.091950. All four primary contrasts meet the prespecified numeric threshold and the stricter, correctly computed five-arm baseline-spread threshold. N-dist is the better native candidate on the primary metric; whether to use it as N-best and include X-dist in Gate B remains the captain’s decision.

Five formal runs reached step 22,667. All 30 GPU evaluation units (five final scores, five caption sets and 20 milestone units) and 15 judge passes completed successfully. Every arm saw **1,280,324 samples and 783,707,089 input tokens**. The five trainer runtimes total **126.96 GPU-h** on the eight-GPU slice; this excludes preparation, smoke, evaluation, idle allocation time and retries.

### Final checkpoint measurements

| Arm                                      | COCO caption-token NLL ↓ | Image-bootstrap 95% CI | COCO shuffled gap | ReCap shuffled gap | CAPEval C (%) | CAPEval P (%) |
| ---------------------------------------- | -----------------------: | ---------------------- | ----------------: | -----------------: | ------------: | ------------: |
| [N-NONE](results/n-none-s42/tier_a.json) |                   4.8493 | [4.7852, 4.9130]       |            0.3554 |             0.1011 |         30.55 |         25.91 |
| [N-DIST](results/n-dist-s42/tier_a.json) |                   4.7516 | [4.6858, 4.8189]       |            0.7165 |             0.2283 |         42.40 |         36.21 |
| [X-NONE](results/x-none-s42/tier_a.json) |                   4.9412 | [4.8741, 5.0080]       |            0.3417 |             0.0859 |         31.68 |         25.10 |
| [X-DIST](results/x-dist-s42/tier_a.json) |                   4.4711 | [4.4101, 4.5318]       |            1.0953 |             0.2798 |         48.38 |         45.48 |
| [X-SIG](results/x-sig-s42/tier_a.json)   |                   4.3535 | [4.2910, 4.4143]       |            1.3902 |             0.5160 |         62.97 |         69.03 |

CAPEval uses the same 300 images and 14,965 checklist items in each of three passes, the approved Azure GPT judge, and the original greedy MATH captions at a 2,048-token cap. Every pass contains 300 successful unique-image records and zero failed images. These C/P values are arithmetic means over the three passes; the two-level intervals and original per-pass values are in each linked summary. Caption loop/cap counts are descriptive diagnostics, not exclusion rules.

| Arm    | C two-level 95% CI (%) | P two-level 95% CI (%) | C pass spread (pp) | P pass spread (pp) | Looping / 300 | At cap / 300 |
| ------ | ---------------------- | ---------------------- | -----------------: | -----------------: | ------------: | -----------: |
| N-NONE | [27.9504, 33.2628]     | [23.1069, 28.8472]     |              1.677 |              1.051 |            18 |           17 |
| N-DIST | [39.7053, 45.2205]     | [33.3635, 39.1888]     |              0.167 |              0.555 |            34 |           29 |
| X-NONE | [28.9138, 34.6235]     | [22.3853, 28.0114]     |              0.434 |              0.451 |            34 |           23 |
| X-DIST | [45.8537, 50.9237]     | [42.6179, 48.4233]     |              1.677 |              1.926 |            24 |           10 |
| X-SIG  | [61.1066, 64.8809]     | [67.2911, 70.7924]     |              0.267 |              0.144 |            30 |           21 |

### Factorial contrasts and the baseline-spread discrepancy

| Primary contrast (B − A)                                                                       | 0.6B seed mean | 1.7B seed 42 | Paired 95% CI at 1.7B | Change, 1.7B − 0.6B | Verdict under both thresholds |
| ---------------------------------------------------------------------------------------------- | -------------: | -----------: | --------------------- | ------------------: | ----------------------------- |
| [Visual prior: N-dist − N-none](results/factorial-analysis/prior-paired.json)                  |      -0.124185 |    -0.097613 | [-0.1218, -0.0732]    |           +0.026572 | counts                        |
| [Interface, distilled: X-dist − N-dist](results/factorial-analysis/interface-dist-paired.json) |      -0.294193 |    -0.280563 | [-0.3140, -0.2470]    |           +0.013630 | counts                        |
| [Interface, no prior: X-none − N-none](results/factorial-analysis/interface-none-paired.json)  |      +0.024244 |    +0.091950 | [0.0733, 0.1110]      |           +0.067706 | counts                        |
| [Teacher fidelity: X-sig − X-dist](results/factorial-analysis/teacher-paired.json)             |      -0.099964 |    -0.117612 | [-0.1427, -0.0929]    |           -0.017648 | counts                        |

The approved spec calls 0.0059 nats the largest within-arm spread across all five 0.6B arms. Recomputing from the original ten final summaries gives **0.0203575813** (N-none), while **0.0059477716** is the maximum for the distilled pair only. The frozen spec is preserved above. [Baseline provenance and all per-arm spreads](setup/evidence/closeout-20261020-a01/baseline-0p6b.json) and [both-threshold decisions](results/factorial-analysis/decisions.json) expose the discrepancy. The two primary cutoffs are 0.0118 (twice the spec’s rounded number) and 0.0407151627 (twice the actual five-arm maximum); **none of the four primary verdicts changes**. Secondary metric verdicts use each metric’s actual five-arm maximum spread. Please confirm this baseline wording correction at review.

Secondary metrics do not all clear the noise rule: the distilled-interface CAPEval P and ReCap shuffled-gap effects lie between one and two baseline spreads; the no-prior CAPEval C/P intervals include zero. These remain unresolved and do not authorize extra seeds. Full per-metric verdicts are in decisions.json.

All paired differences use 10,000 bootstrap draws and seed 20261014; CAPEval resamples images then judge passes. The approved `eval_stats.decide` requires two seeds, so a small experiment-local adapter calls the unchanged paired-statistic functions and applies the spec’s fixed 0.6B yardstick to this single-seed experiment. Its generic `compare` caps POPE at 2,000 draws; the adapter calls the same approved `pope_paired_auroc` helper with 10,000 draws for the final contrast artifact. No core file, caption, judge response, seed or training was changed. All per-image key sets match exactly between arms.

![Primary factorial contrasts](figures/factorial-primary.png)

Cross-scale changes in the table are descriptive point-estimate changes, not a confidence interval for a scaling effect. This is one 1.7B seed and a 0.6B seed-spread proxy, not a direct estimate of 1.7B seed variance. The tower/native contrast also includes the extra 28-layer visual pre-pass; it is not topology alone. The 1.7B Stage‑1 checkpoint uses layerwise distillation and a bf16-computed teacher, whereas 0.6B used final-only distillation; the existing approved recipe difference limits causal size comparisons. The larger no-prior tower penalty and similar distilled-tower advantage therefore motivate a Gate B decision, not an unapproved extra run.

### Additional approved probes

| Arm    | POPE all AUROC (LLR) | SugarCrepe accuracy | ImageNet-100 zero-shot top-1 | Centroid best-layer top-1 | Best layer | Tower centroid top-1 |
| ------ | -------------------: | ------------------: | ---------------------------: | ------------------------: | ---------- | -------------------: |
| N-NONE |               0.6243 |              74.46% |                        5.60% |                    20.42% | L27        |                  n/a |
| N-DIST |               0.7025 |              76.01% |                       14.70% |                    50.54% | L23        |                  n/a |
| X-NONE |               0.5731 |              73.68% |                        5.50% |                    32.08% | L00        |               33.64% |
| X-DIST |               0.6941 |              80.95% |                       28.80% |                    72.20% | L00        |               76.46% |
| X-SIG  |               0.6638 |              84.42% |                       46.30% |                    78.46% | L26        |               83.04% |

POPE includes 9,000 items clustered by 500 images; SugarCrepe includes 7,511 items; ImageNet-100 zero-shot includes 1,000 images. Centroid probes use 100 classes, 5,000 train and 5,000 validation examples. Geometry uses 1,000 final pairs and 256 pairs at each milestone. Full likelihood intervals, debiased scores, geometry layer profiles and centroid outputs are retained in the linked final summaries and collected score files. Best-layer centroid accuracy uses the best evaluated layer and is a descriptive probe, not a separately held-out layer-selection estimate. No 0.6B seed-spread verdict is invented for probes without a matching baseline.

### Training and milestones

![Training loss](figures/training-loss.png)

![Milestone NLL and image-use gaps](figures/milestone-nll-and-image-gap.png)

The plots retain the prescribed final checkpoint as the primary endpoint. COCO NLL is not monotonic over milestones even as shuffled-image gaps generally grow; the lowest-NLL milestone is not substituted for the final checkpoint. [All 25 endpoint/milestone measurements](results/factorial-analysis/milestones.json) and the complete original trainer histories are preserved. Training curves use a 100-step trailing mean only for display.

### Archival checks and operational incidents

- [Collection and validation](setup/evidence/closeout-20261020-a01/collection-validation.json), [independent identity/count audit](setup/evidence/closeout-20261020-a01/independent-audit.json) and [new SSH transfer manifest](setup/evidence/closeout-20261020-a01/transfer-and-validation.json) join the [previous 24-unit archive](setup/evidence/progress-20261020/transfer-and-validation.json). The remaining six GPU units and five complete judge sets were collected once, with full original byte/SHA checks. Compact verdicts are in Git; complete prepared/evaluate outputs, large result JSONs and trainer/tokenizer originals remain on NAS and in local lossless gzip, indexed by [retained-originals.json](setup/evidence/closeout-20261020-a01/retained-originals.json) and each collection’s retained-artifacts index. The 25 MiB experiment cap is unchanged.
- [W&B verification](setup/evidence/closeout-20261020-a01/wandb-backfill/verification.json): all five runs are finished, with all 22,667 original step/loss pairs per run read back exactly. The worker launcher set `WANDB_MODE=disabled`, so no training-time online or offline W&B log existed. These records explicitly say **posthoc import from the SHA-pinned original trainer_state.json**; W&B creation/runtime dates describe the import, not training. Original training runtimes and numeric histories are preserved.
- [Checkpoint-return verification](setup/evidence/closeout-20261020-a01/returns-transfer-and-validation.json): all **25 checkpoints / 235 files / 223,658,749,248 bytes** (steps 1000, 2500, 5000, 10000 and 22667 for every arm) are on Azure, with original uploader size/SHA readback verification. Per-arm `results/<arm>-s42/checkpoints.json` gives each blob and hash. As approved, optimizer/resume state was not uploaded; original runs and complete state remain on NAS.
- The six original X-dist GPU failures were dependency-preparation failures: the worker bundle omitted the Stage‑1 architecture manifest. The targeted corrected bundle completed the exact six units. Four initial CPU judges failed before API work because the adapter omitted CAPEval package/ground-truth dependencies; the corrected bundle passed preparation and all five three-pass judges completed. Successful training, GPU evaluation and judge rows were not rerun for closeout. The earlier worker cache/permission incidents and source pins remain in the chronological Log. These adapter repairs and the W&B omission are engineering incidents, not changes to scientific settings.

**Review requested:** choose N-best and decide whether X-dist enters Gate B; acknowledge the baseline-spread wording correction. No additional seed, training, profiling or evaluation is launched by this report. Recurring automation remains paused.

**Owner decisions (2026-10-22):** the project owner reviewed these results and approved them for merge. Gate B uses N-dist as N-best for the E1.2 scaling ladder, and X-dist joins the ladder too. The baseline-spread wording correction above is confirmed: the largest within-arm spread across all five 0.6B arms is 0.02036 nats, and 0.00595 is the maximum for the distilled pair only. None of the four primary verdicts changes.

## Log

- 2026-10-14: proposed by firstmate (svlm-campaign-linear) from the approved design report (section 14 decisions and the captain's two conditions).

- 2026-10-18: brought current with the 0.6B factorial (SMA-10, PR 50) by firstmate (svlm-sma23-pr): the ARM-E tower arms share the language model's FFN (PR 50's `0b42da3`, carried on this branch); one seed per arm with the 0.6B seed spread as the noise yardstick; `--no-eval` with the explicit tier-A flow; judge failures recovered missing-only (on main); cluster profile `merlin`; GPU-h rescaled from the Tillicum 1.7B smoke's step times and PR 50's measured H100 runtimes; five-arm 1.7B smoke on one H200 (Smoke check). The 1.7B Stage-1 checkpoint, which was only on Tillicum, was uploaded to Azure and pinned (`fetch_azure_assets.py --only checkpoint-1.7b`). Its 84 FFN and 56 layer-norm tensors were compared with `Qwen/Qwen3-1.7B` at `70d244cc`: all 140 bit-identical, so the shared FFN leaves X-dist's initial tower unchanged.

- 2026-10-19: runner seed verified the firstmate approval and `exp:approved`, recorded the exact approved head as `commit`, and prepared a separate immutable Merlin checkout at that head. New inputs are being fetched through the approved fetcher; native worker filesystem and GPU checks gate all computation. Existing experiment branches and jobs are unchanged.

### 2026-10-19 — first Merlin submissions

- Submitted 5 eight-GPU launch smokes once. These are preparation, not completed scientific runs. [Submission receipts and initial native observation](setup/evidence/initial-submissions-20261019-a01/) record the actual IDs and time.

- [Finite release controller](setup/dispatch_a01.py) and [fixed plan](setup/dispatch-plan-a01.json) wait up to 24 hours for the named predecessor receipts, submit the exact approved job set once, and exit. Any failed gate, STOP marker, changed input or ambiguous submission stops release; no automatic experiment retry. The paused recurring automation remains paused.

- Full smoke means four optimizer steps on eight GPUs, four COCO scores, four greedy MATH captions (cap 1024), and one four-image judge pass. The original entrypoints at the approved SHA perform every scientific step. Formal evaluation waits for the scope clarification in `tldr.needs_decision`.

- 2026-10-19 06:59 UTC: both input fetches completed successfully. The two step-0 workers and the first eight-GPU smoke worker passed the actual worker preflight. [Public worker/input evidence](setup/evidence/status-20261019T065938Z/) and [one-shot release launch receipt](setup/evidence/initial-submissions-20261019-a01/dispatch-launch.json) are retained; no terminal predecessor is resubmitted.

### 2026-10-19 — user-directed single-node consolidation

The user replaced parallel native allocations with a shared cap of one existing 8-H100 slot in the CVLA resident pool. The pool remains capped at 128 GPUs; this is a temporary loan from that pool, with no added capacity and no preemption of running CVLA work. One logical batch is queued behind a drain gate. It is not a new Merlin job and has no native job ID. The paused chat automation remains paused.

Exactly 28 queued PR72 probes and five PR73 smoke allocations were withdrawn. The three allocated smokes stopped during dataset staging, before any training phase or output directory; their platform `failed` states reflect the intentional STOP. The other 30 were killed while queued. All original records and data are retained. Two completed step-0 builds and two completed probes are reused. Two in-progress probes finish before the batch becomes eligible, so the old and new resource paths cannot overlap.

The batch runs the remaining 28 single-GPU probes in waves of at most eight, then five full eight-GPU smokes sequentially. Only after every original full-smoke check passes (4 training steps, four-image scoring/captions, one judge pass) may the five approved formal runs execute, each on all eight GPUs and one at a time. Scientific launcher bodies and configuration fields are unchanged, and both approved source commits remain frozen. Any failure stops further waves or training for review; there are no automatic retries or extra seeds/runs. Formal evaluation and scientific reporting remain separate pending work; the open evaluation-scope decision is unchanged.

Evidence and reproducible adapter: [plan](setup/resident-single8-a01/plan.json), [withdrawal receipts](setup/resident-single8-a01/withdrawal.json), [validation](setup/resident-single8-a01/validation.json), [batch source](setup/resident-single8-a01/batch.py), [drain gate](setup/resident-single8-a01/handoff.py). Nine CPU-only adapter tests passed, including unchanged scientific AST/configuration, exclusive device/CPU partitions, reuse hash checks, and full-smoke gating. Actual execution still requires the worker's original filesystem and CUDA preflights.

Remote control: `/mnt/bn/tiktok-mm-5/aiic/users/liushuai/small-vlm-seed/setup/resident-pr72-pr73-one8-a01/`. Logical task: `small-vlm-one8-20261019-a01--00`. Original native submissions and their terminal receipts are historical evidence, not runnable controllers or new work.

### 2026-10-19 08:51 UTC — dedicated single-node queue supersedes the CVLA loan

At the user's latest instruction, submitted one independent native eight-H100 resident allocation, [0b60fe632d43c0af](https://ml.tiktok-row.net/development/instance/jobs/0b60fe632d43c0af?trialId=303794975). The platform confirms **queued**, with no resident or experiment worker start yet. All approved small-vlm work shares these same eight GPUs; individual probes, smokes and formal runs do not request additional native allocations. The two previously draining probes passed, bringing reusable probes to 4/32. Both step-0 builds are also complete.

The old CVLA logical batch was held and withdrawn before invocation, with a STOP fence retained. No CVLA native job was cancelled and its capacity configuration was unchanged. The approved source heads, science settings and all five full-smoke gates remain unchanged; formal evaluation still awaits the original scope decision. Recurring automation remains paused.

[Resource plan and operating notes](setup/dedicated-single8-a01/README.md), [submission receipt](setup/dedicated-single8-a01/submission.json), [native queue observation](setup/dedicated-single8-a01/initial-native-observation.json), [loan withdrawal](setup/dedicated-single8-a01/loan-withdrawal.json), and [nine passing adapter checks](setup/dedicated-single8-a01/validation.json).

### 2026-10-19 11:37 UTC — low-utilization alert during input staging

The resident is running on `n124-254-023`, with a fresh busy heartbeat. PR72's 32 probe computations have completed. PR73's first smoke passed filesystem/CUDA preflight, hardware checks and input identity, and entered full ReCap staging at 10:36 UTC. The original public staging log advanced from 472 GB to 492 GB between the two observations; 1,924/2,116 files and 85.5% of 575 GB were copied and verified at the latest sample. At the recent 130 MiB/s rate, copying alone would need roughly ten more minutes; this is an estimate, not a training-start guarantee. No training phase or full-smoke completion is recorded yet.

The forwarded alerts report two-hour SM 1.3% at 19:01 Singapore and GPU utilization 1.7% at 19:03, with possible termination from about 20:01/20:03 if the low-utilization condition persists. Current CPU/I/O staging explains low GPU demand in this phase; it does not establish the cause of every sample in those averages. Public logs show continued progress, not a confirmed hang. Direct worker SSH denied authentication, so no new instantaneous GPU sample was obtained. No private logs, restarts, submissions, protocol changes, artificial GPU load or alarm suppression were used. The allocation remains eight GPUs and recurring automation remains paused.

[Original public staging log](setup/evidence/resident-low-util-20261019T1137Z/pr73/dataset-stage.log), [phase/preflight and probe receipts](setup/evidence/resident-low-util-20261019T1137Z/transfer-manifest.json), [diagnosis and limits](setup/evidence/resident-low-util-20261019T1137Z/diagnosis.json). Existing complete-smoke and evaluation-scope gates remain in force.

### 2026-10-20 — training complete, partial results and targeted evaluation recovery

- The [firstmate scope decision](https://github.com/leo1oel/small-vlm/pull/73#issuecomment-6272041518) includes the likelihood, geometry and centroid probes already in the approved code. This clears the earlier evaluation-scope question. Final scoring uses COCO-1000/ReCap-256, POPE (9,000 items), SugarCrepe (7,511), ImageNet-100 zero-shot (1,000), geometry (1,000 pairs) and the centroid probe (100 classes, 5,000 train/5,000 validation). The original `--milestone` subset uses COCO-1000/ReCap-256, geometry (256 pairs) and the same centroid split. CAPEval remains 300 greedy MATH captions at cap 2048 and three judge passes; no extra seed, control or profiling run was added.
- The user authorized a dedicated allocation in place of the earlier CVLA loan, then parallel single-GPU evaluations without the earlier eight-GPU cap. All five full-smoke gates passed before formal training. The completed training allocation `10641b215e8a2777` (trial 303799660) and earlier allocations are historical, not active jobs. Every formal run used the exact approved source `b9cc0fa8649cf1719403fd80a2ed763f488cd7aa`, seed 42, eight-GPU world size and 22,667 steps. Each saw **1,280,324 samples and 783,707,089 input tokens**. [Original training verification and completion](setup/evidence/progress-20261020/training/) and [full-smoke gate](setup/evidence/recovery-20261020/training/all-smokes-passed.json) are retained.

| Training arm | Worker completion (UTC) | Final training loss | Trainer total-FLOPs proxy |
| ------------ | ----------------------- | ------------------: | ------------------------: |
| N-NONE       | 2026-10-19T17:38:08     |              1.2962 |              9.734472e+18 |
| N-DIST       | 2026-10-19T20:26:02     |              1.2544 |              9.734472e+18 |
| X-NONE       | 2026-10-20T00:04:16     |              1.3099 |              1.172941e+19 |
| X-DIST       | 2026-10-20T03:41:45     |              1.2192 |              1.174245e+19 |
| X-SIG        | 2026-10-20T06:57:21     |              1.0803 |              1.009340e+19 |

- Of the 30 original GPU evaluation jobs, **24 passed and six X-dist jobs failed** before producing usable scores/captions. The [original completion and output receipts](setup/evidence/progress-20261020/evidence/) and [submission ledger](setup/evidence/recovery-20261020/formal-eval-parallel-20261020-a01/submissions.jsonl) retain all attempts. The successful 24 were transferred, SHA-checked and collected once; they are not rerun. The original failures report `RuntimeError`/child exit 1 publicly; private logs were not read.
- Diagnosis: X-dist's saved config refers to the training worker's local Stage-1 path. Fresh evaluation workers lacked its `vision_distill_config.json`, which the approved structural model reload requires even with `load_weights=False`. An actual **CPU/meta reproduction** failed with the metadata absent and built all 28 layers with the original 2,994-byte manifest present, loading no weights and doing no GPU computation. [Reproduction receipt](setup/evidence/recovery-20261020/recovery-20261020-a02/meta-fixture.json). This demonstrates the missing dependency independently; it does not claim an original private traceback was inspected.
- Recovery adds the original manifest to the worker-local verified cache and restores that exact recorded path under a node-local lock, then runs the CPU/meta preflight. Checkpoint configs, weights and approved source stay unchanged. New outputs use `*-recovery-a02`; original outputs are retained. [Adapter sources and eight passing CPU fixtures](setup/evidence/recovery-20261020/recovery-20261020-a02/) cover cache integrity, conflicts and dependency installation. Public exception receipts record exception type and stack location without messages or local variables. No training is repeated.
- Six recovery jobs were submitted once at 10:28 UTC, each **1 H100 / 8 CPU / 128000 MiB**. Four judges were submitted once at 10:29–10:30 UTC, each **0 GPU / 2 CPU / 8192 MiB**, with the approved eight API workers, three passes and no image limit. [Recovery submission ledger](setup/evidence/recovery-20261020/recovery-20261020-a02/submissions.jsonl), [judge ledger](setup/evidence/recovery-20261020/judge-20261020-a01/submissions.jsonl), and [10:36 UTC observation](setup/evidence/recovery-20261020/observation.json).
- The original finite [judge dependency controller](setup/evidence/recovery-20261020/judge-20261020-a01/dispatch_judges.py) submitted those four judges and initially waited for X-dist's new caption completion, exact output hashes and 300-image decoding metadata before submitting the fifth once. A failed dependency stops that release; there is no blind retry. It has an 11-hour bound. Recurring chat automation remains paused per the direct user preference.
- At 10:36 UTC all six recovery workers had started: five were copying checkpoints and one was preparing its runtime. Four judges were native-running, with no completed judge receipt yet. Native running is not scientific completion. No new failure receipt was present. Current native IDs are listed above in `jobs:`; terminal jobs are removed from active monitoring.
- Local validation details: centroid class identity is the original descriptive schema (not an integer `classes` field), and milestone geometry has 256 pairs while final geometry has 1,000. Correcting those read-only schema assertions did not rerun an experiment. The source archive likewise accepts pinned JSON metadata as well as Python source; the first interrupted archive transfer was resumed only after byte equality checks. All final transfer/collect checks passed.

### 2026-10-20 10:51 UTC — judge dependency repair and bounded recovery

The four initial CPU/API judge workers failed at 10:39–10:41 UTC before API evaluation. Their public child-error receipts identify `ModuleNotFoundError` at the original `eval_capeval_judge.py:194` import of `capeval.metrics.aggregate`. The new adapter's input manifest included images and checklist, but omitted the CAPEval Python package and ground-truth captions. This was an adapter packaging error. All four original judge output directories are empty; they are retained, and no successful judge rows were discarded. [Original public errors, completion receipts and empty-output verification](setup/evidence/judge-recovery-20261020-a02/).

The original judge controller received a STOP fence at 10:44 UTC and exited with a public terminal receipt before releasing X-dist. It is consumed and must not be invoked again. The six GPU recovery jobs were unaffected.

The corrected `judge-20261020-a02` bundle pins the original 956,254 bytes of CAPEval package/data dependencies, stages them under a worker-local cache lock, and composes a separate benchmark view without changing the existing cache. It adds an import-and-prepare preflight before any judge call. The actual approved imports and preparation passed for all four existing caption sets (**1,200 images, 14,965 items per set, zero API calls**); three CPU fixtures cover byte identity, missing dependencies and overwrite rejection. [Offline proof](setup/evidence/judge-recovery-20261020-a02/judge-20261020-a02/offline-preflight.json), [validation and immutable sources](setup/evidence/judge-recovery-20261020-a02/judge-20261020-a02/).

Four replacement judges were submitted once at 10:51 UTC, each **0 GPU / 2 CPU / 8192 MiB**, with the original 3 passes, 300 images and 8 API workers. They write separate `judge-recovery-a02` outputs. The [new finite controller](setup/evidence/judge-recovery-20261020-a02/judge-20261020-a02/dispatch_judges.py) releases only the fifth approved judge after verified X-dist captions, and stops remaining release if a submitted replacement judge fails. It has an 11-hour deadline and no automatic retries. Recurring automation remains paused.

At the [10:51:49 UTC observation](setup/evidence/judge-recovery-20261020-a02/observation.json), all four replacement judges were **queued**. The six GPU workers were running input preparation, with approximately 6.94–8.77 GB of each 9.75 GB checkpoint copied and continuing progress; none had a completion receipt. These are preparation/queue states, not completed evaluation. The `jobs:` list now contains the replacement IDs; all four superseded judge IDs and terminal receipts remain in the [old submission ledger](setup/evidence/judge-recovery-20261020-a02/judge-20261020-a01/submissions.jsonl). The partial result table is unchanged; no scientific conclusion is promoted.

### 2026-10-20 — final results and archival closeout

All five approved runs, 30 GPU evaluation units and 15 judge passes are complete. The final X-dist judge completed at 13:30:28 UTC. Original metrics, paired 10,000-draw contrasts, baseline-spread sensitivity, full checkpoint return verification and explicitly posthoc W&B histories are linked in Results. No new scientific run was added. Technical closeout is complete; scientific acceptance and Gate B remain with the captain.

### 2026-10-22 — owner review and Gate B

The project owner reviewed the results and approved them for merge. Gate B uses N-dist as N-best for the E1.2 ladder, and X-dist joins the ladder. The baseline-spread wording correction is confirmed (five-arm maximum 0.02036 nats; 0.00595 is the distilled pair only). `tldr.needs_decision` is cleared; the experiment goes to Done when this record merges.
