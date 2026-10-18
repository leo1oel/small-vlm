---
id: 2026-10-14-p1a-e11-factorial-0p6b
title: "[P1a] E1.1 0.6B interface x visual-prior factorial"
# proposed -> approved -> running -> results -> done, or abandoned (docs/experiment-workflow.md)
status: results
owner: firstmate (svlm-campaign-linear)
# The agent that launches it once approved. The runner:<name> label on the Linear issue wins over this field; empty means tillicum, the captain's own agent (docs/experiment-workflow.md#runners).
runner: seed
question: At Qwen3-0.6B under one fp32 contract, is the native-vs-encoder gap mostly a visual-prior term (N-dist minus N-none, X-sig minus X-dist) rather than an interface term (X-dist minus N-dist, X-none minus N-none)?
pr: https://github.com/leo1oel/small-vlm/pull/50
# Linear issue (e.g. SMA-12) where the captain discusses and approves; `new --from-linear`, `new --create-linear` or `link` fills it.
linear: SMA-10
# Becomes exp/sma-12-YYYY-MM-DD-slug when linked, so Linear's GitHub integration links the PR.
branch: exp/sma-10-2026-10-14-p1a-e11-factorial-0p6b
# Full SHA the jobs run, recorded at approval. Later commits may only touch experiments/.
commit: 0b42da3877cccc7e6d3770793d2fc101b8dbf217
config: exp-campaign-<arm> (one config per arm; the model file follows --size)
launcher: uv run --no-sync python devtools/campaign.py submit <arm> --size 0.6b --seed <n> [--mode smoke|full]
# The cluster profile the jobs run on (docs/clusters/<name>.md); required once launched.
cluster: merlin
# Absolute path on the runner's cluster, normally $VLM_RUNS_ROOT/<id>.
output_root: /mnt/bn/tiktok-mm-5/aiic/users/liushuai/small-vlm-seed/runs/2026-10-14-p1a-e11-factorial-0p6b
gpu_budget: 10 jobs x 4 GPUs x 2.5-4 h, about 122 GPU-h, plus tier-A evaluation (about 1-2 GPU-h per final checkpoint) and 30 judge passes
# The Slurm jobs (or, off Slurm, launch ids) whose completion finishes the run; move superseded jobs to the Log.
jobs:
  - {id: 48cdcb96916d893c, arm: x-dist-s42, kind: judge-recovery}
  - {id: 2a6054d472041997, arm: n-dist-s42, kind: judge-recovery}
  - {id: 8013b505535c99cc, arm: x-none-s42, kind: judge}
  - {id: 82e5c44c7cf6cf5e, arm: x-sig-s42, kind: judge}
  - {id: 5b70d4f76d681ec6, arm: x-dist-s43, kind: judge}
  - {id: 1dbe9c329de5b36f, arm: x-none-s43, kind: judge}
  - {id: 767f16eb16ad9352, arm: x-sig-s43, kind: judge}
  - {id: 85e69d7c54a6ede7, arm: n-dist-s43, kind: judge}
  - {id: 7266baea60d316a1, arm: n-none-s42, kind: judge}
  - {id: f3b52bc1e17502a6, arm: n-none-s43, kind: judge}
  - {id: d19ded62d1739c4f, arm: x-none-s43-22667-scores-a01, kind: eval}
  - {id: 6701cc54fd1e3a0d, arm: x-none-s43-22667-captions-a01, kind: eval}
  - {id: d2bd0376c2ce094c, arm: x-none-s43-1000-milestone-a01, kind: eval}
  - {id: 2d911328d6dee828, arm: x-none-s43-2500-milestone-a01, kind: eval}
  - {id: 2c8b695b6c822bf8, arm: x-none-s43-5000-milestone-a01, kind: eval}
  - {id: 4b7b463fbd7008e3, arm: x-none-s43-10000-milestone-a01, kind: eval}
  - {id: a2720d8f619cdb0c, arm: x-sig-s43-22667-scores-a01, kind: eval}
  - {id: 5504c9b1e16d0e74, arm: x-sig-s43-22667-captions-a01, kind: eval}
  - {id: 03291bc8cb63c4cb, arm: x-sig-s43-1000-milestone-a01, kind: eval}
  - {id: dc3814416f5f7823, arm: x-sig-s43-2500-milestone-a01, kind: eval}
  - {id: 73b015bcd578cfe2, arm: x-sig-s43-5000-milestone-a01, kind: eval}
  - {id: f94013d778118ea5, arm: x-sig-s43-10000-milestone-a01, kind: eval}
  - {id: b4956ffea00b54d0, arm: x-dist-s43-22667-scores-a01, kind: eval}
  - {id: fdcb9fd54bb4becb, arm: x-dist-s43-22667-captions-a01, kind: eval}
  - {id: 91c9b6b960930be2, arm: x-dist-s43-1000-milestone-a01, kind: eval}
  - {id: c203a189ced8a22b, arm: x-dist-s43-2500-milestone-a01, kind: eval}
  - {id: ff24422ce2668cc8, arm: x-dist-s43-5000-milestone-a01, kind: eval}
  - {id: f8b4fe9095f1e4ef, arm: x-dist-s43-10000-milestone-a01, kind: eval}
  - {id: 96647b6847f987d8, arm: x-sig-s42-22667-scores-a01, kind: eval}
  - {id: fce963d089f07b9e, arm: x-sig-s42-22667-captions-a01, kind: eval}
  - {id: 67cf13dfd2be287d, arm: x-sig-s42-1000-milestone-a01, kind: eval}
  - {id: a4d51bb7e38047da, arm: x-sig-s42-2500-milestone-a01, kind: eval}
  - {id: f415073766947a70, arm: x-sig-s42-5000-milestone-a01, kind: eval}
  - {id: ab17d9f2a6da6797, arm: x-sig-s42-10000-milestone-a01, kind: eval}
  - {id: d6100561ce4be264, arm: x-none-s42-22667-scores-a01, kind: eval}
  - {id: 8ef76a172fe38aa0, arm: x-none-s42-22667-captions-a01, kind: eval}
  - {id: 65ff361578b04995, arm: x-none-s42-1000-milestone-a01, kind: eval}
  - {id: 3b44a0d8b6fad6da, arm: x-none-s42-2500-milestone-a01, kind: eval}
  - {id: 20a5b2e0a67b544b, arm: x-none-s42-5000-milestone-a01, kind: eval}
  - {id: 804d6ec93f4f97d2, arm: x-none-s42-10000-milestone-a01, kind: eval}
  - {id: 69f17e0385cc6aec, arm: x-dist-s42, kind: train}
  - {id: 0b5d21e3cd5c1494, arm: x-dist-s43, kind: train}
  - {id: d8f20bc7be5e0ee8, arm: x-none-s42, kind: train}
  - {id: 8bd64fd6ed448c7a, arm: x-none-s43, kind: train}
  - {id: 58d8658890d74def, arm: n-dist-s42, kind: train}
  - {id: ac73e8d172e42d7f, arm: n-dist-s43, kind: train}
  - {id: 33476f9fe23e5d6c, arm: n-none-s42, kind: train}
  - {id: 8b6da01c960ecc6c, arm: n-none-s43, kind: train}
  - {id: 348ca184da4ebd2d, arm: x-sig-s42, kind: train}
  - {id: fcf0d30ed9c71610, arm: x-sig-s43, kind: train}
  - {id: 9de39791c30eaa7b, arm: x-dist-s42, kind: eval-scores}
  - {id: 536a725c5ea5de57, arm: x-dist-s42, kind: eval-captions}
  - {id: a173fdba8399d380, arm: x-dist-s42-1000, kind: eval-scores}
  - {id: 82cec979669f2a13, arm: x-dist-s42-2500, kind: eval-scores}
  - {id: 38d33db4bd5cbfe1, arm: x-dist-s42-5000, kind: eval-scores}
  - {id: e9924325a5218b2d, arm: x-dist-s42-10000, kind: eval-scores}
  - {id: 44e144e67afb4c8f, arm: n-dist-s42, kind: eval-scores}
  - {id: a39178fbdc60c392, arm: n-dist-s42, kind: eval-captions}
  - {id: 982c7df6b7c823a9, arm: n-dist-s42-1000, kind: eval-scores}
  - {id: 6a07df160b577753, arm: n-dist-s42-2500, kind: eval-scores}
  - {id: d4b9bf3d22faa6e0, arm: n-dist-s42-5000, kind: eval-scores}
  - {id: 72b8c90edf7f8d1f, arm: n-dist-s42-10000, kind: eval-scores}
  - {id: 33cbfb03fbdb461a, arm: n-dist-s43, kind: eval-scores}
  - {id: 7431a1e520225885, arm: n-dist-s43, kind: eval-captions}
  - {id: 97a11ef4cd13048e, arm: n-dist-s43-1000, kind: eval-scores}
  - {id: 3d4db3ae6a5bb27e, arm: n-dist-s43-2500, kind: eval-scores}
  - {id: efddd147c78e701f, arm: n-dist-s43-5000, kind: eval-scores}
  - {id: 7e715bffcd4b68f0, arm: n-dist-s43-10000, kind: eval-scores}
  - {id: 2a370fdf9d7c90de, arm: n-none-s42, kind: eval-scores}
  - {id: e93c727a64085b7f, arm: n-none-s42, kind: eval-captions}
  - {id: 3ec49eda9e783ee1, arm: n-none-s42-1000, kind: eval-scores}
  - {id: 87bc359c8a2b87ad, arm: n-none-s42-2500, kind: eval-scores}
  - {id: e13a0274f2401965, arm: n-none-s42-5000, kind: eval-scores}
  - {id: c63b3236b690f57b, arm: n-none-s42-10000, kind: eval-scores}
  - {id: 76603fbc1af848b6, arm: n-none-s43, kind: eval-scores}
  - {id: dfcd6e1f6e7adbac, arm: n-none-s43, kind: eval-captions}
  - {id: 00c1484f8063f362, arm: n-none-s43-1000, kind: eval-scores}
  - {id: aa4ac6ba7bea1f5d, arm: n-none-s43-2500, kind: eval-scores}
  - {id: 9af392a33029aab8, arm: n-none-s43-5000, kind: eval-scores}
  - {id: e6eb65124dec4754, arm: n-none-s43-10000, kind: eval-scores}
#  - {id: 123456, arm: baseline, kind: train}
result: "No: the distilled interface term is large on the primary COCO caption NLL (-0.2942), exceeding twice the seed spread; visual prior and teacher fidelity also matter."
# Checkpoints the runner uploads to Azure for later analysis (devtools/checkpoint_return.py): always the final one of every run, plus these steps; optimizer: true adds optimizer and resume state.
return_checkpoints: {steps: [1000, 2500, 5000, 10000], optimizer: false}
# W&B (project small-vlm, group = id; runs are named <id>/<arm>): `experiments.py wandb <id>` and `sync` fill runs with each arm's run URL; report is an optional W&B report URL.
wandb:
  runs:
    x-dist-s42: https://wandb.ai/leonardo666-tsinghua-university/small-vlm/runs/bef5b8a753ea8acb
    x-none-s42: https://wandb.ai/leonardo666-tsinghua-university/small-vlm/runs/aa3da62e696d5ce4
    x-dist-s43: https://wandb.ai/leonardo666-tsinghua-university/small-vlm/runs/eab720fd23202d25
    x-none-s43: https://wandb.ai/leonardo666-tsinghua-university/small-vlm/runs/17d1236fb4c438bf
    n-dist-s42: https://wandb.ai/leonardo666-tsinghua-university/small-vlm/runs/fdf6c5c48a153c7d
    n-dist-s43: https://wandb.ai/leonardo666-tsinghua-university/small-vlm/runs/b53b3302a4c032e9
    x-sig-s42: https://wandb.ai/leonardo666-tsinghua-university/small-vlm/runs/8d882d84f4563406
    n-none-s43: https://wandb.ai/leonardo666-tsinghua-university/small-vlm/runs/8ca4ae4b0558e170
    n-none-s42: https://wandb.ai/leonardo666-tsinghua-university/small-vlm/runs/c7debd5dba4a5b74
    x-sig-s43: https://wandb.ai/leonardo666-tsinghua-university/small-vlm/runs/135380642aa4f5c3
  report:
tldr:
  question: Is the native-versus-encoder gap mostly visual prior, with little interface cost?
  answer: 'No: the distilled interface term is large on the primary COCO caption NLL (-0.2942), exceeding twice the seed spread; visual prior and teacher fidelity also matter.'
  meaning: Retain the reading/interface hypothesis under this matched recipe. The tower arms still have an extra visual pre-pass; this does not isolate topology from depth or compute.
  needs_decision:
  progress: All 10 original trainings, 60 GPU evals, 30 complete judge passes, 50 checkpoint returns and final summaries collected; 10 W&B runs finished; zero active PR50 jobs. Results await captain review.
  setup:
    Training: 5 arms x seeds 42/43, 22667 steps, original shared-FFN and fp32-master/bf16-autocast contract
    Evaluation: COCO1000, ReCap256, CAP300 greedy max_new_tokens=2048; 3 judge passes per run
    Statistics: Original eval_stats.py decide, 10000 paired image bootstrap draws and two-level CAPEval bootstrap, seed 20261014; matched seeds 42/43
    Compute: Merlin H100; original training checkpoints and NAS outputs preserved
---

# [P1a] E1.1 0.6B interface x visual-prior factorial

**Phase 1a, approved in the design report's section 14 (decisions 1, 2 and 5).**
It launches after the Phase-0 external validation passes (replay inside the band, throughput measured) and the captain approves this issue.
Runs on the external cluster (runner `seed`); the Linear issue carries `runner:seed`.
Every arm of the comparison runs on that cluster with one slice shape.
Before approval it needs a PR from its `exp/*` branch once the code it names has landed on main, and the runner's smoke evidence on that PR.
Design report: `/gpfs/projects/krishna/jiaweigu/firstmate/data/svlm-paper-exp-design/report.md` (sections cited below); summary: <https://linear.app/leonardo6/document/how-native-are-native-vlms-training-campaign-design-summary-a1125cf6377d>.

## Question and hypothesis

H\*: most of the native-vs-encoder gap at our scale is the visual prior; the in-backbone connection costs little once training is numerically sound.
The fp32 evidence points that way (native ARM-E and external ARM-E show the same ReCap image use, +0.250 vs +0.257, while raw-patch native and SigLIP2 differ by 3x), but none of those comparisons is matched (bf16 language model in the external arm, fp32 tower, 25% fewer images; report section 4).
This factorial is the matched test, with two seeds to measure Stage-2 run-to-run noise for the first time.
It also carries the external-baseline rerun the captain approved (section 14 decision 2, open call SMA-2) as X-dist and X-sig.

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
| External interface        | tower output -> 2-layer MLP connector -> language model input; tower, connector and language model all trainable; the ARM-E towers (X-none, X-dist) run the language model's own FFN                                                                                                                                                                              |
| Prompt contract           | plain caption template, EOS terminal, no read token (the ARM-E contract)                                                                                                                                                                                                                                                                                          |
| Throughput levers         | default throughput levers on, `compile_decoder_layers` off, never toggled mid-run                                                                                                                                                                                                                                                                                 |
| Environment               | the `small-vlm-t214` lock (torch 2.14.1, transformers 5.19.0) built from `uv.lock`                                                                                                                                                                                                                                                                                |
| Checkpoints               | milestones outside rotation at 1k, 2.5k, 5k, 10k and 22,667 steps; the final checkpoint and the milestones go back to Azure with `checkpoint_return.py`                                                                                                                                                                                                           |
| Training dynamics         | N7: the COCO-1000 shuffled-image gap at every milestone (`eval_tier_a.sh --milestone`); per-layer text-to-image attention mass and the share of gradient norm on visual parameters are not logged by the current code (to be added, or measured on the returned milestones)                                                                                       |

Native rows apply to N-none and N-dist, the external interface to X-none, X-dist and X-sig.

### Arms

| Arm    | Interface                                                                                                                          | Visual prior and init                                                                                                                                                                                                                                                  | Trainable (fp32 masters)                                                                         | LR   | Teacher (compute)                       | Seeds  | Launcher arm / config            | GPU-h  |
| ------ | ---------------------------------------------------------------------------------------------------------------------------------- | ---------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- | ------------------------------------------------------------------------------------------------ | ---- | --------------------------------------- | ------ | -------------------------------- | ------ |
| N-none | inside the backbone: ARM-E (image rows use their own Q/K/V/O, shared FFN)                                                          | none: visual Q/K/V/O copied from the language weights, new linear stem (random, seeded)                                                                                                                                                                                | LM, visual Q/K/V/O (+176M), stem                                                                 | 2e-5 | none                                    | 42, 43 | `n-none` / `exp-campaign-n-none` | 2 x 11 |
| N-dist | inside the backbone: ARM-E                                                                                                         | ImageNet-distilled: Stage-1 ARM-E checkpoint `/gpfs/scrubbed/jiawei/vision-distill-stage1/campaign-siglip2-naflex-imagenet-10ep-arm-e-attn-copy/checkpoint-12520` (ARM-E attention-copy, ImageNet 10 epochs, fp32-trained, bf16-computed teacher: label-noise note B3) | LM, visual Q/K/V/O, stem                                                                         | 2e-5 | none (CE-only twin of the fp32 control) | 42, 43 | `n-dist` / `exp-campaign-n-dist` | 2 x 11 |
| X-none | external tower with the ARM-E student's architecture, running the LM's own FFN (`model.arm_e_shared_ffn`), + 2-layer MLP connector | none: tower attention copied from the language weights as in N-none, random connector                                                                                                                                                                                  | LM (FFN shared with the tower), tower visual Q/K/V/O (+176M), stem, readout and norms, connector | 2e-5 | none                                    | 42, 43 | `x-none` / `exp-campaign-x-none` | 2 x 12 |
| X-dist | external ARM-E tower (the Stage-1 student run as a separate tower), running the LM's own FFN, + MLP connector                      | ImageNet-distilled: the same Stage-1 checkpoint as N-dist, random connector                                                                                                                                                                                            | LM (FFN shared with the tower), tower visual Q/K/V/O (+176M), stem, readout and norms, connector | 2e-5 | none                                    | 42, 43 | `x-dist` / `exp-campaign-x-dist` | 2 x 12 |
| X-sig  | external SigLIP2-so400m-naflex tower + MLP connector                                                                               | pretrained SigLIP2 `google/siglip2-so400m-patch16-naflex` at `cc24074f717b612951c2dead130904ab9b65a81e`, random connector                                                                                                                                              | tower (about 400M), connector, LM                                                                | 2e-5 | none                                    | 42, 43 | `x-sig` / `exp-campaign-x-sig`   | 2 x 15 |

Everything not in the arm table is held fixed, including the data order per seed and the slice shape.
The ARM-E tower arms share the language model's FFN: each tower layer calls the FFN module of the language-model layer at the same depth (`model.arm_e_shared_ffn: true` in `exp-campaign-x-none` and `exp-campaign-x-dist`), so the tower has no private FFN and both paths train the one set of FFN weights.
Stage-1 kept the tower's FFN frozen at the Qwen3-0.6B weights the language model starts from, so sharing leaves X-dist's initial tower output unchanged, and X-none starts from the same weights either way.
The visual-specific trainable parameters are then matched between the native and tower arms: visual Q/K/V/O (176.2M) and the patch stem (0.8M) in all four, plus, in the tower arms, the 1024-to-1152 readout (1.2M), the connector (2.2M) and the tower's own RMSNorm gains (0.07M).
The norms are not shared: native image rows use the language model's norms, while the tower keeps its own copies, initialized to the same Qwen values.
Without sharing, each tower carried a private 28-layer FFN (264.2M trainable parameters) that the native arms do not have, which confounded both interface terms.
What still differs between the interfaces is where the image is processed (a separate 28-layer pre-pass whose output enters the language model as input embeddings, against image rows that evolve inside the language model's stream next to the text) and the extra depth and FLOPs of that pre-pass: image tokens pass through 56 layers in a tower arm and 28 in a native arm.
X-sig's SigLIP2 tower has its own parameters (about 400M) and is not matched, so the Results report trainable parameters, decoder FLOPs and total FLOPs per arm.
References without new cost, reported but not part of the comparison: the fp32 ARM-E control (retention on) and the fp32 direct pair (read-token contract).
22,667 steps is the length of every existing fp32 reference, so the factorial lands on the same exposure as the evidence it tests.

### Evaluation and decision rule

| Setting               | Value                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                |
| --------------------- | ---------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| Checkpoints evaluated | the final checkpoint of every run with the full tier-A suite; the milestones with the `--milestone` subset (COCO-1000 and ReCap-256)                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                 |
| Metrics               | with `devtools/eval_tier_a.sh` (summary in `tier_a.json`): COCO-1000 caption-token NLL with shuffle and blank gaps (with-EOS numbers kept for the appendix), ReCap-256 image-use gaps (text-only, gray, shuffled), CAPEval C / P / yes-rate; added by later svlm-campaign-eval-code increments and run on the returned checkpoints from the commit that adds them (recorded in the Log): ImageNet attentive probe per layer and 100-class nearest-centroid probe, POPE object statements (AUROC of the image-conditional log-likelihood ratio), SugarCrepe, zero-shot ImageNet-100 by caption likelihood, geometry (N3 CKA and mutual k-NN, PT5 cosine dispersion, effective dimension, norm spread) |
| CAPEval               | 300 images, `max_new_tokens=2048`, greedy, three judge passes; report the mean, the pass-to-pass spread, captions at the cap and looping captions per arm                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                            |
| Primary metric        | COCO-1000 caption-token NLL on the correct image; key secondaries: COCO-1000 caption-token shuffled-minus-correct gap, ReCap-256 shuffled-minus-image gap, CAPEval P and C                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                           |
| Decision rule         | Gap decomposition per metric (seed means): prior term N-dist - N-none; interface terms X-dist - N-dist and X-none - N-none; teacher-fidelity term X-sig - X-dist. H\* holds when X-dist - N-dist is within two seed spreads while X-sig - X-dist is large; then Gate A funds PT3/PT7, D2.2, D2.3 (if N3 favoured language-aligned targets), D2.5, D2.7 and N6, and Sections 4.3-5 are rewritten around the visual prior. A large X-dist - N-dist keeps the reading story and moves N4, D2.8 (with PT6), D2.6 and D2.4 up. X-none much better than N-none says a separate visual stack optimizes better even without a prior. Differences inside seed noise add seeds before anything else.           |
| Statistics            | paired image-level bootstrap (10,000 draws) for every arm difference, two-level for CAPEval (images, then one of the three judge passes); a difference counts only when its CI excludes zero and it exceeds twice the seed spread, and a third seed is added when it falls between one and two seed spreads                                                                                                                                                                                                                                                                                                                                                                                          |

### Cost and placement

| Setting | Value                                                                                           |
| ------- | ----------------------------------------------------------------------------------------------- |
| GPU-h   | about 122 for training (11-15 per run), measured rates from the Phase-0 benchmark replace these |
| Wall    | 2.5-4 h with all 10 runs in parallel (40 of the 64 GPUs)                                        |
| Where   | external cluster, runner `seed`, all on 4-GPU slices                                            |

### Open settings for review

- The 0.6B N-dist / X-dist Stage-1 checkpoint is the existing one (bf16-computed teacher), as the captain decided (section 14 decision 4); new Stage-1 runs use an fp32 teacher.
- Connectors start random here; PORTAL-initialized connectors are tested separately in PT1.

### Code status

Pieces marked TBD-in-code are not committed yet; pieces on a sibling branch are named as committed there, and the spec is checked against main before its PR opens.

| Piece                                                                                                                                 | Owner                                              | Status                                                                          |
| ------------------------------------------------------------------------------------------------------------------------------------- | -------------------------------------------------- | ------------------------------------------------------------------------------- |
| arm configs `exp-campaign-<arm>` and launcher `uv run --no-sync python devtools/campaign.py submit` (`devtools/train_campaign.slurm`) | svlm-campaign-train-code                           | on main (b055fde); the shared FFN of `x-none` and `x-dist` is on this PR branch |
| N7 training-dynamics logging                                                                                                          | svlm-campaign-train-code / svlm-campaign-eval-code | not in the committed code: attention mass and gradient share are not logged yet |
| tier-A evaluation `devtools/eval_tier_a.sh` and three judge passes                                                                    | svlm-campaign-eval-code                            | on main (6b8e06b)                                                               |
| `experiments.py collect`, `checkpoint_return.py`                                                                                      | exists                                             | main                                                                            |

## Run

### X-sig42 and X-none42 scores and milestone closeout complete, 2026-10-16 23:37 UTC

Ten original score workers (final22667 plus milestones1000/2500/5000/10000 for each group) are terminal passed/phase-completed/exit0/child0, with native finished4 observed at23:33–34 UTC. All90 original public worker/output files passed SHA256 transfer checks, original COCO1000/ReCap256 row counts and finite-value checks. Their raw outputs are archived in the corresponding `setup/evidence/post-eval-<name>-scores-a01/` and `post-eval-<name>-milestone-<step>-a01/` directories. No original GPU evaluation was repeated.

Two new once-only CPU controllers validated the original frozen source `b0506857a3a69281c07dd5e15af4f7dba805b4f5`, approved core and all five original score receipts before running the original four-milestone `eval_stats.py summarize` and `experiments.collect`:

- `x-sig-s42`: controller PID859214, invoked at 2026-10-16T23:35:53.619732+00:00; completed at 2026-10-16T23:36:12.448370+00:00, passed/exit0. Verification SHA `81f087ae7a5dc60bcf5518aeaa0aba67af3d2d56870258b69e52c146cb9783f5`.
- `x-none-s42`: controller PID859215, invoked at 2026-10-16T23:35:53.621887+00:00; completed at 2026-10-16T23:36:11.857684+00:00, passed/exit0. Verification SHA `4ecca7876d58f802a24c3e77d1ebacf19a6895fa25363ec55b556858936904eb`.

Both controllers are consumed and terminal; never invoke them again (including `--validate`), poll their PIDs, or repeat summaries/collects. Their98 original public result/control files (1,324,312 stored bytes) passed SSH hashes and original collect decompression hashes. Results and confidence intervals are in `results/x-{sig,none}-s42-{1000,2500,5000,10000}/`; controller evidence is in `setup/evidence/post-eval-<name>-milestones-closeout-a01/`. Zero GPU reruns and zero judge calls.

All35 original score workers observed so far are now terminal, and seven groups have their original milestone summaries/collects. Only seven submitted caption jobs remained nonterminal at23:33–34; all had verified301-file inputs and no output/completion receipt. They alone remain in the current GPU monitor until actual new seed43 submission receipts appear. All original training jobs are terminal and excluded. Five train-return CPU closeouts remain active; the three seed43 release controllers are consumed and still wait for their own verification/collect. PR51 remains unsubmitted because X-sig43 required parent file verification was not yet complete at23:33. No three-pass judge has started.

To stay within the unchanged25MiB experiment cap, the previously verified N-dist42 run-root full-precision state (2,398,896 compressed bytes) is also retained in its original NAS result and a complete local copy under `/tmp/small-vlm-pr50-retained-results-20261016T2338Z/n-dist-s42/`. `results/n-dist-s42/retained-artifacts.json` now indexes all seven retained state/tokenizer files, with original source, size and SHA256; the original collect manifest remains in Git. Original compressed and decompressed hashes were rechecked before retaining the copy. No NAS file was removed and no collect/upload was repeated.

### All original training completed; N-none returns verified, 2026-10-16 23:25 UTC

All ten original factorial training runs now have actual completed/phase-completed/exit0/child0 receipts. The final run, X-none seed43, ended at 23:13:51.851798 UTC and was native finished4 at 23:23:24 UTC. Its original 22,667 loss/gradient rows are ordered, unique and finite; final loss/gradient are 1.468982219696045 / 1.6942975521087646, samples 1,280,694 and input tokens 783,823,235. The original fp32-master/bf16-autocast contract, five checkpoint global-step/world4 markers and optimizer/scheduler/RNG/Energon presence passed. All 14 original public worker artifact hashes and 16 transferred originals passed validation. No original training job remains in native polling, and none was resubmitted. Completion SHA: `244f420e142d26f18ee8808b86b8be41740940e045975c7e51aa6ce62a946676`.

X-none43's identity-bound CPU closeout was invoked once at 23:24:51 UTC (PID855803), after its unchanged validation algorithm passed. The controller is consumed, including validation mode; its original requested-file hashing, collect and Azure return are underway. Its separate six-job evaluation release was invoked once at 23:28:11 UTC (PID856677), after source/manifests/core/clean validation passed at frozen commit `453c5bffa7f2a16b5aaac5cdf781fbbfb0992a1a`. The 33,380,632-byte source bundle SHA is `d95df8435d7a6a7e971c47d7510b8d26bb056cd6e4b546f7c5e6ad29e60792a5`; controller SHA is `40e838c5cfbcbb7a4253da49bde18a2c220b97101fd9b8caa91c5fd0cbe3cefd`. This controller is consumed and must not be rerun, including validation mode or manual duplicate submissions. It waits up to 7200 seconds for this run's original verification and collect before six original evaluation submissions. No X-none43 evaluation job has yet been claimed. Evidence: `setup/evidence/post-train-x-none-s43-a01/`.

Both N-none original CPU returns passed/exit0 and exited: seed42 at 23:12:57.194071 UTC, seed43 at 23:12:40.850275 UTC. Each returns five original checkpoints without optimizer: seed42 50 files / 15,540,551,007 bytes, seed43 50 files / 15,540,550,882 bytes. Original upload plus complete blob readback took 2777.899 and 2744.256 seconds respectively. Ten public return originals passed SSH hashes; independent validation matched every inventory/blob path/size/SHA/current NAS mtime, collect manifest and frozen source. The two original PIDs818122/818139 are terminal and excluded from polling; no hash, collect, upload or controller was repeated. `full_state_presence_verified=true` and `full_state_bytes_hashed=false`: optimizer/RNG bytes are not claimed verified. Evidence is in each `return-complete/independent-validation.json`; records are `results/n-none-s{42,43}/checkpoints.json`. Five training groups now have complete original Azure returns.

At the 23:23 observations, all 17 submitted nonterminal evaluations remained native running with verified inputs (seven caption jobs: 301 benchmark files each; ten score jobs: 1259 each), with no output or completion receipts. The 25 previously completed score workers and five completed milestone summaries/collects remain terminal. No three-pass judge has started. X-sig43 and X-dist43 original training-verification/collect receipts remained pending in their already consumed CPU/release controllers. PR51 therefore remains unsubmitted while required parent evidence completes. All original checkpoints, runs and result clones are retained. PR50 remains running pending complete final captions/judge/statistics, remaining returns, W&B checks and the original two-seed comparison.

### Continued original training/evaluation closeout, 2026-10-16 23:09 UTC

The two new seed43 evaluation release sources were frozen at `16f654894c5d3df8e133bb6053e1398bd4b10559` with unchanged approved core, exact source/manifest hashes and clean checkouts. Both read-only prevalidations passed with training_ready=false; the original 32,337,813-byte source bundle SHA is `60f1a5d4b1a2bdf9c950abe3e1b75926a0422e5090992b996d61d8e7c208a2fd`. x-sig-s43: evaluation release PID852436, invoked once at 2026-10-16T23:12:44.201119+00:00, controller SHA `e269b859b56a5ecc67da54a2dc8ba13aeb828f501920e6cdd8ea1eebeefb5b25`; x-dist-s43: evaluation release PID852471, invoked once at 2026-10-16T23:12:53.188609+00:00, controller SHA `eb5793d473b06e590f5c34600f5ab9ffe24cc3b6978191f5f7022e8a4e83bd2f`. Both controllers are now consumed, waiting up to the original 7200 seconds for their own training-verification and collect before exactly six original submissions. They must not be reinvoked (including --validate) or bypassed by manual submission; no seed43 evaluation job is claimed without its actual submission receipt. Public invocation/source receipts are in each post-train evidence directory.

X-sig seed43 reached original training terminal completed/exit0/child0 at 22:54:33 UTC, with all 22,667 loss/gradient rows ordered, unique and finite. Its final loss/gradient were 1.2268648147583008 / 2.3727378845214844, samples 1,280,694 and input tokens 783,823,235. Four-rank checkpoint markers, fp32 trainable master weights/bf16 autocast and required optimizer/scheduler/RNG/Energon state presence passed. All 14 original public worker artifact hashes and 16 transferred originals passed validation. Its new identity-bound CPU closeout was invoked once at 23:06:24 UTC (PID850089); requested-file verification, collect and return continue in that one controller. The controller is consumed and must not be invoked again. X-dist seed43 also has an original completed/exit0/child0 wrapper (ended 23:06:35 UTC) and native finished4 at the 23:07:32 UTC observation; all original 22,667 ordered finite loss/gradient rows, four-rank markers, precision and required full-state presence passed, as did all 14 public artifact hashes and 16 transferred files. Its unique CPU closeout was invoked once at 23:09:11 UTC (PID851529), with requested-file verification/collect/return pending. Final loss/gradient were 1.3708043098449707 / 1.77926766872406, samples 1,280,694 and tokens 783,823,235. X-none seed43 is the only original training run still nonterminal in that observation (22,210 / 22,667). These observations do not establish a complete experiment result.

N-dist seed43's original checkpoint return completed at 22:56:47 UTC, passed/exit0: 50 files / 15,540,557,560 bytes across the original five checkpoints without optimizer. Original upload plus complete Azure blob readback took 2682.938 seconds. The independent validation matched every original inventory entry and blob path, size, SHA and current NAS mtime, collect manifest and frozen training source. Completion SHA `41e68ca6da1fe56167a65e3fe55b5a3b1b54cd56f881c39b2ef48884a88e99b1`; return-verified SHA `b0092cf64310d7db5c692c231d510c8bead381cf08770ae2249796d3d4ab281e`. Original records are in `results/n-dist-s43/checkpoints.json` and `setup/evidence/post-train-n-dist-s43-a01/return-complete/`. No repeat hash/collect/upload was run. Full optimizer/RNG state presence was checked, not full state bytes. This is the third completed original train-return closeout; its exited PID812201 is excluded from polling.

Eight further original score workers passed: N-none seed42 milestones 1000/5000/10000, and N-none seed43 final plus all four milestones. Their 72 public original worker/output files passed exact transfer hashes, COCO1000/ReCap256 counts and all numeric finite checks. All 25 original score terminals are now excluded from native polling. Two new once-only CPU controllers completed N-none seeds42/43 original four-milestone summaries and collects at 23:06:27–28 UTC. The unchanged `eval_stats.py summarize` and `experiments.collect` produced 98 public files / 1,482,303 stored bytes; transfer and original collect decompression hashes passed. The two controllers (PIDs848865/848866) are consumed and terminal: no further invocation or polling. Zero GPU reruns and zero judge calls. Results and original confidence intervals are in `results/n-none-s{42,43}-{1000,2500,5000,10000}/`.

The existing X-sig42 and X-none42 CPU closeouts completed original requested-file verification and collect, and their original release controllers each submitted all six tier-A jobs exactly once. X-sig42 verified 45 files / 20,299,357,619 bytes; X-none42 verified 45 files / 19,133,463,969 bytes. Twelve actual new job IDs are registered above. Their 82 original release/result files passed transfer hashes, original collect decompression hashes and checkpoint metadata checks. The completed release PIDs839118/839147 are excluded from polling. Their CPU upload/readback stages remain pending; new queued/running entries are not evaluation results. Five older captions jobs still have no terminal output, so no original three-pass judge has been started.

Original NAS files are retained. To comply with the unchanged 25 MiB experiment cap, each new X-sig42/X-none42 result set retains seven large full-precision state/tokenizer files outside Git with exact source/size/SHA indices in `retained-artifacts.json`; their verified local copies are under `/tmp/small-vlm-pr50-retained-results-20261016T2308Z/`. Six already-verified duplicate N-dist42 checkpoint-state/tokenizer files (6,441,551 bytes) are retained similarly; its run-root full-precision state stays committed. No NAS removal or repeated collect occurred. A local broad source-string check caught the old arm only in a new release controller docstring; it was corrected and source hashes refreshed before freeze/invocation, with no experiment or controller retry.

PR51's four parent runs now have actual final terminals, but the latest parent's original checkpoint byte audit remains pending. No PR51 job has been submitted. PR50 remains running pending complete returns, final captions/judge/statistics, W&B checks and the original two-seed comparisons. Scientific parameters, approved core and frozen sources are unchanged.

### Verified checkpoint returns and N-dist milestone summaries, 2026-10-16 22:55 UTC

The original X-dist seed42 and N-dist seed42 CPU closeouts completed with `passed` / exit 0 at 22:49:43 and 22:47:43 UTC respectively. X-dist returned 45 files / 19,133,463,436 bytes; N-dist returned 50 files / 15,540,555,541 bytes. Both cover the original five checkpoints (1000, 2500, 5000, 10000, 22667) without optimizer. Original upload plus full Azure blob readback took 3552.400 and 2903.316 seconds respectively. Independent checks matched the original return records to every inventory path, SHA256, byte size and current NAS modification time, the original collect manifests, and the clean frozen training source. Completion hashes are `61ada57b52d5c78a4ffc6a912a586b49bbfc4217dd2cc64d4bc402a4e16de382` and `3810dde4cfc529ba3dbefe3647e0134c726daed032670fb7abd64fea1ffa7232`. The two CPU PIDs have exited and are excluded from future polling. There was no repeated upload, collect or training. Original return records are `results/{x-dist,n-dist}-s42/checkpoints.json`, with public completion/return receipts and independent audits under each `setup/evidence/post-train-<name>-a01/return-complete/`. Full optimizer/RNG state presence was verified; those state bytes were not included in this no-optimizer return audit.

Nine additional original GPU score jobs reached passed/phase-completed/exit0/child0: N-dist seed42 milestones 2500 and 10000; N-dist seed43 final scores and all four milestones; N-none seed42 final scores and milestone 2500. All 81 original public worker/output files were transferred with exact hashes. Every output retains all 1000 COCO and 256 ReCap rows with finite numerical values. These nine jobs are excluded from native polling, bringing the recorded score terminals to 17. Their raw evidence is in the corresponding `setup/evidence/post-eval-<name>-scores-a01/` or `post-eval-<name>-milestone-<step>-a01/` directories. Final scores remain pending complete captions and the three original judge passes before final collection.

Both N-dist groups now have all four milestone scores. Two new identity-bound CPU controllers were invoked exactly once at 22:54:24 UTC: seed42 PID843604 and seed43 PID843605. They used the unchanged original `eval_stats.py summarize` and `experiments.collect` with their original frozen evaluation sources and independent results directories. Both completed at 22:54:43–44 with passed/exit0, all four summaries and collects, zero GPU reruns and zero judge calls. These controllers are consumed and must not be invoked or polled again. Their 98 public result/control files (1,482,516 stored bytes) passed SSH transfer hashes and original collect decompression/hash validation. Results are `results/n-dist-s{42,43}-{1000,2500,5000,10000}/`; receipts and validation are `setup/evidence/post-eval-n-dist-s{42,43}-milestones-closeout-a01/`.

To retain headroom under the unchanged 25 MiB experiment cap, six previously verified X-dist seed42 duplicate checkpoint-state/tokenizer files (6,436,155 stored bytes) are indexed in `results/x-dist-s42/retained-artifacts.json`. Their full original compressed and decompressed bytes were checked before retention outside Git; both NAS originals and local copies remain, and the full-precision run-root trainer state remains committed. No source data was deleted or recollected.

At the 22:51–52 observations, seven original training runs were terminal and the remaining three were active (X-dist43 step 21595, X-none43 step 21000, X-sig43 step 22437, each of 22667). Thirteen submitted evaluations remained nonterminal, including all five captions jobs; no three-pass judge had been started. Five train-return closeouts remained active, including the original X-sig42/X-none42 byte verification and their consumed evaluation-release waiters. PR50 remains running. PR51 still requires the X-sig43 final and the original full parent validation; no PR51 job exists. Original protocol, approved core, frozen sources and labels remain unchanged.

### Verified score outputs and N-dist43 evaluation release, 2026-10-16 22:24 UTC

X-dist seed42's original final-score worker and all four milestone-score workers completed with `passed`, phase `completed`, exit 0 and child exit 0. Final scores ended at 22:17:24 UTC; milestone 1000/10000 at 22:19:16 and 2500/5000 at 22:19:40. Each output contains the original 1,000 COCO rows and 256 ReCap rows, with finite numerical values. All five workers' original public artifact hashes and all fifteen score-output file hashes were independently verified. At the 22:19 native snapshot, final/1000/10000 were finished; 2500/5000 still showed running immediately before their completion receipts appeared. All five wrapper-terminal jobs have left native polling. Captions had verified inputs but no completion at that observation, so final CAPEval, its three judge passes and the final tier-A summary remain pending.

A separate, once-only CPU controller invoked at 22:23:20 UTC (PID827065) ran the unchanged `eval_stats.py summarize` and original `experiments.collect` for the four completed milestones in an independent results directory. It completed at 22:23:36 UTC with exit 0, all four summaries and collects passed, zero GPU reruns and zero judge calls. This controller is consumed and must not be invoked or polled again. The 81 original public worker/control/output/result files (849,054 stored bytes) were transferred by SSH and individually hash-verified; all milestone collect files also match their original decompressed hashes. Evidence: `setup/evidence/post-eval-x-dist-s42-scores-a01/`; milestone results: `results/x-dist-s42-{1000,2500,5000,10000}/`. Final score files are retained in the evidence directory until the full final evaluation is ready for collect.

N-dist seed43's existing CPU controller completed verification of the requested files from all five checkpoints: 50 files / 15,540,557,560 bytes, audit SHA256 `e197b5f9271f7d809ac34390b305eb4674d70f24935ab533c75f94a394adac34`. Original train collect passed (receipt SHA256 `3174c659504562cdbf5d70f418e90efc1da0c67d1f8865bb380f7be9328ebb1b`). The consumed release controller then submitted its six original evaluations at 22:12:12–33 UTC, with six actual unique job IDs listed above, source `4fa6c3570e221ee5c1c827f0319f6635103f3dbe`, and batch SHA256 `128e0801f38097897cb3f669f60172a07e20b6633577c09dff9a595f27365c77`. Its release PID813083 is no longer polled. The new allowlisted observation shows four native running and two queued; only final scores had a worker start, and no group had input or output completion at that observation. No N-dist43 evaluation pass is claimed.

N-dist43's 26 collected result/metadata files and 16 release receipts (8,921,505 stored bytes) were transferred and verified against all fourteen original collect entries and ten checkpoint metadata hashes. To respect the existing 25 MiB per-experiment Git cap, six large duplicate metadata/tokenizer files remain at their original NAS locations and a separately verified local retained copy, indexed in `results/n-dist-s43/retained-artifacts.json`; no NAS file was removed. The complete full-precision run-root trainer state remains in Git, while the original collect manifest and all source hashes are preserved. This is an archive storage choice, not a collect retry or a change to training evidence.

At 22:19, all five train-return CPU controllers were alive without final return/completion receipts; X-dist42 and both N-dist groups had train collect, while both N-none groups were still awaiting verification/collect. PR50 remains running with five training terminals, five unfinished original training jobs and thirteen nonterminal submitted evaluation jobs after removing these five score workers. PR51 still waits for both X-sig parent finals and the original parent validation. All checkpoint return, remaining evaluation, judge, W&B and final scientific acceptance requirements remain unchanged.

### N-none evaluation release controllers invoked once (2026-10-16 22:10 UTC)

The two N-none evaluation sources are frozen at `63fe3afa935b706d3bdacb873bfb332014284167` in separate seed42/seed43 launch clones. Both passed source, manifest, unchanged-core and clean-checkout validation with `training_ready: false`. The source bundle transfer was verified byte-for-byte (11,048,780 bytes; SHA256 `3d297ac2b0805ef65fade1f4ffcb36f1e14ac6111be9ac3c8c5edf6581ba52dc`). The seed42 release controller was invoked once at 22:09:35 UTC (PID822782), and seed43 once at 22:09:42 UTC (PID822807). Both external exclusive markers and original batch invocation receipts are archived; these controllers are consumed and must not be rerun, including validation mode. Each waits up to two hours for its own complete return-file byte verification and train collect before submitting the six original evaluations. No N-none evaluation job ID is claimed yet.

At 22:07:59 UTC, all five existing CPU closeouts were alive: X-dist42 and N-dist42 were awaiting verified Azure returns, while N-dist43 and both N-none groups had no complete byte-verification or collect receipt yet. No final CPU completion was present. PR50 remains running, all five unfinished original training jobs remain in the polling set, and PR51 remains unlaunched. Original three judge passes and statistical summaries still require the actual evaluation outputs. All original runs, checkpoints, partial results clones and private logs remain on NAS.

### N-none seeds42/43 training completed; N-dist seed42 evaluation released (2026-10-16 22:06 UTC)

Both original N-none training jobs completed all 22,667 updates with exit0/child0, then reached native finished/status4 at the 22:02:28–31 UTC observation. Each original completion binds fourteen worker artifacts, whose hashes passed read-only validation. Each checkpoint-22667 trainer state contains exactly 22,667 ordered, unique and finite loss/gradient rows. The fp32 master/bf16 autocast contract, all five checkpoint markers and optimizer/scheduler/RNG/Energon presence passed. This is training completion; checkpoint return and evaluation remain unfinished.

| Arm / seed  | Job                | Completion UTC                   | Final loss         | Final gradient norm | Samples | Input tokens |
| ----------- | ------------------ | -------------------------------- | ------------------ | ------------------- | ------- | ------------ |
| N-none / 42 | `33476f9fe23e5d6c` | 2026-10-16T22:01:54.074796+00:00 | 1.3974719047546387 | 1.7408429384231567  | 1279113 | 783757445    |
| N-none / 43 | `8b6da01c960ecc6c` | 2026-10-16T22:01:48.746004+00:00 | 1.4370863437652588 | 1.7300602197647095  | 1280694 | 783823235    |

The two independent CPU closeouts were invoked once at 22:04:24 UTC (seed42, PID818122) and 22:04:31 UTC (seed43, PID818139). Both invocations are consumed. They preserve the original five-checkpoint return selection without optimizer, complete byte verification of those requested files, original train collect and verified Azure return. Six original tier-A evaluations per group are prepared here with separate immutable-source paths and release controllers; these controllers have not yet been invoked at this source commit. They wait for each group's complete return-file byte verification and collect. No new training, scientific change or retry was introduced. Evidence: `setup/evidence/post-train-n-none-s42-a01/` and `post-train-n-none-s43-a01/`.

N-dist seed42's original CPU controller completed return-file byte verification (50 files / 15,540,555,541 bytes; SHA256 `21ad2f9bc8c68ff1fe7a7ecdb970ee538750b70d14c616e925d2f720c2766573`) and original train collect. Its existing release controller then submitted all six original evaluations at 21:59:30–51 UTC, from frozen source `61e55bc11b5cec9928b2a84e896ac2fb8d5457d2`, with six distinct actual job IDs now listed in `jobs:`. At 22:05:14–17 UTC, final scores was native running with a worker start; the other five were queued. None had input-verification, output or completion receipts. Native running is not evidence of evaluation completion. The original release and 26 collected result/metadata files were transferred with matching hashes; all fourteen collect entries and ten checkpoint metadata files match their original source hashes. Root and checkpoint trainer states were each validated against their own source, preserving the root's terminal-summary row.

X-dist seed42's six eval workers had started by 22:01, with no input-verification/output/completion receipts then. Its Azure return and N-dist seed42's Azure return remain pending. N-dist seed43's original closeout and release continue independently. All consumed controllers and existing frozen sources remain untouched. PR50 has **5/10 actual training completions**, with five other original training jobs still active at 22:01. PR51 still waits for both X-sig finals and complete parent evidence; no PR51 job exists.

### X-dist seed42 tier-A released; N-dist seed43 release controller invoked (2026-10-16 21:52 UTC)

X-dist seed42 completed its full-byte verification of all five original checkpoint return inventories: 45 files / 19133463436 bytes, with audit SHA256 `97a3ec65ad778b3815b524a3c6ebd89834c9b57acd2bcc9e7ac06bc88fac0cbd`. Original train collect then completed with exit 0. This verifies the requested return files; optimizer/scheduler/RNG/Energon presence is separately verified, and their full bytes were not hashed by this audit. Azure return and final CPU completion remain pending.

The original single-use release controller submitted exactly six tier-A GPU jobs at 21:50:43–21:51:04 UTC from frozen source `cd42d7fa66c613ad969af0f3867596d469e47a0a`. Each submission returned exit 0 and a unique job ID, now listed in `jobs:`. At 21:52:08–10 UTC all six were native queued/status3, with no worker start or completion. The original final scores, final 300-image captions and four milestone-score protocols are unchanged; no evaluation pass or scientific result is yet claimed. Readiness, batch completion, all twelve submission/attempt receipts and allowlisted native observations are archived in `setup/evidence/post-train-x-dist-s42-a01/release/`. The original 25 train-collect and checkpoint-metadata files (8,880,209 stored bytes) were transferred with matching SHA256; decompressed metadata also matches the original checkpoint inventories and collect manifest. Both the checkpoint state and the run-root state are preserved, including the latter's extra terminal summary row. A local assertion initially compared those two distinct source states; correcting the comparison to each original source passed all checks, with zero collect/upload/training retries.

N-dist seed43's separate evaluation source is frozen at `4fa6c3570e221ee5c1c827f0319f6635103f3dbe`. Source/manifests/core/clean validation passed with training_ready=false. Its release controller was invoked once at 2026-10-16T21:51:40.999374+00:00 (PID813083), and is consumed. It waits for its own complete byte verification and collect before submitting its six original evaluations, with the same two-hour bound. At 21:51:15 the N-dist seed42 and seed43 CPU controllers were still active without verification/collect/return/completion receipts. No evaluation job for either N-dist group is yet claimed.

### N-dist seed43 training completed; separate closeout invoked (2026-10-16 21:49 UTC)

N-dist seed43 (job `ac73e8d172e42d7f`, trial 303741522) completed at 2026-10-16T21:38:28.524014+00:00, with completed/exit0/child0 and native finished/status4 observed at 21:47:21 UTC. Its completion SHA256 is `cc432589b266c4315051bb2d5901364559872a250fa4fcf4c9eb4e2daba71111`. All fourteen original worker artifacts matched their recorded hashes. The full-precision trainer state contains exactly 22,667 ordered, finite loss/gradient rows; final loss is 1.4043095111846924, gradient norm 1.7054624557495117, samples 1280694, and input tokens 783823235. The fp32-master/bf16-compute contract and all five checkpoint markers (1000/2500/5000/10000/22667, world4) passed the original checks. Full optimizer/scheduler/RNG/Energon state remains present on NAS.

The separate once-only CPU closeout was invoked at 2026-10-16T21:49:18.579317+00:00 (PID812201) after read-only validation. It is consumed. Full return-file byte verification, original train collect and all original Azure checkpoint returns remain pending. Its six original tier-A GPU evaluations are prepared with identical settings and a separate release controller, which has not been invoked at this source commit; it can release them only after the complete verification and collect receipts. No GPU evaluation or full experiment result is claimed here.

At 21:47, the other seven training jobs remained native running with no completion. PR50 has 3/10 actual training completions, while PR51 still waits for both X-sig finals and complete parent verification. No PR51 job, scientific change, extra training or retry was introduced. Original core and all existing frozen clones remain unchanged. Evidence: `setup/evidence/post-train-n-dist-s43-a01/`.

### Both evaluation release controllers invoked once (2026-10-16 21:41 UTC)

N-dist seed42's separate tier-A source is frozen at `61e55bc11b5cec9928b2a84e896ac2fb8d5457d2`. Source/manifests/core/clean validation passed with `training_ready: false`, and its single-use release controller was then invoked (PID810163). Like the X-dist controller (PID807531), it waits up to two hours for its own full checkpoint byte verification and original train collect before submitting its six original GPU evaluation jobs. The two CPU closeouts (PID801790 and PID809152) were still active in byte verification at 21:40:56 UTC, with no collect, return or completion receipt. No GPU evaluation is claimed as submitted from these waiting controllers; their actual submission receipts will determine that state. All four controllers are consumed and must not be re-run.

### Two formal training completions; post-training controllers active (2026-10-16 21:38 UTC)

N-dist seed42 (`58d8658890d74def`) also completed at 21:31:10 UTC, with completed/exit0/child0 and native finished/status4 observed at 21:35:49 UTC. Its original 22,667 ordered loss/gradient rows are all finite; final loss is 1.3654325008392334 and gradient norm 1.7184903621673584. It reports 1,279,113 samples and 783,757,445 input tokens. All five checkpoint markers have matching global step and world4, and the fp32 master / bf16 compute contract remains intact. Its separate CPU closeout was invoked once (PID809152) after read-only validation of the original fourteen worker artifact hashes and these training checks. Full checkpoint byte verification, original collect and Azure returns are pending.

The X-dist seed42 CPU closeout (PID801790) remains in checkpoint byte verification. Its independent tier-A source is frozen at `cd42d7fa66c613ad969af0f3867596d469e47a0a`; source/manifests/core/clean validation passed. The single-use release controller (PID807531, invoked 21:35:42 UTC) is waiting for verified training files and the original train collect, with a two-hour bound. Only then can it submit the six prepared GPU evaluations. It must not be invoked again. The matching six N-dist seed42 tier-A manifests and a separate single-use release controller are also prepared, with the same training-verification/collect dependency; no N-dist evaluation has yet been submitted at this source commit.

The 21:35 observation found the remaining eight training jobs still native running with no completion receipt. PR51 has one actual parent final (N-dist seed42), still awaiting its byte verification and the other three finals. No PR51 job was submitted. PR50 remains running, with 2/10 training runs completed and the full scientific comparison still pending. All runs, full state, frozen clones and partial results remain preserved.

### First formal training completion and post-training handoff (2026-10-16 21:17 UTC)

X-dist seed42 (`69f17e0385cc6aec`) completed the original **22,667 steps** at 21:07:49 UTC; its worker receipt records completed/exit0/child0, and the native platform was finished/status4 at 21:17:13 UTC. The full-precision trainer state contains 22,667 ordered loss/gradient rows (steps 1 through 22,667, all finite), final loss 1.3347365856170654, gradient norm 1.7988649606704712, 1,279,113 samples seen and 783,757,445 input tokens. The fp32 trainable-master / bf16 autocast contract is unchanged. Checkpoint markers at 1k, 2.5k, 5k, 10k and 22,667 all record the matching step and world size four. These are training facts, not a completed factorial comparison.

A once-only CPU controller is verifying every original return file by full SHA256 before the original train collect and Azure return. It uses a separate results checkout and preserves the frozen training checkout. All five requested checkpoints return without optimizer state; full optimizer/scheduler/RNG/Energon files remain on NAS. The original upload tool verifies blob size and SHA256 by reading every uploaded blob back. Complete verification/return receipts are still pending at this handoff; no return success is inferred from the checkpoint markers.

The native tier-A adapter calls the unchanged approved `eval_tier_a.slurm`: final scores plus 300-image CAPEval (2048-token cap, greedy, MATH SDPA), and the four original milestone score jobs. Six 1-H100 manifests are prepared. A single finite release controller will submit them only after the real training verification and original train collect succeed; no evaluation has yet been submitted at this source commit. The original three judge passes and summaries follow successful captions/scores. The pinned input manifest verifies 1,560 files / 303,417,817 bytes, with original COCO image hashes, original ReCap hashes, and the fixed original 300-image CAPEval checklist. An initial read-only SSH input check exceeded 240 seconds; the bounded background check completed successfully in about 15 seconds. This caused zero GPU submissions, training retries, uploads or scientific changes.

At 21:26 UTC the other nine original training jobs still had native running/status8 and no completion receipt. N-dist/X-sig seeds42/43 have not yet supplied all four parent finals required by PR51. PR50 remains running; the result analysis, evaluations, judge passes and checkpoint returns are not yet complete. Evidence and single-use controllers are under `setup/evidence/post-train-x-dist-s42-a01/` and `setup/controllers/post-train/`.

### Actual a03 launch smoke and formal pilot (2026-10-16 16:13 UTC)

The pilot `69f17e0385cc6aec` published [pilot-ready.json](setup/evidence/a03/pilot-release/worker/pilot-ready.json) at **16:13:19 UTC**, bound to launch commit `f312b0d3cb4d1d304d0446a31b7d0443719c0906` and approved core `0b42da3877cccc7e6d3770793d2fc101b8dbf217`. Each of X-dist, X-none, N-dist, N-none and X-sig completed the original four optimizer steps on four ranks, with finite full-precision loss/gradient records and complete model, optimizer, scheduler, RNG and Energon checkpoint state. Their [training receipt](setup/evidence/a03/pilot-release/worker/launch-smoke-training.json) records every checkpoint-file hash; all five precision contracts contain only fp32 trainable master parameters and bf16 autocast compute.

The original X-dist four-image evaluation and one judge pass passed their unchanged validators: four scored COCO rows, four complete captions, four judged images and all 158 checklist items. The [evaluation receipt](setup/evidence/a03/pilot-release/worker/launch-smoke-evaluation.json) binds the outputs, and the [archive manifest](setup/evidence/a03/pilot-release/archive-manifest.json) records exact SSH-transferred public bytes. These are launch checks, not final scientific results. The read-only identity replay did not reproduce the old failure; its historical cause remains unresolved.

The same allocation then started the separate **22,667-step X-dist/seed42 formal run**. [Progress at 16:49:09 UTC](setup/evidence/a03/remainder-submit/pilot-progress-20261016T1649Z.json) reached **2,567 steps**, with complete four-rank checkpoint markers at 1,000, 2,000 and 2,500. No extra pilot allocation or second dataset copy was used. The [read-only verifier](setup/controllers/verify-pr50-pilot-a03.py) completed at **16:37:48 UTC**: [all 125 files, 50,803,895,702 bytes](setup/evidence/a03/pilot-release/pilot-verification-20261016T1614Z.json) matched their original hashes; the original pure evaluation/judge validators also passed without rerunning evaluation or judging. File sizes and modification times were checked again before submission.

### All ten formal training pairs submitted (2026-10-16 16:48 UTC)

The [remainder controller](setup/controllers/submit-pr50-remainder-a03.py) was pinned to the completed audit SHA `8955b86439e97e28c2ea54e67a56a0b4feddc3be1f1cd92b88b00650995be7af`, [reviewed](setup/evidence/a03/pilot-release/remainder-controller-final-review.json), and passed [read-only prevalidation](setup/evidence/a03/pilot-release/remainder-controller-prevalidation.json). It was invoked **once at 16:47:44 UTC** and submitted only the nine missing pairs, excluding the existing X-dist/seed42 pilot. [The batch completion](setup/evidence/a03/remainder-submit/batch-completion.json) records nine successful submissions and ten formal pairs in total. The controller has exited and is consumed; do not rerun it.

At the [16:48:48–16:49:08 UTC platform observation](setup/evidence/a03/remainder-submit/native-20261016T1649Z.json), all nine new jobs were **queued/status 3**, with no worker start or training evidence yet. Each requests 4 H100s on one worker, 32 CPUs and 512,000 MiB, then independently verifies its complete NAS-to-node-local corpus before running the original 22,667-step launcher. The original two seeds, GA2, 8,000 tokens/rank, fp32 master/bf16 compute, checkpoint returns and final/milestone evaluation protocol are unchanged.

| Arm / seed  | Job                | Trial       | State at observation                        |
| ----------- | ------------------ | ----------- | ------------------------------------------- |
| X-dist / 42 | `69f17e0385cc6aec` | `303739063` | Actual training, step 2,567; existing pilot |
| x-dist / 43 | `0b5d21e3cd5c1494` | `303741515` | Queued                                      |
| x-none / 42 | `d8f20bc7be5e0ee8` | `303741517` | Queued                                      |
| x-none / 43 | `8bd64fd6ed448c7a` | `303741520` | Queued                                      |
| n-dist / 42 | `58d8658890d74def` | `303741521` | Queued                                      |
| n-dist / 43 | `ac73e8d172e42d7f` | `303741522` | Queued                                      |
| n-none / 42 | `33476f9fe23e5d6c` | `303741523` | Queued                                      |
| n-none / 43 | `8b6da01c960ecc6c` | `303741526` | Queued                                      |
| x-sig / 42  | `348ca184da4ebd2d` | `303741528` | Queued                                      |
| x-sig / 43  | `fcf0d30ed9c71610` | `303741529` | Queued                                      |

Smoke4 remains independent and incomplete. PR51 still waits for actual final step-22,667 parent checkpoints. No old a01/a02 source, release controller or terminal job was reused.

### Current pilot retry, a03 (2026-10-16)

The a02 pilot `31bba3509d277822` ended at 2026-10-16T13:58:32.180178+00:00 with exit 2 (child exit 1); the native platform confirmed failed/status 5. Its runtime, hardware, all 2,116 local data files (575,135,408,302 bytes) and inputs passed. Before the first training launch, inline line 9 called `fcntl.flock` on the worker's NAS mount and raised `OSError: [Errno 38] Function not implemented`. No launch-smoke checkpoint, pilot-ready receipt or formal training was produced. The [original public worker receipts](setup/evidence/a02/identity-smoke-x-dist-s42-a02/worker/) and [diagnosis](setup/evidence/plan-lock-failure-a02.json) are retained. The old a01 identity failure remains a separate unresolved historical failure.

New a03 sources replace only the experiment-local plan lock with atomic directory creation, a unique owner token, STOP checks and a 120-second bounded wait. Existing locks are never reclaimed automatically. A [CPU probe on NAS](setup/evidence/plan-lock-validation-a03.json) passed concurrent exclusion, child-failure cleanup, STOP refusal and timeout preservation of another owner. The login-node flock probe itself succeeded; the observed incompatibility belongs to the worker environment. [Source review](setup/evidence/source-review-a03.json) confirms that the original campaign planner, training launcher, configs, numeric checks, five-arm four-step smoke and four-image evaluation/judging remain unchanged.

The a03 pilot was submitted at **14:09:20 UTC** as **`69f17e0385cc6aec`**, trial `303739063`, and observed queued/status 3 at 14:09:46 UTC. The [actual submission](setup/evidence/a03/identity-smoke-x-dist-s42-a03/submission.json) and [prelaunch gate](setup/evidence/a03/prelaunch-gate.json) bind the new immutable launch commit `f312b0d3cb4d1d304d0446a31b7d0443719c0906`, with fresh smoke and receipt roots. There was no worker receipt or training evidence at that observation. The original ten arm/seed pairs remain unchanged, and the other nine require a03's actual `pilot-ready.json`. The failed a02 controller is consumed and must not be invoked again. The first a03 submit controller also stopped during prevalidation because it mistakenly referenced `smoke1-train-local-a03`; it published no gate and made no mlx submission. The separately reviewed [a03b controller](setup/controllers/submit-pr50-pilot-a03b.py) restores the actual `smoke1-train-local-a02` reference and passed read-only validation before its single submission. Both controller invocations are consumed; [the guard failure](setup/evidence/controller-prevalidation-a03.json) remains recorded. Smoke4 continues independently under the operator's early-formal authorization.

### Operator-authorized early launch, a02 (2026-10-16)

The operator explicitly requested starting the approved formal experiments now, ahead of the unfinished Smoke4 closeout; [the exact request and scope](setup/evidence/early-formal-20261016.json) supersede only that wait. Smoke1 technical checks, Smoke2 parity and Smoke6 are complete. The original ten runs remain five arms × seeds 42/43, 4 H100s on one node, GA2, 8,000 tokens/rank and 22,667 updates. PR51 still requires actual final parent checkpoints.

New a02 sources preserve the approved `0b42da3` core. One x-dist seed42 allocation first performs a read-only replay of the old identity Git checks and records exact command labels, return codes and timeouts; no old source is trained or changed. The historical cause remains unknown unless evidence establishes it. It then verifies its own four GPUs and complete local corpus, runs each arm's original four-step campaign smoke with the full horizon, and the original four-image evaluation and one judge pass on the shared-FFN x-dist checkpoint. All outputs must validate before it publishes `pilot-ready.json` and starts x-dist seed42 full training in a separate fresh directory. The other nine formal submissions require that actual receipt. This avoids allocating jobs merely to wait for prerequisites. The pilot is one of the ten formal slices, not an eleventh formal run.

No a02 job has been submitted at this preparation commit. STOP files, exclusive submission markers, immutable source and original runtime/input checks remain active. Each later allocation independently verifies its full node-local corpus. All compiled/temp/stream caches use its actual job-specific `/tmp` directory. Original trainers, campaign plan, configs, scientific thresholds and old attempts are unchanged.

### Current approval and launch status (2026-10-15)

The captain approved shared-FFN head `0b42da3877cccc7e6d3770793d2fc101b8dbf217` in [comment 6200650740](https://github.com/leo1oel/small-vlm/pull/50#issuecomment-6200650740). A live `sync --no-linear --no-wandb` recorded this head as `commit:` and moved the spec to `approved`; `jobs:` remains empty. The [approval audit](setup/evidence/reapproval-20261015T1951Z.json) records the exact approval, label observation and source-change explanation.

Before submission, Smoke 2 and Smoke 4 must actually pass; Smoke 6 has passed. The captain also requires one job to diagnose the earlier identity failure before the full batch. No allocation will be prequeued to wait for those dependencies. The old `e9093bb` approval, `a17700a` launch checkout, a01 manifests and preparation/release controllers are historical only and must not be launched or released. A new source chain and the original launch smoke are still required for the approved shared-FFN source; no new launch checkout, gate or job has been created.

The captain accepted the verified NAS-to-local route in [PR41 comment 6200600342](https://github.com/leo1oel/small-vlm/pull/41#issuecomment-6200600342) and [PR43 comment 6200600898](https://github.com/leo1oel/small-vlm/pull/43#issuecomment-6200600898). The operator's pending choice between temporary NAS fallback and waiting for HDFS has not yet been answered. That storage choice is separate from the captain's scientific approval; neither a failed HDFS mirror nor elapsed time is treated as consent. No data was deleted or transfer restarted during this approval update.

### Historical native prequeue on Merlin (2026-10-15)

The operator explicitly authorized prequeueing all ten independent four-GPU jobs before Smoke 1 and Smoke 2 finish. This is allocation and preparation only: actual training is gated on their passing results, the required hardware facts, and recorded approval. For this task, Smoke 2 passing is Phase-0 external validation; a separate throughput benchmark is not a prerequisite. Data uses the operator-selected NAS-to-node-local route while retaining the canonical shards, order, seeds and slice shape.

Submitted 06:19:57–06:20:35 UTC from immutable checkout `small-vlm-launch-pr50-a01` at `a17700a74f879da9e98feab2c40e15369a45d6a1`; recorded approval is `e9093bb7608de0bfc606823f13f3ac1d50045199`. Each job requested one node, 4 H100s, 32 CPUs and 500 GiB. All ten were queued on the first platform check. The 14:25:30–37 UTC [platform snapshot](setup/evidence/release-wait-failures/platform-20261015T142530Z.json) confirms all ten are now terminal: six failed and four killed, **zero active PR50 allocations and no training started**. At that observation, `status: running` recorded the submitted campaign lifecycle; it did not indicate active allocations or scientific progress. The old jobs have since moved out of `jobs:` and the replacement source is approved above. Release and retries remain held. Exact manifest commands, bounded waits, release-gate schema and known-fault refusal are in [native-prequeue.md](setup/native-prequeue.md).

| Arm / seed | Native job         | First observed state | Platform state at 14:25 UTC                               |
| ---------- | ------------------ | -------------------- | --------------------------------------------------------- |
| n-dist-s42 | `49a57f74369dfa00` | queued               | killed; reason unrecorded                                 |
| n-dist-s43 | `674910a802a60b39` | queued               | killed; reason unrecorded                                 |
| n-none-s42 | `a2c2e3a8e1492e20` | queued               | killed; worker recorded SIGTERM while waiting for release |
| n-none-s43 | `39f3202b980f574d` | queued               | failed at identity; exact cause unknown                   |
| x-dist-s42 | `f94e0318e38d42b9` | queued               | failed at identity; exact cause unknown                   |
| x-dist-s43 | `b245a8a654061dc6` | queued               | failed at identity; exact cause unknown                   |
| x-none-s42 | `8f776d00dd04ac4d` | queued               | failed at identity; exact cause unknown                   |
| x-none-s43 | `38817cce35bedb75` | queued               | killed; reason unrecorded                                 |
| x-sig-s42  | `58524a6b9e571703` | queued               | failed at identity; exact cause unknown                   |
| x-sig-s43  | `369b3108fb3ad022` | queued               | failed at identity; exact cause unknown                   |

The 14:27 UTC worker-receipt audit found a further terminal preparation failure: N-none seed 42 (`a2c2e3a8e1492e20`) ended at 10:11:24 UTC in `waiting_for_release`, with exit 143 (the wrapper's SIGTERM path). Its preceding data-stage child exited 0; hardware passed and all 2,116 files (575,135,408,302 bytes) were verified locally. The receipt does not identify the signal sender or reason. No release gate, input-check log or training log existed at the observation; this job did not enter training. See [sanitized evidence](setup/evidence/release-wait-failures/). The initial six identity failures remain unexplained, and PR50 release and retries remain held.

The other three killed jobs also left passed hardware and verified local-data receipts, but no completion receipt, input-check log or training log at the 14:26 UTC NAS observation. Their platform state establishes termination; it does not establish the terminating signal or reason. No idle-reclamation, timeout or hardware-fault explanation is inferred.

Environment: the external cluster's profile (`docs/clusters/seed.md`, written by runner `seed` with its first PR), venv built from `uv.lock` (torch 2.14.1, transformers 5.19.0), GPU model and count recorded in the profile; submit through `devtools/submit.sh` from a launch checkout at `commit` ([onboarding-external-agent.md](../../docs/onboarding-external-agent.md), steps 10-12); every training arm's command is in [campaign-training.md](../../docs/campaign-training.md).

```bash
ROOT=$VLM_RUNS_ROOT/2026-10-14-p1a-e11-factorial-0p6b; export VLM_LOG_DIR=$ROOT/logs VLM_EXPERIMENT=2026-10-14-p1a-e11-factorial-0p6b
for SEED in 42 43; do for ARM in n-none n-dist x-none x-dist x-sig; do
  RUN=$ARM-s$SEED; OUT=$ROOT/$ARM/0.6b/s$SEED/cosine
  TRAIN=$(VLM_ARM=$RUN uv run --no-sync python devtools/campaign.py submit $ARM --size 0.6b --seed $SEED --no-eval --sbatch=--parsable)
  # the final checkpoint's tier A (scores, captions, 3 judge passes, summary), then the milestone subset
  devtools/eval_tier_a.sh $OUT/checkpoint-22667 $ROOT/eval/$RUN --name 2026-10-14-p1a-e11-factorial-0p6b-$RUN --after $TRAIN
  for STEP in 1000 2500 5000 10000; do devtools/eval_tier_a.sh $OUT/checkpoint-$STEP $ROOT/eval/$RUN-$STEP --milestone --after $TRAIN; done
  echo "  - {id: $TRAIN, arm: $RUN, kind: train}"   # with the eval lines eval_tier_a.sh printed
done; done
# smoke before approval: the same submit with --mode smoke (four steps of the full horizon); under a
# one-GPU debug QoS add --gpus 1 --sbatch=--qos=debug; `uv run --no-sync python devtools/campaign.py show <arm> --size 0.6b` prints the plan;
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

### Final factorial results (2026-10-18)

**H\* is not supported on the prespecified primary metric.** X-dist minus N-dist improves COCO caption-token NLL by **0.294193** (lower is better), versus a largest within-arm seed spread of **0.005948**. Both paired seed CIs exclude zero, and the effect exceeds twice that spread. Visual prior (N-dist minus N-none, -0.124185) and teacher fidelity (X-sig minus X-dist, -0.099964) also count under the original rule. The reading/interface story remains relevant; the contrast still includes the tower's extra visual pre-pass and is not a topology-only causal estimate.

Final checkpoint 22667; each row is the mean of seeds 42/43, and C/P first average the original three passes within each run. Complete per-run intervals and all original pass values remain in `results/<arm>-s<seed>/tier_a.json`.

| Arm    | COCO caption NLL (lower) | COCO shuffled gap | ReCap shuffled gap | CAPEval C (%) | CAPEval P (%) |
| ------ | -----------------------: | ----------------: | -----------------: | ------------: | ------------: |
| n-none |                 4.987323 |          0.343858 |           0.128001 |     34.601849 |     27.408218 |
| n-dist |                 4.863138 |          0.756531 |           0.250340 |     42.919033 |     38.542840 |
| x-none |                 5.011567 |          0.288451 |           0.092002 |     32.511416 |     23.803936 |
| x-dist |                 4.568945 |          1.077138 |           0.303315 |     47.173405 |     46.206688 |
| x-sig  |                 4.468981 |          1.507922 |           0.610402 |     61.610424 |     69.427304 |

The original [four comparisons](results/campaign-statistics-20261018-a02/) retain each seed's paired 95% CI, seed spread and verdict. No additional seed was launched.

| Difference B - A | Primary NLL difference | Seed-pair CI95: seed42; seed43                 | Original verdict |
| ---------------- | ---------------------: | ---------------------------------------------- | ---------------- |
| visual-prior     |              -0.124185 | [-0.132260, -0.096984]; [-0.151459, -0.116169] | counts           |
| interface-dist   |              -0.294193 | [-0.320417, -0.259785]; [-0.327627, -0.266910] | counts           |
| interface-none   |               0.024244 | [0.015314, 0.040901]; [0.002394, 0.039174]     | add a seed       |
| teacher-fidelity |              -0.099964 | [-0.138605, -0.082858]; [-0.117457, -0.062354] | counts           |

X-none versus N-none is unresolved by the original noise gate: primary NLL and COCO shuffled gap say `add a seed`, while ReCap shuffled gap and CAPEval P say `noise`. This is a decision for the captain, not a claim of an accepted null. Blank/text-only gaps are less stable (notably X-dist blank and X-none seed43 text-only); their original values are retained, without substituting or regenerating results.

**Decision (project owner, 2026-10-18):** no third seed for X-none versus N-none. The noise-gate flag on that comparison is dropped and no defensive extra runs are made; the interface-none term stays reported as above, a small difference that the two seeds do not settle. E1.1 closes with these results.

| Run        | C pass spread | P pass spread | Looping / 300 | At cap / 300 |
| ---------- | ------------: | ------------: | ------------: | -----------: |
| n-none-s42 |      1.650518 |      0.984174 |            36 |           29 |
| n-none-s43 |      0.420982 |      0.847785 |            38 |           30 |
| n-dist-s42 |      3.033745 |      2.562617 |            47 |           28 |
| n-dist-s43 |      0.955563 |      0.692345 |            52 |           36 |
| x-none-s42 |      0.975610 |      0.907328 |            26 |           27 |
| x-none-s43 |      1.577013 |      0.745671 |            33 |           27 |
| x-dist-s42 |      1.683929 |      1.666530 |            48 |           29 |
| x-dist-s43 |      0.875376 |      0.248524 |            48 |           31 |
| x-sig-s42  |      0.320748 |      0.626431 |            46 |           45 |
| x-sig-s43  |      0.273973 |      0.369944 |            47 |           51 |

These are the original generation statistics, not failure thresholds. All captions, including looping/capped ones, remain retained. Two partial judge failures were recovered only from their missing images with original valid rows/passes preserved; no training, score or caption was rerun. Recovery originals: [index](setup/evidence/judge-recovery-complete-20261018-a01/retained-originals.json). Seven final collections added here: [170-file byte/decompression validation](setup/evidence/final-seven-complete-20261018-a01/transfer-and-validation.json); the three earlier final collections remain unchanged.

All ten original checkpoint returns already passed their whole-blob Azure readback (470 files, 179,294,780,225 bytes); no return was repeated. Optimizer/RNG/Energon state presence is verified, while full bytes of those unrequested states are not claimed. Original 25 MiB cap is unchanged. Full source originals remain on NAS; seven final caption gzip copies and five public training-log gzip copies are retained locally with exact source/raw/stored hashes in [closeout retention indexes](setup/evidence/closeout-20261018-a01/). Their absence from Git is intentional retention, not missing output.

| Arm    | Trainable parameters | Logged total_flos proxy, seed42 / seed43 (EFLOP) | Decoder-only measured FLOPs |
| ------ | -------------------: | -----------------------------------------------: | --------------------------- |
| n-none |          772,998,144 |                              3.408073 / 3.407825 | not instrumented            |
| n-dist |          772,998,144 |                              3.408073 / 3.407825 | not instrumented            |
| x-none |          776,474,752 |                              4.399653 / 4.399333 | not instrumented            |
| x-dist |          776,474,752 |                              4.399653 / 4.399333 | not instrumented            |
| x-sig  |        1,010,929,904 |                              4.719805 / 4.719462 | not instrumented            |

The original trainer's `total_flos` is its 6×tokens×parameter-count proxy, not a measured decoder/tower decomposition. Separate decoder and total FLOPs requested in the design are unavailable from these records; no profiling run was added. [Source hashes, parameter counts and runtime](results/campaign-statistics-20261018-a02/training-cost.json) preserve this limitation for review.

All ten original online [W&B runs](https://wandb.ai/leonardo666-tsinghua-university/small-vlm/groups/2026-10-14-p1a-e11-factorial-0p6b/workspace) were verified finished at step 22667, with exact original job/launch identities. Names now follow `<id>/<arm>`; no duplicate upload. [Online evidence and sampled history](setup/evidence/wandb-closeout-20261018-a01/).

![Formal training loss](figures/formal-training-loss.png)

Curves use 2,000 W&B samples per run, displayed as 20-sample bin means; the displayed y range omits early high loss, while sampled values remain in the evidence. `results` means ready for captain review, not merged or scientifically accepted. There are **zero active PR50 jobs/controllers**; all listed jobs are terminal history and must not be polled. The automation remains PAUSED. Additional probe families named as later campaign increments were not launched by this closeout.

Additional descriptive milestone results, 2026-10-16 23:37 UTC. Each row is one original run; complete original confidence intervals and other gaps remain in its `tier_a.json`. No cross-arm scientific conclusion is drawn.

| Arm / seed  | Checkpoint | COCO caption-token NLL | COCO shuffled gap | ReCap image NLL | ReCap shuffled gap |
| ----------- | ---------: | ---------------------: | ----------------: | --------------: | -----------------: |
| X-sig / 42  |       1000 |               4.242912 |          1.143138 |        1.816933 |           0.229502 |
| X-sig / 42  |       2500 |               4.230277 |          1.408608 |        1.547033 |           0.442864 |
| X-sig / 42  |       5000 |               4.239066 |          1.442680 |        1.417646 |           0.496662 |
| X-sig / 42  |      10000 |               4.373392 |          1.461882 |        1.301704 |           0.551252 |
| X-none / 42 |       1000 |               4.824904 |          0.009413 |        1.925537 |           0.004888 |
| X-none / 42 |       2500 |               4.967253 |          0.073008 |        1.744012 |           0.012956 |
| X-none / 42 |       5000 |               4.979986 |          0.079857 |        1.634794 |           0.021558 |
| X-none / 42 |      10000 |               4.999315 |          0.197541 |        1.521136 |           0.064566 |

Additional descriptive milestone results, 2026-10-16 23:09 UTC. Each row is one original run; original confidence intervals and other gaps remain in its `tier_a.json`. No cross-arm scientific conclusion is drawn.

| Arm / seed  | Checkpoint | COCO caption-token NLL | COCO shuffled gap | ReCap image NLL | ReCap shuffled gap |
| ----------- | ---------: | ---------------------: | ----------------: | --------------: | -----------------: |
| N-none / 42 |       1000 |               4.849092 |          0.025256 |        1.925462 |           0.006439 |
| N-none / 42 |       2500 |               4.872285 |          0.065881 |        1.742655 |           0.017260 |
| N-none / 42 |       5000 |               4.924292 |          0.129295 |        1.627723 |           0.034607 |
| N-none / 42 |      10000 |               4.955980 |          0.233079 |        1.513932 |           0.081000 |
| N-none / 43 |       1000 |               4.724439 |          0.013371 |        1.919921 |           0.006039 |
| N-none / 43 |       2500 |               4.886640 |          0.062510 |        1.742817 |           0.016517 |
| N-none / 43 |       5000 |               4.969793 |          0.120599 |        1.625299 |           0.039486 |
| N-none / 43 |      10000 |               4.948570 |          0.247979 |        1.512409 |           0.084934 |

Additional descriptive milestone results, 2026-10-16 22:55 UTC. Each row is one original run; the complete original bootstrap intervals and blank/gray/text-only gaps remain in its `tier_a.json`. No final cross-arm scientific conclusion is drawn here.

| Arm / seed  | Checkpoint | COCO caption-token NLL | COCO shuffled gap | ReCap image NLL | ReCap shuffled gap |
| ----------- | ---------: | ---------------------: | ----------------: | --------------: | -----------------: |
| N-dist / 42 |       1000 |               4.737878 |          0.275375 |        1.917415 |           0.042777 |
| N-dist / 42 |       2500 |               4.728282 |          0.472672 |        1.714552 |           0.114727 |
| N-dist / 42 |       5000 |               4.759900 |          0.581091 |        1.588033 |           0.164806 |
| N-dist / 42 |      10000 |               4.807917 |          0.674691 |        1.476526 |           0.210948 |
| N-dist / 43 |       1000 |               4.664271 |          0.285529 |        1.911785 |           0.044718 |
| N-dist / 43 |       2500 |               4.660879 |          0.456560 |        1.714730 |           0.114164 |
| N-dist / 43 |       5000 |               4.773033 |          0.596920 |        1.588271 |           0.170868 |
| N-dist / 43 |      10000 |               4.789017 |          0.693479 |        1.477760 |           0.212776 |

X-dist42, both N-dist seeds and both N-none seeds now have verified original Azure checkpoint returns. All final caption/judge summaries, remaining returns, W&B terminal checks and the original experiment-level comparisons remain incomplete.

Partial technical results, 2026-10-16 22:24 UTC: the four X-dist seed42 milestone score evaluations, original summaries and collects are complete. Each uses COCO-1000 and ReCap-256. These are single-run descriptive results; no cross-arm scientific decision is made before both original seeds and all required evaluations are complete. Original paired-bootstrap intervals are in each `tier_a.json`.

| Checkpoint | COCO caption-token NLL (correct image) | COCO shuffled-image gap | ReCap image NLL | ReCap shuffled-image gap |
| ---------- | -------------------------------------- | ----------------------- | --------------- | ------------------------ |
| 1,000      | 4.508464                               | 0.594388                | 1.901474        | 0.076172                 |
| 2,500      | 4.415121                               | 0.850403                | 1.682690        | 0.185431                 |
| 5,000      | 4.437505                               | 0.935405                | 1.557205        | 0.224940                 |
| 10,000     | 4.516463                               | 1.019252                | 1.446898        | 0.260107                 |

The final 22,667 score outputs have passed the same row-count, finite-value and exact-hash checks. Final captions, three judge passes, complete tier-A summary, checkpoint returns and overall experiment analysis remain pending.

## Log

- 2026-10-18: the project owner reviewed the results and closed E1.1: no third seed for X-none versus N-none (the noise-gate flag is dropped, no defensive extra runs), so `tldr.needs_decision` is cleared and the experiment goes to Done when this record merges.

- 2026-10-16 22:37 UTC: N-dist seed42 milestone 1000 and 5000 GPU workers are terminal passed/exit0. Each original COCO-1000/ReCap-256 output and six public worker receipts passed exact-byte hashes, expected counts and finite-value checks. Raw evidence is in `setup/evidence/post-eval-n-dist-s42-milestone-{1000,5000}-a01/`; summaries and collection wait for the remaining two original milestone jobs. No GPU or judge rerun.

- 2026-10-16 22:37 UTC: seven original training runs are terminal. X-sig seed42 and X-none seed42 each completed all 22,667 steps with ordered unique finite loss/gradient rows, fp32 masters/bf16 autocast, world4 and all five complete checkpoint markers. Original public worker artifact hashes and full-state presence passed; the two new unique CPU closeouts were invoked once and are consumed. Their original requested-file byte verification, collect and Azure return are in progress; the two separate six-job tier-A release controllers were each invoked once at 22:41:53 / 22:42:02 UTC after frozen source/manifests/core checks passed. Both use immutable source `b0506857a3a69281c07dd5e15af4f7dba805b4f5` and wait up to 7,200 seconds for their own verification and collect. They are consumed and must not be invoked again, including validation or manual duplicate submissions. No new X-sig/X-none eval job is claimed before its actual submission receipt. Evidence: `setup/evidence/post-train-x-sig-s42-a01/` and `post-train-x-none-s42-a01/`. An invocation-driver string escaping error occurred before any remote marker/output or controller execution; corrected source was compiled before its first successful dispatch, with zero training/collect/upload retries.

- 2026-10-16 22:29 UTC: N-none seeds42/43 each passed the original requested five-checkpoint return-file byte verification (50 files, 15,540,551,007 / 15,540,550,882 bytes), original training collect and automatic six-job tier-A release. Twelve unique submissions are registered above. These file inventories exclude optimizer/resume state: full-state presence is verified but full-state bytes are not hashed. The original Azure returns remain pending. All 84 public release/result files were transferred and byte-verified; each group's seven large full-precision state/tokenizer files remain in original NAS results and verified local retained copies indexed by `results/n-none-s42/retained-artifacts.json` and `results/n-none-s43/retained-artifacts.json`, respecting the original 25 MiB experiment cap.

- 2026-10-16 22:29 UTC: N-dist seed42 final scores passed with the original COCO-1000 and ReCap-256 outputs; all nine public artifacts/output files passed exact hashes, row counts and finite-value checks. Archived under `setup/evidence/post-eval-n-dist-s42-scores-a01/`. Final collection and summary still wait for captions and three original judge passes; no scores were rerun.

- 2026-10-15 19:51 UTC: observed the new shared-FFN approval in comment 6200650740 and the captain's NAS acceptance on PR41/43. Synced only this PR's metadata to `approved`, with recorded commit `0b42da3877cccc7e6d3770793d2fc101b8dbf217`; no jobs, gates, source checkouts, GPU/API runs or data transfers were created. Smoke 2/4, the requested single-job identity diagnosis, the new-source launch smoke and the operator's pending storage choice remain explicit prerequisites. Old a01 launches remain forbidden. [Evidence](setup/evidence/reapproval-20261015T1951Z.json).

- 2026-10-15: back to `proposed`, `commit:` cleared. The captain asked on 2026-10-15 to match FFN capacity between the native and ARM-E tower arms: X-none and X-dist now set `model.arm_e_shared_ffn: true`, so the tower runs the language model's FFN instead of a private copy (264.2M fewer trainable parameters per tower arm; Design, Arms). This is a config change after approval, so the approval of `e9093bb` no longer holds and nothing may launch from it; the PR needs a new approval of its new head. The ten jobs submitted at that approval (`49a57f74369dfa00`, `674910a802a60b39`, `a2c2e3a8e1492e20`, `39f3202b980f574d`, `f94e0318e38d42b9`, `b245a8a654061dc6`, `8f776d00dd04ac4d`, `38817cce35bedb75`, `58524a6b9e571703`, `369b3108fb3ad022`) are all terminal without training (Run) and left `jobs:`.

- 2026-10-15 15:13 UTC: The operator forwarded Merlin bot low-utilization warnings for `a2c2e3a8e1492e20`, `38817cce35bedb75`, `49a57f74369dfa00`, `674910a802a60b39`. The notices report 0% GPU/SM activity over two hours, warning after two hours and termination after three hours (GPU \<=30%, SM \<=20%). All four PR50 jobs were already confirmed killed; the N-none seed-42 worker records SIGTERM while waiting for release. These warnings support watchdog exposure during dependency waiting but are not a final kill-event audit, and do not explain the separate six identity failures. Retries/release remain held. Early allocation cannot guarantee a reservation; future actual training must meet the existing prerequisites without artificial GPU work or suppression of the rules. [Deduplicated operator evidence](setup/evidence/operator-alerts-20261015.json).

- 2026-10-15 14:25:30–37 UTC platform observation: the four previously preparing jobs (`49a57f74369dfa00`, `674910a802a60b39`, `a2c2e3a8e1492e20`, `38817cce35bedb75`) are `killed` (native status 7); the original six remain `failed` (status 5). [Allowlisted snapshot](setup/evidence/release-wait-failures/platform-20261015T142530Z.json) records each job's observation timestamp. There are zero active PR50 allocations; none entered training. Only N-none seed 42 has a later worker completion receipt (details below); the other three termination reasons remain unrecorded. Release and retries remain held, and no new job or release gate was created.

- 2026-10-15 14:27 UTC observation: N-none seed 42, native job `a2c2e3a8e1492e20`, has a failed worker receipt ending at 10:11:24 UTC: `phase=waiting_for_release`, exit 143, previous child exit 0. The native wrapper maps SIGTERM to 143; the sender/reason is not recorded. Hardware and the full local corpus copy passed, but no release gate or training artifacts were present. Added the create-only [completion, start and prerequisite summaries](setup/evidence/release-wait-failures/); no job was resubmitted and no release gate was created. This later signal termination does not establish a cause for the six earlier identity failures.

- 2026-10-15 06:30 UTC observation: six allocations failed before source-freeze completion (`phase=identity`, exit 2, `launch_commit=null`, no child/artifacts); four others reached start receipts. Failed jobs: `39f3202b980f574d`, `f94e0318e38d42b9`, `b245a8a654061dc6`, `8f776d00dd04ac4d`, `58524a6b9e571703`, `369b3108fb3ad022`. Sanitized receipts are in [identity-failures](setup/evidence/identity-failures/). Current immutable manifest/core checks pass, but original worker exception is unavailable because platform log retrieval fails with `websocket: bad handshake`. No failed allocation was resubmitted; PR50 release is held under the repeated-failure rule while other smokes continue.

- 2026-10-15: queued the ten exact approved slices after explicit operator authorization to prequeue 40 GPUs. No release gate exists yet; training awaits real Smoke 1/2 and hardware evidence. Immutable checkout and receipts are listed above.

- 2026-10-14: proposed by firstmate (svlm-campaign-linear) from the approved design report (section 14 decisions and the captain's two conditions); code pieces marked TBD-in-code are being built by svlm-campaign-train-code and svlm-campaign-eval-code.

- 2026-10-15: local command correction: added `--no-eval` to the training submission so `TRAIN` captures the raw parsable job id instead of the campaign's job-list output, and the existing explicit final and milestone evaluation commands remain the only evaluation submissions. No training settings or evaluation criteria changed.

### Early formal launch: actual pilot submission, 2026-10-16 12:31 UTC

The operator explicitly requested early formal submission while Smoke4 completes.
The reviewed single pilot was submitted at **12:31:32 UTC**, native job
**`31bba3509d277822`**, trial `303737907`, attempt
`identity-smoke-x-dist-s42-a02`. The [submission receipt](setup/evidence/a02/identity-smoke-x-dist-s42-a02/submission.json)
binds approved shared-FFN core `0b42da3877cccc7e6d3770793d2fc101b8dbf217`,
immutable launch commit `fb3b2ae35aae53f126c5f9efc1674fff3934cb98`, exact original
4-H100/one-worker resources and [the actual prelaunch gate](setup/evidence/a02/prelaunch-gate.json).
At [12:32:17 UTC](setup/evidence/a02/identity-smoke-x-dist-s42-a02/native-status-20261016T1233Z.json)
the platform reported queued/status 3; no worker receipt or training step existed.

This one allocation performs the original identity diagnosis, four-step launch
smokes for all five arms, and four-image X-dist evaluation/judging. Only actual
passing receipts permit it to continue directly into X-dist seed42 full training
(22,667 steps). The remaining nine original arm/seed pairs are prepared but
**not submitted**; they require the actual `pilot-ready.json` and its verified
evidence. No allocation waits for a prerequisite gate. Smoke4 remains incomplete;
the operator's early launch authorization does not turn it into a scientific pass.
The [pilot controller](setup/controllers/submit-pr50-pilot-a02.py) was consumed
once and must never be rerun, including after an uncertain transport outcome.

Original five arms, seeds 42/43, 4 GPUs per job, GA2, 8,000 tokens per rank,
22,667-step horizon and original trainer/launcher remain unchanged. Every worker
fully verifies its own NAS-to-node-local corpus. Existing a01 outputs and frozen
checkout remain preserved; a01 training/release controllers are not reused.

- 2026-10-16 23:46–47 UTC: X-sig43 and X-dist43 original CPU closeouts passed the five-checkpoint requested-file byte audits (45 files / 20,299,357,000 and 19,133,461,286 bytes), then their original collect and consumed release controllers each submitted six actual evaluation jobs from frozen source `16f654894c5d3df8e133bb6053e1398bd4b10559`. All 12 have worker/start and native running receipts, with no inputs/outputs/completion at the first observation. The 82 public release/train-result originals were SSH-transferred and SHA-checked; each 13-item collect and 10 checkpoint metadata files match their original hashes. Seven large gzip originals per group remain on NAS and in verified local retained copies under `/tmp/small-vlm-pr50-retained-results-20261016T2347Z/`, indexed in `results/<name>/retained-artifacts.json`. These two releases are terminal/consumed and their PIDs must not be polled or restarted. Five train CPU returns remain active; X-none43 verification/release remains pending. Seven prior captions remain pending, with no judge passes started. All four PR51 parent model audits are now available; its original Stage1/assembly prerequisites are being handled under PR51. No duplicate training/evaluation/collect/upload or scientific parameter change.

### 2026-10-17 00:16 UTC — original returns, scores, captions and first formal judge preparation

All ten original training jobs remain terminal. X-sig42 and X-none42 original CPU closeouts now passed: all five requested checkpoints, 90 files / 39,432,821,588 bytes, including original Azure whole-blob readback. Their two terminal PIDs are excluded. Seven groups have complete returns; the three seed43 X arms retain their original active closeouts. No model rehash, collect, upload or training retry was started. The no-optimizer return request still means full_state_presence_verified=true and full_state_bytes_hashed=false.

X-none43 original model-file verification and collect passed; its consumed release submitted its six actual eval jobs, now registered above. All ten releases are terminal, total 60 GPU eval submissions. Its 41 public release/train-result files transferred with exact SHA; 13 collect entries verified after decompression and ten checkpoint metadata files matched inventory. Seven large gzip originals (8,820,890 bytes) are retained on NAS and in `/tmp/small-vlm-pr50-retained-results-20261017T0005Z/x-none-s43/`, with the exact retained-artifacts index.

X-sig43 and X-dist43 each completed all five original score workers; all 1000 COCO and 256 ReCap rows, numeric finiteness and original public hashes passed. Original milestone summary and collect ran exactly once per group and passed at 00:09:45 and 00:09:55 UTC; both controllers are consumed, with no further PID polling. Nine groups now have complete four-milestone summaries. These are single-run descriptive statistics, not cross-arm conclusions.

X-dist42 original CAP300 captions passed (300 image-name-to-caption entries; cap2048/greedy). All nine public artifact/output files and hashes were verified. Original statistics record 48 looping captions and 29 at cap; no caption was regenerated. One read-only archive validator initially expected a list instead of the original dict schema, failed before writing the archive, and was corrected after schema-only inspection. This was not an experiment retry. Evidence: `setup/evidence/post-eval-x-dist-s42-captions-a01/`. Original three judge passes are prepared as one native CPU job (0 GPU, 2 CPU, 8192 MiB, one worker), WORKERS=8, PASSES=3, LIMIT unset, using the unchanged original launcher. It has not yet been submitted at this source commit.

At the 00:03 snapshot, eight other captions remained active; the six new X-none43 evals were active with verified inputs at 00:09. The canonical next monitor has only these fourteen IDs. PR51's two actual CPU assembly workers were active with start receipts at 00:03, without assembly output/completion; no PORTAL/smoke/formal job is claimed. The two latest return CPUs and eleven new terminal eval workers are excluded from subsequent polling.

To maintain the original 25 MiB cap, the already verified X-dist42 and N-dist43 full-precision root trainer states are now retained at `/tmp/small-vlm-pr50-retained-results-20261017T0016Z/<name>/train/trainer_state.json.gz`, together with unchanged NAS originals and precise retained-artifacts indices. Compressed bytes matched prior Git bytes; decompressed bytes matched original collect manifests. No NAS file was deleted. Final judge/statistics/W&B and all returns are not yet complete; running/approved labels remain.

| Group / step       | COCO correct NLL | COCO shuffled gap | ReCap image NLL | ReCap shuffled gap |
| ------------------ | ---------------: | ----------------: | --------------: | -----------------: |
| x-sig-s43 / 1000   |         4.304814 |          1.176369 |        1.798672 |           0.272894 |
| x-sig-s43 / 2500   |         4.232947 |          1.317625 |        1.547347 |           0.440722 |
| x-sig-s43 / 5000   |         4.295502 |          1.451901 |        1.416787 |           0.495899 |
| x-sig-s43 / 10000  |         4.378963 |          1.435400 |        1.305328 |           0.550568 |
| x-dist-s43 / 1000  |         4.482517 |          0.602642 |        1.889245 |           0.099423 |
| x-dist-s43 / 2500  |         4.443620 |          0.799021 |        1.680624 |           0.189437 |
| x-dist-s43 / 5000  |         4.467366 |          0.945921 |        1.556227 |           0.229248 |
| x-dist-s43 / 10000 |         4.473757 |          0.999382 |        1.446906 |           0.269216 |

At 2026-10-17 00:15:55 UTC the new X-dist42 judge controller was invoked once (PID874056), after source/manifest/core/clean/input validation. It submitted native CPU job `d7da8049dd04ecea` at 00:16:00 UTC (exit0), batch submitted/count1. The controller is consumed and terminal; do not invoke it again or poll its PID. Frozen source HEAD `905a2dbc1f194afad8641d58d1554f51e8a76162`, bundle35,766,792 bytes / SHA `cc9e256428d88a75c47e9b04a2445d5571bab9641df2845e289858814f213799`. The worker will run the unchanged original three judge passes and verify 300 images / 14965 checklist items per pass. Submission is not judge completion. No API judge retry was made. A local bundle transport source substitution initially failed AST parsing before any SSH/remote action; corrected single-payload construction compiled and transferred the same bundle successfully, recorded in the freeze audit.

First judge observation at 00:16:53 UTC: native queued/status3, trial303746756, no worker start/inputs/outputs/completion. All final summaries remain pending the original successful judge outputs.

### 2026-10-17 00:30 UTC — final milestone scores and second caption group

The last five original X-none43 score workers are passed/exit0; all original 1000 COCO + 256 ReCap rows and public output hashes are verified. All 50 score jobs are now terminal. Original X-none43 four-milestone summary and collect completed once at 00:27:47 UTC; controller PID877793 is consumed and terminal, with no GPU or judge rerun. All ten four-milestone groups are complete.

N-dist42 original CAP300 captions passed/exit0; all 300 nonempty caption dict entries and nine public artifacts/output hashes are verified. The original three-pass CPU judge is prepared with immutable input/source/manifest identities, WORKERS8 and LIMIT unset. No caption or score rerun. Eight original caption workers remain nonterminal in the 00:25 observation; X-dist42 judge is running with inputs verified, and three seed43 checkpoint returns remain active. Complete final evaluation and cross-arm inference remain pending.

Original per-step descriptive measurements and confidence intervals: [`1000`](results/x-none-s43-1000/tier_a.json), [`2500`](results/x-none-s43-2500/tier_a.json), [`5000`](results/x-none-s43-5000/tier_a.json), [`10000`](results/x-none-s43-10000/tier_a.json). No cross-arm scientific conclusion is drawn.

At 2026-10-17T00:35:00.246506+00:00 the N-dist42 three-pass judge controller was invoked exactly once (PID879887), after immutable source/core/manifest/input validation. All 1 actual submissions returned exit0; batch completion SHA `7293585e055426d165917e854e72e0b3466cbdd2544f202cddd4698bd0992f78`. The submit controller is consumed and terminal: never invoke it again, including --validate, or poll its PID. Actual jobs: `n-dist-s42-judge-a01` = `c62c769452c7c254`. Original public receipts were SSH-transferred and hash verified. See `setup/evidence/judge-n-dist-s42-a01/native-observation.json` for the first native status; submission is not worker completion. Full final summary/collect still requires all three original judge passes.

### 2026-10-17 00:46 UTC — original checkpoint returns complete and three more CAP300 outputs

The final original X-sig43, X-dist43 and X-none43 checkpoint returns passed at 00:31:10, 00:31:55 and 00:41:03 UTC. All 135 requested files / 58,566,280,211 bytes, original Azure whole-blob readbacks, inventory paths/size/SHA and current NAS mtime checks match; fifteen public return originals were transferred and hashed. All ten original return closeouts are now terminal, and all return CPU monitors are disabled. No model rehash, collect or upload retry. The original no-optimizer request still means full_state_presence_verified=true / full_state_bytes_hashed=false.

N-dist43, N-none42 and N-none43 original CAP300 workers passed/exit0 and native finished. Their 27 public artifact/output originals, three 300-item caption dicts, metadata/decoding/finite stats and exact hashes passed validation. No captions were regenerated. Their three original three-pass CPU judges are prepared with new immutable source/input/manifest identities; the original WORKERS8/PASSES3/LIMIT unset and 300 images/14965 items per pass are unchanged. Five captions remain active; the two earlier judges have verified inputs and no completion in the 00:43 snapshot. PR51's four original PORTAL workers have started but have no successful outputs yet; no smoke/formal is claimed.

Three additional original judge jobs were each submitted exactly once after their immutable source/core/manifest/caption validation: `n-dist-s43-judge-a01` = `85e69d7c54a6ede7`, `n-none-s42-judge-a01` = `7266baea60d316a1`, `n-none-s43-judge-a01` = `f3b52bc1e17502a6`. Each batch submitted/count1 and exit0 is archived in its judge evidence directory; all three submit controllers are consumed and terminal and must not be invoked, validated or PID-polled again. The first native observations are in `setup/evidence/heartbeat-20261017T0046Z/new-three-judges-native.json`; queued/running is not judge completion. Five original judge jobs are now submitted, and five groups still await original captions. All original checkpoint-return CPU monitors are disabled.

- 2026-10-17 01:07 UTC: X-none seed42 original CAP300 worker is terminal passed/exit0/native finished; 300 nonempty captions and nine original public artifacts were transferred and hash verified in `setup/evidence/post-eval-x-none-s42-captions-a01/`. No captions were regenerated. Six of ten caption jobs have now completed; four remain active. The first two original three-pass judge jobs (X-dist42 `d7da8049dd04ecea`, N-dist42 `c62c769452c7c254`) are terminal failed at judge-three-passes, wrapper exit2/child exit1. X-dist42 retains two full 300-image/14965-item passes and 299 valid images/14933 items in pass3; N-dist42 retains 299 valid images/14922 items in pass1. Their public evidence and 18 complete/partial result files (47,838,062 original bytes) were hash verified and retained on NAS and locally; exact local/source/hash index is `setup/evidence/judge-two-failures-a01/retained-partials.json`. Root cause is not established from public evidence; private logs were not read. After two failures at the same step, new judge submissions and automatic judge retries are held. Existing three submitted judge jobs continue to be observed; X-none42 judge has not been submitted. These two failed jobs and the completed caption are excluded from native polling. All original training, score, milestone and checkpoint-return completion evidence remains valid. Final evaluation, statistics and overall experiment are incomplete.

- 2026-10-17 01:34 UTC observation: the three existing judge jobs for N-dist seed43, N-none seed42 and N-none seed43 are terminal passed/completed/exit0/child0 and native finished. All nine original passes cover 300 identical unique images and 14965 checklist items per pass; original status/model identities, metadata, numeric finiteness, compact verdicts and public hashes agree. Fifteen worker public files and 63 full original judge output files (105873284 raw bytes; 15541185 deterministic gzip bytes) were transferred and verified. Complete original copies remain on NAS and locally, with exact paths/hashes in `setup/evidence/judge-three-complete-a01/retained-originals.json`. These jobs are removed from monitoring. New final CPU controllers are prepared solely for the original summary and collect; no GPU or judge API rerun is needed. The two earlier failed judges still lack a determined public root cause, so new/retry judge submission remains held, including PR51 smoke judge.

To preserve the unchanged 25 MiB cap, 36 duplicate milestone COCO gzip evidence copies (2547664 bytes) are retained outside Git with exact original/source/stored hashes and local paths in `setup/evidence/heartbeat-20261017T0139Z/retained-duplicate-scores.json`; matching complete original collected result copies remain in Git. NAS originals are untouched and no collect was repeated.

The three new final CPU controllers were each invoked exactly once at 2026-10-17 01:43:17 UTC and completed passed/exit0 at 01:43:28 UTC (PIDs 899880/899881/899882, now terminal and consumed). Each used the original `eval_stats.py summarize` and `experiments.collect` on existing successful outputs. No GPU rerun or API judge call occurred. All 150 original public control/result files (2045368 bytes) were SSH-transferred with exact hashes, and every original collect manifest entry was decompressed and verified. Frozen source/core checks passed before and after. Evidence: `setup/evidence/final-closeout-three-a01/`; final original summaries and compact verdicts: `results/{n-dist-s43,n-none-s42,n-none-s43}/`. Full prepared/evaluate originals are retained separately as indexed above.

These are single-run descriptive final measurements over three judge passes; the original two-level confidence intervals remain in each `tier_a.json`. They are not a completed cross-arm scientific comparison.

| Run        | CAPEval C mean | CAPEval P mean | C pass spread | P pass spread |
| ---------- | -------------: | -------------: | ------------: | ------------: |
| n-dist-s43 |        42.4279 |        38.5264 |        0.9556 |        0.6923 |
| n-none-s42 |        35.4048 |        26.8590 |        1.6505 |        0.9842 |
| n-none-s43 |        33.7989 |        27.9575 |        0.4210 |        0.8478 |

The campaign is still incomplete: four original caption jobs await outputs; three judge groups and their final summary/collect are complete, two earlier judge groups failed with valid partial outputs retained, and five judge groups have not been submitted under the existing hold. No judge remains active. The ten original trainings, fifty scores, ten milestone groups and ten checkpoint returns remain terminal. W&B/final campaign statistics and remaining evaluations are not declared complete; labels stay running.

- 2026-10-17 01:51 UTC observation: X-sig seed42 (`fce963d089f07b9e`), X-dist seed43 (`fdcb9fd54bb4becb`) and X-none seed43 (`6701cc54fd1e3a0d`) original caption jobs are terminal passed/completed/exit0/child0, native finished. All 27 public worker/output files were SSH-transferred with exact hashes; each original caption dict has 300 nonempty strings, original metadata matches the actual checkpoint and greedy/cap2048 settings, and original stats are finite. Frozen source/core and original submission pins pass. Original looping/cap flags are retained without regeneration:

| Run        | Original caption JSON bytes | Looping captions | At cap |
| ---------- | --------------------------: | ---------------: | -----: |
| x-sig-s42  |                     1405945 |               46 |     45 |
| x-dist-s43 |                     1201465 |               48 |     31 |
| x-none-s43 |                      998899 |               33 |     27 |

The three complete caption files (3606309 raw bytes / 869983 deterministic gzip bytes) remain on NAS and in `/tmp/small-vlm-pr50-retained-captions-20261017T0153Z/`; each `setup/evidence/post-eval-NAME-captions-a01/retained-artifacts.json` records exact source/raw and stored hashes/local paths. Compression and decompression hashes were independently checked; this preserves the unchanged 25 MiB cap. Small original public artifacts and metadata are in Git. No captions, scores, collect, upload, or API judge were repeated. These three jobs are removed from monitoring; only X-sig seed43 (`5504c9b1e16d0e74`) remained running with inputs verified and no output at 01:51 UTC. The old four-caption monitor is disabled; the new single-job monitor is pinned in `setup/evidence/heartbeat-20261017T0153Z/`. Nine of ten captions are now complete. The five not-yet-submitted judge groups remain held, including these newly completed captions; the two prior failed judges have no determined public root cause. PR51's required smoke judge and formal training remain held.

### 2026-10-17 02:08 UTC — last caption completed after low-SM alert

The original `x-sig-s43-22667-captions-a01` worker (`5504c9b1e16d0e74`) completed at 02:08:54 UTC with passed/completed, exit 0 and child exit 0. Its 300 nonempty captions, original metadata, artifact and output hashes passed verification. Original statistics remain unchanged: 47 looping captions and 51 at cap. All ten caption workers are now complete.

The delegated alert reported two-hour mean SM 4.5% at 10:02 Asia/Singapore and a possible 11:02 kill risk if sustained. The worker finished successfully at 10:08:54. Original public timings record 8,292 seconds for caption generation and 13 seconds for caption statistics; these do not establish the low-SM root cause. Native was last observed running at 02:08:45, before worker completion, and was not queried again after the terminal receipt. No restart, resubmission, cancellation, protocol change or private-log access occurred.

All nine original public artifacts passed SSH transfer and raw/stored SHA verification. The full 1,429,952-byte caption file (337,411-byte deterministic gzip) remains on NAS and in `/tmp/small-vlm-pr50-retained-captions-20261017T0210Z/x-sig-s43/`; its exact index is in `setup/evidence/post-eval-x-sig-s43-captions-a01/retained-artifacts.json`. Alert provenance, original timings and completion evidence are in `setup/evidence/alert-low-sm-last-caption-20261017T0210Z/`. The original 25 MiB Git cap remains unchanged.

There are now no active native or PID monitors. The two earlier judge failures remain unresolved, so the five new judge submissions, retries and PR51 smoke judge/formal remain on hold. PR50 final evaluation, statistics and W&B are not complete.

### 2026-10-17 manual judge submission

The user requested judge submission and then explicitly limited this round to submission and verification, keeping the existing automation PAUSED. This authorizes the previously unsubmitted judges listed below; it does not retry the two failed PR50 judges. At 11:02–11:04 UTC, 5 new create-only CPU judge controllers each submitted once with exit 0 from immutable source `a03c4df34ea74dd5ee2b3cb5ecdb28e5fc92a9a7`. Each job keeps three original judge passes over the 300 existing final captions (14965 checklist items per pass), WORKERS=8 and the original judge core, using zero GPUs / two CPUs / 8192 MiB. Existing captions, successful evaluations and training are reused unchanged.

| Arm/seed   | New native job     | Trial       | Initial native status |
| ---------- | ------------------ | ----------- | --------------------- |
| x-none-s42 | `8013b505535c99cc` | `303756546` | queued (3)            |
| x-sig-s42  | `82e5c44c7cf6cf5e` | `303756549` | queued (3)            |
| x-dist-s43 | `5b70d4f76d681ec6` | `303756555` | queued (3)            |
| x-none-s43 | `1dbe9c329de5b36f` | `303756559` | queued (3)            |
| x-sig-s43  | `767f16eb16ad9352` | `303756561` | queued (3)            |

Native readback at 2026-10-17T11:04:51.174789+00:00 confirms the exact nine-job submission inventory across PR50/51; these 5 jobs are queued, with no worker completion. All public submission/controller receipts were transferred by SSH and verified byte-for-byte against their SHA256; evidence: `setup/evidence/judge-user-20261017/initial-observation.json` and `public/`. All new submission controllers are consumed; never invoke them again, including `--validate`. A new worker wrapper records only allowlisted error categories and numeric HTTP status from new child output, without reading any private log or altering scientific parameters. There is no automatic retry.

All ten original formal training runs and all 50 score / 10 caption GPU evaluations were already complete. Judge accounting is now three complete, two failed with their valid partial rows retained, and these five first submissions queued. The previous X-dist42 / N-dist42 failures remain unretried; their root causes are still unestablished. Campaign statistics, remaining final summaries/collects and W&B completion remain pending, so this PR is still running.

The ten-minute automation remains PAUSED at the user's explicit request. No training, GPU evaluation, completed judge, summary, collection or prior controller was rerun.

### 2026-10-17 upstream judge repair and completed manual judges

The first submissions recorded above are now terminal: all 5 workers passed/completed with exit 0 and child exit 0. Public completion, source identity, every output byte/hash, unique image IDs, caption identity, status, finite metrics, and original metadata were verified. This is actual worker completion, not an inference from a queued native status; no later native query was made for these terminal jobs.

| Arm/seed   | Job                | Worker finished (UTC)            | Verified passes |
| ---------- | ------------------ | -------------------------------- | --------------- |
| x-none-s42 | `8013b505535c99cc` | 2026-10-17T11:42:33.686854+00:00 | 3               |
| x-sig-s42  | `82e5c44c7cf6cf5e` | 2026-10-17T11:42:01.422712+00:00 | 3               |
| x-dist-s43 | `5b70d4f76d681ec6` | 2026-10-17T11:39:29.789222+00:00 | 3               |
| x-none-s43 | `1dbe9c329de5b36f` | 2026-10-17T11:40:02.443166+00:00 | 3               |
| x-sig-s43  | `767f16eb16ad9352` | 2026-10-17T11:40:12.899241+00:00 | 3               |

All original public worker files and all complete judge outputs were SSH-transferred, SHA256-checked, and retained as deterministic gzip with both compressed and uncompressed hashes. Originals remain on NAS. The exact source paths, raw/stored sizes and hashes, and local retained paths are in `setup/evidence/judge-user-complete-20261017/retained-originals.json`; semantic validation is in `validation.json`. Large originals are retained outside Git to preserve the existing artifact cap, not missing or re-evaluated.

The captain identified upstream fix `1c9c013909744a6936f0f91c155a960dc4b1f113`, already merged through PR61 as `5a340e9fcefcb4f335d275f340317a6c9a37db13`. Because this was a squash, the original fix is not a literal ancestor; both commits contain byte-identical `devtools/eval_capeval_judge.py` (SHA256 `072ec51291c08d4555734bbaba1ab82eea7fc9543cb10e758d479c123e6e56f7`). The user explicitly requested the fix and rerun. Only that judge file and its original regression test were backported; the remaining approved model/training core is unchanged. Four upstream offline cases pass (retry 408/429/503, reject 400); two additional offline resume cases on PR50 prove missing-image-only requests, preserved old JSONL bytes, and rejection of changed captions. No live API test was used.

Each new judge completed all three original passes of 300 images and 14965 checklist items (WORKERS=8, no LIMIT). Combined with the previous three completed judges, eight of ten groups are fully complete. The two original failed groups are the only recovery targets; their retained 1198 valid image-pass records will be kept, and only 602 missing image-pass evaluations are requested. The old failures exposed only RuntimeError in public evidence: HTTP 408 remains a plausible explanation, not a confirmed original error. No private log was read. Final campaign summaries/statistics/collection remain incomplete; this is not yet a results-stage report.

#### Two original failed judges: manual partial recovery

At 12:40 UTC two new create-only CPU jobs were submitted once from immutable source `8e1cb09062077d0e069e2a85b76163dc0d054277`. Source, manifest, the exact upstream fix, original core with only the approved two-file exception, original caption/benchmark hashes, and every retained partial byte were checked before submission. Each job requests zero GPUs / two CPUs / 8192 MiB / one worker; original API WORKERS=8, three total passes, 300 images, 14965 items and no LIMIT remain unchanged. No prior controller was invoked.

| Group      | New job            | Trial     | Native readback                                | Missing image-pass evaluations |
| ---------- | ------------------ | --------- | ---------------------------------------------- | ------------------------------ |
| x-dist-s42 | `48cdcb96916d893c` | 303758122 | queued (3) at 2026-10-17T12:41:12.403601+00:00 | 1                              |
| n-dist-s42 | `2a6054d472041997` | 303758129 | queued (3) at 2026-10-17T12:41:22.064475+00:00 | 601                            |

Recovery output is separate: `eval/<name>/judge-resume408-a01/`. All 18 original public partial files stay unchanged in the original `judge/` directories. X-dist42 passes 1–2 are copied byte-identically and never invoked; pass 3 appends only its missing image. N-dist42 resumes the one missing image in pass 1 and runs its previously unstarted passes 2–3. The worker verifies old successful JSONL prefixes and original file hashes afterward.

The old failed jobs `d7da8049dd04ecea` and `c62c769452c7c254` remain terminal historical attempts, not active jobs. The new submission controllers are also consumed; never invoke them again, including `--validate`. All public submission/controller receipts were transferred and SHA-verified in `setup/evidence/judge-resume408-20261017/`. This records successful submission and queued readback, not recovery completion. The user-requested ten-minute automation stays PAUSED; no formal training or successful judge was rerun.
