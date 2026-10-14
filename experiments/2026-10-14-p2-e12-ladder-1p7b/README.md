---
id: 2026-10-14-p2-e12-ladder-1p7b
title: "[P2 · Gate B] E1.2 1.7B rung of the model x data scaling ladder"
# proposed -> approved -> running -> results -> done, or abandoned (docs/experiment-workflow.md)
status: proposed
owner: firstmate (svlm-campaign-linear)
# The agent that launches it once approved. The runner:<name> label on the Linear issue wins over this field; empty means tillicum, the captain's own agent (docs/experiment-workflow.md#runners).
runner: seed
question: At Qwen3-1.7B, how does the native-minus-encoder gap change with caption data from 0.05M to 5.3M samples, for the prior-free and the best distilled native recipe?
pr: # full https:// URL once the PR is open
# Linear issue (e.g. SMA-12) where the captain discusses and approves; `new --from-linear`, `new --create-linear` or `link` fills it.
linear: SMA-43
# Becomes exp/sma-12-YYYY-MM-DD-slug when linked, so Linear's GitHub integration links the PR.
branch: exp/sma-43-2026-10-14-p2-e12-ladder-1p7b
# Full SHA the jobs run, recorded at approval. Later commits may only touch experiments/.
commit:
config: exp-campaign-<arm> (one config per arm; the model file follows --size)
launcher: uv run --no-sync python devtools/campaign.py submit <arm> --size 1.7b --seed 42 --schedule <wsd|wsd-0.05m|wsd-0.1m|wsd-0.33m|wsd-1.33m>
# The cluster profile the jobs run on (docs/clusters/<name>.md); required once launched.
cluster:
# Absolute path on the runner's cluster, normally $VLM_RUNS_ROOT/<id>.
output_root: $VLM_RUNS_ROOT/2026-10-14-p2-e12-ladder-1p7b
gpu_budget: about 420 for the ladder (3-4 arms x about 105), about 60 for the N-best Stage-1, about 70 for second seeds at 1.33M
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

# [P2 · Gate B] E1.2 1.7B rung of the model x data scaling ladder

**Phase 2, gated on Gate B.**
It stays proposed until the captain has read Phase 1 (both E1.1 sizes and the funded Gate-A items) and chosen N-best, whether X-dist joins the ladder, whether external arms use PORTAL connectors, and whether this rung runs.
Runs on the external cluster (runner `seed`); the Linear issue carries `runner:seed`.
Every arm of the comparison runs on that cluster with one slice shape.
Before approval it needs a PR from its `exp/*` branch once the code it names has landed on main, and the runner's smoke evidence on that PR.
Design report: `/gpfs/projects/krishna/jiaweigu/firstmate/data/svlm-paper-exp-design/report.md` (sections cited below); summary: <https://linear.app/leonardo6/document/how-native-are-native-vlms-training-campaign-design-summary-a1125cf6377d>.

## Question and hypothesis

Following 2609.35457, the encoder-free gap shrinks with model size faster than with data; under H\* a distilled native closes more of it at every rung than raw-patch native does.
Each rung gives the gap Delta(N, D) at five data points; the four rungs together fit L(N, D) = E + A N^-alpha + B D^-beta per arm, compared with 2609.35457's exponents (ours start from a pretrained language model, so they are not expected to match).
This issue is the 1.7B rung; each rung is approved separately so the 8B rung can be dropped at Gate B (section 14 decision 10 recommends running all four).

## Design

### Settings shared by every arm

| Setting                   | Value                                                                                                                                                                                                                                                                                                                                                                        |
| ------------------------- | ---------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| Language model            | Qwen3-1.7B, pretrained, fully trainable, DDP                                                                                                                                                                                                                                                                                                                                 |
| Steps and samples         | one WSD run to 5.3M samples (90,668 steps at 64k tokens per step), nested in the seed-42 order with no repetition; cooldown branches end at 0.05M, 0.1M, 0.33M and 1.33M samples (about 850, 1,700, 5,670 and 22,667 steps), five data points in all                                                                                                                         |
| Tokens per step and slice | 8 GPUs (one node) x GA 1 x 8,000 tokens per GPU = 64k tokens per step                                                                                                                                                                                                                                                                                                        |
| Optimizer and schedule    | AdamW (0.9, 0.999), weight decay 0, clip 1.0; LR 2e-5 for every trainable group; 680 warmup steps (Phase 1's 3%, the same for the main run and every branch), constant LR, and a 20% linear cooldown to 0: the branch for endpoint D starts from the main run's state at 0.8 D (`trainer.branch_from_checkpoint`) and cools over 0.2 D; the main run cools over its last 20% |
| Precision                 | fp32 master weights for every trainable tensor (towers, connectors, visual experts, language model); bf16 autocast compute                                                                                                                                                                                                                                                   |
| Teacher                   | none in the ladder runs themselves, unless N-best's Gate-B recipe includes retention or KD (fp32 teacher compute)                                                                                                                                                                                                                                                            |
| Data and order            | encoder-recap-clean-v1 (7,046,382 records, the three contaminated records skipped), streamed from Azure `yiming/encoder-recap-clean-v1` (`VLM_RECAP_WDS`); the seed also shifts the stream (`dataset.stream_seed_offset` = seed - 42), so arms with the same seed and slice shape see the identical sample order and seed 42 keeps the order of every earlier run            |
| Vision input              | SigLIP2 NaFlex preprocessing, 16-px patches, at most 256 patches per image; the native stem and the SigLIP2 tower get the same pixels and the same token count                                                                                                                                                                                                               |
| Native front end          | linear patch stem without a per-patch LayerNorm; bidirectional attention among an image's own tokens (`image_encoder` mask); 2D mixed MRoPE                                                                                                                                                                                                                                  |
| External interface        | tower output -> 2-layer MLP connector -> language model input; tower, connector and language model all trainable                                                                                                                                                                                                                                                             |
| Prompt contract           | plain caption template, EOS terminal, no read token (the ARM-E contract)                                                                                                                                                                                                                                                                                                     |
| Throughput levers         | default throughput levers on, `compile_decoder_layers` off, never toggled mid-run                                                                                                                                                                                                                                                                                            |
| Environment               | the `small-vlm-t214` lock (torch 2.14.1, transformers 5.19.0) built from `uv.lock`                                                                                                                                                                                                                                                                                           |
| Checkpoints               | the stable-phase states at 0.8 x each endpoint (kept with optimizer state for branching), every cooldown endpoint, and 10k-step milestones; finals and cooldown endpoints go back to Azure                                                                                                                                                                                   |
| Training dynamics         | N7: the COCO-1000 shuffled-image gap at every milestone (`eval_tier_a.sh --milestone`); per-layer text-to-image attention mass and the share of gradient norm on visual parameters are not logged by the current code (to be added, or measured on the returned milestones)                                                                                                  |
| Stage-1 for N-best        | N-best at this size starts from a new Stage-1 ARM-E run with an fp32-computed teacher (ImageNet-1k, 10 epochs, SigLIP2 target, the 0.6B recipe scaled to this size), per the captain's teacher-precision decision (SMA-4) (8 GPUs x about 7 h, about 60 GPU-h)                                                                                                               |

### Arms

| Arm                  | Interface                                                | Visual prior and init                                                                                                                                                                                                                                                              | Trainable (fp32 masters) | LR                                      | Teacher (compute)                    | Seeds | Launcher arm / config            | GPU-h                   |
| -------------------- | -------------------------------------------------------- | ---------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- | ------------------------ | --------------------------------------- | ------------------------------------ | ----- | -------------------------------- | ----------------------- |
| X-sig                | external SigLIP2 tower + MLP                             | pretrained SigLIP2 `google/siglip2-so400m-patch16-naflex` at `cc24074f717b612951c2dead130904ab9b65a81e`; connector random or PORTAL (Gate B)                                                                                                                                       | tower, connector, LM     | 2e-5                                    | none                                 | 42    | `x-sig` / `exp-campaign-x-sig`   | about 105               |
| N-none               | inside the backbone: ARM-E                               | none: language-copy visual Q/K/V/O, new linear stem                                                                                                                                                                                                                                | LM, visual Q/K/V/O, stem | 2e-5                                    | none                                 | 42    | `n-none` / `exp-campaign-n-none` | about 105               |
| N-best               | inside the backbone: ARM-E (+ the Gate-B recipe changes) | ImageNet-distilled; N-best at this size starts from a new Stage-1 ARM-E run with an fp32-computed teacher (ImageNet-1k, 10 epochs, SigLIP2 target, the 0.6B recipe scaled to this size), per the captain's teacher-precision decision (SMA-4) (8 GPUs x about 7 h, about 60 GPU-h) | per the Gate-B recipe    | 2e-5 (or the D2.7 visual LR if adopted) | per the Gate-B recipe (fp32 compute) | 42    | defined at Gate B                | about 105               |
| X-dist (conditional) | external ARM-E tower + MLP                               | the same Stage-1 as N-best                                                                                                                                                                                                                                                         | tower, connector, LM     | 2e-5                                    | none                                 | 42    | `x-dist` / `exp-campaign-x-dist` | about 105 (if it joins) |

Arms: X-sig, N-none and N-best always; X-dist only if E1.1 found a large interface term (Gate B).
All arms of this rung share one slice shape; a slice change (for example 8B moving to 32 GPUs after the throughput benchmark) moves every arm together.
Second seeds: second seeds (43) at 1.33M with the cosine schedule for the three arms (about 70 GPU-h), unless E1.1 at 1.7B already ran two seeds.

### Evaluation and decision rule

| Setting               | Value                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                |
| --------------------- | ---------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| Checkpoints evaluated | every cooldown endpoint (0.05M, 0.1M, 0.33M, 1.33M) and the 5.3M final, full tier A                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                  |
| Metrics               | with `devtools/eval_tier_a.sh` (summary in `tier_a.json`): COCO-1000 caption-token NLL with shuffle and blank gaps (with-EOS numbers kept for the appendix), ReCap-256 image-use gaps (text-only, gray, shuffled), CAPEval C / P / yes-rate; added by later svlm-campaign-eval-code increments and run on the returned checkpoints from the commit that adds them (recorded in the Log): ImageNet attentive probe per layer and 100-class nearest-centroid probe, POPE object statements (AUROC of the image-conditional log-likelihood ratio), SugarCrepe, zero-shot ImageNet-100 by caption likelihood, geometry (N3 CKA and mutual k-NN, PT5 cosine dispersion, effective dimension, norm spread) |
| CAPEval               | 300 images, `max_new_tokens=2048`, greedy, three judge passes; report the mean, the pass-to-pass spread, captions at the cap and looping captions per arm                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                            |
| Primary metric        | held-out caption-token NLL (COCO-1000 and a held-out encoder-recap set) and image-use gaps against log D; CAPEval yes-rate                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                           |
| Decision rule         | the gap Delta(N, D) between each native arm and X-sig and its slope in log D at this N, with intervals from the image bootstrap and the 1.33M second seeds; a gap that closes with D supports "native needs scale", a flat gap a structural or prior explanation, a growing gap data inefficiency, and a gap that closes at small D and reopens says distillation front-loads the prior but caption data cannot keep building it; the fit across rungs is done in E1.3's companion analysis once all rungs finish                                                                                                                                                                                    |
| Statistics            | paired image-level bootstrap (10,000 draws) for every arm difference, two-level for CAPEval (images, then one of the three judge passes); a difference counts only when its CI excludes zero and it exceeds twice the seed spread, and a third seed is added when it falls between one and two seed spreads                                                                                                                                                                                                                                                                                                                                                                                          |
| Held-out set          | a held-out encoder-recap set outside the first 5.3M samples of the seed-42 order                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                     |

### Cost and placement

| Setting | Value                                                                                                                |
| ------- | -------------------------------------------------------------------------------------------------------------------- |
| GPU-h   | about 420 for the ladder (3-4 arms x about 105), about 60 for the N-best Stage-1, about 70 for second seeds at 1.33M |
| Wall    | about 12 h per arm on 8-GPU slices; Stage-1 about 7 h first                                                          |
| Where   | external cluster, runner `seed`, 8-GPU slices                                                                        |

### Open settings for review

- N-best's recipe and whether X-dist joins are Gate-B decisions; the arm row is filled then.
- External connectors start random unless PT1 adopted PORTAL init at Gate B.

### Code status

Pieces marked TBD-in-code are not committed yet; pieces on a sibling branch are named as committed there, and the spec is checked against main before its PR opens.

| Piece                                                                | Owner                           | Status                                                           |
| -------------------------------------------------------------------- | ------------------------------- | ---------------------------------------------------------------- |
| WSD schedule with cooldown branches from saved states                | svlm-campaign-train-code        | on branch fm/svlm-campaign-train-code (9e5ad0e), not yet on main |
| 1.7B model configs and the 8-GPU slice preset                        | svlm-campaign-train-code        | on branch fm/svlm-campaign-train-code (9e5ad0e), not yet on main |
| checkpoint/resume across 24 h walls and checkpoint return at run end | svlm-campaign-train-code / main | on branch fm/svlm-campaign-train-code (9e5ad0e), not yet on main |
| tier-A evaluation `devtools/eval_tier_a.sh`                          | svlm-campaign-eval-code         | on main (6b8e06b)                                                |

## Run

Environment: the external cluster's profile (`docs/clusters/seed.md`, written by runner `seed` with its first PR), venv built from `uv.lock` (torch 2.14.1, transformers 5.19.0), GPU model and count recorded in the profile; submit through `devtools/submit.sh` from a launch checkout at `commit` ([onboarding-external-agent.md](../../docs/onboarding-external-agent.md), steps 10-12); every training arm's command is in [campaign-training.md](../../docs/campaign-training.md).

```bash
ROOT=$VLM_RUNS_ROOT/2026-10-14-p2-e12-ladder-1p7b; export VLM_LOG_DIR=$ROOT/logs VLM_EXPERIMENT=2026-10-14-p2-e12-ladder-1p7b
S1=$(VLM_ARM=s1-arm-e uv run --no-sync python devtools/campaign.py submit s1-arm-e --size 1.7b --seed 42 --sbatch=--parsable)   # N-best's Stage-1, fp32 teacher
for ARM in x-sig n-none <n-best arm> [x-dist]; do   # N-best and X-dist are fixed at Gate B
  # the stable run to 5.3M samples (90,668 steps); it saves the 0.8 x D states the branches start from
  MAIN=$(VLM_ARM=$ARM uv run --no-sync python devtools/campaign.py submit $ARM --size 1.7b --seed 42 --schedule wsd --sbatch=--parsable)
  for D in 0.05m 0.1m 0.33m 1.33m; do
    # submit once the main run has passed 0.8 x D (its saved branch state), as docs/campaign-training.md says
    COOL=$(VLM_ARM=$ARM-$D uv run --no-sync python devtools/campaign.py submit $ARM --size 1.7b --seed 42 --schedule wsd-$D --sbatch=--parsable)
    devtools/eval_tier_a.sh <the branch's final checkpoint> $ROOT/eval/$ARM-$D --name 2026-10-14-p2-e12-ladder-1p7b-$ARM-$D --after $COOL
  done
  devtools/eval_tier_a.sh $ROOT/$ARM/1.7b/s42/wsd/checkpoint-90668 $ROOT/eval/$ARM-5.3m --name 2026-10-14-p2-e12-ladder-1p7b-$ARM-5.3m --after $MAIN
done
# a job that reaches its wall limit saves, stops and requeues itself (train_campaign.slurm), so the 8B runs need no manual resubmission
```

Smoke check before approval: not run yet; the runner runs it once the code named here is on main and records the job ids here.

## Expected outputs

- Checkpoints: `<output_root>/<arm>/stable/` (stable-phase states) and `<output_root>/<arm>-cd<D>/checkpoint-*` (endpoints), returned to Azure.
- Evaluation: `<output_root>/eval/<arm>-<D>/`, collected into `results/` with `experiments.py collect`.

## Evaluation plan

The metrics, checkpoints, primary metric and decision rule are in the Design section's evaluation table, fixed before launch as the workflow requires.
Results use `experiments.py collect` for evaluation outputs and `checkpoint_return.py upload` for checkpoints.

## Results

Filled at the results stage.

## Log

- 2026-10-14: proposed by firstmate (svlm-campaign-linear) from the approved design report (section 14 decisions and the captain's two conditions); code pieces marked TBD-in-code are being built by svlm-campaign-train-code and svlm-campaign-eval-code.
