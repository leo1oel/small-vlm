---
id: 2026-10-14-p1a-n2-cross-wiring
title: "[P1a] N2 Cross-wiring: which side cannot read and which cannot see"
# proposed -> approved -> running -> results -> done, or abandoned (docs/experiment-workflow.md)
status: results
owner: firstmate (svlm-campaign-linear)
# The agent that launches it once approved. The runner:<name> label on the Linear issue wins over this field; empty means tillicum, the captain's own agent (docs/experiment-workflow.md#runners).
runner: seed
question: Does the natively trained language model read SigLIP2 features as well as the encoder-trained one, and are native image rows less readable even for a language model that learned to read?
pr: https://github.com/leo1oel/small-vlm/pull/51
# Linear issue (e.g. SMA-12) where the captain discusses and approves; `new --from-linear`, `new --create-linear` or `link` fills it.
linear: SMA-22
# Becomes exp/sma-12-YYYY-MM-DD-slug when linked, so Linear's GitHub integration links the PR.
branch: exp/sma-22-2026-10-14-p1a-n2-cross-wiring
# Full SHA the jobs run, recorded at approval. Later commits may only touch experiments/.
commit: 579e71c75ebfce3601e2cf2353458844e201b165
config: exp-campaign-n2-cross-wiring
launcher: uv run --no-sync python devtools/campaign.py submit <n2a-sig-tower-ndist-lm|n2b-ndist-tower-sig-lm> --size 0.6b --seed <42|43> --init-state <file>
# The cluster profile the jobs run on (docs/clusters/<name>.md); required once launched.
cluster: merlin
# Absolute path on the runner's cluster, normally $VLM_RUNS_ROOT/<id>.
output_root: /mnt/bn/tiktok-mm-5/aiic/users/liushuai/small-vlm-seed/runs/2026-10-14-p1a-n2-cross-wiring
gpu_budget: 4 jobs x 4 GPUs x about 0.4 h, about 6 GPU-h, plus two CPU jobs that assemble the cross-wired initial weights
# The Slurm jobs (or, off Slurm, launch ids) whose completion finishes the run; move superseded jobs to the Log.
jobs:
  - id: 3ebfd1386290c638
    arm: n2a-s42
    kind: judge
  - id: 5c4683c83001ccb9
    arm: n2a-s43
    kind: judge
  - id: 27d30acbb2cba6c6
    arm: n2b-s42
    kind: judge
  - id: c50b08afd19cb626
    arm: n2b-s43
    kind: judge
result: "At 2,000 steps, n2a recovers 67.6% of X-sig's image use and n2b 100.6% of N-dist's, both still rising from 1,000 to 2,000 steps; N2 closes at this horizon."
# Checkpoints the runner uploads to Azure for later analysis (devtools/checkpoint_return.py): always the final one of every run, plus these steps; optimizer: true adds optimizer and resume state.
return_checkpoints: {steps: [500, 1000], optimizer: false}
# W&B (project small-vlm, group = id; runs are named <id>/<arm>): `experiments.py wandb <id>` and `sync` fill runs with each arm's run URL; report is an optional W&B report URL.
wandb:
  runs:
    n2a-sig-tower-ndist-lm-s42: https://wandb.ai/leonardo666-tsinghua-university/small-vlm/runs/d6d14910d2edb7ce
    n2a-sig-tower-ndist-lm-s43: https://wandb.ai/leonardo666-tsinghua-university/small-vlm/runs/caebf2b27f0f4058
    n2b-ndist-tower-sig-lm-s42: https://wandb.ai/leonardo666-tsinghua-university/small-vlm/runs/133f8208e18d31d9
    n2b-ndist-tower-sig-lm-s43: https://wandb.ai/leonardo666-tsinghua-university/small-vlm/runs/2c2351df3177f2da
  report:
tldr:
  question: Is the native model's weaker image use a reading problem in its language model or a readability problem in its image rows?
  answer: "At 2,000 steps, the native language model reading SigLIP2 (n2a) recovers 67.6% of X-sig's image use, and the encoder language model reading native image rows (n2b) recovers 100.6% of N-dist's; both were still rising from 1,000 to 2,000 steps."
  meaning: "Native image rows are as readable to the encoder-trained language model as to N-dist's own, while the native language model reads SigLIP2 at about two-thirds of X-sig's level; because both arms were still improving, these are 2,000-step values, not plateaus. N2 closes here; a longer or middle-layer rerun is a separate follow-up decided after SMA-55."
  needs_decision:
  progress: Four 2000-step trainings, 16 GPU evals, 12 formal judge passes and all original final/milestone summaries collected; statistics and 4/4 returns complete; original 2000-step deliverables archived; longer-training decision pending; automation PAUSED
  setup:
    Method: Two cross-wirings of the finished E1.1 0.6B models. Arm a feeds X-sig's SigLIP2 tower into N-dist's language model; arm b feeds N-dist's own final image rows into X-sig's language model. In both, the language model and the visual source stay frozen and only a fresh 2-layer MLP connector (PORTAL init) trains.
    Decision rule: 'On the ReCap-256 image-use gap: arm a recovering at least 80% of X-sig''s means the native language model reads well and the representation is the bottleneck; arm b below 50% of N-dist''s while a is high means native image rows are less readable; both high puts the gap in joint training; still rising from 1,000 to 2,000 steps means rerun longer. A difference counts only when its bootstrap CI excludes zero and it exceeds twice the seed spread.'
    Arms: 'a: native LM reads SigLIP2 (compared with X-sig); b: encoder LM reads native rows (compared with N-dist)'
    Model: Qwen3-0.6B from the E1.1 final checkpoints; language model and visual source frozen, connector fp32 with bf16 autocast
    Training: 2,000 steps x 64k tokens (about 117k samples), connector LR 1e-3, 3% warmup then cosine, CE only
    Data: encoder-recap-clean-v1, the seed's sample order (same for both arms of a seed)
    Seeds: 42, 43 (each arm built from that seed's E1.1 pair)
    Evaluation: ReCap-256 image-use gap (primary), COCO-1000 caption NLL, CAPEval C / P (300 images, 3 judge passes); 500 and 1,000-step milestones on ReCap-256
    Compute: merlin, 4 runs x 4 GPUs x under 1 h, about 6 GPU-h
---

# [P1a] N2 Cross-wiring: which side cannot read and which cannot see

**Phase 1a, approved in the design report's section 14 (decisions 1, 2 and 5).**
It launches after the Phase-0 external validation passes (replay inside the band, throughput measured) and the captain approves this issue.
It needs the E1.1 0.6B seed-42 N-dist and X-sig final checkpoints.
Runs on the external cluster (runner `seed`); the Linear issue carries `runner:seed`.
Every arm of the comparison runs on that cluster with one slice shape.
It runs on the cluster that trained the Phase-1a checkpoints.
Before approval it needs a PR from its `exp/*` branch once the code it names has landed on main, and the runner's smoke evidence on that PR.
Design report: `/gpfs/projects/krishna/jiaweigu/firstmate/data/svlm-paper-exp-design/report.md` (sections cited below); summary: <https://linear.app/leonardo6/document/how-native-are-native-vlms-training-campaign-design-summary-a1125cf6377d>.

## Question and hypothesis

If the native-trained language model reads well, feeding it X-sig's tower outputs through a fresh connector recovers most of X-sig's image use, and the representation is the bottleneck; if the encoder-trained language model reads N-dist's image rows poorly while X-sig reads its own tower well, native features are less readable.
It separates "cannot see" from "cannot read" in four short connector-only runs: two cross-wirings, each built once from the E1.1 seed-42 pair and once from the seed-43 pair.

## Design

### Settings shared by every arm

| Setting                   | Value                                                                                                                                                                                                                                                                                                                                                             |
| ------------------------- | ----------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| Language model            | Qwen3-0.6B from a finished E1.1 run, frozen (see the arm table); DDP                                                                                                                                                                                                                                                                                              |
| Steps and samples         | 2,000 optimizer steps (about 117k samples) from the start of the seed's sample order                                                                                                                                                                                                                                                                              |
| Tokens per step and slice | 4 GPUs (one node) x GA 2 x 8,000 tokens per GPU = 64k tokens per step                                                                                                                                                                                                                                                                                             |
| Optimizer and schedule    | AdamW (0.9, 0.999), weight decay 0, clip 1.0; connector LR 1e-3, everything else frozen; 3% warmup, cosine over 2,000 steps                                                                                                                                                                                                                                       |
| Precision                 | fp32 master weights for every trainable tensor (towers, connectors, visual experts, language model); bf16 autocast compute                                                                                                                                                                                                                                        |
| Teacher                   | none (CE only)                                                                                                                                                                                                                                                                                                                                                    |
| Data and order            | encoder-recap-clean-v1 (7,046,382 records, the three contaminated records skipped), streamed from Azure `yiming/encoder-recap-clean-v1` (`VLM_RECAP_WDS`); the seed also shifts the stream (`dataset.stream_seed_offset` = seed - 42), so arms with the same seed and slice shape see the identical sample order and seed 42 keeps the order of every earlier run |
| Vision input              | SigLIP2 NaFlex preprocessing, 16-px patches, at most 256 patches per image; the native stem and the SigLIP2 tower get the same pixels and the same token count                                                                                                                                                                                                    |
| External interface        | tower output -> 2-layer MLP connector -> language model input; tower, connector and language model all trainable                                                                                                                                                                                                                                                  |
| Prompt contract           | plain caption template, EOS terminal, no read token (the ARM-E contract)                                                                                                                                                                                                                                                                                          |
| Throughput levers         | default throughput levers on, `compile_decoder_layers` off, never toggled mid-run                                                                                                                                                                                                                                                                                 |
| Environment               | the `small-vlm-t214` lock (torch 2.14.1, transformers 5.19.0) built from `uv.lock`                                                                                                                                                                                                                                                                                |
| Checkpoints               | milestones at 500, 1,000 and 2,000 steps; all returned to Azure                                                                                                                                                                                                                                                                                                   |
| Frozen parts              | the language model and the visual source of every arm are frozen (`trainer.unfreeze.train_language_model=false`, `train_vision_model=false`); only the fresh connector trains                                                                                                                                                                                     |
| Initial weights           | `devtools/campaign_init_state.py n2a\|n2b` joins the two finished E1.1 checkpoints into one `model.init_state`; `devtools/campaign.py portal <arm> --size 0.6b --target connector` then fits the connector in closed form (PT1) over it                                                                                                                           |

The external interface row describes the cross-wired model: a frozen tower, a fresh MLP connector, a frozen language model.

### Arms

| Arm                             | Language model (frozen)                                          | Visual source (frozen)                                                                                             | Connector (trainable, fp32)    | Seeds (E1.1 pair) | Launcher arm / config                                     | GPU-h   |
| ------------------------------- | ---------------------------------------------------------------- | ------------------------------------------------------------------------------------------------------------------ | ------------------------------ | ----------------- | --------------------------------------------------------- | ------- |
| a: native LM reads SigLIP2      | E1.1 N-dist, text weights only (visual Q/K/V/O and stem dropped) | E1.1 X-sig SigLIP2 tower                                                                                           | fresh 2-layer MLP, PORTAL init | 42, 43            | `n2a-sig-tower-ndist-lm` / `exp-campaign-n2-cross-wiring` | 2 x 1.5 |
| b: encoder LM reads native rows | E1.1 X-sig language model                                        | E1.1 N-dist backbone as a tower (stem, every decoder layer, final norm; the Stage-1 readout), its final image rows | fresh 2-layer MLP, PORTAL init | 42, 43            | `n2b-ndist-tower-sig-lm` / `exp-campaign-n2-cross-wiring` | 2 x 1.5 |

Arm a is read against E1.1 X-sig (same tower, its own trained language model) and arm b against E1.1 N-dist (same image rows, read natively).
Each arm uses the E1.1 checkpoints of the seed it names, and the connector's init seed follows it, so the two runs per arm give a first noise estimate.

### Evaluation and decision rule

| Setting               | Value                                                                                                                                                                                                                                                                                                                                                                                                                                    |
| --------------------- | ---------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| Checkpoints evaluated | the final checkpoint of each run, with COCO-1000, ReCap-256 and CAPEval (no probe or geometry); the 500 and 1,000 milestones with ReCap-256 to show whether 2,000 steps saturate                                                                                                                                                                                                                                                         |
| Metrics               | COCO-1000 caption-token NLL and gaps, ReCap-256 image-use gaps, CAPEval C / P                                                                                                                                                                                                                                                                                                                                                            |
| CAPEval               | 300 images, `max_new_tokens=2048`, greedy, three judge passes; report the mean, the pass-to-pass spread, captions at the cap and looping captions per arm                                                                                                                                                                                                                                                                                |
| Primary metric        | ReCap-256 shuffled-minus-image gap, as a fraction of the matching E1.1 reference (a vs X-sig, b vs N-dist)                                                                                                                                                                                                                                                                                                                               |
| Decision rule         | a recovering at least 80% of X-sig's image use says the native-trained LM reads well and the representation is the bottleneck; b recovering less than 50% of N-dist's image use while a is high says native rows are less readable even to a trained reader; both high says the gap sits in joint training, not in either side; still rising between 1,000 and 2,000 steps means 2,000 steps understate both and the arm is rerun longer |
| Statistics            | paired image-level bootstrap (10,000 draws) for every arm difference, two-level for CAPEval (images, then one of the three judge passes); a difference counts only when its CI excludes zero and it exceeds twice the seed spread, and a third seed is added when it falls between one and two seed spreads                                                                                                                              |

### Cost and placement

| Setting | Value                                                                           |
| ------- | ------------------------------------------------------------------------------- |
| GPU-h   | about 6                                                                         |
| Wall    | under 1 h each, in parallel                                                     |
| Where   | external cluster, runner `seed`, 4-GPU slices, on the cluster that trained E1.1 |

### Open settings for review

- Connector LR 1e-3 (the usual connector-only alignment LR) and 2,000 steps are as implemented; the report fixes only the step count.
- Refit controls (a fresh connector between a model's own tower and language model) are not in this spec; they would need `campaign_init_state.py` to accept the X-sig checkpoint as its own language-model source.

### Code status

Pieces marked TBD-in-code are not committed yet; pieces on a sibling branch are named as committed there, and the spec is checked against main before its PR opens.

| Piece                                                                            | Owner                    | Status            |
| -------------------------------------------------------------------------------- | ------------------------ | ----------------- |
| N2 arms, `exp-campaign-n2-cross-wiring`, `devtools/campaign_init_state.py`       | svlm-campaign-train-code | on main (b055fde) |
| PORTAL connector init (`devtools/campaign.py portal`, `devtools/portal_init.py`) | svlm-campaign-train-code | on main (b055fde) |
| tier-A evaluation `devtools/eval_tier_a.sh`                                      | svlm-campaign-eval-code  | on main (6b8e06b) |

## Run

Environment: the external cluster's profile (`docs/clusters/seed.md`, written by runner `seed` with its first PR), venv built from `uv.lock` (torch 2.14.1, transformers 5.19.0), GPU model and count recorded in the profile; submit through `devtools/submit.sh` from a launch checkout at `commit` ([onboarding-external-agent.md](../../docs/onboarding-external-agent.md), steps 10-12); every training arm's command is in [campaign-training.md](../../docs/campaign-training.md).

```bash
ROOT=$VLM_RUNS_ROOT/2026-10-14-p1a-n2-cross-wiring; export VLM_LOG_DIR=$ROOT/logs VLM_EXPERIMENT=2026-10-14-p1a-n2-cross-wiring
E11=<E1.1 campaign root>; mkdir -p $ROOT/init
for SEED in 42 43; do
  NDIST=$E11/n-dist/0.6b/s$SEED/cosine/checkpoint-22667; XSIG=$E11/x-sig/0.6b/s$SEED/cosine/checkpoint-22667
  # cross-wired initial weights (reads two checkpoints, a few GB: run it on a CPU node, not a login node),
  # then the PORTAL connector over them (one GPU job)
  uv run --no-sync python devtools/campaign_init_state.py n2a --lm $NDIST --tower $XSIG --out $ROOT/init/n2a-s$SEED.safetensors
  uv run --no-sync python devtools/campaign_init_state.py n2b --native $NDIST --stage1 $VLM_CHECKPOINTS/campaign-siglip2-naflex-imagenet-10ep-arm-e-attn-copy/checkpoint-12520 \
    --lm $XSIG --out $ROOT/init/n2b-s$SEED.safetensors
  for ARM in n2a-sig-tower-ndist-lm n2b-ndist-tower-sig-lm; do
    BASE=$ROOT/init/${ARM:0:3}-s$SEED.safetensors
    PORTAL=$(uv run --no-sync python devtools/campaign.py portal $ARM --size 0.6b --seed $SEED --target connector \
      --base-init-state $BASE --out $BASE.portal.safetensors --sbatch=--parsable)
    TRAIN=$(VLM_ARM=$ARM-s$SEED uv run --no-sync python devtools/campaign.py submit $ARM --size 0.6b --seed $SEED --init-state $BASE.portal.safetensors --no-eval \
      --sbatch=--parsable --sbatch=--dependency=afterok:$PORTAL)
    devtools/eval_tier_a.sh $ROOT/$ARM/0.6b/s$SEED/cosine/checkpoint-2000 $ROOT/eval/$ARM-s$SEED --name 2026-10-14-p1a-n2-cross-wiring-$ARM-s$SEED --after $TRAIN
    for STEP in 500 1000; do devtools/eval_tier_a.sh $ROOT/$ARM/0.6b/s$SEED/cosine/checkpoint-$STEP $ROOT/eval/$ARM-s$SEED-$STEP --milestone --after $TRAIN; done
  done
done
```

Smoke check before approval: not run yet; the runner runs it once the code named here is on main and records the job ids here.

## Expected outputs

- Checkpoints: `<output_root>/<arm>/<size>/s<seed>/<schedule>/checkpoint-2000`, returned to Azure with `checkpoint_return.py upload` (or `RETURN_CHECKPOINTS=1` at the end of the job).
- Logs: `<output_root>/logs/<job name>-<job id>.out`; W&B runs `<id>/<arm>-s<seed>`.
- Evaluation: `<output_root>/eval/<arm>-s<seed>/` (tier A) and `.../judge/pass-{1,2,3}/`, collected into `results/<arm>-s<seed>/` with `experiments.py collect`.

## Evaluation plan

The metrics, checkpoints, primary metric and decision rule are in the Design section's evaluation table, fixed before launch as the workflow requires.
Results use `experiments.py collect` for evaluation outputs and `checkpoint_return.py upload` for checkpoints.

## Results

**Decision (project owner, 2026-10-18):** N2 closes with its 2,000-step numbers: n2a recovers 67.6% of X-sig's image use and n2b 100.6% of N-dist's, both still rising from 1,000 to 2,000 steps. The triggered longer-training condition is not run under this experiment, and no extra seed is added for the secondary flags; any longer or middle-layer rerun becomes a separate follow-up, decided after SMA-55.

### Original 2,000-step runs complete; saturation condition requires review (2026-10-18)

All four formal training runs and all 16 original GPU evaluations passed. All four formal judges are now terminal **passed/completed, exit0/child0**, with three passes of 300 unique images and 14,965 checklist items per pass, WORKERS8 and LIMIT unset. Worker completions occurred at 09:19:55–09:20:44 UTC. No post-terminal native query, GPU rerun, new judge call or caption regeneration was used for this closeout.

The four final summaries/collections completed at 10:31:31 UTC with zero GPU/API calls. All 130 public result/control files (2,722,521 stored bytes) passed SSH full-byte transfer and original collect decompression SHA checks. [Final collection evidence](setup/evidence/final-four-complete-20261018-a01/transfer-and-validation.json). Twenty public judge worker files and all 84 full judge outputs (147,081,706 raw bytes; 22,143,082 retained gzip bytes) passed original artifact/output hashes and semantic checks. [Judge validation](setup/evidence/formal-judge-complete-20261018-a01/transfer-and-validation.json), [exact retained originals index](setup/evidence/formal-judge-complete-20261018-a01/retained-originals.json). NAS originals and complete local gzip copies remain retained.

**The original saturation condition is triggered for both arms.** From 1,000 to 2,000 steps, the primary ReCap shuffled-minus-image gap still rises in both seeds; each paired 95% CI excludes zero, and each mean increase exceeds twice the within-arm seed spread. The approved decision rule says an arm still rising at this point is rerun longer. The present 2,000-step measurements therefore do not settle the reading-versus-representation question. The longer horizon and restart/schedule contract have not been fixed; no additional training is submitted by this closeout.

### Primary metric and same-seed references

Fractions are N2 gap divided by its matching E1.1 same-seed reference, with paired image-bootstrap 95% CIs (10,000 draws). The mean of seed fractions is 67.5630% for n2a and 100.5726% for n2b; the ratios of arm mean gaps are 67.5611% and 100.5706%, respectively. These across-seed summaries are descriptive.

| Run     | ReCap gap | Same-seed reference gap | Recovered fraction (95% CI) |
| ------- | --------: | ----------------------: | --------------------------: |
| n2a-s42 |  0.409874 |                0.612257 |       66.94% [65.81, 68.12] |
| n2a-s43 |  0.414914 |                0.608547 |       68.18% [67.09, 69.30] |
| n2b-s42 |  0.251140 |                0.251183 |      99.98% [98.06, 101.95] |
| n2b-s43 |  0.252397 |                0.249497 |     101.16% [99.20, 103.18] |

At 2,000 steps, n2a is below the pre-specified 80% threshold; n2b is near its native reference and does not meet the below-50% condition. This does not establish a permanent reading failure in n2a: both arms are still improving. The “both high” and “a high, b low” causal interpretations are not supported at this horizon. [Fractions and method](results/campaign-statistics-20261018-a01/image-use-fractions.json).

| Comparison (B minus A)  | Mean primary difference | Seed spread | Seed42 paired 95% CI   | Seed43 paired 95% CI   | Original verdict |
| ----------------------- | ----------------------: | ----------: | ---------------------- | ---------------------- | ---------------- |
| n2a minus X-sig         |               -0.198008 |    0.005040 | [-0.212155, -0.192862] | [-0.202873, -0.184466] | counts           |
| n2b minus N-dist        |               +0.001428 |    0.001686 | [-0.004953, +0.004810] | [-0.002025, +0.007839] | noise            |
| n2a CP2000 minus CP1000 |               +0.025622 |    0.009108 | [+0.025730, +0.029586] | [+0.021779, +0.025555] | counts           |
| n2b CP2000 minus CP1000 |               +0.025674 |    0.006960 | [+0.026591, +0.030572] | [+0.021278, +0.024401] | counts           |

All six comparisons use the unchanged original `eval_stats.decide` implementation, fixed bootstrap seed20261014, 10,000 paired image draws and two-level CAPEval resampling. [Inputs, source hashes and outputs](results/campaign-statistics-20261018-a01/). Original secondary-metric `add a seed` flags are retained: n2a versus X-sig COCO shuffled gap and CAPEval P, and n2b versus N-dist CAPEval C. Their interpretation and any extra seed await captain review; none was added. The exploratory CP500→1000 comparisons also retain their original seed-noise flags.

### Checkpoint trajectory

| Run     | CP500 ReCap gap |   CP1000 |   CP2000 |
| ------- | --------------: | -------: | -------: |
| n2a-s42 |        0.264657 | 0.382218 | 0.409874 |
| n2a-s43 |        0.344407 | 0.391326 | 0.414914 |
| n2b-s42 |        0.195705 | 0.222614 | 0.251140 |
| n2b-s43 |        0.210963 | 0.229574 | 0.252397 |

Eight CP500/1000 ReCap summaries/collections were already completed once and remain unchanged. [Original milestone evidence](setup/evidence/formal-milestones-complete-20261018-a01/transfer-and-validation.json).

### Final COCO and CAPEval measurements

| Run     | COCO caption-token NLL | CAPEval C mean / pass range | CAPEval P mean / pass range | Looping / 300 | At cap / 300 |
| ------- | ---------------------: | --------------------------: | --------------------------: | ------------: | -----------: |
| n2a-s42 |               4.468052 |            55.9550 / 0.4611 |            65.4279 / 0.5958 |            53 |           40 |
| n2a-s43 |               4.469995 |            55.4984 / 0.8286 |            67.8429 / 1.1679 |            47 |           37 |
| n2b-s42 |               4.617302 |            39.2605 / 0.5546 |            39.5904 / 0.4914 |            47 |           24 |
| n2b-s43 |               4.631013 |            40.9244 / 0.6415 |            38.0634 / 0.8574 |            49 |           23 |

“Pass range” is maximum minus minimum of the three original passes. All per-pass values, two-level CIs and COCO gaps are in [descriptive results](results/campaign-statistics-20261018-a01/descriptive-results.json) and each run’s `tier_a.json`. Looping/capped captions are preserved, not excluded or treated as a new failure threshold.

### Return and reporting status

All four original model returns are complete. The original once-only controller finished **passed/exit0 at 11:22:48 UTC (19:22:48 Singapore)**, with zero GPU/judge calls. All 12 requested checkpoints (CP500/1000/2000 for each run), 108 files and 53,613,649,692 bytes have original full-blob Azure readback receipts. These receipts and the original train collections are now archived on this branch: 90 public files, 9,392,001 stored bytes, with every transferred byte/SHA and original collect decompression SHA verified. [Transfer validation](setup/evidence/model-return-complete-20261018-a01/transfer-and-validation.json), [scope and terminal validation](setup/evidence/model-return-complete-20261018-a01/closeout-validation.json).

| Run     | Completed (UTC) | Requested files | Returned bytes | Azure record                                         |
| ------- | --------------- | --------------: | -------------: | ---------------------------------------------------- |
| n2a-s42 | 09:22:54        |              27 | 12,167,724,271 | [checkpoints.json](results/n2a-s42/checkpoints.json) |
| n2a-s43 | 09:54:38        |              27 | 12,167,724,364 | [checkpoints.json](results/n2a-s43/checkpoints.json) |
| n2b-s42 | 10:37:43        |              27 | 14,639,100,430 | [checkpoints.json](results/n2b-s42/checkpoints.json) |
| n2b-s43 | 11:22:48        |              27 | 14,639,100,627 | [checkpoints.json](results/n2b-s43/checkpoints.json) |

The return scope excludes optimizer state; full-state presence verification is not a claim that every optimizer/RNG byte was hashed. All NAS run/checkpoint directories and results clones remain retained until captain confirmation. No original upload, train collection or experiment was rerun.

All four original W&B runs were already verified finished at step2000. [Original W&B evidence](setup/evidence/wandb-closeout-20261018-a01/).

![Formal training loss](figures/formal-training-loss.png)

The original 2,000-step experiment deliverables are complete and archived. This PR remains **running** pending review of the triggered longer-training condition and its horizon/restart/schedule contract. There are zero active GPU, judge or model-return jobs/controllers. All terminal jobs and consumed controllers are excluded from polling/reinvocation. The user-requested automation remains **PAUSED**. No all-nine completion table or automation deletion has occurred.

## Log

- 2026-10-14: proposed by firstmate (svlm-campaign-linear) from the approved design report (section 14 decisions and the captain's two conditions); code pieces marked TBD-in-code are being built by svlm-campaign-train-code and svlm-campaign-eval-code.

- 2026-10-15: local command correction: added `--no-eval` to the training submission so `TRAIN` captures the raw parsable job id instead of the campaign's job-list output, and the existing explicit final and milestone evaluation commands remain the only evaluation submissions. No training settings or evaluation criteria changed.

- 2026-10-16 23:51 UTC: the four same-seed E1.1 final model audits are now available. Pinned the actual N-dist/X-sig seed-42/43 completion and model size/SHA/mtime, and the unchanged Stage-1 readout identity in `setup/assembly-inputs-a01.json`. Prepared two 0-GPU/8-CPU/64-GiB native assembly workers, one per seed, running the original approved `campaign_init_state.py n2a` and `n2b`, with CPU tensor equality/finite validation and full-byte output return. No optimizer/RNG byte gate was added. PORTAL, actual-source launch smoke and formal training follow only their real prerequisites; none has been submitted yet. The existing local `--no-eval` command correction is preserved.

- 2026-10-16 23:54 UTC: the two original CPU assembly jobs were each submitted once with exit 0 from immutable source `a7a1cd209730573fbc2f70cc8c44b412ac2ad2cf`: seed 42 `ec7e6722b31099e4`, seed 43 `79b2a5542ae1edcf`. Batch receipt `69c127f94b19b21a53fec8a348f8170be5b195cd78b28128d68dfab83b181a1b` confirms both submissions. The submit controller is consumed and complete; never invoke or validate it again. Eight original public receipts/logs were transferred with matching SHA; source freeze, invocation and native observations are in `setup/evidence/assembly-submit-a01/`. Submission is not assembly completion. PORTAL, actual-source smoke and four formal training jobs remain unsubmitted pending verified assembly outputs.

- 2026-10-17 00:30 UTC: both original CPU assembly workers are terminal passed/exit0 and native finished. All four N2a/N2b seed42/43 outputs were published create-only and full-byte read back by the workers; exact tensor name/shape/dtype/value and finiteness checks passed, with no connector tensors. Twenty-six public worker/sidecar originals were transferred with exact hashes; evidence is in `setup/evidence/assembly-complete-a01/`. These two jobs are removed from native monitoring and must never be re-run. Prepared the four original one-H100 PORTAL connector jobs (8 CPU/128000 MiB each), first1024 images/rank512/KV128, using both init-state and base-init-state per the original campaign documentation. The verified canonical NAS corpus is reused without a new full download. Original campaign/portal core is unchanged; worker-local runtime/cache, immutable parent hash/copy, bad-GPU guards and create-only output publication are enforced. Actual-source smoke and formal training remain unsubmitted pending successful PORTAL outputs.

At 2026-10-17T00:35:10.394719+00:00 the four original PORTAL connector jobs controller was invoked exactly once (PID880001), after immutable source/core/manifest/input validation. All 4 actual submissions returned exit0; batch completion SHA `08ced04363b44b242eabf2576ae1bd4b0280a013677ff187bf9f63f0a145eec3`. The submit controller is consumed and terminal: never invoke it again, including --validate, or poll its PID. Actual jobs: `portal-n2a-s42-a01` = `a9f5e07b7d7dc93a`, `portal-n2a-s43-a01` = `3cbd6e03ec11fa2c`, `portal-n2b-s42-a01` = `f4a601b43cc2fd82`, `portal-n2b-s43-a01` = `b135ba161642cf82`. Original public receipts were SSH-transferred and hash verified. See `setup/evidence/portal-submit-a01/native-observation.json` for the first native status; submission is not worker completion. Actual-source smoke and formal training are still unsubmitted until the original successful PORTAL prerequisites.

- 2026-10-17 01:07 UTC: all four original PORTAL jobs are terminal passed/exit0/native finished. Twenty-eight public worker/sidecar files were transferred with exact SHA; original worker validation confirms fp32 finite connector tensors and exact preservation of all other parent tensors, first1024 images/rank512/KV128, create-only publication and full-byte output readback. Independent NAS size/mtime/source checks passed; evidence and all four model hashes are in `setup/evidence/portal-complete-a01/`. No PORTAL is re-run or queried again. Prepared four original launch-smoke GPU segments, one per actual PORTAL arm/seed: 4 optimizer steps with unchanged 2000-step horizon, GA2/8000 tokens/connector-only LR1e-3, then four COCO and four CAPEval images, greedy MATH SDPA/cap1024. Each uses one H100/8CPU/128000MiB, original train/eval launchers, pinned parent full-byte local copy, existing verified NAS corpus and benchmark hashes, worker-local runtime/cache, create-only run/eval directories and STOP/no-auto-retry. PR50 has two failures in the original judge stage; therefore these GPU segments make zero judge calls. The required one-pass smoke judge and all formal training remain held until the judge issue is resolved and the full original smoke passes. A successful GPU segment alone will not count as the full launch smoke.

At 2026-10-17T01:08:25.985575+00:00 the GPU smoke submit controller was invoked exactly once (PID889551) from immutable source `091441738e61470927f68e2e4891f2a6fe5d3429`; all four native submissions returned exit0. Actual jobs: `smoke-gpu-n2a-s42-a01` = `1d3e284a4f4b501a`, `smoke-gpu-n2a-s43-a01` = `49783aab23c802cd`, `smoke-gpu-n2b-s42-a01` = `1f5185eaa4a964a4`, `smoke-gpu-n2b-s43-a01` = `65196d7fa1de6c7e`. Twelve original public receipts/logs (8068bytes) were transferred with exact SHA. The submit controller is consumed and terminal; never invoke it again, including --validate, or poll its PID. Source freeze, invocation and initial native observations are in `setup/evidence/smoke-gpu-submit-a01/`. GPU smoke submission is not success or full launch-smoke completion; no smoke judge or formal training was submitted.

- 2026-10-17 01:24 UTC observation: the original GPU smoke jobs for n2a seed43 (`49783aab23c802cd`) and n2b seed43 (`65196d7fa1de6c7e`) are terminal passed/completed/exit0/child0, native finished. Each passed the original four ordered finite training steps with the 2000-step schedule, CP4/global4/world1, fp32 parameters and bf16 autocast, then the four-image COCO and CAPEval checks (greedy MATH SDPA/cap1024). Thirty-four original public files, 85319 bytes, were SSH-transferred with exact SHA. Independent checks matched trainer state/precision/marker, original model hashes with evaluation provenance, finite COCO rows, exact caption image identities and all output hashes; full optimizer/RNG/Energon state presence was checked without claiming those state bytes were hashed. Evidence: `setup/evidence/smoke-gpu-s43-complete-a01/`. Both jobs are removed from native monitoring and must not be rerun. Only the two seed42 GPU smoke jobs remain active as of the observation, with inputs verified and no completion. The required one-pass judge is still held after the two upstream judge failures: `judge_pending:true`, `formal_allowed:false`. No new judge or formal training was submitted, and this GPU-only completion is not a full launch-smoke pass. The canonical remaining monitor and fresh PR/other-active-job snapshots are in `setup/evidence/heartbeat-20261017T0128Z/`.

- 2026-10-17 01:34 UTC observation: the remaining n2a seed42 (`1d3e284a4f4b501a`) and n2b seed42 (`1f5185eaa4a964a4`) original GPU smoke jobs are terminal passed/completed/exit0/child0, native finished. Both passed four ordered finite training steps, CP4/global4/world1, the original 2000-step schedule and precision contract, and four COCO plus four CAPEval images. Thirty-four original public files (95691 bytes) were SSH-transferred and independently validated against their original hashes, training state/markers, model-hash evaluation provenance, exact evaluation image identities and metadata. Evidence: `setup/evidence/smoke-gpu-s42-complete-a01/`. All four original GPU smoke jobs are now complete; their monitors are disabled. Full-state presence is verified without claiming optimizer/RNG bytes were hashed. The original one-pass judge requirement is unchanged and remains held pending a determined cause and targeted recovery for the upstream failures; `judge_pending:true`, `formal_allowed:false`. No judge API call, repeated training/evaluation, or formal submission occurred.

### 2026-10-17 manual judge submission

The user requested judge submission and then explicitly limited this round to submission and verification, keeping the existing automation PAUSED. This authorizes the previously unsubmitted judges listed below; it does not retry the two failed PR50 judges. At 11:02–11:04 UTC, 4 new create-only CPU judge controllers each submitted once with exit 0 from immutable source `3210e4ed7a7086f7e7e439f1a78614540410dc99`. Each job keeps one original judge pass over the four existing smoke captions (158 checklist items), WORKERS=8 and the original judge core, using zero GPUs / two CPUs / 8192 MiB. Existing captions, successful evaluations and training are reused unchanged.

| Arm/seed | New native job     | Trial       | Initial native status |
| -------- | ------------------ | ----------- | --------------------- |
| n2a-s42  | `1397f86707a79cf7` | `303756525` | queued (3)            |
| n2b-s42  | `8efeda9a63621076` | `303756526` | queued (3)            |
| n2a-s43  | `bfea825507639044` | `303756537` | queued (3)            |
| n2b-s43  | `294be1f1ff195d87` | `303756542` | queued (3)            |

Native readback at 2026-10-17T11:04:51.174789+00:00 confirms the exact nine-job submission inventory across PR50/51; these 4 jobs are queued, with no worker completion. All public submission/controller receipts were transferred by SSH and verified byte-for-byte against their SHA256; evidence: `setup/evidence/judge-user-20261017/initial-observation.json` and `public/`. All new submission controllers are consumed; never invoke them again, including `--validate`. A new worker wrapper records only allowlisted error categories and numeric HTTP status from new child output, without reading any private log or altering scientific parameters. There is no automatic retry.

The four GPU smoke segments were already complete and reported. Full smoke acceptance still requires all four judge results to pass; `judge_pending:true`, `formal_allowed:false`, and all four formal training jobs remain unsubmitted. This round will not submit formal training.

The ten-minute automation remains PAUSED at the user's explicit request. No training, GPU evaluation, completed judge, summary, collection or prior controller was rerun.

### 2026-10-17 upstream judge repair and completed manual judges

The first submissions recorded above are now terminal: all 4 workers passed/completed with exit 0 and child exit 0. Public completion, source identity, every output byte/hash, unique image IDs, caption identity, status, finite metrics, and original metadata were verified. This is actual worker completion, not an inference from a queued native status; no later native query was made for these terminal jobs.

| Arm/seed | Job                | Worker finished (UTC)            | Verified passes |
| -------- | ------------------ | -------------------------------- | --------------- |
| n2a-s42  | `1397f86707a79cf7` | 2026-10-17T11:12:21.673336+00:00 | 1               |
| n2b-s42  | `8efeda9a63621076` | 2026-10-17T11:12:11.883928+00:00 | 1               |
| n2a-s43  | `bfea825507639044` | 2026-10-17T11:12:14.170395+00:00 | 1               |
| n2b-s43  | `294be1f1ff195d87` | 2026-10-17T11:12:09.677572+00:00 | 1               |

All original public worker files and all complete judge outputs were SSH-transferred, SHA256-checked, and retained as deterministic gzip with both compressed and uncompressed hashes. Originals remain on NAS. The exact source paths, raw/stored sizes and hashes, and local retained paths are in `setup/evidence/judge-user-complete-20261017/retained-originals.json`; semantic validation is in `validation.json`. Large originals are retained outside Git to preserve the existing artifact cap, not missing or re-evaluated.

The captain identified upstream fix `1c9c013909744a6936f0f91c155a960dc4b1f113`, already merged through PR61 as `5a340e9fcefcb4f335d275f340317a6c9a37db13`. Because this was a squash, the original fix is not a literal ancestor; both commits contain byte-identical `devtools/eval_capeval_judge.py` (SHA256 `072ec51291c08d4555734bbaba1ab82eea7fc9543cb10e758d479c123e6e56f7`). The user explicitly requested the fix and rerun. Only that judge file and its original regression test were backported; the remaining approved model/training core is unchanged. Four upstream offline cases pass (retry 408/429/503, reject 400); two additional offline resume cases on PR50 prove missing-image-only requests, preserved old JSONL bytes, and rejection of changed captions. No live API test was used.

Each judge completed the original one pass over four images and 158 checklist items, with WORKERS=8 and LIMIT=4. Together with the already-verified four original GPU smokes, the complete original smoke gate is now passed: `judge_pending:false`, `smoke_gate_passed:true`. All four formal training jobs remain unsubmitted because the current manual round is limited to repair/submission/verification. Successful smoke jobs will not be rerun to pick up the retry fix. Automation stays PAUSED.

### 2026-10-17 19:30 UTC — four formal training runs submitted

The operator explicitly requested formal submission after the complete original smoke passed. The four original GPU smoke completions, four judge completions and 100 pinned public artifacts were rechecked; the four PORTAL inputs retain their original size/mtime and worker-side full-byte copy checks. No previous GPU smoke, judge, assembly or PORTAL job was rerun.

| Arm | Seed | Merlin job          | Arnold trial | Native state at observation |
| --- | ---- | ------------------- | ------------ | --------------------------- |
| n2a | 42   | `694d7e1735ffd9ec`  | 303762658    | queued (3)                  |
| n2a | 43   | `2322eab431dde1a4`  | 303762660    | queued (3)                  |
| n2b | 42   | `fda3f9d49dc55b98`  | 303762662    | queued (3)                  |
| n2b | 43   | `5f7d1edge0349b013` | 303762665    | queued (3)                  |

Each run retains the approved 4-H100/32-CPU/512000-MiB/one-worker shape, 2,000-step horizon, GA 2, 8,000 tokens/rank, connector-only LR 1e-3, frozen language model and visual source, same-seed PORTAL input and fresh seed sample order. The complete pinned NAS dataset is staged and verified on worker-local disk; checkpoint milestones remain 500/1,000/final 2,000, with no optimizer return. The native manifest retains the established Merlin `Evaluation` routing enum used by the prior formal campaign; the command is full training. This submission does not start duplicate automatic evaluation. Original milestone/final evaluation and model return remain subsequent work.

Launch source is `ec41e527eb0ef7a3324b46559b97360b02f16bba` at `/mnt/bn/tiktok-mm-5/aiic/users/liushuai/small-vlm-launch-pr51-formal-20261018-a01`; approved training core `579e71c75ebfce3601e2cf2353458844e201b165` is unchanged. The previously approved two-file upstream HTTP408 judge backport is pinned separately. Four actual campaign show plans, nested adapter syntax, manifest entrypoints/resource shape, source hashes, frozen cleanliness and experiment checks passed before submission. The new controller was invoked once, returned exit 0 and recorded four actual job IDs; it is now consumed, including `--validate`. All earlier controllers stay consumed.

Evidence and byte-verified public originals: `setup/evidence/formal-submit-20261018-a01/`. The first native checks at 19:29:53–19:30:01 UTC found all four jobs queued; there were no worker start receipts yet. Submission is not training progress or completion. Automation remains **PAUSED** at the original ten-minute interval; this was a manual submission and verification round.

Historical completed frontmatter jobs moved out of the active list: `1397f86707a79cf7`, `8efeda9a63621076`, `bfea825507639044`, `294be1f1ff195d87` (smoke judges); `a9f5e07b7d7dc93a`, `3cbd6e03ec11fa2c`, `f4a601b43cc2fd82`, `b135ba161642cf82` (PORTAL); `ec7e6722b31099e4`, `79b2a5542ae1edcf` (assembly). Their original records above remain historical; never query or invoke them again.

### 2026-10-18 05:22 UTC — all four formal training runs passed

All four original formal jobs now have successful worker completions: `passed/completed`, exit 0 and child exit 0. They have been removed from active monitoring and must never be resubmitted or queried natively again. The original source is `ec41e527eb0ef7a3324b46559b97360b02f16bba`, with approved PR51 core `579e71c75ebfce3601e2cf2353458844e201b165` unchanged.

| Run     | Completed (UTC)     | Final step | Final logged loss | Final logged gradient norm |
| ------- | ------------------- | ---------- | ----------------- | -------------------------- |
| n2a-s42 | 2026-10-17 21:25:47 | 2000       | 1.3011581         | 0.0949665                  |
| n2a-s43 | 2026-10-17 21:26:16 | 2000       | 1.2614956         | 0.1018586                  |
| n2b-s42 | 2026-10-17 22:09:13 | 2000       | 1.4638300         | 0.1247298                  |
| n2b-s43 | 2026-10-17 22:18:45 | 2000       | 1.4263359         | 0.1429399                  |

The 104 public worker/checkpoint/training-state originals were transferred via SSH and checked byte-for-byte against SHA256 (3,173,771 stored bytes, larger JSON files as lossless gzip). Independent checks confirm the original four-GPU/2,000-step/GA2/8,000-token plan, connector-only LR 1e-3, same-seed original PORTAL weights, 2,116 verified dataset files, fp32 master parameters and bf16 autocast. All 12 checkpoints at 500/1,000/2,000 have correct step/world markers and ordered finite loss/gradient history. Full model hashes are from the original successful workers and are pinned with current size/mtime; no login-node model rehash was performed. Optimizer, scheduler, RNG and Energon state presence is verified; their full bytes were not hashed or returned.

Evidence: `setup/evidence/formal-complete-20261018-a01/{validation,retained-originals}.json`, with all originals retained on NAS. These are training results, not the original evaluation decision or a scientifically accepted result.

Prepared the original 16 one-H100/8-CPU/128000-MiB GPU evaluation jobs, each with a distinct create-only output and no automatic retry: eight ReCap-256 milestone evaluations at 500/1,000, four final COCO-1000 plus ReCap-256 score jobs, and four final CAPEval caption jobs (300 images, greedy MATH SDPA, cap 2,048). Milestones follow this PR's explicit ReCap-only specification: an experiment-local copy of the original launcher omits only its milestone COCO invocation. Final scores and captions use the unchanged original core launcher. All checkpoint/model identities, successful training parents and the original benchmark manifest are pinned. No old controller is invoked, no training is repeated, and no judge API call is made by this submission. Original three-pass judges follow verified final captions; summary/collection, statistics, W&B closeout and model return remain pending. Automation remains PAUSED.

At 2026-10-18 05:30–05:31 UTC (13:30–13:31 Singapore), the new evaluation controller was invoked once and all 16 actual submissions returned exit 0. The controller is terminal and consumed, including `--validate`; never invoke it again or poll a controller PID. Immutable launch source: `d9fcc6cd4771aa5504719c21a6085006be73850d`, clone `/mnt/bn/tiktok-mm-5/aiic/users/liushuai/small-vlm-launch-pr51-formal-eval-20261018-a01`. Source/core/input/manifest checks passed on that clean frozen clone before invocation. Actual public submission receipts, external one-shot marker and controller completion were SSH-transferred and SHA-verified in `setup/evidence/formal-eval-submit-20261018-a01/`.

| Run     | ReCap CP500        | ReCap CP1000       | Final scores       | Final captions     |
| ------- | ------------------ | ------------------ | ------------------ | ------------------ |
| n2a-s42 | `1775d3b16f68c5a8` | `de13ce75a14a7a83` | `6776ff953400a494` | `56c170228de6bded` |
| n2a-s43 | `213557aed8ed51a7` | `16751b682cdedc43` | `45b04e1aba308ee2` | `c50cff6dd316a786` |
| n2b-s42 | `a3ad0c277f6ee76b` | `73d358a1705a4f70` | `9855a73135c218e4` | `97ef3255050b3160` |
| n2b-s43 | `dd882f86aa98c6bb` | `0d75bf1da31fd149` | `eea00a88bd8c1609` | `8a83d57e15d27adc` |

All four training IDs in the preceding log remain terminal historical records and are no longer frontmatter jobs. Only the newly submitted evaluation IDs can be queried while nonterminal; first read their public worker completion and skip native queries once complete. Final caption verification must precede the original three-pass judge submission. No judge API call or automatic follow-up was started by this batch.

First native observations at **2026-10-18 05:31:52–05:31:59 UTC** found all 16 jobs at native status 3 (15 Arnold queued, one staging), with no worker start receipt yet. This confirms submission and queue state only; no GPU evaluation completion is claimed. Automation remains PAUSED.

### 2026-10-18 — all original GPU evaluations complete; formal judge preparation

All eight ReCap-256 milestone evaluations, four COCO-1000/ReCap-256 final score jobs and four CAPEval caption jobs passed with worker exit 0 and child exit 0. The last captions completed at 08:00:13 UTC (n2a-s42) and 08:01:13 UTC (n2a-s43). All 252 public originals were fully transferred over SSH and SHA256-verified (1,958,802 stored bytes); evidence and independent protocol checks are in `setup/evidence/formal-eval-complete-20261018-a01/`. There are zero active GPU jobs. These terminal IDs are historical and must not be queried or resubmitted.

The n2a-s43 caption task generated a low-SM alarm (4.07%, two-hour condition) at 16:01:01 Singapore and completed successfully at 16:01:13; Merlin showed completion at 16:01:27. No cancellation, restart or watchdog-rule change was made. The exact low utilization cause is unproven.

The operator requested completion and PR closeout. Four first-submission formal CPU/API judges are prepared with the original 300 images, 14,965 checklist items, three passes, WORKERS=8 and no LIMIT. The approved two-file upstream judge backport is independently pinned; model/training core, captions and all scientific parameters remain unchanged. Each job uses zero GPUs, two CPUs and 8,192 MiB, with create-only output and no controller retry. Statistics, collection, model return, W&B and final scientific interpretation still follow these judges. Automation remains PAUSED.

- 2026-10-18 10:35 UTC: all four original formal judges and final summaries/collections are terminal passed; full-byte original archives and six fixed-seed bootstrap comparisons are recorded above. Both arms still improve from CP1000 to CP2000, triggering the original longer-training condition. Two model returns are complete, two remain pending. No GPU/API job was added, terminal job queried, old controller reinvoked, label changed or automation resumed.

- 2026-10-18 11:54 UTC observation: the original model-return controller and all four per-run returns are terminal passed/exit0, last completion 11:22:48 UTC. All 12 checkpoints/108 requested files (53,613,649,692 bytes) have original full-blob Azure readback; 90 public receipt/train-collection files (9,392,001 stored bytes) were fully transferred and hash verified. Evidence: `setup/evidence/model-return-complete-20261018-a01/`. All original 2,000-step deliverables are now archived; no jobs or controllers remain active. Longer-training and secondary seed-noise decisions still await captain review. No resubmission, new GPU/API call, terminal native/PID query, private-log access, label change or automation resume occurred.

- 2026-10-18: the project owner closed N2 at its 2,000-step result (n2a 67.6% of X-sig's image use, n2b 100.6% of N-dist's, both still rising from 1,000 to 2,000 steps). Status moves to `results` and `tldr.needs_decision` is cleared; a longer or middle-layer rerun becomes a separate follow-up decided after SMA-55, and the experiment goes to Done when this record merges.
