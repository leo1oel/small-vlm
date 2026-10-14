---
id: 2026-10-14-p1a-n2-cross-wiring
title: "[P1a] N2 Cross-wiring: which side cannot read and which cannot see"
# proposed -> approved -> running -> results -> done, or abandoned (docs/experiment-workflow.md)
status: proposed
owner: firstmate (svlm-campaign-linear)
# The agent that launches it once approved. The runner:<name> label on the Linear issue wins over this field; empty means tillicum, the captain's own agent (docs/experiment-workflow.md#runners).
runner: seed
question: Does the natively trained language model read SigLIP2 features as well as the encoder-trained one, and are native image rows less readable even for a language model that learned to read?
pr: # full https:// URL once the PR is open
# Linear issue (e.g. SMA-12) where the captain discusses and approves; `new --from-linear`, `new --create-linear` or `link` fills it.
linear: SMA-22
# Becomes exp/sma-12-YYYY-MM-DD-slug when linked, so Linear's GitHub integration links the PR.
branch: exp/sma-22-2026-10-14-p1a-n2-cross-wiring
# Full SHA the jobs run, recorded at approval. Later commits may only touch experiments/.
commit:
config: exp-campaign-n2-<arm>-0.6b (TBD-in-code)
launcher: devtools/train_campaign.slurm n2-<arm> 0.6b 42 <smoke|full> (TBD-in-code)
# The cluster profile the jobs run on (docs/clusters/<name>.md); required once launched.
cluster:
# Absolute path on the runner's cluster, normally $VLM_RUNS_ROOT/<id>.
output_root: $VLM_RUNS_ROOT/2026-10-14-p1a-n2-cross-wiring
gpu_budget: 4 jobs x 4 GPUs x about 0.4 h, about 6 GPU-h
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
It separates "cannot see" from "cannot read" in four short connector-only runs.

## Design

### Settings shared by every arm

| Setting                   | Value                                                                                                                                                                                                                                                      |
| ------------------------- | ---------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| Language model            | Qwen3-0.6B, pretrained, fully trainable, DDP                                                                                                                                                                                                               |
| Steps and samples         | 2,000 optimizer steps (about 117k samples) from the first samples of the seed-42 order                                                                                                                                                                     |
| Tokens per step and slice | 4 GPUs (one node) x GA 2 x 8,000 tokens per GPU = 64k tokens per step                                                                                                                                                                                      |
| Optimizer and schedule    | AdamW (0.9, 0.999), weight decay 0, clip 1.0; connector LR 1e-4 (proposed), 3% warmup, cosine over 2,000 steps                                                                                                                                             |
| Precision                 | fp32 master weights for every trainable tensor (towers, connectors, visual experts, language model); bf16 autocast compute                                                                                                                                 |
| Teacher                   | none (CE only)                                                                                                                                                                                                                                             |
| Data and order            | encoder-recap-clean-v1 (7,046,382 records, the three contaminated records skipped), streamed from Azure `yiming/encoder-recap-clean-v1` (`VLM_RECAP_WDS`); data seed = run seed, so arms with the same seed and slice shape see the identical sample order |
| Vision input              | SigLIP2 NaFlex preprocessing, 16-px patches, at most 256 patches per image; the native stem and the SigLIP2 tower get the same pixels and the same token count                                                                                             |
| Prompt contract           | plain caption template, EOS terminal, no read token (the ARM-E contract)                                                                                                                                                                                   |
| Throughput levers         | default throughput levers on, `compile_decoder_layers` off, never toggled mid-run                                                                                                                                                                          |
| Environment               | the `small-vlm-t214` lock (torch 2.14.1, transformers 5.19.0) built from `uv.lock`                                                                                                                                                                         |
| Checkpoints               | final checkpoint only (connector weights), returned to Azure                                                                                                                                                                                               |
| Frozen parts              | the language model and the visual source of every arm are frozen; only the new connector trains                                                                                                                                                            |

### Arms

| Arm                             | Language model (frozen) | Visual source (frozen)                                      | Connector (trainable, fp32)          | Seeds | Launcher arm (TBD-in-code) | GPU-h |
| ------------------------------- | ----------------------- | ----------------------------------------------------------- | ------------------------------------ | ----- | -------------------------- | ----- |
| a: native LM reads SigLIP2      | E1.1 N-dist s42         | E1.1 X-sig s42 tower                                        | fresh 2-layer MLP, PORTAL init (PT1) | 42    | `n2-nlm-sig`               | 1.5   |
| b: encoder LM reads native rows | E1.1 X-sig s42          | E1.1 N-dist s42 final-layer image rows (image-only forward) | fresh 2-layer MLP, PORTAL init       | 42    | `n2-xlm-nrows`             | 1.5   |
| c: refit control                | E1.1 X-sig s42          | E1.1 X-sig s42 tower                                        | fresh 2-layer MLP, PORTAL init       | 42    | `n2-xlm-sig`               | 1.5   |
| d: native rows refit control    | E1.1 N-dist s42         | E1.1 N-dist s42 final-layer image rows                      | fresh 2-layer MLP, PORTAL init       | 42    | `n2-nlm-nrows`             | 1.5   |

Arms c and d measure how much a 2k-step connector recovers when nothing is swapped, so a and b are read relative to them.

### Evaluation and decision rule

| Setting               | Value                                                                                                                                                                                                                                                                                                       |
| --------------------- | ----------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| Checkpoints evaluated | the final connector of each arm, with COCO-1000, ReCap-256 and CAPEval (no probe or geometry)                                                                                                                                                                                                               |
| Metrics               | COCO-1000 caption-token NLL and gaps, ReCap-256 image-use gaps, CAPEval C / P                                                                                                                                                                                                                               |
| CAPEval               | 300 images, `max_new_tokens=2048`, greedy, three judge passes; report the mean, the pass-to-pass spread, captions at the cap and looping captions per arm                                                                                                                                                   |
| Primary metric        | ReCap-256 shuffled-minus-image gap, as a fraction of the matching control (a vs c, b vs d) and of E1.1 X-sig s42                                                                                                                                                                                            |
| Decision rule         | a recovering at least 80% of c's image use says the native-trained LM reads well (representation bottleneck); b below 50% of c while d is near N-dist says native rows are less readable even to a trained reader; both high says the gap is in joint training, not in either side                          |
| Statistics            | paired image-level bootstrap (10,000 draws) for every arm difference, two-level for CAPEval (images, then one of the three judge passes); a difference counts only when its CI excludes zero and it exceeds twice the seed spread, and a third seed is added when it falls between one and two seed spreads |

### Cost and placement

| Setting | Value                                         |
| ------- | --------------------------------------------- |
| GPU-h   | about 6                                       |
| Wall    | about 1 h each, in parallel                   |
| Where   | external cluster, runner `seed`, 4-GPU slices |

### Open settings for review

- Connector LR 1e-4 and 2,000 steps are proposals (the report fixes only the step count); a connector-only stage commonly uses 1e-3.
- Arm d is this spec's addition as a control for b; the report names four runs without listing them, so the captain may trim to a, b and c.

### Code status

Names marked TBD-in-code are the planned names; the spec is updated to the landed names before its PR opens.

| Piece                                                                  | Owner                    | Status      |
| ---------------------------------------------------------------------- | ------------------------ | ----------- |
| frozen-LM / frozen-source connector-only arms and the image-row source | svlm-campaign-train-code | TBD-in-code |
| PORTAL connector init                                                  | svlm-campaign-train-code | TBD-in-code |

## Run

Environment: the external cluster's profile (`docs/clusters/seed.md`, written by runner `seed` with its first PR), venv built from `uv.lock` (torch 2.14.1, transformers 5.19.0), GPU model and count recorded in the profile; submit through `devtools/submit.sh` from a launch checkout at `commit` ([onboarding-external-agent.md](../../docs/onboarding-external-agent.md), steps 10-12).

```bash
ROOT=$VLM_RUNS_ROOT/2026-10-14-p1a-n2-cross-wiring; export VLM_LOG_DIR=$ROOT/logs VLM_EXPERIMENT=2026-10-14-p1a-n2-cross-wiring
for SEED in 42; do for ARM in n2-nlm-sig n2-xlm-nrows n2-xlm-sig n2-nlm-nrows; do
  RUN=$ARM-s$SEED
  TRAIN=$(CAMPAIGN_ROOT=$ROOT VLM_ARM=$RUN devtools/submit.sh train --parsable \
    devtools/train_campaign.slurm $ARM 0.6b $SEED full)
  EVAL=$(devtools/submit.sh eval --parsable --dependency=afterok:$TRAIN \
    devtools/eval_tier_a.slurm $ROOT/$RUN/checkpoint-2000 $ROOT/eval/$RUN)
  JUDGE=$(PASSES=3 CAPTIONS=$ROOT/eval/$RUN/capeval-captions.json MODEL_NAME=2026-10-14-p1a-n2-cross-wiring-$RUN \
    OUTPUT_DIR=$ROOT/eval/$RUN/judge devtools/submit.sh api --parsable --dependency=afterok:$EVAL devtools/eval_capeval_judge.slurm)
  echo "  - {id: $TRAIN, arm: $RUN, kind: train}"; echo "  - {id: $EVAL, arm: $RUN, kind: eval}"; echo "  - {id: $JUDGE, arm: $RUN, kind: judge}"
done; done
# smoke before approval: the same launcher with `smoke` (four steps of the full horizon), NPROC=1 --gpus=1 on a short QoS
```

Smoke check before approval: not run yet; it runs once the TBD-in-code pieces land.

## Expected outputs

- Checkpoints: `<output_root>/<arm>-s<seed>/checkpoint-2000`, returned to Azure with `checkpoint_return.py upload`.
- Logs: `<output_root>/logs/<job name>-<job id>.out`; W&B runs `<id>/<arm>-s<seed>`.
- Evaluation: `<output_root>/eval/<arm>-s<seed>/` (tier A) and `.../judge/pass-{1,2,3}/`, collected into `results/<arm>-s<seed>/` with `experiments.py collect`.

## Evaluation plan

The metrics, checkpoints, primary metric and decision rule are in the Design section's evaluation table, fixed before launch as the workflow requires.
Results use `experiments.py collect` for evaluation outputs and `checkpoint_return.py upload` for checkpoints.

## Results

Filled at the results stage.

## Log

- 2026-10-14: proposed by firstmate (svlm-campaign-linear) from the approved design report (section 14 decisions and the captain's two conditions); code pieces marked TBD-in-code are being built by svlm-campaign-train-code and svlm-campaign-eval-code.
