---
id: 2026-10-10-read-shock-control
title: Stage-2 read-shock matched control (delayed text-to-image fusion)
status: running
owner: firstmate (svlm-read-shock-verify)
question: Does blocking text-to-image attention during warmup, which removes the worse-than-blind start of ARM-E transplant runs, change how much Stage-2 uses the image and its final caption quality?
pr:
branch:
# Scout worktree commit (scratch, not on main): main's rich-markup fix on top of the scout's gate-schedule launcher.
commit: 9ed802854f74d22bac1e92c3588f8417d4105b21
config: exp-native-qwen3-siglip2-naflex-arm-e-attn-copy-continued-distill-caption-full
launcher: devtools/train_read_shock_control.slurm <baseline|delayed|ramp> (at the commit above)
output_root: /gpfs/scrubbed/jiawei/vision-distill-stage1/read-shock-control-20261010
gpu_budget: 3 jobs x 4 H200 x 8 h, plus MIG scoring and CAPEval
jobs:
  - {id: 354021, arm: baseline, kind: train}
  - {id: 354022, arm: delayed, kind: train}
  - {id: 354023, arm: ramp, kind: train}
result:
---

# Stage-2 read-shock matched control (delayed text-to-image fusion)

Backfilled record of a run that started before the PR workflow existed; it has no PR.

## Question and hypothesis

Every ARM-E transplant caption run starts at train loss about 12.2, above the uniform-guess loss of 11.93, while external-encoder runs start near 6.5.
The hypothesis is that Stage-1 trained the visual keys and values to be read only by image rows, so text queries reading them at the start of Stage-2 are harmed, which may push training toward low image use.
Part 1 checks the initial penalty at scale; Part 2 (this training run) checks whether removing it changes image use downstream.

## Design

| Arm | Text-to-image gate schedule | Command |
| --- | --- | --- |
| baseline | open from step 0 | `sbatch devtools/train_read_shock_control.slurm baseline` |
| delayed | 0 for the 681 warmup steps, then 1 | `sbatch devtools/train_read_shock_control.slurm delayed` |
| ramp | 0 for 681 steps, then a log ramp from 1e-14 to 1 over 1,000 steps | `RAMP_STEPS=1000 RAMP_SHAPE=log RAMP_START_GATE=1e-14 sbatch devtools/train_read_shock_control.slurm ramp` |

All arms use the production config with a complete 10,000-step cosine schedule and the production 681-step linear warmup, the same data, seed and environment; each run directory records its schedule in `read-shock-schedule.json`.
Milestone checkpoints are kept at 0, 100, 250, 500, 681, 750, 1000, 1500, 2000, 3000, 5000, 7500 and 10000.

## Run

Environment: venv `/gpfs/scrubbed/jiawei/venvs/small-vlm-t214` (torch 2.14.1, transformers 5.19.0), modules `gcc/13.4.0 cuda/13.0.0`; provenance per job in `<arm>/provenance-<job>.txt`.

## Expected outputs

- Checkpoints: `<output_root>/<arm>/checkpoint-*`.
- Image-use scores: `<output_root>/part2/<arm>/score-<step>.jsonl` from `devtools/read_shock_score.slurm` on the 256-image `evalset-recap256`.
- CAPEval at a 2048-token cap on the final checkpoints.

## Evaluation plan

Image use is the CE gap between with-image, text-only and gray-image conditions on the held-out 256-image set at several checkpoints for each arm, with 95% CIs over images.
Final caption quality is CAPEval C and P at 2048 tokens; differences within about 1-2 points are judge noise (see 2026-10-07-direct-caption-fp32).

## Results

Part 1 (initialization counterfactual, 256 images) is done and replicates the penalty.
On the ARM-E control init, with-image CE is 11.75 nats/token against 3.42 text-only (gap +8.32, 95% CI [+8.18, +8.47]); gray images score 7.76.
Direct native (+3.45) and external-encoder inits (+1.98 SigLIP2, +3.23 ARM-E encoder) show smaller with-image penalties, and the external SigLIP2 run turns it into an image benefit within 250 steps.
Per-init tables: `<output_root>/part1/summary-inits.md` and `summary-trajectories.md`.
Part 2 results are pending.

## Log

- 2026-10-10: Part 1 scoring jobs (353696-353750) completed.
- 2026-10-10: the first training jobs 353701 (baseline), 353702 (delayed) and 353728 (ramp) crashed at the step-4000 checkpoint rotation on the rich-markup log bug; resubmitted as 354021-354023 at commit `9ed8028` with the fix, resuming from their last checkpoints.
- 2026-10-10: interim image-use scoring at step 7500 (354097-354099).
