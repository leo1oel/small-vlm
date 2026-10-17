---
id: 2026-10-07-direct-caption-fp32
title: Caption-direct CE vs CE+distill, rerun with fp32 master weights
status: done
owner: firstmate (svlm-fp32-caption-verdict)
runner: tillicum
question: With fp32 master weights, does adding direct SigLIP2 distillation to caption CE improve CAPEval over CE alone?
pr:
linear: SMA-7
branch:
# Ran from a frozen copy at this commit with an untracked launcher, since restored on main as devtools/train_direct_caption_fp32.slurm (Run section).
commit: dd52004fd17cd121c37e6c73524645998b0882ce
config: exp-native-direct-caption-full
launcher: devtools/train_direct_caption_fp32.slurm <ce|distill> full
cluster: tillicum
output_root: /gpfs/scrubbed/jiawei/vision-distill-stage1/caption-direct-matched-fp32-20261007
gpu_budget: 2 jobs x 4 H200 x 4 h, plus 8 MIG eval and judge jobs
jobs:
  - {id: 349343, arm: ce, kind: train}
  - {id: 349344, arm: distill, kind: train}
  - {id: 352385, arm: ce, kind: eval-1024}
  - {id: 352386, arm: ce, kind: judge-1024}
  - {id: 352387, arm: distill, kind: eval-1024}
  - {id: 352388, arm: distill, kind: judge-1024}
  - {id: 352446, arm: ce, kind: eval-2048}
  - {id: 352447, arm: ce, kind: judge-2048}
  - {id: 352448, arm: distill, kind: eval-2048}
  - {id: 352449, arm: distill, kind: judge-2048}
result: CE+distill matches CE on precision (P 23.0 vs 23.0) and adds about +3 coverage (C 32.2 vs 28.9 at 2048 tokens), roughly one judge-noise margin; the fp32 fix itself is worth +5 C / +10 P.
tldr:
  question: With fp32 master weights, does adding SigLIP2 distillation to caption training improve caption quality over caption loss alone?
  answer: "No harm, at most a small gain: CE + distillation matches CE on precision (+0.00 [-2.90, +2.82]) and adds +3.27 coverage [+0.19, +6.56] at 2048 tokens, about one judge rerun's swing. The old bf16 run's precision penalty (-2.46) does not reproduce; the fp32 fix itself is worth about +5 C / +10 P."
  meaning: "The earlier verdict that joint caption and distillation training does not work was a bf16 artifact and is withdrawn. SMA-12's three-pass re-judge later found the pair differs in neither coverage nor precision."
  needs_decision:
  progress:
  eta:
  setup:
    Arms: "direct native model trained with caption loss only vs caption loss + SigLIP2 distillation"
    Training: "22,667 steps, same config, data, schedule and seed as the earlier bf16 pair; fp32 master weights"
    Seeds: one per arm
    Evaluation: "CAPEval C and P at 2048 tokens (also 1024), paired image bootstrap for distill minus CE"
    Compute: "Tillicum, 2 jobs x 4 H200 x 4 h, plus 8 MIG evaluation and judge jobs"
wandb:
  runs:
    direct-fp32-ce-smoke: https://wandb.ai/leonardo666-tsinghua-university/small-vlm/runs/w5ebir5h
    direct-fp32-distill-smoke: https://wandb.ai/leonardo666-tsinghua-university/small-vlm/runs/m13i5w5o
    ce: https://wandb.ai/leonardo666-tsinghua-university/small-vlm/runs/igetwcvx
    distill: https://wandb.ai/leonardo666-tsinghua-university/small-vlm/runs/no6khaki
  report:
---

# Caption-direct CE vs CE+distill, rerun with fp32 master weights

Backfilled record: this ran before the PR workflow existed, so there is no PR and no proposal stage.

## Question and hypothesis

The 2026-09-06 bf16 pair (`caption-direct-matched-20260906`) concluded that joint caption and distillation training does not work, because distillation lowered precision.
That pair used legacy bf16 updates, so the question is whether the conclusion survives fp32 master weights.

## Design

| Arm     | What differs                         | Command                                                                          |
| ------- | ------------------------------------ | -------------------------------------------------------------------------------- |
| ce      | `model.visual_distill.enabled=false` | `devtools/submit.sh train devtools/train_direct_caption_fp32.slurm ce full`      |
| distill | `model.visual_distill.enabled=true`  | `devtools/submit.sh train devtools/train_direct_caption_fp32.slurm distill full` |

Same config, data, schedule and seed as the bf16 pair; the only intended change is fp32 storage of trainable parameters, which the launcher checks in the training log before it exits successfully.

## Run

Both arms ran from the frozen copy `/gpfs/scrubbed/jiawei/small-vlm-direct-fp32-20261007` at `dd52004` so they executed the same code, with a launcher that was untracked in that copy.
`devtools/train_direct_caption_fp32.slurm` on `main` is that launcher made portable (cluster profile, `DIRECT_CAPTION_ROOT`, `submit.sh`); it keeps its fp32-promotion check, and `main` stores trainable parameters in fp32 for every AMP run, so it reruns this experiment with `DIRECT_CAPTION_ROOT=$VLM_RUNS_ROOT/<new id>`.
Smoke jobs 349341 and 349342 passed before the full runs.

## Expected outputs

- Checkpoints: `<output_root>/<arm>/full/checkpoint-22667`.
- CAPEval captions and judgments: `<output_root>/<arm>/eval/` (1024 tokens) and `<output_root>/<arm>/eval-2048/`.

## Evaluation plan

CAPEval C and P at 2048 tokens (both arms exceeded 5% capped captions at 1024), with a paired image-level bootstrap for distill minus CE and a direct measurement of judge noise on byte-identical captions.

## Results

With fp32 master weights, distillation does not hurt precision and gives a small coverage gain about the size of one judge rerun's swing.

| Run                 | Tokens | C     | P     |
| ------------------- | ------ | ----- | ----- |
| fp32 CE             | 2048   | 28.88 | 23.02 |
| fp32 CE+distill     | 2048   | 32.16 | 23.03 |
| old bf16 CE         | 1024   | 23.04 | 14.24 |
| old bf16 CE+distill | 1024   | 23.88 | 11.78 |

Distill minus CE at 2048: ΔC +3.27 [+0.19, +6.56], ΔP +0.00 [−2.90, +2.82] (95% bootstrap CI over images, not judge noise).
The old bf16 precision penalty (ΔP −2.46) does not reproduce.
COCO-1000 held-out NLL is missing for both arms because `devtools/paper_heldout_score.py` fails its forward-consistency assert on these direct-caption checkpoints.
Full tables, judge-noise analysis and caveats: `/gpfs/projects/krishna/jiaweigu/firstmate/data/svlm-fp32-caption-verdict/report.md`.

W&B: every training run is in group [2026-10-07-direct-caption-fp32](https://wandb.ai/leonardo666-tsinghua-university/small-vlm/groups/2026-10-07-direct-caption-fp32/workspace) of project small-vlm, each arm's run is under `wandb.runs` in the front matter, and these curves show the two full runs; the smoke runs are in the group too.

![train/loss](figures/wandb-train-loss.png)
![train/grad_norm](figures/wandb-train-grad-norm.png)

## Log

- 2026-10-08: smoke 349341/349342, full training 349343 (ce) and 349344 (distill).
- 2026-10-09: the first evaluations (352381/352383) failed in the COCO-1000 scorer assert; CAPEval-only reruns 352385-352388 (1024) and 352446-352449 (2048) completed.
- 2026-10-10: backfilled into the registry.
- 2026-10-11: offline W&B runs uploaded to project small-vlm (group = id) with `devtools/experiments.py wandb`; run links in `wandb.runs`, key curves in `figures/`.
- 2026-10-14: the frozen copy's launcher restored on `main` as `devtools/train_direct_caption_fp32.slurm` (replacing `train_direct_caption.slurm`), converted to the cluster profile.
