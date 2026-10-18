---
id: 2026-10-06-precision-controls
title: Stage-2 precision control (fp32 vs legacy bf16 master weights)
status: done
owner: firstmate (captain-directed)
runner: tillicum
question: Do fp32 master weights, instead of the legacy bf16 AdamW updates, change Stage-2 caption quality for the ARM-E control and conditional-reader arms?
pr:
linear: SMA-6
branch:
# Launched from the main checkout before launchers recorded the commit; only source hashes survive.
commit: unrecorded
config: exp-native-qwen3-siglip2-naflex-arm-e-attn-copy-continued-distill-caption-full
launcher: devtools/train_precision_control.slurm <control|conditional> <fp32|bf16_legacy> full
cluster: tillicum
output_root: /gpfs/scrubbed/jiawei/vision-distill-stage1/precision-controls-20261006
gpu_budget: 4 jobs x 4 H200 x 7-11 h, plus 8 MIG eval and judge jobs
jobs:
  - {id: 346745, arm: control-fp32, kind: train}
  - {id: 346746, arm: control-bf16_legacy, kind: train}
  - {id: 346747, arm: conditional-fp32, kind: train}
  - {id: 346748, arm: conditional-bf16_legacy, kind: train}
  - {id: 346750, arm: control-fp32, kind: eval}
  - {id: 346751, arm: control-fp32, kind: judge}
  - {id: 346752, arm: control-bf16_legacy, kind: eval}
  - {id: 346753, arm: control-bf16_legacy, kind: judge}
  - {id: 346754, arm: conditional-fp32, kind: eval}
  - {id: 346755, arm: conditional-fp32, kind: judge}
  - {id: 346756, arm: conditional-bf16_legacy, kind: eval}
  - {id: 346757, arm: conditional-bf16_legacy, kind: judge}
result: fp32 storage wins clearly in both arms (control +11 C / +21 P, conditional +6 C / +10 P on CAPEval at 1024 tokens); fp32 conditional beats fp32 control on P by 6.
tldr:
  question: Does storing trainable weights in fp32 (instead of the legacy bf16 AdamW updates) change Stage-2 caption quality for the native ARM-E control and the conditional reader?
  answer: "Yes, by a wide margin: fp32 storage gains +11 coverage / +21 precision on CAPEval for the control (P 39.71 vs 18.34) and +6 C / +10 P for the conditional reader, far beyond the 1-2 point judge noise. In fp32 the conditional reader beats the control on precision by 6."
  meaning: "The bf16 update bug, not the native architecture, was holding caption quality down; every later run uses fp32 master weights. About 20% of fp32 captions hit the 1024-token cap, so these numbers were re-measured at 2048 tokens with three judge passes in SMA-12."
  needs_decision:
  progress:
  eta:
  setup:
    Arms: "native ARM-E control and conditional reader, each trained with fp32 master weights and with the legacy bf16 updates (4 runs)"
    Training: "22,667 steps each, same config, data, seed and schedule; only the weight storage differs"
    Seeds: one per arm
    Evaluation: "CAPEval coverage C and precision P, 300 images, captions up to 1024 tokens, one GPT judge pass"
    Compute: "Tillicum, 4 jobs x 4 H200 x 7-11 h, plus 8 MIG evaluation and judge jobs"
wandb:
  runs:
    control-fp32-smoke: https://wandb.ai/leonardo666-tsinghua-university/small-vlm/runs/iw5fvq74
    conditional-fp32-smoke: https://wandb.ai/leonardo666-tsinghua-university/small-vlm/runs/xqjnquam
    control-bf16_legacy-smoke: https://wandb.ai/leonardo666-tsinghua-university/small-vlm/runs/xwkbks5d
    control-fp32-resume-check: https://wandb.ai/leonardo666-tsinghua-university/small-vlm/runs/ky1q8tbq
    control-fp32-resume-check-part2: https://wandb.ai/leonardo666-tsinghua-university/small-vlm/runs/hx7h3rcm
    control-fp32: https://wandb.ai/leonardo666-tsinghua-university/small-vlm/runs/35g5faf9
    control-bf16_legacy: https://wandb.ai/leonardo666-tsinghua-university/small-vlm/runs/k22ttxlw
    conditional-fp32: https://wandb.ai/leonardo666-tsinghua-university/small-vlm/runs/wlyssbkr
    conditional-bf16_legacy: https://wandb.ai/leonardo666-tsinghua-university/small-vlm/runs/59ln7scd
  report:
---

# Stage-2 precision control (fp32 vs legacy bf16 master weights)

Backfilled record: this ran before the PR workflow existed, so there is no PR and no proposal stage.

## Question and hypothesis

Earlier Stage-2 runs stored trainable weights in bf16 and applied AdamW updates directly to them, which rounds away small updates.
The hypothesis was that this, not the architecture, limited caption quality.

## Design

| Arm                       | What differs                                                                        | Command                                                                      |
| ------------------------- | ----------------------------------------------------------------------------------- | ---------------------------------------------------------------------------- |
| control / fp32            | ARM-E attn-copy continued-distill config, fp32 master weights                       | `sbatch devtools/train_precision_control.slurm control fp32 full`            |
| control / bf16_legacy     | same config, legacy bf16 updates                                                    | `sbatch devtools/train_precision_control.slurm control bf16_legacy full`     |
| conditional / fp32        | `exp-native-qwen3-siglip2-naflex-arm-e-conditional-image-reader-caption-full`, fp32 | `sbatch devtools/train_precision_control.slurm conditional fp32 full`        |
| conditional / bf16_legacy | conditional config, legacy bf16 updates                                             | `sbatch devtools/train_precision_control.slurm conditional bf16_legacy full` |

All four train 22,667 steps with the same data, seed and schedule; `devtools/train_precision_control.py` selects the storage and audits real optimizer updates (`actual-update-audit.jsonl`, `precision-contract.json` in each run directory).

## Run

Environment: the previous venv `/gpfs/scrubbed/jiawei/venvs/small-vlm-orb` (torch 2.12.0, transformers 5.10.1), launched from the main checkout on 2026-10-08.
The launcher then hard-coded the root `/gpfs/scrubbed/jiawei/vision-distill-stage1/precision-controls-20261006`; it now requires `PRECISION_CONTROL_ROOT=<new dir>` so a rerun cannot resume these finished runs.
Each run directory holds `source-sha256-<job>.txt` with hashes of the model, trainer and launcher sources.

## Expected outputs

- Checkpoints: `<output_root>/<arm>/<storage>/full/checkpoint-22667`.
- Evaluation: `devtools/eval_precision_control.slurm <checkpoint> <out_dir>` (COCO-1000 then CAPEval captions at 1024 tokens), judged by `devtools/eval_capeval_judge.slurm` on MIG.

## Evaluation plan

CAPEval coverage C and precision P (300 images, GPT judge), compared within each arm across storage.
The judge alone moves C and P by about 1-2 points on identical captions, so only differences well beyond that count.

## Results

fp32 storage helps both architectures by a wide margin, far beyond judge noise.

| Arm         | Storage     | C     | P     | Captions hitting the 1024 cap |
| ----------- | ----------- | ----- | ----- | ----------------------------- |
| control     | fp32        | 41.40 | 39.71 | 61/300                        |
| control     | bf16_legacy | 30.20 | 18.34 | 14/300                        |
| conditional | fp32        | 41.63 | 45.94 | 55/300                        |
| conditional | bf16_legacy | 35.28 | 36.22 | 40/300                        |

Caveat: about 20% of fp32 captions hit the 1024-token cap, so their 1024 numbers understate a 2048-token evaluation; a 2048 rerun is the open follow-up.
Numbers, per-category tables and method: section "Precision-control results already available" of `/gpfs/projects/krishna/jiaweigu/firstmate/data/svlm-fp32-caption-verdict/report.md`.

W&B: every training run is in group [2026-10-06-precision-controls](https://wandb.ai/leonardo666-tsinghua-university/small-vlm/groups/2026-10-06-precision-controls/workspace) of project small-vlm, each arm's run is under `wandb.runs` in the front matter, and these curves show the four full runs; the smoke and resume-check runs are in the group too.

![train/loss](figures/wandb-train-loss.png)
![train/grad_norm](figures/wandb-train-grad-norm.png)

## Log

- 2026-10-08: four training jobs ran (346745-346748); 346749 checked DDP resume restore.
- 2026-10-09: evaluations and judges 346750-346757 completed.
- 2026-10-10: backfilled into the registry.
- 2026-10-11: offline W&B runs uploaded to project small-vlm (group = id) with `devtools/experiments.py wandb`; run links in `wandb.runs`, key curves in `figures/`.
