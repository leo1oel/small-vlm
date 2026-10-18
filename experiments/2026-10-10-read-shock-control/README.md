---
id: 2026-10-10-read-shock-control
title: Stage-2 read-shock matched control (delayed text-to-image fusion)
status: done
owner: firstmate (svlm-read-shock-verify)
runner: tillicum
question: Does blocking text-to-image attention during warmup, which removes the worse-than-blind start of ARM-E transplant runs, change how much Stage-2 uses the image and its final caption quality?
pr:
linear: SMA-8
branch:
# Scout worktree commit (scratch, not on main): main's rich-markup fix on top of the scout's gate-schedule launcher.
commit: 9ed802854f74d22bac1e92c3588f8417d4105b21
config: exp-native-qwen3-siglip2-naflex-arm-e-attn-copy-continued-distill-caption-full
launcher: devtools/train_read_shock_control.slurm <baseline|delayed|ramp>
cluster: tillicum
output_root: /gpfs/scrubbed/jiawei/vision-distill-stage1/read-shock-control-20261010
gpu_budget: 3 jobs x 4 H200 x 8 h, plus MIG scoring and CAPEval (used 26.2 H200 GPU-hours training, 9.3 MIG-slice hours)
jobs:
  - {id: 354021, arm: baseline, kind: train}
  - {id: 354022, arm: delayed, kind: train}
  - {id: 354023, arm: ramp, kind: train}
  - {id: 354139, arm: baseline, kind: eval-2048}
  - {id: 354140, arm: delayed, kind: eval-2048}
  - {id: 354141, arm: ramp, kind: eval-2048}
  - {id: 354270, arm: baseline, kind: judge-2048}
  - {id: 354271, arm: delayed, kind: judge-2048}
  - {id: 354272, arm: ramp, kind: judge-2048}
result: The step-0 read shock replicates (+8.32 nats/token on 256 images, and on every Stage-2 init) but removing it does not help; the shock-free ramp arm ends with 15% less image-specific use and lower CAPEval (yes-rate -1.1, C -3.0), and delayed fusion matches the baseline.
tldr:
  question: "Native ARM-E transplant runs start worse than blind (the read shock); does removing that shock change how much Stage-2 uses the image and its final caption quality?"
  answer: "The shock is real (with-image loss starts +8.32 nats/token [+8.18, +8.47] above text-only, worse on 256 of 256 images, and every Stage-2 init starts worse than blind) but removing it does not help: the shock-free ramp arm ends with 15% less image-specific use and lower CAPEval coverage (-3.0 [-5.5, -0.5]); delaying fusion matches the baseline."
  meaning: "The read shock does not explain why native ARM-E uses the image little; training removes it within 100-250 steps. Do not adopt delayed fusion or a ramped gate in Stage-2, and treat step-0 loss as context only, not comparable across arms."
  needs_decision:
  progress:
  eta:
  setup:
    Arms: "baseline (text reads the image from step 0); delayed (blocked for the 681 warmup steps); ramp (blocked, then a log ramp over 1,000 steps)"
    Training: "production ARM-E Stage-2 config, 10,000-step cosine schedule with 681-step warmup, same data and seed"
    Seeds: one per arm
    Evaluation: "image use (with-image vs text-only, gray and shuffled image) on 256 held-out images at milestones; COCO-1000; CAPEval 300 images at 2048 tokens"
    Compute: "Tillicum, 3 jobs x 4 H200 (26.2 H200 GPU-h training) plus 9.3 MIG-h scoring"
wandb:
  runs:
    baseline-part1: https://wandb.ai/leonardo666-tsinghua-university/small-vlm/runs/mi014m4e
    delayed-part1: https://wandb.ai/leonardo666-tsinghua-university/small-vlm/runs/kw053h6g
    ramp-part1: https://wandb.ai/leonardo666-tsinghua-university/small-vlm/runs/ldr97ocw
    delayed: https://wandb.ai/leonardo666-tsinghua-university/small-vlm/runs/o3go65ag
    baseline: https://wandb.ai/leonardo666-tsinghua-university/small-vlm/runs/tuglntp5
    ramp: https://wandb.ai/leonardo666-tsinghua-university/small-vlm/runs/5erxuosp
  report:
---

# Stage-2 read-shock matched control (delayed text-to-image fusion)

Backfilled record of a run that started before the PR workflow existed; it has no PR.

## Question and hypothesis

Every ARM-E transplant caption run starts at train loss about 12.2, above the uniform-guess loss of 11.93, while external-encoder runs start near 6.5.
The hypothesis is that Stage-1 trained the visual keys and values to be read only by image rows, so text queries reading them at the start of Stage-2 are harmed, which may push training toward low image use.
Part 1 checks the initial penalty at scale; Part 2 (this training run) checks whether removing it changes image use downstream.

## Design

| Arm      | Text-to-image gate schedule                                       | Command                                                                                                                      |
| -------- | ----------------------------------------------------------------- | ---------------------------------------------------------------------------------------------------------------------------- |
| baseline | open from step 0                                                  | `devtools/submit.sh train devtools/train_read_shock_control.slurm baseline`                                                  |
| delayed  | 0 for the 681 warmup steps, then 1                                | `devtools/submit.sh train devtools/train_read_shock_control.slurm delayed`                                                   |
| ramp     | 0 for 681 steps, then a log ramp from 1e-14 to 1 over 1,000 steps | `RAMP_STEPS=1000 RAMP_SHAPE=log RAMP_START_GATE=1e-14 devtools/submit.sh train devtools/train_read_shock_control.slurm ramp` |

All arms use the production config with a complete 10,000-step cosine schedule and the production 681-step linear warmup, the same data, seed and environment; each run directory records its schedule in `read-shock-schedule.json`.
Milestone checkpoints are kept at 0, 100, 250, 500, 681, 750, 1000, 1500, 2000, 3000, 5000, 7500 and 10000.

The ramp arm was added beyond the planned baseline/delayed pair because a gate sweep on the init showed the image is still harmful at a gate of 1e-10, so a hard opening after warmup re-creates the full shock.

### Gate code

The schedule needed a per-step gate, because the existing `cross_modal_text_fusion_start_layer` is a static config value capped at 28 layers for this model.
The scout added it as commit `f84e245` in its own worktree, and it was ported to `main` on 2026-10-14 together with the launcher, so the experiment can be rerun or extended.
It is a model-config value `cross_modal_text_image_gate` that the training driver (`devtools/train_read_shock_control.py`) sets before every microbatch from the optimizer step.
Gate 0 reuses the existing delayed-fusion masks with every layer delayed, gate 1 is the untouched code path, and a gate between 0 and 1 turns the layer's boolean mask into an additive one with `log g` on text-row by image-column edges (`install_xmodal_masks` in `src/vlm/models/modeling_vlm.py`, `sdpa_xmodal_forward` in `src/vlm/models/xmodal_mask.py`).
Tiny-model checks showed gate 1 equals no gate exactly, gate 0 equals full delayed fusion exactly, and image rows are identical across gates; a 6-step GPU smoke (job 353774) ran forward and backward under bf16 autocast.
Those checks are now `tests/test_read_shock_gate.py`; the gate stays a per-step attribute the driver sets, not a Hydra config key, and the result below gives no reason to use it in the Stage-2 recipe.

## Run

Environment: venv `/gpfs/scrubbed/jiawei/venvs/small-vlm-t214` (torch 2.14.1, transformers 5.19.0), modules `gcc/13.4.0 cuda/13.0.0`; provenance per job in `<arm>/provenance-<job>.txt`.

The jobs ran from the scout's worktree at `commit`, which no branch keeps.
`main` carries the same launcher, training driver and scorer made portable: `devtools/train_read_shock_control.slurm` (with `READ_SHOCK_ROOT` set to a new campaign directory and `SMOKE=1` for a 4-step smoke), `devtools/read_shock_score.slurm` with `devtools/read_shock_score.py`, and the gate in the model code.
The final COCO-1000 and CAPEval evaluation is `devtools/eval_precision_control.slurm` with `MAX_NEW_TOKENS=2048`, which is what the scout's final-eval launcher ran.
The 256-image eval set is rebuilt from a full local copy of encoder-recap-clean-v1 with `devtools/materialize_caption_eval_set.py --shard-dir $VLM_DATASETS/encoder-recap-clean-v1/shards --output-dir <dir> --num-samples 256 --seed 20261010 --max-shards 64` (docs/clusters/data.md).

## Expected outputs

- Checkpoints: `<output_root>/<arm>/checkpoint-*`.
- Image-use scores: `<output_root>/part2/<arm>/score-<step>.jsonl` from `devtools/read_shock_score.slurm` on the 256-image `evalset-recap256`.
- CAPEval at a 2048-token cap on the final checkpoints.

## Evaluation plan

Image use is the CE gap between with-image, text-only and gray-image conditions on the held-out 256-image set at several checkpoints for each arm, with 95% CIs over images.
Final caption quality is CAPEval C and P at 2048 tokens; differences within about 1-2 points are judge noise (see 2026-10-07-direct-caption-fp32).

## Results

The read shock is real and general, but removing it does not raise image use or caption quality, so it does not explain why native ARM-E uses the image little.
Training removes the shock within 100 to 250 steps in every arm by suppressing text attention onto image keys, and afterwards image use tracks how many steps text has been allowed to read the image, not whether a shock happened.

**Part 1, initialization penalty (256 images).**
On the ARM-E control init, with-image CE is 11.75 nats/token against 3.42 text-only (gap +8.32, 95% CI [+8.18, +8.47]), worse on 256 of 256 images, and blocking text-to-image attention at all layers recovers the text-only CE exactly.
Every Stage-2 init starts worse than blind: ARM-E from CC12M +7.72, from DCVLM +5.21, ARM-C +10.45, direct native +3.45, external SigLIP2 +1.98 and external ARM-E encoder +3.22, so step-0 CE is not comparable across arms.

**Part 2, matched 10k-step arms.**
The hard delayed switch moves the shock rather than removing it (CE 2.06 to 10.34 at step 682, recovered in about 8 steps); the ramp arm never spikes.

| Arm      | Caption CE with image, step 10000 | Shuffled-image gap (image-specific use) | Text-only gap | COCO1000 NLL / shuffle gap | CAPEval C | CAPEval P | Yes-rate change vs baseline |
| -------- | --------------------------------- | --------------------------------------- | ------------- | -------------------------- | --------- | --------- | --------------------------- |
| baseline | 1.527                             | +0.184                                  | +0.125        | 5.411 / +0.509             | 40.37     | 34.83     | -                           |
| delayed  | 1.525                             | +0.176 (-4%)                            | +0.108        | 5.462 / +0.498             | 38.46     | 36.25     | -0.12 [-0.83, +0.57]        |
| ramp     | 1.531                             | +0.155 (-15%)                           | +0.089        | 5.449 / +0.451             | 37.33     | 34.60     | -1.14 [-1.86, -0.43]        |

Gaps are nats/token on the 256-image set; the ramp's shuffled-gap drop is -0.028 [-0.030, -0.026] paired over images.
CAPEval is 300 images, greedy, 2048-token cap, gpt-5.4 judge; ramp minus baseline coverage is -3.0 [-5.5, -0.5], and delayed is within noise on C and P.
Both remedies have lower image use than the baseline at every checkpoint from 750 to 10000 on all three gap measures, and all three arms end with the same attention structure (about 1% text-to-image mass, one reader layer near L18).

Caveats: each arm is one seed, so CIs cover evaluation noise only; the ramp effect is large enough to expect it to survive reseeding, while the delayed effect (-4%) could move with the seed.
All three arms crashed at their first rotating save (step 7000) on the rich-markup log bug, fixed on `main` by `b3edc18`; the unresumable step-7000 checkpoints went to `<output_root>/incomplete/` and each arm resumed from `checkpoint-6000`, replaying steps 6001-6002 to the same loss.
Recommendation: do not adopt delayed fusion or a ramped gate in the Stage-2 recipe, and keep reporting step-0 CE per arm as context.

Outputs under `<output_root>`: Part 1 summaries `part1/summary-inits.md` and `summary-trajectories.md`, Part 2 scores and probes `part2/<arm>/`, `part2/trajectory.json` and `part2/training-curves.json`, final evals `final-eval/<arm>/` (COCO1000, CAPEval captions, judge), logs `logs/`.
Storage is 481 GB, almost all milestone checkpoints; optimizer, RNG and loader state outside `checkpoint-10000` and the whole `incomplete/` directory can be deleted.
Full report with every table, the mechanism probes and the incident notes: `/gpfs/projects/krishna/jiaweigu/firstmate/data/svlm-read-shock-verify/report.md`.

W&B: every training run is in group [2026-10-10-read-shock-control](https://wandb.ai/leonardo666-tsinghua-university/small-vlm/groups/2026-10-10-read-shock-control/workspace) of project small-vlm, each arm's run is under `wandb.runs` in the front matter, and these curves show each arm drawn as one line across its crashed first job (`-part1`) and the resumed job.

![train/loss](figures/wandb-train-loss.png)
![train/grad_norm](figures/wandb-train-grad-norm.png)

## Log

- 2026-10-10: Part 1 init builds (353705-353724) and scoring jobs (353696-353766) completed; gate smoke 353774.
- 2026-10-10: the first training jobs 353701 (baseline), 353702 (delayed) and 353728 (ramp) crashed at the step-7000 checkpoint rotation on the rich-markup log bug; resubmitted as 354021-354023 at commit `9ed8028` with the fix, resuming from `checkpoint-6000`.
- 2026-10-10: interim image-use scoring at step 7500 (354097-354099); further scoring jobs 354144-354149.
- 2026-10-10: COCO1000 and CAPEval generation 354139-354141, judge 354270-354272; results recorded.
- 2026-10-11: offline W&B runs uploaded to project small-vlm (group = id) with `devtools/experiments.py wandb`; run links in `wandb.runs`, key curves in `figures/`.
- 2026-10-14: the launcher, training driver, scorer, eval-set builder and gate restored on `main` and converted to the cluster profile.
