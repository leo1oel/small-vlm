---
id: 2026-10-10-stage2-throughput-levers
title: Matched 300-step validation of the Stage-2 throughput levers
status: done
owner: firstmate (svlm-speedup)
runner: tillicum
question: Do the Stage-2 throughput levers speed up caption training while keeping loss, gradients and step-300 caption quality inside the run-to-run noise of the unchanged code?
pr:
linear: SMA-9
branch:
# Frozen copy /gpfs/scrubbed/jiawei/svlm-speedup/code-afcc263 (default levers); the compiled-layer runs used code-8cc2480. Landed on main as 3e2281d.
commit: afcc263d3ec4c03b806a78c91b8591d3b5173237
config: exp-native-qwen3-siglip2-naflex-arm-e-attn-copy-continued-distill-caption-full
launcher: devtools/benchmark_training_throughput.slurm <name> 300 <trainer overrides>
cluster: tillicum
output_root: /gpfs/scrubbed/jiawei/svlm-speedup
gpu_budget: 8 jobs x 4 H200 x about 4 min (about 1.6 H200 GPU-hours), plus MIG evaluation and judge jobs
jobs:
  - {id: 354162, arm: baseline-a, kind: train}
  - {id: 354163, arm: baseline-b, kind: train}
  - {id: 354177, arm: baseline-c, kind: train}
  - {id: 354164, arm: default-levers, kind: train}
  - {id: 354176, arm: default-levers, kind: resume-150}
  - {id: 354201, arm: compiled-layers, kind: train}
  - {id: 354204, arm: compiled-layers, kind: train}
  - {id: 354205, arm: compiled-layers, kind: resume-150}
  - {id: 354211, arm: baseline-a, kind: judge}
  - {id: 354212, arm: default-levers, kind: judge}
  - {id: 354220, arm: baseline-c, kind: judge}
result: The default levers give 1.79x steady-state tokens/s (93.1k vs 52.0k on 4xH200, peak memory 37.8 to 31.1 GiB) inside the baseline noise band on every numerics metric and step-300 COCO/CAPEval; compiled decoder layers reach 2.11x but sit just outside the band, so they stay opt-in.
---

# Matched 300-step validation of the Stage-2 throughput levers

Backfilled record of the validation behind `docs/training-throughput.md`; it ran before the PR workflow existed and has no PR.

## Question and hypothesis

Stage-2 caption training with fp32 master weights spent about half its device time in elementwise and dtype-cast kernels, because fp32 parameters promoted the residual stream, norms, RoPE and routing blends to fp32 under autocast.
The levers (`autocast_activations`, `routed_expert_select`, `flex_attention`, `fused_linear_ce_chunk_size=4096`, `fused_elementwise_kernels`, and opt-in `compile_decoder_layers`) should remove that cost without changing what is optimized.
A lever is adopted by default only if matched runs stay inside the spread between repeated runs of the unchanged code (section 9 of the library-upgrade audit).

## Design

| Arm             | What differs                                                   | Runs                                  |
| --------------- | -------------------------------------------------------------- | ------------------------------------- |
| baseline        | every lever off (`trainer.throughput_levers=false` equivalent) | A, B, C                               |
| default-levers  | the five default levers on                                     | one run, plus a resume from step 150  |
| compiled-layers | default levers plus `compile_decoder_layers`                   | two runs, plus a resume from step 150 |

All runs are 300 steps on 4xH200 from the same commit, data and seed at equal global batch, so every run consumes the identical token stream; the workload is the precision-control control arm (fp32 master weights, 8000-token budget, GA 2).
300 steps covers the step-1 loss check, compile warm-up and a steady-state window, and three baselines measure run-to-run noise.

## Run

Environment: venv `/gpfs/scrubbed/jiawei/venvs/small-vlm-t214` (torch 2.14.1, transformers 5.19.0), from the frozen copies `code-afcc263` (default levers) and `code-8cc2480` (compiled layers) under `output_root`.

## Expected outputs

- Training logs and step times: `<output_root>/results/<name>-<job>/train.log`.
- Step-300 evaluations: `<output_root>/eval/<run>/`.

## Evaluation plan

Speed is median s/step and steady-state tokens/s after step 20.
Numerics compare each arm against each baseline on mean and max relative loss difference, the 50-step moving-average difference at step 300 and the grad-norm difference after step 50; the arm passes if it stays inside the baseline-vs-baseline band.
Caption quality is COCO-1000 NLL and CAPEval (first 100 images) on the step-300 checkpoints, with a paired image bootstrap.

## Results

The default levers are 1.79x faster with numerics and step-300 caption quality inside run-to-run noise, so they are on by default; compiled decoder layers are faster still but fall just outside the band and stay opt-in.

| Configuration      | Median s/step | Steady-state tokens/s | Incl. warm-up, steps 21-300 | Peak allocated |
| ------------------ | ------------- | --------------------- | --------------------------- | -------------- |
| baseline (A, B, C) | 0.655-0.665   | 52.0k                 | 52.0-52.8k                  | 37.8 GiB       |
| default levers     | 0.371         | 93.1k (1.79x)         | 88.4k (1.70x)               | 31.1 GiB       |
| + compiled layers  | 0.314         | 109.9k (2.11x)        | 93.4k (1.80x)               | 31.1 GiB       |

Numerics: baseline pairs differ by 0.039-0.068% mean and 0.30-0.40% max relative loss; the default levers against each baseline give 0.038-0.050% mean and 0.19-0.31% max, inside the band on every metric.
The compiled-layer runs were bitwise identical to each other and reach 0.084% mean and 0.61% max against baseline A, outside the band.
Both resumed runs matched steps 151-170 of the uninterrupted runs at logged precision, and no run had NaN or Inf.

| Run (step 300) | COCO-1000 NLL correct / shuffled / blank | CAPEval C | CAPEval P |
| -------------- | ---------------------------------------- | --------- | --------- |
| baseline A     | 5.419 / 5.430 / 5.816                    | 26.35     | 5.95      |
| baseline C     | 5.415 / 5.429 / 5.823                    | 28.25     | 5.48      |
| default levers | 5.404 / 5.415 / 5.826                    | 24.03     | 6.12      |

The default levers' lower coverage comes from shorter captions and is within noise: -2.3 C (95% CI -7.3 to +2.8) against baseline A, versus +1.9 (-5.2 to +10.3) between the two baselines.
Stage-1 vision distillation (jobs 354214-354216) gained 1.54x but failed the numerics rule (loss moved 0.79% mean, grad norm 37%), so Stage-1 applies none of the levers.
Flags, the per-lever 1-H200 ladder and how to measure a change: [docs/training-throughput.md](../../docs/training-throughput.md); full report: `/gpfs/projects/krishna/jiaweigu/firstmate/data/svlm-speedup/report.md`.

## Log

- 2026-10-10: 1-H200 lever ladder (353944-354191), 4xH200 matched runs 354162-354205, Stage-1 runs 354214-354216, step-300 CAPEval judge 354211/354212/354220; levers landed on main as `3e2281d`.
- 2026-10-10: backfilled into the registry.
