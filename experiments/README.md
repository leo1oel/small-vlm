# Experiments

One directory per experiment, named `YYYY-MM-DD-slug`, whose `README.md` is the spec and the record: the question, exactly what runs, where it writes, and the result.
Experiments are proposed, approved, run and reported through pull requests; the lifecycle is in [docs/experiment-workflow.md](../docs/experiment-workflow.md) and the cluster how-to is in [docs/running-experiments.md](../docs/running-experiments.md).

- Start a spec: `uv run --no-sync python devtools/experiments.py new <slug>` (copies [TEMPLATE.md](TEMPLATE.md)).
- See everything, including experiments on open `exp/*` branches and live Slurm states: `uv run --no-sync python devtools/experiments.py list`.
- Advance `approved` → `running` → `results` from Slurm and refresh the table below: `uv run --no-sync python devtools/experiments.py sync`.

Statuses: `proposed` (PR open, not yet run), `approved` (captain approved the run), `running`, `results` (jobs finished, write-up under review), `done` (merged), `abandoned`.

## Registry

Generated from the specs on this branch by `devtools/experiments.py render`; do not edit by hand.

<!-- registry:start -->

| Experiment                                                                           | Status | Question                                                                                                                                                                                      | PR  | Result                                                                                                                                                                                                                                                                                  |
| ------------------------------------------------------------------------------------ | ------ | --------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- | --- | --------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| [2026-10-10-stage2-throughput-levers](2026-10-10-stage2-throughput-levers/README.md) | done   | Do the Stage-2 throughput levers speed up caption training while keeping loss, gradients and step-300 caption quality inside the run-to-run noise of the unchanged code?                      |     | The default levers give 1.79x steady-state tokens/s (93.1k vs 52.0k on 4xH200, peak memory 37.8 to 31.1 GiB) inside the baseline noise band on every numerics metric and step-300 COCO/CAPEval; compiled decoder layers reach 2.11x but sit just outside the band, so they stay opt-in. |
| [2026-10-10-read-shock-control](2026-10-10-read-shock-control/README.md)             | done   | Does blocking text-to-image attention during warmup, which removes the worse-than-blind start of ARM-E transplant runs, change how much Stage-2 uses the image and its final caption quality? |     | The step-0 read shock replicates (+8.32 nats/token on 256 images, and on every Stage-2 init) but removing it does not help; the shock-free ramp arm ends with 15% less image-specific use and lower CAPEval (yes-rate -1.1, C -3.0), and delayed fusion matches the baseline.           |
| [2026-10-07-direct-caption-fp32](2026-10-07-direct-caption-fp32/README.md)           | done   | With fp32 master weights, does adding direct SigLIP2 distillation to caption CE improve CAPEval over CE alone?                                                                                |     | CE+distill matches CE on precision (P 23.0 vs 23.0) and adds about +3 coverage (C 32.2 vs 28.9 at 2048 tokens), roughly one judge-noise margin; the fp32 fix itself is worth +5 C / +10 P.                                                                                              |
| [2026-10-06-precision-controls](2026-10-06-precision-controls/README.md)             | done   | Do fp32 master weights, instead of the legacy bf16 AdamW updates, change Stage-2 caption quality for the ARM-E control and conditional-reader arms?                                           |     | fp32 storage wins clearly in both arms (control +11 C / +21 P, conditional +6 C / +10 P on CAPEval at 1024 tokens); fp32 conditional beats fp32 control on P by 6.                                                                                                                      |

<!-- registry:end -->
