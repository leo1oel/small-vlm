# Experiments

One directory per experiment, named `YYYY-MM-DD-slug`, whose `README.md` is the spec and the record: the question, exactly what runs, where it writes, and the result.
Each experiment also has a Linear issue (team SMA, label `experiment`, named by the spec's `linear:` field) where the captain discusses and approves it, and a pull request where the code and spec diff are reviewed and the results land.
The lifecycle is in [docs/experiment-workflow.md](../docs/experiment-workflow.md) and the cluster how-to is in [docs/running-experiments.md](../docs/running-experiments.md).

- Start a spec: `uv run --no-sync python devtools/experiments.py new <slug>` (copies [TEMPLATE.md](TEMPLATE.md)), with `--from-linear SMA-12` for a captain's request or `--create-linear` to open a new issue.
- See everything, including experiments on open `exp/*` branches and live Slurm states: `uv run --no-sync python devtools/experiments.py list`.
- Read approval from Linear and the PR, advance `approved` → `running` → `results` from Slurm, mirror each status to Linear, and refresh the table below: `uv run --no-sync python devtools/experiments.py sync`.
- Upload the offline W&B runs, record each arm's run URL in the spec's `wandb:` section and export key curves: `uv run --no-sync python devtools/experiments.py wandb <id> [--metric train/loss]` (`sync` uploads and links for running and results specs).
- Commit a run's evaluation outputs into `<id>/results/<arm>/`: `uv run --no-sync python devtools/experiments.py collect <id> <arm> <eval dir>`; checkpoints go to Azure with `devtools/checkpoint_return.py`, never into git ([results](../docs/experiment-workflow.md#results-and-figures)).

The Runner column names the agent that launches each experiment once approved ([runners](../docs/experiment-workflow.md#runners)); `tillicum` is the captain's own agent.
Statuses and their Linear states: `proposed` (Todo: PR open, not yet run), `approved` (Approved: the captain approved the run), `running` (Running), `results` (In Review: jobs finished, write-up under review), `done` (Done: merged), `abandoned` (Canceled).

## Registry

Generated from the specs on this branch by `devtools/experiments.py render`; do not edit by hand.

<!-- registry:start -->
| Experiment | Status | Runner | Question | Linear | PR | Result |
| --- | --- | --- | --- | --- | --- | --- |
| [2026-10-14-seed-smoke-resume](2026-10-14-seed-smoke-resume/README.md) | results | seed | On the seed cluster, does a Stage-2 run that saves at step 100, is killed mid-way through its next segment and is resubmitted continue at the same step and data position as an uninterrupted run, with losses inside the run-to-run band, and do its checkpoints (with optimizer state) return through Azure? | [SMA-50](https://linear.app/leonardo6/issue/SMA-50) | [PR](https://github.com/leo1oel/small-vlm/pull/43) | PASS: exact step/data-position replay after kill; original loss/gradient bounds pass; straight 200 and resumed 100/200 checkpoints returned with all 52 blobs verified. |
| [2026-10-10-stage2-throughput-levers](2026-10-10-stage2-throughput-levers/README.md) | done | tillicum | Do the Stage-2 throughput levers speed up caption training while keeping loss, gradients and step-300 caption quality inside the run-to-run noise of the unchanged code? | [SMA-9](https://linear.app/leonardo6/issue/SMA-9) | | The default levers give 1.79x steady-state tokens/s (93.1k vs 52.0k on 4xH200, peak memory 37.8 to 31.1 GiB) inside the baseline noise band on every numerics metric and step-300 COCO/CAPEval; compiled decoder layers reach 2.11x but sit just outside the band, so they stay opt-in. |
| [2026-10-10-read-shock-control](2026-10-10-read-shock-control/README.md) | done | tillicum | Does blocking text-to-image attention during warmup, which removes the worse-than-blind start of ARM-E transplant runs, change how much Stage-2 uses the image and its final caption quality? | [SMA-8](https://linear.app/leonardo6/issue/SMA-8) | | The step-0 read shock replicates (+8.32 nats/token on 256 images, and on every Stage-2 init) but removing it does not help; the shock-free ramp arm ends with 15% less image-specific use and lower CAPEval (yes-rate -1.1, C -3.0), and delayed fusion matches the baseline. |
| [2026-10-07-direct-caption-fp32](2026-10-07-direct-caption-fp32/README.md) | done | tillicum | With fp32 master weights, does adding direct SigLIP2 distillation to caption CE improve CAPEval over CE alone? | [SMA-7](https://linear.app/leonardo6/issue/SMA-7) | | CE+distill matches CE on precision (P 23.0 vs 23.0) and adds about +3 coverage (C 32.2 vs 28.9 at 2048 tokens), roughly one judge-noise margin; the fp32 fix itself is worth +5 C / +10 P. |
| [2026-10-06-precision-controls](2026-10-06-precision-controls/README.md) | done | tillicum | Do fp32 master weights, instead of the legacy bf16 AdamW updates, change Stage-2 caption quality for the ARM-E control and conditional-reader arms? | [SMA-6](https://linear.app/leonardo6/issue/SMA-6) | | fp32 storage wins clearly in both arms (control +11 C / +21 P, conditional +6 C / +10 P on CAPEval at 1024 tokens); fp32 conditional beats fp32 control on P by 6. |
<!-- registry:end -->
