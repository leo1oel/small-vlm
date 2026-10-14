---
id: 2026-10-14-p2-e13-sft-downstream-probe
title: "[P2 · Gate B] E1.3 Downstream benchmarks through a matched Honey-Data-1M SFT probe"
# proposed -> approved -> running -> results -> done, or abandoned (docs/experiment-workflow.md)
status: proposed
owner: firstmate (svlm-campaign-linear)
# The agent that launches it once approved. The runner:<name> label on the Linear issue wins over this field; empty means tillicum, the captain's own agent (docs/experiment-workflow.md#runners).
runner: seed
question: After the same instruct SFT, do benchmark gaps between native and encoder arms track their caption-stage image use, or does SFT erase them?
pr: # full https:// URL once the PR is open
# Linear issue (e.g. SMA-12) where the captain discusses and approves; `new --from-linear`, `new --create-linear` or `link` fills it.
linear: SMA-46
# Becomes exp/sma-12-YYYY-MM-DD-slug when linked, so Linear's GitHub integration links the PR.
branch: exp/sma-46-2026-10-14-p2-e13-sft-downstream-probe
# Full SHA the jobs run, recorded at approval. Later commits may only touch experiments/.
commit:
config: exp-campaign-sft-<size> (TBD-in-code)
launcher: SFT probe and lmms-eval launchers from svlm-campaign-eval-code (TBD-in-code)
# The cluster profile the jobs run on (docs/clusters/<name>.md); required once launched.
cluster:
# Absolute path on the runner's cluster, normally $VLM_RUNS_ROOT/<id>.
output_root: $VLM_RUNS_ROOT/2026-10-14-p2-e13-sft-downstream-probe
gpu_budget: about 700 GPU-h for 4 sizes x 3-4 arms, plus 2-4 GPU-h of lmms-eval per model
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

# [P2 · Gate B] E1.3 Downstream benchmarks through a matched Honey-Data-1M SFT probe

**Phase 2, gated on Gate B.**
It stays proposed until the captain has read Phase 1 (both E1.1 sizes and the funded Gate-A items) and chosen N-best, whether X-dist joins the ladder, whether external arms use PORTAL connectors, and whether this rung runs.
It also needs the E1.2 checkpoints of each size it probes.
Runs on the external cluster (runner `seed`); the Linear issue carries `runner:seed`.
Every arm of the comparison runs on that cluster with one slice shape.
Before approval it needs a PR from its `exp/*` branch once the code it names has landed on main, and the runner's smoke evidence on that PR.
Design report: `/gpfs/projects/krishna/jiaweigu/firstmate/data/svlm-paper-exp-design/report.md` (sections cited below); summary: <https://linear.app/leonardo6/document/how-native-are-native-vlms-training-campaign-design-summary-a1125cf6377d>.

## Question and hypothesis

Our caption-trained checkpoints cannot answer questions, so downstream benchmarks need an instruct probe (tier B; the likelihood suite is tier A).
If benchmark gaps after SFT track caption-stage image use, the caption-stage measurements are valid proxies; if SFT erases the gap, it is a pretraining-efficiency effect, not a capacity limit.
R0 (intact minus swapped-image accuracy) is the measure that separated the 1.7B pilot arms (0.197 vs 0.059).

## Design

### Settings shared by every arm

| Setting                   | Value                                                                                                                                                                                                                                                                                                                                   |
| ------------------------- | --------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| Starting checkpoints      | each E1.2 arm at the 5.3M endpoint at every size, and at the 1.33M endpoint for 0.6B and 1.7B                                                                                                                                                                                                                                           |
| SFT data                  | Open-Bee/Honey-Data-1M (confirmed by the captain; no license declared), the energon copy on Azure verified 2026-10-14: 1,072,111 multi-turn records in 108 shards, 396 GB; `dataset.wds_path=yiming/Honey-Data-1M/train-wds dataset.conversation_kind=instruct dataset.strip_empty_think=true`; one epoch, the same order for every arm |
| Template                  | `qwen_2_5` chat template                                                                                                                                                                                                                                                                                                                |
| Optimizer and schedule    | AdamW (0.9, 0.999), weight decay 0, clip 1.0; LR 2e-5 for every group (proposed), 3% warmup, cosine over one epoch                                                                                                                                                                                                                      |
| Trainable and precision   | everything trainable; fp32 master weights, bf16 autocast; ZeRO-2 at 4B and 8B                                                                                                                                                                                                                                                           |
| Tokens per step and slice | 64k tokens per step on the size's slice: 0.6B 4 x GA 2 x 8k, 1.7B 8 x GA 1 x 8k, 4B and 8B 16 x GA 1 x 4k                                                                                                                                                                                                                               |
| Vision input              | as in pretraining: SigLIP2 NaFlex, 16-px patches, at most 256 patches                                                                                                                                                                                                                                                                   |
| Environment               | training in `small-vlm-t214`; evaluation in a separate venv with lmms-eval v0.7.2 (never the shared one)                                                                                                                                                                                                                                |

### Arms

| Size | Arms (from E1.2)                 | Endpoints      | Slice   | GPU-h (SFT) |
| ---- | -------------------------------- | -------------- | ------- | ----------- |
| 0.6B | X-sig, N-none, N-best (+ X-dist) | 5.3M and 1.33M | 4 GPUs  | about 50    |
| 1.7B | same                             | 5.3M and 1.33M | 8 GPUs  | about 110   |
| 4B   | same                             | 5.3M           | 16 GPUs | about 180   |
| 8B   | same                             | 5.3M           | 16 GPUs | about 360   |

Benchmarks through lmms-eval: POPE, MMVP, MMStar, VMCBench and CV-Bench (2D count and relation, 3D depth and distance), each also with a blank image and a swapped image; ChartQA, DocVQA and TextVQA are skipped at 256 tokens per image.

### Evaluation and decision rule

| Setting        | Value                                                                                                                                                                                                               |
| -------------- | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| Metrics        | accuracy per benchmark; R0 = intact minus swapped-image accuracy; blank-image accuracy as the language-prior floor                                                                                                  |
| Primary metric | POPE and MMVP accuracy and R0, native minus X-sig, per size                                                                                                                                                         |
| Decision rule  | a benchmark gap whose sign and size track the caption-stage image-use gap across arms and sizes (rank correlation) validates tier A as the proxy; a gap that vanishes after SFT is reported as an efficiency effect |
| Statistics     | paired bootstrap over benchmark items                                                                                                                                                                               |

### Cost and placement

| Setting | Value                                               |
| ------- | --------------------------------------------------- |
| GPU-h   | about 700 for SFT, plus 2-4 per model for lmms-eval |
| Wall    | 3-10 h per SFT run, waves of 4/8/16-GPU slices      |
| Where   | external cluster, runner `seed`                     |

### Open settings for review

- The SFT LR (2e-5) is a proposal; the report only requires one LR shared by every arm.
- Dropping the 4B and 8B SFT saves about 490 GPU-h (report section 12).

### Code status

Pieces marked TBD-in-code are not committed yet; pieces on a sibling branch are named as committed there, and the spec is checked against main before its PR opens.

| Piece                                                                                                | Owner                   | Status            |
| ---------------------------------------------------------------------------------------------------- | ----------------------- | ----------------- |
| Honey-Data-1M SFT probe launcher                                                                     | svlm-campaign-eval-code | TBD-in-code       |
| lmms-eval v0.7.2 eval venv, POPE / MMVP / MMStar / VMCBench / CV-Bench with blank and swapped images | svlm-campaign-eval-code | TBD-in-code       |
| Honey-Data-1M Azure copy verified, `fetch_azure_assets.py --only honey-data-1m`                      | svlm-campaign-data      | on main (ffeee04) |

## Run

Environment: the external cluster's profile (`docs/clusters/seed.md`, written by runner `seed` with its first PR), venv built from `uv.lock` (torch 2.14.1, transformers 5.19.0), GPU model and count recorded in the profile; submit through `devtools/submit.sh` from a launch checkout at `commit` ([onboarding-external-agent.md](../../docs/onboarding-external-agent.md), steps 10-12); every training arm's command is in [campaign-training.md](../../docs/campaign-training.md).

```bash
# per arm, size and endpoint: SFT, then lmms-eval intact / blank / swapped (TBD-in-code)
```

Smoke check before approval: not run yet; the runner runs it once the code named here is on main and records the job ids here.

## Expected outputs

- SFT checkpoints `<output_root>/<size>-<arm>-<D>/`, returned to Azure
- lmms-eval outputs `<output_root>/eval/<size>-<arm>-<D>/{intact,blank,swapped}/`

## Evaluation plan

The metrics, checkpoints, primary metric and decision rule are in the Design section's evaluation table, fixed before launch as the workflow requires.
Results use `experiments.py collect` for evaluation outputs and `checkpoint_return.py upload` for checkpoints.

## Results

Filled at the results stage.

## Log

- 2026-10-14: proposed by firstmate (svlm-campaign-linear) from the approved design report (section 14 decisions and the captain's two conditions); code pieces marked TBD-in-code are being built by svlm-campaign-train-code and svlm-campaign-eval-code.
