---
id: 2026-10-14-seed-smoke-numerics-parity
title: "[P0-X] Smoke 2: the first 300 fp32-control steps on the seed cluster against Tillicum's run-to-run band"
# proposed -> approved -> running -> results -> done, or abandoned (docs/experiment-workflow.md)
status: results
owner: firstmate (svlm-seed-smoke)
# The agent that launches it once approved. The runner:<name> label on the Linear issue wins over this field; empty means tillicum, the captain's own agent (docs/experiment-workflow.md#runners).
runner: seed
question: Do the first 300 optimizer steps of the fp32 control arm on the seed cluster stay inside Tillicum's run-to-run band on loss and grad norm?
pr: https://github.com/leo1oel/small-vlm/pull/41
# Linear issue (e.g. SMA-12) where the captain discusses and approves; `new --from-linear`, `new --create-linear` or `link` fills it.
linear: SMA-48
# Becomes exp/sma-12-YYYY-MM-DD-slug when linked, so Linear's GitHub integration links the PR.
branch: exp/sma-48-2026-10-14-seed-smoke-numerics-parity
# Full SHA the jobs run, recorded at approval. Later commits may only touch experiments/.
commit: 34e6c5f8f7aaa2f79a9f2893784aca7692b9f2ce
config: exp-native-qwen3-siglip2-naflex-arm-e-attn-copy-continued-distill-caption-full
launcher: devtools/benchmark_training_throughput.slurm replay 300 (KEEP_CKPT=1), the launcher of Tillicum's reference runs
# The cluster profile the jobs run on (docs/clusters/<name>.md); required once launched.
cluster: merlin
# Absolute path on the runner's cluster, normally $VLM_RUNS_ROOT/<id>.
output_root: /mnt/bn/tiktok-mm-5/aiic/users/liushuai/small-vlm-seed/runs/2026-10-14-seed-smoke-numerics-parity/smoke2-local-a01/throughput-benchmarks/replay-48e6d7cea306f72f
gpu_budget: 1 train job x 4 GPUs x under 45 min (about 3 GPU-hours at most), plus a one-GPU launch smoke
# The Slurm jobs (or, off Slurm, launch ids) whose completion finishes the run; move superseded jobs to the Log.
jobs:
  - {id: 48e6d7cea306f72f, arm: replay, kind: train}
#  - {id: 123456, arm: baseline, kind: train}
result: "PASS: all 300 steps finite and all four original Tillicum-band tests pass; checkpoint-300 returned with size/SHA256 verification and W&B finished."
# Checkpoints the runner uploads to Azure for later analysis (devtools/checkpoint_return.py): always the final one of every run, plus these steps; optimizer: true adds optimizer and resume state.
return_checkpoints: {steps: [], optimizer: false}
# W&B (project small-vlm, group = id; runs are named <id>/<arm>): `experiments.py wandb <id>` and `sync` fill runs with each arm's run URL; report is an optional W&B report URL.
wandb:
  runs: {replay: https://wandb.ai/leonardo666-tsinghua-university/small-vlm/runs/e861b56a49a89276}
  report:
---

# [P0-X] Smoke 2: the first 300 fp32-control steps on the seed cluster against Tillicum's run-to-run band

Smoke 2 of 6 for runner `seed`; run it after Smoke 1, whose setup it reuses.
Follow [docs/onboarding-external-agent.md](../../docs/onboarding-external-agent.md) for every step; this spec says what runs and what counts as passing.

## Question and hypothesis

A different GPU, driver or interconnect changes kernels and can move the numerics, and the experiment workflow forbids putting an external number next to a Tillicum one without a matched anchor.
Tillicum ran the first 300 steps of this exact workload four times on 2026-10-10 (three baselines and the default-levers run of docs/training-throughput.md), which gives a run-to-run band for loss and grad norm.
If one replay on the seed cluster lands inside that band, its runs can be compared with Tillicum's; if not, every campaign comparison stays within the seed cluster.

This is the replay of SMA-19 step 2, done now with what is on `main` instead of waiting for the campaign's validation kit, so SMA-19 can cite it rather than run it again; SMA-19's hardware facts are Smoke 1's and its two-node NCCL check is Smoke 7's.

## Design

| Arm    | What runs                                                                                                                     | Command                                                               |
| ------ | ----------------------------------------------------------------------------------------------------------------------------- | --------------------------------------------------------------------- |
| replay | the fp32 control arm, 4 GPUs of one node, full 22,667-step schedule horizon stopped after 300 optimizer steps, default levers | `KEEP_CKPT=1 devtools/benchmark_training_throughput.slurm replay 300` |

It is the launcher, config, seed (42), batch (8,000 tokens x GA 2 x 4 ranks) and step count of Tillicum's reference runs, so the replay sees the same token stream; only the cluster, the data source (Azure stream or local copy, as Smoke 1 chose) and the code commit can differ.
The reference ran code `afcc263` (frozen copy of the levers commit); `main` has gained infrastructure commits since (W&B logging, portable launchers, Azure streaming) and none meant to change the training numerics.

The reference is [`tillicum-300-step-reference.csv`](tillicum-300-step-reference.csv): loss and grad norm of every step of the four Tillicum runs (W&B `dso3vp68`, `e9yykvjq`, `00fk2h9h`, `o1hig7v6`), read from W&B at full precision.
[`compare_band.py`](compare_band.py) (stdlib only) computes the four metrics of docs/training-throughput.md, Validation, for every Tillicum pair and for the replay against each Tillicum run.
On the reference itself it gives this band, which reproduces the documented table within rounding of the metric definitions:

| Metric                                              | Tillicum band (largest pair) | Pass limit (1.5x) |
| --------------------------------------------------- | ---------------------------- | ----------------- |
| mean relative loss difference per step              | 0.070%                       | 0.105%            |
| max relative loss difference at one step            | 0.403%                       | 0.605%            |
| relative difference of the step 251-300 mean losses | 0.024%                       | 0.036%            |
| mean relative grad-norm difference after step 50    | 2.105%                       | 3.158%            |

## Run

Environment: the cluster profile from Smoke 1 (bring it onto this branch as runbook step 5 says; the approval covers it, see Smoke 1's Run section) and the same venv.

Before launch (runbook step 10), a one-GPU launch check that writes a `trainer_state.json`:

```bash
KEEP_CKPT=1 VLM_EXPERIMENT=$ID VLM_ARM=replay-smoke devtools/submit.sh train --parsable --gpus=1 --time=00:30:00 \
  devtools/benchmark_training_throughput.slurm replay-smoke 4
```

After approval, from the launch checkout (runbook step 11):

```bash
ID=2026-10-14-seed-smoke-numerics-parity; export VLM_LOG_DIR=$VLM_RUNS_ROOT/$ID/logs VLM_EXPERIMENT=$ID
TRAIN=$(KEEP_CKPT=1 VLM_ARM=replay devtools/submit.sh train --parsable --time=00:45:00 \
  devtools/benchmark_training_throughput.slurm replay 300)
echo "  - {id: $TRAIN, arm: replay, kind: train}"
```

The run directory is `$VLM_RUNS_ROOT/throughput-benchmarks/replay-$TRAIN`; set `output_root:` to it.
Once the job completed, from the experiment checkout:

```bash
RUN=$VLM_RUNS_ROOT/throughput-benchmarks/replay-$TRAIN
uv run --no-sync python devtools/experiments.py collect $ID replay $RUN/out --into train
uv run --no-sync python experiments/$ID/compare_band.py $RUN/out/checkpoint-300/trainer_state.json \
  --out experiments/$ID/results/replay/band.json; echo "exit $?"   # 0 inside the band, 1 outside
export ID; REPO=$PWD RUN=$RUN bash -c 'source devtools/cluster_env.sh && vlm_load_secrets AZURE_SAS_TOKEN &&
  uv run --no-sync python devtools/checkpoint_return.py upload $ID replay $RUN/out'
```

Smoke check before approval (job id and what it showed):

Native Merlin preparation (2026-10-15): [adapter and gates](setup/native-smoke2.md).
The separate one-H100/four-step launch check was submitted at **2026-10-15
16:52:34 UTC** as Merlin job **`7ffc512e9a2fd9b5`**, attempt
`smoke2-precheck-a01`, from frozen launch HEAD
`43ba215e24a0c2847ee5b4760e489bac5b4c3f7f` (recorded code commit
`34e6c5f8f7aaa2f79a9f2893784aca7692b9f2ce`). Its reviewed gate binds the actual
successful Smoke 1 300-step completion, SHA256
`09659e58e16bf42f60bb1fbc41a8a78eaa0ba2a0ba16afbc25175794205d8a7e`.
At **16:54:45 UTC**, the platform reported `queued` (native status `3`), with no
worker files yet. `status: running` records the submitted native lifecycle;
training has not been observed and no Smoke2 pass or parity result is claimed.
The four-H100/300-step replay remains unsubmitted and requires this separate
one-GPU check to pass first.

Public, byte-identical receipts are under
[`setup/evidence/smoke2-precheck-a01/`](setup/evidence/smoke2-precheck-a01/):
[submission](setup/evidence/smoke2-precheck-a01/submission.json),
[root gate](setup/evidence/smoke2-precheck-a01/prelaunch-gate.json), and
[allowlisted platform snapshot](setup/evidence/smoke2-precheck-a01/platform-20261015T165445Z.json).
The root gate SHA256 is
`2b6c2132f4d181a84e82f349cc713c67da8817f65f95b5732a2670f20d2e491a`.
The original launcher, seed 42, GA 2, 8,000-token budget and 22,667-step horizon
are unchanged. Every worker verifies its NAS-to-local dataset copy. Each attempt
sets its own NAS `VLM_RUNS_ROOT` under `$VLM_SCRATCH/runs/$ID/<attempt>`; its
`throughput-benchmarks/cache` points to the actual job's local compilation cache,
while logs and checkpoints stay on NAS. The metadata `output_root` currently
identifies this precheck; its checkpoint, once produced, is
`$VLM_SCRATCH/runs/$ID/smoke2-precheck-a01/throughput-benchmarks/replay-smoke-7ffc512e9a2fd9b5/out/checkpoint-4`.
The replay's absolute run root and native ID will be recorded when it is submitted.

## Expected outputs

- `$RUN/out/checkpoint-300/` with `trainer_state.json` (every step's loss and grad norm), logs under `$VLM_RUNS_ROOT/$ID/logs/`.
- `results/replay/band.json` (the band, the replay's worst value per metric and its metrics against each Tillicum run) and `results/replay/train/` (provenance, composed config).
- Returned checkpoint: Azure `data/yiming/small-vlm/runs/seed/2026-10-14-seed-smoke-numerics-parity/replay/checkpoint-300/`, recorded in `results/replay/checkpoints.json`.

## Evaluation plan

`compare_band.py` decides, with SMA-19's rule: the replay passes when every logged loss and grad norm is finite, the step-1 loss is at most 12.3, and against every Tillicum run no metric exceeds 1.5x the largest Tillicum-vs-Tillicum value.
Inside the band means a Tillicum number may be cited beside a seed number with this run as the anchor.
Outside the band means campaign comparisons stay within the seed cluster, and the Results say which metric failed and by how much; the next diagnostic, which firstmate runs and is not part of this smoke, is a Tillicum replay at this PR's commit, which separates code drift since `afcc263` from the cluster.
A NaN, a step-1 loss above 12.3 or a diverging curve fails the smoke and blocks Phase 1a on the seed cluster.

## Results

**PASS:** the seed-cluster 300-step fp32 replay is inside the original Tillicum run-to-run limits for all four metrics. All 300 loss and grad-norm records are finite. This supports the matched-workload cross-cluster comparison allowed by this spec; it does not assert bitwise equality or full-campaign completion.

| Metric (percent; worst against the four references) |      Replay | Original limit | Result |
| --------------------------------------------------- | ----------: | -------------: | ------ |
| Mean relative loss difference                       | 0.063240863 |    0.104555428 | PASS   |
| Maximum relative loss difference                    | 0.396422726 |    0.604853327 | PASS   |
| Step 251–300 mean-loss difference                   | 0.017366108 |    0.035296864 | PASS   |
| Mean grad-norm difference after step 50             | 2.732303691 |    3.157455990 | PASS   |

Values are the unchanged original checker's [band output](results/replay/band.json); displayed values are rounded, and the checker used the full-precision limits. The replay used four NVIDIA H100 80GB HBM3 GPUs, seed 42, GA2, 8000 tokens/rank and the full 22667-step schedule horizon, stopped after 300 updates. Step-1 loss was **12.155576705932617**; the mean for steps 251–300 was **2.747586798667908**. The complete [trainer state](results/replay/checkpoint-300-trainer-state.json.gz) and [checkpoint marker](results/replay/checkpoint-300-complete.json) are supplemental exact text artifacts; the original collect's five files and manifest are under [results/replay/train](results/replay/train/collected.json).

Native job `48e6d7cea306f72f` finished with status 4. The [worker completion](setup/evidence/smoke2-local-a01/worker/completion.json) passed at 2026-10-16 07:22:33 UTC with exit 0, frozen launch `43ba215e24a0c2847ee5b4760e489bac5b4c3f7f`, recorded approval `34e6c5f8f7aaa2f79a9f2893784aca7692b9f2ce` and core `96acd24f5f3a0c6f599b05359d83a2d842eb29e3`. Its full-corpus local stage verified 2116 files / 575135408302 bytes in 4560.53 seconds; that preparation overhead is separate from the 300-step training time.

The [closeout receipt](setup/evidence/smoke2-closeout-a01/completion.json) passed at **2026-10-16 07:48:15 UTC**. The original `collect` completed; the already-produced original band output was copied byte-for-byte. The final checkpoint was returned through the original uploader: **10 files / 3,108,471,196 bytes**, without optimizer state, with each Azure blob's size and SHA256 verified by full readback. The [return record](results/replay/checkpoints.json) identifies every blob/hash; [upload output](setup/evidence/smoke2-closeout-a01/checkpoint-return.log) preserves the per-file verifications. No run or checkpoint was deleted; only this finished job's empty NAS stream-cache directory was removed.

[W&B replay](https://wandb.ai/leonardo666-tsinghua-university/small-vlm/runs/e861b56a49a89276) was verified online as `finished`, with the correct experiment group and replay name ([receipt](setup/evidence/smoke2-closeout-a01/wandb-verified.json)); no offline re-upload was needed. The successful one-GPU precheck and GPU training were not repeated. Smoke4 and the formal experiments remain separate pending work.

## Log

- 2026-10-16 07:48:15 UTC: completed the actual 300-step parity result, original collect, checkpoint-300 Azure return and online W&B verification. Worker completion SHA256 `747183cdef973b8c44be93c31076929e8a5d0c089d675340602e998de0459ac8`; band SHA256 `2cb44933ed04cd11490e3b69fe7d1b1bc104bbe070de5f672804606bd58fe6d6`; checkpoint-return record SHA256 `ecf10b378575b5e9b1a373789c5cfee08d77caab3be875152ceec7325faad035`. The single-use closeout controller ran in separate writable `small-vlm-results-pr41-a01`; the frozen launch checkout remains unchanged. Results and public receipts were transferred with original/stored hash verification.

- 2026-10-16 05:42:44 UTC: submitted the original 4-H100/300-step replay as native job `48e6d7cea306f72f`, attempt `smoke2-local-a01`, from unchanged frozen HEAD `43ba215e24a0c2847ee5b4760e489bac5b4c3f7f`. The operator requested proceeding with the proven NAS-to-node-local route after the HDFS failure; this supersedes the earlier wait-HDFS execution choice. The captain had accepted this route in comment 6200600342. The previously unused publisher/controller verified the real passed precheck and Smoke1 completion before their single use. [Submission](setup/evidence/smoke2-local-a01/submission.json) and [gate](setup/evidence/smoke2-local-a01/prelaunch-gate.json) are exact returned bytes; gate SHA256 `b239188b313044de7bbcdb133b4d7a58b70d0ffd89c2574bd803e1a1d9751a73`. Native observation after submission was queued/status3, trial303731018. This is submission, not a passed parity result. Every worker still verifies its own complete local corpus; GA2/8000/seed42/horizon22667 and the original band remain unchanged. The passed one-GPU job remains historical evidence and was not repeated.

- 2026-10-15 18:33:05 UTC: the original 1-GPU four-step precheck `7ffc512e9a2fd9b5` actually passed (exit 0). [Completion](setup/evidence/smoke2-precheck-a01/completion.json) SHA256 `dbaf436d7579b184f7cd6e2d99866103a41887255c37bc0aaaf1b680f6f4f7f8`; [result](setup/evidence/smoke2-precheck-a01/replay-smoke-result.json) records complete checkpoint-4/world_size 1 and step-1 loss 11.889800071716309. This is not the 4-GPU 300-step parity result. No replay gate or job was submitted. The operator has requested HDFS distribution for future jobs; preserve this completed NAS/local attempt and reconcile the future staging route without editing its frozen checkout or repeating this successful check.

- 2026-10-15 16:52:34 UTC: submitted only the required one-H100/four-step precheck as native Merlin `7ffc512e9a2fd9b5`, frozen HEAD `43ba215e24a0c2847ee5b4760e489bac5b4c3f7f`, after the actual Smoke 1 300-step completion passed its reviewed gate. At 16:54:45 UTC it was still queued (native status 3, no worker files). Archived the exact public submission/gate receipts and an allowlisted platform snapshot under `setup/evidence/smoke2-precheck-a01/`. The native lifecycle is marked running; no precheck result, 300-step replay submission or parity result is claimed. This supersedes the earlier preparation-only status while preserving the approved core and frozen worker checkout.

- 2026-10-15: prepared native launch-check/replay wrappers and imported the current Merlin profile from PR40. Isolated compiled caches and temporary files on each actual job's local disk without modifying the original throughput launcher. No GPU test, new submission, approval bypass or experiment result is represented by this preparation.

- 2026-10-14: proposed by firstmate (svlm-seed-smoke) as Smoke 2 of the seed onboarding series; `compare_band.py` checked on Tillicum against the default-levers run's own `trainer_state.json` (all four metrics 0) and the reference CSV.
