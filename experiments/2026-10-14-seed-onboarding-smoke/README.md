---
id: 2026-10-14-seed-onboarding-smoke
title: "[P0-X] Smoke 1: the whole runbook loop on the seed cluster, from setup to a returned 300-step checkpoint"
# proposed -> approved -> running -> results -> done, or abandoned (docs/experiment-workflow.md)
status: results
owner: firstmate (svlm-seed-smoke)
# The agent that launches it once approved. The runner:<name> label on the Linear issue wins over this field; empty means tillicum, the captain's own agent (docs/experiment-workflow.md#runners).
runner: seed
question: Can runner seed take an approved experiment PR through the whole runbook on its own cluster, from setup to a 300-step Stage-2 run, a small evaluation, collected results and a returned checkpoint, with every number where the runbook says it goes?
pr: https://github.com/leo1oel/small-vlm/pull/40
# Linear issue (e.g. SMA-12) where the captain discusses and approves; `new --from-linear`, `new --create-linear` or `link` fills it.
linear: SMA-47
# Becomes exp/sma-12-YYYY-MM-DD-slug when linked, so Linear's GitHub integration links the PR.
branch: exp/sma-47-2026-10-14-seed-onboarding-smoke
# Full SHA the jobs run, recorded at approval. Later commits may only touch experiments/.
commit: 1453f6177b06bf697fd069a79de1601b376ca907
config: exp-native-qwen3-siglip2-naflex-arm-e-attn-copy-continued-distill-caption-full
launcher: devtools/train_precision_control.slurm control fp32 full, stopped at step 300 by VLM_SEGMENT_STEPS=300
# The cluster profile the jobs run on (docs/clusters/<name>.md); required once launched.
cluster: merlin
# Absolute path on the runner's cluster, normally $VLM_RUNS_ROOT/<id>.
output_root: /mnt/bn/tiktok-mm-5/aiic/users/liushuai/small-vlm-seed/runs/2026-10-14-seed-onboarding-smoke-a02
gpu_budget: 1 train job x 4 GPUs x under 45 min, 1 eval job x 1 GPU x under 90 min, 1 judge job without GPU; about 4 GPU-hours with the pre-launch smoke
# The Slurm jobs (or, off Slurm, launch ids) whose completion finishes the run; move superseded jobs to the Log.
jobs:
  - {id: "4d8253a5de242374", arm: control, kind: train}
  - {id: "31093cc740454dc4", arm: control-precheck, kind: eval}
  - {id: "2a70c8501562f0c7", arm: control-precheck, kind: judge}
  - {id: "7eb74ba219ce98a1", arm: control, kind: eval}
  - {id: "0658c08bea86c6ee", arm: control, kind: judge}
#  - {id: 123456, arm: baseline, kind: train}
result: "Training/eval/return pass; native automatic lifecycle not reproduced (manual bookkeeping); last50 loss 2.747587, CAPEval C23.9505/P7.0275 on100 images; EOS reference-label caveat."
# Checkpoints the runner uploads to Azure for later analysis (devtools/checkpoint_return.py): always the final one of every run, plus these steps; optimizer: true adds optimizer and resume state.
return_checkpoints: {steps: [], optimizer: false}
# W&B (project small-vlm, group = id; runs are named <id>/<arm>): `experiments.py wandb <id>` and `sync` fill runs with each arm's run URL; report is an optional W&B report URL.
wandb:
  runs:
    control: https://wandb.ai/leonardo666-tsinghua-university/small-vlm/runs/2fd02e47bacecb90
    control-smoke: https://wandb.ai/leonardo666-tsinghua-university/small-vlm/runs/eeec74c3f199aeba
  report:
---

# [P0-X] Smoke 1: the whole runbook loop on the seed cluster, from setup to a returned 300-step checkpoint

Smoke 1 of 6 for runner `seed`, and the first one it runs: it sets up the cluster once for the others.
The series checks, one thing per experiment, that the external cluster can run the campaign (SMA-10 to SMA-46) before any campaign GPU time is spent there.
Follow [docs/onboarding-external-agent.md](../../docs/onboarding-external-agent.md) for every step; this spec only says what this experiment runs and what counts as passing.

## Question and hypothesis

Every step of the runbook has been walked on Tillicum, but no external runner has yet taken an experiment PR from its approval to returned results, so the GitHub-only loop (approval label, `sync --no-linear` recording `commit:`, labels, collected results, the checkpoint upload, the Results write-up and firstmate's mirror to Linear) is untested end to end.
This smoke runs the loop with the cheapest real workload: the first 300 optimizer steps of the fp32 control arm, a 100-image evaluation and one judge pass.
It also records the cluster facts the campaign is planned around, which are SMA-19's step 1 (hardware facts); SMA-19 cites this table rather than measuring it again.

## Design

| Arm     | What runs                                                                                                                      | Command                                                                          |
| ------- | ------------------------------------------------------------------------------------------------------------------------------ | -------------------------------------------------------------------------------- |
| control | fp32 control arm on 4 GPUs of one node, full 22,667-step schedule horizon, stopped after 300 optimizer steps with a checkpoint | `VLM_SEGMENT_STEPS=300 devtools/train_precision_control.slurm control fp32 full` |

Everything else is the launcher's default: seed 42, 8,000 tokens x GA 2 x 4 ranks per step, default throughput levers, encoder-recap-clean-v1 streamed from Azure with 8 MB cache lines or read from a local copy, whichever step 9 of the runbook chose.
300 steps is the length of Tillicum's matched-run validation (docs/training-throughput.md), so the loss and the step-300 evaluation have Tillicum references at the same step.

### Cluster facts (record each in `docs/clusters/<cluster>.md` and in the Results)

| Fact                               | Campaign assumes                                         | How to record it                                                               |
| ---------------------------------- | -------------------------------------------------------- | ------------------------------------------------------------------------------ |
| GPU model and memory               | H100/H200 class, at least 80 GB                          | `nvidia-smi --query-gpu=name,memory.total --format=csv` in a job on a GPU node |
| GPUs per node, intra-node link     | 8 per node with NVLink                                   | `nvidia-smi topo -m` in the same job                                           |
| Interconnect between nodes         | InfiniBand or RoCE                                       | `ibstat` or `ibv_devinfo` on a compute node (bandwidth is Smoke 7's)           |
| Wall limit per job, QoS limits     | at least 24 h, with resubmission                         | `scontrol show partition`, `sacctmgr show qos`                                 |
| Egress to Azure blob, Azure OpenAI | blob at least 0.5 Gbit/s per 4-GPU node; judge reachable | runbook step 8 (`devtools/check_egress.slurm` on the eval and train shapes)    |
| Scratch                            | at least 1 TB                                            | `df -h $VLM_SCRATCH`                                                           |
| Software stack                     | torch 2.14.1+cu130 from `uv.lock`, driver R580 or newer  | the `gpu-check` lines of runbook step 8                                        |

A fact that contradicts the assumption does not stop this smoke, but say so first in the PR comment, because it changes the campaign's slice shapes and budgets.

## Run

Environment: the cluster profile runner `seed` writes in runbook step 5; venv from `uv.lock`.
Your cluster profile (`devtools/clusters/<cluster>.sh`, `docs/clusters/<cluster>.md`) is allowed to be committed after this PR was approved: it describes the cluster, not the experiment, so the freeze check is `git diff --name-only $COMMIT HEAD -- . ':!experiments' ':!devtools/clusters/<cluster>.sh' ':!docs/clusters/<cluster>.md'`, and the launch checkout takes the profile from the branch head: after `git worktree add ../launch-$ID "$COMMIT"` in runbook step 11, run `git -C ../launch-$ID checkout "$(git rev-parse HEAD)" -- devtools/clusters/$VLM_CLUSTER.sh docs/clusters/$VLM_CLUSTER.md` from the experiment checkout.
The approval for this PR was given before you set up, so it covers this.

Before launch (runbook step 10), the four-step smoke of the same launcher, exactly as the runbook gives it, with `ID=2026-10-14-seed-onboarding-smoke`.

After approval, from the launch checkout (runbook step 11):

```bash
ID=2026-10-14-seed-onboarding-smoke; ROOT=$VLM_RUNS_ROOT/$ID-a02; export VLM_LOG_DIR=$ROOT/logs VLM_EXPERIMENT=$ID
TRAIN=$(PRECISION_CONTROL_ROOT=$ROOT VLM_ARM=control VLM_SEGMENT_STEPS=300 \
  devtools/submit.sh train --parsable --time=00:45:00 devtools/train_precision_control.slurm control fp32 full)
EVAL=$(LIMIT=100 devtools/submit.sh eval --parsable --time=01:30:00 --dependency=afterok:$TRAIN \
  devtools/eval_precision_control.slurm "$ROOT/control/fp32/full/checkpoint-300" "$ROOT/eval/control")
JUDGE=$(LIMIT=100 CAPTIONS=$ROOT/eval/control/capeval-captions.json MODEL_NAME=$ID-control OUTPUT_DIR=$ROOT/eval/control/judge \
  devtools/submit.sh api --parsable --time=00:45:00 --dependency=afterok:$EVAL devtools/eval_capeval_judge.slurm)
echo "  - {id: $TRAIN, arm: control, kind: train}"; echo "  - {id: $EVAL, arm: control, kind: eval}"; echo "  - {id: $JUDGE, arm: control, kind: judge}"
```

Then the results (runbook step 12), from the experiment checkout:

The judge command explicitly carries `LIMIT=100`, matching this experiment's prescribed 100-image evaluation. The preceding evaluation's command-local environment does not carry over; omitting the judge limit would make its unchanged completeness guard expect 300 images. The frozen native full100 wrapper already sets this value.

```bash
uv run --no-sync python devtools/experiments.py collect $ID control $ROOT/eval/control
uv run --no-sync python devtools/experiments.py collect $ID control $ROOT/control/fp32/full --into train
export ID ROOT
REPO=$PWD bash -c 'source devtools/cluster_env.sh && vlm_load_secrets AZURE_SAS_TOKEN &&
  uv run --no-sync python devtools/checkpoint_return.py upload $ID control $ROOT/control/fp32/full'
```

`checkpoint_return.py upload` sends `checkpoint-300`, the run's final checkpoint, without optimizer state.

Setup checks and the required pre-launch smoke (job ids and evidence):

- Native GPU compatibility setup: Merlin `747b1c2517dfb2fe` completed at 2026-10-15 05:28:27 UTC with exit 0 and native status 4 / finished. One NVIDIA H100 80GB HBM3 (81,559 MiB), approved core `54d535b`, profile/setup `5d137c3`. The locked `torch 2.14.1+cu130` runtime passed fp32/bf16 matmul and a FlashAttention kernel. The host kernel driver remains **535.161.08**; the loaded forward-compatibility library is `libcuda.so.580.178.04`. This verifies the isolated runtime on that H100, not an R580 host, multi-GPU training or a numerical anchor. Evidence: [completion](setup/evidence/gpu-smoke-a01/completion.json), [compute](setup/evidence/gpu-smoke-a01/compute.json), [hardware](setup/evidence/gpu-smoke-a01/hardware.json), [native terminal state](setup/evidence/gpu-smoke-a01/platform-latest.json). Submitted command: `mlx job submitv2 --path /mnt/bn/tiktok-mm-5/aiic/users/liushuai/small-vlm-launch-gpu-a01/experiments/2026-10-14-seed-onboarding-smoke/setup/merlin-gpu-smoke.yaml`.
- Native egress setup: Merlin `97a4a8855b841ba6` completed at 2026-10-15 05:29:28 UTC with exit 0 and native status 4 / finished. The original egress check reported Azure Blob, Azure OpenAI and W&B reachable. Four parallel 64-MiB HTTP ranges of the canonical ARM-E blob returned 268,435,456 bytes in 2.490512821 seconds, **0.862265647 Gbit/s** aggregate. This bounded one-host measurement exceeds the runbook's 0.5-Gbit/s reference, but is not sustained four-GPU-node throughput, a training-loader result or full-blob integrity verification. Evidence: [reachability](setup/evidence/egress-a01/reachability.json), [bandwidth and scope](setup/evidence/egress-a01/bandwidth.json), [completion](setup/evidence/egress-a01/completion.json), [native terminal state](setup/evidence/egress-a01/platform-latest.json).
- Inputs: the pinned Qwen3-0.6B and SigLIP2 snapshots finished downloading at 04:59:59 UTC ([HF receipt](setup/evidence/hf-fetch-receipt.json)); the sanitized ARM-E / COCO-1000 / ReCap-256 fetch receipt reports passed at 05:16:00 UTC ([asset receipt](setup/evidence/assets-fetch-receipt.json)). These are setup inputs, not training or evaluation results. The complete training corpus was subsequently verified on NAS at 07:52:10 UTC: 705 shards, 2,116 files, 575,135,408,302 bytes; see the acquisition and staging evidence below.
- Training-storage choice (operator, 2026-10-15): acquire the complete canonical Azure publication into persistent NAS `$VLM_SCRATCH/datasets/encoder-recap-clean-v1`, then copy and verify it on each training worker at `/tmp/small-vlm-seed-data/encoder-recap-clean-v1`. Set `VLM_RECAP_WDS` to that absolute local path before invoking the unchanged launcher. Preserve all 705 tar shards, their indexes and manifests, the pinned pipeline-state SHA256 `ba2c1ae6703e8a379366546592e9de9acfef56c2e62c0c0e05df833fb7bc31f3`, sample order and scientific parameters. NAS acquisition and the a01 worker copy completed with all original checks intact. Every later worker must still provide its own per-file copy/hash receipt before training. This is NAS persistence with worker-local reads; no HDFS copy or automatic NAS/HDFS synchronization is involved.
- Optional streaming measurement: Merlin `a081de37db1fb952`, submitted 2026-10-15 05:42:10 UTC with one rank, eight CPUs, 64 GiB and no GPU, failed at the `WORLD_SIZE` guard before a valid throughput measurement and was not retried. Submitted manifest SHA256: `846426282e638e4da4a73d6f2a6563bc3df5ee5d7420edfb9f13fd9e23b79c24`, approved core `54d535b` plus setup `9cbd50b`. The local-data route does not wait for this streaming benchmark or add a replacement benchmark.
- Full dataset acquisition started at 2026-10-15 06:13:57 UTC: 16 distinct shards at a time through the unchanged current-main downloader's verification functions. The target remains the NAS dataset root above; completed download and worker-local copy receipts are still required. This start is not a completed 575-GB copy.
- Native Smoke 1 allocation submitted at 2026-10-15 06:18 UTC: Merlin `69753752c1ccc42e`, attempt `smoke1-local-allocation-a01`, one worker with four H100s, 32 CPUs and 512000 MiB RAM. `status: running` records the submitted native lifecycle; the allocation is queued and training has not started. Immutable launch checkout `/mnt/bn/tiktok-mm-5/aiic/users/liushuai/small-vlm-launch-smoke1-local-allocation-a01` has HEAD `15e974597029204e79750ce188fedec248f78b26`; recorded approval is `c668a0fd8e333994df15408f0cf0d13692658f46`, with approved scientific core `54d535b` unchanged. Submission receipt: `$VLM_SCRATCH/setup/smoke1-local-allocation-a01/submission.json`. The allocation waits for complete data receipts, performs local staging and the four-step precheck, then requires the four-image evaluation/judge evidence and a hash-bound continuation before the 300-step child. Neither pre-launch validation nor full Smoke 1 has passed.
- Known-fault exclusion: the allocation guard refuses hosts/IPs `n124-174-050` / `10.124.174.50` and `n124-173-212` / `10.124.173.212`, or assigned GPU UUIDs `GPU-f20547d1-ef13-fcbb-6672-d8c0b52c3818` and `GPU-6ed5f78c-48c5-22ee-f058-5a66bc1ba898`. The operator's 2026-10-15 inspection notice `0c46c452672f64c4` reports Xid 109 and a seven-day maintenance warning. This is a worker startup refusal, not a claimed scheduler placement reservation or evidence of repair.

- Verified storage and first training failure (observed 2026-10-15 14:25 UTC): the NAS download finished at **07:52:10 UTC**, with **705 shards / 2,116 files / 575,135,408,302 bytes** verified. Completion receipt SHA256 `309c5c3ec3313b03d1f2213f8b0d59d6d575cd63ef27d0bbdb4c1ae2224ca694`. The a01 worker copied and verified the full corpus on local disk in **3,769.3 seconds (152.6 MB/s)**, with 1,223,742,115,840 bytes free afterwards. This is measured copy time, not a separate benchmark. [Data/failure evidence](setup/evidence/train-precheck-local-a01/failure-and-data.json).
- Smoke 1 allocation `69753752c1ccc42e` then failed at **09:03:32 UTC**, exit 1; [native state](setup/evidence/train-precheck-local-a01/platform-latest.json) is failed. Original command `bash "$REPO/devtools/train_precision_control.slurm" control fp32 smoke` reached the first model forward, where rank 2 raised `ImportError: .../worker/triton-cache/.../cuda_utils.cpython-313-x86_64-linux-gnu.so: cannot read file data: No such file or directory`. Only checkpoint-0 exists; checkpoint-4, four-image evaluation/judge and the full 300-step run are absent. The observed failure is loading a compiled library from NAS; a transient visibility or shared-cache race is plausible but not established. Preserve a01 output. The necessary a02 change moves compilation/temp directories to job-specific worker-local storage; it does not change the approved core, dataset, ranks, seeds, token budget or gates. No repeat of the passed optional compatibility/egress checks is planned.

- Native retry a02 submitted at **2026-10-15 14:41:32 UTC**: **`4d8253a5de242374`**, one worker / four H100s / 32 CPUs / 512000 MiB. [Submission](setup/evidence/smoke1-local-allocation-a02/submission.json). Frozen launch HEAD `1bc1637e464ea0a835fafa54a9d5ed2c86790cf8`, recorded reviewed head `1453f6177b06bf697fd069a79de1601b376ca907`, scientific core `54d535b` unchanged. The exact YAML SHA256 is `c19965e3a1427ca5c84f0c9e1ca43d43d570913bb3c9a7b58b8fda757f4f9e8f`. Precheck/eval output is `$VLM_RUNS_ROOT/2026-10-14-seed-onboarding-smoke-smoke-a02`; full output is the `output_root` above. No previous receipts/checkpoints were overwritten. This is submission only; actual steps and gates remain to be observed.

- Formal a02 evaluation `7eb74ba219ce98a1` passed at **2026-10-15 17:27:28 UTC**, exit 0, with **100 finite COCO rows and 100 complete captions**, using the original **1024-token / MATH SDPA** protocol and checkpoint-300. [Completion](setup/evidence/full-eval-a02/completion.json), [result and output hashes](setup/evidence/full-eval-a02/result.json). The original CPU judge was submitted as **`0658c08bea86c6ee`** at **17:28:48 UTC**, from the same frozen `f369599560589a6045992e237389f693df5365d2`; [submission](setup/evidence/full-judge-a02/submission.json), [native snapshot at 17:30:57 UTC: queued](setup/evidence/full-judge-a02/platform-20261015T173057Z.json). Judge completion, evaluation collection and overall Smoke 1 acceptance remain pending; `status: running` records that native lifecycle.

## Expected outputs

- Checkpoints: `<output_root>/control/fp32/full/checkpoint-0` (milestone) and `checkpoint-300`.
- Logs: `<output_root>/logs/%x-%j.out`.
- Evaluation outputs: `<output_root>/eval/control/` (`coco1000.json` on the first 100 COCO-1000 pairs, `capeval-captions.json` on the first 100 CAPEval images, `judge/`), collected into `results/control/`, with the training provenance in `results/control/train/`.
- Returned checkpoint: Azure `data/yiming/small-vlm/runs/seed/2026-10-14-seed-onboarding-smoke/control/checkpoint-300/`, recorded in `results/control/checkpoints.json`.
- The cluster profile and its page with every fact above.

## Evaluation plan

The smoke passes when every one of these holds, and the Results say which did not:

1. The runbook steps ran as written, or each deviation is in the Log with the command that worked instead.
1. `sync --no-linear` recorded the approved head as `commit:`, and the labels moved `exp:approved` to `exp:running` to `exp:results` with a marked PR comment at each move.
1. Training reached step 300 with every logged loss finite, a step-1 loss of 12.16 +- 0.05 (12.155 on every Tillicum run) and a mean loss over steps 251-300 within 2% of Tillicum's 2.747 (default-levers run, W&B `o1hig7v6`; the three baselines give 2.747-2.748); Smoke 2 is the strict numerics test, so a larger gap is flagged there, not failed here.
1. The evaluation and judge completed on 100 images; their numbers sit beside Tillicum's three step-300 runs on the same 100 images and protocol (1024-token captions, MATH SDPA): COCO-1000 caption-token NLL on the first 100 pairs 5.395-5.402 (correct image) and 5.842-5.854 (blank image), CAPEval C 24.0-28.2 and P 5.5-6.1. A COCO NLL more than 0.05 away or a CAPEval C outside 17-35 is flagged for Smoke 2.
1. `collect` stored the outputs under `results/control/` within the caps, `checkpoint_return.py upload` verified every blob's sha256, and `experiments.py check` passes on the branch.
1. The W&B run `2026-10-14-seed-onboarding-smoke/control` is in project small-vlm with tags `runner:seed` and `cluster:<cluster>` (uploaded with `experiments.py wandb $ID` if the nodes are offline).

## Results

**Training, the prescribed 100-image evaluation/judge, collection, checkpoint return and online W&B are complete.** The quantitative checks pass. The automatic lifecycle-bookkeeping criterion was not reproduced on Merlin: approval-head and native status transitions were recorded manually, with successful original sync audits. This is a completed result with a documented workflow deviation, not a claim that all six literal criteria or the campaign's strict numerical/hardware validation passed.

| Evaluation-plan item | Pass/fail and evidence |
| --- | --- |
| Runbook steps or documented deviations | **Pass with documented deviations.** The original training/evaluation/judge commands ran through the native wrappers; NAS persistence and verified worker-local reads follow the operator's chosen route. a01's NAS Triton load failed; a02 moved compilation/temp to local disk and completed the original four-step/four-image gates followed by full 300-step run. Commands, identities and deviations are in Run/Log and the cluster page. |
| Approval-head sync and label lifecycle | **Fail for the literal automatic-bookkeeping criterion; native workflow documented.** The live original `sync --no-linear --no-wandb` audit exited 0 with `no status changes`; the retry's reviewed `commit:` and native lifecycle were recorded manually. The approved scientific core stayed unchanged. The operator explicitly requires retaining `exp:approved`, so it is preserved while `exp:running` changes to `exp:results`; marked PR comments document the native transitions. This is a workflow limitation, not a numerical training failure. |
| 300-step training and loss checks | **Pass.** All 300 losses finite; step 1 **12.1555767059** is within 12.16 ± 0.05. Mean steps 251–300 **2.7475867987** differs from 2.747 by **+0.0213614%**, within 2%. Marker and trainer state confirm step 300 / world size 4. [Completion](setup/evidence/smoke1-train-local-a02/completion.json), [summary](setup/evidence/smoke1-train-local-a02/training-summary.json). |
| 100-image evaluation and judge | **Pass, with the reference-label caveat below.** Original eval produced 100 finite COCO rows and 100 captions, 1024-token MATH SDPA; original single judge pass completed **100 images / 5,169 items**, actual model `gpt-5.4-2026-03-05`. **C=23.9505, P=7.0275**. C is within 17–35; matched total-NLL differences are below 0.05. [Eval completion](setup/evidence/full-eval-a02/completion.json), [judge completion](setup/evidence/full-judge-a02/completion.json), [metrics](results/control/judge/metrics.json). |
| Collection, checkpoint return and branch check | **Pass.** Original eval collection stores 16 files plus its manifest; training provenance stores 8 files plus its manifest. Returned checkpoint-300 records **10 files / 3,108,471,088 bytes**, without optimizer, verified by original per-file size/SHA256 readback or a previously readback-verified identical blob. Final branch `experiments.py check` and allowed-source diff pass. [Eval manifest](results/control/collected.json), [train manifest](results/control/train/collected.json), [return record](results/control/checkpoints.json), [collect completion](setup/evidence/smoke1-eval-collect-a02/completion.json). |
| W&B project/name/tags | **Pass.** Actual online control run is finished in `small-vlm`, named `2026-10-14-seed-onboarding-smoke/control`, grouped by the ID, tagged `runner:seed` and `cluster:merlin`. Original `wandb --no-upload` refreshed its link; no offline upload was needed. [Run](https://wandb.ai/leonardo666-tsinghua-university/small-vlm/runs/2fd02e47bacecb90), [verification](setup/evidence/smoke1-train-local-a02/wandb-online.json). |

| Cluster fact | Observed result and campaign limitation |
| --- | --- |
| Scheduler and shape | Merlin/Arnold, with one worker / 4 H100 GPUs / 32 CPUs / 512000 MiB for a02 training. Actual native IDs are mapped only for original provenance filenames; no Slurm allocation is claimed. |
| GPU model and memory | NVIDIA H100 80GB HBM3; setup query reports 81,559 MiB. The completed four-rank training establishes this workload on the actual allocated shape. |
| GPUs per node and intra-node link | Four assigned GPUs were used successfully. The retained topology evidence is from a one-GPU check and does not establish the assumed eight-GPU/NVLink topology. Whole-node topology remains unverified in this evidence set. |
| Inter-node network | Nine `mlx5` devices were exposed in the setup check. Link type, active bandwidth and current-stack multi-node behavior are not established by this single-node smoke. |
| Wall time and QoS | Native platform wall/QoS support for at least 24 hours has not been confirmed. Wrapper deadlines are local execution bounds, not a queue reservation or a guaranteed platform wall limit. |
| Azure / judge egress | The setup check found Azure Blob, Azure OpenAI and W&B reachable. Four 64-MiB ranges returned 268,435,456 bytes in 2.4905 seconds: 0.8623 Gbit/s aggregate. This exceeds 0.5 Gbit/s for that bounded one-host sample; sustained bandwidth on the four-GPU shape is unmeasured. The completed four-image and 100-image judges supply actual API execution results. |
| Scratch and data | Complete corpus: 705 shards / 2,116 files / 575,135,408,302 bytes. a02 copied and verified it on worker-local overlay storage in 4,305.1 seconds (about 133.6 MB/s), with 1,410,475,716,608 bytes free before and 863,346,761,728 bytes free after the initial verified copy. Full300 reused that same-worker copy in 9.35 seconds; its later reuse receipt measured 862,489,604,096 bytes free. This establishes sufficient space for this run, not a guaranteed personal NAS quota or 1 TB of free local scratch after staging. |
| Software and driver | Python 3.13.16, torch 2.14.1+cu130, CUDA 13.0, FlashAttention 2.8.3 and DeepSpeed 0.19.7. The kernel driver is **535.161.08**, below the runbook's R580 assumption. The isolated CUDA forward-compatibility library is `libcuda.so.580.178.04`; the host driver was not upgraded. Actual fp32/bf16 matmul, FlashAttention and subsequently four-rank training passed. This is observed compatibility for this workload, not universal compatibility or strict numerical parity. |

Hardware and runtime evidence: [hardware](setup/evidence/gpu-smoke-a01/hardware.json), [compute](setup/evidence/gpu-smoke-a01/compute.json), [egress](setup/evidence/egress-a01/bandwidth.json), [a02 local data receipt](setup/evidence/smoke1-train-local-a02/data-stage.json).


The scientific settings remained control/fp32, seed 42, 4 ranks × 8,000 tokens × GA2, default throughput levers, a 22,667-step schedule horizon and a 300-update stop. The full 300-step run wrapper ran 16:43:51–16:49:42 UTC. The a02 allocation, including first local staging and waiting for external precheck evaluation/judge, ran 14:48:48–16:49:42 UTC: approximately **8.06 GPU-hours from requested shape × wrapper elapsed time**, before separate evaluations or other attempts. This is not billing and does not establish the initial approximately 4-GPU-hour estimate was met.

| Measurement | Seed / Merlin | Tillicum step300 reference | Comparison |
| --- | ---: | ---: | --- |
| Step1 loss | 12.1555767059 | 12.155; criterion 12.16±0.05 | Pass |
| Mean loss steps 251–300 | 2.7475867987 | 2.747–2.748 | +0.0213614% vs 2.747 |
| First 100 correct-image NLL, **including EOS** | 5.412602674 | 5.395–5.402; audited default 5.394941673 | +0.017661001 vs audited default |
| First 100 shuffled-image NLL, **including EOS** | 5.376377168 | Audited default 5.375194027 | +0.001183141 |
| First 100 blank-image NLL, **including EOS** | 5.859727167 | 5.842–5.854; audited default 5.853586066 | +0.006141101 vs audited default |
| Correct-image caption-only NLL, **excluding EOS** | 4.724852273 | Not reconstructable from the bundled reference | Reported separately |
| Shuffled-image caption-only NLL, **excluding EOS** | 4.694417935 | Not reconstructable from the bundled reference | Reported separately |
| Blank-image caption-only NLL, **excluding EOS** | 5.257069813 | Not reconstructable from the bundled reference | Reported separately |
| CAPEval C | 23.9505 | 24.0–28.2 | Within original flag range 17–35 |
| CAPEval P | 7.0275 | 5.5–6.1 | Above reference range; no P failure threshold specified |
| Judged images / checklist items | 100 / 5169 | 100 / 5169 | Complete; yes 87 / no 1151 / not mentioned 3931 |

The [metric audit](setup/evidence/full-eval-a02/metric-comparison.json) found that the plan's approximately 5.395/5.854 anchors reproduce **total token-weighted NLL including EOS**, despite its caption-token label. The audited default-levers reference and current scores match ordered first 100 keys, donor keys and target-token counts, with the same current manifest. Only that bundled reference was audited; the three-run ranges above are the spec's reported ranges. The reference has no EOS loss components, so a caption-only baseline cannot be reconstructed. Both current metrics are reported separately; no threshold, image subset or scorer was changed, and no repeat evaluation was added. The original comparable-NLL 0.05 and C 17–35 flag rules produce no flag. The captain should resolve the reference naming before broader interpretation; this is not a new completion or launch gate.

Full 100-image eval passed at **17:27:28 UTC**; the final judge passed at **17:41:44 UTC**, exit0, native job `0658c08bea86c6ee`, confirmed finished. Original eval collection passed at **17:44:09 UTC**; manifest SHA256 `6ce23c2ed4f9b3ca4242b0e3098b0877832ddd34d4e9cb3ec596b4fb06b06645`. All copied original bytes were checked against that manifest, including decompression before SHA256 checks for stored gzip files; [copy inventory](setup/evidence/smoke1-eval-collect-a02/copy-inventory.json).

The final checkpoint is returned to Azure `data/yiming/small-vlm/runs/seed/2026-10-14-seed-onboarding-smoke/control/checkpoint-300/`; record SHA256 `700ecea820c3e0763b1f6b63e15c6955c0714d262fc2ef5bc9ec34b248a57891`. Keep a01/a02 run directories and optimizer/checkpoint outputs until captain receipt acknowledgement. Training read local data. The launcher-created streaming-cache directories for the completed a01/a02 allocations were inspected and removed; run directories and checkpoints remain. The completed four-step/four-image technical results remain distinct from the checkpoint-300 measurements. Smoke 2 is still the strict numerical-parity test, and multi-node/wall-policy validation remains separate.

## Log

- 2026-10-15 17:44:09 UTC: final100 judge `0658c08bea86c6ee` passed at17:41:44, native finished,100images/5169items,C23.9505/P7.0275; completion SHA256 `27b131554f6067991cc2cecf5ea7e3f9ba8558c164e78ae852d818520d0be07f`. Original command `uv run --no-sync python devtools/experiments.py collect 2026-10-14-seed-onboarding-smoke control /mnt/bn/tiktok-mm-5/aiic/users/liushuai/small-vlm-seed/runs/2026-10-14-seed-onboarding-smoke-a02/eval/control` passed in the separate writable results checkout. Archived hash-verified outputs; no training collection, checkpoint upload or W&B call was repeated. Results separate quantitative passes from the literal automatic-bookkeeping deviation and the EOS reference-label caveat. No extra evaluation or benchmark was run.

- 2026-10-15 17:30:57 UTC: archived exact public full-eval completion/result/artifact receipts and the actual full-judge submission, with a single allowlisted native status read. Full100 eval `7eb74ba219ce98a1` passed at **17:27:28 UTC**, exit 0: **100 COCO pairs / 100 captions**, checkpoint-300, **1024-token / MATH SDPA**. [Completion](setup/evidence/full-eval-a02/completion.json) SHA256 `c90f355689edf4bfc081c637145cb8f6d27a976d83650be43a09318340492745`; [result](setup/evidence/full-eval-a02/result.json) SHA256 `e5d07ef2c0d7cacdb1634234576bd9ec55c954c0a990cfddfe7718bfef8695a6`; [copy and hash inventory](setup/evidence/full-eval-a02/receipt-copy-20261015T173057Z.json). Full judge **`0658c08bea86c6ee`** was submitted at **17:28:48 UTC** from frozen `f369599560589a6045992e237389f693df5365d2`, manifest SHA256 `5440ee165f0dffe0520f8f2d135404376c639929c33302678e56cec15d1ad46d`; [submission](setup/evidence/full-judge-a02/submission.json). The [17:30:57 native snapshot](setup/evidence/full-judge-a02/platform-20261015T173057Z.json) is status 3 / queued. This confirms evaluation execution and completeness, not the still-pending judge or complete Smoke 1 acceptance. The metric-label distinction below remains explicit. Evaluation collection waits for the judge; training collection, checkpoint return and W&B verification were not repeated.

- 2026-10-15 17:13 UTC: the original scorer has completed all 100 pairs while caption generation continues (29/100 at 17:12:41 UTC; no full-eval completion yet). A [preliminary metric audit](setup/evidence/full-eval-a02/metric-comparison.json) found a naming inconsistency in the evaluation-plan reference: the bundled Tillicum default-levers file's first 100 rows reproduce **5.394942 correct / 5.853586 blank** using total token NLL **including EOS**. Current values on identical ordered keys, donor keys, token counts and manifest are **5.412603 / 5.859727** using that same metric. Current caption-only NLL (excluding EOS) is **4.724852 / 5.257070**; the bundled reference lacks EOS components, so its caption-only values cannot be reconstructed. Both metrics will be reported separately; no threshold, scientific protocol or acceptance decision is changed by this audit. Only the bundled default-levers reference was checked. The captain should confirm the intended reference metric label before interpreting the final comparison.

- 2026-10-15 17:02 UTC: original training `collect` and `checkpoint_return.py upload` completed with exit 0 in the writable results checkout. [Collected training provenance](results/control/train/collected.json) records eight files; [returned checkpoint record](results/control/checkpoints.json) records **10 files / 3,108,471,088 bytes**, only the complete checkpoint-300, without optimizer state. Original per-file size/SHA256 readback succeeded (or confirmed a previously readback-verified identical blob); [upload completion](setup/evidence/smoke1-train-local-a02/checkpoint-return.json), record SHA256 `700ecea820c3e0763b1f6b63e15c6955c0714d262fc2ef5bc9ec34b248a57891`. Original `experiments.py wandb 2026-10-14-seed-onboarding-smoke --no-upload` refreshed the links above. The actual online control run is `finished`, with the expected experiment group, name and `runner:seed` / `cluster:merlin` tags ([API verification](setup/evidence/smoke1-train-local-a02/wandb-online.json)); no offline upload was needed. Full100 evaluation `7eb74ba219ce98a1` is running; its judge and evaluation collection remain pending. Preserve both run directories until the captain confirms checkpoint receipt.

- 2026-10-15 16:51:27 UTC: submitted the prescribed one-GPU 100-image evaluation as `7eb74ba219ce98a1`, from frozen `f369599560589a6045992e237389f693df5365d2`, after the actual 300-step child passed at **16:49:42 UTC**, exit 0. [Full training completion](setup/evidence/smoke1-train-local-a02/completion.json) SHA256 `09659e58e16bf42f60bb1fbc41a8a78eaa0ba2a0ba16afbc25175794205d8a7e`; [training result](setup/evidence/smoke1-train-local-a02/training-result.json), [summary](setup/evidence/smoke1-train-local-a02/training-summary.json), [eval submission](setup/evidence/full-eval-a02/submission.json). Checkpoint-300 is complete. All 300 losses are finite; step 1 is **12.1555767059**, mean steps 251–300 is **2.7475867987**, **+0.0213614%** from the 2.747 reference and within the specified 2% band. These training criteria pass; strict Smoke 2 parity and Smoke 1's final evaluation/return/collection criteria remain pending. The parent allocation also completed successfully. The independent Smoke 2 precheck and Smoke 4 resume check are tracked only on their own PRs.

- 2026-10-15 16:43:51 UTC: the existing four-H100 allocation `4d8253a5de242374` accepted the hash-bound continuation and started its original 300-step child from immutable `1bc1637...`. The required four-image judge `2a70c8501562f0c7` passed at 16:41:42 UTC, exit 0, with four images and 158 complete checklist items; [completion](setup/evidence/four-image-judge-a02/completion.json) SHA256 `ee5baaafabbb258b8faafff18881c6120997a7d66fd491a41b886d1270bf6e59`, [result](setup/evidence/four-image-judge-a02/result.json). Root validated the actual train/eval/judge/approval evidence before publishing [prelaunch gate](setup/evidence/smoke1-train-local-a02/prelaunch-gate.json) SHA256 `aa9492f3e00b6aab0612f653ada0db5195da29299749ada0b87e64bab57729b9` and [continuation](setup/evidence/smoke1-local-allocation-a02/continue.json) SHA256 `90dc1febbf2af098e6d32949da94169ee80e09cfcc016f1c47d1c7de5b4eb370`. [Acceptance](setup/evidence/smoke1-local-allocation-a02/accepted-continuation.json), [child start](setup/evidence/smoke1-train-local-a02/start.json), and [reused local dataset](setup/evidence/smoke1-train-local-a02/data-stage.json) are retained. This launches the prescribed 300 steps; completion, final evaluation, return and full Smoke 1 acceptance remain pending. No second allocation was submitted.

- 2026-10-15 16:30:16 UTC: submitted the original CPU four-image judge as `2a70c8501562f0c7`, from unchanged frozen HEAD `1bc1637e464ea0a835fafa54a9d5ed2c86790cf8`. The actual four-image evaluation `31093cc740454dc4` passed at 16:29:21 UTC with exit 0: four finite COCO rows and four complete greedy captions, MATH SDPA / 1024-token limit. [Eval completion](setup/evidence/four-image-eval-a02/completion.json), [validated result and hashes](setup/evidence/four-image-eval-a02/result.json), [judge submission](setup/evidence/four-image-judge-a02/submission.json). Eval completion SHA256 `7fd367515b143673ed95f040f9b8fe1beec4e2b96eda89164073020f65e79377`. This is checkpoint-4 technical validation; it is not a checkpoint-300 quality result. The parent allocation remains awaiting actual judge success and the hash-bound release; 300-step training has not started.

- 2026-10-15 16:13:51 UTC: original four-image evaluation submitted as `31093cc740454dc4` (one GPU), from immutable `1bc1637...`, after actual a02 four-step completion passed at 16:10:48 UTC. Precheck steps 1–4 losses are 12.1555767, 12.0426664, 12.2762432, 12.0312061 (all finite), with checkpoint-4. [Training completion](setup/evidence/train-precheck-local-a02/completion.json), [result](setup/evidence/train-precheck-local-a02/training-result.json), [actual eval submission](setup/evidence/four-image-eval-a02/submission.json). The eval/judge and 300-step continuation have not passed or been released. This precheck does not replace full Smoke 1 results.

- 2026-10-15 16:03 UTC: a02 completed and verified the full NAS-to-node-local copy: 2,116 files / 575,135,408,302 bytes, 4,305.1 seconds copying, 863,346,761,728 bytes free afterward. [Actual staging receipt](setup/evidence/train-precheck-local-a02/data-stage.json), SHA256 `f6052f4958e69895ff3107f1e99f1521b1d30af37e8877d0f63cf1006662caca`. This completes input staging only; no four-step completion or later release is claimed.

- 2026-10-15 15:13 UTC: The operator forwarded Merlin bot low-utilization warnings for `69753752c1ccc42e`. The notices report 0% GPU/SM activity over two hours, warning after two hours and termination after three hours (GPU <=30%, SM <=20%). This notice concerns the old a01. Its recorded failure remains the first-forward NAS Triton ImportError; the notice alone does not replace that observed cause with a watchdog kill. Current a02 is a different job (`4d8253a5de242374`), observed running at 15:11:50 UTC with no error lines and 157,437,597,726/575,135,408,302 bytes staged locally. It still needs the prescribed four-step/eval/judge/300-step sequence and is subject to the same utilization policy. [Deduplicated operator evidence](setup/evidence/operator-alerts-20261015.json).

- 2026-10-15 15:10 UTC: prepared the prescribed 100-image evaluation and judge as separate native jobs ([launch protocol](setup/full-eval.md)), gated by the actual successful a02 checkpoint-300 and hash-bound receipts. Static review preserves original launchers, 1024-token/MATH-SDPA settings and 1-GPU evaluation / CPU judge shapes. These files do not alter the running allocation or frozen four-image helpers; neither full evaluation nor judge has been submitted.

- 2026-10-15 14:41:32 UTC: submitted a02 `4d8253a5de242374` from immutable HEAD `1bc1637e464ea0a835fafa54a9d5ed2c86790cf8`. Replaced the failed a01 native ID in `jobs:`; a01 `69753752c1ccc42e` and checkpoint-0 remain preserved. Moved compilation/temp files to node-local per-job paths, kept all training shape and pass criteria unchanged, and prepared separate immutable eval/judge/full checkouts at the same HEAD. Eval/judge/full have not been released.

- 2026-10-15 14:39 UTC: prepared a02 with node-local compilation/temp paths and distinct precheck/full output roots. `sync --no-linear --no-wandb` reported no lifecycle change for this already-running native experiment; recorded the reviewed retry setup head `1453f6177b06bf697fd069a79de1601b376ca907` as `commit:` manually. The approval comment's scientific core `54d535b` is unchanged; the allowed-path diff is empty. The earlier a01 recorded head remains `c668a0fd8e333994df15408f0cf0d13692658f46`. Submission is recorded separately only after a native receipt exists.

- 2026-10-15 14:25 UTC: verified the complete NAS dataset and a01 local-stage receipts, then native terminal failure of Smoke 1. The four-step child failed loading a Triton CUDA helper from the NAS cache; only checkpoint-0 was produced. Preparing one new immutable a02 attempt with worker-local compilation/temp directories and distinct run paths. The a01 checkout, receipts and output remain preserved; no four-step or 300-step pass is claimed.

- 2026-10-15 06:33 UTC: actual download parallelism increased16→64; two subsequent windows measured140.4 and83.2MB/s of actual file growth (prior16-worker short window25.8MB/s). This demonstrates a material method effect but does not establish Azure maximum throughput. One bounded same-host128MiB diagnostic under ongoing load measured defaultSDK23.19MiB/s, larger32MiBchunks1.00MiB/s, NASread+SHA13.75MiB/s, NASwrite+SHA+fsync97.81MiB/s. These sequential loaded samples do not isolate causality; retained default chunking and64fileparallelism. Evidence: [download windows](setup/evidence/download-20261015/actual-download-windows.json), [bounded diagnostic](setup/evidence/download-20261015/same-host-small-diagnostic.json). No additional benchmark planned; actual acquisition continues.

- 2026-10-14: proposed by firstmate (svlm-seed-smoke) as Smoke 1 of the seed onboarding series.
- 2026-10-15: runner seed prepared independent local and submission-host clones and a draft Merlin cluster profile. Setup audit is in `docs/clusters/merlin.md`. No small-vlm jobs have been submitted: native scheduler mapping and the R580/locked-stack GPU gate remain unresolved; no experiment result or passing smoke is claimed.
- 2026-10-15 05:10 UTC: frozen Python/CUDA runtime archive verified by local tar comparison and NAS SHA256 readback. Prepared one native 1-H100 compatibility precheck and the gated original 4-GPU/four-update training precheck in `setup/`; core launchers and lock are unchanged. Compatibility libraries do not upgrade the R535 kernel driver. GPU submission/results follow separately.
- 2026-10-15 05:12 UTC: submitted GPU compatibility setup job `747b1c2517dfb2fe` from immutable checkout; manifest and runtime hashes are in the setup submission PR comment. No 4-GPU training has been submitted. Before choosing streaming, compute-node egress and measured bandwidth must be recorded; submission-host manifest access is insufficient.
- 2026-10-15 05:16 UTC: ARM-E Stage-1, COCO-1000 and ReCap-256 input fetch completed with sanitized receipt `$VLM_SCRATCH/setup/assets-fetch-receipt.json` reporting passed; pinned HF snapshots were ready at 04:59:59 UTC. The full training corpus remains undownloaded.
- 2026-10-15 05:28 UTC: GPU compatibility job `747b1c2517dfb2fe` completed at 05:28:27 UTC, exit 0, native status 4 / finished. The locked CUDA 13 runtime executed fp32/bf16 matmul and FlashAttention on one H100 using kernel driver 535.161.08 plus loaded compatibility library 580.178.04. This supersedes the earlier unresolved compatibility state for that tested runtime/device; the host was not upgraded to R580. Receipts are under `setup/evidence/gpu-smoke-a01/`.
- 2026-10-15 05:29 UTC: egress job `97a4a8855b841ba6` completed at 05:29:28 UTC, exit 0, native status 4 / finished. Azure Blob, Azure OpenAI and W&B were reachable; four 64-MiB ARM-E ranges measured 0.862265647 Gbit/s. Receipts are under `setup/evidence/egress-a01/`. The original one-rank CPU loader benchmark is the next setup gate; four-step train/eval/judge and the full 300-step Smoke 1 remain pending. No experiment pass is claimed.
- 2026-10-15 05:42 UTC: submitted original one-rank CPU loader measurement `a081de37db1fb952` at 05:42:10 UTC, with 0 GPUs / 8 CPUs / 64 GiB, approved core `54d535b` and setup `9cbd50b`. Manifest SHA256 `846426282e638e4da4a73d6f2a6563bc3df5ee5d7420edfb9f13fd9e23b79c24`. This is a submitted setup measurement, not a passing loader result or four-GPU training.
- 2026-10-15, subsequent operator direction: use the full training dataset on persistent NAS and copy it to worker-local storage before training; proceed without extra benchmarks. This supersedes the earlier streaming-choice/loader-benchmark prerequisite in the setup notes. Current-main `fetch_azure_assets.py` supplies the unchanged per-file verification; the approved training loader accepts the absolute local path and original manifest/index layout. Full acquisition and per-worker staging are pending completion, with no completion or training pass claimed. Update the experiment-local native wrappers and immutable launch checkout to this route before submitting the four-step train/eval/judge precheck; do not reuse the earlier streaming-only checkout as-is.
- 2026-10-15 06:13:57 UTC: started the complete Azure-to-NAS training-data acquisition with 16 distinct-shard workers and per-file verified receipts. The earlier optional CPU streaming-loader attempt failed at its `WORLD_SIZE` guard and was not retried. Two SCP attempts during setup-file delivery timed out; SSH-stdin delivery succeeded. No full-copy or throughput result is claimed.
- 2026-10-15 06:18 UTC: submitted native allocation `69753752c1ccc42e` / `smoke1-local-allocation-a01`, four H100s on one worker, from immutable launch HEAD `15e974597029204e79750ce188fedec248f78b26`, recorded approval `c668a0fd8e333994df15408f0cf0d13692658f46`. Set the spec's native lifecycle to `running`; at submission the job is queued, with no training steps yet. The launcher retains verified local-data and train/eval/judge continuation gates. Its startup guard excludes the two Xid-109 hosts and GPU UUIDs in inspection `0c46c452672f64c4`; unrelated projects' jobs were not changed.
