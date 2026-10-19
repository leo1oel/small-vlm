---
id: 2026-10-18-p1a-prior-retention-probe
title: "[P1a] Prior-retention probe: does caption CE erode the distilled prior in N-dist but not in X-dist's tower (fp32)?"
# proposed -> approved -> running -> results -> done, or abandoned (docs/experiment-workflow.md)
status: approved
owner: firstmate (svlm-sma55-prereq)
# The agent that launches it once approved. The runner:<name> label on the Linear issue wins over this field; empty means tillicum, the captain's own agent (docs/experiment-workflow.md#runners).
runner: seed
question: Under fp32 caption CE, does N-dist lose the ImageNet-distilled prior in its image rows while X-dist's tower keeps it, and if so at every layer or only at the last layers?
pr: https://github.com/leo1oel/small-vlm/pull/72
# Linear issue (e.g. SMA-12) where the captain discusses and approves; `new --from-linear`, `new --create-linear` or `link` fills it.
linear: SMA-55
# Becomes exp/sma-12-2026-10-18-p1a-prior-retention-probe when linked, so Linear's GitHub integration links the PR.
branch: exp/sma-55-2026-10-18-p1a-prior-retention-probe
# Full SHA the jobs run, recorded at approval. Later commits may only touch experiments/.
commit: aec74eead28ebb702aad60e6750a55fc8facfd64
config: none (analysis of existing checkpoints); the two step-0 models are built from exp-campaign-n-dist and exp-campaign-x-dist
launcher: devtools/submit.sh eval devtools/eval_tier_a.slurm <checkpoint> <eval dir> centroid (step 0 first via devtools/campaign_step0.slurm <n-dist|x-dist> --size 0.6b --seed 42)
# The cluster profile the jobs run on (docs/clusters/<name>.md); required once launched.
cluster: merlin
# Absolute path on the runner's cluster, normally $VLM_RUNS_ROOT/<id>.
output_root: /mnt/bn/tiktok-mm-5/aiic/users/liushuai/small-vlm-seed/runs/2026-10-18-p1a-prior-retention-probe
gpu_budget: 32 probe jobs x 1 GPU x about 0.15 h plus 2 step-0 builds x 1 GPU x about 0.3 h, about 6 GPU-h (one 1/7 H200 MIG slice took 7 minutes and 3.1 GB per checkpoint on Tillicum, model load and checkpoint hashing included)
# The Slurm jobs (or, off Slurm, launch ids) whose completion finishes the run; move superseded jobs to the Log.
jobs:
  - {"id": "0b60fe632d43c0af", "kind": "resident-batch", "backend": "merlin", "gpu_cap": 8, "shared_with": "SMA-23"}
#  - {id: 123456, arm: baseline, kind: train}
result: # one line, filled at the results stage
# The TL;DR `sync` keeps at the top of the Linear issue, in plain words a researcher reads in 15 seconds: numbers with their interval, no job ids or internal arm names (docs/experiment-workflow.md#the-tldr).
# question defaults to the question above; fill answer and meaning with the results; needs_decision names the decision the captain must make (sync labels the issue needs-decision while it is set) and is emptied once decided.
# progress and eta extend the Status line while it runs (sync counts Slurm jobs itself); setup is the key configuration at a glance, one row per setting.
tldr:
  question: Does caption training erase the ImageNet-distilled prior from the native model's image rows (at every layer, or only the last ones) while the external tower built from the same Stage-1 model keeps it?
  answer:
  meaning:
  needs_decision:
  progress: "All 32 probe computations passed (28 new on the dedicated eight-GPU resident plus 4 reused). Original per-worker completion and probe-verification receipts are retained. Full result collection, paired bootstrap statistics and scientific interpretation remain pending; this is not results-ready yet."
  eta:
  setup:
    Kind: analysis of existing checkpoints, no training
    Checkpoints: the Stage-1 ARM-E model built as the native and as the external arm (step 0); the native and external distilled-prior runs, two seeds, at 1k, 2.5k, 5k, 10k and 22,667 steps; the two no-prior runs, one seed, at the same steps
    Measure: 100-class nearest-centroid accuracy of the mean image row at every LM layer, and for the external arms at every tower layer and the tower output
    Data: ImageNet-100 (every tenth class), 50 train images per class for the centroids, 50 validation images per class scored (5,000)
    Statistics: image bootstrap per checkpoint and layer, paired between checkpoints; seeds reported separately and as a spread
    Compute: "One dedicated 8-H100 allocation shared by all approved small-vlm work; remaining probes in waves of up to eight. Same approved 32 probes; no training."
# Checkpoints the runner uploads to Azure for later analysis (devtools/checkpoint_return.py): always the final one of every run, plus these steps; optimizer: true adds optimizer and resume state.
return_checkpoints: {steps: [], optimizer: false}
# W&B (project small-vlm, group = id; runs are named <id>/<arm>): `experiments.py wandb <id>` and `sync` fill runs with each arm's run URL; report is an optional W&B report URL.
wandb:
  runs: {}
  report:
---

# [P1a] Prior-retention probe: does caption CE erode the distilled prior in N-dist but not in X-dist's tower (fp32)?

Requested in [SMA-55](https://linear.app/leonardo6/issue/SMA-55), whose description holds the design table, the checkpoints, the statistics and the reading-the-result table this spec follows; nothing here adds seeds or checkpoints beyond it.
Runs on the external cluster (runner `seed`), which holds the E1.1 checkpoints; the Linear issue carries `runner:seed`.
It needs the code of the prerequisite PR (<https://github.com/leo1oel/small-vlm/pull/71>) on `main` (the tower layers in `geometry_eval.py`'s centroid task, the `centroid` part of `eval_tier_a.slurm`, centroid-only arms in `geometry_stats.py`, and `fetch_azure_assets.py --only imagenet100`).

## Question and hypothesis

N-dist and X-dist start from the same Stage-1 checkpoint (`campaign-siglip2-naflex-imagenet-10ep-arm-e-attn-copy/checkpoint-12520`).
N-dist puts its image rows through the language model's own decoder layers (ARM-E: image rows use their own Q/K/V/O and the shared FFN); X-dist runs a separate trainable copy of the same Stage-1 model as a tower before an MLP connector, with its FFN shared with the language model (`arm_e_shared_ffn: true` in the approved `exp-campaign-x-dist`, matching the existing E1.1 checkpoints).

E1.1 found X-dist better than N-dist (COCO NLL -0.294, CAPEval P 46.2 vs 38.5), and N2 arm b showed that a strong reader of N-dist's final image rows gets only N-dist-level image use.
Two explanations predict different probe curves:

- **(a) erosion:** caption gradients entering the image rows at every layer overwrite the prior, so N-dist's accuracy drops at all layers while X-dist's tower stays.
- **(b) division of labour:** the prior survives in N-dist's middle layers, but the last layers no longer hold it because text has already read the image, so only N-dist's last layers drop, and N2b (final rows) understates native features.

Prior evidence: the bf16 draft (Part 2, feature-retention figure) saw CE-only probe accuracy fall from 66.17% to 11.24% within 1k steps, while a trained external tower kept 52.50%; this was never measured in fp32.

## Design

| Setting     | Value                                                                                                                                                                                                                                                                                                      |
| ----------- | ---------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| Kind        | analysis of existing checkpoints, no training                                                                                                                                                                                                                                                              |
| Checkpoints | step 0: the Stage-1 checkpoint built as `n-dist` and as `x-dist`, seed 42 (`devtools/campaign_step0.slurm`); E1.1 `n-dist` and `x-dist`, seeds 42 and 43, at 1k / 2.5k / 5k / 10k / 22,667 steps; E1.1 `n-none` and `x-none`, seed 42, at the same steps, as the no-prior reference: 32 checkpoints in all |
| Measure     | `geometry_eval.py --tasks centroid --save-features`: 100-class nearest-centroid probe of the mean image-row state per layer; N arms: LM layers `L00` to `L28`; X arms: tower layers `T00` (patch projection) to `T28`, the tower output (`tower`), and the LM layers                                       |
| Data        | ImageNet-100 (every tenth synset): the first 50 train images per class for the centroids, the 50 validation images per class for accuracy (10,000 images); from `VLM_IMAGENET`, which `fetch_azure_assets.py --only imagenet100` fills on a cluster without ImageNet-1k                                    |
| Statistics  | image bootstrap per checkpoint and layer (`geometry_stats.py`, 2,000 draws shared by every checkpoint), paired differences of each milestone against its arm's step 0 at every layer; seeds 42 and 43 reported separately and as a spread                                                                  |
| Compute     | 34 single-GPU jobs (32 probes and 2 step-0 builds), all independent once the step-0 models exist                                                                                                                                                                                                           |

The probe reads every layer through the final RMSNorm of the stack it belongs to (the language model's `model.norm` for `L*`, the tower's own `model.norm` for `T*`) and averages over the image's valid rows, so `T28` is the tower's normed output before its distillation projection and `tower` is the connector's input.
Both step-0 models carry the same Stage-1 weights, so N-dist's `L*` layers at step 0 hold the Stage-1 model's image rows inside a language model that has not learned to read them yet, while X-dist's `T*` layers at step 0 are the Stage-1 model itself.

Not in scope: no checkpoints exist between step 0 and 1k, where the bf16 collapse happened; if the shape of the early drop matters, a short 0-1k segment with saves every 100 steps is a separate run.

## Run

Environment: the seed cluster's profile (`VLM_CLUSTER`), the `small-vlm-t214` lock, one GPU per job.
Checkpoints: the runner's own E1.1 copies under E1.1's `output_root`, or the returned copies on Azure under `yiming/small-vlm/runs/seed/2026-10-14-p1a-e11-factorial-0p6b/<arm>-s<seed>/checkpoint-<step>/` (`results/<arm>-s<seed>/checkpoints.json` on E1.1's branch lists them with their sha256).

```bash
# from a checkout at `commit`
OUT=$VLM_RUNS_ROOT/2026-10-18-p1a-prior-retention-probe

# ImageNet-100, once, if VLM_IMAGENET has no ImageNet-1k (into VLM_IMAGENET, sha256-checked)
REPO=$PWD bash -c 'source devtools/cluster_env.sh && vlm_load_secrets AZURE_SAS_TOKEN &&
  uv run --no-sync python devtools/fetch_azure_assets.py --only imagenet100'

# the two step-0 models (checkpoint-0 under each output dir)
for arm in n-dist x-dist; do
  devtools/submit.sh eval devtools/campaign_step0.slurm $arm --size 0.6b --seed 42 \
    -- trainer.output_dir=$OUT/step0/$arm
done

# one probe job per checkpoint, for example
devtools/submit.sh eval devtools/eval_tier_a.slurm $OUT/step0/x-dist/checkpoint-0 $OUT/eval/x-dist-step0 centroid
devtools/submit.sh eval devtools/eval_tier_a.slurm <E1.1 x-dist-s42 run>/checkpoint-1000 $OUT/eval/x-dist-s42-1000 centroid

# statistics, after every probe: arms named <arm>-s<seed>-<step>, each paired with its step 0
uv run --no-sync python devtools/geometry_stats.py \
  --arm n-dist-step0=$OUT/eval/n-dist-step0 --arm n-dist-s42-1000=$OUT/eval/n-dist-s42-1000 ... \
  --pair n-dist-step0:n-dist-s42-1000 ... --draws 2000 --output $OUT/stats.json
```

Smoke check before approval, on Tillicum (one 1/7 H200 MIG slice, the `small-vlm-t214` venv):

- `campaign_step0.slurm x-dist --size 0.6b --seed 42` wrote `checkpoint-0` (job 369067).
- `geometry_eval.py --tasks centroid --limit 1000` on it (job 369074, 81 s for the 2,000 images) returned 59 layers: `L00`-`L28`, `T00`-`T28` and `tower`.
    The tower layers climb from 4.2% at `T00` (the patch projection) to 87.5% at `T28`, next to the tower output's 85.6%, and the untrained language model's layers fall from 85.5% at `L00` (the connector's output) to 44.4% at `L28`.
- The full probe through the launcher part, `eval_tier_a.slurm <x-dist step 0> <dir> centroid` (job 369078): 5,000 train and 5,000 validation images in 369 s (7 minutes for the job), 3.1 GB of GPU memory.
    X-dist step 0: `L00` 84.9%, `L14` 72.5%, `L28` 51.5%; `T00` 4.8%, `T14` 37.7%, `T28` 87.9%; tower output 85.7%.

## Expected outputs

- Step-0 models: `<output_root>/step0/{n-dist,x-dist}/checkpoint-0` (not returned).
- Per checkpoint: `<output_root>/eval/<arm>-s<seed>-<step>/` (`<arm>-step0` for step 0) with `centroid_probe.json`, `centroid_correct.json`, `checkpoint-sha256.txt` and the environment record, collected into `results/<same name>/` next to this file (`experiments.py collect`).
- `<output_root>/stats.json`, collected into `results/stats/`.
- Logs: `<output_root>/logs/%x-%j.out` through the profile's `VLM_LOG_DIR`.

## Evaluation plan

The figure: probe accuracy against layer, one panel per arm (N-dist LM layers; X-dist tower layers with its LM layers alongside; N-none and X-none as the no-prior reference), one line per step, seeds 42 and 43 as two lines or a band; and accuracy against step at three depths (early, middle, last) per arm.
Read N-dist's step-0 `L*` curve against X-dist's step-0 `T*` curve first: they hold the same Stage-1 weights, so where they differ at step 0 is the splice and the untrained reader, not training.

| Outcome                                                  | Meaning                                                                       |
| -------------------------------------------------------- | ----------------------------------------------------------------------------- |
| N-dist drops at all layers, X-dist's tower stays         | (a) erosion; E1.1's interface term is largely prior loss under joint training |
| N-dist drops only at the last layers, middle layers stay | (b) division of labour; rerun N2b reading a middle layer                      |
| Neither drops                                            | both explanations fail; the gap is in what the probe does not see             |

A drop counts when the paired step-k minus step-0 difference at that layer excludes zero for both seeds; "stays" means the interval for both seeds includes zero or lies above it.
Absolute numbers are not comparable with the bf16 draft (an ImageNet-1K trained probe there, an ImageNet-100 nearest-centroid probe here); compare within this experiment only.

## Results

Filled at the results stage.

## Log

- 2026-10-18: proposed by firstmate from SMA-55, with the code and data prerequisites in the PR that adds the tower layers to the centroid probe; smoke on Tillicum as above.

- 2026-10-19: runner seed verified the firstmate approval and `exp:approved`, recorded the exact approved head as `commit`, and prepared a separate immutable Merlin checkout at that head. New inputs are being fetched through the approved fetcher; native worker filesystem and GPU checks gate all computation. Existing experiment branches and jobs are unchanged.

- 2026-10-19: corrected the stale private-FFN sentence to match the approved config and the GitHub-synced SMA-55 design (comment 6254326254). No model, checkpoint, arm, seed or probe setting changed.

### 2026-10-19 — first Merlin submissions

- Submitted 2 step-0 builds once. These are preparation, not completed scientific runs. [Submission receipts and initial native observation](setup/evidence/initial-submissions-20261019-a01/) record the actual IDs and time.

- [Finite release controller](setup/dispatch_a01.py) and [fixed plan](setup/dispatch-plan-a01.json) wait up to 24 hours for the named predecessor receipts, submit the exact approved job set once, and exit. Any failed gate, STOP marker, changed input or ambiguous submission stops release; no automatic experiment retry. The paused recurring automation remains paused.

- 2026-10-19 06:59 UTC: both input fetches completed successfully. The two step-0 workers and the first eight-GPU smoke worker passed the actual worker preflight. [Public worker/input evidence](setup/evidence/status-20261019T065938Z/) and [one-shot release launch receipt](setup/evidence/initial-submissions-20261019-a01/dispatch-launch.json) are retained; no terminal predecessor is resubmitted.

### 2026-10-19 — user-directed single-node consolidation

The user replaced parallel native allocations with a shared cap of one existing 8-H100 slot in the CVLA resident pool. The pool remains capped at 128 GPUs; this is a temporary loan from that pool, with no added capacity and no preemption of running CVLA work. One logical batch is queued behind a drain gate. It is not a new Merlin job and has no native job ID. The paused chat automation remains paused.

Exactly 28 queued PR72 probes and five PR73 smoke allocations were withdrawn. The three allocated smokes stopped during dataset staging, before any training phase or output directory; their platform `failed` states reflect the intentional STOP. The other 30 were killed while queued. All original records and data are retained. Two completed step-0 builds and two completed probes are reused. Two in-progress probes finish before the batch becomes eligible, so the old and new resource paths cannot overlap.

The batch runs the remaining 28 single-GPU probes in waves of at most eight, then five full eight-GPU smokes sequentially. Only after every original full-smoke check passes (4 training steps, four-image scoring/captions, one judge pass) may the five approved formal runs execute, each on all eight GPUs and one at a time. Scientific launcher bodies and configuration fields are unchanged, and both approved source commits remain frozen. Any failure stops further waves or training for review; there are no automatic retries or extra seeds/runs. Formal evaluation and scientific reporting remain separate pending work; the open evaluation-scope decision is unchanged.

Evidence and reproducible adapter: [plan](setup/resident-single8-a01/plan.json), [withdrawal receipts](setup/resident-single8-a01/withdrawal.json), [validation](setup/resident-single8-a01/validation.json), [batch source](setup/resident-single8-a01/batch.py), [drain gate](setup/resident-single8-a01/handoff.py). Nine CPU-only adapter tests passed, including unchanged scientific AST/configuration, exclusive device/CPU partitions, reuse hash checks, and full-smoke gating. Actual execution still requires the worker's original filesystem and CUDA preflights.

Remote control: `/mnt/bn/tiktok-mm-5/aiic/users/liushuai/small-vlm-seed/setup/resident-pr72-pr73-one8-a01/`. Logical task: `small-vlm-one8-20261019-a01--00`. Original native submissions and their terminal receipts are historical evidence, not runnable controllers or new work.

### 2026-10-19 08:51 UTC — dedicated single-node queue supersedes the CVLA loan

At the user's latest instruction, submitted one independent native eight-H100 resident allocation, [0b60fe632d43c0af](https://ml.tiktok-row.net/development/instance/jobs/0b60fe632d43c0af?trialId=303794975). The platform confirms **queued**, with no resident or experiment worker start yet. All approved small-vlm work shares these same eight GPUs; individual probes, smokes and formal runs do not request additional native allocations. The two previously draining probes passed, bringing reusable probes to 4/32. Both step-0 builds are also complete.

The old CVLA logical batch was held and withdrawn before invocation, with a STOP fence retained. No CVLA native job was cancelled and its capacity configuration was unchanged. The approved source heads, science settings and all five full-smoke gates remain unchanged; formal evaluation still awaits the original scope decision. Recurring automation remains paused.

[Resource plan and operating notes](setup/dedicated-single8-a01/README.md), [submission receipt](setup/dedicated-single8-a01/submission.json), [native queue observation](setup/dedicated-single8-a01/initial-native-observation.json), [loan withdrawal](setup/dedicated-single8-a01/loan-withdrawal.json), and [nine passing adapter checks](setup/dedicated-single8-a01/validation.json).

### 2026-10-19 11:37 UTC — all probe computations passed; analysis pending

All remaining 28 probes completed successfully by 10:18 UTC on the shared eight-GPU resident. Combined with the four previously verified probes, all 32 approved computations are complete. The original worker receipts report exit 0, the approved head, 5,000 training images and 5,000 validation images. These small public receipts were transferred with per-file SHA256 checks; full output collection and the specified paired bootstrap analysis have not yet been performed, so no scientific outcome or results-ready claim is made.

The resident has moved to PR73's first smoke input-staging phase. Its low-utilization alarm was investigated read-only; no probe was rerun. [Completion receipts and transfer manifest](setup/evidence/resident-low-util-20261019T1137Z/transfer-manifest.json), [diagnosis](setup/evidence/resident-low-util-20261019T1137Z/diagnosis.json).
