---
id: 2026-10-18-p1a-prior-retention-probe
title: "[P1a] Prior-retention probe: does caption CE erode the distilled prior in N-dist but not in X-dist's tower (fp32)?"
# proposed -> approved -> running -> results -> done, or abandoned (docs/experiment-workflow.md)
status: results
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
  - {"id": "81182d01763c8949", "kind": "eval-centroid", "backend": "merlin", "arm": "n-dist-step0"}
  - {"id": "386e11b27147db3d", "kind": "eval-centroid", "backend": "merlin", "arm": "x-dist-step0"}
  - {"id": "00dbe55b415b394b", "kind": "eval-centroid", "backend": "merlin", "arm": "n-dist-s42-1000"}
  - {"id": "bd107f827c210ace", "kind": "eval-centroid", "backend": "merlin", "arm": "n-dist-s42-2500"}
  - {"id": "0b60fe632d43c0af", "kind": "resident-batch", "backend": "merlin", "gpu_cap": 8, "shared_with": "SMA-23", "completed_pr72_probe_workers": 28}
#  - {id: 123456, arm: baseline, kind: train}
result: "At step 22,667, native last-layer probe accuracy falls from 87.90% to 38.38–39.74%, while the external tower falls from 87.94% to 75.06–75.18%; both drops are significant in each seed. Retention is depth dependent, with much larger upper-layer loss in the native arm."
# The TL;DR `sync` keeps at the top of the Linear issue, in plain words a researcher reads in 15 seconds: numbers with their interval, no job ids or internal arm names (docs/experiment-workflow.md#the-tldr).
# question defaults to the question above; fill answer and meaning with the results; needs_decision names the decision the captain must make (sync labels the issue needs-decision while it is set) and is emptied once decided.
# progress and eta extend the Status line while it runs (sync counts Slurm jobs itself); setup is the key configuration at a glance, one row per setting.
tldr:
  question: Does caption training erase the ImageNet-distilled prior from the native model's image rows (at every layer, or only the last ones) while the external tower built from the same Stage-1 model keeps it?
  answer: "Native last-layer accuracy falls by 49.52 pp [−50.86, −48.14] / 48.16 pp [−49.56, −46.76] (seeds 42/43); the external tower falls by 12.88 pp [−13.88, −11.92] / 12.76 pp [−13.70, −11.78]. Paired 95% image-bootstrap intervals, final checkpoint."
  meaning: "The external tower retains substantially more class information, but it also loses prior accuracy. Native loss extends beyond the final layers, with lower-layer recovery. None of the three clean outcomes in the spec fits literally; this probe alone does not establish the cause of the caption-quality gap."
  needs_decision: "Review this mixed outcome and decide whether a follow-up is warranted; the strict middle-layer-stays rule is not met. No additional probes, checkpoints, seeds or training were launched."
  progress: "All 32 probes collected and validated; 2,000 shared bootstrap draws, 20 paired checkpoint comparisons, both specified figures and full per-layer/seed tables published. Runner work complete; awaiting captain review."
  eta:
  setup:
    Kind: analysis of existing checkpoints, no training
    Checkpoints: the Stage-1 ARM-E model built as the native and as the external arm (step 0); the native and external distilled-prior runs, two seeds, at 1k, 2.5k, 5k, 10k and 22,667 steps; the two no-prior runs, one seed, at the same steps
    Measure: 100-class nearest-centroid accuracy of the mean image row at every LM layer, and for the external arms at every tower layer and the tower output
    Data: ImageNet-100 (every tenth class), 50 train images per class for the centroids, 50 validation images per class scored (5,000)
    Statistics: image bootstrap per checkpoint and layer, paired between checkpoints; seeds reported separately and as a spread
    Compute: "Completed: four original single-GPU probes and 28 probes on the shared eight-GPU resident; two step-0 builds. Closeout used CPU only, with zero GPU reruns."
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

**Results ready, 2026-10-21.** All 32 approved probes finished on 2026-10-19; the earlier report retained completion receipts but left collection and analysis unfinished. This closeout collects the original data and runs the specified statistics once. No GPU evaluation, model build or training was repeated. The approved source remains `aec74eead28ebb702aad60e6750a55fc8facfd64`.

**Both architectures lose probe accuracy; the native arm loses substantially more at upper layers.** At step 1,000, N-dist drops at every decoder layer L01–L28 in both seeds (L00 stays). At step 22,667, its L00–L12 layers meet the spec's “stays” criterion, while L13–L28 still drop in both seeds. X-dist's tower is better retained but not unchanged: its T28 and connector-input `tower` accuracy drop significantly in both seeds at every measured milestone.

### Baseline and final checkpoint

The two step-0 models use the same Stage-1 source. N-dist L\* and X-dist T\* baseline accuracies differ by at most **0.14 percentage points** over the 29 depths; their per-image hits are not identical. For example, L14/T14 are 37.66%/37.74%, and L28/T28 are 87.90%/87.94%. These differences are already present before caption training; each trained arm is compared only with its own approved step-0 baseline. X-dist's untrained language-model reader is a different curve: L00/L14/L28 = 84.90%/72.50%/51.48%.

Final checkpoint values below are accuracy %, followed by the **paired final minus step-0 difference in percentage points [95% CI]**. Seeds remain separate.

| Representation | Step 0 accuracy | Seed 42: final accuracy; difference [CI] | Seed 43: final accuracy; difference [CI] |
| -------------- | --------------: | ---------------------------------------- | ---------------------------------------- |
| n-dist L14     |           37.66 | 36.06; -1.60 [-2.44, -0.74]              | 35.72; -1.94 [-2.80, -1.10]              |
| n-dist L28     |           87.90 | 38.38; -49.52 [-50.86, -48.14]           | 39.74; -48.16 [-49.56, -46.76]           |
| x-dist T14     |           37.74 | 35.80; -1.94 [-2.74, -1.16]              | 35.96; -1.78 [-2.62, -0.96]              |
| x-dist T28     |           87.94 | 75.06; -12.88 [-13.88, -11.92]           | 75.18; -12.76 [-13.70, -11.78]           |
| x-dist tower   |           85.66 | 72.02; -13.64 [-14.68, -12.60]           | 72.30; -13.36 [-14.40, -12.34]           |
| x-dist L28     |           51.48 | 59.14; +7.66 [+6.14, +9.20]              | 60.90; +9.42 [+7.90, +10.88]             |

N-dist's last layer already falls to 35.36%/37.56% at step 1,000, a −52.54 pp [−53.96, −51.18] / −50.34 pp [−51.80, −49.00] change. At the middle depth L14 the final losses are much smaller (−1.60/−1.94 pp), but both intervals still exclude zero; “middle layers stay” is therefore not satisfied literally. The external LM's final L28 improvement is distinct from retention in its tower and must not be substituted for T28 or `tower`.

The no-prior reference at the final checkpoint (seed 42 only) reaches N-none L28 **26.02%**, X-none T28 **23.46%**, and X-none `tower` **23.58%**. These are descriptive references, not additional step-0 paired tests: no no-prior step-0 models were requested. The distilled arms retain useful class information despite their losses.

### Full depth and time course

![Accuracy by layer, all approved checkpoints and seeds](figures/accuracy-by-layer.png)

![Accuracy at depths 00, 14 and 28 against training step](figures/accuracy-by-step.png)

The second figure fixes early/middle/last depth at 00/14/28; it does not select layers by observed accuracy. Its shading is the pointwise image-bootstrap interval, not a pooled-seed confidence interval. All layers, including the separate connector input, are in the machine-readable tables.

Using the exact spec rule, each cell below counts **drop in both seeds / stays in both / seed-discordant** out of 29 layers. “Stays” follows the spec's operational rule (CI includes zero or lies above); it is not an equivalence test. `tower` is separate from these 29 T layers and drops at all five milestones.

| Step   | N-dist L00–L28 | X-dist T00–T28 |
| ------ | -------------- | -------------- |
| 1,000  | 28 / 1 / 0     | 16 / 10 / 3    |
| 2,500  | 24 / 3 / 2     | 18 / 7 / 4     |
| 5,000  | 16 / 10 / 3    | 21 / 6 / 2     |
| 10,000 | 18 / 10 / 1    | 20 / 7 / 2     |
| 22,667 | 16 / 13 / 0    | 20 / 7 / 2     |

### Interpretation and decision

The result shows **depth-dependent prior loss with stronger external-tower retention**, rather than any one clean outcome in the original table. Strict (a) is not met: the external tower does not stay unchanged, and native lower layers recover later. Strict (b) is not met: native loss is not confined to the final layers, including a significant loss at L14. “Neither drops” is also ruled out. These observations support a relative-retention account but do not show that prior loss causes the entire caption-quality gap.

**Captain decision:** review this mixed outcome and decide whether any follow-up is warranted. The automatic reading of (b) does not justify launching a middle-layer N2b run. No additional probe, seed, checkpoint or training has been launched. The unsampled 0–1,000-step interval remains unresolved. The ImageNet-100 nearest-centroid numbers are not comparable in absolute value with the earlier bf16 ImageNet-1K trained probe.

### Data, statistics and reproducibility

- [All 32 original collected probe directories](results/) include each `centroid_probe.json`, complete per-image `centroid_correct.json.gz`, original checkpoint SHA receipt, package/Torch environment records and timing. Every probe has 5,000 train and the **same ordered 5,000 validation images**, 100 classes × 50 validation images. There are 29 layers per native checkpoint and 59 per external checkpoint: **1,408 accuracy estimates**, with **880 paired layer differences** across the 20 trained distilled checkpoint pairs.
- [Original bootstrap output](results/stats/stats.json.gz), [all accuracies and intervals](results/stats/accuracy-by-layer.csv), [paired differences and exact rule decisions](results/stats/paired-layer-decisions.csv), [seed values and spreads](results/stats/seed-spread.csv), [decision JSON](results/stats/spec-decisions.json). The unchanged approved `geometry_stats.py` used 2,000 shared draws and seed 20261014. The two approved seed-42 step-0 builds are the baselines specified for both training seeds; no second step-0 baseline was added. Intervals resample validation images and are pointwise, not multiplicity-adjusted or estimates over training seeds.
- [Input/identity validation](setup/evidence/closeout-20261021-a01/input-validation.json), [local integrity/table/figure checks](setup/evidence/closeout-20261021-a01/local-validation.json), [statistics invocation](setup/evidence/closeout-20261021-a01/statistics-invocation.json), [collection completion](setup/evidence/closeout-20261021-a01/completion.json), [SSH transfer and decompression verification](setup/evidence/closeout-20261021-a01/transfer-manifest.json). **193 original result files / 18,425,740 raw bytes** (192 probe files plus statistics) are retained; all original and stored SHA256 checks pass. The transfer carried 297 files including manifests and public receipts, 1,569,040 stored bytes before report derivatives. NAS originals remain unchanged.
- [Closeout scripts and operating notes](setup/closeout-20261021-a01/README.md). The CPU bootstrap ran once in 21.14 seconds with a 2 GiB address-space cap and one BLAS thread. A missing sibling-module import stopped the first collection entrypoint before any collect call; the [collection-only fix](setup/evidence/closeout-20261021-a01/collection-entrypoint-adjustment.json) reused the completed statistics unchanged. No core modification or experimental retry occurred. Generic `stats.n_images=0` refers to optional COCO geometry features; centroid sample size is 5,000 throughout.
- Four original native probes and 28 logical workers on the shared resident comprise the 32 completions; native allocations are not the scientific-unit count. [Per-worker terminal receipts](setup/evidence/closeout-20261021-a01/workers/) are the completion authority. The shared resident's subsequent PR73 lifecycle is separate. This analysis-only experiment has no training/W&B run or new checkpoint-return obligation; the spec explicitly retains the two step-0 models without return, and E1.1 checkpoint returns belong to E1.1. The recurring automation remains paused.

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

### 2026-10-21 — original data collected; statistical closeout complete

The user identified the missing PR72 collection. Reconciled the latest PR comments and approved head, verified all 32 original terminal workers and public outputs, collected all requested files, ran the unchanged paired bootstrap once, and added the two specified figures and complete tables. The Results and TL;DR now reflect the mixed outcome and request scientific review. No GPU work or new experiment was submitted; no paused automation was resumed. The small collection import-path repair is documented above and did not alter scientific code or statistics.
