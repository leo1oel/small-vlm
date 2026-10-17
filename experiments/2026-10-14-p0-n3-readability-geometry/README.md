---
id: 2026-10-14-p0-n3-readability-geometry
title: "[P0] N3 Readability geometry (CKA, mutual k-NN, FOSCTTM) on fp32 checkpoints"
# proposed -> approved -> running -> results -> done, or abandoned (docs/experiment-workflow.md)
status: done
owner: firstmate (svlm-phase0-diagnostics)
# The agent that launches it once approved. The runner:<name> label on the Linear issue wins over this field; empty means tillicum, the captain's own agent (docs/experiment-workflow.md#runners).
runner: tillicum
question: Does cross-modal CKA between image representations and the language model's caption states at the reading layers predict each arm's image-use gap better than its ImageNet probe accuracy?
pr: https://github.com/leo1oel/small-vlm/pull/55
# Linear issue (e.g. SMA-12) where the captain discusses and approves; `new --from-linear`, `new --create-linear` or `link` fills it.
linear: SMA-14
# Becomes exp/sma-12-YYYY-MM-DD-slug when linked, so Linear's GitHub integration links the PR.
branch: exp/sma-14-2026-10-14-p0-n3-readability-geometry
# Full SHA the jobs run, recorded at approval. Later commits may only touch experiments/.
commit: f994147ab92118b146ce8e97c6abf20f8893e5ac
config: none (existing checkpoints and frozen teachers)
launcher: experiments/2026-10-14-p0-n3-readability-geometry/run.sh (devtools/geometry_eval.py, read_shock_score.py, teacher_geometry.py, then geometry_stats.py)
# The cluster profile the jobs run on (docs/clusters/<name>.md); required once launched.
cluster: tillicum
# Absolute path on the runner's cluster, normally $VLM_RUNS_ROOT/<id>.
output_root: $VLM_RUNS_ROOT/2026-10-14-p0-n3-readability-geometry
gpu_budget: 14 MIG jobs of 5-20 min (6 geometry + probe, 6 ReCap-256 scorings, 2 teacher passes), about 3 MIG-h at the limits, under 0.5 H200-equivalent hours, plus one CPU job
# The Slurm jobs (or, off Slurm, launch ids) whose completion finishes the run; move superseded jobs to the Log.
jobs:
  - {id: 361947, arm: geometry-control, kind: eval}
  - {id: 361948, arm: recap-control, kind: eval}
  - {id: 361949, arm: geometry-conditional, kind: eval}
  - {id: 361950, arm: recap-conditional, kind: eval}
  - {id: 361951, arm: geometry-direct-ce, kind: eval}
  - {id: 361952, arm: recap-direct-ce, kind: eval}
  - {id: 361953, arm: geometry-direct-distill, kind: eval}
  - {id: 361954, arm: recap-direct-distill, kind: eval}
  - {id: 361955, arm: geometry-external-arm-e, kind: eval}
  - {id: 361956, arm: recap-external-arm-e, kind: eval}
  - {id: 361957, arm: geometry-external-siglip2, kind: eval}
  - {id: 361958, arm: recap-external-siglip2, kind: eval}
  - {id: 361959, arm: teacher-mean, kind: eval}
  - {id: 361960, arm: teacher-pooler, kind: eval}
  - {id: 362114, arm: stats, kind: eval}
#  - {id: 123456, arm: baseline, kind: train}
result: "No: across the six arms reading-layer CKA ranks image use worse than the ImageNet probe (Spearman 0.20 vs 0.66, CKA ahead in 0% of draws); the native control and external ARM-E match in CKA and image use; N3 stays descriptive"
tldr:
  question: Does how text-like a model's image representations are (cross-modal CKA at the reading layers) predict how much it uses the image better than its ImageNet probe accuracy?
  answer: "No: across six models, reading-layer CKA ranks image use far worse than the ImageNet probe (Spearman 0.20 [-0.03, 0.26] vs 0.66 [0.54, 0.71]; CKA ahead in 0% of 2,000 draws). The native control and the external ARM-E arm match in both CKA and image use."
  meaning: "Readability geometry does not explain native image use and stays descriptive (N3); the big differences in use follow the visual prior, which fits the main hypothesis. Geometry gives no case for D2.3 (teacher choice), and PT1/PT2 should be judged on image use, not CKA."
  needs_decision:
  progress:
  eta:
  setup:
    Kind: analysis of existing checkpoints and frozen teachers, no training
    Checkpoints: "six fp32 references: native control, conditional reader, direct CE, direct CE + distillation, external ARM-E, external SigLIP2; plus frozen SigLIP2 against the base Qwen3-0.6B"
    Eval sets: "COCO-1000 (1,000 image-caption pairs) for CKA and mutual k-NN; ImageNet-100 centroid probe (50 train and 50 validation images per class); ReCap-256 image use"
    Rule: "CKA rho at least 0.8 and probe rho below 0.5 puts readability geometry in the paper"
    Compute: "Tillicum, 14 MIG jobs, about 3 MIG-h, plus one CPU job"
# Checkpoints the runner uploads to Azure for later analysis (devtools/checkpoint_return.py): always the final one of every run, plus these steps; optimizer: true adds optimizer and resume state.
return_checkpoints: {steps: [], optimizer: false}
# W&B (project small-vlm, group = id; runs are named <id>/<arm>): `experiments.py wandb <id>` and `sync` fill runs with each arm's run URL; report is an optional W&B report URL.
wandb:
  runs: {}
  report:
---

# [P0] N3 Readability geometry (CKA, mutual k-NN, FOSCTTM) on fp32 checkpoints

**Phase 0, approved in the design report's section 14 (decision 1).**
Analysis only: no training, existing checkpoints and a frozen teacher, forward-only MIG jobs and one CPU job.
Runs on Tillicum (runner `tillicum`), `gpu-h200-mig` slices under QoS `normal`.
Design report: `/gpfs/projects/krishna/jiaweigu/firstmate/data/svlm-paper-exp-design/report.md` (section 8, N3); summary: <https://linear.app/leonardo6/document/how-native-are-native-vlms-training-campaign-design-summary-a1125cf6377d>.

## Question and hypothesis

2610.09411 shows that geometric similarity (CKA) predicts how well two embedding spaces can be aligned without pairs.
If image rows of native models sit far from the text geometry at the reading layers, a shared output projection cannot map them cheaply (one reading of the draft's separate-W_O result); if they are close, the bottleneck is elsewhere.
It also ranks SigLIP2 (language-aligned) against DINOv3 (self-supervised) as distillation targets before D2.3 spends any training.

## Design

### Units

| Representation                                                                                   | Source                                                                                                          | Compared with                                                   |
| ------------------------------------------------------------------------------------------------ | --------------------------------------------------------------------------------------------------------------- | --------------------------------------------------------------- |
| native image rows, every layer (pooled per image)                                                | `control`, `conditional`, `direct-ce`, `direct-distill`                                                         | the same model's text-only caption states, every layer (pooled) |
| external image rows after the connector, every layer, and the tower output (the connector input) | `external-arm-e`, `external-siglip2`                                                                            | the same model's text-only caption states                       |
| teacher features                                                                                 | SigLIP2-so400m-naflex (pinned, 256 patches): mean of the final patch tokens, and the attention-pooled embedding | Qwen3-0.6B's text-only caption states (base model, every layer) |

Measures on the 1,000 COCO-1000 pairs (tier A's `geometry_eval.py`): linear CKA, mutual k-NN (k = 10) at matched layers, and the unpaired Wasserstein-Procrustes alignment's FOSCTTM (0.5 is chance, quartile layers) with the paired-Procrustes oracle beside it.
Pooling is the mean over a sample's image rows or caption tokens through the final RMSNorm, as the ImageNet probes read them.
Per arm also: the ImageNet-100 nearest-centroid probe of the mean image row at every layer (50 training and 50 validation images per class) and ReCap-256 image use (`read_shock_score.py`, fp32, correct / shuffled / no image).

The six fp32 references (Tillicum; copied to Azure by svlm-campaign-data because `/gpfs/scrubbed` purges after 60 idle days), under `$VLM_CHECKPOINTS = /gpfs/scrubbed/jiawei/vision-distill-stage1`:

| Arm                | Checkpoint                                                                                                              |
| ------------------ | ----------------------------------------------------------------------------------------------------------------------- |
| `control`          | fp32 ARM-E control (continued distillation): `precision-controls-20261006/control/fp32/full/checkpoint-22667`           |
| `conditional`      | fp32 ARM-E conditional reader: `precision-controls-20261006/conditional/fp32/full/checkpoint-22667`                     |
| `direct-ce`        | fp32 direct native, CE: `caption-direct-matched-fp32-20261007/ce/full/checkpoint-22667`                                 |
| `direct-distill`   | fp32 direct native, CE + distill: `caption-direct-matched-fp32-20261007/distill/full/checkpoint-22667`                  |
| `external-arm-e`   | external ARM-E encoder (tower fp32, LM bf16): `caption-external-arm-e-encoder-20260830/trainable-full/checkpoint-22667` |
| `external-siglip2` | external SigLIP2-so400m (checkpoint dtype bf16): `caption-qwen3-0.6b-siglip2-so400m-naflex-1m/checkpoint-22667`         |

### Evaluation and decision rule

| Setting        | Value                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                               |
| -------------- | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| Reading layers | L13-L20 (0.46-0.71 of depth); `cka_matched` is the debiased linear CKA (unbiased HSIC, Nguyen et al. 2021) of image layer l with caption layer l, averaged over them within each draw; tier A's biased CKA stays in each arm's `geometry.json`                                                                                                                                                                                                                                                                                                                      |
| Primary metric | Spearman correlation across the six arms between reading-layer CKA and the ReCap-256 shuffled - correct gap (caption NLL per token), against the same correlation for the best-layer centroid probe accuracy                                                                                                                                                                                                                                                                                                                                                        |
| Decision rule  | if CKA ranks arms by image use (rho >= 0.8) and the probe does not (rho < 0.5), readability geometry enters the paper, and D2.3 is funded at Gate A when SigLIP2 targets beat DINOv3 on CKA; if CKA and probe agree, N3 is reported as descriptive only                                                                                                                                                                                                                                                                                                             |
| Statistics     | 2,000 draws shared by every arm: random halves of the COCO-1000 images without replacement for CKA (a duplicated image reads as extra similarity, so resampling with replacement inflates CKA: on the 16-image smoke the draws sat at 0.97-0.99 against a point value of 0.53), the image bootstrap for k-NN, the probe (ImageNet-100 validation images) and the gap (ReCap-256 images), each resampled independently; with six arms the correlation is descriptive, not a test, so the share of draws in which CKA's rho exceeds the probe's is reported beside it |
| Teacher row    | CKA and mutual k-NN of the teacher feature against every Qwen3-0.6B caption layer, with the same COCO draws                                                                                                                                                                                                                                                                                                                                                                                                                                                         |

### Cost and placement

| Setting | Value                                                                                                                         |
| ------- | ----------------------------------------------------------------------------------------------------------------------------- |
| GPU-h   | 6 geometry + centroid jobs (about 15 min each), 6 ReCap-256 jobs (about 6 min), 2 teacher jobs (about 5 min): about 2.5 MIG-h |
| CPU     | one job of 4 CPUs and 32 GB, about 20 min                                                                                     |
| Where   | Tillicum `gpu-h200-mig`, QoS `normal`; the CPU job on the default partition with no GPU                                       |

### Open settings for review

- DINOv3 weights are gated on Hugging Face and not cached on Tillicum (`$VLM_HF_HOME` has only the SigLIP2 and Qwen3 models); the run proceeds without them, so the SigLIP2-vs-DINOv3 ranking for D2.3 stays open unless the captain obtains access (proposed variant: `facebook/dinov3-vitl16-pretrain-lvd1689m`, 16-px patches to match the 256-patch grid; `teacher_geometry.py --teacher` takes it as is).

### Code status

| Piece                                                                                                                   | Status            |
| ----------------------------------------------------------------------------------------------------------------------- | ----------------- |
| N3 geometry (CKA, mutual k-NN, Wasserstein-Procrustes FOSCTTM) and the centroid probe (`devtools/geometry_eval.py`)     | on main (cd046ea) |
| per-image feature dump (`--save-features`), bootstrap and Spearman across arms (`devtools/geometry_stats.py`)           | this PR           |
| teacher features against the base LM (`devtools/teacher_geometry.py`), generic launcher (`devtools/analysis_job.slurm`) | this PR           |

## Run

Environment: cluster `tillicum` ([docs/clusters/tillicum.md](../../docs/clusters/tillicum.md)), venv `small-vlm-t214` (torch 2.14.1, transformers 5.19.0), one `gpu-h200-mig` slice (1g.18gb) per job; geometry in bf16 as tier A, ReCap-256 and the teacher in fp32.
From a checkout at `commit`:

```bash
# 14 MIG jobs: geometry + centroid probe and ReCap-256 per arm, the two teacher features
experiments/2026-10-14-p0-n3-readability-geometry/run.sh measure
# after all completed: one CPU job, geometry_stats.py -> $ROOT/stats/n3.json
experiments/2026-10-14-p0-n3-readability-geometry/run.sh stats
```

`ROOT` is `$VLM_RUNS_ROOT/2026-10-14-p0-n3-readability-geometry`.

Smoke check before approval:

- MIG job 361726 (QoS debug, 2026-10-14): `geometry_eval.py --tasks geometry,centroid --save-features --limit 16` on `conditional` and `--tasks geometry` on `external-siglip2`, 6 s of measurement each after loading (tier A's full 1,000 pairs took 514 s); the reader-aware message capture closes on the real attention output within 0.35% (conditional) and 0.25% (SigLIP2) per layer, and the conditional reader's caption-position write is 2.5-3.8% of the residual at L12-L18 where its mixed part alone is 0.4-0.9%.
- `geometry_stats.py` on those two smoke arms: after this smoke showed that resampling with replacement inflates CKA (draws 0.97-0.99 against a point value of 0.53), CKA now uses half-samples and omega never pairs copies of one image; every point estimate then lies inside its interval except a few absolute distances near zero.
- CPU job 361761: the bootstrap of two full-size synthetic arms (1,000 images, 29 layers, 8 rows of 1,024 dims per image and kind, 2,000 draws) took 218 s and 4.4 GB, so six arms fit the 1 h, 32 GB request.
- MIG job 361775: `teacher_geometry.py --limit 16` (the first attempt in 361726 failed on a keyword, `pixel_attention_mask`, fixed here): SigLIP2 mean patch features reach CKA 0.87 with Qwen3-0.6B's L26 caption states on 16 pairs.
- MIG job 361780: `read_shock_score.py --conditions image,text_only,shuffled --limit 8` through `analysis_job.slurm` completed in 24 s.
- `pytest tests/test_geometry_stats.py tests/test_geometry_eval.py tests/test_cuts_stats.py tests/test_token_image_gain.py tests/test_e6_caption_cuts.py tests/test_e5_reader_handoff_layers.py tests/test_launcher_contracts.py tests/test_experiments_registry.py tests/test_campaign.py`: 235 passed.

## Expected outputs

- `<output_root>/<arm>/{geometry.json, centroid_probe.json, centroid_correct.json, geometry_features.npz}` and `<output_root>/<arm>/recap256.jsonl`
- `<output_root>/teacher-siglip2-{mean,pooler}/{teacher_geometry.json, geometry_features.npz}`
- `<output_root>/stats/n3.json`: per arm the CKA, k-NN, probe and gap with intervals, and the Spearman correlations

## Evaluation plan

The metrics, checkpoints, primary metric and decision rule are in the Design section's evaluation table, fixed before launch as the workflow requires.
`experiments.py collect` copies each arm's JSON outputs, the ReCap-256 rows and the stats file into `results/`.

## Results

**No: cross-modal CKA does not predict image use across the arms, and the ImageNet probe predicts it better.**
Across the six arms, the Spearman correlation of reading-layer debiased CKA with the ReCap-256 shuffled - correct gap is 0.20 [-0.03, 0.26], against 0.66 [0.54, 0.71] for the best-layer centroid probe; CKA's rho beats the probe's in 0% of the 2,000 draws (difference -0.46 [-0.69, -0.29]).
By the decision rule (CKA rho at least 0.8 and the probe's below 0.5) readability geometry does not enter the paper as an explanation; N3 is reported as descriptive only, and the SigLIP2-vs-DINOv3 ranking for D2.3 stays open because DINOv3 was not available.

| Arm                | debiased CKA, L13-L20 | mutual 10-NN, L13-L20 | best centroid probe        | ReCap-256 shuffled - correct (nats/token) |
| ------------------ | --------------------- | --------------------- | -------------------------- | ----------------------------------------- |
| `control`          | 0.278 [0.259, 0.297]  | 0.087 [0.082, 0.092]  | 0.840 [0.830, 0.850] (L26) | 0.250 [0.239, 0.262]                      |
| `conditional`      | 0.259 [0.240, 0.279]  | 0.083 [0.078, 0.088]  | 0.842 [0.832, 0.852] (L26) | 0.328 [0.315, 0.343]                      |
| `direct-ce`        | 0.153 [0.136, 0.172]  | 0.040 [0.036, 0.044]  | 0.191 [0.180, 0.202] (L27) | 0.078 [0.074, 0.083]                      |
| `direct-distill`   | 0.307 [0.286, 0.329]  | 0.062 [0.058, 0.067]  | 0.292 [0.279, 0.305] (L28) | 0.065 [0.061, 0.070]                      |
| `external-arm-e`   | 0.264 [0.246, 0.282]  | 0.082 [0.076, 0.088]  | 0.599 [0.586, 0.613] (L00) | 0.257 [0.244, 0.269]                      |
| `external-siglip2` | 0.320 [0.301, 0.338]  | 0.101 [0.095, 0.107]  | 0.734 [0.722, 0.746] (L00) | 0.571 [0.547, 0.594]                      |

With six arms the correlations are descriptive; the intervals are bootstrap intervals over images (half-samples for CKA), with every arm on the same draws ([results/stats/n3.json.gz](results/stats/n3.json.gz)).
Mutual 10-NN, reported but not part of the decision rule, has rho 0.77 [0.71, 0.77].

| Tower or teacher feature                             | best caption layer | debiased CKA         |
| ---------------------------------------------------- | ------------------ | -------------------- |
| `external-arm-e` tower output (caption-trained)      | L23                | 0.453 [0.431, 0.475] |
| `external-siglip2` tower output (caption-trained)    | L23                | 0.503 [0.483, 0.523] |
| frozen SigLIP2, mean patch, vs base Qwen3-0.6B       | L23                | 0.465 [0.447, 0.484] |
| frozen SigLIP2, pooled embedding, vs base Qwen3-0.6B | L23                | 0.453 [0.435, 0.472] |

What it shows:

- **The same features inside and behind a connector have the same geometry and the same image use.** `control` and `external-arm-e` differ by +0.014 [+0.002, +0.026] in CKA, +0.005 [+0.001, +0.009] in 10-NN and -0.007 [-0.013, +0.000] in the ReCap gap; only the probe differs (+0.241 [+0.228, +0.253]), because the native rows are read after 26 layers of the backbone and the external ones at the connector output.
- **CKA fails on the direct pair.** `direct-distill` has one of the highest CKAs (0.307) and the smallest image use (0.065 nats/token), while `direct-ce` has the lowest CKA and nearly the same gap; distillation from SigLIP2 made the raw-patch model's pooled rows text-like without making them read.
- **SigLIP2 features are the most text-aligned and the most used:** `external-siglip2` leads in CKA, 10-NN and image use (over `external-arm-e`: CKA +0.056 [+0.046, +0.066], ReCap gap +0.314 [+0.299, +0.331]); the frozen SigLIP2 teacher's features reach CKA 0.465 with the base Qwen3-0.6B's L23 caption states, about what the caption-trained SigLIP2 tower reaches with its own LM, so caption training adds little cross-modal alignment to the SigLIP2 tower.
- **The conditional reader raises image use without changing geometry** (+0.072 [+0.065, +0.079] gap over `external-arm-e` at -0.005 [-0.017, +0.007] CKA), so the reader's gain is a reading effect, not a representation effect.
- The unpaired Wasserstein-Procrustes FOSCTTM stays at 0.37-0.64 (chance 0.5) for every arm and layer, as the tier-A smoke found; it does not separate arms and is not used.

What it implies for H\* and Phase 1b:

- The geometric similarity of image rows to text states is not what limits native image use at our scale: the native control and the external ARM-E arm match in both, and the large differences in use (SigLIP2 vs ARM-E, distilled vs raw patches) follow the visual prior, which fits H\*.
- D2.3 (teacher choice) is not supported by a geometry argument: SigLIP2's alignment with the LM is already high, and a DINOv3 comparison needs its gated weights; fund D2.3 only if E1.1's prior term is large and the captain obtains DINOv3.
- PT1/PT2 should be judged on use, not CKA: a moment match that changes CKA without changing image use would not count as success.

Caveats: six arms, one seed each; CKA is debiased linear CKA on pooled states (tier A's biased CKA is in each arm's `geometry.json` and gives the same ordering within 0.03); external arms are not fp32-matched references (bug B1 in their LMs; E1.1 replaces them); ReCap-256 overlaps the training stream, as everywhere in tier A.

## Log

- 2026-10-14: proposed by firstmate (svlm-campaign-linear) from the approved design report (section 14 decisions and the captain's two conditions).
- 2026-10-14: firstmate (svlm-phase0-diagnostics) filled in the commands, the bootstrap and the teacher pass; the rho thresholds of the decision rule (0.8 and 0.5) were added here to make "ranks" and "does not" concrete; jobs run under QoS `normal` on MIG slices per firstmate's instruction.
- 2026-10-14: the smoke showed that plain image resampling inflates CKA, so the bootstrapped CKA is the debiased estimator over half-samples; tier A's biased CKA stays in `geometry.json`.
- 2026-10-14: SMA-14 Approved in Linear; `sync` recorded commit f994147; `run.sh measure` from a checkout at that commit submitted jobs 361947-361960 (MIG, QoS normal), all completed; the stats job 362114 (CPU) completed. Most jobs started after the checkout had moved to SMA-13's approved commit 51a7d03 or its `running` record df95bef (their provenance records it); those commits are identical to f994147 outside `experiments/`, so they ran the approved code. Results collected and written up.
