---
id: 2026-10-14-p0-pt5-dispersion-geometry
title: "[P0] PT5 Cosine dispersion, effective dimension and norm spread along depth"
# proposed -> approved -> running -> results -> done, or abandoned (docs/experiment-workflow.md)
status: done
owner: firstmate (svlm-phase0-diagnostics)
# The agent that launches it once approved. The runner:<name> label on the Linear issue wins over this field; empty means tillicum, the captain's own agent (docs/experiment-workflow.md#runners).
runner: tillicum
question: Do native image rows and visual messages sit far from the text rows' cosine dispersion and norm spread at the reading layers, while external arms after the connector sit close?
pr: https://github.com/leo1oel/small-vlm/pull/54
# Linear issue (e.g. SMA-12) where the captain discusses and approves; `new --from-linear`, `new --create-linear` or `link` fills it.
linear: SMA-15
# Becomes exp/sma-12-YYYY-MM-DD-slug when linked, so Linear's GitHub integration links the PR.
branch: exp/sma-15-2026-10-14-p0-pt5-dispersion-geometry
# Full SHA the jobs run, recorded at approval. Later commits may only touch experiments/.
commit: 86bd02c10dd6142d8eea70218a01c83a7f6308b1
config: none (existing checkpoints)
launcher: experiments/2026-10-14-p0-pt5-dispersion-geometry/run.sh (devtools/geometry_eval.py --save-features, then devtools/geometry_stats.py)
# The cluster profile the jobs run on (docs/clusters/<name>.md); required once launched.
cluster: tillicum
# Absolute path on the runner's cluster, normally $VLM_RUNS_ROOT/<id>.
output_root: $VLM_RUNS_ROOT/2026-10-14-p0-pt5-dispersion-geometry
gpu_budget: 6 MIG jobs of about 10 min (1 h limit each), under 0.2 H200-equivalent hours, plus one CPU job
# The Slurm jobs (or, off Slurm, launch ids) whose completion finishes the run; move superseded jobs to the Log.
jobs:
  - {id: 361941, arm: external-siglip2, kind: eval}
  - {id: 361942, arm: direct-ce, kind: eval}
  - {id: 361943, arm: direct-distill, kind: eval}
  - {id: 361944, arm: conditional, kind: eval}
  - {id: 361945, arm: control, kind: eval}
  - {id: 361946, arm: external-arm-e, kind: eval}
  - {id: 362086, arm: stats, kind: eval}
#  - {id: 123456, arm: baseline, kind: train}
result: "Native visual messages sit farther from the text rows than external ones at L13-L20, mostly in norm spread (trimmed kappa 0.71 vs 0.22; control - external ARM-E +0.49 [+0.48, +0.51]) and slightly in omega (+0.015); native image rows are not farther in omega (-0.006); the conditional reader brings message kappa to the external level"
tldr:
  question: Do native image rows and visual messages sit farther from the text rows in direction (cosine dispersion) and norm spread than external arms' do after their connector?
  answer: "Yes for the visual messages, no for the image rows. Native messages vary in norm about three times as much as external ones (trimmed kappa 0.71 vs 0.22; control minus external ARM-E +0.494 [+0.477, +0.510]) and differ slightly in direction (+0.015 [+0.013, +0.016]); native image rows are not farther from the text (-0.006 [-0.009, -0.004]). The conditional reader brings message spread to the external level."
  meaning: "The native interface's anomaly is small, uneven messages, not unreadable image directions, which fits the main hypothesis. It motivated PT2 (the native K/V moment match), which SMA-16 then found does not remove the penalty, so the norm-spread anomaly stays open."
  needs_decision:
  progress:
  eta:
  setup:
    Kind: analysis of existing checkpoints, no training
    Checkpoints: "six fp32 references: native control, conditional reader, direct CE, direct CE + distillation, external ARM-E, external SigLIP2"
    Eval set: "COCO-1000, 1,000 images with reference captions, every layer, 8 sampled rows per image and kind; reading layers L13-L20"
    Statistics: "cosine dispersion (omega), norm spread (kappa, trimmed of massive-activation rows), effective dimension; 2,000 paired image draws"
    Compute: "Tillicum, 6 MIG jobs of about 10 min (under 0.2 H200-equivalent hours), plus one CPU job"
# Checkpoints the runner uploads to Azure for later analysis (devtools/checkpoint_return.py): always the final one of every run, plus these steps; optimizer: true adds optimizer and resume state.
return_checkpoints: {steps: [], optimizer: false}
# W&B (project small-vlm, group = id; runs are named <id>/<arm>): `experiments.py wandb <id>` and `sync` fill runs with each arm's run URL; report is an optional W&B report URL.
wandb:
  runs: {}
  report:
---

# [P0] PT5 Cosine dispersion, effective dimension and norm spread along depth

**Phase 0, approved in the design report's section 14 (decision 1).**
Analysis only: no training, existing checkpoints, six forward-only MIG jobs and one CPU job.
Runs on Tillicum (runner `tillicum`), `gpu-h200-mig` slices under QoS `normal`.
Design report: `/gpfs/projects/krishna/jiaweigu/firstmate/data/svlm-paper-exp-design/report.md` (section 7.2, PT5); summary: <https://linear.app/leonardo6/document/how-native-are-native-vlms-training-campaign-design-summary-a1125cf6377d>.

## Question and hypothesis

2610.18598 (PORTAL) shows that what matters to a normalized language model is the spread of token directions: cosine dispersion omega, effective dimension and norm spread kappa; PORTAL moves CLIP patches from omega 0.23 to about 0.10, toward text embeddings' 0.05.
If native image rows and messages are far from the text rows at the reading layers, the draft's "messages are too weak" finding (and the norm-discrepancy result of 2512.08374) gets a geometric footing.
The same measurement runs later on every E1.1 checkpoint as part of tier A.

## Design

### Units

| Rows measured                                                                                                  | Checkpoints             | Statistics per layer                                                                           |
| -------------------------------------------------------------------------------------------------------------- | ----------------------- | ---------------------------------------------------------------------------------------------- |
| image rows (8 sampled per image)                                                                               | the six fp32 references | omega (std of pairwise cosine), effective dimension (participation ratio), kappa (norm spread) |
| visual messages at caption positions (the image part of the attention update, including a reader's own output) | all six                 | same                                                                                           |
| caption rows of the same forward (8 sampled per caption); Qwen3-0.6B's input embedding table at L00            | all six                 | same                                                                                           |

Every layer L00 (the spliced input rows) to L28, on the 1,000 COCO-1000 images with their reference captions, raw residual states, as tier A's `geometry_eval.py` measures them.
The visual message is `reader_handoff_audit.ReaderCapture`'s: the mixed attention's image-V part through the text output projection plus the conditional reader's separate W_O output, checked per layer against the real attention output (relative error at most 2.5%).

The six fp32 references (Tillicum; copied to Azure by svlm-campaign-data because `/gpfs/scrubbed` purges after 60 idle days):

| Arm                | Checkpoint (under `$VLM_CHECKPOINTS = /gpfs/scrubbed/jiawei/vision-distill-stage1`)                                     |
| ------------------ | ----------------------------------------------------------------------------------------------------------------------- |
| `control`          | fp32 ARM-E control (continued distillation): `precision-controls-20261006/control/fp32/full/checkpoint-22667`           |
| `conditional`      | fp32 ARM-E conditional reader: `precision-controls-20261006/conditional/fp32/full/checkpoint-22667`                     |
| `direct-ce`        | fp32 direct native, CE: `caption-direct-matched-fp32-20261007/ce/full/checkpoint-22667`                                 |
| `direct-distill`   | fp32 direct native, CE + distill: `caption-direct-matched-fp32-20261007/distill/full/checkpoint-22667`                  |
| `external-arm-e`   | external ARM-E encoder (tower fp32, LM bf16): `caption-external-arm-e-encoder-20260830/trainable-full/checkpoint-22667` |
| `external-siglip2` | external SigLIP2-so400m (checkpoint dtype bf16): `caption-qwen3-0.6b-siglip2-so400m-naflex-1m/checkpoint-22667`         |

### Evaluation and decision rule

| Setting          | Value                                                                                                                                                                                                                                                                                                                                                                           |
| ---------------- | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| Reading layers   | L13-L20 (0.46-0.71 of the 28-layer depth), averaged within each bootstrap draw                                                                                                                                                                                                                                                                                                  |
| Primary metric   | the distance of image rows from the caption rows at the reading layers, `omega_image_distance` = mean over L13-L20 of \|omega_image - omega_caption\|, and the same for kappa and for visual messages                                                                                                                                                                           |
| Primary contrast | native `control` - `external-arm-e` (the same ARM-E features inside vs behind a connector); the other native - external pairs as secondary rows                                                                                                                                                                                                                                 |
| Decision rule    | native distance larger than external with a paired 95% CI excluding zero, for omega or kappa of image rows or messages: motivates PT2 (native moment match) and supports the geometric reading of Section 5; no such difference: Section 5 goes to the visual-prior framing                                                                                                     |
| Statistics       | image-level bootstrap, 2,000 draws shared by every arm, so arm differences are paired; in a draw, rows of two images pair as often as both were drawn and two rows of one image pair once per draw of that image, never across its copies (otherwise resampling doubles the weight of within-image pairs); kappa and means are weighted by draws (`devtools/geometry_stats.py`) |
| Reported as well | effective dimension per layer (point values, `geometry.json`), intra-image omega, kappa without rows above 10x the layer's median norm (the massive-activation caption rows dominate the text rows' norm spread at L03-L27: kappa_caption is about 3 there on the fp32 control), and the input-embedding omega 0.073                                                            |

### Cost and placement

| Setting | Value                                                                                                              |
| ------- | ------------------------------------------------------------------------------------------------------------------ |
| GPU-h   | six MIG jobs, about 9 min each (tier A's geometry took 514 s on the fp32 control), under 0.2 H200-equivalent hours |
| CPU     | one job of 4 CPUs and 32 GB for the bootstrap, about 15 min                                                        |
| Where   | Tillicum `gpu-h200-mig`, QoS `normal`; the CPU job on the default partition with no GPU                            |

### Code status

| Piece                                                                                                                                 | Status            |
| ------------------------------------------------------------------------------------------------------------------------------------- | ----------------- |
| PT5 omega / effective dimension / kappa per layer (`devtools/geometry_eval.py`)                                                       | on main (cd046ea) |
| messages including the conditional reader's output, per-image feature dump (`--save-features`)                                        | this PR           |
| image-bootstrap intervals and paired arm differences (`devtools/geometry_stats.py`), generic launcher (`devtools/analysis_job.slurm`) | this PR           |

## Run

Environment: cluster `tillicum` ([docs/clusters/tillicum.md](../../docs/clusters/tillicum.md)), venv `small-vlm-t214` (torch 2.14.1, transformers 5.19.0), one `gpu-h200-mig` slice (1g.18gb) per job, bf16 inference as tier A's geometry.
From a checkout at `commit`:

```bash
# six MIG jobs: geometry_eval.py --tasks geometry --save-features on each arm
experiments/2026-10-14-p0-pt5-dispersion-geometry/run.sh geometry
# after all six completed: one CPU job, geometry_stats.py -> $ROOT/stats/pt5.json
experiments/2026-10-14-p0-pt5-dispersion-geometry/run.sh stats
```

`ROOT` is `$VLM_RUNS_ROOT/2026-10-14-p0-pt5-dispersion-geometry`.

Smoke check before approval:

- MIG job 361726 (QoS debug, 2026-10-14): `geometry_eval.py --tasks geometry,centroid --save-features --limit 16` on `conditional` and `--tasks geometry` on `external-siglip2`, 6 s of measurement each after loading (tier A's full 1,000 pairs took 514 s); the reader-aware message capture closes on the real attention output within 0.35% (conditional) and 0.25% (SigLIP2) per layer, and the conditional reader's caption-position write is 2.5-3.8% of the residual at L12-L18 where its mixed part alone is 0.4-0.9%.
- `geometry_stats.py` on those two smoke arms: after this smoke showed that resampling with replacement inflates CKA (draws 0.97-0.99 against a point value of 0.53), CKA now uses half-samples and omega never pairs copies of one image; every point estimate then lies inside its interval except a few absolute distances near zero.
- CPU job 361761: the bootstrap of two full-size synthetic arms (1,000 images, 29 layers, 8 rows of 1,024 dims per image and kind, 2,000 draws) took 218 s and 4.4 GB, so six arms fit the 1 h, 32 GB request.
- `pytest tests/test_geometry_stats.py tests/test_geometry_eval.py tests/test_cuts_stats.py tests/test_token_image_gain.py tests/test_e6_caption_cuts.py tests/test_e5_reader_handoff_layers.py tests/test_launcher_contracts.py tests/test_experiments_registry.py tests/test_campaign.py`: 235 passed.

## Expected outputs

- `<output_root>/<arm>/geometry.json` (per-layer point values, tier A's format) and `geometry_features.npz` (per-image material, about 1.5 GB, not collected)
- `<output_root>/stats/pt5.json`: per arm and layer the statistics with 95% intervals, reading-layer aggregates, and the paired native - external differences

## Evaluation plan

The metrics, checkpoints, primary metric and decision rule are in the Design section's evaluation table, fixed before launch as the workflow requires.
`experiments.py collect` copies each arm's `geometry.json` and the stats file into `results/`.

## Results

**Yes for the visual messages, no for the image rows.** At the reading layers native visual messages sit farther from the text rows than external ones in both cosine dispersion and (above all) norm spread, while native image rows are as close to the text rows' omega as the external arms' are, or closer.
On the primary pair, `control` - `external-arm-e` (the same ARM-E features inside vs behind a connector), the message distance is +0.015 [+0.013, +0.016] in omega and +0.49 [+0.48, +0.51] in trimmed kappa, the image-row distance -0.006 [-0.009, -0.004] in omega and +0.05 [+0.04, +0.07] in trimmed kappa.
By the decision rule this motivates PT2 and supports a geometric reading of Section 5, but the effect lives in the norm spread of the messages, not in the direction of the image rows.

Reading-layer means (L13-L20, COCO-1000, 1,000 images; 95% intervals in [results/stats/pt5.json.gz](results/stats/pt5.json.gz)):

| Arm                | omega image / caption / message | kappa image / caption / message (trimmed) | write (message / residual) |
| ------------------ | ------------------------------- | ----------------------------------------- | -------------------------- |
| `control`          | 0.118 / 0.111 / 0.156           | 0.210 / 0.109 / 0.710                     | 0.046                      |
| `conditional`      | 0.131 / 0.113 / 0.170           | 0.281 / 0.130 / 0.235                     | 0.040                      |
| `direct-ce`        | 0.110 / 0.115 / 0.203           | 0.053 / 0.091 / 0.707                     | 0.033                      |
| `direct-distill`   | 0.149 / 0.112 / 0.192           | 0.267 / 0.103 / 0.964                     | 0.018                      |
| `external-arm-e`   | 0.089 / 0.097 / 0.126           | 0.063 / 0.111 / 0.219                     | 0.119                      |
| `external-siglip2` | 0.073 / 0.097 / 0.127           | 0.057 / 0.090 / 0.212                     | 0.146                      |

| Native - external (distance from the caption rows) | omega image             | omega message           | kappa image (trimmed)   | kappa message (trimmed) |
| -------------------------------------------------- | ----------------------- | ----------------------- | ----------------------- | ----------------------- |
| `control` - `external-arm-e`                       | -0.006 [-0.009, -0.004] | +0.015 [+0.013, +0.016] | +0.053 [+0.038, +0.069] | +0.494 [+0.477, +0.510] |
| `control` - `external-siglip2`                     | -0.012 [-0.014, -0.010] | +0.014 [+0.012, +0.016] | +0.067 [+0.053, +0.083] | +0.479 [+0.463, +0.495] |
| `conditional` - `external-arm-e`                   | -0.002 [-0.004, +0.002] | +0.026 [+0.024, +0.028] | +0.102 [+0.085, +0.118] | -0.003 [-0.019, +0.012] |
| `conditional` - `external-siglip2`                 | -0.007 [-0.010, -0.004] | +0.026 [+0.024, +0.028] | +0.116 [+0.099, +0.132] | -0.017 [-0.033, -0.003] |
| `direct-ce` - `external-arm-e`                     | -0.007 [-0.009, -0.005] | +0.057 [+0.055, +0.059] | -0.010 [-0.012, -0.007] | +0.508 [+0.499, +0.517] |
| `direct-ce` - `external-siglip2`                   | -0.013 [-0.015, -0.011] | +0.057 [+0.055, +0.059] | +0.005 [+0.003, +0.007] | +0.494 [+0.485, +0.502] |
| `direct-distill` - `external-arm-e`                | +0.017 [+0.013, +0.021] | +0.049 [+0.048, +0.051] | +0.116 [+0.102, +0.131] | +0.753 [+0.742, +0.764] |
| `direct-distill` - `external-siglip2`              | +0.011 [+0.008, +0.014] | +0.049 [+0.048, +0.051] | +0.130 [+0.115, +0.145] | +0.739 [+0.728, +0.749] |

Distances are |statistic of image rows or messages - statistic of the caption rows| at the same layer, averaged over L13-L20 within each of 2,000 paired image draws; positive differences mean the native arm sits farther from the text rows.

What it shows:

- **Native messages vary in norm about three times as much as external ones.** Trimmed kappa of the visual message is 0.71 (`control`), 0.71 (`direct-ce`) and 0.96 (`direct-distill`) against 0.22 and 0.21 for the two external arms, with caption rows at 0.09-0.13; the message RMS over the residual (`write`) is 1.8-4.6% in native arms against 11.9-14.6% in external arms, so native messages are both small and uneven, which is the geometric form of "messages are too weak".
- **The conditional reader fixes the spread.** Its messages (mixed part plus the separate W_O) have trimmed kappa 0.235, the external arms' value (`conditional` - `external-arm-e` -0.003 [-0.019, +0.012]); its write stays small (4.0%), so the reader evens out message norms without making them larger.
- **Direction is not the problem.** Message omega is 0.16-0.20 in native arms against 0.13 external, a real but small gap next to the input embeddings' 0.073; native image rows have omega 0.11-0.15, close to the caption rows' 0.11, and the external arms' image rows are the ones farther from the text (0.07-0.09 against 0.10).
- **Where the attention sink sits.** Untrimmed kappa is dominated by a few massive-activation rows: in every native arm they are caption rows (caption kappa 2.7-3.0 at L13-L20, 0.09-0.13 once rows above 10x the layer median are dropped), in both external arms image rows (image kappa 4.0-4.6, 0.06 trimmed). The native models moved the sink from the first sequence position (an image row) into the text, which is why the decision uses the trimmed kappa.
- **Image-row norm spread** is larger in the transplanted native arms (trimmed kappa 0.21-0.28) than external (0.06); `direct-ce` (raw patches, no Stage-1) is the exception at 0.05.

What it implies for H\* and Phase 1b:

- The geometry gives no sign that native image rows are unreadable in direction, which fits H\* (the gap is a visual-prior gap, not an interface gap); the interface-side anomaly is the size and unevenness of the messages, which the conditional reader repairs in spread but not in size.
- PT2 (the native K/V moment match) is motivated by the message norm spread: matching image-row key and value statistics to the text rows' acts on exactly the quantities that make messages uneven; fund it at Gate A as planned, with PT5 rerun on its checkpoint as the direct check.
- D2.8's readers (and PT6's moment-matched W_O) should be judged on message kappa as well as on image use: the existing conditional reader already brings kappa to the external level, so a reader that also raises `write` is the open question.

Caveats: one seed per arm; bf16 inference, as tier A's geometry; the external SigLIP2 checkpoint is stored in bf16 and the external ARM-E arm's LM trained with bf16 masters (bug B1), so the external rows are not matched fp32 references (E1.1 provides those); 8 sampled rows per image and kind; intervals cover image sampling only.

## Log

- 2026-10-14: proposed by firstmate (svlm-campaign-linear) from the approved design report (section 14 decisions and the captain's two conditions).
- 2026-10-14: firstmate (svlm-phase0-diagnostics) filled in the commands, the bootstrap and the reader-aware message capture; jobs run under QoS `normal` on MIG slices per firstmate's instruction (the debug slot is shared).
- 2026-10-14: the smoke showed that plain resampling doubles the weight of within-image pairs in omega; a draw now pairs two rows of one image once per draw of it.
- 2026-10-14: SMA-15 Approved in Linear; `sync` recorded commit 86bd02c; `run.sh geometry` from a checkout at that commit submitted jobs 361941-361946 (MIG, QoS normal), all completed in 262-305 s each; the stats job 362086 (CPU) completed. The six geometry jobs started after the checkout had moved to SMA-13's approved commit 51a7d03 for the next launch (their provenance records it); the two commits are identical outside `experiments/`, so they ran the approved code. Results collected and written up.
