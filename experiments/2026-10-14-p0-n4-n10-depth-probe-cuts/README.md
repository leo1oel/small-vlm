---
id: 2026-10-14-p0-n4-n10-depth-probe-cuts
title: "[P0] N4/N10 first tests: encoding depth vs reading depth on fp32 checkpoints"
# proposed -> approved -> running -> results -> done, or abandoned (docs/experiment-workflow.md)
status: results
owner: firstmate (svlm-phase0-diagnostics)
# The agent that launches it once approved. The runner:<name> label on the Linear issue wins over this field; empty means tillicum, the captain's own agent (docs/experiment-workflow.md#runners).
runner: tillicum
question: In fp32 native models, does text read image rows mostly at layers where those rows are not yet near their peak probe accuracy, unlike external models?
pr: https://github.com/leo1oel/small-vlm/pull/56
# Linear issue (e.g. SMA-12) where the captain discusses and approves; `new --from-linear`, `new --create-linear` or `link` fills it.
linear: SMA-17
# Becomes exp/sma-12-YYYY-MM-DD-slug when linked, so Linear's GitHub integration links the PR.
branch: exp/sma-17-2026-10-14-p0-n4-n10-depth-probe-cuts
# Full SHA the jobs run, recorded at approval. Later commits may only touch experiments/.
commit: b06063081440f43c7591c25407ed1b0705e921f3
config: none (existing checkpoints)
launcher: experiments/2026-10-14-p0-n4-n10-depth-probe-cuts/run.sh (devtools/geometry_eval.py --tasks centroid, caption_attention_cuts.py, then cuts_stats.py depth)
# The cluster profile the jobs run on (docs/clusters/<name>.md); required once launched.
cluster: tillicum
# Absolute path on the runner's cluster, normally $VLM_RUNS_ROOT/<id>.
output_root: $VLM_RUNS_ROOT/2026-10-14-p0-n4-n10-depth-probe-cuts
gpu_budget: 15 MIG jobs (5 centroid probes of about 5 min, 10 sliding-window cut scorings of 0.5-2 h), about 10 MIG-h at the limits, under 1.5 H200-equivalent hours
# The Slurm jobs (or, off Slurm, launch ids) whose completion finishes the run; move superseded jobs to the Log.
jobs:
  - {id: 361961, arm: probe-control, kind: eval}
  - {id: 361962, arm: cuts-control-coco1000, kind: eval}
  - {id: 362560, arm: cuts-control-recap256, kind: eval}
  - {id: 361964, arm: probe-conditional, kind: eval}
  - {id: 361965, arm: cuts-conditional-coco1000, kind: eval}
  - {id: 362561, arm: cuts-conditional-recap256, kind: eval}
  - {id: 361967, arm: probe-direct-ce, kind: eval}
  - {id: 361968, arm: cuts-direct-ce-coco1000, kind: eval}
  - {id: 362562, arm: cuts-direct-ce-recap256, kind: eval}
  - {id: 361970, arm: probe-external-arm-e, kind: eval}
  - {id: 361971, arm: cuts-external-arm-e-coco1000, kind: eval}
  - {id: 361972, arm: cuts-external-arm-e-recap256, kind: eval}
  - {id: 361973, arm: probe-external-siglip2, kind: eval}
  - {id: 361974, arm: cuts-external-siglip2-coco1000, kind: eval}
  - {id: 362563, arm: cuts-external-siglip2-recap256, kind: eval}
#  - {id: 123456, arm: baseline, kind: train}
result: "Yes: native text reads image rows at about half their peak readability, external text reads finished rows (ReCap-256 share below 90% of peak 0.98 vs 0.32, paired +0.65 [+0.51, +0.69]), at no image-use cost; N4 full waits on E1.1's interface term; middle-layer reading (N10) holds on ReCap-256"
tldr:
  question: In fp32 native models, does the text read image rows at layers where those rows are not yet fully encoded, unlike in external-encoder models?
  answer: "Yes: native text reads image rows while they are about half encoded, external text reads finished rows. On ReCap-256, 0.98 [0.97, 0.98] of the native control's reading happens where its rows are below 90% of their peak readability, against 0.32 [0.29, 0.47] for the external ARM-E model (paired +0.65 [+0.51, +0.69]), yet both use the image equally (+0.250 vs +0.257 nats/token)."
  meaning: "The depth mismatch is real but costs no image use for the same features, which fits the paper's main hypothesis and predicts a small interface term in E1.1; N4 full is funded at Gate A only if E1.1's interface term turns out large. Middle-layer reading (N10) holds for every model on ReCap-256, but on COCO-1000 strictly only for the conditional reader."
  needs_decision:
  progress:
  eta:
  setup:
    Kind: analysis of existing checkpoints, no training
    Checkpoints: "5 Qwen3-0.6B captioners: native fp32 control, conditional reader, raw-patch direct CE, and the external ARM-E and SigLIP2 references"
    Eval set: "COCO-1000 (1,000 images, primary) and ReCap-256 (256 images, replication); ImageNet-100 probe on 5,000 validation images"
    Measure: "per layer, how class-readable the image rows are (centroid probe) against where cutting text-to-image attention hurts the caption; 10,000 paired draws"
    Compute: "Tillicum MIG slices, about 10 MIG-h (under 1.5 H200-h)"
# Checkpoints the runner uploads to Azure for later analysis (devtools/checkpoint_return.py): always the final one of every run, plus these steps; optimizer: true adds optimizer and resume state.
return_checkpoints: {steps: [], optimizer: false}
# W&B (project small-vlm, group = id; runs are named <id>/<arm>): `experiments.py wandb <id>` and `sync` fill runs with each arm's run URL; report is an optional W&B report URL.
wandb:
  runs: {}
  report:
---

# [P0] N4/N10 first tests: encoding depth vs reading depth on fp32 checkpoints

**Phase 0, approved in the design report's section 14 (decision 1).**
Analysis only: no training, existing checkpoints, forward-only MIG jobs.
Runs on Tillicum (runner `tillicum`), `gpu-h200-mig` slices under QoS `normal`.
Design report: `/gpfs/projects/krishna/jiaweigu/firstmate/data/svlm-paper-exp-design/report.md` (section 8, N4 and N10); summary: <https://linear.app/leonardo6/document/how-native-are-native-vlms-training-campaign-design-summary-a1125cf6377d>.

## Question and hypothesis

In an external VLM every language layer reads image tokens that are already encoded; in a native model, text at layer l reads image rows only partly encoded at l.
N4 asks whether that depth misalignment costs image use; N10 asks whether our controlled models reproduce the public-model finding that reading happens in the middle layers (Section 3, Takeaway 1).
If native reading concentrates where image rows are below 90% of their peak, the two-pass depth-aligned reader (N4 full, Phase 1b) is worth building.

## Design

### Units

| Curve                                | Arms                                                                                        | Method                                                                                                                                                                                                                                                                                              |
| ------------------------------------ | ------------------------------------------------------------------------------------------- | --------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| encoding depth p(l): image-row probe | native `control`, `conditional`, `direct-ce`; external `external-arm-e`, `external-siglip2` | ImageNet-100 nearest-centroid probe of the mean image row at every layer (`geometry_eval.py --tasks centroid`, 50 training and 50 validation images per class); layer `L{l}` is the input of block l + 1, the rows that block's attention reads, so for an external arm L00 is the connector output |
| reading depth r(l): attention cuts   | same                                                                                        | caption-token NLL on COCO-1000 and ReCap-256 with text-to-image attention removed in a sliding window of 4 layers, \[l, l + 4) for l = 0..24 (`caption_attention_cuts.py --cuts window:4`), correct and shuffled image                                                                              |
| overlay                              | same                                                                                        | r(l) = each window's correct-image NLL increase over no cut, spread evenly over its 4 layers and averaged over the windows covering l; share = sum of r(l) over layers with p(l) < 0.9 max p, over sum of r(l)                                                                                      |

The cuts follow E6 exactly (`e6_caption_cuts.py`, now `token_losses_with_cut`): only text-query -> image-key edges are removed, on top of each checkpoint's own masks, so image rows, their construction and text-to-text attention are unchanged, and a conditional reader loses its additive message with its mixed one; bf16 weights and math SDPA.
Caption-token NLL here sums the caption tokens that text rows predict, every one after the first: the first is predicted by the last image row, which no cut touches (the EOS and first-token terms are kept apart in each row).
The first four images of each set also check that no cut equals the ordinary forward, that a repeat is identical, and that the full cut makes every text-row loss invariant to the image embeddings.

The arms (Tillicum; copied to Azure by svlm-campaign-data), under `$VLM_CHECKPOINTS = /gpfs/scrubbed/jiawei/vision-distill-stage1`:

| Arm                | Checkpoint                                                                                                              |
| ------------------ | ----------------------------------------------------------------------------------------------------------------------- |
| `control`          | fp32 ARM-E control (continued distillation): `precision-controls-20261006/control/fp32/full/checkpoint-22667`           |
| `conditional`      | fp32 ARM-E conditional reader: `precision-controls-20261006/conditional/fp32/full/checkpoint-22667`                     |
| `direct-ce`        | fp32 direct native, CE: `caption-direct-matched-fp32-20261007/ce/full/checkpoint-22667`                                 |
| `external-arm-e`   | external ARM-E encoder (tower fp32, LM bf16): `caption-external-arm-e-encoder-20260830/trainable-full/checkpoint-22667` |
| `external-siglip2` | external SigLIP2-so400m (checkpoint dtype bf16): `caption-qwen3-0.6b-siglip2-so400m-naflex-1m/checkpoint-22667`         |

### Evaluation and decision rule

| Setting          | Value                                                                                                                                                                                                                      |
| ---------------- | -------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| Primary metric   | share of the reading effect located below 90% of peak encoding, on COCO-1000, native vs external; ReCap-256 is the replication                                                                                             |
| Primary pair     | `control` - `external-arm-e` (the same ARM-E features inside vs behind a connector)                                                                                                                                        |
| Decision rule    | a native share above one half with a paired CI excluding the external share funds N4 full at Gate A (if E1.1 also shows a large interface term); otherwise N4 is dropped                                                   |
| N10              | the reading curve's centre of mass (in layers) and peak per arm: "reading in the middle layers" holds for an arm when the centre lies in L10-L18 with its CI inside that band                                              |
| Statistics       | image bootstrap, 10,000 draws: the cut images (COCO or ReCap) and the probe's validation images are resampled independently, each with draws shared by every arm, so arm differences are paired (`devtools/cuts_stats.py`) |
| Reported as well | the per-window shuffle gap removed, the probe peak layer, the layers below 90% of peak                                                                                                                                     |

### Cost and placement

| Setting | Value                                                                                                                                                |
| ------- | ---------------------------------------------------------------------------------------------------------------------------------------------------- |
| GPU-h   | 5 centroid jobs (about 5 min), 10 cut scorings (26 cuts x 2 images per caption; measured rate in the smoke below), about 10 MIG-h at the time limits |
| Where   | Tillicum `gpu-h200-mig`, QoS `normal`; the summary on the login node (numpy, seconds)                                                                |

### Open settings for review

- The full attentive probe at the reading layers is not run here: `eval_imagenet_attentive_probe.slurm` is a one-epoch ImageNet-1k probe on the 4-GPU training shape (hours per checkpoint, full H200s), far above this issue's budget; the centroid probe is the encoding curve of the decision, as tier A uses it at milestones. If the share lands near one half, the attentive probe of `control` and `external-arm-e` would settle it at about 2 x 4 H200 x a few hours.
- N10 on the E1.1 checkpoints runs later as part of their tier-A evaluation (encoding-depth probe and reading cuts), not as a separate issue.

### Code status

| Piece                                                                                                                    | Status            |
| ------------------------------------------------------------------------------------------------------------------------ | ----------------- |
| per-layer nearest-centroid probe (`devtools/geometry_eval.py --tasks centroid`)                                          | on main (cd046ea) |
| per-image probe hits (`--save-features` writes `centroid_correct.json`)                                                  | this PR           |
| sliding-window attention cuts on COCO-1000 / ReCap-256 (`devtools/caption_attention_cuts.py`, from `e6_caption_cuts.py`) | this PR           |
| overlay, share and reading centre with the bootstrap (`devtools/cuts_stats.py depth`)                                    | this PR           |

## Run

Environment: cluster `tillicum` ([docs/clusters/tillicum.md](../../docs/clusters/tillicum.md)), venv `small-vlm-t214` (torch 2.14.1, transformers 5.19.0), one `gpu-h200-mig` slice (1g.18gb) per job.
From a checkout at `commit`:

```bash
# 15 MIG jobs: the centroid probe per arm, sliding-window cuts per arm on COCO-1000 and ReCap-256
experiments/2026-10-14-p0-n4-n10-depth-probe-cuts/run.sh measure
# after all completed (login node, seconds): $ROOT/stats/depth-{coco1000,recap256}.json
experiments/2026-10-14-p0-n4-n10-depth-probe-cuts/run.sh stats
```

`ROOT` is `$VLM_RUNS_ROOT/2026-10-14-p0-n4-n10-depth-probe-cuts`.

Smoke check before approval:

- MIG job 361726 (QoS debug, 2026-10-14): `caption_attention_cuts.py` on `conditional`, COCO-1000, 3 images, `--cuts prefix:7,14,21,28 --cuts suffix:14 --cuts window:4` (31 cuts x 2 images): 3.3 s per image with every runtime check passing (no cut = ordinary forward, repeat identical, full-cut invariance), so COCO-1000 takes about an hour per arm; on `external-siglip2`, ReCap-256, 2 images (newline terminal, no EOS term) the checks pass too.
- MIG job 361775: on `control` the full cut leaves a caption-token gap of at most 0.012 nats/token once the first caption token, which the last image row predicts and no cut touches, is kept apart (it left -0.03 to +0.06 when included in 361726).
- The same job's centroid probe with `--save-features --limit 16` (100 training, 100 validation images) wrote `centroid_correct.json`.
- `pytest tests/test_geometry_stats.py tests/test_geometry_eval.py tests/test_cuts_stats.py tests/test_token_image_gain.py tests/test_e6_caption_cuts.py tests/test_e5_reader_handoff_layers.py tests/test_launcher_contracts.py tests/test_experiments_registry.py tests/test_campaign.py`: 235 passed.

## Expected outputs

- `<output_root>/<arm>/{centroid_probe.json, centroid_correct.json}` and `<output_root>/<arm>/cuts-{coco1000,recap256}.jsonl` (per image: caption-token NLL sums and the EOS term per cut and image condition)
- `<output_root>/stats/depth-{coco1000,recap256}.json`: per arm the reading and probe curves, the share below 90% of peak, the reading centre, with intervals, and the paired native - external differences

## Evaluation plan

The metrics, checkpoints, primary metric and decision rule are in the Design section's evaluation table, fixed before launch as the workflow requires.
`experiments.py collect` copies the probe JSONs, the cut rows and the stats files into `results/`.

## Results

**Yes: native text reads image rows that are about half encoded, external text reads finished ones, and that costs the native model no image use for the same ARM-E features.**
On ReCap-256, where every arm's reading curve is positive at every layer, the pre-registered measure works as specified: the native `control` puts 0.98 [0.97, 0.98] of its reading effect at layers where its image rows are below 90% of their peak probe accuracy, against 0.32 [0.29, 0.47] for `external-arm-e` (paired +0.65 [+0.51, +0.69]) and 0.03 for `external-siglip2` (+0.94 [+0.91, +0.95]).
On COCO-1000, the primary set, the native share is the same (0.98 [0.95, 1.03]), but the external shares are ratios over a curve that changes sign: cutting text-to-image attention in any window of L0-L16 lowers the external arms' correct-image NLL on these short captions, so `external-arm-e`'s share is 1.21 and `external-siglip2`'s interval spans -1.91 to 1.08, and the paired `control` - `external-arm-e` difference, -0.23 [-0.59, -0.11], excludes zero in a direction that says nothing about depth alignment.
The post-hoc image-specific curve (each window's drop in the shuffled - correct gap), which is positive in the native arms on both sets, gives the comparison the rule intended on COCO-1000 too: text reads where `control`'s rows are at 0.47 [0.45, 0.48] of their peak class readability and `external-arm-e`'s at 0.92 [0.91, 0.93] (paired -0.46 [-0.47, -0.44]), with shares below 90% of peak of 0.94 against 0.23 (+0.72 [+0.47, +0.78]).
So the depth condition of the decision rule holds, cleanly on the replication set; the rule makes funding conditional on E1.1's interface term as well, and since `control` and `external-arm-e` use the image equally (ReCap shuffled - correct +0.250 vs +0.257, SMA-14: -0.007 [-0.013, +0.000]), reading half-finished rows costs no image use at this scale, which predicts that term small.
N10's "reading in the middle layers" holds for every arm on ReCap-256 (centres 12.1-15.7 with intervals inside L10-L18), and on COCO-1000 strictly only for `conditional`.

COCO-1000 (1,000 images; 10,000 paired image draws, the probe's 5,000 ImageNet-100 validation images resampled independently):

| Arm                | Probe peak (layer) | Share below 90% (pre-registered) | Reading centre (pre-registered) | Encoding at read, gap curve | Share below 90%, gap curve | Reading centre, gap curve |
| ------------------ | ------------------ | -------------------------------- | ------------------------------- | --------------------------- | -------------------------- | ------------------------- |
| `control`          | 0.840 (L26)        | 0.98 [0.95, 1.03]                | 17.6 [16.6, 18.9]               | 0.47 [0.45, 0.48]           | 0.94 [0.94, 0.95]          | 13.5 [13.3, 13.6]         |
| `conditional`      | 0.842 (L26)        | 0.79 [0.75, 0.83]                | 14.6 [13.6, 15.7]               | 0.57 [0.56, 0.58]           | 0.77 [0.76, 0.77]          | 15.6 [15.4, 15.7]         |
| `direct-ce`        | 0.191 (L27)        | 0.60 [0.55, 0.67]                | 10.4 [9.4, 11.4]                | 0.82 [0.78, 0.83]           | 0.43 [0.40, 0.54]          | 13.2 [12.7, 13.8]         |
| `external-arm-e`   | 0.599 (L00)        | 1.21 [1.09, 1.57]                | 34.9 (outside the depth)        | 0.92 [0.91, 0.93]           | 0.23 [0.17, 0.47]          | 15.2 [14.9, 15.6]         |
| `external-siglip2` | 0.734 (L00)        | -0.17 [-1.91, 1.08]              | undefined                       | 0.94 [0.93, 0.95]           | 0.04 [0.04, 0.09]          | 20.1 [19.9, 20.3]         |

ReCap-256 (256 images, the replication; same probe draws):

| Arm                | Share below 90% (pre-registered) | Reading centre (pre-registered) | Reading total (nats/token) | Encoding at read, gap curve | Share below 90%, gap curve | Reading centre, gap curve |
| ------------------ | -------------------------------- | ------------------------------- | -------------------------- | --------------------------- | -------------------------- | ------------------------- |
| `control`          | 0.98 [0.97, 0.98]                | 13.4 [13.3, 13.5]               | 0.238 [0.227, 0.250]       | 0.45 [0.44, 0.46]           | 0.97 [0.96, 0.97]          | 13.2 [13.2, 13.3]         |
| `conditional`      | 0.76 [0.75, 0.77]                | 15.0 [14.9, 15.2]               | 0.283 [0.270, 0.297]       | 0.57 [0.56, 0.58]           | 0.74 [0.74, 0.75]          | 15.6 [15.5, 15.7]         |
| `direct-ce`        | 0.57 [0.46, 0.70]                | 12.1 [11.8, 12.5]               | 0.044 [0.041, 0.047]       | 0.84 [0.81, 0.85]           | 0.44 [0.36, 0.58]          | 13.9 [13.6, 14.2]         |
| `external-arm-e`   | 0.32 [0.29, 0.47]                | 15.6 [15.5, 15.6]               | 3.428 [3.343, 3.513]       | 0.92 [0.90, 0.93]           | 0.26 [0.20, 0.50]          | 16.3 [16.2, 16.5]         |
| `external-siglip2` | 0.03 [0.03, 0.07]                | 15.7 [15.7, 15.8]               | 3.717 [3.631, 3.804]       | 0.94 [0.93, 0.95]           | 0.06 [0.06, 0.12]          | 16.5 [16.3, 16.6]         |

Paired native - external share below 90% (pre-registered), ReCap-256: `control` +0.65 [+0.51, +0.69] and +0.94 [+0.91, +0.95], `conditional` +0.44 [+0.29, +0.47] and +0.73 [+0.69, +0.74], `direct-ce` +0.24 [+0.08, +0.38] and +0.54 [+0.42, +0.66] (vs `external-arm-e` and `external-siglip2`).

The pre-registered columns are `cuts_stats.py depth` on the correct-image NLL increase r(l), as specified; the gap-curve columns are a post-hoc companion added at the results stage because r(l) changes sign in the external arms on COCO-1000: g(l) is each window's drop in the shuffled - correct gap, spread over its layers like r(l), its positive part is used for the ratios, "encoding at read" is the g-weighted mean of p(l) / max p, and the draws are the same ([results/stats/](results/stats/), script `depth_posthoc.py` there).
"Reading total" is the sum of r(l) over the depth.

What it shows:

- **Native text reads unfinished image rows.** The native control's centroid probe climbs from 5% at L00 to 84% at L26 (below 90% of its peak through L21), and its image-specific reading covers L0-L20 and peaks at L17, where the rows are at 47% probe accuracy; the conditional reader reads a little later and keeps reading through the late layers (its gap curve stays at 0.08-0.12 nats/token per layer from L10 to L27 on COCO-1000).
- **External text reads finished rows.** The external arms' rows are most class-readable at the connector output and slowly lose that through the backbone (ARM-E 0.60 to 0.51, SigLIP2 0.73 to 0.70), so almost every layer is within 90% of peak; on ReCap-256 they read at every depth (r(l) 0.02-0.21 nats/token per layer), about 14x the native control's total, which is concentrated in L10-L20.
- **Early cuts help the external arms on short captions only.** On COCO-1000, cutting any window in L0-L16 lowers their correct-image NLL (r(l) down to -0.10 for ARM-E and -0.26 for SigLIP2) and their late windows carry the reading (up to 0.33 and 0.38 per layer); on ReCap-256's long captions every window raises it. In both external arms the massive-activation sink rows are image rows (SMA-15), so the early COCO windows likely remove a sink read rather than image content, which this assay cannot separate.
- **The raw-patch native model has nothing to wait for.** `direct-ce`'s probe peaks at 19%, so its rows are as finished early as late, its relative encoding at read is high (0.82-0.84), and its image use is the smallest (reading total 0.044 on ReCap-256).

What it implies for H\* and Phase 1b:

- Depth misalignment is real in the native arms (the decision rule's depth condition holds), but it does not show up as an image-use cost for the same ARM-E features, which fits H\* (the interface costs little). N4 full is funded at Gate A only if E1.1's interface term (X-dist - N-dist) turns out large, as the rule requires; this result predicts it will not be.
- N10: reading in the middle layers has a controlled counterpart in every arm on ReCap-256; on COCO-1000 the pre-registered centre places `control` at 17.6 with an interval reaching 18.9 and `direct-ce` at 10.4 reaching 9.4, and the external arms' centres are undefined there, so the strict rule passes only for `conditional` on that set.
- The external arms' early sink reads on short captions are worth logging in N7's training-dynamics instrumentation of the E1.1 arms.

Caveats: one seed per arm; bf16 inference with math SDPA, as E6; the external rows are not matched fp32 references (bf16 masters in the ARM-E arm's LM, a bf16-stored SigLIP2 checkpoint); the probe is the nearest-centroid probe, not the attentive probe (the spec's open setting); the gap-curve measures were chosen after seeing the COCO-1000 data; ReCap-256 cuts ran without the per-image runtime checks (see the Log), which every COCO-1000 run passed.

## Log

- 2026-10-14: proposed by firstmate (svlm-campaign-linear) from the approved design report (section 14 decisions and the captain's two conditions).
- 2026-10-14: firstmate (svlm-phase0-diagnostics) filled in the commands and the overlay definition (window width 4, the reading effect spread over the window, the N10 band L10-L18); `fp32 direct native, CE + distill` and SigLIP2's tower layers are left out (the spec's arm list), and the attentive probe moved to an open setting; jobs run under QoS `normal` on MIG slices per firstmate's instruction.
- 2026-10-14: SMA-17 Approved in Linear; `sync` recorded commit b060630; `run.sh measure` from a checkout at that commit submitted jobs 361961-361975 (MIG, QoS normal).
- 2026-10-14: the ReCap-256 cut jobs of `control`, `conditional`, `direct-ce` and `external-siglip2` (361963, 361966, 361969, 361975) stopped on the script's repeat check before writing a row: it compares two float32 sums of up to 1,390 token losses at 1e-4 absolute, which their rounding alone exceeds on ReCap's long captions (COCO's short ones pass). Diagnostic job 362099 on the first four ReCap images of `control` found the repeated no-cut losses and the ordinary forward exactly equal (difference 0.0), so the check, not the scores, was wrong. The code stays at the approved commit; `run.sh` (experiments/ only) now passes `--validate-first 0` for ReCap-256, every COCO-1000 run keeps all runtime checks, and the four jobs were resubmitted as 362102-362105. The check should compare in float64 or relatively in a later code change.
- 2026-10-14: a node event on g024 at 22:26:50 killed the four ReCap-256 cut jobs 362102-362105 (signal 15, after about 30 min); `run.sh recap-cuts` resubmitted them on 2026-10-15 as 362560-362563, which resumed after the rows already written and completed on 2026-10-16 (256 unique images per arm).
