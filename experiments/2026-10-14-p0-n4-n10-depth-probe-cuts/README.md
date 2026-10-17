---
id: 2026-10-14-p0-n4-n10-depth-probe-cuts
title: "[P0] N4/N10 first tests: encoding depth vs reading depth on fp32 checkpoints"
# proposed -> approved -> running -> results -> done, or abandoned (docs/experiment-workflow.md)
status: running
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
result: # one line, filled at the results stage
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

Filled at the results stage.

## Log

- 2026-10-14: proposed by firstmate (svlm-campaign-linear) from the approved design report (section 14 decisions and the captain's two conditions).
- 2026-10-14: firstmate (svlm-phase0-diagnostics) filled in the commands and the overlay definition (window width 4, the reading effect spread over the window, the N10 band L10-L18); `fp32 direct native, CE + distill` and SigLIP2's tower layers are left out (the spec's arm list), and the attentive probe moved to an open setting; jobs run under QoS `normal` on MIG slices per firstmate's instruction.
- 2026-10-14: SMA-17 Approved in Linear; `sync` recorded commit b060630; `run.sh measure` from a checkout at that commit submitted jobs 361961-361975 (MIG, QoS normal).
- 2026-10-14: the ReCap-256 cut jobs of `control`, `conditional`, `direct-ce` and `external-siglip2` (361963, 361966, 361969, 361975) stopped on the script's repeat check before writing a row: it compares two float32 sums of up to 1,390 token losses at 1e-4 absolute, which their rounding alone exceeds on ReCap's long captions (COCO's short ones pass). Diagnostic job 362099 on the first four ReCap images of `control` found the repeated no-cut losses and the ordinary forward exactly equal (difference 0.0), so the check, not the scores, was wrong. The code stays at the approved commit; `run.sh` (experiments/ only) now passes `--validate-first 0` for ReCap-256, every COCO-1000 run keeps all runtime checks, and the four jobs were resubmitted as 362102-362105. The check should compare in float64 or relatively in a later code change.
- 2026-10-14: a node event on g024 at 22:26:50 killed the four ReCap-256 cut jobs 362102-362105 (signal 15, after about 30 min); `run.sh recap-cuts` resubmitted them on 2026-10-15 as 362560-362563, which resumed after the rows already written and completed on 2026-10-16 (256 unique images per arm).
