---
id: 2026-10-14-p0-message-norms-layer-cuts-fp32
title: "[P0] P0.3 Re-measure message norms, visual writing and layer cuts on fp32 checkpoints"
# proposed -> approved -> running -> results -> done, or abandoned (docs/experiment-workflow.md)
status: running
owner: firstmate (svlm-phase0-diagnostics)
# The agent that launches it once approved. The runner:<name> label on the Linear issue wins over this field; empty means tillicum, the captain's own agent (docs/experiment-workflow.md#runners).
runner: tillicum
question: Do the draft's Section-5 mechanisms (visual messages at 0.7-1.6% of the text-state norm, gain x64 recovering class information, the layer-cut and writing tables) still hold on fp32-trained checkpoints?
pr: https://github.com/leo1oel/small-vlm/pull/57
# Linear issue (e.g. SMA-12) where the captain discusses and approves; `new --from-linear`, `new --create-linear` or `link` fills it.
linear: SMA-13
# Becomes exp/sma-12-YYYY-MM-DD-slug when linked, so Linear's GitHub integration links the PR.
branch: exp/sma-13-2026-10-14-p0-message-norms-layer-cuts-fp32
# Full SHA the jobs run, recorded at approval. Later commits may only touch experiments/.
commit: 51a7d0308f846ee53867e8df7fa7f63fba981714
config: none (existing checkpoints)
launcher: experiments/2026-10-14-p0-message-norms-layer-cuts-fp32/run.sh (devtools/reader_handoff_audit.py, geometry_eval.py, caption_attention_cuts.py, then claims.py)
# The cluster profile the jobs run on (docs/clusters/<name>.md); required once launched.
cluster: tillicum
# Absolute path on the runner's cluster, normally $VLM_RUNS_ROOT/<id>.
output_root: $VLM_RUNS_ROOT/2026-10-14-p0-message-norms-layer-cuts-fp32
gpu_budget: 26 MIG jobs of 5-30 min (6 ImageNet handoff audits, 10 caption-position message measurements, 10 cut scorings), about 6 MIG-h at the time limits, under 1 H200-equivalent hour
# The Slurm jobs (or, off Slurm, launch ids) whose completion finishes the run; move superseded jobs to the Log.
jobs:
  - {id: 361976, arm: handoff-control, kind: eval}
  - {id: 361977, arm: handoff-conditional, kind: eval}
  - {id: 361978, arm: handoff-control-bf16, kind: eval}
  - {id: 361979, arm: handoff-direct-ce, kind: eval}
  - {id: 361980, arm: handoff-external-arm-e, kind: eval}
  - {id: 361981, arm: handoff-e5-control, kind: eval}
  - {id: 361982, arm: messages-control-coco1000, kind: eval}
  - {id: 361983, arm: cuts-control-coco1000, kind: eval}
  - {id: 361984, arm: messages-control-recap256, kind: eval}
  - {id: 362107, arm: cuts-control-recap256, kind: eval}
  - {id: 361986, arm: messages-conditional-coco1000, kind: eval}
  - {id: 361988, arm: cuts-conditional-coco1000, kind: eval}
  - {id: 361989, arm: messages-conditional-recap256, kind: eval}
  - {id: 362108, arm: cuts-conditional-recap256, kind: eval}
  - {id: 361993, arm: messages-control-bf16-coco1000, kind: eval}
  - {id: 361994, arm: cuts-control-bf16-coco1000, kind: eval}
  - {id: 361995, arm: messages-control-bf16-recap256, kind: eval}
  - {id: 362109, arm: cuts-control-bf16-recap256, kind: eval}
  - {id: 361997, arm: messages-direct-ce-coco1000, kind: eval}
  - {id: 361998, arm: cuts-direct-ce-coco1000, kind: eval}
  - {id: 361999, arm: messages-direct-ce-recap256, kind: eval}
  - {id: 362110, arm: cuts-direct-ce-recap256, kind: eval}
  - {id: 362001, arm: messages-external-arm-e-coco1000, kind: eval}
  - {id: 362002, arm: cuts-external-arm-e-coco1000, kind: eval}
  - {id: 362003, arm: messages-external-arm-e-recap256, kind: eval}
  - {id: 362111, arm: cuts-external-arm-e-recap256, kind: eval}
#  - {id: 123456, arm: baseline, kind: train}
result: # one line, filled at the results stage
# Checkpoints the runner uploads to Azure for later analysis (devtools/checkpoint_return.py): always the final one of every run, plus these steps; optimizer: true adds optimizer and resume state.
return_checkpoints: {steps: [], optimizer: false}
# W&B (project small-vlm, group = id; runs are named <id>/<arm>): `experiments.py wandb <id>` and `sync` fill runs with each arm's run URL; report is an optional W&B report URL.
wandb:
  runs: {}
  report:
---

# [P0] P0.3 Re-measure message norms, visual writing and layer cuts on fp32 checkpoints

**Phase 0, approved in the design report's section 14 (decision 1).**
Analysis only: no training, existing checkpoints, forward-only MIG jobs.
Runs on Tillicum (runner `tillicum`), `gpu-h200-mig` slices under QoS `normal`.
Design report: `/gpfs/projects/krishna/jiaweigu/firstmate/data/svlm-paper-exp-design/report.md` (sections 3.2 and 4); summary: <https://linear.app/leonardo6/document/how-native-are-native-vlms-training-campaign-design-summary-a1125cf6377d>.

## Question and hypothesis

Tables 8, 11 and 12 (Appendices I, L, M) were measured on bf16-era checkpoints over a fixed 12-image set (Table 12) or 500 held-out ImageNet images (Tables 8 and 11), so they carry B1.
If the fp32 messages are still a small fraction of the text-state norm and a gain still recovers class information, the "messages are too weak" mechanism survives; if not, Section 5 is rewritten around the visual prior (H\*).
PT5's dispersion and norm-spread measurements (SMA-15) add the geometric view.

## Design

### Units

| Unit                                     | Arms                                                                                         | Measurement                                                                                                                                                                                                                                                                                                             | Eval set                                                                                     |
| ---------------------------------------- | -------------------------------------------------------------------------------------------- | ----------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- | -------------------------------------------------------------------------------------------- |
| Message norms and gain (Table 8, App. I) | `control`, `conditional`, `control-bf16`, `external-arm-e`, `direct-ce`, anchor `e5-control` | E5's handoff audit (`reader_handoff_audit.py`, every layer): the visual message's L2 norm over the residual it enters (`write`), text-to-image attention mass, and held-out nearest-centroid class accuracy of the message and of the text state; the L28 message scaled by gains 0-64 and replayed through the L28 FFN | ImageNet, 100 classes x 20 images (15 fit, 5 held out), prompt "A photo of", last text query |
| Message norms at caption positions       | the same five fp32 / bf16 arms                                                               | `write` and attention mass per layer at every caption position (`geometry_eval.py` with the reader-aware message capture)                                                                                                                                                                                               | COCO-1000 and ReCap-256                                                                      |
| Visual writing (Table 11, App. L)        | the handoff audit above                                                                      | per-layer `write` and class readout of the message and the text state                                                                                                                                                                                                                                                   | as Table 8                                                                                   |
| Layer cuts (Table 12, App. M)            | `control`, `conditional`, `control-bf16`, `direct-ce`, `external-arm-e`                      | caption-token NLL with text-to-image attention cut in layers \[0, d) for d = 7, 14, 21, 28 and in \[14, 28), correct and shuffled image (`caption_attention_cuts.py`, E6's interventions and checks)                                                                                                                    | COCO-1000 and ReCap-256                                                                      |

Arms, under `$VLM_CHECKPOINTS = /gpfs/scrubbed/jiawei/vision-distill-stage1`:

| Arm              | Checkpoint                                                                                                                                                               |
| ---------------- | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------ |
| `control`        | fp32 ARM-E control (continued distillation): `precision-controls-20261006/control/fp32/full/checkpoint-22667`                                                            |
| `conditional`    | fp32 ARM-E conditional reader: `precision-controls-20261006/conditional/fp32/full/checkpoint-22667`                                                                      |
| `control-bf16`   | the same control with bf16 master weights: `precision-controls-20261006/control/bf16_legacy/full/checkpoint-22667`                                                       |
| `direct-ce`      | fp32 direct native, CE: `caption-direct-matched-fp32-20261007/ce/full/checkpoint-22667`                                                                                  |
| `external-arm-e` | external ARM-E encoder (tower fp32, LM bf16): `caption-external-arm-e-encoder-20260830/trainable-full/checkpoint-22667`                                                  |
| `e5-control`     | the bf16-era control E5 measured: `caption-native-arm-e-attn-copy-continued-distill-20260828/attempt-2/full/checkpoint-22667`, rerun to check the protocol reproduces E5 |

The bf16-era references are E5's existing outputs for the bf16-era control, conditional reader and external ARM-E (`$VLM_RUNS_ROOT/capeval/analysis/reader-handoff-e5-complete-20260923/{control,conditional,external}/`, jobs 324105\_[0-2]) and E6's fixed-12 cuts (`artifacts/e6-validated-summary-20260923.json` in the main checkout); `claims.py` scores both eras with the same code.

### Claims and decision rule

Each claim of Tables 8, 11 and 12 is a signed difference in [claims.json](claims.json), with the bf16-era value it was published with:

| Claim | Difference (b - a)                                                                                        | bf16-era value                                                   |
| ----- | --------------------------------------------------------------------------------------------------------- | ---------------------------------------------------------------- |
| T8.1  | L28 write: `external-arm-e` - `control` (native messages are small)                                       | E5: +2.5 pts (4.04% vs 1.50%)                                    |
| T8.2  | `control` L28: message class accuracy - text-state accuracy (the message carries more)                    | E5: +23.6 pts (55.6 vs 32.0)                                     |
| T8.3  | `control` L28: text-state accuracy at gain 64 - at gain 1                                                 | E5: +12.4 pts (44.4 vs 32.0)                                     |
| T8.4  | caption-position write at the reading layers L13-L20: `external-arm-e` - `control` (COCO-1000, ReCap-256) | not measured in the bf16 era (new)                               |
| T11.1 | write at L14, L21, L28: `conditional` - `control`                                                         | E5: +9.3, +13.8, +11.6 pts                                       |
| T11.2 | text-state accuracy at L21, L28: `conditional` - `control`                                                | E5: +17.8, +34.4 pts                                             |
| T11.3 | attention image mass at L14: `conditional` - `control` (the reader writes more while attending less)      | E5: -3.0 pts (0.52% vs 3.51%)                                    |
| T12.1 | no-cut shuffle gap: `conditional` - `control`                                                             | E6 fixed-12: +0.377 nats/token                                   |
| T12.2 | per arm, the share of the no-cut gap lost by cutting \[0, 14) and by cutting \[14, 28) (both halves read) | E6: control 73% / 56%, conditional 82% / 88%, external 53% / 92% |
| T12.3 | the full cut \[0, 28) leaves no gap (sanity: removes the whole image dependence of text rows)             | E6: about 0 for every arm                                        |

| Setting       | Value                                                                                                                                                                                                                                                                                                                                                                     |
| ------------- | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| Decision rule | a Section-5 claim survives when its fp32 value keeps the bf16 direction with a paired CI excluding zero; one whose CI covers zero is unsupported (dropped or rewritten); one with the opposite sign and a CI excluding zero is reversed                                                                                                                                   |
| Statistics    | paired bootstrap, 10,000 draws: over the 100 classes for class accuracy, over the 2,000 ImageNet images for write and attention mass, over images for COCO-1000 and ReCap-256 (`eval_stats`, `geometry_stats`, `cuts_stats`)                                                                                                                                              |
| Precision     | bf16 inference in the handoff audit and the cuts, as E5 and E6 ran them, so the eras differ only in the checkpoint; the cuts' NLL sums the caption tokens text rows predict, every one after the first (the first is predicted by the last image row, which no cut touches; the EOS and first-token terms are kept apart), whereas E6 averaged over every target with EOS |

### Cost and placement

| Setting | Value                                                                                                                                         |
| ------- | --------------------------------------------------------------------------------------------------------------------------------------------- |
| GPU-h   | 6 handoff audits, 10 caption-position measurements, 10 cut scorings, 5-30 min each: about 6 MIG-h at the limits, under 1 H200-equivalent hour |
| Where   | Tillicum `gpu-h200-mig`, QoS `normal`; the claim table on the login node (numpy, seconds)                                                     |

### Code status

| Piece                                                                                                                                         | Status  |
| --------------------------------------------------------------------------------------------------------------------------------------------- | ------- |
| E5 handoff audit runs from any checkout: its data and probe helpers move from the untracked `neo_report/` into `devtools/handoff_protocol.py` | this PR |
| reader-aware messages at caption positions and per-image dumps (`geometry_eval.py --save-features`), bootstrap (`geometry_stats.py`)          | this PR |
| E6's cuts on COCO-1000 / ReCap-256 with caption-token NLL (`caption_attention_cuts.py`, `cuts_stats.py table`)                                | this PR |
| claim table over both eras (`claims.py`, `claims.json` next to this file)                                                                     | this PR |

## Run

Environment: cluster `tillicum` ([docs/clusters/tillicum.md](../../docs/clusters/tillicum.md)), venv `small-vlm-t214` (torch 2.14.1, transformers 5.19.0), one `gpu-h200-mig` slice (1g.18gb) per job.
From a checkout at `commit`:

```bash
# 26 MIG jobs: the handoff audit per arm, caption-position messages and cuts per arm and set
experiments/2026-10-14-p0-message-norms-layer-cuts-fp32/run.sh measure
# after all completed (login node, seconds): $ROOT/claims/claims.{md,json}
experiments/2026-10-14-p0-message-norms-layer-cuts-fp32/run.sh claims
```

`ROOT` is `$VLM_RUNS_ROOT/2026-10-14-p0-message-norms-layer-cuts-fp32`.

Smoke check before approval:

- MIG job 361775 (QoS debug, 2026-10-14): the full E5 handoff audit (`--capture-layers 1-28`, 2,000 ImageNet images) on `control` ran in 145 s from this checkout with the ported helpers; fp32 L28 write 7.59% of the residual (E5's bf16-era control: 1.50%), L28 message class accuracy 65.0% vs text state 52.2%, gain 64: 65.0%, L14 attention image mass 3.73%.
- `claims.py` on E5's bf16-era outputs (with synthetic stand-ins for the fp32 directories) reproduces every published E5 value of the claim table: T8.1 +0.025, T8.2 +0.236, T8.3 +0.124, T11.1 +0.093 / +0.138 / +0.116, T11.2 +0.178 / +0.344, T11.3 -0.030.
- MIG jobs 361726 and 361775: the cuts as in SMA-17's smoke; on `control`, COCO-1000, 3 images, the prefix 7 / 14 / 21 / 28 and suffix 14 cuts pass every check and the full cut leaves at most 0.012 nats/token.
- MIG job 361726: `geometry_eval.py --save-features` on `conditional` (caption-position write, reader closure within 0.35%).
- `pytest tests/test_geometry_stats.py tests/test_geometry_eval.py tests/test_cuts_stats.py tests/test_token_image_gain.py tests/test_e6_caption_cuts.py tests/test_e5_reader_handoff_layers.py tests/test_launcher_contracts.py tests/test_experiments_registry.py tests/test_campaign.py`: 235 passed.

## Expected outputs

- `<output_root>/handoff/<arm>/{summary.json, features.npz}` (E5's format)
- `<output_root>/messages-{coco1000,recap256}/<arm>/{geometry.json, geometry_features.npz}`
- `<output_root>/cuts-{coco1000,recap256}/<arm>.jsonl` and `<output_root>/stats/cuts-{coco1000,recap256}.json`
- `<output_root>/claims/claims.{md,json}`: one row per claim with the bf16-era and fp32 values, paired CIs and status

## Evaluation plan

The claims, checkpoints and decision rule are in the Design section, fixed before launch as the workflow requires.
`experiments.py collect` copies the summaries, stats and claim table into `results/` (the `features.npz` files stay under `output_root`).

## Results

Filled at the results stage.

## Log

- 2026-10-14: proposed by firstmate (svlm-campaign-linear) from the approved design report (section 14 decisions and the captain's two conditions).
- 2026-10-14: firstmate (svlm-phase0-diagnostics) filled in the commands and the claim table; Table 8 and 11 keep E5's ImageNet protocol (class information needs labels) and the caption-position message norms add COCO-1000 and ReCap-256; jobs run under QoS `normal` on MIG slices per firstmate's instruction.
- 2026-10-14: SMA-13 Approved in Linear; `sync` recorded commit 51a7d03; `run.sh measure` from a checkout at that commit submitted jobs 361976-362004 (MIG, QoS normal).
- 2026-10-14: before they started, the five ReCap-256 cut jobs (361985, 361991, 361996, 362000, 362004) were cancelled: SMA-17's ReCap cuts had stopped on the script's repeat check, which compares two float32 sums of long captions' token losses at 1e-4 absolute, while diagnostic job 362099 found the repeat and the ordinary forward exactly equal. The code stays at the approved commit; `run.sh` (experiments/ only) passes `--validate-first 0` for ReCap-256, the COCO-1000 cuts keep every runtime check, and the five jobs were resubmitted as 362107-362111.
