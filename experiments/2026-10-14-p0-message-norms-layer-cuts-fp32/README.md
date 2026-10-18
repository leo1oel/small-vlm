---
id: 2026-10-14-p0-message-norms-layer-cuts-fp32
title: "[P0] P0.3 Re-measure message norms, visual writing and layer cuts on fp32 checkpoints"
# proposed -> approved -> running -> results -> done, or abandoned (docs/experiment-workflow.md)
status: done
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
result: "Partly: with fp32 masters the native L28 message is 7.6% of the residual (bf16 masters: 1.5%), above the external arm's 4.0% (T8.1 reversed), but the message stays 12.8 points more class-readable than the text state and gain x64 still adds 12.8; 11 of 15 Table 8/11/12 claims hold, T8.1 and T11.1c (L28 write) reverse"
tldr:
  question: "Do the draft's Section-5 mechanisms (tiny visual messages, gain x64 recovering class information, the layer-cut and writing tables) still hold on fp32-trained checkpoints?"
  answer: "Partly. With fp32 training the native control's last-layer visual message is 7.6% of the residual (1.5% with bf16), larger than the external ARM-E arm's 4.0%, so 'native messages are small' reverses at the probe (-0.035 [-0.037, -0.034]). The message still carries 12.8 points more class information than the text state it enters, and gain x64 still adds 12.8 points. 11 of 15 claims hold; T8.1 and T11.1c reverse."
  meaning: "'Messages are too weak' was largely a bf16 artifact: Section 5 must be rewritten as a partial handoff plus uneven messages, which supports the main hypothesis. Interface fixes (D2.8 readers, PT6) stay secondary until E1.1 measures the interface term."
  needs_decision:
  progress:
  eta:
  setup:
    Kind: analysis of existing checkpoints, no training
    Checkpoints: "fp32 native control, fp32 conditional reader, fp32 direct native, the same control with bf16 master weights, the external ARM-E reference, and the bf16-era control as a reproduction anchor"
    Eval sets: "ImageNet probe (100 classes x 20 images); COCO-1000 and ReCap-256 for caption-position messages and layer cuts"
    Claims: "15 signed claims from Tables 8, 11 and 12; paired bootstrap, 10,000 draws"
    Compute: "Tillicum, 26 MIG jobs, about 6 MIG-h (under 1 H200-equivalent hour)"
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

**Partly. "Native visual messages are tiny" was largely a bf16 artifact, but the class information they carry still does not fully reach the text state, and the reading and cut structure of Tables 11 and 12 survives.**
With fp32 master weights the native control's L28 message is 7.6% of the residual on E5's ImageNet probe (bf16 masters: 1.5%), larger than the external ARM-E arm's 4.0%, so claim T8.1 reverses (-0.035 [-0.037, -0.034]); at the caption positions of COCO-1000 and ReCap-256 the external messages are still larger (reading layers L13-L20: +0.073 and +0.059 of the residual), so "smaller than an external arm's" holds while reading captions, not at the probe's last token.
The message still carries more class information than the text state it enters (T8.2: +12.8 points, half the bf16-era +23.6), and a gain of 64 still raises the text state's class accuracy by +12.8 points (T8.3), so the handoff loss is real in fp32 but smaller.
Of 15 claims, 11 hold (one of them, T12.2, in every arm and set), 2 reverse (T8.1, T11.1c), 2 are new measurements (T8.4a and b), and the full-cut sanity row is exactly zero; the anchor rerun of E5's own bf16-era control reproduced all 206 of E5's metrics exactly, so the protocol and the ported helpers are unchanged.

| Claim  | Table | What                                                                                                   | bf16 era                | fp32                                                                                                                                                                                                                                                                                                                       | Status        |
| ------ | ----- | ------------------------------------------------------------------------------------------------------ | ----------------------- | -------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- | ------------- |
| T8.1   | 8     | native visual messages are small: L28 write of external ARM-E minus native control                     | +0.025 [+0.025, +0.026] | -0.035 [-0.037, -0.034]                                                                                                                                                                                                                                                                                                    | reversed      |
| T8.2   | 8     | the native L28 message carries more class information than the text state it enters                    | +0.236 [+0.176, +0.296] | +0.128 [+0.082, +0.176]                                                                                                                                                                                                                                                                                                    | holds         |
| T8.3   | 8     | scaling the native L28 message by 64 raises text-state class accuracy                                  | +0.124 [+0.074, +0.174] | +0.128 [+0.078, +0.178]                                                                                                                                                                                                                                                                                                    | holds         |
| T8.4a  | 8     | at caption positions of COCO-1000 the native message is smaller than the external one (reading layers) | -                       | +0.073 [+0.072, +0.073]                                                                                                                                                                                                                                                                                                    | new, positive |
| T8.4b  | 8     | the same on ReCap-256                                                                                  | -                       | +0.059 [+0.059, +0.060]                                                                                                                                                                                                                                                                                                    | new, positive |
| T11.1a | 11    | the conditional reader writes more than the control at L14                                             | +0.093 [+0.093, +0.094] | +0.026 [+0.025, +0.026]                                                                                                                                                                                                                                                                                                    | holds         |
| T11.1b | 11    | the conditional reader writes more than the control at L21                                             | +0.138 [+0.137, +0.139] | +0.087 [+0.086, +0.088]                                                                                                                                                                                                                                                                                                    | holds         |
| T11.1c | 11    | the conditional reader writes more than the control at L28                                             | +0.116 [+0.115, +0.116] | -0.016 [-0.017, -0.015]                                                                                                                                                                                                                                                                                                    | reversed      |
| T11.2a | 11    | the conditional reader's L21 text state is more class-readable                                         | +0.178 [+0.124, +0.232] | +0.042 [+0.006, +0.080]                                                                                                                                                                                                                                                                                                    | holds         |
| T11.2b | 11    | the conditional reader's L28 text state is more class-readable                                         | +0.344 [+0.286, +0.402] | +0.184 [+0.140, +0.232]                                                                                                                                                                                                                                                                                                    | holds         |
| T11.3  | 11    | the conditional reader's mixed attention puts less mass on the image at L14                            | -0.030 [-0.030, -0.030] | -0.033 [-0.033, -0.032]                                                                                                                                                                                                                                                                                                    | holds         |
| T12.1a | 12    | the conditional reader reads the image more: no-cut shuffle gap, COCO-1000                             | +0.377 (published)      | +0.201 [+0.178, +0.225]                                                                                                                                                                                                                                                                                                    | holds         |
| T12.1b | 12    | the same on ReCap-256                                                                                  | +0.377 (published)      | +0.083 [+0.079, +0.088]                                                                                                                                                                                                                                                                                                    | holds         |
| T12.2  | 12    | both halves read: cutting either \[0, 14) or \[14, 28) loses part of the no-cut gap                    | see claims.json         | coco1000/control 0.76/0.90; coco1000/conditional 0.84/0.96; coco1000/control-bf16 0.73/0.90; coco1000/direct-ce 0.42/0.74; coco1000/external-arm-e 0.70/0.79; recap256/control 0.71/0.76; recap256/conditional 0.68/0.83; recap256/control-bf16 0.73/0.68; recap256/direct-ce 0.38/0.70; recap256/external-arm-e 0.53/0.94 | holds         |
| T12.3  | 12    | the full cut leaves no shuffle gap                                                                     | see claims.json         | coco1000/control +0.000; coco1000/conditional +0.000; coco1000/control-bf16 +0.000; coco1000/direct-ce -0.000; coco1000/external-arm-e +0.000; recap256/control -0.000; recap256/conditional +0.000; recap256/control-bf16 +0.000; recap256/direct-ce -0.000; recap256/external-arm-e +0.000                               | sanity        |

| Contrast                                    | Difference [95% CI]     |
| ------------------------------------------- | ----------------------- |
| write L14: control - control-bf16           | +0.006 [+0.006, +0.007] |
| write L21: control - control-bf16           | +0.028 [+0.027, +0.029] |
| write L28: control - control-bf16           | +0.061 [+0.060, +0.062] |
| no-cut gap coco1000: control - control-bf16 | +0.664 [+0.620, +0.708] |
| no-cut gap recap256: control - control-bf16 | +0.232 [+0.221, +0.244] |

Differences are b - a with paired bootstrap 95% intervals (10,000 draws over the 100 classes for class accuracy, over the 2,000 ImageNet images for write and attention mass, over images for COCO-1000 and ReCap-256); T12.2 lists, per set and arm, the share of the no-cut shuffle gap lost by cutting \[0, 14) and \[14, 28) (all with intervals above zero); T12.3 is the gap left by cutting every layer.
Full table with intervals: [results/claims/claims.md](results/claims/claims.md) and [results/claims/claims.json](results/claims/claims.json); per-cut tables: [results/stats/](results/stats/).

Levels (ImageNet handoff, E5's protocol):

| Arm                                     | write L14 / L21 / L28 | L28 message / text-state class accuracy | text state at gain 8 / 64 |
| --------------------------------------- | --------------------- | --------------------------------------- | ------------------------- |
| `control` (fp32)                        | 1.9% / 3.0% / 7.6%    | 65.0% / 52.2%                           | 62.6% / 65.0%             |
| `control-bf16` (same run, bf16 masters) | 1.2% / 0.2% / 1.5%    | 57.8% / 31.6%                           | 36.2% / 45.0%             |
| `conditional` (fp32)                    | 4.5% / 11.7% / 6.0%   | 68.4% / 70.6%                           | 70.4% / 67.8%             |
| `external-arm-e`                        | 11.7% / 29.0% / 4.0%  | 49.8% / 53.2%                           | 54.4% / 55.6%             |
| `direct-ce` (fp32)                      | 3.7% / 8.0% / 0.1%    | 14.2% / 18.0%                           | 18.0% / 18.4%             |

COCO-1000 shuffle gap (caption tokens after the first, nats/token) with no cut and with each cut:

| Arm              | no cut | cut \[0, 7) | cut \[0, 14) | cut \[0, 21) | cut \[14, 28) |
| ---------------- | ------ | ----------- | ------------ | ------------ | ------------- |
| `control`        | 0.817  | 0.624       | 0.198        | 0.002        | 0.079         |
| `conditional`    | 1.018  | 0.771       | 0.166        | 0.065        | 0.045         |
| `control-bf16`   | 0.153  | 0.108       | 0.042        | 0.000        | 0.015         |
| `direct-ce`      | 0.295  | 0.183       | 0.171        | 0.084        | 0.077         |
| `external-arm-e` | 0.917  | 0.495       | 0.273        | 0.109        | 0.193         |

What it shows:

- **bf16 masters, not the native design, made messages tiny.** The same control config with bf16 masters reproduces the bf16-era Table 8 picture (1.5% write at L28, text state 31.6%), and fp32 masters raise the write fivefold and the text state's class accuracy by 20.6 points; reading the image (COCO no-cut gap) rises from 0.153 to 0.817 (+0.664 [+0.620, +0.708]).
- **The handoff still leaks in fp32.** The L28 message is 12.8 points more class-readable than the text state and a gain closes that gap (65.0% at gain 64), so the text path does not take all of what the message carries; for `external-arm-e` the text state is already at the message's level (53.2% vs 49.8%).
- **The conditional reader's advantage moved to the middle layers.** It writes more at L14 and L21 (+2.6 and +8.7 points) but less at L28 than the fp32 control (-1.6), and its text state is the most class-readable (70.6%, +18.4 over the control); it reads the image more under no cut (T12.1: +0.201 COCO, +0.083 ReCap).
- **Both halves of the depth read, in every arm**, and the middle third matters most: cutting \[0, 14) removes 70-84% of the COCO gap in the transplanted and external arms; cutting \[0, 21) leaves nearly nothing for the native control (0.002) but 0.109 for the external arm, whose reading extends further into the late layers.

What it implies for H\* and Phase 1b:

- Section 5's "messages are too weak" mechanism must be rewritten: in fp32 the native message is not small at the probe position, and the remaining deficit is a partial handoff (message more readable than the text state) plus smaller messages at caption positions; with SMA-15's finding that native messages are uneven in norm, the fp32 story is about message spread and handoff, not message size.
- This supports H\* (the in-backbone connection costs little once training is numerically sound) and argues against funding interface fixes on the strength of the bf16-era Table 8: D2.8's readers and PT6 stay secondary, to be judged on E1.1's interface term.
- The cut structure (reading spread over the depth, concentrated in the middle third) carries over to fp32, so the Section 3 reading-in-the-middle-layers observation has a controlled counterpart (SMA-17 measures where reading sits relative to encoding).

Caveats: one seed per arm; bf16 inference in the handoff audit and the cuts, as E5 and E6 ran them; the external ARM-E arm's LM trained with bf16 masters (bug B1), so the external rows are not a matched fp32 reference; the bf16-era references are E5 (ImageNet) and E6 (fixed 12 images, all targets with EOS), so T12's published values are on a different set and metric than the fp32 values; the ReCap-256 cuts ran without the per-image runtime checks (see the Log), which the COCO-1000 cuts of every arm passed.

## Log

- 2026-10-14: proposed by firstmate (svlm-campaign-linear) from the approved design report (section 14 decisions and the captain's two conditions).
- 2026-10-14: firstmate (svlm-phase0-diagnostics) filled in the commands and the claim table; Table 8 and 11 keep E5's ImageNet protocol (class information needs labels) and the caption-position message norms add COCO-1000 and ReCap-256; jobs run under QoS `normal` on MIG slices per firstmate's instruction.
- 2026-10-14: SMA-13 Approved in Linear; `sync` recorded commit 51a7d03; `run.sh measure` from a checkout at that commit submitted jobs 361976-362004 (MIG, QoS normal).
- 2026-10-14: before they started, the five ReCap-256 cut jobs (361985, 361991, 361996, 362000, 362004) were cancelled: SMA-17's ReCap cuts had stopped on the script's repeat check, which compares two float32 sums of long captions' token losses at 1e-4 absolute, while diagnostic job 362099 found the repeat and the ordinary forward exactly equal. The code stays at the approved commit; `run.sh` (experiments/ only) passes `--validate-first 0` for ReCap-256, the COCO-1000 cuts keep every runtime check, and the five jobs were resubmitted as 362107-362111.
- 2026-10-14: all 26 jobs completed (the five ReCap-256 cuts as 362107-362111); the claim table ran on the login node; E5's own bf16-era control, rerun as the anchor `e5-control`, reproduced all 206 of E5's metrics exactly. Because the shared checkout moved on to other experiments' records while jobs waited in the queue, their provenance records the commit checked out when each started (51a7d03's later records df95bef and 57e225a, and other experiments' records 86bd02c, 1e4a488, 6a2e603 and ad92df1); every one is identical to the approved 51a7d03 outside `experiments/`, so all jobs ran the approved code. Results collected and written up.
