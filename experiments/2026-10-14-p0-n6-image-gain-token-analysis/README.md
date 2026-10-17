---
id: 2026-10-14-p0-n6-image-gain-token-analysis
title: "[P0] N6 first test: where the native model's per-token deficit sits relative to the encoder's image gain"
# proposed -> approved -> running -> results -> done, or abandoned (docs/experiment-workflow.md)
status: results
owner: firstmate (svlm-phase0-diagnostics)
# The agent that launches it once approved. The runner:<name> label on the Linear issue wins over this field; empty means tillicum, the captain's own agent (docs/experiment-workflow.md#runners).
runner: tillicum
question: Does a native model's per-token caption-CE deficit, relative to an encoder model, concentrate on the tokens whose prediction depends most on the image?
pr: https://github.com/leo1oel/small-vlm/pull/58
# Linear issue (e.g. SMA-12) where the captain discusses and approves; `new --from-linear`, `new --create-linear` or `link` fills it.
linear: SMA-18
# Becomes exp/sma-12-YYYY-MM-DD-slug when linked, so Linear's GitHub integration links the PR.
branch: exp/sma-18-2026-10-14-p0-n6-image-gain-token-analysis
# Full SHA the jobs run, recorded at approval. Later commits may only touch experiments/.
commit: de8ba997d4428b3cd4dbe0dc01f1ad5091ca6fa3
config: none (existing checkpoints)
launcher: experiments/2026-10-14-p0-n6-image-gain-token-analysis/run.sh (devtools/stream_heldout.py, materialize_caption_eval_set.py, token_image_gain.py score / summarize)
# The cluster profile the jobs run on (docs/clusters/<name>.md); required once launched.
cluster: tillicum
# Absolute path on the runner's cluster, normally $VLM_RUNS_ROOT/<id>.
output_root: $VLM_RUNS_ROOT/2026-10-14-p0-n6-image-gain-token-analysis
gpu_budget: 24 MIG scoring jobs of about 45 min (16 teacher shards with two images per caption, 8 native shards), about 17 MIG-h, about 2.5 H200-equivalent hours, plus three CPU jobs
# The Slurm jobs (or, off Slurm, launch ids) whose completion finishes the run; move superseded jobs to the Log.
jobs:
  - {id: 362040, arm: heldout, kind: eval}
  - {id: 362041, arm: materialize, kind: eval}
  - {id: 362042, arm: teacher-0, kind: eval}
  - {id: 362043, arm: teacher-1, kind: eval}
  - {id: 362044, arm: teacher-2, kind: eval}
  - {id: 362045, arm: teacher-3, kind: eval}
  - {id: 362046, arm: teacher-4, kind: eval}
  - {id: 362047, arm: teacher-5, kind: eval}
  - {id: 362048, arm: teacher-6, kind: eval}
  - {id: 362049, arm: teacher-7, kind: eval}
  - {id: 362050, arm: teacher-8, kind: eval}
  - {id: 362051, arm: teacher-9, kind: eval}
  - {id: 362052, arm: teacher-10, kind: eval}
  - {id: 362053, arm: teacher-11, kind: eval}
  - {id: 362054, arm: teacher-12, kind: eval}
  - {id: 362055, arm: teacher-13, kind: eval}
  - {id: 362056, arm: teacher-14, kind: eval}
  - {id: 362057, arm: teacher-15, kind: eval}
  - {id: 362058, arm: native-0, kind: eval}
  - {id: 362059, arm: native-1, kind: eval}
  - {id: 362060, arm: native-2, kind: eval}
  - {id: 362061, arm: native-3, kind: eval}
  - {id: 362062, arm: native-4, kind: eval}
  - {id: 362063, arm: native-5, kind: eval}
  - {id: 362564, arm: native-6, kind: eval}
  - {id: 362565, arm: native-7, kind: eval}
  - {id: 365051, arm: summary, kind: eval}
#  - {id: 123456, arm: baseline, kind: train}
result: "Yes, narrowly: the top 20% of tokens by the SigLIP2 reference's image gain carry 0.530 [0.529, 0.531] of the native control's positive deficit (rule: above 0.50 funds N6 full); the native model trails the reference only on the top-gain quintile (+0.020 nats/token) and leads elsewhere (mean -0.303)"
tldr:
  question: Is the native model's caption loss, compared with an encoder model, concentrated on the words that depend most on the image?
  answer: "Yes, narrowly: the 20% most image-dependent tokens carry 53.0% [52.9, 53.1] of the native model's losses, just past the pre-registered 50% bar. Overall the native model predicts captions better (by 0.30 nats/token) and falls behind only on that top fifth (+0.020 [0.016, 0.023] nats/token)."
  meaning: "The native model is short of image information, not of language, which fits the paper's main hypothesis. N6 full (training that weights image-dependent tokens) is funded at Gate A; re-scoring with the E1.1 X-sig teacher before that run is a cheap check that the result is not teacher-specific."
  needs_decision:
  progress:
  eta:
  setup:
    Kind: analysis of existing checkpoints, no training
    Checkpoints: "native fp32 ARM-E control vs the external SigLIP2 encoder reference (both Qwen3-0.6B, 22,667 steps)"
    Eval set: "50,000 held-out encoder-recap captions (30.5M tokens), unseen by every Phase-1 run"
    Measure: "per token: the reference's image gain (right vs shuffled image) and the native model's loss deficit; sample bootstrap, 10,000 draws"
    Rule: "top-20% gain tokens carry over 50% of the deficit: fund N6 full"
    Compute: "Tillicum MIG slices, about 17 MIG-h (2.5 H200-h)"
# Checkpoints the runner uploads to Azure for later analysis (devtools/checkpoint_return.py): always the final one of every run, plus these steps; optimizer: true adds optimizer and resume state.
return_checkpoints: {steps: [], optimizer: false}
# W&B (project small-vlm, group = id; runs are named <id>/<arm>): `experiments.py wandb <id>` and `sync` fill runs with each arm's run URL; report is an optional W&B report URL.
wandb:
  runs: {}
  report:
---

# [P0] N6 first test: where the native model's per-token deficit sits relative to the encoder's image gain

**Phase 0, approved in the design report's section 14 (decision 1).**
Analysis only: no training, existing checkpoints, forward-only MIG jobs and CPU jobs.
Runs on Tillicum (runner `tillicum`), `gpu-h200-mig` slices under QoS `normal`.
Design report: `/gpfs/projects/krishna/jiaweigu/firstmate/data/svlm-paper-exp-design/report.md` (section 8, N6); summary: <https://linear.app/leonardo6/document/how-native-are-native-vlms-training-campaign-design-summary-a1125cf6377d>.

## Question and hypothesis

After training, text-only caption CE is only 0.1-0.2 nats/token above image-conditioned CE in native models, so most caption tokens are predictable from the language prior and carry little gradient toward the image.
If the native deficit sits on the tokens with high image gain under the encoder teacher, weighting the caption loss by that gain (N6 full, Phase 1b) targets exactly what the native model misses.

## Design

### Units

| Role    | Checkpoint (under `$VLM_CHECKPOINTS = /gpfs/scrubbed/jiawei/vision-distill-stage1`)                                                                                              | Per-token quantity                                                        |
| ------- | -------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- | ------------------------------------------------------------------------- |
| teacher | external SigLIP2 reference, `caption-qwen3-0.6b-siglip2-so400m-naflex-1m/checkpoint-22667` (checkpoint dtype bf16); the E1.1 X-sig seed-42 checkpoint replaces it once it exists | image gain = log p(token \| right image) - log p(token \| shuffled image) |
| native  | fp32 ARM-E control, `precision-controls-20261006/control/fp32/full/checkpoint-22667`                                                                                             | deficit = teacher log p - native log p, right image                       |

Both models score every caption target in fp32 (`devtools/token_image_gain.py score`, the forward of tier A's ReCap-256 scorer, the first caption token predicted by the last image row); the shuffled image is the next sample's image resized to this one's size, as in `read_shock_score.py`.
The two models' targets are joined on the token ids they share; each caption's final target is left out, since the SigLIP2 reference's newline terminal merges into the last caption token while the native model ends with EOS.

**Data: 50,000 encoder-recap samples that no analysed or Phase-1 stream reads.**
`devtools/stream_heldout.py` replays energon's sample order without reading the shards (each worker's slice of the index, its sequences of 100 samples and its seeded draw order) and lists every sample these streams read:

| Stream                                                                                     | How it is covered                                                                                                             |
| ------------------------------------------------------------------------------------------ | ----------------------------------------------------------------------------------------------------------------------------- |
| the fp32 control (4 ranks x 8 workers, seed 42)                                            | its final `energon_state_rank*.pt`: each worker replayed for exactly the samples it read, and checked to stand where it stood |
| the SigLIP2 reference (2 ranks x 8 workers, seed 42)                                       | the same, from its checkpoint                                                                                                 |
| Phase-1a E1.1 at 0.6B, seed 42 and seed 43 (4 ranks x 8 workers, 331,450 samples per rank) | the planned layout with 15% margin per worker, plus the 2,000-sample shuffle buffer and 500 samples of slack                  |

The smoke replay (job 361728, 72 s on 2 CPUs) reproduced the saved state of all 48 workers of the two finished runs exactly and marked 3,451,886 of the 7,046,382 samples (49.0%) as read; ReCap-256 is excluded as well.
`materialize_caption_eval_set.py` then draws 50,000 of the rest, balanced over the 705 shards (seed 20261014).
Phase-1b and Phase-2 runs on other slice shapes read other orders, which this set does not cover.

### Evaluation and decision rule

| Setting          | Value                                                                                                                                                                                                                                                              |
| ---------------- | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------ |
| Primary metric   | share of the native model's positive deficit (summed over the tokens it predicts worse than the teacher) carried by the top 20% of tokens by teacher image gain (threshold: the 80th percentile of gain over all scored tokens); under no relation it is about 20% |
| Decision rule    | a share above 50% (more than 2.5x its token share) funds N6 full at Gate A; a share near 20% drops it                                                                                                                                                              |
| Statistics       | bootstrap over samples, 10,000 draws (the threshold is fixed at the full set's percentile; with millions of tokens its sampling error is negligible)                                                                                                               |
| Reported as well | the share of the signed total deficit (meaningful only when the total is positive), the mean deficit and gain per token, and the deficit share, mean deficit and mean gain per gain quintile                                                                       |

### Cost and placement

| Setting | Value                                                                                                                                                                                                                                  |
| ------- | -------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| GPU-h   | fp32 scoring at tier A's measured ReCap rate (about 0.4 s per forward on a MIG slice): 100,000 teacher and 50,000 native forwards, in 24 shards of about 45 min, about 17 MIG-h (the design report's 3 MIG-h assumed a faster forward) |
| CPU     | the replay (minutes), the materialization (about 50,000 images, 4 GB, under `output_root`), the summary                                                                                                                                |
| Where   | Tillicum `gpu-h200-mig`, QoS `normal`; CPU jobs on the default partition with no GPU                                                                                                                                                   |

### Code status

| Piece                                                                                                    | Status  |
| -------------------------------------------------------------------------------------------------------- | ------- |
| held-out selection by stream replay (`devtools/stream_heldout.py`)                                       | this PR |
| image set from shards outside a key list (`devtools/materialize_caption_eval_set.py --exclude-manifest`) | on main |
| per-token image-gain and deficit scorer and summary (`devtools/token_image_gain.py`)                     | this PR |

## Run

Environment: cluster `tillicum` ([docs/clusters/tillicum.md](../../docs/clusters/tillicum.md)), venv `small-vlm-t214` (torch 2.14.1, transformers 5.19.0), one `gpu-h200-mig` slice (1g.18gb) per scoring job; the local encoder-recap copy under `$VLM_DATASETS`.
From a checkout at `commit`:

```bash
# CPU: the replay and the 50,000-sample set; then 24 MIG scoring shards (afterok on the set)
experiments/2026-10-14-p0-n6-image-gain-token-analysis/run.sh submit
# after every shard completed: one CPU job, token_image_gain.py summarize -> $ROOT/summary.json
experiments/2026-10-14-p0-n6-image-gain-token-analysis/run.sh summary
```

`ROOT` is `$VLM_RUNS_ROOT/2026-10-14-p0-n6-image-gain-token-analysis`.

Smoke check before approval:

- CPU job 361728 (2026-10-14): the replay above, 72 s on 2 CPUs.
- MIG jobs 361749 and 361750: `token_image_gain.py score` on 8 ReCap-256 samples, teacher with `--shuffled` and native, 6 s each after loading (about 0.4 s per forward, as the budget assumes); `summarize` joined them on 4,720 shared targets.
- What the smoke changed: on those 8 samples the native control predicts the captions better than the SigLIP2 reference overall (mean deficit -0.22 nats/token) and worse only on the top gain quintile (+0.16 against -0.79 on the lowest), so the share of the signed total deficit is undefined in sign; the primary metric is therefore the share of the positive deficit, with the signed share and the quintile table beside it.
- `pytest tests/test_geometry_stats.py tests/test_geometry_eval.py tests/test_cuts_stats.py tests/test_token_image_gain.py tests/test_e6_caption_cuts.py tests/test_e5_reader_handoff_layers.py tests/test_launcher_contracts.py tests/test_experiments_registry.py tests/test_campaign.py`: 235 passed.

## Expected outputs

- `<output_root>/seen.json` (the keys the streams read, with the replay record) and `<output_root>/evalset-heldout50k/` (images and `manifest.json`)
- `<output_root>/scores/{teacher,native}/shard-<i>.npz` (per-token NLL; not collected)
- `<output_root>/summary.json`: the share with its interval, the quintile table

## Evaluation plan

The metrics, checkpoints, primary metric and decision rule are in the Design section's evaluation table, fixed before launch as the workflow requires.
`experiments.py collect` copies the summary and the replay record (`seen.json` without its key list) into `results/`.

## Results

**Yes, narrowly: the native control's losses to the encoder reference sit on the image-dependent tokens.**
On 50,000 held-out encoder-recap captions (30.5 million scored tokens), the top 20% of tokens by the SigLIP2 reference's image gain carry 0.530 [0.529, 0.531] of the native fp32 control's positive deficit, 2.65 times their token share and just past the pre-registered 50% that funds N6 full at Gate A.
The signed picture is sharper: the native control predicts the captions better than the reference overall (mean deficit -0.303 [-0.304, -0.302] nats/token) and in every gain quintile but the top one, where it is behind by +0.020 [+0.016, +0.023] nats/token while the reference gains 2.74 nats/token from the right image.
The signed total is therefore negative and its top-20% share (-0.013 [-0.015, -0.011]) carries no meaning, as the smoke anticipated.

| Gain quintile (reference) | Mean image gain | Mean deficit (native - reference NLL) | Share of the signed total deficit |
| ------------------------- | --------------- | ------------------------------------- | --------------------------------- |
| 1 (lowest)                | -0.659          | -0.920 [-0.921, -0.919]               | 0.607                             |
| 2                         | -0.009          | -0.100 [-0.101, -0.100]               | 0.066                             |
| 3                         | +0.155          | -0.190 [-0.191, -0.189]               | 0.126                             |
| 4                         | +0.653          | -0.324 [-0.325, -0.323]               | 0.214                             |
| 5 (highest)               | +2.742          | +0.020 [+0.016, +0.023]               | -0.013                            |

Nats per token; 10,000 sample-bootstrap draws (seed 20261014); the top-20% threshold is a gain of 1.116 nats, the quintile edges -0.094, 0.035, 0.326 and 1.116 ([results/summary/summary.json](results/summary/summary.json)).
All 50,000 drawn samples scored under both models; the replay marked 3,451,886 of 7,046,382 encoder-recap samples (49.0%) as read by the analysed and Phase-1a streams ([results/summary/seen-record.json](results/summary/seen-record.json)).

What it shows:

- **The native advantage is the language prior.** It is largest where the image matters least: on the lowest quintile the reference predicts better with the shuffled image than with the right one (gain -0.66) and the native control is ahead by 0.92 nats/token there. The reference's caption prior is the weaker one; the native control read 1.36 million training captions to the reference's 1.02 million.
- **The native model falls behind only where the image decides the token.** On the top gain quintile the advantage turns into a small deficit, and the tokens it predicts worse are concentrated there (53% of its positive deficit on 20% of the tokens).

What it implies for H\* and Phase 1b:

- H\*: the native deficit is a deficit of image information on image-dependent tokens, not of language, which fits H\* but does not separate the visual prior from the interface; E1.1 does that.
- N6 full passes its pre-registered rule and is funded at Gate A, with a 3-point margin over the threshold and a teacher whose language prior is weaker than the student's. The spec already swaps in E1.1's X-sig seed-42 checkpoint as the teacher once it exists; re-scoring only the teacher shards (16 MIG jobs, about 11 MIG-h) on it and re-checking the share before the N6 full run is cheap insurance against a teacher-specific result.

Caveats: one seed per model; the reference checkpoint is stored in bf16 (scored in fp32) and is not a matched fp32 encoder arm; the bootstrap covers sample noise only, not the choice of teacher or held-out set; the summary ran through `summarize.py` in this directory, `token_image_gain.py summarize` with a loader that reads each shard array once (see the Log), the same alignment, threshold and bootstrap.

## Log

- 2026-10-14: proposed by firstmate (svlm-campaign-linear) from the approved design report (section 14 decisions and the captain's two conditions).
- 2026-10-14: firstmate (svlm-phase0-diagnostics) filled in the commands, the held-out selection by stream replay and the budget measured from tier A's scoring rate; jobs run under QoS `normal` on MIG slices per firstmate's instruction.
- 2026-10-14: the smoke found the native control ahead of the SigLIP2 reference on most tokens, so the primary metric became the share of the positive deficit (the signed share is kept beside it); the decision thresholds (above 50% funds N6, near 20% drops it) are unchanged.
- 2026-10-14: a node event on g024 at 22:26:50 killed native shards 6 and 7 (362064-362065, signal 15, after about 30 min); the same commands resubmitted them on 2026-10-15 as 362564-362565, which completed on 2026-10-16 (6,250 samples each); `run.sh summary` then ran as CPU job 365044.
- 2026-10-16: 365044 was OOM-killed at 16 GB within seconds: the approved `token_image_gain.py` loader reads a shard's `ids` from the npz again for every sample and keeps a view of it, so each of the 50,000 samples pinned a whole shard's ids (8-15 MB). The code stays at the approved commit; `summarize.py` here (experiments/ only) replaces just the loader with one that reads each array once, `run.sh summary` calls it with 24 GB, and CPU job 365051 wrote the summary in 15 s. The loader should be fixed in a later code change.
