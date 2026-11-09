---
id: 2026-11-09-dla-under-split
title: Image-message DLA under C1's second-pass splits, does the early read make the late read usable
# proposed -> approved -> running -> results -> done, or abandoned (docs/experiment-workflow.md)
status: results
owner: firstmate (svlm-dla-under-split)
# The agent that launches it once approved. The runner:<name> label on the Linear issue wins over this field; empty means tillicum, the captain's own agent (docs/experiment-workflow.md#runners).
runner: tillicum
question: When C1's condition A blocks text from reading the image in layers 1-14 of S-own's two-pass path, does the image message text reads in layers 15-28 become as unusable per unit written as the native single pass's (about 1.8 nats per unit), or does it stay near the full two-pass path's (about 3.2)?
pr: https://github.com/leo1oel/small-vlm/pull/108
# Linear issue (e.g. SMA-12) where the captain discusses and approves; `new --from-linear`, `new --create-linear` or `link` fills it.
linear:
branch: fm/svlm-dla-under-split
# Full SHA the jobs run, recorded at approval. Later commits may only touch experiments/.
commit: 8d27d73b474d50c3cdd159d661251804ec3e2481
config: none (evaluation only; the final S-own checkpoint of SMA-59 on its two-pass path under C1's splits, and the final N-dist checkpoint of SMA-58)
launcher: experiments/2026-11-09-dla-under-split/score.sh <arm> (devtools/caption_image_message_dla.py score), then devtools/caption_image_message_dla.py summarize
# The cluster profile the jobs run on (docs/clusters/<name>.md); required once launched.
cluster: tillicum
# Absolute path on the runner's cluster, normally $VLM_RUNS_ROOT/<id>.
output_root: /gpfs/scrubbed/jiawei/svlm-dla-under-split
gpu_budget: no training; five scoring runs and four test or lint jobs on H200 MIG 1g.18gb slices, 0.44 slice-hours measured (about 0.06 full-H200 hours); the summary is numpy on the login node
# The Slurm jobs (or, off Slurm, launch ids) whose completion finishes the run; move superseded jobs to the Log.
jobs:
  - {id: 442048, arm: tests-and-lint, kind: smoke}
  - {id: 442043, arm: n-dist, kind: eval}
  - {id: 442044, arm: full, kind: eval}
  - {id: 442045, arm: a, kind: eval}
  - {id: 442046, arm: b1, kind: eval}
  - {id: 442047, arm: b0, kind: eval}
result: "It stays near full: with text's reading in layers 1-14 blocked (A), the late image message keeps 2.74 [2.63, 2.86] nats of image-specific correct-token logit per unit written, against 3.18 for the full two-pass path and 1.77 for N-dist (A - full -0.44 [-0.50, -0.38], A - N-dist +0.97 [+0.87, +1.07]), so A keeps about 0.69 of the two-pass path's late per-unit lead; the early read still raises the late direct effect by 0.266 [0.249, 0.282] nats per token, ten times its own direct write, mostly by making the late message larger."
# The TL;DR `sync` keeps at the top of the Linear issue, in plain words a researcher reads in 15 seconds: numbers with their interval, no job ids or internal arm names (docs/experiment-workflow.md#the-tldr).
tldr:
  question: The two-pass model's early layers read the already encoded image but write almost nothing useful directly; is their job to prepare the text so the late layers' reads become usable, which the native model would lack?
  answer: "Only partly. With the early read blocked, what the late layers read from the image is still nearly as usable per unit as with it (2.74 [2.63, 2.86] against 3.18, nats per unit, image-specific, COCO content tokens) and far above the native model's 1.77, so about two thirds of the two-pass path's late usability needs no early read. The early read does feed the late direct effect, raising it by 0.27 nats per token, ten times what it writes directly, but mostly by making the late message larger, not more usable."
  meaning: "The native model's less usable late read is not explained by missing early preparation of the text: late reads of an encoded image are usable on their own. The early read's causal value is an indirect path, mainly through how much the late layers read and through routes this direct attribution does not credit, so the mechanism section should not describe it as making the late read usable."
  needs_decision:
  progress: "all jobs done"
  eta:
  setup:
    Checkpoints: the self-distilled native model with its own teacher on its two-pass path (seed 42, 22,667 steps) under four of C1's second-pass conditions, and the native baseline's single pass as the reference; no training
    Conditions: full two-pass path; A, text's reading of the image blocked in layers 1-14 with the attention sink kept; B1 and B0, A plus the first pass's image rows inserted at layer 15 through C1's fitted ridge map or with only their RMS matched
    Measurement: every layer's attention output at caption text queries split into image, first-position and text parts, projected onto the correct target through the final norm linearized at the actual residual; once with the correct image and once with a mismatched image
    Data: COCO-1000 held-out captions, 9,777 content tokens
    Statistics: paired image bootstrap, 10,000 draws, 95% intervals
    Compute: Tillicum, H200 MIG slices, 0.44 slice-hours
return_checkpoints: {steps: [], optimizer: false}
wandb:
  runs: {}
  report:
---

# Image-message DLA under C1's second-pass splits

A firstmate follow-up to two eval-only results, opened as a direct PR with no Linear issue: it trains nothing and spent 0.44 MIG slice-hours.
It adds `--two-pass-split` to `devtools/caption_image_message_dla.py` (default off) and makes the split's mask hook run first among the attention's pre-hooks (`devtools/two_pass_split.py`), with one unit test in `tests/test_caption_image_message_dla.py`.

## Question and hypothesis

C1 (`experiments/2026-11-09-c1-twopass-split/README.md`, Results) found that blocking text's reading of the image in layers 1-14 of S-own's two-pass path (condition A, sink kept) gives up 0.585 [0.512, 0.663] of G on content-token NLL, out of the 0.740 the full path closes.
The image-message DLA (`experiments/2026-11-09-image-message-dla/README.md`, Results) found that the same layers write almost nothing directly: on the full two-pass path, layers 1-14 contribute 0.028 of the 0.866 nats per token of image-specific DLA, and in layers 15-28 the two-pass path's message is 3.18 nats per unit against N-dist's 1.77 (`results/summary.json` here, `windows.L15-28`, which reproduces those runs bit for bit).
So early reading matters causally but writes little directly.

Firstmate's hypothesis: the early read of an already encoded image works indirectly, preparing the text states so that the late direct reads become usable, and the native single pass lacks this because its early layers see an image that is not yet encoded.
Test: measure the late-layer per-unit usefulness under C1's conditions.

Readings fixed before the run:

- If late per-unit usefulness under A drops toward N-dist's (about 1.8), the early read works indirectly by preparing the text states for the late read.
- If it stays near full (about 3.2), the early read's value is something else (for example its own indirect path) and late reads are usable on their own.

B1 and B0 then ask whether the late reading A keeps depends on the image rows having passed layers 1-14, or only on their being re-coded into that space (C1's fitted ridge map) or not (RMS-matched first-pass rows).

## Design

**Checkpoints** (sha256 of `model.safetensors` checked by `score.sh` before each run):

| Arm    | Checkpoint                                                                                                                         | Pass scored                                       |
| ------ | ---------------------------------------------------------------------------------------------------------------------------------- | ------------------------------------------------- |
| N-dist | `/gpfs/scrubbed/jiawei/svlm-twopass-bench/returned/seed/2026-10-24-route-selfdistill/n-dist-s42/checkpoint-22667`                  | single                                            |
| full   | `/gpfs/scrubbed/jiawei/svlm-twopass-bench/returned/seed/2026-10-31-selfdistill-own-teacher/n-selfdistill-own-s42/checkpoint-22667` | second pass of the two-pass path, as committed    |
| A      | same S-own checkpoint                                                                                                              | second pass, `--two-pass-split a`                 |
| B1     | same S-own checkpoint                                                                                                              | second pass, `--two-pass-split b1` with C1's maps |
| B0     | same S-own checkpoint                                                                                                              | second pass, `--two-pass-split b0`                |

C1's conditions (`devtools/two_pass_split.py`, boundary 14 of 28): A removes text-query to image-key edges in layers 1-14 and keeps the first sequence position (an image row and the attention sink) attendable, leaving image rows unchanged; B0 is A with every non-sink image row entering layer 15 replaced by the first pass's final row rescaled to the RMS of the row it replaces; B1 is A with those rows mapped by C1's ridge map instead (`/gpfs/scrubbed/jiawei/svlm-c1-twopass-split/run/maps/maps.pt`, sha256 `128d7c04…0a79`, checked by `score.sh`; held-out R² 0.835, `experiments/2026-11-09-c1-twopass-split/results/maps.json`).
In A the second pass's image rows are the same as in full, because they come first in the sequence and attend to no text, so A against full changes only the text states the late layers read with.

**Measurement.**
The committed DLA tool unchanged: at every caption text query, each layer's attention output is split in fp32 into the image message (image keys other than position 0), position 0's write and the text part, through the layer's own output projection, and projected onto the correct target through the final RMSNorm linearized at the actual final residual (`experiments/2026-11-09-image-message-dla/README.md`, Design).
Image-specific is correct minus shuffled (the manifest donor image); per unit divides the image-specific DLA by the correct-image message size `Σ ‖m‖ / ‖x‖` over the window's layers, as a ratio of sums over tokens and images.
Windows: layers 1-14, 15-28, all 28 (and 17-21 in `results/summary.md`).
Content tokens: 9,777 targets after the first (the first is predicted by the last image row).

**Wiring.**
`--two-pass-split NAME [--two-pass-split-boundary 14] [--two-pass-split-maps PATH]` on `caption_image_message_dla.py score` installs C1's probe (`two_pass_split.install_from_args`) and records its description, and the maps path and sha256, under `two_pass_split` in the `.npz` meta; unset, nothing is installed.
The split's per-layer mask hook is registered with `prepend=True`, so the DLA capture's attention pre-hook, registered once before any pass, reads the cut mask the attention runs on; with the hook appended instead, the capture rebuilt A's attention from the uncut mask and failed its reconstruction check (relative error 0.926, job 442041).
The new test checks on the tiny S-own model that full records the committed path exactly, that under A and B0 the parts still reconstruct every layer, and that no image message, size or attention mass reaches text below the boundary while the sink keeps its mass.

**Statistics.**
Paired image bootstrap, 10,000 draws over the 1,000 images (seed 20261109), the same draws for every condition; percentile 95% intervals for each ratio and each paired difference.
The differences the spec asks for are A - full, B1 - A, B0 - A (summarize `--pair`) and A - N-dist (every condition against the first run, N-dist).

## Run

Environment: cluster `tillicum`, the shared `small-vlm-t214` venv, H200 MIG 1g.18gb slices, one slice per job.

```bash
# from a frozen copy of `commit` (git archive under $R/code/<commit>, .venv -> the small-vlm-t214 venv)
R=/gpfs/scrubbed/jiawei/svlm-dla-under-split
# unit tests and basedpyright on one MIG slice (442048; 442014 and 442033 ran the tests from the worktree before the commit)
python -m pytest -p no:cacheprovider tests/test_caption_image_message_dla.py tests/test_two_pass_split.py
# per arm (442043-442047): sbatch --account=video --qos=normal --partition=gpu-h200-mig --gpus=1 --cpus-per-task=1 --mem=30G --time=00:45:00
#   experiments/2026-11-09-image-message-dla/job.sh $R/code/<commit> experiments/2026-11-09-dla-under-split/score.sh <n-dist|full|a|b1|b0>
# summary (login node, numpy only)
python devtools/caption_image_message_dla.py summarize $R/summary \
  --run n-dist=$R/out/n-dist.npz --run full=$R/out/full.npz --run a=$R/out/a.npz \
  --run b1=$R/out/b1.npz --run b0=$R/out/b0.npz \
  --anchor n-dist=experiments/2026-11-09-c1-twopass-split/results/reference/n-dist-s42.coco1000.json.gz \
  --anchor full=experiments/2026-11-09-c1-twopass-split/results/full/coco1000.json.gz \
  --anchor a=experiments/2026-11-09-c1-twopass-split/results/a/coco1000.json.gz \
  --anchor b1=experiments/2026-11-09-c1-twopass-split/results/b1/coco1000.json.gz \
  --anchor b0=experiments/2026-11-09-c1-twopass-split/results/b0/coco1000.json.gz \
  --pair a full --pair b1 a --pair b0 a
```

The runs took 0.39 slice-hours and the tests, lint and hook-order control 0.04.

## Expected outputs

- `$R/out/<arm>.npz`: per query and layer, the 13 DLA fields for the correct and the shuffled image, plus per-target NLLs and the checks (33 MB each, kept on scratch).
- `results/summary.json`: every number below, with its interval; `results/summary.md`: the same as tables, including the per-layer table and the caption-token set.
    Per-unit values in layers 1-14 are NaN for A, B1 and B0, where no image message exists (size 0).
- `results/default-path-check.json`: the array-by-array comparison of this commit's N-dist and full runs with the committed runs of `2026-11-09-image-message-dla`.

## Evaluation plan

Primary: late-window (L15-28) per unit image-specific DLA under A, against full and N-dist, with the paired intervals of A - full and A - N-dist.
A counts as "toward N-dist" if it sits closer to N-dist's 1.77 than to full's 3.18, and as "near full" otherwise; the share of full's lead over N-dist that A keeps, (A - N-dist) / (full - N-dist), states where in between.
Secondary: B1 - A and B0 - A per unit, and how the late direct effect A loses splits into message size and per-unit usefulness.
The scorer must first reproduce C1's committed per-caption COCO-1000 NLLs of every condition.

## Results

Every number is from `results/summary.json` (token set `content`; key paths in parentheses) unless named otherwise.

**Checks.**
The default path is unchanged: this commit's N-dist and full runs equal the committed runs of `2026-11-09-image-message-dla` in every array, bit for bit (`results/default-path-check.json`; the only meta change is the added `two_pass_split` record on full).
On all 1,000 images and both image conditions, each condition's per-caption NLL from the same forward matches C1's committed row within 2.2e-5 nats on the content sum and exactly on the last and EOS targets (`checks.<arm>.anchor`).
The three parts reconstruct every layer's attention output within 0.009 relative error under every condition, and the linearized final norm reproduces the normed output within 0.5% (`checks.<arm>.max_reconstruction_error`, `max_norm_error`).
Under A, B1 and B0 the image message is exactly zero in layers 1-14 (size 0.000, `windows.L1-14.size_img_correct`), so the cut is what the capture measured.

**Answer.**
Late per-unit usefulness stays near full.
With text's reading in layers 1-14 blocked, the late image message carries 2.74 nats of image-specific correct-token logit per unit written, against 3.18 on the full path and 1.77 for N-dist.
A loses 0.44 [0.38, 0.50] per unit against full, but stays 0.97 [0.87, 1.07] above N-dist, so it keeps (2.74 - 1.77) / (3.18 - 1.77) = 0.69 of the two-pass path's late per-unit lead (0.52 / 0.67 = 0.78 on the d log p readout).
Late reads of the encoded image are mostly usable on their own, and the native model's low late usability is not explained by its lacking an early read.

**Late window L15-28, content tokens** (nats per token; `token_sets.content.models.<arm>.windows.L15-28`):

| Arm    | Image-specific DLA   | Message size (Σ ‖m‖/‖x‖) | Per unit, image-specific | Image-specific, d log p | Sink, image-specific    |
| ------ | -------------------- | ------------------------ | ------------------------ | ----------------------: | ----------------------- |
| N-dist | 0.375 [0.354, 0.397] | 0.212 [0.209, 0.215]     | **1.77** [1.68, 1.86]    |                   0.290 | 0.001                   |
| full   | 0.837 [0.802, 0.873] | 0.263 [0.260, 0.266]     | **3.18** [3.07, 3.30]    |                   0.536 | 0.040                   |
| A      | 0.571 [0.544, 0.599] | 0.208 [0.206, 0.211]     | **2.74** [2.63, 2.86]    |                   0.393 | -0.013 [-0.026, +0.000] |
| B1     | 0.524 [0.498, 0.550] | 0.203 [0.201, 0.206]     | **2.58** [2.47, 2.70]    |                   0.361 | -0.012                  |
| B0     | 0.100 [0.087, 0.113] | 0.158 [0.154, 0.161]     | **0.64** [0.56, 0.71]    |                   0.073 | -0.004                  |

**Paired differences, L15-28** (`token_sets.content.differences.<pair>.L15-28`; `mean:` keys are the vocabulary-mean readout, `logp:` the d log p readout):

| Difference    | Image-specific DLA (`mean:spec`) | Per unit (`mean:eff_spec`) | Per unit, d log p (`logp:eff_spec`) | Message size (`size`)   |
| ------------- | -------------------------------- | -------------------------- | ----------------------------------- | ----------------------- |
| A - full      | -0.266 [-0.282, -0.249]          | -0.44 [-0.50, -0.38]       | -0.15 [-0.23, -0.07]                | -0.055 [-0.056, -0.053] |
| B1 - A        | -0.047 [-0.052, -0.042]          | -0.16 [-0.18, -0.14]       | -0.11 [-0.13, -0.09]                | -0.005 [-0.006, -0.005] |
| B0 - A        | -0.471 [-0.496, -0.446]          | -2.11 [-2.21, -2.00]       | -1.43 [-1.52, -1.33]                | -0.051 [-0.054, -0.048] |
| A - N-dist    | +0.197 [+0.174, +0.219]          | +0.97 [+0.87, +1.07]       | +0.52 [+0.39, +0.64]                | -0.003 [-0.006, -0.001] |
| full - N-dist | +0.462 [+0.435, +0.491]          | +1.41 [+1.32, +1.50]       | +0.67 [+0.55, +0.78]                | +0.051 [+0.049, +0.054] |

**Early window L1-14 and all layers** (`windows.L1-14`, `windows.all`):

| Arm    | L1-14 image-specific | L1-14 size | L1-14 per unit    | All, image-specific  | All, size | All, per unit     |
| ------ | -------------------- | ---------- | ----------------- | -------------------- | --------- | ----------------- |
| N-dist | 0.007                | 0.024      | 0.29 [0.24, 0.33] | 0.382 [0.360, 0.404] | 0.236     | 1.62 [1.54, 1.71] |
| full   | 0.028 [0.026, 0.031] | 0.046      | 0.62 [0.57, 0.66] | 0.866 [0.829, 0.903] | 0.309     | 2.80 [2.70, 2.90] |
| A      | 0.000                | 0.000      | undefined         | 0.571 [0.544, 0.599] | 0.208     | 2.74 [2.63, 2.86] |
| B1     | 0.000                | 0.000      | undefined         | 0.524 [0.498, 0.550] | 0.203     | 2.58 [2.47, 2.70] |
| B0     | 0.000                | 0.000      | undefined         | 0.100 [0.087, 0.113] | 0.158     | 0.64 [0.56, 0.71] |

What follows from these:

1. **The early read does feed the late direct effect, mostly through amount.**
    Blocking it costs 0.266 [0.249, 0.282] nats per token of late image-specific DLA, about ten times the 0.028 the early layers write directly on the full path.
    The late direct effect is size times per-unit usefulness (0.837 = 0.263 × 3.18 against 0.571 = 0.208 × 2.74), so on a log scale about 60% of that loss is the smaller late message (ln(0.263 / 0.208) = 0.235 of ln(0.837 / 0.571) = 0.382) and about 40% the lower usefulness per unit (0.149).
    Text's attention mass on image keys in the late layers barely changes (0.096 full against 0.089 A, mean over L15-28 of `layers.<l>.mass_img`, no interval), so the late message is smaller because what text gathers from the same image rows is smaller, not because it attends less.
1. **Without the early read, the late message is as large as N-dist's but much more usable.**
    A's late message size equals N-dist's within 0.003 (-0.003 [-0.006, -0.001]) while its per-unit usefulness is 0.97 higher, so with the same amount read the two-pass path's text gets 55% more image-specific signal per unit from an encoded image than the native single pass gets from its own.
    This puts most of the native model's late usability deficit in what its image rows hold when text reads them, not in how its text states were prepared.
1. **B1 keeps most of A's late usefulness; B0 keeps none.**
    Re-coding the first pass's rows through the ridge map costs 0.16 [0.14, 0.18] per unit against A's processed rows (B1 keeps (2.58 - 1.77) / (2.74 - 1.77) = 0.84 of A's lead over N-dist), while RMS-matched raw insertion falls to 0.64, well below N-dist (B0 - A -2.11 [-2.21, -2.00]).
    This matches C1's NLL result (B1 keeps 0.95 of A's late reading, B0 0.12; `experiments/2026-11-09-c1-twopass-split/README.md`, Results) on the direct read itself: the late layers read the encoded image usefully only in the coordinates the first half's processing gives it, which a linear map nearly reproduces.
1. **Most of what A loses is still not on the direct path.**
    On this scorer's 9,777 content tokens, A lowers the image dependence (shuffled minus correct NLL) from 1.244 to 0.689 nats per token, a loss of 0.555 (`models.<arm>.nll_gap_shuffled_minus_correct`), while the image message's image-specific d log p, a first-order direct effect, falls by only 0.156 (0.549 to 0.393, `windows.all.dla_logp_image_specific`), 0.143 of it in the late window.
    So about 28% of the early read's effect on image dependence shows up as lost direct late reading; the rest goes through routes this attribution does not credit (later MLPs and attention reading the early or late messages), which as a first-order share is a rough bound, not a decomposition.

**Readings.**
The pre-stated alternative holds, with a qualification: late per-unit usefulness under A stays near full (2.74 [2.63, 2.86], 0.44 below full and 0.97 above N-dist), so late reads of the encoded image are mostly usable on their own and the early read's value is mainly something else.
The early read does help the late read, by about a third of its per-unit lead and by a quarter more message, but that adds up to about 28% of what A loses in image dependence; the hypothesis that the early read's main job is to make the late direct read usable, and that the native model's deficit is the absence of that preparation, does not hold.

**Caveats.**

- DLA credits only the direct path to the logits; an early message that later layers turn into features counts as zero, which is the very path this follow-up points to and does not measure.
- Message size divides by the norm of the final residual `x`, which differs between conditions; A against full compares the same image rows read from different text states, so a change in `‖x‖` moves both size and per unit together, while the image-specific DLA itself is unaffected by that normalization.
- The caption-token set (adding the last non-EOS target) gives the same late ordering, with per-unit values 0.04-0.10 lower and every paired difference above within 0.07 (`token_sets.caption.models.<arm>.windows.L15-28`, `token_sets.caption.differences`).
- One training seed per checkpoint, COCO-1000 only, boundary 14 only.

## Log

- 2026-11-09: wiring and test at `8d27d73b`; tests (442014, 442033), hook-order control without `prepend=True` (442041, failed as expected), tests and basedpyright at the commit (442048), five COCO-1000 runs (442043-442047) on MIG slices, 0.44 slice-hours in total; summary on the login node.
