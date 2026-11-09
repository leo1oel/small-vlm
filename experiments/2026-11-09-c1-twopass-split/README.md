---
id: 2026-11-09-c1-twopass-split
title: C1, split the two-pass path's second pass into early reading, image-row processing and text weights
# proposed -> approved -> running -> results -> done, or abandoned (docs/experiment-workflow.md)
status: results
owner: firstmate (svlm-c1-twopass-split)
# The agent that launches it once approved. The runner:<name> label on the Linear issue wins over this field; empty means tillicum, the captain's own agent (docs/experiment-workflow.md#runners).
runner: tillicum
question: Of the three things the two-pass path changes at once (the image is encoded before text reads it, the image rows pass through the first half of the language layers, the image rows run on the text weights), which ones carry its gain on S-own, and does the image need the first half's processing or only to be encoded first?
pr: https://github.com/leo1oel/small-vlm/pull/107
# Linear issue (e.g. SMA-12) where the captain discusses and approves; `new --from-linear`, `new --create-linear` or `link` fills it.
linear:
branch: fm/svlm-c1-twopass-split
# Full SHA the jobs run, recorded at approval. Later commits may only touch experiments/.
commit: 6d36652e68c4eb0cd9c72c27c2c62ef738f81ca3
config: none (evaluation only; the final S-own checkpoint of SMA-59 on its two-pass path)
launcher: experiments/2026-11-09-c1-twopass-split/run.sh fit | coco <split>... | recap <split>..., then experiments/2026-11-09-c1-twopass-split/analyze.py
# The cluster profile the jobs run on (docs/clusters/<name>.md); required once launched.
cluster: tillicum
# Absolute path on the runner's cluster, normally $VLM_RUNS_ROOT/<id>.
output_root: /gpfs/scrubbed/jiawei/svlm-c1-twopass-split
gpu_budget: no training; one map fit and 20 scoring runs on H200 MIG 1g.18gb slices, 1.9 slice-hours measured with the smoke (about 0.27 full-H200 hours), plus unit tests and the template check on CPU
# The Slurm jobs (or, off Slurm, launch ids) whose completion finishes the run; move superseded jobs to the Log.
jobs:
  - {id: 441600, arm: tests, kind: smoke}
  - {id: 441631, arm: template, kind: smoke}
  - {id: 441632, arm: smoke, kind: smoke}
  - {id: 441645, arm: maps-b0.5-b1, kind: eval}
  - {id: 441646, arm: coco, kind: eval}
  - {id: 441647, arm: recap-1, kind: eval}
  - {id: 441648, arm: recap-2, kind: eval}
result: "Text reading the image in layers 1-14 carries most of the two-pass gain (0.585 [0.512, 0.663] of G on content-token NLL); with that reading removed, the image rows need the first half only as a linear re-coding (a ridge map from the first pass's rows keeps 0.91-0.95 of the late reading, per-channel standardization 0.49-0.69 of its image-specific part, plain insertion 0.12)."
# The TL;DR `sync` keeps at the top of the Linear issue, in plain words a researcher reads in 15 seconds: numbers with their interval, no job ids or internal arm names (docs/experiment-workflow.md#the-tldr).
tldr:
  question: Does the two-pass model gain because the image is encoded before text reads it, because the image rows go through the first half of the language layers, or because they run on the text weights?
  answer: "Mostly because text reads the encoded image from the first layers on: blocking that reading in layers 1-14 gives up 0.585 [0.512, 0.663] of the gap to the separate tower on content-token NLL, out of the 0.740 the two-pass path closes. With early reading blocked, handing the late layers the first pass's image rows works almost as well as the processed rows once a fitted linear map re-codes them (0.95 of the late reading on NLL, 0.91 on image dependence and ReCap), and fails without it (0.12). Running the second pass's image rows on the image-specific weights instead breaks reading entirely, which only says that path was never trained."
  meaning: "Takeaway 6 should credit early reading of an already encoded image, and describe the first half's work on the image rows as a re-coding a linear map nearly reproduces, rather than say the image must be processed by the first half or that only the encoding order matters."
  needs_decision:
  progress: "all jobs done"
  eta:
  setup:
    Checkpoint: S-own (self-distilled native model with its own teacher, seed 42, 22,667 steps) on its two-pass path, the Table 4 row; no training
    Conditions: every change in the second pass only, boundary after layer 14 of 28; the first sequence position (an image row and the attention sink) stays attendable unless named otherwise
    Maps: fitted on 2,400 ImageNet-100 training images, ridge penalty chosen on 600 more, R² reported on 1,000 held-out validation images
    Metrics: COCO-1000 content-token NLL (primary) and caption-token NLL, image dependence (shuffled minus correct), ReCap-256 NLL and dependence
    Statistics: 10,000 paired image bootstrap draws, shares of G between the native baseline and the separate tower
    Compute: Tillicum, H200 MIG slices, 1.9 slice-hours
return_checkpoints: {steps: [], optimizer: false}
wandb:
  runs: {}
  report:
---

# C1: split the two-pass path's second pass

## Question and hypothesis

The paper's Takeaway 6 credits the two-pass path, whose Table 4 row is S-own read on that path.
The path changes three things at once against the single pass: the image is fully encoded before any text reads it, the encoded image rows are processed again by the language layers' first half, and those rows run on the text weights (`src/vlm/config/config_schema.py`, `SelfDistillConfig`: the first pass's final image rows, rescaled to the stem RMS, enter the second pass as plain causal tokens on the text weights).
C1 is the paper agent's eval-only protocol to tell them apart, with the boundary after layer 14, where the dose-response curve sits at d = 14.
Its decision rule: B clearly worse than A (B1 too) reads as "the image must be processed by the first half" (Takeaway 6 version 1); A close to B reads as "only being encoded first matters" (version 2); full minus A is the first-half reading's contribution; C minus full is the text weights' contribution, directional only.
Firstmate added two things.
B0.5 separates plain distribution mismatch from a full linear re-coding: B1 close to A with B0.5 far reads as the first half acting as a linear re-coding of the image (a connector-like step), not as "only order matters".
And because the second pass's first sequence position is an image row that holds 0.47-0.60 of all text attention (`/gpfs/projects/krishna/jiaweigu/firstmate/data/svlm-thesis-evidence/report.md`, section 3), every cut keeps that sink attendable, and A and the all-layer bound are also run with it cut so its effect is visible.

## Design

Every condition changes the second pass only; the first pass, the splice and both scorers are the committed ones.
Layers are numbered 1-28 here (zero-based 0-27 in the code); the boundary b is 14.
The conditions are `SPLITS` in `devtools/two_pass_split.py`, selected with `--two-pass-split <name>` on `devtools/paper_heldout_score.py` and `devtools/read_shock_score.py`; unset, both scorers' outputs are unchanged.

| Condition        | Text reads image in       | Image rows entering layer 15                                                 | Image rows' weights and attention           |
| ---------------- | ------------------------- | ---------------------------------------------------------------------------- | ------------------------------------------- |
| full             | 1-28                      | processed by layers 1-14 (as trained)                                        | text weights, causal                        |
| A                | 15-28 (sink kept in 1-14) | processed by layers 1-14                                                     | text weights, causal                        |
| A sink-cut       | 15-28                     | processed by layers 1-14                                                     | text weights, causal                        |
| B0               | as A                      | the first pass's final rows, each rescaled to the RMS of the row it replaces | text weights, causal                        |
| B0.5             | as A                      | the first pass's final rows, per-channel mean and std moved to the target's  | text weights, causal                        |
| B1               | as A                      | the first pass's final rows through an affine ridge map                      | text weights, causal                        |
| C                | 1-28                      | processed by layers 1-14 on the image weights                                | image Q/K/V/O, bidirectional, 2D image RoPE |
| C 1D RoPE        | 1-28                      | as C                                                                         | as C with the second pass's 1D positions    |
| cut-all          | nowhere but the sink      | processed by layers 1-14                                                     | text weights, causal                        |
| cut-all sink-cut | nowhere                   | processed by layers 1-14                                                     | text weights, causal                        |

The cuts remove text-query to image-key edges only and leave every image row's own attention as the checkpoint has it.
The existing `--cut-mask edges` cut (`devtools/e6_caption_cuts.py`, `install_text_image_cut_layers`) removes every text-query to image-key edge with no exception for the sink, so on the second pass it would cut the sink too; the C1 cut instead keeps sequence position 0 attendable unless the condition says sink-cut.
In B the sink row is left as A has it and every other image row is replaced before layer 15.
The B0.5 and B1 maps (`devtools/two_pass_split_fit.py`) map the first pass's final-norm image rows to the second pass's image rows entering layer 15, using the dose-response procedure's images: the first 30 ImageNet-100 training images per class, 24 to fit (2,400) and 6 to choose the ridge penalty (600), plus the first 10 validation images per class (1,000) as a held-out set no choice touched, each read with the reference text "A photo".
C runs the second pass's image rows on the image-specific Q/K/V/O with bidirectional attention among one image's rows, which this model never trained on, so it is directional only.

Metrics, all token-weighted ratios of sums over images, with N-dist and X-dist as the G endpoints (`experiments/2026-11-09-c1-twopass-split/analyze.py`):

- Content-token NLL (primary): COCO-1000 correct-image NLL over every non-EOS target but the last.
- Caption-token NLL: COCO-1000 correct-image NLL over every non-EOS target.
- Image dependence: COCO-1000 content NLL with a shuffled image minus with the correct one.
- ReCap NLL and ReCap dependence: ReCap-256 correct-image NLL over caption[1:] plus EOS (tier A's ReCap NLL), and shuffled minus correct.

Share of G is (N-dist − condition) / (N-dist − X-dist), with the sign flipped for dependence so a larger dependence closes more.
For B0, B0.5 and B1 the readout also reports the share of A's late reading each keeps, (cut-all − X) / (cut-all − A): 1 means the insertion gives text everything it gets from reading the image in layers 15-28 with layers 1-14 intact, 0 means nothing.
Every interval is a 95% interval over 10,000 paired image bootstrap draws (seed 20261002, the same draws for every condition and both references).
No CAPEval.

## Run

Environment: cluster `tillicum` ([`docs/clusters/tillicum.md`](../../docs/clusters/tillicum.md)), the shared `small-vlm-t214` venv, H200 MIG 1g.18gb slices, one slice per job.

```bash
# from a checkout at `commit`; run.sh checks the checkpoint's sha256 first
REPO=$PWD devtools/submit.sh eval --time=03:00:00 experiments/2026-11-09-c1-twopass-split/run.sh fit   # then coco/recap b0.5 b1 (441645)
REPO=$PWD devtools/submit.sh eval --time=03:00:00 experiments/2026-11-09-c1-twopass-split/run.sh coco full a a-sink-cut b0 c c-1d-rope cut-all cut-all-sink-cut  # 441646
REPO=$PWD devtools/submit.sh eval --time=03:00:00 experiments/2026-11-09-c1-twopass-split/run.sh recap full a a-sink-cut b0  # 441647
REPO=$PWD devtools/submit.sh eval --time=03:00:00 experiments/2026-11-09-c1-twopass-split/run.sh recap c c-1d-rope cut-all cut-all-sink-cut  # 441648
uv run --no-sync python experiments/2026-11-09-c1-twopass-split/analyze.py
```

Checkpoint: `/gpfs/scrubbed/jiawei/svlm-twopass-bench/returned/seed/2026-10-31-selfdistill-own-teacher/n-selfdistill-own-s42/checkpoint-22667` (sha256 `b07b2d16…b688`, checked by `run.sh`).
Smoke: the unit tests (`tests/test_two_pass_split.py`, 42 passed, job 441600), the Hub template check (441631), and job 441632, which fitted the maps on 5 images per partition and scored every split on 20 COCO pairs and four splits on 2 ReCap pairs.
The full runs took 1.82 slice-hours, the smoke 0.07.

## Expected outputs

- Per condition, `results/<condition>/coco1000.json.gz` (the scorer's `coco1000.json`, gzipped) and `results/<condition>/recap256.jsonl` with its header.
- `results/maps.json`: the map fit's row counts, ridge selection and R² on every partition; the maps themselves (`maps.pt`, 4 MB) stay at `<output_root>/run/maps/`.
- `results/analysis.json`: every number below, written by `analyze.py`.
- References, already committed: `results/reference/` (the content-token COCO-1000 scorings of N-dist, X-dist and the committed S-own two-pass row) and SMA-64's ReCap-256 files in `experiments/2026-11-06-twopass-benchmarks/results/`.

## Evaluation plan

The anchor must hold first: full reproduces the committed Table 4 scoring row by row.
Then full − A is the first-half reading's contribution, B0, B0.5 and B1 against A decide whether the image needs the first half's processing, and C − full is the text weights' contribution, directionally.
A contrast counts when its bootstrap interval excludes zero, and its size is judged in shares of G (COCO) or, for B, in the share of A's late reading kept.

## Results

Text reading the encoded image in layers 1-14 carries most of the two-pass gain, and with that reading removed the image rows need the first half only as something close to a linear re-coding.
Blocking text-to-image attention in layers 1-14 (A) gives up 0.585 [0.512, 0.663] of G on content-token NLL, out of the 0.740 the full two-pass path closes.
With the early reading blocked, inserting the first pass's image rows at layer 15 through a ridge map (B1, held-out R² 0.835) keeps 0.95 of A's late reading on content NLL and 0.91 on both image-dependence measures and on ReCap NLL, while plain insertion (B0) keeps 0.12 and per-channel standardization (B0.5) keeps 0.69 of the COCO image dependence and 0.49 of the ReCap NLL gain.
By the rule set before the run, that reads as the first half acting as a linear re-coding of the image (a connector-like step), not as "only order matters" and not as processing no linear map can stand in for.

### Anchor

The full condition reproduces the committed S-own two-pass scoring exactly: the largest per-image difference against `results/reference/n-selfdistill-own-s42-twopass.coco1000.json.gz` over every NLL field is 0.0, and against SMA-64's `n-selfdistill-own-s42-twopass/recap256.jsonl` it is 0.0 too (`results/analysis.json`, `anchor`).

### COCO-1000

Values are nats per token; shares of G with 95% intervals; source `results/analysis.json` (`coco.metrics`).
G is 0.340 [0.311, 0.371] on content NLL, 0.297 [0.267, 0.328] on caption NLL and 0.408 [0.375, 0.442] on image dependence.

| Condition        | Content NLL | Share of G              | Caption NLL | Share of G              | Image dependence | Share of G              |
| ---------------- | ----------- | ----------------------- | ----------- | ----------------------- | ---------------- | ----------------------- |
| N-dist           | 4.6743      | 0                       | 4.8627      | 0                       | 0.8175           | 0                       |
| X-dist           | 4.3339      | 1                       | 4.5656      | 1                       | 1.2258           | 1                       |
| full             | 4.4223      | +0.740 [+0.701, +0.779] | 4.6587      | +0.687 [+0.642, +0.730] | 1.1391           | +0.788 [+0.746, +0.832] |
| A                | 4.6216      | +0.155 [+0.075, +0.231] | 4.7405      | +0.411 [+0.335, +0.489] | 0.6363           | −0.444 [−0.531, −0.367] |
| A sink-cut       | 4.6266      | +0.140 [+0.065, +0.213] | 4.7066      | +0.525 [+0.453, +0.603] | 0.6264           | −0.468 [−0.553, −0.392] |
| B0               | 4.9834      | −0.908 [−1.095, −0.744] | 4.9815      | −0.400 [−0.560, −0.261] | 0.1410           | −1.656 [−1.850, −1.494] |
| B0.5             | 4.5745      | +0.293 [+0.197, +0.386] | 4.6715      | +0.643 [+0.551, +0.737] | 0.4437           | −0.915 [−1.041, −0.808] |
| B1               | 4.6414      | +0.097 [+0.015, +0.174] | 4.7592      | +0.349 [+0.271, +0.427] | 0.5809           | −0.579 [−0.673, −0.496] |
| C                | 5.9637      | −3.788 [−4.194, −3.441] | 5.8919      | −3.464 [−3.895, −3.095] | 0.0291           | −1.930 [−2.169, −1.726] |
| C 1D RoPE        | 6.4629      | −5.254 [−5.829, −4.766] | 6.2167      | −4.557 [−5.140, −4.073] | 0.0305           | −1.927 [−2.169, −1.720] |
| cut-all          | 5.0334      | −1.055 [−1.228, −0.903] | 5.0724      | −0.705 [−0.866, −0.566] | 0.0118           | −1.973 [−2.192, −1.787] |
| cut-all sink-cut | 5.0800      | −1.192 [−1.375, −1.032] | 5.1037      | −0.811 [−0.981, −0.666] | 0.0113           | −1.974 [−2.192, −1.787] |

### ReCap-256

Values are nats per token, source `results/analysis.json` (`recap.metrics`).
G is only 0.030 [0.027, 0.033] on ReCap NLL, so shares of G there run to double digits and the table gives nats; the shares are in `analysis.json`.

| Condition        | ReCap NLL | ReCap dependence |
| ---------------- | --------- | ---------------- |
| N-dist           | 1.3944    | 0.2512           |
| X-dist           | 1.3642    | 0.3029           |
| full             | 1.3768    | 0.2618           |
| A                | 1.4506    | 0.1717           |
| A sink-cut       | 1.4389    | 0.1728           |
| B0               | 1.5954    | 0.0140           |
| B0.5             | 1.5197    | 0.0863           |
| B1               | 1.4624    | 0.1574           |
| C                | 1.8021    | 0.0021           |
| C 1D RoPE        | 2.4560    | 0.0516           |
| cut-all          | 1.5873    | 0.0005           |
| cut-all sink-cut | 1.5578    | 0.0000           |

### Contrasts

Paired differences X − Y in nats with 95% intervals (negative NLL and positive dependence favor X), and for COCO content the share of G it gains; source `results/analysis.json` (`coco.contrasts`, `recap.contrasts`).

| Contrast                   | Content NLL                | Share of G gained       | Image dependence           | ReCap NLL                  | ReCap dependence           |
| -------------------------- | -------------------------- | ----------------------- | -------------------------- | -------------------------- | -------------------------- |
| full − A                   | −0.1993 [−0.2254, −0.1725] | +0.585 [+0.512, +0.663] | +0.5028 [+0.4718, +0.5345] | −0.0738 [−0.0769, −0.0709] | +0.0902 [+0.0857, +0.0949] |
| B0 − A                     | +0.3618 [+0.3327, +0.3905] | −1.063 [−1.209, −0.932] | −0.4953 [−0.5260, −0.4651] | +0.1448 [+0.1387, +0.1508] | −0.1577 [−0.1656, −0.1499] |
| B0.5 − A                   | −0.0471 [−0.0676, −0.0270] | +0.138 [+0.080, +0.198] | −0.1926 [−0.2085, −0.1769] | +0.0691 [+0.0655, +0.0727] | −0.0854 [−0.0898, −0.0811] |
| B1 − A                     | +0.0198 [+0.0151, +0.0246] | −0.058 [−0.073, −0.045] | −0.0554 [−0.0620, −0.0488] | +0.0118 [+0.0108, +0.0129] | −0.0143 [−0.0155, −0.0130] |
| B1 − B0.5                  | +0.0669 [+0.0472, +0.0865] | −0.197 [−0.254, −0.140] | +0.1372 [+0.1228, +0.1515] | −0.0573 [−0.0604, −0.0542] | +0.0711 [+0.0674, +0.0750] |
| A sink-cut − A             | +0.0050 [−0.0042, +0.0143] | −0.015 [−0.042, +0.013] | −0.0099 [−0.0170, −0.0029] | −0.0118 [−0.0131, −0.0104] | +0.0011 [+0.0005, +0.0017] |
| cut-all − A                | +0.4118 [+0.3914, +0.4320] | −1.210 [−1.338, −1.099] | −0.6245 [−0.6529, −0.5965] | +0.1367 [+0.1300, +0.1431] | −0.1712 [−0.1797, −0.1630] |
| cut-all sink-cut − cut-all | +0.0466 [+0.0351, +0.0579] | −0.137 [−0.174, −0.102] | −0.0005 [−0.0073, +0.0061] | −0.0295 [−0.0315, −0.0275] | −0.0005 [−0.0009, −0.0002] |
| C − full                   | +1.5415 [+1.4787, +1.6043] | −4.528 [−4.928, −4.182] | −1.1100 [−1.1719, −1.0494] | +0.4253 [+0.3823, +0.4732] | −0.2598 [−0.3145, −0.2053] |
| C 1D RoPE − full           | +2.0406 [+1.9753, +2.1076] | −5.994 [−6.563, −5.512] | −1.1087 [−1.1743, −1.0428] | +1.0792 [+1.0006, +1.1566] | −0.2102 [−0.2682, −0.1507] |

### The insertions on A's scale

Share of A's late reading each insertion keeps, (cut-all − X) / (cut-all − A), with 95% intervals; source `results/analysis.json` (`*.late_reading_kept`).
The map R² is on the 1,000 held-out ImageNet-100 validation images, against the second pass's image rows entering layer 15 (`results/maps.json`).

| Insertion | Map R² (held out) | Content NLL             | Caption NLL             | Image dependence        | ReCap NLL               | ReCap dependence        |
| --------- | ----------------- | ----------------------- | ----------------------- | ----------------------- | ----------------------- | ----------------------- |
| B0        | −3.345            | +0.121 [+0.056, +0.187] | +0.274 [+0.203, +0.346] | +0.207 [+0.170, +0.242] | −0.059 [−0.075, −0.045] | +0.079 [+0.067, +0.091] |
| B0.5      | −0.047            | +1.114 [+1.065, +1.166] | +1.208 [+1.152, +1.267] | +0.692 [+0.670, +0.713] | +0.494 [+0.483, +0.505] | +0.501 [+0.490, +0.513] |
| B1        | 0.835             | +0.952 [+0.941, +0.963] | +0.944 [+0.931, +0.957] | +0.911 [+0.901, +0.921] | +0.913 [+0.906, +0.920] | +0.917 [+0.910, +0.923] |

The ridge penalty chosen on the 600 selection images is 1e-6 of the mean Gram diagonal, with selection R² 0.835 and fit R² 0.837; R² is flat from no penalty to 1e-3 and falls only at 1e-1 (0.824), so the map is not penalty-limited (`results/maps.json`).

### Readings

1. **Early reading carries most of the gain.**
    Full − A is 0.199 nats of content NLL, 0.585 [0.512, 0.663] of G out of the 0.740 the full path closes, so about four fifths of what the two-pass path gains on COCO needs text to read the image in layers 1-14.
    With that reading blocked, S-own's image dependence (0.636) falls below N-dist's (0.818) and its ReCap NLL (1.451) is worse than N-dist's (1.394).
    A is an ablation of a model trained to read in every layer, so it measures how much this model takes from layers 1-14, not what a model trained to read only late would reach; the thesis-evidence report's attribution of 45-52% of the serial models' COCO image use to layers 1-14 (`/gpfs/projects/krishna/jiaweigu/firstmate/data/svlm-thesis-evidence/report.md`, its summary table) points the same way.
1. **The first half's processing of the image rows is close to a linear re-coding.**
    B0, the first pass's rows inserted with only their RMS matched, is clearly worse than A on every metric (it keeps 0.12 of A's late reading on content NLL and none on ReCap NLL), so being encoded first is not enough on its own and Takeaway 6 version 2 does not hold.
    B1 is also worse than A with intervals that exclude zero, as version 1 predicts, but by little: +0.020 [+0.015, +0.025] nats of content NLL, 0.058 of G, and it keeps 0.91-0.95 of A's late reading on every metric.
    B0.5 is far from A on the image-specific measures (0.69 of the COCO dependence, 0.49-0.50 of the ReCap NLL and dependence), so the gap is not a plain per-channel distribution mismatch; it needs the cross-channel re-coding the ridge map provides.
    By the rule set before the run, B1 close to A with B0.5 far reads as the first half acting as a linear re-coding of the image, a connector-like step, rather than as "only order matters".
1. **B0.5's COCO NLL gain is not image-specific.**
    B0.5 beats A on COCO content NLL (−0.047 [−0.068, −0.027]) and caption NLL, but its image dependence drops by 0.193 and its shuffled-image content NLL is also 0.240 nats lower than A's (5.018 against 5.258, correct plus dependence from the table), so the standardized rows act as a better generic prefix while carrying less of the particular image.
    This is why the B readings above rest on image dependence and ReCap, which agree with each other, and why content NLL alone would have misread B0.5.
1. **The sink does not change any reading.**
    Cutting the sink in layers 1-14 changes A's content NLL by +0.005 [−0.004, +0.014] (no effect), its caption and ReCap NLL by −0.034 and −0.012 (slightly better) and its image dependence by −0.010; cutting it in every layer changes the bound's content NLL by +0.047 and ReCap NLL by −0.030 and leaves image dependence where it was (−0.0005 [−0.0073, +0.0061]).
    So the sink carries almost nothing image-specific, its effect on NLL is under 0.05 nats with mixed sign, and keeping it attendable, as every C1 cut does, leaves A, B and the bound comparable with the full path without changing any conclusion.
1. **C says the second pass cannot run on the image weights, not what the text weights contribute.**
    C is far worse than reading no image at all (content NLL 5.964 against cut-all's 5.033) with image dependence near zero (0.029), and the 1D-RoPE variant is worse again (6.463).
    In C the image-specific weights receive the first pass's final rows, which they never saw as input (they were trained on stem patches), so C − full mixes that input mismatch with the weight swap; the only safe reading is that the second pass's text layers need image rows produced the way they were trained, and the text weights' own contribution remains unmeasured.
1. **The lower bound.**
    With no reading in any layer (cut-all) S-own is 0.359 nats of content NLL worse than N-dist (−1.055 of G), which bounds every condition from below; only C and C 1D RoPE fall under it.

For Takeaway 6 this suggests crediting early reading of an image that is already encoded, and describing the first half's work on the image rows as a re-coding that a fitted linear map nearly reproduces (0.91-0.95 of the late reading), rather than either "the image must be processed by the first half" or "only the encoding order matters".

### Caveats

- Every condition is an inference-time ablation of a model trained on the full path; none was trained, so shares lost measure how much this model relies on each part, not how a model trained without it would do.
- The maps were fitted on ImageNet-100 images read with "A photo" and applied to COCO and ReCap captions; B1's 0.91-0.95 likely understates what an in-domain linear map would keep.
- The boundary is 14 only; whether the re-coding stays linear at other depths was not measured here (the dose-response maps in the thesis-evidence report give R² 0.60 at depth 14 for a different target, depth-28 rows).

## Log

- 2026-11-09: the paper agent wrote C1; firstmate added B0.5, the sink handling and content NLL as primary.
- 2026-11-09: flags and unit tests (441600); smoke (441632) on the working tree that became `6d36652e`, where the full condition already matched the committed rows exactly.
- 2026-11-09: map fit and full scoring (441645-441648) at `6d36652e`, 1.82 MIG slice-hours; results collected and analyzed.
