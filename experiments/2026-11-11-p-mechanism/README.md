---
id: 2026-11-11-p-mechanism
title: P's mechanism (eval only), C1 splits, pass-1 depth dose-response, image-message DLA and a per-layer word-level measure of image rows
# proposed -> approved -> running -> results -> done, or abandoned (docs/experiment-workflow.md)
status: results
owner: firstmate (svlm-p-mechanism)
# The agent that launches it once approved. The runner:<name> label on the Linear issue wins over this field; empty means tillicum, the captain's own agent (docs/experiment-workflow.md#runners).
runner: tillicum
question: Do the eval-only mechanism results measured on S-own (C1's split, the pass-1 depth dose-response, the image-message DLA) hold on P, the two-pass model the paper reports, and at which layer does each model's image rows become word level relative to where text reads them?
pr: https://github.com/leo1oel/small-vlm/pull/111
# Linear issue (e.g. SMA-12) where the captain discusses and approves; `new --from-linear`, `new --create-linear` or `link` fills it.
linear:
branch: fm/svlm-p-mechanism
# Full SHA the jobs run, recorded at approval. Later commits may only touch experiments/.
commit: e966d29b5c8bc5bf0fea31ad04b4f6e1e1b26ed9
config: none (evaluation only; SMA-65's P final checkpoint on its two-pass path, plus the committed N-dist, X-dist and S-own final checkpoints for the word-level measure)
launcher: experiments/2026-11-11-p-mechanism/run.sh fit | coco <cond>... | recap <cond>... | dla <split>... | words <model>..., then collect.sh, analyze.py, readings.py
# The cluster profile the jobs run on (docs/clusters/<name>.md); required once launched.
cluster: tillicum
# Absolute path on the runner's cluster, normally $VLM_RUNS_ROOT/<id>.
output_root: /gpfs/scrubbed/jiawei/svlm-p-mechanism/run
gpu_budget: no training; 3.53 MIG 1g.18gb slice-hours measured (about 0.50 full-H200 hours) for the smoke, tests, map fits, 34 scoring runs and five word-level collections, plus 0.28 h of CPU jobs for the summaries
# The Slurm jobs (or, off Slurm, launch ids) whose completion finishes the run; move superseded jobs to the Log.
jobs:
  - {id: 447942, arm: smoke, kind: smoke}
  - {id: 447974, arm: tests-lint, kind: smoke}
  - {id: 447983, arm: maps, kind: eval}
  - {id: 447984, arm: coco-c1, kind: eval}
  - {id: 447985, arm: coco-depth-raw, kind: eval}
  - {id: 447989, arm: coco-maps, kind: eval}
  - {id: 447986, arm: recap-c1, kind: eval}
  - {id: 447990, arm: recap-maps, kind: eval}
  - {id: 447987, arm: dla, kind: eval}
  - {id: 447991, arm: dla-b1, kind: eval}
  - {id: 447988, arm: words, kind: eval}
  - {id: 448131, arm: words-random, kind: eval}
result: "On P, text reading the image in layers 1-14 carries most of the image-specific gain (blocking it costs 1.49 [1.40, 1.60] of G in COCO image dependence and 3.7 G of ReCap NLL) but only 0.35 [0.27, 0.43] of G in COCO content NLL, against S-own's 0.59; layers 1-14's work on the image rows is again close to a linear re-coding (a ridge map keeps 0.82-0.94 of the late reading); the dose-response is monotone in depth (d14 0.61, d20 0.98, d24 1.14 of G), with depth 24's edge over the full path a generic, not image-specific gain; under a class-held-out map with shuffled-name and random-network baselines, the rows P's second pass reads are at the separate tower's word level from layer 0, while N-dist's rows reach it only around layer 8 (mapped) or 18 (in the text's own coordinates)."
# The TL;DR `sync` keeps at the top of the Linear issue, in plain words a researcher reads in 15 seconds: numbers with their interval, no job ids or internal arm names (docs/experiment-workflow.md#the-tldr).
tldr:
  question: Do the mechanism results measured on S-own hold on P, the two-pass model the paper reports, and where do each model's image tokens become word-like relative to where text reads them?
  answer: "Mostly. On P, blocking text from reading the image in the first 14 layers removes more of the image-specific gain than on S-own (image dependence falls from 0.92 to -0.57 of the native-to-tower gap; ReCap NLL ends worse than the native baseline), but on COCO content NLL it costs only 0.35 of the gap, because the blocked model becomes a better image-independent prior. Inserting the first pass's image tokens at layer 15 through a fitted linear map keeps 0.82-0.94 of the late reading, as on S-own. Reading first-pass tokens of increasing depth helps monotonically, 0.61 of the gap at depth 14 and 0.98 at depth 20. Under a class-held-out word map checked against shuffled names and a random network, the tokens P's second pass reads already sit at the separate tower's word level, while the native single pass's tokens get there only mid-stack."
  meaning: "Appendix support for the working hypothesis on the reported model: the reading pass receives tokens already at the tower's word level and needs to read them from the first layers, while the first layers' own work on the image tokens is close to a linear re-coding. Content NLL alone understates early reading on P, so the appendix should lead with image dependence and ReCap. A seen-class probe cannot show word level, since it scores shuffled names as well as real ones."
  needs_decision:
  progress: "all jobs done"
  eta:
  setup:
    Checkpoints: P (SMA-65 n-twopass, seed 42, step 22,667, two-pass path); N-dist, X-dist and S-own final checkpoints for the word-level measure; no training
    Conditions: C1's second-pass splits at layer 14 (full, A, A sink-cut, B0, B0.5, B1, C, cut-all); the second pass reading pass-1 rows of depth 7, 14, 20, 24, ridge-mapped and raw; image-message DLA under full, A, B1, B0
    Word level: ImageNet-100, mean image row per layer against the class name's input embedding and its text state, seen-class and class-held-out ridge maps and no map, z-scored features, 5 shuffled-name tables, a random-weight N-dist
    Metrics: COCO-1000 content-token NLL, caption NLL and image dependence, ReCap-256 NLL and dependence, shares of the N-dist to X-dist gap G
    Statistics: 10,000 paired image bootstrap draws (2,000 for the word-level measure), S-own's committed C1 rows on the same draws
    Compute: Tillicum, H200 MIG slices, 3.53 slice-hours
return_checkpoints: {steps: [], optimizer: false}
wandb:
  runs: {}
  report:
---

# P's mechanism: C1, the depth dose-response, the image-message DLA and a word-level measure

This is a firstmate task opened as a direct PR with no Linear issue, under the owner's standing rule for small eval-only measurements.
It is supporting evidence for the paper's appendix, not a main result.

## Question and hypothesis

The paper's working hypothesis, from the owner's discussion with another agent, has two parts.
(1) The image has to be encoded up to "word level" before the language model can use it.
(2) Once there, it has to enter the language model at the input and be processed in context, going up the layers with the text, rather than being read from the side.
The evidence so far was measured on S-own (SMA-59), not on P (SMA-65's `n-twopass`), the model the paper reports, and "word level" had no operational measure:

- C1 on S-own (`experiments/2026-11-09-c1-twopass-split/README.md`): full 0.740 of G, A (no text reading in layers 1-14) 0.155, B1 (pass-1 rows ridge-mapped in at layer 15) 0.097, B0 (raw insert) -0.908.
- The image-message DLA (`experiments/2026-11-09-image-message-dla/`, `experiments/2026-11-09-dla-under-split/results/summary.md`): image-specific DLA per unit 1.62 for N-dist, 2.80 for S-own two-pass, 2.75 for X-dist; early reading acts mostly through text-side computation.
- The dose-response on S (`/gpfs/projects/krishna/jiaweigu/firstmate/data/svlm-thesis-evidence/report.md`, section 1): the second pass reading S's pass-1 rows of depth d through a ridge map closes 0.33 of G at d = 14 and 0.82 at d = 24.

This experiment repeats the three on P and adds a descriptive word-level measure on N-dist, P, S-own and X-dist.
Firstmate's prior was that P reproduces S-own's pattern, since P is the same architecture trained on the two-pass loss alone (`self_distill_kl_weight` 0, `self_distill_single_pass_ce` false in its `config.json`).

## Design

### Checkpoints

| Model          | Path                                                                                                                               | `model.safetensors` sha256 |
| -------------- | ---------------------------------------------------------------------------------------------------------------------------------- | -------------------------- |
| P (two-pass)   | `/gpfs/scrubbed/jiawei/svlm-sma65-tillicum-score/ckpt/n-twopass-s42/checkpoint-22667`                                              | `dcf0e890…ac76`            |
| N-dist         | `/gpfs/scrubbed/jiawei/svlm-twopass-bench/returned/seed/2026-10-24-route-selfdistill/n-dist-s42/checkpoint-22667`                  | `c0367b7a…4d5c`            |
| X-dist         | `/gpfs/scrubbed/jiawei/svlm-twopass-bench/xdist-tillicum/checkpoint-22667`                                                         | `bfae4cf9…3f48`            |
| S-own two-pass | `/gpfs/scrubbed/jiawei/svlm-twopass-bench/returned/seed/2026-10-31-selfdistill-own-teacher/n-selfdistill-own-s42/checkpoint-22667` | `b07b2d16…b688`            |

These are the files and hashes the SMA-65 readout scored (`experiments/2026-11-10-sma65-tillicum-readout/results/<arm>/checkpoint-*.txt`); `run.sh` checks the full sha256 before every job.
P was already on scratch, so nothing was fetched.

### Conditions on P

Every condition changes P's second pass only and is scored with the committed COCO-1000 and ReCap-256 scorers (`devtools/paper_heldout_score.py`, `devtools/read_shock_score.py`).

- C1's splits (`devtools/two_pass_split.py`, boundary after layer 14): full, A, A sink-cut, B0, B0.5, B1, C, cut-all, exactly as C1 defines them; B0.5 and B1 use maps fitted on P (`devtools/two_pass_split_fit.py`, C1's ImageNet-100 split, `results/maps-c1.json`).
- The dose-response (new, `--extra-passes d<k>[-ridge]` in `devtools/extra_passes.py`, default off): the splice reads pass 1's image rows at depth k (layer k's output through the final norm) instead of its final rows, raw or through an affine ridge map into pass 1's final-row space fitted by `devtools/extra_passes_fit.py` on the same ImageNet-100 split (`results/maps-depth.json`).
    This is the thesis-evidence report's procedure, moved from its scratch scripts into the committed scorers; `d28` is the committed path and the unit tests check that (`tests/test_extra_passes.py`).
- The image-message DLA (`devtools/caption_image_message_dla.py`) under full, A, B1 and B0, summarized with the committed N-dist, X-dist and S-own runs on the same bootstrap draws (`results/dla/summary.md`).

Metrics and statistics are C1's (`analyze.py`): COCO-1000 content-token NLL (primary), caption NLL and image dependence (shuffled minus correct content NLL), ReCap-256 NLL and dependence; G is N-dist minus X-dist from the committed rows (`experiments/2026-11-10-sma65-tillicum-readout/results/{n-dist-s42,x-dist-s42}/coco1000.json.gz`, SMA-64's `experiments/2026-11-06-twopass-benchmarks/results/{n-dist-s42,x-dist-s42}/recap256.jsonl`); 10,000 paired image bootstrap draws with C1's seed, shared with S-own's committed C1 rows so P-minus-S-own contrasts are paired too.

### The word-level measure

`devtools/image_word_level.py` (new, eval only) asks, per layer, how well the mean image row of an ImageNet-100 image predicts the language model's representation of its class name.
Images are C1's map-fit split: 2,400 training images to fit, 600 to choose the ridge penalty, and the 1,000 validation images for every reported number.
Per backbone call it records the mean over image rows (sequence position 0, the sink, left out) of the call's input (layer 0) and of every layer's output, which gives the streams N-dist, P pass 1 (the encoder), P pass 2 (the reading pass; its layer 0 is the committed splice), S-own's two passes, and X-dist (its layer 0 is the tower's connector output).
The word targets are the class name's input embedding ("emb") and its text residual at the same layer in a text-only `A photo of a <name>` on the model's reading path ("text"), both averaged over the name's tokens.
Every readout z-scores the features per dimension with the fit images' moments first.

- **seen**: an affine ridge map to the target of the image's class, fitted on all 100 classes; top-1 retrieval among the 100 targets after centring. This is the brief's measure, but because the target is constant within a class it is a linear class probe.
- **unseen**: the same map fitted on 80 classes and read on the held-out 20 (5 folds), retrieval among the 20 held-out names (chance 0.05). Only a map that carries image rows into word geometry transfers.
- **nomap**: no map; image rows and text targets z-scored with the same fit-image moments and compared by cosine (chance 0.01), for the text target only meaningful because both share the residual space.

Following firstmate's addition, every number is reported against two baselines.
Shuffled names: the same pipeline with the target table permuted across classes (5 permutations without fixed points); "excess" is real minus shuffled top-1.
Random network: N-dist's word targets with image rows from N-dist's architecture with every weight drawn afresh (`--random-init 0`).
A layer is called word level here only when the 95% interval of its excess over shuffled names lies above the random network's peak excess for the same readout.
The thresholds the brief asks for (the layer reaching 90% of the stream's own peak, and of X-dist's layer-0 level) are computed on the excess, with 2,000 image bootstrap draws.

## Run

Environment: cluster `tillicum` ([`docs/clusters/tillicum.md`](../../docs/clusters/tillicum.md)), the shared `small-vlm-t214` venv, one H200 MIG 1g.18gb slice per job, from frozen copies of the branch (`git archive` of `e966d29b` for every scoring job; `d15b59ce`, which only added the word-level baselines, for the random-network collection and the word-level summary).

```bash
C=/gpfs/scrubbed/jiawei/svlm-p-mechanism/code-e966d29b   # git archive + .venv link
R=experiments/2026-11-11-p-mechanism/run.sh
REPO=$C devtools/submit.sh eval --time=01:00:00 $R fit                                   # 447983
REPO=$C devtools/submit.sh eval --time=01:00:00 $R coco full a a-sink-cut b0 c cut-all   # 447984
REPO=$C devtools/submit.sh eval --time=00:45:00 $R coco d7 d14 d20 d24                   # 447985
REPO=$C devtools/submit.sh eval --time=01:15:00 $R recap full a a-sink-cut b0 c cut-all  # 447986
REPO=$C devtools/submit.sh eval --time=00:45:00 $R dla full a b0                         # 447987
REPO=$C devtools/submit.sh eval --time=01:30:00 $R words n-dist x-dist s-own p           # 447988
REPO=$C devtools/submit.sh eval --dependency=afterok:447983 $R coco b0.5 b1 d7-ridge d14-ridge d20-ridge d24-ridge   # 447989
REPO=$C devtools/submit.sh eval --dependency=afterok:447983 $R recap b0.5 b1 d7-ridge d14-ridge d20-ridge d24-ridge  # 447990
REPO=$C devtools/submit.sh eval --dependency=afterok:447983 $R dla b1                    # 447991
REPO=$C2 devtools/submit.sh eval $R words n-dist-random                                  # 448131 (C2 = code-d15b59ce)
# CPU: the DLA summary over N-dist, X-dist, S-own's and P's splits, the word-level summary, then
devtools/caption_image_message_dla.py summarize <run>/dla/summary --run n-dist=... --run p:full=... --pair p:full s-own:full ...
devtools/image_word_level.py analyze <run>/words/summary --run n-dist=... --run p=... --run s-own=... --run x-dist=... --run n-dist-random=... --tower x-dist
experiments/2026-11-11-p-mechanism/collect.sh && uv run --no-sync python experiments/2026-11-11-p-mechanism/analyze.py && uv run --no-sync python experiments/2026-11-11-p-mechanism/readings.py
```

The smoke (447942) fitted every map on 5 images per partition and scored every task on 2-20 items; the unit tests (`tests/test_extra_passes.py`, `tests/test_image_word_level.py`, `tests/test_two_pass_split.py`, `tests/test_caption_image_message_dla.py`, `tests/test_route_selfdistill.py`, 120 passed) and the lint gate ran in 447974.
The full runs took 3.53 MIG slice-hours in all, smoke included (`sacct`; about 0.50 full-H200 hours).

## Expected outputs

- `results/<condition>/coco1000.json.gz` and `recap256.jsonl` (with header) for every condition; raw-depth conditions (`d7` ... `d24`) have COCO only.
- `results/maps-c1.json`, `results/maps-depth.json`: the map fits' R² and ridge choices (the maps themselves stay at `<output_root>/maps/`).
- `results/analysis.json` (`analyze.py`): every COCO and ReCap number below, with intervals.
- `results/dla/summary.{json,md}` and `results/words/word-level.{json,md}`: the DLA and word-level summaries; the per-query DLA arrays and the collected rows (3.3 GB) stay on scratch.
- `results/readings.json` (`readings.py`): per-layer DLA profiles and each stream's word-level layers.

## Results

P reproduces S-own's C1 pattern on the image-specific measures and in the B1 reading, the dose-response on P is monotone in depth, and the reading pass's rows are at the tower's word level from layer 0, where text starts to read them.
On COCO content NLL alone, early reading carries less of P's gain than of S-own's, because blocking it turns P into a better image-independent prior; that part of the pattern does not carry over.

### Anchors

P's full condition reproduces its committed two-pass rows exactly: the largest per-image difference is 0.0 on COCO-1000 and on ReCap-256 (`results/analysis.json`, `anchor`), and the DLA run's per-caption content NLL matches them within 1.4e-5 nats (`results/dla/summary.json`, `checks`).

### C1 on P, next to S-own

Shares of G with 95% intervals (`results/analysis.json`, `coco.metrics`, `recap.metrics`); S-own's values are C1's committed rows on the same draws.
G is 0.340 nats on content NLL, 0.408 on image dependence and 0.030 on ReCap NLL.

| Condition  | P content NLL | P share of G             | S-own share | P image dependence (share) | S-own dependence share | P ReCap NLL | S-own ReCap NLL |
| ---------- | ------------- | ------------------------ | ----------- | -------------------------- | ---------------------- | ----------- | --------------- |
| N-dist     | 4.6743        | 0                        | 0           | 0.8175 (0)                 | 0                      | 1.3944      | 1.3944          |
| X-dist     | 4.3339        | 1                        | 1           | 1.2258 (1)                 | 1                      | 1.3642      | 1.3642          |
| full       | 4.3527        | +0.945 [+0.913, +0.978]  | +0.740      | 1.1942 (+0.922)            | +0.788                 | 1.3638      | 1.3768          |
| A          | 4.4713        | +0.596 [+0.518, +0.678]  | +0.155      | 0.5846 (−0.570)            | −0.444                 | 1.4766      | 1.4506          |
| A sink-cut | 4.4874        | +0.549 [+0.469, +0.632]  | +0.140      | 0.5943 (−0.546)            | −0.468                 | 1.4667      | 1.4389          |
| B0         | 5.2680        | −1.744 [−2.006, −1.512]  | −0.908      | 0.0237 (−1.944)            | −1.656                 | 1.6561      | 1.5954          |
| B0.5       | 4.6246        | +0.146 [+0.032, +0.256]  | +0.293      | 0.2799 (−1.316)            | −0.915                 | 1.5901      | 1.5197          |
| B1         | 4.5011        | +0.509 [+0.430, +0.592]  | +0.097      | 0.5239 (−0.719)            | −0.579                 | 1.5014      | 1.4624          |
| C          | 7.7746        | −9.107 [−10.037, −8.305] | −3.788      | 0.0091 (−1.979)            | −1.930                 | 3.2020      | 1.8021          |
| cut-all    | 4.9448        | −0.795 [−0.950, −0.658]  | −1.055      | 0.0203 (−1.952)            | −1.973                 | 1.6139      | 1.5873          |

Contrasts in share of G lost, P against S-own (`results/analysis.json`, `coco.c1`, `coco.c1_p_minus_own`, `recap.c1`):

| Contrast                 | P content            | S-own content | P − S-own content       | P dependence         | S-own dependence | P ReCap NLL (G lost) | S-own ReCap NLL |
| ------------------------ | -------------------- | ------------- | ----------------------- | -------------------- | ---------------- | -------------------- | --------------- |
| early reading (full − A) | 0.348 [0.265, 0.427] | 0.585         | −0.237 [−0.306, −0.174] | 1.493 [1.397, 1.600] | 1.231            | 3.74 [3.48, 4.05]    | 2.45            |
| B1 − A                   | 0.088 [0.071, 0.105] | 0.058         | +0.029 [+0.014, +0.045] | 0.149 [0.130, 0.169] | 0.136            | 0.82 [0.75, 0.90]    | 0.39            |
| B0.5 − A                 | 0.450 [0.363, 0.546] | −0.138        | +0.589 [+0.521, +0.664] | 0.746 [0.676, 0.827] | 0.472            | 3.76 [3.48, 4.08]    | 2.29            |
| B0 − A                   | 2.340 [2.109, 2.606] | 1.063         | +1.277 [+1.149, +1.425] | 1.373 [1.249, 1.518] | 1.213            | 5.95 [5.51, 6.46]    | 4.80            |

Share of A's late reading each insertion keeps, (cut-all − X) / (cut-all − A) (`late_reading_kept`):

| Insertion | Map R² (held out, P) | P content             | S-own content | P dependence          | S-own dependence | P ReCap NLL           | S-own ReCap NLL | P ReCap dependence    | S-own ReCap dependence |
| --------- | -------------------- | --------------------- | ------------- | --------------------- | ---------------- | --------------------- | --------------- | --------------------- | ---------------------- |
| B0        | −3.195               | −0.682                | +0.121        | +0.006                | +0.207           | −0.307                | −0.059          | +0.011                | +0.079                 |
| B0.5      | −0.381               | +0.676                | +1.114        | +0.460                | +0.692           | +0.173                | +0.494          | +0.219                | +0.501                 |
| B1        | 0.794                | +0.937 [0.927, 0.947] | +0.952        | +0.892 [0.881, 0.904] | +0.911           | +0.820 [0.810, 0.829] | +0.913          | +0.851 [0.842, 0.860] | +0.917                 |

### Dose-response on P

The second pass reads pass 1's rows of depth d through the ridge map (`results/analysis.json`, `coco.dose`, `recap.dose`, `vs_full`); held-out map R² from `results/maps-depth.json`.

| Rows the second pass reads  | Map R² (val) | COCO content share of G    | Content NLL vs full           | Image dependence vs full | ReCap NLL vs full       |
| --------------------------- | ------------ | -------------------------- | ----------------------------- | ------------------------ | ----------------------- |
| depth 7, mapped             | 0.267        | −0.224 [−0.365, −0.098]    | +0.398 [+0.361, +0.434]       | −0.871 [−0.919, −0.823]  | +0.170 [+0.152, +0.192] |
| depth 14, mapped            | 0.489        | +0.614 [+0.554, +0.673]    | +0.113 [+0.093, +0.133]       | −0.524 [−0.554, −0.494]  | +0.063 [+0.060, +0.066] |
| depth 20, mapped            | 0.674        | +0.980 [+0.934, +1.030]    | −0.012 [−0.026, +0.001]       | −0.279 [−0.300, −0.259]  | +0.032 [+0.030, +0.034] |
| depth 24, mapped            | 0.816        | +1.142 [+1.100, +1.188]    | −0.067 [−0.076, −0.058]       | −0.087 [−0.099, −0.074]  | +0.016 [+0.014, +0.018] |
| depth 28 (full, committed)  | -            | +0.945 [+0.913, +0.978]    | 0                             | 0                        | 0                       |
| depth 7 / 14 / 20 / 24, raw | -            | −11.7 / −9.7 / −6.7 / −6.4 | +4.30 / +3.62 / +2.60 / +2.50 | -                        | -                       |

Every step from d to the next depth gains share of G with an interval above zero on every metric up to depth 24 (`dose.*.steps`, for example content 7→14 +0.84 [0.73, 0.96], 14→20 +0.37 [0.33, 0.41], 20→24 +0.16 [0.14, 0.19]); from depth 24 to the full path, content NLL loses 0.20 [0.17, 0.23] of G while image dependence and ReCap NLL gain (+0.21 [0.18, 0.25] and +0.53 [0.46, 0.60] of G).
Unmapped rows break the reading pass at every depth, as they did on S.

### Image-message DLA

COCO-1000 content tokens, nats per token, 10,000 image draws (`results/dla/summary.md`); "image-specific" is correct minus shuffled image, "per unit" divides by the message's size.

| Run        | Image-specific DLA, all layers | Per unit, image-specific | Message size (‖m‖ / ‖x‖) | Image-specific DLA, layers 1-14 | Attention mass on image keys, L1-14 / L15-28 |
| ---------- | ------------------------------ | ------------------------ | ------------------------ | ------------------------------- | -------------------------------------------- |
| N-dist     | +0.382 [+0.360, +0.404]        | +1.62 [+1.54, +1.71]     | 0.236                    | +0.007                          | 0.066 / 0.058                                |
| X-dist     | +1.267 [+1.219, +1.315]        | +2.75 [+2.66, +2.84]     | 0.460                    | +0.037                          | 0.191 / 0.153                                |
| S-own full | +0.866 [+0.829, +0.903]        | +2.80 [+2.70, +2.90]     | 0.309                    | +0.028                          | 0.119 / 0.096                                |
| P full     | +1.217 [+1.170, +1.265]        | +2.73 [+2.64, +2.81]     | 0.447                    | +0.034                          | 0.154 / 0.145                                |
| P A        | +0.698 [+0.668, +0.729]        | +2.49 [+2.40, +2.59]     | 0.280                    | 0                               | -                                            |
| P B1       | +0.634 [+0.606, +0.664]        | +2.32 [+2.23, +2.42]     | 0.273                    | 0                               | -                                            |
| P B0       | +0.028 [+0.017, +0.038]        | +0.18 [+0.11, +0.24]     | 0.158                    | 0                               | -                                            |

P full − S-own full: image-specific DLA +0.351 [+0.335, +0.369], per unit −0.07 [−0.11, −0.04]; P full − X-dist: −0.050 [−0.061, −0.039], per unit −0.03 [−0.05, −0.00] (`differences`).
In every model the direct image-specific DLA is written late (DLA-weighted centre layer 23.0-25.4, 2-3% of it in layers 1-14; `results/readings.json`, `reading`), so the early reading C1 credits works through the text's later computation rather than through direct writes, as the image-message DLA found on S-own.
The attention mass is the joint-softmax mass on image keys other than the sink, averaged over layers and caption queries (per-layer `mass_img` in `results/dla/summary.json`).

### Word level

Top-1 on the 1,000 validation images, real names / mean of 5 shuffled-name tables (`results/words/word-level.md`, per-layer tables; `results/readings.json`, `word_level`).
The random network's peak excess, the bar for "word level", is 0.031 (emb, unseen), 0.052 (text, unseen) and 0.008 (text, nomap).

| Stream (unseen map, text target) | Layer 0       | Layer 4     | Layer 7     | Layer 14    | Layer 20    | Layer 28    | First layer above the random bar | Excess at 90% of X-dist's layer-0 level, layer |
| -------------------------------- | ------------- | ----------- | ----------- | ----------- | ----------- | ----------- | -------------------------------- | ---------------------------------------------- |
| X-dist (layer 0 = tower output)  | 0.218 / 0.049 | 0.27 / 0.06 | 0.44 / 0.05 | 0.38 / 0.05 | 0.30 / 0.05 | 0.36 / 0.06 | 0                                | 0 [0, 0]                                       |
| P pass 2 (layer 0 = splice)      | 0.208 / 0.049 | 0.26 / 0.05 | 0.45 / 0.05 | 0.35 / 0.04 | 0.28 / 0.05 | 0.33 / 0.05 | 0                                | 0 [0, 2]                                       |
| S-own pass 2                     | 0.176 / 0.051 | 0.24 / 0.05 | 0.41 / 0.05 | 0.34 / 0.05 | 0.28 / 0.05 | 0.31 / 0.05 | 0                                | 1 [1, 4]                                       |
| P pass 1 (encoder)               | 0.057 / 0.053 | 0.12 / 0.05 | 0.17 / 0.04 | 0.25 / 0.05 | 0.28 / 0.04 | 0.34 / 0.05 | 5                                | 9 [6, 13]                                      |
| S-own pass 1                     | 0.058 / 0.052 | 0.12 / 0.05 | 0.18 / 0.04 | 0.28 / 0.05 | 0.29 / 0.04 | 0.32 / 0.05 | 4                                | 8 [6, 10]                                      |
| N-dist                           | 0.057 / 0.052 | 0.13 / 0.05 | 0.19 / 0.04 | 0.28 / 0.05 | 0.27 / 0.05 | 0.27 / 0.06 | 4                                | 8 [6, 9]                                       |
| random N-dist                    | 0.057 / 0.050 | 0.08 / 0.05 | 0.09 / 0.04 | 0.08 / 0.05 | 0.08 / 0.05 | 0.08 / 0.05 | never                            | never                                          |

| Stream (no map, text target) | Layer 0       | Layer 7     | Layer 14    | Layer 20    | Layer 24    | Layer 28    | First layer above the random bar | Excess at 90% of X-dist's layer-0 level, layer |
| ---------------------------- | ------------- | ----------- | ----------- | ----------- | ----------- | ----------- | -------------------------------- | ---------------------------------------------- |
| X-dist                       | 0.088 / 0.010 | 0.28 / 0.01 | 0.22 / 0.01 | 0.23 / 0.01 | 0.29 / 0.01 | 0.31 / 0.01 | 0                                | 0 [0, 0]                                       |
| P pass 2                     | 0.074 / 0.012 | 0.27 / 0.01 | 0.20 / 0.01 | 0.18 / 0.01 | 0.29 / 0.01 | 0.30 / 0.01 | 0                                | 1 [0, 1]                                       |
| S-own pass 2                 | 0.097 / 0.013 | 0.23 / 0.01 | 0.18 / 0.01 | 0.17 / 0.01 | 0.23 / 0.01 | 0.25 / 0.01 | 0                                | 0 [0, 1]                                       |
| P pass 1                     | 0.005 / 0.009 | 0.01 / 0.01 | 0.01 / 0.01 | 0.01 / 0.01 | 0.06 / 0.01 | 0.11 / 0.01 | 21                               | 26 [25, 28]                                    |
| N-dist                       | 0.003 / 0.010 | 0.01 / 0.01 | 0.04 / 0.01 | 0.09 / 0.01 | 0.10 / 0.01 | 0.03 / 0.01 | 11                               | 18 [18, 21]                                    |
| random N-dist                | 0.012 / 0.008 | 0.00 / 0.01 | 0.01 / 0.01 | 0.01 / 0.01 | 0.01 / 0.01 | 0.00 / 0.01 | never                            | never                                          |

The seen-class map, the brief's original measure, scores shuffled names about as well as real ones in every stream (excess at most 0.03-0.06 at any layer, against top-1 up to 0.86; `word-level.md`, `emb/seen` and `text/seen`), so it measures class decodability, which the thesis-evidence report already has, and cannot show word level; the tables above use the class-held-out map and no map.

### Readings

1. **P reproduces S-own's C1 pattern on the image-specific measures, and the B1 reading, but not on content NLL alone.**
    Blocking text-to-image attention in layers 1-14 costs P 1.49 [1.40, 1.60] of G in COCO image dependence (S-own 1.23) and 3.7 G of ReCap NLL (S-own 2.4), so early reading carries most of P's image use, more than S-own's.
    On COCO content NLL the same block costs P only 0.35 [0.27, 0.43] of G, 0.24 [0.17, 0.31] less than S-own: A's content NLL with a shuffled image is 5.056 against the full path's 5.547 (correct plus dependence in the table), so the blocked model gains as a generic prior while losing the particular image, the same pattern C1 saw in S-own's B0.5, and its caption NLL even beats the full path's (4.447 against 4.573).
    With early reading blocked, the ridge-mapped insertion keeps 0.94 of A's late reading on content NLL, 0.89 on image dependence and 0.82-0.85 on ReCap (S-own 0.91-0.95), while per-channel standardization keeps 0.17-0.68 and plain insertion none, so the first half's work on P's image rows is again close to a linear re-coding, slightly less so than on S-own (map R² 0.794 against 0.835).
1. **The dose-response on P is monotone in depth.**
    Mapped pass-1 rows of depth 7, 14, 20 and 24 close −0.22, 0.61, 0.98 and 1.14 of G on content NLL, each step with an interval above zero, and image dependence and ReCap NLL rise at every step through the full path.
    P's curve sits well above S's at mid depth (0.61 against S's 0.33 at depth 14, thesis-evidence report section 1), although P's depth-14 map explains less (R² 0.49 against 0.60), so P's second pass extracts more from half-encoded rows.
    Depth 24 beats the full path on content NLL by 0.067 [0.058, 0.076] nats, beyond X-dist, but loses image dependence (−0.087) and ReCap NLL (+0.016), and its shuffled-image content NLL is 0.154 nats lower than the full path's; as on S, depth 24's edge is a held-out-caption gain that is mostly not image-specific.
1. **The rows the reading pass reads are at the tower's word level from layer 0; N-dist's rows get there mid-stack.**
    Under the class-held-out map, P's spliced rows retrieve held-out class names at 0.208 at layer 0 against the tower output's 0.218 (shuffled 0.05), and both peak at layer 7 (0.45 and 0.44); S-own's are a little lower (0.18, peak 0.41).
    N-dist's rows clear the random-network bar from layer 4, reach 90% of the tower's level at layer 8 [6, 9] and peak at 0.29 (layer 26); in the text's own coordinates, with no map, they become retrievable only from layer 11, reach the tower's level at layer 18 [18, 21] and fall back by layer 28.
    P's encoder pass follows N-dist's schedule (tower level at layer 9 [6, 13] mapped, layer 26 unmapped) and ends higher than N-dist (0.34 against 0.27 at layer 28), and the splice delivers that encoding to the reading pass's layer 0.
    So in N-dist text meets rows that reach word level in its own coordinates around layers 18-21, which is where it reads them (17% of its COCO image use in layers 1-14, thesis-evidence report section 2); in P, text meets word-level rows at layer 1 and its image use depends on reading them there (reading 1 above).
1. **What P adds over S-own is a larger message, not a more usable one.**
    P's image-specific DLA (1.22) is 0.35 above S-own's and within 0.05 of X-dist's, with the same per-unit usefulness as both (2.73 against 2.80 and 2.75), from a larger message (0.447 against 0.309, X-dist 0.460) and more attention on image keys in layers 1-14 (0.154 against 0.119, X-dist 0.191).

For the working hypothesis this is supporting evidence, stated descriptively: on P, the reading pass receives image tokens already at the separate tower's word level, its image use depends on reading them from the first layers, and the first layers' own processing of those tokens is close to a linear re-coding; the native single pass reads its tokens where they reach word level, mid-stack.

### What it does not show, and follow-ups

- Every condition is an inference-time ablation of a model trained on the full path; none shows what a model trained to read only late, or to read mid-depth rows, would reach. The causal form of claim (1), that the language model can use the image only once it is word level, needs a trained arm (for example P whose second pass reads depth-14 rows through a learned map), which is an experiment for the normal Linear proposal.
- "Word level" here is retrieval of ImageNet-100 class names (one noun per image) from a mean-pooled image row; it says nothing about attributes, relations or the per-row structure text actually reads, and the unseen-map numbers are small in absolute terms (0.2-0.45 among 20 names).
- The tower reference is X-dist's layer-0 rows, the connector output; its own encoder layers were not measured.
- The paper should lead with image dependence and ReCap when quoting C1 on P, since content NLL alone understates early reading there.
- One seed per checkpoint; intervals cover images, not training runs.

## Log

- 2026-11-11: firstmate brief (svlm-p-mechanism); `d<k>` depth condition added to `devtools/extra_passes.py` and `devtools/image_word_level.py` written, both default off; smoke 447942 anchored P's full path exactly; tests and lint 447974; full runs 447983-447991 at `e966d29b`.
- 2026-11-11: firstmate inbox 001 asked for z-scored features before any cosine or ridge, a shuffled-class-name baseline with several permutations, a random-init baseline if cheap, and appendix framing; the no-map readout now z-scores both sides, every readout reports 5 shuffled-name tables, and the random-weight N-dist (448131) was added at `d15b59ce`; the scoring jobs were unaffected.
