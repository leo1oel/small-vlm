---
id: 2026-11-09-paper-smallchecks
title: Paper small checks, period-free SugarCrepe and POPE, CAPEval fact counts, Stage-1 and caption-pool provenance
# proposed -> approved -> running -> results -> done, or abandoned (docs/experiment-workflow.md)
status: results
owner: firstmate (svlm-paper-smallchecks)
# The agent that launches it once approved. The runner:<name> label on the Linear issue wins over this field; empty means tillicum, the captain's own agent (docs/experiment-workflow.md#runners).
runner: tillicum
question: Do the paper's SugarCrepe and POPE contrasts against X-dist survive scoring without the closing period, what are the CAPEval fact counts of the campaign arms, which Stage-1 checkpoint is Table 1(a)'s first row, and where do the caption pool's images come from?
pr: https://github.com/leo1oel/small-vlm/pull/105
# Linear issue (e.g. SMA-12) where the captain discusses and approves; `new --from-linear`, `new --create-linear` or `link` fills it.
linear:
branch: fm/svlm-paper-smallchecks
# Full SHA the jobs run, recorded at approval. Later commits may only touch experiments/.
commit: 51545a2a6f1ab87ddc7e930bb611a4676b5cca8d
config: none (evaluation only; existing final checkpoints of SMA-58, SMA-59, SMA-60 and the SMA-64 X-dist copy)
launcher: devtools/likelihood_suite.py --tasks pope,sugarcrepe --period-free per arm, then experiments/2026-11-09-paper-smallchecks/readout.py; experiments/2026-11-09-paper-smallchecks/fact_counts.py
# The cluster profile the jobs run on (docs/clusters/<name>.md); required once launched.
cluster: tillicum
# Absolute path on the runner's cluster, normally $VLM_RUNS_ROOT/<id>.
output_root: /gpfs/scrubbed/jiawei/svlm-paper-smallchecks
gpu_budget: no training; five likelihood-suite runs on H200 MIG 1g.18gb slices, 2.2 slice-hours measured (about 0.3 full-H200 hours), plus the unit tests on one slice and CPU readouts
# The Slurm jobs (or, off Slurm, launch ids) whose completion finishes the run; move superseded jobs to the Log.
jobs:
  - {id: 440458, arm: tests, kind: smoke}
  - {id: 440464, arm: n-dist-s42, kind: eval}
  - {id: 440465, arm: x-dist-s42, kind: eval}
  - {id: 440466, arm: n-selfdistill-s42-twopass, kind: eval}
  - {id: 440467, arm: n-selfdistill-own-s42-twopass, kind: eval}
  - {id: 440468, arm: n-reader-sep-s42, kind: eval}
  - {id: 440845, arm: readout, kind: eval}
  - {id: 440862, arm: fact-counts, kind: eval}
result: "Without the closing period, two-pass minus X-dist on pooled SugarCrepe moves from matches (-0.002) to unresolved (-0.005 [-0.011, +0.000]) but still matches on the 6,105 pairs whose captions both end in a period; every POPE advantage over X-dist shrinks or vanishes, and N-dist's POPE parity becomes a deficit of 0.019-0.029 AUROC."
# The TL;DR `sync` keeps at the top of the Linear issue, in plain words a researcher reads in 15 seconds: numbers with their interval, no job ids or internal arm names (docs/experiment-workflow.md#the-tldr).
tldr:
  question: Does the closing period change the paper's SugarCrepe and POPE comparisons with the separate-tower model, and are the CAPEval fact counts, the Stage-1 row of Table 1(a) and the caption pool's provenance what the paper says?
  answer: "Partly. Without the period, the two-pass path trails the tower on SugarCrepe by 0.005 [-0.011, +0.000] (pooled, unresolved at the 0.01 margin) and matches it on the pairs where both captions end in a period; on POPE the tower gains most from dropping the period, so the native models' POPE parity or advantage shrinks or turns into a deficit. Table 1(a)'s first row is the campaign Stage-1 checkpoint itself; the caption pool's records look like DataComp, and no file supports MetaCLIP."
  meaning: "The paper can keep 'close to the tower on SugarCrepe' with the period-free number beside it, but should not claim a POPE advantage over the tower without saying it depends on the closing period, and should not name MetaCLIP as the image source until the dataset builder confirms it."
  needs_decision:
  progress: "all jobs done"
  eta:
  setup:
    Checkpoints: final checkpoints (22,667 steps, seed 42) of the native baseline, the separate-tower baseline, both self-distilled native models on their two-pass path, and the separate-softmax reader; no training
    Scoring: SugarCrepe pairs and POPE statements by caption likelihood, with and without the closing period's token, in the same run
    Statistics: paired bootstrap against the tower (10,000 draws over SugarCrepe pairs, 2,000 image-cluster draws for POPE), margin 0.01
    Fact counts: recounted from the committed CAPEval judge verdicts, no new judge calls
    Compute: Tillicum, H200 MIG slices, 2.2 slice-hours
return_checkpoints: {steps: [], optimizer: false}
wandb:
  runs: {}
  report:
---

# Paper small checks: period-free SugarCrepe and POPE, CAPEval fact counts, Stage-1 and caption-pool provenance

Items 4-6 of the paper plan's remaining work (`/gpfs/projects/krishna/jiaweigu/firstmate/data/svlm-paper-plan/report.md` §4).
This is a firstmate task opened as a direct PR, with no Linear issue: it trains nothing, and its only GPU use is re-scoring existing checkpoints on MIG slices.
Item 4 is the only one with a code change, the `--period-free` option of `devtools/likelihood_suite.py`.

## Question and hypothesis

1. **Item 4, the closing period.**
    The paper (§6) says the two-pass path "matches the tower on compositional matching" (SMA-64: SugarCrepe two-pass minus X-dist -0.002 [-0.007, +0.004]).
    SugarCrepe is unbalanced in its punctuation: of the 7,511 pairs, 6,105 have both captions ending in a period, 1,384 have only the negative ending in one and 22 have neither (`/gpfs/scrubbed/jiawei/benchmarks/sugarcrepe/manifest.json`).
    So on 18% of the pairs the period's log-prob counts against the negative caption only, and a model that prices the period differently gets a different score for reasons unrelated to composition.
    PR #103 found the same effect on ImageNet-100, where the period penalized the true class by 0.30-1.49 nats.
    Expected: the pooled contrast moves by a few thousandths, and the verdict may change because the CI sits near the margin.
1. **Item 5, fact counts.**
    App. G quotes fact counts (2,559 correct and 3,116 incorrect for the tower, 1,936 and 3,166 for the native reader) that predate the campaign arms; recount them from the committed judge verdicts.
1. **Item 6, provenance.**
    Which Stage-1 checkpoint Table 1(a)'s first row (69.52 / 27.81 / 43.22 / 34.48) was measured on, and whether the caption pool's images come from MetaCLIP, as App. G and the Ethics statement say.

## Design

### Item 4: the harness option

`likelihood_suite.py --period-free` (commit `51545a2a`) also scores POPE and SugarCrepe without the sentence end.
Every score of a text that ends in a period drops its last scored token, which carries the period.
This is on its own in most texts and merged into one token with what precedes it (`..`, `".`, or a space and the period) in 28 of the 13,594 period-ending SugarCrepe texts, where the merged token is dropped whole.
It mirrors PR #103's ImageNet-100 option.
The scorer's `score()` already returned the last token's log-prob, and `score_text()` now returns it too.
POPE rows gain `logp_image_no_period`, `llr_no_period` and `llr_text_no_period`, and SugarCrepe rows gain `logp_{positive,negative}_no_period` and `correct{,_debiased,_text_debiased}_no_period`; the summaries gain the matching `*_no_period` metrics.
`eval_stats.py compare` pairs the new fields when both dirs have them.
The option is off by default, and then rows and summaries are unchanged; `tests/test_eval_tier_a_workers.py::test_period_free_pope_and_sugarcrepe_score_the_texts_without_their_period` checks both the off path's exact fields and that each no-period value equals the score of the text with its period removed.

### Item 4: arms

| Arm                                     | Checkpoint (`checkpoint-22667/model.safetensors`, sha256)                                                                  | Path     | Committed rows the anchor compares against                                        |
| --------------------------------------- | -------------------------------------------------------------------------------------------------------------------------- | -------- | --------------------------------------------------------------------------------- |
| `n-dist-s42` (N-dist)                   | SMA-58 `n-dist`, `c0367b7a0ba3b1aa3da02e2ad860a3f4db29045b28a26cc3af011ed368c84d5c`                                        | single   | `experiments/2026-11-06-twopass-benchmarks/results/n-dist-s42`                    |
| `n-selfdistill-s42-twopass` (S)         | SMA-58 `n-selfdistill`, `8725ac7878e1ab8d1d64303d9c0ae2469bff0d56c816962e347764d45b25a640`                                 | two_pass | `experiments/2026-11-06-twopass-benchmarks/results/n-selfdistill-s42-twopass`     |
| `n-selfdistill-own-s42-twopass` (S-own) | SMA-59 `n-selfdistill-own`, `b07b2d169638e7ed4c5c2b6d49471c4d9594bdb096dab9bc729a4e7ed687b688`                             | two_pass | `experiments/2026-11-06-twopass-benchmarks/results/n-selfdistill-own-s42-twopass` |
| `n-reader-sep-s42` (R-SEP)              | SMA-60 `n-reader-sep`, `9d9644eb136475cf9e328bb52fc75831b40abb073e26dc97d8fc9898cce7e958`                                  | single   | `experiments/2026-11-03-reader-variants/results/n-reader-sep-s42` (merlin, H100)  |
| `x-dist-s42` (X-dist)                   | SMA-58 `x-dist` through SMA-64's `xdist-tillicum` copy, `bfae4cf9de5574ffa69bdbaaf266e31d7c0fe5e911db009e37cf0318851f3f48` | single   | `experiments/2026-11-06-twopass-benchmarks/results/x-dist-s42`                    |

Each job checked the sha256 before scoring and recorded it in `results/<arm>/checkpoint.txt`.
P and P+SEP are out of scope until the SMA-65 and SMA-66 checkpoints return.

### Item 4: readout

`readout.py` reports each arm's pooled SugarCrepe accuracy and the three POPE AUROCs (gray-referenced `llr`, image only `logp_image`, text-referenced `llr_text`; all splits pooled), with and without the period.
It also reports each arm minus X-dist, paired, classified by SMA-64's rule with margin 0.01: better or worse when the CI excludes zero and |d| >= 0.01, matches when the unfavourable CI end is >= -0.01, otherwise unresolved.
Beside these it gives SugarCrepe accuracy by period pattern, each arm minus X-dist on the 6,105 pairs whose captions both end in a period (where dropping the period cannot by itself favour either caption), and an anchor of the with-period rows against the committed rows.

## Run

```bash
# from a checkout at `commit` (frozen with git archive under $R/code/<commit>, .venv -> the small-vlm-t214 venv)
R=/gpfs/scrubbed/jiawei/svlm-paper-smallchecks
# unit tests on one MIG slice (440458)
python -m pytest -p no:cacheprovider tests/test_eval_tier_a_workers.py tests/test_eval_stats.py tests/test_s2_collect.py
# per arm (440464-440468), via devtools/submit.sh eval --time=01:15:00; $R/scripts/score.sh checks the sha256 first
python -u devtools/likelihood_suite.py --checkpoint $CKPT --output-dir $R/eval/$ARM/likelihood \
  --tasks pope,sugarcrepe --period-free --self-distill-path $PATH_ --workers 1
# CPU readouts (440845, 440862)
PYTHONPATH=$PWD/src:$PWD/devtools python -u experiments/2026-11-09-paper-smallchecks/readout.py $R/eval \
  experiments/2026-11-09-paper-smallchecks/results/period-free
python -u experiments/2026-11-09-paper-smallchecks/fact_counts.py --output <json> <experiment id>/<arm> ...
```

## Expected outputs

- `results/<arm>/likelihood/{pope,sugarcrepe}.json` and `.jsonl.gz`: each arm's summaries and rows, with and without the period (full rows also under `$R/eval/<arm>/likelihood/`).
- `results/<arm>/checkpoint.txt`: the checkpoint path, path mode and verified sha256.
- `results/period-free/readout.{json,md}`: item 4's readout.
- `results/fact-counts.json`: item 5's per-pass and mean counts for 24 arms, with the verdict file each came from.

## Evaluation plan

Item 4 reports, per arm, the scores, the paired difference to X-dist with its bootstrap CI against the 0.01 margin, and whether SugarCrepe's "matches" verdict for two-pass minus X-dist holds without the period.
The anchor must reproduce the committed headlines within SMA-64's 0.001 tolerance on the same cluster.

## Results

### Item 4: the closing period

All numbers below are from `results/period-free/readout.md` (`readout.json` holds the same with every CI), computed from `results/<arm>/likelihood/`.

**Scores** (pooled over subsets or splits; with the period, then without it):

| Arm             | SugarCrepe       | POPE gray-referenced | POPE image only  | POPE text-referenced |
| --------------- | ---------------- | -------------------- | ---------------- | -------------------- |
| N-dist          | 0.7568 -> 0.7211 | 0.6804 -> 0.7032     | 0.6644 -> 0.7030 | 0.7389 -> 0.7418     |
| S, two-pass     | 0.7910 -> 0.7472 | 0.7148 -> 0.7497     | 0.6674 -> 0.7196 | 0.7601 -> 0.7670     |
| S-own, two-pass | 0.7898 -> 0.7473 | 0.6846 -> 0.7307     | 0.6703 -> 0.7220 | 0.7604 -> 0.7681     |
| R-SEP           | 0.7786 -> 0.7363 | 0.6952 -> 0.7237     | 0.6773 -> 0.7140 | 0.7533 -> 0.7609     |
| X-dist          | 0.7924 -> 0.7524 | 0.6737 -> 0.7322     | 0.6650 -> 0.7217 | 0.7341 -> 0.7613     |

SugarCrepe's mean over its seven subsets moves the same way: N-dist 0.7514 -> 0.7200, S 0.7895 -> 0.7491, S-own 0.7890 -> 0.7483, R-SEP 0.7681 -> 0.7291, X-dist 0.7883 -> 0.7526 (`readout.json`, `mean_of_subsets{,_no_period}`).

**Minus X-dist** (paired 95% CI, verdict at margin 0.01; with the period, then without it):

| Arm             | SugarCrepe                                | POPE gray-referenced                      | POPE image only                           | POPE text-referenced                   |
| --------------- | ----------------------------------------- | ----------------------------------------- | ----------------------------------------- | -------------------------------------- |
| N-dist          | -0.0357 [-0.0435, -0.0278] worse          | +0.0067 [-0.0039, +0.0175] matches        | -0.0005 [-0.0080, +0.0066] matches        | +0.0048 [-0.0042, +0.0141] matches     |
|                 | -0.0313 [-0.0387, -0.0238] worse          | **-0.0290 [-0.0385, -0.0193] worse**      | **-0.0187 [-0.0260, -0.0114] worse**      | **-0.0195 [-0.0280, -0.0109] worse**   |
| S, two-pass     | -0.0015 [-0.0069, +0.0040] matches        | +0.0411 [+0.0311, +0.0509] better         | +0.0024 [-0.0025, +0.0069] matches        | +0.0260 [+0.0192, +0.0328] better      |
|                 | **-0.0052 [-0.0105, +0.0003] unresolved** | +0.0175 [+0.0090, +0.0251] better         | -0.0021 [-0.0063, +0.0021] matches        | **+0.0057 [+0.0003, +0.0112] matches** |
| S-own, two-pass | -0.0027 [-0.0083, +0.0028] matches        | +0.0109 [+0.0031, +0.0184] better         | +0.0053 [+0.0005, +0.0099] matches        | +0.0263 [+0.0198, +0.0331] better      |
|                 | **-0.0051 [-0.0103, +0.0004] unresolved** | **-0.0015 [-0.0097, +0.0059] matches**    | +0.0003 [-0.0038, +0.0045] matches        | **+0.0067 [+0.0013, +0.0121] matches** |
| R-SEP           | -0.0138 [-0.0216, -0.0063] worse          | +0.0215 [+0.0101, +0.0332] better         | +0.0124 [+0.0050, +0.0191] better         | +0.0192 [+0.0101, +0.0286] better      |
|                 | -0.0161 [-0.0234, -0.0087] worse          | **-0.0085 [-0.0185, +0.0008] unresolved** | **-0.0076 [-0.0140, -0.0016] unresolved** | **-0.0004 [-0.0086, +0.0079] matches** |

Bold marks a verdict that changes when the period is dropped.

**SugarCrepe by period pattern** (pooled accuracy, with -> without the period; `readout.json`, `period_split`):

| Arm             | Both end in a period (6,105) | Only the negative does (1,384) | Neither (22)     |
| --------------- | ---------------------------- | ------------------------------ | ---------------- |
| N-dist          | 0.7677 -> 0.7794             | 0.7059 -> 0.4610               | 0.9091 -> 0.9091 |
| S, two-pass     | 0.8007 -> 0.8093             | 0.7457 -> 0.4697               | 0.9545 -> 0.9545 |
| S-own, two-pass | 0.8029 -> 0.8110             | 0.7290 -> 0.4632               | 0.9545 -> 0.9545 |
| R-SEP           | 0.7799 -> 0.7877             | 0.7717 -> 0.5072               | 0.8636 -> 0.8636 |
| X-dist          | 0.8087 -> 0.8134             | 0.7175 -> 0.4790               | 1.0000 -> 1.0000 |

**Minus X-dist on the 6,105 pairs whose captions both end in a period** (`readout.json`, `symmetric_minus_x_dist`):

| Arm             | With the period                       | Without it                         |
| --------------- | ------------------------------------- | ---------------------------------- |
| N-dist          | -0.0410 [-0.0496, -0.0324] worse      | -0.0341 [-0.0423, -0.0260] worse   |
| S, two-pass     | -0.0080 [-0.0139, -0.0021] unresolved | -0.0041 [-0.0100, +0.0016] matches |
| S-own, two-pass | -0.0057 [-0.0116, +0.0003] unresolved | -0.0025 [-0.0084, +0.0033] matches |
| R-SEP           | -0.0288 [-0.0375, -0.0203] worse      | -0.0257 [-0.0339, -0.0175] worse   |

**Anchor.**
The with-period scores reproduce SMA-64's committed Tillicum rows from the same checkpoint files.
For N-dist, S and S-own, every SugarCrepe `correct` is identical (7,511 of 7,511), the caption log-probs differ by at most 4.6e-5, and POPE `logp_image` and `llr` by at most 7.6e-6.
POPE `llr_text` differs by up to 0.17 nats on 194-292 rows, all in the text-only reference.
Those rows come from the statement batches of a few images, and both this run and the committed one give the same statement different text-only scores depending on which statements share its batch.
So this is bf16 padding numerics present in both runs, and it moves the headline `auroc_llr_text` by at most 3e-5.
X-dist's rows are less repeatable (5,474-5,710 of 7,511 or 9,000 identical, `correct` identical on 7,499 of 7,511), but its headlines agree within 3e-4 (SugarCrepe 0.7924 vs 0.7927, POPE 0.6737 / 0.6650 / 0.7341 vs 0.6736 / 0.6648 / 0.7340), inside SMA-64's 0.001 tolerance.
R-SEP's committed rows were scored on merlin H100s, and its headlines differ by up to 0.0018 (POPE gray-referenced 0.6952 here vs 0.6970); every contrast above is within Tillicum.

**What this means for the paper.**

1. **SugarCrepe, two-pass vs X-dist.**
    The pooled "matches" does not survive as a verdict: without the period it is -0.005 [-0.011, +0.000] for S and for S-own, unresolved because the CI's lower end passes the -0.01 margin by 0.0003-0.0005.
    The change comes from the 1,384 pairs where only the negative ends in a period.
    There the period carried most of every model's accuracy (0.71-0.77 with it, 0.46-0.51 without), and it helped the two-pass path more than X-dist (S 0.7457 vs X-dist 0.7175).
    On the 6,105 pairs where the period sits on both captions, two-pass matches X-dist without the period (S -0.0041 [-0.0100, +0.0016], S-own -0.0025 [-0.0084, +0.0033]).
    A sentence that holds either way: "the two-pass path is within half a point of the tower on SugarCrepe (-0.005 [-0.011, +0.000] without the closing period) and matches it on the pairs whose captions both end in a period".
1. **POPE.**
    Dropping the period raises every arm's POPE AUROC, and X-dist's most (gray-referenced +0.059, against +0.023 for N-dist and +0.035 for S).
    So the period's log-prob works against X-dist's POPE scores, and every POPE advantage over X-dist shrinks.
    S two-pass stays better on the gray-referenced score (+0.018 [+0.009, +0.025]) but only matches on the text-referenced one.
    S-own matches on all three.
    R-SEP's three advantages become one match and two unresolved.
    N-dist's parity with X-dist on POPE becomes a counted deficit of 0.019-0.029 on all three scores.
    The paper's statements that the native or two-pass models beat or tie the tower on POPE need the closing period named as a condition, or the period-free numbers in their place.
1. **SugarCrepe, N-dist and R-SEP.**
    Both still trail X-dist by a counted amount without the period (-0.031 and -0.016), so the conclusions there stand.

### Item 5: CAPEval fact counts

`fact_counts.py` sums, for each arm and each of its three judge passes, the judge's per-image yes / no / not-mentioned checklist items over the images it scored, from the committed `experiments/<experiment>/results/<arm>/judge/pass-<k>/verdicts.jsonl[.gz]`.
It checks each pass against that pass's own `metrics.json` and stops on any difference.
All 66 passes with a `metrics.json` match; SMA-58's six N-dist and X-dist passes have none.
Every arm and pass has all 300 images scored and 14,965 checklist items, the number App. G quotes.
C is (yes + no) / items and P is yes / (yes + no), and the recomputed C and P reproduce the paper plan's Table 2 (for example N-dist 42.9 / 38.5, X-dist 47.2 / 46.2).
Per-pass counts and their source files are in `results/fact-counts.json`; the table gives the mean over the three passes.

| Experiment / arm           |             Yes |              No |     Not mentioned |             C |             P |
| -------------------------- | --------------: | --------------: | ----------------: | ------------: | ------------: |
| E1.1 N-none, seeds 42 / 43 | 1422.7 / 1414.0 | 3875.7 / 3644.0 |   9666.7 / 9907.0 | 35.40 / 33.80 | 26.86 / 27.96 |
| E1.1 N-dist, seeds 42 / 43 | 2503.0 / 2446.0 | 3993.3 / 3903.3 |   8468.7 / 8615.7 | 43.41 / 42.43 | 38.56 / 38.53 |
| E1.1 X-none, seeds 42 / 43 | 1278.3 / 1038.7 | 3614.7 / 3799.0 | 10072.0 / 10127.3 | 32.70 / 32.33 | 26.13 / 21.48 |
| E1.1 X-dist, seeds 42 / 43 | 3220.3 / 3303.0 | 3791.3 / 3804.3 |   7953.3 / 7857.7 | 46.85 / 47.49 | 45.94 / 46.47 |
| E1.1 X-sig, seeds 42 / 43  | 6433.0 / 6369.0 | 2758.3 / 2879.7 |   5773.7 / 5716.3 | 61.42 / 61.80 | 69.99 / 68.86 |
| SMA-58 N-dist              |          2494.3 |          3655.3 |            8815.3 |         41.09 |         40.56 |
| SMA-58 X-dist              |          3189.3 |          3529.0 |            8246.7 |         44.89 |         47.47 |
| SMA-60 R-CE (`n-reader`)   |          2845.0 |          3807.0 |            8313.0 |         44.45 |         42.77 |
| SMA-60 R-GAIN              |          2448.3 |          3750.7 |            8766.0 |         41.42 |         39.50 |
| SMA-60 R-AVR               |          2910.0 |          3762.3 |            8292.7 |         44.59 |         43.64 |
| SMA-60 R-KVC (`kv-copy`)   |          2780.7 |          3637.3 |            8547.0 |         42.89 |         43.33 |
| SMA-60 R-SEP               |          2859.3 |          3595.7 |            8510.0 |         43.13 |         44.30 |
| SMA-60 R-TKV               |          2880.7 |          3726.7 |            8357.7 |         44.15 |         43.60 |
| SMA-64 N-dist              |          2545.7 |          3662.3 |            8757.0 |         41.48 |         41.01 |
| SMA-64 S, single pass      |          2481.0 |          3640.3 |            8843.7 |         40.90 |         40.54 |
| SMA-64 S, two-pass         |          2875.3 |          3762.7 |            8327.0 |         44.36 |         43.32 |
| SMA-64 S-own, single pass  |          2436.7 |          4045.3 |            8483.0 |         43.31 |         37.60 |
| SMA-64 S-own, two-pass     |          2795.7 |          3851.7 |            8317.7 |         44.42 |         42.06 |
| SMA-64 X-dist              |          3190.0 |          3811.7 |            7963.3 |         46.79 |         45.56 |

The experiments are `2026-10-14-p1a-e11-factorial-0p6b` (E1.1), `2026-10-24-route-selfdistill` (SMA-58), `2026-11-03-reader-variants` (SMA-60) and `2026-11-06-twopass-benchmarks` (SMA-64).
For App. G's "Fact counts" paragraph, with Table 2's arms (E1.1, mean of two seeds and three passes):

> Across the 300 images, the checklists hold 14,965 items. The matched external reference (X-dist) describes 3,262 of them correctly and 3,798 incorrectly, compared with 2,475 and 3,948 for the native model (N-dist).

### Item 6: provenance

**Table 1(a)'s first row is the campaign Stage-1 checkpoint.**
The row "Visual attention, language weights" (69.52 / 27.81 / 43.22 / 34.48) equals the evaluation outputs of `/gpfs/scrubbed/jiawei/vision-distill-stage1/campaign-siglip2-naflex-imagenet-10ep-arm-e-attn-copy/eval/`:

- `imagenet-attentive-probe/results.json`: `representations.native_hidden.top1` 0.6952.
- `ade20k-native-probe/results.json`: `miou` 0.27812.
- `coco-karpathy-retrieval-attentive/results.json`: image-to-text R@1 0.43220 and text-to-image R@1 0.34484.

All three record `protocol.checkpoint` `.../checkpoint-12520` and `protocol.weights_sha256` `ba1b52de6da1da86579bd18886d5c2f44a435e4ade37c0f83bde449326446fc0`.
The campaign Stage-2 checkpoints transplant that checkpoint.
For example `/gpfs/scrubbed/jiawei/svlm-twopass-bench/returned/seed/2026-10-24-route-selfdistill/n-dist-s42/checkpoint-22667/config.json` records `vision_distill_transplant_weights_sha256` `ba1b52de...` and `vision_distill_transplant_checkpoint` `.../campaign-siglip2-naflex-imagenet-10ep-arm-e-attn-copy/checkpoint-12520`, as does `n-selfdistill-s42`.
Its `vision_distill_config.json` says arm E, ImageNet-1k, teacher `google/siglip2-so400m-patch16-naflex` at revision `cc24074f`, target `last_hidden_state`, SmoothL1 amplitude loss, 28 source layers.
App. K's 80.29% ImageNet checkpoint (paper line "Its image tokens reach 80.29% ImageNet top-1 accuracy") is a different checkpoint and is not Table 1(a)'s first row.

**The caption pool is `encoder-recap-clean-v1`, and nothing on file says its images are MetaCLIP.**
App. G's pool of 7,046,382 pairs is `/gpfs/scrubbed/jiawei/datasets/encoder-recap-clean-v1`: its `manifests/pipeline-state.json` records `published_sample_count` 7,046,382, from 794 source tars in 705 shards.
Every shard manifest (`manifests/shards/*.manifest.json`) names its samples' source as `yiming/encoder-recap/<n>.tar`.
The sample records carry `uid` (32 hex characters), `url`, `caption` (the alt text), `sha256`, `original_width` and `original_height` together with img2dataset's `key`, `status`, `error_message`, `exif`, `width` and `height`, plus the recaptions (`dense_caption`, `gpt_caption`, `region_caption`, `regions`, `points`).
That uid / url / text / original size / sha256 set is DataComp CommonPool's metadata schema (<https://huggingface.co/datasets/mlfoundations/datacomp_pools/blob/main/README.md>).
No file in this repository's history, its docs, firstmate's reports or the dataset itself mentions MetaCLIP, and the revision report already flagged the claim as unverified.
So the pool is most likely DataComp-derived, and the paper should not name MetaCLIP (App. G, line "drawn from MetaCLIP (Xu et al., 2024)", and the Ethics statement's dataset list) until the dataset's builder confirms the source.

## Log

- 2026-11-09: commit `51545a2a` adds `--period-free`; tests 440458 (30 passed on one MIG slice).
- 2026-11-09: scoring 440464-440468 completed in 21.7, 21.8, 32.1, 31.5 and 24.9 minutes on 1g.18gb slices (2.2 slice-hours).
- 2026-11-09: readout 440823 superseded by 440845, which adds the both-end-in-a-period contrast; the earlier numbers are unchanged.
- 2026-11-09: fact counts recomputed on CPU (440862), no judge calls.
