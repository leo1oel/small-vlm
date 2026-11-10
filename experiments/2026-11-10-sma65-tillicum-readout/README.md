---
id: 2026-11-10-sma65-tillicum-readout
title: Tillicum readout of SMA-65's final checkpoints (P and P+R, two-pass) against N-dist, X-dist, R-SEP and S-own two-pass
# proposed -> approved -> running -> results -> done, or abandoned (docs/experiment-workflow.md)
status: results
owner: firstmate (svlm-sma65-tillicum-score)
# The agent that launches it once approved. The runner:<name> label on the Linear issue wins over this field; empty means tillicum, the captain's own agent (docs/experiment-workflow.md#runners).
runner: tillicum
question: On Tillicum, with the committed scorers at main, how do SMA-65's two final checkpoints (P and P+R, on their two-pass path) compare with N-dist, X-dist, R-SEP and S-own two-pass on every benchmark but CAPEval, and does Tillicum reproduce the seed runner's scores?
pr: https://github.com/leo1oel/small-vlm/pull/110
# Linear issue (e.g. SMA-12) where the captain discusses and approves; `new --from-linear`, `new --create-linear` or `link` fills it.
linear:
branch: fm/svlm-sma65-tillicum-score
# Full SHA the jobs run, recorded at approval. Later commits may only touch experiments/.
commit: 3cf5c8b465b9df26cca874082a962cd364150a86
config: none (evaluation only; SMA-65's returned step-22,667 checkpoints and the committed comparator checkpoints)
launcher: experiments/2026-11-10-sma65-tillicum-readout/score.sh per arm, collect.sh, then readout.py
# The cluster profile the jobs run on (docs/clusters/<name>.md); required once launched.
cluster: tillicum
# Absolute path on the runner's cluster, normally $VLM_RUNS_ROOT/<id>.
output_root: /gpfs/scrubbed/jiawei/svlm-sma65-tillicum-score
gpu_budget: no training; eight scoring jobs on H200 MIG 1g.18gb slices, 5.9 slice-hours measured (about 0.84 full-H200 hours), plus two CPU readout jobs
# The Slurm jobs (or, off Slurm, launch ids) whose completion finishes the run; move superseded jobs to the Log.
jobs:
  - {id: 443515, arm: n-twopass-s42-twopass, kind: eval}
  - {id: 443516, arm: n-twopass-s42-twopass, kind: eval}
  - {id: 443517, arm: n-twopass-sep-s42-twopass, kind: eval}
  - {id: 443518, arm: n-twopass-sep-s42-twopass, kind: eval}
  - {id: 443519, arm: n-dist-s42, kind: eval}
  - {id: 443520, arm: x-dist-s42, kind: eval}
  - {id: 443521, arm: n-selfdistill-own-s42-twopass, kind: eval}
  - {id: 443522, arm: n-reader-sep-s42, kind: eval}
  - {id: 444203, arm: readout, kind: eval}
result: "P closes 94.5% [91.3, 97.7] of the content-token COCO gap G and matches X-dist on SugarCrepe and POPE but trails it on ImageNet-100; P+R is worse than P on COCO-1000 by +0.54 nats and on SugarCrepe by 0.033, so by SMA-65's rule the second-pass reader is dropped, and its 2x2 interaction is sub-additive on every measurement."
# The TL;DR `sync` keeps at the top of the Linear issue, in plain words a researcher reads in 15 seconds: numbers with their interval, no job ids or internal arm names (docs/experiment-workflow.md#the-tldr).
tldr:
  question: How do the two-pass native model trained on its two-pass loss alone, with and without a separate image softmax in its second pass, score against the native baseline, the separate-tower model and the earlier readers, with CAPEval left to the training cluster?
  answer: "The model without the extra reader is close to the tower: it closes 94.5% [91.3, 97.7] of the native-to-tower COCO content-token gap, matches the tower on SugarCrepe and POPE, and trails it on ImageNet-100 zero-shot by 0.025 [0.011, 0.039] (period-free). Adding the reader makes it worse: +0.54 [+0.50, +0.57] nats on COCO-1000, below even the native baseline, and -0.033 [-0.041, -0.026] on SugarCrepe, while ReCap-256 improves slightly. Tillicum reproduces the training cluster's COCO-1000 scores exactly for both models."
  meaning: "Training the two-pass model on its own loss alone is what moves it to the tower on caption likelihood, compositional matching and POPE; the separate image softmax does not carry over from one pass to two and should be dropped from the two-pass line. ImageNet-100 is the benchmark left between the native two-pass model and the tower; CAPEval is pending on the training cluster."
  needs_decision:
  progress: "all jobs done"
  eta:
  setup:
    Checkpoints: SMA-65's P and P+R at step 22,667 (seed 42, returned through Azure, sha256-verified), on their two-pass path; comparators' committed final checkpoints
    Scoring: COCO-1000 caption-token and content-token NLL and shuffled gap, ReCap-256 NLL and shuffled gap, POPE and SugarCrepe by caption likelihood with and without the closing period, ImageNet-100 zero-shot (period-free and committed form); no CAPEval
    Statistics: paired bootstrap on shared draws (10,000 over images or pairs, 2,000 image clusters for POPE), SMA-64/65/66 margins, SMA-66's interaction rule
    Compute: Tillicum, H200 MIG 1g.18gb slices, 5.9 slice-hours
return_checkpoints: {steps: [], optimizer: false}
wandb:
  runs: {}
  report:
---

# Tillicum readout of SMA-65's final checkpoints against N-dist, X-dist, R-SEP and S-own two-pass

SMA-65 (<https://github.com/leo1oel/small-vlm/pull/101>, `experiments/2026-11-07-twopass-reader`) trained P (`n-twopass`) and P+R (`n-twopass-sep`) on the seed runner's cluster, and their evaluation files stay there.
This is a firstmate task opened as a direct PR with no Linear issue: it trains nothing and scores the two returned final checkpoints on Tillicum MIG slices with the committed scorers at main.
SMA-65's own directory and spec are not touched, since the seed runner owns that closeout, and CAPEval is not run here because the seed runner runs the judges.

## Question and hypothesis

SMA-65 asks whether R-SEP's separate image softmax in the second pass of a native two-pass model trained on its two-pass CE alone raises its benchmark scores over the same model without it (P+R − P), and whether P+R matches or beats X-dist.
Its controls are P − S-own two-pass (the objective alone) and P+R − R-SEP and P − N-dist (the second pass per reader).
SMA-66 (`exp/sma-66-2026-11-07-thesis-controls`) adds the 2x2 view (N-dist, R-SEP, P, P+R) and its interaction P+R − P − R-SEP + N-dist.
SMA-65's expectation was that P comes closer to X-dist than S-own's two-pass path and that P+R beats P on ImageNet-100 and CAPEval P.

## Design

### Checkpoints

| Arm (path)                                      | Checkpoint `model.safetensors` sha256                              | Rows used here                                                                                              |
| ----------------------------------------------- | ------------------------------------------------------------------ | ----------------------------------------------------------------------------------------------------------- |
| P, `n-twopass-s42-twopass` (two-pass)           | `dcf0e890384e4f278dfff72c8e6d288477de4736bc2f7aca49710eb272b9ac76` | all from this run, `results/n-twopass-s42-twopass/`                                                         |
| P+R, `n-twopass-sep-s42-twopass` (two-pass)     | `bd54789a871e12c4b2ccd3a29fdd1caa7e545784d97bdff92418e85d87f9b185` | all from this run, `results/n-twopass-sep-s42-twopass/`                                                     |
| N-dist, `n-dist-s42` (single)                   | `c0367b7a0ba3b1aa3da02e2ad860a3f4db29045b28a26cc3af011ed368c84d5c` | COCO-1000 and ImageNet-100 from this run; ReCap-256 from SMA-64; POPE and SugarCrepe from paper-smallchecks |
| X-dist, `x-dist-s42` (single)                   | `bfae4cf9de5574ffa69bdbaaf266e31d7c0fe5e911db009e37cf0318851f3f48` | the same split as N-dist                                                                                    |
| S-own two-pass, `n-selfdistill-own-s42-twopass` | `b07b2d169638e7ed4c5c2b6d49471c4d9594bdb096dab9bc729a4e7ed687b688` | the same split as N-dist                                                                                    |
| R-SEP, `n-reader-sep-s42` (single)              | `9d9644eb136475cf9e328bb52fc75831b40abb073e26dc97d8fc9898cce7e958` | COCO-1000, ReCap-256 and ImageNet-100 from this run; POPE and SugarCrepe from paper-smallchecks             |

The two SMA-65 checkpoints were downloaded from the login node out of Azure container `data`, prefix `yiming/small-vlm/runs/seed/2026-11-07-twopass-reader/<run>/checkpoint-22667/`, the location in the return records `results/<run>/checkpoints.json` on the SMA-65 branch (commit `ca1a6722`).
Those records hash to the `record_sha256` of the passed return validations (`setup/evidence/p-azure-return-complete-20261110/capture-return-validation.json`, `40f32bd1...`, and `setup/evidence/both-azure-returns-complete-20261110/capture-return-validation.json`, `e0d8345e...`), and every one of the 20 files matched its recorded sha256 on arrival.
Each scoring job checked the `model.safetensors` sha256 again before scoring and wrote it to `results/<arm>/checkpoint-<job>.txt`.
The comparator checkpoints are the files paper-smallchecks scored, at the same sha256.

"SMA-64" is `experiments/2026-11-06-twopass-benchmarks/results/<arm>/`, "paper-smallchecks" is `experiments/2026-11-09-paper-smallchecks/results/<arm>/likelihood/`, both on Tillicum.
The committed Tillicum comparator rows lack three things this readout needs, so those were rescored here at the same commit: content-token COCO-1000 rows (SMA-64 predates PR #100), period-free ImageNet-100 rows (predates PR #103), and R-SEP's COCO-1000 and ReCap-256 rows (SMA-60's are merlin's).
The rescored rows reproduce the committed ones (Anchors).

### Scoring

`score.sh` runs the committed scorers on one MIG slice with one worker, at commit `3cf5c8b4` (main `09aebcae` plus `score.sh`):

- `paper_heldout_score.py` for COCO-1000 (`coco1000.json`: caption-token and content-token NLL, shuffled and blank conditions);
- `read_shock_score.py` in fp32 for ReCap-256 (`recap256.jsonl`);
- `likelihood_suite.py --tasks pope,sugarcrepe --period-free` for POPE and SugarCrepe with and without the closing period (PR #105);
- `likelihood_suite.py --tasks imagenet100_zeroshot` for ImageNet-100, whose rows carry the committed and the period-free prediction (PR #103).

P and P+R pass `--self-distill-path two_pass` to all four, the path they were trained and meant to run.

### Readout

`readout.py` reads each arm's per-item rows from the files above and computes, per measurement, one set of bootstrap draws over the items every arm shares (10,000 over COCO images, ReCap images, SugarCrepe pairs or ImageNet images; 2,000 over POPE's 500 image clusters; seed 20261014).
Every arm's statistic is taken on the same draws, so a two-arm contrast is exactly `eval_stats.py compare`'s paired difference (the script checks this on P+R − P for ten measurements before writing: the largest gap is 4e-17), and the four-arm interaction uses the same draws.
Verdicts follow SMA-64's rule (better or worse when the CI excludes zero and |d| is at least the margin, matches when the unfavourable end stays within the margin, otherwise unresolved), and the interaction follows SMA-66's (super-additive or sub-additive when the CI excludes zero and |interaction| is at least the margin, additive when the whole CI lies within the margin, otherwise unresolved).
The margins are SMA-64's, SMA-65's and SMA-66's, which agree: 0.012 nats for the COCO-1000 NLLs and shuffled gaps, 0.003 nats for ReCap-256, 0.01 for POPE AUROC and SugarCrepe, 0.02 for ImageNet-100.
The benchmark set B is SMA-66's without CAPEval: COCO-1000 content-token NLL, ImageNet-100 period-free top-1, SugarCrepe pooled accuracy and POPE AUROC image-only.
The share of G closed is (arm − N-dist) / (X-dist − N-dist), reported where X-dist − N-dist counts, with a CI on the same draws.

## Run

```bash
# login node: the two final checkpoints, sha256-checked against the SMA-65 return records
# (records exported from commit ca1a6722 of exp/sma-65-2026-11-07-twopass-reader; AZURE_SAS_TOKEN
# from vault small-vlm-runners through vlm_load_secrets, never in argv)
REPO=$PWD bash -c 'source devtools/cluster_env.sh && vlm_load_secrets AZURE_SAS_TOKEN &&
  uv run --no-sync python -I experiments/2026-11-10-sma65-tillicum-readout/fetch_final.py $PWD/devtools <records> /gpfs/scrubbed/jiawei/svlm-sma65-tillicum-score/ckpt'
# MIG slices, from a frozen copy of commit 3cf5c8b4 (git archive, .venv -> the small-vlm-t214 venv)
S=experiments/2026-11-10-sma65-tillicum-readout/score.sh
REPO=$C devtools/submit.sh eval --time=02:00:00 $S n-twopass-s42-twopass $P two_pass <sha> coco,recap,imagenet   # 443515
REPO=$C devtools/submit.sh eval --time=02:00:00 $S n-twopass-s42-twopass $P two_pass <sha> pope_sc               # 443516
REPO=$C devtools/submit.sh eval --time=02:00:00 $S n-twopass-sep-s42-twopass $PR two_pass <sha> coco,recap,imagenet  # 443517
REPO=$C devtools/submit.sh eval --time=02:00:00 $S n-twopass-sep-s42-twopass $PR two_pass <sha> pope_sc              # 443518
REPO=$C devtools/submit.sh eval --time=01:15:00 $S n-dist-s42 $NDIST single <sha> coco,imagenet                   # 443519
REPO=$C devtools/submit.sh eval --time=01:15:00 $S x-dist-s42 $XDIST single <sha> coco,imagenet                   # 443520
REPO=$C devtools/submit.sh eval --time=01:30:00 $S n-selfdistill-own-s42-twopass $OWN two_pass <sha> coco,imagenet  # 443521
REPO=$C devtools/submit.sh eval --time=01:30:00 $S n-reader-sep-s42 $RSEP single <sha> coco,recap,imagenet        # 443522
for ARM in n-twopass-s42-twopass n-twopass-sep-s42-twopass n-dist-s42 x-dist-s42 n-selfdistill-own-s42-twopass n-reader-sep-s42; do
  experiments/2026-11-10-sma65-tillicum-readout/collect.sh /gpfs/scrubbed/jiawei/svlm-sma65-tillicum-score/eval $ARM
done
# CPU job (444203): the seed records come from the SMA-65 branch, P's files at 6dd52bce
# (results/n-twopass-s42-twopass/) and the validation records at ca1a6722
# (setup/evidence/final-eval-return-20261110/*-evaluation-validation.json)
devtools/submit.sh api --qos=debug --time=00:45:00 --cpus-per-task=2 --mem=16G --wrap \
  "PYTHONPATH=$PWD/src:$PWD/devtools uv run --no-sync python -u experiments/2026-11-10-sma65-tillicum-readout/readout.py \
     --seed-p <seed P files> --seed-evidence <seed validation records>"
```

## Expected outputs

- `results/<arm>/`: each arm's rescored rows (`coco1000.json.gz`; `recap256.jsonl` for P, P+R and R-SEP; `likelihood/` with ImageNet-100 for every arm and POPE and SugarCrepe for P and P+R), `checkpoint-<job>.txt` (path, path mode, verified sha256, commit, GPU) and `timings.tsv`.
- `results/readout.json`: every score with its CI, every contrast and interaction with its CI and verdict, the shares of G, the sources of every arm's rows, the check against `eval_stats.compare` and the anchors.
- `results/readout.md`: the same as tables.

## Results

Every number below is from `results/readout.md` or `results/readout.json`, computed from the row files listed per arm under `measures.<name>.sources` in `readout.json`.
One seed per arm, so the intervals cover image (or pair) resampling and not training-seed variation.
CAPEval is not in this readout; the outcomes below that SMA-65's rule makes over its benchmark set are stated for the benchmarks scored here.

### Scores

| Arm             | COCO content NLL ↓ | COCO caption NLL ↓ | COCO content shuffled gap | ReCap NLL ↓ | POPE AUROC image only (with, without period) | SugarCrepe pooled (with, without period) | ImageNet-100 top-1 (period-free, committed form) |
| --------------- | -----------------: | -----------------: | ------------------------: | ----------: | -------------------------------------------: | ---------------------------------------: | -----------------------------------------------: |
| N-dist          |             4.6743 |             4.8627 |                    0.8175 |      1.3944 |                               0.6644, 0.7030 |                           0.7568, 0.7211 |                                     0.180, 0.170 |
| X-dist          |             4.3339 |             4.5656 |                    1.2258 |      1.3642 |                               0.6650, 0.7217 |                           0.7924, 0.7524 |                                     0.293, 0.210 |
| R-SEP           |             4.5941 |             4.8105 |                    0.9238 |      1.3727 |                               0.6773, 0.7140 |                           0.7786, 0.7363 |                                     0.270, 0.237 |
| S-own, two-pass |             4.4223 |             4.6587 |                    1.1391 |      1.3768 |                               0.6703, 0.7220 |                           0.7898, 0.7473 |                                     0.211, 0.176 |
| **P**           |             4.3527 |             4.5731 |                    1.1942 |      1.3638 |                               0.6627, 0.7214 |                           0.7972, 0.7566 |                                     0.268, 0.185 |
| **P+R**         |             4.8892 |             5.0548 |                    1.1367 |      1.3558 |                               0.6569, 0.7094 |                           0.7639, 0.7260 |                                     0.259, 0.183 |

The POPE gray- and text-referenced AUROCs, the shuffled gaps and SugarCrepe on the 6,105 pairs whose captions both end in a period are in `readout.md`, each with and without the period.

### Contrasts on the benchmark set and the NLLs

Paired difference B − A with its 95% CI and verdict (positive favours B on every row but the NLLs, where lower is better):

| Measurement (margin)               | P+R − P                            | P+R − X-dist                       | P − X-dist                         | P − S-own two-pass                 | P+R − R-SEP                        | P − N-dist                        |
| ---------------------------------- | ---------------------------------- | ---------------------------------- | ---------------------------------- | ---------------------------------- | ---------------------------------- | --------------------------------- |
| COCO content-token NLL (0.012), B  | +0.537 [+0.501, +0.572] worse      | +0.555 [+0.519, +0.592] worse      | +0.019 [+0.008, +0.030] worse      | −0.070 [−0.083, −0.056] better     | +0.295 [+0.260, +0.331] worse      | −0.322 [−0.351, −0.291] better    |
| COCO caption-token NLL (0.012)     | +0.482 [+0.448, +0.515] worse      | +0.489 [+0.456, +0.523] worse      | +0.008 [−0.003, +0.018] unresolved | −0.086 [−0.099, −0.072] better     | +0.244 [+0.211, +0.277] worse      | −0.290 [−0.320, −0.259] better    |
| ReCap-256 NLL (0.003)              | −0.0080 [−0.0095, −0.0065] better  | −0.0084 [−0.0099, −0.0069] better  | −0.0005 [−0.0015, +0.0006] matches | −0.0130 [−0.0147, −0.0114] better  | −0.0169 [−0.0190, −0.0147] better  | −0.0306 [−0.0333, −0.0281] better |
| POPE AUROC image only (0.01), B    | −0.006 [−0.011, −0.001] unresolved | −0.008 [−0.013, −0.003] unresolved | −0.002 [−0.006, +0.001] matches    | −0.008 [−0.012, −0.003] unresolved | −0.020 [−0.027, −0.014] worse      | −0.002 [−0.009, +0.005] matches   |
| POPE AUROC image only, no period   | −0.012 [−0.017, −0.007] worse      | −0.012 [−0.017, −0.008] worse      | −0.000 [−0.004, +0.003] matches    | −0.001 [−0.005, +0.004] matches    | −0.005 [−0.010, +0.001] matches    | +0.018 [+0.012, +0.025] better    |
| SugarCrepe pooled (0.01), B        | −0.033 [−0.041, −0.026] worse      | −0.029 [−0.036, −0.021] worse      | +0.005 [+0.000, +0.010] matches    | +0.008 [+0.002, +0.013] matches    | −0.015 [−0.023, −0.007] worse      | +0.041 [+0.033, +0.048] better    |
| SugarCrepe pooled, no period       | −0.031 [−0.038, −0.023] worse      | −0.026 [−0.034, −0.019] worse      | +0.004 [−0.000, +0.009] matches    | +0.009 [+0.004, +0.015] matches    | −0.010 [−0.018, −0.002] worse      | +0.036 [+0.028, +0.043] better    |
| ImageNet-100 period-free (0.02), B | −0.009 [−0.024, +0.006] unresolved | −0.034 [−0.051, −0.017] worse      | −0.025 [−0.039, −0.011] worse      | +0.057 [+0.041, +0.074] better     | −0.011 [−0.030, +0.008] unresolved | +0.088 [+0.066, +0.110] better    |
| ImageNet-100 committed form (0.02) | −0.002 [−0.019, +0.015] matches    | −0.027 [−0.045, −0.010] worse      | −0.025 [−0.042, −0.009] worse      | +0.009 [−0.006, +0.024] matches    | −0.054 [−0.077, −0.032] worse      | +0.015 [−0.006, +0.036] matches   |

What SMA-65's pre-registered outcomes say on these benchmarks:

1. **The reader is dropped.**
    P+R − P is better on no benchmark scored here and worse on SugarCrepe (−0.033, with and without the period, and −0.032 on the both-period pairs), which is SMA-65's "worse on any benchmark of B: drop the reader".
    No CAPEval result can undo a counted deficit on another benchmark of B, so this outcome stands whatever the judges find.
    The reader also costs P+R its COCO-1000 likelihood: +0.537 nats content-token, so P+R sits 0.215 nats above even N-dist (4.8892 against 4.6743), while its ReCap-256 NLL is the lowest of every arm (−0.008 against P).
    Seed's own record gives P+R the same COCO numbers to the last digit (Anchors), so this is the checkpoint and not the Tillicum harness.
    It is a real model effect and not a scorer bug: almost all of it sits on the third caption token of COCO's short references, where P+R falls back on the openings of its training captions ([P+R's COCO-1000 deficit](#prs-coco-1000-deficit)).
1. **P+R does not match X-dist.**
    It is worse on SugarCrepe (−0.029) and ImageNet-100 (−0.034 period-free), unresolved on POPE image-only, and worse on COCO by +0.555 nats.
1. **The single-pass terms cost the two-pass path.**
    P − S-own two-pass is better on COCO caption-token NLL (−0.086) and content-token NLL (−0.070) and worse on no benchmark scored here: SugarCrepe matches, ImageNet-100 is better period-free (+0.057) and matches in the committed form, and POPE image-only is unresolved (−0.008 [−0.012, −0.003]) with the period and matches without it.
    That is SMA-65's "two-pass models train on the two-pass CE alone" outcome, pending CAPEval, which could still add a counted deficit.
1. **P against X-dist.**
    At equal objective, parameters and image-row compute, P matches X-dist on SugarCrepe, on POPE image-only (with and without the period) and on ReCap-256 NLL, is unresolved on COCO caption-token NLL (+0.008 [−0.003, +0.018]) and worse on content-token NLL by +0.019 [+0.008, +0.030], and trails on ImageNet-100 by 0.025 [0.011, 0.039] in both forms.
    POPE gray-referenced is the exception: P is worse than X-dist with and without the period (−0.012 and −0.023, `readout.md`).

### Share of G closed

G is X-dist − N-dist; the shares are (arm − N-dist) / G with a CI on the same draws (`readout.json`, `share_of_g_closed`):

| Measurement                | G (X-dist − N-dist)        | S-own, two-pass      | R-SEP                | P                        | P+R                     |
| -------------------------- | -------------------------- | -------------------- | -------------------- | ------------------------ | ----------------------- |
| **COCO content-token NLL** | −0.340 [−0.370, −0.310]    | 0.740 [0.701, 0.779] | 0.236 [0.186, 0.286] | **0.945 [0.913, 0.977]** | −0.631 [−0.772, −0.506] |
| COCO caption-token NLL     | −0.297 [−0.327, −0.267]    | 0.687 [0.642, 0.730] | 0.176 [0.121, 0.231] | 0.975 [0.940, 1.011]     | −0.646 [−0.811, −0.507] |
| ReCap-256 NLL              | −0.0302 [−0.0329, −0.0276] | 0.584 [0.543, 0.623] | 0.720 [0.662, 0.783] | 1.015 [0.981, 1.050]     | 1.279 [1.222, 1.341]    |
| SugarCrepe pooled          | +0.036 [+0.028, +0.044]    | 0.925 [0.784, 1.088] | 0.612 [0.445, 0.799] | 1.134 [1.000, 1.304]     | 0.201 [−0.028, 0.397]   |
| ImageNet-100 period-free   | +0.113 [+0.091, +0.135]    | 0.274 [0.131, 0.404] | 0.796 [0.650, 0.960] | 0.779 [0.659, 0.898]     | 0.699 [0.570, 0.833]    |

S-own's shares reproduce SMA-64's on its committed rows (caption-token 0.69, SugarCrepe 0.92).
P closes 94.5% of the content-token gap where S-own closed 74.0%; P+R moves away from X-dist (−63%).
POPE image-only has no share: X-dist − N-dist is +0.0005 [−0.0066, +0.0080] with the period, a match; without it G is +0.019 and P closes 0.98 [0.81, 1.20] of it (`readout.md`).

### The 2x2 and its interaction

Rows are one pass (N-dist, R-SEP) and two passes (P, P+R); columns are without and with R-SEP's separate image softmax.
The interaction is P+R − P − R-SEP + N-dist, the reader's effect in two passes minus its effect in one; positive favours two passes on every row but the NLL, where the sign flips:

| Measurement (margin), B         | R-SEP − N-dist (one pass) | P+R − P (two passes)    | Interaction             | SMA-66 verdict |
| ------------------------------- | ------------------------- | ----------------------- | ----------------------- | -------------- |
| COCO content-token NLL (0.012)  | −0.080 [−0.099, −0.062]   | +0.537 [+0.501, +0.572] | +0.617 [+0.574, +0.659] | sub-additive   |
| POPE AUROC image only (0.01)    | +0.013 [+0.006, +0.020]   | −0.006 [−0.011, −0.001] | −0.019 [−0.027, −0.010] | sub-additive   |
| SugarCrepe pooled (0.01)        | +0.022 [+0.015, +0.028]   | −0.033 [−0.041, −0.026] | −0.055 [−0.065, −0.045] | sub-additive   |
| ImageNet-100 period-free (0.02) | +0.090 [+0.070, +0.111]   | −0.009 [−0.024, +0.006] | −0.099 [−0.125, −0.073] | sub-additive   |

All 18 measurements in `readout.md` are sub-additive, the no-period and committed forms included.
The reader is better than N-dist on all four benchmarks of B in one pass, and in two passes it is worse on two of them and unresolved on the other two, so the interaction is larger than the one-pass effect itself: the separate image softmax does not just overlap with the second pass, it reverses sign in it.
This is P+R, the reader added beside the plain read; SMA-66's P+SEP, which removes the mixed read in the second pass, is not scored here.

### P+R's COCO-1000 deficit

P+R's COCO-1000 NLL is worse than N-dist's while its ReCap-256 NLL is the best of every arm, so four checks separate a scorer fault from the model (`diagnose_coco.py`, jobs 444307-444308, and `diagnose_positions.py`, jobs 444330 and 444345, all on the first 200 or 100 COCO-1000 images and the first 100 ReCap-256 images; outputs in `results/diagnosis/`):

1. **The scorer equals the model's own forward.**
    On the first image the batched scorer and the full `model(input_ids, labels)` loss of the two-pass path agree, 5.150164 against 5.150165 nats for P+R and 4.507314 against 4.507314 for P (`coco1000.json.gz`, `first_image_full_forward_validation`), and seed's cluster gives the same COCO-1000 numbers to every digit (Anchors).
1. **Precision is not it.**
    In fp32, P+R's content-token NLL on 200 images moves from 4.787 to 4.762, and P's from 4.317 to 4.312, so the 0.47-nat gap stays at 0.45.
    ReCap-256 scored in bf16 keeps P+R ahead of P (1.3563 against 1.3644), as in fp32.
1. **The reader's message at inference is not it.**
    With every reader W_O set to zero, which leaves exactly P+R's plain read, P+R's correct-image content-token NLL is 4.767 against 4.762 with the reader on.
    The deficit is in the weights the reader trained with, not in what it adds at test time.
    The reader's message does hurt on the blank image (content-token NLL 7.200 with it, 6.207 without), where P is at 5.041.
1. **It is one position, and only on COCO-style openings.**
    By target position (fp32, 200 images), P+R's excess over P is 0.01 nats at the first caption token, 0.18 at the second, **3.59 at the third**, then 0.43, 0.34 and 0.11; the third token alone carries 719 of the gap's 986 nats (73%), and the first six 94%.
    There P+R's top predictions are its training captions' openings (" is", ",", " photograph", " outdoor", "-l", "ly") where P predicts the reference's continuation ("A z" -> "ebra" at 0.0 nats for P and 8.1 for P+R; "A stop" -> " sign", 0.6 against 9.6; "There are" -> P+R puts 0.64 on " is").
    On ReCap-256, whose captions open the way the training captions do, the third token costs P+R 1.08 nats against P's 0.96, with no spike.

So the scorer is not at fault: P+R's weights commit to the recaption openings of the training data at the start of a caption, more than P's do, and a COCO reference that departs from them pays for it at its third token.
Whether the reader's training dynamics or something else in P+R's run caused that is not tested here.

### Anchors

**Comparators against their committed rows.**
The rescored COCO-1000 caption-token rows equal the committed ones exactly, image for image (largest per-image difference 0.0), for N-dist, X-dist and S-own two-pass (SMA-64, Tillicum) and for R-SEP (SMA-60, merlin), so the content-token rows added here come from the same forward passes.
R-SEP's ReCap-256 NLL is 1.3726816 here and 1.3726816 on merlin (largest per-image summed difference 7e-4 nats).
ImageNet-100 predictions agree with SMA-64's on 1,000 of 1,000 images for N-dist and S-own, 994 for X-dist (999 identical `correct`), and with SMA-60's merlin rows on 950 for R-SEP (992 identical `correct`), the 94-96% cross-cluster agreement PR #103 measured.

**P and P+R against seed.**
P's seed files are committed on the SMA-65 branch (commit `6dd52bce`, `experiments/2026-11-07-twopass-reader/results/n-twopass-s42-twopass/`), and they hash to the seed runner's `n-twopass-evaluation-validation.json` (commit `ca1a6722`, `setup/evidence/final-eval-return-20261110/`).
Tillicum reproduces them:

- COCO-1000: every caption-token and content-token row identical (caption NLL 4.573053384400127, content 4.352684714416521 on both clusters).
- ReCap-256: NLL 1.3637911 against 1.3637911 (largest per-image summed difference 9e-4 nats).
- SugarCrepe: `correct` identical on 7,511 of 7,511 pairs, caption log-probs within 3.1e-5.
- POPE: `logp_image` within 3.8e-6 and `llr` within 5.7e-6; `llr_text` differs by up to 0.29 nats on 1,607 of 9,000 rows, the text-only batch numerics paper-smallchecks found in both runs of the same cluster.
- ImageNet-100: committed-form predictions identical on 1,000 of 1,000 images (the seed scorer predates the period-free field).

For P+R only the seed runner's validation record is in the repository (`n-twopass-sep-evaluation-validation.json`, commit `ca1a6722`), with file hashes and two NLLs.
Its caption-token NLL 5.054761363116369 and content-token NLL 4.889190635157282 equal Tillicum's to every digit.
The file hashes differ for both arms, as expected when float rows carry last-bit differences.

### Cost

Eight jobs on H200 MIG 1g.18gb slices, one worker each: 5.85 slice-hours of scoring by the jobs' `timings.tsv` (about 0.84 full-H200 hours, or about $0.75 at 1/7 of the H200 rate).
That is above the 2-4 MIG-hour estimate because ImageNet-100 zero-shot on the two-pass path took 49-56 minutes per arm (P 2,916 s, P+R 3,337 s, S-own 2,926 s), against 20-31 minutes on the single-path comparators.
COCO-1000 took 2.4-4.7 minutes per arm, ReCap-256 8-12 minutes, and POPE plus SugarCrepe 32-36 minutes per two-pass arm.

## Log

- 2026-11-10: both final checkpoints downloaded from the login node and verified (20 files, sha256 against the return records); `hyakstorage` showed 32.8T of the 100T scrubbed quota in use.
- 2026-11-10: commit `3cf5c8b4` adds `score.sh`; scoring jobs 443515-443522 submitted on `gpu-h200-mig` under `normal` QoS, all ending before the 2026-11-10T09:00Z maintenance reservation.
- 2026-11-10: readout job 444178 failed because the seed validation records are on the SMA-65 branch, not in this tree; `readout.py` now takes them with `--seed-evidence`, and 444203 completed in 8 minutes.
- 2026-11-10: firstmate asked whether P+R's COCO-1000 deficit is a scorer bug; diagnostics 444307-444308 (precision and zeroed reader, `diagnose_coco.py` at `33d7eece`), 444330 and 444345 (first positions on COCO-1000 and ReCap-256, `diagnose_positions.py`, run from the working tree while the group fileset was full and committed unchanged, sha256 `cc6dbdba`) say it is the model (P+R's COCO-1000 deficit).
