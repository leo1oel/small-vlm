---
id: 2026-11-15-pope-period-free
title: Period-free POPE (image only) and SugarCrepe for every model the paper cites, with the paper's paired contrasts in both forms
# proposed -> approved -> running -> results -> done, or abandoned (docs/experiment-workflow.md)
status: results
owner: firstmate (svlm-pope-period-free)
# The agent that launches it once approved. The runner:<name> label on the Linear issue wins over this field; empty means tillicum, the captain's own agent (docs/experiment-workflow.md#runners).
runner: tillicum
question: Which of the paper's POPE (image only) and SugarCrepe comparisons change verdict when the closing period is dropped from the scored text, and what are the period-free numbers for every model the paper cites?
pr: https://github.com/leo1oel/small-vlm/pull/121
# Linear issue (e.g. SMA-12) where the captain discusses and approves; `new --from-linear`, `new --create-linear` or `link` fills it.
linear:
branch: fm/svlm-pope-period-free
# Full SHA the jobs run, recorded at approval. Later commits may only touch experiments/.
commit: 6502258aacc65704272cbcae2bcefcdd99795cf3
config: none (evaluation only; existing final checkpoints)
launcher: experiments/2026-11-15-pope-period-free/score.sh per arm (devtools/likelihood_suite.py --period-free), then experiments/2026-11-15-pope-period-free/readout.py
# The cluster profile the jobs run on (docs/clusters/<name>.md); required once launched.
cluster: tillicum
# Absolute path on the runner's cluster, normally $VLM_RUNS_ROOT/<id>.
output_root: /gpfs/projects/krishna/jiaweigu/firstmate/data/svlm-pope-period-free
gpu_budget: no training; 13 likelihood-suite jobs on H200 MIG 1g.18gb slices, 3.1 slice-hours measured including the four failed first submissions (about 0.44 full-H200 hours), plus one CPU readout job
# The Slurm jobs (or, off Slurm, launch ids) whose completion finishes the run; move superseded jobs to the Log.
jobs:
  - {id: 480426, arm: n-dist-s42, kind: eval}
  - {id: 480427, arm: n-none-s42, kind: eval}
  - {id: 480428, arm: x-none-s42, kind: eval}
  - {id: 480429, arm: n-reader-s42, kind: eval}
  - {id: 480430, arm: n-reader-joint-s42, kind: eval}
  - {id: 480431, arm: n-twopass-rsep-s42-twopass, kind: eval}
  - {id: 480432, arm: n-none-twopass-s42-twopass, kind: eval}
  - {id: 480444, arm: n-none-s42, kind: eval}
  - {id: 480445, arm: x-none-s42, kind: eval}
  - {id: 480446, arm: n-reader-s42, kind: eval}
  - {id: 480447, arm: n-reader-joint-s42, kind: eval}
  - {id: 480448, arm: n-twopass-rsep-s42-twopass, kind: eval}
  - {id: 480449, arm: n-none-twopass-s42-twopass, kind: eval}
  - {id: 480515, arm: readout, kind: eval}
result: "The paper's POPE numbers (66.4 vs 66.5 and the rest) are with the closing period. Without it, 10 of 15 image-only POPE contrasts change verdict, among them X-dist - N-dist (matches -> better, +0.019), P - N-dist (matches -> better, +0.018), R-CE - N-dist (better -> matches) and P+SEP - P (matches -> worse, -0.015); SugarCrepe moves less, with 3 of 15 flipping (P-none - N-none, X-none - N-none, SMA-68 M - Tillicum N-dist)."
# The TL;DR `sync` keeps at the top of the Linear issue, in plain words a researcher reads in 15 seconds: numbers with their interval, no job ids or internal arm names (docs/experiment-workflow.md#the-tldr).
tldr:
  question: Do the paper's POPE and SugarCrepe comparisons hold when the closing period is not scored, and what are the period-free numbers to put in the paper?
  answer: "The paper's POPE scores are the with-period ones. Without the period, image-only POPE rises 0.03-0.06 AUROC for every model, the tower and the two-pass models most, so about two thirds of the POPE comparisons change verdict: the tower and P now beat N-dist by about 0.02 instead of tying it, and the separate softmax on top of P costs 0.015 instead of nothing. SugarCrepe drops 0.03-0.04 for every model and only three of its comparisons change verdict."
  meaning: "Swap the period-free POPE numbers into Section 4, Section 6 and the supplement's tables, consistent with the period-free caption NLL, and recheck each sentence that names a POPE verdict against the contrast table here."
  needs_decision:
  progress: "all jobs done"
  eta:
  setup:
    Checkpoints: final checkpoints (22,667 steps, seed 42) of six models without committed period-free rows (N-none, X-none, R-CE, R-JOINT, P+SEP and P-none), each checked by sha256; every other model reuses its committed period-free rows
    Scoring: POPE statements and SugarCrepe pairs by caption likelihood, with and without the closing period's token, in the same run
    Statistics: paired bootstrap, 2,000 image-cluster draws for POPE and 10,000 pair draws for SugarCrepe, margin 0.01
    Compute: Tillicum, H200 MIG slices, 3.1 slice-hours
return_checkpoints: {steps: [], optimizer: false}
wandb:
  runs: {}
  report:
---

# Period-free POPE (image only) and SugarCrepe for every model the paper cites

A firstmate task opened as a direct PR, with no Linear issue: it trains nothing, and its only GPU use is rescoring existing checkpoints on MIG slices.
It changes no committed result; it adds rows for six models and one readout over committed rows.

## Question

The captain cannot tell which form the paper's POPE scores are in (Section 4's 66.4 vs 66.5, Section 6's +2.0, the supplement's scores-of-record and shared-weight tower variants tables).
The caption NLL in the paper is already period-free, so POPE should match.

The paper's POPE numbers are the **with-period** ones: 66.4 and 66.5 are N-dist's 0.6644 and X-dist's 0.6650, `POPE AUROC, image only`, log p(statement | image) with the closing period (`logp_image`), as in every readout since SMA-64.
The period-free form, `logp_image_no_period` from `likelihood_suite.py --period-free` (2026-11-09-paper-smallchecks, PR #105), drops the last scored token, the one that carries the period.
SugarCrepe has the same issue (captain's scope addition): `correct` against `correct_no_period`.

This readout gives both forms for every model the paper cites and the paper's paired contrasts in both, so the drafting agent can swap in the period-free numbers.

## Design

**Models.**
Twelve models already have committed period-free rows: N-dist, X-dist, R-SEP, S and S-own two-pass (2026-11-09-paper-smallchecks), P and P+R two-pass (2026-11-10-sma65-tillicum-readout), SMA-68 M and the Tillicum N-dist anchor (2026-11-10-midswitch-arm), Arm L at K = 3 (2026-11-11-recursive-encoder, `results/tier-a`), and SMA-67 A and M (2026-11-10-p-early-read-arms).
Six models only had with-period rows (2026-11-07-thesis-controls) and are rescored here from their final checkpoints:

| Arm (rows here)                         | Checkpoint (`checkpoint-22667/model.safetensors`, sha256)                                                  | Path     | Source of the checkpoint                                                    |
| --------------------------------------- | ---------------------------------------------------------------------------------------------------------- | -------- | --------------------------------------------------------------------------- |
| `n-none-s42` (N-none)                   | `3fdbbb49b0d2df93470e14bbe065930466951820dd100176f46db35c4902c2d5`                                          | single   | Tillicum return copy, `svlm-paper-remeasure/returned/seed/...`              |
| `x-none-s42` (X-none)                   | `b90b2e85653bfe18d69e9484aad4d8bfd668e364a83cd50b9a5b190889e4a554`                                          | single   | Tillicum return copy                                                        |
| `n-reader-s42` (R-CE)                   | `dbf816a532b45f96c5d881681f2057c02574908f0dffcd9a5cab2101c5cd3d5c`                                          | single   | Tillicum return copy                                                        |
| `n-reader-joint-s42` (R-JOINT)          | `b32aeff7215efdc3ed3b95645a277c533067ab13a1413165bed28615fa0b20f0`                                          | single   | Azure, into the job's node-local tmp (`fetch_final.py`)                     |
| `n-twopass-rsep-s42-twopass` (P+SEP)    | `e4064a748fbff38b8c498ea32a3b63174840c1da0e44362b39c5d057ae4e7383`                                          | two_pass | Azure, into the job's node-local tmp                                        |
| `n-none-twopass-s42-twopass` (P-none)   | `5f8b6f4e25769df1335c3457b093658538e55ea81954e00ae1c5904cb2e1117b`                                          | two_pass | Azure, into the job's node-local tmp                                        |

Each sha256 is the one the committed `checkpoints.json` records (E1.1, SMA-60 and thesis-controls), and each job checked it before scoring (`results/<arm>/checkpoint.txt`).
The paths are the ones the thesis-controls readout scored them on: the two-pass arms on their two-pass path, the rest single-pass.
N-dist was also rescored, as the anchor.
SMA-56's learned read depth has no POPE or SugarCrepe row in any committed readout (likelihood-suite incompatibility); it is not scored here.

**Readout.**
`readout.py` reports each model's pooled `POPE AUROC, image only` and `SugarCrepe accuracy (pooled)` in both forms, and the paired contrasts the paper reports, B - A in both forms.
It uses the committed bootstraps of `devtools/eval_stats.py`: POPE by image cluster (`pope_paired_auroc`, 2,000 draws over 500 images) and SugarCrepe by pair (`paired_mean_difference`, 10,000 draws), both with seed 20261014.
The verdict uses the thesis-controls rule at margin 0.01: better or worse when the CI excludes zero and |d| >= 0.01; matches when the unfavourable CI end is >= -0.01; otherwise unresolved.
Both forms come from the same rows, so each contrast's with-period value matches what the earlier readouts committed. The exception is X-none, whose rescored rows differ from the committed ones by up to 3e-4 in AUROC (Anchor).

## Run

```bash
# code frozen with git archive at the commit (src, devtools, pyproject.toml, this directory and the three
# thesis-controls checkpoints.json) under $FD/code/<commit>; outputs under $FD/eval/<arm>/likelihood
FD=/gpfs/projects/krishna/jiaweigu/firstmate/data/svlm-pope-period-free
RET=/gpfs/scrubbed/jiawei/svlm-paper-remeasure/returned/seed
S=experiments/2026-11-15-pope-period-free/score.sh
sub() { OUT_ROOT=$FD/eval REPO=$FD/code/<commit> devtools/submit.sh eval --time=01:15:00 $S "$@"; }
# POPE (6502258a): 480426-480432
sub n-dist-s42 /gpfs/scrubbed/jiawei/svlm-rsep-diag/ckpt/n-dist-s42/checkpoint-22667 single c0367b7a...
sub n-none-s42 $RET/2026-10-14-p1a-e11-factorial-0p6b/n-none-s42/checkpoint-22667 single 3fdbbb49...
sub x-none-s42 $RET/2026-10-14-p1a-e11-factorial-0p6b/x-none-s42/checkpoint-22667 single b90b2e85...
sub n-reader-s42 $RET/2026-11-03-reader-variants/n-reader-s42/checkpoint-22667 single dbf816a5...
sub n-reader-joint-s42 azure:n-reader-joint-s42 single b32aeff7...
sub n-twopass-rsep-s42-twopass azure:n-twopass-rsep-s42 two_pass e4064a74...
sub n-none-twopass-s42-twopass azure:n-none-twopass-s42 two_pass 5f8b6f4e...
# SugarCrepe (6dd96447, which adds score.sh's [tasks] argument): 480444-480449, the same six calls
# without the anchor and with a trailing `sugarcrepe`
# CPU readout (480515), from the rows copied into results/<arm>/likelihood (jsonl gzipped)
PYTHONPATH=$PWD/src:$PWD/devtools python experiments/2026-11-15-pope-period-free/readout.py
```

The run deviated from the usual layout because the `/gpfs/scrubbed` fileset was over its fileset block quota on 2026-11-15: 1.166 PB used against a 1.074 PB quota, grace expired. That is cluster-wide, not this user's quota, and every write there failed with EDQUOT.
So outputs went to the task's data directory on `/gpfs/projects/krishna`.
The three Azure-only checkpoints were fetched inside their scoring job into its job-contained node-local `/tmp`, about 1 minute per checkpoint, and deleted on exit. No copy of them lands on GPFS.

## Results

All numbers are from `results/readout.md` (`results/readout.json` holds every CI).

**Scores** (with the period, then without it):

| Model                   | POPE image only  | SugarCrepe (pooled) | Rows                                     |
| ----------------------- | ---------------- | ------------------- | ---------------------------------------- |
| N-none                  | 0.6132 -> 0.6500 | 0.7457 -> 0.7098    | here                                     |
| X-none                  | 0.6012 -> 0.6469 | 0.7433 -> 0.7042    | here                                     |
| N-dist                  | 0.6644 -> 0.7030 | 0.7568 -> 0.7211    | 2026-11-09-paper-smallchecks             |
| X-dist                  | 0.6650 -> 0.7217 | 0.7924 -> 0.7524    | 2026-11-09-paper-smallchecks             |
| R-CE                    | 0.6799 -> 0.7128 | 0.7653 -> 0.7237    | here                                     |
| R-JOINT                 | 0.6741 -> 0.7109 | 0.7633 -> 0.7252    | here                                     |
| R-SEP                   | 0.6773 -> 0.7140 | 0.7786 -> 0.7363    | 2026-11-09-paper-smallchecks             |
| S, two-pass             | 0.6674 -> 0.7196 | 0.7910 -> 0.7472    | 2026-11-09-paper-smallchecks             |
| S-own, two-pass         | 0.6703 -> 0.7220 | 0.7898 -> 0.7473    | 2026-11-09-paper-smallchecks             |
| P, two-pass             | 0.6627 -> 0.7214 | 0.7972 -> 0.7566    | 2026-11-10-sma65-tillicum-readout        |
| P+R, two-pass           | 0.6569 -> 0.7094 | 0.7639 -> 0.7260    | 2026-11-10-sma65-tillicum-readout        |
| P+SEP, two-pass         | 0.6612 -> 0.7065 | 0.7789 -> 0.7390    | here                                     |
| P-none, two-pass        | 0.5971 -> 0.6409 | 0.7369 -> 0.6990    | here                                     |
| Arm L (K = 3)           | 0.6629 -> 0.7206 | 0.7970 -> 0.7573    | 2026-11-11-recursive-encoder             |
| SMA-68 M                | 0.6479 -> 0.6931 | 0.7478 -> 0.7112    | 2026-11-10-midswitch-arm                 |
| N-dist, Tillicum anchor | 0.6606 -> 0.7020 | 0.7590 -> 0.7188    | 2026-11-10-midswitch-arm                 |
| SMA-67 A, two-pass      | 0.6830 -> 0.7241 | 0.7894 -> 0.7504    | 2026-11-10-p-early-read-arms             |
| SMA-67 M, two-pass      | 0.6863 -> 0.7277 | 0.7651 -> 0.7332    | 2026-11-10-p-early-read-arms             |

**POPE AUROC, image only, B - A** (paired 95% CI, verdict at margin 0.01; bold marks a verdict that changes):

| B - A                       | With the period                       | Without it                                |
| --------------------------- | ------------------------------------- | ----------------------------------------- |
| X-dist - N-dist             | +0.0005 [-0.0066, +0.0080] matches    | **+0.0187 [+0.0114, +0.0260] better**     |
| R-SEP - N-dist              | +0.0129 [+0.0061, +0.0195] better     | +0.0110 [+0.0053, +0.0164] better         |
| R-JOINT - N-dist            | +0.0097 [+0.0029, +0.0160] matches    | +0.0079 [+0.0020, +0.0139] matches        |
| R-CE - N-dist               | +0.0154 [+0.0088, +0.0218] better     | **+0.0098 [+0.0039, +0.0156] matches**    |
| R-SEP - R-JOINT             | +0.0032 [-0.0017, +0.0085] matches    | +0.0031 [-0.0013, +0.0074] matches        |
| P - N-dist                  | -0.0018 [-0.0090, +0.0053] matches    | **+0.0184 [+0.0117, +0.0252] better**     |
| P - X-dist                  | -0.0023 [-0.0061, +0.0014] matches    | -0.0003 [-0.0036, +0.0030] matches        |
| P+SEP - P                   | -0.0015 [-0.0068, +0.0037] matches    | **-0.0149 [-0.0198, -0.0100] worse**      |
| P-none - N-none             | -0.0162 [-0.0229, -0.0093] worse      | **-0.0091 [-0.0152, -0.0031] unresolved** |
| X-none - N-none             | -0.0120 [-0.0174, -0.0067] worse      | **-0.0031 [-0.0079, +0.0019] matches**    |
| SMA-68 M - N-dist           | -0.0165 [-0.0225, -0.0108] worse      | **-0.0099 [-0.0152, -0.0046] unresolved** |
| SMA-68 M - Tillicum N-dist  | -0.0127 [-0.0186, -0.0070] worse      | **-0.0089 [-0.0142, -0.0036] unresolved** |
| Arm L (K = 3) - P           | +0.0003 [-0.0026, +0.0029] matches    | -0.0008 [-0.0033, +0.0016] matches        |
| SMA-67 A - P                | +0.0203 [+0.0159, +0.0250] better     | **+0.0028 [-0.0004, +0.0063] matches**    |
| SMA-67 M - P                | +0.0236 [+0.0189, +0.0284] better     | **+0.0063 [+0.0021, +0.0106] matches**    |

**SugarCrepe accuracy (pooled), B - A**:

| B - A                       | With the period                       | Without it                                |
| --------------------------- | ------------------------------------- | ----------------------------------------- |
| X-dist - N-dist             | +0.0357 [+0.0278, +0.0435] better     | +0.0313 [+0.0238, +0.0387] better         |
| R-SEP - N-dist              | +0.0218 [+0.0152, +0.0284] better     | +0.0152 [+0.0089, +0.0217] better         |
| R-JOINT - N-dist            | +0.0065 [+0.0003, +0.0128] matches    | +0.0041 [-0.0017, +0.0103] matches        |
| R-CE - N-dist               | +0.0085 [+0.0024, +0.0146] matches    | +0.0027 [-0.0032, +0.0087] matches        |
| R-SEP - R-JOINT             | +0.0153 [+0.0093, +0.0213] better     | +0.0111 [+0.0052, +0.0168] better         |
| P - N-dist                  | +0.0405 [+0.0328, +0.0481] better     | +0.0355 [+0.0281, +0.0430] better         |
| P - X-dist                  | +0.0048 [+0.0000, +0.0097] matches    | +0.0043 [-0.0004, +0.0091] matches        |
| P+SEP - P                   | -0.0184 [-0.0256, -0.0111] worse      | -0.0176 [-0.0248, -0.0103] worse          |
| P-none - N-none             | -0.0088 [-0.0153, -0.0020] unresolved | **-0.0108 [-0.0173, -0.0041] worse**      |
| X-none - N-none             | -0.0024 [-0.0079, +0.0032] matches    | **-0.0056 [-0.0109, -0.0004] unresolved** |
| SMA-68 M - N-dist           | -0.0089 [-0.0149, -0.0031] unresolved | -0.0099 [-0.0156, -0.0041] unresolved     |
| SMA-68 M - Tillicum N-dist  | -0.0112 [-0.0169, -0.0053] worse      | **-0.0076 [-0.0133, -0.0019] unresolved** |
| Arm L (K = 3) - P           | -0.0003 [-0.0040, +0.0036] matches    | +0.0007 [-0.0032, +0.0045] matches        |
| SMA-67 A - P                | -0.0079 [-0.0146, -0.0009] unresolved | -0.0063 [-0.0126, +0.0001] unresolved     |
| SMA-67 M - P                | -0.0321 [-0.0391, -0.0249] worse      | -0.0234 [-0.0302, -0.0165] worse          |

**Anchor.**
The rescored N-dist reproduces the committed period-free row of 2026-11-09-paper-smallchecks: POPE image only 0.7030 in both, with every `logp_image` and `logp_image_no_period` within 3.8e-6 (8,887 of 9,000 identical).
The five native rescored models reproduce their committed with-period rows from thesis-controls: POPE `logp_image` within 7.6e-6 and the same AUROC, and every SugarCrepe `correct` identical (7,511 of 7,511).
X-none, with the separate tower, is less repeatable, as X-dist was in 2026-11-09-paper-smallchecks: 6,206 of 9,000 POPE rows identical, AUROC 0.6012 against 0.6009, and SugarCrepe 0.7433 against 0.7434 (7,492 of 7,511 `correct` identical). Both are within SMA-64's 0.001 tolerance.
A - P and M - P equal the committed SMA-67 readout in both forms (for example POPE +0.0203 [+0.0159, +0.0250] and +0.0028 [-0.0004, +0.0063]).

**What this means for the paper.**

1. Dropping the period raises image-only POPE by 0.033-0.059 AUROC for every model. It raises X-dist (+0.057), the two-pass models (P +0.059, S +0.052, S-own +0.052, Arm L +0.058) and X-none (+0.046) more than N-dist (+0.039) and the readers (R-CE +0.033, R-JOINT +0.037, R-SEP +0.037).
    So the period's log-prob is a handicap that hides the tower's and the two-pass path's POPE advantage over N-dist.
1. Section 4's 66.4 vs 66.5 (N-dist vs X-dist) becomes 70.3 vs 72.2, and the contrast goes from matches to X-dist better by +1.9 [+1.1, +2.6].
1. Ten of the fifteen POPE contrasts change verdict (bold above).
    The changes that alter a claim: P now beats N-dist on POPE (+1.8 [+1.2, +2.5]) instead of tying it, and still ties X-dist. P+SEP is worse than P (-1.5) instead of tying it. R-CE's advantage over N-dist shrinks to a match.
    The "none" contrasts (P-none - N-none, X-none - N-none) and SMA-68 M's deficits shrink from worse to unresolved or matches.
1. Section 6's "+2.0" matches no period-free number here. The only POPE image-only contrast at +2.0 with the period is SMA-67 A - P (+0.0203), which is +0.28 [-0.04, +0.63] (matches) without it; M - P goes from +2.4 to +0.6.
    The captain's note that A and M beat P only with the period holds: in both cases the period-free verdict is matches.
    If Section 6's +2.0 is a different comparison, its period-free value should be in the tables above.
1. SugarCrepe drops 0.032-0.044 for every model; 3 of 15 contrasts change verdict, all between matches, unresolved and worse near the margin. P - X-dist matches in both forms, and P - N-dist, X-dist - N-dist and R-SEP - N-dist stay better.

## Log

- 2026-11-15: branch `fm/svlm-pope-period-free` from main `3ca2b098`.
    The first submissions (480418-480421) failed when writing their output because the `/gpfs/scrubbed` fileset was over its quota (Run). They were resubmitted at `6502258a` with outputs under `/gpfs/projects/krishna` and the Azure checkpoints fetched into job-local tmp.
    The captain then added SugarCrepe and SMA-67 A and M: SugarCrepe jobs 480444-480449 at `6dd96447` and the readout extended.
    The readout ran as CPU job 480515 (10 min); every job completed.
