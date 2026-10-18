---
id: 2026-10-14-p0-coco1000-caption-token-rederive
title: "[P0] P0.1 Re-derive the COCO-1000 claims on caption tokens"
# proposed -> approved -> running -> results -> done, or abandoned (docs/experiment-workflow.md)
status: results
owner: firstmate (svlm-campaign-linear)
# The agent that launches it once approved. The runner:<name> label on the Linear issue wins over this field; empty means tillicum, the captain's own agent (docs/experiment-workflow.md#runners).
runner: tillicum
question: Do the draft's COCO-1000 comparisons (Table 2/3 replacements, precision controls, direct pair) keep their sign when the NLL is computed on caption tokens only?
pr: https://github.com/leo1oel/small-vlm/pull/46
# Linear issue (e.g. SMA-12) where the captain discusses and approves; `new --from-linear`, `new --create-linear` or `link` fills it.
linear: SMA-11
# Becomes exp/sma-12-YYYY-MM-DD-slug when linked, so Linear's GitHub integration links the PR.
branch: exp/sma-11-2026-10-14-p0-coco1000-caption-token-rederive
# Full SHA the jobs run, recorded at approval. Later commits may only touch experiments/.
commit: 0b7f93ca93843c0e910cc09588fb4e1fcb56151c
config: none (rescoring of existing COCO-1000 outputs)
launcher: experiments/2026-10-14-p0-coco1000-caption-token-rederive/run.sh (devtools/paper_heldout_eval.slurm, then devtools/coco1000_claims.py)
# The cluster profile the jobs run on (docs/clusters/<name>.md); required once launched.
cluster: tillicum
# Absolute path on the runner's cluster, normally $VLM_RUNS_ROOT/<id>.
output_root: $VLM_RUNS_ROOT/2026-10-14-p0-coco1000-caption-token-rederive
gpu_budget: 10 MIG scoring jobs of about 5 min each (at most 10 x 0.5 MIG-h at the time limit), under 0.2 H200-equivalent hours
# The Slurm jobs (or, off Slurm, launch ids) whose completion finishes the run; move superseded jobs to the Log.
jobs:
  - {id: 361060, arm: external-siglip2, kind: eval}
  - {id: 361061, arm: t2-native-ffn, kind: eval}
  - {id: 361062, arm: t3-gains, kind: eval}
  - {id: 361063, arm: t2-external-trained, kind: eval}
  - {id: 361064, arm: conditional-bf16, kind: eval}
  - {id: 361065, arm: t3-kv, kind: eval}
  - {id: 361066, arm: t3-control, kind: eval}
  - {id: 361067, arm: t3-conditional, kind: eval}
  - {id: 361068, arm: t2-external-frozen, kind: eval}
  - {id: 361069, arm: t3-o, kind: eval}
#  - {id: 123456, arm: baseline, kind: train}
result: "Three COCO-1000 claims reverse on caption tokens (gated vs external shuffle gap -0.142, fp32 conditional vs control blank gap -0.052, fp32 vs bf16_legacy control correct NLL +0.072); the other 18 keep their sign, gains-only vs control turns into a +0.007 difference"
tldr:
  question: Do the paper draft's COCO-1000 comparisons keep their direction when the caption loss counts only caption tokens, without the end-of-caption (EOS) token?
  answer: "Mostly: 18 of 21 claims keep their sign, so the Table 2 and Table 3 orderings survive. Three reverse because they rested on the EOS token: gated reader vs external ARM-E shuffle gap goes from +0.040 to -0.142 [-0.182, -0.102], fp32 reader vs control blank gap from +0.089 to -0.052 [-0.076, -0.029], and fp32 vs bf16 control correct-image loss from -0.109 to +0.072 [+0.028, +0.115]."
  meaning: "The draft drops 'the gated reader catches up with the external encoder', cites the shuffle gap rather than the blank gap for the reader, and says the bf16 control's lower loss is a stronger caption prior, not better image use. 'Gains alone change nothing' becomes 'detectable but negligible' (+0.007 [+0.000, +0.014]); the paper cites caption-token numbers only."
  needs_decision:
  progress:
  eta:
  setup:
    Kind: analysis of existing checkpoints, no training
    Checkpoints: "17 existing Qwen3-0.6B captioners: the precision controls (fp32 and bf16), the direct CE pair, the external ARM-E and SigLIP2 references, and the bf16-era Table 2 and Table 3 checkpoints"
    Eval set: "COCO-1000, 1,000 image-caption pairs, scored with the correct, a shuffled and a blank image"
    Rule: "a claim whose caption-token interval excludes zero with the opposite sign is reversed; paired image bootstrap, 10,000 draws"
    Compute: "Tillicum MIG slices, 10 short scoring jobs, under 0.2 H200-h"
# Checkpoints the runner uploads to Azure for later analysis (devtools/checkpoint_return.py): always the final one of every run, plus these steps; optimizer: true adds optimizer and resume state.
return_checkpoints: {steps: [], optimizer: false}
# W&B (project small-vlm, group = id; runs are named <id>/<arm>): `experiments.py wandb <id>` and `sync` fill runs with each arm's run URL; report is an optional W&B report URL.
wandb:
  runs: {}
  report:
---

# [P0] P0.1 Re-derive the COCO-1000 claims on caption tokens

**Phase 0, approved in the design report's section 14 (decision 1).**
Analysis only: no training and no judge calls, existing checkpoints only.
Runs on Tillicum (runner `tillicum`): ten short `gpu-h200-mig` jobs under QoS `normal` score the checkpoints that lack a per-sample EOS decomposition, and the claim table runs on the login node in seconds.
Design report: `/gpfs/projects/krishna/jiaweigu/firstmate/data/svlm-paper-exp-design/report.md` (sections cited below); summary: <https://linear.app/leonardo6/document/how-native-are-native-vlms-training-campaign-design-summary-a1125cf6377d>.

## Question and hypothesis

COCO-1000 NLL as published counts the EOS target, which is 18-23% of the tokens after short references (bug B4); on caption tokens the gated-vs-external shuffle gap flips (+0.040 to -0.142), the conditional-vs-control blank gap flips, and the fp32-vs-bf16 correct-NLL ranking flips.
The captain chose caption-token NLL as the primary COCO-1000 metric (section 14, decision 3; open call SMA-3), so every COCO-1000 number the paper cites is re-derived here before any new run is compared with it.
Builds on `svlm-deep-audit-3` section 3.2 and the caption-token fields added in `svlm-audit-3-fixes`.

## Design

### Units

Seven arms already have a per-sample decomposition that keeps the EOS term apart: `eos_decomp.py` of `svlm-deep-audit-3` ran the production scorer path (bf16 `load_model`, MATH SDPA, raw references, correct / shuffled / blank) on all 1,000 pairs, and its with-EOS aggregate reproduces the stored `coco1000.json` bit for bit.
The other ten are scored once with the current `paper_heldout_score.py`, which writes the same per-sample EOS fields (`<condition>_eos_nll`).

| Arm                 | Checkpoint (under `/gpfs/scrubbed/jiawei/vision-distill-stage1/`, `checkpoint-22667`)                | Per-sample source                 |
| ------------------- | ---------------------------------------------------------------------------------------------------- | --------------------------------- |
| control-fp32        | `precision-controls-20261006/control/fp32/full`                                                      | audit `eos-control-fp32.json`     |
| conditional-fp32    | `precision-controls-20261006/conditional/fp32/full`                                                  | audit `eos-conditional-fp32.json` |
| control-bf16        | `precision-controls-20261006/control/bf16_legacy/full`                                               | audit `eos-control-bf16.json`     |
| conditional-bf16    | `precision-controls-20261006/conditional/bf16_legacy/full`                                           | new MIG scoring                   |
| direct-ce           | `caption-direct-matched-fp32-20261007/ce/full`                                                       | audit `eos-direct-ce.json`        |
| direct-distill      | `caption-direct-matched-fp32-20261007/distill/full`                                                  | audit `eos-direct-distill.json`   |
| external-arm-e      | `caption-external-arm-e-encoder-20260830/trainable-full` (also the Table 3 external row)             | audit `eos-external.json`         |
| external-siglip2    | `caption-qwen3-0.6b-siglip2-so400m-naflex-1m`                                                        | new MIG scoring                   |
| t2-native-ffn       | `caption-siglip2-naflex-arm-c-1m-continued-distill`                                                  | new MIG scoring                   |
| t2-external-frozen  | `caption-entry-2x2/armc-l1-frozen-22667step`                                                         | new MIG scoring                   |
| t2-external-trained | `caption-qwen3-0.6b-arm-c-encoder-1m`                                                                | new MIG scoring                   |
| t3-control          | `caption-native-arm-e-attn-copy-continued-distill-20260828/attempt-2/full`                           | new MIG scoring                   |
| t3-gains            | `caption-native-arm-e-shared-projection-image-reader-20260829/full`                                  | new MIG scoring                   |
| t3-kv               | `caption-native-arm-e-factorized-reader-20260830/independent-kv-shared-o-full`                       | new MIG scoring                   |
| t3-o                | `caption-native-arm-e-factorized-reader-20260830/shared-kv-independent-o-full`                       | new MIG scoring                   |
| t3-conditional      | `caption-native-arm-e-single-pass-output-readers-20260831/conditional-image-reader-full`             | new MIG scoring                   |
| t3-gated            | `caption-native-arm-e-single-pass-output-readers-20260831/conditional-image-reader-query-gated-full` | audit `eos-gated.json`            |

The Table 2/3 rows are the bf16-era checkpoints behind `docs/paper-supplements-20261002.md` section 2 (main checkout) and are flagged as bf16-era in every table.
The three Table 2 checkpoints use the older newline terminal contract, in which the terminal newline merges into the reference's final punctuation token (`.\n`), so they have no separable terminal target; their caption-token values equal their all-token values, and the claim table says so.

The claims, each about `b - a` of one metric, are in [claims.json](claims.json): Table 2 (frozen and trained external vs native, T2.1-T2.3), Table 3 (gains and K/V alone change nothing, W_O raises the gap, gating raises it, gated vs external, T3.1-T3.6), the precision controls (the three reversals of audit 3 section 3.2 and the robust ones, PC.1-PC.6), the direct pair (DP.1-DP.2), and the four readings of design report section 4 (R4.1-R4.4).

### Evaluation and decision rule

| Setting        | Value                                                                                                                                                                                                              |
| -------------- | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------ |
| Primary metric | COCO-1000 caption-token NLL and its shuffle and blank gaps                                                                                                                                                         |
| Decision rule  | a claim whose caption-token paired CI excludes zero with the opposite sign is marked reversed; one whose CI covers zero is marked unsupported; the paper cites only caption-token numbers, with-EOS in an appendix |
| Statistics     | paired image-level bootstrap, 10,000 draws, over the 1,000 pairs (`eval_stats.paired_ratio_difference`, the campaign's shared statistics)                                                                          |

### Cost and placement

| Setting | Value                                                                                                                 |
| ------- | --------------------------------------------------------------------------------------------------------------------- |
| GPU-h   | 10 MIG jobs of about 5 min (the audit's scoring jobs took 2-4 min), under 0.2 H200-equivalent h                       |
| Where   | Tillicum `gpu-h200-mig` under QoS `normal` (the debug slot is shared) for the scoring; login node for the claim table |

### Code status

| Piece                                                                         | Status                                              |
| ----------------------------------------------------------------------------- | --------------------------------------------------- |
| caption-token fields in `devtools/paper_heldout_score.py`                     | main (`svlm-audit-3-fixes`)                         |
| claim table `devtools/coco1000_claims.py` (+ `tests/test_coco1000_claims.py`) | this PR; uses `devtools/eval_stats.py` from main    |
| `devtools/submit.sh` no longer clobbers a launcher's `OUTPUT` variable        | this PR (`paper_heldout_eval.slurm` reads `OUTPUT`) |

## Run

Environment: cluster `tillicum` ([docs/clusters/tillicum.md](../../docs/clusters/tillicum.md)), venv `small-vlm-t214` (torch 2.14.1, transformers 5.19.0), modules `gcc/13.4.0 cuda/13.0.0`, account `video`, `gpu-h200-mig` slices under QoS `normal`.
From a checkout at `commit`:

```bash
# copies the seven audit decompositions into $ROOT/coco1000/ (with their sha256) and submits
# the ten scoring jobs: paper_heldout_eval.slurm, one MIG slice each, --time=00:30:00
experiments/2026-10-14-p0-coco1000-caption-token-rederive/run.sh score
# after every scoring job completed: $ROOT/claims/claims.{md,json}
experiments/2026-10-14-p0-coco1000-caption-token-rederive/run.sh claims
```

`ROOT` is `$VLM_RUNS_ROOT/2026-10-14-p0-coco1000-caption-token-rederive`.

Smoke check before approval (2026-10-14):

- `coco1000_claims.py` on the seven existing decompositions reproduces audit 3's three reversals exactly: gated - external shuffle gap +0.040 [-0.001, +0.079] with EOS vs -0.142 [-0.182, -0.102] on caption tokens; conditional - control (fp32) blank gap +0.089 vs -0.052 [-0.076, -0.029]; control fp32 - bf16_legacy correct NLL -0.109 vs +0.072 [+0.028, +0.115].
- `paper_heldout_eval.slurm` with `LIMIT=3` on two Table 2 checkpoints (jobs 361046, 361047, MIG, QoS normal) completed through `submit.sh`; the first attempt (361024, 361026) failed because `submit.sh` overwrote the launcher's `OUTPUT`, fixed here with a regression test.
- `uv run pytest tests/test_coco1000_claims.py tests/test_launcher_contracts.py tests/test_eval_stats.py`: 79 passed.

## Expected outputs

- `<output_root>/coco1000/<arm>.json` (new scoring) and `eos-*.json` (audit copies): per-sample NLL sums with the EOS term apart
- `<output_root>/claims/claims.md` and `claims.json`: one row per claim (with-EOS and caption-token difference, paired CI, status) and one row per arm

## Evaluation plan

The metrics, checkpoints, primary metric and decision rule are in the Design section's evaluation table, fixed before launch as the workflow requires.
Results use `experiments.py collect` for evaluation outputs and `checkpoint_return.py upload` for checkpoints.

## Results

On caption tokens, three of the 21 COCO-1000 claims reverse and the other 18 keep their sign, so the paper's Table 2 and Table 3 orderings survive the metric change while every claim that rests on the EOS target does not.
Full tables: [results/claims/claims.md](results/claims/claims.md) (every claim and every arm, with-EOS and caption-token values side by side); per-sample scores in [results/coco1000/](results/coco1000/).

| Claim (b - a)                                                 | Metric      | With EOS                | Caption tokens          | Status   |
| ------------------------------------------------------------- | ----------- | ----------------------- | ----------------------- | -------- |
| T3.6 Table 3 gated - external ARM-E                           | shuffle gap | +0.040 [-0.001, +0.079] | -0.142 [-0.182, -0.102] | reversed |
| PC.1 fp32 conditional - fp32 control                          | blank gap   | +0.089 [+0.067, +0.110] | -0.052 [-0.076, -0.029] | reversed |
| PC.3 fp32 control - bf16_legacy control                       | correct NLL | -0.109 [-0.152, -0.069] | +0.072 [+0.028, +0.115] | reversed |
| T3.1 Table 3 learned gains - no reader (draft: no difference) | shuffle gap | +0.005 [-0.001, +0.011] | +0.007 [+0.000, +0.014] | differs  |
| T2.1 Table 2 frozen external - native FFN                     | shuffle gap | +0.557 [+0.521, +0.592] | same (no EOS target)    | holds    |
| T2.2 Table 2 trained external - native FFN                    | shuffle gap | +0.410 [+0.376, +0.443] | same (no EOS target)    | holds    |
| T3.3 Table 3 separate W_O - no reader                         | shuffle gap | +0.430 [+0.392, +0.467] | +0.479 [+0.438, +0.518] | holds    |
| T3.5 Table 3 gated - ungated reader                           | shuffle gap | +0.078 [+0.058, +0.101] | +0.081 [+0.060, +0.106] | holds    |
| PC.2 fp32 conditional - fp32 control                          | shuffle gap | +0.162 [+0.142, +0.182] | +0.179 [+0.158, +0.201] | holds    |
| PC.4 fp32 control - bf16_legacy control                       | shuffle gap | +0.531 [+0.494, +0.567] | +0.605 [+0.565, +0.644] | holds    |
| DP.1 direct CE + distill - CE                                 | shuffle gap | +0.053 [+0.040, +0.066] | +0.060 [+0.046, +0.075] | holds    |
| R4.1 external ARM-E - fp32 control                            | shuffle gap | -0.063 [-0.094, -0.032] | +0.095 [+0.064, +0.124] | holds    |
| R4.2 fp32 conditional - external ARM-E                        | shuffle gap | +0.225 [+0.193, +0.257] | +0.084 [+0.054, +0.116] | holds    |
| R4.4 external SigLIP2 - external ARM-E                        | shuffle gap | +0.497 [+0.463, +0.532] | +0.241 [+0.205, +0.277] | holds    |

What this changes in the draft:

- **Gated reader vs matched external (supplements, Table 3 context).** The with-EOS +0.040 was the EOS target's work; on caption tokens the external ARM-E arm reads the image more (shuffle gap 0.829 vs 0.687), so "the gated reader catches up with the external encoder" cannot be claimed.
- **External ARM-E's near-zero blank gap** (+0.026 with EOS) is an EOS artifact; on caption tokens it is +0.776, close to its shuffle gap.
- **fp32 conditional reader vs control.** The reader's shuffle-gap advantage holds (+0.179), but its blank-gap advantage reverses (-0.052); cite the shuffle gap.
- **fp32 vs bf16_legacy control.** fp32 reads the image far more (shuffle +0.605, blank +0.691), but bf16_legacy has the lower correct-image caption-token NLL (+0.072 in fp32's disfavour): its edge is a stronger caption prior, not better image use.
- **Table 3 "gains alone" row.** Gains alone raise the shuffle gap by +0.007 [+0.000, +0.014] over the control, a statistically detectable but negligible change; the draft's "no effect" wording is still fair in magnitude.
- **Table 2** keeps its order (frozen external > trained external > native) with large margins; its three checkpoints use the newline terminal contract, whose terminal newline merges into the final punctuation token, so their numbers cover all tokens. External SigLIP2 uses the same contract.
- **Design report section 4** readings all hold on caption tokens, including the external ARM-E arm reading more than the fp32 native control (+0.095) and the fp32 conditional reader reading more than the external arm (+0.084); the SigLIP2-vs-ARM-E gap halves (+0.497 to +0.241) but stays large.

Checks: the ten new scorings reproduce the stored with-EOS sums of `artifacts/paper-heldout-20261002-coco-val1000/` bit for bit (largest per-sample difference 0.0), and the audit decompositions reproduce audit 3's published values.
Caveats: the Table 2/3 rows are bf16-era checkpoints (bug B1), so these are claims about the draft's evidence, not about fp32 behaviour; one seed per arm; intervals cover image sampling only.

## Log

- 2026-10-14: proposed by firstmate (svlm-campaign-linear) from the approved design report (section 14 decisions and the captain's two conditions); code pieces marked TBD-in-code are being built by svlm-campaign-train-code and svlm-campaign-eval-code.
- 2026-10-14: firstmate (svlm-p0-rejudge) filled in the commands, the claim table script and its smoke evidence; the captain approved running P0.1 and P0.2 with the factorial ("可以, 我们跑因子实验, 和 smoke 并行跑, 你这些实验 approved 一下"), recorded here once Linear shows Approved; jobs run under QoS `normal` instead of `debug` per firstmate's instruction (the debug slot is shared).
- 2026-10-14: SMA-11 Approved in Linear; `sync` recorded commit 0b7f93c; `run.sh score` from a checkout at that commit copied the seven audit decompositions and submitted scoring jobs 361060-361069 (MIG, QoS normal).
- 2026-10-14: all ten scoring jobs completed (2-4 min each). The checkout moved from 0b7f93c to SMA-12's approved commit while eight of them were still pending; outside `experiments/` the two commits differ only in `devtools/coco1000_claims.py` and its test, which the scoring jobs do not import, so they ran the approved code. The claim table ran with `coco1000_claims.py` and `claims.json` as of 0b7f93c (`eval_stats.py` identical); results collected and written up.
