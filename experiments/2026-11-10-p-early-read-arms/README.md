---
id: 2026-11-10-p-early-read-arms
title: "P's early-read split, trained: Arm A (no second-pass text->image reads in layers 1-14) and Arm M (second-pass image rows inserted at layer 15)"
# proposed -> approved -> running -> results -> done, or abandoned (docs/experiment-workflow.md)
status: running
owner: firstmate (svlm-p-early-read-arms); runner seed launches it
# The agent that launches it once approved. The runner:<name> label on the Linear issue wins over this field; empty means tillicum, the captain's own agent (docs/experiment-workflow.md#runners).
runner: seed
question: Trained exactly as P, does the native two-pass model keep P's gain over N-dist when its second-pass text cannot read the image in layers 1-14 (A), and when the image rows also skip those layers and enter at layer 15 (M), and so which row of the owner's reading table holds?
pr: https://github.com/leo1oel/small-vlm/pull/115
# Linear issue (e.g. SMA-12) where the captain discusses and approves; `new --from-linear`, `new --create-linear` or `link` fills it.
linear: SMA-67
# The convention branch (devtools/experiments.py branch_name), which is what links the PR to
# the Linear issue and where runner seed checks the experiment out.
branch: exp/sma-67-2026-11-10-p-early-read-arms
# Full SHA the jobs run, recorded at approval. Later commits may only touch experiments/.
# The code seed runs is complete at 3805b474 (the arms, their configs and tests); `sync`
# records the approved PR head here, and it must equal 3805b474 outside experiments/.
commit: 79a9203da45b1bfd79bf597c1824634413a5477f
config: exp-campaign-n-twopass-cut14 (A), exp-campaign-n-twopass-insert14 (M)
launcher: devtools/campaign.py submit <n-twopass-cut14|n-twopass-insert14> --size 0.6b --seed 42 --no-eval, then SELF_DISTILL_PATH=two_pass PASSES=1 devtools/eval_tier_a.sh per final checkpoint; on Tillicum afterwards, experiments/2026-11-10-p-early-read-arms/sink_check.sh and readout.py on the returned checkpoints
# The cluster profile the jobs run on (docs/clusters/<name>.md); required once launched.
cluster: merlin
# Absolute path on the runner's cluster, normally $VLM_RUNS_ROOT/<id>.
output_root: $VLM_RUNS_ROOT/2026-11-10-p-early-read-arms
gpu_budget: 2 jobs x 4 GPUs x about 5-6 h on seed, about 40-48 GPU-h for training (one seed per arm; P's own merlin step time was 0.84 s), plus seed's smoke and two tier-A evaluations (about 3-5 GPU-h) and 2 CAPEval judge passes as CPU jobs; on Tillicum afterwards about 1.5 full-H200 hours of MIG-slice scoring and the sink check. Tillicum already spent 0.2 H200-hours of smoke and 0.06 H200-hours of sink-check harness time.
# The Slurm jobs (or, off Slurm, launch ids) whose completion finishes the run; move superseded jobs to the Log.
# Seed fills these at launch; Tillicum's smoke and cancelled jobs are in the Log.
jobs: [{"id": "57ade2be3b0d0f7d", "kind": "smoke", "arm": "P-anchor+A+M"}]
result: # one line, filled at the results stage
# The TL;DR `sync` keeps at the top of the Linear issue, in plain words a researcher reads in 15 seconds: numbers with their interval, no job ids or internal arm names (docs/experiment-workflow.md#the-tldr).
# question defaults to the question above; fill answer and meaning with the results; needs_decision names the decision the captain must make (sync labels the issue needs-decision while it is set) and is emptied once decided.
# progress and eta extend the Status line while it runs (sync counts Slurm jobs itself); setup is the key configuration at a glance, one row per setting.
tldr:
  question: The native model run twice (encode the image, then read the encoded rows again as plain tokens) closes 94.5% of the gap to the separate-tower model on COCO caption likelihood. Is that because its lower language layers process the encoded image again, or because text reads the image from the first layer on?
  answer:
  meaning:
  needs_decision:
  progress: "Seed: both 22,667-step formal runs, final Tier-A GPU evaluations and single 300-image CAPEval passes complete; all ten model checkpoints verified on Azure. Complete output/recovery archive delivery remains in progress."
  eta:
  # Training: arms and what differs, model, data, steps x batch, LR schedule, precision, seeds, compute. Analysis: checkpoints, eval sets, sample counts, compute.
  setup:
    Arms: "two controls of the two-pass model P, each trained from scratch exactly as P: A, where second-pass text cannot read the image in layers 1-14 of 28 (the image rows still pass those layers); M, where the image rows also skip layers 1-14 and enter at layer 15 as their second-pass inputs, rescaled; both keep the first image row (the attention sink) readable and add no parameters"
    Model: Qwen3-0.6B, fully trainable, ImageNet-distilled ARM-E Stage-1 prior, P's second-pass norms and connector, trained on the two-pass caption CE alone
    Data: encoder-recap-clean-v1, P's sample order
    Steps x batch: 22,667 steps x 64k tokens (4 GPUs x GA 2 x 8,000 tokens)
    LR schedule: 2e-5 for every group, 3% warmup, cosine to 0
    Precision: fp32 master weights, bf16 autocast
    Seeds: 42 (one run per arm)
    Compute: seed cluster (merlin), 4 GPUs per run, about 40-48 GPU-h training, the cluster P and every comparator trained on; scoring of the returned checkpoints on Tillicum
# Checkpoints the runner uploads to Azure for later analysis (devtools/checkpoint_return.py): always the final one of every run, plus these steps; optimizer: true adds optimizer and resume state.
return_checkpoints: {steps: [1000, 2500, 5000, 10000], optimizer: false}
# W&B (project small-vlm, group = id; runs are named <id>/<arm>): `experiments.py wandb <id>` and `sync` fill runs with each arm's run URL; report is an optional W&B report URL.
wandb:
  runs: {}
  report:
---

# P's early-read split, trained: Arm A and Arm M

P is SMA-65's `n-twopass` (<https://github.com/leo1oel/small-vlm/pull/101>): S-own's two passes over the same native weights, trained on the two-pass caption CE alone.
On Tillicum it closes 0.945 [0.913, 0.977] of G, the N-dist to X-dist gap in COCO-1000 content-token NLL (`experiments/2026-11-10-sma65-tillicum-readout`).
This experiment trains two controls of P that remove one of the two things its second pass does below the middle of the stack, to say which one the gain needs.
Runner `seed` trains both arms on merlin, where P and every comparator trained; Tillicum wrote the code and scores the returned checkpoints.
The captain approved training both arms together in the words relayed by firstmate's brief: "他的实验建议我同意，尤其是训练 A 版本。... A 版本和"第 14 层插入"一起开训。上面那张表要两个结果都有才能读，各约 20 GPU-h。" ("I agree with his proposed experiments, especially training version A. ... Train version A and 'insert at layer 14' together. The table above can only be read with both results; about 20 GPU-h each.")

## Question and hypothesis

In P's second pass the spliced image rows (the first pass's final image rows, through S-own's connector) enter at layer 1 and run every layer on the text weights, and caption text reads them in every layer.
So two things happen in layers 1-14 that a separate tower's reader (X-dist) does not see in the same way:

1. **(i) The lower language layers process the image rows again**, as text-format tokens, before text reads them higher up.
1. **(ii) Text reads the encoded image from the first layers on.**

C1 (<https://github.com/leo1oel/small-vlm/pull/107>, `experiments/2026-11-09-c1-twopass-split`) split these at evaluation time on S-own's two-pass path, untrained: removing (ii) (its A) moved content-token NLL from 4.4223 to 4.6216 and image dependence from 1.139 to 0.636, below N-dist's 0.818, and also removing (i) (its B0) moved them to 4.9834 and 0.141.
An untrained model never learned to do without either, so those numbers only hint; the trained arms are the test.

| Arm   | What runs in the second pass                                                                                                                                        |
| ----- | ------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| P     | the image rows run layers 1-28, and text reads them in every layer (SMA-65's `n-twopass`, trained on merlin)                                                        |
| **A** | as P, but text-query -> image-key attention is removed in layers 1-14, except the sink row: (i) stays, (ii) goes                                                    |
| **M** | as A, and the image rows but the sink skip layers 1-14, entering layer 15 as their second-pass inputs rescaled to the layer-15 residual scale: (i) and (ii) both go |

The owner's reading table, with "good" and "bad" as defined in [the decision rule](#decision-rule):

| A    | M    | Reading                                                                                                                        |
| ---- | ---- | ------------------------------------------------------------------------------------------------------------------------------ |
| good | bad  | the lower layers' processing of the image rows is needed, early reading is not                                                 |
| bad  | bad  | early reading is needed                                                                                                        |
| good | good | neither is needed: the image only has to be in place, encoded, before the reading window (layers 15-28)                        |
| bad  | good | not in the owner's table; it would say the lower layers' processing hurts once text cannot read early, and is reported as such |

C1's untrained numbers point to "bad, bad".
The expectation here is weaker: trained, A should recover much of P's gain, since layers 15-28 can learn to read what they need (X-dist's reader reads its tower's final rows from layer 1, but at full depth), and M should lose more than A, since its image rows enter layer 15 without any adaptation by layers 1-14.

## Design

### The two arms in the model

Both are training-time features of the model, behind two default-off options of `model.self_distill`, saved in the checkpoint's `config.json`, so training, every committed scorer and two-pass generation run them the same way (`second_pass_early_read` in `src/vlm/models/modeling_vlm.py`, entered by `plain_reader_pass`):

```diff
 forward (training, model.self_distill; P: single_pass_ce false, kl_weight 0)
   single pass                                # N-dist forward, unchanged
   self_distill_two_pass_embeds               # final image rows, rescaled, through S-own's connector
   plain_reader_pass(model, image rows)       # masks, visual routing, MRoPE off; S-own's norms on
+    second_pass_early_read
+      layers 1-14, every attention call:     # second_pass_text_image_cut_layers: 14 (A and M)
+        text query -> image key edges removed, except each sample's first image row (the sink)
+      layer 15 input:                        # second_pass_image_insert_layer: 14 (M only)
+        image rows but the sink := their layer-1 input x RMS(row they replace) / RMS(layer-1 input)
   CE(two-pass)
```

- **A's cut.**
    An attention pre-hook on layers 1-14 removes, from whatever mask the call carries (the base 4D mask in training and scoring; none where SDPA would run causal, in which case the causal mask is built), every edge from a text query to an image key except each sample's first image row.
    Image queries are untouched, so the image rows pass every layer exactly as in P (image rows read only earlier image rows in the second pass); a test checks they are bit-identical to P's.
    In two-pass generation the prefill keeps the cut keys on the model and each cached decode step cuts the same prompt keys, so generated text is cut as teacher-forced text is; `generate` clears the record.
- **The sink is kept.**
    The first image row is the sequence's first token under the caption template and holds the attention sink; C1 kept it, and cutting it is a second change (its A sink-cut moved content NLL by only +0.005 [−0.004, +0.014] untrained, but the sink's role in training is unknown).
    The kept row is the first image row of each sample rather than position 0, which is the same row in training and scoring and stays that row under left padding in batched generation.
    It carries image information: after the first pass's bidirectional image attention it has read the whole image, so trained text could route some image content through that one row in layers 1-14.
    [The sink check](#the-sink-check) measures how much it does.
- **M's insertion.**
    A pre-hook on layer 1 keeps the second-pass inputs of the image rows but the sink (the spliced rows through S-own's connector, exactly what P feeds layer 1), and a pre-hook on layer 15 puts them in place of those rows, each multiplied by RMS(row it replaces) / RMS(its input).
    This is the zero-cost choice: S-own's existing connector and an RMS match, no new parameters.
    The RMS match puts each row at the residual scale layer 15 expects, since the residual stream grows with depth and the scale sets how far layers 15-28 can move a row; the matched RMS is detached, so no gradient reaches the skipped layers' processing of these rows.
    It is C1's B0 with the second pass's own inputs as the source instead of the first pass's final-norm rows.
- **What M still computes below layer 15.**
    The image rows run layers 1-14 as in A and are then replaced, so M costs what P and A cost; nothing reads that work but the detached per-row scale (text cannot read those rows, and the later image rows that read them are replaced too).
    A test checks that a perturbation of those rows after layer 1 gets exactly zero gradient in M and a nonzero one in A.
    Gathering the image rows out of layers 1-14 would save about a third of the second pass's compute and change the batch layout; it was not worth the risk for a control.

### Settings shared with P

Everything is P's (`experiments/2026-11-07-twopass-reader/README.md`, Settings shared by both arms) but the two options:

| Setting                | Value                                                                                                                                                          |
| ---------------------- | -------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| Language model         | Qwen3-0.6B, pretrained, fully trainable, DDP                                                                                                                   |
| Steps and tokens       | 22,667 optimizer steps, 64k tokens per step (4 GPUs x GA 2 x 8,000 tokens), about 1.28M image-caption samples                                                  |
| Optimizer and schedule | AdamW (0.9, 0.999), weight decay 0, grad clip 1.0, LR 2e-5 for every group including the second pass's norms and connector, 3% warmup (680 steps), cosine to 0 |
| Precision              | fp32 master weights, bf16 autocast; default throughput profile, `compile_decoder_layers` off                                                                   |
| Data and order         | encoder-recap-clean-v1, seed 42 (`stream_seed_offset` 0), P's sample order                                                                                     |
| Visual prior           | the ImageNet-distilled ARM-E Stage-1 `campaign-siglip2-naflex-imagenet-10ep-arm-e-attn-copy/checkpoint-12520`, transplanted into the LM                        |
| Second pass            | S-own's: its own RMSNorm gains and the residual GELU connector on the spliced rows (2.2M parameters)                                                           |
| Loss                   | the two-pass caption CE alone (`single_pass_ce: false`, `kl_weight: 0`)                                                                                        |
| Checkpoints            | milestones at 1k, 2.5k, 5k, 10k and 22,667 steps, all returned to Azure without optimizer state                                                                |
| Environment            | cluster `merlin` (runner seed), the `small-vlm-t214` lock (torch 2.14.1, transformers 5.19.0), 4 H100 80 GB on one node per run, as P and every comparator     |

| Arm | Launcher arm / config                                    | Differs from                                                    | Parameters   |
| --- | -------------------------------------------------------- | --------------------------------------------------------------- | ------------ |
| A   | `n-twopass-cut14` / `exp-campaign-n-twopass-cut14`       | P by `self_distill.second_pass_text_image_cut_layers: 14` alone | P's (775.2M) |
| M   | `n-twopass-insert14` / `exp-campaign-n-twopass-insert14` | A by `self_distill.second_pass_image_insert_layer: 14` alone    | P's (775.2M) |

`tests/test_campaign.py::test_early_read_arms_differ_from_p_by_the_split_alone` checks those composed-config differences, and `tests/test_twopass_early_read.py` checks that each option off is P bit for bit (training loss and every gradient, both paths' logits, two-pass generation, no hooks left) and that each arm changes only what it claims.
One seed per arm, two new training runs.

### Confounds

- **Cluster: matched by construction.**
    A and M train on merlin, the cluster and slice shape P, N-dist, X-dist and every comparator trained on, under the same lock, data order and 4-GPU slice, so A − P and M − P carry no hardware difference and need no anchor run.
    This is why the experiment moved off Tillicum (Log, 2026-11-11): the first plan trained the arms on H200s against merlin-trained comparators, which the fairness rule would have made us anchor with a retrained P.
    Scoring then happens in one place too: seed returns the final checkpoints through Azure and Tillicum scores them against its committed comparator rows ([Evaluation plan](#evaluation-plan)).
- **No step-1 anchor for the arms.**
    A and M change the forward from step 1, so neither step-1 loss can be checked against P's merlin value (12.357720375061035); seed's smoke of P's own arm (`n-twopass`, 4 steps) reproduces it instead, which is the environment check the campaign's free anchor gives.
- **The sink row** is readable by text in layers 1-14 in both arms ([The sink check](#the-sink-check)).
- **One seed per arm**, as every comparator.

## Run

Environment: cluster `merlin` ([docs/clusters/merlin.md](../../docs/clusters/merlin.md)), the `small-vlm-t214` lock (torch 2.14.1, transformers 5.19.0), 4 H100 80 GB per training run.
Runner `seed` launches both arms once the captain approves, following the runbook ([onboarding-external-agent.md](../../docs/onboarding-external-agent.md#11-wait-for-approval-then-launch)): from a checkout at `commit` that stays untouched until the last job, including resubmissions, has started, since jobs import the code when they start.

```bash
ID=2026-11-10-p-early-read-arms; ROOT=$VLM_RUNS_ROOT/$ID
export VLM_EXPERIMENT=$ID VLM_LOG_DIR=$ROOT/logs
# smoke before approval: 4 steps per arm on the 4-GPU slice, with P's arm as the environment check
for ARM in n-twopass n-twopass-cut14 n-twopass-insert14; do
  VLM_ARM=$ARM uv run --no-sync python devtools/campaign.py submit $ARM --size 0.6b --seed 42 \
    --mode smoke --no-eval
done
# the two formal runs, after approval, each with its tier-A evaluation chained behind it
for ARM in n-twopass-cut14 n-twopass-insert14; do
  TRAIN=$(VLM_ARM=$ARM uv run --no-sync python devtools/campaign.py submit $ARM --size 0.6b \
    --seed 42 --no-eval | sed -n 's/.*Submitted batch job //p')
  SELF_DISTILL_PATH=two_pass PASSES=1 devtools/eval_tier_a.sh \
    "$ROOT/$ARM/0.6b/s42/cosine/checkpoint-22667" "$ROOT/eval/$ARM" --name $ID-$ARM --after $TRAIN
done
# once both runs have finished: return the checkpoints and commit the evaluation rows
for ARM in n-twopass-cut14 n-twopass-insert14; do
  uv run --no-sync python devtools/checkpoint_return.py upload $ID $ARM "$ROOT/$ARM/0.6b/s42/cosine"
  uv run --no-sync python devtools/experiments.py collect $ID $ARM "$ROOT/eval/$ARM"
done
```

`campaign.py` sets the slice (4 GPUs x GA 2 x 8,000 tokens), the schedule, the seed and the run directory, so the arm name is the only per-arm argument; the GPU count must stay 4, since the effective batch is part of the experiment.

Smoke evidence from Tillicum (the first plan's cluster), kept because it shows the arms train and what they cost: job 448282 (one H200 under debug QoS, code `22a628e6`, 10 min 44 s) trained P, A and M for 300 steps each through `devtools/train_campaign.slurm` at the one-GPU smoke slice (GA 2 x 8,000 tokens, the full runs' per-GPU work), on the same sample order, the Stage-1 transplant and the full schedule horizon, and saved `checkpoint-300`.
The saved `config.json` carries `self_distill_second_pass_text_image_cut_layers: 14` for A and M and `self_distill_second_pass_image_insert_layer: 14` for M.
Mean caption two-pass CE per 50-step window (step 1 first):

| Arm | Step 1 |   1-50 | 51-100 | 101-150 | 151-200 | 201-250 | 251-300 | Mean step | Peak memory |
| --- | -----: | -----: | -----: | ------: | ------: | ------: | ------: | --------: | ----------: |
| P   | 11.890 | 10.249 |  5.376 |   3.120 |   2.677 |   2.487 |   2.420 |   0.596 s |    37.8 GiB |
| A   |  8.881 |  7.142 |  3.196 |   2.668 |   2.534 |   2.422 |   2.380 |   0.598 s |    37.8 GiB |
| M   |  8.476 |  7.275 |  3.325 |   2.676 |   2.537 |   2.424 |   2.381 |   0.604 s |    37.8 GiB |

Both arms start below P's two-pass read shock (step-1 CE 8.9 and 8.5 against 11.9), since text no longer reads the freshly spliced image rows in the lower layers, and train at P's step time and memory.
At 0.60 s per step for the per-GPU work on an H200, a full run's 22,667 steps take about 4 h there; on merlin's H100s, scaled by P's own measured 0.84 s per step, about 5.3 h and about 21 GPU-h per arm.
The sink check ran on P's final checkpoint as its harness test and reference (job 448286, 221 s on a MIG slice): swapping the sink row moves P's content-token NLL from 4.3527 to 4.3529, and the untouched shuffled condition reproduces the committed rows exactly.

## Expected outputs

- Checkpoints: `<output_root>/<arm>/0.6b/s42/cosine/checkpoint-{1000,2500,5000,10000,22667}`.
- Logs: `<output_root>/logs/%x-%j.out` on seed.
- Returned checkpoints: Azure `data/yiming/small-vlm/runs/seed/2026-11-10-p-early-read-arms/<arm>/`, recorded in `results/<arm>/checkpoints.json`.
- Evaluation outputs: `<output_root>/eval/<arm>/`, collected into `results/<arm>/` next to this file.
- `results/readout.json` and `results/readout.md`: every score, contrast, share of G and verdict.
- Already in the record: `results/n-twopass-s42-twopass/sink/`, P's Tillicum sink-check reference.

## Evaluation plan

Both final checkpoints (step 22,667) are scored on their two-pass path, the path they train and run, with the committed scorers at `commit`.
The work splits over the two clusters, because every comparator row this experiment reads is Tillicum's:

**On seed, chained behind each training run.**
`SELF_DISTILL_PATH=two_pass PASSES=1 devtools/eval_tier_a.sh <checkpoint> <eval dir> --name <id>-<arm> --after <training job>` submits the scores job (COCO-1000 caption-token and content-token NLL with the shuffled and blank conditions, ReCap-256 NLL and gap, and the likelihood suite: POPE and SugarCrepe with and without the closing period, ImageNet-100 zero-shot period-free and in its committed form), the CAPEval captions job, one judge pass, and the summary.
One judge pass rather than three, since the comparators' three passes already carry the pass spread that the two-level bootstrap folds into every interval.
`devtools/experiments.py collect <id> <arm> <eval dir>` then commits those rows under `results/<arm>/` (`<arm>` is `n-twopass-cut14-s42-twopass` and `n-twopass-insert14-s42-twopass`, as the SMA-65 readout names its two-pass arms), which gives a within-merlin read of both arms against P's own merlin record while the checkpoints travel.

**On Tillicum, after seed returns the checkpoints.**
`checkpoint_return.py fetch` brings both finals back (sha256-verified), and this directory's `readout.py` and `sink_check.sh` score them on MIG slices against the committed Tillicum rows; that is the comparison the reading table is read from.
Keeping the comparison inside one cluster is what the fairness rule asks ([experiment-workflow.md](../../docs/experiment-workflow.md#results-and-figures)), and the SMA-65 readout already measured that Tillicum reproduces merlin's P scores to every digit on COCO-1000, so the two reads should agree; a disagreement beyond SMA-64's anchor tolerances (0.001 on the scoring benchmarks, 2.0 pp on CAPEval) is reported rather than averaged away.

The comparators are the committed Tillicum rows of `experiments/2026-11-10-sma65-tillicum-readout/results/` for P (`n-twopass-s42-twopass`), N-dist and X-dist (COCO-1000, ImageNet-100; POPE and SugarCrepe for P), with N-dist's and X-dist's POPE and SugarCrepe from paper-smallchecks and ReCap-256 from SMA-64, as that readout sources them.
CAPEval compares against P's seed-runner captions and judge passes (SMA-65 branch) and N-dist's and X-dist's SMA-64 Tillicum judge passes, with the judge-pass noise folded in.
`readout.py` (this directory, built on the SMA-65 readout's loaders and bootstrap) draws one set of paired resamples per measurement over the items every arm shares (10,000 over COCO images, ReCap images, SugarCrepe pairs or ImageNet images; 2,000 over POPE's 500 image clusters; seed 20261014), so every contrast and share of G is on the same draws, and it fills the reading table itself.

### Decision rule

The margins are SMA-64's, SMA-65's and SMA-66's: 0.012 nats for the COCO-1000 NLLs, 0.003 nats for ReCap-256, 0.01 for POPE AUROC and SugarCrepe, 0.02 for ImageNet-100.
Each arm's contrast with P gets SMA-64's verdict: better or worse when the CI excludes zero and |d| is at least the margin, matches when the unfavourable end stays within the margin, otherwise unresolved.

- **The primary measure is COCO-1000 content-token NLL**, where P's gain is measured (0.945 of G).
    An arm is **good** when it matches P or is better there, and **bad** when it is worse; an unresolved arm is placed by its share of G and said so.
- **The benchmark set B** (POPE AUROC image-only, SugarCrepe pooled, ImageNet-100 period-free, CAPEval) is reported with the same verdicts against P, N-dist and X-dist; a benchmark that disagrees with the primary verdict is stated next to the table row it would change.
- **Share of G** for each arm, (arm − N-dist) / (X-dist − N-dist) with its CI, says how much of the gap an arm keeps; "bad" with a share near P's is a different finding from "bad" near N-dist's, and the readout says which.
- **The cluster confound.**
    If an arm lands within 0.03 nats of P (about a tenth of G) but outside the margin, hardware and seed variation could move it across the line, and the readout recommends the matched P anchor on Tillicum before the row is read as settled.

### The sink check

On Tillicum, after the checkpoints come back, `sink_check.py` (run by `sink_check.sh` on a MIG slice) rescores COCO-1000 with the "correct" condition's second-pass input sink row replaced by the one the shuffled condition's donor image gives (the donor is resized to the image, so the layouts match), so the sink still works but carries another image; everything else is `paper_heldout_score.py` unchanged.
The change in content-token NLL against the arm's own committed rows measures the image information that reaches text through the sink.
P's is +0.0002 nats, measured on Tillicum and committed as `results/n-twopass-s42-twopass/sink/` so the later comparison does not have to recompute it; if A's or M's is much larger, the sink became a channel in training and the "no early reading" reading is weakened by that much, which the Results say.

## Results

Filled at the results stage.

## Log

- 2026-11-10: spec, the two options, their tests and configs (`tests/test_twopass_early_read.py` and the affected two-pass, split, campaign and inference files: 389 passed, 7 CUDA-only skipped, CPU job 448228; with the decode-step cut removed, the cached-generation test fails in all four cases, job 448238).

- 2026-11-10: smoke 448242 failed in 3 s before training: the submitting shell had no Lmod `MODULEPATH`, so the job could not load `gcc/13.4.0 cuda/13.0.0`; resubmitted from a login shell as 448282, which completed (Run).

- 2026-11-10: sink check on P's final checkpoint, job 448286 (Run).

- 2026-11-11: proposed on <https://github.com/leo1oel/small-vlm/pull/112>, which moved to <https://github.com/leo1oel/small-vlm/pull/115> when the record was pushed to this experiment's convention branch `exp/sma-67-2026-11-10-p-early-read-arms` (the name `devtools/experiments.py branch_name` gives, which is what links the PR to SMA-67 and where runner seed checks it out). Renaming the old head branch closed PR 112; the commits are the same and no code changed.

- 2026-11-11: both arms were first submitted on Tillicum from a frozen checkout at `3805b474` (448506 Arm A, 448507 Arm M, 4 H200 each), with their tier-A evaluations, judge passes and summaries chained behind them (448589-448596). The owner asked for urgent QoS to beat the queue; the `video` account grants only `debug`, `interactive` and `normal`, so urgent was refused by both `scontrol update` and a test submit, and the jobs stayed on `normal`.

- 2026-11-11: with Slurm's backfill estimate for those jobs at 2026-11-14, the owner redirected the trainings to the seed cluster ("有点晚, 可以交给 seed 也行" — "a bit late, handing it to seed is fine"). All ten Tillicum jobs were cancelled at 00:00:00 elapsed, so none of them billed, and this spec now names runner `seed` on cluster `merlin`. That also removes the cluster confound the Tillicum plan carried, since merlin is where P, N-dist and X-dist trained (Confounds).

- 2026-11-11: Tillicum keeps the code, the smoke evidence, the sink-check harness and `readout.py`, and scores seed's returned checkpoints when they arrive (Evaluation plan).

- 2026-11-12: runner seed prepared the approved native launch and pinned the scientific commit above. [Launch package and validation](setup/merlin-launch-20261112/README.md). The owner defined delivery closeout as all experiment data verified on Azure and a GitHub PR submitted; W&B sync and PR merge do not gate that delivery criterion. Formal runs are still gated on completed smoke evidence.

- 2026-11-12: runner seed stopped original smoke `f8015c0e1a23860d` during input preparation, before any training step, after finding the runner checkpoint-copy manifest omitted the original RawImageProcessor sidecar. A fresh a02 smoke `57ade2be3b0d0f7d` includes and validates all ten original checkpoint files. [Deployed package, six CPU cases, composition and terminal evidence](setup/merlin-launch-repair-a02/). Scientific code, full input manifest, seed, batch and all experiment settings are unchanged. Formal runs remain gated on the complete smoke.

## Seed HDFS input route (2026-11-12)

The owner requested direct HDFS training-data reads without a standalone GPU benchmark. The [deployed a03 operational route](setup/merlin-hdfs-direct-a03/README.md) keeps the scientific commit and complete original dataset identity unchanged. The CPU mirror and subsequent training remain gated; current a02 worker copies are preserved. This record does not mark training or Azure delivery complete.

## Seed HDFS mount recovery (2026-11-12)

The old a02 jobs ended during staging, and the first CPU HDFS mirror failed at its mount-type check before copying data. The [isolated a04 recovery](setup/merlin-hdfs-direct-a04/README.md) records actual mount metadata and verifies the HDFS namespace through independent CLI readback. The fresh CPU-only production mirror failed before its worker-start receipt; detailed startup cause is unavailable. HDFS-backed GPU training and artifact delivery remain outstanding.

## Active HDFS devbox mirror (2026-11-12)

The [a07 direct-read handoff](setup/merlin-hdfs-direct-a07/README.md) is deployed, and the CPU mirror is now copying and fully verifying the original corpus on HDFS. The finite queue will submit the prescribed smoke and smoke-gated formal jobs after the complete dataset receipt. HDFS GPU training and Azure artifact closeout remain outstanding.

- 2026-11-12: the [finite Seed closeout continuation](setup/merlin-closeout-continuation-a01/README.md) is running. It waits for actual full smoke and 22,667-step formal receipts, then performs the prescribed final evaluation, one CAPEval pass, five-checkpoint model return, full output census and CPU archive delivery. Seventeen CPU fixtures passed. All scientific settings are unchanged; HDFS transfer, running workers, completed results and verified Azure delivery remain distinct states.

- 2026-11-12: [HDFS active-input migration](setup/hdfs-active-inputs-a01/README.md) adds the model/runtime/evaluation source mirror and bounded 16-reader CPU preparation. The GPU route is deployed but awaits complete input receipts and the original smoke gate; full delivery remains pending.

- 2026-11-13: [Native HDFS and 64-reader continuation](setup/hdfs-native-64-20261113/README.md) preserves verified data and records terminal mount failures, CPU checks and gated continuation. No scientific scope or GPU allocation increase.

- 2026-11-13: [Metadata-only HDFS startup and original GPU smoke submission](setup/hdfs-fast-start-20261113/README.md); original science unchanged.

- 2026-11-13: [Complete HDFS input readiness and a08 continuation](setup/hdfs-ready-resume-20261113/README.md), with original scope and per-job GPU allocation preserved.

- 2026-11-13: the owner explicitly requested direct formal training and removal of the historical host/GPU UUID blacklist. 2 original formal arm(s) are submitted at the approved science commit, seed 42, four H100s each and 22,667 steps. The complete smoke gate is not claimed as passed; the new SMA67 arms have no prior measured step-1 anchor. Runtime hardware capability and finite-metric checks remain. [Exact launch policy, configs and native receipts](setup/merlin-direct-formal-a11/launch-status.json). Evaluation and full Azure delivery remain required.

## Seed delivery progress — 2026-11-13

Both prescribed arms completed training, the final GPU evaluation and one 300-image CAPEval judge pass. All ten retained model checkpoints / 100 files have full Azure byte/SHA verification. The complete output/recovery archive is still in progress; this snapshot does not mark overall Seed delivery complete.

| Arm | COCO content-token NLL | COCO caption-token NLL | CAPEval C | CAPEval P |
| --- | ---: | ---: | ---: | ---: |
| n-twopass-cut14 | 4.493702 | 4.697886 | 45.9338 | 45.4903 |
| n-twopass-insert14 | 4.610229 | 4.808441 | 45.2322 | 44.5708 |

[Bound result and model-delivery receipts](results/seed-delivery-progress-20261113/status.json). Model paths: [Arm A](results/seed-delivery-progress-20261113/n-twopass-cut14/checkpoints.json), [Arm M](results/seed-delivery-progress-20261113/n-twopass-insert14/checkpoints.json). Separate Tillicum readout and scientific decision rules retain their existing ownership.
