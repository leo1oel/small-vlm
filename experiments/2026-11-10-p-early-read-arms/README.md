---
id: 2026-11-10-p-early-read-arms
title: "P's early-read split, trained: Arm A (no second-pass text->image reads in layers 1-14) and Arm M (second-pass image rows inserted at layer 15)"
# proposed -> approved -> running -> results -> done, or abandoned (docs/experiment-workflow.md)
status: results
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
gpu_budget: 2 jobs x 4 GPUs x about 5-6 h on seed, about 40-48 GPU-h for training (one seed per arm; P's own merlin step time was 0.84 s), plus seed's smoke and two tier-A evaluations (about 3-5 GPU-h) and 2 CAPEval judge passes as CPU jobs; on Tillicum afterwards about 1.5 full-H200 hours of MIG-slice scoring and the sink check. Tillicum already spent 0.2 H200-hours of smoke and 0.06 H200-hours of sink-check harness time. In the end seed trained 5.74 h (A) and 5.79 h (M) on 4 H100 each, about 46 GPU-h, plus two tier-A evaluations of about an hour each and two judge passes; Tillicum's scoring took 6 MIG-slice jobs, 3.3 MIG-h (about 0.5 full-H200 hours), and the readout one CPU job.
# The Slurm jobs (or, off Slurm, launch ids) whose completion finishes the run; move superseded jobs to the Log.
# Seed's launch ids (off Slurm); seed's smoke and Tillicum's smoke, scoring and cancelled jobs are in the Log and Run.
jobs: [{"id": "96dc31716e3c3943", "arm": "n-twopass-cut14", "kind": "train"}, {"id": "4666837941191c93", "arm": "n-twopass-insert14", "kind": "train"}, {"id": "f513972aff8fdd57", "arm": "n-twopass-cut14", "kind": "eval"}, {"id": "01891ff5260bb46c", "arm": "n-twopass-insert14", "kind": "eval"}, {"id": "e4aa8b1f0881959f", "arm": "n-twopass-cut14", "kind": "judge"}, {"id": "3310861f2163c8df", "arm": "n-twopass-insert14", "kind": "judge"}]
result: "A and M are both worse than P on COCO-1000 content-token NLL, +0.141 [+0.115, +0.167] and +0.258 [+0.229, +0.287] nats, so the owner's table reads 'early reading is needed'; A keeps 0.53 [0.48, 0.59] of G and M 0.19 [0.12, 0.25], against P's 0.945."
# The TL;DR `sync` keeps at the top of the Linear issue, in plain words a researcher reads in 15 seconds: numbers with their interval, no job ids or internal arm names (docs/experiment-workflow.md#the-tldr).
# question defaults to the question above; fill answer and meaning with the results; needs_decision names the decision the captain must make (sync labels the issue needs-decision while it is set) and is emptied once decided.
# progress and eta extend the Status line while it runs (sync counts Slurm jobs itself); setup is the key configuration at a glance, one row per setting.
tldr:
  question: The native model run twice (encode the image, then read the encoded rows again as plain tokens) closes 94.5% of the gap to the separate-tower model on COCO caption likelihood. Is that because its lower language layers process the encoded image again, or because text reads the image from the first layer on?
  answer: "Mostly the early reading. Trained the same way, a copy whose caption text cannot read the image in the lower half closes 53% [48, 59] of the gap instead of 94.5%, 0.14 nats per content token worse than the full model. A copy that also skips the lower half's processing of the image closes 19% [12, 25], 0.26 nats worse. Both differences are far outside the 0.012-nat margin."
  meaning: "Of the owner's table, the row 'early reading is needed' holds: most of the two-pass model's caption gain needs text to read the encoded image from the first layers, and the lower layers' processing of the image adds a further part when text cannot read early. The choice benchmarks disagree: both copies match or beat the full model on POPE yes/no questions and ImageNet zero-shot, so the early reading pays off in caption likelihood, not in those choices. Judged caption quality, paired over the same 300 images, leans the same way but more weakly: the copy that also skips the lower half's processing writes captions 3.3 points [0.8, 5.9] less precise than the full model's, while the other copy's coverage matches the full model's and its precision, 2.4 points lower [-0.1, 5.1], is unresolved."
  needs_decision:
  progress:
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

### What ran

Seed trained both arms on merlin at `commit` (code identical to `3805b474` outside `experiments/`), seed 42, 4 H100 per run, 22,667 steps each, after the owner asked for the formal runs to start directly; seed's records are in the Log and under `setup/`.
Both runs consumed exactly P's tokens and samples (783,757,445 input tokens and 1,279,113 samples at step 22,667, as in P's `trainer_state.json`), so the data and order match P's.
Training took 5.74 h (A) and 5.79 h (M) against P's 4.99 h on the same slice shape (median step 0.782 s and 0.790 s against 0.752 s), at P's peak memory (40.8-40.9 GiB).
Seed then ran each arm's tier-A evaluation and one CAPEval judge pass, and returned the milestone and final checkpoints to Azure (`results/seed-delivery-progress-20261113/<arm>/checkpoints.json`).

On Tillicum, the two final checkpoints were fetched and sha256-verified against those records, and scored on MIG slices under `normal` QoS from the frozen copy of `3805b474` (`git archive`, `.venv` linked to the `small-vlm-t214` venv) with the SMA-65 readout's `score.sh` and this directory's `sink_check.sh`:

```bash
# login node: final checkpoints (AZURE_SAS_TOKEN from the runners vault through vlm_load_secrets, never in argv)
REPO=$PWD bash -c 'source devtools/cluster_env.sh && vlm_load_secrets AZURE_SAS_TOKEN &&
  .venv/bin/python -I experiments/2026-11-10-p-early-read-arms/fetch_final.py $REPO/devtools $S/ckpt'
# MIG slices; S=/gpfs/scrubbed/jiawei/svlm-p-early-read-arms, C=$S/code-3805b474, from a login shell (Lmod)
cd $C && export REPO=$C OUT_ROOT=$S/eval VLM_LOG_DIR=$S/logs
SC=experiments/2026-11-10-sma65-tillicum-readout/score.sh SK=experiments/2026-11-10-p-early-read-arms/sink_check.sh
devtools/submit.sh eval --time=02:00:00 $SC n-twopass-cut14-s42-twopass $A two_pass <sha> coco,recap,imagenet      # 463179
devtools/submit.sh eval --time=01:30:00 $SC n-twopass-cut14-s42-twopass $A two_pass <sha> pope_sc                  # 463180
devtools/submit.sh eval --time=00:40:00 $SK n-twopass-cut14-s42-twopass $A <sha> $S/eval-sink                      # 463181
devtools/submit.sh eval --time=02:00:00 $SC n-twopass-insert14-s42-twopass $M two_pass <sha> coco,recap,imagenet   # 463185
devtools/submit.sh eval --time=01:30:00 $SC n-twopass-insert14-s42-twopass $M two_pass <sha> pope_sc               # 463186
devtools/submit.sh eval --time=00:40:00 $SK n-twopass-insert14-s42-twopass $M <sha> $S/eval-sink                   # 463187
# back in the worktree: rows into results/<arm>/, then the readout as a CPU job
for ARM in n-twopass-cut14-s42-twopass n-twopass-insert14-s42-twopass; do
  experiments/2026-11-10-p-early-read-arms/collect.sh $S/eval $ARM
  uv run --no-sync python devtools/experiments.py collect 2026-11-10-p-early-read-arms $ARM $S/eval-sink/$ARM --into sink
done
devtools/submit.sh api --qos=debug --time=00:30:00 --cpus-per-task=2 --mem=16G --wrap \
  "PYTHONPATH=$PWD/src:$PWD/devtools uv run --no-sync python -u experiments/2026-11-10-p-early-read-arms/readout.py \
     --p-capeval $S/p-capeval/experiments/2026-11-07-twopass-reader/results/n-twopass-s42-twopass/judge"
```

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

**A is bad and M is bad, so the owner's table reads "early reading is needed".**
Trained exactly as P, removing second-pass text->image reads in layers 1-14 (A) costs 0.141 [0.115, 0.167] nats of COCO-1000 content-token NLL against P, and also skipping layers 1-14 for the image rows (M) costs 0.258 [0.229, 0.287]; both are far outside the 0.012-nat margin and far from the 0.03-nat zone where cluster or seed variation could move the verdict.
Neither is all of the gain, though: A still closes 0.531 [0.475, 0.588] of G and M 0.188 [0.124, 0.250], against P's 0.945 [0.913, 0.977].

Every number is from `results/readout.md` (`results/readout.json`), computed by `readout.py` from Tillicum's rows of the two returned final checkpoints (`results/<arm>-s42-twopass/`) and the SMA-65 readout's committed rows for P, N-dist and X-dist, with paired bootstrap 95% CIs over images (POPE: image clusters; SugarCrepe: pairs).
One seed per arm, so the intervals cover image resampling, not training-seed variation.

| A    | M    | Reading                                                                        | Here                                                                                                       |
| ---- | ---- | ------------------------------------------------------------------------------ | ---------------------------------------------------------------------------------------------------------- |
| good | bad  | the lower layers' processing of the image rows is needed, early reading is not | SugarCrepe alone points near here (A −0.008 unresolved, M −0.032 worse)                                    |
| bad  | bad  | **early reading is needed**                                                    | **holds on the primary measure**, and on caption-token NLL, both shuffled gaps and ReCap-256               |
| good | good | neither is needed: the image only has to be in place before layer 15           | POPE AUROC image-only (both better than P) and ImageNet-100 period-free (both match P) would read this row |
| bad  | good | outside the owner's table                                                      | no measurement                                                                                             |

### Scores and contrasts

| Measurement (margin)                   | N-dist | X-dist |      P |      A |      M | A − P                              | M − P                           | M − A                              |
| -------------------------------------- | -----: | -----: | -----: | -----: | -----: | ---------------------------------- | ------------------------------- | ---------------------------------- |
| COCO-1000 content-token NLL (0.012)    | 4.6743 | 4.3339 | 4.3527 | 4.4937 | 4.6102 | +0.141 [+0.115, +0.167] worse      | +0.258 [+0.229, +0.287] worse   | +0.117 [+0.099, +0.135] worse      |
| COCO-1000 caption-token NLL (0.012)    | 4.8627 | 4.5656 | 4.5731 | 4.6979 | 4.8084 | +0.125 [+0.098, +0.151] worse      | +0.235 [+0.206, +0.265] worse   | +0.111 [+0.094, +0.127] worse      |
| COCO-1000 content shuffled gap (0.012) | 0.8175 | 1.2258 | 1.1942 | 1.1250 | 1.0678 | −0.069 [−0.094, −0.044] worse      | −0.126 [−0.154, −0.099] worse   | −0.057 [−0.077, −0.037] worse      |
| ReCap-256 NLL (0.003)                  | 1.3944 | 1.3642 | 1.3638 | 1.3698 | 1.3743 | +0.006 [+0.005, +0.007] worse      | +0.011 [+0.009, +0.012] worse   | +0.005 [+0.003, +0.006] worse      |
| POPE AUROC, image only (0.01)          | 0.6644 | 0.6650 | 0.6627 | 0.6830 | 0.6863 | +0.020 [+0.016, +0.025] better     | +0.024 [+0.019, +0.028] better  | +0.003 [−0.001, +0.007] matches    |
| POPE AUROC, image only, no period      | 0.7030 | 0.7217 | 0.7214 | 0.7241 | 0.7277 | +0.003 [−0.000, +0.006] matches    | +0.006 [+0.002, +0.011] matches | +0.004 [−0.000, +0.007] matches    |
| SugarCrepe pooled (0.01)               | 0.7568 | 0.7924 | 0.7972 | 0.7894 | 0.7651 | −0.008 [−0.015, −0.001] unresolved | −0.032 [−0.039, −0.025] worse   | −0.024 [−0.030, −0.019] worse      |
| SugarCrepe pooled, no period           | 0.7211 | 0.7524 | 0.7566 | 0.7504 | 0.7332 | −0.006 [−0.013, +0.000] unresolved | −0.023 [−0.030, −0.017] worse   | −0.017 [−0.023, −0.012] worse      |
| ImageNet-100 period-free (0.02)        |  0.180 |  0.293 |  0.268 |  0.284 |  0.278 | +0.016 [+0.001, +0.031] matches    | +0.010 [−0.006, +0.026] matches | −0.006 [−0.021, +0.008] unresolved |

Shares of G, (arm − N-dist) / (X-dist − N-dist), on the same draws:

| Measurement                    | P                    | A                    | M                    |
| ------------------------------ | -------------------- | -------------------- | -------------------- |
| COCO-1000 content-token NLL    | 0.945 [0.913, 0.977] | 0.531 [0.475, 0.588] | 0.188 [0.124, 0.250] |
| COCO-1000 caption-token NLL    | 0.975 [0.940, 1.011] | 0.555 [0.493, 0.621] | 0.183 [0.114, 0.251] |
| COCO-1000 content shuffled gap | 0.922 [0.887, 0.959] | 0.753 [0.697, 0.813] | 0.613 [0.552, 0.674] |
| ReCap-256 NLL                  | 1.015 [0.981, 1.050] | 0.816 [0.773, 0.861] | 0.665 [0.623, 0.709] |
| SugarCrepe pooled              | 1.134 [1.000, 1.304] | 0.914 [0.749, 1.118] | 0.235 [0.055, 0.396] |
| ImageNet-100 period-free       | 0.779 [0.659, 0.898] | 0.920 [0.795, 1.056] | 0.867 [0.737, 1.010] |

### What the numbers say

- **Early reading carries most of P's caption gain.**
    P's gain over N-dist on content-token NLL is 0.322 nats; A keeps 0.181 of it (0.562 [0.504, 0.621] of P's gain), so removing (ii) alone costs 44% of the gain.
    Both arms are still better than N-dist (A −0.181 [−0.202, −0.159], M −0.064 [−0.087, −0.041]), and both are worse than X-dist.
- **The lower layers' processing matters too, once text cannot read early.**
    M − A, +0.117 [+0.099, +0.135], is a further 36% of P's gain.
    It is an upper bound on what (i) is worth without (ii), since M's image rows also enter layer 15 as RMS-rescaled second-pass inputs that layers 15-28 must learn to read, not as rows processed by layers 1-14.
    So the lower layers' processing is worth something, but the row that says it is needed and early reading is not ("good, bad") fails on its A side.
- **The image only being in place before layer 15 is worth a fifth of P's gain** (M's 0.199 [0.131, 0.264] of it), not all of it, as the "good, good" row would have said.
- **The gap sits where the image matters most per token.**
    On ReCap-256, the training distribution of long captions, A and M stay within 0.006 and 0.011 nats of P (0.82 and 0.67 of G), and their training two-pass CE ends 0.007 and 0.011 nats above P's (figure below); on COCO-1000's short captions, where each content token leans on the image (a shuffled gap of 1.19 nats against ReCap's 0.30), the deficit is 0.14 and 0.26.
- **The choice benchmarks disagree with the primary verdict.**
    On POPE AUROC image-only, A and M beat P by 0.020 and 0.024 (and X-dist by 0.018 and 0.021), but that gain is in the form with the closing period: without it both match P.
    On ImageNet-100 period-free both match P (and are unresolved against X-dist); in the committed form both beat P by 0.05.
    On SugarCrepe, A is unresolved against P and M is worse.
    So on the benchmark set B, A and M are each good on two of the three likelihood benchmarks, which by majority would read the "good, good" row; the caption measures, where P's gain was measured and which the decision rule reads, say "bad, bad".
    A's gray-referenced POPE AUROC also drops to 0.600 (−0.062 against P), while M's matches P's; the readout reports it without a reading.

### Sink check result

| Arm | Content-token own | Swapped sink − own, content | Swapped sink − own, caption |
| --- | ----------------: | --------------------------- | --------------------------- |
| P   |            4.3527 | +0.0002 [−0.0010, +0.0014]  | −0.0002 [−0.0014, +0.0010]  |
| A   |            4.4937 | +0.0087 [−0.0017, +0.0192]  | −0.0025 [−0.0124, +0.0077]  |
| M   |            4.6102 | +0.0090 [−0.0056, +0.0235]  | −0.0019 [−0.0154, +0.0116]  |

Replacing the readable sink row with the shuffled donor's moves A's and M's content-token NLL by under 0.01 nats, with intervals that include zero and end below 0.024, against a deficit to P of 0.14 and 0.26.
Trained text did learn to lean on the sink a little more than P's (+0.0002), but the sink is not a channel that rescues early reading, so keeping it readable does not weaken the "bad, bad" reading.

### Same scores on both clusters

Tillicum's scores of the returned checkpoints equal seed's `tier_a.json` for the same checkpoints to every digit on COCO-1000 (both NLLs and gaps), POPE, SugarCrepe and ImageNet-100, and within 5e-8 on ReCap-256 (`readout.md`, Cluster anchor).
The arms trained on merlin like P and every comparator, on P's data in P's order (identical tokens and samples seen at step 22,667), so A − P and M − P carry no cluster difference.

### Training

![Two-pass caption CE of P, A and M, and the differences from P](figures/training-ce.png)

`training_curves.py` draws the two-pass caption CE from each final checkpoint's `trainer_state.json` (P's is the SMA-65 return).
Both arms start far below P's two-pass read shock (step-1 CE 8.35 and 8.21 against 12.36, as on Tillicum's smoke) and sit just above P from the first thousand steps on, ending 0.007 (A) and 0.011 (M) nats above P over the last 1,000 steps (1.3667 and 1.3715 against 1.3600).
Seed's W&B runs are not linked in this record.

### CAPEval, paired

C and P with their two-level intervals (images and judge passes); A and M have seed's one judge pass each (`results/<arm>-s42-twopass/judge/pass-1/`), P has its three seed-runner passes (SMA-65 branch), N-dist and X-dist their three SMA-64 Tillicum passes.

| Arm    | Passes | C                    | P                    | Looping captions | At the 2,048-token cap |
| ------ | -----: | -------------------- | -------------------- | ---------------: | ---------------------: |
| N-dist |      3 | 41.48 [39.13, 43.84] | 41.01 [38.11, 43.95] |                  |                        |
| X-dist |      3 | 46.79 [44.47, 49.14] | 45.56 [42.93, 48.21] |                  |                        |
| P      |      3 | 45.28 [43.00, 47.59] | 47.91 [45.23, 50.65] |           40/300 |                 27/300 |
| A      |      1 | 45.93 [43.24, 48.61] | 45.49 [42.62, 48.36] |           54/300 |                 35/300 |
| M      |      1 | 45.23 [42.85, 47.63] | 44.57 [41.86, 47.43] |           44/300 |                 34/300 |

Paired contrasts over the 300 images (`eval_stats`' two-level paired bootstrap), in pp, with SMA-64's verdict at the 2.0 pp margin:

| Contrast     | C                               | P                               |
| ------------ | ------------------------------- | ------------------------------- |
| A − P        | +0.65 [−1.78, +3.16] matches    | −2.42 [−5.05, +0.12] unresolved |
| M − P        | −0.05 [−2.45, +2.35] unresolved | −3.34 [−5.92, −0.77] worse      |
| M − A        | −0.70 [−3.36, +1.95] unresolved | −0.92 [−3.54, +1.79] unresolved |
| A − N-dist   | +4.45 [+1.77, +7.11] better     | +4.48 [+1.60, +7.38] better     |
| M − N-dist   | +3.75 [+1.46, +6.06] better     | +3.56 [+0.86, +6.33] better     |
| A − X-dist   | −0.85 [−3.25, +1.44] unresolved | −0.07 [−2.64, +2.52] unresolved |
| M − X-dist   | −1.55 [−3.74, +0.61] unresolved | −0.99 [−3.20, +1.32] unresolved |

CAPEval does not change the reading: M's precision is worse than P's at the margin, which agrees with "bad" for M, and A's precision is 2.4 pp below P's but unresolved, with its coverage matching P's, so for A CAPEval is weaker evidence than the caption likelihood and does not contradict it.
Both arms beat N-dist on C and P and are unresolved against X-dist, and M − A is unresolved on both, so CAPEval does not resolve the price of the lower layers' processing that M − A measures on the NLLs.
The A and M passes are one judge pass each against P's three; the judge-pass noise is in the two-level intervals.
The two verdict files are seed's ([PR 116](https://github.com/leo1oel/small-vlm/pull/116), branch `docs/seed-azure-closeout-20261112`), copied with their judge metadata, and their sha256 equal seed's `judge-validation.json` records (verdicts `c2806ede…` for A, `f3fbec06…` for M).

### Caveats

- One seed per arm, as every comparator.
- Seed started the formal runs directly at the owner's request, without its complete smoke gate, and the new arms have no merlin step-1 anchor (Log); the identical tokens and samples seen, the step-1 CEs matching Tillicum's smoke pattern, and the exact score reproduction on Tillicum are the checks that remain.
- M − A also contains M's insertion choice (RMS-matched second-pass inputs at layer 15, no new parameters), so it is not a clean price for (i).
- CAPEval has one judge pass per new arm (the owner's rule), against three for P, N-dist and X-dist.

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

### Seed HDFS input route (2026-11-12)

The owner requested direct HDFS training-data reads without a standalone GPU benchmark. The [deployed a03 operational route](setup/merlin-hdfs-direct-a03/README.md) keeps the scientific commit and complete original dataset identity unchanged. The CPU mirror and subsequent training remain gated; current a02 worker copies are preserved. This record does not mark training or Azure delivery complete.

### Seed HDFS mount recovery (2026-11-12)

The old a02 jobs ended during staging, and the first CPU HDFS mirror failed at its mount-type check before copying data. The [isolated a04 recovery](setup/merlin-hdfs-direct-a04/README.md) records actual mount metadata and verifies the HDFS namespace through independent CLI readback. The fresh CPU-only production mirror failed before its worker-start receipt; detailed startup cause is unavailable. HDFS-backed GPU training and artifact delivery remain outstanding.

### Active HDFS devbox mirror (2026-11-12)

The [a07 direct-read handoff](setup/merlin-hdfs-direct-a07/README.md) is deployed, and the CPU mirror is now copying and fully verifying the original corpus on HDFS. The finite queue will submit the prescribed smoke and smoke-gated formal jobs after the complete dataset receipt. HDFS GPU training and Azure artifact closeout remain outstanding.

- 2026-11-12: the [finite Seed closeout continuation](setup/merlin-closeout-continuation-a01/README.md) is running. It waits for actual full smoke and 22,667-step formal receipts, then performs the prescribed final evaluation, one CAPEval pass, five-checkpoint model return, full output census and CPU archive delivery. Seventeen CPU fixtures passed. All scientific settings are unchanged; HDFS transfer, running workers, completed results and verified Azure delivery remain distinct states.

- 2026-11-12: [HDFS active-input migration](setup/hdfs-active-inputs-a01/README.md) adds the model/runtime/evaluation source mirror and bounded 16-reader CPU preparation. The GPU route is deployed but awaits complete input receipts and the original smoke gate; full delivery remains pending.

- 2026-11-13: [Native HDFS and 64-reader continuation](setup/hdfs-native-64-20261113/README.md) preserves verified data and records terminal mount failures, CPU checks and gated continuation. No scientific scope or GPU allocation increase.

- 2026-11-13: [Metadata-only HDFS startup and original GPU smoke submission](setup/hdfs-fast-start-20261113/README.md); original science unchanged.

- 2026-11-13: [Complete HDFS input readiness and a08 continuation](setup/hdfs-ready-resume-20261113/README.md), with original scope and per-job GPU allocation preserved.

- 2026-11-13: the owner explicitly requested direct formal training and removal of the historical host/GPU UUID blacklist. 2 original formal arm(s) are submitted at the approved science commit, seed 42, four H100s each and 22,667 steps. The complete smoke gate is not claimed as passed; the new SMA67 arms have no prior measured step-1 anchor. Runtime hardware capability and finite-metric checks remain. [Exact launch policy, configs and native receipts](setup/merlin-direct-formal-a11/launch-status.json). Evaluation and full Azure delivery remain required.

### Seed delivery progress — 2026-11-13

Both prescribed arms completed training, the final GPU evaluation and one 300-image CAPEval judge pass. All ten retained model checkpoints / 100 files have full Azure byte/SHA verification. The complete output/recovery archive is still in progress; this snapshot does not mark overall Seed delivery complete.

| Arm                | COCO content-token NLL | COCO caption-token NLL | CAPEval C | CAPEval P |
| ------------------ | ---------------------: | ---------------------: | --------: | --------: |
| n-twopass-cut14    |               4.493702 |               4.697886 |   45.9338 |   45.4903 |
| n-twopass-insert14 |               4.610229 |               4.808441 |   45.2322 |   44.5708 |

[Bound result and model-delivery receipts](results/seed-delivery-progress-20261113/status.json). Model paths: [Arm A](results/seed-delivery-progress-20261113/n-twopass-cut14/checkpoints.json), [Arm M](results/seed-delivery-progress-20261113/n-twopass-insert14/checkpoints.json). Separate Tillicum readout and scientific decision rules retain their existing ownership.

- 2026-11-13: seed's smoke `57ade2be3b0d0f7d` moved here from `jobs:`; the formal runs started without its complete gate (above), and `jobs:` now lists seed's two trainings, two evaluations and two judge passes.

- 2026-11-13: on Tillicum, both final checkpoints fetched and sha256-verified from seed's return records (`fetch_final.py`), scored on MIG slices (jobs 463179-463181 for A, 463185-463187 for M, all completed, 3.3 MIG-h), collected into `results/<arm>-s42-twopass/` (`collect.sh`, restored from `3805b474`, and `experiments.py collect --into sink`), and read out by CPU job 463274 (`readout.py`, extended with the sink check, the cluster anchor and seed's unpaired CAPEval summaries); figure from `training_curves.py`. Status moved to `results` by hand, since the runner is off Slurm. Seed's per-image CAPEval verdicts were requested for the paired CAPEval comparison.

- 2026-11-13: seed's per-image CAPEval verdicts for A and M ([PR 116](https://github.com/leo1oel/small-vlm/pull/116)) copied into `results/<arm>-s42-twopass/judge/pass-1/` with their judge metadata, sha256 checked against seed's `judge-validation.json`, and `readout.py --p-capeval <P's SMA-65 judge passes>` rerun as CPU job 463704 (debug QoS); every non-CAPEval number in `readout.json` is unchanged, and the CAPEval contrasts are now paired.
