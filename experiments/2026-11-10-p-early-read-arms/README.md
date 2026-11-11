---
id: 2026-11-10-p-early-read-arms
title: "P's early-read split, trained: Arm A (no second-pass text->image reads in layers 1-14) and Arm M (second-pass image rows inserted at layer 15)"
# proposed -> approved -> running -> results -> done, or abandoned (docs/experiment-workflow.md)
status: running
owner: firstmate (svlm-p-early-read-arms)
# The agent that launches it once approved. The runner:<name> label on the Linear issue wins over this field; empty means tillicum, the captain's own agent (docs/experiment-workflow.md#runners).
runner: tillicum
question: Trained exactly as P, does the native two-pass model keep P's gain over N-dist when its second-pass text cannot read the image in layers 1-14 (A), and when the image rows also skip those layers and enter at layer 15 (M), and so which row of the owner's reading table holds?
pr: https://github.com/leo1oel/small-vlm/pull/112
# Linear issue (e.g. SMA-12) where the captain discusses and approves; `new --from-linear`, `new --create-linear` or `link` fills it.
linear:
branch: fm/svlm-p-early-read-arms
# Full SHA the jobs run, recorded at approval. Later commits may only touch experiments/.
commit: 3805b47457f705670f96f5b5abf69e5a982389d6
config: exp-campaign-n-twopass-cut14 (A), exp-campaign-n-twopass-insert14 (M)
launcher: devtools/campaign.py submit <n-twopass-cut14|n-twopass-insert14> --size 0.6b --seed 42 --no-eval, then SELF_DISTILL_PATH=two_pass PASSES=1 devtools/eval_tier_a.sh per final checkpoint, experiments/2026-11-10-p-early-read-arms/sink_check.sh, and readout.py
# The cluster profile the jobs run on (docs/clusters/<name>.md); required once launched.
cluster: tillicum
# Absolute path on the runner's cluster, normally $VLM_RUNS_ROOT/<id>.
output_root: /gpfs/scrubbed/jiawei/svlm-p-early-read-arms/2026-11-10-p-early-read-arms
gpu_budget: 2 jobs x 4 H200 x about 4.5 h, about 36 GPU-h for training (one seed per arm; 0.60 s per step measured at the per-GPU shape), plus 0.2 H200-hours of smoke and about 1.5 full-H200 hours of MIG-slice scoring, captioning and the sink check, and 2 CAPEval judge passes as CPU jobs
# The Slurm jobs (or, off Slurm, launch ids) whose completion finishes the run; move superseded jobs to the Log.
jobs:
  - {id: 448282, arm: all, kind: smoke}
  - {id: 448286, arm: n-twopass-s42-twopass, kind: smoke}
  - {id: 448506, arm: n-twopass-cut14, kind: train}
  - {id: 448507, arm: n-twopass-insert14, kind: train}
  - {id: 448589, arm: n-twopass-cut14, kind: eval}
  - {id: 448590, arm: n-twopass-cut14, kind: eval}
  - {id: 448591, arm: n-twopass-cut14, kind: judge}
  - {id: 448592, arm: n-twopass-cut14, kind: eval}
  - {id: 448593, arm: n-twopass-insert14, kind: eval}
  - {id: 448594, arm: n-twopass-insert14, kind: eval}
  - {id: 448595, arm: n-twopass-insert14, kind: judge}
  - {id: 448596, arm: n-twopass-insert14, kind: eval}
result: # one line, filled at the results stage
# The TL;DR `sync` keeps at the top of the Linear issue, in plain words a researcher reads in 15 seconds: numbers with their interval, no job ids or internal arm names (docs/experiment-workflow.md#the-tldr).
# question defaults to the question above; fill answer and meaning with the results; needs_decision names the decision the captain must make (sync labels the issue needs-decision while it is set) and is emptied once decided.
# progress and eta extend the Status line while it runs (sync counts Slurm jobs itself); setup is the key configuration at a glance, one row per setting.
tldr:
  question: The native model run twice (encode the image, then read the encoded rows again as plain tokens) closes 94.5% of the gap to the separate-tower model on COCO caption likelihood. Is that because its lower language layers process the encoded image again, or because text reads the image from the first layer on?
  answer:
  meaning:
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
    Compute: Tillicum, 4 H200 per run, about 36 GPU-h training; P and the comparators trained on merlin (4 H100)
# Checkpoints the runner uploads to Azure for later analysis (devtools/checkpoint_return.py): always the final one of every run, plus these steps; optimizer: true adds optimizer and resume state.
return_checkpoints: {steps: [], optimizer: false}
# W&B (project small-vlm, group = id; runs are named <id>/<arm>): `experiments.py wandb <id>` and `sync` fill runs with each arm's run URL; report is an optional W&B report URL.
wandb:
  runs: {}
  report:
---

# P's early-read split, trained: Arm A and Arm M

P is SMA-65's `n-twopass` (<https://github.com/leo1oel/small-vlm/pull/101>): S-own's two passes over the same native weights, trained on the two-pass caption CE alone.
On Tillicum it closes 0.945 [0.913, 0.977] of G, the N-dist to X-dist gap in COCO-1000 content-token NLL (`experiments/2026-11-10-sma65-tillicum-readout`).
This experiment trains two controls of P that remove one of the two things its second pass does below the middle of the stack, to say which one the gain needs.
It is a firstmate task opened as a direct PR with no Linear issue.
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
| Data and order         | encoder-recap-clean-v1 (Tillicum's local copy), seed 42 (`stream_seed_offset` 0), P's sample order                                                             |
| Visual prior           | the ImageNet-distilled ARM-E Stage-1 `campaign-siglip2-naflex-imagenet-10ep-arm-e-attn-copy/checkpoint-12520`, transplanted into the LM                        |
| Second pass            | S-own's: its own RMSNorm gains and the residual GELU connector on the spliced rows (2.2M parameters)                                                           |
| Loss                   | the two-pass caption CE alone (`single_pass_ce: false`, `kl_weight: 0`)                                                                                        |
| Checkpoints            | milestones at 1k, 2.5k, 5k, 10k and 22,667 steps, kept in place on Tillicum scratch                                                                            |
| Environment            | cluster `tillicum`, the `small-vlm-t214` venv (torch 2.14.1, transformers 5.19.0), 4 H200 141 GB on one node per run                                           |

| Arm | Launcher arm / config                                    | Differs from                                                    | Parameters   |
| --- | -------------------------------------------------------- | --------------------------------------------------------------- | ------------ |
| A   | `n-twopass-cut14` / `exp-campaign-n-twopass-cut14`       | P by `self_distill.second_pass_text_image_cut_layers: 14` alone | P's (775.2M) |
| M   | `n-twopass-insert14` / `exp-campaign-n-twopass-insert14` | A by `self_distill.second_pass_image_insert_layer: 14` alone    | P's (775.2M) |

`tests/test_campaign.py::test_early_read_arms_differ_from_p_by_the_split_alone` checks those composed-config differences, and `tests/test_twopass_early_read.py` checks that each option off is P bit for bit (training loss and every gradient, both paths' logits, two-pass generation, no hooks left) and that each arm changes only what it claims.
One seed per arm, two new training runs.

### Confounds

- **Cluster.**
    P, N-dist and X-dist trained on merlin (4 H100 80 GB); A and M train on Tillicum (4 H200).
    All six final checkpoints are scored on Tillicum with the same scorers, and the arms' off path is P's code bit for bit at the same lock, data order and slice, but the workflow's fairness rule asks for a matched anchor run (P retrained on Tillicum, about 20 GPU-h), which this experiment does not include.
    A − P and M − P therefore carry hardware nondeterminism as well as single-seed variation; [the decision rule](#decision-rule) says when that matters.
- **No step-1 anchor.**
    A and M change the forward from step 1, so their step-1 losses cannot be checked against P's merlin value; the smoke's P reference run on the same Tillicum slice is the in-cluster comparison for their first steps.
- **The sink row** is readable by text in layers 1-14 in both arms ([The sink check](#the-sink-check)).
- **One seed per arm**, as every comparator.

## Run

Environment: cluster `tillicum` ([docs/clusters/tillicum.md](../../docs/clusters/tillicum.md)), venv `small-vlm-t214` (torch 2.14.1, transformers 5.19.0), 4 H200 141 GB per training run; scoring on H200 MIG 1g.18gb slices.
Every job runs a frozen copy of `commit` (`git archive` into `/gpfs/scrubbed/jiawei/svlm-p-early-read-arms/code-<sha>`, `.venv` linked to the shared venv, `COMMIT` holding the SHA), so edits to the branch never reach a running or requeued job.

```bash
S=/gpfs/scrubbed/jiawei/svlm-p-early-read-arms; C=$S/code-<sha>; ID=2026-11-10-p-early-read-arms
# smoke: P (reference), A and M, 300 steps each on one H200 under debug QoS, one allocation
REPO=$C VLM_RUNS_ROOT=$S VLM_EXPERIMENT=$ID devtools/submit.sh slice --gpus=h200:1 --cpus-per-task=8 \
  --mem=120G --qos=debug --time=00:59:00 --job-name=p-early-read-smoke experiments/$ID/smoke.sh 300
# training, from $C at `commit`; a run past its wall time saves, stops and requeues itself
for ARM in n-twopass-cut14 n-twopass-insert14; do
  REPO=$C VLM_RUNS_ROOT=$S VLM_EXPERIMENT=$ID VLM_ARM=$ARM VLM_GIT_COMMIT=<sha> \
    uv run --no-sync python devtools/campaign.py submit $ARM --size 0.6b --seed 42 --no-eval \
    --sbatch=--time=08:00:00 --sbatch=--job-name=p-early-read-$ARM
done
```

Smoke check before approval: job 448282 (one H200 under debug QoS, code `22a628e6`, 10 min 44 s) trained P, A and M for 300 steps each through `devtools/train_campaign.slurm` at the one-GPU smoke slice (GA 2 x 8,000 tokens, the full runs' per-GPU work), on the same sample order, the Stage-1 transplant and the full schedule horizon, and saved `checkpoint-300`.
The saved `config.json` carries `self_distill_second_pass_text_image_cut_layers: 14` for A and M and `self_distill_second_pass_image_insert_layer: 14` for M.
Mean caption two-pass CE per 50-step window (step 1 first):

| Arm | Step 1 |   1-50 | 51-100 | 101-150 | 151-200 | 201-250 | 251-300 | Mean step | Peak memory |
| --- | -----: | -----: | -----: | ------: | ------: | ------: | ------: | --------: | ----------: |
| P   | 11.890 | 10.249 |  5.376 |   3.120 |   2.677 |   2.487 |   2.420 |   0.596 s |    37.8 GiB |
| A   |  8.881 |  7.142 |  3.196 |   2.668 |   2.534 |   2.422 |   2.380 |   0.598 s |    37.8 GiB |
| M   |  8.476 |  7.275 |  3.325 |   2.676 |   2.537 |   2.424 |   2.381 |   0.604 s |    37.8 GiB |

Both arms start below P's two-pass read shock (step-1 CE 8.9 and 8.5 against 11.9), since text no longer reads the freshly spliced image rows in the lower layers, and train at P's step time and memory.
At 0.60 s per step for the per-GPU work, a full run's 22,667 steps take about 4 h on 4 H200 before all-reduce, checkpoints and startup.
The sink check ran on P's final checkpoint as its harness test and reference (job 448286, 221 s on a MIG slice): swapping the sink row moves P's content-token NLL from 4.3527 to 4.3529, and the untouched shuffled condition reproduces the committed rows exactly.

## Expected outputs

- Checkpoints: `<output_root>/<arm>/0.6b/s42/cosine/checkpoint-{1000,2500,5000,10000,22667}`.
- Logs: `/gpfs/scrubbed/jiawei/svlm-p-early-read-arms/logs/%x-%j.out`.
- Evaluation outputs: `<output_root>/eval/<arm>/`, collected into `results/<arm>/` next to this file.
- `results/readout.json` and `results/readout.md`: every score, contrast, share of G and verdict.

## Evaluation plan

Both final checkpoints (step 22,667) are scored on their two-pass path, the path they train and run, with the committed scorers at `commit`:

- `SELF_DISTILL_PATH=two_pass PASSES=1 devtools/eval_tier_a.sh <checkpoint> <eval dir> --name <id>-<arm> --after <training job>`, the committed tier-A command, which submits the scores job (COCO-1000 caption-token and content-token NLL with the shuffled and blank conditions, ReCap-256 NLL and gap, and the likelihood suite: POPE and SugarCrepe with and without the closing period, ImageNet-100 zero-shot period-free and in its committed form), the CAPEval captions job, one judge pass, and the summary.
    One judge pass instead of three, since the comparators' three passes already carry the pass spread that the two-level bootstrap folds into every interval.
    `--after` chains each arm's evaluation to its training job, so the jobs are queued now and nothing waits on the runner; a self-requeued training job keeps its id, so the dependency still holds.
- `devtools/experiments.py collect 2026-11-10-p-early-read-arms <arm> <eval dir>` copies the rows into `results/<arm>/`, where `readout.py` reads them (`<arm>` is `n-twopass-cut14-s42-twopass` and `n-twopass-insert14-s42-twopass`, as the SMA-65 readout names its two-pass arms).
- `sink_check.sh` per arm on a MIG slice ([The sink check](#the-sink-check)).

The comparators are the committed Tillicum rows of `experiments/2026-11-10-sma65-tillicum-readout/results/` for P (`n-twopass-s42-twopass`), N-dist and X-dist (COCO-1000, ImageNet-100; POPE and SugarCrepe for P), with N-dist's and X-dist's POPE and SugarCrepe from paper-smallchecks and ReCap-256 from SMA-64, as that readout sources them.
CAPEval compares against P's seed-runner captions and judge passes (SMA-65 branch) and N-dist's and X-dist's SMA-64 Tillicum judge passes, with the judge-pass noise folded in.
`readout.py` (this directory, adapted from the SMA-65 readout's) draws one set of paired bootstrap resamples per measurement over the items every arm shares (10,000 over COCO images, ReCap images, SugarCrepe pairs or ImageNet images; 2,000 over POPE's 500 image clusters; seed 20261014), so every contrast and share of G is on the same draws.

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

`sink_check.py` (run by `sink_check.sh` on a MIG slice) rescores COCO-1000 with the "correct" condition's second-pass input sink row replaced by the one the shuffled condition's donor image gives (the donor is resized to the image, so the layouts match), so the sink still works but carries another image; everything else is `paper_heldout_score.py` unchanged.
The change in content-token NLL against the arm's own committed rows measures the image information that reaches text through the sink.
P's is +0.0002 nats (Run); if A's or M's is much larger, the sink became a channel in training and the "no early reading" reading is weakened by that much, which the Results say.

## Results

Filled at the results stage.

## Log

- 2026-11-10: spec, the two options, their tests and configs (`tests/test_twopass_early_read.py` and the affected two-pass, split, campaign and inference files: 389 passed, 7 CUDA-only skipped, CPU job 448228; with the decode-step cut removed, the cached-generation test fails in all four cases, job 448238).
- 2026-11-10: smoke 448242 failed in 3 s before training: the submitting shell had no Lmod `MODULEPATH`, so the job could not load `gcc/13.4.0 cuda/13.0.0`; resubmitted from a login shell as 448282, which completed (Run).
- 2026-11-10: sink check on P's final checkpoint, job 448286 (Run).
- 2026-11-11: proposed on <https://github.com/leo1oel/small-vlm/pull/112>.
- 2026-11-11: each arm's tier-A evaluation, CAPEval judge pass and summary queued behind its training job (448589-448592 for A, 448593-448596 for M), so no step waits on the runner. Slurm's backfill estimate puts the training starts at 2026-11-14 behind 408 pending jobs on `gpu-h200`.
- 2026-11-11: both full runs submitted from the frozen checkout at `3805b474` (jobs 448506 Arm A, 448507 Arm M), 4 H200 each under `normal` QoS with an 8 h limit; the approval to train both arms is the captain's, quoted above and relayed by firstmate.
