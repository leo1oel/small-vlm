---
id: 2026-11-09-image-message-dla
title: Direct logit attribution of the image message, how usable the image read is to text in N-dist, S-own two-pass, X-dist and R-SEP
# proposed -> approved -> running -> results -> done, or abandoned (docs/experiment-workflow.md)
status: results
owner: firstmate (svlm-image-message-dla)
# The agent that launches it once approved. The runner:<name> label on the Linear issue wins over this field; empty means tillicum, the captain's own agent (docs/experiment-workflow.md#runners).
runner: tillicum
question: Per unit of message written into the text residual stream, does the native single pass's image message carry less image-specific evidence for the correct next caption token than the two-pass path's and the tower's, and does R-SEP's separate softmax change that?
pr: https://github.com/leo1oel/small-vlm/pull/106
# Linear issue (e.g. SMA-12) where the captain discusses and approves; `new --from-linear`, `new --create-linear` or `link` fills it.
linear:
branch: fm/svlm-image-message-dla
# Full SHA the jobs run, recorded at approval. Later commits may only touch experiments/.
commit: 2924176d61dcc59c173a4c6bc172d476327b9b4e
config: none (evaluation only; existing final checkpoints of SMA-58, SMA-59, SMA-60 and the SMA-64 X-dist copy)
launcher: devtools/caption_image_message_dla.py score per model (via experiments/2026-11-09-image-message-dla/score.sh), then devtools/caption_image_message_dla.py summarize
# The cluster profile the jobs run on (docs/clusters/<name>.md); required once launched.
cluster: tillicum
# Absolute path on the runner's cluster, normally $VLM_RUNS_ROOT/<id>.
output_root: /gpfs/scrubbed/jiawei/svlm-image-message-dla
gpu_budget: no training; four scoring runs and five test or smoke jobs on H200 MIG 1g.18gb slices, 0.29 slice-hours measured (about 0.04 full-H200 hours); the summary is numpy on the login node
# The Slurm jobs (or, off Slurm, launch ids) whose completion finishes the run; move superseded jobs to the Log.
jobs:
  - {id: 441653, arm: tests-and-lint, kind: smoke}
  - {id: 441660, arm: n-dist-s42, kind: eval}
  - {id: 441661, arm: n-selfdistill-own-s42-twopass, kind: eval}
  - {id: 441662, arm: x-dist-s42, kind: eval}
  - {id: 441663, arm: n-reader-sep-s42, kind: eval}
result: "Yes: per unit of message written, N-dist's image message adds 1.62 [1.54, 1.71] nats of image-specific correct-token logit per content token against 2.80 for the two-pass path and 2.75 for X-dist, which are equal within 0.05; R-SEP writes a message almost as large as X-dist's but only as usable per unit as N-dist's (1.88)."
# The TL;DR `sync` keeps at the top of the Linear issue, in plain words a researcher reads in 15 seconds: numbers with their interval, no job ids or internal arm names (docs/experiment-workflow.md#the-tldr).
tldr:
  question: When text reads the image, how much of what the image read writes into text directly raises the correct next caption word, per unit written, in the native model, its two-pass path, the separate-tower model and the separate-softmax reader?
  answer: "The native single pass's image message is about 40% less usable per unit written than the tower's or the two-pass path's (1.62 vs 2.75-2.80 nats per unit, image-specific, COCO content tokens), and those two are equally usable per unit; the tower's remaining lead over the two-pass path is the size of its message (0.46 vs 0.31). The separate image softmax makes the native model's message 74% larger but barely more usable per unit (1.88)."
  meaning: "What the native model's text reads from the image is less usable for naming the caption's words, beyond being small: serial composition fixes the usability, while a separate read normalization only adds amount. This supports wording the mechanism section as 'the native read is both diluted and less language-ready', with R-SEP fixing the first and the two-pass path the second."
  needs_decision:
  progress: "all jobs done"
  eta:
  setup:
    Checkpoints: final checkpoints (22,667 steps, seed 42) of the native baseline, its self-distilled own-teacher model on the two-pass path, the separate-tower baseline, and the separate-softmax reader; no training
    Measurement: every layer's attention output at caption text queries split into image, first-position and text parts, projected onto the correct target through the final norm linearized at the actual residual; once with the correct image and once with a mismatched image
    Data: COCO-1000 held-out captions, 9,777 content tokens (10,777 caption tokens)
    Statistics: paired image bootstrap, 10,000 draws, 95% intervals
    Compute: Tillicum, H200 MIG slices, 0.29 slice-hours
return_checkpoints: {steps: [], optimizer: false}
wandb:
  runs: {}
  report:
---

# Direct logit attribution of the image message: how usable the image read is to text

A firstmate task for the paper's mechanism section, opened as a direct PR with no Linear issue: it trains nothing and spent 0.29 MIG slice-hours re-scoring existing checkpoints.
It adds one evaluation tool, `devtools/caption_image_message_dla.py`, with its test `tests/test_caption_image_message_dla.py`.

## Question and hypothesis

The thesis-evidence report (`/gpfs/projects/krishna/jiaweigu/firstmate/data/svlm-thesis-evidence/report.md` section 3) measured how much the text reads from the image: N-dist's text puts 6% of its attention on image keys on COCO, its image keys sit 5.20 nats below the text keys (two-pass +1.26, X-dist +1.53), and R-SEP, which removes that competition with a softmax of its own, recovers only about a quarter of the gap to X-dist.
The same report found N-dist's image rows class-readable at the depth text reads them (0.86-1.00 of their own peak), and its image message is not small.
So the remaining question is how usable the message is once it is read: of what the image read writes into a text position, how much pushes toward the correct next caption token.

Hypothesis: per unit written, the native single pass's image message carries less image-specific evidence for the correct token than the serial models' (X-dist, the two-pass path), and R-SEP, which changes how much is read and not what the rows encode, does not change that.

## Design

**Checkpoints** (sha256 of `model.safetensors` checked by `score.sh` before each run; the same files the committed COCO-1000 rows in `/gpfs/projects/krishna/jiaweigu/firstmate/data/svlm-content-token-rescore/evidence/` were scored on):

| Arm            | Checkpoint                                                                      | Pass scored                      |
| -------------- | ------------------------------------------------------------------------------- | -------------------------------- |
| N-dist         | `.../2026-10-24-route-selfdistill/n-dist-s42/checkpoint-22667`                  | single                           |
| S-own two-pass | `.../2026-10-31-selfdistill-own-teacher/n-selfdistill-own-s42/checkpoint-22667` | second pass of the two-pass path |
| X-dist         | `/gpfs/scrubbed/jiawei/svlm-twopass-bench/xdist-tillicum/checkpoint-22667`      | the LM                           |
| R-SEP          | `/gpfs/scrubbed/jiawei/svlm-rsep-diag/ckpt/n-reader-sep-s42/checkpoint-22667`   | single                           |

(`...` is `/gpfs/scrubbed/jiawei/svlm-twopass-bench/returned/seed`.)

**The image message.**
At every text position that predicts a caption target (every target after the first, which the last image row predicts), each layer's attention is rebuilt in fp32 from the checkpoint's own Q/K/V, norms, RoPE and live mask, through the committed scorer's forward (`attention_bridge_common.run_prepared_backbone`).
The layer's attention output splits into three writes through the layer's own output projection (text-route O; for R-SEP's separate image softmax, its `conditional_image_o_proj`):

- the image message, written from image keys other than the first sequence position;
- the first position's write, reported separately because it is an image row in every model here and the attention sink of the two-pass and X-dist reads (0.70 and 0.65 of text attention at L21, `results/summary.json` `layers.21.mass_sink`);
- the text part.

The capture checks at every layer that the three sum to the module's actual output (largest relative error over all queries and layers 0.006, bf16; `results/summary.json` `checks`).

**Direct logit attribution.**
A write `c` at a position contributes `dla(c) = (W_U[t] - mean_v W_U[v]) · (g ⊙ c) / rms(x)` to the correct-minus-mean logit of target `t`, with the final RMSNorm linearized at that position's actual final residual `x` (its own gain `g`, which on the two-pass path is the teacher's swapped-in final gain, and eps).
This is additive over writes and sums to the actual logit gap; the unit test checks that the input, every attention output and every MLP output add up to it exactly on tiny models of all four structures.
A second readout replaces the vocabulary mean by the model's own predicted expectation `p · W_U` (`d log p`, the first-order change in log p(t)).
The message size is `‖c‖ / ‖x‖`, the message as a fraction of the final residual, and "per unit" is the DLA divided by the size, both summed over the layers of a window and over tokens (a ratio of sums).

**Shuffled-image control.**
Each caption is scored again with its manifest donor image (the committed scorer's shuffled condition), and the same DLA is taken along the same correct targets.
Image-specific DLA is correct minus shuffled: a message can push toward generic caption words with any image, and this removes that part.
Per unit image-specific divides it by the correct-image message size.

**Token sets.**
Content tokens are the committed scorer's content targets after the first (every target before the last non-EOS target, 9,777 tokens); caption tokens add the last non-EOS target (10,777).
The tables below use content tokens; `results/summary.md` has both.

**Windows.**
All 28 layers (the total direct image effect), layers 1-14 and 15-28 (the halves of the thesis report's cuts), and layers 17-21, where every model's steepest suffix and prefix transitions sit (0.61-0.75 of depth, thesis report section 2).

**Statistics.**
Paired image bootstrap: 10,000 draws over the 1,000 images (seed 20261109), the same draws for every model and statistic, percentile 95% intervals for each ratio of sums and each model difference.
One training seed per checkpoint, so the intervals cover images, not training runs.

**Optional similarity.**
At the outputs of layers 7, 14 and 21, the mean cosine between image rows (position 0 excluded) and the text query rows, raw and with every dimension z-scored over the sample's positions.

## Run

```bash
# from a frozen copy of `commit` (git archive under $R/code/<commit>, .venv -> the small-vlm-t214 venv)
R=/gpfs/scrubbed/jiawei/svlm-image-message-dla
# unit tests and basedpyright on one MIG slice (441653; 441641 ran the tests alone, 441638 failed on a test fixture fixed before the commit)
python -m pytest -p no:cacheprovider tests/test_caption_image_message_dla.py
# per model (441660-441663): sbatch --account=video --qos=normal --partition=gpu-h200-mig --gpus=1 --cpus-per-task=1 --mem=30G --time=01:15:00
#   experiments/2026-11-09-image-message-dla/job.sh $R/code/<commit> experiments/2026-11-09-image-message-dla/score.sh <arm> <checkpoint> <single|two_pass> <sha256>
python -u devtools/caption_image_message_dla.py score <checkpoint> $R/out/<arm>.npz --self-distill-path <single|two_pass>
# summary (login node, numpy only)
python devtools/caption_image_message_dla.py summarize $R/summary \
  --run n-dist=$R/out/n-dist-s42.npz --run s-own-twopass=$R/out/n-selfdistill-own-s42-twopass.npz \
  --run x-dist=$R/out/x-dist-s42.npz --run r-sep=$R/out/n-reader-sep-s42.npz \
  --anchor <name>=<committed coco1000.json.gz> ... --pair x-dist s-own-twopass --pair r-sep s-own-twopass
```

Smoke check: 10 images each on S-own two-pass and R-SEP (441639, 441640) reproduced the committed per-caption NLL within 1e-5 nats before the full runs.

## Expected outputs

- `$R/out/<arm>.npz`: per query and layer, the 13 fields in `FIELDS` of the script, for the correct and the shuffled image, plus per-target NLLs and the checks (33 MB each, kept on scratch).
- `results/summary.json`: every number below, with its interval; `results/summary.md`: the same as tables, including the per-layer table and the caption-token set.

## Evaluation plan

Primary: per unit image-specific DLA over all layers, N-dist against the two-pass path and X-dist, and R-SEP against N-dist.
The hypothesis holds if N-dist's interval lies below both serial models' and R-SEP's difference to N-dist is small next to the serial models' differences.
The scorer must first reproduce the committed COCO-1000 per-caption NLLs of every model.

## Results

Every number is from `results/summary.json` (token set `content` unless named; key paths given in parentheses), computed from `$R/out/*.npz`.

**Anchor.**
On all 1,000 images and both image conditions, each model's per-caption NLL from the same forward matches the committed rows within 3.0e-5 nats on the content sum and exactly on the last and EOS targets (`checks.<model>.anchor`).
The linearized final norm reproduces the actual normed output within 0.5% (`max_norm_error`) and the actual logit gap within 0.07 nats (`max_identity_error`; the bf16 rounding of the norm output, against gaps of order 10 nats).

**Answer.**
Yes.
Per unit of message written, N-dist's image message carries 1.62 nats of image-specific correct-token logit, against 2.80 for the two-pass path and 2.75 for X-dist, so it is about 40% less usable.
The two-pass path's message is as usable per unit as the tower's (X-dist minus two-pass -0.05 [-0.09, -0.01]); what the tower still has is a larger message (0.46 vs 0.31 of the final residual, summed over layers).
R-SEP's separate softmax makes the native message 74% larger (0.41 vs 0.24), close to X-dist's, but leaves it nearly as unusable per unit as N-dist's (1.88, +0.26 [+0.19, +0.33] over N-dist).

**All layers, content tokens** (nats per token; `token_sets.content.models.<model>.windows.all`):

| Model          | DLA, correct image | DLA, shuffled image | Image-specific       | Message size (Σ ‖m‖/‖x‖) | Per unit, image-specific | Image-specific, d log p | Per unit, d log p | Sink, image-specific |
| -------------- | -----------------: | ------------------: | -------------------- | ------------------------ | ------------------------ | ----------------------: | ----------------: | -------------------: |
| N-dist         |              0.848 |               0.466 | 0.382 [0.360, 0.404] | 0.236 [0.233, 0.239]     | **1.62** [1.54, 1.71]    |                   0.292 |              1.24 |                0.001 |
| S-own two-pass |              1.733 |               0.868 | 0.866 [0.829, 0.903] | 0.309 [0.306, 0.313]     | **2.80** [2.70, 2.90]    |                   0.549 |              1.77 |                0.035 |
| X-dist         |              2.801 |               1.535 | 1.267 [1.219, 1.315] | 0.460 [0.455, 0.466]     | **2.75** [2.66, 2.84]    |                   0.696 |              1.51 |                0.052 |
| R-SEP          |              1.177 |               0.402 | 0.775 [0.740, 0.811] | 0.411 [0.407, 0.416]     | **1.88** [1.81, 1.96]    |                   0.534 |              1.30 |                0.031 |

**Paired differences, all layers** (`token_sets.content.differences.<pair>.all`; `mean:` keys are the vocabulary-mean readout, `logp:` the d log p readout):

| Difference              | Image-specific DLA      | Per unit, image-specific | Per unit, d log p    | Message size            |
| ----------------------- | ----------------------- | ------------------------ | -------------------- | ----------------------- |
| S-own two-pass - N-dist | +0.484 [+0.456, +0.513] | +1.18 [+1.10, +1.26]     | +0.54 [+0.43, +0.64] | +0.074 [+0.071, +0.076] |
| X-dist - N-dist         | +0.885 [+0.847, +0.923] | +1.13 [+1.06, +1.21]     | +0.27 [+0.18, +0.37] | +0.225 [+0.221, +0.229] |
| R-SEP - N-dist          | +0.393 [+0.365, +0.420] | +0.26 [+0.19, +0.33]     | +0.06 [-0.03, +0.14] | +0.176 [+0.173, +0.179] |
| X-dist - S-own two-pass | +0.401 [+0.382, +0.420] | -0.05 [-0.09, -0.01]     | -0.26 [-0.31, -0.22] | +0.151 [+0.149, +0.153] |
| R-SEP - S-own two-pass  | -0.091 [-0.115, -0.067] | -0.92 [-0.99, -0.85]     | -0.48 [-0.55, -0.41] | +0.102 [+0.099, +0.105] |

What follows from these:

1. **N-dist's message is the least usable per unit under both readouts.**
    Both serial models exceed it by 1.13-1.18 nats per unit on the vocabulary-mean readout and by 0.27-0.54 on d log p, with intervals well above zero.
    So the native model's smaller image benefit is not only a smaller read: what it reads is less language-ready.
1. **Serial composition fixes the usability; the tower's remaining lead is amount.**
    The two-pass path matches X-dist per unit on the mean readout (-0.05) and beats it on d log p (+0.26 for the two-pass path), while X-dist's message is half again as large (0.46 vs 0.31).
    This is the reading-side counterpart of the thesis report's section 4, where the residual two-pass-to-tower gap was traced to the encoding the second pass receives.
1. **The separate softmax adds amount, not usability.**
    R-SEP's message is 1.7x N-dist's and close to X-dist's, but per unit it gains only 0.26 on the mean readout and nothing resolvable on d log p (+0.06 [-0.03, +0.14]).
    That is why removing the competition recovers only part of the gap: R-SEP's text reads more of the same, less usable rows.
1. **About half of the raw DLA is not image-specific.**
    With a mismatched image the message still pushes the correct caption words by 0.40-1.54 nats per token (34-55% of the correct-image DLA), the generic caption prior a message from any photo carries; the shuffled control removes it, and every claim above uses the image-specific part.
1. **The first position carries almost no image-specific signal.**
    In the two-pass path and X-dist, where it is the attention sink, its image-specific DLA is 0.035 and 0.052 nats per token, 4% of the image message's (`sink_dla_mean_image_specific`).

**Where it is written.**
Layers 1-14 contribute at most 0.037 nats of image-specific DLA in any model (`windows.L1-14`), so the direct effect is written in the upper half (`windows.L15-28`: 0.375 N-dist, 0.837 two-pass, 1.230 X-dist, 0.770 R-SEP).
This is the direct effect only: early messages that later layers turn into usable features are not credited here, which is why the thesis report's cuts, a total-effect measure, find 45-52% of the serial models' image use in layers 1-14.
Per layer (`token_sets.content.models.<model>.layers.<l>.dla_img_specific`), N-dist writes its image-specific signal at a few layers, L18 (0.048), L21 (0.117), L22 (0.061), L27 (0.041) and L28 (0.099), and almost nothing at L23-26 (≤ 0.002 each); the two-pass path and X-dist write most of theirs at L21-27, peaking at L27 (0.288 and 0.377); R-SEP spreads its over L22-28 (0.062-0.120 each).
In the reading window L17-21 the ordering is the same, with per unit image-specific 2.17 N-dist, 2.77 two-pass, 3.04 X-dist and 1.38 R-SEP (`windows.L17-21`).

**Direct share of the image benefit.**
The image message's image-specific d log p, a first-order direct effect, is 32% of N-dist's shuffled-minus-correct NLL gap (0.292 of 0.900), 44% of the two-pass path's (0.549 of 1.244), 52% of X-dist's (0.696 of 1.343) and 52% of R-SEP's (0.534 of 1.022) (`windows.all.dla_logp_image_specific`, `nll_gap_shuffled_minus_correct`).
So the native model also relies most on indirect routes (later MLPs and attention reading the message) to use what it reads; as a first-order quantity this is a rough share, not a decomposition.

**Image rows against text rows (optional).**
At L7 every model's image rows have a raw cosine of 0.43-0.49 with the text rows; at L14 and L21 the serial models stay at 0.42-0.48 while N-dist and R-SEP turn negative (-0.16 / -0.33 and -0.22 / -0.26) (`similarity.L<l>.raw`).
With every dimension z-scored over the sample's positions all values are -0.01 to -0.04 (`similarity.L<l>.zscored`), so the raw difference lies in the shared mean direction of the residual stream, not in a text-like geometry of the image rows; read it as "the native image rows sit in a different region of the residual stream at mid depth" and nothing finer.

**Caveats.**

- DLA measures the direct path to the logits only; a message used by later layers counts as zero here, so "usable" means usable as written, not usable at all.
- The final norm is linearized at the actual residual of each position, which is exact for the sum of all writes and first-order for any one write.
- Per unit divides by the message's norm relative to the final residual; a model with a larger final residual gets a smaller size for the same message, which the ratio handles consistently within each model.
- The caption-token set (adding the last non-EOS target, a period in 72% of references) gives the same differences within 0.02 per unit (`token_sets.caption.differences`).
- One training seed per checkpoint; COCO-1000 only, so long in-distribution captions (ReCap) are not covered.

## Log

- 2026-11-09: tests, smokes and four COCO-1000 runs on MIG slices (0.29 slice-hours); summary and results.
