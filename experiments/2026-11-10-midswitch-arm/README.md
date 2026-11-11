---
id: 2026-11-10-midswitch-arm
title: "Mid-switch arm: N-dist whose image rows run on the language weights after layer 14, the missing cell of the section 6 2x2"
# proposed -> approved -> running -> results -> done, or abandoned (docs/experiment-workflow.md)
status: running
owner: firstmate (svlm-midswitch-arm)
# The agent that launches it once approved. The runner:<name> label on the Linear issue wins over this field; empty means tillicum, the captain's own agent (docs/experiment-workflow.md#runners).
runner: tillicum
question: In a single native pass, does running the image rows of layers 15-28 on the language weights (text Q/K/V/O instead of the image-specific ones) recover most of the two-pass model's share of the COCO-1000 content-token gap G, or does it stay near the native baseline?
pr: https://github.com/leo1oel/small-vlm/pull/113
# Linear issue (e.g. SMA-12) where the captain discusses and approves; `new --from-linear`, `new --create-linear` or `link` fills it.
linear:
branch: fm/svlm-midswitch-arm
# Full SHA the jobs run, recorded at approval. Later commits may only touch experiments/.
commit: a145b40c5ca4b7eef792934689e6f767e3032bb8
config: exp-campaign-n-midswitch (exp-campaign-n-dist with model.visual_expert.layers = 0-13)
launcher: uv run --no-sync python devtools/campaign.py submit n-midswitch --size 0.6b --seed 42 --root /gpfs/scrubbed/jiawei/svlm-midswitch-arm/run; experiments/2026-11-10-midswitch-arm/score.sh per arm; readout.py
# The cluster profile the jobs run on (docs/clusters/<name>.md); required once launched.
cluster: tillicum
# Absolute path on the runner's cluster, normally $VLM_RUNS_ROOT/<id>.
output_root: /gpfs/scrubbed/jiawei/svlm-midswitch-arm
gpu_budget: 1 job x 4 GPUs x about 2.5 h (the Tillicum N-dist anchor took 2 h 26 min), about 10 H200-hours; plus a smoke of two 400-step runs on one H200 (debug QoS) and about 5-7 MIG slice-hours of scoring and CAPEval captions, and one CAPEval judge pass on CPU
# The Slurm jobs (or, off Slurm, launch ids) whose completion finishes the run; move superseded jobs to the Log.
jobs:
  - {id: 447935, arm: n-dist-smoke, kind: smoke}
  - {id: 447936, arm: n-midswitch-smoke, kind: smoke}
  - {id: 447963, arm: n-midswitch, kind: train}
  - {id: 447964, arm: n-dist-tillicum-s42, kind: eval}
  - {id: 447965, arm: n-dist-tillicum-s42, kind: eval}
  - {id: 448039, arm: n-readdepth-tillicum-s42, kind: eval}
  - {id: 447967, arm: capeval-anchor-check, kind: eval}
result: # one line, filled at the results stage
# The TL;DR `sync` keeps at the top of the Linear issue, in plain words a researcher reads in 15 seconds: numbers with their interval, no job ids or internal arm names (docs/experiment-workflow.md#the-tldr).
tldr:
  question: When a single-pass native model's image rows switch to the language weights halfway up, does it get most of the two-pass model's gain on caption likelihood, or does the single pass itself stay the limit?
  answer:
  meaning:
  needs_decision:
  progress: "smoke passed; the one training run is queued on a full partition; comparators and the cross-cluster anchor are scored"
  eta: "about 2.5 h once the run starts"
  setup:
    Arms: one new arm, the native baseline whose image rows use the text attention projections from layer 15 of 28 on (image-specific ones in layers 1-14); compared with the native baseline, the separate tower, the two-pass model and the separate-softmax reader
    Model: Qwen3-0.6B, native ARM-E, fully trainable, the same ImageNet-distilled Stage-1 transplant as the baseline
    Data: encoder-recap-clean-v1, seed 42, the baseline's sample order
    Steps x batch: 22,667 steps x 64k tokens (4 GPUs x GA 2 x 8,000 tokens)
    LR schedule: AdamW 2e-5, 3% warmup, cosine to 0, weight decay 0, clip 1.0
    Precision: fp32 master weights, bf16 autocast
    Seeds: "42"
    Compute: Tillicum, 4 x H200 for about 2.5 h; scoring on H200 MIG slices
return_checkpoints: {steps: [], optimizer: false}
wandb:
  runs: {}
  report:
---

# Mid-switch arm: N-dist whose image rows run on the language weights after layer 14

The paper's section 6 is being framed as a 2x2 over how the image reaches the text.
This experiment trains the one missing cell on Tillicum, which the owner approved as a one-time exception to training on the seed cluster.
It is a firstmate task opened as a direct PR with no Linear issue, like the SMA-65 Tillicum readout.

## Question and hypothesis

The captain's request, verbatim: "可以, 我们来做一下对照实验, 你来直接在 tillicum 上跑吧" ("OK, let's run the controlled experiment; run it directly on Tillicum").

The 2x2 has two differences.
Difference A is whether text reads a fully encoded image (the separate tower, the two-pass model) or a half-encoded one (the native single pass, where text at layer l reads image rows at layer l).
Difference B is whether the image rows are processed by the language weights (in the tower and the two-pass model, image rows enter as plain tokens on the text weights) or only by image-specific weights (native ARM-E: image rows use their own Q/K/V/O at every layer, with the FFN shared).
The cells so far, as the share of G closed (G is the COCO-1000 content-token NLL difference from N-dist to X-dist, so N-dist is 0 and X-dist is 1):

| Text reads                         | Image rows on image-specific weights only                                | Image rows on the language weights |
| ---------------------------------- | ------------------------------------------------------------------------ | ---------------------------------- |
| a half-encoded image (single pass) | N-dist: 0                                                                | **this arm**                       |
| a fully encoded image              | SMA-56 learned read depth: about 0.04 (caption-token NLL, Tillicum runs) | P (SMA-65): 0.945 [0.913, 0.977]   |

The missing cell is B without A: a single pass in which image rows switch from the image-specific weights to the text weights after layer 14, the boundary of C1 (<https://github.com/leo1oel/small-vlm/pull/107>).
It is not a clean "B alone".
The first 14 layers still encode the image with the image weights, so it is "B plus part of A", and text in layers 1-14 still reads image keys and values made by the image projections.

C1 gives a prediction.
In the two-pass model, blocking text from reading the image in layers 1-14 left 0.155 [0.075, 0.231] of G on content-token NLL, so an arm whose text reads image rows processed by the language weights only in layers 15-28 is expected to land low.
That is an untrained-condition estimate; this arm trains the condition, so it is the real test.

Readings, set before the run (on COCO-1000 content-token NLL, the share of G closed by the new arm M):

1. **Above about 0.5 of P's share** (share(M) / share(P) > 0.5, so share(M) above about 0.47): B alone recovers most of the two-pass gain.
1. **At or below about 0.15 of G**: A and B are both needed; the single pass itself is the limit.
1. **In between**: interpreted conservatively, as partial recovery that neither reading explains alone.

The call is made on the point estimate and reported with its 95% interval; an interval that straddles a threshold is said to.

## Design

### The arm

| Arm                         | What differs from N-dist                                                                                                                  | Launcher arm / config                      |
| --------------------------- | ----------------------------------------------------------------------------------------------------------------------------------------- | ------------------------------------------ |
| M, `n-midswitch` (this run) | from layer 15 on (1-indexed, boundary after layer 14 of 28), image rows run the text Q/K/V/O; layers 1-14 keep the image-specific Q/K/V/O | `n-midswitch` / `exp-campaign-n-midswitch` |

Everything else is N-dist's E1.1 0.6B recipe (`experiments/2026-10-14-p1a-e11-factorial-0p6b/README.md`): the same ImageNet-distilled Stage-1 transplant (`campaign-siglip2-naflex-imagenet-10ep-arm-e-attn-copy/checkpoint-12520`, weights sha256 `ba1b52de…`), encoder-recap-clean-v1 in seed 42's order, 22,667 steps of 64k tokens (4 GPUs x GA 2 x 8,000), AdamW (0.9, 0.999) at 2e-5 with 3% warmup and cosine to 0, weight decay 0, clip 1.0, fp32 master weights with bf16 autocast, the default throughput levers, seed 42, and milestones at 0, 1k, 2.5k, 5k, 10k and 22,667 steps.

How the switch is built.
`exp-campaign-n-midswitch` is `exp-campaign-n-dist` with `model.visual_expert.layers: [0, ..., 13]`, an existing structural option (default null, every layer) that serializes into the checkpoint's `config.json`.
ARM-E's visual Q/K/V/O siblings are then installed in layers 1-14 only, so layers 15-28 have only the text projections and every row there, image or text, runs them.
N-dist already shares the norms (`visual_expert.norm: false`) and the FFN with text, so from layer 15 on the image rows run entirely on the language weights.
The Stage-1 transplant already handles a layer subset: it copies every shared tensor at every layer, copies the visual projections of layers 1-14, and drops the Stage-1 visual projections of layers 15-28.
The arm adds no parameters; it has 88.1M fewer than N-dist (14 layers of visual Q/K/V/O), all of which would get no gradient.
No modeling code changes, so N-dist's path is untouched.

Attention mask and RoPE after the switch.
The `image_encoder` mask stays as N-dist has it at every layer: image rows attend only to their own image, bidirectionally, and text attends causally to the image and the text before it.
Making image rows causal after the switch (as the two-pass model's second pass has them) would add a second difference to the arm, and the weights are what B varies.
Image rows keep N-dist's 2D mixed M-RoPE at every layer.

What the arm does at step 0.
The switch is not a no-op: at step 0, layers 15-28 process the image rows with the text Q/K/V/O instead of the Stage-1-trained visual ones, so the arm starts from a different function than N-dist, and its first loss is not N-dist's.
The unit tests instead check the equivalence that does hold: the arm equals N-dist whose visual projections in layers 15-28 are copies of the text ones.

Tests (`tests/test_midswitch_arm.py`, `tests/test_campaign.py::test_midswitch_differs_from_n_dist_by_the_visual_attention_layers_alone`):

- the composed recipe differs from N-dist's in `model.visual_expert.layers` alone, and N-dist's is null (the off path is N-dist itself);
- on a tiny native model switched after layer 2 of 4, the arm's logits equal, exactly, N-dist's with its upper visual projections set to the text ones, and its gradients equal that model's with the text and visual gradients of each upper projection summed;
- moving a lower visual projection moves exactly the image rows of that layer, so the lower layers still route image rows and text rows never use a visual projection;
- the visual projections exist only below the switch, no parameter is added, and every trainable parameter reaches an optimizer group;
- the select throughput lever and the scorers' backbone path give the arm's forward, and a saved checkpoint rebuilds the same switch;
- the ARM-E transplant keeps the Stage-1 visual projections below the switch only and the shared tensors everywhere;
- the composed config passes `load_model`'s load-time validation.

The composed config was also diffed against the recorded Hydra config of SMA-56's Tillicum N-dist anchor (job 376915, commit `4abeb141`): besides `model.visual_expert.layers`, the only differences are 31 keys added to the schema since, all at off or inapplicable defaults (stream sources and exclusion hashes, the image router, self-distillation and the external-tower levers).

### Comparators

| Comparator                 | Checkpoint                                              | Trained on         | Rows used                                                                                                                             |
| -------------------------- | ------------------------------------------------------- | ------------------ | ------------------------------------------------------------------------------------------------------------------------------------- |
| N-dist, `n-dist-s42`       | E1.1, sha256 `c0367b7a…`                                | merlin, 4 x H100   | the committed Tillicum rows of the SMA-65 readout (COCO-1000, ImageNet-100), SMA-64 (ReCap-256), paper-smallchecks (POPE, SugarCrepe) |
| X-dist, `x-dist-s42`       | E1.1, sha256 `bfae4cf9…`                                | merlin             | the same split as N-dist                                                                                                              |
| R-SEP, `n-reader-sep-s42`  | SMA-60, sha256 `9d9644eb…`                              | merlin             | SMA-65 readout (COCO-1000, ReCap-256, ImageNet-100), paper-smallchecks (POPE, SugarCrepe)                                             |
| P, `n-twopass-s42-twopass` | SMA-65, sha256 `dcf0e890…`, its two-pass path           | merlin             | SMA-65 readout, all rows                                                                                                              |
| N-dist Tillicum anchor     | SMA-56's `n-dist` (job 376915), sha256 `1c6f5853…`      | Tillicum, 4 x H200 | rescored here at this commit; CAPEval from SMA-56 (`results/n-dist/`, three judge passes)                                             |
| SMA-56 learned read depth  | SMA-56's `n-readdepth` (job 376928), sha256 `9ce46a36…` | Tillicum           | COCO-1000 rescored here, for its cell of the 2x2 on content-token NLL                                                                 |

M trains on Tillicum and the committed comparators on merlin, so the cross-cluster rule applies (docs/experiment-workflow.md#results-and-figures).
The matched anchor is SMA-56's N-dist run on Tillicum, the same recipe at seed 42 on 4 x H200, which passed SMA-56's cross-cluster check against merlin's N-dist (COCO-1000 caption-token NLL −0.0003 [−0.0034, +0.0027] nats).
The readout reports that anchor against merlin's N-dist again on every measurement, and M against the Tillicum anchor next to M against merlin's N-dist.

## Run

Environment: cluster `tillicum` ([`docs/clusters/tillicum.md`](../../docs/clusters/tillicum.md)), the shared `small-vlm-t214` venv (torch 2.14.1, CUDA 13.0, transformers 5.19.0), training on 4 x H200 (`gpu-h200`, account `video`, QoS `normal`, 32 CPUs and 500 GB, the profile's 8 CPUs and 125 GB per GPU within the partition's 64 CPUs and 2 TB per 8-GPU node), scoring on H200 MIG 1g.18gb slices.
The submit shell must be a login shell (`bash -l`), since the jobs inherit its `MODULEPATH`.

```bash
# from a checkout at `commit`; VLM_EXPERIMENT and VLM_ARM name the W&B run <id>/<arm>
R=/gpfs/scrubbed/jiawei/svlm-midswitch-arm
VLM_EXPERIMENT=2026-11-10-midswitch-arm VLM_ARM=n-midswitch VLM_LOG_DIR=$R/logs \
  uv run --no-sync python devtools/campaign.py submit n-midswitch --size 0.6b --seed 42 --root $R/run --no-eval
# the job saves and requeues itself 30 minutes before the 24 h wall and resumes from that checkpoint
# MIG scoring of the final checkpoint and the two Tillicum comparators (score.sh checks each sha256)
S=experiments/2026-11-10-midswitch-arm/score.sh
devtools/submit.sh eval --time=02:00:00 $S n-midswitch-s42 $R/run/n-midswitch/0.6b/s42/cosine/checkpoint-22667 <sha> coco,recap,imagenet
devtools/submit.sh eval --time=02:00:00 $S n-midswitch-s42 <same> <sha> pope_sc
devtools/submit.sh eval --time=02:30:00 $S n-midswitch-s42 <same> <sha> capeval
CAPTIONS=$R/eval/n-midswitch-s42/capeval-captions.json MODEL_NAME=2026-11-10-midswitch-arm-n-midswitch \
  OUTPUT_DIR=$R/eval/n-midswitch-s42/judge PASSES=1 devtools/submit.sh api devtools/eval_capeval_judge.slurm
devtools/submit.sh eval --time=02:00:00 $S n-dist-tillicum-s42 <anchor checkpoint-22667> 1c6f5853... coco,recap,imagenet,pope_sc
devtools/submit.sh eval --time=00:30:00 $S n-readdepth-tillicum-s42 <read-depth checkpoint-22667> 9ce46a36... coco
experiments/2026-11-10-midswitch-arm/collect.sh   # rows into results/<arm>/
devtools/submit.sh api --qos=debug --time=00:45:00 --cpus-per-task=2 --mem=16G --wrap \
  "PYTHONPATH=$PWD/src:$PWD/devtools uv run --no-sync python -u experiments/2026-11-10-midswitch-arm/readout.py"
```

### Smoke

Before the full run, N-dist and M each trained 400 steps on one H200 under debug QoS at commit `4b32fc24` (jobs 447935 and 447936: `campaign.py submit <arm> --size 0.6b --seed 42 --mode smoke --steps 400 --gpus 1`, the full schedule horizon, the same seed and therefore the same samples at every step, 16k tokens per step on the one GPU).
`curve_compare.py` compares the two logged curves step by step (`results/smoke/curve-compare.json`):

| 400-step smoke on one H200                  | N-dist            | M                 |
| ------------------------------------------- | ----------------- | ----------------- |
| loss at step 1                              | 11.470            | 10.895            |
| grad norm at step 1 (largest over the run)  | 243 (322)         | 325 (366)         |
| mean loss, steps 51-100                     | 4.734             | 4.685             |
| mean loss, steps 351-400 (the 50-step MA)   | 2.3448            | 2.3445            |
| mean grad norm, steps 351-400               | 4.20              | 4.19              |
| median step time after step 20, peak memory | 0.326 s, 27.4 GiB | 0.312 s, 25.9 GiB |

Every loss and grad norm is finite in both runs.
M starts 0.57 nats below N-dist, which fits a smaller read shock (the transplanted ARM-E model reading worse than blind at first) when layers 15-28 build the image keys and values with the text projections; the smoke does not test why.
The paired per-step difference shrinks to −0.049 by steps 51-100, −0.003 by 151-200 and −0.0003 by 351-400, so after warmup the two runs train alike at this scale, and whatever M does differently has to show in the full run's evaluation.
The run log confirms the structure: visual experts installed on 14 of 28 layers (56 attention projections), 88.1M visual-expert parameters against N-dist's 176.2M, 684.9M parameters in all, every one trainable.

## Expected outputs

- Checkpoints: `<output_root>/run/n-midswitch/0.6b/s42/cosine/checkpoint-*` (milestones 0, 1k, 2.5k, 5k, 10k and 22,667, outside rotation), kept on Tillicum.
- Logs: `<output_root>/logs/<job name>-<job id>.out`; W&B group `2026-11-10-midswitch-arm`.
- Evaluation outputs: `<output_root>/eval/<arm>/`, collected into `results/<arm>/` (COCO-1000, ReCap-256, POPE, SugarCrepe and ImageNet-100 rows; CAPEval captions and the judge pass).
- `results/readout.json` and `results/readout.md`: every score with its CI, the contrasts with verdicts, the shares of G and the 2x2.

## Evaluation plan

Measurements on M's final checkpoint, with the committed scorers at this commit (the SMA-65 readout's set):

- COCO-1000 content-token NLL (primary) and caption-token NLL, each with the shuffled-image gap (`paper_heldout_score.py`);
- ReCap-256 NLL and shuffled gap, in fp32 (`read_shock_score.py`);
- POPE AUROC (image-only, gray- and text-referenced) and SugarCrepe pooled accuracy, with and without the closing period (`likelihood_suite.py --tasks pope,sugarcrepe --period-free`);
- ImageNet-100 zero-shot top-1, period-free and the committed form (`likelihood_suite.py --tasks imagenet100_zeroshot`);
- CAPEval C and P from 300 captions at 2,048 tokens and one judge pass (the owner's rule), against the Tillicum anchor's first judge pass and its three-pass mean, with E1.1's merlin N-dist and X-dist (three passes) as context; one pass moves C and P by about 1-2 points on identical captions, so a CAPEval difference counts only beyond that.

Statistics follow the SMA-65 readout (`experiments/2026-11-10-sma65-tillicum-readout/readout.py`, whose loading, bootstrap and verdict code `readout.py` here imports): per measurement, one set of paired bootstrap draws over the items every arm shares (10,000 over images or pairs, 2,000 over POPE's 500 image clusters, seed 20261014), so every arm's statistic and every contrast use the same draws; CAPEval uses `eval_stats.py`'s image bootstrap on the judged checklist counts.
Verdicts use SMA-64's rule at the SMA-64/65/66 margins: 0.012 nats for COCO-1000 NLLs and gaps, 0.003 for ReCap-256, 0.01 for POPE AUROC and SugarCrepe, 0.02 for ImageNet-100.
The share of G closed is (arm − N-dist) / (X-dist − N-dist) with a CI on the same draws, reported for M, P, R-SEP, the Tillicum anchor and, on COCO-1000, the read-depth arm; for M it is also given with the Tillicum anchor as the zero point, and M's share relative to P's (share(M) / share(P)) gets its own CI.
The readings in Question and hypothesis decide the answer; the other measurements say whether it holds beyond caption likelihood.

## Results

M's own results are filled when its run finishes.
The two parts that do not depend on M are below; both come from the readout dry run (job 448237, `results/` rows at `a145b40c`), and the final `readout.json` recomputes them on the same draws.

### The cross-cluster anchor passes on every measurement

M trains on Tillicum and N-dist, X-dist, R-SEP and P trained on merlin, so the comparison needs a matched anchor first (docs/experiment-workflow.md#results-and-figures).
SMA-56's Tillicum N-dist run, the same recipe and seed on 4 x H200, matches merlin's `n-dist-s42` on all 18 measurements of the readout at their own margins: COCO-1000 content-token NLL −0.0016 [−0.0051, +0.0017] and caption-token NLL −0.0003 [−0.0034, +0.0027] nats (margin 0.012, reproducing SMA-56's own check), ReCap-256 NLL +0.0001 [−0.0001, +0.0003] (0.003), the six POPE AUROCs between −0.0064 and −0.0009 (0.01), the four SugarCrepe accuracies between −0.0025 and +0.0023 (0.01), and ImageNet-100 −0.0050 [−0.0110, +0.0000] period-free and +0.0000 [−0.0090, +0.0090] in the committed form (0.02).
In shares of G the anchor sits at 0.005 [−0.005, 0.015] on content-token NLL, so the cluster contributes about half a percent of G where the cells of the 2x2 differ by tens of percent.
Two POPE AUROCs have CIs that exclude zero while staying inside the margin (image-only −0.0039 and gray-referenced −0.0064), and on gray-referenced POPE G itself is only 0.029, so that one measurement's shares of G carry a cluster term of about 0.2; POPE gray-referenced is read on the raw contrast there rather than as a share.
Every arm is therefore compared with both N-dists, and the primary reading uses merlin's N-dist as the zero point with the Tillicum anchor's share reported beside it.

### The read-depth cell of the 2x2

SMA-56's learned read depth, the cell where text reads a fully encoded image but the image rows keep the image-specific weights, closes 0.047 [0.008, 0.087] of G on COCO-1000 content-token NLL (0.041 [−0.002, 0.084] caption-token, the paper's 4%), against P's 0.945 [0.913, 0.977].
Its image dependence is lower than N-dist's, so it closes −0.121 [−0.179, −0.069] of the content-token shuffled gap: reading the encoded image through learned depth weights lowers caption NLL a little and uses the image less, as SMA-56 found.

## Log

- 2026-11-10: the captain asked for the controlled experiment and approved training it directly on Tillicum (quoted above; one-time, normally training goes to seed); firstmate dispatched it as a direct PR without a Linear issue.
- 2026-11-10: the arm is a config on the existing `visual_expert.layers` option, with no modeling change (commit `4b32fc24`).
    The new and campaign tests pass on a MIG slice (job 447918 caught a reload test that built the checkpoint without `sdpa_xmodal`, fixed in the test).
    The full suite (job 447928) had 1,894 passed and 5 failed: three CUDA tests failed to load a cuDNN sub-library because the test job had loaded the `cuda/13.0.0` module, and two read this spec while it was still the template; all five pass in job 447949 without the module and with the spec filled. The lint gate passes (job 447951).
- 2026-11-10: the first smoke submissions (447932, 447933) failed in 3 s because the submitting shell had no `MODULEPATH`; resubmitted from a login shell as 447935 and 447936 (Smoke).
- 2026-11-10: launched at `a145b40c` from the task worktree (clean, and later commits touch only `experiments/`): training 447963 on 4 x H200 under `normal` QoS with an 8 h limit; on MIG slices, the Tillicum N-dist anchor's rescoring (447964 COCO-1000, ReCap-256 and ImageNet-100; 447965 POPE and SugarCrepe), SMA-56's read depth on COCO-1000 (447966), and 20 of the anchor's CAPEval captions regenerated at this commit (447967) to check that its committed captions are comparable with M's.
- 2026-11-10: the read-depth rescoring 447966 stopped at `score.sh`'s sha256 check because the hash was mistyped in the submission; resubmitted with the recorded `9ce46a364f38…` as 448039, which completed.
- 2026-11-10: training 447963 waits in a full `gpu-h200` queue (scheduler estimate 2026-11-14); its limit was lowered from 8 h to 4 h so it can backfill (the anchor ran 2 h 26 min, and the launcher still saves and requeues 30 minutes before the wall).
    The worktree went back to the branch rather than hold `a145b40c` for days, so the job's provenance will name a later commit; every commit after `a145b40c` touches only `experiments/`.
- 2026-11-10: the CAPEval anchor check (447967) regenerated the anchor's first 20 CAPEval captions at `a145b40c`, and all 20 equal the committed SMA-56 captions character for character (`results/capeval-anchor-check/comparison.json`), so M's captions at this commit compare with the anchor's committed ones.
- 2026-11-10: a readout dry run (448237, `readout.py --m n-dist-tillicum-s42 --no-capeval` into scratch, plus `capeval()` with the anchor's judge passes standing in for M's) ran every measurement end to end.
    It already gives the cross-cluster check: the Tillicum N-dist anchor closes 0.005 [−0.005, 0.015] of G on content-token NLL against merlin's N-dist, and SMA-56's read depth closes 0.047 [0.008, 0.087].
- 2026-11-10: the cross-cluster anchor passes on all 18 measurements (Results), so M can be read against the merlin-trained cells of the 2x2.
