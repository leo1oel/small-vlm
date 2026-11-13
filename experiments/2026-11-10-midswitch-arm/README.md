---
id: 2026-11-10-midswitch-arm
title: "Mid-switch arm: N-dist whose image rows run on the language weights after layer 14, the missing cell of the section 6 2x2"
# proposed -> approved -> running -> results -> done, or abandoned (docs/experiment-workflow.md)
status: running
owner: firstmate (svlm-midswitch-arm)
# The agent that launches it once approved. The runner:<name> label on the Linear issue wins over this field; empty means tillicum, the captain's own agent (docs/experiment-workflow.md#runners).
runner: seed
question: In a single native pass, does running the image rows of layers 15-28 on the language weights (text Q/K/V/O instead of the image-specific ones) recover most of the two-pass model's share of the COCO-1000 content-token gap G, or does it stay near the native baseline?
pr: https://github.com/leo1oel/small-vlm/pull/114
# Linear issue (e.g. SMA-12) where the captain discusses and approves; `new --from-linear`, `new --create-linear` or `link` fills it.
linear: SMA-68
branch: exp/sma-68-2026-11-10-midswitch-arm
# Full SHA the jobs run, recorded at approval. Later commits may only touch experiments/.
commit: 15b043a2c4a936b1ca3f25e2a4040485caf46239
config: exp-campaign-n-midswitch (exp-campaign-n-dist with model.visual_expert.layers = 0-13)
launcher: uv run --no-sync python devtools/campaign.py submit n-midswitch --size 0.6b --seed 42, then devtools/eval_tier_a.sh with PASSES=1; the Tillicum rescoring of the returned checkpoint uses experiments/2026-11-10-midswitch-arm/score.sh and readout.py
# The cluster profile the jobs run on (docs/clusters/<name>.md); required once launched.
cluster: merlin
# Absolute path on the runner's cluster, normally $VLM_RUNS_ROOT/<id>.
output_root: $VLM_RUNS_ROOT/2026-11-10-midswitch-arm on seed's cluster; the Tillicum rescoring writes /gpfs/scrubbed/jiawei/svlm-midswitch-arm
gpu_budget: 1 job x 4 GPUs x 2.5-3.5 h on seed's cluster (about 10-14 GPU-h; merlin's E1.1 N-dist took about 11), plus its smoke and tier-A evaluation (about 1-2 GPU-h) and one CAPEval judge pass; already spent on Tillicum, two 400-step smokes on one H200 and 2.3 MIG slice-hours of comparator scoring, then 0.9 MIG slice-hours scoring M's returned checkpoint
# The Slurm jobs (or, off Slurm, launch ids) whose completion finishes the run; move superseded jobs to the Log.
jobs: [{"id": "b828112a1e115a05", "kind": "smoke", "arm": "n-midswitch"}]
result: "M closes -0.195 [-0.253, -0.144] of G on COCO-1000 content-token NLL, 0.066 [0.051, 0.082] nats worse than N-dist, against P's 0.945: A and B are both needed, the single pass itself is the limit; CAPEval, paired over the 300 images, precision 3.38 [0.51, 6.22] pp below N-dist (worse at the 2.0 pp margin) and coverage -1.27 [-4.21, +1.66] pp (unresolved), one judge pass for M"
# The TL;DR `sync` keeps at the top of the Linear issue, in plain words a researcher reads in 15 seconds: numbers with their interval, no job ids or internal arm names (docs/experiment-workflow.md#the-tldr).
tldr:
  question: When a single-pass native model's image rows switch to the language weights halfway up, does it get most of the two-pass model's gain on caption likelihood, or does the single pass itself stay the limit?
  answer: "No. Switching the image rows to the language weights halfway up a single pass makes the model slightly worse than the plain single pass: it closes -20% [-25%, -14%] of the gap, where the two-pass model closes 95% [91%, 98%]. It also uses the image less, and is level with or below the plain single pass on every other measurement."
  meaning: "The two-pass gain needs both things at once: text reading a fully encoded image, and image rows processed by the language weights. Each alone closes at most 5% of the gap; together they close 95%. Caption quality agrees: paired over the same 300 images, the switched model's captions are 3.4 points [0.5, 6.2] less precise than the plain single pass's, with coverage about level (-1.3 [-4.2, +1.7] points, not resolved within the 2-point margin)."
  needs_decision:
  progress: "Seed finished the 22,667-step run, the final evaluation and the one CAPEval judge pass, and verified all five checkpoints on Azure; its output archive is still uploading. The Tillicum readout is done, with the paired CAPEval test."
  eta:
  setup:
    Arms: one new arm, the native baseline whose image rows use the text attention projections from layer 15 of 28 on (image-specific ones in layers 1-14); compared with the native baseline, the separate tower, the two-pass model and the separate-softmax reader
    Model: Qwen3-0.6B, native ARM-E, fully trainable, the same ImageNet-distilled Stage-1 transplant as the baseline
    Data: encoder-recap-clean-v1, seed 42, the baseline's sample order
    Steps x batch: 22,667 steps x 64k tokens (4 GPUs x GA 2 x 8,000 tokens)
    LR schedule: AdamW 2e-5, 3% warmup, cosine to 0, weight decay 0, clip 1.0
    Precision: fp32 master weights, bf16 autocast
    Seeds: "42"
    Compute: seed's cluster, 4 GPUs for about 3 h; the returned checkpoint rescored on Tillicum H200 MIG slices
return_checkpoints: {steps: [1000, 2500, 5000, 10000], optimizer: false}
wandb:
  runs: {}
  report:
---

# Mid-switch arm: N-dist whose image rows run on the language weights after layer 14

The paper's section 6 is being framed as a 2x2 over how the image reaches the text, and this experiment trains the one missing cell: runner `seed` trains it on its cluster and evaluates it there, and the returned checkpoint is rescored on Tillicum against the committed comparator rows in `results/`.

## Question and hypothesis

The captain's request, verbatim: "可以, 我们来做一下对照实验, 你来直接在 tillicum 上跑吧" ("OK, let's run the controlled experiment; run it directly on Tillicum"), then, when Tillicum's queue put the run four days out, "有点晚, 可以交给 seed 也行" ("a bit late; giving it to seed is fine").
So the run goes to `seed`, which is also where N-dist, X-dist, R-SEP and P trained, and the Tillicum work already done (the arm, its tests, the smoke, the comparator rows and the readout) carries over.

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

M now trains where every comparator trained, which is why the run moved to `seed`: all five models come off the same cluster, and every row in the readout is scored on Tillicum from a returned checkpoint, as the SMA-65 readout did for P.
So the comparison has no cross-cluster term in either training or scoring, and the cross-cluster rule (docs/experiment-workflow.md#results-and-figures) is satisfied by construction rather than by an anchor.
The two Tillicum-trained rows stay in the readout as secondary context: SMA-56's N-dist anchor bounds how much the training cluster alone can move a score (Results), and SMA-56's read depth fills the fourth cell of the 2x2, which only exists as a Tillicum run.
Their cluster term is small where it matters: the anchor sits 0.005 [−0.005, 0.015] of G from merlin's N-dist on the primary measurement.

## Run

Runner `seed` on its own cluster (`merlin` for every earlier run of this line, `docs/clusters/merlin.md`), 4 GPUs on one node for the training job, following [onboarding-external-agent.md](../../docs/onboarding-external-agent.md) steps 10 to 12.
One arm, one seed, so the whole experiment is one training job and its evaluation; `VLM_RUNNER` and `VLM_CLUSTER` must be exported in the submitting shell.

```bash
# seed, from a launch checkout at `commit` (recorded by `sync` at approval)
ID=2026-11-10-midswitch-arm; ROOT=$VLM_RUNS_ROOT/$ID; export VLM_EXPERIMENT=$ID VLM_LOG_DIR=$ROOT/logs
# smoke first (four steps on the full horizon; one GPU is enough for the smoke modes)
VLM_ARM=n-midswitch-smoke uv run --no-sync python devtools/campaign.py submit n-midswitch \
  --size 0.6b --seed 42 --mode smoke --root $ROOT-smoke --gpus 1 --sbatch=--time=00:45:00
# the formal run: exactly the 4-GPU slice (4 x GA 2 x 8,000 tokens = 64k per step), no other slice allowed
TRAIN=$(VLM_ARM=n-midswitch uv run --no-sync python devtools/campaign.py submit n-midswitch \
  --size 0.6b --seed 42 --root $ROOT --no-eval --sbatch=--parsable)
# tier A of the final checkpoint, with ONE judge pass (the owner's rule for this experiment)
PASSES=1 devtools/eval_tier_a.sh $ROOT/n-midswitch/0.6b/s42/cosine/checkpoint-22667 \
  $ROOT/eval/n-midswitch --name $ID-n-midswitch --after $TRAIN
# return the final checkpoint and the four milestones (return_checkpoints) for the Tillicum rescoring
REPO=$PWD bash -c 'source devtools/cluster_env.sh && vlm_load_secrets AZURE_SAS_TOKEN &&
  uv run --no-sync python devtools/checkpoint_return.py upload '"$ID"' n-midswitch '"$ROOT"'/n-midswitch/0.6b/s42/cosine'
uv run --no-sync python devtools/experiments.py collect $ID n-midswitch $ROOT/eval/n-midswitch
uv run --no-sync python devtools/experiments.py collect $ID n-midswitch $ROOT/n-midswitch/0.6b/s42/cosine --into train
```

The campaign launcher fixes everything a comparison depends on, so `submit n-midswitch --size 0.6b --seed 42` is the whole recipe: `exp-campaign-n-midswitch`, the ImageNet-distilled Stage-1 transplant of that size (`--stage1` only if seed's copy sits elsewhere), encoder-recap-clean-v1 in seed 42's order, 22,667 steps at 64k tokens, AdamW 2e-5 with 3% warmup and cosine to 0, fp32 master weights under bf16 autocast, the default throughput levers, and milestones at 0, 1k, 2.5k, 5k, 10k and 22,667 steps.
Seed changes none of it; if its Stage-1 checkpoint's `model.safetensors` sha256 is not `ba1b52de6da1da86579bd18886d5c2f44a435e4ade37c0f83bde449326446fc0` (merlin's E1.1 and SMA-56 both transplanted that file), say so on the PR before launching, since the transplant is what the arm inherits.

Then, on Tillicum, the returned checkpoint is rescored against the committed comparator rows at the same commit (`score.sh` verifies the sha256 first):

```bash
S=experiments/2026-11-10-midswitch-arm/score.sh; R=/gpfs/scrubbed/jiawei/svlm-midswitch-arm
uv run --no-sync python devtools/checkpoint_return.py fetch 2026-11-10-midswitch-arm
devtools/submit.sh eval --time=02:00:00 $S n-midswitch-s42 <fetched checkpoint-22667> <sha> coco,recap,imagenet
devtools/submit.sh eval --time=02:00:00 $S n-midswitch-s42 <same> <sha> pope_sc
uv run --no-sync python devtools/experiments.py collect 2026-11-10-midswitch-arm n-midswitch-s42 $R/eval/n-midswitch-s42
devtools/submit.sh api --qos=debug --time=00:45:00 --cpus-per-task=2 --mem=16G --wrap \
  "PYTHONPATH=$PWD/src:$PWD/devtools uv run --no-sync python -u experiments/2026-11-10-midswitch-arm/readout.py"
```

### Smoke on Tillicum, before the redirect

Seed runs its own smoke (step 10 of the runbook) on its cluster; this is the Tillicum smoke that proved the launch and the arm's numerics before the owner moved the run, and it is the evidence on the PR.
N-dist and M each trained 400 steps on one H200 under debug QoS at commit `4b32fc24` (jobs 447935 and 447936: `campaign.py submit <arm> --size 0.6b --seed 42 --mode smoke --steps 400 --gpus 1`, the full schedule horizon, the same seed and therefore the same samples at every step, 16k tokens per step on the one GPU).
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

- Checkpoints on seed's cluster: `<output_root>/n-midswitch/0.6b/s42/cosine/checkpoint-*` (milestones 0, 1k, 2.5k, 5k, 10k and 22,667, outside rotation).
- Returned to Azure `data/yiming/small-vlm/runs/seed/2026-11-10-midswitch-arm/n-midswitch/`: the final checkpoint and the four milestones `return_checkpoints` names, recorded with their sha256 in `results/n-midswitch/checkpoints.json`.
- Logs: `<output_root>/logs/<job name>-<job id>.out`; W&B group `2026-11-10-midswitch-arm`, run `2026-11-10-midswitch-arm/n-midswitch`.
- Seed's evaluation: `<output_root>/eval/n-midswitch/` with `tier_a.json`, collected into `results/n-midswitch/`, and the training provenance into `results/n-midswitch/train/`.
- Tillicum's rescoring of the returned checkpoint: `results/n-midswitch-s42/` (COCO-1000, ReCap-256, POPE, SugarCrepe and ImageNet-100 rows), beside the comparator rows already committed.
- `results/readout.json` and `results/readout.md`: every score with its CI, the contrasts with verdicts, the shares of G and the 2x2.

## Evaluation plan

Seed evaluates its final checkpoint with the campaign's tier-A suite (`eval_tier_a.sh`, one judge pass), which gives the run its own record and the first look at the answer.
The readout that answers the question then runs on Tillicum from the returned checkpoint, so M's rows come off the same scorers, the same GPU type and the same commit as every comparator row in `results/`.
Both score the same set:

- COCO-1000 content-token NLL (primary) and caption-token NLL, each with the shuffled-image gap (`paper_heldout_score.py`);
- ReCap-256 NLL and shuffled gap, in fp32 (`read_shock_score.py`);
- POPE AUROC (image-only, gray- and text-referenced) and SugarCrepe pooled accuracy, with and without the closing period (`likelihood_suite.py --tasks pope,sugarcrepe --period-free`);
- ImageNet-100 zero-shot top-1, period-free and the committed form (`likelihood_suite.py --tasks imagenet100_zeroshot`);
- CAPEval C and P from 300 captions at 2,048 tokens and one judge pass (the owner's rule), compared with E1.1's merlin N-dist and X-dist and with the Tillicum anchor, each pass by pass as well as on its mean; one pass moves C and P by about 1-2 points on identical captions, so a CAPEval difference counts only beyond SMA-64's 2.0 pp margin.
    Seed's judge pass is the one the comparison uses; the captions regenerate identically at this commit (Log), so a second pass is only needed if the captain asks for one.

Statistics follow the SMA-65 readout (`experiments/2026-11-10-sma65-tillicum-readout/readout.py`, whose loading, bootstrap and verdict code `readout.py` here imports): per measurement, one set of paired bootstrap draws over the items every arm shares (10,000 over images or pairs, 2,000 over POPE's 500 image clusters, seed 20261014), so every arm's statistic and every contrast use the same draws; CAPEval uses `eval_stats.py`'s image bootstrap on the judged checklist counts.
Verdicts use SMA-64's rule at the SMA-64/65/66 margins: 0.012 nats for COCO-1000 NLLs and gaps, 0.003 for ReCap-256, 0.01 for POPE AUROC and SugarCrepe, 0.02 for ImageNet-100.
The share of G closed is (arm − N-dist) / (X-dist − N-dist) with a CI on the same draws, reported for M, P, R-SEP, the Tillicum anchor and, on COCO-1000, the read-depth arm; M's share relative to P's (share(M) / share(P)) gets its own CI, and M is also reported against the Tillicum anchor as the zero point so the cluster term is visible.
The readings in Question and hypothesis decide the answer; the other measurements say whether it holds beyond caption likelihood.

## Results

**Primary reading: A and B are both needed, and the single pass itself is the limit.**
M closes −0.195 [−0.253, −0.144] of G on COCO-1000 content-token NLL, against P's 0.945 [0.913, 0.977], so share(M) / share(P) is −0.206 [−0.268, −0.152].
That is the second pre-registered reading (at or below 0.15 of G), and no interval straddles either threshold.
The result is stronger than that reading: M is not a little better than N-dist, it is worse, by 0.066 [0.051, 0.082] nats (margin 0.012), and it lands below C1's untrained estimate of 0.155 as well.
Running the upper image rows on the language weights, while text reads them at the same layer, takes away from what the single pass already had.
CAPEval and the centroid probe, from seed's evaluation, point the same way (below).

M's rows are the Tillicum rescoring of seed's returned final checkpoint (`checkpoint-22667`, `model.safetensors` sha256 `1ed41682…`, fetched from Azure and verified against `results/seed-delivery-progress-20261113/checkpoints.json`), scored on H200 MIG slices with `score.sh` at `593e13e2` (jobs 463220 and 463221, rows in `results/n-midswitch-s42/`).
`readout.py --no-capeval` (job 463270) wrote [`results/readout.md`](results/readout.md) and `results/readout.json`, with every comparator on the same paired bootstrap draws (1,000 COCO-1000 images); `readout.py` with CAPEval (job 463704) rewrote them once M's per-image judge verdicts arrived, with every non-CAPEval number unchanged.

The 2x2 in shares of G on COCO-1000 content-token NLL (N-dist 0, X-dist 1):

| Text reads                         | Image rows on image-specific weights only | Image rows on the language weights                |
| ---------------------------------- | ----------------------------------------- | ------------------------------------------------- |
| a half-encoded image (single pass) | N-dist: 0                                 | **M: −0.195 [−0.253, −0.144]** (B plus part of A) |
| a fully encoded image              | SMA-56 read depth: 0.047 [0.008, 0.087]   | P (SMA-65): 0.945 [0.913, 0.977]                  |

Neither difference alone closes more than 5% of G, and together they close 95%: the interaction, (P − M) − (read depth − N-dist), is 1.092 [1.010, 1.181] of G.

M against N-dist (merlin) on the rest of the readout, paired 95% CI, SMA-64's verdict at the SMA-64/65/66 margins:

| Measurement                               | N-dist |      M |      P | M − N-dist                            | Share of G closed by M  |
| ----------------------------------------- | -----: | -----: | -----: | ------------------------------------- | ----------------------- |
| COCO-1000 content-token NLL (primary)     | 4.6743 | 4.7406 | 4.3527 | +0.0662 [+0.0507, +0.0824] worse      | −0.195 [−0.253, −0.144] |
| COCO-1000 caption-token NLL               | 4.8627 | 4.9139 | 4.5731 | +0.0512 [+0.0364, +0.0663] worse      | −0.172 [−0.235, −0.118] |
| COCO-1000 content-token shuffled gap      | 0.8175 | 0.6235 | 1.1942 | −0.1940 [−0.2132, −0.1745] worse      | −0.475 [−0.545, −0.412] |
| ReCap-256 NLL                             | 1.3944 | 1.3998 | 1.3638 | +0.0053 [+0.0040, +0.0067] worse      | −0.177 [−0.230, −0.130] |
| ReCap-256 shuffled gap                    | 0.2512 | 0.2354 | 0.3027 | −0.0158 [−0.0183, −0.0134] worse      | −0.305 [−0.369, −0.250] |
| POPE AUROC, image only                    | 0.6644 | 0.6479 | 0.6627 | −0.0165 [−0.0225, −0.0108] worse      | (G not resolved)        |
| POPE AUROC, text-referenced, no period    | 0.7418 | 0.7293 | 0.7617 | −0.0125 [−0.0192, −0.0061] worse      | −0.640 [−1.444, −0.283] |
| SugarCrepe accuracy (pooled)              | 0.7568 | 0.7478 | 0.7972 | −0.0089 [−0.0149, −0.0031] unresolved | −0.250 [−0.479, −0.079] |
| SugarCrepe, both captions end in a period | 0.7677 | 0.7654 | 0.8110 | −0.0023 [−0.0087, +0.0041] matches    | −0.056 [−0.236, 0.094]  |
| ImageNet-100 top-1, period-free           |  0.180 |  0.137 |  0.268 | −0.043 [−0.059, −0.027] worse         | −0.381 [−0.584, −0.229] |

All 18 measurements and the other contrasts (M against the Tillicum anchor, X-dist, P and R-SEP) are in `results/readout.md`.
M is better than N-dist on none of them: 12 are worse at the margin, 4 unresolved and 2 match (the SugarCrepe pairs whose captions both end in a period).
The shuffled gaps show where the likelihood goes: M's captions depend less on the image (content-token gap 0.62 against N-dist's 0.82), so with the upper image rows on the text projections, text takes less from the image, rather than reading the same amount at a different cost.
Against the Tillicum anchor as the zero point the share is the same, −0.199 [−0.257, −0.150], so the cluster term is not what moves it.

CAPEval and the centroid probe come from seed's evaluation on its cluster (`results/seed-delivery-progress-20261113-a02/n-midswitch/tier_a.json`): M's one judge pass over the 300 images (the owner's rule), against the comparators' committed three-pass judgements.
M's per-image verdicts are in `results/n-midswitch/judge/pass-1/` (from seed's closeout, [PR 116](https://github.com/leo1oel/small-vlm/pull/116); `verdicts.jsonl` sha256 `95117d47…`, equal to seed's `judge-validation.json`), so `readout.py`'s CAPEval contrasts are paired over the images.

| Arm                     | Judge passes | CAPEval C, pass 1 (mean) | CAPEval P, pass 1 (mean) | Centroid probe, last layer (best) | Captions looping / at the 2,048 cap |
| ----------------------- | -----------: | ------------------------ | ------------------------ | --------------------------------- | ----------------------------------- |
| M                       |            1 | 42.15 [39.36, 45.01]     | 35.18 [32.32, 38.10]     | 0.299 (0.391)                     | 42 / 25                             |
| N-dist (merlin)         |            3 | 41.90 (43.41)            | 39.94 (38.56)            | not recorded                      | 47 / 28                             |
| N-dist, Tillicum anchor |            3 | 42.35 (43.02)            | 38.86 (38.40)            | 0.383 (0.507)                     | 47 / 28                             |
| X-dist (merlin)         |            3 | 46.53 (46.85)            | 46.35 (45.94)            | not recorded                      | 48 / 29                             |
| R-SEP                   |            3 | 42.85 (43.13)            | 44.67 (44.30)            | 0.701 (0.714)                     | 42 / 27                             |
| P, two-pass             |            3 | 44.41 (45.28)            | 48.93 (47.91)            | not recorded                      | 40 / 27                             |

M's intervals are seed's two-level image bootstrap; the comparators' passes are E1.1's (`2026-10-14-p1a-e11-factorial-0p6b`), SMA-56's (`2026-10-20-readdepth-selfret-2x2-0p6b`) and SMA-65's (`2026-11-07-twopass-reader`, on its branch), and their centroid values come from the same tier-A records where those recorded one.

Paired contrasts over the 300 images (`eval_stats`' image and judge-pass bootstrap), in pp, with SMA-64's verdict at the 2.0 pp margin applied here (the readout prints the intervals):

| Contrast                                 | C                               | P                            |
| ---------------------------------------- | ------------------------------- | ---------------------------- |
| M − N-dist (merlin), every pass          | −1.27 [−4.21, +1.66] unresolved | −3.38 [−6.22, −0.51] worse   |
| M − N-dist (merlin), pass 1              | +0.25 [−2.54, +3.12] unresolved | −4.75 [−7.65, −1.92] worse   |
| M − N-dist, Tillicum anchor, every pass  | −0.87 [−4.11, +2.38] unresolved | −3.22 [−6.37, −0.08] worse   |
| M − N-dist, Tillicum anchor, pass 1      | −0.21 [−3.37, +3.01] unresolved | −3.68 [−6.95, −0.52] worse   |
| M − X-dist (merlin), every pass          | −4.71 [−7.57, −1.86] worse      | −10.76 [−13.78, −7.72] worse |
| M − X-dist (merlin), pass 1              | −4.38 [−7.15, −1.65] worse      | −11.16 [−14.15, −8.21] worse |

Precision is worse than N-dist's at the margin in every pairing, against merlin's N-dist and the Tillicum anchor, on every pass and on pass 1 alone.
Coverage is level on the point estimates (within 1.3 pp of N-dist), but the paired intervals reach beyond −2.0 pp, so by SMA-64's rule it is unresolved rather than a match; the earlier unpaired reading called it level on the point estimates alone.
The CAPEval reading of M is otherwise what the unpaired summaries said, and it does not change the primary reading.
So M's captions cover as much as N-dist's, but more of what they say is wrong, which fits text taking less from the image.
The centroid probe reads less ImageNet class information from M's image rows than from the anchor's, 0.299 against 0.383 at the last layer and 0.391 against 0.507 at the best, so running the upper image rows on the text projections leaves them less class-separable as well.

Checks on M's rows.
The scorer's cross-entropy on COCO-1000's first image equals the full model forward exactly (4.28446 both, `first_image_full_forward_validation`), and the returned `config.json` records `visual_expert_layers` 0-13.
M's ReCap-256 deficit against N-dist, +0.0053 nats, matches its training-loss deficit against the Tillicum N-dist anchor late in training (+0.0048 over steps 10,001-22,667 and +0.0044 over the last 500, the same samples at every step), so the rescored checkpoint behaves as it trained.
Every one of the 22,667 logged losses is finite, and the final 500-step mean loss is 1.396 against the anchor's 1.392.

Caveats.
One seed, as for every cell of the 2x2.
M is "B plus part of A", not a clean B: layers 1-14 still encode the image on the image weights, and text in those layers reads keys and values the image projections made.
M also has 88.1M fewer parameters than N-dist, since image and text rows share one set of Q/K/V/O in layers 15-28, so a capacity or interference cost in the shared projections is a competing reading of the deficit; P shares every weight between image and text rows and still closes 95%, so sharing alone does not cost this much once text reads a fully encoded image.
Seed's own tier-A records for M (COCO-1000, ReCap-256, POPE, SugarCrepe, ImageNet-100, geometry) are SHA-bound on its cluster (`results/seed-delivery-progress-20261113/evaluation-resume-evidence.json`) but not yet collected here; once they are, they cross-check these rows.
One cross-check already holds: the ImageNet-100 per-image rows scored here are byte-identical to seed's (`imagenet100_zeroshot.jsonl`, sha256 `5310f3f6…` in both), so the two clusters' scorers agree exactly on M's checkpoint.

The two parts below do not depend on M; both came from the readout dry run (job 448237, `results/` rows at `a145b40c`), and job 463270's `readout.json` recomputes them on the same draws with the same values.

### The cluster term is small, measured on both N-dists

M now trains on seed's cluster with its comparators, so this is no longer the load-bearing check it was when M was going to train on Tillicum; it stays because it bounds the cluster term for the two Tillicum rows the readout still uses (the anchor and the read-depth cell).
SMA-56's Tillicum N-dist run, the same recipe and seed on 4 x H200, matches merlin's `n-dist-s42` on all 18 measurements of the readout at their own margins: COCO-1000 content-token NLL −0.0016 [−0.0051, +0.0017] and caption-token NLL −0.0003 [−0.0034, +0.0027] nats (margin 0.012, reproducing SMA-56's own check), ReCap-256 NLL +0.0001 [−0.0001, +0.0003] (0.003), the six POPE AUROCs between −0.0064 and −0.0009 (0.01), the four SugarCrepe accuracies between −0.0025 and +0.0023 (0.01), and ImageNet-100 −0.0050 [−0.0110, +0.0000] period-free and +0.0000 [−0.0090, +0.0090] in the committed form (0.02).
In shares of G the anchor sits at 0.005 [−0.005, 0.015] on content-token NLL, so the cluster contributes about half a percent of G where the cells of the 2x2 differ by tens of percent.
Two POPE AUROCs have CIs that exclude zero while staying inside the margin (image-only −0.0039 and gray-referenced −0.0064), and on gray-referenced POPE G itself is only 0.029, so that one measurement's shares of G carry a cluster term of about 0.2; POPE gray-referenced is read on the raw contrast there rather than as a share.
Every arm is compared with both N-dists, and the primary reading uses merlin's N-dist as the zero point, which is now also M's training cluster.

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

- 2026-11-11: **the run moved to `seed`.** Tillicum's `gpu-h200` queue put the 4-GPU job four days out (estimate 2026-11-14), the owner said that is too late and that seed may take it ("有点晚, 可以交给 seed 也行"), and firstmate relayed that with `urgent` QoS declined for this arm (2x billing, and the arm carries the "B plus part of A" confound).
    Job 447963 was cancelled before it started, so it billed nothing; nothing else was queued, since it was submitted with `--no-eval`.
    The spec moved back to `proposed` with `runner: seed`, `commit:` and `cluster:` cleared and `jobs:` emptied for seed's own ids, and `return_checkpoints` now asks for the four milestones so the returned checkpoints can be rescored here.
    The redirect improves the comparison: N-dist, X-dist, R-SEP and P all trained on merlin, so M trained there too removes the training-cluster term the Tillicum plan had to bound with an anchor.

- 2026-11-11: what carries over to seed, all on this PR: the arm (`exp-campaign-n-midswitch`, the campaign entry `n-midswitch`), its tests, the 400-step paired smoke, the Tillicum comparator rows under `results/`, `score.sh` and `readout.py` for rescoring the returned checkpoint, and the readings set before any training ran.
    What seed does: steps 10 to 12 of the runbook, its own smoke, the one 4-GPU training job, tier A with `PASSES=1`, the checkpoint return, then `collect`.

- 2026-11-11: `branch:` is empty because this PR is firstmate's task branch `fm/svlm-midswitch-arm`, which the Linear identifier cannot be added to once the PR exists; `check` accepts an empty branch (as SMA-6 to SMA-9 have), and the issue links through the PR title instead. If the captain or firstmate would rather have the usual `exp/sma-<n>-<id>` branch, the PR has to be reopened from a renamed branch, which firstmate arranges.

- 2026-11-11: `readout.py` gained `--m-judge`, since M's rows now come from the Tillicum rescoring (`results/n-midswitch-s42/`) while its CAPEval judge pass comes from seed's evaluation (`results/n-midswitch/judge`); the defaults are exactly those two directories.

- 2026-11-11: the PR moved to the convention branch `exp/sma-68-2026-11-10-midswitch-arm`, which is where seed looks and what lets Linear link the issue (`experiments.py branch_name`).
    GitHub cannot retarget an open PR's head, so <https://github.com/leo1oel/small-vlm/pull/114> replaces <https://github.com/leo1oel/small-vlm/pull/113> with the same commits on the new branch, nothing rebased, and 113 is closed pointing at it.

- 2026-11-11: the captain moved SMA-68 to **Approved** at 07:55Z, while PR 113 was still open; `sync` copied the approval onto PR 114 as `exp:approved`.
    The head approved there (`23623f6b`) and PR 114's head differ only under `experiments/`, so the approval stands: `git diff --name-only 23623f6b <head> -- . ':!experiments'` prints nothing.
    Runner `seed` records `commit:` with its own `sync --no-linear` and launches; nothing is launched from Tillicum.

- 2026-11-12: runner seed prepared the approved native launch and pinned the scientific commit above. [Launch package and validation](setup/merlin-launch-20261112/README.md). The owner defined delivery closeout as all experiment data verified on Azure and a GitHub PR submitted; W&B sync and PR merge do not gate that delivery criterion. Formal runs are still gated on completed smoke evidence.

- 2026-11-12: runner seed stopped original smoke `ddfdf3c16094ea18` during input preparation, before any training step, after finding the runner checkpoint-copy manifest omitted the original RawImageProcessor sidecar. A fresh a02 smoke `b828112a1e115a05` includes and validates all ten original checkpoint files. [Deployed package, six CPU cases, composition and terminal evidence](setup/merlin-launch-repair-a02/). Scientific code, full input manifest, seed, batch and all experiment settings are unchanged. Formal runs remain gated on the complete smoke.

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

- 2026-11-13: the owner explicitly requested direct formal training and removal of the historical host/GPU UUID blacklist. 1 original formal arm(s) are submitted at the approved science commit, seed 42, four H100s each and 22,667 steps. The complete smoke gate is not claimed as passed; the observed SMA68 step-1 loss 11.258867263793945 is retained as an anchor. Runtime hardware capability and finite-metric checks remain. [Exact launch policy, configs and native receipts](setup/merlin-direct-formal-a11/launch-status.json). Evaluation and full Azure delivery remain required.

- 2026-11-13: the results stage started on what seed had delivered, at firstmate's request: `checkpoint-22667` fetched from Azure on the Tillicum login node with every file's sha256 checked, scored on two MIG slices at `593e13e2` (463220 COCO-1000, ReCap-256 and ImageNet-100 in 35 min; 463221 POPE and SugarCrepe in 19 min), collected into `results/n-midswitch-s42/`, and read out with `readout.py --no-capeval` (463270, debug QoS, CPU only). The primary reading is in Results; CAPEval and the centroid probe wait for seed's rerun.

- 2026-11-13: seed delivered the final evaluation, the one CAPEval judge pass and the centroid probe (`results/seed-delivery-progress-20261113-a02/`). Its COCO-1000 content-token NLL, 4.740563, and ImageNet-100 top-1 (0.107 committed form, 0.137 period-free) equal the Tillicum rescoring. CAPEval and the centroid probe went into Results against the comparators' committed judgements. The paired CAPEval contrasts wait for M's per-image verdicts, which seed's judge wrote as `judge/pass-1/verdicts.jsonl` but which are not in git or on Azure yet; `experiments.py collect` of seed's `eval/n-midswitch` into `results/n-midswitch/` (the Run section's step) supplies them, and `readout.py` then runs with CAPEval.

- 2026-11-13: M's per-image CAPEval verdicts (seed's closeout, [PR 116](https://github.com/leo1oel/small-vlm/pull/116)) copied into `results/n-midswitch/judge/pass-1/` with their judge metadata, sha256 checked against seed's `judge-validation.json` (`95117d47…`), and `readout.py` rerun with CAPEval as CPU job 463704 (debug QoS); every non-CAPEval number in `readout.json` is unchanged (only ImageNet-100's source path now names the gzipped rows), and Results now carries the paired CAPEval contrasts.

## Seed recovery a12

The a11 run stopped at step 1: loss 11.260964393615723 versus the smoke reference 11.258867263793945 (relative difference 0.018626%). Source hashes, model/data identities, seed, precision, optimizer setup and first-batch counts match; the numerical cause is not proven. The 0.01% own-smoke cutoff was an operational direct-launch addition, not an approved SMA68 scientific criterion. Under the owner's request to repair and continue, a12 records this comparison diagnostically without marking the previous gate passed. Nonfinite values, changed first-batch counts and source/config identity mismatches still stop the run.

No resumable formal checkpoint exists: the preserved checkpoint-0 lacks optimizer, RNG and trainer state. Recovery starts from the original initialization into a separate output root; the failed output is retained. The approved model/trainer code and 4-H100, seed-42, 22,667-step scope are unchanged. Five anchor-policy CPU tests and seventeen downstream checks passed. [Policy, exact config, tests and native receipt](setup/merlin-recovery-a12/status.json). Training and full Azure delivery are pending.

## Seed delivery progress — 2026-11-13

The recovered formal run completed all 22,667 steps. All five retained model checkpoints / 50 files have passed Azure byte/SHA verification. [Model paths](results/seed-delivery-progress-20261113/checkpoints.json).

The first final-evaluation job stopped at the centroid probe because the operational input preparation enabled the 5,000-image ImageNet training subset only for `n-reader-joint`, although `n-midswitch` also uses the single-pass Tier-A route. The original COCO-1000, ReCap-256, likelihood and geometry records passed CPU completeness checks and are bound by exact bytes/SHA. The successor stages the existing HDFS centroid subset, verifies full local SHA, and runs only centroid plus caption generation before the original single CAPEval judge pass. It preserves the approved science head, checkpoint, samples and resource shape. Ten CPU recovery checks passed.

[Exact recovery evidence and native receipt](results/seed-delivery-progress-20261113/status.json). Overall Seed delivery remains in progress until the remaining evaluation and complete output/recovery archive have verified Azure receipts and final PR records.

## Seed delivery progress — 2026-11-13, final evaluation

The prescribed midswitch arm completed training, the final GPU evaluation (including geometry and centroid) and one 300-image CAPEval judge pass. All five retained model checkpoints / 50 files have full Azure byte/SHA verification. The complete output/recovery archive is still in progress; this snapshot does not mark overall Seed delivery complete.

| Arm         | COCO content-token NLL | COCO caption-token NLL | CAPEval C | CAPEval P |
| ----------- | ---------------------: | ---------------------: | --------: | --------: |
| n-midswitch |               4.740563 |               4.913892 |   42.1450 |   35.1831 |

[Bound result and model-delivery receipts](results/seed-delivery-progress-20261113-a02/status.json). [Model paths](results/seed-delivery-progress-20261113-a02/n-midswitch/checkpoints.json). Separate Tillicum readout and scientific decision rules retain their existing ownership.
