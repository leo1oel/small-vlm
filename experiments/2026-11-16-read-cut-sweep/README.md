---
id: 2026-11-16-read-cut-sweep
title: Prefix/suffix read cuts on N-dist, X-dist and P: at what depth does text read the image?
# proposed -> approved -> running -> results -> done, or abandoned (docs/experiment-workflow.md)
status: running
owner: firstmate (svlm-e1-cut-sweep)
# The agent that launches it once approved. The runner:<name> label on the Linear issue wins over this field; empty means tillicum, the captain's own agent (docs/experiment-workflow.md#runners).
runner: tillicum
question: Measured the same way on all three, does the native single-pass model read the image at a different decoder depth than the external tower and the shared-weight two-pass model, or is "native reads over all 28 layers" an artefact of where Stage-1 puts its distillation target?
pr:
# Linear issue (e.g. SMA-12) where the captain discusses and approves; `new --from-linear`, `new --create-linear` or `link` fills it.
linear:
branch: fm/svlm-e1-cut-sweep
# Full SHA the jobs run, recorded at approval. Later commits may only touch experiments/.
commit:
config: none (evaluation only; the committed final checkpoints of N-dist, X-dist and P)
launcher: experiments/2026-11-16-read-cut-sweep/sweep.sh per arm and cut, then readout.py
# The cluster profile the jobs run on (docs/clusters/<name>.md); required once launched.
cluster: tillicum
# Absolute path on the runner's cluster, normally $VLM_RUNS_ROOT/<id>.
output_root: /gpfs/projects/krishna/jiaweigu/firstmate/data/svlm-e1-cut-sweep/sweep
gpu_budget: no training; 48 scoring jobs and 3 preflight jobs on H200 MIG 1g.18gb slices
# The Slurm jobs (or, off Slurm, launch ids) whose completion finishes the run; move superseded jobs to the Log.
jobs: []
result:
# The TL;DR `sync` keeps at the top of the Linear issue, in plain words a researcher reads in 15 seconds: numbers with their interval, no job ids or internal arm names (docs/experiment-workflow.md#the-tldr).
tldr:
  question: Do the native model, the external tower and the shared-weight two-pass model read the image at different decoder depths, measured the same way on all three?
  answer:
  meaning:
  needs_decision:
  progress:
  eta:
  setup:
    Arms: N-dist (native, single pass), X-dist (external SigLIP2 tower), P (two-pass shared weights, scored on its two-pass path so the cut lands in its reading pass)
    Checkpoints: the committed final checkpoints at step 22,667, sha256-verified in every job
    Cut: text-query -> image-key attention edges removed over prefix(d) = layers [0,d) or suffix(d) = layers [d,28), d in {4, 7, 10, 14, 18, 21, 24}, plus the intact and full-cut anchors
    Scoring: COCO-1000 content-token NLL; POPE AUROC and SugarCrepe pooled accuracy, period-free
    Statistics: paired bootstrap on shared draws (10,000 over COCO images or SugarCrepe pairs, over POPE's 500 image clusters), retained fraction anchored 0 at the full cut and 1 intact, D20/D50/D80 of the suffix curve as devtools/mmvp_native_fusion_window.py defines them
    Compute: Tillicum, H200 MIG 1g.18gb slices
return_checkpoints: {steps: [], optimizer: false}
wandb:
  runs: {}
  report:
---

# Prefix/suffix read cuts on N-dist, X-dist and P

A reviewer's objection to the paper is that "the native model encodes the image over all 28 layers" could be an artefact of our Stage-1 design, which puts the SigLIP2 distillation target on layer 28, rather than a property of the native architecture; and that the claim about text reading the image at mid depth rests on a measurement taken on one architecture.
This is a firstmate task opened as a direct PR with no Linear issue.
It trains nothing, changes no committed result and does not touch the paper draft: it scores three checkpoints we already have, under one cut, on Tillicum MIG slices.

## Question and hypothesis

Section 3's cut asks, for a published native VLM, at what decoder depth removing text-query -> image-key attention stops changing the answer.
E1 asks the same of our three architectures at equal objective, data and parameter count:

- **N-dist**, native single pass: raw patches enter the decoder, the image is built and read in the same 28 layers.
- **X-dist**, external tower: a SigLIP2 tower builds the image outside the decoder and its rows are spliced in.
- **P** (SMA-65's `n-twopass`), shared-weight tower: the same 28 layers run twice, the first pass encoding the image and the second reading it.

If the paper's claim is about the native architecture, N-dist's reading should be spread later and more broadly over depth than X-dist's, whose image arrives fully formed at layer 1; P sits between them by construction and says whether "native" read depth survives when the encoding is moved into a separate pass of the same weights.

## Design

### Why there is no MMVP sweep here

The firstmate spec asked for `devtools/mmvp_native_fusion_window.py`, the tool behind the paper's Section 3 cut.
It cannot run on these checkpoints, for two independent reasons, and the captain's ruling was to report no MMVP substitute rather than approximate one:

1. The tool takes a published-model tag (`EVAL_TAGS`, from `imagenet_native_attentive_probe.MODEL_SPECS`: NEO, SAIL, Gemma4, Mono-InternVL, EVE2, Fuyu, LLaVA-1.5, Qwen2.5-VL), not a checkpoint path, and `FusionRunner.prepare` has no small-vlm adapter.
2. All three arms carry `conversation_version: "plain"` — they are caption-only Stage-2 models that were never trained to emit an option letter. MMVP's metric is the terminal A/B logit; at chance, the tool's primary statistic (which normalises by intact minus full-cut paired signal) has a vanishing denominator and every D20/D50/D80 comes out undefined.

Scoring MMVP's options by caption likelihood would be a different measurement from Section 3's strict paired statistic and is deliberately not done.
The forced choice here is instead POPE and SugarCrepe, which the committed tier-A suite already scores by caption likelihood for exactly this class of model.

### The cut, and why it is not the same edge set on all three

One definition, applied everywhere: **remove text-query -> image-key attention edges in a chosen set of decoder layers, and change nothing else.**
Image rows keep whatever attention the checkpoint gives them (N-dist's and P's bidirectional `image_encoder` image block stays bidirectional), text -> text attention is untouched, no row is removed or reordered, and no image key is exempt — the attention sink at the first image row is cut too, as E6 cuts it.

- `prefix(d)` cuts layers `[0, d)`: text may read the image only from layer `d + 1` on.
- `suffix(d)` cuts layers `[d, 28)`: text may read the image only in the first `d` layers.

`prefix(0)` and `suffix(28)` are the intact model; `prefix(28)` and `suffix(0)` are the full cut.

**A reader must not compare the three sweeps as if the cut removed the same thing.**

| Arm | What the cut removes | What it does not touch |
| --- | --- | --- |
| N-dist | text reading image rows that these same 28 layers are building, at the cut depths | the construction of the image rows, which keeps running at every layer |
| X-dist | text reading image rows that an external SigLIP2 tower already finished, outside the 28 layers | the tower, entirely: X-dist's read depth says nothing about where its image was *encoded* |
| P | text reading the image **in the reading (second) pass only** | the whole encoding pass, which runs exactly as committed |

So for N-dist the sweep mixes "when is the image ready" with "when does text take it", while for X-dist and P the image is ready before the read being cut (for X-dist before layer 1, for P at the end of pass 1).
That asymmetry is the point of the comparison, not a flaw in it, but it is the reason a bare "N-dist reads later than X-dist" would be the wrong sentence to take away.

### Tooling

No new cut is invented. `devtools/read_cut.py` dispatches between the two committed implementations of exactly this edge set:

- the single pass goes through E6's own installer (`e6_caption_cuts.install_text_image_cut_layers` with `edges_only`), which rebuilds the checkpoint's masks and intersects only the cut layers — the same code path `devtools/caption_attention_cuts.py` uses;
- the reading pass goes through C1's mask hook (`devtools/two_pass_split.py`), the committed way to act on a two-pass model's second pass alone, reached through the model's documented `_second_pass_intervention`.

Both scorers already funnel every image-conditioned forward through `attention_bridge_common.run_prepared_backbone`, so arming the cut there gives it to COCO-1000 (`paper_heldout_score.py`) and to POPE and SugarCrepe (`likelihood_suite.py`) at once, behind a `--read-cut` flag that defaults off and leaves the committed path bit for bit unchanged.

An external-tower checkpoint (`cross_modal_mask_mode: none`) loads on plain `sdpa`, which never reads the per-layer mask override, so its cut is carried by the attention-call hook instead.
Asking for `sdpa_xmodal` on X-dist to use one mechanism everywhere was tried and rejected: it is not numerically neutral, moving batched SugarCrepe caption likelihoods by up to 0.6 nats, which would have contaminated the intact anchor.

### Metrics

Every number is on the committed metric, so each cut's row is comparable with the readouts already in the repo:

- **COCO-1000 content-token NLL** (`paper_heldout_score.py`): every caption target but the last one and the EOS, token-weighted over the 1,000 images. The last target is where the closing period lands, so this metric is already period-free. Read as "what the model needs to describe the whole image".
- **SugarCrepe pooled accuracy, period-free** (`likelihood_suite.py --period-free`): the 7,511 positive / hard-negative caption pairs, a pair correct when the positive caption has the higher image-conditional likelihood. The two-alternative forced choice.
- **POPE AUROC, period-free**, image-only and gray-referenced: the 9,000 object statements over 500 images.

For each, the **retained** fraction anchors 0 at the full cut and 1 at the intact model, as `mmvp_native_fusion_window.py` anchors its paired MMVP signal, and the read-depth statistic is that tool's own: an isotonic fit of the suffix curve over normalised decoder depth, read at 0.2, 0.5 and 0.8 (D20/D50/D80).
`suffix(d)` keeps the reading in the first `d` layers, so the crossing is the depth by which text has taken the share of the image evidence it needs.

Statistics are the paired bootstrap the other readouts use (`devtools/eval_stats.py`): one set of 10,000 draws per benchmark, over COCO images, SugarCrepe pairs or POPE's 500 image clusters, shared by every cut of that arm, so a contrast between two cuts and a retained fraction are paired.

### Checkpoints

The committed final checkpoints at step 22,667, the same files `experiments/2026-11-10-sma65-tillicum-readout` scored; every job re-verifies the sha256 of `model.safetensors` before scoring and records it in `provenance.txt`.

| Arm | Path on Tillicum | `model.safetensors` sha256 | Path mode |
| --- | --- | --- | --- |
| N-dist | `/gpfs/scrubbed/jiawei/svlm-twopass-bench/returned/seed/2026-10-24-route-selfdistill/n-dist-s42/checkpoint-22667` | `c0367b7a0ba3b1aa3da02e2ad860a3f4db29045b28a26cc3af011ed368c84d5c` | single |
| X-dist | `/gpfs/scrubbed/jiawei/svlm-twopass-bench/xdist-tillicum/checkpoint-22667` | `bfae4cf9de5574ffa69bdbaaf266e31d7c0fe5e911db009e37cf0318851f3f48` | single |
| P | `/gpfs/scrubbed/jiawei/svlm-sma65-tillicum-score/ckpt/n-twopass-s42/checkpoint-22667` | `dcf0e890384e4f278dfff72c8e6d288477de4736bc2f7aca49710eb272b9ac76` | two_pass |

## Preflight

`preflight.sh` and `check.py` gate the sweep; `results/preflight/check-<arm>.json` holds the verdicts.
They assert, per arm, that

- the committed run, `--read-cut prefix:0` and `--read-cut suffix:28` agree on every COCO row to the last bit, and so do `prefix:28` and `suffix:0` — arming the cut is not itself a change, and the two spellings of each endpoint are one condition;
- `prefix:14`, `suffix:14` and the full cut all move the scores, so no cut is silently ignored;
- under the full cut the correct and the shuffled image give nearly the same content-token NLL, so the cut really does remove the image: what survives is the first caption target, which the last image row predicts and this cut deliberately does not touch;
- the cut lands on the reading pass for P and on the single pass for the other two, read back out of the recorded `read_cut` block;
- the committed run reproduces the committed rows of the readouts that already scored these checkpoints, image for image.

The scorers' own parity check (the batched scorer must equal the model's own forward) is kept, and runs with the cut disarmed: a single-pass cut lives in the prepared-batch helper and a reading-pass cut inside the model's forward, so the two sides of that check would otherwise be cut unevenly.

SugarCrepe scores texts in batches, so repeating a run moves a caption's summed log-likelihood by about 1e-5 nats in bf16 with no change at all; its identity checks allow 1e-3. COCO scores one sample at a time and does repeat exactly.

## Run

```bash
# preflight, one MIG slice per arm
D=/gpfs/projects/krishna/jiaweigu/firstmate/data/svlm-e1-cut-sweep
for A in n-dist x-dist p; do
  REPO=$PWD OUT=$D/preflight devtools/submit.sh eval --time=01:00:00 \
    experiments/2026-11-16-read-cut-sweep/preflight.sh $A
done
PYTHONPATH=$PWD/src:$PWD/devtools uv run --no-sync python \
  experiments/2026-11-16-read-cut-sweep/check.py $D/preflight <arm> $PWD

# the sweep: 3 arms x 16 cuts, one MIG slice each
bash experiments/2026-11-16-read-cut-sweep/launch.sh $D/sweep

# readout (CPU)
PYTHONPATH=$PWD/src:$PWD/devtools uv run --no-sync python \
  experiments/2026-11-16-read-cut-sweep/readout.py \
    --sweep $D/sweep --output-dir experiments/2026-11-16-read-cut-sweep/results
```

## Expected outputs

- `results/preflight/check-<arm>.json`: the preflight verdicts.
- `results/readout.json` and `results/readout.md`: every cut's value with its CI, its retained fraction with a paired CI, and the D20/D50/D80 read depth, per arm and benchmark.
- The per-item rows (COCO-1000, POPE and SugarCrepe for 48 conditions, about 77 MB) stay on the task's data directory, which `output_root` names; the readout is computed from them.

## Results

To be filled when the sweep finishes.

## Caveats

- One seed per arm, so the intervals cover image, pair and cluster resampling, not training-seed variation.
- The cut is an intervention on a trained model, not a trained ablation: it says where the trained model's text *does* read the image, not what the architecture could learn to do if trained with that restriction. SMA-67's Arm A is the trained counterpart for P.
- The first caption target is predicted by the last image row, which no cut here touches, so no cut drives the image dependence fully to zero.
- The three cuts are not the same edge set (see Design); read the comparison with the table above in hand.
- COCO-1000 is scored as COCO validation, not proven training-disjoint held-out data (`--allow-unverified-overlap`), the same footing as the readouts it anchors to.
