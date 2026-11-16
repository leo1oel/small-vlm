---
id: 2026-11-16-read-cut-sweep
title: "Prefix/suffix read cuts on N-dist, X-dist and P: at what depth does text read the image?"
# proposed -> approved -> running -> results -> done, or abandoned (docs/experiment-workflow.md)
status: results
owner: firstmate (svlm-e1-cut-sweep)
# The agent that launches it once approved. The runner:<name> label on the Linear issue wins over this field; empty means tillicum, the captain's own agent (docs/experiment-workflow.md#runners).
runner: tillicum
question: "Measured the same way on all three, does the native single-pass model read the image at a different decoder depth than the external tower and the shared-weight two-pass model, or is the all-28-layer reading an artefact of where Stage-1 puts its distillation target?"
pr: https://github.com/leo1oel/small-vlm/pull/122
# Linear issue (e.g. SMA-12) where the captain discusses and approves; `new --from-linear`, `new --create-linear` or `link` fills it.
linear:
branch: fm/svlm-e1-cut-sweep
# Full SHA the jobs run, recorded at approval. Later commits may only touch experiments/.
commit: 6587fcb8bdb4a194939c1f558542205e36cea22d
config: "none (evaluation only; the committed final checkpoints of N-dist, X-dist and P)"
launcher: "experiments/2026-11-16-read-cut-sweep/sweep.sh per arm and cut, then readout.py"
# The cluster profile the jobs run on (docs/clusters/<name>.md); required once launched.
cluster: tillicum
# Absolute path on the runner's cluster, normally $VLM_RUNS_ROOT/<id>.
output_root: /gpfs/projects/krishna/jiaweigu/firstmate/data/svlm-e1-cut-sweep/sweep
gpu_budget: no training; 49 scoring jobs, 3 preflight jobs and 2 smoke jobs on H200 MIG 1g.18gb slices, 24.1 slice-hours measured (3.45 full-H200 hours, about $3.10), plus CPU readout jobs that bill no GPU
# The Slurm jobs (or, off Slurm, launch ids) whose completion finishes the run; move superseded jobs to the Log.
jobs:
  - {id: 484474, arm: n-dist, kind: preflight}
  - {id: 484475, arm: x-dist, kind: preflight}
  - {id: 484476, arm: p, kind: preflight}
  - {id: 484486, arm: n-dist, cut: none, kind: eval}
  - {id: 484487, arm: n-dist, cut: prefix:28, kind: eval}
  - {id: 484488, arm: n-dist, cut: prefix:4, kind: eval}
  - {id: 484489, arm: n-dist, cut: suffix:4, kind: eval}
  - {id: 484490, arm: n-dist, cut: prefix:7, kind: eval}
  - {id: 484491, arm: n-dist, cut: suffix:7, kind: eval}
  - {id: 484492, arm: n-dist, cut: prefix:10, kind: eval}
  - {id: 484493, arm: n-dist, cut: suffix:10, kind: eval}
  - {id: 484494, arm: n-dist, cut: prefix:14, kind: eval}
  - {id: 484495, arm: n-dist, cut: suffix:14, kind: eval}
  - {id: 484496, arm: n-dist, cut: prefix:18, kind: eval}
  - {id: 484497, arm: n-dist, cut: suffix:18, kind: eval}
  - {id: 484498, arm: n-dist, cut: prefix:21, kind: eval}
  - {id: 484499, arm: n-dist, cut: suffix:21, kind: eval}
  - {id: 484500, arm: n-dist, cut: prefix:24, kind: eval}
  - {id: 484501, arm: n-dist, cut: suffix:24, kind: eval}
  - {id: 484502, arm: x-dist, cut: none, kind: eval}
  - {id: 484503, arm: x-dist, cut: prefix:28, kind: eval}
  - {id: 484504, arm: x-dist, cut: prefix:4, kind: eval}
  - {id: 484505, arm: x-dist, cut: suffix:4, kind: eval}
  - {id: 484506, arm: x-dist, cut: prefix:7, kind: eval}
  - {id: 484507, arm: x-dist, cut: suffix:7, kind: eval}
  - {id: 484508, arm: x-dist, cut: prefix:10, kind: eval}
  - {id: 484509, arm: x-dist, cut: suffix:10, kind: eval}
  - {id: 484510, arm: x-dist, cut: prefix:14, kind: eval}
  - {id: 484511, arm: x-dist, cut: suffix:14, kind: eval}
  - {id: 484512, arm: x-dist, cut: prefix:18, kind: eval}
  - {id: 484513, arm: x-dist, cut: suffix:18, kind: eval}
  - {id: 484514, arm: x-dist, cut: prefix:21, kind: eval}
  - {id: 484515, arm: x-dist, cut: suffix:21, kind: eval}
  - {id: 484516, arm: x-dist, cut: prefix:24, kind: eval}
  - {id: 484517, arm: x-dist, cut: suffix:24, kind: eval}
  - {id: 484518, arm: p, cut: none, kind: eval}
  - {id: 484519, arm: p, cut: prefix:28, kind: eval}
  - {id: 484520, arm: p, cut: prefix:4, kind: eval}
  - {id: 484521, arm: p, cut: suffix:4, kind: eval}
  - {id: 484522, arm: p, cut: prefix:7, kind: eval}
  - {id: 484523, arm: p, cut: suffix:7, kind: eval}
  - {id: 484524, arm: p, cut: prefix:10, kind: eval}
  - {id: 484525, arm: p, cut: suffix:10, kind: eval}
  - {id: 484526, arm: p, cut: prefix:14, kind: eval}
  - {id: 484527, arm: p, cut: suffix:14, kind: eval}
  - {id: 484528, arm: p, cut: prefix:18, kind: eval}
  - {id: 484529, arm: p, cut: suffix:18, kind: eval}
  - {id: 484530, arm: p, cut: prefix:21, kind: eval}
  - {id: 484531, arm: p, cut: suffix:21, kind: eval}
  - {id: 484532, arm: p, cut: prefix:24, kind: eval}
  - {id: 484533, arm: p, cut: suffix:24, kind: eval}
  - {id: 484534, arm: x-dist, cut: none, kind: repeatability}
  - {id: 484614, arm: all, kind: readout}
  - {id: 484479, arm: x-dist, kind: repeatability-probe}
result: "All three architectures take their decisive read in the upper middle of the stack (about layers 14-24), the external tower included, so mid-depth reading is not an artefact of the native encoding schedule or of Stage-1's layer-28 target. What separates them is whether early reading is worth anything: N-dist loses its first 14 layers of reading and comes out 0.199 [0.181, 0.218] nats better on COCO-1000 content-token NLL, paying only 0.006 [0.001, 0.011] of SugarCrepe accuracy, while the same cut costs X-dist +0.141 [+0.108, +0.174] nats and 0.035 and P +0.135 [+0.103, +0.167] nats and 0.035. P matches the tower's read depth on all four benchmarks and differs from N-dist's on all four, despite sharing N-dist's weights, objective and layer-28 target, which removes the mechanism the reviewer proposes."
# The TL;DR `sync` keeps at the top of the Linear issue, in plain words a researcher reads in 15 seconds: numbers with their interval, no job ids or internal arm names (docs/experiment-workflow.md#the-tldr).
tldr:
  question: "Do the native model, the external tower and the shared-weight two-pass model read the image at different decoder depths, measured the same way on all three?"
  answer: "All three read the image in the upper middle of the decoder, roughly layers 14 to 24, the external tower included. The difference is at the bottom of the stack: the native model can lose every text-to-image read in layers 1 to 14 and come out 0.199 [0.181, 0.218] nats better on caption likelihood, for 0.006 of compositional accuracy, while the same cut costs the tower and the two-pass model +0.141 and +0.135 nats and 0.035 each. Cutting only the first four layers already costs those two 0.024 and 0.025 accuracy, where the native model's change is unresolved. The two-pass model, which shares the native model's weights and objective but reads an image its first pass already encoded, behaves like the tower on all four benchmarks."
  meaning: "Mid-depth reading is a property of how a caption-trained decoder uses image evidence, not of the native encoding schedule, since the tower shows it too and the tower's image never enters these 28 layers. The two-pass model is the control that matters: same weights, same objective, same layer-28 Stage-1 target, but an image that is ready before the read, and it reads like the tower. So the reviewer's explanation, that mid-depth reading is an artefact of the distillation target's position, does not hold. Native's early layers are not reading the image because there is not yet an image to read. A bare ordering claim is not supported: which of native and tower reads later flips between the caption benchmarks and POPE."
  needs_decision:
  progress: "all 49 scoring jobs done"
  eta:
  setup:
    Arms: "N-dist (native, single pass), X-dist (external SigLIP2 tower), P (two-pass shared weights, scored on its two-pass path so the cut lands in its reading pass)"
    Checkpoints: "the committed final checkpoints at step 22,667, sha256-verified in every job"
    Cut: "text-query -> image-key attention edges removed over prefix(d) = layers [0,d) or suffix(d) = layers [d,28), d in 4, 7, 10, 14, 18, 21, 24, plus the intact and full-cut anchors"
    Scoring: "COCO-1000 content-token NLL; POPE AUROC and SugarCrepe pooled accuracy, period-free"
    Statistics: "paired bootstrap on shared draws (10,000 over COCO images or SugarCrepe pairs, 2,000 over POPE's 500 image clusters), retained fraction anchored 0 at the full cut and 1 intact, D20/D50/D80 as devtools/mmvp_native_fusion_window.py defines them, read off the prefix curve"
    Compute: "Tillicum, H200 MIG 1g.18gb slices, 24.1 slice-hours"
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

That hypothesis was half right, and the half it got wrong matters: P does not sit between the two, it sits on the tower, and "N-dist reads later" holds on the caption benchmarks but reverses on POPE (Results).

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

### X-dist does not repeat bit for bit on the batched tasks

Repeating a run moves a caption's summed log-likelihood by about 1e-5 nats on N-dist and P, but on **X-dist by up to 0.65 nats**, with no change to the command at all.
`x-dist/intact-repeat` is a second no-cut run of the intact condition that measures it on the full sets:

| What repeats | X-dist, two identical runs |
| --- | --- |
| COCO-1000 content-token NLL | 4.333904 both times; largest per-image difference exactly 0 |
| SugarCrepe pooled accuracy, period-free | 0.75250 against 0.75223, a difference of 0.00027 |
| SugarCrepe pair decisions | 18 of 7,511 flip (0.24%) |
| SugarCrepe per-caption log-likelihood | up to 0.649 nats |

So the nondeterminism is confined to the batched text scoring (COCO, which scores one sample at a time, repeats exactly), and on the pooled metric this readout uses it is 0.0003 — far below every cut effect reported here.
It is a property of the external tower's checkpoint under batched scoring, not of the cut: it is present with `--read-cut` absent.
The preflight therefore asserts the pooled accuracy, not the per-item bits, for SugarCrepe.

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

Every number below is from `results/readout.md` and `results/readout.json`, computed from the per-condition rows the 49 jobs wrote.
One seed per arm, so the intervals cover image, pair and cluster resampling only.

### The headline

All three architectures take their decisive read in the **upper middle of the stack**, roughly layers 14 to 24 — the external tower included, whose image never passes through these 28 layers at all.
What separates them is not how deep they read but **whether the early layers' reading is worth anything**:

Paired against each model's own intact run, on the same resampled items:

| `prefix(14)` vs intact | COCO content-token NLL | SugarCrepe pooled, period-free |
| --- | ---: | ---: |
| N-dist | **-0.199 [-0.218, -0.181] better** | -0.006 [-0.011, -0.001] worse |
| X-dist | +0.141 [+0.108, +0.174] worse | -0.035 [-0.043, -0.028] worse |
| P | +0.135 [+0.103, +0.167] worse | -0.035 [-0.043, -0.028] worse |

- **N-dist can lose its first 14 layers of reading entirely and get *better***: 0.199 nats better on COCO, with the interval far from zero, while its SugarCrepe cost is 0.006 — real, but a fifth of what the same cut costs the other two.
- **X-dist and P lose immediately and by the same amount as each other**: `prefix(4)` alone already costs X-dist +0.108 [+0.077, +0.139] nats and P +0.137 [+0.107, +0.167], and 0.024 and 0.025 of SugarCrepe accuracy, where N-dist's `prefix(4)` SugarCrepe change is unresolved (-0.004 [-0.008, +0.001]).

### `prefix(d)`: reading cut in layers [0, d), kept above

**COCO-1000 content-token NLL** (lower is better; `prefix(0)` is intact, `prefix(28)` the full cut)

| Arm | 0 | 4 | 7 | 10 | 14 | 18 | 21 | 24 | 28 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| N-dist | 4.674 | 4.505 | 4.495 | 4.490 | **4.475** | 4.581 | 4.712 | 4.799 | 4.976 |
| X-dist | **4.334** | 4.442 | 4.440 | 4.426 | 4.475 | 4.540 | 4.622 | 4.701 | 4.929 |
| P | **4.353** | 4.490 | 4.479 | 4.458 | 4.487 | 4.559 | 4.639 | 4.718 | 4.943 |

The total image dependence differs too: intact to full cut is only 0.30 nats for N-dist against 0.60 for X-dist and 0.59 for P.

**SugarCrepe pooled accuracy, period-free** (higher is better)

| Arm | 0 | 4 | 7 | 10 | 14 | 18 | 21 | 24 | 28 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| N-dist | 0.721 | 0.717 | 0.719 | 0.716 | 0.715 | 0.705 | 0.700 | 0.693 | 0.690 |
| X-dist | 0.752 | 0.728 | 0.726 | 0.726 | 0.717 | 0.713 | 0.709 | 0.703 | 0.687 |
| P | 0.757 | 0.732 | 0.731 | 0.732 | 0.722 | 0.715 | 0.709 | 0.707 | 0.693 |

**POPE AUROC, image-only, period-free**

| Arm | 0 | 4 | 7 | 10 | 14 | 18 | 21 | 24 | 28 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| N-dist | 0.703 | 0.696 | 0.696 | 0.700 | 0.699 | 0.676 | 0.620 | 0.560 | 0.532 |
| X-dist | 0.722 | 0.733 | 0.734 | 0.737 | **0.752** | 0.743 | 0.709 | 0.653 | 0.529 |
| P | 0.721 | 0.727 | 0.730 | 0.734 | **0.744** | 0.729 | 0.695 | 0.640 | 0.520 |

On POPE **all three** are insensitive to cutting the early layers — X-dist and P score *above* intact at `prefix(14)` — and all three collapse towards chance only from layer 18 up.
The read a short judgement needs is in the upper middle for every architecture here.

### `suffix(d)`: reading kept in layers [0, d), cut above

**COCO-1000 content-token NLL** (`suffix(0)` is the full cut, `suffix(28)` intact)

| Arm | 0 | 4 | 7 | 10 | 14 | 18 | 21 | 24 | 28 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| N-dist | 4.976 | 5.003 | 5.002 | 4.964 | 4.953 | 4.781 | 4.687 | 4.679 | 4.674 |
| X-dist | 4.929 | **7.599** | 6.609 | 6.001 | 6.532 | 6.233 | 5.774 | 5.360 | 4.334 |
| P | 4.943 | **7.171** | 6.726 | 6.274 | 6.524 | 6.225 | 5.785 | 5.400 | 4.353 |

Letting X-dist read the image **only** in its first four layers costs 2.7 nats more than giving it no image at all (7.599 against the full cut's 4.929); P behaves the same (7.171).
N-dist shows almost none of it (5.003 against 4.976).
This is read shock in a clean form: image evidence delivered at a depth the model was not trained to receive it is worse than no evidence.

It also means the suffix retained curve is **not monotone** for X-dist and P, so an isotonic D50 read off it is misleading.
`readout.json` reports the crossing for both regimes with a `monotone` flag, and the readout leads with the prefix curve.

### Read depth as one number

The layer by which half the image benefit has been taken, from an isotonic fit of the prefix curve (`results/readout.json`, `read_depth`), with a paired bootstrap CI:

| Benchmark | N-dist | X-dist | P |
| --- | ---: | ---: | ---: |
| COCO-1000 content-token NLL | 24.6 [24.3, 24.9] | 21.4 [20.7, 22.0] | 21.3 [20.7, 22.0] |
| SugarCrepe pooled, period-free | 17.8 [16.2, 20.1] | 13.0 [10.4, 16.7] | 12.7 [10.3, 15.2] |
| POPE AUROC image-only, period-free | 21.1 [20.7, 21.5] | 24.9 [24.7, 25.1] | 24.6 [24.4, 24.8] |
| POPE AUROC gray-referenced, period-free | 18.0 [17.5, 18.6] | 25.4 [25.2, 25.6] | 25.6 [25.4, 25.7] |

Two things to read off it, and one not to.

- **X-dist and P agree on every one of the four**, within overlapping intervals, while N-dist differs from both on every one. The tower and the shared-weight two-pass model read at the same depths; the native single-pass model does not read at theirs.
- **The ordering flips with the benchmark.** Native reads *later* than the tower for the whole caption (24.6 against 21.4) and for SugarCrepe, and *earlier* for POPE (21.1 against 24.9, and 18.0 against 25.4 gray-referenced). So "native reads later" is not a statement this experiment supports on its own; "native reads somewhere else than the tower does, and P reads where the tower does" is.
- **Not to be read as a clean crossing:** every curve here is flagged `monotone: false`, prefix included, because a cut can score *above* intact (N-dist's COCO under `prefix(14)`, X-dist's and P's POPE under `prefix(14)`). The isotonic fit still returns a crossing, but it is a summary of a non-monotone curve, not a threshold the model passes once. The per-cut tables above are the primary evidence; this number is for comparison with Section 3's D50 only.

### What this says about the reviewer's objection

The objection is that "native encodes over all 28 layers" is an artefact of Stage-1 putting its distillation target on layer 28, not a property of the architecture.

1. **Mid-depth reading is not native's alone, so it cannot be an artefact of native's encoding schedule.** POPE collapses between layers 18 and 24 for all three arms, SugarCrepe behaves alike, and X-dist's image is built entirely outside these 28 layers. Mid-depth reading looks like how a caption-trained Qwen3 decoder uses image evidence, not like a consequence of where the native model's target sits.
2. **P is the decisive control.** P shares N-dist's weights, objective and layer-28 Stage-1 target, and differs only in that its image is already encoded when the cut pass reads it. P behaves like the tower, not like N-dist: `prefix(4)` costs it 0.14 nats at once, and its read depth matches X-dist's on all four benchmarks while differing from N-dist's on all four. If mid-depth reading were produced by the layer-28 target, P should have looked like N-dist. It does not, which removes the mechanism the objection proposes.
3. **The native/tower difference is about whether early reading is useful, not about how deep reading goes.** Native's early reading is useless and slightly harmful, because the image is not built yet; the tower's and P's is useful from layer 1, because theirs is ready. That is the paper's own account of what the native model spends its first half doing, measured with the same cut Section 3 uses.

What the experiment does **not** support is a bare "native reads deeper than the tower": the ordering of the D50s flips between the caption benchmarks and POPE.
The claim it does support is that native's reading is placed differently from the tower's, that the difference tracks when the image becomes available rather than which weights are used, and that mid-depth reading is common to all three architectures.

## Caveats

- One seed per arm, so the intervals cover image, pair and cluster resampling, not training-seed variation.
- The cut is an intervention on a trained model, not a trained ablation: it says where the trained model's text *does* read the image, not what the architecture could learn to do if trained with that restriction. SMA-67's Arm A is the trained counterpart for P.
- The first caption target is predicted by the last image row, which no cut here touches, so no cut drives the image dependence fully to zero.
- The three cuts are not the same edge set (see Design); read the comparison with the table above in hand.
- COCO-1000 is scored as COCO validation, not proven training-disjoint held-out data (`--allow-unverified-overlap`), the same footing as the readouts it anchors to.
