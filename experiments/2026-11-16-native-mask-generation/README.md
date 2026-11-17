---
id: 2026-11-16-native-mask-generation
title: "Native with its early read cut: do the captions get better, or only the COCO likelihood?"
# proposed -> approved -> running -> results -> done, or abandoned (docs/experiment-workflow.md)
status: results
owner: firstmate (svlm-native-mask-capeval)
# The agent that launches it once approved. The runner:<name> label on the Linear issue wins over this field; empty means tillicum, the captain's own agent (docs/experiment-workflow.md#runners).
runner: tillicum
question: "When N-dist's layers 1-14 text-query -> image-key reading is cut at evaluation time, do its GENERATED captions get better on CAPEval coverage and precision, and does its NLL on the long training-distribution captions of ReCap-256 improve too, or is E1's 0.199-nat gain confined to COCO's short references?"
pr: https://github.com/leo1oel/small-vlm/pull/124
# Linear issue (e.g. SMA-12) where the captain discusses and approves; `new --from-linear`, `new --create-linear` or `link` fills it.
linear:
branch: fm/svlm-native-mask-capeval
# Full SHA the jobs run, recorded at approval. Later commits may only touch experiments/.
commit:
config: "none (evaluation only; the committed final checkpoints of N-dist and P)"
launcher: "experiments/2026-11-16-native-mask-generation/launch.sh, then readout.py"
# The cluster profile the jobs run on (docs/clusters/<name>.md); required once launched.
cluster: tillicum
# Absolute path on the runner's cluster, normally $VLM_RUNS_ROOT/<id>.
output_root: /gpfs/projects/krishna/jiaweigu/firstmate/data/svlm-native-mask-capeval/run
gpu_budget: no training; 2 preflight jobs and 4 caption-plus-ReCap jobs on H200 MIG 1g.18gb slices, plus 4 judge jobs and the readout, which bill no GPU
# The Slurm jobs (or, off Slurm, launch ids) whose completion finishes the run; move superseded jobs to the Log.
jobs:
  - {id: 485497, arm: n-dist, kind: preflight}
  - {id: 485498, arm: p, kind: preflight}
  - {id: 485509, arm: n-dist, cut: none, kind: captions+recap}
  - {id: 485510, arm: n-dist, cut: none, kind: judge}
  - {id: 485511, arm: n-dist, cut: "prefix:14", kind: captions+recap}
  - {id: 485512, arm: n-dist, cut: "prefix:14", kind: judge}
  - {id: 485513, arm: p, cut: none, kind: captions+recap}
  - {id: 485514, arm: p, cut: none, kind: judge}
  - {id: 485515, arm: p, cut: "prefix:14", kind: captions+recap}
  - {id: 485516, arm: p, cut: "prefix:14", kind: judge}
# Log. Superseded, and why, so the record is not just a list of ids:
# 484837/484838, 484860/484862, 484885 preflights: the CHECK was wrong, not the cut
#   (the first generated token is predicted by the last image row; cross-image
#   comparisons were confounded by patch counts moving RoPE positions).
# 484997-485004, the first full run: INVALID. The cut was armed through a temporary
#   contextlib.ExitStack, which was garbage collected and disarmed it before any
#   caption was generated, so both arms captioned uncut while their metadata recorded
#   the cut. The fix commit and preflight.sh's script-path check cover it.
result: "No: the cut makes native's generation WORSE. Cutting layers 1-14 reading costs N-dist 3.23 pp [0.33, 6.07] of CAPEval coverage and 6.06 pp [2.93, 9.08] of precision, and costs it 0.0307 [0.0288, 0.0326] nats of ReCap-256 NLL on the long training-distribution captions, while E1's COCO-1000 content NLL improves by 0.199. The captions get 25% shorter (639 -> 483 mean words, 46 -> 12 looping) and the image/shuffled gap falls 0.2512 -> 0.1819, so the COCO gain is a caption-style match, not better image use. P degrades the same way, only more (-14.44 pp C, +0.103 nats ReCap). Native's early reading is less load-bearing than P's, but it is not useless, and the COCO improvement should not be the paper's core evidence."
# The TL;DR `sync` keeps at the top of the Linear issue, in plain words a researcher reads in 15 seconds: numbers with their interval, no job ids or internal arm names (docs/experiment-workflow.md#the-tldr).
tldr:
  question: "E1 found that stopping the native model from reading the image in its first 14 layers makes its COCO caption likelihood 0.199 nats better. COCO's reference captions are short and we trained on long ones, so that could be a style match rather than better use of the image. Do the captions the model actually writes get better too?"
  answer: "No. The captions get worse: the native model loses 3.2 pp [0.3, 6.1] of CAPEval coverage and 6.1 pp [2.9, 9.1] of precision when its early reading is cut, and its likelihood on the long captions it was trained on gets 0.031 [0.029, 0.033] nats per token worse. Only COCO's short references improve. The captions also get about a quarter shorter and loop a third as often, and the model's measured dependence on the image falls from 0.251 to 0.182 nats, so the COCO gain is a style match."
  meaning: "The COCO likelihood improvement should not be the evidence that native's early reading is useless or harmful; every other measurement of the same cut on the same checkpoint goes the other way. What the evidence does support is the comparative claim: native's early reading matters less than the two-pass model's, which loses 14.4 pp of coverage and 0.103 nats to the same cut. That is a difference of degree, and it holds on generation as well as on likelihood."
  needs_decision:
  progress: "finished; four arms, three judge passes each, after a first run was discarded to a silently disarmed cut"
  eta:
  setup:
    Arms: "N-dist (native, single pass) and P (two-pass shared weights, captioned and scored on its two-pass path), each intact and under prefix(14)"
    Checkpoints: "the committed final checkpoints at step 22,667, sha256-verified in every job"
    Cut: "E1's edge set (devtools/read_cut.py): text-query -> image-key edges removed in layers 1-14, image rows untouched, no image key exempt, armed on generation as well as on scoring"
    Scoring: "CAPEval coverage and precision over 300 images and 14,965 checklist items with three judge passes per arm; ReCap-256 caption NLL and its shuffled gap; caption length, cap and looping counts; E1's own COCO-1000 content-token rows, reused"
    Statistics: "paired bootstrap, 10,000 draws; CAPEval two-level (images, then one judge pass per image per arm); margins 2.0 pp on CAPEval and 0.003 nats on ReCap NLL"
    Compute: "Tillicum, H200 MIG 1g.18gb slices"
return_checkpoints: {steps: [], optimizer: false}
wandb:
  runs: {}
  report:
---

# Native with its early read cut: do the captions get better, or only the COCO likelihood?

E1 (experiments/2026-11-16-read-cut-sweep, [PR #122](https://github.com/leo1oel/small-vlm/pull/122)) cut text-query -> image-key attention in layers 1-14 of three architectures and found the asymmetry the paper wants to lean on: the native single-pass model **improves** by 0.199 [0.181, 0.218] nats of COCO-1000 content-token NLL when it loses its early reading, while the same cut costs the external tower +0.141 and the shared-weight two-pass model +0.135.

The objection this experiment answers is the captain's: **COCO's reference captions are short and these models were trained on long ReCap-style captions**, so a likelihood that improves when the image is taken away from the early layers could be the model drifting toward a style COCO happens to reward, not the model using the image better. A likelihood is not a caption. If the claim is "native's early reading is useless or harmful", the captions the model writes should get no worse, and ideally better.

So this is E1's cut, measured on what the model **generates**.

## Question

When N-dist's layers 1-14 reading is cut at evaluation time:

1. do its generated captions get better, on CAPEval coverage C and precision P?
2. does its NLL on **ReCap-256**, the training caption distribution, improve too, or only on COCO's short references?
3. and does the length and shape of the captions move, so that a style shift is visible rather than inferred?

P is in every arm as the contrast that should get worse: it shares N-dist's weights, objective and Stage-1 target, and E1 measured its cut as a clear loss. If P's captions degrade while N-dist's do not, the asymmetry is about generation too and not an artefact of one likelihood.

## Design

### Arms

Evaluation only, on the committed final checkpoints at step 22,667, each sha256-verified in every job.

| Arm | Path on Tillicum | `model.safetensors` sha256 | Path mode |
| --- | --- | --- | --- |
| N-dist | `/gpfs/scrubbed/jiawei/svlm-twopass-bench/returned/seed/2026-10-24-route-selfdistill/n-dist-s42/checkpoint-22667` | `c0367b7a0ba3b1aa3da02e2ad860a3f4db29045b28a26cc3af011ed368c84d5c` | single |
| P | `/gpfs/scrubbed/jiawei/svlm-sma65-tillicum-score/ckpt/n-twopass-s42/checkpoint-22667` | `dcf0e890384e4f278dfff72c8e6d288477de4736bc2f7aca49710eb272b9ac76` | two_pass |

Four conditions: each arm intact and each arm under `prefix:14`.
X-dist is skipped, as the spec allows: it is the arm E1 already showed behaves like P, and a generation cut on it would need a mechanism neither E1 nor this experiment has measured (see "What the cut does not cover").

### The cut is E1's, and it had to be taught to generate

The edge set is E1's exactly, through E1's own `devtools/read_cut.py`: **text-query -> image-key edges removed in layers 1-14, and nothing else** — image rows keep the attention the checkpoint gives them, text -> text attention is untouched, and **no image key is exempt, so the attention sink at the first image row is cut too, as E6 and E1 cut it**. On P the cut lands in the **reading** (second) pass only; its encoding pass runs exactly as committed.

What E1 shipped was not enough to answer this question. E1 armed the cut inside `run_prepared_backbone`, the prepared-batch helper its scorers use. Generation does not go through it, and generation has a half that teacher-forced scoring does not have: a **prefill followed by cached decode steps**. The prefill's 4D mask no longer shape-matches at a decode step, and the splice's record of which rows are image rows is gone by then, so a cut armed only on the prefill would leave **every generated token reading the image at every layer**. The captions would still look plausible, and the measurement would be worthless.

`ReadCut.model_forward` (this PR) arms the same cut on the model's own forward and on `generate`, with both halves taken from mechanisms the model already uses for this edge set:

- **Prefill**: the layer's `_xmodal_mask` override, intersected with the text-query -> image-key edge complement, as E6's installer does it. This is what `sdpa_xmodal_forward` actually attends with at a prefill, so editing the call's `attention_mask` there would be silently overwritten.
- **Cached decode**: a per-layer attention pre-hook shaped like `modeling_vlm._second_pass_cut_hook`, the committed hook that carries the trained early-read split's cut across a two-pass model's decode steps. It reads the cache length off `past_key_values`, pads the prompt's image rows out to it with False for every newly decoded text row, and rebuilds the implicit causal mask when SDPA elided it to `None`. Every decode query is text, so removing the image key columns there is the prefill's edge set exactly.

`--read-cut` defaults to `none` on both new callers and leaves the committed path bit for bit; `tests/test_read_cut_generate.py` and the preflight both check it.

### What the cut does not cover

A `cross_modal_mask_mode: none` checkpoint — the external tower, X-dist — loads on plain `sdpa` with no per-layer override, so its prefill mask is the attention call's own. `ReadCut.model_forward` refuses it rather than carrying its generation cut by an unvalidated mechanism. X-dist's **scoring** cut is unaffected and is what E1 published.

### Measurements

| What | How | Why |
| --- | --- | --- |
| CAPEval coverage C and precision P | the committed 300-image set and 14,965 checklist items, captions at the 2048-token cap under MATH SDPA and greedy decoding (`devtools/eval_capeval_caption.py`), judged by the committed Azure judge, **three passes per arm** (`devtools/eval_capeval_judge.slurm`) | the generation answer. Three passes because judge noise is 1-2 pp against a 2.0 pp margin |
| ReCap-256 caption NLL and its shuffled gap | `devtools/read_shock_score.py`, fp32, conditions `image,shuffled` | the direct style-mismatch test: ReCap is the training caption distribution, so an improvement confined to COCO's short references shows up here as no improvement |
| caption length and shape | `devtools/eval_stats.py caption-stats`: mean words and tokens, captions at the cap, looping captions | a length or style shift should be visible, not inferred |
| COCO-1000 content-token NLL | **E1's own committed rows**, read from its sweep directory and re-paired here | not rescored: this experiment's COCO column is the number E1 published |

`text_blocked` and the ReCap gates are dropped under a cut: the `cross_modal_text_image_gate` rebuilds the cut's own edges as an additive bias, so the two would compound.

### Statistics

The repo's committed machinery (`devtools/eval_stats.py`), 10,000 draws, every contrast **the same arm with the cut minus that arm intact**:

- **CAPEval**: the two-level paired bootstrap — resample the 300 images, shared by both arms, then draw one of the three judge passes per sampled image independently per arm, so judge noise widens the interval.
- **ReCap-256 and COCO-1000**: the paired image bootstrap on shared draws.
- Margins, as committed: **2.0 pp** on CAPEval C and P, **0.003 nats** on ReCap NLL.

### Preflight

`preflight.sh` and `check.py` gate the run; `results/preflight/check-<arm>.json` holds the verdicts. They assert, per arm:

- **committed** — the uncut generation run reproduces this checkpoint's committed CAPEval captions, image for image, so `--read-cut none` is the path the repo already measured (N-dist only; P has no committed two-pass caption file);
- **bites** — `prefix:14` changes the captions, so no cut is silently ignored;
- **forced** — with a **text-terminated** prompt (the trained read token appended, so the prompt does not end in an image row) and every image resized to the same square, the **full** cut makes four different images produce **one byte-identical caption**, where intact they produce four distinct ones. This is the check that catches a prefill-only cut: with no text→image edge anywhere, nothing a decode step reads can carry the image, so any surviving dependence is the cache. Both arms: 1 distinct under the cut, 4 intact;
- **blind** — the same full cut under the **committed** `plain` prompt, which is image rows *only*. Here the captions must **diverge at the first generated token** (`longest_shared_prefix: 0`), and must *not* be identical: with `plain_caption_read_token: False` the first token is predicted by the last image row, which this edge set never touches. The earlier version of this check asserted identical captions and failed for that reason — the premise was wrong, not the cut;
- **delayed** (N-dist) — `prefix:14` generates the same tokens as the checkpoint's own delayed-fusion schedule, `cross_modal_text_fusion_start_layer = 15`, whose mask is `build_image_encoder_mask(text_reads_image=False)`: the fused mask minus every text-query -> image-key edge, the sink included. An independent implementation of the same edge set, by model code;
- **reading** (P) — the cut reports itself on the reading pass, and a single-pass forward after a cut generation is unchanged, so the encoding pass that builds the rows being read was never touched;
- **off path on the scoring half** — an uncut ReCap-256 run reproduces the committed rows of this checkpoint (per sample, in nats per token: N-dist's committed rows were scored on the seed cluster, so the tolerance is hardware, not bits). N-dist agrees to 5.9e-07; P is bit for bit;
- **script path** — the gate the first full run did not have. It runs the **entry points `launch.sh` actually calls** — `eval_capeval_caption.py` and `read_shock_score.py` — once with `--read-cut none` and once with `prefix:14`, and fails unless the two differ. A cut armed correctly inside the library and disarmed before the script used it passes every check above and fails this one.

## Run

```bash
# preflight, one MIG slice per arm
D=/gpfs/projects/krishna/jiaweigu/firstmate/data/svlm-native-mask-capeval
for A in n-dist p; do
  REPO=$PWD OUT=$D/preflight devtools/submit.sh eval --time=02:00:00 \
    experiments/2026-11-16-native-mask-generation/preflight.sh $A
done
PYTHONPATH=$PWD/src:$PWD/devtools uv run --no-sync python \
  experiments/2026-11-16-native-mask-generation/check.py $D/preflight <arm> $PWD

# the four arms and their judges
bash experiments/2026-11-16-native-mask-generation/launch.sh $D/run

# readout (CPU)
PYTHONPATH=$PWD/src:$PWD/devtools uv run --no-sync python \
  experiments/2026-11-16-native-mask-generation/readout.py \
    --run $D/run --e1-sweep /gpfs/projects/krishna/jiaweigu/firstmate/data/svlm-e1-cut-sweep/sweep \
    --output-dir experiments/2026-11-16-native-mask-generation/results
```

## Expected outputs

- `results/preflight/check-<arm>.json`: the preflight verdicts.
- `results/readout.json` and `results/readout.md`: every contrast with its interval, each arm's own CAPEval, ReCap and caption-shape numbers, and the verdict against each committed margin.
- The captions, the judge passes' `verdicts.jsonl` and the ReCap rows stay on the task's data directory, which `output_root` names.

## Results

**The captions get worse, and so does the likelihood on the training caption distribution. Only COCO improves.** `results/readout.md` holds every contrast; each row below is that arm with `prefix:14` minus the same arm intact, paired, 10,000 draws.

| Arm | CAPEval C | CAPEval P | ReCap-256 NLL | COCO-1000 content NLL (E1's rows) |
| --- | ---: | ---: | ---: | ---: |
| **N-dist** | **-3.23 [-6.07, -0.33]** | **-6.06 [-9.08, -2.93]** | **+0.0307 [0.0288, 0.0326]** | **-0.1993 [-0.2179, -0.1811]** |
| P | -14.44 [-17.33, -11.47] | -9.38 [-12.54, -6.22] | +0.1029 [0.0988, 0.1072] | +0.1347 [0.1026, 0.1664] |

Higher is better for C and P; lower is better for both NLLs. All eight contrasts exclude zero, and all eight point estimates clear their committed margin (2.0 pp on CAPEval, 0.003 nats on ReCap NLL). N-dist's coverage is the only one whose interval reaches back inside the margin (-0.33 pp at the near end); see Caveats.

The native row is the answer. **N-dist's COCO likelihood improves and everything else about it degrades.** Its generated captions lose 3.2 pp of coverage and 6.1 pp of precision, and its likelihood on ReCap-256 — the distribution it was actually trained on — gets 0.031 nats per token *worse*, ten times the margin. The 0.199-nat COCO gain is not a general improvement that COCO happens to see; it is specific to COCO.

### Each arm's own numbers

| Arm | Cut | C | P | yes-rate | ReCap NLL | image/shuffled gap | mean words | at the 2048 cap | looping |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| N-dist | intact | 41.56 | 40.78 | 16.94 | 1.3944 | 0.2512 | 639 | 29 | 46 |
| N-dist | prefix(14) | 38.33 | 34.72 | 13.31 | 1.4251 | 0.1819 | 483 | 16 | 12 |
| P | intact | 47.35 | 45.91 | 21.74 | 1.3638 | 0.3027 | 656 | 24 | 48 |
| P | prefix(14) | 32.91 | 36.53 | 12.02 | 1.4667 | 0.1732 | 500 | 12 | 21 |

### The mechanism is visible, not inferred

The cut makes the captions **shorter**: N-dist drops from 639 to 483 mean words, from 29 captions at the 2048-token cap to 16, and from 46 looping captions to 12. P moves the same way (656 -> 500 words, 24 -> 12 at the cap, 48 -> 21 looping). This is exactly the confound the captain named. COCO's references are short; a model that writes 25% less and loops a third as often will score better against them whether or not it understands the image any better — and the per-token likelihood of a shorter, blander continuation improves on a short reference for reasons that have nothing to do with vision.

The direct test settles it. On **ReCap-256**, the long training-distribution captions, the same cut makes N-dist *worse*. If the early reading were useless, removing it should not cost anything on the distribution the model was trained to model. It costs 0.031 nats per token.

The read-shock gap says the same thing in the model's own terms: N-dist's image-versus-shuffled gap falls from 0.2512 to 0.1819 nats (-0.0693 [-0.0732, -0.0656]). The cut model is still using the image, but **less**. "The model depends on the image less, and writes shorter captions" is a description of a model that reads worse, not one that was being held back by its early reading.

### N-dist and P differ in degree, not in direction

P was the contrast expected to get worse, and it does: -14.44 pp of coverage, +0.103 nats of ReCap NLL, +0.135 on COCO. N-dist is less damaged than P on every axis — the asymmetry E1 found is real, and native's early reading is evidently **less load-bearing** than the two-pass model's. But "less load-bearing" is a much weaker claim than "useless or harmful", and on generation the two arms point the same way. The sign flip E1 reports exists on COCO's likelihood alone.

### What this means for the paper

E1's native COCO improvement should **not** carry the claim that early reading is useless or harmful. On every other measurement of the same intervention on the same checkpoint — generated-caption coverage, precision, yes-rate, training-distribution likelihood, and the model's own dependence on the image — the cut hurts N-dist. The defensible version of the finding is the comparative one: native's early reading matters *less* than the two-pass model's (-3.2 vs -14.4 pp of coverage; +0.031 vs +0.103 nats of ReCap NLL), which is a statement about degree that all the evidence supports, rather than a sign flip that only one short-reference benchmark shows.

## Caveats

- One seed per arm, so the intervals cover image and judge-pass resampling, not training-seed variation.
- The cut is an intervention on a trained model, not a trained ablation: it says what the trained model's generation does without its early reading, not what the architecture could learn if trained that way.
- CAPEval here is the repo's CAPEval-**style** protocol: the official prompt, parser and aggregation at commit `4097b9c8`, with the official Qwen2.5-72B text judge replaced by an Azure OpenAI GPT deployment.
- X-dist is not in this experiment (see "What the cut does not cover"), so the generation comparison is native against the shared-weight two-pass model, not against the external tower.
- The COCO-1000 column is E1's measurement re-paired, not an independent one; it is here so the three likelihoods can be read side by side.
- **Coverage is length-sensitive and the cut shortens captions**, so part of N-dist's -3.23 pp of C is mechanical: a caption that says less covers fewer checklist items. Precision is the contrast that does not have this problem — it asks what fraction of the items the caption *did* address were right — and it falls further (-6.06 pp). The captions are not merely shorter; the claims they do make are more often wrong.
- The N-dist CAPEval interval is the widest number here (-3.23 [-6.07, -0.33]) because the three intact judge passes spread 1.77 pp on C, and the two-level bootstrap carries that. It excludes zero and its point estimate clears the 2.0 pp margin, but the near end of the interval (-0.33 pp) does not, so the honest reading of N-dist's coverage alone is "worse, by somewhere between a little and a lot". It is the one contrast where a fourth judge pass would meaningfully narrow the answer. N-dist's precision contrast does not have this problem — its whole interval is past the margin — and neither do ReCap or COCO, which have no judge in them. 