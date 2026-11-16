---
id: 2026-11-16-native-mask-generation
title: "Native with its early read cut: do the captions get better, or only the COCO likelihood?"
# proposed -> approved -> running -> results -> done, or abandoned (docs/experiment-workflow.md)
status: running
owner: firstmate (svlm-native-mask-capeval)
# The agent that launches it once approved. The runner:<name> label on the Linear issue wins over this field; empty means tillicum, the captain's own agent (docs/experiment-workflow.md#runners).
runner: tillicum
question: "When N-dist's layers 1-14 text-query -> image-key reading is cut at evaluation time, do its GENERATED captions get better on CAPEval coverage and precision, and does its NLL on the long training-distribution captions of ReCap-256 improve too, or is E1's 0.199-nat gain confined to COCO's short references?"
pr:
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
  - {id: 484976, arm: n-dist, kind: preflight}
  - {id: 484886, arm: p, kind: preflight}
  - {id: 484997, arm: n-dist, cut: none, kind: captions+recap}
  - {id: 484998, arm: n-dist, cut: none, kind: judge}
  - {id: 484999, arm: n-dist, cut: "prefix:14", kind: captions+recap}
  - {id: 485000, arm: n-dist, cut: "prefix:14", kind: judge}
  - {id: 485001, arm: p, cut: none, kind: captions+recap}
  - {id: 485002, arm: p, cut: none, kind: judge}
  - {id: 485003, arm: p, cut: "prefix:14", kind: captions+recap}
  - {id: 485004, arm: p, cut: "prefix:14", kind: judge}
# Superseded: 484837/484838 and 484860/484862/484885 preflights, whose checks were
# wrong rather than whose cut was (results/preflight and the test commit say how).
result:
# The TL;DR `sync` keeps at the top of the Linear issue, in plain words a researcher reads in 15 seconds: numbers with their interval, no job ids or internal arm names (docs/experiment-workflow.md#the-tldr).
tldr:
  question: "E1 found that stopping the native model from reading the image in its first 14 layers makes its COCO caption likelihood 0.199 nats better. COCO's reference captions are short and we trained on long ones, so that could be a style match rather than better use of the image. Do the captions the model actually writes get better too?"
  answer:
  meaning:
  needs_decision:
  progress: "preflight passed on both arms; the four arms and their judges are running"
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
- **blind** — under the **full** cut every image gets the *same* caption. Nothing in a generated caption is predicted by an image row, because the prompt ends in text, so any surviving image dependence is a decode step reading the cache. This is the check that catches a prefill-only cut;
- **delayed** (N-dist) — `prefix:14` generates the same tokens as the checkpoint's own delayed-fusion schedule, `cross_modal_text_fusion_start_layer = 15`, whose mask is `build_image_encoder_mask(text_reads_image=False)`: the fused mask minus every text-query -> image-key edge, the sink included. An independent implementation of the same edge set, by model code;
- **reading** (P) — the cut reports itself on the reading pass, and a single-pass forward after a cut generation is unchanged, so the encoding pass that builds the rows being read was never touched;
- **off path on the scoring half** — an uncut ReCap-256 run reproduces the committed rows of this checkpoint (per sample, in nats per token: N-dist's committed rows were scored on the seed cluster, so the tolerance is hardware, not bits).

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

_Pending; the jobs are running._

## Caveats

- One seed per arm, so the intervals cover image and judge-pass resampling, not training-seed variation.
- The cut is an intervention on a trained model, not a trained ablation: it says what the trained model's generation does without its early reading, not what the architecture could learn if trained that way.
- CAPEval here is the repo's CAPEval-**style** protocol: the official prompt, parser and aggregation at commit `4097b9c8`, with the official Qwen2.5-72B text judge replaced by an Azure OpenAI GPT deployment.
- X-dist is not in this experiment (see "What the cut does not cover"), so the generation comparison is native against the shared-weight two-pass model, not against the external tower.
- The COCO-1000 column is E1's measurement re-paired, not an independent one; it is here so the three likelihoods can be read side by side.
