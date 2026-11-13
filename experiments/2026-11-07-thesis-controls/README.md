---
id: 2026-11-07-thesis-controls
title: 'Controls for the two-pass and separate-softmax thesis at 0.6B: R-SEP proper in the second pass, R-SEP with the joint softmax mass, and N-none run twice'
# proposed -> approved -> running -> results -> done, or abandoned (docs/experiment-workflow.md)
status: results
owner: firstmate (svlm-thesis-arms)
# The agent that launches it once approved. The runner:<name> label on the Linear issue wins over this field; empty means tillicum, the captain's own agent (docs/experiment-workflow.md#runners).
runner: seed
question: At 0.6B, does a native model with both of the tower's properties, two passes and a separate image softmax without the mixed read, gain from each additively, does R-SEP's gain come from its separate normalization rather than its new output map, and does the second pass need the visual prior?
pr: https://github.com/leo1oel/small-vlm/pull/102
# Linear issue (e.g. SMA-12) where the captain discusses and approves; `new --from-linear`, `new --create-linear` or `link` fills it.
linear: SMA-66
# Becomes exp/sma-12-2026-11-07-thesis-controls when linked, so Linear's GitHub integration links the PR.
branch: exp/sma-66-2026-11-07-thesis-controls
# Full SHA the jobs run, recorded at approval. Later commits may only touch experiments/.
commit: 9acf895ea5568ef2976b2d59b98e28cb93f0d538
config: exp-campaign-n-twopass-rsep, exp-campaign-n-reader-joint, exp-campaign-n-none-twopass (the model file follows --size)
launcher: uv run --no-sync python devtools/campaign.py submit <arm> --size 0.6b --seed 42 --no-eval [--mode smoke|full], then devtools/eval_tier_a.sh per checkpoint (SELF_DISTILL_PATH=two_pass for the two-pass arms), devtools/eval_tier_a.slurm scores for the rescored comparators, and devtools/inference_cost.py
# The cluster profile the jobs run on (docs/clusters/<name>.md); required once launched.
cluster: merlin
# Absolute path on the runner's cluster, normally $VLM_RUNS_ROOT/<id>.
output_root: $VLM_RUNS_ROOT/2026-11-07-thesis-controls
gpu_budget: 3 jobs x 4 GPUs x about 4.9-6.6 h, about 69 GPU-h for training (one seed per arm), plus smoke (about 3.5 GPU-h), evaluation (about 9 GPU-h) and 9 judge passes
# The Slurm jobs (or, off Slurm, launch ids) whose completion finishes the run; move superseded jobs to the Log.
jobs:
  - {"id": "2ecf91352bf318e4", "arm": "n-twopass", "kind": "smoke", "state": "COMPLETED"}
  - {"id": "b7521a129ec47aa1", "arm": "n-reader-sep", "kind": "smoke", "state": "COMPLETED"}
  - {"id": "44ee1ce30f6eadf7", "arm": "n-twopass-rsep", "kind": "smoke", "state": "COMPLETED"}
  - {"id": "c0703ecf1734baa1", "arm": "n-reader-joint", "kind": "smoke", "state": "COMPLETED"}
  - {"id": "47ba81e519d463b1", "arm": "n-none-twopass", "kind": "smoke", "state": "COMPLETED"}
  - {"id": "3a1b12f306e25daa", "arm": "n-twopass-rsep", "kind": "smoke-eval", "state": "COMPLETED"}
  - {"id": "5ae0e7b2eca94d47", "arm": "n-reader-joint", "kind": "smoke-eval", "state": "COMPLETED"}
  - {"id": "30115a0dc4f7992d", "arm": "n-twopass-rsep", "kind": "smoke-judge", "state": "COMPLETED"}
  - {"id": "2200bce09be3f531", "arm": "n-none-twopass", "kind": "smoke-eval", "state": "COMPLETED"}
  - {"id": "8335a77bc11fbe80", "arm": "n-reader-joint", "kind": "smoke-judge", "state": "COMPLETED"}
  - {"id": "969145a88863270e", "arm": "n-none-twopass", "kind": "smoke-judge", "state": "COMPLETED"}
  - {"id": "74962fe4d3b7caed", "arm": "n-twopass-rsep", "kind": "train", "state": "COMPLETED"}
  - {"id": "009a9f2f9c26a93f", "arm": "n-reader-joint", "kind": "train", "state": "COMPLETED"}
  - {"id": "0fc42bc741299b61", "arm": "n-none-twopass", "kind": "train", "state": "COMPLETED"}
  - {"id": "d7ba3e4c108e5523", "arm": "n-reader-s42", "kind": "comparator-eval", "state": "FAILED"}
  - {"id": "b349ec616c9bcc12", "arm": "n-none-s42", "kind": "comparator-eval", "state": "COMPLETED"}
  - {"id": "0f39d3c59429c60b", "arm": "n-twopass-rsep", "kind": "eval", "state": "COMPLETED"}
  - {"id": "ef802c6dab3055d2", "arm": "n-reader-joint", "kind": "eval", "state": "COMPLETED"}
  - {"id": "561758a660741c3c", "arm": "n-twopass-rsep-s42-twopass", "kind": "judge", "state": "COMPLETED"}
  - {"id": "dca6c3929ff62892", "arm": "n-none-twopass", "kind": "eval", "state": "COMPLETED"}
  - {"id": "0080b78f132af0fb", "arm": "x-none-s42", "kind": "comparator-eval", "state": "COMPLETED"}
  - {"id": "e62f8a430ffdb77f", "arm": "n-reader-joint-s42", "kind": "judge", "state": "COMPLETED"}
  - {"id": "551b2066976e2b75", "arm": "n-none-twopass-s42-twopass", "kind": "judge", "state": "COMPLETED"}
  - {"id": "dfdcbf1263f83a67", "arm": "imagenet65", "kind": "period-free-imagenet", "state": "COMPLETED"}
  - {"id": "713332cf2057c1a0", "arm": "n-twopass-rsep", "kind": "checkpoint-return", "state": "COMPLETED"}
  - {"id": "4bc0824236bc611e", "arm": "paired-readout", "kind": "compare", "state": "COMPLETED"}
  - {"id": "83002b6512bf51d3", "arm": "n-reader-joint", "kind": "checkpoint-return", "state": "COMPLETED"}
#  - {id: 123456, arm: baseline, kind: train}
  - {"id": "f93458eab7a18846", "arm": "n-none-twopass", "kind": "posttrain-eval", "state": "COMPLETED"}
  - {"id": "d4bc16d6b2f88397", "arm": "n-none-twopass", "kind": "posttrain-eval", "state": "COMPLETED"}
  - {"id": "baf22910e13ff7c0", "arm": "n-none-twopass", "kind": "posttrain-eval", "state": "COMPLETED"}
  - {"id": "5b534ce3ddceb72e", "arm": "n-none-twopass", "kind": "posttrain-eval", "state": "COMPLETED"}
  - {"id": "be860043fdea8f32", "arm": "n-none-twopass", "kind": "posttrain-eval", "state": "COMPLETED"}
  - {"id": "d5429b35c18ceb73", "arm": "n-reader-joint", "kind": "posttrain-eval", "state": "COMPLETED"}
  - {"id": "3f9945c1ef6dbba8", "arm": "n-reader-joint", "kind": "posttrain-eval", "state": "COMPLETED"}
  - {"id": "39542d186a411b11", "arm": "n-reader-joint", "kind": "posttrain-eval", "state": "COMPLETED"}
  - {"id": "c1d536c529d23831", "arm": "n-reader-joint", "kind": "posttrain-eval", "state": "COMPLETED"}
  - {"id": "75b533a0e830db55", "arm": "n-twopass-rsep", "kind": "posttrain-eval", "state": "COMPLETED"}
  - {"id": "951833be7f563a95", "arm": "n-twopass-rsep", "kind": "posttrain-eval", "state": "COMPLETED"}
  - {"id": "87587a0689d19f22", "arm": "n-twopass-rsep", "kind": "posttrain-eval", "state": "COMPLETED"}
  - {"id": "463d6e57bec86d69", "arm": "n-twopass-rsep", "kind": "posttrain-eval", "state": "COMPLETED"}
  - {"id": "b3da2b9673920f23", "arm": "n-twopass-rsep", "kind": "posttrain-eval", "state": "COMPLETED"}
  - {"id": "ea9fadd82b99759b", "arm": "inference-cost", "kind": "inference-cost", "state": "COMPLETED"}
  - {"id": "8765f6b8c146e307", "arm": "n-none-twopass", "kind": "checkpoint-return", "state": "COMPLETED"}
result: "P+SEP − P is worse on COCO content-token NLL (+0.226 [+0.198, +0.254] nats), CAPEval P (−3.7 pp) and SugarCrepe, so the separate softmax and two passes do not add (sub-additive on 5 of 6 benchmarks); R-SEP's gain splits between its normalization and its own output map (both count); without the visual prior the second pass hurts (P-none − N-none +0.064 nats)."
# The TL;DR `sync` keeps at the top of the Linear issue, in plain words a researcher reads in 15 seconds: numbers with their interval, no job ids or internal arm names (docs/experiment-workflow.md#the-tldr).
# question defaults to the question above; fill answer and meaning with the results; needs_decision names the decision the captain must make (sync labels the issue needs-decision while it is set) and is emptied once decided.
# progress and eta extend the Status line while it runs (sync counts Slurm jobs itself); setup is the key configuration at a glance, one row per setting.
tldr:
  question: The paper's thesis is that the tower beats the same distilled layers inside the native model through two properties that need no encoder parameters, running the image through the stack before text reads it (two passes) and a read of the image that does not compete with text in one softmax (R-SEP); do the two add up when combined properly, is R-SEP's gain the separate normalization or its new output map, and does the second pass help without the visual prior?
  answer: "No, they do not add. Giving the second pass a separate image softmax loses most of what the second pass gained: COCO content-token NLL is 0.23 nats worse than plain two-pass [0.20, 0.25] and CAPEval precision 3.7 pp lower [1.2, 6.3], leaving it level with the one-pass separate-softmax model. That model's own gain comes from both its separate normalization and its separate output projection for the image read, the projection being the larger share on 4 of the 5 benchmarks where it gains. Without the visual prior the second pass hurts (COCO +0.06 nats [0.04, 0.09], CAPEval coverage −4.9 pp [−8.2, −1.7])."
  meaning: "The thesis's two properties overlap instead of adding: in two passes the plain shared read already carries the gain, so the two-pass line continues without a separate image read and the paper should not state the decomposition as a sum. The second property is better stated as giving the image read its own output path, of which the separate normalization is one part, and serial composition only helps when there is a pretrained visual encoding to finish."
  needs_decision:
  progress: "all done on merlin: three trainings, their evaluations and milestones, comparator rescoring, the paired readout, inference cost and all fifteen checkpoint returns; the readout reproduced on Tillicum from the committed files"
  eta:
  # Training: arms and what differs, model, data, steps x batch, LR schedule, precision, seeds, compute. Analysis: checkpoints, eval sets, sample counts, compute.
  setup:
    Arms: three native controls, one run each; the two-pass model whose second-pass text reads text and image in separate softmaxes (no mixed read), the one-pass separate-softmax reader with the shared softmax's weighting kept, and the two-pass model started without the visual prior; compared with the native, tower, separate-softmax, two-pass and no-prior models already trained on the same cluster
    Model: Qwen3-0.6B, fully trainable; the ImageNet-distilled ARM-E Stage-1 prior for the first two, N-none's init (no prior) for the third; the two readers add 58.7M parameters each
    Data: encoder-recap-clean-v1, the sample order of every comparator
    Steps x batch: 22,667 steps x 64k tokens (about 1.28M captions)
    LR schedule: 2e-5 for every group, 3% warmup, cosine to 0
    Precision: fp32 master weights, bf16 autocast
    Seeds: 42 (one run per arm)
    Compute: seed cluster (merlin), 4 H100 per run, 65.5 GPU-h training (estimate 69) plus smoke and evaluation
# Checkpoints the runner uploads to Azure for later analysis (devtools/checkpoint_return.py): always the final one of every run, plus these steps; optimizer: true adds optimizer and resume state.
return_checkpoints: {steps: [1000, 2500, 5000, 10000], optimizer: false}
# W&B (project small-vlm, group = id; runs are named <id>/<arm>): `experiments.py wandb <id>` and `sync` fill runs with each arm's run URL; report is an optional W&B report URL.
wandb:
  runs: {}
  report:
---

# Controls for the two-pass and separate-softmax thesis at 0.6B: R-SEP proper in the second pass, R-SEP with the joint softmax mass, and N-none run twice

Runs on the external cluster (runner `seed`, cluster `merlin`, 4 H100 80 GB per run), where E1.1, SMA-58, SMA-59 and SMA-60 trained every comparator and SMA-65 (<https://github.com/leo1oel/small-vlm/pull/101>, approved) trains P and P+R.
It is designed to run alongside SMA-65 and to share its comparators and evaluation outputs.
The captain's standing instruction for this line (2026-11-07): "如果比较小的实验可以直接安排, 比较大的安排给 seed"; these are three full training runs, so they go to seed.
This PR adds two options behind default-off flags (`model.self_distill.second_pass_separate_sources` and `model.source_routed_attention.conditional_joint_mass`), three arm configs and launcher entries, an `interaction` command in `devtools/eval_stats.py`, their tests, and this spec.

## Question and hypothesis

The paper's working thesis is that the separate tower's advantage over the same distilled layers inside a native backbone comes from two properties that need no separate encoder parameters:

1. **Serial composition.**
    The image is encoded before it enters the layers that read it, as in the native two-pass path, where the single pass's final image rows re-enter the bottom of the same stack (SMA-64, SMA-65).
1. **A read whose normalization does not compete with text keys.**
    R-SEP (SMA-60) gives text a softmax over text keys and a separate softmax over image keys, the image message through a zero-initialized W_O, with the image keys removed from the text softmax.

The literature check (`/gpfs/projects/krishna/jiaweigu/firstmate/data/svlm-thesis-litcheck/report.md`, Section 5.2) lists the training controls a reviewer will ask for, and this experiment runs the three of them:

1. **The true R-SEP cell in the second pass (P+SEP).**
    The intended 2x2 is {one pass, two passes} x {shared softmax, separate image softmax}.
    SMA-65's P+R is not its fourth cell: it keeps the second pass's mixed read and adds an image-only softmax on top, which is the R-CE form that did nothing in the single pass (R-CE − N-dist −0.005 [−0.021, +0.011] nats caption-token, SMA-60).
1. **The joint-mass control for R-SEP (R-JOINT).**
    It keeps R-SEP's two paths and parameters, the text part through the native O and the image part through the zero-initialized W_O, but under the joint softmax, so it separates "the normalization" from "a new output map".
1. **The two-pass model without the visual prior (P-none).**
    N-none trained and evaluated two-pass, the native counterpart of X-none: serial composition should matter only when there is an encoding worth finishing.

The comparators, all seed 42 at step 22,667, trained and scored on merlin; S-own's two-pass row, the content-token column and the period-free ImageNet-100 column were scored on Tillicum from the returned checkpoints, and "n/a" means the record predates the field:

| Model (path)            | COCO content NLL ↓ | COCO caption NLL ↓ | ReCap NLL ↓ | CAPEval C | CAPEval P | POPE AUROC (image only) | SugarCrepe | ImageNet-100 (committed, period-free) |
| ----------------------- | -----------------: | -----------------: | ----------: | --------: | --------: | ----------------------: | ---------: | ------------------------------------: |
| N-none (E1.1)           |                n/a |             4.9771 |      1.4286 |      35.4 |      26.9 |                     n/a |        n/a |                                   n/a |
| X-none (E1.1)           |                n/a |             5.0051 |      1.4346 |      32.7 |      26.1 |                     n/a |        n/a |                                   n/a |
| N-dist (SMA-58)         |             4.6743 |             4.8627 |      1.3944 |      41.1 |      40.6 |                   0.665 |      0.756 |                          0.167, 0.179 |
| X-dist (SMA-58)         |             4.3339 |             4.5656 |      1.3642 |      44.9 |      47.5 |                   0.665 |      0.790 |                          0.209, 0.294 |
| R-CE (SMA-60)           |                n/a |             4.8577 |      1.3746 |      44.5 |      42.8 |                     n/a |      0.765 |                            0.242, n/a |
| R-SEP (SMA-60)          |             4.5941 |             4.8105 |      1.3727 |      43.1 |      44.3 |                   0.678 |      0.779 |                          0.235, 0.270 |
| S-own two-pass (SMA-64) |             4.4223 |             4.6587 |      1.3768 |      44.4 |      42.1 |                   0.670 |      0.790 |                          0.176, 0.211 |

On content-token NLL the gap G = N-dist − X-dist is 0.340 nats; the two-pass path closes 74% of it and R-SEP 24%, while R-SEP closes 72% of the ReCap-256 gap and 79% of the period-free ImageNet-100 gap (content-token rescore, `svlm-content-token-rescore`; period-free metric, `svlm-twopass-imagenet`).
The two properties look complementary, and the experiment asks three things:

1. **Do they add?**
    Expected: P+SEP − P is better on ImageNet-100 and CAPEval P, where R-SEP's single-pass gains were largest, and the interaction (P+SEP − P) − (R-SEP − N-dist) is near zero there.
    The uncertain part is that in the second pass every key is in the text format, so the competition R-SEP removes may be smaller there, which would make the interaction sub-additive.
1. **Is R-SEP's gain the normalization?**
    Expected: R-SEP − R-JOINT carries most of R-SEP − N-dist, since R-CE (the same W_O on a separately normalized message, with the mixed read kept) did nothing.
    The alternative is that the gain is moving the image part of the read onto its own output map, which R-JOINT − N-dist would show.
1. **Does the second pass need the prior?**
    Expected: P-none − N-none is small and P − P-none large, as the tower's X-none − N-none (+0.028 nats caption-token at seed 42, E1.1) shows that depth without a prior does not help.

## Design

### The three arms and what each changes

Each arm changes one thing in an arm that already ran or is approved, and `tests/test_campaign.py` checks the composed configs:

| Arm     | What runs                                                                                                                                                                               | Differs from its comparator by (composed config)                                                 | Parameters used        | Launcher arm / config                            |
| ------- | --------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- | ------------------------------------------------------------------------------------------------ | ---------------------- | ------------------------------------------------ |
| P+SEP   | SMA-65's two passes on the two-pass CE alone; second-pass text reads text keys alone in the plain softmax and the image rows alone in a separate softmax through a zero-initialized W_O | P+R: `self_distill.second_pass_separate_sources: true` (so P by that and the reader)             | 833.9M (+58.7M reader) | `n-twopass-rsep` / `exp-campaign-n-twopass-rsep` |
| R-JOINT | N-dist's single pass; text reads one joint softmax over text and image keys, its text part through the native O and its image part through a zero-initialized W_O                       | R-SEP: `source_routed_attention.conditional_joint_mass: true`                                    | 831.7M (+58.7M reader) | `n-reader-joint` / `exp-campaign-n-reader-joint` |
| P-none  | SMA-65's P on N-none's init: language-copied visual Q/K/V/O, a fresh patch stem, no Stage-1                                                                                             | N-none: exactly the five keys P differs from N-dist by; P: exactly as N-none differs from N-dist | about P's 775.2M       | `n-none-twopass` / `exp-campaign-n-none-twopass` |

One seed (42) per arm, three new training runs, no reruns and no extra seeds.
P+SEP and P-none are evaluated on their two-pass path, the path they train and are meant to run; R-JOINT on its single pass.

### The 2x2 and the normalization ladder

The factorial, every cell trained for the path it runs:

|            | shared softmax  | separate image softmax |
| ---------- | --------------- | ---------------------- |
| one pass   | N-dist (SMA-58) | R-SEP (SMA-60)         |
| two passes | P (SMA-65)      | **P+SEP** (this)       |

SMA-65's P+R is the R-CE form in two passes (mixed read kept, image-only softmax added), so P+SEP − P+R is the mixed read's removal in the second pass, as R-SEP − R-CE is in the first.

With t and i the text-only and image-only softmax messages of a text query and alpha_T, alpha_I = 1 − alpha_T the joint softmax mass on text and image keys (per query and head), the single-pass readers are, through the native O and the reader W_O:

| Reader  | Text query's attention output     | Step 0 (W_O = 0)                                   |
| ------- | --------------------------------- | -------------------------------------------------- |
| N-dist  | O(alpha_T t + alpha_I i)          | itself                                             |
| R-CE    | O(alpha_T t + alpha_I i) + W_O(i) | N-dist                                             |
| R-JOINT | O(alpha_T t) + W_O(alpha_I i)     | O(alpha_T t): N-dist with the image values dropped |
| R-SEP   | O(t) + W_O(i)                     | O(t): text blind to the image                      |

So R-JOINT − N-dist moves the image part of the same joint read from the native O to its own output map, and R-SEP − R-JOINT changes only the weights alpha_T, alpha_I to one: the normalization, on the same Q, K, V, O and W_O.
`tests/test_thesis_controls.py` checks the algebra by hand at one layer (both forwards, and alpha_T t and alpha_I i against the joint softmax's parts).

### The two new options

```diff
 second pass of P (self_distill.second_pass_image_reader, SMA-65)
   each layer, text queries:
-    out = O · softmax(q·K over all causal keys) V            # P+R: the mixed read stays
+    out = O · softmax(q·K over causal text keys) V           # P+SEP: second_pass_separate_sources
       + W_O · softmax(q·K over the image keys only) V        # W_O = 0 at step 0
   image-row queries and text before the first image row: the plain read, unchanged

 single pass of R-SEP (source_routed_attention.conditional_separate_sources, SMA-60)
   each layer, text queries:
-    out = O · softmax_T(q·K_T) V_T + W_O · softmax_I(q·K_I) V_I
+    p = softmax(q·K over text and image keys)                # conditional_joint_mass: N-dist's mixed softmax
+    out = O · (sum_T p V_T) + W_O · (sum_I p V_I)            # two ordinary-width SDPAs over the same mask
   image rows: N-dist's read
```

- **P+SEP's step 0 is P with the second pass's text blind to the image.**
    The caption rows read only the caption at their two-pass positions, through the second pass's norms, so they do not depend on the image at all (tested at `atol=0` with other images), and they compute the same function as R-SEP's text-blind caption rows (tested: equal losses once the first caption target is ignored).
    The image rows run P's second pass, and on the campaign's image-first caption template the last image row predicts the first caption token, so the image reaches the step-0 loss through that one target and the image path trains from step 0 through it alone; once the W_O moves, every caption row reads the image through it (tested).
    P+SEP therefore starts without P's read shock (P's step-1 two-pass CE is 12.36, the text-blind start's is near R-SEP's 3.47).
- **R-JOINT's step 0 is N-dist with the image keys' values dropped from text rows.**
    The image keys keep their softmax mass but write nothing until the W_O moves: text rows are O(alpha_T t), image rows are N-dist's (tested by hand at one layer and on the whole model), and with the text O as its writer R-JOINT is exactly N-dist's mixed read (tested).
    It is neither N-dist's start nor R-SEP's text-blind start: text sees the image only through how much attention mass it takes.
- **P-none's step 0 is P's function at N-none's init.**
    Its composed config is N-none's plus the five keys P adds to N-dist, and it differs from P exactly as N-none differs from N-dist (tested); the single pass trains through the image rows it hands to the second pass from every caption target at step 0 (tested on a text-initialized tiny model).
- **Where the options act.**
    `second_pass_separate_sources` changes only the mask of the text queries' plain read inside `plain_reader_pass`, so the single pass never sees it; cached two-pass decoding reads the prompt's image keys from SMA-65's per-layer record, now only through the W_O.
    `conditional_joint_mass` changes only the separate-sources branch of the source-routed forward; cached decoding runs the same joint softmax over the cached keys (tested in `tests/test_source_routed_attention.py`).
    Both are structural and serialized in `config.json`, and checked against the run config on load.
- **R-JOINT's kernels.**
    A first version ran one SDPA with the values widened to two head widths, as R-CE's augmented values do, and measured 1.48x R-SEP's step on the slice (job 430127); it now runs two ordinary-width SDPAs over the same joint mask, the same function at R-SEP's kernel cost (Cost).

### Settings shared by all arms

Everything is the E1.1 0.6B campaign recipe, CE only, as for every comparator:

| Setting                | Value                                                                                                                                                                               |
| ---------------------- | ----------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| Language model         | Qwen3-0.6B, pretrained, fully trainable, DDP                                                                                                                                        |
| Steps and tokens       | 22,667 optimizer steps, 64k tokens per step (4 GPUs x GA 2 x 8,000 tokens), about 1.28M image-caption samples                                                                       |
| Optimizer and schedule | AdamW (0.9, 0.999), weight decay 0, grad clip 1.0, LR 2e-5 for every group including the readers' W_O and the second pass's norms and connector, 3% warmup (680 steps), cosine to 0 |
| Precision              | fp32 master weights, bf16 autocast; default throughput profile, `compile_decoder_layers` off                                                                                        |
| Data and order         | encoder-recap-clean-v1, seed 42 (`stream_seed_offset` 0), the sample order of every E1.1, SMA-58, SMA-59, SMA-60 and SMA-65 arm                                                     |
| Vision input           | SigLIP2 NaFlex preprocessing, 16-px patches, at most 256 patches per image                                                                                                          |
| Visual prior           | P+SEP and R-JOINT: the ImageNet-distilled ARM-E Stage-1 `campaign-siglip2-naflex-imagenet-10ep-arm-e-attn-copy/checkpoint-12520`, transplanted; P-none: none (N-none's init)        |
| Loss                   | P+SEP and P-none: the two-pass caption CE alone (`single_pass_ce: false`, `kl_weight: 0`), as SMA-65's P; R-JOINT: the single pass's caption CE, as R-SEP                           |
| Second pass            | P+SEP and P-none: S-own's own RMSNorm gains and residual GELU connector (output layer zero), as P                                                                                   |
| Prompt contract        | plain caption template, EOS terminal, no read token                                                                                                                                 |
| Checkpoints            | milestones at 1k, 2.5k, 5k, 10k and 22,667 steps, all returned to Azure without optimizer state                                                                                     |
| Environment            | cluster `merlin` (runner seed), the `small-vlm-t214` lock (torch 2.14.1, transformers 5.19.0), 4 H100 80 GB on one node per run                                                     |

### What each comparison isolates

All contrasts are paired on the same images of each benchmark; the interactions are paired four-arm contrasts on the same images (`eval_stats.py interaction`).

| Contrast                                                      | What differs                                                    | Question                                                             | Role      |
| ------------------------------------------------------------- | --------------------------------------------------------------- | -------------------------------------------------------------------- | --------- |
| P+SEP − P                                                     | the separate image softmax, in two passes                       | does the separate softmax add to serial composition                  | primary   |
| (P+SEP − P) − (R-SEP − N-dist)                                | the separate softmax's effect in two passes against one         | do the two properties add                                            | primary   |
| P+SEP − X-dist                                                | placement and interface, with both properties (+58.7M)          | is the native model with both properties a tower                     | primary   |
| R-SEP − R-JOINT                                               | the normalization alone (same paths, Q, K, V, O and W_O)        | is R-SEP's gain removing the competition                             | primary   |
| R-JOINT − N-dist                                              | the image part's own output map, joint mass kept                | is R-SEP's gain the new output map                                   | primary   |
| P-none − N-none                                               | the second pass, without the prior                              | does serial composition help without an encoding to finish           | primary   |
| (P − N-dist) − (P-none − N-none)                              | the second pass's effect with the prior against without         | does the second pass's gain depend on the prior                      | primary   |
| P-none − X-none                                               | placement and interface, without the prior                      | is P-none the native counterpart of X-none                           | primary   |
| P+SEP − P+R                                                   | the second pass's mixed read removed                            | does R-SEP proper beat the R-CE form in two passes                   | secondary |
| R-JOINT − R-CE                                                | O(alpha_T t) + W_O(alpha_I i) against O(t-and-i mixed) + W_O(i) | the image message's weight and the mixed read's image part, together | secondary |
| P − P-none, X-dist − X-none, (P − P-none) − (X-dist − X-none) | the prior in each architecture                                  | does the native two-pass model use the prior as the tower does       | secondary |
| R-SEP − N-dist, P − N-dist, P+SEP − R-SEP                     | the 2x2's row and column effects                                | reported beside the interaction, without a verdict                   | reported  |

### Variants considered and not run

- **The split arm** (text undiluted, image keeping its joint weight: O(t) + W_O(alpha_I i)), the literature check's optional second α arm: it asks which side of the competition matters once R-JOINT has said whether the normalization matters at all; if R-SEP − R-JOINT counts, it is the follow-up.
- **R-JOINT in the second pass**: the normalization question is asked where R-SEP's gain was measured, the single pass; the two-pass version waits for P+SEP − P.
- **A learned image-logit bias inside the shared softmax** (the literature check's item 7, RAVE style): a near-zero-parameter in-softmax control, worth running if R-SEP − R-JOINT counts.
- **P-none with S-own's objective, or an N-none single pass trained beside it**: P-none's comparators are N-none (E1.1) and P (SMA-65), which already isolate the second pass and the prior.
- **Extra seeds**: one seed per arm, as every comparator.

### Reusing the comparators

The fairness rule ([experiment-workflow.md](../../docs/experiment-workflow.md#results-and-figures)) puts runs into one comparison only on the same cluster and hardware, or through a matched anchor run.
Every arm and every comparator trains on merlin on 4 H100 80 GB under the same lock and launcher profile.

- **Same code on the compared paths.**
    The comparators ran at 0b42da38 (E1.1), 0c06930c (SMA-58), 970547bc (SMA-60) and SMA-65's approved head.
    Since the oldest, `uv.lock` is unchanged and the only modified file under `src/vlm/config/` is `config_schema.py`, with default-off fields; every model change since sits behind a flag that defaults off.
    A before/after run of this PR on the tiny models of the test suite (Verification) reproduces N-dist (N-none's code path), R-CE, R-SEP, S, S with a zero KL weight, S-own, P and P+R bit for bit: 637 tensors (training losses and logged components, every gradient, single and two-pass logits and greedy generations), all equal.
    `eval_stats.py summarize` and `compare` on committed SMA-60 and E1.1 records give byte-identical JSON before and after.
- **Step-1 anchors.**
    Step 1's logged values are computed before any update, on the same init, data order and slice as the comparators, and a smoke's step 1 is its formal run's step 1.
    None of the three arms has a measured step-0 counterpart (each starts at a new function, pinned by its tests), so the launch adds two anchor smokes of approved arms at this commit, which check the cluster, data order, transplant and both forwards the arms extend before any formal GPU-hour:

| Run                                                | Step-1 value                     | Must equal                                                                                            | Relative tolerance | Why                                                                                                |
| -------------------------------------------------- | -------------------------------- | ----------------------------------------------------------------------------------------------------- | -----------------: | -------------------------------------------------------------------------------------------------- |
| anchor smoke `n-twopass` (P) at this commit        | `loss` (= `caption_two_pass_ce`) | S-own's step-1 `caption_two_pass_ce`, 12.357720375061035 (SMA-59), which SMA-65's P smoke also checks |               1e-4 | the two-pass path P+SEP and P-none extend, on the same kernels                                     |
| anchor smoke `n-reader-sep` (R-SEP) at this commit | `loss`                           | SMA-60 R-SEP's step-1 `loss`, 3.469667911529541                                                       |               1e-4 | the separate-sources path R-JOINT extends, on the same kernels (SMA-60's R-TKV matched it exactly) |
| each arm's formal run                              | `loss`                           | that arm's smoke step 1 in this launch                                                                |               1e-4 | the same function on the same slice                                                                |

`grad_norm` is not compared: each arm's writers or second pass get gradient at step 1 by design.
If an anchor smoke misses, the environment changed: launch no formal run, record the values in the Log and ask firstmate.
If an arm's formal step 1 misses its smoke's, stop that arm and report.

- **Evaluation on the same cluster.**
    P, P+R and the rescored N-dist, X-dist and R-SEP come from SMA-65's evaluation on merlin, which anchors its harnesses against the committed records (SMA-65, "Reusing the comparators"); this experiment links those directories rather than rescoring them, except for their ImageNet-100 rows.
    SMA-65 runs at 16c9545e, before the period-free ImageNet-100 field (<https://github.com/leo1oel/small-vlm/pull/103>), so its five directories' ImageNet-100 rows are rescored at the approved commit into copies under `$ROOT/eval65` (Run), with every other measurement unchanged and SMA-65's own outputs untouched.
    The rescored committed top-1 must land within 0.002 of SMA-65's (two images in 1,000); a miss is reported, and the rescored rows are the ones compared.
    R-CE, N-none and X-none were scored before the content-token rows (PR #100), and E1.1's before the likelihood suite, so their final checkpoints are rescored here (COCO-1000, ReCap-256 and the likelihood suite) at the approved commit and their committed merlin CAPEval judge passes are reused (three passes each, 2,048-token captions, the plain template).
    Their caption-token COCO-1000 rows must equal the committed files to 1e-4 nats per image and their ReCap-256 NLL must land within 0.001 of the committed `tier_a.json`; a miss is reported, and the within-merlin rescored values are the ones compared.
- **The order of the readout.**
    The readout needs SMA-65's evaluation outputs; if this experiment finishes first, its own evaluation proceeds and the comparisons wait for SMA-65's.

### Confounds

- **Parameters.**
    P+SEP and R-JOINT each add the 58.7M reader W_O (P+SEP 833.9M, 7.4% over X-dist's 776.5M; R-JOINT 831.7M), as P+R and R-SEP do, so the 2x2's separate-softmax column and the normalization ladder are parameter-matched within themselves; P-none uses about P's 775.2M.
- **Start.**
    P+SEP starts text-blind in the second pass (no read shock), P starts with the read shock (step-1 two-pass CE 12.36), and R-SEP and N-dist differ the same way in one pass (3.47 against N-dist's mixed start), so the 2x2's columns differ in their start in both rows alike.
    R-JOINT starts between them: text sees the image keys' mass but not their values.
    The post-warmup gradient guard below watches each start.
- **Key format in the second pass.**
    P+SEP's image softmax reads the re-encoded rows on their own K/V, which in the second pass are the text projections, while R-SEP's reads the visual K/V; SMA-60's R-TKV, R-SEP on the text K/V, was level with R-SEP (+0.004 [−0.005, +0.014] nats), so the 2x2's separate column is not split by the key format at the single-pass end.
- **Kernels.**
    P+SEP's second pass runs its plain read on SDPA with an explicit mask (P's may run causal SDPA); R-JOINT runs two SDPAs as R-SEP does, and the throughput levers keep FlexAttention off for source-routed readers as for R-SEP; P-none runs P's kernels.
- **The prior's comparators are older.**
    N-none and X-none trained at E1.1's 0b42da38 and the others later; the code paths are bit-identical (above), and the rescoring anchor checks their evaluation.
- **One seed per arm** against single-seed comparators: the intervals include image and judge-pass resampling, not training-seed variation, and the interactions combine four single-seed arms.

### Cost

The measured merlin anchors: N-dist trained at a mean 0.505 s per step (12.84 GPU-h; SMA-58), R-SEP at 0.733 s (16,624 s of logged steps, 18.47 GPU-h; SMA-60's formal run), S-own at 1.0262 s (25.96 GPU-h; SMA-59).
The arms' step times relative to those were measured on Tillicum in one job on one H200 MIG slice ([setup/step-time-tillicum-mig.json](setup/step-time-tillicum-mig.json), script [setup/bench_step.py](setup/bench_step.py), adapted from SMA-65's): forward and backward at the 0.6B shape with the default throughput levers, random weights, 3 samples of 256 image rows and 86 text tokens each, no optimizer step.

| Arm            | Median step on the slice | Ratio to R-SEP | Ratio to S-own | Peak on the slice |
| -------------- | -----------------------: | -------------: | -------------: | ----------------: |
| N-dist         |                  0.175 s |          0.790 |          0.524 |           7.1 GiB |
| R-SEP          |                  0.221 s |          1.000 |          0.664 |           7.7 GiB |
| R-JOINT        |                  0.234 s |          1.058 |          0.702 |           7.9 GiB |
| S-own          |                  0.333 s |          1.507 |          1.000 |           9.1 GiB |
| P (and P-none) |                  0.272 s |          1.231 |          0.817 |           8.5 GiB |
| P+R            |                  0.315 s |          1.425 |          0.946 |           9.3 GiB |
| P+SEP          |                  0.317 s |          1.431 |          0.950 |           9.3 GiB |

The slice reproduces SMA-65's measurement of N-dist, S-own, P and P+R (job 429594) to within 1%.

The slice's ratios carry over roughly: its N-dist-to-S-own ratio (0.526) is close to merlin's (0.492), but its R-SEP-to-N-dist ratio (1.27) is below merlin's (1.45), so for each arm the estimate below takes the higher of the scalings from the merlin anchors.
P+SEP costs what P+R costs (the text-only mask replaces the plain read's), and P-none has P's architecture and step.

| Item                                                                       | GPU-h (estimate) | Basis                                                                                                                    |
| -------------------------------------------------------------------------- | ---------------: | ------------------------------------------------------------------------------------------------------------------------ |
| P+SEP training                                                             |       about 26.4 | 22,667 steps x 1.05 s x 4 GPUs: R-SEP's merlin step x 1.431, the highest scaling (S-own's gives 0.98 s, N-dist's 0.92 s) |
| P-none training                                                            |       about 22.7 | 22,667 x 0.90 s x 4: R-SEP's x 1.231 (S-own's gives 0.84 s, SMA-65's estimate for P)                                     |
| R-JOINT training                                                           |       about 19.5 | 22,667 x 0.78 s x 4: R-SEP's measured 0.733 s x 1.058                                                                    |
| Smoke (five 4-step runs on 4 GPUs, three 20-item tier-A smokes)            |        about 3.5 | SMA-60's and SMA-65's smokes                                                                                             |
| Tier A of the three arms (two on the two-pass path, one single-pass)       |          about 4 | about 1.5 GPU-h per two-pass tier A and 1 per single-pass one (SMA-65)                                                   |
| Milestones: COCO-1000 and ReCap-256 at four steps per arm                  |        about 1.8 | twelve milestone jobs                                                                                                    |
| Comparator rescoring (R-CE, N-none, X-none)                                |        about 1.5 | three single-path scores jobs                                                                                            |
| Period-free ImageNet-100 rows of SMA-65's five directories                 |          about 1 | five ImageNet-100 scorings at 222-369 s each on merlin's H100 (SMA-60, SMA-65), plus model loads                         |
| Single-path COCO-1000 of the two two-pass arms, and the inference-cost job |        about 0.4 | SMA-64's cost job took 9 minutes on a slice                                                                              |
| **Total**                                                                  |     **about 81** | plus 9 CAPEval judge passes (three per arm) on CPU and the API                                                           |

The seed smoke and the first formal steps measure the real step times; a run more than 1.5x its estimate is reported on the PR.

Peak memory should stay well under 80 GB: S-own peaked at 41.5 GiB and R-CE, a reader of the same width, at 36.3 GiB on merlin, and each reader adds 58.7M fp32 parameters with gradients and Adam state (about 0.9 GB).

## Verification before approval

Done on Tillicum in Slurm jobs only (CPU-only jobs and H200 MIG slices); the seed smoke is the first training run, as for SMA-59, SMA-60 and SMA-65.

- **Default paths are bit-identical** (CPU jobs 430126, 430142 and 430148): one script ran N-dist (N-none's code path), R-CE, R-SEP, S, S with a zero KL weight, S-own, P and P+R on the test suite's tiny models with fixed seeds, once on this PR's base (a238283e, main with SMA-65 merged) and once on this branch, and compared 637 tensors (training losses and logged components, every parameter's gradient, single and two-pass logits and greedy generations): all equal ([setup/bitident.py](setup/bitident.py), [setup/bitident_compare.py](setup/bitident_compare.py), [setup/bitident-430148.txt](setup/bitident-430148.txt)).
- **The reused statistics are unchanged**: `eval_stats.py summarize` of SMA-60's R-SEP record and `compare` of SMA-60's R-CE against R-SEP and of E1.1's N-none against X-none give byte-identical JSON on the base and on this branch ([setup/bitident_stats.py](setup/bitident_stats.py)).
- **`tests/test_thesis_controls.py`** builds each arm on the test suite's tiny models and checks:
    - P+SEP needs the reader, and P+R's attentions do not carry the option;
    - **P+SEP's step 0**: the second pass's caption rows are bitwise the same with other images, the image rows and text before the image are P's, and the loss with the first caption target ignored is bitwise independent of the image while the full loss is not; the caption rows equal the second pass run on the caption alone at its two-pass positions; and they compute R-SEP's text-blind caption rows (equal losses once the first caption target is ignored, with the image first and with text before it);
    - at one layer, with the W_O moved, P+SEP's output equals a hand-computed text-over-text softmax through O plus an image-only softmax through W_O for text after the image, and P's plain read for the image rows and the text before them;
    - at step 0 the image path gets gradient only through the first caption target, the writers from every caption row, and once the W_O moves every caption row trains the image path;
    - exact reload of P+SEP (every tensor, both paths' logits at `atol=0`, generation) and cached two-pass decoding equal to the teacher-forced logits, the decode steps reading the image only through the reader;
    - **R-JOINT's step 0**: a fresh W_O is zero, the text rows equal a hand-computed joint softmax's text part through O, the image rows N-dist's, and on the whole model the text rows are neither N-dist's nor text-blind N-dist's;
    - **R-JOINT against R-SEP**: at one layer, with the same W_O, R-JOINT's output is O(alpha_T t) + W_O(alpha_I i) and R-SEP's is O(t) + W_O(i), from hand-computed softmaxes, with alpha_T t and alpha_I i equal to the joint softmax's parts; image rows equal;
    - R-JOINT with the text O as its writer reproduces N-dist; its writers get gradient at step 0 and train at the LM's 2e-5; every incompatible reader option is refused; the option is part of the reload-structure check;
    - P on N-none's init: the visual Q/K/V/O equal the text ones, the loss is the two-pass CE alone, and every caption target trains the visual weights and the stem from step 0;
    - the three arm configs pass load-time validation, and the invalid combinations are rejected.
- **`tests/test_campaign.py`**: P+SEP's composed config differs from P+R's by `self_distill.second_pass_separate_sources` alone, R-JOINT's from R-SEP's by `source_routed_attention.conditional_joint_mass` alone, and P-none's from N-none's by exactly the five keys P's differs from N-dist's by, while P-none's differs from P's exactly as N-none's from N-dist's.
- **`tests/test_source_routed_attention.py`**: R-JOINT's state round-trips and its cached decoding equals the full forward.
- **`tests/test_reader_capture_modes.py`**: geometry's attention capture (tier A runs it on single-pass checkpoints) runs and closes on R-JOINT, reports the joint softmax's image mass, and at the start gives a zero visual message; without this the capture would have read R-JOINT as R-SEP and stopped its tier-A job on the closure check.
- **`tests/test_eval_stats.py`**: `contrast` with weights (−1, +1) reproduces `compare`'s point values and intervals exactly on every measurement; `interaction` equals the difference of the two rows' paired differences, and is exactly zero with no interval for the same pair in both rows (CAPEval keeps its judge-pass resampling); the period-free ImageNet-100 field is paired only where both directories hold it.
- **`tests/test_experiments_linear.py`**: `experiments.py new` now quotes a title that plain YAML would misread; this spec's title broke the first `new`, before any Linear issue was created.
- **MIG slice job 430143** (1g.18gb): the CUDA tests of `test_thesis_controls` (P+SEP under the default levers matches stock attention; a fresh P+SEP's caption rows read no image under the levers, bitwise; R-JOINT's two SDPAs on CUDA match its CPU forward in fp32 and under bf16 autocast) and SMA-65's two CUDA tests, 5 passed; then the step-time benchmark (Cost). The first MIG job (430127) found a test-fixture bug, since fixed, and measured the first R-JOINT implementation.
- **Readout smoke** (CPU job 430148): synthetic tier-A directories for all eleven arm-paths through [compare.sh](compare.sh) and [readout.py](readout.py), every comparison, interaction and outcome.
- **Full suite and lint** (CPU job 430148, then 430172 after one type annotation in a test helper): the full suite gave 1851 passed, 16 skipped (the CUDA-only tests, which the MIG job runs); `devtools/lint.py` passed (codespell, ruff, basedpyright 0 errors); `experiments.py check` passes.

## Run

Environment: cluster profile `merlin` ([docs/clusters/merlin.md](../../docs/clusters/merlin.md)), the verified runtime bundle built from `uv.lock` (torch 2.14.1, transformers 5.19.0), 4 H100 80 GB on one node per run; launch from a checkout at `commit` ([onboarding-external-agent.md](../../docs/onboarding-external-agent.md)).
The inputs are the comparators' (the 0.6B Stage-1 checkpoint, encoder-recap-clean-v1, COCO-1000, ReCap-256, CAPEval and the likelihood-suite sets), already on merlin, plus the final checkpoints of SMA-60's R-CE and E1.1's N-none and X-none, which the runner holds; nothing is downloaded inside a GPU job.
Merlin has no `sbatch`: submit each command through the native scheduler with the same arguments, as for SMA-58 to SMA-65, and record the native ids in `jobs:`.

### Smoke (before any formal run)

```bash
ARMS="n-twopass-rsep n-reader-joint n-none-twopass"
SMOKE=$VLM_RUNS_ROOT/2026-11-07-thesis-controls-smoke; export VLM_EXPERIMENT=2026-11-07-thesis-controls-smoke
# The two anchor smokes at this commit, then the three arms.
for ARM in n-twopass n-reader-sep $ARMS; do
  VLM_ARM=$ARM-smoke uv run --no-sync python devtools/campaign.py submit $ARM --size 0.6b --seed 42 --mode smoke --root $SMOKE
done
# pass, anchor smokes: exit 0 and step 1 meets its anchor (Design, "Reusing the comparators").
# pass, per arm: exit 0; finite losses over the 4 steps; peak memory under 80 GB; n-twopass-rsep and n-none-twopass log
#   loss equal to caption_two_pass_ce and no caption_single_ce or caption_self_distill_kl; the "Training throughput levers
#   applied" line applies flex_attention for the two two-pass arms and skips it for n-reader-joint ("source-routed attention
#   readers keep SDPA"); the parameter overview counts model.self_distill_teacher as trainable (60.9M for n-twopass-rsep,
#   2.2M for n-none-twopass) and the conditional_image_o_proj writers as trainable for n-reader-joint; record each arm's
#   step-1 loss for its formal run's anchor.
# Tier A on 20 items per smoke checkpoint: the reload, every harness and cached decoding through each reader.
for ARM in n-twopass-rsep n-none-twopass; do
  SELF_DISTILL_PATH=two_pass LIMIT=20 PASSES=1 devtools/eval_tier_a.sh \
    $SMOKE/$ARM/0.6b/s42/cosine-smoke/checkpoint-4 $SMOKE/eval/$ARM --name 2026-11-07-thesis-controls-smoke-$ARM
done
LIMIT=20 PASSES=1 devtools/eval_tier_a.sh $SMOKE/n-reader-joint/0.6b/s42/cosine-smoke/checkpoint-4 \
  $SMOKE/eval/n-reader-joint --name 2026-11-07-thesis-controls-smoke-n-reader-joint
# pass: every job exits 0 with finite scores and 20 non-empty captions per arm.
```

If any smoke fails, record it in the Log and on the PR and launch no formal run until firstmate answers.

### Formal runs

```bash
ROOT=$VLM_RUNS_ROOT/2026-11-07-thesis-controls; export VLM_LOG_DIR=$ROOT/logs VLM_EXPERIMENT=2026-11-07-thesis-controls
for ARM in n-twopass-rsep n-reader-joint n-none-twopass; do
  RUN=$ARM-s42; OUT=$ROOT/$ARM/0.6b/s42/cosine
  TRAIN=$(VLM_ARM=$RUN uv run --no-sync python devtools/campaign.py submit $ARM --size 0.6b --seed 42 --no-eval --sbatch=--parsable)
  # The two-pass arms are evaluated on their two-pass path, R-JOINT on its single pass.
  if [[ $ARM == n-reader-joint ]]; then PATHS=(); SUFFIX=; else PATHS=(SELF_DISTILL_PATH=two_pass); SUFFIX=-twopass; fi
  env "${PATHS[@]}" devtools/eval_tier_a.sh $OUT/checkpoint-22667 $ROOT/eval/$RUN$SUFFIX \
    --name 2026-11-07-thesis-controls-$RUN$SUFFIX --after $TRAIN
  for STEP in 1000 2500 5000 10000; do
    env "${PATHS[@]}" devtools/eval_tier_a.sh $OUT/checkpoint-$STEP $ROOT/eval/$RUN$SUFFIX-$STEP --milestone --after $TRAIN
  done
  if [[ -n $SUFFIX ]]; then
    # The single pass of a two-pass model, a diagnostic: COCO-1000 only.
    CHECKPOINT=$OUT/checkpoint-22667 EVAL_DIR=$VLM_COCO1000 OUTPUT=$ROOT/eval/$RUN-single/coco1000.json \
      devtools/submit.sh eval --dependency=afterok:$TRAIN devtools/paper_heldout_eval.slurm
  fi
done
# Guards on each formal run, SMA-60's post-warmup rule: non-finite values and the step-1 anchors stop the arm from
#   step 1; the maximum grad_norm over steps 681-880 against 10 times its median over 700-880, checked at step 880.
```

### Comparators rescored at the approved commit (no training; may run while the arms train)

```bash
RUNS=$VLM_RUNS_ROOT  # the runner's run root, which holds the comparators' original run directories
RCE=$RUNS/2026-11-03-reader-variants/n-reader/0.6b/s42/cosine/checkpoint-22667
NNONE=$RUNS/2026-10-14-p1a-e11-factorial-0p6b/n-none/0.6b/s42/cosine/checkpoint-22667
XNONE=$RUNS/2026-10-14-p1a-e11-factorial-0p6b/x-none/0.6b/s42/cosine/checkpoint-22667
for ARM in n-reader-s42:$RCE n-none-s42:$NNONE x-none-s42:$XNONE; do
  devtools/submit.sh eval devtools/eval_tier_a.slurm ${ARM#*:} $ROOT/eval/${ARM%%:*} scores
done
cp -r experiments/2026-11-03-reader-variants/results/n-reader-s42/judge $ROOT/eval/n-reader-s42/
cp -r experiments/2026-10-14-p1a-e11-factorial-0p6b/results/n-none-s42/judge $ROOT/eval/n-none-s42/
cp -r experiments/2026-10-14-p1a-e11-factorial-0p6b/results/x-none-s42/judge $ROOT/eval/x-none-s42/
```

The rescored caption-token COCO-1000 rows must equal the committed files (`results/<arm>/coco1000.json.gz` of SMA-60 and E1.1) to 1e-4 nats per image, and the rescored ReCap-256 NLL must land within 0.001 of the committed `tier_a.json`; a miss is reported, and the within-merlin rescored values are the ones compared.

### Period-free ImageNet-100 rows of SMA-65's directories (one GPU job, after SMA-65's evaluation)

SMA-65 scores at 16c9545e, whose rows have no `correct_no_period`.
A rerun over old rows appends to them, and `compare` skips a file in which any row lacks the field, so the rows are rescored from empty files in copies; SMA-65's outputs stay as they are.

```bash
E65=$VLM_RUNS_ROOT/2026-11-07-twopass-reader  # SMA-65's output root
RUNS=$VLM_RUNS_ROOT
mkdir -p $ROOT/eval65
CMD="cd $REPO && export VLM_EVAL_WORKERS=8"  # as SMA-65's evaluation jobs
score65() {  # <SMA-65 eval dir> <checkpoint> <path>
  cp -r $E65/eval/$1 $ROOT/eval65/
  rm -f $ROOT/eval65/$1/likelihood/imagenet100_zeroshot.json{,l}{,.gz}
  CMD+=" && python -u devtools/likelihood_suite.py --checkpoint $2 --output-dir $ROOT/eval65/$1/likelihood --tasks imagenet100_zeroshot --self-distill-path $3"
}
score65 n-twopass-s42-twopass $E65/n-twopass/0.6b/s42/cosine/checkpoint-22667 two_pass
score65 n-twopass-sep-s42-twopass $E65/n-twopass-sep/0.6b/s42/cosine/checkpoint-22667 two_pass
score65 n-dist-s42 $RUNS/2026-10-24-route-selfdistill/n-dist/0.6b/s42/cosine/checkpoint-22667 single
score65 x-dist-s42 $RUNS/2026-10-24-route-selfdistill/x-dist/0.6b/s42/cosine/checkpoint-22667 single
score65 n-reader-sep-s42 $RUNS/2026-11-03-reader-variants/n-reader-sep/0.6b/s42/cosine/checkpoint-22667 single
devtools/submit.sh eval --wrap "$CMD"
```

`summary.top1.value` in each copy's `likelihood/imagenet100_zeroshot.json` must land within 0.002 of SMA-65's own; a miss is reported, and the rescored rows are the ones compared.

### After the final checkpoints (one GPU job, then CPU)

```bash
# Inference cost per image: the new arm-paths beside their comparators in one job on one H100.
E65=$VLM_RUNS_ROOT/2026-11-07-twopass-reader  # SMA-65's output root
PSEP=$ROOT/n-twopass-rsep/0.6b/s42/cosine/checkpoint-22667
RJOINT=$ROOT/n-reader-joint/0.6b/s42/cosine/checkpoint-22667
PNONE=$ROOT/n-none-twopass/0.6b/s42/cosine/checkpoint-22667
XDIST=$RUNS/2026-10-24-route-selfdistill/x-dist/0.6b/s42/cosine/checkpoint-22667
RSEP=$RUNS/2026-11-03-reader-variants/n-reader-sep/0.6b/s42/cosine/checkpoint-22667
PR=$E65/n-twopass-sep/0.6b/s42/cosine/checkpoint-22667
devtools/submit.sh eval --wrap "cd $REPO && python -u devtools/inference_cost.py --images 100 \
  --output $ROOT/cost/inference-cost.json --arm x-dist=$XDIST --arm p+r-two-pass=$PR@two_pass \
  --arm p+sep-two-pass=$PSEP@two_pass --arm p-none-two-pass=$PNONE@two_pass --arm r-sep=$RSEP --arm r-joint=$RJOINT"
# Every paired comparison and interaction of the Design and the pre-registered readout (CPU), then collect.
experiments/2026-11-07-thesis-controls/compare.sh $ROOT/eval $ROOT/eval65 $ROOT/comparisons
for ARM in n-twopass-rsep-s42-twopass n-reader-joint-s42 n-none-twopass-s42-twopass n-reader-s42 n-none-s42 x-none-s42; do
  uv run --no-sync python devtools/experiments.py collect 2026-11-07-thesis-controls $ARM $ROOT/eval/$ARM
done
for ARM in n-twopass-s42-twopass n-twopass-sep-s42-twopass n-dist-s42 x-dist-s42 n-reader-sep-s42; do
  uv run --no-sync python devtools/experiments.py collect 2026-11-07-thesis-controls $ARM $ROOT/eval65/$ARM
done
for PART in comparisons cost; do
  uv run --no-sync python devtools/experiments.py collect 2026-11-07-thesis-controls $PART $ROOT/$PART
done
```

[compare.sh](compare.sh) runs `eval_stats.py compare` for each contrast and `eval_stats.py interaction` for each interaction, and [readout.py](readout.py) applies the decision rules below to them.

## Expected outputs

- Three training runs under `$ROOT/<arm>/0.6b/s42/cosine/`, checkpoints at 1k, 2.5k, 5k, 10k and 22,667 steps, all returned to Azure without optimizer state.
- Tier A per arm under `$ROOT/eval/<arm>-s42[-twopass]/` (COCO-1000 with caption-token and content-token NLL and their gaps, ReCap-256, CAPEval captions and three judge passes, POPE, SugarCrepe and ImageNet-100 by caption likelihood, `tier_a.json`; the two-pass arms on their two-pass path), the milestones' COCO-1000 and ReCap-256, and the two-pass arms' single-pass COCO-1000.
- R-CE's, N-none's and X-none's rescored scores at the approved commit; SMA-65's five directories with their ImageNet-100 rows rescored at this commit (`$ROOT/eval65`); the paired comparisons, the interactions and `readout.md`; the inference-cost report; all collected into `results/`.
- Trainer logs with `loss`, `caption_two_pass_ce` (two-pass arms), `grad_norm`, `step_time_s` and `peak_memory_allocated_gib`.

## Evaluation plan

### Readouts

Fixed before launch.

| Readout                                                                                                                                          | How                                                                    |
| ------------------------------------------------------------------------------------------------------------------------------------------------ | ---------------------------------------------------------------------- |
| **Primary:** the benchmark set B on every primary contrast and interaction of the Design                                                         | `eval_stats.py compare` and `interaction`, verdicts by the rules below |
| COCO-1000 caption-token NLL, both shuffled gaps, ReCap-256 NLL and its shuffled gap, the other POPE references, the committed ImageNet-100 top-1 | the same comparisons, secondary                                        |
| The secondary and reported contrasts of the Design                                                                                               | the same comparisons                                                   |
| Per image: parameters used, prefill FLOPs, median prefill, decode-step and scoring time                                                          | `inference_cost.py`, every arm-path in one job                         |
| Learning curves: COCO-1000 and ReCap-256 at 1k, 2.5k, 5k, 10k (diagnostic, no checkpoint selection)                                              | tier-A milestone subset                                                |
| The single pass of the two-pass arms (diagnostic): single-path COCO-1000 against P's and S-own's                                                 | `paper_heldout_score.py`                                               |
| Step time, peak memory, training GPU-h                                                                                                           | trainer log                                                            |
| Captions at the 2,048-token cap and looping captions                                                                                             | `capeval-caption-stats.json`                                           |

The benchmarks and intervals are SMA-64's and SMA-65's: COCO-1000 caption-token and content-token NLL and the shuffled gap (paired image bootstrap, 10,000 draws, seed 20261014, identical 1,000 keys); ReCap-256 NLL and shuffled gap (paired image bootstrap); CAPEval C and P (two-level paired bootstrap over images and three judge passes); POPE AUROC, gray-referenced, image-only and text-referenced (paired image-cluster bootstrap, 2,000 draws); SugarCrepe pooled accuracy over 7,511 pairs; ImageNet-100 zero-shot top-1 over 1,000 images.
The interactions use the same resampling with all four arms on the same images (CAPEval: each arm its own judge pass per sampled image).

**The period-free ImageNet-100 top-1** (the summed class-name log-probability without the sentence-ending period, `svlm-twopass-imagenet`) is the primary ImageNet form, because the committed metric's period term reverses R-SEP against X-dist (+0.025 committed, −0.024 period-free).
Main's scorer writes it since <https://github.com/leo1oel/small-vlm/pull/103> (`correct_no_period` per row, `top1_no_period` in the summary), so this experiment's tier A and its rescored comparators carry it from the approved commit, and SMA-65's five directories get it from the rescoring above.
`eval_stats.py compare` and `interaction` pair it (as `imagenet100_zeroshot_no_period`) only when every row of every directory's file carries the field, and the readout uses it in B.
A contrast whose directories lack it falls back to the committed top-1, and the readout names each such contrast; the committed form is reported either way.

### Decision rules

Fixed before launch, SMA-64's and SMA-65's verdicts, with the margins of SMA-65 (`readout.py`).
For each benchmark and contrast, the paired difference d with its 95% CI, signed so that positive favours the first-named arm, is:

- **better** or **worse**: the CI excludes zero and |d| is at least the margin;
- **matches**: neither, and the CI's unfavourable end stays within the margin;
- **unresolved**: neither, and the CI reaches past the margin on the unfavourable side (reported as such, never as a match).

For each interaction, signed so that positive means the first-named factor's effect is larger in the second row (better there):

- **super-additive** or **sub-additive**: the CI excludes zero and |interaction| is at least the margin;
- **additive**: the whole CI lies within plus or minus the margin;
- **unresolved**: neither.

| Benchmark                                                     | Margin     | Why                                                                                                                                          |
| ------------------------------------------------------------- | ---------- | -------------------------------------------------------------------------------------------------------------------------------------------- |
| COCO-1000 content-token NLL, caption-token NLL, shuffled gaps | 0.012 nats | twice the E1.1 0.6B within-arm seed spread of caption-token NLL (0.0059, owner-confirmed in SMA-23); no content-token spread is measured yet |
| ReCap-256 NLL, shuffled gap                                   | 0.003 nats | twice E1.1's largest N-dist or X-dist seed spread of ReCap-256 NLL (0.0014)                                                                  |
| CAPEval C, P                                                  | 2.0 pp     | E1.1's seed spread reached 1.0 pp (C), and the same seed rerun in SMA-58 moved N-dist and X-dist by 1.5-2.3 pp                               |
| POPE AUROC (each reference)                                   | 0.01       | about the half-width of one arm's 95% CI                                                                                                     |
| SugarCrepe pooled accuracy                                    | 0.01       | about the half-width of one arm's 95% CI over 7,511 pairs                                                                                    |
| ImageNet-100 top-1 (period-free and committed)                | 0.02       | about the half-width of one arm's 95% CI over 1,000 images                                                                                   |

The **benchmark set** B is COCO-1000 content-token NLL, ImageNet-100 period-free top-1, CAPEval C, CAPEval P, SugarCrepe pooled accuracy and POPE AUROC image-only; the other measurements are secondary and reported beside them.

**1. The 2x2: do serial composition and the separate softmax add?**

| Outcome                                                                            | What it means and what follows                                                                                                                                                                |
| ---------------------------------------------------------------------------------- | --------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| P+SEP − P is better on at least one benchmark of B and worse on none               | the separate softmax adds to serial composition; P+SEP is the native model the thesis describes, carried into the two-pass line with its parameter and per-token cost stated                  |
| The interaction is additive on every benchmark of B where R-SEP − N-dist is better | the two properties are independent levers: the paper states the decomposition as a sum                                                                                                        |
| The interaction is sub-additive on a benchmark where R-SEP − N-dist is better      | the second pass already supplies part of what the separate softmax supplies there; the paper states the overlap and attributes that benchmark's gain to the two properties jointly            |
| The interaction is super-additive on a benchmark of B                              | the separate softmax does more in two passes than in one (the re-encoded rows are worth reading undiluted); the paper reports it as a composition effect                                      |
| P+SEP − P is better on none of B (matches or unresolved throughout)                | in two passes the text-format mixed read already serves; the thesis's second property is a single-pass property, and the two-pass line goes on without the reader                             |
| P+SEP − P is worse on any benchmark of B                                           | removing the mixed read hurts in two passes; the two properties do not compose in this form, and the next experiment is the split arm in the second pass                                      |
| P+SEP − X-dist matches or is better on every benchmark of B                        | the native model with both properties is a tower-quality VLM without separate encoder parameters (7.4% more parameters for the reader); next, its 1.7B repeat and the paper's cost comparison |

P+SEP − P+R is reported with its verdict: whether removing the mixed read matters in two passes as it did in one (R-SEP − R-CE −0.047 [−0.061, −0.034] nats caption-token).

**2. Normalization against the output map.**

| Outcome                                                                                                 | What it means and what follows                                                                                                                                         |
| ------------------------------------------------------------------------------------------------------- | ---------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| R-SEP − R-JOINT is better on at least one benchmark of B and worse on none, and R-JOINT − N-dist is not | R-SEP's gain is the normalization, removing the competition, as the thesis states; the split arm (which side of the competition) is the follow-up                      |
| R-JOINT − N-dist is better on at least one benchmark of B and worse on none, and R-SEP − R-JOINT is not | R-SEP's gain is the image read's own output map; the thesis's second property is restated as "a separate output map for the image read", and R-CE's null is the puzzle |
| Both are better on some benchmark of B and worse on none                                                | both carry part of it; the paper reports the split per benchmark                                                                                                       |
| R-JOINT − N-dist is worse on a benchmark of B                                                           | a fresh output map under the joint mass costs (text loses the image's values at the start); the normalization is what makes the new map usable                         |
| Neither counts on B                                                                                     | R-SEP's benchmark gains are not resolved into either part at this seed count; the paper reports both contrasts without attribution                                     |

**3. The visual prior.**

| Outcome                                                                                       | What it means and what follows                                                                                                                                |
| --------------------------------------------------------------------------------------------- | ------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| P − N-dist is better on at least one benchmark of B and P-none − N-none is better on none     | serial composition needs an encoding worth finishing, as X-none − N-none says for the tower; the paper scopes the first property to a pretrained visual prior |
| P-none − N-none is better on at least one benchmark of B and worse on none                    | the second pass helps without a prior too: serial composition is a reading advantage of its own                                                               |
| The prior interaction (P − N-dist) − (P-none − N-none) is super-additive on content-token NLL | the second pass's gain grows with the prior; reported with the rule above                                                                                     |
| P-none − X-none matches or is better on every benchmark of B                                  | P-none is the native counterpart of X-none: without a prior the native two-pass model and the tower are the same                                              |

P − P-none against X-dist − X-none, and their interaction, are reported with verdicts: whether the native two-pass model uses the prior as the tower does.

## Results

**The two properties do not add; the separate image softmax undoes most of the second pass's gain.**
P+SEP − P is worse on content-token COCO NLL (+0.226 [+0.198, +0.254] nats), CAPEval P (−3.7 [−6.3, −1.2] pp) and SugarCrepe (−0.018 [−0.026, −0.011]). It matches P on CAPEval C and image-only POPE, and is unresolved on period-free ImageNet-100 (−0.016 [−0.033, +0.002]).
By rule 1 that is "worse on a benchmark of B": the two properties do not compose in this form.
The interaction (P+SEP − P) − (R-SEP − N-dist) is sub-additive on five of the six benchmarks of B (unresolved on CAPEval C). On content NLL, CAPEval P and SugarCrepe it changes sign, and on ImageNet-100 in its point value: the separate softmax helps one pass and hurts two.
P+SEP ends at R-SEP's level, not P's: P+SEP − R-SEP matches on content NLL (−0.015 [−0.031, +0.000]), CAPEval C and SugarCrepe, so of P's content-NLL gain over N-dist (−0.322) P+SEP keeps −0.095, little more than R-SEP's −0.080.
It trails X-dist on content NLL, ImageNet-100 and SugarCrepe, so it is not a tower.
Removing the mixed read is better than SMA-65's R-CE form in two passes (P+SEP − P+R: content NLL −0.310 [−0.345, −0.277], SugarCrepe +0.015 [+0.007, +0.023]), but neither second-pass reader beats P.

**R-SEP's one-pass gain is split between the normalization and the output map.**
Both halves of the ladder count on B and neither is worse anywhere:

- R-SEP − R-JOINT (the normalization alone) is better on content NLL, ImageNet-100 and SugarCrepe.
- R-JOINT − N-dist (the image part of the same joint read moved from the native O to its own W_O) is better on content NLL, ImageNet-100 and CAPEval P.

Rule 2's "both carry part of it" applies, and the split per benchmark is below.
The output-map step is the larger share on content NLL (58%), ImageNet-100 (70%), CAPEval P (95%) and image-only POPE (75%), and the normalization on SugarCrepe (70%).
The expectation that the normalization carries most of R-SEP's gain is not supported.

**The second pass needs the visual prior.**
P − N-dist is better on five of the six benchmarks of B. P-none − N-none is better on none, and worse on content NLL (+0.064 [+0.044, +0.085]), CAPEval C (−4.9 [−8.2, −1.7] pp) and image-only POPE (−0.016 [−0.023, −0.009]).
This is rule 3's "serial composition needs an encoding worth finishing". Without a prior the second pass hurts, as the tower's depth does (X-none − N-none +0.027 nats content-token, +0.028 caption-token).
The prior interaction on content NLL is super-additive (−0.386 [−0.419, −0.353]).
P-none is not a match for X-none: it trails it on content NLL (+0.038 [+0.018, +0.058]) and is unresolved on ImageNet-100, CAPEval and SugarCrepe.
The prior helps the native two-pass model at least as much as it helps the tower: (P − P-none) − (X-dist − X-none) is unresolved on content NLL, ImageNet-100 and CAPEval, super-additive on caption-token NLL, ReCap and SugarCrepe, and additive on image-only POPE.

Every number is from merlin (4 H100 per run, seed runner) at the approved commit 9acf895e, seed 42, final checkpoints, with CAPEval on the saved first judge pass (owner decision, Log 2026-11-10). Every contrast is within that cluster.
Readout and every paired comparison: [readout.md](results/paired-a22/readout.md), [readout.json](results/paired-a22/readout.json); per-arm tier A in `results/<arm>/tier_a.json` (this experiment's arms and rescored comparators) and SMA-65's `results/<arm>/` on its branch.

### Benchmarks

The benchmark set B in bold.
CAPEval is judge pass 1 for every arm, so the comparators' C and P differ from their three-pass means in the Design's table.
Period-free ImageNet-100 is the merlin rescore. For SMA-65's five directories it is recovered exactly from the paired differences against this experiment's arms.

| Model (path)          | **COCO content NLL ↓** | COCO caption NLL ↓ | ReCap NLL ↓ | **CAPEval C** | **CAPEval P** | **POPE AUROC, image only** | **SugarCrepe** | **ImageNet-100, period-free** | ImageNet-100, committed |
| --------------------- | ---------------------: | -----------------: | ----------: | ------------: | ------------: | -------------------------: | -------------: | ----------------------------: | ----------------------: |
| N-none (E1.1)         |                 4.8329 |             4.9771 |      1.4286 |          35.2 |          26.9 |                      0.613 |          0.746 |                         0.062 |                   0.053 |
| X-none (E1.1)         |                 4.8595 |             5.0051 |      1.4346 |          32.1 |          26.6 |                      0.601 |          0.743 |                         0.059 |                   0.046 |
| N-dist (SMA-58)       |                 4.6743 |             4.8627 |      1.3944 |          41.2 |          40.3 |                      0.664 |          0.757 |                         0.180 |                   0.170 |
| X-dist (SMA-58)       |                 4.3339 |             4.5656 |      1.3642 |          45.2 |          47.2 |                      0.665 |          0.792 |                         0.294 |                   0.210 |
| R-CE (SMA-60)         |                 4.6463 |             4.8577 |      1.3746 |          44.6 |          42.6 |                      0.680 |          0.765 |                         0.266 |                   0.245 |
| R-SEP (SMA-60)        |                 4.5941 |             4.8105 |      1.3727 |          42.8 |          44.7 |                      0.677 |          0.779 |                         0.270 |                   0.237 |
| **R-JOINT** (this)    |                 4.6276 |             4.8316 |      1.3747 |          42.1 |          44.5 |                      0.674 |          0.763 |                         0.243 |                   0.218 |
| P two-pass (SMA-65)   |                 4.3527 |             4.5731 |      1.3638 |          44.4 |          48.9 |                      0.663 |          0.797 |                         0.268 |                   0.185 |
| P+R two-pass (SMA-65) |                 4.8892 |             5.0548 |      1.3558 |          47.1 |          45.8 |                      0.657 |          0.764 |                         0.259 |                   0.183 |
| **P+SEP** two-pass    |                 4.5788 |             4.8081 |      1.3592 |          44.7 |          45.2 |                      0.661 |          0.779 |                         0.252 |                   0.203 |
| **P-none** two-pass   |                 4.8972 |             5.0576 |      1.4552 |          30.3 |          24.3 |                      0.597 |          0.737 |                         0.044 |                   0.040 |

### Decision readout (paired 95% CI, verdict by the pre-registered rule)

Primary contrasts on the benchmark set B; signs as in the Design, positive favouring the first-named arm on accuracies and CAPEval, negative on NLL.
The secondary measurements (caption-token NLL, both shuffled gaps, ReCap-256, the referenced POPE AUROCs and the committed ImageNet-100 top-1) and the secondary and reported contrasts are in [readout.md](results/paired-a22/readout.md).

| Benchmark                   | P+SEP − P                          | P+SEP − X-dist                  | R-SEP − R-JOINT                 | R-JOINT − N-dist                | P-none − N-none                    | P-none − X-none                    |
| --------------------------- | ---------------------------------- | ------------------------------- | ------------------------------- | ------------------------------- | ---------------------------------- | ---------------------------------- |
| COCO-1000 content-token NLL | +0.226 [+0.198, +0.254] worse      | +0.245 [+0.217, +0.272] worse   | −0.034 [−0.051, −0.017] better  | −0.047 [−0.063, −0.030] better  | +0.064 [+0.044, +0.085] worse      | +0.038 [+0.018, +0.058] worse      |
| ImageNet-100, period-free   | −0.016 [−0.033, +0.002] unresolved | −0.042 [−0.060, −0.024] worse   | +0.027 [+0.009, +0.045] better  | +0.063 [+0.043, +0.084] better  | −0.018 [−0.030, −0.007] unresolved | −0.015 [−0.027, −0.004] unresolved |
| CAPEval C (pp)              | +0.3 [−1.8, +2.5] matches          | −0.5 [−2.8, +1.8] unresolved    | +0.7 [−1.9, +3.3] matches       | +1.0 [−1.4, +3.3] matches       | −4.9 [−8.2, −1.7] worse            | −1.8 [−4.7, +1.1] unresolved       |
| CAPEval P (pp)              | −3.7 [−6.3, −1.2] worse            | −2.0 [−4.6, +0.7] unresolved    | +0.2 [−2.7, +3.1] unresolved    | +4.2 [+1.4, +7.0] better        | −2.6 [−5.5, +0.4] unresolved       | −2.3 [−5.3, +0.7] unresolved       |
| POPE AUROC, image only      | −0.002 [−0.007, +0.004] matches    | −0.004 [−0.010, +0.001] matches | +0.003 [−0.002, +0.009] matches | +0.010 [+0.003, +0.016] matches | −0.016 [−0.023, −0.009] worse      | −0.004 [−0.010, +0.002] matches    |
| SugarCrepe (pooled)         | −0.018 [−0.026, −0.011] worse      | −0.013 [−0.021, −0.006] worse   | +0.015 [+0.009, +0.021] better  | +0.007 [+0.000, +0.013] matches | −0.009 [−0.015, −0.002] unresolved | −0.007 [−0.013, +0.000] unresolved |

The three interactions, (D − C) − (B − A), positive meaning the first-named factor does more in the second row:

| Benchmark                   | Separate softmax × two passes: (P+SEP − P) − (R-SEP − N-dist) | Two passes × prior: (P − N-dist) − (P-none − N-none) | Prior × architecture: (P − P-none) − (X-dist − X-none) |
| --------------------------- | ------------------------------------------------------------- | ---------------------------------------------------- | ------------------------------------------------------ |
| COCO-1000 content-token NLL | +0.306 [+0.275, +0.339] sub-additive                          | −0.386 [−0.419, −0.353] super-additive               | −0.019 [−0.042, +0.004] unresolved                     |
| ImageNet-100, period-free   | −0.106 [−0.132, −0.080] sub-additive                          | +0.106 [+0.082, +0.130] super-additive               | −0.011 [−0.030, +0.008] unresolved                     |
| CAPEval C (pp)              | −1.3 [−4.6, +2.0] unresolved                                  | +8.2 [+3.9, +12.3] super-additive                    | +1.0 [−3.2, +4.9] unresolved                           |
| CAPEval P (pp)              | −8.1 [−12.0, −4.3] sub-additive                               | +11.3 [+7.2, +15.3] super-additive                   | +4.1 [−0.2, +8.4] unresolved                           |
| POPE AUROC, image only      | −0.014 [−0.023, −0.006] sub-additive                          | +0.014 [+0.005, +0.024] super-additive               | +0.001 [−0.005, +0.008] additive                       |
| SugarCrepe (pooled)         | −0.040 [−0.050, −0.031] sub-additive                          | +0.049 [+0.040, +0.059] super-additive               | +0.012 [+0.004, +0.020] super-additive                 |

R-SEP's single-pass gain split along the ladder, R-SEP − N-dist = (R-JOINT − N-dist) + (R-SEP − R-JOINT), on the benchmarks where R-SEP − N-dist counts:

| Benchmark                   | R-SEP − N-dist | Output map: R-JOINT − N-dist | Normalization: R-SEP − R-JOINT |
| --------------------------- | -------------: | ---------------------------: | -----------------------------: |
| COCO-1000 content-token NLL |         −0.080 |                 −0.047 (58%) |                   −0.034 (42%) |
| ImageNet-100, period-free   |         +0.090 |                 +0.063 (70%) |                   +0.027 (30%) |
| CAPEval P (pp)              |           +4.4 |                   +4.2 (95%) |                      +0.2 (5%) |
| POPE AUROC, image only      |         +0.013 |                 +0.010 (75%) |                   +0.003 (25%) |
| SugarCrepe (pooled)         |         +0.022 |                 +0.007 (30%) |                   +0.015 (70%) |

By rule 1 the next experiment is the split arm in the second pass; rule 2 names the split arm, O(t) + W_O(alpha_I i), as the follow-up in the single pass ("Variants considered and not run").
Neither is launched or proposed here.

### What the readout does not say

- **ReCap moves the other way.**
    On ReCap-256, held-out captions of the training distribution, both second-pass readers beat P: P+SEP − P −0.0046 [−0.0063, −0.0029] nats and shuffled gap +0.060 [+0.056, +0.064], better past the 0.003 margin. P+R is the lowest ReCap NLL of all eleven models (1.3558).
    The losses are on COCO's short captions and the benchmarks, so in two passes the separate read fits the long training captions and transfers worse, rather than reading the image worse everywhere.
- **R-JOINT − R-CE is mixed**: better on content NLL (−0.019 [−0.034, −0.003]) and caption NLL, worse on CAPEval C (−2.5 [−5.0, −0.1] pp) and ImageNet-100 (−0.023 [−0.040, −0.006]).
    The output-map share above is moving the image values off the native O under the joint mass. R-CE, which adds the same W_O read while keeping them in O, still did nothing in SMA-60, so the share is not "a new output map" in general.
- **One seed per arm**, against single-seed comparators: the intervals cover image resampling, not training-seed variation, and each interaction combines four single-seed runs.
- **One judge pass.**
    CAPEval uses each arm's saved first pass (owner decision 6759855593, Log 2026-11-10), so its intervals carry no judge noise. The 2.0 pp margin was set from seed spread and the same-seed SMA-58 rerun, which already include it.
- **The comparators trained at older commits**, on bit-identical code paths (Design, "Reusing the comparators"). R-CE, N-none and X-none were rescored at the approved commit and reproduce their committed COCO-1000 rows exactly and ReCap-256 within 0.001 (R-CE's COCO and ReCap differences exactly zero).
- **COCO-1000's train exclusion is `UNPROVEN`**, as for every arm and comparator here; the comparisons are paired on the same images.

### Learning curves and the single pass (diagnostics)

Milestone COCO-1000 and ReCap-256 ([results/](results/), `<arm>-<step>/tier_a.json`), no checkpoint selection:

| Arm (path)      | Content NLL at 1k / 2.5k / 5k / 10k / 22.7k | ReCap NLL at 1k / 2.5k / 5k / 10k / 22.7k |
| --------------- | ------------------------------------------- | ----------------------------------------- |
| P+SEP two-pass  | 4.659 / 4.676 / 4.611 / 4.582 / 4.579       | 1.898 / 1.689 / 1.562 / 1.449 / 1.359     |
| R-JOINT         | 4.640 / 4.627 / 4.604 / 4.591 / 4.628       | 1.896 / 1.692 / 1.568 / 1.456 / 1.375     |
| P-none two-pass | 4.872 / 4.844 / 4.877 / 4.865 / 4.897       | 1.937 / 1.751 / 1.636 / 1.532 / 1.455     |

ReCap falls throughout for all three. COCO content NLL keeps falling for P+SEP, turns up after 10k steps for R-JOINT and is flat to rising for P-none; caption-token NLL rises after 1k steps for all three.
The single pass of the two-pass arms (COCO-1000 only, [n-twopass-rsep-s42-single-a24](results/n-twopass-rsep-s42-single-a24/tier_a.json), [n-none-twopass-s42-single-a24](results/n-none-twopass-s42-single-a24/tier_a.json)) does not caption on its own, as P's does not (SMA-65), since none of them trains a single-pass loss. Content NLL is 13.28 for P+SEP and 8.53 for P-none, against P's 11.10.
These rows keep their `UNPROVEN` train-exclusion annotation and are not held-out evidence.

### Inference cost per image

One H100 on merlin, one job, 100 COCO-1000 images (about 250 image rows each), bf16; [inference-cost.json](results/inference-cost.json).

| Arm-path        | Parameters used | Image-row FLOPs, minimal (first image) | Prefill FLOPs as run | Prefill (ms) | Decode step (ms) | Scoring forward (ms) |
| --------------- | --------------: | -------------------------------------: | -------------------: | -----------: | ---------------: | -------------------: |
| X-dist          |         952.6M¹ |                                458.2 G |              564.4 G |         69.2 |             25.7 |                 65.0 |
| R-SEP           |          831.7M |                                231.9 G |              362.0 G |         59.4 |             45.6 |                 54.4 |
| R-JOINT         |          831.7M |                                231.9 G |              362.0 G |         60.6 |             46.8 |                 55.2 |
| P+R two-pass    |          833.9M |                                457.6 G |              594.6 G |         90.1 |             45.8 |                 85.1 |
| P+SEP two-pass  |          833.9M |                                457.6 G |              594.6 G |         90.4 |             47.6 |                 85.4 |
| P-none two-pass |          775.2M |                                457.6 G |              551.6 G |         76.4 |             29.3 |                 71.6 |

¹ Stored; 776.5M are used, since 176.2M of the tower's text attention reads no image row (SMA-64).

R-JOINT costs what R-SEP costs, and P+SEP what P+R costs. P-none has P's architecture: two passes at X-dist's image-row FLOPs, with 1.1x X-dist's prefill time on this H100.
Every source-routed reader nearly doubles the decode step against X-dist and P-none (46-48 ms against 26-29 ms), since it adds a second attention per layer over the cached image keys.

### Training

All three runs finished 22,667 steps with their step-1 anchors met (P+SEP 3.4752, R-JOINT 4.4895, P-none 9.7659, each its smoke's at 1e-4), and both anchor smokes met their references (P 12.35725 against 12.35772, R-SEP 3.46967 exactly; Log 2026-11-09, 2026-11-10).
The post-warmup gradient guard passed for all three.
Training cost came within the estimates: P+SEP 25.3 GPU-h (estimate 26.4), R-JOINT 19.4 (19.5), P-none 20.9 (22.7).

| Model   | Mean reported step (s) | Median step (s) | Peak CUDA (GiB) | Reported training GPU-h |
| ------- | ---------------------: | --------------: | --------------: | ----------------------: |
| P+SEP   |                  1.002 |           0.944 |          45.961 |                  25.315 |
| R-JOINT |                  0.767 |           0.719 |          35.988 |                  19.379 |
| P-none  |                  0.824 |           0.771 |          40.848 |                  20.853 |

Reported training GPU-hours use four GPUs times the final logged training runtime; they exclude separate staging/evaluation allocations. [Full precision and source identities](results/training-diagnostics.json).

![Reported training loss for all three controls](figures/training-loss.png)

![Original post-warmup gradient checks](figures/post-warmup-gradient-check.png)

![Reported training resource use](figures/training-resources.png)

W&B: the runner's offline runs for group `2026-11-07-thesis-controls` have not been uploaded (the prepared CPU upload is not submitted; Log 2026-11-11), so `wandb.runs` is empty and the curves above are drawn from the logged trainer metrics.

### Reproduction on Tillicum

The committed readout was rerun on Tillicum in a CPU job (2026-11-13): the approved commit's `compare.sh`, `readout.py` and `eval_stats.py`, run only on files in git.
The inputs were this experiment's six collected directories, SMA-65's five merlin directories from its branch, and each arm's judge pass 1.
SMA-65's ImageNet-100 rows came from main's Tillicum rescore of the same five checkpoints ([2026-11-10-sma65-tillicum-readout](../2026-11-10-sma65-tillicum-readout/README.md)), so no GPU job was needed.
Seed's merlin rescore of those rows (Run, "Period-free ImageNet-100 rows of SMA-65's directories") was not collected into `results/`.
The rerun's `readout.md` equals seed's byte for byte except four ImageNet-100 cells that involve X-dist, whose Tillicum period-free top-1 is one image lower (0.293 against 0.294):

- P+SEP − X-dist, period-free: −0.041 against −0.042.
- X-dist − X-none, period-free: +0.234 against +0.235.
- The prior × architecture interaction: −0.010 against −0.011.
- One CI end of two committed-form cells moves by 0.001.

Every verdict and every outcome is the same.
The rescore anchors hold. Recovered from the paired differences, merlin's rescored committed top-1 of P, P+R, N-dist, X-dist and R-SEP (0.185, 0.183, 0.170, 0.210, 0.237) lands within 0.002 of SMA-65's own (0.185, 0.183, 0.170, 0.211, 0.237).
Its period-free top-1 (0.268, 0.259, 0.180, 0.294, 0.270) equals Tillicum's except X-dist's single image.
Script: [setup/readout_repro_tillicum.sh](setup/readout_repro_tillicum.sh); output: [results/readout-tillicum/readout.md](results/readout-tillicum/readout.md) and its [diff against merlin's](results/readout-tillicum/diff-vs-merlin.txt).

### Delivery

All fifteen checkpoints of the three arms (1k, 2.5k, 5k, 10k and 22,667 steps, no optimizer state), every evaluation and the paired readout are on Azure under `data/yiming/small-vlm/runs/seed/2026-11-07-thesis-controls/`, each verified by size and sha256 ([azure-delivery.json](results/azure-delivery.json)).
Only the recovery-state transfer is outstanding, and no result depends on it.

## Log

- 2026-11-07: proposed by firstmate (svlm-thesis-arms) as SMA-66, from the literature check's training controls (`svlm-thesis-litcheck`, Section 5.2, items 2, 3 and 6), to run alongside SMA-65 on seed.
    One seed per arm, runner `seed`; no GPU job beyond the Tillicum verification jobs before the issue is Approved.

- 2026-11-07: design corrections before the PR.
    P+SEP was first written to anchor its step 1 on R-SEP's 3.4697: on the image-first caption template the last image row predicts the first caption token from each model's own image path, so the two step-0 losses differ in that target, and the launch anchors on two smokes of approved arms instead; the tests pin the exact equality of the caption rows.
    R-JOINT's first implementation (one SDPA on values widened to two head widths) measured 1.48x R-SEP's step on the slice and now runs two ordinary-width SDPAs over the joint mask.
    Geometry's attention capture, which tier A runs on single-pass checkpoints, treated every separate-sources layer as R-SEP's text-only softmax and would have stopped R-JOINT's tier-A job on its closure check; it now reads R-JOINT's joint mass.

- 2026-11-08: merged main's period-free ImageNet-100 scorer (<https://github.com/leo1oel/small-vlm/pull/103>, f12c761c) so the approved commit writes `correct_no_period`.
    The readout needs the field in every directory of a contrast, and SMA-65's five directories are scored at 16c9545e without it, which would have left the committed top-1 standing in on ten of the thirteen contrasts and all three interactions; they are now rescored into copies (Run, about 1 GPU-h more).
    An in-place rerun would not work: `RowSink` appends full rows beside the old ones, and `eval_stats.py` skips a file in which any row lacks the field.
    `readout.py` now names each contrast the committed top-1 stands in for, rather than checking only the first contrast.

- 2026-11-08 18:05 UTC (seed, merlin): recorded [firstmate approval](https://github.com/leo1oel/small-vlm/pull/102#issuecomment-6718977979) and submitted the first prescribed anchor, P (`n-twopass`), exactly once as **2ecf91352bf318e4**, trial **304359643**.
    Its initial native state is queued; no worker start, anchor pass or formal training is claimed. The frozen checkout remains clean at **9acf895ea5568ef2976b2d59b98e28cb93f0d538**, with the original lock, seed 42, four H100, four optimizer steps and full 22,667-step schedule.
    The two anchor smokes and all three new-arm complete smokes remain required before any formal run. The original step-1 tolerances, non-finite guards and post-warmup gradient rule are unchanged.
    [Native receipt](setup/evidence/first-anchor-20261109/submission.json), [deployed operational package](setup/merlin-anchor-a01/README.md), [20 CPU checks and ten config compositions](setup/merlin-anchor-a01/validation.json), and [deployment identity](setup/evidence/first-anchor-20261109/deployment.json).
    Input preparation uses the existing verified shared training corpus without copying it into GPU allocations. After the delivery worker finished its fully SHA-verified local staging, the coordinator released up to two eight-reader preparation pools (sixteen source readers total); queued jobs reserve their pool and no third bulk preparation is allowed. An eight-reader GPU preparation with a four-reader CPU preparation totals twelve. All already-submitted workers remain frozen.
    [Release evidence](setup/evidence/first-anchor-20261109/nas-budget-release.json) and [18 CPU budget fixtures](setup/evidence/first-anchor-20261109/source-budget-validation.json). New required checkpoints return to the dedicated small-vlm Azure paths without optimizer state; no FreeMorph repository is a target.

- 2026-11-09: submitted the second prescribed four-step anchor, R-SEP (`n-reader-sep`), `b7521a129ec47aa1` / trial `304371537`, once at 04:33:29 UTC, at approved `9acf895e`, seed 42, four H100 and the full 22,667-step horizon. Its initial native state is queued; no worker start or anchor pass is claimed for R-SEP. The first P anchor completed successfully at 04:35:24 UTC: four finite steps, step-1 loss 12.35725212097168 versus 12.357720375061035 (relative error 3.789162362829043e-5, below 1e-4), peak allocated memory 39.45206832885742 GiB, and the approved full horizon, precision and batch verified. It entered training after verified preparation at 04:32:10 UTC. Its preparation pool is released; the queued R-SEP anchor reserves eight source readers alongside the CPU recovery packaging job's four, twelve total across two pools. No third bulk pool, scope change, training replay or formal release occurred. Both measured anchors and all three complete new-arm smokes/judges remain required. [Submission](setup/evidence/second-anchor-20261109/submission.json), [budget proof](setup/evidence/second-anchor-20261109/nas-budget-release.json), [P anchor audit](setup/evidence/second-anchor-20261109/p-anchor-audit.json), [public observation](setup/evidence/second-anchor-20261109/observation.json).

- 2026-11-10: accepted the R-SEP anchor completion at 2026-11-09 15:44:00 UTC: four finite steps, step-1 loss 3.469667911529541 exactly equal to its reference (relative error 0, original tolerance 1e-4), peak allocated memory 33.43936586380005 GiB. Both anchors now pass with the approved world4, GA2, 8,000 tokens per rank, seed42, 22,667-step horizon and fp32-master/bf16 precision. [Full audits](setup/evidence/anchors-passed-20261110/anchor-audits.json). The terminal jobs have zero source-preparation reservation and are retired from native polling. Fresh configurations for P-SEP, R-JOINT and P-none bind both passed completion/gate SHA values; [operational package identities](setup/evidence/anchors-passed-20261110/new-arm-training-a02-identity.json). Preparation is not a submission. The three new arms still require their own four-step training smokes, 20-item tier A and one judge pass each; no formal run is released by these two anchors. No completed anchor, training or evaluation was rerun.

- 2026-11-10 (2026-11-10T04:05:20.612200+00:00): submitted once the following new-arm four-step training smokes: `smoke-n-twopass-rsep-a02 / 44ee1ce30f6eadf7`. The native receipts and exact config/manifest identities are in [this batch](setup/evidence/first-new-smoke-20261110/collection.json). Each uses four H100 GPUs, seed 42, the default throughput profile, the full 22,667-step schedule and the original 64k-token global batch. Both accepted anchor receipts are pinned. The twenty-item evaluation and one-pass judge gates still follow each training smoke; the original complete gate remains required before any formal run. Training inputs reuse the verified shared corpus. At most two preparations and sixteen source readers are reserved across SMA-65/66 and artifact delivery, with one preparation lane for each experiment while both have eligible work. Submission is not worker start or a smoke pass. No scientific changes or duplicate jobs.

- 2026-11-10 (2026-11-10T04:20:17.594050+00:00): submitted once the following new-arm four-step training smokes: `smoke-n-reader-joint-a02 / c0703ecf1734baa1`. The native receipts and exact config/manifest identities are in [this batch](setup/evidence/second-new-smoke-20261110/collection.json). Each uses four H100 GPUs, seed 42, the default throughput profile, the full 22,667-step schedule and the original 64k-token global batch. Both accepted anchor receipts are pinned. The twenty-item evaluation and one-pass judge gates still follow each training smoke; the original complete gate remains required before any formal run. Training inputs reuse the verified shared corpus. At most two preparations and sixteen source readers are reserved across SMA-65/66 and artifact delivery, with one preparation lane for each experiment while both have eligible work. Submission is not worker start or a smoke pass. No scientific changes or duplicate jobs.

    P+SEP training-only smoke completed at 2026-11-10 04:18:51 UTC with four finite rows, positive gradients and maximum allocated memory 44.25625705718994 GiB. Step-1 native loss is 3.4751718044281006; this becomes its formal anchor at the original 1e-4 tolerance. World4, GA2, 8,000 tokens per rank, seed42, the 22,667-step horizon and fp32-master/bf16 default profile were verified; all 60.9M teacher parameters are trainable and flex attention is applied. The checkpoint objective is two-pass CE only, with single-pass CE and KL disabled. Native Trainer loss and token-pooled CE are recorded separately; the formal anchor uses native loss. [Complete training validation](setup/evidence/second-new-smoke-20261110/psep-n-twopass-rsep-training-verification.json). The worker reused the fully verified shared corpus, copying zero corpus bytes; local free space was 2,938,510,548,992 bytes after preparation. This completes only training smoke, not the twenty-item evaluation or judge gate.

    Corrected a stale local configuration-preparer dependency name (`recap_likelihood.py`) to the existing approved `read_shock_score.py`, and pinned the existing geometry entry point. The original launcher already calls these approved files; no scientific code or frozen worker changed. The first attempt stopped locally before its invocation marker, remote writes or scheduler call. All three future source lists matched the exact approved Git objects, and the fresh P+SEP evaluation config then validated. [Diagnosis](setup/evidence/second-new-smoke-20261110/eval-preparer-diagnosis.json), [source audit](setup/evidence/second-new-smoke-20261110/eval-preparer-validation.json).

- 2026-11-10 (2026-11-10T04:33:20.538692+00:00): submitted once the following new-arm four-step training smokes: `smoke-n-none-twopass-a02 / 47ba81e519d463b1`. The native receipts and exact config/manifest identities are in [this batch](setup/evidence/third-new-smoke-20261110/collection.json). Each uses four H100 GPUs, seed 42, the default throughput profile, the full 22,667-step schedule and the original 64k-token global batch. Both accepted anchor receipts are pinned. The twenty-item evaluation and one-pass judge gates still follow each training smoke; the original complete gate remains required before any formal run. Training inputs reuse the verified shared corpus. At most two preparations and sixteen source readers are reserved across SMA-65/66 and artifact delivery, with one preparation lane for each experiment while both have eligible work. Submission is not worker start or a smoke pass. No scientific changes or duplicate jobs.

- 2026-11-10 (2026-11-10T04:48:52.832499+00:00): submitted once the following prescribed smoke evaluation/judge jobs: `smoke-eval-n-twopass-rsep-a03 / 3a1b12f306e25daa`. Exact native receipts, resource requests, dependency SHA identities and frozen source pins are in [this batch](setup/evidence/first-smoke-evaluation-20261110/collection.json). GPU smoke evaluations use the original checkpoint-4 and twenty items, with the approved per-arm inference path; the CPU judge uses those same twenty captions for one pass. These submissions do not rerun training. Both anchors and all three full training/evaluation/judge gates are required before any formal run. At most two bulk preparation pools and sixteen source readers are reserved; queued preparations count. Scientific code, settings, arms and seed remain unchanged. Submission is not a passed gate.

- 2026-11-10: R-JOINT and P-none four-step training-only smokes completed successfully, jobs `c0703ecf1734baa1` and `47ba81e519d463b1`. Step-1 losses are `4.4895477294921875` and `9.765935897827148`, maximum allocated peaks `34.966957569122314` and `39.15292024612427` GiB. All four losses and positive gradients were finite; both training-only gates retain `formal_allowed: false`. [Full public terminal and training-gate evidence](setup/evidence/first-smoke-evaluation-20261110/collection.json). These terminal jobs are retired from native polling; their original checkpoints remain unchanged. Complete twenty-item evaluations and one-pass judges for all three new arms are still required before formal release.

- 2026-11-10 (2026-11-10T05:24:45.757493+00:00): submitted once the following prescribed smoke evaluation/judge jobs: `smoke-eval-n-reader-joint-a03 / 5ae0e7b2eca94d47`. Exact native receipts, resource requests, dependency SHA identities and frozen source pins are in [this batch](setup/evidence/second-smoke-evaluation-20261110/collection.json). GPU smoke evaluations use the original checkpoint-4 and twenty items, with the approved per-arm inference path; the CPU judge uses those same twenty captions for one pass. These submissions do not rerun training. Both anchors and all three full training/evaluation/judge gates are required before any formal run. At most two bulk preparation pools and sixteen source readers are reserved; queued preparations count. Scientific code, settings, arms and seed remain unchanged. Submission is not a passed gate.

- 2026-11-10 (2026-11-10T05:35:17.755824+00:00): latest firstmate owner instruction [PR comment](https://github.com/leo1oel/small-vlm/pull/102#issuecomment-6759855593) changes CAPEval to **one saved judge pass per arm** for the primary C/P summaries and paired intervals; all other approved settings remain unchanged. The three prescribed smoke judges already use one pass and can continue unchanged. No formal three-pass judge was submitted; the old final-judge-a09 package is held and will be replaced with a fresh one-pass package and compatible comparison receipts. Existing GPU work is unchanged; both anchors and all three full smoke gates still control formal release. [Decision receipt](setup/evidence/single-judge-owner-update-20261110/owner-decision.json).

- 2026-11-10 (2026-11-10T05:49:07.792832+00:00): submitted once the following prescribed smoke evaluation/judge jobs: `judge-n-twopass-rsep-a04 / 30115a0dc4f7992d`. Exact native receipts, resource requests, dependency SHA identities and frozen source pins are in [this batch](setup/evidence/psep-smoke-judge-20261110/collection.json). GPU smoke evaluations use the original checkpoint-4 and twenty items, with the approved per-arm inference path; the CPU judge uses those same twenty captions for one pass. These submissions do not rerun training. Both anchors and all three full training/evaluation/judge gates are required before any formal run. At most two bulk preparation pools and sixteen source readers are reserved; queued preparations count. Scientific code, settings, arms and seed remain unchanged. Submission is not a passed gate.

- 2026-11-10 (2026-11-10T06:10:17.098292+00:00): submitted once the following prescribed smoke evaluation/judge jobs: `smoke-eval-n-none-twopass-a03 / 2200bce09be3f531`. Exact native receipts, resource requests, dependency SHA identities and frozen source pins are in [this batch](setup/evidence/pnone-smoke-eval-20261110/collection.json). GPU smoke evaluations use the original checkpoint-4 and twenty items, with the approved per-arm inference path; the CPU judge uses those same twenty captions for one pass. These submissions do not rerun training. Both anchors and all three full training/evaluation/judge gates are required before any formal run. At most two bulk preparation pools and sixteen source readers are reserved; queued preparations count. Scientific code, settings, arms and seed remain unchanged. Submission is not a passed gate.

- 2026-11-10 (2026-11-10T06:31:59.133653+00:00): submitted once the following prescribed smoke evaluation/judge jobs: `judge-n-reader-joint-a04 / 8335a77bc11fbe80`. Exact native receipts, resource requests, dependency SHA identities and frozen source pins are in [this batch](setup/evidence/rjoint-judge-and-results-return-20261110/collection.json). GPU smoke evaluations use the original checkpoint-4 and twenty items, with the approved per-arm inference path; the CPU judge uses those same twenty captions for one pass. These submissions do not rerun training. Both anchors and all three full training/evaluation/judge gates are required before any formal run. At most two bulk preparation pools and sixteen source readers are reserved; queued preparations count. Scientific code, settings, arms and seed remain unchanged. Submission is not a passed gate.

- 2026-11-10: completed public anchor/training-smoke records, P+SEP and R-JOINT twenty-item evaluations and P+SEP single-pass judge were included in the private small-vlm results increment at immutable revision `16c0b5f6bab6c4b6bde91c74b2eda9b2a76ae4e7`; all ten increment objects passed full byte/SHA readback and prior objects were unchanged. No checkpoint payload, private logs, credentials or FreeMorph repository was involved. [Delivery](setup/evidence/rjoint-judge-and-results-return-20261110/hf-results-delivery.json). The observation-only identity reader now recognizes the already frozen smoke-judge schema using exact approved head, arm, one-pass/20-item scope and seven dependency bindings; its synthetic rejection fixtures passed and frozen worker code was not edited. R-JOINT judge `8335a77bc11fbe80` was submitted once; P-none evaluation has verified all local runtime/model/scoring/checkpoint receipts before scoring. Formal training still requires both anchors and all three complete smoke gates.

- 2026-11-10 (2026-11-10T06:40:12.231234+00:00): submitted once the following prescribed smoke evaluation/judge jobs: `judge-n-none-twopass-a04 / 969145a88863270e`. Exact native receipts, resource requests, dependency SHA identities and frozen source pins are in [this batch](setup/evidence/pnone-judge-final-smoke-step-20261110/collection.json). GPU smoke evaluations use the original checkpoint-4 and twenty items, with the approved per-arm inference path; the CPU judge uses those same twenty captions for one pass. These submissions do not rerun training. Both anchors and all three full training/evaluation/judge gates are required before any formal run. At most two bulk preparation pools and sixteen source readers are reserved; queued preparations count. Scientific code, settings, arms and seed remain unchanged. Submission is not a passed gate.

- 2026-11-10: R-JOINT single-pass smoke judge completed at 06:37:56 UTC. P-none smoke evaluation completed at 06:33:42 UTC; its one-pass/20-caption CPU judge `969145a88863270e` was submitted once. These are the last outstanding group-smoke components, not formal results. A fresh future final-judge a15 package implements owner comment 6759855593: exactly one pass over the existing 300 captions, strict per-item completeness/zero failures and a one-pass summary. Twenty-three CPU fixtures passed; the prior never-submitted three-pass a09 remains preserved and superseded. The unchanged scientific checkout is `9acf895e`; a15 has no final config or submission. Future ImageNet/compare input views remain held until their existing three-pass archive bindings are adapted to the approved pass-1 primary protocol.

- 2026-11-10 (2026-11-10T06:49:55.887657+00:00): complete smoke release passed, with both prescribed anchors and all three four-step training, twenty-item evaluation and one-pass judge gates. Full gate SHA: `2c53d8db7e4542e8c7717ebb64fc6ba5d724251351bca83256db7596485904b8`. Formal jobs submitted once in this batch: `train-n-twopass-rsep-a05 / 74962fe4d3b7caed`. [Gate, public validation receipts and native submissions](setup/evidence/full-smoke-release-first-formal-20261110/collection.json). Each formal uses four H100 GPUs, seed 42, 22667 steps, default throughput, original 64k-token global batch and its own smoke step-1 anchor at relative tolerance 1e-4. Non-finite values stop from step 1; the original post-warmup gradient guard checks steps 681-880 against 10x median 700-880 at step 880. The local gate collector initially assumed every files receipt was a path/SHA list; processor receipts instead use a filename-to-SHA mapping. The fresh collector supports the exact two schemas, verifies both original checkpoint sidecars and every evaluation/judge result by full SHA, and passes seven CPU fixtures. This observation-only correction did not rerun smokes or change gates, scientific code or settings. The original consumed collector is preserved. At most two concurrent preparation pools / sixteen source readers remain allowed, one preparation lane for each experiment. Scientific conclusions remain pending.

- 2026-11-10 (2026-11-10T07:08:37.654514+00:00): the next eligible formal arm was submitted once after the preceding SMA-66 job entered training and released its preparation lane. Actual new jobs: `train-n-reader-joint-a05 / 009a9f2f9c26a93f`. [Native submissions and preparation-budget receipts](setup/evidence/second-formal-and-closeout-adapters-20261110/collection.json). All use the previously accepted full smoke gate, four H100 GPUs, seed 42, 22667 steps, default throughput and unchanged step-1/non-finite/post-warmup guards. The two-pool/sixteen-reader limit is unchanged. Future cost a16, period-free ImageNet a17 and paired comparison a18 packages are deployed but unsubmitted. These observation-only adapters bind all offline Hugging Face cache variables to the verified local cache, retain accepted post-hoc comparator receipts, and read the native per-image CAPEval arrays with saved pass-1 as primary. Their 23/37/44 CPU checks passed. Earlier unsubmitted a11/a12/a14 packages remain preserved and superseded. Scientific code, checkpoints, settings, output definitions and tolerances are unchanged. The remaining smoke outputs and full release gate were delivered to the dedicated private small-vlm results repository at revision 76c6c8cbdeaf3cb9c3f48eeeed304ebd9665889f: 34 archive members, two objects, 54486 bytes, fixed-revision byte/SHA readback passed and all 28 prior file identities preserved.

- 2026-11-10 (2026-11-10T07:24:55.794123+00:00): the final approved formal arm was submitted once after R-JOINT entered training and released its preparation lane: `train-n-none-twopass-a05 / 0fc42bc741299b61`. All three formal jobs are now submitted. [Native submissions and preparation-budget receipts](setup/evidence/all-formals-submitted-20261110/collection.json). The full accepted smoke gate, four H100 GPUs per arm, seed 42, 22667 steps, default throughput and original step-1/non-finite/post-warmup guards are unchanged. At most two preparation pools and sixteen source readers remain allowed. Submission is not training completion or scientific acceptance.

- 2026-11-10 (2026-11-10T07:44:26.460064+00:00): submitted once the following prescribed existing-checkpoint evaluation jobs: `comparator-n-reader-s42-a07 / d7ba3e4c108e5523`. Exact native receipts, resource requests, dependency SHA identities and frozen source pins are in [this batch](setup/evidence/first-comparator-20261110/collection.json). Comparator score jobs use the existing final checkpoints and preserve the accepted captions and judge archives. The separate ImageNet job, when listed, changes only the prescribed period-free ImageNet result for the five SMA65 paths; all other accepted metrics remain unchanged. No training or judge pass is rerun by these jobs. At most two bulk preparation pools and sixteen source readers are reserved; queued preparations count. Scientific code, settings, arms and seed remain unchanged. Submission is not a completed evaluation.

- 2026-11-10: the off-Slurm spec state is now `running`, with all three actual formal submissions recorded. The remaining completed smoke-evaluation/judge rows are marked `COMPLETED` from their preserved public zero-exit terminal receipts. This changes records only; the approved scientific commit, labels and live workers are untouched.

- 2026-11-11: verified all three formal completions and recorded native jobs `74962fe4d3b7caed`, `009a9f2f9c26a93f`, `0fc42bc741299b61` as COMPLETED. Each has 22,667 finite full-precision metric rows, an exact step-1 anchor, passed post-warmup guard and five complete model checkpoints. [Terminal receipts and full public metric records](setup/evidence/formals-completed-rce-observer-20261111/collection.json). Formal training completion is not held-out/scientific acceptance; prescribed evaluation, comparison and model returns continue.

- 2026-11-11: R-CE comparator `d7ba3e4c108e5523` is terminal FAILED at validation after scoring and summary phases exited zero. The public traceback is `KeyError: self_distill_path` in the ReCap header check; approved `read_shock_score.py` deliberately omits that header field for its default single path. The observer also assumes the old judge-loader return shape, whereas the approved loader returns images/counts arrays. A fresh post-hoc observer audit will use the native contracts, preserve the failed completion and every existing output, and run no inference or judge calls. Frozen scientific commit and worker sources are unchanged.

- 2026-11-11: the separate [R-CE post-hoc audit](setup/evidence/rce-posthoc-accepted-20261111/audit-collection.json) passed on the original completed scoring outputs. It recognizes the approved native single-path header default and validates the original three judge archives against the native images/counts shape; eight CPU fixtures passed. Original job `d7ba3e4c108e5523` stays FAILED at its observer wrapper, and no worker file, scientific source or output was overwritten. All 1,000 COCO, 256 ReCap, 9,000 POPE, 7,511 SugarCrepe and 1,000 ImageNet items were checked; caption per-image anchor errors and ReCap mean difference are exactly zero. Period-free ImageNet top-1 is 0.266. Saved judge pass 1 remains primary; all three archived passes are byte-identical. [Collected results](results/n-reader-s42/). No inference, training, native submission or judge call was added by this recovery.

- 2026-11-11 (2026-11-11T05:25:22.238015+00:00): submitted once the following prescribed existing-checkpoint evaluation jobs: `comparator-n-none-s42-a19 / b349ec616c9bcc12`. Exact native receipts, resource requests, dependency SHA identities and frozen source pins are in [this batch](setup/evidence/remaining-comparator-a19-20261111/collection.json). Comparator score jobs use the existing final checkpoints and preserve the accepted captions and judge archives. The separate ImageNet job, when listed, changes only the prescribed period-free ImageNet result for the five SMA65 paths; all other accepted metrics remain unchanged. No training or judge pass is rerun by these jobs. At most two bulk preparation pools and sixteen source readers are reserved; queued preparations count. The fresh a19 observer recognizes the native omitted single-path ReCap header and native judge archive shape; eight CPU rejection/acceptance fixtures passed. R-CE has no config in a19 and cannot be resubmitted by it. Original checkpoints, scientific code, settings, arms and seed remain unchanged. No Azure input download occurs; retained verified inputs are reused. Submission is not a completed evaluation.

- 2026-11-11: prepared and deployed fresh observation-only closeout packages after all three formal completions: a20 binds the original three final, twelve milestone and two single-pass diagnostic evaluations to passed training receipts; a22 retains the original thirteen paired contrasts and three interactions. [Source pins, CPU fixtures, deployment and prepared config identities](setup/evidence/posteval-and-compare-observers-20261111/collection.json). The ReCap header reader accepts an omitted path only for native single-pass scoring; the pending final judge count follows the owner-approved one-pass protocol. The comparison binds R-CE to its original FAILED validation completion and separately labelled passed post-hoc audit, preserving all archived judge passes while using saved pass 1 as primary. The original unsubmitted a08/a18 packages remain preserved and superseded. Thirty-three evaluation fixtures, fifty comparison fixtures and ten future-entrypoint checks passed; no GPU, inference or judge call was made by these checks or deployments. These prepared configurations are not submissions and are not added to jobs. Retained full-SHA inputs are reused, with no Azure input download. Approved scientific code, item sets, checkpoints, settings and guards are unchanged.

- 2026-11-11 (2026-11-11T05:48:49.875279+00:00): returned all three completed formal public metric streams and terminal gates, plus the existing R-CE result files and labelled post-hoc observer audit, to the private dedicated `funnyhappy2/small-vlm-results` repository. The two bounded slices are at immutable revisions `b336e5e49197092a09d84e65d17c8ab68e7dd944` and `0b82bc40cab28aa2a27de4189e3e7f8f189c57a8`. Full remote bytes/SHA and complete archive reopening passed; prior repository objects are unchanged. [Receipts and split coverage audit](setup/evidence/formal-public-hf-return-20261111/collection.json) prove all 57 original non-scope members were retained. The oversized a07 metadata preparation stopped before deployment or upload; these fresh smaller slices fixed only that packaging limit. No inference, judge pass, training, model upload or FreeMorph repository access occurred. Model checkpoints stay preserved on NAS; prescribed held-out work and scientific review of the new controls remain pending.

- 2026-11-11 (2026-11-11T06:02:47.423147+00:00): submitted once the following prescribed closeout jobs: `eval-n-twopass-rsep-final-22667-a20 / 0f39d3c59429c60b`. The native receipts and exact config/manifest identities are recorded under [this batch](setup/evidence/first-final-eval-and-observer-closeout-20261111/collection.json). The mirrored operational packages include validated prepared configurations; only actual receipt-backed submissions are added to jobs. This records submission, not worker start or completion. The scientific checkout stays at `9acf895e`; settings, retained checkpoints and evaluation paths are unchanged. Model returns exclude optimizer state. New final CAPEval judges, when listed, use the owner-approved single saved pass. Each queued preparation reserves capacity, with at most two bulk preparation pools and sixteen total source readers; healthy jobs are not restarted.

- 2026-11-11: the same closeout batch also records the prepared three-arm CPU-only W&B upload (`wandb-a23`, 19 CPU fixtures; 192,332,574 opaque bytes), bound to original run IDs and exact final train/loss. It is deployed but not submitted; no remote run is claimed synced. Runtime/copy helpers remain unchanged; private logs and console upload stay excluded. The two read-only result collectors cover all 17 prescribed evaluation profiles, exact three-archive comparator reuse, full transport SHA and exclusive captures (7 profile tests, 8 comparator checks, 2 transport tests). Future-entrypoint deployment-name mapping and scoped W&B observation passed 10 selection tests and 7 observer checks. Prepared cost and three model-return configs are mirrored; their jobs are still unsubmitted. No science change or repeated inference/judging is involved.

- 2026-11-11 (2026-11-11T07:12:14.568360+00:00): submitted once the following prescribed closeout jobs: `eval-n-reader-joint-final-22667-a20 / ef802c6dab3055d2`. The native receipts and exact config/manifest identities are recorded under [this batch](setup/evidence/rjoint-final-and-nnone-results-20261111/collection.json). The mirrored operational packages include validated prepared configurations; only actual receipt-backed submissions are added to jobs. This records submission, not worker start or completion. The scientific checkout stays at `9acf895e`; settings, retained checkpoints and evaluation paths are unchanged. Model returns exclude optimizer state. New final CAPEval judges, when listed, use the owner-approved single saved pass. Each queued preparation reserves capacity, with at most two bulk preparation pools and sixteen total source readers; healthy jobs are not restarted.

- 2026-11-11 (2026-11-11T07:13:12.486164+00:00): the prescribed comparator for `n-none-s42` completed and passed full-file byte/SHA capture (39 files). Job `b349ec616c9bcc12` is terminal and retired from native polling. The COCO/ReCap anchors are passed/passed; all three saved judge-pass archives are preserved, with pass 1 primary and zero new judge calls. SMA-66 scientific conclusions still await the complete prescribed paired comparisons. The approved scientific head, retained checkpoint and settings are unchanged. [Validated capture](setup/evidence/rjoint-final-and-nnone-results-20261111/collection.json); [collected results](results/n-none-s42/).

- 2026-11-11: the result-record check reached the 25 MiB experiment-directory cap. Two older Git copies of input manifests are now stored as lossless gzip files; their decompressed bytes and original source SHA values are unchanged, and the original launch files and local raw copies remain preserved. This changes documentation storage only and does not touch any worker, output or scientific setting. [Storage identities](setup/evidence/rjoint-final-and-nnone-results-20261111/documentation-storage.json).

- 2026-11-11: the spelling hook incorrectly treated the suffix of native job `3a1b12f306e25daa` as an English typo. The original identifier was restored before publication, and an experiment-local exception now protects that exact identifier; other spelling checks remain enabled. No scheduler record or result changed.

- 2026-11-11 (2026-11-11T07:48:41.314551+00:00): submitted once the following prescribed closeout jobs: `judge-n-twopass-rsep-s42-twopass-a15 / 561758a660741c3c`. The native receipts and exact config/manifest identities are recorded under [this batch](setup/evidence/psep-final-and-judge-20261111/collection.json). The mirrored operational packages include validated prepared configurations; only actual receipt-backed submissions are added to jobs. This records submission, not worker start or completion. The scientific checkout stays at `9acf895e`; settings, retained checkpoints and evaluation paths are unchanged. Model returns exclude optimizer state. New final CAPEval judges, when listed, use the owner-approved single saved pass. Each queued preparation reserves capacity, with at most two bulk preparation pools and sixteen total source readers; healthy jobs are not restarted.

- 2026-11-11 (2026-11-11T07:49:58.703086+00:00): the prescribed evaluation for `n-twopass-rsep-s42-twopass` completed and passed full-file byte/SHA capture (13 files). Job `0f39d3c59429c60b` is terminal and retired from native polling. SMA-66 scientific conclusions still await the complete prescribed paired comparisons. The approved scientific head, retained checkpoint and settings are unchanged. [Validated capture](setup/evidence/psep-final-and-judge-20261111/collection.json); [collected results](results/n-twopass-rsep-s42-twopass/).

- 2026-11-11: returned all three full public formal metric streams and terminal gates to dedicated small-vlm Azure, in three content-addressed archives. Each archive and manifest passed full remote bytes/SHA readback and every archive member was reopened and verified. [Azure manifests, credential-free paths and readback receipts](setup/evidence/azure-formal-archives-and-pnone-final-20261111/collection.json). Only the three bulky Git documentation log copies are replaced by explicit archive-member locators to keep this experiment below its 25 MiB documentation cap; original NAS/local/HF copies and earlier Git commits remain. The original collection manifest is retained in the delivery evidence. The first transfer entrypoint stopped before credentials or Azure writes because its completion path omitted `worker/`; a fresh configuration binds the verified original worker completion SHA and succeeded. Scientific sources, results and settings were unchanged.

- 2026-11-11: submitted once the prescribed P-none final held-out evaluation `eval-n-none-twopass-final-22667-a20 / dca6c3929ff62892` at approved `9acf895e`, from the retained checkpoint. [Native submission and preparation-budget receipt](setup/evidence/azure-formal-archives-and-pnone-final-20261111/collection.json). This is submission, not completion; the two-pool/sixteen-reader bound remains in force. Model-only checkpoint returns and the remaining prescribed comparisons are still pending; this archive delivery is not scientific acceptance.

- 2026-11-11 (2026-11-11T08:11:55.298912+00:00): The complete final held-out evaluation and owner-approved single CAPEval judge pass for `n-twopass-rsep-s42-twopass` passed. Native job `561758a660741c3c` is terminal and retired from polling. [Complete public capture and byte/SHA identities](setup/evidence/psep-final-judge-complete-20261111/collection.json); [collected results](results/n-twopass-rsep-s42-twopass/). Only fully validated outputs are accepted. Scientific acceptance still requires the remaining prescribed metrics, comparisons and owner review; the approved code, retained checkpoints and settings are unchanged.

- 2026-11-11 (2026-11-11T08:26:18.881134+00:00): submitted once the following prescribed existing-checkpoint evaluation jobs: `comparator-x-none-s42-a19 / 0080b78f132af0fb`. Exact native receipts, resource requests, dependency SHA identities and frozen source pins are in [this batch](setup/evidence/xnone-comparator-started-20261111/collection.json). Comparator score jobs use the existing final checkpoints and preserve the accepted captions and judge archives. The separate ImageNet job, when listed, changes only the prescribed period-free ImageNet result for the five SMA65 paths; all other accepted metrics remain unchanged. No training or judge pass is rerun by these jobs. At most two bulk preparation pools and sixteen source readers are reserved; queued preparations count. The fresh a19 observer recognizes the native omitted single-path ReCap header and native judge archive shape; eight CPU rejection/acceptance fixtures passed. R-CE has no config in a19 and cannot be resubmitted by it. Original checkpoints, scientific code, settings, arms and seed remain unchanged. No Azure input download occurs; retained verified inputs are reused. Submission is not a completed evaluation.

- 2026-11-11: An initial local status-record call used the post-evaluation registry, which excludes comparator-a19, and stopped before writing records. The existing auxiliary recorder recorded the already submitted X-none job; no scheduler submission or worker operation was repeated. [Public correction receipt](setup/evidence/xnone-comparator-started-20261111/record-route-correction.json).

- 2026-11-11 (2026-11-11T08:41:03.051487+00:00): submitted once the following prescribed closeout jobs: `judge-n-reader-joint-s42-a15 / e62f8a430ffdb77f`. The native receipts and exact config/manifest identities are recorded under [this batch](setup/evidence/rjoint-final-gpu-and-judge-20261111/collection.json). The mirrored operational packages include validated prepared configurations; only actual receipt-backed submissions are added to jobs. This records submission, not worker start or completion. The scientific checkout stays at `9acf895e`; settings, retained checkpoints and evaluation paths are unchanged. Model returns exclude optimizer state. New final CAPEval judges, when listed, use the owner-approved single saved pass. Each queued preparation reserves capacity, with at most two bulk preparation pools and sixteen total source readers; healthy jobs are not restarted.

- 2026-11-11 (2026-11-11T08:41:22.782712+00:00): the prescribed evaluation for `n-reader-joint-s42` completed and passed full-file byte/SHA capture (15 files). Job `ef802c6dab3055d2` is terminal and retired from native polling. SMA-66 scientific conclusions still await the complete prescribed paired comparisons. The approved scientific head, retained checkpoint and settings are unchanged. [Validated capture](setup/evidence/rjoint-final-gpu-and-judge-20261111/collection.json); [collected results](results/n-reader-joint-s42/).

- 2026-11-11 (2026-11-11T08:59:19.317318+00:00): submitted once the following prescribed closeout jobs: `judge-n-none-twopass-s42-twopass-a15 / 551b2066976e2b75`. The native receipts and exact config/manifest identities are recorded under [this batch](setup/evidence/pnone-final-gpu-and-judge-20261111/collection.json). The mirrored operational packages include validated prepared configurations; only actual receipt-backed submissions are added to jobs. This records submission, not worker start or completion. The scientific checkout stays at `9acf895e`; settings, retained checkpoints and evaluation paths are unchanged. Model returns exclude optimizer state. New final CAPEval judges, when listed, use the owner-approved single saved pass. Each queued preparation reserves capacity, with at most two bulk preparation pools and sixteen total source readers; healthy jobs are not restarted.

- 2026-11-11 (2026-11-11T09:00:07.101353+00:00): the prescribed evaluation for `n-none-twopass-s42-twopass` completed and passed full-file byte/SHA capture (13 files). Job `dca6c3929ff62892` is terminal and retired from native polling. SMA-66 scientific conclusions still await the complete prescribed paired comparisons. The approved scientific head, retained checkpoint and settings are unchanged. [Validated capture](setup/evidence/pnone-final-gpu-and-judge-20261111/collection.json); [collected results](results/n-none-twopass-s42-twopass/).

- 2026-11-11 (2026-11-11T09:06:05.657104+00:00): The complete final held-out evaluation and owner-approved single CAPEval judge pass for `n-reader-joint-s42` passed. Native job `e62f8a430ffdb77f` is terminal and retired from polling. [Complete public capture and byte/SHA identities](setup/evidence/rjoint-final-complete-azure-20261111/collection.json); [collected results](results/n-reader-joint-s42/). Only fully validated outputs are accepted. Scientific acceptance still requires the remaining prescribed metrics, comparisons and owner review; the approved code, retained checkpoints and settings are unchanged.

- 2026-11-11 (2026-11-11T09:07:08.672288+00:00): delivered 7 bounded public-result/training-record archives to the dedicated small-vlm Azure account `https://vigstandard.blob.core.windows.net`, container `data`, prefix `yiming/small-vlm/runs/seed/2026-11-07-thesis-controls/`. Each object passed full remote byte/SHA readback and every archive member was reopened and SHA-verified. The [delivery index](results/azure-delivery.json) records credential-free paths, manifest identities, byte counts and the remaining-closeout boundary. Existing model deliveries are reused; no optimizer state or FreeMorph destination is included. This is partial delivery while prescribed technical items remain.

- 2026-11-11 (2026-11-11T09:09:21.961642+00:00): submitted once the following prescribed existing-checkpoint evaluation jobs: `imagenet65-a17 / dfdcbf1263f83a67`. Exact native receipts, resource requests, dependency SHA identities and frozen source pins are in [this batch](setup/evidence/periodfree-submitted-20261111/collection.json). Comparator score jobs use the existing final checkpoints and preserve the accepted captions and judge archives. The separate ImageNet job, when listed, changes only the prescribed period-free ImageNet result for the five SMA65 paths; all other accepted metrics remain unchanged. No training or judge pass is rerun by these jobs. At most two bulk preparation pools and sixteen source readers are reserved; queued preparations count. The fresh a19 observer recognizes the native omitted single-path ReCap header and native judge archive shape; eight CPU rejection/acceptance fixtures passed. R-CE has no config in a19 and cannot be resubmitted by it. Original checkpoints, scientific code, settings, arms and seed remain unchanged. No Azure input download occurs; retained verified inputs are reused. Submission is not a completed evaluation.

- 2026-11-11 (2026-11-11T09:13:51.917316+00:00): The prescribed existing-checkpoint comparator with saved judges for `x-none-s42` passed. Native job `0080b78f132af0fb` is terminal and retired from polling. [Complete public capture and byte/SHA identities](setup/evidence/xnone-complete-azure-20261111/collection.json); [collected results](results/x-none-s42/). Only fully validated outputs are accepted. Scientific acceptance still requires the remaining prescribed metrics, comparisons and owner review; the approved code, retained checkpoints and settings are unchanged.

- 2026-11-11 (2026-11-11T09:14:32.830611+00:00): delivered 8 bounded public-result/training-record archives to the dedicated small-vlm Azure account `https://vigstandard.blob.core.windows.net`, container `data`, prefix `yiming/small-vlm/runs/seed/2026-11-07-thesis-controls/`. Each object passed full remote byte/SHA readback and every archive member was reopened and SHA-verified. The [delivery index](results/azure-delivery.json) records credential-free paths, manifest identities, byte counts and the remaining-closeout boundary. Existing model deliveries are reused; no optimizer state or FreeMorph destination is included. This is partial delivery while prescribed technical items remain.

- 2026-11-11: corrected an observation-only records assumption before publication: X-none has 27 original public files and N-none has 39 because their retained judge archives differ. Both complete file sets now revalidate against the pinned per-arm archive, original output validation and full SHA identities; scientific settings and files are unchanged.

- 2026-11-11 (2026-11-11T09:21:06.702474+00:00): The complete final held-out evaluation and owner-approved single CAPEval judge pass for `n-none-twopass-s42-twopass` passed. Native job `551b2066976e2b75` is terminal and retired from polling. [Complete public capture and byte/SHA identities](setup/evidence/all-final-tier-a-complete-20261111/collection.json); [collected results](results/n-none-twopass-s42-twopass/). Only fully validated outputs are accepted. Scientific acceptance still requires the remaining prescribed metrics, comparisons and owner review; the approved code, retained checkpoints and settings are unchanged.

- 2026-11-11: archived three unique operational input manifests and their 18 original Git-path identities to dedicated small-vlm Azure with full remote SHA and reopened-member verification. Replaced 15 duplicate compressed metadata copies in this status branch with verified locators, retaining one exact full copy per identity in Git and all original frozen NAS/local packages unchanged. The archival proof is in [this closeout batch](setup/evidence/all-final-tier-a-complete-20261111/documentation-archive.json); scientific source and inputs are unchanged.

- 2026-11-11 (2026-11-11T09:26:17.536052+00:00): delivered 10 bounded public-result/training-record archives to the dedicated small-vlm Azure account `https://vigstandard.blob.core.windows.net`, container `data`, prefix `yiming/small-vlm/runs/seed/2026-11-07-thesis-controls/`. Each object passed full remote byte/SHA readback and every archive member was reopened and SHA-verified. The [delivery index](results/azure-delivery.json) records credential-free paths, manifest identities, byte counts and the remaining-closeout boundary. Existing model deliveries are reused; no optimizer state or FreeMorph destination is included. This is partial delivery while prescribed technical items remain.

- 2026-11-11 (2026-11-11T09:32:26.504433+00:00): recorded the three accepted training diagnostic curves and exact source identities, with the original gradient checks recomputed from all public metrics. A local archive preparation schema mismatch (dependency list versus dict) was fixed before any upload or source mutation; no job or scientific behavior changed. [Rendering and validation](setup/evidence/training-diagnostics-20261111/collection.json).

- 2026-11-11 (2026-11-11T09:32:48.213366+00:00): delivered 11 bounded public-result/training-record archives to the dedicated small-vlm Azure account `https://vigstandard.blob.core.windows.net`, container `data`, prefix `yiming/small-vlm/runs/seed/2026-11-07-thesis-controls/`. Each object passed full remote byte/SHA readback and every archive member was reopened and SHA-verified. The [delivery index](results/azure-delivery.json) records credential-free paths, manifest identities, byte counts and the remaining-closeout boundary. Existing model deliveries are reused; no optimizer state or FreeMorph destination is included. This is partial delivery while prescribed technical items remain.

- 2026-11-11 (2026-11-11T10:12:32.058241+00:00): submitted once the following prescribed closeout jobs: `return-n-twopass-rsep-a10 / 713332cf2057c1a0`. The native receipts and exact config/manifest identities are recorded under [this batch](setup/evidence/psep-model-return-started-20261111/collection.json). The mirrored operational packages include validated prepared configurations; only actual receipt-backed submissions are added to jobs. This records submission, not worker start or completion. The scientific checkout stays at `9acf895e`; settings, retained checkpoints and evaluation paths are unchanged. Model returns exclude optimizer state. New final CAPEval judges, when listed, use the owner-approved single saved pass. Each queued preparation reserves capacity, with at most two bulk preparation pools and sixteen total source readers; healthy jobs are not restarted.

- 2026-11-12: completed and captured the prescribed paired readout: 13 contrasts, 3 interactions and 15 benchmarks, using only saved judge pass 1 (no judge rerun). The collector was updated to accept the two new single-pass summary/provenance outputs; all 20 output files passed full byte/SHA transfer checks. [Readout](results/paired-a22/readout.md), [capture and Azure receipts](setup/evidence/paired-20261112-a22/record-files.json), [immutable Azure manifest](https://vigstandard.blob.core.windows.net/data/yiming/small-vlm/runs/seed/2026-11-07-thesis-controls/artifact-returns/closeout-20261111/paired-analysis-a22/9be7fc70fff1a1ca358654c88746829019496e5511d11d5e5b6735ce25f7f2a6/MANIFEST.json). All 24 archive members passed Azure full-byte/SHA readback and reopening.

- 2026-11-12: the owner defines delivery closeout as all experiment data verified on Azure plus a submitted GitHub PR. W&B sync, PR merge and additional scientific acceptance do not block that delivery criterion. The remaining prescribed diagnostics and recovery-state transfer are retained in scope.

- 2026-11-12: P+SEP and R-JOINT model returns are fully verified on Azure: ten checkpoints, 100 model files, 33476929624 bytes. Both terminal native returns are captured under [delivery evidence](setup/evidence/psep-rjoint-azure-20261112/); their verification archive also passed full Azure byte/SHA readback and all eleven member checks. [Model and archive index](results/azure-delivery.json). P-none return, twelve milestones, two single-pass diagnostics, inference cost and recovery-state delivery remain pending. The owner defines closeout as verified Azure delivery plus a submitted GitHub PR; merge, W&B sync and further scientific review do not gate this delivery criterion.

- 2026-11-13: all remaining prescribed SMA66 evaluations and model returns are collected and verified on Azure: twelve milestones, two single-pass diagnostics, inference cost and the P-none five-checkpoint return. The three arms now have all fifteen model checkpoints and 150 files delivered. [Exact results and Azure receipts](setup/evidence/remaining-delivery-20261112/). The single-pass diagnostics retain their original `UNPROVEN` train-exclusion annotation and are not promoted to held-out evidence. Recovery-state Azure delivery and the consolidated delivery index remain pending; no model, seed or scientific setting changed.

- 2026-11-13 (firstmate, svlm-thesis-arms): results.
    Seed's delivery (8e25fa3c) holds every prescribed output: three trainings, final tier A with one judge pass each, twelve milestones, two single-pass diagnostics, comparator rescoring, SMA-65's period-free ImageNet-100 rescore, the paired readout (a22) and inference cost, and all fifteen checkpoints verified on Azure.
    Filled Results and the TL;DR from seed's readout and reran it on Tillicum from the committed files (Results, "Reproduction on Tillicum"). Every verdict reproduced.
    The ~1 GPU-h Tillicum rescore of SMA-65's ImageNet-100 rows was not run, since main's SMA-65 Tillicum readout already scored those five checkpoints with the period-free field.
    Merged origin/main into the branch (conflict in `devtools/eval_stats.py`: main's `_paired_rows` and period-free SugarCrepe folded into this PR's `ITEM_ACCURACIES` loop, `compare`'s outputs unchanged).
    On the merged head a CPU job ran the template check (fresh), the full suite (1930 passed, 16 CUDA-only skipped), the lint gate and `experiments.py check`, all clean.
    The approved commit's code and every result are unchanged.
