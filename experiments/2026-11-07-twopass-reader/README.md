---
id: 2026-11-07-twopass-reader
title: Two-pass native model with the R-SEP reader in its second pass, trained on the two-pass CE alone, at 0.6B
# proposed -> approved -> running -> results -> done, or abandoned (docs/experiment-workflow.md)
status: running
owner: firstmate (svlm-twopass-rsep)
# The agent that launches it once approved. The runner:<name> label on the Linear issue wins over this field; empty means tillicum, the captain's own agent (docs/experiment-workflow.md#runners).
runner: seed
question: At 0.6B, does R-SEP's separate image softmax in the second pass of a native two-pass model trained on its two-pass CE alone raise its benchmark scores over the same model without it, and does the model with it match or beat X-dist on CAPEval, SugarCrepe, POPE and ImageNet-100?
pr: https://github.com/leo1oel/small-vlm/pull/101
# Linear issue (e.g. SMA-12) where the captain discusses and approves; `new --from-linear`, `new --create-linear` or `link` fills it.
linear: SMA-65
# Becomes exp/sma-12-2026-11-07-twopass-reader when linked, so Linear's GitHub integration links the PR.
branch: exp/sma-65-2026-11-07-twopass-reader
# Full SHA the jobs run, recorded at approval. Later commits may only touch experiments/.
commit: 16c9545e2cf2d8aaddb06c108df1efe47bf97608
config: exp-campaign-n-twopass, exp-campaign-n-twopass-sep (the model file follows --size)
launcher: uv run --no-sync python devtools/campaign.py submit <arm> --size 0.6b --seed 42 --no-eval [--mode smoke|full], then SELF_DISTILL_PATH=two_pass devtools/eval_tier_a.sh per checkpoint, devtools/paper_heldout_eval.slurm for the comparators' content-token rows, and devtools/inference_cost.py
# The cluster profile the jobs run on (docs/clusters/<name>.md); required once launched.
cluster: merlin
# Absolute path on the runner's cluster, normally $VLM_RUNS_ROOT/<id>.
output_root: $VLM_RUNS_ROOT/2026-11-07-twopass-reader
gpu_budget: 2 jobs x 4 GPUs x about 5.3-6.1 h, about 46 GPU-h for training (one seed per arm), plus smoke (about 1.5 GPU-h), evaluation (about 8 GPU-h) and 9 judge passes
# The Slurm jobs (or, off Slurm, launch ids) whose completion finishes the run; move superseded jobs to the Log.
jobs:
  - {"id": "954b22233fd0d32b", "arm": "n-twopass", "kind": "train", "state": "COMPLETED"}
  - {"id": "986e54cf8bd6a664", "arm": "n-twopass-sep", "kind": "train", "state": "COMPLETED"}
  - {"id": "7618453e069f587c", "arm": "n-twopass", "kind": "eval", "state": "COMPLETED"}
  - {"id": "6f3f2fbc6d59e610", "arm": "n-twopass-sep", "kind": "eval", "state": "COMPLETED"}
  - {"id": "f6f1c02b2c02221d", "arm": "n-twopass", "kind": "checkpoint-return", "state": "COMPLETED"}
  - {"id": "5bfb9f3d1f3cc76b", "arm": "n-twopass-sep", "kind": "checkpoint-return", "state": "COMPLETED"}
  - {"id": "0e746a87544d54dc", "arm": "n-twopass-s42-twopass", "kind": "judge", "state": "COMPLETED"}
  - {"id": "7e6e4bda2a4400a9", "arm": "n-twopass-sep-s42-twopass", "kind": "judge", "state": "COMPLETED"}
  - {"id": "8c4d0505a1d46ea2", "arm": "n-twopass", "kind": "eval", "state": "COMPLETED"}
  - {"id": "05bcc66fc407736c", "arm": "n-twopass-sep", "kind": "eval", "state": "COMPLETED"}
  - {"id": "dd94d88c0d18d85d", "arm": "inference-cost", "kind": "inference-cost", "state": "FAILED"}
  - {"id": "c9bcc92db62fcc4c", "arm": "compare", "kind": "compare", "state": "FAILED"}
  - {"id": "70ad7d5e174e3283", "arm": "inference-cost", "kind": "inference-cost", "state": "COMPLETED"}
  - {"id": "bf4b10b3cee5d821", "arm": "compare", "kind": "compare", "state": "COMPLETED"}
  - {"id": "4da4b64226566258", "arm": "n-twopass", "kind": "eval", "state": "COMPLETED"}
  - {"id": "fc75d57eb4cdba5c", "arm": "n-twopass-sep", "kind": "eval", "state": "COMPLETED"}
  - {"id": "5514d1e9c9fa8ca6", "arm": "n-twopass", "kind": "eval", "state": "COMPLETED"}
  - {"id": "f1c80ae82c4870e6", "arm": "n-twopass-sep", "kind": "eval", "state": "COMPLETED"}
  - {"id": "0bb8261d0dc0dfc2", "arm": "n-twopass", "kind": "eval", "state": "COMPLETED"}
  - {"id": "6d6d976f3272e96f", "arm": "n-twopass-sep", "kind": "eval", "state": "COMPLETED"}
  - {"id": "a86d6f2e46ffeba2", "arm": "n-twopass", "kind": "eval", "state": "FAILED"}
  - {"id": "0b076c06d6757036", "arm": "n-twopass", "kind": "eval", "state": "COMPLETED"}
  - {"id": "12793aef384a3fa9", "arm": "n-twopass-sep", "kind": "eval", "state": "COMPLETED"}
  - {"id": "5354baaa3a0ee633", "arm": "completed-formals", "kind": "wandb-upload", "state": "FAILED"}
#  - {id: 123456, arm: baseline, kind: train}
result: "Owner accepted dropping the second-pass reader and preferring two-pass CE alone; P remains 2.60 pp below X-dist on ImageNet-100. Technical closeout continues."
# The TL;DR `sync` keeps at the top of the Linear issue, in plain words a researcher reads in 15 seconds: numbers with their interval, no job ids or internal arm names (docs/experiment-workflow.md#the-tldr).
# question defaults to the question above; fill answer and meaning with the results; needs_decision names the decision the captain must make (sync labels the issue needs-decision while it is set) and is emptied once decided.
# progress and eta extend the Status line while it runs (sync counts Slurm jobs itself); setup is the key configuration at a glance, one row per setting.
tldr:
  question: The native model run twice (encode the image with its own single pass, then read the encoded rows again as plain tokens) matches the separate-tower model on compositional matching but not on ImageNet zero-shot, while a reader that gives text a separate softmax over the image is the best single-pass reader on ImageNet; does putting that reader into the second pass, in a model trained only for its two-pass use, get both?
  answer: "Owner-accepted: drop the second-pass reader (CAPEval P -3.13 pp [-5.78, -0.39], SugarCrepe -3.33 pp [-4.07, -2.56] versus P); prefer two-pass CE alone over S-own. P still trails X-dist on ImageNet-100 by 2.60 pp [1.00, 4.20]."
  meaning: "The owner accepted the three registered conclusions on 2026-11-11. Scientific acceptance is complete, and all prescribed model evaluations are complete. W&B delivery and the final archival index/report are separate technical closeout. The owner selected Azure as the final destination for all ten model-only checkpoints, whose returned bytes and SHA identities are verified. One training seed and saved judge pass 1; no follow-on arms or seeds."
  needs_decision: ""
  progress: "All prescribed evaluations, eight milestones, both single-pass diagnostics, cost and paired readout are complete. Ten model-only checkpoints and fourteen public archives are verified on Azure. W&B closeout failed its remote readback; a read-only native adapter passed 24 CPU tests and is deployed for one bounded recovery within the preparation budget. The owner-accepted scientific conclusions stand; final W&B readback and the delivery index remain."
  eta:
  # Training: arms and what differs, model, data, steps x batch, LR schedule, precision, seeds, compute. Analysis: checkpoints, eval sets, sample counts, compute.
  setup:
    Arms: two native two-pass models trained on the two-pass caption CE alone (no single-pass CE, no distillation term), one plain and one whose second-pass text also reads the image rows in a separate softmax through a zero-initialized output projection; compared with the separate-tower model, the self-distilled two-pass model, the separate-softmax single-pass reader and the native baseline
    Model: Qwen3-0.6B, fully trainable, ImageNet-distilled ARM-E Stage-1 prior; the second pass has its own norms and a 2.2M-parameter image connector, and the reader adds 58.7M parameters
    Data: encoder-recap-clean-v1, the same sample order as SMA-58, SMA-59 and SMA-60
    Steps x batch: 22,667 steps x 64k tokens (about 1.28M captions)
    LR schedule: 2e-5 for every group, 3% warmup, cosine to 0
    Precision: fp32 master weights, bf16 autocast
    Seeds: 42 (one run per arm)
    Compute: seed cluster (merlin), 4 H100 per run, about 46 GPU-h training plus about 10 GPU-h smoke and evaluation
# Checkpoints the runner uploads to Azure for later analysis (devtools/checkpoint_return.py): always the final one of every run, plus these steps; optimizer: true adds optimizer and resume state.
return_checkpoints: {steps: [1000, 2500, 5000, 10000], optimizer: false}
# W&B (project small-vlm, group = id; runs are named <id>/<arm>): `experiments.py wandb <id>` and `sync` fill runs with each arm's run URL; report is an optional W&B report URL.
wandb:
  runs: {}
  report:
---

# Two-pass native model with the R-SEP reader in its second pass, trained on the two-pass CE alone, at 0.6B

Runs on the external cluster (runner `seed`, cluster `merlin`, 4 H100 80 GB per run), where SMA-58, SMA-59 and SMA-60 trained every comparator.
It replaces the withdrawn SMA-63 (<https://github.com/leo1oel/small-vlm/pull/97>, closed), which stacked the reader on S-own's single pass; the captain approved the replacement on 2026-11-07 ("好的, 继续").
This PR adds the two options behind default-off flags (`model.self_distill.single_pass_ce` and `model.self_distill.second_pass_image_reader`), two arm configs and launcher entries, their tests, and this spec.

## Question and hypothesis

SMA-64 (<https://github.com/leo1oel/small-vlm/pull/99>, merged) benchmarked the two-pass path of SMA-58's S and SMA-59's S-own: the single pass's final image rows are spliced back and read by a second pass through the same LM weights, as plain causal tokens on the text weights.
At X-dist's parameters and image-row compute, that path matches X-dist on SugarCrepe and POPE, closes about 69% of the COCO-1000 caption NLL gap G and about half of the CAPEval gap, but stays behind on zero-shot ImageNet-100.
SMA-60 (<https://github.com/leo1oel/small-vlm/pull/93>, merged) found R-SEP the best single-pass reader: text reads text and image in separate softmaxes, the image message through a zero-initialized W_O, and it reaches ImageNet-100 0.235, above X-dist's 0.209, with CAPEval P 3.7 pp above N-dist.
All numbers are seed 42 at step 22,667; SMA-64's rows were measured on Tillicum and the others on merlin.

| Model (path)             | COCO NLL ↓ | ReCap NLL ↓ | CAPEval C | CAPEval P | POPE AUROC (gray-ref., image only) | SugarCrepe (pooled) | ImageNet-100 top-1 |
| ------------------------ | ---------: | ----------: | --------: | --------: | ---------------------------------: | ------------------: | -----------------: |
| N-dist (single)          |     4.8627 |      1.3944 |      41.1 |      40.6 |                       0.681, 0.665 |               0.756 |              0.167 |
| X-dist                   |     4.5656 |      1.3642 |      44.9 |      47.5 |                       0.675, 0.665 |               0.790 |              0.209 |
| R-SEP (single)           |     4.8105 |      1.3727 |      43.1 |      44.3 |                       0.697, 0.678 |               0.779 |              0.235 |
| S-own (two-pass, SMA-64) |     4.6587 |      1.3768 |      44.4 |      42.1 |                       0.685, 0.670 |               0.790 |              0.176 |

The two strengths look complementary: the second pass gives text the image in its own key format, and R-SEP's separate image softmax gives text an image read that does not compete with text keys for softmax mass.
SMA-63 could not combine them, because its reader acted in the single pass, and under the `image_encoder` mask image rows never read text, so nothing the reader did reached the second pass.
Here the reader acts in the second pass, where text reads the re-encoded image rows.

Two changes are made together, each with its own control, because the model is meant to run two passes at inference:

1. **The objective is the two-pass caption CE alone** (arm P), not S-own's CE(single) + CE(two-pass) + KL(two-pass ‖ single).
1. **The second pass gets R-SEP's separate image softmax** (arm P+R), with P as its control.

Expected: P comes closer to X-dist than S-own's two-pass path on COCO NLL and CAPEval P, since the single-pass terms no longer pull shared weights toward a path nobody runs.
P+R beats P on ImageNet-100 and CAPEval P, where R-SEP's single-pass gains were largest, and stays level on SugarCrepe and POPE.
The second expectation is uncertain: in SMA-60 the same separately normalized image message added on top of a mixed read (R-CE) gave nothing (−0.005 [−0.021, +0.011] nats), and R-SEP's gain came with removing the mixed read; in the second pass the mixed read is X-dist's same-format read and stays (see [the reader](#the-second-pass-reader)).

## Design

### The objective: the two-pass CE alone

S and S-own were trained so that their single pass, the inference path then, improves; the two-pass path was the teacher.
A model used two-pass at inference has no use for the single-pass terms, and the evidence says they cost the two-pass path:

1. **At equal parameters and compute, only the objective is left.**
    SMA-64 put the two-pass path at X-dist's parameters (773.0M or 775.2M used against 776.5M) and image-row compute (456.5-457.6 against 458.2 GFLOPs per image), and it still trails X-dist by +0.09 nats on COCO, 2.2-3.5 pp on CAPEval and 0.04-0.05 on ImageNet-100.
    SMA-59 then showed the interface is not what is missing: the second pass's own norms and connector left the two-pass COCO NLL where the shared-weight path had it (4.65865 against 4.65668, +0.002 [−0.003, +0.007]).
    What remains is that every shared weight also serves the single pass, through its own CE and through the KL that pulls it toward the two-pass output.
1. **The single-pass terms buy nothing a two-pass model uses.**
    They bought the single pass 13-18% of G on COCO (SMA-58, SMA-59) and no benchmark ground: S and S-own's single passes are within 2 pp of N-dist on CAPEval and at its SugarCrepe (SMA-64).
1. **Serving both paths shows up where the two-pass path is weakest.**
    S's two-pass ImageNet-100 is below its own single pass (−0.029 [−0.047, −0.012]), and S-own's is not above it (−0.010 [−0.027, +0.007]), while X-dist, trained only to be read, is at 0.211.
1. **It is X-dist's objective.**
    X-dist trains the tower and the LM on caption CE through the read; with the two-pass CE alone, the native model is trained the same way, with its visual attention inside the LM's layers instead of a tower's, so P against X-dist asks whether that placement still matters once the objectives match.
1. **It is cheaper.**
    No single-pass vocabulary projection and no KL head (measured below).

S-own's second-pass norms and connector are kept.
With the two-pass objective the single pass is the encoder and the second pass the reader, and these give each its own norms and a connector between them, as X-dist has.
SMA-64 found S-own's and S's two-pass paths level on every benchmark but POPE's gray-referenced AUROC, so the choice costs nothing measured, and it makes SMA-59's S-own two-pass the exact objective control (same architecture, init, data and order).
With `single_pass_ce: false` the forward skips the single pass's CE before any vocabulary projection, the KL is not computed (`kl_weight: 0` is required), and the single pass trains only through the image rows it hands to the second pass.

Because the objective differs from S-own's, P is a new arm, the matched control for P+R.

### The second-pass reader

In the second pass every row runs on the text weights with the base causal mask and 1D RoPE, so the re-encoded image rows have text-projected keys and values.
P+R adds, at every layer and for text queries only, R-SEP's separate image softmax: the same queries read the image keys alone, with the same keys and values, and the message enters the residual stream through a per-layer W_O (2048 to 1024, bias-free, 58.7M parameters over 28 layers) that starts at zero.

```diff
 forward (training, model.self_distill)
   single pass                            # N-dist forward; the reader is never armed here
-  CE(single)                             # single_pass_ce: false skips it, and the KL
   self_distill_two_pass_embeds           # final image rows, rescaled, through S-own's connector
   plain_reader_pass(model, image rows)   # masks, visual routing, MRoPE off; S-own's norms on
+    arms the reader with the pass's image rows
     each layer, text queries:
       out = O · softmax(q·K over all causal keys) V                  # the plain read, as P
+          + W_O · softmax(q·K over the image keys only) V            # R-SEP's image softmax, W_O = 0 at step 0
   CE(two-pass)
```

- **Step 0 is exactly P.**
    The armed forward recomputes the class forward's plain read with the same operations, and a zero W_O adds exact zeros; tests check the training loss, both paths' logits and two-pass generation at `atol=0`, and the CUDA test checks the step-0 loss under the default throughput levers.
- **Where it acts.**
    Only inside `plain_reader_pass`, so the single pass never runs it; only on text queries, so the second pass's image rows are unchanged; and only on image keys, so a text token before the image gets no message and text-only rows run P's second pass exactly.
    In two-pass generation the decode steps read the prompt's image keys from a per-layer boolean record the prefill keeps.
- **Why the plain read stays.**
    R-SEP removed the single pass's mixed read, where text keys and visual keys of a different format compete in one softmax.
    In the second pass every key is in the text format, the read X-dist's LM uses, so removing it would start the model blind to the image and throw away the read SMA-64 measured as tower-quality on SugarCrepe and POPE.
    The reader adds what R-SEP's image softmax provides there: an image read whose mass does not compete with the text keys.
- **Why the text K/V.**
    R-SEP's image softmax reads the image rows on their own keys and values, which in the second pass are the text projections; SMA-60's R-TKV, which read through the text K/V in the single pass, was level with R-SEP (+0.004 [−0.005, +0.014]).

### Settings shared by both arms

Everything is SMA-59's S-own on the E1.1 0.6B recipe (`experiments/2026-10-31-selfdistill-own-teacher/README.md`) except the loss:

| Setting                | Value                                                                                                                                                                      |
| ---------------------- | -------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| Language model         | Qwen3-0.6B, pretrained, fully trainable, DDP                                                                                                                               |
| Steps and tokens       | 22,667 optimizer steps, 64k tokens per step (4 GPUs x GA 2 x 8,000 tokens), about 1.28M image-caption samples                                                              |
| Optimizer and schedule | AdamW (0.9, 0.999), weight decay 0, grad clip 1.0, LR 2e-5 for every group including the second pass's norms, connector and reader W_O, 3% warmup (680 steps), cosine to 0 |
| Precision              | fp32 master weights, bf16 autocast; default throughput profile, `compile_decoder_layers` off                                                                               |
| Data and order         | encoder-recap-clean-v1, seed 42 (`stream_seed_offset` 0), the sample order of every SMA-58, SMA-59 and SMA-60 arm                                                          |
| Vision input           | SigLIP2 NaFlex preprocessing, 16-px patches, at most 256 patches per image                                                                                                 |
| Visual prior           | the ImageNet-distilled ARM-E Stage-1 `campaign-siglip2-naflex-imagenet-10ep-arm-e-attn-copy/checkpoint-12520`, transplanted into the LM                                    |
| Second pass            | S-own's: its own RMSNorm gains (copied from the LM at the build) and a residual GELU connector on the spliced rows (output layer zero), 2.2M parameters                    |
| Loss                   | the two-pass caption CE alone (`single_pass_ce: false`, `kl_weight: 0`)                                                                                                    |
| Prompt contract        | plain caption template, EOS terminal, no read token                                                                                                                        |
| Checkpoints            | milestones at 1k, 2.5k, 5k, 10k and 22,667 steps, all returned to Azure without optimizer state                                                                            |
| Environment            | cluster `merlin` (runner seed), the `small-vlm-t214` lock (torch 2.14.1, transformers 5.19.0), 4 H100 80 GB on one node per run                                            |

### Arms

| Arm | What runs                                                                                  | Step 0           | Parameters used        | Launcher arm / config                          |
| --- | ------------------------------------------------------------------------------------------ | ---------------- | ---------------------- | ---------------------------------------------- |
| P   | S-own's two passes, trained on the two-pass CE alone                                       | S-own's two-pass | 775.2M                 | `n-twopass` / `exp-campaign-n-twopass`         |
| P+R | P, plus R-SEP's separate image softmax for second-pass text through a zero-initialized W_O | exactly P        | 833.9M (+58.7M reader) | `n-twopass-sep` / `exp-campaign-n-twopass-sep` |

One seed (42) per arm, two new training runs, no reruns and no extra seeds.
`tests/test_campaign.py::test_sma65_arms_differ_by_the_objective_and_the_reader_alone` checks that P's composed config differs from S-own's by `self_distill.single_pass_ce` and `self_distill.kl_weight` alone, and P+R's from P's by `self_distill.second_pass_image_reader` alone.
Both arms are evaluated on their two-pass path, the path they are trained and meant to run.

### What each comparison isolates

All contrasts are paired on the same images of each benchmark.

| Contrast                | What differs                                                                    | Question                                                                                  |
| ----------------------- | ------------------------------------------------------------------------------- | ----------------------------------------------------------------------------------------- |
| P+R − P                 | the second-pass reader                                                          | does R-SEP's image softmax in the second pass move the benchmarks (primary)               |
| P+R − X-dist            | weight placement, interface details, the reader (+58.7M parameters)             | does the two-pass native model with the reader match or beat the tower (primary)          |
| P − X-dist              | weight placement and interface details, at equal objective, parameters, compute | is the native two-pass model a tower once trained like one                                |
| P − S-own two-pass      | the objective alone (same architecture, init, data and order)                   | do the single-pass CE and KL cost the two-pass path                                       |
| P+R − R-SEP, P − N-dist | two passes against one                                                          | how far the second pass moves each reader (reported, at about 1.7x the image-row compute) |

### Variants considered and not run

- **R-SEP proper in the second pass** (text's plain softmax over text keys only, the image through the W_O alone): it starts the two-pass model blind to the image instead of at P, so it has no step-0 anchor and gives up the read SMA-64 measured as tower-quality on SugarCrepe and POPE.
- **The reader with S-own's objective** (single-pass CE and KL kept): the weights the reader reads through would still have to serve a single pass that never runs it; if P loses to S-own's two-pass path, this is the follow-up.
- **R-TKV's or R-CE's variants of the image read**: in the second pass the image rows' own keys and values are already the text projections, so R-SEP and R-TKV coincide there, and R-CE's single-softmax form is what this reader computes on top of the plain read.
- **S's shared-weight second pass** (no own norms or connector): level with S-own's on SMA-64's benchmarks, and it would leave the objective contrast without its exact control.
- **Extra seeds**: one seed per arm, as every comparator.

### Reusing the comparators

The fairness rule ([experiment-workflow.md](../../docs/experiment-workflow.md#results-and-figures)) puts runs into one comparison only on the same cluster and hardware, or through a matched anchor run.
P and P+R train on merlin on 4 H100 80 GB, as SMA-58's N-dist and X-dist, SMA-59's S-own and SMA-60's R-SEP did, under the same lock and launcher profile.

- **Same code on the compared paths.**
    The comparators ran at 0c06930c (SMA-58), 8eed62e5 (SMA-59) and 970547bc (SMA-60).
    Since then `uv.lock` is unchanged, the YAML files those arms compose are unchanged (new arms' configs and `config_schema.py`'s default-off fields only), and `train_campaign.py` only gained an opt-in metrics hook; every model change sits behind a flag that defaults off.
    A before/after run of this PR on the tiny models of the test suite (Verification) reproduces N-dist, R-CE, R-SEP, S, S with a zero KL weight and S-own bit for bit: 433 tensors (training losses and components, every gradient, single and two-pass logits and generations), all equal.
- **Free anchors inside each run.**
    Step 1's logged values are computed before any update, on the same init, data order and slice as SMA-59's S-own, so the smoke's step 1 (which is the formal run's step 1) checks the cluster, data, transplant and forward before any formal GPU-hour.

| Arm | Step-1 value                     | Must equal                                                                                                                        | Relative tolerance | Why                                                                                                                  |
| --- | -------------------------------- | --------------------------------------------------------------------------------------------------------------------------------- | -----------------: | -------------------------------------------------------------------------------------------------------------------- |
| P   | `loss` (= `caption_two_pass_ce`) | S-own's step-1 `caption_two_pass_ce`, 12.357720375061035 (SMA-59, `setup/evidence/formal-start/n-selfdistill-own/` on its branch) |               1e-4 | the same two-pass function on the same kernels (FlexAttention in the single pass); only the terms beside it are gone |
| P+R | `loss` and `caption_two_pass_ce` | P's step 1 in this launch                                                                                                         |               1e-4 | exactly P's function at a zero W_O, on the same kernels                                                              |

`grad_norm` is not compared: P's gradient is the two-pass CE's alone, and P+R's writers get gradient at step 1.
If P misses its anchor, the environment changed: stop both arms, record the values in the Log and ask firstmate.
If only P+R misses, stop it and report; its forward differs from P's by more than the reader.

- **Evaluation on the same cluster.**
    The comparators' committed tier-A records are merlin's (SMA-58 N-dist and X-dist, SMA-60 R-SEP), except S-own's two-pass benchmarks, which only SMA-64 measured, on Tillicum.
    The runner therefore re-evaluates S-own's final checkpoint on its two-pass path on merlin at the approved commit, which also anchors the two-pass harnesses on merlin: its COCO-1000 rows must equal SMA-59's committed merlin two-pass file (caption NLL 4.65865) to 1e-4 nats per image, and its other headlines must land within SMA-64's anchor tolerances of SMA-64's Tillicum record (0.001 on the scoring benchmarks, 2.0 pp on CAPEval); a miss is reported, and the within-merlin contrasts stand.
    The committed single-pass records hold no per-item likelihood files and, scored before PR #100, no COCO-1000 content-token rows, so N-dist, X-dist and R-SEP's final checkpoints are rescored (COCO-1000, ReCap-256 and the likelihood suite) at the approved commit, and their committed merlin CAPEval judge passes are reused.
    Their caption-token COCO-1000 rows must equal the committed files to 1e-4 nats per image and their other scoring headlines must land within 0.001 of the committed `tier_a.json`.

### Confounds

- **Parameters.**
    P uses 775.2M parameters, 0.2% fewer than X-dist's 776.5M; P+R uses 833.9M, 7.4% more.
    A P+R win over X-dist is therefore not parameter-matched; P+R against P is the reader's contrast at a known parameter cost, and R-SEP's single-pass record says what the same 58.7M bought in one pass.
- **Inference compute.**
    Both arms run two passes, about X-dist's prefill compute (SMA-64: 550-552 against 564 GFLOPs per image).
    The reader adds no image-row compute and, per text token, about 176 MFLOPs (the W_O, 117 MFLOPs, and a softmax over at most 256 image keys, 59 MFLOPs), about 14% of a 0.6B decode step's 1.27 GFLOPs; the cost job measures it.
- **Start.**
    Both arms start with the two-pass read shock (step-1 two-pass CE 12.36 against R-SEP's text-blind 3.47 and X-dist's 6.86), and without the single-pass CE nothing anchors the LM's text ability during warmup; S-own healed the same start with the single-pass CE beside it.
    The post-warmup gradient guard below watches for it.
- **Kernels.**
    Both arms keep FlexAttention in the single pass and run the second pass on SDPA, as S-own did; the reader's image softmax runs SDPA with a boolean mask.
- **One seed per arm** against single-seed comparators: the intervals include image and judge-pass resampling, not training-seed variation.

### Cost

The measured anchors are merlin's: S-own trained at a mean 1.0262 s per step (25.96 GPU-h, peak 41.5 GiB; SMA-59) and N-dist at 0.505 s (12.84 GPU-h; SMA-58).
P and P+R's step times relative to S-own were measured on Tillicum in one job on one H200 MIG slice (job 429594, [setup/step-time-tillicum-mig.json](setup/step-time-tillicum-mig.json), script [setup/bench_step.py](setup/bench_step.py)): forward and backward at the 0.6B shape with the default throughput levers, random weights, 3 samples of 256 image rows and 86 text tokens each (the slice's 16 GB holds no more of S-own), no optimizer step.

| Arm    | Median step on the slice | Ratio to S-own | Peak on the slice |
| ------ | -----------------------: | -------------: | ----------------: |
| N-dist |                  0.174 s |          0.524 |           7.1 GiB |
| S-own  |                  0.333 s |          1.000 |           9.1 GiB |
| P      |                  0.273 s |          0.821 |           8.5 GiB |
| P+R    |                  0.315 s |          0.947 |           9.3 GiB |

The slice's N-dist-to-S-own ratio (0.524) is close to merlin's (0.492), so the ratios transfer; scaled from S-own's merlin step they give P about 0.84 s and P+R about 0.97 s per step, and from N-dist's about 0.79 s and 0.91 s.
P is cheaper than S-own because it runs no single-pass vocabulary projection and no KL head; the reader costs P+R a second masked softmax and its W_O at every second-pass layer.
The optimizer step, which the slice did not time, grows by the reader's 58.7M parameters (7.6%).
The seed smoke and the first formal steps measure the real step times; a run more than 1.5x its estimate is reported on the PR.

| Item                                                                                   | GPU-h (estimate) | Basis                                                                                     |
| -------------------------------------------------------------------------------------- | ---------------: | ----------------------------------------------------------------------------------------- |
| P training                                                                             |       about 21.2 | 22,667 steps x 0.84 s x 4 GPUs (the higher of the two scalings)                           |
| P+R training                                                                           |       about 24.5 | 22,667 steps x 0.97 s x 4 GPUs                                                            |
| Smoke (two 4-step runs on 4 GPUs, two 20-item two-pass tier-A smokes)                  |        about 1.5 | SMA-60's smokes                                                                           |
| Two-pass tier A of P, P+R and S-own's checkpoint (scores and captions)                 |        about 4.5 | about 1.5 GPU-h each; SMA-64 measured 2.3-3 slice-hours each on a seventh of an H200      |
| Milestones: two-pass COCO-1000 and ReCap-256 at four steps per arm                     |        about 1.2 | eight milestone jobs                                                                      |
| Comparator rescoring (COCO-1000, ReCap-256, likelihood suite of N-dist, X-dist, R-SEP) |        about 1.5 | three single-path scores jobs                                                             |
| Single-path COCO-1000 of P and P+R, and the inference-cost job                         |        about 0.6 | SMA-64's cost job took 9 minutes on a slice                                               |
| **Total**                                                                              |     **about 55** | plus 9 CAPEval judge passes (three per two-pass arm, S-own's included) on CPU and the API |

Peak memory should stay well under 80 GB: S-own peaked at 41.5 GiB, and P+R adds the reader's fp32 parameters, gradients and Adam state (about 0.9 GB) and its masked softmax.

## Verification before approval

Done on Tillicum in Slurm jobs only (CPU-only jobs and one H200 MIG slice); the seed smoke is the first training run, as for SMA-59, SMA-60 and SMA-63.

- **Default paths are bit-identical** (CPU job 429572): one script ran N-dist, R-CE, R-SEP, S, S with a zero KL weight and S-own, on the test suite's tiny models with fixed seeds, once on this PR's base (20053373; main's later 7c2c25f8 changes evaluation code only) and once on this branch, and compared 433 tensors (training losses and logged components, every parameter's gradient, single and two-pass logits and greedy generations): all equal ([setup/bitident.py](setup/bitident.py), [setup/bitident_compare.py](setup/bitident_compare.py), [setup/bitident-429572.txt](setup/bitident-429572.txt)).
- **`tests/test_twopass_reader.py`** builds P and P+R on the same perturbed S-own weights (teacher norms and connector moved off their start) and checks:
    - options off install nothing (no reader, the class attention forward), and the objective option at its default leaves Arm S's loss unchanged;
    - a fresh build starts every reader W_O at zero, unarmed, owned by `model.self_distill_teacher`, and `plain_reader_pass` arms it for its scope only;
    - **step-0 equivalence**: a fresh P+R equals P at `atol=0` in the training loss and components, both paths' logits and two-pass generation, with the image first and with a text token before it;
    - **the reader acts only where intended**: with W_O moved, the single pass is bitwise P's, the second pass's image rows and the text before the first image row are bitwise P's, every text row after an image changes, and text-only inputs are P's; at one layer the reader's output equals a hand-computed softmax over the image keys alone through W_O, and a text token before the image gets no message;
    - **gradients reach the writers**: every fresh W_O gets a nonzero gradient at step 0 while every other gradient equals P's exactly, the writers are force-trained and land in the LM's 2e-5 optimizer group;
    - **the objective**: P's and P+R's loss is the two-pass CE alone (no single-pass CE or KL component), and its gradients equal those of the evaluation route's two-pass CE;
    - **exact reload**: `save_pretrained` and `from_pretrained` rebuild the reader from `config.json` and reproduce every tensor, both paths' logits at `atol=0` and two-pass generation;
    - cached two-pass generation reproduces the teacher-forced two-pass logits step by step, its decode steps read the prompt's image rows through the reader, and no reader state outlives the call; the scorer backbone (`run_prepared_backbone`) reads through the reader; the two configs pass load-time validation and the invalid combinations are rejected;
    - on CUDA, P+R under the default levers matches stock attention, and a fresh P+R's loss equals P's exactly under the levers.
- **Targeted CPU tests** (CPU jobs 429572 and 429586): `test_twopass_reader`, `test_route_selfdistill`, `test_self_distill_two_pass_eval`, `test_campaign` and `test_inference`; the two failures they found are in the Log, and the full suite below is after the fixes.
- **MIG slice, job 429589** (1g.18gb): the CUDA tests of `test_twopass_reader`, `test_route_selfdistill` and `test_self_distill_two_pass_eval`, 82 passed.
- **Full suite and lint** (CPU job 429595, rebased on main at 7c2c25f8): `devtools/lint.py` passed (codespell, ruff, basedpyright 0 errors), and the full suite gave 1812 passed, 13 skipped (the CUDA-only tests, which the MIG job runs); `experiments.py check` passes.

## Run

Environment: cluster profile `merlin` ([docs/clusters/merlin.md](../../docs/clusters/merlin.md)), the verified runtime bundle built from `uv.lock` (torch 2.14.1, transformers 5.19.0), 4 H100 80 GB on one node per run; launch from a checkout at `commit` ([onboarding-external-agent.md](../../docs/onboarding-external-agent.md)).
The inputs are SMA-58's (the 0.6B Stage-1 checkpoint, encoder-recap-clean-v1, COCO-1000, ReCap-256, CAPEval and the likelihood-suite sets), already on merlin, plus the comparators' final checkpoints (SMA-58 N-dist and X-dist, SMA-59 S-own, SMA-60 R-SEP), which the runner already holds; nothing is downloaded inside a GPU job.
Merlin has no `sbatch`: submit each command through the native scheduler with the same arguments, as for SMA-58 to SMA-60, and record the native ids in `jobs:`.

### Smoke (before any formal run)

```bash
ARMS="n-twopass n-twopass-sep"
SMOKE=$VLM_RUNS_ROOT/2026-11-07-twopass-reader-smoke; export VLM_EXPERIMENT=2026-11-07-twopass-reader-smoke
for ARM in $ARMS; do
  VLM_ARM=$ARM-smoke uv run --no-sync python devtools/campaign.py submit $ARM --size 0.6b --seed 42 --mode smoke --root $SMOKE
done
# pass, per arm: exit 0; finite losses over the 4 steps; peak memory under 80 GB; the logged loss equals
#   caption_two_pass_ce and no caption_single_ce or caption_self_distill_kl is logged; the "Training throughput
#   levers applied" line applies flex_attention; the parameter overview counts model.self_distill_teacher as
#   trainable (2.2M for n-twopass, 60.9M for n-twopass-sep); and step 1 meets its anchor (Design).
# Two-pass tier A on 20 items per smoke checkpoint: the reload, every two-pass harness and cached two-pass decoding
#   through the reader.
for ARM in $ARMS; do
  SELF_DISTILL_PATH=two_pass LIMIT=20 PASSES=1 devtools/eval_tier_a.sh \
    $SMOKE/$ARM/0.6b/s42/cosine-smoke/checkpoint-4 $SMOKE/eval/$ARM --name 2026-11-07-twopass-reader-smoke-$ARM
done
# pass: every job exits 0 with finite scores and 20 non-empty captions per arm.
```

If any arm fails, record it in the Log and on the PR and launch no formal run until firstmate answers.

### Formal runs

```bash
ROOT=$VLM_RUNS_ROOT/2026-11-07-twopass-reader; export VLM_LOG_DIR=$ROOT/logs VLM_EXPERIMENT=2026-11-07-twopass-reader
for ARM in n-twopass n-twopass-sep; do
  RUN=$ARM-s42; OUT=$ROOT/$ARM/0.6b/s42/cosine
  TRAIN=$(VLM_ARM=$RUN uv run --no-sync python devtools/campaign.py submit $ARM --size 0.6b --seed 42 --no-eval --sbatch=--parsable)
  SELF_DISTILL_PATH=two_pass devtools/eval_tier_a.sh $OUT/checkpoint-22667 $ROOT/eval/$RUN-twopass \
    --name 2026-11-07-twopass-reader-$RUN-twopass --after $TRAIN
  for STEP in 1000 2500 5000 10000; do
    SELF_DISTILL_PATH=two_pass devtools/eval_tier_a.sh $OUT/checkpoint-$STEP $ROOT/eval/$RUN-twopass-$STEP --milestone --after $TRAIN
  done
  # The single pass of a two-pass model, a diagnostic: COCO-1000 only.
  CHECKPOINT=$OUT/checkpoint-22667 EVAL_DIR=$VLM_COCO1000 OUTPUT=$ROOT/eval/$RUN-single/coco1000.json \
    devtools/submit.sh eval --dependency=afterok:$TRAIN devtools/paper_heldout_eval.slurm
done
# Guards on each formal run, SMA-60's post-warmup rule: non-finite values and the step-1 anchors stop the arm from
#   step 1; the maximum grad_norm over steps 681-880 against 10 times its median over 700-880, checked at step 880.
```

### Comparators at the approved commit (no training; may run while the arms train)

```bash
CK=<the runner's returned-checkpoint root>
OWN=$CK/2026-10-31-selfdistill-own-teacher/n-selfdistill-own-s42/checkpoint-22667
NDIST=$CK/2026-10-24-route-selfdistill/n-dist-s42/checkpoint-22667
XDIST=$CK/2026-10-24-route-selfdistill/x-dist-s42/checkpoint-22667
RSEP=$CK/2026-11-03-reader-variants/n-reader-sep-s42/checkpoint-22667
# S-own's two-pass tier A on merlin: the objective comparator and the two-pass anchor.
SELF_DISTILL_PATH=two_pass devtools/eval_tier_a.sh $OWN $ROOT/eval/n-selfdistill-own-s42-twopass \
  --name 2026-11-07-twopass-reader-n-selfdistill-own-s42-twopass
# The single-pass comparators' scores at this commit: per-item likelihood files for the paired comparisons, and
#   COCO-1000 content-token rows; their committed merlin CAPEval judge passes are reused.
for ARM in n-dist-s42:$NDIST x-dist-s42:$XDIST n-reader-sep-s42:$RSEP; do
  devtools/submit.sh eval devtools/eval_tier_a.slurm ${ARM#*:} $ROOT/eval/${ARM%%:*} scores
done
cp -r experiments/2026-10-24-route-selfdistill/results/n-dist-s42/judge $ROOT/eval/n-dist-s42/
cp -r experiments/2026-10-24-route-selfdistill/results/x-dist-s42/judge $ROOT/eval/x-dist-s42/
cp -r experiments/2026-11-03-reader-variants/results/n-reader-sep-s42/judge $ROOT/eval/n-reader-sep-s42/
```

The rescored COCO-1000 caption-token rows must equal the committed files (`results/<arm>/coco1000.json.gz` of SMA-58 and SMA-60) to 1e-4 nats per image, and the other scoring headlines must land within 0.001 of the committed `tier_a.json`; a miss is reported, and the within-run contrasts stand.

### After the final checkpoints (one GPU job, then CPU)

```bash
# Inference cost per image: every arm-path in one job on one H100.
P=$ROOT/n-twopass/0.6b/s42/cosine/checkpoint-22667; PR=$ROOT/n-twopass-sep/0.6b/s42/cosine/checkpoint-22667
devtools/submit.sh eval --wrap "cd $REPO && python -u devtools/inference_cost.py --images 100 \
  --output $ROOT/cost/inference-cost.json --arm x-dist=$XDIST --arm s-own-two-pass=$OWN@two_pass \
  --arm p-two-pass=$P@two_pass --arm p+r-two-pass=$PR@two_pass --arm r-sep=$RSEP"
# Every paired comparison of the Design and the pre-registered readout (CPU), then collect.
experiments/2026-11-07-twopass-reader/compare.sh $ROOT/eval $ROOT/comparisons
for ARM in n-twopass-s42-twopass n-twopass-sep-s42-twopass n-selfdistill-own-s42-twopass \
           n-dist-s42 x-dist-s42 n-reader-sep-s42; do
  uv run --no-sync python devtools/experiments.py collect 2026-11-07-twopass-reader $ARM $ROOT/eval/$ARM
done
for PART in comparisons cost; do
  uv run --no-sync python devtools/experiments.py collect 2026-11-07-twopass-reader $PART $ROOT/$PART
done
```

[compare.sh](compare.sh) runs `eval_stats.py compare` for each contrast and [readout.py](readout.py) applies the decision rule below to them.

## Expected outputs

- Two training runs under `$ROOT/<arm>/0.6b/s42/cosine/`, checkpoints at 1k, 2.5k, 5k, 10k and 22,667 steps, all returned to Azure without optimizer state.
- Two-pass tier A per arm under `$ROOT/eval/<arm>-s42-twopass/` (COCO-1000 with caption-token and content-token NLL and their gaps, ReCap-256, CAPEval captions and three judge passes, POPE, SugarCrepe and ImageNet-100 by caption likelihood, `tier_a.json`), the milestones' two-pass COCO-1000 and ReCap-256, and each arm's single-pass COCO-1000.
- S-own's two-pass tier A and the three single-pass comparators' rescored scores (COCO-1000, ReCap-256, likelihood suite) at the approved commit; the paired comparisons and `readout.md`; the inference-cost report; all collected into `results/`.
- Trainer logs with `loss`, `caption_two_pass_ce`, `grad_norm`, `step_time_s` and `peak_memory_allocated_gib`.

## Evaluation plan

### Readouts

Fixed before launch.

| Readout                                                                                                            | How                                                                 |
| ------------------------------------------------------------------------------------------------------------------ | ------------------------------------------------------------------- |
| **Primary:** CAPEval C and P, SugarCrepe, POPE and ImageNet-100 on the two-pass path, P+R − P and P+R − X-dist     | `eval_stats.py compare` per pair, verdicts by the rule below        |
| COCO-1000 caption-token and content-token NLL and the shuffled gap, ReCap-256 NLL and its shuffled gap, same pairs | the same comparisons                                                |
| P − X-dist and P − S-own two-pass on every benchmark and NLL                                                       | the same comparisons                                                |
| P+R − R-SEP and P − N-dist (the second pass's effect per reader)                                                   | the same comparisons, reported without a verdict                    |
| Per image: parameters used, prefill FLOPs, median prefill, decode-step and scoring time, against X-dist            | `inference_cost.py`, every arm-path in one job                      |
| Learning curves: two-pass COCO-1000 and ReCap-256 at 1k, 2.5k, 5k, 10k (diagnostic, no checkpoint selection)       | tier-A milestone subset                                             |
| The single pass of a two-pass model (diagnostic): single-path COCO-1000 of P and P+R against S-own's single pass   | `paper_heldout_score.py`                                            |
| Step time, peak memory, training GPU-h                                                                             | trainer log                                                         |
| Captions at the 2,048-token cap and looping captions                                                               | `capeval-caption-stats.json`, against S-own's two-pass and X-dist's |

The benchmarks and intervals are SMA-64's: COCO-1000 caption-token and content-token NLL and the shuffled gap (paired image bootstrap, 10,000 draws, seed 20261014, identical 1,000 keys); ReCap-256 NLL and shuffled gap (paired image bootstrap); CAPEval C and P (two-level paired bootstrap over images and three judge passes); POPE AUROC, gray-referenced, image-only and text-referenced (paired image-cluster bootstrap, 2,000 draws); SugarCrepe pooled accuracy over 7,511 pairs (mean over subsets beside it); ImageNet-100 zero-shot top-1 over 1,000 images.

### Decision rule

Fixed before launch, SMA-64's rule (`experiments/2026-11-06-twopass-benchmarks/readout.py`).
For each benchmark and contrast, the paired difference d with its 95% CI, signed so that positive favours the first-named arm, is:

- **better** or **worse**: the CI excludes zero and |d| is at least the margin;
- **matches**: neither, and the CI's unfavourable end stays within the margin;
- **unresolved**: neither, and the CI reaches past the margin on the unfavourable side (reported as such, never as a match).

| Benchmark                                 | Margin     | Why                                                                                                            |
| ----------------------------------------- | ---------- | -------------------------------------------------------------------------------------------------------------- |
| COCO-1000 caption-token NLL, shuffled gap | 0.012 nats | twice the E1.1 0.6B within-arm seed spread of the primary metric (0.0059, owner-confirmed in SMA-23)           |
| COCO-1000 content-token NLL               | 0.012 nats | no seed spread is measured for it yet; the caption-token yardstick, the closest one                            |
| ReCap-256 NLL, shuffled gap               | 0.003 nats | twice E1.1's largest N-dist or X-dist seed spread of ReCap-256 NLL (0.0014)                                    |
| CAPEval C, P                              | 2.0 pp     | E1.1's seed spread reached 1.0 pp (C), and the same seed rerun in SMA-58 moved N-dist and X-dist by 1.5-2.3 pp |
| POPE AUROC (each reference)               | 0.01       | about the half-width of one arm's 95% CI                                                                       |
| SugarCrepe pooled accuracy                | 0.01       | about the half-width of one arm's 95% CI over 7,511 pairs                                                      |
| ImageNet-100 zero-shot top-1              | 0.02       | about the half-width of one arm's 95% CI over 1,000 images                                                     |

The **benchmark set** B is CAPEval C, CAPEval P, SugarCrepe pooled accuracy, POPE AUROC image-only (the co-primary that needs no reference image) and ImageNet-100 top-1; the NLLs and the other POPE references are secondary and reported beside them.

| Outcome                                                                               | What it means and what follows                                                                                                                                                                        |
| ------------------------------------------------------------------------------------- | ----------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| P+R − P is better on at least one benchmark of B and worse on none                    | the reader is a second-pass lever; it is carried into the two-pass line, with its parameter and per-token cost stated                                                                                 |
| P+R − X-dist matches or is better on every benchmark of B                             | the native two-pass model with the reader is a tower-quality VLM at X-dist's image compute (7.4% more parameters, about 14% more decode FLOPs); next, its 1.7B repeat and the paper's cost comparison |
| The reader counts but P+R trails X-dist on some benchmark of B                        | the paper reports which benchmarks the reader closes and which remain; the next experiment targets the remaining one                                                                                  |
| P+R − P is better on none of B (matches or unresolved throughout)                     | R-SEP's gain was tied to removing the single pass's mixed read, as R-CE's null result suggested; the second pass's plain read already serves, and the two-pass line goes on without the reader        |
| P+R − P is worse on any benchmark of B                                                | drop the reader                                                                                                                                                                                       |
| P − S-own two-pass is better on COCO caption-token NLL and worse on no benchmark of B | the single-pass terms cost the two-pass path; two-pass models train on the two-pass CE alone                                                                                                          |
| P − S-own two-pass is worse on COCO caption-token NLL or on any benchmark of B        | the single-pass terms helped the two-pass path (an anchor for the LM while the second pass adapts); the follow-up is the reader with S-own's objective, which this experiment does not run            |

P − X-dist is reported per benchmark with its verdict; it says how much of SMA-64's two-pass deficit was the objective, at equal parameters and compute.

## Results

### Owner-accepted final-checkpoint readout; technical closeout pending

The owner [accepted the registered conclusions on 2026-11-11](https://github.com/leo1oel/small-vlm/pull/101#issuecomment-6786941638): drop the second-pass reader, prefer two-pass CE alone, and retain the ImageNet-100 deficit against X-dist. This scientific acceptance is separate from the remaining prescribed diagnostics and artifact delivery. The final-checkpoint comparison is technically complete: seven contrasts and fourteen metrics, with [full paired 95% intervals and registered verdicts](results/comparisons/readout.md). CAPEval uses the owner-approved saved pass 1 for all six paths; the original three-pass archives remain unchanged and no new judge calls were made. Seed 42 is the only training seed. The intervals describe evaluated items, not variation across training seeds or judge reruns. CAPEval values are percentage points; accuracy and AUROC are fractions. ImageNet uses the approved SMA-65 period-inclusive scorer.

| Path           | COCO caption NLL | COCO content NLL | ReCap NLL | CAPEval C | CAPEval P | POPE image AUROC | SugarCrepe pooled | ImageNet top-1 |
| -------------- | ---------------: | ---------------: | --------: | --------: | --------: | ---------------: | ----------------: | -------------: |
| P two-pass     |           4.5731 |           4.3527 |    1.3638 |   44.4103 |   48.9317 |           0.6627 |            0.7972 |         0.1850 |
| P+R two-pass   |           5.0548 |           4.8892 |    1.3558 |   47.0631 |   45.8043 |           0.6569 |            0.7639 |         0.1830 |
| S-own two-pass |           4.6587 |           4.4223 |    1.3768 |   45.3525 |   42.5519 |           0.6703 |            0.7898 |         0.1760 |
| N-dist         |           4.8627 |           4.6743 |    1.3944 |   41.1694 |   40.2694 |           0.6644 |            0.7568 |         0.1700 |
| X-dist         |           4.5656 |           4.3339 |    1.3642 |   45.2188 |   47.1996 |           0.6652 |            0.7920 |         0.2110 |
| R-SEP          |           4.8105 |           4.5941 |    1.3727 |   42.8466 |   44.6663 |           0.6773 |            0.7786 |         0.2370 |

- **Reader decision:** P+R minus P is worse on CAPEval P, -3.13 pp [-5.78, -0.39], and SugarCrepe, -3.33 pp [-4.07, -2.56], despite better CAPEval C, +2.65 pp [0.21, 5.13]. The registered rule recommends dropping this second-pass reader. COCO caption NLL also rises by 0.4817 [0.4481, 0.5153] nats.
- **Objective decision:** P minus S-own two-pass improves COCO caption NLL by -0.0856 [-0.0993, -0.0718] nats and CAPEval P by +6.38 pp [3.50, 9.23], with no registered worse verdict in benchmark set B. The registered outcome is that the single-pass loss terms cost the two-pass path; unresolved entries are not claimed as matches.
- **Tower comparison:** P remains worse than X-dist on ImageNet-100, -2.60 pp [-4.20, -1.00]; its COCO caption-NLL contrast is unresolved, +0.0075 [-0.0033, 0.0181] nats. P+R is also worse than X-dist on SugarCrepe and ImageNet. Tower-quality across B is not established.
- **Cost:** P+R/P measured median ratios are 1.192 for prefill, 1.572 for decode steps and 1.206 for scoring; see [the five-path report](results/inference-cost.json).

The owner has accepted these registered conclusions. All eight prescribed milestone evaluations and the final checkpoints are included in the learning curves below. The two single-pass diagnostics and W&B synchronization continue under the existing plan. This is not final closeout or authorization for follow-on experiments. Existing comparator anchor qualifications and accepted post-hoc audits remain in force.

### Original comparator archives

The following original S-own three-pass archive is preserved. The saved-pass-1 primary readout above supersedes its aggregate for the new-arm comparison.

| Comparator      |         CAPEval C (95% CI) |         CAPEval P (95% CI) | Images x judge passes | Failed images |
| --------------- | -------------------------: | -------------------------: | --------------------: | ------------: |
| S-own, two-pass | 44.9449 [42.4009, 47.4549] | 42.6953 [39.8708, 45.6739] |               300 x 3 |             0 |

The intervals use the prescribed two-level image/pass bootstrap (10,000 draws, seed 20261014); they do not include training-seed variation. Against SMA-64's Tillicum S-own two-pass row, C is +0.525671 pp and P is +0.636162 pp: both are inside the original 2.0 pp anchor tolerance. COCO per-image caption-token NLL matches the retained Merlin row exactly (tolerance 1e-4). Previously reported scoring-headline misses remain recorded, and the spec's within-Merlin contrasts stand.

[Complete comparator results and per-item files](results/n-selfdistill-own-s42-twopass/tier_a.json) · [original-file SHA manifest](results/n-selfdistill-own-s42-twopass/collected.json) · [completion and independent CPU revalidation](setup/evidence/sown-complete-20261108/completed-comparator-validation.json).

### Training completion and diagnostics

Both seed-42 formal arms completed all 22,667 optimizer steps on four H100s and passed their step-1 anchors, finite-metric checks and prescribed post-warmup gradient guard. The complete exported curves contain 22,667 ordered rows per arm and agree with their final trainer states.

| Arm | Final reported Trainer loss | Final pooled two-pass CE | Peak CUDA allocation (GiB) | Reported training runtime (h) | Training GPU-h (4 x runtime) |
| --- | --------------------------: | -----------------------: | -------------------------: | ----------------------------: | ---------------------------: |
| P   |                 1.335305691 |              1.335251927 |                    40.8484 |                        4.9932 |                      19.9729 |
| P+R |                 1.325998545 |              1.325944543 |                    45.9611 |                        6.2554 |                      25.0217 |

The Trainer loss and pooled `caption_two_pass_ce` use different aggregation rules and are reported separately. Runtime and its GPU-hour calculation describe the trainer counters; they exclude platform queueing and preparation. These training losses do not establish a held-out improvement or a scientific verdict.

The guard evaluated max gradient norm over steps 681-880 against ten times the median over steps 700-880. P reached 3.690605 against a threshold of 24.210665; P+R reached 13.031313 against 24.240248. Both passed. Warmup steps 1-680 remain exempt, as approved.

![Reported training loss at every optimizer step, with a labelled trailing 100-step mean](figures/training-loss.png)

![Original post-warmup gradient guard, including its unchanged window and thresholds](figures/post-warmup-gradient-check.png)

![Reported cumulative training runtime and cumulative peak CUDA allocation](figures/training-resources.png)

[Full-precision source identities and guard values](setup/evidence/training-diagnostics-20261109/preparation.json), [plotting source](setup/evidence/training-diagnostics-20261109/render-source.py) and [rendering environment](setup/evidence/training-diagnostics-20261109/plot-requirements.txt) make the figures traceable to the accepted public records. The original metrics and checkpoints remain retained. W&B synchronization is still pending; no unverified run link is presented. Final held-out scores, paired comparisons, inference cost and checkpoint learning curves are complete; the single-pass diagnostics remain pending.

### Held-out learning curves

The prescribed two-pass measurements at steps 1,000, 2,500, 5,000, 10,000 and 22,667 are complete for both arms. Shading shows the existing per-image 95% intervals from each accepted evaluation. These fixed-checkpoint curves are diagnostic; no checkpoint is selected or retrained from them. COCO caption-token and content-token NLL remain higher for P+R than P at all five checkpoints, while ReCap NLL declines for both arms.

![Held-out two-pass learning curves for P and P+R at all prescribed checkpoints](figures/heldout-learning-curves.png)

[Full-precision values and source identities](results/learning-curves.json) · [Validated plot inputs and rendering source](setup/evidence/heldout-learning-curves-20261111/collection.json).

### Single-pass comparator records

The three single-pass comparators below retain the labelled post-hoc CPU audits described in the Log. Their original GPU scoring outputs and reused three-pass judges are now collected here; no inference or judging was repeated. The original wrapper failures remain recorded. These are archived comparator measurements; the saved-pass-1 primary comparison is reported above.

| Comparator                                    | COCO caption NLL | COCO content NLL | ReCap NLL | CAPEval C | CAPEval P | POPE image-only AUROC | SugarCrepe pooled | ImageNet-100 top-1 |
| --------------------------------------------- | ---------------: | ---------------: | --------: | --------: | --------: | --------------------: | ----------------: | -----------------: |
| [N-dist](results/n-dist-s42/tier_a.json)      |         4.862737 |         4.674315 |  1.394423 | 41.093663 | 40.560885 |              0.664441 |          0.756757 |           0.170000 |
| [X-dist](results/x-dist-s42/tier_a.json)      |         4.565601 |         4.333904 |  1.364243 | 44.893641 | 47.473532 |              0.665171 |          0.792038 |           0.211000 |
| [R-SEP](results/n-reader-sep-s42/tier_a.json) |         4.810542 |         4.594065 |  1.372682 | 43.133979 | 44.298981 |              0.677336 |          0.778591 |           0.237000 |

CAPEval is in percentage points; the other accuracies and AUROC are fractions. ImageNet here is the approved SMA-65 scorer's period-inclusive form. Each linked result includes its confidence intervals and full-precision per-item files, with original SHA values in `collected.json`. Caption-token COCO anchors match exactly. The already reported benchmark-anchor misses remain in the [unchanged audits](setup/evidence/comparator-files-20261109/audit-summary.json); the spec keeps the rescored within-Merlin contrasts.

### Prescribed single-pass diagnostics complete

All eight milestone evaluations and both single-pass diagnostic evaluations are complete. On the identical 1,000 COCO images, single-pass caption-token NLL is **10.679439** for P and **11.995008** for P+R, versus **4.808872** for the accepted SMA-59 S-own single-pass reference. The corresponding primary trained two-pass values are **4.573053** and **5.054761**. These diagnostics measure a path P and P+R were not trained to use and do not replace the owner-accepted two-pass results.

[Full diagnostic table and provenance](results/single-diagnostics/README.md) retain the MATH backend, checkpoint identities, exact paired keys/targets and original UNPROVEN overlap label. The old S-own scorer did not save content-token NLL; that field is explicitly unavailable. No inference was repeated for the reference. Both diagnostic result files and the reference are in the verified Azure archive indexed below.

## Log

- 2026-11-07: proposed by firstmate (svlm-twopass-rsep) as SMA-65, replacing the withdrawn SMA-63 (<https://github.com/leo1oel/small-vlm/pull/97>) after the captain approved a two-pass design with the R-SEP reader in the second pass ("好的, 继续").
    The owner wants the result to show on benchmarks, not only COCO NLL; one seed per arm, runner `seed`.
    No GPU job beyond the smoke runs before the issue is Approved.

- 2026-11-07: verification fixes before the PR.
    A test's hand-computed reader reference ran after `plain_reader_pass` had restored the single pass's masks and norms, and now runs inside it; the reload test now passes `attn_implementation=sdpa_xmodal`, which `_attn_implementation` never serializes and the evaluation loader passes; the load-time message for teacher options keeps its old wording, which an existing test matches.
    The first step-time benchmark (6 samples) ran out of the slice's memory on S-own; the reported one uses 3 samples.

- 2026-11-07 (runner seed): accepted [firstmate approval](https://github.com/leo1oel/small-vlm/pull/101#issuecomment-6709766084) at scientific commit `16c9545e2cf2d8aaddb06c108df1efe47bf97608`. Both fresh smokes were submitted once at 17:34 UTC, seed 42 and four H100 per arm, after 13 synthetic CPU guard tests and both smoke/full Hydra compositions passed. `n-twopass`: native `e5a10c2d4032eecb`, trial `304336926`; `n-twopass-sep`: native `493346e7e993cb1d`, trial `304336927`. Initial native state was queued; no worker start or optimizer step was claimed. [Frozen adapter, manifests and evidence](setup/merlin-a01/README.md) bind the approved code, unchanged runtime, inputs and source hashes. Before submission, the snapshot's omitted empty `.git/refs` metadata directory was restored after every transferred file was reverified; the launch checkout is exact and clean. No scientific file or setting changed. The public metrics hook already in the approved commit runs with `TQDM_DISABLE=1`; the formal gradient guard checks max(681–880) against 10×median(700–880) at step 880. Both complete smoke gates, including separate CPU judge passes, must pass before either formal arm. The original verified shared corpus is read in place; no GPU copies it.

- 2026-11-07 (runner seed): both a01 smokes terminated at step 1, before checkpoint 4 or evaluation, on the outer adapter's `two-pass-objective` check (native `e5a10c2d4032eecb` and `493346e7e993cb1d`; terminal at 18:04:06 and 18:04:07 UTC). Both reported `loss=12.35725212097168`, `caption_two_pass_ce=12.357720375061035`, and no single-pass CE or KL component. Their relative difference is `3.789162362829043e-05`, within the approved `1e-4` step-1 anchor. The extra outer `1e-6` equality check was invalid: the approved trainer averages independently normalized microbatch losses while pooling token counts for the CE diagnostic (`src/vlm/train/vlm_trainer.py`, lines 791–795); the approved model returns only the two-pass CE. [Terminal evidence and source-bound diagnosis](setup/evidence/a01-observation-failure/diagnosis.json). Original attempts are preserved and removed from native polling; no native allocation-release claim is made.

- 2026-11-07 (runner seed): under the owner's explicit authorization to fix observation-only runner problems, [a02](setup/merlin-a02/README.md) removes that cross-aggregation equality check, retaining the exact approved objective flags/source, both `1e-4` anchors, finite checks, four steps, world 4, default throughput, fp32/bf16, peak memory below 80 GiB and the post-warmup formal guard. Public numeric rows are now recorded before guard evaluation. Sixteen CPU guard fixtures passed. A second prelaunch observer correction matches the approved `LIMIT=20` SugarCrepe selector's native 14 rows (two in each of seven subsets), proven by the source AST fixture; the selector and limit are unchanged. Both fresh smokes were submitted once at 18:14:53 UTC in new control and output directories: `n-twopass` native `08a93c2483279571`; `n-twopass-sep` native `6bce826764881a43`. Initial native state was queued. This is a complete four-step retry because the originals stopped at step 1; it is not a passed smoke or formal run. Both complete GPU evaluations and CPU judge passes remain required before formal training. The scientific commit remains `16c9545e2cf2d8aaddb06c108df1efe47bf97608`.

- 2026-11-07 (runner seed): the four prescribed retained-checkpoint comparator evaluations were submitted once at 18:15:23–24 UTC, one H100 each: `n-dist-s42` native `2aecfb6aedae763e`; `x-dist-s42` native `6d68103ddbed4555`; `n-reader-sep-s42` native `fcca6c0f224d301a`; `n-selfdistill-own-s42-twopass` native `55632b888406b5d7`. [Comparator package and submission evidence](setup/merlin-a02-comparator/README.md). These are evaluations only, with existing checkpoints at the approved commit, per-item likelihood and content-token COCO NLL. The three single-pass comparators reuse their committed judge passes; S-own's two-pass path requires three new CPU judge passes after caption generation. The outer unlimited-limit validator was corrected to the approved scorer's native `limit=0` before launch; no evaluation setting changed. The earlier a01 comparator package was never submitted and is superseded. The prepared CPU smoke-judge package is [CPU smoke-judge package](setup/merlin-a01-judge/README.md); no judge job has yet been submitted.

- 2026-11-07 (runner seed): prepared and SHA-readback-verified the remaining operational packages before their dependencies complete: [joint smoke release gate](setup/merlin-gates-a02/), [three-pass final CPU judge](setup/merlin-a03-final-judge/README.md), [prescribed final/milestone/single-path evaluations](setup/merlin-a03-eval/README.md), [one-job five-path inference cost](setup/merlin-a03-cost/README.md), [five-checkpoint CPU return](setup/merlin-a03-return/README.md), and [seven paired contrasts and readout](setup/merlin-a03-compare/README.md). These deployments submitted no jobs. The return and comparison adapters passed seven and four CPU fixtures respectively, including strict cache/SHA reuse, missing-checkpoint and wrong-destination rejection, incomplete content-token metrics and mismatched paired keys. Formal configuration preparation now reads the existing a02 smoke manifests; the stale a01 filename was caught before executing the preparer. No scientific source or setting changed. Status remains approved/preparing until an actual formal job is submitted; current jobs are two smokes and four comparator evaluations.

### 2026-11-07 19:05 UTC — four-step training passed; smoke scoring failed

- P `08a93c2483279571` / trial 304337588 and P+R `6bce826764881a43` / trial 304337587 are terminal by worker completion at 19:00:57Z and 19:03:00Z. They are removed from native polling and from active `jobs:`; all outputs and checkpoint-4s remain preserved. No allocation-release claim is made.

- Both completed four finite training steps at world size 4, with the approved objective, fp32 master weights, bf16 compute and default throughput. P step 1 loss 12.35725212097168, two-pass CE 12.357720375061035; P+R equals both exactly. P's relative anchor difference 3.789e-5 passes 1e-4. Peak memory 39.4521 / 44.2563 GiB. Both local checkpoint copies passed full SHA verification (3,112,164,085 / 3,347,048,539 bytes).

- The subsequent unchanged two-pass `scores` child exited 1 on both arms (wrapper 2), without publishing a COCO result. Public receipts expose only the outer child-exit rule; the underlying exception is unknown. No private log was read. This does not establish a model, CUDA, data or storage cause.

- Formal runs remain 0/2. The spec's smoke-failure hold applies until firstmate answers. Proposed recovery scope is evaluation-only diagnosis at these exact retained checkpoint-4s, unchanged head/settings/items/tolerances, adding public exception class/frame locations at production; no training replay or scientific patch. No recovery or judge job was submitted. The four already submitted comparator evaluations continue independently.

- [Public training, checkpoint and failure evidence](setup/evidence/a02-smoke-score-failure/README.md); [structured summary](setup/evidence/a02-smoke-score-failure/summary.json). Scientific commit remains `16c9545e2cf2d8aaddb06c108df1efe47bf97608`.

- 2026-11-08: continued the owner-authorized diagnosis and evaluation-only recovery. The Run-section instruction to launch no formal run until firstmate answers holds formal training, not observation-only validation or recovery of missing prescribed evaluations. The old a02 smoke completions remain failed and immutable; their four-step training/step-1 anchors passed and checkpoint-4 is retained. Fresh one-H100 score-only jobs `51d13410f3d15eca` (P) and `e29bb90b66d454aa` (P+R) use those checkpoints, the exact approved `16c9545e2cf2d8aaddb06c108df1efe47bf97608`, seed 42, the original LIMIT=20 two-pass MATH scoring and greedy-caption settings. No optimizer steps are replayed. [Package](setup/merlin-a03-smoke-eval/README.md), [receipts](setup/evidence/evaluation-recovery-20261108/smoke-eval-a03-submissions.json). An observation wrapper records only unhandled exception classes and basename/line/function frames at production; four synthetic tests passed. Private logs remain unread. A scoring failure is not automatically retried. Formal release still requires all prescribed gates and firstmate's answer.

- 2026-11-08: all four prescribed comparator GPU scoring jobs terminated. N-dist `2aecfb6aedae763e`, X-dist `6d68103ddbed4555`, and R-SEP `fcca6c0f224d301a` completed their scoring children but failed the wrapper validator: the single-pass ReCap header omits `self_distill_path`. Its documented default is single; the validator also incorrectly treated `load_judge_passes` as a per-image mapping instead of its `images`/`counts` arrays. A labelled post-hoc CPU audit fixes only these schema reads, preserves the original failed receipts, verifies every full-SHA transferred public output, recomputes caption/content-token NLL and checks all per-item counts and the original tolerances. All three audits passed; nine exact-predicate CPU fixtures reject wrong paths and judge dimensions. [Audits and anchor differences](setup/evidence/evaluation-recovery-20261108/comparator-cpu-audit/audit-summary.json), [remote audit readback](setup/evidence/evaluation-recovery-20261108/comparator-audit-a04-deployment.json). No comparator inference was rerun.

- 2026-11-08: S-own two-pass comparator `55632b888406b5d7` completed its GPU evaluations and generated 300 greedy captions; its three-pass CPU judge `7199fd3d6a9d1db8` was submitted once and was worker-confirmed in the judge phase at 06:04 UTC. [Submission](setup/evidence/evaluation-recovery-20261108/s-own-final-judge-submission.json). All four comparator COCO per-image caption anchors have maximum absolute difference 0 against the retained rows (tolerance 1e-4); some other benchmark headlines exceed the original 0.001 tolerance. These misses are retained and reported, not rounded away; the spec's within-Merlin comparison policy stands. Original comparator worker terminations and full anchor values are in [public evidence](setup/evidence/evaluation-recovery-20261108/comparator-outcomes/summary.json).

- 2026-11-08: S-own three-pass CPU judge `7199fd3d6a9d1db8` completed at 06:22:32 UTC, exit 0; the summary child also exited 0. Each pass covers the same 300 caption/image keys and 14,965 judgment items, with zero failed images. The final CAPEval C/P means and two-level intervals were independently recomputed using the approved `eval_stats.py` and match the worker summary. Both original CAPEval anchors passed. All 29 public score/judge/terminal files transferred with complete SHA and byte verification; the repository-collected compressed files were reopened and matched to their original identities. [Evidence](setup/evidence/sown-complete-20261108/collection.json). The original GPU and CPU receipts are unchanged; no judge or inference was rerun, and this terminal job is excluded from native polling. Two new-arm smoke evaluation jobs and formal-release requirements are unchanged.

### 2026-11-08: diagnose omitted processor sidecar; missing-only evaluation recovery

The two a03 evaluation-only jobs failed during `tier-a-scores`: P `51d13410f3d15eca` at 09:13:35 UTC and P+R `e29bb90b66d454aa` at 09:21:51 UTC. Public exception records show `RuntimeError` wrapping `ValueError` in `AutoImageProcessor.from_pretrained`, through the approved `VLMProcessor.from_pretrained` loader. The native jobs are terminal and no longer queried. [Full terminal and public exception evidence](setup/evidence/processor-sidecar-recovery-20261108/a03-terminal/summary.json).

The runner's a02/a03 checkpoint-copy manifest listed nine files but omitted the original `preprocessor_config.json`. Both untouched checkpoint-4 source directories have this 341-byte file, SHA256 `a9d15f5faaa5a2c281d85131a3fa91b2ddfb92b1d11e70421af71fb1aa9b0289`; its parameters exactly match the embedded `RawImageProcessor` config. At approved `16c9545e`, the loader explicitly uses that standalone sidecar to instantiate the repo-local class. This is a runner packaging defect, not a changed model or a missing source checkpoint. [Source identities and diagnosis](setup/evidence/processor-sidecar-recovery-20261108/processor-diagnosis/diagnosis.json).

A fresh a04 package adds only this original file to each manifest. It verifies the exact ten-file set, sidecar bytes/SHA and parameter equality before submission and after worker-local staging. Eight CPU fixtures passed (original file accepted; omitted, corrupt and duplicate inputs rejected), both remote config preflights passed, and deployed sources were read back with full SHA verification. Old caches, failed receipts and all original checkpoint files remain untouched. No private logs were read, no configuration was synthesized, and no optimizer step or successful evaluation was replayed.

| Arm             | Fresh missing-evaluation job | Submitted (UTC)                  |
| --------------- | ---------------------------- | -------------------------------- |
| `n-twopass`     | `45479766c99c2644`           | 2026-11-08T09:31:17.970133+00:00 |
| `n-twopass-sep` | `b5a44767e61f1d3e`           | 2026-11-08T09:31:29.013519+00:00 |

[One-shot submissions](setup/evidence/processor-sidecar-recovery-20261108/smoke-eval-a04-submissions.json), [deployment/preflight](setup/evidence/processor-sidecar-recovery-20261108/smoke-eval-a04-deployment.json), and [frozen package](setup/merlin-a04-smoke-eval/README.md). Each job uses one H100 only for the still-missing two-pass scores and 20 greedy captions at the original MATH path, LIMIT=20, seed, input set and tolerances. The prescribed CPU smoke judge follows a passed evaluation. The approved source remains `16c9545e2cf2d8aaddb06c108df1efe47bf97608`; PR103's later metric change is not adopted. Formal training remains **0/2**, pending all remaining smoke/judge gates and firstmate's answer under the original smoke-failure rule.

### 2026-11-08 12:36 UTC: P smoke evaluation passed; prescribed CPU judge submitted

The retained P checkpoint-4 passed the missing two-pass scoring and greedy-caption job `45479766c99c2644` at 12:27:30 UTC, with both children exiting zero. The exact original processor sidecars and embedded parameters match. COCO/ReCap each contain 20 unique items, POPE 360 rows from 20 images, SugarCrepe its prescribed 14 rows across seven subsets, and ImageNet-100 20 rows. All 20 captions use the approved two-pass path and greedy `max_new_tokens=2048`. These are smoke functionality checks, not trained-model quality results.

All twelve public output files were collected with byte/SHA verification and the approved CPU validator was rerun locally. Its caption/content-token aggregation checks, path/backend checks and item counts pass; COCO smoke caption NLL is 15.085560958960961. [Outputs and independent validation](setup/evidence/p-smoke-evaluation-20261108/evaluation/collection.json) and [worker completion](setup/evidence/p-smoke-evaluation-20261108/completion.json).

The prescribed CPU smoke judge was submitted once at 12:35:52 UTC: `88f619aa0c153ef5`, trial `304354657`, zero GPUs/four CPUs, `LIMIT=20`, `PASSES=1`. The new config binds the successful evaluation, original four-step training proof, original processor proof and all output SHAs. [Native submission](setup/evidence/p-smoke-evaluation-20261108/judge-submission.json). This judge is not a formal training run. P+R's original a04 evaluation has started; neither GPU evaluation is replayed. P's terminal GPU job is removed from native polling, with no allocation-release claim.

Scientific commit `16c9545e2cf2d8aaddb06c108df1efe47bf97608`, arms, seed, settings and tolerances are unchanged. The earlier smoke-failure rule still requires firstmate's answer and both complete smoke/judge gates before formal training. No formal job was submitted.

### 2026-11-08 12:49 UTC: P complete smoke verified

P's CPU smoke judge `88f619aa0c153ef5` completed at 12:41:10 UTC with exit 0: one pass over 20 images and 983 checklist items, with zero failed images. Independent aggregation from the saved verdicts reproduces the finite smoke C/P scores. These four-step checkpoint outputs test the harness; they are not trained-model quality results.

The [complete arm audit](setup/evidence/p-full-smoke-20261108/audit.json) binds the retained four-step training (`08a93c2483279571`), a04 scores/captions (`45479766c99c2644`), and this judge. All four losses/gradients are finite, peak allocated memory is 39.4521 GiB, the teacher parameter and FlexAttention checks pass, and the step-1 loss/CE anchors pass at the original relative tolerance of 1e-4 (loss relative error 3.78916e-5; two-pass CE error 0). It independently rechecks all evaluation counts, paths, decoding, and caption/content-token NLL aggregation. [Full public evidence and byte/SHA collection](setup/evidence/p-full-smoke-20261108/collection.json).

The original failed scoring receipts remain preserved; training was not replayed. P's completed GPU evaluation and CPU judge are removed from native polling. P+R's already-submitted a04 evaluation continues. Formal runs remain **0/2** until the other complete smoke gate and firstmate's answer under the original failure rule; this audit does not release training or change the approved scientific commit.

### 2026-11-08 13:12 UTC: P+R smoke evaluation passed; final CPU judge submitted

P+R's retained checkpoint-4 completed the a04 scoring/caption job `b5a44767e61f1d3e` at 13:06:41 UTC, with both children exiting zero. The original processor sidecar check and the worker's prescribed 20-item two-pass evaluation checks pass. This terminal GPU job is removed from polling, with no allocation-release claim. [Completion and validation](setup/evidence/pr-smoke-evaluation-20261108/completion.json).

The prescribed one-pass, 20-image CPU judge was submitted once at 13:11:39 UTC: `2f34c567ea3eb30f`, trial `304355231`, zero GPUs/four CPUs. The new config binds the completed GPU evaluation, original retained four-step training and all required source identities. [Submission and source-bound config](setup/evidence/pr-smoke-evaluation-20261108/judge-submission.json). Initial native state was queued; no completed judge or formal training is claimed.

P's complete smoke remains accepted. P+R's independent complete-smoke audit follows this judge. Scientific commit `16c9545e2cf2d8aaddb06c108df1efe47bf97608`, seed, settings and tolerances are unchanged; no training was replayed. Formal runs remain **0/2**, pending all smoke gates and firstmate's answer under the original smoke-failure rule.

### 2026-11-08 13:18 UTC: both complete smokes verified; formal release pending

P+R's CPU smoke judge `2f34c567ea3eb30f` finished at 13:16:31 UTC with exit 0: one pass over 20 images and 983 checklist items, zero failed images. Independent aggregation of its saved verdicts reproduces the reported scores. The [complete P+R audit](setup/evidence/pr-full-smoke-20261108/audit.json) binds retained four-step training `6bce826764881a43`, a04 GPU evaluation `b5a44767e61f1d3e`, and this CPU judge; all original checks pass. Its step-1 loss and two-pass CE match P exactly (both relative differences 0, tolerance 1e-4); all four losses and gradients are finite, peak memory is 44.2563 GiB, and the 60.9M teacher/FlexAttention checks pass. All score/caption path, item-count and caption/content-token NLL aggregation checks also pass. [Complete public output SHA collection](setup/evidence/pr-full-smoke-20261108/collection.json).

Together with [P's complete audit](setup/evidence/p-full-smoke-20261108/audit.json), this satisfies both prescribed smoke gates. These checkpoint-4 values establish functionality only. No training or completed evaluation was replayed; original failed receipts remain preserved. All smoke/comparator jobs are terminal and excluded from native polling, with no native allocation-release claim.

Formal runs remain **0/2**. The original Run-section instruction says, "If any arm fails, record it in the Log and on the PR and launch no formal run until firstmate answers." Both recovered complete smoke gates now pass; firstmate's answer releasing the approved two seed-42, four-H100 formal arms is the remaining requirement. Scientific commit `16c9545e2cf2d8aaddb06c108df1efe47bf97608`, objective, settings, tolerances and post-warmup gradient guard stay unchanged.

### 2026-11-08 16:39 UTC: owner release and two formal submissions

The owner explicitly released both original formal arms in the current conversation, superseding the earlier wait for firstmate after the recovered smoke failures. Both complete audits and 89 source/evidence bindings were reverified remotely before submission; no smoke was repeated. Historical audits retain their original hold labels, while the new release gate records the owner decision explicitly. [Owner release](setup/merlin-formal-package-a06/owner-release.json) · [release gate](setup/merlin-formal-package-a06/release-gate.json).

| Arm             | Native job         | Trial       | Submitted UTC | Last verified state                                          |
| --------------- | ------------------ | ----------- | ------------- | ------------------------------------------------------------ |
| `n-twopass`     | `954b22233fd0d32b` | `304358044` | 16:26:19      | training at step 47 with both original step-1 anchors passed |
| `n-twopass-sep` | `986e54cf8bd6a664` | `304358321` | 16:39:08      | queued; no worker start yet                                  |

[Submissions and initial observation](setup/evidence/formal-release-20261108/initial-observation.json). Each uses the unchanged approved `16c9545e2cf2d8aaddb06c108df1efe47bf97608`, seed 42, four H100, 22,667 steps, 4 GPU x GA2 x 8,000 tokens, LR 2e-5, fp32 master weights/bf16 compute and the default throughput profile. Full-precision non-finite/step-1 guards and the registered steps 681–880 versus median 700–880 gradient guard remain active. Sixteen-hour outer limits include bounded preparation and up to twelve hours of training. New model checkpoints return to Azure without optimizer; the older additional HF archive does not expand.

The current preparation audit found that the inherited runtime-copy helper used 16 source streams despite the intended total 8 bound. P's public receipt confirms that its 8.32GB runtime copy used 16 for 80.124 seconds and is already complete; the frozen in-flight package was not edited. Before P+R submission, a fresh a07 package changed only that helper's default and maximum to 8. Five CPU fixtures verify the real read-concurrency bound, byte/SHA identity, short-read rejection and preservation of partial files. Other helpers and scientific code are unchanged. The unused P+R a06 config is superseded and must never be submitted. [Measured P runtime](setup/evidence/formal-release-20261108/p-runtime.json) · [a07 bound validation](setup/merlin-formal-package-a07/runtime-cap-validation.json). P's model preparation ended before P+R was submitted; subsequent bulk preparation remains serialized.

At 16:44UTC P had 47 finite public metric rows; its step-1 loss relative error is 3.789162362829043e-5 and two-pass CE error 0, both within 1e-4. This verifies formal training has started, not completion. [Step-1 receipt](setup/evidence/formal-release-20261108/p-step1.json). Large input manifests in the Git mirrors are losslessly gzip-encoded; their GIT-MIRROR.json files bind both compressed and original bytes/SHA. Deployed packages are unchanged.

- 2026-11-09 (2026-11-08 UTC): returned the existing complete smoke evidence, without training or evaluation replay. Azure passed at 19:25:04: archive and manifest reopened in full; all 64 members / 830,507 original bytes match their SHA256. The initial HF metadata-only append failed with HTTP 400. Read-only reconciliation found the original revision unchanged and all three requested new objects absent; `.gitattributes` and preupload classification require the gzip archive to use LFS, while the original adapter encoded every object as an ordinary Git file. A fresh isolated adapter delegates to pinned `huggingface-hub==1.30.0` upload-mode negotiation, uses one upload thread and never retries an uncertain commit. Five real-SDK localhost tests passed. The missing-only append passed at 19:37:11 at immutable revision `c4d60f63cbf05677cc5ec5a953e2bc29fc68f05f`: exactly three objects received complete byte/SHA readback, and all prior repository file identities were preserved. The failed control and receipts remain intact. This is the 13:18 UTC smoke snapshot (before formal release); both current formal jobs continue unchanged at approved `16c9545e`. No new native job or model payload upload occurred. [Azure return](setup/evidence/smoke-delivery-20261109/azure-return.json), [failed append and reconciliation](setup/evidence/smoke-delivery-20261109/hf-a01-reconciliation.json), [accepted HF return](setup/evidence/smoke-delivery-20261109/hf-a02-return.json), [adapter validation](setup/evidence/smoke-delivery-20261109/recovery-adapter/validation.json).

- 2026-11-09 (terminal 2026-11-08T21:42:33.984923+00:00): formal `n-twopass` / `954b22233fd0d32b` passed at approved `16c9545e`, seed 42, four H100, default throughput and 22,667 steps. All 22,667 public metric records are contiguous and finite and were corroborated by the worker against the final trainer state. Both step-1 metrics satisfy the original relative tolerance 1e-4; the 681-880 gradient check passed against ten times the 700-880 median. All five prescribed checkpoint completion markers passed. The terminal worker and plan receipts retain the original precision, batch, schedule and smoke gate. Held-out metrics, paired conclusions and model-only Azure return remain separate gates; this is technical training completion, not scientific acceptance. [Audit](setup/evidence/formal-complete-n-twopass-a01/audit.json), [completion](setup/evidence/formal-complete-n-twopass-a01/completion.json), [full public-curve identity](setup/evidence/formal-complete-n-twopass-a01/metrics-archive.json). The complete curve remains on NAS and in the final trainer state; Git carries the verification and content identities to respect its result-size cap.

- 2026-11-09 (terminal 2026-11-09T04:16:50.157472+00:00): formal `n-twopass-sep` / `986e54cf8bd6a664` passed at approved `16c9545e`, seed 42, four H100, default throughput and 22,667 steps. All 22,667 public metric records are contiguous and finite and were corroborated by the worker against the final trainer state. Both step-1 metrics satisfy the original relative tolerance 1e-4; the 681-880 gradient check passed against ten times the 700-880 median. All five prescribed checkpoint completion markers passed. The terminal worker and plan receipts retain the original precision, batch, schedule and smoke gate. Held-out metrics, paired conclusions and model-only Azure return remain separate gates; this is technical training completion, not scientific acceptance. [Audit](setup/evidence/formal-complete-n-twopass-sep-a01/audit.json), [completion](setup/evidence/formal-complete-n-twopass-sep-a01/completion.json), [full public-curve identity](setup/evidence/formal-complete-n-twopass-sep-a01/metrics-archive.json). The complete curve remains on NAS and in the final trainer state; Git carries the verification and content identities to respect its result-size cap.

- 2026-11-09: corrected observation-only bookkeeping for the upcoming closeout: the reader now resolves exact nested submission receipts, filters unsubmitted and terminal jobs, and validates public byte/SHA identities. Fourteen CPU fixtures and both zero-submission checks passed. No training, worker, settings, seed, checkpoint or submission was changed or replayed. [Validation](setup/evidence/formal-complete-n-twopass-sep-a01/closeout-observer-validation.json).

- 2026-11-09 (2026-11-09T05:39:12.417461+00:00): submitted once the following prescribed closeout jobs: `eval-n-twopass-final-22667-a02 / 7618453e069f587c`. The native receipts and exact config/manifest identities are recorded under [this batch](setup/evidence/closeout-started-20261109/collection.json). The mirrored operational packages include validated prepared configurations; only actual receipt-backed submissions are added to jobs. This records submission, not worker start or completion. The scientific checkout stays at `16c9545e`; settings, retained checkpoints and evaluation paths are unchanged. Model returns exclude optimizer state. Each queued preparation reserves capacity, with at most two bulk preparation pools and sixteen total source readers; healthy jobs are not restarted.

- 2026-11-09 (2026-11-09T10:15:26.314213+00:00): published three training diagnostic figures from the two accepted complete formal records, with original compressed/decompressed SHA256 identities and the exact original post-warmup guard values. [Figure and source identities](setup/evidence/training-diagnostics-20261109/collection.json). No training, evaluation, upload or new submission was performed by this documentation update; the scientific commit and all settings remain unchanged. The already-reported formal-completion milestone is not reposted.

- 2026-11-09: losslessly gzip-archived six duplicated large public input manifests in the Git documentation copy, preserving their original Git blobs, local backups and complete byte/SHA256 identities. [Storage validation and reconstruction map](setup/evidence/record-storage-20261109/README.md). This creates room under the existing 25 MiB experiment-record cap for the remaining prescribed result files. Eight CPU fixtures and complete decompression/hash checks passed; no deployed package or scientific input changed.

- 2026-11-09: collected the three already audited single-pass comparator result sets with `experiments.py collect`; all 69 captured public files were checked against their original transfer SHA, and every stored result was reopened and checked against its original bytes and SHA. [Collection readback](setup/evidence/comparator-files-20261109/result-readback.json). Original failed wrapper receipts and benchmark-anchor misses stand; no scoring, judging or training was repeated. New-arm held-out results and the paired readout remain pending.

    R-SEP's 15 existing gzip judge files were losslessly expanded into an isolated local directory for the collector, which accepts plain text inputs, then collected under `results/n-reader-sep-s42/judge/`; the original compressed files are preserved. [Compressed and expanded SHA identities](setup/evidence/comparator-files-20261109/rsep-judge-lossless-collection.json).

- 2026-11-09 (2026-11-09T11:34:26.290532+00:00): submitted once the following prescribed closeout jobs: `eval-n-twopass-sep-final-22667-a02 / 6f3f2fbc6d59e610`. The native receipts and exact config/manifest identities are recorded under [this batch](setup/evidence/pr-final-eval-20261109/collection.json). The mirrored operational packages include validated prepared configurations; only actual receipt-backed submissions are added to jobs. This records submission, not worker start or completion. The scientific checkout stays at `16c9545e`; settings, retained checkpoints and evaluation paths are unchanged. Model returns exclude optimizer state. Any W&B synchronization is limited to the two completed formal training records, with the original run IDs and public readbacks; it performs no training or evaluation. Each queued preparation reserves capacity, with at most two bulk preparation pools and sixteen total source readers; healthy jobs are not restarted.

- 2026-11-09: corrected the read-only observer to recognize the worker's public `models-eval-inputs-cache.json`, `scores-inputs-cache.json` and matching progress filenames. The previous aliases omitted staging detail without changing any job. [Seventeen CPU fixtures](setup/evidence/pr-final-eval-20261109/observer-staging-names-validation.json) passed, including complete transfer hashes, private-log exclusion and terminal native-query suppression. No deployed worker, input, checkpoint or scientific setting changed.

- 2026-11-10 (2026-11-10T03:28:11.085218+00:00): submitted once the following prescribed closeout jobs: `return-n-twopass-a02 / f6f1c02b2c02221d`; `return-n-twopass-sep-a02 / 5bfb9f3d1f3cc76b`. The native receipts and exact config/manifest identities are recorded under [this batch](setup/evidence/final-eval-return-20261110/collection.json). The mirrored operational packages include validated prepared configurations; only actual receipt-backed submissions are added to jobs. This records submission, not worker start or completion. The scientific checkout stays at `16c9545e`; settings, retained checkpoints and evaluation paths are unchanged. Model returns exclude optimizer state. Any W&B synchronization is limited to the two completed formal training records, with the original run IDs and public readbacks; it performs no training or evaluation. Each queued preparation reserves capacity, with at most two bulk preparation pools and sixteen total source readers; healthy jobs are not restarted.

- 2026-11-10: accepted both final base evaluations from their successful public completion and validation receipts: P completed at 2026-11-09 12:01:50 UTC and P+R at 17:04:14 UTC. Each includes COCO-1000, ReCap-256, 300 captions and all prescribed likelihood rows; original processor parameters match. All 26 public output files were transferred and reopened with complete byte/SHA256 checks before any judge mutation. [P capture](setup/evidence/final-eval-return-20261110/n-twopass-collection.json), [P+R capture](setup/evidence/final-eval-return-20261110/n-twopass-sep-collection.json). The three judge passes per arm are still pending, so these are base-evaluation completions, not the full scientific result. Their stale preparation reservations were removed. The two return submissions above each preserve all five checkpoints and ten model/config files per checkpoint, including `preprocessor_config.json`, excluding optimizer state.

    Corrected a local caller to use the closed registry's full task stem; the rejected bare-arm selection made zero scheduler calls. The final-judge capture helper uses the same exact stem mapping. [Fifteen CPU fixtures](setup/evidence/final-eval-return-20261110/observation-selector-validation.json) passed. No frozen worker, scientific setting or completed result changed.

- 2026-11-10 (2026-11-10T04:06:18.745323+00:00): submitted once the following prescribed closeout jobs: `judge-n-twopass-s42-twopass-a02 / 0e746a87544d54dc`. The native receipts and exact config/manifest identities are recorded under [this batch](setup/evidence/first-final-judge-20261110/collection.json). The mirrored operational packages include validated prepared configurations; only actual receipt-backed submissions are added to jobs. This records submission, not worker start or completion. The scientific checkout stays at `16c9545e`; settings, retained checkpoints and evaluation paths are unchanged. Model returns exclude optimizer state. Any W&B synchronization is limited to the two completed formal training records, with the original run IDs and public readbacks; it performs no training or evaluation. Each queued preparation reserves capacity, with at most two bulk preparation pools and sixteen total source readers; healthy jobs are not restarted.

    Fixed an observation-only schema reader: the frozen final-judge configurations omit the experiment field, so the observer and record collector now accept only the exact approved head, two known labels, control paths and dependencies. [Twenty-three CPU fixtures](setup/evidence/first-final-judge-20261110/observation-identity-validation.json) passed; no frozen worker or training setting changed. Preparation capacity is released for an Azure return only after its five local checkpoints, fifty files, original byte counts and complete SHA checks are verified, not from a phase label alone. [Both source-release audits](setup/evidence/first-final-judge-20261110/azure-source-release-audit.json) passed; the Azure destination validation remains outstanding.

- 2026-11-10 (2026-11-10T04:15:54.512659+00:00): submitted once the following prescribed closeout jobs: `judge-n-twopass-sep-s42-twopass-a02 / 7e6e4bda2a4400a9`. The native receipts and exact config/manifest identities are recorded under [this batch](setup/evidence/second-final-judge-20261110/collection.json). The mirrored operational packages include validated prepared configurations; only actual receipt-backed submissions are added to jobs. This records submission, not worker start or completion. The scientific checkout stays at `16c9545e`; settings, retained checkpoints and evaluation paths are unchanged. Model returns exclude optimizer state. Any W&B synchronization is limited to the two completed formal training records, with the original run IDs and public readbacks; it performs no training or evaluation. Each queued preparation reserves capacity, with at most two bulk preparation pools and sixteen total source readers; healthy jobs are not restarted.

- 2026-11-10 (2026-11-10T04:23:47.486923+00:00): submitted once the following prescribed closeout jobs: `eval-n-twopass-milestone-1000-a02 / 8c4d0505a1d46ea2`. The native receipts and exact config/manifest identities are recorded under [this batch](setup/evidence/first-milestone-eval-20261110/collection.json). The mirrored operational packages include validated prepared configurations; only actual receipt-backed submissions are added to jobs. This records submission, not worker start or completion. The scientific checkout stays at `16c9545e`; settings, retained checkpoints and evaluation paths are unchanged. Model returns exclude optimizer state. Any W&B synchronization is limited to the two completed formal training records, with the original run IDs and public readbacks; it performs no training or evaluation. Each queued preparation reserves capacity, with at most two bulk preparation pools and sixteen total source readers; healthy jobs are not restarted.

- 2026-11-10 (2026-11-10T04:38:48.983757+00:00): All five prescribed model-only Azure checkpoint returns for `n-twopass-s42` passed. Native job `f6f1c02b2c02221d` is terminal and retired from polling. [Complete public capture and byte/SHA identities](setup/evidence/p-azure-return-complete-20261110/collection.json); [collected results](results/n-twopass-s42/). Only fully validated outputs are accepted. Scientific acceptance still requires the remaining prescribed metrics, comparisons and owner review; the approved code, retained checkpoints and settings are unchanged.

- 2026-11-10 (2026-11-10T04:40:03.133562+00:00): All five prescribed model-only Azure checkpoint returns for `n-twopass-sep-s42` passed. Native job `5bfb9f3d1f3cc76b` is terminal and retired from polling. [Complete public capture and byte/SHA identities](setup/evidence/both-azure-returns-complete-20261110/collection.json); [collected results](results/n-twopass-sep-s42/). Only fully validated outputs are accepted. Scientific acceptance still requires the remaining prescribed metrics, comparisons and owner review; the approved code, retained checkpoints and settings are unchanged.

- 2026-11-10: preserved the consumed `merlin-a01` and `merlin-a02` operational documentation copies in their [immutable published Git version](https://github.com/leo1oel/small-vlm/tree/ae2273b65376d834a70ad93eff5fc38347ca32e0/experiments/2026-11-07-twopass-reader/setup), and replaced only the duplicate current-tree copies with per-file byte/SHA indexes and direct links. Every original byte was checked against that Git version and backed up locally before indexing. This reserves the 25 MiB experiment budget for the prescribed scientific outputs. No scientific output, checkpoint, source package or remote launch file changed.

- 2026-11-10 (2026-11-10T04:46:30.009880+00:00): The complete final held-out evaluation and all three CAPEval judge passes for `n-twopass-s42-twopass` passed. Native job `0e746a87544d54dc` is terminal and retired from polling. [Complete public capture and byte/SHA identities](setup/evidence/p-final-evaluation-complete-20261110/collection.json); [collected results](results/n-twopass-s42-twopass/). Only fully validated outputs are accepted. Scientific acceptance still requires the remaining prescribed metrics, comparisons and owner review; the approved code, retained checkpoints and settings are unchanged.

- 2026-11-10: the documentation-index publication audit initially stopped before commit because Git inferred an R052 rename between an old deployment receipt and its new index. The reconciled audit used exact deletion/addition paths with `--no-renames`, verified all 77 original files against the published parent and local backup, and completed without any worker or scientific change.

- 2026-11-10 (2026-11-10T04:47:46.946219+00:00): submitted once the following prescribed closeout jobs: `eval-n-twopass-sep-milestone-1000-a02 / 05bcc66fc407736c`. The native receipts and exact config/manifest identities are recorded under [this batch](setup/evidence/second-milestone-eval-20261110/collection.json). The mirrored operational packages include validated prepared configurations; only actual receipt-backed submissions are added to jobs. This records submission, not worker start or completion. The scientific checkout stays at `16c9545e`; settings, retained checkpoints and evaluation paths are unchanged. Model returns exclude optimizer state. Any W&B synchronization is limited to the two completed formal training records, with the original run IDs and public readbacks; it performs no training or evaluation. Each queued preparation reserves capacity, with at most two bulk preparation pools and sixteen total source readers; healthy jobs are not restarted.

- 2026-11-10 (2026-11-10T04:54:05.856173+00:00): The complete final held-out evaluation and all three CAPEval judge passes for `n-twopass-sep-s42-twopass` passed. Native job `7e6e4bda2a4400a9` is terminal and retired from polling. [Complete public capture and byte/SHA identities](setup/evidence/pr-final-evaluation-complete-20261110/collection.json); [collected results](results/n-twopass-sep-s42-twopass/). Only fully validated outputs are accepted. Scientific acceptance still requires the remaining prescribed metrics, comparisons and owner review; the approved code, retained checkpoints and settings are unchanged.

- 2026-11-10: P checkpoint-1000 evaluation `8c4d0505a1d46ea2` completed and all four approved outputs were fully SHA/byte collected. The future local documentation validator now uses the collector's exact filename set (including `tier_a.json`) rather than an incomplete count; seven CPU cases passed, including missing-file and tamper rejection. No evaluation changed or was repeated. The first paired-compare configuration preparation stopped before creating any remote config or native job because its adapter still referenced the three historical failed comparator wrappers; the accepted post-hoc comparator audits and original results remain intact. [Reconciliation and schema-fix evidence](setup/evidence/pr-final-evaluation-complete-20261110/collection.json). The future comparison adapter will bind those accepted audit identities without rescoring or changing the scientific comparison.

- 2026-11-10 (2026-11-10T05:24:45.755770+00:00): submitted once the following prescribed closeout jobs: `inference-cost-a02 / dd94d88c0d18d85d`. The native receipts and exact config/manifest identities are recorded under [this batch](setup/evidence/inference-cost-started-20261110/collection.json). The mirrored operational packages include validated prepared configurations; only actual receipt-backed submissions are added to jobs. This records submission, not worker start or completion. The scientific checkout stays at `16c9545e`; settings, retained checkpoints and evaluation paths are unchanged. Model returns exclude optimizer state. Any W&B synchronization is limited to the two completed formal training records, with the original run IDs and public readbacks; it performs no training or evaluation. Each queued preparation reserves capacity, with at most two bulk preparation pools and sixteen total source readers; healthy jobs are not restarted.

- 2026-11-10 (2026-11-10T05:35:17.755824+00:00): latest firstmate owner instruction [PR comment](https://github.com/leo1oel/small-vlm/pull/101#issuecomment-6759855315) changes CAPEval to **one saved judge pass per arm** for the primary C/P summaries and paired intervals; all other approved settings remain unchanged. Both new-arm three-pass judges completed before this instruction (P 04:43:32 UTC; P+R 04:48:25 UTC, instruction 05:30:14 UTC). All original three-pass outputs and receipts stay archived. The primary comparison will use each arm's already saved pass-1 in an isolated input view, with no new inference or judge calls. The earlier three-pass means remain labelled historical, not the new single-pass primary results. Unsubmitted compare-a03/a04 packages are superseded; the one-pass comparison adapter is being prepared. [Decision receipt](setup/evidence/single-judge-owner-update-20261110/owner-decision.json).

- 2026-11-10 (2026-11-10T06:07:51.695867+00:00): submitted once the following prescribed closeout jobs: `compare-a05 / c9bcc92db62fcc4c`. The native receipts and exact config/manifest identities are recorded under [this batch](setup/evidence/single-pass-compare-submitted-20261110/collection.json). The mirrored operational packages include validated prepared configurations; only actual receipt-backed submissions are added to jobs. This records submission, not worker start or completion. The scientific checkout stays at `16c9545e`; settings, retained checkpoints and evaluation paths are unchanged. Model returns exclude optimizer state. Any W&B synchronization is limited to the two completed formal training records, with the original run IDs and public readbacks; it performs no training or evaluation. Each queued preparation reserves capacity, with at most two bulk preparation pools and sixteen total source readers; healthy jobs are not restarted.

- 2026-11-10: cost job `dd94d88c0d18d85d` failed at 06:02:02 UTC, child exit 1 / wrapper exit 2, before any cost result. Public `OSError` frames point to offline model configuration loading. The direct Python adapter omitted the `HF_HOME` export used by the approved shell evaluator, despite a verified local model cache. A fresh operational cache-binding correction and config-only preflight are being prepared. Original terminal evidence is preserved; no frozen worker or scientific code edits and no private log reads. Independent one-pass comparison `c9bcc92db62fcc4c` was submitted once. [Diagnosis](setup/evidence/cost-loading-failure-20261110/diagnosis.json).

- 2026-11-10 (2026-11-10T06:31:51.748167+00:00): submitted once the following prescribed closeout jobs: `inference-cost-a03 / 70ad7d5e174e3283`. The native receipts and exact config/manifest identities are recorded under [this batch](setup/evidence/cost-recovery-and-results-return-20261110/collection.json). The mirrored operational packages include validated prepared configurations; only actual receipt-backed submissions are added to jobs. This records submission, not worker start or completion. The scientific checkout stays at `16c9545e`; settings, retained checkpoints and evaluation paths are unchanged. Model returns exclude optimizer state. Any W&B synchronization is limited to the two completed formal training records, with the original run IDs and public readbacks; it performs no training or evaluation. Each queued preparation reserves capacity, with at most two bulk preparation pools and sixteen total source readers; healthy jobs are not restarted.

- 2026-11-10: the small public-results increment (261 archive members, 10 objects, 6,917,120 bytes) passed full fixed-revision byte/SHA readback in private `funnyhappy2/small-vlm-results` at `16c0b5f6bab6c4b6bde91c74b2eda9b2a76ae4e7`. All prior objects are unchanged. The initial regular-file attempt returned HTTP 400 with no repository change; read-only preupload classification established that the gzip archives require LFS, and a fresh pinned-SDK adapter passed five localhost integrity fixtures before the single corrected commit. No model/optimizer payload or FreeMorph repository was involved. [Delivery](setup/evidence/cost-recovery-and-results-return-20261110/hf-results-delivery.json). CPU compare job `c9bcc92db62fcc4c` was observed native-terminal failed at 06:24:28 UTC; no worker directory, start/completion or comparison output exists. Frozen source hashes and compilation passed; the platform failure cause remains unknown. It is retired from native polling, with its bound terminal observation releasing only its preparation reservation. Cost recovery `70ad7d5e174e3283` uses a fresh control/output, identical five-path scientific settings, corrected verified local HF cache exports and an offline config preflight; 16 CPU fixtures passed.

- 2026-11-10 (2026-11-10T06:35:24.776028+00:00): The prescribed checkpoint evaluation for `n-twopass-sep-s42-twopass-1000` passed. Native job `05bcc66fc407736c` is terminal and retired from polling. [Complete public capture and byte/SHA identities](setup/evidence/pr-milestone1000-complete-20261110/collection.json); [collected results](results/n-twopass-sep-s42-twopass-1000/). Only fully validated outputs are accepted. Scientific acceptance still requires the remaining prescribed metrics, comparisons and owner review; the approved code, retained checkpoints and settings are unchanged.

- 2026-11-10 (2026-11-10T07:14:27.284533+00:00): submitted once the following prescribed closeout jobs: `compare-a06 / bf4b10b3cee5d821`. The native receipts and exact config/manifest identities are recorded under [this batch](setup/evidence/paired-compare-recovery-20261110/collection.json). The mirrored operational packages include validated prepared configurations; only actual receipt-backed submissions are added to jobs. This records submission, not worker start or completion. The scientific checkout stays at `16c9545e`; settings, retained checkpoints and evaluation paths are unchanged. Model returns exclude optimizer state. Any W&B synchronization is limited to the two completed formal training records, with the original run IDs and public readbacks; it performs no training or evaluation. Each queued preparation reserves capacity, with at most two bulk preparation pools and sixteen total source readers; healthy jobs are not restarted.

- 2026-11-10 (2026-11-10T07:23:52.281527+00:00): submitted once the following prescribed closeout jobs: `eval-n-twopass-milestone-2500-a02 / 4da4b64226566258`. The native receipts and exact config/manifest identities are recorded under [this batch](setup/evidence/p-milestone2500-submitted-20261110/collection.json). The mirrored operational packages include validated prepared configurations; only actual receipt-backed submissions are added to jobs. This records submission, not worker start or completion. The scientific checkout stays at `16c9545e`; settings, retained checkpoints and evaluation paths are unchanged. Model returns exclude optimizer state. Any W&B synchronization is limited to the two completed formal training records, with the original run IDs and public readbacks; it performs no training or evaluation. Each queued preparation reserves capacity, with at most two bulk preparation pools and sixteen total source readers; healthy jobs are not restarted.

- 2026-11-10 (2026-11-10T07:30:02.687800+00:00): The prescribed five-path inference-cost measurement passed. Native job `70ad7d5e174e3283` is terminal and retired from polling. [Complete public capture and byte/SHA identities](setup/evidence/cost-completed-20261110/collection.json); [collected results](results/inference-cost.json). Only fully validated outputs are accepted. Scientific acceptance still requires the remaining prescribed metrics, comparisons and owner review; the approved code, retained checkpoints and settings are unchanged.

The five-path cost job completed on one H100 with 100 measured images, five warmup images, 32 decode tokens and bf16/MATH. P+R/P median ratios are 1.192 prefill, 1.572 decode step and 1.206 scoring. These are the measured implementation timings; the scorer's raw X-dist parameter field counts the 952.6M stored weights, including the 176.2M unused tower text-attention weights already documented in SMA-64 (776.5M used). Original result bytes are preserved; no estimator or scientific code was changed.

| Path           | Median prefill ms | Median decode-step ms | Median score ms |
| -------------- | ----------------: | --------------------: | --------------: |
| X-dist         |             72.19 |                 26.68 |           68.06 |
| S-own two-pass |             74.40 |                 28.54 |           68.83 |
| P two-pass     |             73.47 |                 28.24 |           67.60 |
| P+R two-pass   |             87.57 |                 44.40 |           81.55 |
| R-SEP          |             58.59 |                 44.62 |           52.80 |

- 2026-11-10 (2026-11-10T07:33:08.613472+00:00): The seven prescribed paired comparisons and decision-rule readout for `comparisons` passed. Native job `bf4b10b3cee5d821` is terminal and retired from polling. [Complete public capture and byte/SHA identities](setup/evidence/paired-readout-completed-20261110/collection.json); [collected results](results/comparisons/). Only fully validated outputs are accepted. Scientific acceptance still requires the remaining prescribed metrics, comparisons and owner review; the approved code, retained checkpoints and settings are unchanged.

- 2026-11-10: the paired readout above applies the registered rules under the owner-approved saved-pass-1 protocol (comment 6759855315). Reader-drop and two-pass-only objective recommendations await captain confirmation. Remaining prescribed closeout continues without extra arms, seeds or judge calls.

- 2026-11-10: the completed inference-cost output and seven paired contrasts, registered readout and saved-pass-1 provenance were delivered to the dedicated private `funnyhappy2/small-vlm-results` repository at immutable revision `8028f52f928a1b5305db7347dac372c875e9f3ad`. Nineteen archive members in two objects (39,655 bytes) passed archive reopen and full fixed-revision byte/SHA readback; all 30 prior repository file identities were preserved. [Delivery receipt](setup/evidence/cost-compare-hf-return-20261110/hf-results-delivery.json). This increment contains only these new public scientific outputs and validation receipts: no model objects were reuploaded, no judge call or GPU work was added, and no FreeMorph repository was used. Remaining prescribed diagnostics and captain confirmation of the registered recommendations stay pending.

- 2026-11-11 (2026-11-11T05:06:16.772795+00:00): The prescribed checkpoint evaluation for `n-twopass-s42-twopass-2500` passed. Native job `4da4b64226566258` is terminal and retired from polling. [Complete public capture and byte/SHA identities](setup/evidence/owner-acceptance-p2500-20261111/collection.json); [collected results](results/n-twopass-s42-twopass-2500/). Only fully validated outputs are accepted. The owner-accepted final-checkpoint conclusions stand; remaining prescribed diagnostics and delivery are technical closeout. The approved code, retained checkpoints and settings are unchanged.

- 2026-11-11: recorded [owner scientific acceptance](https://github.com/leo1oel/small-vlm/pull/101#issuecomment-6786941638) and cleared the scientific decision item. No follow-on arm or seed is authorized. P checkpoint-2500 outputs were fully byte/SHA collected; P+R checkpoint-2500 was submitted once as native `fc75d57eb4cdba5c` (trial `304442600`). The unchanged approved evaluation uses retained manifest-bound, fully verified inputs and performs no new Azure input download. Future new downloads use exact HF repository/revision/manifest identities. [Evidence](setup/evidence/owner-acceptance-p2500-20261111/collection.json).

- 2026-11-11: live HF audit confirms the dedicated private model repository has no SMA-65 checkpoint objects yet; the earlier count of 65 delivered checkpoint directories refers to older experiments, not this experiment. All 100 model-only files across ten checkpoints (32,349,477,532 bytes) are bound to the accepted return SHA records and unchanged original NAS identities. The private results repository contains final evaluations, original judge archives, cost and paired comparisons at fixed revisions. Full model delivery is held only for the documented 1,110,819,654-byte capacity/reserve shortfall including 8 MiB metadata; no upload or allocation was submitted for it. No FreeMorph repository is used, and no original output is deleted.

- 2026-11-11 (2026-11-11T05:34:06.940860+00:00): submitted once the following prescribed closeout jobs: `eval-n-twopass-milestone-5000-a02 / 5514d1e9c9fa8ca6`. The native receipts and exact config/manifest identities are recorded under [this batch](setup/evidence/p5000-and-hf-results-a06-20261111/collection.json). The mirrored operational packages include validated prepared configurations; only actual receipt-backed submissions are added to jobs. This records submission, not worker start or completion. The scientific checkout stays at `16c9545e`; settings, retained checkpoints and evaluation paths are unchanged. Model returns exclude optimizer state. Any W&B synchronization is limited to the two completed formal training records, with the original run IDs and public readbacks; it performs no training or evaluation. Each queued preparation reserves capacity, with at most two bulk preparation pools and sixteen total source readers; healthy jobs are not restarted.

- 2026-11-11: delivered the owner-acceptance record and the complete P checkpoint-2500 result files to the dedicated private small-vlm results repository at immutable revision `3ce8d38c084d6c4c3de9c3f9c3be79518d536860`. Both increment objects (229,679 bytes, fourteen archive members) passed fixed-revision full-byte/SHA readback and archive-member verification; all thirty-two prior object identities were preserved. [Delivery receipt](setup/evidence/p5000-and-hf-results-a06-20261111/public-results-increment-a06-delivery.json). This is small result metadata only; no checkpoint payload or FreeMorph repository is involved. The ten new SMA-65 model checkpoints still require the separately pending capacity/reserve choice. A local entrypoint-name collision stopped before any upload, retained the old consumed script, and was resolved by a fresh a06 entrypoint with complete prepared-byte and fixture revalidation; the upload was invoked once.

- 2026-11-11 (2026-11-11T05:40:25.348380+00:00): The prescribed checkpoint evaluation for `n-twopass-sep-s42-twopass-2500` passed. Native job `fc75d57eb4cdba5c` is terminal and retired from polling. [Complete public capture and byte/SHA identities](setup/evidence/pr2500-complete-20261111/collection.json); [collected results](results/n-twopass-sep-s42-twopass-2500/). Only fully validated outputs are accepted. The owner has already accepted the scientific conclusions; this completes another prescribed technical item. The approved code, retained checkpoints and settings are unchanged.

- 2026-11-11 (2026-11-11T06:14:06.501684+00:00): the owner selected Azure as the final model destination for all ten SMA-65 checkpoints. The existing return jobs had already completed full downloaded-SHA verification. A read-only live check matched all 100 blob byte counts and `verified_sha256` metadata to those receipts (32,349,477,532 bytes); no payload was uploaded again or redownloaded. The account is `https://vigstandard.blob.core.windows.net`, container `data`, under `yiming/small-vlm/runs/seed/2026-11-07-twopass-reader/{n-twopass,n-twopass-sep}-s42/checkpoint-{1000,2500,5000,10000,22667}/`. Returns exclude optimizer state. The HF model-capacity decision is cleared; existing HF public-result deliveries and original NAS outputs are retained. [Owner decision and live properties](setup/evidence/azure-final-delivery-and-p5000-20261111/collection.json).

- 2026-11-11 (2026-11-11T06:14:06.501684+00:00): P checkpoint-5000 evaluation `5514d1e9c9fa8ca6` passed (four fully verified public files); [collected results](results/n-twopass-s42-twopass-5000/). It is terminal and retired from polling. P+R checkpoint-5000 evaluation `f1c80ae82c4870e6` was submitted once with the approved checkpoint, settings and preparation budget. Submission is recorded separately from worker start. Science stays at `16c9545e`; the owner has already accepted the scientific conclusions. [Completion, submission and unchanged launch identities](setup/evidence/azure-final-delivery-and-p5000-20261111/collection.json).

- 2026-11-11 (2026-11-11T07:10:05.946217+00:00): submitted once the following prescribed closeout jobs: `eval-n-twopass-milestone-10000-a02 / 0bb8261d0dc0dfc2`. The native receipts and exact config/manifest identities are recorded under [this batch](setup/evidence/p10000-and-pr5000-20261111/collection.json). The mirrored operational packages include validated prepared configurations; only actual receipt-backed submissions are added to jobs. This records submission, not worker start or completion. The scientific checkout stays at `16c9545e`; settings, retained checkpoints and evaluation paths are unchanged. Model returns exclude optimizer state. Any W&B synchronization is limited to the two completed formal training records, with the original run IDs and public readbacks; it performs no training or evaluation. Each queued preparation reserves capacity, with at most two bulk preparation pools and sixteen total source readers; healthy jobs are not restarted.

- 2026-11-11 (2026-11-11T07:11:52.686189+00:00): the prescribed evaluation for `n-twopass-sep-s42-twopass-5000` completed and passed full-file byte/SHA capture (4 files). Job `f1c80ae82c4870e6` is terminal and retired from native polling. The owner has already accepted SMA-65 scientific conclusions; this completes a prescribed technical item. The approved scientific head, retained checkpoint and settings are unchanged. [Validated capture](setup/evidence/p10000-and-pr5000-20261111/collection.json); [collected results](results/n-twopass-sep-s42-twopass-5000/).

- 2026-11-11 (2026-11-11T07:28:42.739320+00:00): submitted once the following prescribed closeout jobs: `eval-n-twopass-sep-milestone-10000-a02 / 6d6d976f3272e96f`. The native receipts and exact config/manifest identities are recorded under [this batch](setup/evidence/pr10000-and-diagnostic-count-20261111/collection.json). The mirrored operational packages include validated prepared configurations; only actual receipt-backed submissions are added to jobs. This records submission, not worker start or completion. The scientific checkout stays at `16c9545e`; settings, retained checkpoints and evaluation paths are unchanged. Model returns exclude optimizer state. Any W&B synchronization is limited to the two completed formal training records, with the original run IDs and public readbacks; it performs no training or evaluation. Observation-only reporting correction: final Tier A captures are excluded from the single-pass diagnostic count; no training or evaluation output changed. Each queued preparation reserves capacity, with at most two bulk preparation pools and sixteen total source readers; healthy jobs are not restarted.

- 2026-11-11 (2026-11-11T07:31:25.068436+00:00): the prescribed evaluation for `n-twopass-s42-twopass-10000` completed and passed full-file byte/SHA capture (4 files). Job `0bb8261d0dc0dfc2` is terminal and retired from native polling. The owner has already accepted SMA-65 scientific conclusions; this completes a prescribed technical item. The approved scientific head, retained checkpoint and settings are unchanged. [Validated capture](setup/evidence/pr10000-and-diagnostic-count-20261111/collection.json); [collected results](results/n-twopass-s42-twopass-10000/).

- 2026-11-11 (2026-11-11T08:04:02.028990+00:00): submitted once the following prescribed closeout jobs: `eval-n-twopass-single-diagnostic-22667-a02 / a86d6f2e46ffeba2`. The native receipts and exact config/manifest identities are recorded under [this batch](setup/evidence/psingle-and-final-milestone-20261111/collection.json). The mirrored operational packages include validated prepared configurations; only actual receipt-backed submissions are added to jobs. This records submission, not worker start or completion. The scientific checkout stays at `16c9545e`; settings, retained checkpoints and evaluation paths are unchanged. Model returns exclude optimizer state. Any W&B synchronization is limited to the two completed formal training records, with the original run IDs and public readbacks; it performs no training or evaluation. Observation-only reporting correction: final Tier A captures are excluded from the single-pass diagnostic count; no training or evaluation output changed. Each queued preparation reserves capacity, with at most two bulk preparation pools and sixteen total source readers; healthy jobs are not restarted.

- 2026-11-11 (2026-11-11T08:04:50.455133+00:00): the prescribed evaluation for `n-twopass-sep-s42-twopass-10000` completed and passed full-file byte/SHA capture (4 files). Job `6d6d976f3272e96f` is terminal and retired from native polling. The owner has already accepted SMA-65 scientific conclusions; this completes a prescribed technical item. The approved scientific head, retained checkpoint and settings are unchanged. [Validated capture](setup/evidence/psingle-and-final-milestone-20261111/collection.json); [collected results](results/n-twopass-sep-s42-twopass-10000/).

- 2026-11-11 (2026-11-11T08:25:42.230680+00:00): All eight prescribed milestone evaluations and both final checkpoints are plotted in the held-out learning curves. [Full values and source SHA identities](results/learning-curves.json). All captured inputs passed full byte/SHA verification; existing confidence intervals were retained without new statistics, inference or checkpoint selection. The stale request for scientific confirmation was aligned with the already accepted owner decision; technical diagnostics and delivery remain in progress.

- 2026-11-11 (2026-11-11T08:47:56.016503+00:00): submitted once the following prescribed closeout jobs: `eval-n-twopass-single-diagnostic-22667-a03 / 0b076c06d6757036`. The native receipts and exact config/manifest identities are recorded under [this batch](setup/evidence/single-diagnostic-recovery-20261111/collection.json). The mirrored operational packages include validated prepared configurations; only actual receipt-backed submissions are added to jobs. This records submission, not worker start or completion. The scientific checkout stays at `16c9545e`; settings, retained checkpoints and evaluation paths are unchanged. Model returns exclude optimizer state. Any W&B synchronization is limited to the two completed formal training records, with the original run IDs and public readbacks; it performs no training or evaluation. Observation-only reporting correction: final Tier A captures are excluded from the single-pass diagnostic count; no training or evaluation output changed. Each queued preparation reserves capacity, with at most two bulk preparation pools and sixteen total source readers; healthy jobs are not restarted.

- 2026-11-11 (2026-11-11T08:53:27.283522+00:00): single-path diagnostic `a86d6f2e46ffeba2` failed before model scoring at `paper_heldout_score.py:151`: the operational standalone entrypoint omitted the overlap opt-in supplied by the approved Tier-A entrypoint for this exact COCO manifest. The manifest remains `d3acf996ed2605af17bb7eedef5ef2c61d4fee320694c7a0b36cdbdde6344b67`; caption-training overlap is **UNPROVEN**, so COCO results and curves describe validation performance, not proven training-disjoint held-out performance. Frozen scientific code and original outputs are preserved. Fresh `single-diagnostic-a03` validates the exact terminal evidence and manifest and aligns the entrypoint with Tier A, with unchanged checkpoint, seed, item set, MATH scoring and tolerances. Eleven CPU boundary fixtures passed. Only the missing P single-path diagnostic has been submitted as `0b076c06d6757036`; P+R remains pending its preparation lane. This does not rerun training or already accepted scoring. A records-only check also found the 25 MiB Git cap; 16 duplicate input-manifest documentation copies were losslessly returned to Azure and replaced by SHA-bound locators, keeping one copy of each unique manifest in Git and preserving all actual launch packages. No checkpoint or data payload was deleted. [Evidence](setup/evidence/single-diagnostic-recovery-20261111/collection.json).

- 2026-11-11 (2026-11-11T08:53:50.837343+00:00): delivered 5 bounded public-result/training-record archives to the dedicated small-vlm Azure account `https://vigstandard.blob.core.windows.net`, container `data`, prefix `yiming/small-vlm/runs/seed/2026-11-07-twopass-reader/`. Each object passed full remote byte/SHA readback and every archive member was reopened and SHA-verified. The [delivery index](results/azure-delivery.json) records credential-free paths, manifest identities, byte counts and the remaining-closeout boundary. Existing model deliveries are reused; no optimizer state or FreeMorph destination is included. This is partial delivery while prescribed technical items remain.

- 2026-11-11 (2026-11-11T09:13:39.417606+00:00): submitted once the following prescribed closeout jobs: `eval-n-twopass-sep-single-diagnostic-22667-a03 / 12793aef384a3fa9`. The native receipts and exact config/manifest identities are recorded under [this batch](setup/evidence/single-p-complete-pr-started-20261111/collection.json). The mirrored operational packages include validated prepared configurations; only actual receipt-backed submissions are added to jobs. This records submission, not worker start or completion. The scientific checkout stays at `16c9545e`; settings, retained checkpoints and evaluation paths are unchanged. Model returns exclude optimizer state. Any W&B synchronization is limited to the two completed formal training records, with the original run IDs and public readbacks; it performs no training or evaluation. Observation-only reporting correction: final Tier A captures are excluded from the single-pass diagnostic count; no training or evaluation output changed. Each queued preparation reserves capacity, with at most two bulk preparation pools and sixteen total source readers; healthy jobs are not restarted.

- 2026-11-11 (2026-11-11T09:14:08.245824+00:00): the prescribed evaluation for `n-twopass-s42-single-a03` completed and passed full-file byte/SHA capture (2 files). Job `0b076c06d6757036` is terminal and retired from native polling. The owner has already accepted SMA-65 scientific conclusions; this completes a prescribed technical item. The approved scientific head, retained checkpoint and settings are unchanged. [Validated capture](setup/evidence/single-p-complete-pr-started-20261111/collection.json); [collected results](results/n-twopass-s42-single-a03/).

- 2026-11-11 (2026-11-11T09:14:32.367546+00:00): delivered 13 bounded public-result/training-record archives to the dedicated small-vlm Azure account `https://vigstandard.blob.core.windows.net`, container `data`, prefix `yiming/small-vlm/runs/seed/2026-11-07-twopass-reader/`. Each object passed full remote byte/SHA readback and every archive member was reopened and SHA-verified. The [delivery index](results/azure-delivery.json) records credential-free paths, manifest identities, byte counts and the remaining-closeout boundary. Existing model deliveries are reused; no optimizer state or FreeMorph destination is included. This is partial delivery while prescribed technical items remain.

- 2026-11-11 (2026-11-11T09:52:33.639252+00:00): submitted once the following prescribed closeout jobs: `upload-completed-formals-a01 / 5354baaa3a0ee633`. The native receipts and exact config/manifest identities are recorded under [this batch](setup/evidence/single-diagnostics-complete-wandb-started-20261111/collection.json). The mirrored operational packages include validated prepared configurations; only actual receipt-backed submissions are added to jobs. This records submission, not worker start or completion. The scientific checkout stays at `16c9545e`; settings, retained checkpoints and evaluation paths are unchanged. Model returns exclude optimizer state. Any W&B synchronization is limited to the two completed formal training records, with the original run IDs and public readbacks; it performs no training or evaluation. Observation-only reporting correction: final Tier A captures are excluded from the single-pass diagnostic count; no training or evaluation output changed. Each queued preparation reserves capacity, with at most two bulk preparation pools and sixteen total source readers; healthy jobs are not restarted.

- 2026-11-11 (2026-11-11T09:52:59.177148+00:00): the prescribed evaluation for `n-twopass-sep-s42-single-a03` completed and passed full-file byte/SHA capture (2 files). Job `12793aef384a3fa9` is terminal and retired from native polling. The owner has already accepted SMA-65 scientific conclusions; this completes a prescribed technical item. The approved scientific head, retained checkpoint and settings are unchanged. [Validated capture](setup/evidence/single-diagnostics-complete-wandb-started-20261111/collection.json); [collected results](results/n-twopass-sep-s42-single-a03/).

- 2026-11-11T09:53:40.980371+00:00: all prescribed single-pass diagnostics are collected and matched against the immutable accepted SMA-59 reference. [Readout](results/single-diagnostics/readout.json) and [reference validation](results/single-diagnostics/s-own-reference.json). W&B upload job `5354baaa3a0ee633` transfers only the two retained formal records with their original IDs; it does not rerun training. Primary conclusions and their owner acceptance remain unchanged.

- 2026-11-11 (2026-11-11T09:53:41.599209+00:00): delivered 14 bounded public-result/training-record archives to the dedicated small-vlm Azure account `https://vigstandard.blob.core.windows.net`, container `data`, prefix `yiming/small-vlm/runs/seed/2026-11-07-twopass-reader/`. Each object passed full remote byte/SHA readback and every archive member was reopened and SHA-verified. The [delivery index](results/azure-delivery.json) records credential-free paths, manifest identities, byte counts and the remaining-closeout boundary. Existing model deliveries are reused; no optimizer state or FreeMorph destination is included. This is partial delivery while prescribed technical items remain.

- 2026-11-11 (2026-11-11T10:25:06.967116+00:00): W&B CPU job `5354baaa3a0ee633` failed at `2026-11-11T10:05:14.580631Z` in the upload readback, before any verified remote delivery. The native command returned without making the exact P run visible; P+R was never invoked. Read-only API reconciliation at 10:07 and 10:19 UTC found both exact original IDs absent. The failed controller is consumed and retired. A local synthetic W&B 0.28.1 fixture reproduced the immutable 0444 staged-file versus `r+b` scan incompatibility and the native CLI returning zero despite a background PermissionError. The original private traceback remains unread; the fixture establishes a reproducible adapter incompatibility consistent with the observed outcome. Fresh CPU-only `a11-wandb-readonly` is deployed but unsubmitted: it keeps the original uploader, uses `rb` only for the exact verified staged record, preserves strict file identity, and makes sanitized background exceptions fail the command. All 24 tests plus 21 subtests passed without real uploads, credential reads or scheduler calls. The new worker must recheck the exact remote runs before any one-shot native sync, skip complete ones and stop on partial/conflicting records. [Failure, reconciliation, fixture and deployment evidence](setup/evidence/wandb-readonly-recovery-20261111/collection.json). Original training, metrics, scientific acceptance, Azure models and public archives are unchanged.
