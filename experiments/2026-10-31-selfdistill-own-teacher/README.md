---
id: 2026-10-31-selfdistill-own-teacher
title: Self-distillation with an own-norm, connector two-pass teacher at 0.6B
# proposed -> approved -> running -> results -> done, or abandoned (docs/experiment-workflow.md)
status: results
owner: firstmate (svlm-selfdistill-v2-exp)
# The agent that launches it once approved. The runner:<name> label on the Linear issue wins over this field; empty means tillicum, the captain's own agent (docs/experiment-workflow.md#runners).
runner: seed
question: Does giving Arm S's two-pass teacher its own norm gains and an image-row connector make the native single pass, distilled toward it, better on COCO-1000 caption NLL than SMA-58's shared-weight Arm S at 0.6B?
pr: https://github.com/leo1oel/small-vlm/pull/89
# Linear issue (e.g. SMA-12) where the captain discusses and approves; `new --from-linear`, `new --create-linear` or `link` fills it.
linear: SMA-59
# Becomes exp/sma-12-2026-10-31-selfdistill-own-teacher when linked, so Linear's GitHub integration links the PR.
branch: exp/sma-59-2026-10-31-selfdistill-own-teacher
# Full SHA the jobs run, recorded at approval. Later commits may only touch experiments/.
commit: 8eed62e5a59cff2981d6d1a2125961521b8ce322
config: exp-campaign-n-selfdistill-own (the model file follows --size)
launcher: uv run --no-sync python devtools/campaign.py submit n-selfdistill-own --size 0.6b --seed 42 --no-eval [--mode smoke|full], then devtools/eval_tier_a.sh per checkpoint and SELF_DISTILL_PATH=two_pass devtools/paper_heldout_eval.slurm
# The cluster profile the jobs run on (docs/clusters/<name>.md); required once launched.
cluster: merlin
# Absolute path on the runner's cluster, normally $VLM_RUNS_ROOT/<id>.
output_root: $VLM_RUNS_ROOT/2026-10-31-selfdistill-own-teacher
gpu_budget: 1 job x 4 GPUs x about 6.6 h, about 26.5 GPU-h for training (one seed), plus tier-A and two-pass evaluation (about 3 GPU-h) and 3 judge passes
# The Slurm jobs (or, off Slurm, launch ids) whose completion finishes the run; move superseded jobs to the Log.
jobs:
  - {"id": "de130c2b8fffb2e8", "arm": "n-selfdistill-own", "kind": "eval", "state": "COMPLETED"}
  - {"id": "982171257eeed557", "arm": "n-selfdistill-own", "kind": "train", "state": "COMPLETED"}
  - {"id": "64d8c88ea386c31c", "arm": "n-selfdistill-own", "kind": "eval", "part": "captions", "step": 22667, "state": "COMPLETED"}
  - {"id": "ab291082cb9cc382", "arm": "n-selfdistill-own", "kind": "return", "part": "return", "step": 22667, "state": "COMPLETED"}
  - {"id": "9fca665e2635b731", "arm": "n-selfdistill-own", "kind": "eval", "part": "likelihood", "step": 22667, "state": "COMPLETED", "attempt": "score-tail-a02"}
  - {"id": "469620c41761247d", "arm": "n-selfdistill-own", "kind": "eval", "part": "geometry", "step": 22667, "state": "COMPLETED", "attempt": "score-tail-a02"}
  - {"id": "d8936d1bcc4ac366", "arm": "n-selfdistill-own", "kind": "judge", "part": "judge", "step": 22667, "state": "COMPLETED", "attempt": "judge-input-a02"}

#  - {id: 123456, arm: baseline, kind: train}
result: "Own teacher improves single-pass NLL by 0.01414 versus shared S, closing 18.1% of G; its teacher remains 0.09305 worse than X-dist. All prescribed evaluations and five checkpoint returns verified; captain decision remains."
# The TL;DR `sync` keeps at the top of the Linear issue, in plain words a researcher reads in 15 seconds: numbers with their interval, no job ids or internal arm names (docs/experiment-workflow.md#the-tldr).
# question defaults to the question above; fill answer and meaning with the results; needs_decision names the decision the captain must make (sync labels the issue needs-decision while it is set) and is emptied once decided.
# progress and eta extend the Status line while it runs (sync counts Slurm jobs itself); setup is the key configuration at a glance, one row per setting.
tldr:
  question: Does a native model's single pass get better when the copy of itself it distills from reads the image on its own norms and through a small connector, instead of on exactly the same weights?
  answer: "Single-pass NLL improves over SMA-58 S by 0.01414 (paired 95% CI -0.02163 to -0.00733); the teacher remains 0.09305 above X-dist."
  meaning: "The own teacher yields a counting single-pass improvement, but still closes less than half the native-to-external gap. Teacher quality remains the fixed-rule limit; technical closeout is complete, scientific acceptance is pending captain review."
  needs_decision: "The fixed rule identifies teacher quality as the remaining limit. Choose whether to pursue additional teacher-only capacity or stop this branch after closeout; no follow-on run is authorized."
  progress: "One formal arm completed; final Tier A, all four milestones, all five two-pass scores and three zero-error CAPEval judge passes verified. All five required checkpoints returned to Azure without optimizer state."
  eta: "Technical work complete; awaiting captain review and confirmation that returned checkpoints arrived."
  setup:
    Arms: self-distilled native whose two-pass teacher has its own norm gains and image-row connector (2.2M extra parameters, training only); compared with SMA-58's native baseline, separate-tower baseline and shared-weight self-distilled native on the same cluster
    Model: Qwen3-0.6B, fully trainable, ImageNet-distilled ARM-E Stage-1 prior
    Data: encoder-recap-clean-v1, the same sample order as SMA-58
    Steps x batch: 22,667 steps x 64k tokens (about 1.28M captions)
    LR schedule: 2e-5 for every group, 3% warmup, cosine to 0
    Precision: fp32 master weights, bf16 autocast
    Seeds: 42 (one run)
    Compute: seed cluster (merlin), 4 H100, about 26.5 GPU-h training plus about 3 GPU-h evaluation
# Checkpoints the runner uploads to Azure for later analysis (devtools/checkpoint_return.py): always the final one of every run, plus these steps; optimizer: true adds optimizer and resume state.
return_checkpoints: {steps: [1000, 2500, 5000, 10000], optimizer: false}
# W&B (project small-vlm, group = id; runs are named <id>/<arm>): `experiments.py wandb <id>` and `sync` fill runs with each arm's run URL; report is an optional W&B report URL.
wandb:
  runs: {"n-selfdistill-own": "https://wandb.ai/leonardo666-tsinghua-university/small-vlm/runs/7cyw5xc1"}
  report:
---

# Self-distillation with an own-norm, connector two-pass teacher at 0.6B

Runs on the external cluster (runner `seed`, cluster `merlin`), as SMA-58 did; the Linear issue carries `runner:seed`.
The code is on `main` (https://github.com/leo1oel/small-vlm/pull/88, merge 2097989e; flags default off), and this branch adds only `experiments/`.

## Question and hypothesis

SMA-58 ([SMA-58](https://linear.app/leonardo6/issue/SMA-58), https://github.com/leo1oel/small-vlm/pull/82, `experiments/2026-10-24-route-selfdistill`) trained Arm S: a native single pass (N-dist) distilled toward a two-pass path through the same weights, X-dist's structure without a separate tower.
At the final checkpoint (22,667 steps, seed 42, COCO-1000 caption NLL, EOS excluded):

| Model | COCO NLL | Contrast, 95% CI |
| --- | ---: | --- |
| N-dist | 4.86274 | |
| X-dist | 4.56560 | X - N = -0.29714 [-0.32731, -0.26646] (the gap G) |
| S, single pass | 4.82302 | S - N = -0.03972 [-0.05473, -0.02467], 13.4% of G |
| S, two-pass teacher | 4.65668 | teacher - X = +0.09108 [+0.07704, +0.10555] |

SMA-58's decision rule read this as "S closes a counting amount but less than half of G, and the teacher is more than 0.03 worse than X-dist: weight sharing cost the teacher its quality; next, give the second pass its own norms or a connector".
The owner agreed on 2026-10-30 to try that step ("是的, 我同意").
PR #88 implements it as arm `n-selfdistill-own`: the second pass runs on its own RMSNorm gains (every layer's input, post-attention, query and key norms plus the final norm, starting as the LM's), and the spliced image rows pass a residual GELU MLP connector whose output layer starts at zero.
The 2.2M new parameters train only through the two-pass CE, so step 0 is exactly SMA-58's Arm S, and inference is the unchanged single pass at N-dist's cost.

PR #88's short check on Tillicum (1 H200, steps 1-2,000 of the approved 22,667-step schedule, a quarter of the per-step batch) found the own teacher's two-pass NLL 0.079 [0.069, 0.090] better than the shared-weight teacher's at step 2,000, close to SMA-58's final 0.091 deficit to X-dist, with its lead over its own single pass doubled (0.17 vs 0.09 nats).
The single pass did not move yet (+0.007 [-0.004, +0.018]).

The question is whether a better teacher, trained for the full horizon, also makes a better student.
Expected: the own teacher ends within about 0.03 of X-dist, and the single pass improves on S's by a counting amount, still short of half of G.

## Design

### Settings

Everything is SMA-58's Arm S on the E1.1 0.6B recipe (full tables in `experiments/2026-10-24-route-selfdistill/README.md` and `experiments/2026-10-14-p1a-e11-factorial-0p6b/README.md`):

| Setting | Value |
| --- | --- |
| Language model | Qwen3-0.6B, pretrained, fully trainable, DDP |
| Steps and tokens | 22,667 optimizer steps, 64k tokens per step (4 GPUs x GA 2 x 8,000 tokens), about 1.28M image-caption samples |
| Optimizer and schedule | AdamW (0.9, 0.999), weight decay 0, grad clip 1.0, LR 2e-5 for every group including the teacher's, 3% warmup (680 steps), cosine to 0 |
| Precision | fp32 master weights, bf16 autocast; default throughput profile (not `--throughput fast`), `compile_decoder_layers` off |
| Data and order | encoder-recap-clean-v1, seed 42 (`stream_seed_offset` 0), the sample order of every SMA-58 arm |
| Vision input | SigLIP2 NaFlex preprocessing, 16-px patches, at most 256 patches per image |
| Visual prior | the ImageNet-distilled ARM-E Stage-1 `campaign-siglip2-naflex-imagenet-10ep-arm-e-attn-copy/checkpoint-12520`, transplanted into the LM |
| Loss | CE(single) + CE(two-pass) + KL(two-pass ‖ single, teacher detached), weights 1, temperature 1, as SMA-58's S |
| Prompt contract | plain caption template, EOS terminal, no read token |
| Checkpoints | milestones at 1k, 2.5k, 5k, 10k and 22,667 steps, all returned to Azure |
| Environment | cluster `merlin` (runner seed), the `small-vlm-t214` lock (torch 2.14.1, transformers 5.19.0), 4 H100 80 GB on one node |

### Arms

| Arm | What runs | Launcher arm / config | Source |
| --- | --- | --- | --- |
| S-own (new) | Arm S whose two-pass teacher has its own norm gains and image-row connector | `n-selfdistill-own` / `exp-campaign-n-selfdistill-own` | trained here |
| S (comparator) | Arm S, shared-weight teacher | `n-selfdistill` | SMA-58, reused |
| N-dist (comparator) | native ARM-E, CE only | `n-dist` | SMA-58, reused |
| X-dist (comparator) | ARM-E tower + connector + plain LM, CE only | `x-dist` | SMA-58, reused |

One seed (42), one new training run.

### Reusing SMA-58's comparators

The fairness rule ([experiment-workflow.md](../../docs/experiment-workflow.md#results-and-figures)) puts two runs into one comparison only on the same cluster and hardware, or through a matched anchor run at the same commit and config; SMA-58 added the owner's request for same-code comparisons and therefore reran N-dist and X-dist rather than reusing E1.1's.
Here the comparators are reused without reruns, because what that rule protects holds:

- **Same cluster and hardware.** S-own runs on merlin on 4 H100 80 GB, as all of SMA-58's arms did, under the same lock and launcher profile.
- **Same code on the compared paths.** SMA-58 ran at 0c06930c; this run uses 2097989e.
    Between them, `uv.lock` and the `exp-campaign-n-dist`, `-x-dist` and `-n-selfdistill` configs are unchanged, and every model, trainer and throughput change sits behind a flag that defaults off (the repository rule that the default path stays bit-identical): the new `trainer.routed_expert_rows` lever is off, and `--throughput fast` is not used.
    The own-teacher options are the only switches this arm turns on; PR #88's tests show its train loss and single- and two-pass eval logits bitwise equal to Arm S at the start (atol 0), and the code at 2097989e is identical to the short check's commit dba84e8d.
- **A free anchor inside the run.** Because step 0 of S-own is exactly SMA-58's S, with the same init, data order and logging every step, the first logged step of the formal run (loss, `caption_single_ce`, `caption_two_pass_ce`, `caption_self_distill_kl` at step 1, all computed before any update) must reproduce SMA-58 S's step-1 values (W&B run `0vodrwf6` and its trainer log on merlin) to within 1e-4 relative.
    This checks the cluster, data order, init and forward at the new commit at no extra cost.
    If it fails, the runner stops the run, records the values in the Log and asks firstmate; the comparators would then need reruns at this commit (S, N-dist and X-dist, about 56 GPU-h by SMA-58's measured costs), which this proposal does not include.

The comparators' per-image COCO-1000 scores are committed in `experiments/2026-10-24-route-selfdistill/results/` (`n-dist-s42`, `x-dist-s42`, `n-selfdistill-s42`, and `n-selfdistill-s42-twopass` for S's teacher at every milestone), so every contrast below is paired on the same 1,000 images without re-scoring old checkpoints.

### Why the budget answers the question

SMA-58 found the S gain and the teacher deficit at this same 22,667-step horizon, so the full horizon is the only budget whose result is directly comparable.
PR #88's 2,000-step check is too short to judge the student (the single pass had not moved), which is why this run is needed at all.

### Cost

SMA-58's S trained in 6.608 h on 4 H100 (26.431 GPU-h, mean step 1.046 s).
PR #88's short check measured the own teacher's median step time at 0.7488 s against 0.7494 s for old S on the same H200, and peak memory 38.54 vs 38.49 GiB, so S-own should cost the same.

| Item | GPU-h (estimate) | Basis |
| --- | ---: | --- |
| Smoke on merlin (4 steps, three COCO-20 scores) | under 1 | SMA-58's smoke |
| S-own training | about 26.5 | SMA-58 S measured, x 1.00 step-time ratio |
| Tier A (final + 4 milestones) and five two-pass COCO-1000 scores | about 3 | one arm's share of SMA-58's about 8 GPU-h for four arms plus S's two-pass scores |
| Total | about 30 | plus 3 CPU/API judge passes |

## Run

Environment: cluster profile `merlin` ([docs/clusters/merlin.md](../../docs/clusters/merlin.md)), the verified runtime bundle built from `uv.lock` (torch 2.14.1, transformers 5.19.0), 4 H100 80 GB on one node; launch from a checkout at `commit` ([onboarding-external-agent.md](../../docs/onboarding-external-agent.md)).
The inputs are SMA-58's (the 0.6B Stage-1 checkpoint, encoder-recap-clean-v1, COCO-1000, CAPEval), already on merlin; nothing new to fetch.
Merlin has no `sbatch`: submit each command through the native scheduler with the same arguments, as for SMA-58, and record the native ids in `jobs:`.

### Smoke (before the formal run)

```bash
SMOKE=$VLM_RUNS_ROOT/2026-10-31-selfdistill-own-teacher-smoke; export VLM_EXPERIMENT=2026-10-31-selfdistill-own-teacher-smoke
VLM_ARM=n-selfdistill-own-smoke uv run --no-sync python devtools/campaign.py submit n-selfdistill-own --size 0.6b --seed 42 --mode smoke --root $SMOKE
# pass: exit 0, finite losses, peak memory under 80 GB; the log shows the self_distill_teacher group trained at the LM LR
#   and caption_single_ce, caption_two_pass_ce and a positive caption_self_distill_kl.
for PATH_ in two_pass single; do
  CHECKPOINT=$SMOKE/n-selfdistill-own/0.6b/s42/cosine-smoke/checkpoint-4 EVAL_DIR=$VLM_COCO1000 OUTPUT=$SMOKE/eval/own-$PATH_.json \
    LIMIT=20 ALLOW_UNVERIFIED_OVERLAP=1 SELF_DISTILL_PATH=$PATH_ devtools/submit.sh eval devtools/paper_heldout_eval.slurm
done
# pass: both exit 0, report self_distill_path two_pass and single, and give different NLLs.
```

### Formal run

```bash
ROOT=$VLM_RUNS_ROOT/2026-10-31-selfdistill-own-teacher; export VLM_LOG_DIR=$ROOT/logs VLM_EXPERIMENT=2026-10-31-selfdistill-own-teacher
ARM=n-selfdistill-own; RUN=$ARM-s42; OUT=$ROOT/$ARM/0.6b/s42/cosine
TRAIN=$(VLM_ARM=$RUN uv run --no-sync python devtools/campaign.py submit $ARM --size 0.6b --seed 42 --no-eval --sbatch=--parsable)
# anchor gate: compare step 1's loss, caption_single_ce, caption_two_pass_ce and caption_self_distill_kl with SMA-58 S's step 1 (see Design)
devtools/eval_tier_a.sh $OUT/checkpoint-22667 $ROOT/eval/$RUN --name 2026-10-31-selfdistill-own-teacher-$RUN --after $TRAIN
for STEP in 1000 2500 5000 10000; do devtools/eval_tier_a.sh $OUT/checkpoint-$STEP $ROOT/eval/$RUN-$STEP --milestone --after $TRAIN; done
# the own teacher's two-pass path on COCO-1000, final checkpoint and milestones (single GPU each)
for STEP in 1000 2500 5000 10000 22667; do
  CHECKPOINT=$OUT/checkpoint-$STEP EVAL_DIR=$VLM_COCO1000 ALLOW_UNVERIFIED_OVERLAP=1 \
    OUTPUT=$ROOT/eval/$RUN-twopass/coco1000-$STEP.json SELF_DISTILL_PATH=two_pass \
    devtools/submit.sh eval --dependency=afterok:$TRAIN devtools/paper_heldout_eval.slurm
done
```

## Expected outputs

- One training run under `$VLM_RUNS_ROOT/2026-10-31-selfdistill-own-teacher/n-selfdistill-own/0.6b/s42/cosine/`, with checkpoints at 1k, 2.5k, 5k, 10k and 22,667 steps, all returned to Azure without optimizer state.
- Tier-A results per checkpoint under `eval/n-selfdistill-own-s42[-<step>]/` (COCO-1000 `coco1000.json` of the single pass; CAPEval at the final checkpoint), and the two-pass COCO-1000 scores under `eval/n-selfdistill-own-s42-twopass/`, collected into `results/`.
- Trainer logs with `step_time_s`, `peak_memory_allocated_gib`, `caption_single_ce`, `caption_two_pass_ce` and `caption_self_distill_kl`.

## Evaluation plan

### Readouts

| Readout | How |
| --- | --- |
| **Primary:** COCO-1000 caption-token NLL of S-own's single pass (EOS excluded) at the final checkpoint, 22,667 steps | tier A; paired against S's single pass and N-dist |
| Teacher: COCO-1000 caption NLL of S-own's two-pass path at the final checkpoint | `SELF_DISTILL_PATH=two_pass devtools/paper_heldout_eval.slurm`; paired against X-dist and S's two-pass path |
| Fraction of G closed: (N-dist - S-own single) / G, G = 0.29714 | from the primary metric |
| Single- and two-pass curves at 1k, 2.5k, 5k, 10k (diagnostic, no checkpoint selection) | the same scorers on the milestones, against SMA-58's milestone scores |
| Shuffled and blank gaps, CAPEval C and P (three judge passes) | tier A, final checkpoint; secondary |
| Step time, peak memory, training GPU-h | trainer log |

### Decision rule

Fixed before launch.
Noise yardstick, as in SMA-58: the E1.1 0.6B within-arm seed spread of the primary metric, 0.0059 nats for the distilled pair (owner-confirmed, SMA-23).
A difference counts when its paired image-level 95% CI (10,000 draws, seed 20261014, identical 1,000 keys and token counts) excludes zero and it exceeds twice that spread (0.012 nats); between one and two spreads it is unresolved.
All contrasts use the final checkpoint; S-own's run is one seed against single-seed comparators, so the intervals do not include training-seed variation.

Let D = NLL(S-own single) - NLL(S single) and T = NLL(S-own two-pass) - NLL(X-dist).

| Outcome | What it changes next |
| --- | --- |
| S-own's single pass closes at least half of G (NLL at most 4.71417, N-dist - G/2) | Native stays single-pass with the second pass as a training-time device; next, S-own at 1.7B and stacked with the best native levers |
| D counts (S-own single better than S single) but less than half of G is closed, and the teacher is within 0.03 of X-dist (T at most +0.03) | The teacher is now good and distillation is the bottleneck; next, a stronger or longer KL schedule on S-own |
| D counts but less than half of G is closed, and the teacher is still more than 0.03 worse than X-dist | Teacher quality still limits the student; next, more teacher-only capacity (for example own attention adapters), a captain decision |
| D does not count, and the teacher improves on S's teacher by a counting amount | A better teacher alone does not transfer through this KL; next, a stronger KL schedule, or stop the self-distillation line, a captain decision |
| D does not count, and the teacher does not improve on S's teacher by a counting amount | The short check's teacher gain did not survive the full horizon; norms and a connector do not fix the shared-weight teacher; stop this line |
| D counts the other way (S-own single worse than S single) | The own teacher hurts the student; drop it |

## Results

The own-norm/connector teacher produces a counting improvement in the native single pass over SMA-58 S: -0.01414 nats (paired 95% CI [-0.02163, -0.00733]). It closes 18.1% of G, below the prespecified half-gap threshold. The teacher is still +0.09305 nats worse than X-dist; the fixed rule identifies teacher quality as the remaining limit.

| Readout | Value | Paired 95% CI / scope |
| --- | ---: | --- |
| Single-pass COCO-1000 NLL, EOS excluded | 4.80887 | final checkpoint |
| Own single minus SMA-58 S | -0.01414 | [-0.02163, -0.00733] |
| Own single minus N-dist | -0.05386 | [-0.06822, -0.03945] |
| Own two-pass COCO-1000 NLL | 4.65865 | same final checkpoint |
| Own teacher minus X-dist | +0.09305 | [+0.07871, +0.10763] |
| Own teacher minus shared S teacher | +0.00197 | [-0.00332, +0.00718], does not count |
| CAPEval C (%), mean of three passes | 42.97361 | [40.43229, 45.60688], two-level |
| CAPEval P (%), mean of three passes | 39.59038 | [36.81775, 42.38000], two-level |
| Mean step time / peak memory | 1.0262 s / 41.457 GiB | 22,667 public finite metric rows |
| Training / allocated GPU-hours | 25.957 / 26.742 | original 4 H100 run on merlin |

[Full Tier-A statistics and intervals](results/n-selfdistill-own-s42/tier_a.json), [paired comparisons and diagnostic learning curves](results/analysis.json), [complete closeout bindings](setup/evidence/results-ready-20261106/closeout.json). Every COCO comparison uses the identical 1,000 image keys/token counts, 10,000 paired bootstrap draws and seed 20261014. The single training seed is 42; intervals do not include training-seed variation. The COCO decision uses the prescribed 0.012-nat counting threshold and final checkpoint, not checkpoint selection. CAPEval follows the official pinned judge/parser and original sampling protocol.

Caption diagnostics are secondary: 44/300 captions meet the fixed repeated-12-gram heuristic and 31/300 meet the re-tokenized length-cap heuristic (>=2037 tokens). The original greedy decoding, 2048-token cap and judge protocol are unchanged; no recaptioning or selective exclusions.

![Full public training curves](figures/training-curves.svg)

![Prescribed held-out learning curves](figures/learning-curves.svg)

Training traces are descriptive; the held-out curves use the prescribed checkpoints, with all decision rules applied at step 22,667. [Figure source and data bindings](setup/evidence/results-ready-20261106/figures/).

All final Tier-A components (COCO/ReCap, POPE 9000, SugarCrepe 7511, ImageNet 1000, geometry 1000 pairs, centroid 5000 train/5000 validation, captions and three judge passes), four milestone suites, and five two-pass COCO scores are verified. The reference-path-only labelled audits are retained; they did not repeat training or scoring and do not replace live training guards.

[Fetchable checkpoint record](results/n-selfdistill-own-s42/checkpoints.json) contains all five required steps (1000, 2500, 5000, 10000, 22667), without optimizer state: 50 files / 15,591,678,331 bytes. Original checkpoint names, sizes and SHA values match the frozen manifests and full worker verification, with Azure full readback or an existing readback-bound verified SHA. The original outputs and checkpoints remain preserved until captain confirmation.

Technical closeout is complete. Scientific acceptance and whether to pursue additional teacher-only capacity or stop this branch remain the captain's decision; no follow-on arm, seed or experiment is launched.

<!-- seed-verified-wandb-and-readout-20261106 -->

[W&B group](https://wandb.ai/leonardo666-tsinghua-university/small-vlm/groups/2026-10-31-selfdistill-own-teacher/workspace) · [n-selfdistill-own](https://wandb.ai/leonardo666-tsinghua-university/small-vlm/runs/7cyw5xc1). The original offline runs were uploaded and their final step, code identity, canonical name and group read back. [Upload and source-SHA receipts](setup/evidence/results-ready-20261106/wandb/). The uploader used an isolated transfer-node environment matching W&B 0.28.1; the training environment and outputs were unchanged.

| Arm | CAPEval C contrast vs n-selfdistill (pp, paired 95% CI) | CAPEval P contrast (pp, paired 95% CI) |
| --- | --- | --- |
| `n-selfdistill-own` | +1.9891 [-0.3203, +4.3169] | -1.7352 [-4.2968, +0.7880] |

CAPEval contrasts use the prescribed paired two-level image/pass bootstrap; point estimates and intervals are percentages / percentage points, not fractions. They are secondary readouts, not the COCO NLL decision criterion.

## Log

- 2026-10-31: proposed by firstmate (svlm-selfdistill-v2-exp) as SMA-59, following SMA-58's decision rule, which the owner agreed to try on 2026-10-30.
    Code: https://github.com/leo1oel/small-vlm/pull/88 (merged as 2097989e; identical to its short-check commit dba84e8d).
    Evidence at that code, from PR #88: `tests/test_route_selfdistill.py` 33 passed on a Tillicum MIG slice; full suite 1685 passed, 3 skipped, 1 failed (`test_eval_tier_a_workers.py::test_captions_do_not_depend_on_the_worker_count`, a cuDNN `SUBLIBRARY_LOADING_FAILED` that fails the same way on `origin/main` 15fede58); lint passed.
    The 2,000-step short check on 1 H200 (old S vs S-own, same sample order) exited cleanly at 0.7488 s median step time and 38.54 GiB peak; its COCO-1000 scores are in the PR #88 body.
    No formal run was launched on Tillicum. The seed runner runs the smoke above on merlin before the formal run.

- 2026-10-31: approved. The captain's issue SMA-59 moved to Approved in Linear (by firstmate under the owner's one-time instruction of 2026-10-30); `sync` copied it onto the PR as `exp:approved` and recorded the PR head 8eed62e5a59cff2981d6d1a2125961521b8ce322 as `commit:`. The seed runner launches from a checkout at that commit, smoke first.

- 2026-11-04 (runner seed): owner requested all approved arms in parallel without an additional GPU concurrency cap. Launched the prescribed four-step smoke jobs from the unchanged approved scientific commit `8eed62e5a59cff2981d6d1a2125961521b8ce322`, default throughput, seed 42, 4 H100 per job, 4 GPU x GA2 x 8000 tokens and the full 22,667-step schedule. SMA-61 X-dist is its prescribed smoke anchor, not an additional formal arm. The unsubmitted sequential a01 package was superseded before any native submission.
    - `n-selfdistill-own`: native job `46c52a01499a76a8`, submitted 2026-11-04T04:59:56.808007+00:00.
    - [Frozen operational package](setup/merlin-a02-parallel/README.md), [submission receipts](setup/merlin-a02-parallel/evidence/submissions.json), and [deployment evidence](setup/merlin-a02-parallel/evidence/parallel-deployment.json). Runtime/model inputs stage locally under a single bounded worker lock; the corpus uses the previously fully SHA-verified shared copy with strict consumer identity checks. No corpus is copied on GPU allocations.
    - Individual failures stop and are reported; independent arms may continue under the owner instruction. A failed shared comparator blocks its dependent comparisons. Local smoke passes alone do not authorize formal training: cross-job anchors and the prescribed score/probe checks remain required. No formal run or scientific result is claimed.

### 2026-11-04: parallel smoke attempts stopped by the runner log reader

All 1 submitted smoke jobs reached their training phase after input and hardware validation, then exited with public `nonnumeric-training-record` receipts (wrapper exit 2). The full public files were copied with byte-count and SHA256 verification; [the summary](setup/evidence/smoke-observer-failure-20261104/summary.json) links their identities. No checkpoint-4 completion marker or trainer state is present, no full-precision step-1 values were captured, and no smoke evaluation/anchor is accepted. Formal submissions: **0**. These terminal jobs are excluded from further native polling; a platform allocation-release time is not inferred from the worker receipts.

| Arm | Native smoke job | Worker terminal time (UTC) |
| --- | --- | --- |
| n-selfdistill-own | `46c52a01499a76a8` | 2026-11-04T05:16:51.137172+00:00 |

The runner adapter is responsible for this technical failure. Its numeric-only parser rejected the pinned Transformers callbacks' four-significant-digit strings; the CPU fixtures missed that real callback representation. The [diagnosis](setup/evidence/smoke-observer-failure-20261104/numeric-log-format-diagnosis.json) binds the runtime source SHA and shows why converting the strings back to floats cannot establish the 1e-4 relative anchors. Historical baseline rounding examples are explicitly not measurements of these new arms. No model divergence, grad spike, router collapse, or anchor disagreement has been demonstrated.

The [review-only remedy](setup/public-metrics-proposal/README.md) includes an opt-in, rank-zero full-precision public export and a matching reader, with 12 passing CPU protocol fixtures and clean patch checks at all three approved commits. It is **not applied or deployed**. The hook would touch `devtools/train_campaign.py`, so under onboarding step 11 / AGENTS.md the runner requests approval of that code identity (or explicit approval of an observation-only adapter alternative) and fresh smoke attempts. All existing launch trees, configs, outputs, and checkpoints remain preserved; no core change, consumed-controller replay, new GPU retry, or formal submission was made.

### 2026-11-04: owner-approved full-precision observation recovery

[Firstmate's copy of the owner's approval](https://github.com/leo1oel/small-vlm/pull/89#issuecomment-6628406463) authorizes the exact proposed opt-in, rank-zero public-metric export and matching reader, and fresh prescribed smokes in parallel. Scientific base remains `8eed62e5a59cff2981d6d1a2125961521b8ce322`; the executable code identity is **`e044761943e8bc92b081e09553004f950028c10f`**, adding only `devtools/train_campaign.py`'s approved hook and `devtools/public_training_metrics.py` (patch SHA256 `d41a1999517cff14afb27285e761fd69e7c6c60d2d544985aab02b3aa52f8476`). The frozen launch checkout is `/mnt/bn/tiktok-mm-5/aiic/users/liushuai/small-vlm-launch-pr89-metrics-a01`; [code identity and source pins](setup/merlin-metrics-a01/evidence/code-identity.json) and [verified deployment](setup/merlin-metrics-a01/evidence/code-deployment.json).

The fresh [metrics-a01 operational package](setup/merlin-metrics-a01/README.md) retains every original arm, seed 42, default throughput profile, batch, horizon, scientific parameter and anchor tolerance. Runtime/model caches and the full-SHA-verified shared corpus keep their original identities. Console width/color are operational presentation settings, to prevent Rich wrapping fixed startup facts across lines. The approved hook and reader were tested against the actual pinned Transformers callback and Rich 14.1.0 output, alongside existing safety, integrity and one-shot fixtures: **46 CPU tests passed**, no real scheduler calls in those tests.

The owner explicitly replaces the experiment-wide completion barrier with per-arm release: submit a formal arm when its own completed smoke, anchor and evaluation gates pass. Text-KV still requires SEP's immutable step-1 row; routed arms still require the prescribed five-arm step-1 comparison and the X-dist step-1 comparator. These comparisons wait for the required public rows, not all other arms' completed evaluations. Failed arms are reported and held individually; there are no extra arms/seeds or automatic retries. The prior failures remain in the preceding Log and their original outputs are retained.

Fresh one-shot smoke submissions (all seed 42 / 4 H100; previous failed job IDs are retained in the earlier Log):

| Arm | Native job | Submitted UTC |
| --- | --- | --- |
| n-selfdistill-own | `3ad2acacf197a679` | 2026-11-04T14:37:36.744043+00:00 |

No formal run was submitted by this smoke launch. The [native submission receipts](setup/merlin-metrics-a01/evidence/submissions.json) bind each config, manifest and code SHA.

### 2026-11-04: checkpoint-4 completed; live observation gate failed

The fresh metrics-a01 smoke workers are all terminal with wrapper exit 2 after their training children exited 0. Each saved a complete step-4/world-4 checkpoint, but the runner captured **zero** public full-precision metric rows and failed its `public metric stream incomplete` assertion. The prescribed smoke scores/captions/probes did not start. Formal submissions: **0**. [Full public evidence and post-hoc audit](setup/evidence/smoke-metrics-a01/summary.json). Terminal jobs are excluded from further native polling; allocation-release time is not inferred.

| Arm | Native smoke | Step-1 loss (checkpoint) | Peak GiB | Worker terminal UTC |
| --- | --- | ---: | ---: | --- |
| n-selfdistill-own | `3ad2acacf197a679` | 32.089149475098 | 40.059931 | 2026-11-04T14:56:36.094676+00:00 |

All checkpoint metrics are finite, all peak-memory checks are under 80 GiB, and the original startup/config/precision checks pass in the separately labelled post-hoc audit. The total loss, single CE, two-pass CE and KL exactly match the four SMA-58 step-1 anchors. These saved values do not establish a working live guard or completed smoke evaluation, so no smoke/formal gate is accepted.

This is a runner observation defect. The initial CPU tests exercised PrinterCallback and Rich startup formatting but missed ProgressCallback with merged stdout/stderr and LF-only framing. [The pinned-callback CPU reproduction](setup/evidence/smoke-metrics-a01/diagnosis/progress-framing-reproduction.json) emits four full-precision records but the reader accepts zero; `TQDM_DISABLE=1` before Python starts gives [4/4 exact records through the unchanged reader](setup/evidence/smoke-metrics-a01/diagnosis/progress-framing-display-fix.json). The actual private stream remains unread, so its prefix is not asserted as directly observed. No divergence, non-finite loss, anchor mismatch or router collapse is evidenced by these four-step checkpoints.

Following the owner's explicit failed-gate stop instruction, all affected arms are held. [Concrete recovery choice](setup/metric-framing-recovery/README.md): prefer accepting the SHA-bound post-hoc four-step audit and running only missing smoke evaluations/probes, then per-arm formal release with the display-only fix; otherwise authorize fresh smokes. The [prepared formal source package](setup/merlin-metrics-formal-a01/README.md) has zero configs/submissions and is protected by STOP. Its source checks passed before the smoke outcome, which did not grant permission to submit. The existing failed attempts, frozen code and checkpoint-4 outputs remain preserved; no hot edit, controller replay or new GPU retry occurred after these terminal outcomes.

### 2026-11-05 SGT: owner accepts the retained smoke audit; missing-only evaluations

[Owner decision via firstmate](https://github.com/leo1oel/small-vlm/pull/89#issuecomment-6635535334) accepts the labelled post-hoc checkpoint-4 audit and authorizes only the missing prescribed evaluations/probes, followed by independent per-arm formal release. The approved executable head remains `e044761943e8bc92b081e09553004f950028c10f`; the scientific base and all settings remain unchanged. The old failed receipts and held packages remain intact. No smoke optimizer steps are rerun.

The [fresh recovery package](setup/merlin-recovery-a01/README.md) sets `TQDM_DISABLE=1` before Python starts and preserves the approved hook/reader. Checkpoint weights, tokenizer/chat template and configuration stage once to actual worker-local disk with source-stream and local SHA checks; optimizer state and the corpus are not copied. 33 CPU integrity, gate and one-shot fixtures passed. Each evaluation uses 1 H100 / 16 CPUs; each eligible formal arm uses its unchanged 4-H100 recipe. Runtime/input manifests and the global staging lock retain their original identity.

| Arm | Native evaluation job | Submitted UTC |
| --- | --- | --- |
| n-selfdistill-own | `138ac35121178e8d` | 2026-11-04T16:27:09.396657+00:00 |

[Submission and source evidence](setup/merlin-recovery-a01/evidence/evaluation-submissions.json). All listed recovery-a01 jobs subsequently reached native terminal failure before any worker receipt or evaluation output; the resource correction is documented below. The original failed smoke job IDs remain in the preceding Log. Observation-only runner fixes may proceed under the owner’s direct instruction, with scientific settings and tolerances unchanged.

### 2026-11-05 SGT: correct the single-GPU evaluation resource ratio

All recovery-a01 evaluation jobs are native-terminal failed; no worker directory, model evaluation or formal training started. A read-only view of PR89's Merlin run information identifies exit `-80002`: the CPU/memory request exceeds the machine limit for the GPU count. The common request was 1 H100 / 16 CPU / 128000 MiB. This exact exit code was inspected for PR89 only; the other jobs used the same shape and have independently recorded native failure and absent worker receipts. [Diagnosis and terminal evidence](setup/merlin-recovery-a01/evidence/resource-failure-diagnosis.json). No private logs were opened.

The fresh [recovery-a02 package](setup/merlin-recovery-a02/README.md) uses the previously successful 1 H100 / 8 CPU / 128000 MiB evaluation shape. Nine mocked one-shot submission tests pass, including rejection of the failed CPU shape; deployed bytes and all 13 configs passed verification. The evaluation worker, approved scientific code and metrics hook/reader are byte-identical to recovery-a01. Formal resources remain 4 H100 / 32 CPU. Old jobs and frozen launch packages are retained and never replayed.

Replacement native jobs (one-shot submissions, seed/settings unchanged):

| Arm | Native evaluation/probe ID | Submitted UTC |
| --- | --- | --- |
| n-selfdistill-own | `de130c2b8fffb2e8` | 2026-11-04T16:43:41.915610+00:00 |

[Replacement receipts](setup/merlin-recovery-a02/evidence/evaluation-submissions.json). The first corrected allocation, SMA-59, produced its worker start receipt at 16:46:14 UTC, establishing that the corrected shape reaches the worker. Every formal release still requires its own completed prescribed evaluations and original anchor/probe gates.

### 2026-11-05 SGT: per-arm recovery gates passed; formal training released

<!-- seed-formal-release-pr89-count1 -->

The owner-approved labelled checkpoint-4 audit is accepted together with the completed missing-only evaluation receipts. The executable head remains `e044761943e8bc92b081e09553004f950028c10f`; original arms, seed 42, default throughput, 22,667-step horizon, 4 GPU x GA2 x 8,000-token batch, LR and tolerances are unchanged. `TQDM_DISABLE=1` and the approved hook/reader are enabled before the training child starts. The actual-worker synthetic callback/reader fixture must pass before any optimizer step; the original failed smoke receipts are preserved.

| Arm | Native formal job | Submitted UTC | Gate / public evaluation evidence |
| --- | --- | --- | --- |
| n-selfdistill-own | `982171257eeed557` | 2026-11-04T17:04:59.595798+00:00 | [Release gate](setup/merlin-recovery-a02/gates/n-selfdistill-own-r02.json), [evaluation completion](setup/evidence/recovery-a02/n-selfdistill-own/worker/completion.json) |

[Formal native/config receipts](setup/merlin-recovery-a02/evidence/formal-submissions.json). Each arm was submitted only after its own gate passed, without waiting for unrelated arms. Submission does not establish training progress or scientific acceptance. The worker preserves the finite/gradient/router guards and stops the affected arm on a violation; no extra arm, seed or smoke-training replay is included.

The formal worker now has **live full-precision step-1 evidence**, after its actual-runtime callback/reader fixture passed (4 synthetic rows, zero optimizer/model steps). [The four anchor comparisons](setup/evidence/formal-start/n-selfdistill-own/train-n-selfdistill-own-step1.json) all have relative error **0**: loss 32.089149475097656, single CE 11.711012840270996, two-pass CE 12.357720375061035 and KL 8.019526481628418. [SHA-verified public startup evidence](setup/evidence/formal-start/n-selfdistill-own/transfer.json). This establishes actual formal optimizer progress and working observation at startup; it does not retroactively turn the old smoke into live-guard evidence or establish full-run success.

### 2026-11-05: formal training completion and prescribed gradient stops

<!-- seed-formal-outcome-20261105-pr89 -->

The formal worker is terminal. Its executable head remains `e044761943e8bc92b081e09553004f950028c10f`; arms, seed 42, settings and thresholds were not changed. [Full public receipts, metric streams and independent audits](setup/evidence/formal-outcomes-20261105/summary.json) were transferred with complete byte and SHA256 checks. Private logs were not opened; terminal jobs were removed from native polling. Worker completion does not independently prove the platform allocation-release time.

| Arm | Native job | Outcome / gate step | Worker terminal UTC |
| --- | --- | --- | --- |
| n-selfdistill-own | `982171257eeed557` | Completed 22,667 | 2026-11-04T23:49:18.787737+00:00 |

The completed arm has 22,667 sequential finite public metric rows, a passed training-verification receipt, final trainer-state SHA agreement, and verified checkpoint-completion markers at 1k, 2.5k, 5k, 10k and 22,667 (world 4). Final weights and all outputs are retained. These checks establish technical training completion, not the held-out result.

The canonical formal evaluation/probe directories contain no JSON results in the current inventory. Final evaluation and required checkpoint return remain outstanding. The experiment remains `running` for this unfinished work and is not marked results-ready or scientifically accepted.

### 2026-11-06: owner-authorized closeout and recovery

<!-- seed-closeout-launch-20261106-pr89 -->

The owner directly requested completion of all prescribed held-out evaluations, probes and checkpoint returns for the five completed arms across SMA-59/60/61. No extra seeds or arms are added. The executable code and the spec's scientific `commit` are unchanged. [Frozen native closeout adapter and source pins](setup/merlin-closeout-a01/README.md); [SHA-verified deployment](setup/merlin-closeout-a01/deployment.json); [one-shot native submissions](setup/merlin-closeout-a01/evidence/submissions.json).


Final Tier A is split into the original `scores` and `captions` parts; each milestone uses the original full COCO-1000/ReCap-256/centroid measurements and 256-pair geometry. Tier-A item parallelism uses the approved implementation with eight workers on one H100. All caption decoding remains greedy/MATH with a 2048-token cap. CPU return jobs verify every required 1k/2.5k/5k/10k/final checkpoint without optimizer, including full SHA readback from Azure. CPU judge configs remain unsubmitted until their own 300-caption gate passes, then run the original three independent judge passes.

| Part | Arm | Step | Native job |
| --- | --- | ---: | --- |
| scores | n-selfdistill-own | 22667 | `ea20c20c09d34c70` |
| captions | n-selfdistill-own | 22667 | `64d8c88ea386c31c` |
| return | n-selfdistill-own | 22667 | `ab291082cb9cc382` |
| two-pass | n-selfdistill-own | 1000 | `19f6134e30878840` |
| two-pass | n-selfdistill-own | 10000 | `85df36eed50e786d` |
| two-pass | n-selfdistill-own | 22667 | `395ca0bbc4e8c6be` |
| two-pass | n-selfdistill-own | 2500 | `388f58128a8b2f67` |
| two-pass | n-selfdistill-own | 5000 | `9184ec9af77b1ee7` |
| milestone | n-selfdistill-own | 1000 | `9d65034e60ce2fe7` |
| milestone | n-selfdistill-own | 10000 | `13a94147a102f317` |
| milestone | n-selfdistill-own | 2500 | `a2ca306818ae0e0d` |
| milestone | n-selfdistill-own | 5000 | `1423e341695a126b` |

Checkpoints were inventoried read-only; their complete byte/SHA verification occurs on each actual worker before use. Runtime/model caches retain the existing lock, bounded readers, atomic publication and strict identity reuse. No GPU job copies the training corpus. Private logs remain unread; no old terminal job is polled or relaunched and no recurring monitor was installed. All results and original checkpoints remain retained pending captain confirmation.

### 2026-11-06: recover the output-only comparator path without rescoring

<!-- seed-closeout-reference-audit-20261106 -->

The final two-pass COCO-1000 science child exited **0** at 2026-11-05T19:05:56Z. Its wrapper then failed with `FileNotFoundError` while checking the reference key set: the frozen PR89 checkout does not contain SMA-58's later committed result directory. The original failed completion and all output bytes remain preserved. This is an output-validation defect, not a training or scoring failure.

The fresh [observation-only audit](setup/closeout-reference-audit-a01/README.md) reruns the original result gate against the identical committed X-dist reference in the unchanged PR94 checkout, bound to SHA256 `d61ff5def3a7e50a177e5068d31e39b68e9feec426ad05e1f89dfacfa06e848c`. It requires the exact terminal error/phase, science exit 0, original code/source pins and fully verified checkpoint cache; nine CPU positive/negative fixtures passed. [Deployment](setup/closeout-reference-audit-a01/deployment.json), [accepted post-hoc gate](setup/evidence/closeout-a01/two-pass-n-selfdistill-own-22667-a01/worker/evaluation-gate-recovery.json), [byte/SHA transfer](setup/evidence/closeout-a01/two-pass-n-selfdistill-own-22667-a01/transfer.json).

The [final two-pass result](results/n-selfdistill-own-s42-twopass/coco1000-22667.json.gz) contains all 1,000 images, the prescribed two-pass path, bf16/MATH and the expected checkpoint identity. No GPU scoring, smoke, training or frozen-package edit was repeated. The same narrowly scoped audit may accept other completed PR89 scores only when their own original receipts establish this exact post-evaluation defect. Final single-pass comparison, the remaining milestones, CAPEval and verified checkpoint return remain pending; no scientific acceptance or follow-on experiment is implied.

### 2026-11-06: preserve completed scores and submit only missing tails

<!-- seed-score-tail-recovery-20261106 -->

The original final-score children exited 1 after completing COCO-1000 and ReCap-256. Public phase/timing receipts, input-manifest inspection and a CPU reproduction identify an input mapping defect: POPE and SugarCrepe are absent from the local model/eval cache, but are present in the SHA-verified shared corpus. The private exception text and private logs were not read. [Diagnosis and five-arm CPU audit](setup/score-prefix-audit-a01/README.md). The SHA-bound prefix gates accept only the completed COCO/ReCap outputs; the original failed completion receipts remain unchanged.

The fresh [missing-only package](setup/merlin-score-tail-a02/README.md) points likelihood to those same verified shared datasets and runs only the approved likelihood suite and geometry/centroid commands. Twelve CPU contract/sanitization fixtures per package and the shell check passed; the original launcher preamble, checkpoint, dataset identities, model code, sample counts, precision and eight-worker profile are unchanged. [Deployment](setup/merlin-score-tail-a02/deployment.json), [native submissions](setup/merlin-score-tail-a02/evidence/submissions.json), [launcher equivalence](setup/evidence/score-tail-recovery-20261106/launcher-equivalence.json). No completed score, smoke or training is repeated.

Every completed arm's 300-caption/2048-token gate passed before its three-pass CPU judge submission. Checkpoint-return jobs retain the originals and still require full Azure SHA readback. New native jobs:

| Part | Arm | Native job ID |
| --- | --- | --- |
| judge | n-selfdistill-own | `74955021cb789eee` |
| likelihood | n-selfdistill-own | `9fca665e2635b731` |
| geometry | n-selfdistill-own | `469620c41761247d` |

All five prescribed two-pass and four milestone outputs passed the previously recorded reference-path-only post-hoc audit; no scoring was repeated. The primary readout above triggers the stated teacher-capacity decision while the already approved closeout work continues.

### 2026-11-06: complete official CAPEval inputs and recover CPU judging

<!-- seed-judge-input-recovery-20261106 -->

The original judge children exited 1 without writing any result files. Public manifest inspection found that the local image-only cache omitted the 45 official CAPEval Python modules and `gt_caption.jsonl`; the complete official input remains available at the pinned benchmark source. This is an operational diagnosis from public receipts and source/manifest checks; private exception text and logs were not read. [Original terminal evidence](setup/evidence/judge-input-recovery-20261106/).

The [fresh CPU-only package](setup/merlin-judge-input-a02/README.md) stages all 347 files / 125,181,180 bytes with full SHA verification and strict local-cache reuse. The 45 Python files also match official commit `4097b9c8f246609b426f14791caf9f74e7e44657`. It checks the official imports/GT before loading credentials in memory or making API requests. Only value-free public stage/error receipts were added. The scientific executable commit, completed captions, three judge passes, eight API workers, 300 images / 14,965 items, token limits, retries and zero-error acceptance remain unchanged. No GPU/caption rerun and no original-output mutation. Twelve CPU fixtures passed without real API, credential or scheduler calls. [Source verification](setup/merlin-judge-input-a02/judge-source-validation.json), [deployment](setup/merlin-judge-input-a02/deployment.json), [submissions](setup/merlin-judge-input-a02/evidence/submissions.json).

| Arm | New CPU judge ID | Original terminal ID |
| --- | --- | --- |
| `n-selfdistill-own` | `d8936d1bcc4ac366` | `74955021cb789eee` |

All completion, error-free verdict coverage and Azure readback gates remain required before closeout. The published primary results and outstanding scientific decisions are unchanged.

### 2026-11-06: prescribed results and checkpoint return verified

<!-- seed-results-ready-20261106 -->

All required component gates and SHA transfers passed. Completed native work remains in `jobs`; superseded failed wrappers are retained in [historical terminal jobs](setup/evidence/results-ready-20261106/historical-terminal-jobs.json) and their original Log/evidence. The scientific base and approved observation-hook executable identity are unchanged. [Final closeout](setup/evidence/results-ready-20261106/closeout.json). No main push, merge, approval-label change, original-output deletion, or follow-on run.
