---
id: 2026-11-05-selfdistill-reader-stack
title: S-own stacked with the separate-source readers (R-SEP, R-TKV) at 0.6B
# proposed -> approved -> running -> results -> done, or abandoned (docs/experiment-workflow.md)
status: proposed
owner: firstmate (svlm-reader-selfdistill-stack)
# The agent that launches it once approved. The runner:<name> label on the Linear issue wins over this field; empty means tillicum, the captain's own agent (docs/experiment-workflow.md#runners).
runner: seed
question: On the 0.6B campaign recipe, does S-own's self-distillation stacked with the R-SEP or R-TKV reader lower COCO-1000 single-pass caption NLL below both of its parents by a counting amount, and does either stack reach half of the native-to-tower gap?
pr: https://github.com/leo1oel/small-vlm/pull/97
# Linear issue (e.g. SMA-12) where the captain discusses and approves; `new --from-linear`, `new --create-linear` or `link` fills it.
linear: SMA-63
# Becomes exp/sma-12-2026-11-05-selfdistill-reader-stack when linked, so Linear's GitHub integration links the PR.
branch: exp/sma-63-2026-11-05-selfdistill-reader-stack
# Full SHA the jobs run, recorded at approval. Later commits may only touch experiments/.
commit:
config: exp-campaign-n-selfdistill-own-sep, exp-campaign-n-selfdistill-own-text-kv (the model file follows --size)
launcher: uv run --no-sync python devtools/campaign.py submit <arm> --size 0.6b --seed 42 --no-eval [--mode smoke|full], then devtools/eval_tier_a.sh per checkpoint and SELF_DISTILL_PATH=two_pass devtools/paper_heldout_eval.slurm
# The cluster profile the jobs run on (docs/clusters/<name>.md); required once launched.
cluster:
# Absolute path on the runner's cluster, normally $VLM_RUNS_ROOT/<id>.
output_root: $VLM_RUNS_ROOT/2026-11-05-selfdistill-reader-stack
gpu_budget: 2 jobs x 4 GPUs x about 8.4-9.4 h, about 71 GPU-h for training (one seed per arm), plus smoke (about 1 GPU-h), tier-A and two-pass evaluation (about 6 GPU-h) and 6 judge passes
# The Slurm jobs (or, off Slurm, launch ids) whose completion finishes the run; move superseded jobs to the Log.
jobs: []
#  - {id: 123456, arm: baseline, kind: train}
result: # one line, filled at the results stage
# The TL;DR `sync` keeps at the top of the Linear issue, in plain words a researcher reads in 15 seconds: numbers with their interval, no job ids or internal arm names (docs/experiment-workflow.md#the-tldr).
# question defaults to the question above; fill answer and meaning with the results; needs_decision names the decision the captain must make (sync labels the issue needs-decision while it is set) and is emptied once decided.
# progress and eta extend the Status line while it runs (sync counts Slurm jobs itself); setup is the key configuration at a glance, one row per setting.
tldr:
  question: Self-distillation from an own-norm teacher and a separate text-to-image reader each closed about a sixth of the 0.297-nat caption gap between the native model and the separate-tower model; do they add up when one native model has both?
  answer:
  meaning:
  needs_decision:
  progress:
  eta:
  setup:
    Arms: two stacked native models, each the self-distilled native with its own teacher norms and connector whose single pass reads the image through one of the two counting readers (separate text and image softmaxes, or the same reading through the text keys and values); compared with SMA-58's native and separate-tower baselines, SMA-59's self-distilled native and SMA-60's two reader arms from the same cluster
    Model: Qwen3-0.6B, fully trainable, ImageNet-distilled ARM-E Stage-1 prior; the reader adds 58.7M parameters and the teacher 2.2M (training only)
    Data: encoder-recap-clean-v1, the same sample order as SMA-58, SMA-59 and SMA-60
    Steps x batch: 22,667 steps x 64k tokens (about 1.28M captions)
    LR schedule: 2e-5 for every group, 3% warmup, cosine to 0
    Precision: fp32 master weights, bf16 autocast
    Seeds: 42 (one run per arm)
    Compute: seed cluster (merlin), 4 H100 per run, about 71 GPU-h training plus about 7 GPU-h smoke and evaluation
# Checkpoints the runner uploads to Azure for later analysis (devtools/checkpoint_return.py): always the final one of every run, plus these steps; optimizer: true adds optimizer and resume state.
return_checkpoints: {steps: [1000, 2500, 5000, 10000], optimizer: false}
# W&B (project small-vlm, group = id; runs are named <id>/<arm>): `experiments.py wandb <id>` and `sync` fill runs with each arm's run URL; report is an optional W&B report URL.
wandb:
  runs: {}
  report:
---

# S-own stacked with the separate-source readers (R-SEP, R-TKV) at 0.6B

Runs on the external cluster (runner `seed`, cluster `merlin`), as SMA-58, SMA-59 and SMA-60 did; the Linear issue carries `runner:seed`.
This PR adds the code that lets the two compose (behind config, default paths unchanged), the two arm configs and launcher entries, their tests, and this spec.

## Question and hypothesis

The captain's instruction (2026-11-05), approving firstmate's recommendation to stop SMA-59's teacher-capacity branch and stack the reader with self-distillation instead: "好的, 按你推荐的来, 用正常的 claude 账号".

At the final checkpoint (22,667 steps, seed 42, merlin, COCO-1000 caption-token NLL, EOS excluded):

| Model | Source | COCO NLL | Contrast vs N-dist, paired 95% CI | Share of G |
| --- | --- | ---: | --- | ---: |
| N-dist | SMA-58 | 4.86274 | | |
| X-dist | SMA-58 | 4.56560 | -0.29714 [-0.32731, -0.26646], the gap G | 100% |
| S-own, single pass | SMA-59 | 4.80887 | -0.05386 [-0.06822, -0.03945] | 18.1% |
| R-SEP | SMA-60 | 4.81054 | -0.05219 [-0.07004, -0.03481] | 17.6% |
| R-TKV | SMA-60 | 4.81490 | -0.04784 [-0.06511, -0.03059] | 16.1% |

S-own's two-pass teacher stayed +0.09305 [+0.07871, +0.10763] above X-dist, and SMA-59's rule read that as teacher quality limiting the student; the captain chose to stop adding teacher capacity.
R-SEP and R-TKV both met SMA-60's secondary-lever rule (counting NLL gain with a rising shuffled gap) and raised CAPEval P by +3.74 [+0.94, +6.52] and +3.04 [+0.23, +5.85] points.
The two levers act in different places: the reader changes how the single pass's text reads the image rows, which is all inference runs, while S-own changes the training-time target.
So they may add up.

The question is whether a native model that has both beats each of its parents by a counting amount.
If the two effects simply added, the stacks would land at 4.75667 (R-SEP) and 4.76103 (R-TKV), about 35% of G, still short of the half-gap bar 4.71417.
Expected: each stack beats both parents by a counting amount but stays above half of G; a stack at or below the additive prediction would mean the reader also helps the student absorb the teacher.

## Composition: what the reader does in the teacher's second pass

Nothing tested before this PR that the reader composes with the two-pass path, and load-time validation rejected the stack.
S-own's second pass (`plain_reader_pass`, `src/vlm/models/modeling_vlm.py`) runs the backbone as X-dist's plain LM: it clears the cross-modal masks, the visual-expert routing and the mixed RoPE, so the spliced, rescaled final image rows re-enter as ordinary causal tokens on the text weights.
It did not clear the reader's own image-row mask, so a reader installed with S-own stayed active in the teacher's pass.
For the separate-source reader that means the teacher's text could not read the spliced image rows natively at all (R-SEP masks text-to-image edges out of the native softmax) and read them only through the reader's zero-initialized W_O.
A CPU reproduction on the tiny N-dist-shaped model of `tests/test_route_selfdistill.py` (S-own, S-own + R-SEP, S-own + R-TKV on the same weights, each reader at its fresh start) showed exactly that before the fix: the stacked teacher's text logits changed by 0.0 when the images were swapped, and differed from S-own's teacher by up to 0.347 in logit.
So the stack's teacher started image-blind, its KL target carried no image information, and it was no longer S-own's teacher.
R-TKV adds nothing over R-SEP in that pass either, since every row already runs on the text weights there.

The reader belongs in the single pass only.
The stack is then a clean additivity test: it differs from S-own by the reader in the single pass alone, and from R-SEP or R-TKV by the S-own losses alone.
`plain_reader_pass` now also clears (and restores) the image-row mask of an installed source-routed reader, so in the second pass the reader runs its plain native attention and the teacher is S-own's.
After the fix the same reproduction gives a stacked teacher identical to S-own's (logit difference 0.0, the same two-pass CE), whose text reads the image (logits move by up to 0.179 when the images are swapped), and a single pass that is R-SEP's (text blind to the image at the zero W_O).

Validation (`src/vlm/vlm.py`) now accepts self-distillation with source routing only for the separate-source conditional reader (`conditional_separate_sources`, optionally `conditional_text_kv_image_read`) with every other `source_routed_attention` option at its default; every other reader still fails with `invalid self_distill config`.
No default path changes: S-own installs no source-routed reader, so its `plain_reader_pass` is unchanged, and R-SEP alone never runs a second pass.

## Design

### Settings

Everything is SMA-59's S-own and SMA-60's reader arms on the E1.1 0.6B recipe (full tables in `experiments/2026-10-31-selfdistill-own-teacher/README.md` and `experiments/2026-11-03-reader-variants/README.md`):

| Setting | Value |
| --- | --- |
| Language model | Qwen3-0.6B, pretrained, fully trainable, DDP |
| Steps and tokens | 22,667 optimizer steps, 64k tokens per step (4 GPUs x GA 2 x 8,000 tokens), about 1.28M image-caption samples |
| Optimizer and schedule | AdamW (0.9, 0.999), weight decay 0, grad clip 1.0, LR 2e-5 for every group including the reader's W_O and the teacher's, 3% warmup (680 steps), cosine to 0 |
| Precision | fp32 master weights, bf16 autocast; default throughput profile (not `--throughput fast`), `compile_decoder_layers` off |
| Data and order | encoder-recap-clean-v1, seed 42 (`stream_seed_offset` 0), the sample order of every SMA-58, SMA-59 and SMA-60 arm |
| Vision input | SigLIP2 NaFlex preprocessing, 16-px patches, at most 256 patches per image |
| Visual prior | the ImageNet-distilled ARM-E Stage-1 `campaign-siglip2-naflex-imagenet-10ep-arm-e-attn-copy/checkpoint-12520`, transplanted into the LM |
| Loss | CE(single) + CE(two-pass) + KL(two-pass ‖ single, teacher detached), weights 1, temperature 1, as SMA-59's S-own |
| Prompt contract | plain caption template, EOS terminal, no read token |
| Checkpoints | milestones at 1k, 2.5k, 5k, 10k and 22,667 steps, all returned to Azure |
| Environment | cluster `merlin` (runner seed), the `small-vlm-t214` lock (torch 2.14.1, transformers 5.19.0), 4 H100 80 GB on one node per run |

### Arms

| Arm | Single pass (what inference runs) | Two-pass teacher | Step 0 | Launcher arm / config |
| --- | --- | --- | --- | --- |
| S-own + SEP (new) | R-SEP: text reads text and image in two softmaxes, the image message through a zero-initialized W_O per layer | S-own's (own norm gains, image-row connector; the reader off) | R-SEP's single pass (text blind to the image) with S-own's teacher | `n-selfdistill-own-sep` / `exp-campaign-n-selfdistill-own-sep` |
| S-own + TKV (new) | R-TKV: R-SEP whose image read takes the image rows' keys and values from the text K/V projections | S-own's | equal to S-own + SEP | `n-selfdistill-own-text-kv` / `exp-campaign-n-selfdistill-own-text-kv` |

`tests/test_selfdistill_reader_stack.py::test_stacked_arms_are_s_own_plus_the_reader_and_n_dist_plus_both` checks that each composed recipe differs from `n-selfdistill-own`'s by SMA-60's reader keys alone and from `n-dist`'s by the reader keys plus S-own's three `self_distill` keys.
One seed (42) per arm, two new training runs.

R-CE, R-AVR, R-GAIN and R-KVC (SMA-60's other four readers) are still training on seed and have not reported.
Only the separate-source reader is verified to compose here; if one of them beats R-SEP and R-TKV by a counting amount, it is an optional extra arm, which would need its own composition check (R-KVC and R-GAIN are separate image readers, whose masks `plain_reader_pass` does not clear), not part of this budget.

### Comparators and fairness

The fairness rule ([experiment-workflow.md](../../docs/experiment-workflow.md#results-and-figures)) puts runs into one comparison only on the same cluster and hardware, or through a matched anchor run.
This experiment reuses SMA-58's N-dist and X-dist, SMA-59's S-own and SMA-60's R-SEP and R-TKV without reruns, on the argument SMA-59 and SMA-60 made:

- **Same cluster and hardware.** Both arms run on merlin on 4 H100 80 GB under the same lock and launcher profile, as every comparator did.
- **Same code on the compared paths.** S-own ran at 8eed62e5 (executable head e0447619), R-SEP and R-TKV at 970547bc (executable head bd1aefa3).
    Between those commits and this PR, `uv.lock`, `devtools/train_campaign.slurm`, `src/vlm/train/throughput.py` and every YAML file the comparators compose are unchanged; `config_schema.py` only gained the image router's `anneal_end`, `straight_through` and `grad_floor` (https://github.com/leo1oel/small-vlm/pull/92), which default off and touch no compared arm.
    SMA-60's six reader configs live on its open PR (https://github.com/leo1oel/small-vlm/pull/93), not on `main`, so this PR's configs restate R-SEP's and R-TKV's reader keys, and the test above pins them to SMA-60's.
    The only model change is in `plain_reader_pass`, which neither S-own (no reader installed) nor R-SEP and R-TKV (no second pass) execute.
    This PR also carries the observation-only public metrics hook the seed runner applied to SMA-59 and SMA-60 after their approvals (`devtools/public_training_metrics.py`, `VLM_PUBLIC_TRAIN_METRICS=1` in `devtools/train_campaign.py`), byte-identical to theirs (sha256 83b02388… and 3a78f479…, the runner's `approved_code.json`), so this approval covers it; it prints logged metrics and changes no computation.
- **Free anchors inside each run.** Step 1's logged values are computed before any update, on the same init, data order and slice as every comparator, so they check the cluster, data order, transplant and forward at the new commit at no extra cost.
    The smoke's step 1 is the formal run's step 1, so the check runs at smoke time, before any formal GPU-hour.

| Arm | Step-1 value | Must equal | Relative tolerance | Why that tolerance |
| --- | --- | --- | ---: | --- |
| S-own + SEP | `caption_single_ce` | R-SEP's step-1 `loss`, 3.469667911529541 (SMA-60, merlin) | 1e-4 | the same single pass on the same kernels (SDPA, the reader's forward); the teacher module is not in that pass |
| S-own + SEP | `caption_two_pass_ce` | S-own's step-1 `caption_two_pass_ce`, 12.357720375061035 (SMA-59, merlin) | 1e-3 | the same teacher function, but S-own's single pass ran FlexAttention and its attention the compiled rotary, while the reader keeps SDPA and the uncompiled rotary (SMA-60's 1e-3 rule for SDPA-path readers against N-dist) |
| S-own + SEP | `loss` | `caption_single_ce` + `caption_two_pass_ce` + `caption_self_distill_kl`, the KL finite and positive | 1e-5 | the loss is their sum; the KL pairs S-own's teacher with R-SEP's student, so it has no earlier counterpart |
| S-own + TKV | `loss` and the three components | S-own + SEP's step 1 in this launch | 1e-4 | the same function at step 0 (text blind to the image until the W_O moves), on the same kernels |

`grad_norm` is not compared: the zero-initialized writers get gradient at step 1 by design.
If the `caption_single_ce` anchor misses, the environment or the reader path changed: stop both arms, record the values in the Log and ask firstmate.
If only the two-pass anchor misses, stop and report; the teacher's kernel path differs more than expected.

### Confounds

- **Parameters.** Each stack adds R-SEP's 58.7M reader parameters (7.6% over N-dist's 773.0M) and S-own's 2.2M training-only teacher parameters; inference runs R-SEP's or R-TKV's single pass.
    Against S-own the stack is not parameter-matched, against R-SEP and R-TKV it is at inference.
- **Kernels.** The stacks run SDPA, because the throughput levers skip FlexAttention for source-routed readers; S-own's single pass ran FlexAttention.
    The difference is rounding-level, and the step-1 anchors bound it.
- **Start.** R-SEP's student starts text-blind and so skips N-dist's step-0 read shock, while S-own's teacher starts with it (S-own's step-1 two-pass CE 12.36 against R-SEP's CE 3.47).
    Early on the KL therefore pulls the reader's student toward a shocked teacher, until the two-pass CE has trained the teacher out of the shock.
    This is part of the stacked recipe as specified (SMA-59's losses unchanged), and the post-warmup gradient guard below watches its effect on the gradient.
- **One seed per arm** against single-seed comparators: the paired intervals do not include training-seed variation.

### Cost

Measured on merlin, 4 H100, 22,667 steps:

| Run | Mean step (s) | Peak memory (GiB) | Training / allocated GPU-h |
| --- | ---: | ---: | ---: |
| N-dist (SMA-58) | 0.505 | 30.26 | 12.835 |
| S-own (SMA-59) | 1.0262 | 41.457 | 25.957 / 26.742 |
| R-SEP (SMA-60) | 0.7334 | 34.347 | 18.528 / 19.313 |
| R-TKV (SMA-60) | 0.8863 | 36.124 | 22.356 / 23.158 |

A stack's step is its reader arm's step plus S-own's self-distillation work (1.0262 - 0.505 = 0.521 s), the latter scaled by the 1.14 cost of losing FlexAttention (`docs/training-throughput.md`), and its peak memory is the reader arm's plus S-own's 11.2 GiB.

| Item | Step (s) | Peak (GiB) | GPU-h (estimate) |
| --- | ---: | ---: | ---: |
| S-own + SEP training | about 1.33 (1.25 without the Flex factor) | about 45.5 | about 33.4 |
| S-own + TKV training | about 1.48 (1.41) | about 47.3 | about 37.3 |
| Smoke (two 4-step smokes on 4 GPUs, COCO-20 single and two-pass per arm on one GPU) | | | about 1 |
| Tier A (final checkpoint plus four milestones per arm) and five two-pass COCO-1000 scores per arm | | | about 6 |
| **Total** | | | **about 78**, plus 6 judge passes (three per arm) on CPU and the API |

A run more than 1.5x its step estimate is reported on the PR.

## Run

Environment: cluster profile `merlin` ([docs/clusters/merlin.md](../../docs/clusters/merlin.md)), the verified runtime bundle built from `uv.lock` (torch 2.14.1, transformers 5.19.0), 4 H100 80 GB on one node per run; launch from a checkout at `commit` ([onboarding-external-agent.md](../../docs/onboarding-external-agent.md)), with `VLM_PUBLIC_TRAIN_METRICS=1` and `TQDM_DISABLE=1` as for SMA-59 and SMA-60.
The inputs are SMA-58's (the 0.6B Stage-1 checkpoint, encoder-recap-clean-v1, COCO-1000, CAPEval), already on merlin; nothing new to fetch.
Merlin has no `sbatch`: submit each command through the native scheduler with the same arguments, as for SMA-58 to SMA-60, and record the native ids in `jobs:`.

### Smoke (before any formal run)

```bash
ARMS="n-selfdistill-own-sep n-selfdistill-own-text-kv"
SMOKE=$VLM_RUNS_ROOT/2026-11-05-selfdistill-reader-stack-smoke; export VLM_EXPERIMENT=2026-11-05-selfdistill-reader-stack-smoke
for ARM in $ARMS; do
  VLM_ARM=$ARM-smoke uv run --no-sync python devtools/campaign.py submit $ARM --size 0.6b --seed 42 --mode smoke --root $SMOKE
done
# pass, per arm: exit 0; finite losses over the 4 steps; peak memory under 80 GB; the "Training throughput levers
#   applied" line skips flex_attention ("source-routed attention readers keep SDPA"); the parameter overview counts
#   the reader W_O (visual_expert) and the self_distill_teacher group as trainable at the LM LR; the log shows
#   caption_single_ce, caption_two_pass_ce and a positive caption_self_distill_kl; and step 1 meets its anchors (Design).
for ARM in $ARMS; do
  for PATH_ in two_pass single; do
    CHECKPOINT=$SMOKE/$ARM/0.6b/s42/cosine-smoke/checkpoint-4 EVAL_DIR=$VLM_COCO1000 OUTPUT=$SMOKE/eval/$ARM-$PATH_.json \
      LIMIT=20 ALLOW_UNVERIFIED_OVERLAP=1 SELF_DISTILL_PATH=$PATH_ devtools/submit.sh eval devtools/paper_heldout_eval.slurm
  done
done
# pass: all four exit 0, report self_distill_path two_pass and single, and give different NLLs per arm
#   (the reload of reader and teacher, and both scoring paths).
```

If either arm fails, record it in the Log and on the PR and launch no formal run until firstmate answers.

### Formal runs

```bash
ROOT=$VLM_RUNS_ROOT/2026-11-05-selfdistill-reader-stack; export VLM_LOG_DIR=$ROOT/logs VLM_EXPERIMENT=2026-11-05-selfdistill-reader-stack
for ARM in n-selfdistill-own-sep n-selfdistill-own-text-kv; do
  RUN=$ARM-s42; OUT=$ROOT/$ARM/0.6b/s42/cosine
  TRAIN=$(VLM_ARM=$RUN uv run --no-sync python devtools/campaign.py submit $ARM --size 0.6b --seed 42 --no-eval --sbatch=--parsable)
  devtools/eval_tier_a.sh $OUT/checkpoint-22667 $ROOT/eval/$RUN --name 2026-11-05-selfdistill-reader-stack-$RUN --after $TRAIN
  for STEP in 1000 2500 5000 10000; do devtools/eval_tier_a.sh $OUT/checkpoint-$STEP $ROOT/eval/$RUN-$STEP --milestone --after $TRAIN; done
  # the stacked teacher's two-pass path on COCO-1000, final checkpoint and milestones (single GPU each)
  for STEP in 1000 2500 5000 10000 22667; do
    CHECKPOINT=$OUT/checkpoint-$STEP EVAL_DIR=$VLM_COCO1000 ALLOW_UNVERIFIED_OVERLAP=1 \
      OUTPUT=$ROOT/eval/$RUN-twopass/coco1000-$STEP.json SELF_DISTILL_PATH=two_pass \
      devtools/submit.sh eval --dependency=afterok:$TRAIN devtools/paper_heldout_eval.slurm
  done
done
```

Guards on each formal run, SMA-60's post-warmup rule: non-finite values and the step-1 anchors stop the arm from step 1; the 10x-median gradient check runs after warmup, the maximum `grad_norm` over steps 681-880 against 10 times its median over 700-880, checked at step 880; gradient clipping stays 1.0.
A stopped arm is reported on the PR and not relaunched without firstmate's answer.

Tier A's core geometry (CKA and FOSCTTM at L28) is expected to fail for both arms as it did for R-SEP and R-TKV: the approved `ReaderCapture` (`devtools/reader_handoff_audit.py`) rejects `source_conditional_separate_sources=true`, a decision pending on https://github.com/leo1oel/small-vlm/pull/93.
Geometry is not a readout here; record the failure, keep the other tier-A parts, and do not bypass the guard.

## Expected outputs

- Two training runs under `$VLM_RUNS_ROOT/2026-11-05-selfdistill-reader-stack/<arm>/0.6b/s42/cosine/`, with checkpoints at 1k, 2.5k, 5k, 10k and 22,667 steps, all returned to Azure without optimizer state.
- Tier-A results per arm and checkpoint under `eval/<arm>-s42[-<step>]/` (COCO-1000 `coco1000.json` of the single pass with shuffled and blank scores, ReCap-256, CAPEval at the final checkpoint with three judge passes, `tier_a.json`), and the two-pass COCO-1000 scores under `eval/<arm>-s42-twopass/`, collected into `results/`.
- Trainer logs with `loss`, `grad_norm`, `caption_single_ce`, `caption_two_pass_ce`, `caption_self_distill_kl`, `step_time_s` and `peak_memory_allocated_gib`.

## Evaluation plan

### Readouts

Fixed before launch.

| Readout | How |
| --- | --- |
| **Primary:** COCO-1000 caption-token NLL of each stack's single pass (EOS excluded) at the final checkpoint, 22,667 steps | tier A; paired against the per-image scores of N-dist and X-dist (`experiments/2026-10-24-route-selfdistill/results/{n-dist,x-dist}-s42/coco1000.json.gz`), S-own (`experiments/2026-10-31-selfdistill-own-teacher/results/n-selfdistill-own-s42/coco1000.json.gz` at 6985122a) and the matching reader arm (`experiments/2026-11-03-reader-variants/results/n-reader-{sep,text-kv}-s42/coco1000.json.gz` at 56a14546) |
| Fraction of G closed: (4.86274 - NLL) / 0.29714 | from the primary metric |
| Interaction: NLL(stack) - NLL(S-own) - NLL(reader arm) + NLL(N-dist), per image | paired 95% CI on the same 1,000 images; zero is exact additivity, negative is more than additive |
| Teacher: COCO-1000 NLL of each stack's two-pass path at the final checkpoint | `SELF_DISTILL_PATH=two_pass`; paired against S-own's teacher (4.65865) and X-dist |
| COCO-1000 shuffled and blank gaps; ReCap-256 gaps | tier A; paired change against N-dist and both parents |
| CAPEval C, P and yes-rate, three judge passes, 2048-token cap | tier A; two-level intervals against N-dist and both parents |
| Single- and two-pass curves at 1k, 2.5k, 5k, 10k (diagnostic, no checkpoint selection) | the same scorers on the milestones, against the comparators' milestone scores |
| Step time, peak memory, training GPU-h | trainer log |

### Decision rule

Fixed before launch.
Noise yardstick, as in SMA-58 to SMA-60: the E1.1 0.6B within-arm seed spread of the primary metric, 0.0059 nats for the distilled pair (owner-confirmed, SMA-23).
A difference counts when its paired image-level 95% CI (10,000 draws, seed 20261014, identical 1,000 keys and token counts) excludes zero and it exceeds twice that spread (0.012 nats); between one and two spreads it is unresolved.
A gap "rises" when its paired change is positive with a 95% CI that excludes zero.

For each stack, let A_S = NLL(stack) - NLL(S-own) (the reader's effect on top of self-distillation) and A_R = NLL(stack) - NLL(its reader arm) (self-distillation's effect on top of the reader):

| Outcome | What it means and what it changes next |
| --- | --- |
| NLL at most 4.71417 (N-dist - G/2) | The stack is a primary native lever: it becomes the native recipe; next, repeat it at 1.7B |
| A_S and A_R both count, NLL above 4.71417 | The levers add: the stack is the native recipe candidate; report its size with intervals and the interaction; next levers stack on it |
| A_S counts, A_R does not | The reader adds to S-own, but S-own adds nothing to the reader: carry the reader alone, which needs no second pass in training |
| A_R counts, A_S does not | Self-distillation adds to the reader, but the reader adds nothing to S-own: carry S-own alone, which adds no inference parameters |
| Neither counts | The levers overlap: they recover the same part of G; carry the cheaper one (the reader alone) |
| A_S or A_R counts the wrong way | The stack interferes; drop it |

A stack's gain over a parent counts as image use only if the COCO shuffled gap also rises against that parent; otherwise it is reported as a caption-prior gain and does not qualify the stack.
**Between the two stacks**, read with the same yardstick only when at least one qualifies: carry the one with the lower NLL; when the other is not worse by a counting amount, carry S-own + SEP, whose reader arm stepped 17% faster than R-TKV's (0.733 vs 0.886 s) with the same parameters.

## Verification before approval

- **CPU reproduction** of the composition gap and its fix (Slurm CPU-only jobs on Tillicum, no GPU): job 423389 on the unmodified source (stacked teacher image-blind, logit difference to S-own's teacher up to 0.347) and job 423399 with this PR (teacher equal to S-own's, logit difference 0.0); script and outputs in the PR body.
- **`tests/test_selfdistill_reader_stack.py`**, on the tiny N-dist-shaped model of `tests/test_route_selfdistill.py`, built in the production order (reader installed, base weights loaded, fresh-build reader init) on S-own weights whose norms and teacher parameters are moved off their start, for both readers:
    - step 0: the stack's single-pass logits equal the reader arm's exactly, its two-pass logits equal S-own's teacher's (1e-5), and its training loss is the reader arm's CE plus S-own's two-pass CE plus their KL, each component matching its reference;
    - the reader acts in the single pass only: at the zero W_O the single pass's text ignores the image and the teacher's text reads it; a moved W_O changes the single pass's text rows and leaves the teacher's logits bitwise unchanged; the training forward restores the reader's mask;
    - gradients: every tensor S-own trains still gets gradient, plus every layer's reader W_O; every teacher tensor gets gradient; without the KL the writers get exactly the reader arm's CE gradient, and with it a different one, so the teacher trains the reader;
    - the writers and the teacher are force-trained and stepped at the LM LR; a checkpoint reloads both and reproduces single- and two-pass logits exactly; the held-out scorer's backbone matches the model forward on both paths;
    - the composed launcher recipes differ from S-own's and N-dist's by exactly the expected keys;
    - on CUDA, the stack under the default levers (Flex skipped, fused norms applied) matches the levers-off stack in loss and gradients.
- **Validation tests** (`tests/test_route_selfdistill.py`): both configs pass load-time validation; S-own with R-CE's mixed reader, a content-only read, a cross-layer source or another routing mode is rejected.
- **Test runs** at 74ca8251 (the code of this proposal; later commits touch only `experiments/`):
    - CPU-only Slurm job 423430, the full suite: 1703 passed, 12 skipped (CUDA-only); lint passed.
    - Tillicum MIG debug job 423429 (1g.18gb), every CUDA test of `tests/test_selfdistill_reader_stack.py` and `tests/test_route_selfdistill.py`: 5 passed.
    - No GPU training smoke ran on Tillicum; the seed smoke above is the first training run, as for SMA-59 and SMA-60.

## Results

Not yet run.

## Log

- 2026-11-05: proposed by firstmate (svlm-reader-selfdistill-stack) as SMA-63, on the captain's approval of firstmate's recommendation to stop SMA-59's teacher-capacity branch and stack the reader with self-distillation.
