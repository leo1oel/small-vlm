# Training throughput

This note covers the trainer flags that make Stage-2 caption training faster, what each one changes, how they were validated, and how to measure a change.
The flags live in `TrainerConfig` (`src/vlm/config/config_schema.py`) and are applied by `vlm.train.throughput.configure_training_throughput`, which the Stage-2 `train()` calls once the model is assembled; Stage-1 vision distillation does not apply them (see below).
None of them changes what is optimized: trainable parameters, their fp32 gradients, the DDP reduction and the AdamW state are the same.

The levers that passed the matched-run rule below are on by default.
`trainer.throughput_levers=false` is the one switch that turns all of them off and restores the computation from before they existed, bit for bit; use it to reproduce an older run or to resume one that started without them, because changing levers mid-run changes numerics at the resume point.
A flag whose preconditions do not hold for a run (no bf16/fp16 autocast, another attention implementation, no chunked CE) is skipped.
Every run records what took effect: the startup log line `Training throughput levers applied: ...; skipped: ...` and `training_throughput_levers` in each checkpoint's (and the final model's) `config.json`.
Resuming a checkpoint whose record differs from the current levers (including any checkpoint written before they existed) logs a warning that points at the switch.

## Flags

| Flag (default)                                                                      | What it changes                                                                                                                                                                                                                                                                                                                                                                                                      | Applies when                                                 |
| ----------------------------------------------------------------------------------- | -------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- | ------------------------------------------------------------ |
| `autocast_activations` (on)                                                         | Casts the spliced input embeddings to the autocast dtype and makes RMSNorm apply a bf16 view of its fp32 gain, so the residual stream stays bf16 while master weights stay fp32 (the Megatron/torchtitan layout). Without it, fp32 parameter storage promotes the residual stream, norms, RoPE and routing masks to fp32 under autocast. On CPU it reproduces the bf16-storage arm's loss and gradients bit for bit. | bf16 or fp16 AMP                                             |
| `routed_expert_select` (on)                                                         | Picks routed visual-expert outputs with `torch.where` instead of `text*(1-m)+visual*m`; identical values for the {0, 1} routing mask, one kernel instead of three.                                                                                                                                                                                                                                                   | visual experts installed                                     |
| `routed_expert_rows` (off; on in `--throughput fast`)                               | Runs each routed visual-expert projection (and FFN) of the language model only on its own rows: text rows through the text weights, image rows through the visual sibling, regrouped by one row permutation per forward and put back in place. Per row the select's value up to GEMM kernel choice; an expert with no rows runs a zero-row GEMM, so DDP still sees its gradient. Norm experts keep the select.       | visual experts installed (N arms)                            |
| `flex_attention` (on)                                                               | Runs `cross_modal_mask.mode: image_encoder` layers with compiled FlexAttention on a block-sparse mask built from the dense mask (same edges), instead of memory-efficient SDPA on a dense `(B, 1, L, L)` mask with `repeat_kv`. Fully masked 128x128 tiles (future keys, text keys of image rows, padding) are skipped. Eval and generation keep SDPA.                                                               | `attn_implementation: sdpa_xmodal` and `image_encoder` masks |
| `fused_linear_ce_chunk_size` (4096)                                                 | Computes the chunked caption CE with a fused linear-CE that forms the lm_head and hidden-state gradients chunk by chunk in forward (Liger-style), so no logits are kept and nothing is recomputed in backward; replaces the `VLM_CHECKPOINT_CHUNKED_CE` loop. 4096 rows per chunk is the validated setting.                                                                                                          | `loss_chunk_size > 0`, plain caption CE                      |
| `fused_elementwise_kernels` (on)                                                    | Runs HF RMSNorm, SiLU gating and rotary embedding as compiled fused kernels (one dynamic-shape compilation each, shared by every layer). Also applies the RMSNorm gain in the activation dtype.                                                                                                                                                                                                                      | Qwen3/Qwen2/Llama backbones                                  |
| `compile_decoder_layers` (off)                                                      | `torch.compile`s each decoder layer in place (dynamic shapes), fusing the remaining elementwise work and removing most per-op Python and launch overhead. Module identity and state-dict keys are unchanged.                                                                                                                                                                                                         | any backbone                                                 |
| `flex_causal_attention` (on)                                                        | Runs the plain causal SDPA of a language model with no cross-modal mask (the external-tower arms X-dist, X-none, X-sig) with compiled FlexAttention on the block-sparse form of its padded causal mask, instead of memory-efficient SDPA on the dense mask. Same edges; the future half of every row and the padding are skipped. Towers, teachers, eval and generation keep SDPA.                                   | `attn_implementation: sdpa`, no cross-modal mask             |
| `tower_visual_rows_only` (on)                                                       | Inside a separate ARM-E image tower (X-dist, X-none), runs only the visual sibling of each routed attention projection. Every valid tower row is an image row, and padding rows are never attended and are zeroed, so the frozen text projections only fed discarded rows. Same valid rows, gradients and loss.                                                                                                      | separate ARM-E tower                                         |
| `compile_tower_layers` (off)                                                        | `torch.compile`s each layer of a separate ARM-E image tower in place (dynamic shapes). The tower is bound by per-op host dispatch, which compiling removes; like `compile_decoder_layers` it changes rounding.                                                                                                                                                                                                       | separate ARM-E tower                                         |
| `slice_image_padding` (off)                                                         | Drops a NaFlex tower's suffix padding rows by slicing with counts read in one host transfer, instead of a host-synchronizing boolean index per image in forward and backward. Same values and gradients.                                                                                                                                                                                                             | NaFlex tower output                                          |
| `ddp_find_unused_parameters`, `ddp_bucket_cap_mb`, `ddp_static_graph` (HF defaults) | Passed to the HF Trainer's DDP construction; `None` keeps the HF default.                                                                                                                                                                                                                                                                                                                                            | DDP                                                          |

## Measured gains

Workload: the precision-control control arm (`exp-native-qwen3-siglip2-naflex-arm-e-attn-copy-continued-distill-caption-full`, fp32 master weights, 8000-token budget, GA 2), torch 2.14.1 + transformers 5.19.0.
An earlier figure of 1.70-1.75 s/step came from job 346745 on the old torch 2.12 env, which ran at about 1.0 s/step for its first 20 steps and slowed to 1.9 s/step within 200 steps; the same workload on the current env runs at a steady 0.66 s/step, so that is the baseline here.

Adding the flags one at a time on one H200 (median s/step over steps 21-40, 2 microbatches of 8000 tokens; every row profiled steps 28-33, which slows those steps alike, so compare rows rather than read them as absolute rates):

| Configuration                       | s/step | vs. baseline |
| ----------------------------------- | ------ | ------------ |
| baseline                            | 0.655  | 1.00x        |
| + `autocast_activations`            | 0.554  | 1.18x        |
| + `routed_expert_select`            | 0.541  | 1.21x        |
| + `flex_attention`                  | 0.473  | 1.38x        |
| + `fused_linear_ce_chunk_size=4096` | 0.451  | 1.45x        |
| + `fused_elementwise_kernels`       | 0.349  | 1.88x        |
| + `compile_decoder_layers`          | 0.281  | 2.33x        |

On 4xH200 in the matched 300-step runs (identical token stream, see Validation), at equal global batch:

| Configuration                             | Median s/step | Steady-state tokens/s | Tokens/s incl. warm-up, steps 21-300 | Peak allocated |
| ----------------------------------------- | ------------- | --------------------- | ------------------------------------ | -------------- |
| baseline (three runs)                     | 0.655-0.665   | 52.0k                 | 52.0-52.8k                           | 37.8 GiB       |
| default levers                            | 0.371         | 93.1k (1.79x)         | 88.4k (1.70x)                        | 31.1 GiB       |
| default levers + `compile_decoder_layers` | 0.314         | 109.9k (2.11x)        | 93.4k (1.80x)                        | 31.1 GiB       |

Steady-state tokens/s divides the mean tokens per step by the median step time; the inclusive column also counts one-time compilation (about 10 s early in a run, a few short recompiles) and, for the flagged runs, a checkpoint save at step 150, all of which amortize over a full run.

## Stage-1 vision distillation

The same levers, wired experimentally into `_train_vision_distill` (`autocast_activations`, `routed_expert_select` and `fused_elementwise_kernels` apply there), took Stage-1 ARM-E (`exp-native-qwen3-siglip2-naflex-arm-e-attn-copy-imagenet-s1`, 4xH200) from 1.68 to 1.09 s/step (1.54x over steps 20-300).
They did not pass the numerics rule, so Stage-1 does not apply them.
Stage-1 is deterministic (two baseline 300-step runs were bitwise identical), and with the levers the loss moved by 0.79% on average (4.2% at most, lower at step 300: 0.5738 vs 0.5797) and the grad norm by 37%.
The likely cause, not isolated per lever, is that its smooth-L1 feature regression (beta 0.001) is sensitive to the bf16 rounding of the residual stream and final norm that `autocast_activations` and the fused norm introduce; a Stage-1 speedup would start from the exact `routed_expert_select` alone, or keep the final readout in fp32, and needs its own matched check.

## Where the time went

A 1-H200 profile of the baseline step showed 17% of device time in GEMMs, about 50% in elementwise and dtype-cast kernels, 17% in memory-efficient attention (mostly its backward), and the GPU idle 17% of the time between thousands of small kernels.
The fp32 master weights were the main source of the elementwise cost: under autocast the fp32 embedding and norm gains made the residual stream, every RMSNorm, RoPE and the routed-expert blends fp32.
After the flags, the remaining cost was mostly GEMMs (including the routed attention projections, which ran both the text and the visual weights on every token until `routed_expert_rows`) and padding in token-budget microbatches.

## Validation

Following section 9 of the library-upgrade audit, three 300-step 4xH200 runs with every flag off, one with the five default levers on, and two with `compile_decoder_layers` added were launched from the same commit, data and seed on the precision-control control arm.
Every run consumed the identical token stream and had no NaN/Inf; step-1 loss was 12.16 everywhere except with `compile_decoder_layers` (12.15).

| Comparison              | Mean abs rel loss diff | Max step diff | 50-step MA diff at 300 | Grad-norm diff after 50 |
| ----------------------- | ---------------------- | ------------- | ---------------------- | ----------------------- |
| baseline A vs B (noise) | 0.068%                 | 0.40%         | 0.014%                 | 2.0%                    |
| baseline A vs C (noise) | 0.039%                 | 0.30%         | 0.004%                 | 1.8%                    |
| baseline B vs C (noise) | 0.047%                 | 0.34%         | 0.009%                 | 2.2%                    |
| default levers vs A     | 0.045%                 | 0.20%         | 0.012%                 | 1.6%                    |
| default levers vs B     | 0.050%                 | 0.31%         | 0.025%                 | 1.9%                    |
| default levers vs C     | 0.038%                 | 0.19%         | 0.016%                 | 1.8%                    |
| + compiled layers vs A  | 0.084%                 | 0.61%         | 0.007%                 | 2.6%                    |
| + compiled layers vs B  | 0.045%                 | 0.22%         | 0.021%                 | 2.3%                    |
| + compiled layers vs C  | 0.060%                 | 0.53%         | 0.012%                 | 2.7%                    |

The default levers stay inside the old-vs-old band on every metric.
The compiled-layer runs are deterministic (both were bitwise identical), so the second run could not resample; against baseline A they exceed the band (0.084% mean, 0.61% max), so `compile_decoder_layers` stays opt-in as the fastest setting.
Runs resumed from the flagged runs' step-150 checkpoints (with and without compiled layers) replayed the same token stream and matched steps 151-170 of the uninterrupted runs at logged precision.

Caption quality at step 300, from the step-300 checkpoints:

| Run            | COCO-1000 NLL (correct / shuffled / blank image) | CAPEval C | CAPEval P | CAPEval yes / no items |
| -------------- | ------------------------------------------------ | --------- | --------- | ---------------------- |
| baseline A     | 5.419 / 5.430 / 5.816                            | 26.35     | 5.95      | 81 / 1281              |
| baseline C     | 5.415 / 5.429 / 5.823                            | 28.25     | 5.48      | 80 / 1380              |
| default levers | 5.404 / 5.415 / 5.826                            | 24.03     | 6.12      | 76 / 1166              |

COCO-1000 is the full 1000-pair held-out set scored with `paper_heldout_score.py`; CAPEval is the first 100 images, greedy captions under the MATH SDPA backend, judged by the repository's CAPEval judge.
The default levers have the lowest COCO NLL and the highest CAPEval precision; their CAPEval coverage is lower, from shorter captions with fewer wrong statements (325 words on average vs 332-340), but a paired image bootstrap puts it within run-to-run noise: default levers minus baseline A is -2.3 C (95% CI -7.3 to +2.8), against +1.9 (-5.2 to +10.3) for baseline C minus baseline A.

## External-tower arms

In the E1.1 0.6B factorial on 4xH100, X-dist trained 1.57x as long as N-dist (17,635 s vs 11,216 s) for a 1.29x FLOP proxy, and X-sig, with a larger 400M SigLIP2 tower, 1.23x.
The default levers above did not reach these arms: `flex_attention` needs a cross-modal mask, and an external tower is outside the language model's decoder layers.

### Where the time went in the external-tower arms

Per microbatch on one H200 (campaign 0.6B arms, 8000-token budget, GA 2, steps 10-70, CUDA-synchronized phase timers), at the merge base of this change:

| Arm    | Pre-tower | Tower fwd / bwd | LM fwd / bwd | Total    |
| ------ | --------- | --------------- | ------------ | -------- |
| N-dist | -         | -               | 78.8 / 86.0  | 164.6 ms |
| X-dist | 7.0       | 44.5 / 41.0     | 68.3 / 91.9  | 258.9 ms |
| X-none | 7.0       | 43.4 / 39.1     | 68.2 / 92.0  | 256.7 ms |
| X-sig  | 5.8       | 12.9 / 24.2     | 68.4 / 92.6  | 204.4 ms |

Two things beyond the FLOPs:

- The X-arm language model alone (160 ms) cost as much as the whole N-dist step, which runs the same text and image rows through the same decoder.
    N-dist's `image_encoder` mask runs on FlexAttention; the X arms' plain causal mask ran memory-efficient SDPA on a dense padded `(B, 1, L, L)` mask, whose backward computes every masked tile.
    `flex_causal_attention` moves it to FlexAttention (LM backward 92 to 66 ms).
- The ARM-E tower (28 Qwen3 layers over a few thousand image rows) keeps the GPU busy only 15-17% of its span even with the levers on: it is bound by per-op host dispatch, and its routed projections also ran the frozen text weights on every row.
    `tower_visual_rows_only` drops the text half (tower 85 to 65 ms); `compile_tower_layers` removes most of the dispatch.

### Measured gains for the external-tower arms

Median s/step over steps 21-300 of 300-step runs on one H200 (2 microbatches of 8000 tokens per step, the per-GPU work of the 4-GPU campaign), untimed:

| Arm         | Before (runs)              | Default levers  | + `compile_tower_layers` |
| ----------- | -------------------------- | --------------- | ------------------------ |
| N-dist      | 0.323 (no lever applies)   | 0.323           | -                        |
| X-dist      | 0.494, 0.495               | 0.409 (1.21x)   | 0.358 (1.38x)            |
| X-none      | 0.496, 0.506, 0.494        | 0.412 (1.21x)   | -                        |
| X-sig       | 0.416, 0.417, 0.419, 0.423 | 0.359 (1.17x)   | -                        |
| N-readdepth | 0.669, 0.670               | 0.634 (1.06x)\* | -                        |

\* The read-depth index scatter below, which is not a lever.

Relative to N-dist, X-dist goes from 1.53x to 1.27x (1.11x with the compiled tower), and X-sig from 1.29x to 1.11x.
`slice_image_padding` measured 0.405 against 0.412 s/step on X-dist over steps 21-70 and no gain with the compiled tower, so it stays opt-in.

### Validation of the external-tower levers

Levers off against on from the same code, seed and token stream (`num_input_tokens_seen` identical at every step), 300 steps unless noted, compared with the metrics of the Validation section above.
X-sig and X-none start in a high-gradient regime (grad norm several hundred to about 1900 for the first 50 steps), so their run-to-run noise is much wider than X-dist's.

| Comparison                                 | Mean abs rel loss diff | Max step diff | 50-step MA diff at end | Grad-norm diff after 50 |
| ------------------------------------------ | ---------------------- | ------------- | ---------------------- | ----------------------- |
| X-dist baseline A vs B (noise)             | 0.118%                 | 1.73%         | 0.011%                 | 8.8%                    |
| X-dist default levers vs A / B             | 0.137% / 0.104%        | 1.43% / 1.13% | 0.005% / 0.016%        | 8.4% / 7.2%             |
| X-dist `tower_visual_rows_only` alone vs A | 0.110%                 | 0.93%         | 0.007%                 | 7.9%                    |
| X-dist `compile_tower_layers` vs A         | 0.230%                 | 4.88%         | 0.020%                 | 26.6%                   |
| X-sig baselines, 6 pairs (noise)           | 0.47-0.82%             | 4.4-8.3%      | 0.13-0.84%             | 74-103%                 |
| X-sig default levers vs the 4 baselines    | 0.54-0.84%             | 4.9-8.7%      | 0.19-0.46%             | 66-77%                  |
| X-none baselines, 3 pairs (noise)          | 0.35-0.43%             | 5.6-8.5%      | 0.004-0.040%           | 19-67%                  |
| X-none default levers vs the 3 baselines   | 0.40-0.51%             | 5.8-7.7%      | 0.17-0.21%             | 27-61%                  |
| X-none 600 steps: baseline A vs B (noise)  | 0.231%                 | 6.61%         | 0.087%                 | 28.3%                   |
| X-none 600 steps: default levers vs A / B  | 0.255% / 0.300%        | 8.36% / 8.60% | 0.018% / 0.069%        | 31.9% / 25.3%           |
| N-readdepth baseline A vs B, fix vs A      | 0 (bitwise)            | 0             | 0                      | 0                       |

The default levers stay in each arm's noise band on the averaged metrics; in these high-gradient arms single steps differ by up to 8.7% between any two runs.
At step 300 the X-none levers run's 50-step MA was 0.04 above three tightly clustered baselines; in the 600-step check a fresh baseline showed the same excursion over steps 251-300, and from step 301 on the levers run sits between the two baselines.
With the levers on, runs are deterministic (two X-dist runs were bitwise identical, and the X-none run repeated its 300-step losses at 600 steps).
`compile_tower_layers` exceeds the X-dist band on max step and grad norm, so like `compile_decoder_layers` it is opt-in.
`tower_visual_rows_only` and `slice_image_padding` are exact by construction; `tests/test_training_throughput.py` checks them bit for bit against the routed and boolean-index paths, and checks `flex_causal_attention` and the compiled tower against SDPA and eager on CUDA.

### Read-depth layers

The read-depth arms (SMA-56) write the mixed image K/V and the image-only pass's next depth into the image rows of every layer.
With `masked_scatter`, whose backward gathers the source gradient with a host-synchronizing `masked_select`, that was three host syncs per layer in every backward (504 per 6 microbatches in the profile), with the GPU busy 36% of the step.
They now scatter by the flat image-row indices (`scatter_image_rows`), which needs no sync: 1.06x, with loss and grad norm bitwise identical over 300 steps (the arm is deterministic).
The rest of the gap to N-dist is the image-only pass itself, which this change does not touch.

## Row-routed experts and the fast profile

Two further steps, measured together on 2026-10-26 (scout report `svlm-speedup-scout`):

- `routed_expert_rows` (off by default) runs each routed visual-expert projection only on its own rows.
    Before it, every ARM-E attention projection ran both the text and the visual weights on every token and selected one, so half of the attention-projection GEMMs (29% of the 0.6B decoder's linear FLOPs) computed discarded rows.
    `_set_visual_mask` turns the mask into a row permutation once per forward (one host sync); q/k/v share one regrouped input, and the outputs are gathered back by the inverse permutation.
    It applies to the N arms, whose language model carries routed experts; the X arms' reader has none, so the lever is skipped there.
    It changes rounding like any GEMM-shape change, so it stays off by default and existing lines keep their exact numerics; the fast profile below turns it on.
- `devtools/campaign.py ... --throughput fast` is the fastest profile, for new campaign lines only.
    It turns on `compile_decoder_layers`, `compile_tower_layers` and `routed_expert_rows` and, for a size whose slice accumulates gradients, runs half as many microbatches of twice the tokens at the same 64k tokens per step (0.6B: 4 x GA 1 x 16k instead of 4 x GA 2 x 8k).
    The compiled layers change rounding, and the larger microbatch changes which samples share a microbatch and makes each step one token mean instead of the average of two microbatch means, so a fast line is never compared with a default line.
    The slice record of a campaign root holds the profile, so a root refuses to mix the two (`check_slice`); start a fast line under a new `VLM_EXPERIMENT`.

### Measured gains for row-routed experts

300-step campaign bench runs (`--mode bench --steps 300`, seed 42) on one H200, the per-GPU work of the 4-GPU slice, median s/step over steps 21-300 with p10-p90, and microseconds per logged token (the 16k microbatches pack 9,024 tokens per step instead of 8,656, because bucket sizes floor at the budget).
"vs. main" compares µs/token with the defaults, which this change leaves as they were.

| Configuration                                                     | N-dist s/step (p10-p90)  | µs/token | vs. main  | X-dist s/step (p10-p90) | µs/token | vs. main  |
| ----------------------------------------------------------------- | ------------------------ | -------- | --------- | ----------------------- | -------- | --------- |
| main defaults (two runs)                                          | 0.327, 0.326 (0.30-0.34) | 37.7     | 1.00x     | 0.419 (0.39-0.43)       | 48.4     | 1.00x     |
| + `routed_expert_rows` (two runs)                                 | 0.317, 0.319 (0.29-0.33) | 36.8     | 1.03x     | 0.421 (lever skipped)   | 48.6     | 1.00x     |
| + `compile_decoder_layers` (X: + `compile_tower_layers`), no rows | 0.268 (0.24-0.28)        | 31.0     | 1.22x     | 0.372 (0.35-0.41)       | 43.0     | 1.13x     |
| + `compile_decoder_layers` with rows                              | 0.253 (0.23-0.26)        | 29.2     | 1.29x     | -                       | -        | -         |
| `--throughput fast` without rows                                  | 0.243 (0.23-0.25)        | 26.9     | 1.40x     | -                       | -        | -         |
| `--throughput fast` (two runs)                                    | 0.222, 0.222 (0.21-0.23) | 24.6     | **1.54x** | 0.337 (0.31-0.38)       | 37.3     | **1.30x** |

Row routing gains 1.03x eager, 1.06x with compiled layers and 1.10x inside the fast profile.
Eager, the regrouping (a gather of the shared input, a concatenation and a gather of each output, and their backward) spends most of what the skipped GEMMs saved; compiled layers fuse it.
It adds 0.8 GiB of peak memory (28.2 vs 27.4 GiB) eager and 1.6 GiB in the fast profile (36.5 vs 34.9 GiB), of 141.
X-dist repeats at seeds 43 and 44 ran 0.418-0.419 s/step eager and 0.369-0.372 compiled.

### Validation of row-routed experts

`routed_expert_rows` computes each row with the same weights as the select, so it is exact up to GEMM kernel choice: the GEMMs see fewer rows, and each weight gradient sums the same terms without the other expert's zero rows.
`tests/test_training_throughput.py` checks it against the select in float64 (outputs, input and parameter gradients to 1e-12) for mixed rows, left padding, no image rows and all image rows, with and without expert gates; the whole model in fp32 and under bf16 autocast, on image and text-only batches; that every parameter of both experts receives a gradient under DDP with `find_unused_parameters=False` (with a control that fails without it); and the compiled layers against eager on CUDA while the row counts change between calls.
In training, the first three steps' losses are bitwise identical and their gradient norms agree to 1e-7; after that the runs diverge as bf16 runs do.

N-dist with the default levers is deterministic (two main runs were bitwise identical), so its old-vs-old noise comes from two levers-off runs, as in the Validation section above; the same seed and token stream everywhere:

| Comparison (N-dist, 300 steps)                   | Mean abs rel loss diff | Max step diff | 50-step MA diff at 300 | Grad-norm diff after 50 |
| ------------------------------------------------ | ---------------------- | ------------- | ---------------------- | ----------------------- |
| levers off A vs B (noise)                        | 0.102%                 | 0.88%         | 0.020%                 | 4.7%                    |
| main defaults vs levers off A                    | 0.398%                 | 2.89%         | 0.011%                 | 6.3%                    |
| `fused_elementwise_kernels=false` vs main        | 0.182%                 | 2.01%         | 0.014%                 | 5.0%                    |
| `routed_expert_rows` vs main                     | 0.173%                 | 1.80%         | 0.020%                 | 3.8%                    |
| compiled layers, `routed_expert_rows` vs without | 0.106%                 | 0.65%         | 0.009%                 | 3.3%                    |

`routed_expert_rows` stays inside the band on the 50-step MA and the grad norm.
Its per-step mean and max exceed the one levers-off pair (1.7x and 2x), but they match the rounding perturbation of `fused_elementwise_kernels`, a validated default lever, and both are smaller than the distance of the current defaults from levers off; in this warmup regime (loss 11.5 to 2.4, grad norm 240 to 4) any change of rounding grows to this size.
Because of that per-step excess it is opt-in rather than a default, and comes on only with the fast profile, whose compiled layers change rounding anyway.

Compiled layers had narrowly missed the band in the original single-pair check, so they got a paired-seed check: eager and compiled runs at seeds 42, 43 and 44 (with `routed_expert_rows`, 8k x GA 2), accepted if each seed's compiled-minus-eager 50-step MA at step 300 is within twice the seed-to-seed standard deviation of the eager endpoints.

| Arm    | Eager endpoints (s42 / s43 / s44) | Compiled endpoints       | Paired differences          | 2 x seed std | Result |
| ------ | --------------------------------- | ------------------------ | --------------------------- | ------------ | ------ |
| N-dist | 2.4560 / 2.4487 / 2.4374          | 2.4544 / 2.4467 / 2.4374 | -0.0016 / -0.0020 / -0.0001 | 0.0187       | pass   |
| X-dist | 2.3728 / 2.3687 / 2.3592          | 2.3733 / 2.3677 / 2.3586 | +0.0006 / -0.0010 / -0.0006 | 0.0139       | pass   |

X-dist compiles both `compile_decoder_layers` and `compile_tower_layers`.
The fast profile's microbatch change is not a rounding change and is not checked against the default line; it is a different training setup, which is why it is for new lines.

## Not adopted

- `ddp_find_unused_parameters=false` made no measurable difference on 4xH200 (0.3755 vs 0.3721 s/step), so the HF default stays.
- cuDNN SDPA cannot load its engine library in the torch 2.14.1 env (`CUDNN_STATUS_SUBLIBRARY_LOADING_FAILED`), on top of the NaN-gradient bug that made the runs disable it (pytorch#196678).
- Splitting the image-prefix mask into two flash-attn varlen calls was slower than FlexAttention once the unpad/scatter index building is counted.
- `enable_gqa` on the memory-efficient backend saved only about 5% of attention time and is subsumed by FlexAttention, which handles GQA itself.

## Measuring a change

`devtools/benchmark_training_throughput.slurm` runs the precision-control entry point for a fixed number of optimizer steps on the full schedule horizon and logs `step_time_s` and `peak_memory_allocated_gib` every step; trailing arguments are Hydra overrides.

```bash
mkdir -p /gpfs/scrubbed/jiawei/vision-distill-stage1/throughput-benchmarks/logs
REPO=$PWD sbatch devtools/benchmark_training_throughput.slurm flags 150 \
  trainer.autocast_activations=true trainer.flex_attention=true
REPO=$PWD BENCH_PROFILE=28:33 sbatch --gpus=h200:1 --cpus-per-task=8 --mem=125G \
  devtools/benchmark_training_throughput.slurm profile 40
```

Compare steady-state numbers (after step 20) on the same resource shape, and compare tokens per second over the same steps, since the token count per step varies.
Runs with the same seed and data consume an identical token stream, which `num_input_tokens_seen` in the logs confirms.

## Caveats

- The compiled flags trace on the first steps of a run (about a minute) and recompile briefly when a new shape regime appears (a batch of one, a new length range); expect a few slow steps early in a run.
- Compilation writes Triton and Inductor caches; set `TRITON_CACHE_DIR` and `TORCHINDUCTOR_CACHE_DIR` under `/gpfs/scrubbed/jiawei/` because home is near its quota.
- With CUDA visible, pytest's assertion rewriting (`python_files = ["*.py"]`) also rewrites the `torch._dynamo` modules that `torch.compile` imports lazily, and the rewritten tracer recurses; tests that compile run their body in a fresh interpreter (`run_in_clean_interpreter` in `tests/test_training_throughput.py`).
- Changing these flags mid-run changes numerics at the resume point, like any other trainer change; keep them fixed for a run.
