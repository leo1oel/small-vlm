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
| `flex_attention` (on)                                                               | Runs `cross_modal_mask.mode: image_encoder` layers with compiled FlexAttention on a block-sparse mask built from the dense mask (same edges), instead of memory-efficient SDPA on a dense `(B, 1, L, L)` mask with `repeat_kv`. Fully masked 128x128 tiles (future keys, text keys of image rows, padding) are skipped. Eval and generation keep SDPA.                                                               | `attn_implementation: sdpa_xmodal` and `image_encoder` masks |
| `fused_linear_ce_chunk_size` (4096)                                                 | Computes the chunked caption CE with a fused linear-CE that forms the lm_head and hidden-state gradients chunk by chunk in forward (Liger-style), so no logits are kept and nothing is recomputed in backward; replaces the `VLM_CHECKPOINT_CHUNKED_CE` loop. 4096 rows per chunk is the validated setting.                                                                                                          | `loss_chunk_size > 0`, plain caption CE                      |
| `fused_elementwise_kernels` (on)                                                    | Runs HF RMSNorm, SiLU gating and rotary embedding as compiled fused kernels (one dynamic-shape compilation each, shared by every layer). Also applies the RMSNorm gain in the activation dtype.                                                                                                                                                                                                                      | Qwen3/Qwen2/Llama backbones                                  |
| `compile_decoder_layers` (off)                                                      | `torch.compile`s each decoder layer in place (dynamic shapes), fusing the remaining elementwise work and removing most per-op Python and launch overhead. Module identity and state-dict keys are unchanged.                                                                                                                                                                                                         | any backbone                                                 |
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
After the flags, the remaining cost is mostly GEMMs (including the routed attention projections, which still run both the text and the visual weights on every token) and padding in token-budget microbatches.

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
