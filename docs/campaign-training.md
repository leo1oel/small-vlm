# Training campaign: one command per arm

This page is how a runner launches the training arms of the "How native are native VLMs" campaign (design report `svlm-paper-exp-design`, Phases 1a, 1b and 2).
Every arm is a named entry of `devtools/campaign.py`, launched by arm, model size and seed; the launcher fixes everything else that a comparison depends on.
Read [onboarding-external-agent.md](onboarding-external-agent.md) for the experiment lifecycle (spec, PR, approval, results); this page replaces the per-launcher commands of its steps 10 and 11 for campaign specs.

## The shared contract

All Stage-2 arms inherit `src/vlm/config/exp-campaign-caption.yaml`, the report's section 5.1 contract.

| Control          | Setting                                                                                                                                                                                        |
| ---------------- | ---------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| Data             | encoder-recap-clean-v1, local under `VLM_DATASETS` or streamed with `VLM_RECAP_WDS`; seed 42 keeps the sample order of every earlier run, seed 43 reshuffles it (`dataset.stream_seed_offset`) |
| Tokens per step  | 64,000 for every size: 0.6B on 4 GPUs x GA 2 x 8k tokens, 1.7B on 8 x 1 x 8k, 4B and 8B on 16 x 1 x 4k                                                                                         |
| Precision        | fp32 master weights for every trainable tensor (DDP), or DeepSpeed ZeRO-2's fp32 master partitions at 4B and 8B; bf16 autocast; frozen teachers in fp32 (`trainer.teacher_compute=fp32`)       |
| Vision input     | SigLIP2 NaFlex preprocessing, 16-px patches, at most 256 per image, for the native stem and for both towers                                                                                    |
| Native front end | linear patch stem (no per-patch LayerNorm), bidirectional attention within an image (`image_encoder` mask), 2D mixed M-RoPE                                                                    |
| Prompt           | plain caption template, EOS terminal, no read token                                                                                                                                            |
| Optimizer        | AdamW (0.9, 0.999), weight decay 0, gradient clipping 1.0, LR 2e-5 for every group unless the arm varies it                                                                                    |
| Schedule         | cosine over 22,667 steps with 3% warmup (Phase 1); WSD for the Phase-2 ladder                                                                                                                  |
| Checkpoints      | full checkpoints every 1,000 steps (3 kept), milestones outside rotation at 0, 1k, 2.5k, 5k, 10k and 22,667 steps and at every WSD branch point and endpoint                                   |
| Throughput       | the default levers on, `compile_decoder_layers` off; a new line may instead run `--throughput fast` (docs/training-throughput.md), which its slice record pins                                 |

A full run refuses any slice but its size's preset, and the first full run of a size under a campaign root writes `<root>/slices/<size>.json` (GPUs, accumulation, tokens per GPU, ZeRO, cluster); every later run of that size under the root must match it, so a comparison never mixes slice shapes or clusters.
Each run directory also holds `campaign-plan-<job>.json` (the resolved overrides), `precision-contract.json` (how trainable tensors are stored) and the usual provenance files.

## Before the first run

1. **Profile.**
    Your cluster profile (`devtools/clusters/<name>.sh`, [clusters/TEMPLATE.md](clusters/TEMPLATE.md)) sets the slice variables `VLM_GPUS_PER_NODE`, `VLM_GPU_TYPE`, `VLM_CPUS_PER_GPU` and `VLM_MEM_PER_GPU`; `devtools/submit.sh slice` takes the account, partition and QoS from `VLM_SBATCH_SLICE`, or from `VLM_SBATCH_TRAIN` without its resource counts.

1. **Check the hardware against the plan.**
    The budgets and slice shapes assume H100/H200-class GPUs with at least 80 GB, 8 GPUs per node (so 4- and 8-GPU slices stay in one node), InfiniBand or RoCE between the two nodes of a 16-GPU slice, a wall limit of at least 24 h, egress to the Azure blob and Azure OpenAI, at least 1 TB of free scratch, and torch 2.14.1 with CUDA 13.0.
    One 16-GPU job of a few minutes checks all of them and writes the facts to `$VLM_RUNS_ROOT/campaign-preflight/job-<id>/preflight.json`:

    ```bash
    uv run --no-sync python devtools/campaign.py preflight
    tail -12 $VLM_RUNS_ROOT/logs/campaign-preflight-<job>.out
    ```

    It ends with `campaign-preflight: ok`, or with one `STOP` line per assumption that does not hold and `campaign-preflight: STOP (...)`.
    On a STOP, do not launch any campaign run: record the facts on your profile page and report them on the experiment PR, because the slice shapes, the ZeRO stage or the budget have to change first (smaller GPUs, for example, need ZeRO-2 at 4B and ZeRO-3 or 32 GPUs at 8B).

1. **Inputs.**
    Phase 1a reads Qwen/Qwen3-0.6B, SigLIP2 so400m NaFlex and the 0.6B ARM-E Stage-1 checkpoint (`fetch_azure_assets.py`, runbook step 9) and encoder-recap-clean-v1.
    Phase 1b at 1.7B also reads Qwen/Qwen3-1.7B and the 1.7B ARM-E Stage-1 checkpoint (`fetch_azure_assets.py --only checkpoint-1.7b`), and Phase 2 reads Qwen/Qwen3-4B and Qwen/Qwen3-8B and the Stage-1 checkpoints of those sizes, which the campaign trains itself (arm `s1-arm-e`).

## Launching

Export the experiment id once, so runs land under `$VLM_RUNS_ROOT/<id>/<arm>/<size>/s<seed>/<schedule>` and log to W&B as `<id>/<run>`:

```bash
export VLM_EXPERIMENT=<id>
uv run --no-sync python devtools/campaign.py list                         # every arm, its experiment, sizes and inputs
uv run --no-sync python devtools/campaign.py show x-sig --size 0.6b       # the resolved overrides, run directory and slice
uv run --no-sync python devtools/campaign.py submit x-sig --size 0.6b --seed 42
```

`submit` passes the size's slice to `devtools/submit.sh slice` (nodes, GPUs per node, CPUs and memory) and runs `devtools/train_campaign.slurm`, which turns the same arguments into the Hydra overrides inside the job (`campaign.py plan`), checks the real slice, and starts `torchrun` on one node or, for 16-GPU slices, one `torchrun` per node with c10d rendezvous through `srun`.
Extra `sbatch` options go in `--sbatch=<option>` (repeatable), extra Hydra overrides after `--`, and `--dry-run` prints the `sbatch` commands instead of submitting them.
The log is `$VLM_RUNS_ROOT/logs/campaign-train-<job>.out`.

A full Stage-2 run is evaluated with it: `submit` queues `devtools/eval_tier_a.sh` on the final checkpoint after the training job ([evaluation-harnesses.md](evaluation-harnesses.md#the-campaign-suite): COCO-1000 caption-token NLL, ReCap-256 image use, CAPEval at a 2048-token cap with three judge passes, and the `tier_a.json` summary) into `<root>/eval/<run>`, and `--eval-milestones` adds the milestone subset of every milestone checkpoint into `<root>/eval/<run>/step-<n>`.
It prints one `jobs:` line per job for the spec (train, eval-scores, eval-captions, judge, eval-summary); `--no-eval` submits the training job alone.
Collect the results as the runbook's step 12 does, with the run name as the arm: `experiments.py collect <id> <run> <root>/eval/<run>`.

### Phase 1a

The E1.1 factorial at 0.6B, two seeds per arm (ten 4-GPU jobs):

```bash
for arm in n-none n-dist x-none x-dist x-sig; do
  for seed in 42 43; do
    uv run --no-sync python devtools/campaign.py submit $arm --size 0.6b --seed $seed
  done
done
```

| Arm      | Interface                                                                                                                                                                 | Visual prior       | Config                |
| -------- | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------- | ------------------ | --------------------- |
| `n-none` | inside the backbone: ARM-E (image rows have their own Q/K/V/O, shared FFN and norms), visual Q/K/V/O copied from the language weights, fresh linear stem                  | none               | `exp-campaign-n-none` |
| `n-dist` | the same, transplanted from the ImageNet-distilled ARM-E Stage-1 checkpoint, CE only                                                                                      | ImageNet-distilled | `exp-campaign-n-dist` |
| `x-none` | external tower with the Stage-1 student's architecture and N-none's language-copy initialization, running the language model's own FFN, plus a 2-layer GELU MLP connector | none               | `exp-campaign-x-none` |
| `x-dist` | the ARM-E Stage-1 student as an external trainable tower, running the language model's own FFN, plus the MLP connector                                                    | ImageNet-distilled | `exp-campaign-x-dist` |
| `x-sig`  | SigLIP2-so400m-patch16-naflex, trainable, plus the MLP connector                                                                                                          | pretrained SigLIP2 | `exp-campaign-x-sig`  |

The two ARM-E tower arms set `model.arm_e_shared_ffn: true`: each tower layer calls the FFN of the language-model layer at the same depth instead of a private copy, so the tower adds the same visual-specific trainable parameters as the native arms (visual Q/K/V/O and the stem) plus its readout and the connector; the tower keeps its own RMSNorm gains.

D2.1, the retention twin of N-dist on the same slice, is `n-dist-ret` (seeds 42 and 43).

N2 cross-wiring joins one finished run's frozen language model to another's frozen tower through a fresh connector trained for 2,000 steps at LR 1e-3.
Build the initial weights from the finished seed-42 runs, on any node with about 16 GB of free memory, then train the connector:

```bash
R=$VLM_RUNS_ROOT/$VLM_EXPERIMENT; NDIST=$R/n-dist/0.6b/s42/cosine/checkpoint-22667; XSIG=$R/x-sig/0.6b/s42/cosine/checkpoint-22667
S1=$VLM_CHECKPOINTS/campaign-siglip2-naflex-imagenet-10ep-arm-e-attn-copy/checkpoint-12520
uv run --no-sync python devtools/campaign_init_state.py n2a --lm $NDIST --tower $XSIG --out $R/init/n2a.safetensors
uv run --no-sync python devtools/campaign_init_state.py n2b --native $NDIST --stage1 $S1 --lm $XSIG --out $R/init/n2b.safetensors
uv run --no-sync python devtools/campaign.py submit n2a-sig-tower-ndist-lm --size 0.6b --init-state $R/init/n2a.safetensors
uv run --no-sync python devtools/campaign.py submit n2b-ndist-tower-sig-lm --size 0.6b --init-state $R/init/n2b.safetensors
```

`n2a` reads X-sig's tower with N-dist's text weights (embeddings, attention, FFN, norms, head; its visual siblings and stem are dropped); `n2b` turns N-dist's caption-trained backbone (stem, every layer with its visual siblings, final norm) into an ARM-E tower, with the 1152-wide readout of its Stage-1 checkpoint, read by X-sig's language model.
For a PORTAL-initialized connector (report PT1), run `campaign.py portal <n2 arm> --size 0.6b --init-state <n2 file> --target connector --base-init-state <n2 file> --out <new file>` first and pass the new file instead.

### Phase 1b

Every Phase-1b arm is launched the same way; `campaign.py list` marks the arms that need an input:

- `--stage1 <checkpoint>` for the native transplant or the external tower when the size has no default (4B and 8B, or a different Stage-1 run);
- `--teacher <checkpoint>` for the behaviour-distillation and weighted-CE arms (`d26-*`, `n6-weighted-ce`): the finished X-sig run of the same size; `n6-weighted-ce` pins its sha256 in the run's config;
- `--init-state <file>` for N2 and the PORTAL arms;
- LLaVA-ReCap-558K for the `pt3-*` and `pt7-*` arms, streamed from Azure (`yiming/llava-recap-558k`) unless `VLM_RECAP558K_WDS` in the profile names a local copy, with `--max-steps` for the fraction or pair count.

| Experiment   | Arms                                                                                                 | Factor                                                                                                                  |
| ------------ | ---------------------------------------------------------------------------------------------------- | ----------------------------------------------------------------------------------------------------------------------- |
| E1.1 at 1.7B | `n-none` ... `x-sig` with `--size 1.7b`                                                              | 8-GPU slice                                                                                                             |
| D2.2         | `d22-ret-w03`, `d22-ret-w3`, `d22-ret-cosine`, `d22-ret-first-half`                                  | retention weight 0.3 or 3; cosine-decayed or first half only (`vision_distill_transplant.distillation_weight_schedule`) |
| D2.3         | `s1-arm-e` then `n-dist --stage1 <its checkpoint>`                                                   | Stage-1 with an fp32 SigLIP2 teacher; DINOv3 and multi-teacher are not implemented (below)                              |
| S1-data      | `s1-arm-e-mix`, then `n-dist-mix` and `x-dist-mix` against `n-dist` and `x-dist`                     | Stage-1 on streamed ImageNet + CC12M + Places365 + Docmatix + WebSight; `-mix` arms read its final checkpoint           |
| D2.4         | `d24-layerwise`, `d24-intermediate-only`, `d24-final-target` (final-only is `n-dist`)                | the existing Stage-1 checkpoint transplanted                                                                            |
| D2.5         | `d25-direct`                                                                                         | SigLIP2 feature distillation from step 0, no Stage-1                                                                    |
| D2.6         | `d26-logit-kd`, `d26-attn-kd`, `d26-both-kd`                                                         | logit KD and/or text-to-image attention-map KD from X-sig                                                               |
| D2.7         | `d27-n-dist-vlr3`, `d27-n-dist-vlr10`, `d27-n-none-vlr3`, `d27-n-none-vlr10`                         | visual Q/K/V/O and patch stem at 3x or 10x the LR                                                                       |
| D2.8         | `d28-control`, `d28-conditional`, `d28-avr`, `d28-kv-copy`, `pt6-conditional-portal`                 | reader variants, all with retention                                                                                     |
| PT1, PT2     | `pt1-x-sig`, `pt1-x-dist`, `pt2-n-dist`, `pt2-n-none`                                                | PORTAL connector, per-layer per-KV-head K/V moment match, PORTAL stem                                                   |
| PT3, PT7     | `pt3-x-sig`, `pt3-n-dist`, `pt7-n-dist-pt2`, `pt7-x-sig-pt1`                                         | ReCap-558K fractions and pair counts                                                                                    |
| N4           | `n4-final-read`                                                                                      | text at every layer reads the final image rows (image-only pass first)                                                  |
| N5           | `n5-beta2`, `n5-second-pass`, `n5-full-mot`                                                          | Adam beta2 0.95; a second pass over the same 1.33M samples; visual FFN and norms on top of ARM-E                        |
| N6, N8       | `n6-weighted-ce`, `n8-pairwise`                                                                      | CE weighted by X-sig's per-token image gain; shuffled-image pairwise loss                                               |
| N9           | `n9-causal-image`, `n9-causal-1d-rope`                                                               | causal image rows; causal image rows with 1D RoPE (the 1.7B pilot's front end)                                          |
| SMA-60       | `n-reader`, `n-reader-avr`, `n-reader-sep`, `n-reader-text-kv`, `n-reader-kv-copy`, `n-reader-gains` | reader variants on N-dist's CE-only recipe, no retention, each compared with SMA-58's `n-dist`                          |
| SMA-65       | `n-twopass`, `n-twopass-sep`                                                                         | the two-pass model trained on its two-pass CE alone, without and with R-SEP's second-pass image softmax                 |
| midswitch    | `n-midswitch`                                                                                        | N-dist whose image rows use the text Q/K/V/O from layer 15 on (`visual_expert.layers` 0-13)                             |

PORTAL initial weights come from the arm's own model and data stream, on one GPU, before the run:

```bash
uv run --no-sync python devtools/campaign.py portal x-sig --size 0.6b --target connector --out $R/init/pt1-x-sig.safetensors
uv run --no-sync python devtools/campaign.py portal n-dist --size 0.6b --target kv --out $R/init/pt2-n-dist.safetensors
uv run --no-sync python devtools/campaign.py portal n-none --size 0.6b --target stem-kv --out $R/init/pt2-n-none.safetensors
uv run --no-sync python devtools/campaign.py portal d28-conditional --size 0.6b --target reader-o --out $R/init/pt6.safetensors
uv run --no-sync python devtools/campaign.py submit pt1-x-sig --size 0.6b --init-state $R/init/pt1-x-sig.safetensors
```

`portal` uses the first 1,024 training images (`--images`), one per microbatch; the connector and stem maps keep the top 512 principal directions (`--rank`), each K/V head its full 128 (`--kv-rank`).
K, V and the reader's O have no bias, so their maps match uncentered second moments, and the K map acts before the shared `k_norm`; layers are fitted in order, each pass seeing the earlier layers already mapped.
The run's `checkpoint-0` milestone holds the initialized model, which is what the PORTAL step-0 tests of Phase 0 evaluate.

### Phase 2: the scaling ladder

Each arm and size runs one WSD schedule to 5.3M samples (90,668 steps: warmup 680 steps, constant LR, then a linear cooldown over the last 20%), and every smaller rung is a cooldown branch from the main run's stable phase:

```bash
uv run --no-sync python devtools/campaign.py submit x-sig --size 4b --schedule wsd
# once the main run has passed each branch point:
for rung in 0.05m 0.1m 0.33m 1.33m; do
  uv run --no-sync python devtools/campaign.py submit x-sig --size 4b --schedule wsd-$rung
done
```

| Rung            | Steps  | Branch from main-run step | Cooldown steps |
| --------------- | ------ | ------------------------- | -------------- |
| 0.05M           | 850    | 680                       | 170            |
| 0.1M            | 1,700  | 1,360                     | 340            |
| 0.33M           | 5,667  | 4,534                     | 1,133          |
| 1.33M           | 22,667 | 18,134                    | 4,533          |
| 5.3M (main run) | 90,668 |                           | 18,134         |

A branch starts from the main run's full checkpoint (weights, optimizer, scheduler position, data stream; `trainer.branch_from_checkpoint`), so its samples are exactly the main run's first ones, and a requeued branch resumes from its own checkpoints.
Samples per step vary slightly with the token-budget batching; each run logs `samples_seen`.
The 4B and 8B arms that read a Stage-1 checkpoint (`n-dist`, `x-dist`) take it from the campaign's own Stage-1 run of that size: `campaign.py submit s1-arm-e --size 4b` (16 GPUs, global batch 1,024 images, 12,520 steps), then `--stage1 $R/s1-arm-e/4b/s42/cosine/checkpoint-12520`.
The cosine-vs-WSD check of the report is `--schedule cosine` against `--schedule wsd-1.33m` at 0.6B.

## Long runs, resuming and returning checkpoints

A full run saves a checkpoint 30 minutes (`VLM_STOP_MARGIN_MIN`) before its job's time limit, stops, and requeues itself (`scontrol requeue`); the requeued job resumes from that checkpoint and continues the same W&B run.
Set `AUTO_REQUEUE=0` to resubmit by hand instead (`RESUME=1` with the same command).
`RETURN_CHECKPOINTS=1` uploads a finished run's checkpoints to Azure at the end of its job with `checkpoint_return.py`; the runbook's step 12 still runs the same upload from the experiment checkout, which skips verified blobs and records them in the spec.

## Smoke and throughput benchmark

`--mode smoke` runs 4 optimizer steps (`--steps`) of the full schedule horizon on whatever GPUs the job has, into `<run>/<schedule>-smoke`, logging offline to W&B; with a debug QoS that allows one GPU, add `--gpus 1 --sbatch=--qos=debug`.
`--mode bench` runs 150 steps (`--steps`) on the preset slice and writes `bench.json`: the median step time after step 20, input tokens per step (`num_input_tokens_seen`, which counts an image's placeholder once, not its patch rows) and samples per step, peak memory, and the projected hours and GPU-hours of a 22,667-step run and of a 5.3M-sample ladder run; the bench checkpoint's weights are deleted afterwards.
Phase 0's benchmark is one bench run per arm type and size:

```bash
for arm in n-none n-dist x-none x-dist x-sig; do uv run --no-sync python devtools/campaign.py submit $arm --size 0.6b --mode bench; done
uv run --no-sync python devtools/campaign.py submit x-sig --size 4b --mode bench
```

## Open design calls

These need a decision before the arm runs; the code marks them in `campaign.py list`.

- **D2.3 DINOv3 and multi-teacher Stage-1.** Stage-1 and the transplant accept only the SigLIP2 teacher; a DINOv3 teacher (weights gated on Hugging Face, not cached) needs a teacher kind with its own normalization and register-token handling, and multi-teacher needs two readouts and per-teacher loss weights.
- **D2.5 compute matching.** `d25-direct` runs 22,667 steps; "equal total compute" with two-stage needs a chosen step count (`--max-steps`).
- **PT3/PT7 data sizes.** The ReCap-558K fractions are set by `--max-steps`; the steps per fraction come from the benchmark's samples per step.
- **N5 full MoT on N-dist.** `n5-full-mot` builds the visual FFN and norms from the language weights on N-none; on top of N-dist it needs a Stage-1 run with attention and FFN experts.
- **N2 connector LR.** 1e-3, the LLaVA projector-alignment LR, for the 2,000-step connector-only runs.
- **D2.6 attention KD weights.** Margin and distribution weights 1.0 each.
- **WSD warmup.** 680 absolute steps (Phase 1's 3%), so the 0.05M rung has no constant phase.
- **N9 1D RoPE alone.** The bidirectional `image_encoder` mask is implemented only with the 2D M-RoPE path, so the 1D-RoPE arm also makes image rows causal.
- **Stage-1 layerwise at 36 layers.** Layerwise targets are defined for 28-layer students only; the campaign's Stage-1 is final-only at every size.

## Validation on Tillicum

Smoke runs at 2026-10-14 (4 optimizer steps of the full 22,667-step horizon, one H200, `--mode smoke`; logs and run directories under `/gpfs/scrubbed/jiawei/svlm-campaign-train-code/smoke/`):

| Run                                                     | Jobs           | Result                                                                                                                                                                                        |
| ------------------------------------------------------- | -------------- | --------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| `n-none`, `n-dist`, `x-none`, `x-dist`, `x-sig` at 0.6B | 361020, 361058 | 4 steps each, finite losses, `checkpoint-4` saved; every trainable tensor fp32 (`precision-contract.json`); about 13 samples per step on one GPU (16k tokens), so about 52 on the 4-GPU slice |
| `n2a-sig-tower-ndist-lm`, `n2b-ndist-tower-sig-lm`      | 361021         | init states from the fp32 precision control (an N-dist with retention) and the 2026-08 SigLIP2 external run cover 99.8% of the weights; only the 2.2M-parameter connector trains              |
| `n-none` on 2 nodes x 1 GPU, DDP and ZeRO-2             | 361059         | `srun` + c10d rendezvous across g001 and g023, world size 2; ZeRO-2's losses equal DDP's at steps 1-2 and stay within 8e-4 relative over 6 steps                                              |
