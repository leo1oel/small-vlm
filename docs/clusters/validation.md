# Validating a cluster against Tillicum

Before an external cluster's runs feed the campaign, Phase 0 checks three things on it, in order, after the [runbook](../onboarding-external-agent.md#runbook)'s steps 1-9 (profile, environment, secrets, GPU smoke and egress, inputs):

1. **The cluster's facts** match what the plan assumes, or the work stops ([below](#1-record-the-clusters-facts)).
1. **A 300-step replay** of the fp32 control trains the same numbers as Tillicum ([below](#2-replay-the-fp32-control)).
1. **The data sources** keep up: Azure streaming, and whether Hugging Face streaming could replace it ([below](#3-measure-the-data-sources)).

Each is one short Slurm job; record what each printed on your cluster's profile page (`docs/clusters/<cluster>.md`) and in the Phase-0 spec's Results, with the job ids.
The campaign design (`svlm-paper-exp-design`, section 5.2) budgets every phase on the assumptions of step 1, so a cluster that differs needs the captain's decision before Phase 1.

## 1. Record the cluster's facts

```bash
devtools/submit.sh train --gpus=1 --cpus-per-task=1 --mem=8G --time=00:10:00 devtools/cluster_facts.slurm
devtools/submit.sh train --gpus=1 --cpus-per-task=1 --mem=2G devtools/check_egress.slurm
```

`cluster_facts.slurm` runs on one GPU of a training node and prints, for each assumption, `assumption <name>: ok|STOP|unknown (<the fact>)`, ending with `cluster-facts: ok` or `cluster-facts: STOP (<names>)`.
`check_egress.slurm` (runbook step 8) answers whether the training nodes reach Azure and Azure OpenAI at all, and the `azure` step of [step 3](#3-measure-the-data-sources) how fast.

| Assumption (design section 5.2)                              | Answered by                                                                                        |
| ------------------------------------------------------------ | -------------------------------------------------------------------------------------------------- |
| H100/H200-class GPUs with at least 80 GB each                | `cluster_facts.slurm` `gpu-memory`                                                                 |
| 8 GPUs per node, so 4- and 8-GPU slices stay inside one node | `cluster_facts.slurm` `gpus-per-node`                                                              |
| NVLink between a node's GPUs                                 | `cluster_facts.slurm` `nvlink`                                                                     |
| InfiniBand or RoCE between nodes for 16-GPU slices           | `cluster_facts.slurm` `fabric-16gpu`                                                               |
| A wall limit of at least 24 hours per job, with resubmission | `cluster_facts.slurm` `wall-limit` (the partition's limit; the QoS limits are printed beside it)   |
| At least 1 TB of scratch                                     | `cluster_facts.slurm` `scratch` (free space under `VLM_SCRATCH`)                                   |
| The torch 2.14.1 / CUDA 13 stack runs                        | `check_gpu.slurm` (runbook step 8) ending `gpu-check: ok`                                          |
| Training nodes reach Azure and the Azure OpenAI judge        | `check_egress.slurm` on the `train` shape: `azure-blob-egress` and `azure-openai-egress` reachable |
| At least 1 Gbit/s per node to Azure                          | step 3's `azure` step: `rx_mb_per_s` of its steady state, against 125 MB/s                         |

**Stop on a mismatch.**
When any line says `STOP` or `unknown`, or `check_gpu`, `check_egress` or the Azure rate falls short, do not start Phase 1: write the facts into the Phase-0 spec's Results and a comment on its PR, and wait for the captain.
Smaller GPUs (40-48 GB) mean ZeRO-2 for 4B and ZeRO-3 or 32 GPUs for 8B and about 1.5 times every budget; slices that span nodes without a fast fabric change throughput and the comparisons that assume one slice shape; a wall limit under 24 hours needs more resubmissions than planned.
Keep the budgets as planned until the captain decides; never change a slice shape or arm to fit the cluster on your own.

## 2. Replay the fp32 control

`devtools/replay_validation.slurm` trains `exp-native-qwen3-siglip2-naflex-arm-e-attn-copy-continued-distill-caption-full` with fp32 master weights and the default throughput levers for 300 optimizer steps of its full 22,667-step schedule, then compares what it logged with `devtools/compare_replay_curves.py`.
It reads what every Stage-2 run reads: encoder-recap-clean-v1 (the local copy, or the Azure stream when the profile sets `VLM_RECAP_WDS`), the ARM-E Stage-1 checkpoint (`fetch_azure_assets.py --only checkpoint`), and `Qwen/Qwen3-0.6B` and `google/siglip2-so400m-patch16-naflex` in the Hugging Face cache.

```bash
devtools/submit.sh train --time=01:00:00 devtools/replay_validation.slurm <name>
# the 1-GPU shape, under a short QoS when the cluster has one
devtools/submit.sh train --gpus=1 --cpus-per-task=8 --mem=150G --time=00:45:00 devtools/replay_validation.slurm <name>
```

The job writes `$VLM_RUNS_ROOT/replay-validation/<name>-<job>/` with `train.log`, `trainer_state-300.json` (the curves at full precision), `meta.txt` (shape, cluster, host, commit), `gpus.txt`, the provenance files and `replay-compare.txt` / `replay-compare.json` with the verdict; the step-300 checkpoint is deleted.
It takes about 8 minutes on one H200 and a few minutes on four.

**Slice shapes.**
Every shape keeps 8 x 8,000 tokens per optimizer step, so gradient accumulation is 8 divided by the GPU count, and runs 8 loader workers per rank, because the worker count is part of the sample order.
A shape is named `<GPUs>xgpu-ga<GA>`, has its own token stream, and is compared only with Tillicum runs of that shape: the 4-GPU replay is the one that counts, since every 0.6B comparison runs on 4-GPU slices, and the 1-GPU replay is a cheaper first check.
1, 2, 4 and 8 GPUs are possible; a 16-GPU slice would need a 4,000-token budget, which is a different run.

**The rule.**
A replay passes when it consumed exactly the reference run's token stream (`num_input_tokens_seen` equal at every step), logged no non-finite loss or grad norm, and each of the four metrics of [training-throughput.md](../training-throughput.md#validation) against the reference run is no larger than the largest value among Tillicum's own recorded runs of that shape, compared pairwise either way round.
Values come from the trainer's console records (four significant digits), as the original validation computed them.

| Metric                  | Definition                                                    | 4xgpu-ga2 band |
| ----------------------- | ------------------------------------------------------------- | -------------- |
| Mean abs rel loss diff  | mean over steps 2-300 of \|a - b\| / a                        | 0.0685%        |
| Max step diff           | the largest of those per-step differences                     | 0.399%         |
| 50-step MA diff at 300  | \|MA50(b) - MA50(a)\| / MA50(a) over steps 251-300            | 0.0255%        |
| Grad-norm diff after 50 | mean over steps 51-300 of \|a - b\| / a for the gradient norm | 2.17%          |

**Recorded Tillicum runs** (`devtools/replay_reference/control-fp32-300.json`):

| Shape     | Runs                                                                                                                                                                                                                                                                                   | Reference |
| --------- | -------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- | --------- |
| 4xgpu-ga2 | jobs 354162, 354163 and 354177 (levers off, today's `trainer.throughput_levers=false`) and 354164 (default levers), 4xH200, 2026-10-10: the validation runs of [training-throughput.md](../training-throughput.md#validation); job 361023 at `main` on 2026-10-14, identical to 354164 | 354164    |
| 1xgpu-ga8 | jobs 360986 (at `acfb51d`) and 360987 (at this branch on `main` `bef9607`), 1xH200, 2026-10-14; bitwise identical in every logged loss and grad norm, so the shape takes the 4xgpu-ga2 band (`band_from`)                                                                              | 360986    |

The 4-GPU runs were made on the throughput-lever branch (`afcc263`), whose Stage-2 computation is the one on `main`: later commits on that path changed formatting, typing, launchers, logging and an opt-in attention gate that defaults off, and a replay at `main` reproduces them (job 361023, below).
Tillicum's 1-GPU replays are deterministic, identical to the last bit across two jobs and two commits, so their own spread is zero and the 1-GPU shape is judged by the 4-GPU band, Stage-2's measured run-to-run noise.
Each recorded run, compared with the others, passes the rule, which is how the band was chosen: three levers-off runs alone give a 0.0138% moving-average band that the accepted default-lever run exceeds against one of them (0.0255%).
`compare_replay_curves.py record <train.log> --shape <shape> --name <name> [--band] [--reference]` adds a run to the reference file, which is how these were recorded.

**When it fails.**
A token-stream mismatch means the data differ: another copy or revision of encoder-recap, another loader worker count, or another GPU count than the shape says; fix that before reading the losses.
Loss and grad-norm differences with an identical token stream come from the numerics: GPU type and kernels, the torch or CUDA build, or a precision setting.
Record the GPU model and environment from `meta.txt`, `gpus.txt` and `env-torch-<job>.txt`, and do not compare that cluster's runs with Tillicum's without a matched anchor run ([onboarding-external-agent.md](../onboarding-external-agent.md#comparing-across-clusters)).

## 3. Measure the data sources

`devtools/benchmark_streaming_sources.slurm` measures, for one rank of a 4-GPU job on a training node without a GPU (8 CPUs), what the campaign design asked before any decision to stream training data from Hugging Face (its section 5.3, steps 2-4):

- `azure`: `benchmark_data_loader.py` streaming encoder-recap-clean-v1 from Azure with 8 MB cache lines and 8 workers, as [data.md](data.md#streaming-or-downloading) measured it.
- `throughput`: `benchmark_hf_streaming.py` streaming LLaVA-ReCap-CC12M (pinned revision) through `datasets` and torchdata's `StatefulDataLoader` with 8 workers, decoding every image, logging samples/s, payload and network MB/s, and every Hub request and HTTP 429 the workers made.
- `resume`: 2 ranks x 2 workers, each reading 10,000 samples uninterrupted and again with the loader state saved after 5,000 and restored into a fresh loader, with and without `.shuffle()`; reports whether the resumed half is exactly the uninterrupted one.
- `split`: rank 0 of 4, 8 and 16 ranks on the 943 parquet files, with the shards it is given and the bytes it downloads per sample it keeps.

```bash
devtools/submit.sh train --gpus=0 --cpus-per-task=8 --mem=64G --time=01:00:00 devtools/benchmark_streaming_sources.slurm
```

Name steps after the launcher to run only those (`... benchmark_streaming_sources.slurm azure throughput`); `DURATION` (seconds per throughput measurement, default 600) and `HALF` (samples per resume half, default 5000) come from the environment, and the default run takes 40-50 minutes.
The job installs torchdata 0.11.0, which the training env does not include, into `$VLM_SCRATCH/pylib-torchdata-0.11.0` with `uv pip install --target`, so its node needs `uv` and PyPI access.
Results land in `$VLM_RUNS_ROOT/streaming-sources/<job>/` (`azure.jsonl`, `hf.jsonl`, and `results.json` with the verdict).

The verdict applies the design's rule: Hugging Face streaming is acceptable for training only if one rank sustains at least twice what it consumes (38 samples/s per GPU for the 0.6B default-lever run, `--consumption`) with no HTTP 429, and resume is exact.
Otherwise the data come from Azure, staged once as our WebDataset ([data.md](data.md#campaign-datasets)), streamed or downloaded.

## Tillicum's own results

Run on 2026-10-14 at this repository's `main`, as the reference an external cluster's numbers sit beside.

**Facts** (job 361022, `gpu-h200`): every assumption holds: NVIDIA H200 with 143,771 MiB, 8 GPUs per node, 18 active NVLink links per GPU, eight 400 Gb/s NDR InfiniBand ports per node, the partition unlimited with the `normal` QoS at 24 hours, and 258 TB free under `/gpfs/scrubbed`.

**Replay**: the 4-GPU replay at `main` (job 361023, 3 minutes in all) logged the same loss, grad norm and token count at every step as the recorded reference run 354164 from four days earlier, so it passes with every metric at 0, and the two 1-GPU replays (jobs 360986 and 360987) were identical to each other in full precision.

**Data sources** (job 361016, one rank on 8 CPUs of a `gpu-h200` node, 1 GbE):

| Step         | Result                                                                                                                                                                                                                                                                                                 |
| ------------ | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------ |
| `azure`      | 372 samples/s per rank after a 4-minute warm-up at 59 MB/s (job 361086), as [data.md](data.md#streaming-or-downloading) measured; the same step in job 361016 stopped after a minute on `Unexpected end of tar file` for shard 22, whose Azure copy matches its manifest, so a read failed transiently |
| `throughput` | 1,583 samples/s per rank after the first 2 minutes (49 KB of image and caption per sample, 78 MB/s, two thirds of the 1 GbE link), 42 times what a 0.6B rank consumes; 2,098 Hub requests in those 6 minutes (about 350 a minute), no HTTP 429                                                         |
| `resume`     | not exact: without `.shuffle()` 99.84% of the 5,000 resumed samples match the uninterrupted run, with `.shuffle()` only 37-38%; none repeats the first half                                                                                                                                            |
| `split`      | 943 files divide by none of 4, 8 or 16 ranks, so rank 0 is given all 943 and keeps one sample in N: 305, 542 and 1,104 KB downloaded per kept sample at 4, 8 and 16 ranks, against 50 KB of payload                                                                                                    |

So Hugging Face streaming fails the rule on resume alone, as the design expected: a requeued job would not see the samples an uninterrupted one sees.
Its request rate is the other risk: one rank's 350 requests a minute are about 1,750 per 5-minute window, against Hugging Face's 3,000 for anonymous clients per IP, so a node of ranks sharing one address would be throttled.
The campaign stages its data to Azure instead ([data.md](data.md#campaign-datasets)).
