# Smoke 1 four-step precheck with node-local training data

The selected route is persistent NAS → verified worker-local copy → unchanged
training launcher. No Azure streaming benchmark is a prerequisite. The user
selected this route and requested allocation early; the allocation supervisor
is described in `smoke1-local-allocation.md`.

The child attempt is `train-precheck-local-a02`. It runs the original
`train_precision_control.slurm control fp32 smoke`: four H100s, 32 CPUs,
512000 MiB RAM, NPROC=4, GA=2, 8,000 tokens per rank, seed 42, full 22,667-step
schedule horizon and exactly four updates. Core stays at
`54d535b3f5d681fca4a3f1bf1d1cf635cd5a42b1`. Resume and auto-requeue are off.

Inputs are:

- NAS corpus: `$VLM_SCRATCH/datasets/encoder-recap-clean-v1`.
- Downloader receipt: that directory's `download-completion.json`, with
    `status=verified`, pinned `pipeline_state_sha256`, and exactly 2,116
    `files` records containing original relative `path`, `size_bytes`, `sha256`.
- Local corpus: `/tmp/small-vlm-seed-data/encoder-recap-clean-v1`.
- Pinned runtime archive SHA256:
    `b655560cb0c67a52669c86782fdb0695417872b68c1a9b26f88049607e1b5180`.
- Existing passed GPU compatibility completion, pinned HF snapshots and ARM-E
    checkpoint; online W&B via the private mode-600 token path already in YAML.

`stage_local_dataset.py stage` runs after runtime staging. It refuses network
or RAM-backed destination storage and requires the full corpus byte size plus
32 GiB free at that moment. Sixteen parallel file copies use 4 MiB buffers,
check source metadata remains unchanged and hash every copied byte against the
verified NAS receipt. Original shard-manifest archive SHA256 values are checked,
as are the pinned pipeline state, 705 shards and 7,046,382 samples. The original
names, tar/idx bytes and manifest layout are preserved, so the original loader
selects the same order. There is no repeated serial hash scan of NAS tar files.

A completed local copy has `.local-complete.json` and `.local-files.json`.
Reuse requires the same host, downloader receipt hash, original metadata hashes
and all local file stat fingerprints. Partial copies are refused. Worker
`data-stage.json` and `data-files.json` bind that copy to the actual native job.
The helper's `verify` mode checks an existing complete copy without recopying.

Runtime staging is bounded at 900 seconds, data staging at 7,200 seconds, and
the original training process at 1,800 seconds. The child aggregate limit is
10,200 seconds; standalone outer limit is 10,800. These are process bounds,
not guarantees of platform lifetime. No dummy GPU work or retry is performed.

The create-only worker directory is
`$VLM_SCRATCH/setup/train-precheck-local-a02/worker`. Its completion schema stays
`small-vlm-merlin-train-precheck/v1`; passed means exit zero and the original
checkpoint-4 with global_step 4. Artifacts include `compatibility-gate.json`,
`runtime.json`, `data-stage.json`, `data-files.json`, `inputs.json`, `cuda.json`,
`train-precheck.log`, `training-result.json` and `completion.json`.

The new a02 checkpoint path is
`$VLM_RUNS_ROOT/2026-10-14-seed-onboarding-smoke-smoke-a02/control/fp32/smoke/checkpoint-4`.
Existing run or worker roots are never overwritten. Under the supervisor,
completion is published when this child finishes, while the native allocation
stays alive for external four-image evaluation/judge. Both child receipts use
the same actual allocation ID; `SLURM_JOB_ID` is only its filename-compatible
alias, and `scheduler_is_slurm` is false.
