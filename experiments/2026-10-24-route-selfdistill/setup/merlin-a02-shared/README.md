# Owner-approved shared input preparation (a02)

This is an operational adapter for the exact approved scientific head `0c06930c2717cca10d9494822fbb57f97b1bcb8c`. The owner's direct instruction replaces worker-local corpus copies with one persistent shared copy. No model, dataset revision, sample order, seed, arm, optimizer or training/evaluation setting changes.

CPU preparation: 0 GPUs, 32 CPUs, 128000 MiB, 48-hour outer safety limit. There is no three-hour cache deadline. The job copies 15,765 files / 585,613,985,799 bytes (ReCap, model/prior, and all prescribed evaluation inputs), using eight total copy read streams and four verification streams in a separate phase. Every byte is checked against its original producer SHA before publication. Source file identities are checked before/after copy and verification. Files become read-only; the whole-cache marker is written last. Partials are retained and never reused based on existence or size.

Shared path:
`/mnt/bn/tiktok-mm-5/aiic/users/liushuai/small-vlm-seed/shared-inputs/stage2-9321fec2670e7ced65e3e47f5e1e0a455bb4c19a3006bc293de9c141285c4315`

This copy is retained for PR82 and SMA-57 Stage-2. GPU consumers must verify the CPU completion SHA, manifest and per-file inode/size/mtime/ctime/mode, plus the logical NAS mount and root UUID. Linux device numbers can differ between mount namespaces: producer files must share the producer root device and consumer files the consumer root device. The mapping is recorded explicitly; any other identity mismatch fails closed. No corpus copy or full corpus rehash runs on GPUs.

The existing scientific launcher reads this root through VLM_RECAP_WDS, VLM_DATASETS, VLM_HF_HOME, VLM_CHECKPOINTS, VLM_BENCHMARKS, VLM_COCO1000 and VLM_IMAGENET. Runtime executable dependencies may still be cached locally using the pinned existing runtime helper. Shared files are the original exact bytes. GPU throughput is still unmeasured; shared placement alone does not establish performance or smoke acceptance.

`prepare-shared-a02` is a one-shot CPU submission. Its predecessor receipt proves the a01 preparation TimeoutError before any optimizer step. Never replay either controller, delete partials or hot-edit a running package. The shared completion must pass before a fresh smoke config can pin its receipt. The original world4/four-step smoke and three COCO20 gates must pass before the four formal jobs. No timer, automation or background monitor is created.

The combined manifest exceeds the repository 5 MiB per-file cap, so its exact bytes are stored as `all-inputs.json.gz` (lossless, deterministic gzip). `manifest-storage.json` pins both forms. Deployed workers read the original `all-inputs.json` bytes and SHA; this archival representation does not modify the running job. Restore with gzip decompression and verify the original SHA before deploying a future package. `input_cache.py`, where present, supports retained local-cache regression fixtures only; the shared preparation worker does not call it.
