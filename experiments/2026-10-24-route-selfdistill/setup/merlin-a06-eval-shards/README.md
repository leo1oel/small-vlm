# 2026-10-24-route-selfdistill: finite caption recovery (a06)

The original four evaluations were killed by the platform; `native-terminal.json` records all eight terminal allocations across both PRs. All training and all eight final score units remain complete. This package changes orchestration only; scientific code stays at `0c06930c2717cca10d9494822fbb57f97b1bcb8c`.

Each of four jobs uses one H100 and eight CPUs. Four concurrent evaluator processes on that same GPU each receive a fixed disjoint list of missing images, plus one previously completed image as a validation anchor. The first generated anchor must match its saved caption exactly before that process handles any missing image. The frozen original evaluator retains greedy decoding, 2048 maximum new tokens, MATH SDPA, the original checkpoint and all image bytes. Only model-file loading is mapped to SHA-verified local bytes; output provenance retains the original checkpoint identity. Merge rejects missing, duplicated, changed or unknown work, and preserves every original caption verbatim.

Runtime, model assets, checkpoint and CAPEval inputs stage to real worker-local disk under one worker lock, with eight total read streams, full SHA validation, atomic file publication and strict inode/device/size/mtime/ctime/mode reuse. No training corpus is copied. Public receipts expose phases, copy bytes/rate/free space, child checks and actual DCGM SM Activity if the platform permits reading it. GPU-Util is never substituted for SM Activity.

Each job exits when its fixed work completes, with a 150-minute outer safety limit. No timer, automatic requeue, repeated restart or artificial load exists. A shared locked ledger caps both experiments at eight submitted/unknown/nonterminal GPU reservations; slots are not reused until native terminal evidence is recorded.

`remaining-work.json` preserves the unstarted milestone and S two-pass units for later finite checkpoint jobs, followed by the original three CPU judge passes per arm, statistics and checkpoint returns. This first package submits caption work only. Scientific acceptance remains pending.

Synthetic CPU validation: 28 fixtures cover byte hashes, concurrent-copy bounds, strict cache reuse, interrupted/corrupt refusal, exact partitions/merge/anchor equivalence, and one-shot submission/budget/unknown-outcome handling. Tests make no scheduler call and do not load models.
