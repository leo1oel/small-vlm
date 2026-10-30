# Parallel checkpoint delivery r02 — 2026-10-30

Owner requested parallel/multiple-shard delivery. Original r01 was deliberately stopped through its existing STOP interface after a new checkpoint record was fully verified. This is an operational handoff, not a training/evaluation failure. The parent terminal/STOP/config/W&B/record/cache hashes are pinned; no r02 worker may overlap a live parent.

Retained: 11 complete checkpoints. Remaining: 19, split into two disjoint byte-balanced CPU jobs (10 / 9 checkpoints, 34674016745 / 31569971793 bytes). Across both PRs: four jobs, each 8 CPU / 32 GB / zero GPU, 24-hour hard bound. Each job has one Azure upload/readback stream; original checkpoint cache stays at eight bounded readers and one worker-local staging lock. Final checkpoints are visited first within each owned run. Scientific heads, data, settings and files are unchanged.

Full SHA/byte verification and strict cache identities are retained. Already verified Azure blobs are skipped by the original uploader. Verified local caches are reused only after the original strict stat/manifest check; old incomplete caches are preserved and a separate r02 cache namespace is used, never marked complete. Per-file receipts and disjoint per-run checkpoint records are durable. W&B was already verified and is not replayed.

`aggregate.py` runs only after both shard completion/return gates pass. It merges the pinned r01 records and shard records, rejects duplicate/missing checkpoints and path/size/model-SHA mismatches, and emits canonical fetch-compatible records plus a delivery gate. Scientific acceptance remains with the captain. Original checkpoints stay on Merlin.

52 CPU fixture cases passed without real scheduler calls, secrets or network: cache bounds/corruption/partial/atomic reuse, original Azure readback/resume, consumed-submit refusal, disjoint complete coverage, parent terminal binding and exact merge. No recurring automation, old controllers or scientific runs are restarted. Config/submit invocations are one-shot and consumed after submission.
