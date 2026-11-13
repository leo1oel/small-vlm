# Resume the approved runs with complete HDFS inputs

The original corpus is now present on HDFS: 2,116 files, 575,135,408,302 bytes. The active-input mirror also completed: 13,711 unique objects, 78,387,067,380 bytes. Startup validation remains metadata-only as explicitly requested; no repeated full corpus readback was reinstated.

The previous SMA-67 smoke `de1ab5996432553c` failed before any training step. Its runtime phase began at 18:07 UTC and timed out at 18:37; the required `READY-67-68` receipt appeared at 20:52. The new packages require the small input-readiness receipts before reserving GPUs and preserve the failed task unchanged. They keep the original scientific commits, dataset identity, arms, seed, anchors and four-H100 shape.

```text
complete existing HDFS inputs
  -> SMA-67 smoke 3bfbaed53ee5da4c (4 H100)
  -> SMA-68 smoke 466bc26922478deb (4 H100)
  -> original smoke-gated formal training and evaluation
  -> verified Azure delivery and GitHub receipts
```

Both smoke submissions have durable native receipts; this update does not claim training steps or completed experiments. Read-only preflight timeout is now 300 seconds. Transport failures after a submission are reconciled against its exact durable receipt and never trigger a replay. One deployment lost its SSH response after succeeding; all remote package hashes and its receipt were read back before continuing, without redeploying.

SMA-66 cost recovery `ea9fadd82b99759b` completed and its result archive passed Azure full-byte readback. Three of the sixteen remaining-delivery entries are accepted; the thirteen prescribed evaluations continue through the restored finite queue. The formerly blocked single-diagnostic package passes its read-only preflight. The existing historical recovery archive job remains separate and continues; no completed training or delivered output was repeated.

Input preparation across the already approved tasks is bounded to 64 total source readers, with each original task retaining its GPU shape. Future evaluation/runtime packages reuse the completed HDFS mirror and stage verified caches on their own workers. Newly produced checkpoints retain their approved output paths and are returned to Azure. Four startup-readiness checks and seventeen downstream CPU tests passed; future evaluation inputs match the existing mirror for all 8,649 files per experiment.

The finite launch, result-delivery and formal-publication continuations now follow attempt a08. The original per-arm evaluation scope, one judge pass and five checkpoint steps are unchanged. Closeout is still incomplete: all requested data must have verified Azure receipts and those paths must be recorded in the PRs. Merge is not a closeout gate.

See [status and bound evidence](status.json). Earlier launch and upload snapshots are historical.
