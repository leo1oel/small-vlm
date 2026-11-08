# SMA-62 prescribed closeout, a02

Eight one-H100 jobs: one final tier-A plus own 200-image router probe and one
four-checkpoint milestone job per approved arm. All use seed-42 retained
checkpoints from the completed formal jobs at 419d042f. No training is invoked.
Final tier A generates 300 captions for a separate three-pass CPU judge. The
1,000-image static X-dist ceiling is retained and is never rerun here.

The runtime, models, benchmark inputs and checkpoints use the existing bounded
worker-local cache under one staging lock. Full streamed/source and local SHA,
strict inode/device/size/mtime/ctime/mode reuse and atomic publish are retained.
Partials are preserved and fail closed. No corpus or optimizer is copied.

Every fresh configuration pins all code, operational sources, completed training
receipts and checkpoint identities. An existing control or output rejects
submission. Unknown scheduler outcomes require reconciliation, never replay.
Scientific and in-flight source files are unchanged.
