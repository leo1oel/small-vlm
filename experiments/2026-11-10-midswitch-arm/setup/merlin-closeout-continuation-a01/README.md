# PR114 / PR115 / PR116 Seed continuation

Acceptance: all requested artifacts verified on Azure plus published GitHub PR records. Merge, W&B sync and separate Tillicum scientific acceptance are not delivery gates.

The active submission owner is `launch_coordinator_a02.py` with journal `launch-coordinator-a02/`. It retains the existing approved closeout entries, waits for the full original HDFS mirror, and submits the original four-step smoke and three formal arms only after their exact gates. One failed read-only budget query stopped its predecessor before any new submission; current budget observation passed and no workers were restarted. No queued or unknown scheduler invocation is replayed.

`finish_coordinator.py` is running with journal `downstream-coordinator/`. It waits for actual 22,667-step terminal training receipts, prepares one final evaluation and one five-checkpoint model return per arm, submits one 300-image CAPEval judge pass, then inventories all terminal outputs. One CPU-only artifact job per experiment stages data on actual local disk, creates lossless archives, verifies full Azure readback and checks exact coverage. The final collectors independently download the Azure manifest and plan before publishing results to PR115/114 and the completed delivery ledger to PR116.

All current 67/68 downstream adapters remain unsubmitted while formal training is pending. The approved heads, seed 42, arm definitions, four training GPUs and evaluation counts are unchanged. Model-return records omit optimizer state as specified; separate recovery archives include retained optimizer and resume outputs. Private diagnostics, credentials, runtime caches, external links and preparation partials are excluded from public archives and listed in the census.

New checkpoint preparation uses a single bounded eight-reader pool per job, source-stream SHA in file order, complete local SHA, unchanged-source checks and atomic cache publication. Verified cache identity is reused. The global budget remains at most sixteen readers and two parallel pools, including existing reservations. Seventeen CPU fixtures pass; no GPU benchmark was added. The judge-before/after tier_a.json transition has an independent immutable pre-judge snapshot.

The recovery delivery is already running as native CPU job `64bba955f90a2282` (8 CPU, 0 GPU). Existing recovery and SMA66 collectors continue separately. SMA66 inference-cost job `b0f4e3ca964cb6fb` remains on its frozen serial checkpoint-copy adapter; its low-utilization alert and public phase receipt are retained. Actual worker failures stop their continuation for diagnosis rather than trigger an automatic job retry.

Controllers are finite (96 hours). Check public `error-public.json`, `STOP`, invocation and submission receipts before any intervention. Editing a running Python source does not update the process. Preserve original workers, copies, outputs and journals. Do not run a historical controller again.

[Bound source snapshots and live public receipts](status.json). These are preparation/execution records, not successful training or Azure delivery receipts.
