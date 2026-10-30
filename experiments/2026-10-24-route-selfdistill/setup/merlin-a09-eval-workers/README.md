# Remaining checkpoint evaluation: item workers (a09)

The owner authorized relaunch on 2026-10-28. Firstmate comment 6468322191 authorizes evaluation scripts from merge `462646cc02d55dd03df0a5778a3f2dcc887c18af` for unstarted evaluation. Original training, model source, checkpoint identities, sample membership, precision and seeds stay pinned. Exact evaluator bytes and approval are in [authorization.json](authorization.json).

The previous eight attempted continuation jobs failed at `local-checkpoint` after 1200 seconds, before scoring. Remaining 25 checkpoint jobs were not submitted. All eight caption jobs and two three-pass CPU judges completed and are preserved. Public prior receipts are in [evidence/previous-workers.json](evidence/previous-workers.json.gz).

This fresh package uses at most eight source range readers total, source-order full SHA256 plus full local SHA256, source identity checks, atomic file publication and strict whole-cache reuse. Original partials remain untouched. The new cache namespace is `/tmp/small-vlm-eval-checkpoint-ranged-v2`. Copy progress includes bytes, elapsed time, throughput and current free disk; each checkpoint copy has an 1800-second bound. No GPU allocation copies the training corpus. Runtime/model/eval inputs retain manifest-bound worker-local caches, serialized by the staging lock; runtime reads also have an eight-stream bound.

Each job requests one H100, eight CPUs and 128000 MiB, with a 9000-second outer limit. COCO, ReCap, geometry and centroid components run sequentially in fresh parent processes, preserving independent numerical backend settings. Each uses eight item workers from the approved evaluator. Job-scoped CUDA MPS is attempted when available and stopped on exit; ordinary CUDA scheduling is the fallback. No artificial GPU load or platform rule bypass. The original model-specific attention helper stays at the respective scientific head; PR80 predates self-distillation helper imports.

The fixed C01 queue first runs PR80 N/1000 and PR82 S/1000. Other GPU jobs require both output gates. Six unsubmitted CPU judges can run independently (two maximum). No automatic retry, recurring automation, training rerun or new experiment is included. Existing submit invocations are consumed; every new config is also one-shot. A failed or unknown outcome stops further dispatch.

## Review storage after completion (2026-10-30)

All consumers are terminal. The local review copy of `benchmark-manifest.json` is now losslessly gzipped; `benchmark-manifest-storage.json` records its original bytes/SHA. Remote deployed files and source pins are unchanged. This consumed launch package must not be rerun.
