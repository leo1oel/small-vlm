# PR80 compute-node Hub-stream benchmark a03

Fresh one-shot CPU job after successful exclusion preparation. Scientific checkout remains ca9812f3ee6eee3ea9064af6a94aa1f26fdf62ce. Zero GPUs, 8 CPUs, 48,000 MiB; 7,200-second outer limit includes bounded runtime/input preparation and the approved 3,300-second benchmark limit.

The original benchmark_stage1_stream.slurm runs `sources mix`: each of five pinned sources for 120 seconds, mixture for 900 seconds plus state resume, rank 0/world 4/batch 128/need 157. Only the approved ImageNet Hub fallback overrides are applied. HF_TOKEN resolves from the runner 1Password reference at job start through the existing pinned auth adapter, in memory only. Runtime and HF/dataset caches are worker-local; the two exclusion files get full SHA verification before use. No corpus staging or model training occurs.

Public receipts include worker phases, input identities, value-free auth receipt, numerical source/mix results, and benchmark-gate.json. A loader-bound result is a completed measurement with smoke_allowed=false; it requires the spec-authorized local prefetch/cache path before Stage-1. Completion alone does not authorize training. Private subprocess logs are never inspected or published.

submit.py consumes a new control directory before its only scheduler call. An unknown outcome requires receipt/platform reconciliation and must not be replayed. Existing a01/a02 controllers remain consumed. No automation is created.
