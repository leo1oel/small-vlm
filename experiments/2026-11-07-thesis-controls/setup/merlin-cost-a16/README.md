# SMA-66 prescribed six-path inference cost

Prepared only; no configurations or native jobs. Scientific code stays at
9acf895ea5568ef2976b2d59b98e28cb93f0d538. One H100, eight CPUs, 128 GB,
six hours; 100 images, default five warmup images, 32 decode tokens,
MATH SDPA and bf16, exactly the approved inference_cost.py arguments.

Paths: X-dist (single), P+R (two_pass), P+SEP (two_pass), P-none (two_pass),
R-SEP (single) and R-JOINT (single), all in one job. Actual successful
SMA-66 three-arm and SMA-65 P+R training receipts, full 22,667 metrics,
post-warmup gates, native submissions and checkpoint inventories are required.
Both scientific heads are checked against their own training receipts.

One worker-local lock serializes runtime, model and checkpoint staging;
eight total NAS readers, full byte/SHA checks, strict identity reuse, atomic
publication and partial preservation are unchanged. No training-corpus copy.
All checkpoint sidecars stay original. Public sanitized exception receipts
are used; private logs remain unread. The source budget must pass immediately
before submission. No extra arms, seeds, training, profiling or measurements.

Operational revision a16 (before any cost submission): bind HF_HOME, HF_HUB_CACHE, HUGGINGFACE_HUB_CACHE and VLM_HF_HOME to the full-SHA-verified worker-local model cache, remove TRANSFORMERS_CACHE, and perform a config-only offline lookup for all six prescribed paths before inference. This applies the diagnosed SMA-65 direct-Python cache correction without changing the approved inference_cost.py, inputs, settings or six-path contract. No weights are read by the config-only preflight. The prior unsubmitted a11 is preserved and superseded. Fresh control is a16-cost-cache-binding/jobs/inference-cost-a16; the approved output directory remains unchanged and must be absent.
