# SMA recovery on PR 94

Owner decision 6635536429 accepts the labelled SHA-bound post-hoc checkpoint-4 audit. Only missing prescribed smoke evaluations/probes run here; no smoke training is repeated. Each evaluation uses one H100, 8 CPUs, and fresh outputs. It preserves the exact approved metrics code, input identities, seed, MATH evaluation and limits. Checkpoint weights, configuration, tokenizer and chat template are copied to actual worker-local disk under the existing lock, with full source-stream SHA and independent local SHA, immutable source checks and atomic completion. No optimizer/data corpus is copied.

Every new Python child starts with TQDM_DISABLE=1 and VLM_PUBLIC_TRAIN_METRICS=1. The core hook/reader remain unchanged. Formal release requires the accepted audit, that arm's completed evaluations and necessary shared anchors/probe; unrelated arms do not wait for one another. Formal training remains 4 H100, seed 42, default throughput, 22,667 steps and the original precision/schedule. A synthetic CPU callback fixture passes through the actual formal worker pipe before training. Live numeric/gradient/router guards remain enabled.

All configs are one-shot. Old failed receipts, held packages and outputs remain unchanged. No recurring automation or old controller replay. Status: prepared, not submitted until a native receipt exists.

## Native startup correction

The preceding recovery-a01 evaluations reached native terminal failure without entering the worker. Merlin run information for PR89 reports exit -80002 (CPU/memory request exceeds the per-GPU machine limit). This new, one-shot package uses the previously successful 1 H100 / 8 CPU / 128000 MiB evaluation shape. Only evaluation CPU allocation changes; approved training code, metrics hook/reader, checkpoints, gates, seed, arms and formal resources remain unchanged. Old allocations and frozen packages are not replayed or modified.

Review storage only (2026-11-06): selected manifests and large public receipts are losslessly XZ-compressed. Decompress `.xz` to the original filename before reconstructing a deployment. [Raw-byte identities and storage map](../evidence/lossless-review-storage-20261106.json) verify exact original SHA256; frozen remote sources/configs and all running processes are unchanged.

Input-manifest review storage (2026-11-06): identical manifests are stored once in
[public-input-manifests](../public-input-manifests/README.md). The adjacent
`*.reference.json` files bind each original filename, byte count and SHA256. Use the
read-only restoration instructions there to reconstruct a new local review copy.
The original deployment and consumed controllers remain unchanged.
