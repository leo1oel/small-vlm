# SMA-60 owner-authorized warmup recovery r03

Fresh seed-42 runs of only n-reader, n-reader-avr, n-reader-gains and n-reader-kv-copy. The original executable head and recipe remain unchanged. The observer's original 200-step early-gradient window is shifted by 680 steps: max over 681–880 compared with 10 times the median over 700–880; non-finite and step-1 anchor checks remain active from step 1. The explicit owner message is recorded in owner-authorization.json. No new smoke is required or replayed.

Each new control and output directory is unique. The original failed formal completion and stop receipt, accepted smoke gate and original config are SHA-bound and checked both before submission and by the worker. Four H100, 32 CPUs, 512000 MiB, default throughput, the full 22667-step horizon, all data/runtime/source identities and original checkpoint milestones remain unchanged. Original outputs are preserved. No SMA-61 stopped arm is launched.

Input-manifest review storage (2026-11-06): identical manifests are stored once in
[public-input-manifests](../public-input-manifests/README.md). The adjacent
`*.reference.json` files bind each original filename, byte count and SHA256. Use the
read-only restoration instructions there to reconstruct a new local review copy.
The original deployment and consumed controllers remain unchanged.
