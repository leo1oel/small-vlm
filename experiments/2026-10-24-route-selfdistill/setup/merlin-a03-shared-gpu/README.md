# Shared-input GPU smoke (a03)

This preserves the original approved science: training commands, checkpoint verification, four-step/full-horizon world4 checks and all three COCO20 scores are byte-identical to the a01 wrapper. The hardware guard and executable-runtime helper are unchanged.

It replaces worker-local model/data copying with receipt-bound reads of the CPU-published shared root. The CPU stage completion and shared completion hashes must be pinned in a fresh config before launch. Every input is checked using the shared identity protocol; no GPU corpus copy, no blind full-corpus hash, no partial reuse. Formal runs additionally require both a passed smoke completion and its exact smoke-gate SHA, at the same scientific head.

CPU preparation passed at 2026-10-25 12:31 SGT, and a read-only cross-host identity verification passed at 20:59 SGT. The fresh smoke config pins both completion hashes; submission is recorded under evidence/. Runtime files alone retain the original worker-local cache. Never turn this package into an automatic timer or replay a consumed controller.

The combined manifest exceeds the repository 5 MiB per-file cap, so its exact bytes are stored as `all-inputs.json.gz` (lossless, deterministic gzip). `manifest-storage.json` pins both forms. Deployed workers read the original `all-inputs.json` bytes and SHA; this archival representation does not modify the running job. Restore with gzip decompression and verify the original SHA before deploying a future package. `input_cache.py`, where present, supports retained local-cache regression fixtures only; the shared preparation worker does not call it.
