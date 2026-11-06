# Per-arm formal training after approved metric smoke — PR 94

**Status: held after the smoke observation failure.** This package has no formal configs or jobs; the remote STOP and its SHA are recorded in [HOLD.md](HOLD.md). Its guard code passed CPU fixtures, but the actual live stream failed in the smokes. Do not submit this package; the recovery choice requires a fresh package. The design notes below describe the unsubmitted preparation.

Frozen executable code and scientific base remain those of the metrics-a01 smoke. Every formal arm uses seed 42, the default throughput profile, 4 H100 x GA2 x 8000 tokens, 22,667 steps and the approved settings. Fresh per-arm configs are created only after that arm's completed four-step smoke, prescribed anchor and short evaluations pass. Required cross-arm anchors bind immutable step-1 rows rather than unrelated completed evaluations. No extra seeds or arms.

The gate re-reads the public score files, validates all correct/shuffled/blank scores and their caption-token sums, path, checkpoint and MATH precision; SMA-60 also verifies its 20 non-empty captions and max-new-tokens 64, and SMA-59 verifies distinct two-pass/single scores. Each config pins the resulting gate SHA and all evidence bindings; submit and worker both re-check them. The corpus is the original fully SHA-verified shared copy, while runtime/models/evaluation inputs stage once per worker under the existing bounded local lock.

The formal timeout is 16 hours outside / 57,500 seconds inside, allowing bounded preparation plus 12 hours of training. Training has live full-precision finite/anchor/gradient/router guards and never submits another job. Every formal config/manifest invocation is one-shot; any unknown response must be reconciled before another action. No timer, periodic monitor or auto retry.

Source validation: 22 CPU per-arm evaluation/anchor and one-shot submission fixtures passed; native scheduler calls were mocked. Additional original smoke/parser/copy validation remains in the smoke package. The opt-in hook and scientific code are not edited by this package. Final training completion is technical evidence, not scientific acceptance: prescribed evaluations, checkpoint returns and analysis still follow.

The original tracked manifest bytes are preserved by the shared manifest references below; deployed manifests retain their exact pinned SHA256.

Review storage only (2026-11-06): selected manifests and large public receipts are losslessly XZ-compressed. Decompress `.xz` to the original filename before reconstructing a deployment. [Raw-byte identities and storage map](../evidence/lossless-review-storage-20261106.json) verify exact original SHA256; frozen remote sources/configs and all running processes are unchanged.

Input-manifest review storage (2026-11-06): identical manifests are stored once in
[public-input-manifests](../public-input-manifests/README.md). The adjacent
`*.reference.json` files bind each original filename, byte count and SHA256. Use the
read-only restoration instructions there to reconstruct a new local review copy.
The original deployment and consumed controllers remain unchanged.
