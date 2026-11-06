# Approved full-precision Merlin smoke recovery — PR 94

Scientific base `b40165213d4d29fd17d6196216a4e5ddcaff2192`; executable code `1e20ab67c581d1ef1b8d8abe9deef7ed971559e1`. Owner/firstmate approval: https://github.com/leo1oel/small-vlm/pull/94#issuecomment-6628407391. The only core changes are the exact approved opt-in `VLM_PUBLIC_TRAIN_METRICS=1` rank-zero public export and its helper. The reader is copied exactly from the approved proposal. Every arm runs a fresh independent four-H100 smoke, seed 42, unchanged default throughput, slice, steps, settings and tolerances.

Each config binds its prior failed completion SHA, the new clean code, lock, inputs and all operational source bytes. Corpus remains the original fully verified shared copy; workers copy only runtime/models/evaluation inputs with the existing bounded, locked, full-SHA cache. `COLUMNS=4096`, `NO_COLOR=1`, `TERM=dumb` keep fixed startup facts on one physical line; they do not affect numerical settings. Public full-precision rows must agree with checkpoint log_history. No private log is read.

This package submits only the prescribed smoke jobs, once each. Formal runs will use new per-arm configs after that arm's smoke, anchor and evaluation gates pass, under the owner's per-arm release decision. Cross-arm checks require the relevant immutable step-1 records, not other arms' complete evaluations. No new seed, formal comparator rerun, timing automation or retry loop. Preserve consumed attempts and outputs.

The original tracked manifest bytes are preserved by the shared manifest references below; deployed manifests retain their exact pinned SHA256.

Review storage only (2026-11-06): selected manifests and large public receipts are losslessly XZ-compressed. Decompress `.xz` to the original filename before reconstructing a deployment. [Raw-byte identities and storage map](../evidence/lossless-review-storage-20261106.json) verify exact original SHA256; frozen remote sources/configs and all running processes are unchanged.

Input-manifest review storage (2026-11-06): identical manifests are stored once in
[public-input-manifests](../public-input-manifests/README.md). The adjacent
`*.reference.json` files bind each original filename, byte count and SHA256. Use the
read-only restoration instructions there to reconstruct a new local review copy.
The original deployment and consumed controllers remain unchanged.
