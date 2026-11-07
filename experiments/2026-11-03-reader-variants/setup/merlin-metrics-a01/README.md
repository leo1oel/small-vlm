# Approved full-precision Merlin smoke recovery — PR 93

Scientific base `970547bc7aa9cfbf8fbd30ad11456fc47d336790`; executable code `bd1aefa3609435708d065dc467f148833095b523`. Owner/firstmate approval: https://github.com/leo1oel/small-vlm/pull/93#issuecomment-6628407000. The only core changes are the exact approved opt-in `VLM_PUBLIC_TRAIN_METRICS=1` rank-zero public export and its helper. The reader is copied exactly from the approved proposal. Every arm runs a fresh independent four-H100 smoke, seed 42, unchanged default throughput, slice, steps, settings and tolerances.

Each config binds its prior failed completion SHA, the new clean code, lock, inputs and all operational source bytes. Corpus remains the original fully verified shared copy; workers copy only runtime/models/evaluation inputs with the existing bounded, locked, full-SHA cache. `COLUMNS=4096`, `NO_COLOR=1`, `TERM=dumb` keep fixed startup facts on one physical line; they do not affect numerical settings. Public full-precision rows must agree with checkpoint log_history. No private log is read.

This package submits only the prescribed smoke jobs, once each. Formal runs will use new per-arm configs after that arm's smoke, anchor and evaluation gates pass, under the owner's per-arm release decision. Cross-arm checks require the relevant immutable step-1 records, not other arms' complete evaluations. No new seed, formal comparator rerun, timing automation or retry loop. Preserve consumed attempts and outputs.

The original tracked manifest bytes are preserved by the shared manifest references below; deployed manifests retain their exact pinned SHA256.

Input-manifest review storage (2026-11-06): identical manifests are stored once in
[public-input-manifests](../public-input-manifests/README.md). The adjacent
`*.reference.json` files bind each original filename, byte count and SHA256. Use the
read-only restoration instructions there to reconstruct a new local review copy.
The original deployment and consumed controllers remain unchanged.
