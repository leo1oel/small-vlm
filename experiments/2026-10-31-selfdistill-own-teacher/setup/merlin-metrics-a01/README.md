# Approved full-precision Merlin smoke recovery — PR 89

Scientific base `8eed62e5a59cff2981d6d1a2125961521b8ce322`; executable code `e044761943e8bc92b081e09553004f950028c10f`. Owner/firstmate approval: https://github.com/leo1oel/small-vlm/pull/89#issuecomment-6628406463. The only core changes are the exact approved opt-in `VLM_PUBLIC_TRAIN_METRICS=1` rank-zero public export and its helper. The reader is copied exactly from the approved proposal. Every arm runs a fresh independent four-H100 smoke, seed 42, unchanged default throughput, slice, steps, settings and tolerances.

Each config binds its prior failed completion SHA, the new clean code, lock, inputs and all operational source bytes. Corpus remains the original fully verified shared copy; workers copy only runtime/models/evaluation inputs with the existing bounded, locked, full-SHA cache. `COLUMNS=4096`, `NO_COLOR=1`, `TERM=dumb` keep fixed startup facts on one physical line; they do not affect numerical settings. Public full-precision rows must agree with checkpoint log_history. No private log is read.

This package submits only the prescribed smoke jobs, once each. Formal runs will use new per-arm configs after that arm's smoke, anchor and evaluation gates pass, under the owner's per-arm release decision. Cross-arm checks require the relevant immutable step-1 records, not other arms' complete evaluations. No new seed, formal comparator rerun, timing automation or retry loop. Preserve consumed attempts and outputs.

The local tracked mirror stores `all-inputs.json.gz`; decompression must reproduce SHA 9321fec2670e7ced65e3e47f5e1e0a455bb4c19a3006bc293de9c141285c4315. Deployed packages contain the raw manifest pinned by every config.
