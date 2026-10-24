# Original CPU preparation timeout

The public worker completion confirms failure at 2026-10-24 20:35:02 SGT in `cache-recap-inputs`: `TimeoutError`, wrapper exit 2. The original fixed cache deadline was three hours. Exclusion hashing and training had not started. Native polling stopped as soon as this completion was available; no later native terminal state is claimed.

The last public transfer counter is 408,949,553,152 / 575,135,408,302 bytes at 20:34:34 SGT. These are copied bytes, not verified files. The full original public log and identity/transfer receipts are retained here. Worker-local partial availability after exit and current free disk are unverified. No private logs were read, and no NAS or disk fault is established by this timeout.

[Targeted CPU recovery](../../merlin-a02-cpu/README.md) addresses the measured preparation budget while keeping the approved scientific code, original full-data SHA verification and partial-cache refusal.
