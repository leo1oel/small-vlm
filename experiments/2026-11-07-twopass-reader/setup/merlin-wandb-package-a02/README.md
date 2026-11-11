# SMA-65 completed formal W&B records

Operational closeout only. No training, evaluation, additional arm or seed is run.
The two original completed formal jobs are bound by their accepted full-precision
training receipts and scientific commit 16c9545e2cf2d8aaddb06c108df1efe47bf97608.

A single CPU-only worker stages the unchanged runtime, then one opaque `.wandb`
file per accepted run under the existing worker staging lock. The existing copy
helper checks source identity, full source-stream and local SHA, local disk, atomic
publication and strict reuse. Original records and partials are retained. No
original log directory or `.private.log` is read or copied.

The approved native W&B uploader runs only on these two local records, skips console
and TensorBoard logs, and does not mark the originals synced. The worker checks the
actual pinned CLI supports those options before authentication or upload. Only the
W&B key is resolved from the approved 1Password loader into memory. Service errors
remain unknown and cannot authorize a new upload. Native invocation claims are
exclusive. Readback requires the exact run, finished state, complete-step evidence,
final two-pass CE and original provenance. Existing contradictory or partial remote
records stop for reconciliation; they are never blindly resubmitted.

The worker reserves eight preparation readers conservatively until terminal. It
must use the same two-pool / sixteen-reader admission gate and follow the existing
SMA-65 held-out evaluation and model-only Azure-return priority. This package does
not submit itself, and preparation is not evidence of upload or publication.

## Read-only native-sync recovery

The original CPU job `5354baaa3a0ee633` failed during W&B readback; its original
completion and native-invocation claim remain preserved. Read-only API checks of
the two exact IDs found neither run, including the later check at 10:19 UTC.
A synthetic fixture reproduced an observation adapter incompatibility: W&B 0.28.1
opens the immutable 0444 staged record with `r+b`; its background PermissionError
does not propagate to the CLI exit code. The original private traceback remains
unread, so this establishes a reproducible incompatibility consistent with the
failure, not a claim to have read the worker's hidden exception.

This fresh package retains the original approved native uploader and immutable
records. A narrow, source-pinned SDK adapter opens only the exact manifest-bound
staged record in `rb`, checks that all bytes and strict file identity stay unchanged,
and propagates sanitized thread exceptions. It preserves skip-console, no TensorBoard
and no original synced-marker writes. The full original run IDs, metrics and
provenance must pass readback; an already-complete remote run skips native sync,
and a partial or conflicting run stops. There is one bounded new invocation per
absent exact run, never a replay of the consumed original controller. Another
unresolved upload stops for reconciliation. No training, evaluation, settings,
opaque record contents or frozen scientific sources change.

Official source used in the fixture:
https://github.com/wandb/wandb/blob/v0.28.1/wandb/sync/sync.py
