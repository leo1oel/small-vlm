# SMA-66 completed formal W&B records

Operational closeout only. No training, evaluation, additional arm or seed is run.
The three original completed formal jobs are bound by their accepted full-precision
training receipts and scientific commit 9acf895ea5568ef2976b2d59b98e28cb93f0d538.

A single CPU-only worker stages the unchanged runtime, then one opaque `.wandb`
file per accepted run under the existing worker staging lock. The existing copy
helper checks source identity, full source-stream and local SHA, local disk, atomic
publication and strict reuse. Original records and partials are retained. No
original log directory or `.private.log` is read or copied.

The approved native W&B uploader runs only on these three local records, skips console
and TensorBoard logs, and does not mark the originals synced. The worker checks the
actual pinned CLI supports those options before authentication or upload. Only the
W&B key is resolved from the approved 1Password loader into memory. Service errors
remain unknown and cannot authorize a new upload. Native invocation claims are
exclusive. Readback requires the exact run, finished state, complete-step evidence,
exact final loss and original provenance. Existing contradictory or partial remote
records stop for reconciliation; they are never blindly resubmitted.

The worker reserves eight preparation readers conservatively until terminal. It
must use the same two-pool / sixteen-reader admission gate and follow the existing
SMA-66 held-out evaluation and model-only Azure-return priority. This package does
not submit itself, and preparation is not evidence of upload or publication.
