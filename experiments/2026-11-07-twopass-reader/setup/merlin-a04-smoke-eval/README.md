# SMA-65 a04: restore omitted processor sidecar in the evaluation cache

The a02/a03 checkpoint manifests omitted the original `preprocessor_config.json`.
Both source checkpoint-4s retain this exact 341-byte file; its full SHA and
parameters match the embedded RawImageProcessor configuration. The approved
processor loader requires that sidecar to rebuild the repo-local class.

This package adds the original file to each fresh manifest and validates the
processor pair before submission and after staging. It preserves all prior
manifests, caches and failed receipts. No checkpoint is edited or synthesized.
The scientific head, weights, settings, LIMIT=20, two-pass MATH scoring,
decoding and gate tolerances are unchanged. One fresh one-H100 evaluation-only
job per arm runs missing scores/captions; the original four-step training is
not repeated. No formal release is authorized by this package. A CPU smoke
judge and firstmate's response to the prior smoke failure remain required.

Private logs are never read; only public exception classes/frames are emitted.
