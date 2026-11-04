# Proposed full-precision public training metrics

Status: **review only; not applied, deployed, approved, or submitted**.

The submitted smoke adapter rejected Transformers 5.19.0's printed floats because its callbacks format floats as four-significant-digit strings. The adapter's CPU tests covered numeric dictionaries but missed that runtime representation. This is a runner observation failure, not a measured non-finite loss or an anchor mismatch. The proposed reader ignores rounded legacy stdout and accepts only a versioned, allowlisted full-precision numeric record. The training hook reads the existing `TrainerState.log_history` after the existing log method, on rank zero, with `VLM_PUBLIC_TRAIN_METRICS=1`; the default path does not import or call the exporter. It changes no optimizer, gradient, RNG, tensor, data, seed, arm, batch, or horizon.

- `proposed-public-metrics.patch`: reviewable change to `devtools/train_campaign.py` plus a new helper. It applies cleanly to all three approved commits, but **changes code outside experiments**, so the runner has not applied it. An approved observation-only adapter alternative is also possible.
- `proposed-adapter-reader.patch`: matching parser change for a new, frozen operational package. Do not apply it to any consumed package or running job.
- `submitted_metric_guard.py`: exact reader from the failed submissions, retained for the representation regression fixture.
- `validation.json`: 12 passing CPU fixtures, including a reproduction of the old reader's failure, exact anchor precision through the new public protocol, ignoring rounded stdout, non-finite stop behavior, duplicate-step rejection, default-off behavior and no input mutation. These are protocol tests, **not GPU smoke validation**.

## Required decision and next launch

Approve the full-precision logging hook (record new approved code identities), or explicitly approve an observation-only adapter that preserves the three approved scientific checkouts. Then authorize fresh smoke attempts after this common infrastructure failure. The recommended next attempt uses the public full-precision protocol; casting rounded strings or relaxing anchor tolerances is insufficient.

Before any fresh submission: validate the chosen hook against the real pinned callback format, freeze new package/config hashes and output/control directories, preserve all previous outputs, and record the approved code/adapter identity. Run the same prescribed arms and seed 42, full-horizon four-step smokes, exact anchors, checkpoint reload and evaluation gates. Submit a formal run only after all gates applicable to that arm pass. Recheck formal live guards and their precision against the same public records. No formal package or retry has been deployed by this proposal.
