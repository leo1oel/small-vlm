# Merlin parallel smoke package a03 — PR #94

Owner instruction, 2026-11-04: no GPU concurrency cap; run all approved arms in
parallel. This replaces the unsubmitted a01 sequential package. The scientific
checkout stays exactly `b40165213d4d29fd17d6196216a4e5ddcaff2192`. Every arm has its own native 4-H100 job,
config, manifest, exclusive control directory and fresh output. No extra seeds or
formal arms. SMA-61 X-dist is the spec-required four-step anchor only.

Smokes: x-dist, x-route-anneal, x-route-floor, x-route-straight, x-route-straight-keys, x-route-priced. Across the three experiments: 13 smoke jobs / 52 H100;
after valid gates: 12 formal jobs / 48 H100. No formal job is submitted by this
worker. A local smoke pass is not the complete experiment smoke gate:
SMA-60 text-KV/SEP and SMA-61 five-arm step-1 comparisons are checked across the
completed jobs before formal configs may be submitted. KVC and X-dist comparator
failures block dependent comparisons; individual arm failures stop that arm and
are reported, without replaying it or blocking scientifically independent arms.

Each smoke uses the default throughput profile, seed 42, 4 GPU x GA2 x 8000
tokens, full 22667-step horizon, four optimizer steps and the exact approved
launch/evaluation commands. Runtime/models are staged under one local worker lock
(at most 16 runtime reads or 8 model reads, never both). Full bytes/SHA before
atomic publication, strict verified cache identity on reuse. The owner-approved
immutable shared corpus is checked against its complete SHA receipt and exact
file identities; no GPU job copies that corpus. All old partials remain intact.

The wrapper extracts allowlisted numeric Trainer records and fixed startup facts
from the live child stream into public receipts. It never reads a private log.
The same exact approved code, unpatched, produces checkpoint log_history that
must corroborate the four public records. Live anchor/nonfinite/memory checks
terminate only the job's child process group on failure. Startup, slice, precision,
trainable reader/teacher groups, router rules and all prescribed smoke scores are
validated. SMA-61 X-dist and priced workers also run their five-image probes.

Submission is one-shot. An existing control directory means consumed even if the
CLI failed; reconcile receipts/platform before any action. No scheduling loop,
app automation, hidden follow-on arm, automatic retry or scientific edit.

The original tracked manifest bytes are preserved by the shared manifest references below; deployed manifests retain their exact pinned SHA256.

This unsubmitted-package revision changes only operational paths: the first complete-checkout deployment exceeded its transport budget and left a partial checkout. That original directory and its a02 package are preserved and never submitted. The fresh sparse launch checkout has the identical approved Git commit, clean tracked state, all scientific code/config/templates and the exact SMA-58 X-dist score artifact. It shares read-only objects with the retained approved PR93 clone. No scientific source, parameter, seed or input identity changes.

The final submitted configs use `small-vlm-launch-pr94-approved-a02` directly and retain the original SMA-58 `a02-shared/jobs/prepare-shared-a02/worker/completion.json` input receipt. The deployment receipt predates a pre-submission path correction; `evidence/pr94-config-path-correction.json` records the exact final config SHAs and the submission receipts bind those final bytes.

Review storage only (2026-11-06): selected manifests and large public receipts are losslessly XZ-compressed. Decompress `.xz` to the original filename before reconstructing a deployment. [Raw-byte identities and storage map](../evidence/lossless-review-storage-20261106.json) verify exact original SHA256; frozen remote sources/configs and all running processes are unchanged.

Input-manifest review storage (2026-11-06): identical manifests are stored once in
[public-input-manifests](../public-input-manifests/README.md). The adjacent
`*.reference.json` files bind each original filename, byte count and SHA256. Use the
read-only restoration instructions there to reconstruct a new local review copy.
The original deployment and consumed controllers remain unchanged.
