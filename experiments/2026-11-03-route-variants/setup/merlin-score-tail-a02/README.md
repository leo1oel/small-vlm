# Missing-only final-score recovery: PR 94

The original score jobs completed COCO-1000 and ReCap-256 before their
likelihood child exited nonzero. The labelled CPU prefix audit binds and
accepts exactly those completed outputs. The public phase/output evidence,
manifest inspection and CPU reproduction identify a runner path defect:
the local model/evaluation cache does not contain POPE or SugarCrepe.
Both datasets already exist in the full-SHA-verified shared input tree.
The private exception text was not read.

These fresh one-shot jobs run only the original likelihood suite or the
original geometry/centroid commands, independently. Likelihood points to
the verified shared benchmarks. No COCO/ReCap score is repeated; no model
code, checkpoint, dataset identity, seed, setting, item count or tolerance
changes. Each part uses the original one-H100/eight-worker profile and MPS.
The shell preamble and scientific arguments are taken from the approved
Tier-A launcher. The wrapper records value-free exception class/frame
information only. Original failed receipts and outputs remain unchanged.

All source/config/checkpoint/prefix identities are pinned. Runtime, small
model/eval assets and checkpoints use the original local-lock and complete
SHA verification; the training corpus is never copied by GPU jobs.
The original completed prefix plus both passed tail gates are required
before claiming complete final scores. This package is not a controller;
never replay a consumed submission, including for validation.

Review storage only (2026-11-06): selected manifests and large public receipts are losslessly XZ-compressed. Decompress `.xz` to the original filename before reconstructing a deployment. [Raw-byte identities and storage map](../evidence/lossless-review-storage-20261106.json) verify exact original SHA256; frozen remote sources/configs and all running processes are unchanged.

Input-manifest review storage (2026-11-06): identical manifests are stored once in
[public-input-manifests](../public-input-manifests/README.md). The adjacent
`*.reference.json` files bind each original filename, byte count and SHA256. Use the
read-only restoration instructions there to reconstruct a new local review copy.
The original deployment and consumed controllers remain unchanged.
