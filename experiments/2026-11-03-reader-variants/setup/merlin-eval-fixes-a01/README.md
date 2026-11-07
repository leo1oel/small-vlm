# PR 93: approved evaluation-tool closeout

Owner authorization: PR96 merge `e43555874fc57e25b12b074a8ce7b6cbd74dfad7` and firstmate comment 6678339706.
Geometry for all six completed reader arms (final 1000 pairs, four milestones 256 pairs),
or routed final likelihood and the full X-dist static ceiling, use that exact clean
evaluation checkout. The four new reader arms' other first-time Tier-A tasks, three-pass
judges and five-checkpoint returns retain the original approved executable.
Training code, settings, checkpoints, seed42, item counts, tolerances and worker counts
are unchanged. No already accepted component or smoke/training is repeated. Geometry
does not rerun centroid. Other accepted results remain at their existing identities.

One H100 / eight CPUs / eight Tier-A workers; existing bounded verified local input
and checkpoint caches, one staging lock, shared verified corpus without GPU copying.
X-dist is the original sequential 1000-image / static-curve probe, with its original
four-hour science budget plus separate staging time. Its original COCO anchor remains
mandatory. New static per-image rows must align to all 1000 images and all 28 values.
CPU compare follows the prescribed command after the ceiling gate passes.

The operational launcher is the original Tier-A preamble and scientific commands,
split into missing-only geometry/likelihood and first-time nongeometry parts. Public
exception class/frame receipts remain separate from unread private child stdout.
Each config is one-shot, with fresh controls/outputs; never replay a consumed submit.
No recurring monitor is created. Judge configs wait for their own verified captions.

Input-manifest review storage (2026-11-06): identical manifests are stored once in
[public-input-manifests](../public-input-manifests/README.md). The adjacent
`*.reference.json` files bind each original filename, byte count and SHA256. Use the
read-only restoration instructions there to reconstruct a new local review copy.
The original deployment and consumed controllers remain unchanged.
