# SMA-66 prescribed comparator scores

Only R-CE, N-none and X-none at their accepted final seed-42 checkpoints.
Scientific source remains approved `9acf895ea5568ef2976b2d59b98e28cb93f0d538`.
The R-CE source is the accepted `reader-variants-warmup-r03` run identified by
its committed checkpoint return receipt. No training or caption generation.
All three existing judge sets are copied from this approved commit unchanged.

Each job uses one H100, eight CPUs and 128 GB for the original scores command,
including geometry and centroid, on the single path. Complete COCO-1000,
ReCap-256 and all likelihood rows are validated; caption and content token
denominators are independently checked. Every ImageNet row must carry the
period-free field and reconstruct its summary. Per-image caption differences
over 1e-4 or ReCap NLL differences over 0.001 are reported, as the spec directs;
the within-Merlin values remain the comparison inputs.

Runtime, models, scoring sets and checkpoints stage under one worker-local
lock with at most eight source readers. Full bytes/SHA, immutable identity,
atomic completion and retained partials are required. Native checkpoints
retain the original RawImageProcessor sidecar; X-none retains its original
Siglip2 processor and nine-file checkpoint. Approved scorer/launcher code,
checkpoint contents and scientific settings are unchanged. Public Python
exception receipts contain only types and frames; private logs stay unread.

Preparation and deployment submit no jobs. Actual submissions use fresh
control/output directories, native one-shot receipts and the shared source
budget gate. Do not replay an uncertain submission or a consumed controller.

The unsubmitted a06 deployment is preserved. Fresh a07 corrects only the public
exception receipt variable before any scheduler call; scoring is unchanged.
