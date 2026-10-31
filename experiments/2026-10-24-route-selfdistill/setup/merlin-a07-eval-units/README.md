# Fixed checkpoint evaluation units (a07)

This new operational package covers every originally approved unstarted checkpoint evaluation: four milestones for each of four arms, plus all five S two-pass COCO scores. It does not redo final scores or training. Scientific modules remain frozen at the approved head.

One job is a fixed checkpoint unit on one H100 / eight CPUs. A milestone runs the original COCO, fp32 ReCap, geometry (256 original COCO pairs), and centroid (original batch 16; 5000 train + 5000 validation images) independently in four concurrent processes. For S, the COCO process also runs that checkpoint's original two-pass score. S's final two-pass score is a separate finite unit. These are the original measurement calls and settings; no altered samples, model, seed, precision or algorithm.

Worker-local model/common and benchmark caches preserve the original manifests and full SHA checks. A checkpoint is pinned to its original training completion/marker/config and strict source file identities. Its source bytes are hashed while streaming once to local disk, then the entire local file is hashed and compared before atomic publication. Source identity is checked before/after, partials fail closed, and cache reuse binds full local file identity plus the frozen checkpoint identity. No preliminary full NAS hash pass or training-corpus copy is made. The original logical checkpoint identity remains in scorer outputs.

All units share the already-existing eight-GPU budget ledger with caption recovery. Prepared units are not scheduler submissions. Each submit is exclusive and reserves a slot before calling the scheduler; unknown outcomes retain the slot. Submit subsequent units only after prior native terminal evidence frees capacity. A worker completes its fixed workload and exits; no periodic allocation cycling, auto-retry, timer or artificial load. Outer safety limit 150 minutes.

Verification reuses the original score gate: exact image-key coverage, finite values, CP/config/weight/manifest SHA, original path (single/two_pass), MATH for COCO, fp32 for ReCap, full centroid counts, and the routed/tower layer checks. Public per-component receipts and allocation-scoped telemetry expose execution outcomes; no private log or credential content is read.

Eighteen CPU fixtures validate checkpoint stream hashing, local corruption/source mutation refusal, atomic publication, strict reuse, partial refusal and exact command construction, one-shot submission and the shared capacity limit. Original evaluator self-checks remain enabled. Complete caption gates separately allow the original three CPU judge passes per arm. Stats and checkpoint returns remain required for experiment closeout.

## Archived review mirror

The consumed a07 package's benchmark manifest is stored losslessly as `benchmark-manifest.json.gz`; [identity receipt](benchmark-manifest-storage.json) preserves the original bytes and SHA. The deployed original remains unchanged. This archive does not authorize replaying the package.
