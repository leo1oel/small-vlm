# SMA closeout on Merlin: PR 89

Owner-requested final/milestone evaluations and checkpoint returns at `e044761943e8bc92b081e09553004f950028c10f`.
No new science, seeds, arms or training. Each config is one-shot; never execute a
consumed submit invocation, including for validation. Five completed arms across
the three PRs are in scope; SMA-61's other three arms remain held.

GPU parts run the exact approved `eval_tier_a.slurm`, `paper_heldout_eval.slurm`
and `image_router_probe.slurm` commands. One H100 and eight item workers per Tier-A
measurement; full original counts, MATH caption scoring, 2048-token captions.
The full X-dist ceiling uses 1000 images and a static curve; own-arm probes use
200. Local checkpoint bytes are SHA verified and atomically published with
strict source/local identity reuse; no optimizer is copied. Runtime and model
caches use the existing single worker lock and bounded eight-reader copier.
The previously SHA-verified shared corpus is never copied by GPU jobs.

CPU return jobs use the approved Azure uploader with full readback verification,
and retain the originals. Judge configs are prepared but held until their own
300-caption gate and completion pass; the submission receipt binds their hashes.
Three original judge passes, eight API workers. Secrets enter child memory only.
Public receipts and gates are separate from private stdout, which is never read.
No recurring controller or monitoring task is installed.
