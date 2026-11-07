# SMA-65 comparator rescoring adapter

Prepared for PR101 at the approved scientific commit
`16c9545e2cf2d8aaddb06c108df1efe47bf97608`. These four jobs only evaluate the
retained final checkpoints. They never train or add a seed or arm.

- S-own: `SELF_DISTILL_PATH=two_pass`, complete scores and 300 CAPEval captions.
  Its three CPU judge passes remain separate native jobs.
- N-dist, X-dist and R-SEP: single-pass `eval_tier_a.slurm scores`, including
  the script's geometry/centroid, with their three committed judge passes reused.
- Complete COCO-1000, ReCap-256 and per-item likelihood files are required.
  Both caption-token and content-token NLL are independently reconstructed.
- Per-image caption anchors use 1e-4 nats. Other scoring headlines use 0.001.
  An anchor miss is reported; the approved within-merlin contrasts stand.

Runtime, model and evaluation inputs are copied to worker-local disk under one
worker lock. The unchanged runtime helper has at most 16 total read streams;
model/input copying has eight. Full byte counts and SHA, atomic publication,
and strict immutable cache stamps are retained. Existing model and scoring
caches are reused by manifest; only the missing centroid training images are
added for the three single-pass jobs. Retained checkpoints are copied with full
source-stream and local SHA against their accepted return manifests. Corpus
copying and login-node large data work are absent.

Each config is one-shot, including validation through its submission entry.
Unknown submissions must be reconciled, never replayed. Output/control directories
must be fresh. The worker uses 1 H100, 8 CPUs, 128000 MiB, a bounded 10-hour job,
the original evaluation settings and eight supported per-item worker processes.
Private logs and credentials are never read. No controllers, timers or retries.

## Pre-launch observation correction

The approved likelihood CLI represents an unlimited evaluation as `limit: 0`,
not null. This successor changes that validation only. The a01-comparator
package was deployed but never submitted and is superseded; do not launch it.
No scientific code, settings, inputs, seeds or checkpoint identities changed.
