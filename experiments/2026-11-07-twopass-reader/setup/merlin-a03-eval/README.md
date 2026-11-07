# SMA-65 prescribed new-arm post-training evaluations

Prepared only; no configurations, jobs or GPU work yet. Scientific head remains
16c9545e2cf2d8aaddb06c108df1efe47bf97608.

For each of n-twopass and n-twopass-sep, seed 42: final two-pass tier A at 22667,
two-pass COCO-1000 and ReCap-256 at 1000/2500/5000/10000, and final single-pass
COCO-1000 diagnostic. All require the arm's passed complete formal receipt and
original checkpoint completion markers; no resumed or partial training qualifies.
Every checkpoint is copied once with source-stream and local full SHA checks,
strict file identity, atomic publication, retained partials and a worker staging
lock. Original training and evaluation source files are unchanged.

Each evaluation is one H100, eight CPUs and 128 GB. No corpus is copied. The
native approved launchers keep their exact paths, samples and scoring defaults.
Final CAPEval judging is a separate zero-GPU three-pass job after GPU completion.
