# SMA-66 five-checkpoint Azure returns

Prepared only, no configs or jobs. For each completed seed-42 new arm,
return steps 1000, 2500, 5000, 10000 and 22667 without optimizer or resume state.
The original completion, 22,667-metric training verification, post-warmup guard,
checkpoint inventory and scientific head must pass before a config can be made.
The approved checkpoint_return.py remains unchanged. It verifies Azure byte
counts and full SHA readbacks or applies its recorded exact-SHA existing-blob
protocol. Destinations are only yiming/small-vlm/runs/seed/2026-11-07-thesis-controls/.

One CPU-only job per arm, 4 CPUs, 64 GB, 12 hours. Full verified local checkpoint
copies, strict identities, retained partials, atomic publication and the shared
worker-local staging lock are unchanged; at most eight source reads. A fresh
global source-budget check is required immediately before one-shot submission.
Original checkpoints remain untouched. No FreeMorph destinations.
