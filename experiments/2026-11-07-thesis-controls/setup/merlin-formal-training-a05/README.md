# SMA-66 formal training preparation

Prepared only. No configs, deployment or jobs. Exactly n-twopass-rsep, n-reader-joint and n-none-twopass, seed 42, approved 9acf895e, four H100 per arm, full 22667-step horizon, default throughput, original 4-GPU x GA2 x 8000-token recipe.

All two anchor smokes and all three complete arm smokes (training, full prescribed 20-item evaluation, one CPU judge pass) must pass before this package accepts a config. Each formal loss anchors to its own smoke step 1 at 1e-4 relative tolerance. The non-finite and post-warmup step681-880 / 10x median700-880 guard is unchanged.

One worker lock, eight source streams, verified shared corpus and strict full-SHA model/runtime caches. No source or scientific edits, no smoke replay, no extra arms/seeds. Future submissions additionally pass the current preparation budget check.
