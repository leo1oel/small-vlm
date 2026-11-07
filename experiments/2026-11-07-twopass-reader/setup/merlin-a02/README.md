# SMA-65 a02 observation-only recovery

Exact scientific HEAD remains `16c9545e2cf2d8aaddb06c108df1efe47bf97608`.
Both a01 smokes were falsely stopped at step 1 by an extra 1e-6 comparison between
the equal-microbatch Trainer loss and token-pooled CE diagnostic. Both met the
spec's original 1e-4 anchor and had no single CE or KL component.

The new outer guard removes that invalid cross-aggregation equality check. The
approved objective source/config, both original step-1 anchors, all finite checks,
4 steps, world4, full22667 schedule, fp32/bf16, default throughput, peak<80GiB,
and formal post-warmup guard are unchanged. New observed-metrics receipts record
public numeric fields before guard evaluation, including rejected rows.

The approved LIMIT20 SugarCrepe selector returns two items in each of seven
subsets (14 total); the outer evaluator now checks exactly that native output.
All other smoke measurements and 20 nonempty captions remain required, followed
by a CPU judge pass. Neither smoke is accepted until fully completed.

All original outputs, scripts and terminal receipts are preserved. Fresh a02
control/output directories and one-shot configs prevent replay or resume. Runtime
uses at most16 read streams and other caches8 under one worker lock; full SHA and
strict cache reuse remain unchanged. Shared corpus copy remains0.
