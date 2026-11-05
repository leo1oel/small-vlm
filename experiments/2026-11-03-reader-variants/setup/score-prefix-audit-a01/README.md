# Missing-only likelihood/geometry recovery: accepted prefix audit

The frozen score adapter points VLM_BENCHMARKS at its 1,583-file local smoke/eval
cache, which contains no POPE or SugarCrepe manifest. Both sets are already in the
original fully verified shared cache. The first likelihood reader opens the missing
manifest before scoring; the CPU source reproduction confirms this mapping defect.
Private exceptions/logs remain unread. Public timings show completed COCO/ReCap
and no completed likelihood measurement. The audit accepts only those full completed
prefixes, retains the original failure, and binds the exact shared manifests and
original source/config/checkpoint identities. No scoring or allocation is repeated.
Fresh recovery jobs must use the verified shared benchmark path and run only the
missing likelihood and geometry/centroid commands, with unchanged science.
