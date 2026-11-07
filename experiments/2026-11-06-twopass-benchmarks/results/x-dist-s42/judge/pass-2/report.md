# CAPEval eval report

Scores use a **0–100** (percent) scale. Micro-averaged at the model level.

| Metric | Definition |
|--------|------------|
| C | `100 * (yes + no) / total` |
| P | `100 * yes / (yes + no)` |

Eval model (reference): `Azure OpenAI gpt-5.4-2026-03-05 (CAPEval-style)`

## Summary

| model | C | P | n_images | n_error |
| --- | --- | --- | --- | --- |
| 2026-11-06-twopass-benchmarks-x-dist-s42 | 46.3882 | 45.6641 | 300 | 0 |

## Per category (C / P)

| model | category | C | P | n_images |
| --- | --- | --- | --- | --- |
| 2026-11-06-twopass-benchmarks-x-dist-s42 | Scene & Object | 47.5494 | 51.2399 | 148 |
| 2026-11-06-twopass-benchmarks-x-dist-s42 | People & Activity | 47.7244 | 41.6556 | 60 |
| 2026-11-06-twopass-benchmarks-x-dist-s42 | Text & Interface | 46.6449 | 38.3616 | 40 |
| 2026-11-06-twopass-benchmarks-x-dist-s42 | Design & Knowledge | 41.4373 | 40.7749 | 52 |
