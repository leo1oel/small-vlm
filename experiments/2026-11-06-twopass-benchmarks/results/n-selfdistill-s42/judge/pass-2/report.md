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
| 2026-11-06-twopass-benchmarks-n-selfdistill-s42 | 41.5703 | 39.8489 | 300 | 0 |

## Per category (C / P)

| model | category | C | P | n_images |
| --- | --- | --- | --- | --- |
| 2026-11-06-twopass-benchmarks-n-selfdistill-s42 | Scene & Object | 45.1627 | 42.6549 | 148 |
| 2026-11-06-twopass-benchmarks-n-selfdistill-s42 | People & Activity | 40.5815 | 38.3956 | 60 |
| 2026-11-06-twopass-benchmarks-n-selfdistill-s42 | Text & Interface | 38.863 | 33.0935 | 40 |
| 2026-11-06-twopass-benchmarks-n-selfdistill-s42 | Design & Knowledge | 35.3211 | 38.3117 | 52 |
