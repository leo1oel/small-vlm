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
| 2026-11-06-twopass-benchmarks-x-dist-s42 | 46.6221 | 45.7503 | 300 | 0 |

## Per category (C / P)

| model | category | C | P | n_images |
| --- | --- | --- | --- | --- |
| 2026-11-06-twopass-benchmarks-x-dist-s42 | Scene & Object | 48.2313 | 51.2813 | 148 |
| 2026-11-06-twopass-benchmarks-x-dist-s42 | People & Activity | 45.6384 | 43.3518 | 60 |
| 2026-11-06-twopass-benchmarks-x-dist-s42 | Text & Interface | 47.1575 | 37.9447 | 40 |
| 2026-11-06-twopass-benchmarks-x-dist-s42 | Design & Knowledge | 43.0428 | 39.1652 | 52 |
