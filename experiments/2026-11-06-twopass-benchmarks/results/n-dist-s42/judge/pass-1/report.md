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
| 2026-11-06-twopass-benchmarks-n-dist-s42 | 40.9222 | 41.7211 | 300 | 0 |

## Per category (C / P)

| model | category | C | P | n_images |
| --- | --- | --- | --- | --- |
| 2026-11-06-twopass-benchmarks-n-dist-s42 | Scene & Object | 43.1595 | 44.6346 | 148 |
| 2026-11-06-twopass-benchmarks-n-dist-s42 | People & Activity | 38.5272 | 43.0681 | 60 |
| 2026-11-06-twopass-benchmarks-n-dist-s42 | Text & Interface | 41.1463 | 33.5221 | 40 |
| 2026-11-06-twopass-benchmarks-n-dist-s42 | Design & Knowledge | 37.6147 | 38.4146 | 52 |
