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
| 2026-11-06-twopass-benchmarks-n-dist-s42 | 42.1383 | 40.2157 | 300 | 0 |

## Per category (C / P)

| model | category | C | P | n_images |
| --- | --- | --- | --- | --- |
| 2026-11-06-twopass-benchmarks-n-dist-s42 | Scene & Object | 44.0546 | 43.1151 | 148 |
| 2026-11-06-twopass-benchmarks-n-dist-s42 | People & Activity | 40.2023 | 41.8239 | 60 |
| 2026-11-06-twopass-benchmarks-n-dist-s42 | Text & Interface | 44.082 | 31.6068 | 40 |
| 2026-11-06-twopass-benchmarks-n-dist-s42 | Design & Knowledge | 37.7294 | 37.2847 | 52 |
