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
| 2026-11-06-twopass-benchmarks-x-dist-s42 | 47.3505 | 45.2724 | 300 | 0 |

## Per category (C / P)

| model | category | C | P | n_images |
| --- | --- | --- | --- | --- |
| 2026-11-06-twopass-benchmarks-x-dist-s42 | Scene & Object | 48.828 | 50.6546 | 148 |
| 2026-11-06-twopass-benchmarks-x-dist-s42 | People & Activity | 46.9027 | 42.7224 | 60 |
| 2026-11-06-twopass-benchmarks-x-dist-s42 | Text & Interface | 50.3262 | 36.2963 | 40 |
| 2026-11-06-twopass-benchmarks-x-dist-s42 | Design & Knowledge | 41.4755 | 40.6452 | 52 |
