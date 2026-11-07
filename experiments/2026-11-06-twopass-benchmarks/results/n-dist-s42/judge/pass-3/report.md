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
| 2026-11-06-twopass-benchmarks-n-dist-s42 | 41.3899 | 41.1043 | 300 | 0 |

## Per category (C / P)

| model | category | C | P | n_images |
| --- | --- | --- | --- | --- |
| 2026-11-06-twopass-benchmarks-n-dist-s42 | Scene & Object | 44.3529 | 43.6259 | 148 |
| 2026-11-06-twopass-benchmarks-n-dist-s42 | People & Activity | 38.1163 | 43.2007 | 60 |
| 2026-11-06-twopass-benchmarks-n-dist-s42 | Text & Interface | 41.4259 | 32.6209 | 40 |
| 2026-11-06-twopass-benchmarks-n-dist-s42 | Design & Knowledge | 37.3471 | 38.1781 | 52 |
