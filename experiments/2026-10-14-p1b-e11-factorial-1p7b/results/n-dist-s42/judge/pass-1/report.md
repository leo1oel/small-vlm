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
| 2026-10-14-p1b-e11-factorial-1p7b-n-dist-s42 | 42.4724 | 36.2492 | 300 | 0 |

## Per category (C / P)

| model | category | C | P | n_images |
| --- | --- | --- | --- | --- |
| 2026-10-14-p1b-e11-factorial-1p7b-n-dist-s42 | Scene & Object | 41.2132 | 41.5029 | 148 |
| 2026-10-14-p1b-e11-factorial-1p7b-n-dist-s42 | People & Activity | 42.3515 | 34.3284 | 60 |
| 2026-10-14-p1b-e11-factorial-1p7b-n-dist-s42 | Text & Interface | 52.1901 | 27.3214 | 40 |
| 2026-10-14-p1b-e11-factorial-1p7b-n-dist-s42 | Design & Knowledge | 38.0352 | 33.5678 | 52 |
