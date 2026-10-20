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
| 2026-10-14-p1b-e11-factorial-1p7b-x-dist-s42 | 48.3929 | 45.2914 | 300 | 0 |

## Per category (C / P)

| model | category | C | P | n_images |
| --- | --- | --- | --- | --- |
| 2026-10-14-p1b-e11-factorial-1p7b-x-dist-s42 | Scene & Object | 48.6575 | 50.1022 | 148 |
| 2026-10-14-p1b-e11-factorial-1p7b-x-dist-s42 | People & Activity | 45.8597 | 44.521 | 60 |
| 2026-10-14-p1b-e11-factorial-1p7b-x-dist-s42 | Text & Interface | 49.6272 | 39.1549 | 40 |
| 2026-10-14-p1b-e11-factorial-1p7b-x-dist-s42 | Design & Knowledge | 49.7324 | 38.5088 | 52 |
