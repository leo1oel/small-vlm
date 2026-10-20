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
| 2026-10-14-p1b-e11-factorial-1p7b-x-dist-s42 | 47.5309 | 46.5345 | 300 | 0 |

## Per category (C / P)

| model | category | C | P | n_images |
| --- | --- | --- | --- | --- |
| 2026-10-14-p1b-e11-factorial-1p7b-x-dist-s42 | Scene & Object | 48.416 | 50.939 | 148 |
| 2026-10-14-p1b-e11-factorial-1p7b-x-dist-s42 | People & Activity | 46.9027 | 43.531 | 60 |
| 2026-10-14-p1b-e11-factorial-1p7b-x-dist-s42 | Text & Interface | 50.7456 | 39.3939 | 40 |
| 2026-10-14-p1b-e11-factorial-1p7b-x-dist-s42 | Design & Knowledge | 43.2722 | 44.0813 | 52 |
