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
| 2026-10-14-p1b-e11-factorial-1p7b-n-none-s42 | 30.6047 | 25.9389 | 300 | 0 |

## Per category (C / P)

| model | category | C | P | n_images |
| --- | --- | --- | --- | --- |
| 2026-10-14-p1b-e11-factorial-1p7b-n-none-s42 | Scene & Object | 31.2971 | 28.9151 | 148 |
| 2026-10-14-p1b-e11-factorial-1p7b-n-none-s42 | People & Activity | 29.6776 | 22.1512 | 60 |
| 2026-10-14-p1b-e11-factorial-1p7b-n-none-s42 | Text & Interface | 31.0345 | 24.024 | 40 |
| 2026-10-14-p1b-e11-factorial-1p7b-n-none-s42 | Design & Knowledge | 29.5107 | 23.7047 | 52 |
