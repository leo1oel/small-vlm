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
| 2026-10-14-p1b-e11-factorial-1p7b-n-none-s42 | 29.6893 | 26.4236 | 300 | 0 |

## Per category (C / P)

| model | category | C | P | n_images |
| --- | --- | --- | --- | --- |
| 2026-10-14-p1b-e11-factorial-1p7b-n-none-s42 | Scene & Object | 28.6688 | 31.1199 | 148 |
| 2026-10-14-p1b-e11-factorial-1p7b-n-none-s42 | People & Activity | 29.6144 | 22.3052 | 60 |
| 2026-10-14-p1b-e11-factorial-1p7b-n-none-s42 | Text & Interface | 27.1202 | 27.1478 | 40 |
| 2026-10-14-p1b-e11-factorial-1p7b-n-none-s42 | Design & Knowledge | 34.633 | 19.7572 | 52 |
