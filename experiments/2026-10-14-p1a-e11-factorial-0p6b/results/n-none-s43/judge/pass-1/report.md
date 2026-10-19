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
| 2026-10-14-p1a-e11-factorial-0p6b-n-none-s43 | 33.5249 | 28.4034 | 300 | 0 |

## Per category (C / P)

| model | category | C | P | n_images |
| --- | --- | --- | --- | --- |
| 2026-10-14-p1a-e11-factorial-0p6b-n-none-s43 | Scene & Object | 35.3317 | 32.0869 | 148 |
| 2026-10-14-p1a-e11-factorial-0p6b-n-none-s43 | People & Activity | 31.574 | 24.8248 | 60 |
| 2026-10-14-p1a-e11-factorial-0p6b-n-none-s43 | Text & Interface | 36.3001 | 26.3158 | 40 |
| 2026-10-14-p1a-e11-factorial-0p6b-n-none-s43 | Design & Knowledge | 28.7462 | 23.1383 | 52 |
