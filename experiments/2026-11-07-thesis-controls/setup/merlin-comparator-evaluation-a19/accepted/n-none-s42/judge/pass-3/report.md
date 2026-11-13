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
| 2026-10-14-p1a-e11-factorial-0p6b-n-none-s42 | 36.3381 | 26.3516 | 300 | 0 |

## Per category (C / P)

| model | category | C | P | n_images |
| --- | --- | --- | --- | --- |
| 2026-10-14-p1a-e11-factorial-0p6b-n-none-s42 | Scene & Object | 35.2891 | 31.1192 | 148 |
| 2026-10-14-p1a-e11-factorial-0p6b-n-none-s42 | People & Activity | 36.4412 | 21.5958 | 60 |
| 2026-10-14-p1a-e11-factorial-0p6b-n-none-s42 | Text & Interface | 41.0997 | 23.0159 | 40 |
| 2026-10-14-p1a-e11-factorial-0p6b-n-none-s42 | Design & Knowledge | 35.13 | 22.6333 | 52 |
