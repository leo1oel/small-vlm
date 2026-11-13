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
| 2026-10-14-p1a-e11-factorial-0p6b-n-none-s42 | 35.1888 | 26.8895 | 300 | 0 |

## Per category (C / P)

| model | category | C | P | n_images |
| --- | --- | --- | --- | --- |
| 2026-10-14-p1a-e11-factorial-0p6b-n-none-s42 | Scene & Object | 35.1612 | 30.9495 | 148 |
| 2026-10-14-p1a-e11-factorial-0p6b-n-none-s42 | People & Activity | 33.1226 | 22.9962 | 60 |
| 2026-10-14-p1a-e11-factorial-0p6b-n-none-s42 | Text & Interface | 34.0634 | 27.7702 | 40 |
| 2026-10-14-p1a-e11-factorial-0p6b-n-none-s42 | Design & Knowledge | 38.685 | 20.3557 | 52 |
