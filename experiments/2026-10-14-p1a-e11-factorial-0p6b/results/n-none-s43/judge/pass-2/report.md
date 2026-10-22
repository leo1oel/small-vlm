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
| 2026-10-14-p1a-e11-factorial-0p6b-n-none-s43 | 33.9258 | 27.5556 | 300 | 0 |

## Per category (C / P)

| model | category | C | P | n_images |
| --- | --- | --- | --- | --- |
| 2026-10-14-p1a-e11-factorial-0p6b-n-none-s43 | Scene & Object | 35.6016 | 31.5642 | 148 |
| 2026-10-14-p1a-e11-factorial-0p6b-n-none-s43 | People & Activity | 30.689 | 24.5108 | 60 |
| 2026-10-14-p1a-e11-factorial-0p6b-n-none-s43 | Text & Interface | 37.9776 | 24.908 | 40 |
| 2026-10-14-p1a-e11-factorial-0p6b-n-none-s43 | Design & Knowledge | 30.0076 | 21.2739 | 52 |
