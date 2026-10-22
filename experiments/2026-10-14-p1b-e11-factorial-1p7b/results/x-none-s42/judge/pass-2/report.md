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
| 2026-10-14-p1b-e11-factorial-1p7b-x-none-s42 | 31.7875 | 25.0578 | 300 | 0 |

## Per category (C / P)

| model | category | C | P | n_images |
| --- | --- | --- | --- | --- |
| 2026-10-14-p1b-e11-factorial-1p7b-x-none-s42 | Scene & Object | 31.9506 | 28.7683 | 148 |
| 2026-10-14-p1b-e11-factorial-1p7b-x-none-s42 | People & Activity | 29.8357 | 23.9407 | 60 |
| 2026-10-14-p1b-e11-factorial-1p7b-x-none-s42 | Text & Interface | 34.0168 | 22.0548 | 40 |
| 2026-10-14-p1b-e11-factorial-1p7b-x-none-s42 | Design & Knowledge | 31.8807 | 18.9448 | 52 |
