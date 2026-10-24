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
| 2026-10-14-p1b-e11-factorial-1p7b-n-none-s42 | 31.3665 | 25.3728 | 300 | 0 |

## Per category (C / P)

| model | category | C | P | n_images |
| --- | --- | --- | --- | --- |
| 2026-10-14-p1b-e11-factorial-1p7b-n-none-s42 | Scene & Object | 29.9758 | 29.8578 | 148 |
| 2026-10-14-p1b-e11-factorial-1p7b-n-none-s42 | People & Activity | 29.6144 | 22.5187 | 60 |
| 2026-10-14-p1b-e11-factorial-1p7b-n-none-s42 | Text & Interface | 30.5685 | 24.8476 | 40 |
| 2026-10-14-p1b-e11-factorial-1p7b-n-none-s42 | Design & Knowledge | 37.8823 | 18.8698 | 52 |
