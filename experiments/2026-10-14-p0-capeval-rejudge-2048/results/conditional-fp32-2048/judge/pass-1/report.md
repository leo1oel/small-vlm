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
| 2026-10-14-p0-capeval-rejudge-2048-conditional-fp32-2048 | 42.6662 | 45.0117 | 300 | 0 |

## Per category (C / P)

| model | category | C | P | n_images |
| --- | --- | --- | --- | --- |
| 2026-10-14-p0-capeval-rejudge-2048-conditional-fp32-2048 | Scene & Object | 44.6796 | 49.8569 | 148 |
| 2026-10-14-p0-capeval-rejudge-2048-conditional-fp32-2048 | People & Activity | 43.2364 | 42.1784 | 60 |
| 2026-10-14-p0-capeval-rejudge-2048-conditional-fp32-2048 | Text & Interface | 37.7912 | 39.0875 | 40 |
| 2026-10-14-p0-capeval-rejudge-2048-conditional-fp32-2048 | Design & Knowledge | 40.5581 | 38.8313 | 52 |
