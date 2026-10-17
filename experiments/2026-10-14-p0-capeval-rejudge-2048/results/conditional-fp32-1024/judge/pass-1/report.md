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
| 2026-10-14-p0-capeval-rejudge-2048-conditional-fp32-1024 | 43.301 | 44.2747 | 300 | 0 |

## Per category (C / P)

| model | category | C | P | n_images |
| --- | --- | --- | --- | --- |
| 2026-10-14-p0-capeval-rejudge-2048-conditional-fp32-1024 | Scene & Object | 45.3331 | 49.1069 | 148 |
| 2026-10-14-p0-capeval-rejudge-2048-conditional-fp32-1024 | People & Activity | 42.8887 | 42.2992 | 60 |
| 2026-10-14-p0-capeval-rejudge-2048-conditional-fp32-1024 | Text & Interface | 39.5154 | 37.8538 | 40 |
| 2026-10-14-p0-capeval-rejudge-2048-conditional-fp32-1024 | Design & Knowledge | 41.4373 | 37.5461 | 52 |
