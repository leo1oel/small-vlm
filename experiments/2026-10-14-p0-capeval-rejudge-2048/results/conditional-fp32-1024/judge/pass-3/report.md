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
| 2026-10-14-p0-capeval-rejudge-2048-conditional-fp32-1024 | 43.3946 | 44.441 | 300 | 0 |

## Per category (C / P)

| model | category | C | P | n_images |
| --- | --- | --- | --- | --- |
| 2026-10-14-p0-capeval-rejudge-2048-conditional-fp32-1024 | Scene & Object | 46.8248 | 47.9369 | 148 |
| 2026-10-14-p0-capeval-rejudge-2048-conditional-fp32-1024 | People & Activity | 42.225 | 43.1138 | 60 |
| 2026-10-14-p0-capeval-rejudge-2048-conditional-fp32-1024 | Text & Interface | 39.795 | 37.5878 | 40 |
| 2026-10-14-p0-capeval-rejudge-2048-conditional-fp32-1024 | Design & Knowledge | 38.5321 | 40.5754 | 52 |
