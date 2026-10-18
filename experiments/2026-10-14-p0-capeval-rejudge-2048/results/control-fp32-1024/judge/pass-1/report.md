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
| 2026-10-14-p0-capeval-rejudge-2048-control-fp32-1024 | 43.154 | 38.1078 | 300 | 0 |

## Per category (C / P)

| model | category | C | P | n_images |
| --- | --- | --- | --- | --- |
| 2026-10-14-p0-capeval-rejudge-2048-control-fp32-1024 | Scene & Object | 45.9724 | 40.9147 | 148 |
| 2026-10-14-p0-capeval-rejudge-2048-control-fp32-1024 | People & Activity | 44.1214 | 34.957 | 60 |
| 2026-10-14-p0-capeval-rejudge-2048-control-fp32-1024 | Text & Interface | 39.6086 | 38.0 | 40 |
| 2026-10-14-p0-capeval-rejudge-2048-control-fp32-1024 | Design & Knowledge | 37.3089 | 33.4016 | 52 |
