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
| 2026-10-14-p0-capeval-rejudge-2048-control-fp32-1024 | 40.0 | 41.1293 | 300 | 0 |

## Per category (C / P)

| model | category | C | P | n_images |
| --- | --- | --- | --- | --- |
| 2026-10-14-p0-capeval-rejudge-2048-control-fp32-1024 | Scene & Object | 42.5345 | 44.322 | 148 |
| 2026-10-14-p0-capeval-rejudge-2048-control-fp32-1024 | People & Activity | 38.2111 | 40.1985 | 60 |
| 2026-10-14-p0-capeval-rejudge-2048-control-fp32-1024 | Text & Interface | 39.1892 | 37.931 | 40 |
| 2026-10-14-p0-capeval-rejudge-2048-control-fp32-1024 | Design & Knowledge | 36.0092 | 35.0318 | 52 |
