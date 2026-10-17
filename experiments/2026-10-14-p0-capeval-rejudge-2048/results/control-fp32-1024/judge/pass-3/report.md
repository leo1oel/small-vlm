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
| 2026-10-14-p0-capeval-rejudge-2048-control-fp32-1024 | 41.6037 | 39.576 | 300 | 0 |

## Per category (C / P)

| model | category | C | P | n_images |
| --- | --- | --- | --- | --- |
| 2026-10-14-p0-capeval-rejudge-2048-control-fp32-1024 | Scene & Object | 46.5975 | 40.4573 | 148 |
| 2026-10-14-p0-capeval-rejudge-2048-control-fp32-1024 | People & Activity | 38.1479 | 40.5965 | 60 |
| 2026-10-14-p0-capeval-rejudge-2048-control-fp32-1024 | Text & Interface | 37.2321 | 40.5507 | 40 |
| 2026-10-14-p0-capeval-rejudge-2048-control-fp32-1024 | Design & Knowledge | 35.9327 | 34.3617 | 52 |
