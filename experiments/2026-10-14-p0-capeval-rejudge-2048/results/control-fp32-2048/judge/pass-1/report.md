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
| 2026-10-14-p0-capeval-rejudge-2048-control-fp32-2048 | 41.2763 | 39.7604 | 300 | 0 |

## Per category (C / P)

| model | category | C | P | n_images |
| --- | --- | --- | --- | --- |
| 2026-10-14-p0-capeval-rejudge-2048-control-fp32-2048 | Scene & Object | 43.5431 | 43.3279 | 148 |
| 2026-10-14-p0-capeval-rejudge-2048-control-fp32-2048 | People & Activity | 40.8344 | 37.8483 | 60 |
| 2026-10-14-p0-capeval-rejudge-2048-control-fp32-2048 | Text & Interface | 40.261 | 35.7639 | 40 |
| 2026-10-14-p0-capeval-rejudge-2048-control-fp32-2048 | Design & Knowledge | 36.5443 | 34.5188 | 52 |
