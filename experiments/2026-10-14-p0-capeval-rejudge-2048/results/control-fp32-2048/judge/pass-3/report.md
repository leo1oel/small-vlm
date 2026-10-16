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
| 2026-10-14-p0-capeval-rejudge-2048-control-fp32-2048 | 41.3632 | 39.8223 | 300 | 0 |

## Per category (C / P)

| model | category | C | P | n_images |
| --- | --- | --- | --- | --- |
| 2026-10-14-p0-capeval-rejudge-2048-control-fp32-2048 | Scene & Object | 44.7507 | 42.4127 | 148 |
| 2026-10-14-p0-capeval-rejudge-2048-control-fp32-2048 | People & Activity | 40.2655 | 37.7551 | 60 |
| 2026-10-14-p0-capeval-rejudge-2048-control-fp32-2048 | Text & Interface | 37.5582 | 39.9504 | 40 |
| 2026-10-14-p0-capeval-rejudge-2048-control-fp32-2048 | Design & Knowledge | 36.6972 | 33.9583 | 52 |
