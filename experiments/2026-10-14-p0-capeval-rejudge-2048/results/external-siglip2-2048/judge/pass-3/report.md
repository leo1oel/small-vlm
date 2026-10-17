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
| 2026-10-14-p0-capeval-rejudge-2048-external-siglip2-2048 | 52.5693 | 67.6497 | 300 | 0 |

## Per category (C / P)

| model | category | C | P | n_images |
| --- | --- | --- | --- | --- |
| 2026-10-14-p0-capeval-rejudge-2048-external-siglip2-2048 | Scene & Object | 55.2919 | 70.4779 | 148 |
| 2026-10-14-p0-capeval-rejudge-2048-external-siglip2-2048 | People & Activity | 53.0025 | 67.5611 | 60 |
| 2026-10-14-p0-capeval-rejudge-2048-external-siglip2-2048 | Text & Interface | 45.8527 | 61.9919 | 40 |
| 2026-10-14-p0-capeval-rejudge-2048-external-siglip2-2048 | Design & Knowledge | 50.2294 | 63.6225 | 52 |
