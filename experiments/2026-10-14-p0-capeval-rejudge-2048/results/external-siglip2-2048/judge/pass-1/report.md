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
| 2026-10-14-p0-capeval-rejudge-2048-external-siglip2-2048 | 52.2152 | 67.9038 | 300 | 0 |

## Per category (C / P)

| model | category | C | P | n_images |
| --- | --- | --- | --- | --- |
| 2026-10-14-p0-capeval-rejudge-2048-external-siglip2-2048 | Scene & Object | 54.6384 | 70.9308 | 148 |
| 2026-10-14-p0-capeval-rejudge-2048-external-siglip2-2048 | People & Activity | 52.6233 | 67.7477 | 60 |
| 2026-10-14-p0-capeval-rejudge-2048-external-siglip2-2048 | Text & Interface | 46.0857 | 61.6785 | 40 |
| 2026-10-14-p0-capeval-rejudge-2048-external-siglip2-2048 | Design & Knowledge | 50.2294 | 63.9269 | 52 |
