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
| 2026-10-14-p0-capeval-rejudge-2048-external-arm-e-2048 | 41.136 | 42.6738 | 300 | 0 |

## Per category (C / P)

| model | category | C | P | n_images |
| --- | --- | --- | --- | --- |
| 2026-10-14-p0-capeval-rejudge-2048-external-arm-e-2048 | Scene & Object | 43.3726 | 47.527 | 148 |
| 2026-10-14-p0-capeval-rejudge-2048-external-arm-e-2048 | People & Activity | 41.3717 | 38.8083 | 60 |
| 2026-10-14-p0-capeval-rejudge-2048-external-arm-e-2048 | Text & Interface | 38.9562 | 33.0144 | 40 |
| 2026-10-14-p0-capeval-rejudge-2048-external-arm-e-2048 | Design & Knowledge | 36.6208 | 40.9186 | 52 |
