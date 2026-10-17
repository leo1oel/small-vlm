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
| 2026-10-14-p0-capeval-rejudge-2048-external-arm-e-2048 | 40.0267 | 43.5058 | 300 | 0 |

## Per category (C / P)

| model | category | C | P | n_images |
| --- | --- | --- | --- | --- |
| 2026-10-14-p0-capeval-rejudge-2048-external-arm-e-2048 | Scene & Object | 41.6963 | 49.1993 | 148 |
| 2026-10-14-p0-capeval-rejudge-2048-external-arm-e-2048 | People & Activity | 41.2769 | 38.6677 | 60 |
| 2026-10-14-p0-capeval-rejudge-2048-external-arm-e-2048 | Text & Interface | 39.7484 | 32.3564 | 40 |
| 2026-10-14-p0-capeval-rejudge-2048-external-arm-e-2048 | Design & Knowledge | 34.2508 | 42.5223 | 52 |
