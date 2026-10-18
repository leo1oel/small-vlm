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
| 2026-10-14-p0-capeval-rejudge-2048-external-arm-e-2048 | 38.7838 | 45.0034 | 300 | 0 |

## Per category (C / P)

| model | category | C | P | n_images |
| --- | --- | --- | --- | --- |
| 2026-10-14-p0-capeval-rejudge-2048-external-arm-e-2048 | Scene & Object | 41.1848 | 49.9138 | 148 |
| 2026-10-14-p0-capeval-rejudge-2048-external-arm-e-2048 | People & Activity | 38.4008 | 41.3169 | 60 |
| 2026-10-14-p0-capeval-rejudge-2048-external-arm-e-2048 | Text & Interface | 39.562 | 32.8622 | 40 |
| 2026-10-14-p0-capeval-rejudge-2048-external-arm-e-2048 | Design & Knowledge | 32.1483 | 45.6599 | 52 |
