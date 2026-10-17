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
| 2026-10-14-p0-capeval-rejudge-2048-direct-distill-2048 | 32.5426 | 23.0801 | 300 | 0 |

## Per category (C / P)

| model | category | C | P | n_images |
| --- | --- | --- | --- | --- |
| 2026-10-14-p0-capeval-rejudge-2048-direct-distill-2048 | Scene & Object | 33.6269 | 26.3625 | 148 |
| 2026-10-14-p0-capeval-rejudge-2048-direct-distill-2048 | People & Activity | 39.2857 | 16.3315 | 60 |
| 2026-10-14-p0-capeval-rejudge-2048-direct-distill-2048 | Text & Interface | 24.3243 | 24.9042 | 40 |
| 2026-10-14-p0-capeval-rejudge-2048-direct-distill-2048 | Design & Knowledge | 28.211 | 22.6287 | 52 |
