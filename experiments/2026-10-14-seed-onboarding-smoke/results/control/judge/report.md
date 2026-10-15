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
| 2026-10-14-seed-onboarding-smoke-control | 23.9505 | 7.0275 | 100 | 0 |

## Per category (C / P)

| model | category | C | P | n_images |
| --- | --- | --- | --- | --- |
| 2026-10-14-seed-onboarding-smoke-control | People & Activity | 27.027 | 5.6522 | 48 |
| 2026-10-14-seed-onboarding-smoke-control | Design & Knowledge | 20.948 | 8.7591 | 52 |
