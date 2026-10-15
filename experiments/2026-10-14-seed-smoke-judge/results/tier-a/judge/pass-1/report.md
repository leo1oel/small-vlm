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
| 2026-10-14-seed-smoke-judge-tier-a | 27.4521 | 5.8492 | 100 | 0 |

## Per category (C / P)

| model | category | C | P | n_images |
| --- | --- | --- | --- | --- |
| 2026-10-14-seed-smoke-judge-tier-a | People & Activity | 34.2734 | 4.4571 | 48 |
| 2026-10-14-seed-smoke-judge-tier-a | Design & Knowledge | 20.7951 | 8.0882 | 52 |
