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
| 2026-10-14-seed-smoke-judge-tier-a | 26.0399 | 6.0178 | 100 | 0 |

## Per category (C / P)

| model | category | C | P | n_images |
| --- | --- | --- | --- | --- |
| 2026-10-14-seed-smoke-judge-tier-a | People & Activity | 28.633 | 5.0616 | 48 |
| 2026-10-14-seed-smoke-judge-tier-a | Design & Knowledge | 23.5092 | 7.1545 | 52 |
