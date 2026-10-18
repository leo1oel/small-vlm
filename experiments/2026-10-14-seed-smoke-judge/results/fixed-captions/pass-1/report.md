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
| 2026-10-14-seed-smoke-judge-fixed-captions | 20.9905 | 6.7281 | 100 | 0 |

## Per category (C / P)

| model | category | C | P | n_images |
| --- | --- | --- | --- | --- |
| 2026-10-14-seed-smoke-judge-fixed-captions | People & Activity | 25.0294 | 7.9812 | 48 |
| 2026-10-14-seed-smoke-judge-fixed-captions | Design & Knowledge | 17.0489 | 4.9327 | 52 |
