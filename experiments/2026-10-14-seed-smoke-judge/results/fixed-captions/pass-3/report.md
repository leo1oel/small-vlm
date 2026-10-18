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
| 2026-10-14-seed-smoke-judge-fixed-captions | 24.1246 | 6.5758 | 100 | 0 |

## Per category (C / P)

| model | category | C | P | n_images |
| --- | --- | --- | --- | --- |
| 2026-10-14-seed-smoke-judge-fixed-captions | People & Activity | 25.8128 | 8.346 | 48 |
| 2026-10-14-seed-smoke-judge-fixed-captions | Design & Knowledge | 22.4771 | 4.5918 | 52 |
