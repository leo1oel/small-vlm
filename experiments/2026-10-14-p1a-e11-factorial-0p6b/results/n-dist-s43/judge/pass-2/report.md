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
| 2026-10-14-p1a-e11-factorial-0p6b-n-dist-s43 | 42.2252 | 38.5662 | 300 | 0 |

## Per category (C / P)

| model | category | C | P | n_images |
| --- | --- | --- | --- | --- |
| 2026-10-14-p1a-e11-factorial-0p6b-n-dist-s43 | Scene & Object | 42.3356 | 43.0537 | 148 |
| 2026-10-14-p1a-e11-factorial-0p6b-n-dist-s43 | People & Activity | 43.2048 | 35.0402 | 60 |
| 2026-10-14-p1a-e11-factorial-0p6b-n-dist-s43 | Text & Interface | 39.562 | 36.5135 | 40 |
| 2026-10-14-p1a-e11-factorial-0p6b-n-dist-s43 | Design & Knowledge | 42.9281 | 32.5022 | 52 |
