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
| 2026-10-14-p1b-e11-factorial-1p7b-x-none-s42 | 31.841 | 24.8898 | 300 | 0 |

## Per category (C / P)

| model | category | C | P | n_images |
| --- | --- | --- | --- | --- |
| 2026-10-14-p1b-e11-factorial-1p7b-x-none-s42 | Scene & Object | 33.0729 | 27.7491 | 148 |
| 2026-10-14-p1b-e11-factorial-1p7b-x-none-s42 | People & Activity | 30.6258 | 23.2198 | 60 |
| 2026-10-14-p1b-e11-factorial-1p7b-x-none-s42 | Text & Interface | 29.9627 | 24.2613 | 40 |
| 2026-10-14-p1b-e11-factorial-1p7b-x-none-s42 | Design & Knowledge | 31.5367 | 19.2727 | 52 |
