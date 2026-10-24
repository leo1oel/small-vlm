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
| 2026-10-14-p1b-e11-factorial-1p7b-x-none-s42 | 31.4066 | 25.3404 | 300 | 0 |

## Per category (C / P)

| model | category | C | P | n_images |
| --- | --- | --- | --- | --- |
| 2026-10-14-p1b-e11-factorial-1p7b-x-none-s42 | Scene & Object | 31.5812 | 28.9249 | 148 |
| 2026-10-14-p1b-e11-factorial-1p7b-x-none-s42 | People & Activity | 29.4564 | 24.7854 | 60 |
| 2026-10-14-p1b-e11-factorial-1p7b-x-none-s42 | Text & Interface | 32.1528 | 22.6087 | 40 |
| 2026-10-14-p1b-e11-factorial-1p7b-x-none-s42 | Design & Knowledge | 32.6835 | 18.8304 | 52 |
