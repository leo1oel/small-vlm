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
| 2026-10-14-p1b-e11-factorial-1p7b-x-sig-s42 | 62.8667 | 69.1008 | 300 | 0 |

## Per category (C / P)

| model | category | C | P | n_images |
| --- | --- | --- | --- | --- |
| 2026-10-14-p1b-e11-factorial-1p7b-x-sig-s42 | Scene & Object | 62.5657 | 73.0245 | 148 |
| 2026-10-14-p1b-e11-factorial-1p7b-x-sig-s42 | People & Activity | 61.2832 | 70.3971 | 60 |
| 2026-10-14-p1b-e11-factorial-1p7b-x-sig-s42 | Text & Interface | 62.069 | 60.1351 | 40 |
| 2026-10-14-p1b-e11-factorial-1p7b-x-sig-s42 | Design & Knowledge | 66.2462 | 64.5701 | 52 |
