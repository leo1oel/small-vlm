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
| 2026-10-14-p1b-e11-factorial-1p7b-x-sig-s42 | 63.134 | 68.9564 | 300 | 0 |

## Per category (C / P)

| model | category | C | P | n_images |
| --- | --- | --- | --- | --- |
| 2026-10-14-p1b-e11-factorial-1p7b-x-sig-s42 | Scene & Object | 63.4465 | 72.2347 | 148 |
| 2026-10-14-p1b-e11-factorial-1p7b-x-sig-s42 | People & Activity | 60.5879 | 71.1007 | 60 |
| 2026-10-14-p1b-e11-factorial-1p7b-x-sig-s42 | Text & Interface | 62.8145 | 59.4214 | 40 |
| 2026-10-14-p1b-e11-factorial-1p7b-x-sig-s42 | Design & Knowledge | 65.6346 | 65.5213 | 52 |
