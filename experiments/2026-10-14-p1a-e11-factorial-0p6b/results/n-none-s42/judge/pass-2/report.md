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
| 2026-10-14-p1a-e11-factorial-0p6b-n-none-s42 | 34.6876 | 27.3358 | 300 | 0 |

## Per category (C / P)

| model | category | C | P | n_images |
| --- | --- | --- | --- | --- |
| 2026-10-14-p1a-e11-factorial-0p6b-n-none-s42 | Scene & Object | 34.9624 | 31.1662 | 148 |
| 2026-10-14-p1a-e11-factorial-0p6b-n-none-s42 | People & Activity | 32.6169 | 23.1589 | 60 |
| 2026-10-14-p1a-e11-factorial-0p6b-n-none-s42 | Text & Interface | 35.6943 | 26.6319 | 40 |
| 2026-10-14-p1a-e11-factorial-0p6b-n-none-s42 | Design & Knowledge | 35.6269 | 22.4249 | 52 |
