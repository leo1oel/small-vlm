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
| 2026-10-14-p1a-e11-factorial-0p6b-n-none-s43 | 33.9459 | 27.9134 | 300 | 0 |

## Per category (C / P)

| model | category | C | P | n_images |
| --- | --- | --- | --- | --- |
| 2026-10-14-p1a-e11-factorial-0p6b-n-none-s43 | Scene & Object | 36.5109 | 31.0506 | 148 |
| 2026-10-14-p1a-e11-factorial-0p6b-n-none-s43 | People & Activity | 33.3439 | 22.8436 | 60 |
| 2026-10-14-p1a-e11-factorial-0p6b-n-none-s43 | Text & Interface | 30.4287 | 31.5467 | 40 |
| 2026-10-14-p1a-e11-factorial-0p6b-n-none-s43 | Design & Knowledge | 30.6575 | 21.5711 | 52 |
