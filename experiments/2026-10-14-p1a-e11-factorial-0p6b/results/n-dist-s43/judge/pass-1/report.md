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
| 2026-10-14-p1a-e11-factorial-0p6b-n-dist-s43 | 43.007 | 38.1603 | 300 | 0 |

## Per category (C / P)

| model | category | C | P | n_images |
| --- | --- | --- | --- | --- |
| 2026-10-14-p1a-e11-factorial-0p6b-n-dist-s43 | Scene & Object | 44.4097 | 41.9386 | 148 |
| 2026-10-14-p1a-e11-factorial-0p6b-n-dist-s43 | People & Activity | 41.2769 | 36.5237 | 60 |
| 2026-10-14-p1a-e11-factorial-0p6b-n-dist-s43 | Text & Interface | 43.616 | 33.3333 | 40 |
| 2026-10-14-p1a-e11-factorial-0p6b-n-dist-s43 | Design & Knowledge | 40.8257 | 33.3333 | 52 |
