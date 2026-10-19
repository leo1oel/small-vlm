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
| 2026-10-14-p1a-e11-factorial-0p6b-n-dist-s43 | 42.0515 | 38.8527 | 300 | 0 |

## Per category (C / P)

| model | category | C | P | n_images |
| --- | --- | --- | --- | --- |
| 2026-10-14-p1a-e11-factorial-0p6b-n-dist-s43 | Scene & Object | 43.0601 | 42.7582 | 148 |
| 2026-10-14-p1a-e11-factorial-0p6b-n-dist-s43 | People & Activity | 41.909 | 35.6712 | 60 |
| 2026-10-14-p1a-e11-factorial-0p6b-n-dist-s43 | Text & Interface | 40.7269 | 35.9268 | 40 |
| 2026-10-14-p1a-e11-factorial-0p6b-n-dist-s43 | Design & Knowledge | 40.5963 | 34.0866 | 52 |
