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
| 2026-10-20-readdepth-selfret-2x2-0p6b-n-selfret-0p6b-s42-cosine | 37.8349 | 36.1533 | 300 | 0 |

## Per category (C / P)

| model | category | C | P | n_images |
| --- | --- | --- | --- | --- |
| 2026-10-20-readdepth-selfret-2x2-0p6b-n-selfret-0p6b-s42-cosine | Scene & Object | 41.0001 | 38.6001 | 148 |
| 2026-10-20-readdepth-selfret-2x2-0p6b-n-selfret-0p6b-s42-cosine | People & Activity | 37.263 | 34.0967 | 60 |
| 2026-10-20-readdepth-selfret-2x2-0p6b-n-selfret-0p6b-s42-cosine | Text & Interface | 35.0885 | 32.1381 | 40 |
| 2026-10-20-readdepth-selfret-2x2-0p6b-n-selfret-0p6b-s42-cosine | Design & Knowledge | 32.263 | 34.2417 | 52 |
