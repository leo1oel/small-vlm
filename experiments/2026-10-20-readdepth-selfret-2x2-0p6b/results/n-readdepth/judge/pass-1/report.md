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
| 2026-10-20-readdepth-selfret-2x2-0p6b-n-readdepth-0p6b-s42-cosine | 41.7441 | 39.0748 | 300 | 0 |

## Per category (C / P)

| model | category | C | P | n_images |
| --- | --- | --- | --- | --- |
| 2026-10-20-readdepth-selfret-2x2-0p6b-n-readdepth-0p6b-s42-cosine | Scene & Object | 43.0033 | 43.0129 | 148 |
| 2026-10-20-readdepth-selfret-2x2-0p6b-n-readdepth-0p6b-s42-cosine | People & Activity | 43.8369 | 36.049 | 60 |
| 2026-10-20-readdepth-selfret-2x2-0p6b-n-readdepth-0p6b-s42-cosine | Text & Interface | 39.5154 | 32.3113 | 40 |
| 2026-10-20-readdepth-selfret-2x2-0p6b-n-readdepth-0p6b-s42-cosine | Design & Knowledge | 37.6529 | 37.0558 | 52 |
