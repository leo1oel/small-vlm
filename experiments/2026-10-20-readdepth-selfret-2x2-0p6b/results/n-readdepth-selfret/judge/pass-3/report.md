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
| 2026-10-20-readdepth-selfret-2x2-0p6b-n-readdepth-selfret-0p6b-s42-cosine | 40.5145 | 38.0505 | 300 | 0 |

## Per category (C / P)

| model | category | C | P | n_images |
| --- | --- | --- | --- | --- |
| 2026-10-20-readdepth-selfret-2x2-0p6b-n-readdepth-selfret-0p6b-s42-cosine | Scene & Object | 42.776 | 43.009 | 148 |
| 2026-10-20-readdepth-selfret-2x2-0p6b-n-readdepth-selfret-0p6b-s42-cosine | People & Activity | 39.6018 | 35.9138 | 60 |
| 2026-10-20-readdepth-selfret-2x2-0p6b-n-readdepth-selfret-0p6b-s42-cosine | Text & Interface | 40.4939 | 27.5029 | 40 |
| 2026-10-20-readdepth-selfret-2x2-0p6b-n-readdepth-selfret-0p6b-s42-cosine | Design & Knowledge | 35.5505 | 34.7312 | 52 |
