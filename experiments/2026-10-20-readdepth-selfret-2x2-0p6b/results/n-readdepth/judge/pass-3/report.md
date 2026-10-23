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
| 2026-10-20-readdepth-selfret-2x2-0p6b-n-readdepth-0p6b-s42-cosine | 40.1069 | 40.6198 | 300 | 0 |

## Per category (C / P)

| model | category | C | P | n_images |
| --- | --- | --- | --- | --- |
| 2026-10-20-readdepth-selfret-2x2-0p6b-n-readdepth-0p6b-s42-cosine | Scene & Object | 41.0712 | 45.2093 | 148 |
| 2026-10-20-readdepth-selfret-2x2-0p6b-n-readdepth-0p6b-s42-cosine | People & Activity | 40.5499 | 39.2829 | 60 |
| 2026-10-20-readdepth-selfret-2x2-0p6b-n-readdepth-0p6b-s42-cosine | Text & Interface | 38.5368 | 31.9226 | 40 |
| 2026-10-20-readdepth-selfret-2x2-0p6b-n-readdepth-0p6b-s42-cosine | Design & Knowledge | 38.2645 | 36.2637 | 52 |
