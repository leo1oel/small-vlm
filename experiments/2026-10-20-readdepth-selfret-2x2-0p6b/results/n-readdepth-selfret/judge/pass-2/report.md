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
| 2026-10-20-readdepth-selfret-2x2-0p6b-n-readdepth-selfret-0p6b-s42-cosine | 41.5971 | 36.7229 | 300 | 0 |

## Per category (C / P)

| model | category | C | P | n_images |
| --- | --- | --- | --- | --- |
| 2026-10-20-readdepth-selfret-2x2-0p6b-n-readdepth-selfret-0p6b-s42-cosine | Scene & Object | 43.5857 | 42.0143 | 148 |
| 2026-10-20-readdepth-selfret-2x2-0p6b-n-readdepth-selfret-0p6b-s42-cosine | People & Activity | 41.4665 | 33.4604 | 60 |
| 2026-10-20-readdepth-selfret-2x2-0p6b-n-readdepth-selfret-0p6b-s42-cosine | Text & Interface | 42.5909 | 25.2735 | 40 |
| 2026-10-20-readdepth-selfret-2x2-0p6b-n-readdepth-selfret-0p6b-s42-cosine | Design & Knowledge | 35.5887 | 35.1235 | 52 |
