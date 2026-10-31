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
| 2026-10-20-readdepth-selfret-2x2-0p6b-n-dist-0p6b-s42-cosine | 42.6128 | 38.8898 | 300 | 0 |

## Per category (C / P)

| model | category | C | P | n_images |
| --- | --- | --- | --- | --- |
| 2026-10-20-readdepth-selfret-2x2-0p6b-n-dist-0p6b-s42-cosine | Scene & Object | 44.9354 | 41.9538 | 148 |
| 2026-10-20-readdepth-selfret-2x2-0p6b-n-dist-0p6b-s42-cosine | People & Activity | 39.665 | 38.4861 | 60 |
| 2026-10-20-readdepth-selfret-2x2-0p6b-n-dist-0p6b-s42-cosine | Text & Interface | 41.9851 | 33.5183 | 40 |
| 2026-10-20-readdepth-selfret-2x2-0p6b-n-dist-0p6b-s42-cosine | Design & Knowledge | 40.4434 | 34.7826 | 52 |
