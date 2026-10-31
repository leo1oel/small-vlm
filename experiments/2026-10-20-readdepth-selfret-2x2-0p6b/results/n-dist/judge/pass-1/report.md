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
| 2026-10-20-readdepth-selfret-2x2-0p6b-n-dist-0p6b-s42-cosine | 42.3522 | 38.8608 | 300 | 0 |

## Per category (C / P)

| model | category | C | P | n_images |
| --- | --- | --- | --- | --- |
| 2026-10-20-readdepth-selfret-2x2-0p6b-n-dist-0p6b-s42-cosine | Scene & Object | 43.8983 | 42.6861 | 148 |
| 2026-10-20-readdepth-selfret-2x2-0p6b-n-dist-0p6b-s42-cosine | People & Activity | 39.0645 | 38.2686 | 60 |
| 2026-10-20-readdepth-selfret-2x2-0p6b-n-dist-0p6b-s42-cosine | Text & Interface | 43.849 | 31.9872 | 40 |
| 2026-10-20-readdepth-selfret-2x2-0p6b-n-dist-0p6b-s42-cosine | Design & Knowledge | 40.9404 | 34.5472 | 52 |
