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
| 2026-10-20-readdepth-selfret-2x2-0p6b-n-dist-0p6b-s42-cosine | 44.0895 | 37.4507 | 300 | 0 |

## Per category (C / P)

| model | category | C | P | n_images |
| --- | --- | --- | --- | --- |
| 2026-10-20-readdepth-selfret-2x2-0p6b-n-dist-0p6b-s42-cosine | Scene & Object | 46.7538 | 40.079 | 148 |
| 2026-10-20-readdepth-selfret-2x2-0p6b-n-dist-0p6b-s42-cosine | People & Activity | 38.8116 | 37.8664 | 60 |
| 2026-10-20-readdepth-selfret-2x2-0p6b-n-dist-0p6b-s42-cosine | Text & Interface | 45.0606 | 32.3681 | 40 |
| 2026-10-20-readdepth-selfret-2x2-0p6b-n-dist-0p6b-s42-cosine | Design & Knowledge | 42.5076 | 33.6331 | 52 |
