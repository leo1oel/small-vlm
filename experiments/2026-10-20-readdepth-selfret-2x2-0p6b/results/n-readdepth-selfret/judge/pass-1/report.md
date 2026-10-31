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
| 2026-10-20-readdepth-selfret-2x2-0p6b-n-readdepth-selfret-0p6b-s42-cosine | 40.2673 | 37.9854 | 300 | 0 |

## Per category (C / P)

| model | category | C | P | n_images |
| --- | --- | --- | --- | --- |
| 2026-10-20-readdepth-selfret-2x2-0p6b-n-readdepth-selfret-0p6b-s42-cosine | Scene & Object | 43.3584 | 42.1035 | 148 |
| 2026-10-20-readdepth-selfret-2x2-0p6b-n-readdepth-selfret-0p6b-s42-cosine | People & Activity | 38.464 | 36.6475 | 60 |
| 2026-10-20-readdepth-selfret-2x2-0p6b-n-readdepth-selfret-0p6b-s42-cosine | Text & Interface | 40.6803 | 27.606 | 40 |
| 2026-10-20-readdepth-selfret-2x2-0p6b-n-readdepth-selfret-0p6b-s42-cosine | Design & Knowledge | 33.792 | 35.8597 | 52 |
