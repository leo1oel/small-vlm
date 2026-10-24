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
| 2026-10-20-readdepth-selfret-2x2-0p6b-n-readdepth-0p6b-s42-cosine | 40.1069 | 40.853 | 300 | 0 |

## Per category (C / P)

| model | category | C | P | n_images |
| --- | --- | --- | --- | --- |
| 2026-10-20-readdepth-selfret-2x2-0p6b-n-readdepth-0p6b-s42-cosine | Scene & Object | 41.7815 | 44.6447 | 148 |
| 2026-10-20-readdepth-selfret-2x2-0p6b-n-readdepth-0p6b-s42-cosine | People & Activity | 42.1618 | 37.8561 | 60 |
| 2026-10-20-readdepth-selfret-2x2-0p6b-n-readdepth-0p6b-s42-cosine | Text & Interface | 38.3504 | 32.6853 | 40 |
| 2026-10-20-readdepth-selfret-2x2-0p6b-n-readdepth-0p6b-s42-cosine | Design & Knowledge | 34.5566 | 40.3761 | 52 |
