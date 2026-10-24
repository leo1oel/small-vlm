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
| 2026-10-14-p1b-e11-factorial-1p7b-n-dist-s42 | 42.3054 | 36.4713 | 300 | 0 |

## Per category (C / P)

| model | category | C | P | n_images |
| --- | --- | --- | --- | --- |
| 2026-10-14-p1b-e11-factorial-1p7b-n-dist-s42 | Scene & Object | 41.6963 | 41.1584 | 148 |
| 2026-10-14-p1b-e11-factorial-1p7b-n-dist-s42 | People & Activity | 45.5436 | 31.8529 | 60 |
| 2026-10-14-p1b-e11-factorial-1p7b-n-dist-s42 | Text & Interface | 48.7884 | 29.6084 | 40 |
| 2026-10-14-p1b-e11-factorial-1p7b-n-dist-s42 | Design & Knowledge | 34.7095 | 36.5639 | 52 |
