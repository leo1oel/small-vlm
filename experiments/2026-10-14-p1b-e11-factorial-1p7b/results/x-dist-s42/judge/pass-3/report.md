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
| 2026-10-14-p1b-e11-factorial-1p7b-x-dist-s42 | 49.2082 | 44.6089 | 300 | 0 |

## Per category (C / P)

| model | category | C | P | n_images |
| --- | --- | --- | --- | --- |
| 2026-10-14-p1b-e11-factorial-1p7b-x-dist-s42 | Scene & Object | 49.5809 | 49.3983 | 148 |
| 2026-10-14-p1b-e11-factorial-1p7b-x-dist-s42 | People & Activity | 47.9456 | 42.9136 | 60 |
| 2026-10-14-p1b-e11-factorial-1p7b-x-dist-s42 | Text & Interface | 49.3476 | 39.1879 | 40 |
| 2026-10-14-p1b-e11-factorial-1p7b-x-dist-s42 | Design & Knowledge | 49.6177 | 38.1356 | 52 |
