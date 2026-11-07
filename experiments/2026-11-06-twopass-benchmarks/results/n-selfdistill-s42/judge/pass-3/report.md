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
| 2026-11-06-twopass-benchmarks-n-selfdistill-s42 | 40.8687 | 40.86 | 300 | 0 |

## Per category (C / P)

| model | category | C | P | n_images |
| --- | --- | --- | --- | --- |
| 2026-11-06-twopass-benchmarks-n-selfdistill-s42 | Scene & Object | 44.8643 | 43.6035 | 148 |
| 2026-11-06-twopass-benchmarks-n-selfdistill-s42 | People & Activity | 40.0759 | 39.9054 | 60 |
| 2026-11-06-twopass-benchmarks-n-selfdistill-s42 | Text & Interface | 33.9236 | 36.5385 | 40 |
| 2026-11-06-twopass-benchmarks-n-selfdistill-s42 | Design & Knowledge | 36.7737 | 36.3825 | 52 |
