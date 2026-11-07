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
| 2026-11-06-twopass-benchmarks-n-selfdistill-own-s42 | 43.8891 | 37.2107 | 300 | 0 |

## Per category (C / P)

| model | category | C | P | n_images |
| --- | --- | --- | --- | --- |
| 2026-11-06-twopass-benchmarks-n-selfdistill-own-s42 | Scene & Object | 44.8217 | 41.1727 | 148 |
| 2026-11-06-twopass-benchmarks-n-selfdistill-own-s42 | People & Activity | 43.9949 | 34.9138 | 60 |
| 2026-11-06-twopass-benchmarks-n-selfdistill-own-s42 | Text & Interface | 42.9637 | 33.1887 | 40 |
| 2026-11-06-twopass-benchmarks-n-selfdistill-own-s42 | Design & Knowledge | 42.0107 | 32.1201 | 52 |
