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
| 2026-11-06-twopass-benchmarks-n-selfdistill-s42 | 40.274 | 40.8993 | 300 | 0 |

## Per category (C / P)

| model | category | C | P | n_images |
| --- | --- | --- | --- | --- |
| 2026-11-06-twopass-benchmarks-n-selfdistill-s42 | Scene & Object | 45.1485 | 42.7313 | 148 |
| 2026-11-06-twopass-benchmarks-n-selfdistill-s42 | People & Activity | 37.2946 | 42.0339 | 60 |
| 2026-11-06-twopass-benchmarks-n-selfdistill-s42 | Text & Interface | 34.9021 | 35.514 | 40 |
| 2026-11-06-twopass-benchmarks-n-selfdistill-s42 | Design & Knowledge | 35.1682 | 37.5 | 52 |
