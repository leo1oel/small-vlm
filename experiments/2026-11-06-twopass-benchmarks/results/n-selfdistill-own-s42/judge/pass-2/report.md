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
| 2026-11-06-twopass-benchmarks-n-selfdistill-own-s42 | 43.3144 | 37.5193 | 300 | 0 |

## Per category (C / P)

| model | category | C | P | n_images |
| --- | --- | --- | --- | --- |
| 2026-11-06-twopass-benchmarks-n-selfdistill-own-s42 | Scene & Object | 44.7365 | 40.8384 | 148 |
| 2026-11-06-twopass-benchmarks-n-selfdistill-own-s42 | People & Activity | 42.2566 | 36.4248 | 60 |
| 2026-11-06-twopass-benchmarks-n-selfdistill-own-s42 | Text & Interface | 41.9385 | 33.5556 | 40 |
| 2026-11-06-twopass-benchmarks-n-selfdistill-own-s42 | Design & Knowledge | 41.896 | 32.573 | 52 |
