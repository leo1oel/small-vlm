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
| 2026-10-14-p0-capeval-rejudge-2048-conditional-fp32-2048 | 42.3588 | 45.4173 | 300 | 0 |

## Per category (C / P)

| model | category | C | P | n_images |
| --- | --- | --- | --- | --- |
| 2026-10-14-p0-capeval-rejudge-2048-conditional-fp32-2048 | Scene & Object | 44.3245 | 50.3205 | 148 |
| 2026-10-14-p0-capeval-rejudge-2048-conditional-fp32-2048 | People & Activity | 43.268 | 42.3667 | 60 |
| 2026-10-14-p0-capeval-rejudge-2048-conditional-fp32-2048 | Text & Interface | 38.7698 | 38.2212 | 40 |
| 2026-10-14-p0-capeval-rejudge-2048-conditional-fp32-2048 | Design & Knowledge | 38.9144 | 40.3733 | 52 |
