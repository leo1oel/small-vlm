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
| 2026-10-14-p0-capeval-rejudge-2048-direct-ce-2048 | 30.7651 | 21.4162 | 300 | 0 |

## Per category (C / P)

| model | category | C | P | n_images |
| --- | --- | --- | --- | --- |
| 2026-10-14-p0-capeval-rejudge-2048-direct-ce-2048 | Scene & Object | 31.2829 | 25.0681 | 148 |
| 2026-10-14-p0-capeval-rejudge-2048-direct-ce-2048 | People & Activity | 33.1858 | 16.381 | 60 |
| 2026-10-14-p0-capeval-rejudge-2048-direct-ce-2048 | Text & Interface | 30.9879 | 19.8496 | 40 |
| 2026-10-14-p0-capeval-rejudge-2048-direct-ce-2048 | Design & Knowledge | 26.2615 | 18.9229 | 52 |
