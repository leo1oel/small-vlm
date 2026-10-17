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
| 2026-10-14-p0-capeval-rejudge-2048-external-siglip2-2048 | 51.9211 | 68.0824 | 300 | 0 |

## Per category (C / P)

| model | category | C | P | n_images |
| --- | --- | --- | --- | --- |
| 2026-10-14-p0-capeval-rejudge-2048-external-siglip2-2048 | Scene & Object | 54.8942 | 70.7557 | 148 |
| 2026-10-14-p0-capeval-rejudge-2048-external-siglip2-2048 | People & Activity | 52.4336 | 66.8475 | 60 |
| 2026-10-14-p0-capeval-rejudge-2048-external-siglip2-2048 | Text & Interface | 45.2004 | 62.8866 | 40 |
| 2026-10-14-p0-capeval-rejudge-2048-external-siglip2-2048 | Design & Knowledge | 48.815 | 65.5442 | 52 |
