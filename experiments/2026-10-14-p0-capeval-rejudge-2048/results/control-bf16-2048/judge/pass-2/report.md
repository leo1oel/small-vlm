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
| 2026-10-14-p0-capeval-rejudge-2048-control-bf16-2048 | 28.874 | 19.1622 | 300 | 0 |

## Per category (C / P)

| model | category | C | P | n_images |
| --- | --- | --- | --- | --- |
| 2026-10-14-p0-capeval-rejudge-2048-control-bf16-2048 | Scene & Object | 29.5781 | 21.7579 | 148 |
| 2026-10-14-p0-capeval-rejudge-2048-control-bf16-2048 | People & Activity | 27.9077 | 17.8935 | 60 |
| 2026-10-14-p0-capeval-rejudge-2048-control-bf16-2048 | Text & Interface | 27.3532 | 14.3101 | 40 |
| 2026-10-14-p0-capeval-rejudge-2048-control-bf16-2048 | Design & Knowledge | 29.396 | 17.2952 | 52 |
