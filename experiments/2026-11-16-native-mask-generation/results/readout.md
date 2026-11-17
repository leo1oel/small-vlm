# Native with the early read cut: does generation get better?

Every row is **prefix(14) minus intact on the same arm**, paired (10,000 bootstrap draws). CAPEval is in percentage points, the NLLs in nats per token. The committed margins are 2.0 pp on CAPEval and 0.003 on ReCap NLL.

## The contrast that answers the question

| Arm | CAPEval coverage C | CAPEval precision P | ReCap-256 NLL | COCO-1000 content NLL |
| --- | ---: | ---: | ---: | ---: |
| n-dist | -3.23 [-6.07, -0.33] | -6.06 [-9.08, -2.93] | +0.0307 [0.0288, 0.0326] | -0.1993 [-0.2179, -0.1811] |
| p | -14.44 [-17.33, -11.47] | -9.38 [-12.54, -6.22] | +0.1029 [0.0988, 0.1072] | +0.1347 [0.1026, 0.1664] |

Lower is better for both NLLs; higher is better for coverage and precision.

## Each arm's own numbers

| Arm | Cut | C | P | ReCap NLL | mean caption words | at the 2048 cap | looping |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| n-dist | intact | 41.56 | 40.78 | 1.3944 | 639 | 29 | 46 |
| n-dist | prefix(14) | 38.33 | 34.72 | 1.4251 | 483 | 16 | 12 |
| p | intact | 47.35 | 45.91 | 1.3638 | 656 | 24 | 48 |
| p | prefix(14) | 32.91 | 36.53 | 1.4667 | 500 | 12 | 21 |

## Verdicts against the committed margins

- n-dist CAPEval C: worse by more than the margin
- n-dist CAPEval P: worse by more than the margin
- n-dist ReCap NLL: worse by more than the margin
- n-dist COCO-1000 content NLL (E1's rows): better by more than the margin
- p CAPEval C: worse by more than the margin
- p CAPEval P: worse by more than the margin
- p ReCap NLL: worse by more than the margin
- p COCO-1000 content NLL (E1's rows): worse by more than the margin
