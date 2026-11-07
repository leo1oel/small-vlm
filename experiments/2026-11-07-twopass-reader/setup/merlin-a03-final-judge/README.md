# SMA-65 prescribed three-pass final CAPEval judges

Zero GPUs, 4 CPUs, 32 GB per job; only the final two-pass paths of P, P+R and
S-own. Each job runs the unchanged approved judge launcher with three passes,
300 captions and eight API workers, with no LIMIT. It requires the exact passed
GPU completion and evaluation file identities; existing judge output is rejected
by fresh submission. Runtime and official CAPEval inputs use the tested bounded
local cache under one worker lock. Overall timeout is 12 hours on CPU.

Every pass must have exactly the original 300 caption IDs, zero public errors,
all successful verdicts and finite C/P, before a completion is published.
Secret values and private subprocess logs are never inspected or published.
No job or configuration has been submitted by package preparation.
