# SMA-65 Merlin a01

Scientific code is the clean approved commit `16c9545e2cf2d8aaddb06c108df1efe47bf97608`.
Only `n-twopass` and `n-twopass-sep`, seed 42, four H100 each, default throughput.
The public full-precision metrics hook is part of that approved commit; TQDM_DISABLE=1.

Two parallel four-step smokes retain the full 22667-step schedule, 4 GPUs, GA2 and
8000 tokens/rank. Each smoke then executes the approved two-pass Tier A scores and
captions launchers at LIMIT=20, MAX_NEW_TOKENS=2048. A separate zero-GPU job will run
its prescribed PASSES=1 judge and summary. No formal submission is permitted before
both complete smoke gates, including P against S-own and P+R against P, pass.

Formal guards check finite metrics and step-1 anchors from step 1. At step 880,
max grad_norm over 681-880 is compared to 10 times its median over 700-880.
A violation stops the child process group and writes public values. No optimizer,
loss, data, scheduler, seed, precision, arm or model code is changed by this adapter.

The original verified shared training corpus is read in place and never copied by
GPU jobs. Runtime, models and evaluation inputs use the tested manifest-addressed
local cache, a single staging lock, at most eight readers, full byte/SHA validation,
atomic publication and strict file-identity reuse. Incomplete caches are preserved
and rejected. Existing hardware guards remain. No tmpfs or login-node big data.

Every config/manifest invocation is single use, including validation on consumed
controllers. Submission uncertainty requires reconciliation. There is no automatic
resubmission, recurring monitor, follow-on arm, or main/label mutation. Only public
sanitized receipts may be read; private logs and credentials must not be opened.
