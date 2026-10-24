# One dedicated small-vlm eight-GPU allocation

User instruction, 2026-10-19: queue one separate eight-GPU allocation and run all approved small-vlm work inside it. This replaces the earlier CVLA loan, withdrawn before execution. It does not expand the approved experiment set.

- [Submission](submission.json) and [native observation](initial-native-observation.json): one host, eight H100 GPUs, 64 CPUs; queued at 08:51 UTC, no worker start yet.
- [Plan](plan.json): reuse four completed probes; run the remaining 28 single-GPU probes in waves of up to eight, then five full eight-GPU smokes and, only if all pass, five sequential eight-GPU formal trainings.
- [Loan withdrawal](loan-withdrawal.json): original logical CVLA batch never invoked, held and withdrawn, STOP fence retained. CVLA capacity and native jobs unchanged.
- [Validation](validation.json): nine CPU checks passed. Run `python3 test_adapter.py`; fixtures live in the preceding `resident-single8-a01/fixtures/` directory. Actual worker filesystem/CUDA preflight still gates computation.

`resident.py` reads the pinned `queue.json`, claims each approved batch once and executes one at a time. It never creates native GPU jobs. Future queue additions require approved experiment heads and pinned launch plans; use this existing allocation, keeping the total at eight GPUs. No new seeds, controls or unapproved work are implied. Partial outputs are preserved and failures stop for review without automatic retry.

The allocation is bounded to 14 days. `DRAIN` exits when idle; `STOP` requests termination for review. It does not generate artificial GPU load or suppress platform policies. Source checkouts and scientific launcher bodies remain at their exact approved heads. Formal evaluation scope is still pending the existing PR73 decision and is not automatically launched. The recurring chat automation remains paused.

The deployment and submission scripts are consumed historical evidence: do not re-invoke them, including validation modes. Remote control: `/mnt/bn/tiktok-mm-5/aiic/users/liushuai/small-vlm-seed/setup/dedicated-resident8-a01/`.
