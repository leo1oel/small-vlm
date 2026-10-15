# Smoke 2 precheck submission controller (prepared only)

This controller is not executed by a worker. Run it once from the submission host
only after the actual Smoke 1 a02 300-step completion and root-authored PR41 gate
exist. It pins the unchanged worker checkout at
`43ba215e24a0c2847ee5b4760e489bac5b4c3f7f` (recorded approval commit
`34e6c5f8f7aaa2f79a9f2893784aca7692b9f2ce`) and evaluates that worker's original
prior-gate code before submitting its one-GPU, four-step launch check.

Required gate: `$VLM_SCRATCH/setup/smoke2-precheck-a01/prelaunch-gate.json`, using
the exact [native contract](../native-smoke2.md), actual a02 full300 completion
and artifact hashes, plus PR41 approval evidence. The controller never creates
a passing gate. Missing evidence, STOP, reused attempts or changed source refuse
before submission. Ambiguous outcomes leave an attempt receipt and require
platform inspection; there is no automatic retry or idle allocation wait.

No model/GPU tests, job submission or passing result is claimed by this file.
The controller uses the existing native manifest and does not change the
subsequent four-GPU replay or its numerical acceptance test.

Controller SHA256: `49ceb91fc581a137434622cc1b95bce28de4a4a4e8f8676c936a048665485b1c`.

The separately prepared `small-vlm-publish-smoke2-precheck-gate-a01.py` creates
that gate once, without submitting a job. Put it and the exact reviewed submission
controller above in `/tmp` on the submission host, then explicitly run:

```bash
python3 /tmp/small-vlm-publish-smoke2-precheck-gate-a01.py
```

It requires actual Smoke1 a02 full300 completion/checkpoint evidence and the
existing `$VLM_SCRATCH/setup/smoke2-precheck-a01/approval-sync-audit.json` with
SHA256 `121362161a19853edb911d7ae160f88e54a6f008d56b4db9875c5a44c971ac06`.
It validates the real captain comment, recorded/frozen commits, empty allowed-path
diffs and the successful idempotent sync audit. It evaluates the reviewed submission
controller's validation functions and frozen worker prior-gate code against the
candidate in memory. Missing evidence fails immediately; no polling occurs.
Only after every source/artifact/shape/checkpoint check passes does it publish the
complete gate atomically, without overwriting an existing path. An interrupted
publication must be inspected before retrying. Preparation of this publisher does
not assert that Smoke1 has completed or that any gate has been published.
