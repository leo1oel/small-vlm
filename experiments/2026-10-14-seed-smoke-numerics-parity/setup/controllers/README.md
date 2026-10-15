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
