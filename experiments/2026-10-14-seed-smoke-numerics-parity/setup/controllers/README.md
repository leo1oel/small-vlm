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

## Replay controller (prepared only; not executed)

`small-vlm-submit-smoke2-replay-a01.py` prepares the single four-H100/300-step
replay submission through the existing `merlin-smoke2-replay.yaml`, frozen at
`43ba215e24a0c2847ee5b4760e489bac5b4c3f7f` in
`small-vlm-launch-smoke2-local-a01`. Manifest SHA256:
`178c114a25f5f36abb147a1340ef270e2bf1f0b50cb4e2598a980701c8fad1e2`.
Controller SHA256:
`24be35075d554a672cddf8c76b159dae453b4b39f3d3c481d77862abe9ced07a`.

The root-authored gate must already exist at
`$VLM_SCRATCH/setup/smoke2-local-a01/prelaunch-gate.json`. In addition to the
existing contract, it must bind the real one-GPU job `7ffc512e9a2fd9b5` through
`precheck_completion` at `setup/smoke2-precheck-a01/worker/completion.json` and
its actual SHA256. That completion must pass, with the original one-rank/four-step
shape, complete checkpoint-4, unchanged artifact/source hashes and the exact
submitted precheck receipt. The replay retains the same actual Smoke1 full300
completion (`09659e58e16bf42f60bb1fbc41a8a78eaa0ba2a0ba16afbc25175794205d8a7e`),
verified data receipt and approval evidence consumed by the precheck. No
precheck completion hash or passing replay gate is invented here.

Before the sole submission call, the controller evaluates the frozen worker's
original replay `prior_gate` block in memory, including its exact source-map
comparison. It checks STOP/fresh-attempt/source/evidence identity first and
rechecks observed hashes before creating its exclusive submission-attempt
receipt. Missing or failed prerequisites stop immediately; no waiting,
retry, model call, dataset stage or GPU work runs on the submission host.
Raw submission output stays in a mode-600 private log, while the public receipt
records actual IDs, manifest/launch identity and bound upstream hashes.
The original one-node/4-GPU/32-CPU/500-GiB manifest, 2,700-second training budget,
300 steps, seed42, GA2, 8,000 tokens/rank, 22,667-step horizon, local compiled
cache and unchanged numerical-band checker remain in the frozen worker.
Root review, actual precheck completion and a separately published replay gate
remain necessary before explicit execution. This preparation publishes no gate
and submits no job.

The independently reviewed `small-vlm-publish-smoke2-replay-gate-a01.py`
(SHA256 `eee0cd6db62b668de27808c7410700a325b4afcebac51a915330accf4f757ac8`)
loads only the pinned replay controller's definitions and read-only validator.
After the actual one-GPU precheck passes, it binds that measured completion hash,
the actual full300 completion, data and approval evidence, then atomically creates
the root gate. Its submission tail is never executed. Both scripts are prepared
only; copy them outside the frozen checkout and verify their hashes before use.
