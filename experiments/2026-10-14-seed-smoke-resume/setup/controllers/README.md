# First native resume-check controller (prepared only)

The controller is executed on the submission host, never by a worker. It pins
`small-vlm-launch-smoke4-a01` at `85c572dff66fd94034ee1f202549ca4064977e24`
and the exact four-GPU first `resume-check` manifest. It reads the genuine root
`setup/2026-10-14-seed-smoke-resume/prelaunch-gate.json` contract from
[the native preparation](../native-smoke4.md); it never manufactures that gate.

Actual a02 four-step training, four-image evaluation/judge, Smoke1 setup-gate,
PR43 approval, frozen sources and output hashes must validate before submission.
STOP, reused attempts or changed inputs refuse immediately. Submission records
are create-only, raw native CLI output stays private, and uncertain outcomes
require platform inspection without an automatic retry. Later resume invocations
are outside this controller's scope.

Static source/schema review and syntax parsing passed. This preparation did not
execute the controller, submit a job, create a passed gate or run a GPU test.
Controller SHA256: `bf87a4fc70f4c7ef06a23194df4f3d42b71db14ea8198d32666ed4670d4e2082`.
