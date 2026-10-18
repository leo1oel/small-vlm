# Full-segment controllers (prepared only)

These controllers are reviewed preparation, not submitted jobs. They use the
unchanged frozen checkout `85c572dff66fd94034ee1f202549ca4064977e24` and retain each
original one-node/four-H100 shape, seed 42, GA 2, 8,000 tokens per rank and
22,667-step schedule horizon.

- `small-vlm-submit-smoke4-straight-a01.py`: stop at step 200 in the fresh
  `straight/control/fp32/full` output. SHA256
  `a621762dfe71e97607e8cf6e3b2bcb29177b10fbfc11266420c63bde76619528`.
- `small-vlm-submit-smoke4-resumed-first-a01.py`: stop at step 100 in the fresh
  `resumed/control/fp32/full` output. SHA256
  `fe4908a7d1bf7b05e91a01bb63b470f0d938eb9bd881a41d58a3f0e0a22802c5`.

Both require the real first resume check and the second check's passed result:
restart at step 5, finish at step 8, unchanged checkpoint-8 inventory and linked
native submissions/source/artifact hashes. They reuse the original frozen
prelaunch validator and the published root gate, then create an exclusive
submission-attempt receipt before one native submission. Missing prerequisites,
STOP, existing output or any spent/ambiguous attempt refuse execution.

After both checks actually pass, these two independent full segments may be
submitted in parallel. Do not execute them as negative tests or create placeholder
completion receipts.


## Kill and final resume (prepared only)

- `small-vlm-submit-smoke4-resumed-kill-a01.py`: SHA256
  `3288896753563abcb6f7b6fa0012f8479bac90d3794b314e9d537d7e1f0cbe0a`.
  Requires both actual resume checks, passed first100, and unchanged checkpoint100.
  It submits the original worker, which observes steps 130–199 and signals only
  its own training process group; the controller itself sends no kill signal.
- `small-vlm-submit-smoke4-resumed-final-a01.py`: SHA256
  `a042dee075b0fa7db9c8a0f1615b4547d707e10d6578104c6df7403b379ac430`.
  Additionally requires the witnessed intentional kill, preserved checkpoint100,
  and completed straight200. The unchanged worker resumes from 100 to 200 and
  runs the original comparison checker.

Both received independent read-only review. Neither has been executed or
submitted. They preserve the same frozen source and exact shape, validate all
actual predecessors before the exclusive submission marker, and refuse spent
or ambiguous attempts. Do not use execution as a missing-evidence test.
